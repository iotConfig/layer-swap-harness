"""Generate a short LTX-2.5 clip on a Mac with far less RAM than the model.

The distilled transformer is ~38 GB and the Gemma text encoder ~24 GB as
BF16. Neither fits in 16 GB, so each is split into groups that live on disk
(diffusers group offloading with `offload_to_disk_path`) and only the group
that is executing is on the GPU: one transformer block at a time, one leaf
layer at a time for the text encoder and connectors.

The first run writes the group files (~68 GB) next to the model; later runs
reuse them.

`--full` runs the full transformer (`transformer_full/` in the same folder,
another ~38 GB of group files) with a step count and guidance instead of the
distilled schedule: 30 steps of three transformer passes against 8 of one.

Inputs: a prompt; optionally `--image` (first frame), `--last-image` (last
frame) and `--enhance` (rewrite the prompt with the model's Gemma 4 prompt
enhancer, which also looks at `--image` when given).

usage: ltx25.py --model models/LTX-2.5-Diffusers --prompt "..." --out clip.mp4
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time

ENHANCE_CHILD = "LTX25_ENHANCE_CHILD"
if not os.environ.get(ENHANCE_CHILD):
    # Cap what the GPU allocator may hold (a fraction of the recommended
    # maximum) so that running out is an error here rather than swap on the
    # system disk. The enhancer child holds a whole 10 GB model and is exempt.
    # These two are read by Apple's GPU backend only; an NVIDIA card ignores them.
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.8")
    os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.6")  # must stay below the high one

import numpy as np
import torch

import device  # after the limits above: it imports torch, and picks CUDA, MPS or the CPU
from diffusers import (FlowMatchEulerDiscreteScheduler, LTX2ConditionPipeline, LTX2Pipeline,
                       LTX2VideoTransformer3DModel)
from diffusers.hooks import apply_group_offloading, group_offloading
from diffusers.pipelines.ltx2.pipeline_ltx2_condition import LTX2VideoCondition
from PIL import Image

# The GPU allocator (MPS and CUDA alike) keeps freed buffers. Each group that leaves the GPU would
# otherwise stay allocated, and 35 GB of blocks pass through per step.
#
# With --memory-gb, some transformer blocks are "pinned": loaded on first use
# and then left on the GPU, so later steps do not read them from disk again.
_offload = group_offloading.ModuleGroup.offload_
_onload = group_offloading.ModuleGroup.onload_
PINNED = set()        # (group folder, group id) allowed to stay on the GPU
ON_GPU = {}           # the same key -> group, once loaded


def _key(group):
    # The id alone is not unique: Wan has two transformers with the same block names.
    return os.path.dirname(getattr(group, "safetensors_file_path", "")), group.group_id


# Read-ahead. A pass is mostly waiting for the disk, and the disk idles while a
# block computes. With enable_prefetch(n), a thread reads the files of the next
# n transformer blocks while the current one runs. It only reads and discards:
# the bytes stay in the system's file cache, which the normal mmap load then
# finds there. Nothing is held in this process, so under memory pressure the
# system can drop them and the load simply reads the disk again.
PREFETCH = [0]
_block_files = {}     # (group folder, list name) -> {block index: file path}
_warm = set()         # (folder, index) read ahead and not yet consumed
_wanted = []          # (folder, index) to read ahead, nearest first
_done = set()         # ... of _warm, those whose read has finished
PREFETCH_STATS = dict(ready=0, late=0, missed=0, read=0)  # block loads by state of their read-ahead; files read
_prefetch_cv = threading.Condition()


_BLOCK_ID = re.compile(r"(.+)_(\d+)_(\d+)")


def _block_index(group):
    """((folder, list name), i) for a one-block group on disk, else None.

    Block-level offloading names a group '<list>_<i>_<i>': 'blocks_7_7' in Wan,
    'transformer_blocks_7_7' in LTX. The list name is part of the key because a
    model can hold more than one list in the same folder."""
    path = getattr(group, "safetensors_file_path", None)
    m = _BLOCK_ID.fullmatch(str(group.group_id))
    if path is None or m is None or m.group(2) != m.group(3):
        return None
    blocks, i = (os.path.dirname(path), m.group(1)), int(m.group(2))
    _block_files.setdefault(blocks, {})[i] = path
    return blocks, i


def _prefetch_worker():
    buf = bytearray(16 << 20)
    while True:
        with _prefetch_cv:
            while True:
                todo = next((w for w in _wanted if w not in _warm), None)
                if todo is not None:
                    break
                _prefetch_cv.wait()
            _warm.add(todo)  # claimed: the main thread drops it again when it loads that block
        try:
            with open(_block_files[todo[0]][todo[1]], "rb", buffering=0) as f:
                while f.readinto(buf):
                    pass
        except OSError:
            pass  # a file not written yet (first run): the normal load path deals with it
        with _prefetch_cv:
            PREFETCH_STATS["read"] += 1
            if todo in _warm:
                _done.add(todo)
            _prefetch_cv.notify_all()  # the main thread may be waiting for exactly this file


def enable_prefetch(n):
    PREFETCH[0] = n
    if n > 0:
        threading.Thread(target=_prefetch_worker, daemon=True).start()


def _want_next(block):
    """Called as a block is about to load: queue the files of the n blocks after it."""
    blocks, i = block
    files = _block_files[blocks]
    order = sorted(files)
    at = order.index(i)
    ahead = [order[(at + d) % len(order)] for d in range(1, min(PREFETCH[0], len(order) - 1) + 1)]
    with _prefetch_cv:
        PREFETCH_STATS["ready" if block in _done else "late" if block in _warm else "missed"] += 1
        # The reader is part-way through this block's file: let it finish. Loading now would
        # have both threads pulling the same file off the disk at once, which measured slower
        # than no read-ahead at all (up to 108 s a pass against 67 s).
        _prefetch_cv.wait_for(lambda: block in _done or block not in _warm, timeout=60)
        _wanted[:] = [(blocks, j) for j in ahead
                      if os.path.exists(files[j]) and (blocks[0], f"{blocks[1]}_{j}_{j}") not in ON_GPU]
        # Forget what was read ahead and is no longer in the window (this block, or blocks of a
        # transformer that has handed over): next time round they have to be read again.
        _warm.intersection_update(_wanted)
        _done.intersection_update(_wanted)
        _prefetch_cv.notify()


def _onload_unless_pinned(self):
    k = _key(self)
    if k in ON_GPU:
        return
    block = _block_index(self)
    if block is not None and PREFETCH[0]:
        _want_next(block)
    _onload(self)
    if k in PINNED:
        ON_GPU[k] = self


def _offload_and_release(self):
    if _key(self) in ON_GPU:
        return
    _block_index(self)  # learn the file names at setup, before the first pass
    _offload(self)
    device.empty_cache()


def release_pinned(folder=None):
    """Unpin and offload the groups of one component folder, or all of them."""
    PINNED.difference_update({k for k in PINNED if folder is None or k[0] == folder})
    for k, g in list(ON_GPU.items()):
        if k not in PINNED:
            del ON_GPU[k]
            _offload(g)
    device.empty_cache()


group_offloading.ModuleGroup.onload_ = _onload_unless_pinned
group_offloading.ModuleGroup.offload_ = _offload_and_release
from diffusers.pipelines.ltx2.utils import (
    DEFAULT_NEGATIVE_PROMPT,
    DISTILLED_SIGMA_VALUES,
    STAGE_2_DISTILLED_SIGMA_VALUES,
    LTX2_5_I2V_DEFAULT_SYSTEM_PROMPT,
    LTX2_5_T2V_DEFAULT_SYSTEM_PROMPT,
)
from diffusers.utils import encode_video

GB = 2**30
T0 = time.perf_counter()
CHILD = [None]  # the enhancer subprocess, while it runs


swap_used_gb = device.swap_used_gb


def log(msg):
    print(f"[{time.perf_counter() - T0:7.1f}s | peak RSS {device.peak_rss_gb():5.1f} GB | "
          f"{device.LABEL} {device.allocated_gb():5.1f} GB | swap {swap_used_gb():4.1f} GB] {msg}", flush=True)


def watchdog(limit_gb):
    """Abort rather than let a mistake page tens of GB onto the system disk."""
    start = swap_used_gb()

    def run():
        n = 0
        while True:
            time.sleep(5)
            n += 1
            if n % 6 == 0:
                log("...")
            if swap_used_gb() - start > limit_gb:
                log(f"ABORT: swap grew by more than {limit_gb} GB")
                if CHILD[0] is not None:
                    CHILD[0].kill()  # the first version left the enhancer running
                os._exit(3)

    threading.Thread(target=run, daemon=True).start()


RESERVE_GB = 5.0  # small components (1.7) + the block being swapped (0.75) + activations
MIN_GB = 5.0


def apply_budget(pipe, gb, folder):
    """Turn one number into the three things it controls. Returns the number
    of pinned transformer blocks. The tile sizes are a rule of thumb scaled
    from two measured decodes (7.2 and 7.9 GB peak with the default 512 tiles)."""
    if gb < MIN_GB:
        raise SystemExit(f"--memory-gb must be at least {MIN_GB:g}")
    device.cap(gb)
    blocks = pipe.transformer.transformer_blocks
    block_gb = sum(p.numel() * p.element_size() for p in blocks[0].parameters()) / GB
    n = min(len(blocks), int((gb - RESERVE_GB) / block_gb))
    PINNED.update((folder, f"transformer_blocks_{i}_{i}") for i in range(n))
    if gb >= 9:
        tile = "default 512 px x 16 frames"
        pipe.vae.enable_tiling()
    elif gb >= 6.5:
        tile = "384 px x 16 frames"
        pipe.vae.enable_tiling(384, 384, 16, 320, 320, 8)
    else:
        tile = "256 px x 8 frames"
        pipe.vae.enable_tiling(256, 256, 8, 192, 192, 4)
    log(f"memory budget {gb:g} GB: GPU allocator capped there; {n} of {len(blocks)} transformer blocks "
        f"({block_gb:.2f} GB each) stay on the GPU while denoising; decode tiles {tile}")
    return n


def merge_tied_modules(root):
    """Two leaf modules that share one weight (umT5's `shared` and
    `encoder.embed_tokens`) each get an offload group. The first group writes
    the weight to disk and empties it; the second then writes the emptied
    tensor, and its file of zeros is the one the forward pass loads. That gave
    all-zero prompt embeddings and a grey Wan clip, with no error anywhere.
    Making them one module object leaves one group."""
    seen, n = {}, 0
    for name, m in list(root.named_modules()):
        ids = tuple(id(p) for p in m.parameters(recurse=False))
        if not ids or next(m.children(), None) is not None:
            continue
        first = seen.setdefault((type(m), ids), m)
        if first is not m:
            parent, _, attr = name.rpartition(".")
            setattr(root.get_submodule(parent) if parent else root, attr, first)
            n += 1
    return n


def to_disk(module, path, kind):
    merge_tied_modules(module)
    kw = {"num_blocks_per_group": 1} if kind == "block_level" else {}
    apply_group_offloading(module, onload_device=device.DEVICE, offload_type=kind,
                           offload_to_disk_path=path, **kw)


FULL = "transformer_full"   # the full (not distilled) transformer, beside transformer/ in the same repo
FULL_STEPS = 30             # the pipeline's own default
DISTILLED_CALL = dict(sigmas=DISTILLED_SIGMA_VALUES, guidance_scale=1.0, audio_guidance_scale=1.0,
                      stg_scale=0.0, audio_stg_scale=0.0, modality_scale=1.0, audio_modality_scale=1.0)


def denoise_settings(full, steps):
    """(transformer folder, pipeline arguments, steps, transformer passes per step).

    The distilled transformer runs a fixed list of sigmas with every kind of
    guidance off: one pass per step. The full one takes a step count and the
    pipeline's guidance defaults, which are its trained values: each step is
    a pass for the prompt and the negative prompt together, one with a block
    perturbed, and one with the audio and video cut off from each other."""
    if not full:
        if steps is not None:
            raise SystemExit("--steps needs --full: the distilled transformer runs a fixed schedule of "
                             f"{len(DISTILLED_SIGMA_VALUES)} steps")
        return "transformer", dict(DISTILLED_CALL), len(DISTILLED_SIGMA_VALUES), 1
    steps = FULL_STEPS if steps is None else steps
    if steps < 1:
        raise SystemExit("--steps must be at least 1")
    return FULL, {"num_inference_steps": steps}, steps, 3


def two_stage_size(width, height, full):
    """Stage 1's size for --two-stage: half of each side, which the x2 latent upsampler brings back.

    Lightricks' two-stage distilled recipe (the model card's): stage 1 runs the 8 distilled sigmas at
    half size, the upsampler doubles the latents, and stage 2 runs the last 3 sigmas at full size. Each
    side has to stay a multiple of 32 at half size, so a multiple of 64 here."""
    if full:
        raise SystemExit("--two-stage is the distilled recipe; it does not combine with --full")
    if width % 64 or height % 64:
        raise SystemExit(f"--two-stage needs a width and height that are multiples of 64 (stage 1 runs at half "
                         f"size, which must be a multiple of 32); got {width}x{height}")
    return width // 2, height // 2


def encode_once(pipe):
    """Have the pipeline's second call reuse the first call's prompt encoding.

    --two-stage calls the pipeline twice with the same prompt. Encoding it is a
    pass through the 22 GB Gemma text encoder from disk, ~52 s on the Mac."""
    encode, seen = pipe.encode_prompt, {}

    def cached(*args, **kw):
        if any(torch.is_tensor(v) for v in (*args, *kw.values())):
            return encode(*args, **kw)  # given embeddings: nothing to cache
        key = repr((args, sorted(kw.items())))
        if key not in seen:
            seen[key] = encode(*args, **kw)
        return seen[key]

    pipe.encode_prompt = cached


def upsample(pipe, model, latents):
    """Stage 1's latents doubled in width and height by the model's latent upsampler (950 MB, loaded for this only)."""
    from diffusers import LTX2LatentUpsamplePipeline, LTX2LatentUpsamplerModel
    up = LTX2LatentUpsamplerModel.from_pretrained(model, subfolder="latent_upsampler", dtype=torch.bfloat16)
    up.to(device.NAME)
    out = LTX2LatentUpsamplePipeline(vae=pipe.vae, latent_upsampler=up)(
        latents=latents, output_type="latent", return_dict=False)[0]
    del up
    device.empty_cache()
    return out


def one_prompt_at_a_time(connectors):
    """With guidance the pipeline hands the connectors the negative and the
    positive prompt as one batch of two. They work on the text encoder's
    hidden states from every layer at once, and two prompts' worth did not
    fit in 6 GB (the distilled model, unguided, only ever sends one). The
    rows do not interact, so run them singly and stack the results."""
    forward = connectors.forward

    def split(embeds, mask, *args, **kw):
        if embeds.shape[0] == 1:
            return forward(embeds, mask, *args, **kw)
        rows = []
        for i in range(embeds.shape[0]):
            rows.append(forward(embeds[i:i + 1], mask[i:i + 1], *args, **kw))
            device.empty_cache()
        return tuple(torch.cat(parts) for parts in zip(*rows))

    connectors.forward = split


def bos_first(pipe):
    """Start every prompt with Gemma's <bos>, as Lightricks' own pipelines do.

    LTX-2.5's Gemma 4 tokenizer does not add <bos> itself, and diffusers asks
    it to add special tokens and trusts the answer, so the prompt reached the
    text encoder without one. Lightricks' ltx-pipelines prepend it explicitly
    (LTXGemmaTokenizer). Without it the prompt tokens' embeddings came out
    nearly unrelated to the reference ones (cosine ~0 per token; the padding
    matched) and the clip lost the prompt's action: a first frame of a woman
    who "gives the waiter a high five, then gets up and leaves" stayed seated
    in 16 of 16 runs, and left in every run once <bos> was there."""
    tok = pipe.tokenizer
    if tok is None or tok.bos_token is None:
        return
    if tok("x", add_special_tokens=True).input_ids[:1] == [tok.bos_token_id]:
        return  # a tokenizer that adds it already would get two
    encode = pipe._get_gemma_prompt_embeds

    def with_bos(prompt, *args, **kw):
        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        prompts = [p.strip() if p.strip().startswith(tok.bos_token) else tok.bos_token + p.strip() for p in prompts]
        return encode(prompts, *args, **kw)

    pipe._get_gemma_prompt_embeds = with_bos


def image_conditions(image, last_image, strength=1.0):
    """The frame conditions: the first frame at `strength`, the last frame pinned.

    At 1 the first frame is pinned through every step. Below it the model may
    still move it, which is how Lightricks' two-pass recipe (and ComfyUI's i2v
    template) starts: 0.7 on its first, half-size pass. Only the first frame
    takes the setting; a last frame is a target and stays at full strength."""
    if not 0 < strength <= 1:
        raise SystemExit(f"--image-strength must be above 0 and at most 1; got {strength:g}")
    if strength != 1 and not image:
        raise SystemExit("--image-strength needs --image")
    out = []
    if image:
        out.append(LTX2VideoCondition(frames=Image.open(image).convert("RGB"), index=0, strength=strength))
    if last_image:
        out.append(LTX2VideoCondition(frames=Image.open(last_image).convert("RGB"), index=-1))
    return out


def stochastic(scheduler):
    """The same scheduler, sampling stochastically: each step predicts the clean
    latent and mixes in fresh noise at the next sigma (ancestral sampling), as
    Lightricks' distilled pipeline does on its first pass, instead of the plain
    deterministic Euler step. Fresh noise lets a step move further from what
    the last one settled. The pipeline gives scheduler.step no generator, so
    that noise comes from the device's default generator: main() seeds it from
    --seed, which keeps a seed repeatable."""
    return FlowMatchEulerDiscreteScheduler.from_config(scheduler.config, stochastic_sampling=True)


def enhance_child(a):
    """Runs in its own process: the enhancer generates hundreds of tokens, so
    swapping it from disk per token is hopeless, and its 10 GB will not sit on
    the GPU of a 16 GB machine either (tried: 12 GB of swap in 30 s).

    Half of it is one table, `embed_tokens_per_layer` (262144 x 8960), that is
    only ever indexed. That stays memory-mapped on the CPU, where a lookup
    touches a few rows; so does the unused audio tower. The remaining ~5 GB
    goes to the GPU whole, and the process exits before anything else loads."""
    none = dict.fromkeys(("transformer", "text_encoder", "connectors", "vae", "audio_vae",
                          "vocoder", "duration_head"))
    pipe = LTX2Pipeline.from_pretrained(a.model, dtype=torch.bfloat16, **none)
    enh = pipe.prompt_enhancer
    table = enh.model.language_model.embed_tokens_per_layer
    keep = {table, enh.model.audio_tower}

    def move(mod):
        for child in mod.children():
            if child in keep:
                continue
            if any(k in set(child.modules()) for k in keep):
                move(child)
            else:
                child.to(device.NAME)
        for store in (mod._parameters, mod._buffers):
            for t in store.values():
                if t is not None:
                    t.data = t.data.to(device.NAME)

    move(enh)
    lookup = table.forward
    table.forward = lambda ids, *x, **kw: lookup(ids.to("cpu"), *x, **kw).to(device.NAME)
    enh.to = lambda *x, **kw: enh  # enhance_prompt would otherwise move the table too
    log("enhancer loaded")
    image = Image.open(a.image).convert("RGB") if a.image else None
    system = LTX2_5_I2V_DEFAULT_SYSTEM_PROMPT if image is not None else LTX2_5_T2V_DEFAULT_SYSTEM_PROMPT
    out = pipe.enhance_prompt(a.prompt, system_prompt=system, seed=a.seed, device=device.NAME, image=image)
    log("enhanced")
    print("ENHANCED " + json.dumps(out[0]), flush=True)


def enhance(a):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTORCH_MPS_")}
    env[ENHANCE_CHILD] = "1"
    CHILD[0] = subprocess.Popen([sys.executable, "-W", "ignore", os.path.abspath(__file__), *sys.argv[1:]],
                                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out, err = CHILD[0].communicate()
    CHILD[0] = None
    for line in out.splitlines():
        if line.startswith("["):
            print("  enhancer " + line, flush=True)
        if line.startswith("ENHANCED "):
            return json.loads(line[len("ENHANCED "):])
    raise RuntimeError(f"prompt enhancement failed:\n{out[-2000:]}\n{err[-4000:]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--offload-dir", help="default: <model>-offload")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--image", help="first frame (resized and centre-cropped to fit)")
    ap.add_argument("--last-image", help="last frame")
    ap.add_argument("--image-strength", type=float, default=1.0,
                    help="how firmly the first frame is held, above 0 to 1. 1 (default) pins it; Lightricks' "
                         "two-pass recipe uses 0.7 on its first pass, which lets the model move it")
    ap.add_argument("--stochastic", action="store_true",
                    help="ancestral sampling: fresh noise at every step instead of the deterministic Euler step")
    ap.add_argument("--enhance", action="store_true", help="rewrite the prompt with the prompt enhancer")
    ap.add_argument("--out", default="ltx25.mp4")
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--height", type=int, default=320)
    ap.add_argument("--frames", type=int, default=9, help="8k+1")
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--full", action="store_true",
                    help=f"use the full transformer ({FULL}/ in the model folder) instead of the distilled "
                         "one: a step count and guidance, three transformer passes per step")
    ap.add_argument("--steps", type=int, help=f"with --full: denoising steps (default {FULL_STEPS})")
    ap.add_argument("--two-stage", action="store_true",
                    help="Lightricks' two-stage distilled recipe: the 8 steps at half the size, the x2 latent "
                         "upsampler, then 3 steps at the full size. Width and height must be multiples of 64")
    ap.add_argument("--max-swap-gb", type=float, default=6.0)
    ap.add_argument("--prefetch", type=int, default=0, metavar="N",
                    help="read the files of the next N transformer blocks while the current one "
                         "computes (they wait in the system file cache, ~0.7 GB each); 0 = off")
    ap.add_argument("--memory-gb", type=float,
                    help="GPU memory the run may use. More keeps more transformer blocks loaded between "
                         "steps (fewer disk reads); less shrinks the decode tiles. Default: one block at "
                         "a time, 512 px tiles, allocator capped at 0.8 of the recommended maximum.")
    a = ap.parse_args()
    off = a.offload_dir or a.model.rstrip("/") + "-offload"
    folder, call, total, per_step = denoise_settings(a.full, a.steps)
    if a.two_stage:
        half = two_stage_size(a.width, a.height, a.full)
        total += len(STAGE_2_DISTILLED_SIGMA_VALUES)
    if a.full and not os.path.isdir(os.path.join(a.model, FULL)):
        raise SystemExit(f"--full: no {FULL}/ in {a.model}")
    watchdog(a.max_swap_gb)
    if os.environ.get(ENHANCE_CHILD):
        return enhance_child(a)
    enable_prefetch(a.prefetch)

    prompt = a.prompt
    if a.enhance:
        log("enhancing the prompt in a separate process")
        prompt = enhance(a)
        log(f"enhanced prompt: {prompt}")
    conditions = image_conditions(a.image, a.last_image, a.image_strength)

    log("loading (weights are mmapped, not read)")
    # The enhancer has already run (above) and the processor only serves it.
    cls = LTX2ConditionPipeline if conditions else LTX2Pipeline
    given = {}
    if a.full:
        # Passing it in also keeps from_pretrained from opening the distilled one.
        given["transformer"] = LTX2VideoTransformer3DModel.from_pretrained(a.model, subfolder=FULL,
                                                                           dtype=torch.bfloat16)
    pipe = cls.from_pretrained(a.model, dtype=torch.bfloat16, prompt_enhancer=None, processor=None, **given)
    if a.full:
        # scheduler/ is set up for the distilled sigmas; the full transformer wants the shifting back
        # (the model card's values).
        pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
            pipe.scheduler.config, use_dynamic_shifting=True, shift_terminal=0.1)
    if a.stochastic:
        pipe.scheduler = stochastic(pipe.scheduler)
    # Apple's GPU backend has no float64. The rotary position tables are built
    # in float64 and cast to float32 straight away; build them in float32.
    n = 0
    for comp in (pipe.connectors, pipe.transformer):
        for m in comp.modules():
            if getattr(m, "double_precision", False) is True:
                m.double_precision = False
                n += 1
    log(f"loaded; {n} rotary tables switched to float32; splitting big components into on-disk groups")
    # The two transformers get a folder each: the files are named by block, not by model.
    for name, kind, sub in (("text_encoder", "leaf_level", "text_encoder"), ("connectors", "leaf_level", "connectors"),
                            ("transformer", "block_level", folder)):
        to_disk(getattr(pipe, name), os.path.join(off, sub), kind)
        log(f"{name}: {kind} groups on disk")
    one_prompt_at_a_time(pipe.connectors)
    bos_first(pipe)
    if a.two_stage:
        encode_once(pipe)
    for name in ("vae", "audio_vae", "vocoder"):
        getattr(pipe, name).to(device.NAME)
    pipe.vae.enable_tiling()
    if a.memory_gb:
        apply_budget(pipe, a.memory_gb, os.path.join(off, folder))

    steps = [0]

    def on_step(p, i, t, kw):
        steps[0] += 1
        log(f"denoise step {steps[0]}/{total} done ({len(ON_GPU)} blocks pinned)")
        if a.prefetch:
            log("read-ahead so far: {ready} blocks ready, {late} still being read, {missed} not started; "
                "{read} files read".format(**PREFETCH_STATS))
        if steps[0] == total:
            release_pinned()  # decode needs the room
        return kw

    log(f"generating ({cls.__name__}, {folder}, {len(conditions)} image condition(s), {total} steps, "
        f"{per_step} transformer pass(es) per step"
        + (f", first frame at strength {a.image_strength:g}" if a.image else "")
        + (", stochastic sampling" if a.stochastic else ", Euler sampling") + ")")
    if a.stochastic:
        torch.manual_seed(a.seed)  # the noise each step adds comes from here: see stochastic()
    shared = dict(**({"conditions": conditions} if conditions else {}),
                  prompt=prompt, negative_prompt=DEFAULT_NEGATIVE_PROMPT, num_frames=a.frames, frame_rate=a.fps,
                  **call, generator=torch.Generator("cpu").manual_seed(a.seed),
                  return_dict=False, callback_on_step_end=on_step)
    if a.two_stage:
        # One generator across both calls, so stage 2 continues the noise stream (the model card's recipe).
        latents, audio_latents = pipe(width=half[0], height=half[1], output_type="latent", **shared)
        log(f"stage 1 done at {half[0]}x{half[1]}; upsampling the latents x2")
        latents = upsample(pipe, a.model, latents)
        log(f"upsampled; stage 2 at {a.width}x{a.height}")
        shared.update(sigmas=STAGE_2_DISTILLED_SIGMA_VALUES, latents=latents, audio_latents=audio_latents,
                      noise_scale=STAGE_2_DISTILLED_SIGMA_VALUES[0])
    video, audio = pipe(width=a.width, height=a.height, output_type="np", **shared)
    log("decoded; writing video")
    # Raw frames first, so an encoder problem cannot cost the whole run.
    rate = pipe.vocoder.config.output_sampling_rate
    np.savez(a.out + ".npz", video=video[0], audio=audio[0].float().cpu().numpy(), audio_sample_rate=rate)
    encode_video(video[0], fps=int(a.fps), output_path=a.out, audio=audio[0].float().cpu(),
                 audio_sample_rate=rate)
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
