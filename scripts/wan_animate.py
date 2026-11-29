"""Animate a character image with the motion of a driving video, Wan 2.2
Animate-2 (distilled or full), on a Mac with far less RAM than the model.

Animate-2 takes the driving video as plain frames: no pose or face tracks.
Per segment it makes one pass over the driving video (which fills a per-layer
key/value cache that stays on the GPU), then the denoising passes: 10 steps
without guidance for the distilled model, 40 steps of two passes each (with
the prompt and without) for the full one. Which model a folder holds is read
from its modular_model_index.json. The 31 GB transformer and the umT5 text encoder are split into
groups on disk with ltx25.py's machinery, one transformer block on the GPU at
a time.

diffusers ships Animate-2 only as a modular pipeline, so the components are
loaded here one by one. Two things in it assume CUDA and are patched below:
the rotary position tables are built in float64, which the Mac GPU lacks.

usage: wan_animate.py --model models/Wan2.2-Animate-2-14B-Distilled-Diffusers \
           --image person.png --video dance.mp4 --prompt "..." --out clip.mp4
"""
import argparse
import os
import time

# First: ltx25 sets the GPU allocator limits before torch is imported, and
# patches group offloading to release GPU memory as each group leaves.
from ltx25 import enable_prefetch, log, to_disk, watchdog

import json

import av
import device
import diffusers
import numpy as np
import torch
import diffusers.models.transformers.transformer_wan_animate_2 as twa
from diffusers import AutoencoderKLWan, ClassifierFreeGuidance, SchedulerMixin, WanAnimate2Transformer3DModel
from diffusers.utils import encode_video
from PIL import Image
from transformers import AutoTokenizer, CLIPVisionModel, UMT5EncoderModel


def rope_params(max_seq_len, dim, theta=10000, offset=0):
    """twa.rope_params in float32 (complex64): MPS has no float64."""
    pos = (torch.arange(max_seq_len) + offset).to(torch.float32)
    freqs = torch.outer(pos, 1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float32).div(dim)))
    return torch.polar(torch.ones_like(freqs), freqs)


def rope_apply(x, grid_sizes, freqs, time_stride=1):
    """twa.rope_apply in float32."""
    n, c = x.size(2), x.size(3) // 2
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float32).reshape(seq_len, n, -1, 2))
        freqs_i = torch.cat(
            [
                freqs[0][: f * time_stride : time_stride].view(f, 1, 1, -1).expand(f, h, w, -1),
                freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
            ],
            dim=-1,
        ).reshape(seq_len, 1, -1)
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        output.append(torch.cat([x_i, x[i, seq_len:]]))
    return torch.stack(output).float()


_dispatch = twa.dispatch_attention_fn
_dense_masks = {}
SCORE_BYTES = 0.7e9  # attention scores built at once; fewer heads per chunk as the clip grows


def dispatch_attention_fn(query, key, value, attn_mask=None, backend=None, **kw):
    """Every attention call of the model, a few heads at a time.

    The generation pass asks for flex attention with a block mask. Off CUDA
    that falls back to a dense implementation that builds the score matrix for
    all 40 heads at once, in several copies: 8.5 GB at 224x400x17, out of
    memory. Here the same mask is a plain boolean matrix. The other calls
    (the driving-video pass, cross-attention) have no mask and are chunked the
    same way, which is what lets 480x832 fit."""
    flex = backend == twa.AttentionBackendName.FLEX
    if not flex and attn_mask is not None:
        return _dispatch(query, key, value, attn_mask=attn_mask, backend=backend, **kw)
    q_len, kv_len, heads = query.shape[1], key.shape[1], query.shape[2]
    step, rows = attention_chunks(q_len, kv_len, query.element_size())
    kv_idx = torch.arange(kv_len, device=query.device).view(1, -1)

    def mask_rows(start, stop):
        m = attn_mask.mask_mod(0, 0, torch.arange(start, stop, device=query.device).view(-1, 1), kv_idx)
        m[~m.any(dim=1), 0] = True  # padded query rows: attend somewhere, the caller drops them
        return m

    mask = None
    if flex and rows == q_len:  # small enough to keep whole, and it is the same for every layer and step
        # One mask, for the mask object it was built from. This was a dict keyed by id(attn_mask):
        # every new mask object added a dense copy that was never dropped (22 GB by the second
        # segment on a 24 GB card), and an id reused after its object died would have returned
        # the mask of a different one.
        if _dense_masks.get("for") is not attn_mask:
            _dense_masks.clear()
            _dense_masks.update({"for": attn_mask, "mask": mask_rows(0, q_len)})
        mask = _dense_masks["mask"]
    out = torch.empty(*query.shape[:3], value.shape[-1], dtype=value.dtype, device=query.device)
    for r in range(0, q_len, rows):
        some = slice(r, r + rows)
        part_mask = mask_rows(r, min(r + rows, q_len)) if flex and mask is None else mask
        for h in range(0, heads, step):
            part = slice(h, h + step)
            out[:, some, part] = torch.nn.functional.scaled_dot_product_attention(
                query[:, some, part].transpose(1, 2), key[:, :, part].transpose(1, 2),
                value[:, :, part].transpose(1, 2), attn_mask=part_mask).transpose(1, 2)
    return out


def attention_chunks(q_len, kv_len, element_size, budget=None):
    """(heads at a time, query rows at a time) that keep one block of attention
    scores under the budget. Up to about 480p x 17 frames a few heads over all
    the rows fit. Past that even one head does not (720x1280 x 81 frames is
    75,600 rows against twice as many keys: 23 GB for one head), so the rows
    are taken in slices too."""
    budget = SCORE_BYTES if budget is None else budget
    per_head = q_len * kv_len * element_size
    if per_head <= budget:
        return max(1, min(8, int(budget / per_head))), q_len
    return 1, max(1, int(budget / (kv_len * element_size)))


def kv_cache_to_disk(folder):
    """Keep the driving video's per-layer keys and values in files, not on the
    GPU. The driving-video pass writes one file per layer; each denoising pass
    reads a layer's file when it reaches that layer and lets it go afterwards.
    At 480x832x17 the cache is 6.4 GB, more than the GPU can spare."""
    os.makedirs(folder, exist_ok=True)
    cls = twa.WanAnimate2KVLayerCache

    def path(self):
        return os.path.join(folder, f"kv_{os.getpid()}_{id(self):x}.bin")

    # Plain bytes, key then value. This was safetensors' save_file, and at
    # 464x832 every file written left its 150 MB behind in the process: 6 GB
    # by the end of the driving-video pass, measured with `footprint`, against
    # none when the same tensors were copied to the CPU and not written. Why
    # is not known; the same calls outside a run do not do it.
    staging = {}  # (which, shape, dtype) -> one CPU tensor, reused for every layer and pass

    def stage(which, shape, dtype):
        k = (which, tuple(shape), dtype)
        if k not in staging:
            staging[k] = torch.empty(shape, dtype=dtype)
        return staging[k]

    def store(self, key, value):
        with open(path(self), "wb") as f:
            for which, t in (("key", key), ("value", value)):
                buf = stage(which, t.shape, t.dtype)
                buf.copy_(t)
                f.write(memoryview(buf.view(torch.uint8).numpy()))
        self.layout = [(which, t.shape, t.dtype) for which, t in (("key", key), ("value", value))]
        self.key = self.value = True  # marker only: the tensors are in the file
        self.device = key.device

    def get(self):
        if self.key is None:
            raise RuntimeError("The KV cache is empty. Run the reference pass before the generation pass.")
        out = []
        with open(path(self), "rb") as f:
            for which, shape, dtype in self.layout:
                buf = stage(which, shape, dtype)
                f.readinto(memoryview(buf.view(torch.uint8).numpy()))
                out.append(buf.to(self.device))
        return tuple(out)

    def clear(self):
        if self.key is not None and os.path.exists(path(self)):
            os.remove(path(self))
        self.key = self.value = None

    cls.store, cls.get, cls.clear = store, get, clear


twa.rope_params = rope_params
twa.rope_apply = rope_apply
twa.dispatch_attention_fn = dispatch_attention_fn


BLOCKS = ("WanAnimate2DistilledBlocks", "WanAnimate2Blocks")   # distilled; full (guided, 40 steps)
DISTILLED = (BLOCKS[0], "FlowMatchEulerDiscreteScheduler")


def recipe(folder):
    """(blocks class name, scheduler class name) the model folder asks for.

    The distilled and the full model are the same transformer class in the
    same folder layout; what differs is the pipeline around it, and
    modular_model_index.json names that. A folder without the file is taken
    to be the distilled model, the only one this script once knew."""
    try:
        with open(os.path.join(folder, "modular_model_index.json")) as f:
            index = json.load(f)
    except FileNotFoundError:
        return DISTILLED
    blocks = index.get("_blocks_class_name")
    entry = index.get("scheduler")
    scheduler = entry[1] if isinstance(entry, list) and len(entry) > 1 else None
    if blocks not in BLOCKS:
        raise SystemExit(f"{folder}: modular_model_index.json names the pipeline blocks {blocks!r}; "
                         f"this script runs {' and '.join(BLOCKS)}")
    cls = getattr(diffusers, scheduler, None) if isinstance(scheduler, str) else None
    if not (isinstance(cls, type) and issubclass(cls, SchedulerMixin)):
        raise SystemExit(f"{folder}: modular_model_index.json names the scheduler {scheduler!r}, "
                         f"which is not a scheduler in diffusers {diffusers.__version__}")
    return blocks, scheduler


def pass_label(n, steps, per_step):
    """What transformer pass n of a segment is (n from 0): the driving-video
    pass first, then per_step passes for each denoising step."""
    if n == 0:
        return "driving video"
    step, branch = divmod(n - 1, per_step)
    which = "" if per_step == 1 else ", with the prompt" if branch == 0 else ", without it"
    return f"denoise step {step + 1}/{steps}{which}"


def keep_inputs_off_gpu(pipe):
    """At 720x1280 the first transformer block ran out of memory with 7.9 GB
    already held before it started. Two things in that had no need to be
    there while the transformer runs:

    - the driving video as pixels, every frame of the clip at once (2.1 GB
      for 190 frames). It stays in ordinary memory; each segment's slice goes
      to the GPU when the VAE encodes it.
    - the CLIP image encoder (1.2 GB), used once at the start. It goes to the
      GPU for each call and back afterwards."""
    from diffusers.modular_pipelines.wan_animate_2 import encoders

    step = encoders.WanAnimate2ProcessVideosInputStep
    if not getattr(step, "_lsh_cpu", False):
        run = step.__call__

        def call(self, components, state):
            components, state = run(self, components, state)
            state.set("driving_video_pixels", state.get("driving_video_pixels").cpu())
            device.empty_cache()
            return components, state

        step.__call__, step._lsh_cpu = call, True
        clip = encoders.clip_visual_encode
        encoders.clip_visual_encode = lambda enc, t, device, dtype: clip(enc, t.to(device), device, dtype)

    encode = pipe.vae.encode

    def encode_on_gpu(x, *args, **kw):
        t = time.perf_counter()
        out = encode(x.to(device.NAME), *args, **kw)
        log(f"VAE encoded {tuple(x.shape)} in {time.perf_counter() - t:.0f} s")
        return out

    pipe.vae.encode = encode_on_gpu

    def leave(module, args, output):
        module.to("cpu")
        device.empty_cache()

    pipe.image_encoder.register_forward_pre_hook(lambda module, args: module.to(device.NAME) and None)
    pipe.image_encoder.register_forward_hook(leave)


def save_each_segment(out):
    """The pipeline hands back nothing until the last segment is decoded, so a
    run that dies in hour five has lost everything. Write each segment's
    frames as it is decoded: <out>.seg00.npz, ... as the VAE gave them,
    [3, frames, height, width] in -1..1 (before the final crop to the image's
    shape). Segments after the first leave out the frame they share with the
    one before, so the files concatenate along frames."""
    from diffusers.modular_pipelines.wan_animate_2 import denoise

    step = denoise.WanAnimate2SegmentDecodeStep
    run = getattr(step, "_lsh_run", step.__call__)

    def call(self, components, block_state, k):
        components, block_state = run(self, components, block_state, k)
        frames = block_state.segment_frames[-1][0].float().numpy().astype(np.float16)
        np.savez(f"{out}.seg{k:02d}.npz", video=frames)
        log(f"segment {k + 1} decoded and saved ({frames.shape[1]} frames)")
        return components, block_state

    step.__call__, step._lsh_run = call, run


def driving_frames(path):
    """Every frame of the driving video, as images. A video file, or an .npz
    holding `video`: [frames, height, width, 3], 0-255, which is how the
    ComfyUI node hands over frames without encoding them."""
    if path.endswith(".npz"):
        video = np.load(path)["video"]
        if video.ndim != 4 or video.shape[-1] != 3 or video.dtype != np.uint8:
            raise SystemExit(f"{path}: video must be uint8 [frames, height, width, 3]; "
                             f"it is {video.dtype} {list(video.shape)}")
        return [Image.fromarray(f) for f in video]
    with av.open(path) as container:  # PyAV: diffusers' load_video wants imageio
        return [f.to_image() for f in container.decode(video=0)]


def segments(frames, segment_frames):
    """How many segments the pipeline makes of a clip: each after the first
    starts on the last frame of the one before, so adds one frame fewer."""
    return max(1, -(-(frames - 1) // (segment_frames - 1)))


def main():
    global SCORE_BYTES
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="a Wan2.2-Animate-2-14B folder, distilled or full; its modular_model_index.json says which")
    ap.add_argument("--offload-dir", help="default: <model>-offload")
    ap.add_argument("--image", required=True, help="the character to animate")
    ap.add_argument("--video", required=True,
                    help="driving video: a person moving. A video file, or an .npz of frames (see driving_frames)")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", default="wan-animate.mp4")
    ap.add_argument("--width", type=int, default=240, help="with --height, the target area; the shape follows --image")
    ap.add_argument("--height", type=int, default=416)
    ap.add_argument("--frames", type=int, default=17,
                    help="driving frames to use; 0 = all the video gives after --start and --stride")
    ap.add_argument("--segment-frames", type=int, default=17,
                    help="frames generated at a time, 4k+1. A longer clip is made segment by segment, each "
                         "starting from the last frame of the one before; memory follows this, not --frames")
    ap.add_argument("--stride", type=int, default=1, help="take every Nth driving frame")
    ap.add_argument("--start", type=int, default=0, help="first driving frame")
    ap.add_argument("--fps", type=int, default=24, help="frame rate of the output file")
    ap.add_argument("--steps", type=int, help="denoising steps (default: the model's own, 10 distilled, 40 full)")
    ap.add_argument("--guidance", type=float,
                    help="guidance scale (default: the model's own, 1 distilled = off, 3 full). Above 1 "
                         "every step is two transformer passes")
    ap.add_argument("--negative-prompt", help="what to steer away from; only used with guidance above 1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-swap-gb", type=float, default=6.0)
    ap.add_argument("--prefetch", type=int, default=0, metavar="N",
                    help="read the files of the next N transformer blocks while the current one "
                         "computes (they wait in the system file cache, ~0.7 GB each); 0 = off")
    ap.add_argument("--attention-mb", type=float, default=SCORE_BYTES / 1e6,
                    help="size of one block of attention scores; attention is done a few heads, and at "
                         "large sizes a slice of rows, at a time to stay under it")
    ap.add_argument("--kv-on-disk", action="store_true",
                    help="keep the driving video's key/value cache in files instead of on the GPU; "
                         "needed above roughly 320x576")
    a = ap.parse_args()
    off = a.offload_dir or a.model.rstrip("/") + "-offload"
    SCORE_BYTES = a.attention_mb * 1e6
    blocks_name, scheduler_name = recipe(a.model)
    if a.steps is not None and a.steps < 1:
        raise SystemExit("--steps must be at least 1")
    watchdog(a.max_swap_gb)
    enable_prefetch(a.prefetch)
    if a.kv_on_disk:
        kv_cache_to_disk(os.path.join(off, "kv_cache"))

    if a.segment_frames < 5 or a.segment_frames % 4 != 1:
        raise SystemExit("--segment-frames must be 4k+1 and at least 5")
    driving = driving_frames(a.video)[a.start::a.stride]
    if len(driving) < max(a.frames, 2):
        raise SystemExit(f"driving video gives only {len(driving)} frames at --start {a.start} --stride {a.stride}")
    driving = driving[:a.frames or None]
    n_segments = segments(len(driving), a.segment_frames)
    image = Image.open(a.image).convert("RGB")

    log("loading (weights are mmapped, not read)")
    sub = lambda cls, name, **kw: cls.from_pretrained(a.model, subfolder=name, **kw)
    bf16 = {"torch_dtype": torch.bfloat16}
    transformer = sub(WanAnimate2Transformer3DModel, "transformer", **bf16)
    text_encoder = sub(UMT5EncoderModel, "text_encoder", **bf16)
    blocks = getattr(diffusers, blocks_name)()
    pipe = blocks.init_pipeline()
    pipe.update_components(
        transformer=transformer, text_encoder=text_encoder,
        tokenizer=sub(AutoTokenizer, "tokenizer"),
        image_encoder=sub(CLIPVisionModel, "image_encoder", **bf16),
        vae=sub(AutoencoderKLWan, "vae", torch_dtype=torch.float32),
        scheduler=sub(getattr(diffusers, scheduler_name), "scheduler"),
    )
    if a.guidance is not None:
        pipe.update_components(guider=ClassifierFreeGuidance(guidance_scale=a.guidance))
    missing = [n for n, c in pipe.components.items() if c is None]
    if missing:
        raise SystemExit(f"pipeline components not set: {missing}")
    steps = a.steps or next(i.default for i in blocks.inputs if i.name == "num_inference_steps")
    per_step = pipe.guider.num_conditions  # 2 with guidance: with the prompt, then without
    log(f"loaded ({blocks_name}, {scheduler_name}, guidance {pipe.guider.guidance_scale:g}); "
        "splitting big components into on-disk groups")
    to_disk(text_encoder, os.path.join(off, "text_encoder"), "leaf_level")
    to_disk(transformer, os.path.join(off, "transformer"), "block_level")
    log("transformer: groups on disk")
    pipe.vae.to(device.NAME)
    pipe.vae.enable_tiling()
    keep_inputs_off_gpu(pipe)
    save_each_segment(a.out)

    passes = [0]
    block_list = getattr(transformer, "blocks", None) or []

    def on_block(i):
        def hook(module, args, output):
            if passes[0] == 0 and (i < 3 or (i + 1) % 5 == 0):  # the first pass only: how long is a block?
                log(f"first pass: block {i + 1}/{len(block_list)} done")
        return hook

    for i, block in enumerate(block_list):
        block.register_forward_hook(on_block(i))
    total = 1 + steps * per_step  # per segment: the driving-video pass, then the denoising passes

    def on_pass(module, args, output):
        passes[0] += 1
        seg, n = divmod(passes[0] - 1, total)
        log(f"segment {seg + 1}/{n_segments}: transformer pass {n + 1}/{total} done "
            f"({pass_label(n, steps, per_step)})")

    transformer.register_forward_hook(on_pass)

    log(f"generating ({len(driving)} driving frames in {n_segments} segment(s) of {a.segment_frames}, {steps} steps, "
        f"{total} transformer passes per segment)")
    frames = pipe(
        image=image, driving_video=driving, prompt=a.prompt,
        **({"negative_prompt": a.negative_prompt} if a.negative_prompt else {}),
        height=a.height, width=a.width, segment_frame_length=a.segment_frames,
        num_inference_steps=steps, generator=torch.Generator("cpu").manual_seed(a.seed),
        output_type="np", output="videos",
    )[0]
    log(f"decoded {frames.shape}; writing video")
    np.savez(a.out + ".npz", video=frames)  # raw frames first, so an encoder problem cannot cost the run
    np.savez(a.out + ".driving.npz", video=np.stack([np.asarray(f) for f in driving]))
    # the output is cropped back to the image's shape, which can leave an odd side; x264 needs even ones
    encode_video(frames[:, : frames.shape[1] // 2 * 2, : frames.shape[2] // 2 * 2], fps=a.fps, output_path=a.out)
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
