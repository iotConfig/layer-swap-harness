"""Run a model that nothing here was written for.

A diffusers pipeline folder (model_index.json) is loaded with
DiffusionPipeline, a language model folder (config.json) with transformers'
AutoModelForCausalLM. Nothing in this file names a model. What it does for
any of them:

- loads every component in the dtype its files are stored in, read from the
  safetensors headers. A cast at load would copy the weights into RAM; left
  alone they stay memory-mapped.
- puts every component above --big-gb on disk as offload groups, one group on
  the GPU at a time. It looks for the lists of blocks that hold most of the
  component, directly under it (a diffusion transformer) or further down (a
  language model's model.layers), and swaps one block at a time; whatever
  lies outside those lists stays loaded while the component runs. Where it
  finds no such lists it swaps per leaf layer, which fails on a model that
  reads a layer's weight without calling the layer. --groups overrides.
  Components below --big-gb go to the GPU whole.
- builds the pipeline call from the options given, and refuses an option the
  pipeline's own signature does not have, listing the ones it does.

It is the fallback, not the fast path, and it cannot know a model's quirks:
the right step count or guidance, a component that needs another precision,
arithmetic Apple's GPU lacks. ltx25.py, wan.py and wan_animate.py exist
because each of those models needed such fixes. --plan loads the model
(memory-mapped, nothing read) and prints what would go where, then stops.

usage: generic.py --model FOLDER --prompt "..." [--plan] [--steps N] [--width W --height H --frames F]
       generic.py --model FOLDER --prompt "..." [--max-new-tokens N]        (a language model)
       --arg name=value passes anything else to the pipeline call; the value is read as JSON if it parses.
"""
import argparse
import inspect
import itertools
import json
import os
import struct

# First: ltx25 sets the GPU allocator limits before torch is imported, and
# patches group offloading to release GPU memory as each group leaves.
from ltx25 import GB, enable_prefetch, log, merge_tied_modules, to_disk, watchdog

import device
import numpy as np
import torch
from diffusers.hooks import apply_group_offloading

DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
BLOCK_SHARE = 0.8  # per-block groups only if the lists of blocks hold this much of the component
LISTS = (torch.nn.ModuleList, torch.nn.Sequential)


def stored_dtype(folder):
    """The dtype holding the most bytes in a folder's safetensors files, read
    from the headers alone. None if there are none or it is not a float type
    torch can run."""
    sizes = {}
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return None
    for name in names:
        if not name.endswith(".safetensors"):
            continue
        with open(os.path.join(folder, name), "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
        for key, v in header.items():
            if key != "__metadata__":
                sizes[v["dtype"]] = sizes.get(v["dtype"], 0) + v["data_offsets"][1] - v["data_offsets"][0]
    return DTYPES.get(max(sizes, key=sizes.get)) if sizes else None


def param_bytes(module):
    return sum(p.numel() * p.element_size() for p in module.parameters())


def offload_plan(module):
    """How a component too big for the GPU is split: (kind, path, bytes outside).

    Walks down from the component looking for the lists of blocks that hold
    most of it. ("block_level", [], n): they are directly under it. With a
    path, e.g. ["model"], they are under that chain of children, each of which
    holds most of its parent. n is what lies outside the lists and so stays on
    the GPU while the component runs. ("leaf_level", [], 0): no such lists."""
    total = param_bytes(module)
    path, at = [], module
    while total:
        children = list(at.named_children())
        in_lists = sum(param_bytes(c) for _, c in children if isinstance(c, LISTS))
        if in_lists / total >= BLOCK_SHARE:
            return "block_level", path, total - in_lists
        name, child = max(children, key=lambda nc: param_bytes(nc[1]), default=(None, None))
        if child is None or param_bytes(child) / total < BLOCK_SHARE:
            break
        path.append(name)
        at = child
    return "leaf_level", [], 0


def untie_shared(root):
    """Give every module its own copy of a weight it shares with another.

    A group writes its weights to disk and empties them; a second group sharing
    one of those weights then writes the emptied tensor, and its file of zeros
    is what the forward pass loads - no error anywhere. Per leaf, to_disk's
    merge_tied_modules joins two modules of one type that share all their
    weights (umT5's two embedding tables). This covers the rest: a language
    model's input embedding and output projection are an Embedding and a Linear
    on one matrix, and they land in different groups whichever way the model is
    split. The copy costs that matrix once more on disk, and in RAM until its
    group is written. Returns the bytes copied."""
    seen, copied = set(), 0
    for m in root.modules():
        for key, p in list(m._parameters.items()):
            if p is None:
                continue
            if id(p) in seen:
                m._parameters[key] = torch.nn.Parameter(p.detach().clone(), requires_grad=False)
                copied += p.numel() * p.element_size()
            else:
                seen.add(id(p))
    return copied


def place(name, module, off, big_gb, plan, groups="auto"):
    """Decide where one component lives, say so, and (unless planning) put it there."""
    size = param_bytes(module) / GB
    by_dtype = {}
    for p in module.parameters():
        by_dtype[p.dtype] = by_dtype.get(p.dtype, 0) + p.numel() * p.element_size()
    dtype = str(max(by_dtype, key=by_dtype.get)).replace("torch.", "") if by_dtype else "-"
    kind, path, outside = offload_plan(module)
    if groups == "leaf":
        kind, path, outside = "leaf_level", [], 0
    where = kind if size > big_gb else "gpu"
    if groups == "block" and where == "leaf_level":  # only a component that is going to disk has to have blocks
        raise SystemExit(f"{name}: --groups block, but no lists of blocks hold {BLOCK_SHARE:.0%} of it")
    if where == "gpu":
        note = "GPU, whole"
    elif where == "leaf_level":
        note = "disk, one leaf layer at a time"
    else:
        note = (f"disk, one block at a time{' (blocks under ' + '.'.join(path) + ')' if path else ''}; "
                f"{outside / GB:.2f} GB outside the blocks stays loaded while it runs")
    log(f"  {name:22} {size:6.2f} GB {dtype:9} -> {note}")
    if plan:
        return where
    if where == "gpu":
        module.to(device.NAME)
        return where
    folder = os.path.join(off, name)
    if where == "leaf_level":
        merge_tied_modules(module)  # first, so only what merging cannot join gets copied
    copied = untie_shared(module)
    if copied:
        log(f"  {name}: {copied / GB:.2f} GB of weights shared between layers copied, one each")
    if where == "leaf_level" or not path:
        to_disk(module, folder, where)  # the same groups, and so the same files, as the tuned scripts
    else:
        apply_group_offloading(module, onload_device=device.DEVICE, offload_type="block_level",
                               num_blocks_per_group=1, block_modules=path,
                               offload_to_disk_path=os.path.join(folder, "nested"))
    return where


def float32_position_tables(modules):
    """Apple's GPU backend has no float64. Some models build rotary position
    tables in float64 behind a `double_precision` switch; turn it off."""
    n = 0
    for root in modules:
        for m in root.modules():
            if getattr(m, "double_precision", False) is True:
                m.double_precision = False
                n += 1
    return n


def parse_extra(pairs):
    out = {}
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise SystemExit(f"--arg wants name=value, got {pair!r}")
        try:
            out[key] = json.loads(value)
        except ValueError:
            out[key] = value
    return out


def call_arguments(parameters, wanted, extra):
    """The keyword arguments for a pipeline call: the options that were given,
    checked against the names the pipeline's own signature accepts."""
    kw = {k: v for k, v in wanted.items() if v is not None}
    kw.update(extra)
    open_ended = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    unknown = [k for k in kw if k not in parameters]
    if unknown and not open_ended:
        accepted = ", ".join(k for k in parameters if k != "self")
        raise SystemExit(f"this pipeline's call has no {', '.join(unknown)}. It accepts: {accepted}")
    return kw


def loggable(kw):
    """The call's arguments as something json.dumps can print: plain values as
    they are, anything else (images, a list of video frames) as a description."""
    def show(v):
        if isinstance(v, (str, int, float, bool)) or v is None:
            return v
        if isinstance(v, (list, tuple)):
            plain = [show(x) for x in v]
            if all(isinstance(x, (int, float, bool)) or x is None for x in v) or len(v) <= 4:
                return plain
            return f"<{len(v)} x {type(v[0]).__name__}>"
        if isinstance(v, dict):
            return {str(k): show(x) for k, x in v.items()}
        size = getattr(v, "size", None)
        return f"<{type(v).__name__}{' ' + 'x'.join(map(str, size)) if isinstance(size, tuple) else ''}>"
    return {k: show(v) for k, v in kw.items()}


def read_video(path, limit):
    import av  # PyAV: diffusers' load_video wants imageio
    with av.open(path) as container:
        # stop decoding at the limit: a minute of 1080p held as images is ~10 GB
        return [f.to_image() for f in itertools.islice(container.decode(video=0), limit or None)]


def output_paths(out, n, ext=None):
    """Where n results go: `out` itself for one, `<stem>-<i><ext>` for several."""
    stem, own = os.path.splitext(out)
    ext = ext or own
    return [stem + ext] if n == 1 else [f"{stem}-{i}{ext}" for i in range(n)]


def even(frames):
    """x264 needs even sides."""
    h, w = frames.shape[1] // 2 * 2, frames.shape[2] // 2 * 2
    return frames[:, :h, :w]


def run_pipeline(a, off):
    from diffusers import DiffusionPipeline
    from diffusers.utils import encode_video
    from PIL import Image, ImageOps

    with open(os.path.join(a.model, "model_index.json")) as f:
        index = json.load(f)
    dtypes = {"default": torch.float32}
    for name, value in index.items():
        if isinstance(value, list):
            dtype = stored_dtype(os.path.join(a.model, name))
            if dtype is not None:
                dtypes[name] = dtype
    log(f"loading {index.get('_class_name')} (weights are mmapped, not read)")
    try:
        pipe = DiffusionPipeline.from_pretrained(a.model, dtype=dtypes)
    except AttributeError as e:
        # diffusers resolves the class by name and has none: nothing generic can stand in for it
        import diffusers
        modular = os.path.exists(os.path.join(a.model, "modular_model_index.json"))
        raise SystemExit(
            f"diffusers {diffusers.__version__} has no pipeline class {index.get('_class_name')} ({e}). "
            + ("The folder has a modular_model_index.json: the model ships as a modular pipeline, which this "
               "runner does not drive (wan_animate.py does that for Animate-2). " if modular else "")
            + "It needs a diffusers that has the class, or a runner of its own.")
    modules = {n: c for n, c in pipe.components.items() if isinstance(c, torch.nn.Module)}
    n = float32_position_tables(modules.values())
    log(f"loaded {type(pipe).__name__}; {n} position tables switched to float32; components:")
    for name, module in modules.items():
        place(name, module, off, a.big_gb, a.plan, a.groups)
        if not a.plan and hasattr(module, "enable_tiling") and "vae" in name:
            module.enable_tiling()
    parameters = inspect.signature(pipe.__call__).parameters
    if a.plan:
        log("the call accepts: " + ", ".join(parameters))
        return

    def fit(path):
        image = Image.open(path).convert("RGB")
        return ImageOps.fit(image, (a.width, a.height), Image.LANCZOS) if a.width and a.height else image

    kw = call_arguments(parameters, {
        "prompt": a.prompt, "negative_prompt": a.negative_prompt,
        "image": fit(a.image) if a.image else None,
        "last_image": fit(a.last_image) if a.last_image else None,
        "video": read_video(a.video, a.frames) if a.video else None,
        "width": a.width, "height": a.height, "num_frames": a.frames,
        "num_inference_steps": a.steps, "guidance_scale": a.guidance,
    }, parse_extra(a.arg))
    shown = loggable(kw)  # before the generator and callback go in
    if "generator" in parameters:
        kw["generator"] = torch.Generator("cpu").manual_seed(a.seed)
    if "output_type" in parameters:
        kw.setdefault("output_type", "np")
    if "callback_on_step_end" in parameters:
        def on_step(p, i, t, state):
            log(f"denoise step {i + 1} done")
            return state
        kw["callback_on_step_end"] = on_step
    log(f"generating: {json.dumps(shown, ensure_ascii=False)}")
    out = pipe(**kw)

    frames, images = getattr(out, "frames", None), getattr(out, "images", None)
    if frames is not None:
        # one file per video the call returned (num_videos_per_prompt, a list of prompts)
        for clip, path in zip(frames, output_paths(a.out, len(frames))):
            video = np.asarray(clip)
            log(f"decoded {video.shape}; writing video")
            np.savez(path + ".npz", video=video)  # raw frames first, so an encoder problem cannot cost the run
            encode_video(even(video), fps=a.fps, output_path=path)
            log(f"wrote {path}")
    elif images is not None:
        for image, path in zip(images, output_paths(a.out, len(images), ".png")):
            if not isinstance(image, Image.Image):
                image = Image.fromarray((np.asarray(image).clip(0, 1) * 255).round().astype("uint8"))
            image.save(path)
            log(f"wrote {path}")
    else:
        raise SystemExit(f"{type(out).__name__} has neither frames nor images; nothing written")


def run_llm(a, off):
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

    dtype = stored_dtype(a.model) or torch.float32
    log("loading (weights are mmapped, not read)")
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).eval()
    log(f"loaded {type(model).__name__}:")
    place("model", model, off, a.big_gb, a.plan, a.groups)
    if a.plan:
        return
    text = a.prompt
    if tok.chat_template and not a.raw:
        text = tok.apply_chat_template([{"role": "user", "content": a.prompt}], tokenize=False,
                                       add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to(device.NAME)
    log(f"generating ({ids['input_ids'].shape[1]} prompt tokens, up to {a.max_new_tokens} new, greedy)")
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=a.max_new_tokens, do_sample=False,
                             streamer=TextStreamer(tok, skip_prompt=True, skip_special_tokens=True))
    new = out[0, ids["input_ids"].shape[1]:]
    log(f"done: {len(new)} new tokens")
    return tok.decode(new, skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a diffusers pipeline folder or a transformers language model folder")
    ap.add_argument("--offload-dir", help="default: <model>-offload")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--plan", action="store_true", help="load, print where each component would go, and stop")
    ap.add_argument("--big-gb", type=float, default=1.5,
                    help="components above this go to disk; the rest go to the GPU whole")
    ap.add_argument("--groups", choices=["auto", "block", "leaf"], default="auto",
                    help="how a component on disk is swapped: one block at a time, one leaf layer at a time, "
                         "or (auto) blocks where the lists of blocks are found")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-swap-gb", type=float, default=6.0)
    ap.add_argument("--prefetch", type=int, default=0, metavar="N",
                    help="read ahead N blocks; only acts on a component that is offloaded block by block")
    g = ap.add_argument_group("pipelines (each is passed only if given; otherwise the pipeline's default applies)")
    g.add_argument("--out", default="out.mp4", help="video file; an image pipeline writes <out without extension>.png")
    g.add_argument("--negative-prompt")
    g.add_argument("--image")
    g.add_argument("--last-image")
    g.add_argument("--video")
    g.add_argument("--width", type=int)
    g.add_argument("--height", type=int)
    g.add_argument("--frames", type=int)
    g.add_argument("--steps", type=int)
    g.add_argument("--guidance", type=float)
    g.add_argument("--fps", type=int, default=16, help="frame rate of the output file")
    g.add_argument("--arg", action="append", metavar="NAME=VALUE", help="any other argument of the pipeline call")
    g = ap.add_argument_group("language models")
    g.add_argument("--max-new-tokens", type=int, default=64)
    g.add_argument("--raw", action="store_true", help="do not wrap the prompt in the model's chat template")
    a = ap.parse_args()
    off = a.offload_dir or a.model.rstrip("/") + "-offload"
    watchdog(a.max_swap_gb)
    enable_prefetch(a.prefetch)
    if os.path.exists(os.path.join(a.model, "model_index.json")):
        run_pipeline(a, off)
    elif os.path.exists(os.path.join(a.model, "config.json")):
        run_llm(a, off)
    else:
        raise SystemExit(f"{a.model} has neither model_index.json nor config.json")


if __name__ == "__main__":
    main()
