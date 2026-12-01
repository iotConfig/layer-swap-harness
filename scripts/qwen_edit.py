"""Edit images with Qwen-Image-Edit-2511 on a machine with far less memory than the model.

One to three input images and an instruction ("put the cat from picture 1 on
the sofa in picture 2") give one new image. The repo (Qwen/Qwen-Image-Edit-2511,
57.7 GB, Apache-2.0, not gated) holds a 40.9 GB transformer of 60 blocks, a
16.6 GB Qwen2.5-VL text encoder that reads the images as well as the prompt,
and a 0.25 GB VAE, all bfloat16. Both big components are split into groups on
disk:

- the transformer one block (0.68 GB) at a time, by generic.py's placement:
  the same groups and files as ltx25.py and wan.py, so --prefetch reads the
  next blocks ahead;
- the text encoder one decoder layer at a time. Its vision tower, embeddings
  and output head (about 3.4 GB) stay loaded while the prompt is encoded and
  are freed when the transformer starts (text_encoder_to_disk says why this
  one is not left to generic.py).

Everything loads in the dtype its files are stored in. A cast would copy the
weights into RAM, and the pipeline itself hands the VAE images in the
transformer's dtype, so a VAE in another precision would not even run.

The defaults are the model card's: 40 steps, true CFG 4 with a one-space
negative prompt, i.e. two transformer passes per step. --true-cfg 1 drops the
negative pass and halves the work.

The pipeline encodes every input image at about one megapixel
(--reference-pixels) whatever the output size, and each becomes as many
transformer tokens as the output does at that size: two inputs at 1024x1024
mean three times the tokens of the output alone. Lowering it is the main way to
fit a smaller machine. The output follows the last image's shape at about one
megapixel unless --width and --height are given.

usage: qwen_edit.py --model models/Qwen-Image-Edit-2511 --image in.png [--image other.png] --prompt "..." --out edited.png
"""
import argparse
import json
import os

# First: ltx25 sets the GPU allocator limits before torch is imported, and
# patches group offloading to release GPU memory as each group leaves.
from ltx25 import PREFETCH_STATS, enable_prefetch, log, to_disk, watchdog

import device
import generic
import torch

STEPS = 40          # the model card's
TRUE_CFG = 4.0      # the model card's
NEGATIVE = " "      # the model card's. Any negative prompt, even an empty one, turns true CFG on.
MULTIPLE = 16       # the VAE's 8x times the transformer's 2x2 patches; the pipeline floors to this


def call_settings(steps=None, true_cfg=None, negative_prompt=None, width=None, height=None):
    """(the pipeline arguments the options set, transformer passes per step).

    None means the model card's value. A negative prompt is only passed when
    true CFG is on: the pipeline warns about one it would ignore, and without
    one it would run unguided whatever true_cfg_scale says."""
    steps = STEPS if steps is None else steps
    true_cfg = TRUE_CFG if true_cfg is None else true_cfg
    if steps < 1:
        raise SystemExit("--steps must be at least 1")
    if (width is None) != (height is None):
        raise SystemExit("--width and --height go together; leave both out to follow the last image's shape")
    for name, v in (("--width", width), ("--height", height)):
        if v is not None and (v < MULTIPLE or v % MULTIPLE):
            raise SystemExit(f"{name} must be a multiple of {MULTIPLE}; got {v}")
    kw = {"num_inference_steps": steps, "true_cfg_scale": true_cfg}
    if true_cfg > 1:
        kw["negative_prompt"] = NEGATIVE if negative_prompt is None else negative_prompt
    if width is not None:
        kw.update(width=width, height=height)
    return kw, 2 if true_cfg > 1 else 1


def folder_recipe(model):
    """The steps and true CFG a model folder asks for in its layer_swap.json (written by
    fuse_lora.py for a distilled LoRA such as Lightning), or {} if it has none."""
    try:
        with open(os.path.join(model, "layer_swap.json")) as f:
            recipe = json.load(f)
    except FileNotFoundError:
        return {}
    out = {k: recipe[k] for k in ("steps", "true_cfg") if k in recipe}
    if recipe.get("loras"):
        out["loras"] = [lora["file"] for lora in recipe["loras"]]
    return out


def set_reference_pixels(n):
    """The area every input image is encoded at. The pipeline reads it from a
    module constant on each call, so that is where it goes. Returns the old value."""
    import diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus as edit_plus
    if n < 64 * 64:
        raise SystemExit(f"--reference-pixels must be at least {64 * 64} (64x64); got {n}")
    old, edit_plus.VAE_IMAGE_SIZE = edit_plus.VAE_IMAGE_SIZE, n
    return old


def text_encoder_to_disk(te, folder, big_gb, plan):
    """Qwen2.5-VL's decoder layers on disk, one at a time; the rest whole on the GPU.

    Not generic.place, for two reasons. The 7B's decoder layers are 79% of it,
    under generic's 80% bar, so it would swap one leaf layer at a time:
    hundreds of small reads per prompt. And where it does find them (under
    model.language_model, as on a test model of a slightly different shape),
    diffusers puts what lies beside them - the embedding table among it - in a
    group that loads when the language model's forward runs. Qwen2_5_VLModel
    looks the prompt up in that table itself, before it calls the language
    model, so the table is still on disk at that moment: "Passed CPU tensor to
    MPS op" on a GPU, an emptied table on a CPU. So only the layers are handed
    to group offloading, through a holder that has nothing else in it. Returns
    the modules kept loaded (vision tower, embeddings, final norm, output
    head), or None if the whole encoder fits under big_gb."""
    size = generic.param_bytes(te) / generic.GB
    if size <= big_gb:
        generic.place("text_encoder", te, folder, big_gb, plan)
        return None
    layers = te.model.language_model.layers
    kept = _beside(te, layers)
    kept_gb = sum(generic.param_bytes(m) for m in kept) / generic.GB
    log(f"  {'text_encoder':22} {size:6.2f} GB {str(next(te.parameters()).dtype).replace('torch.', ''):9} -> "
        f"disk, one decoder layer at a time ({len(layers)}); {kept_gb:.2f} GB beside them (vision tower, "
        f"embeddings, output head) loaded while the prompt is encoded")
    if plan:
        return kept
    for m in kept:
        m.to(device.NAME)
    holder = torch.nn.Module()
    holder.layers = layers  # the same module objects: the hooks land on the layers the model calls
    to_disk(holder, os.path.join(folder, "text_encoder"), "block_level")
    return kept


def _beside(root, inner):
    """The largest submodules of root that do not contain `inner` (nor are it), plus root itself
    if it holds parameters or buffers of its own, so that together with inner they cover root."""
    out = []
    if next(root.parameters(recurse=False), None) is not None or next(root.buffers(recurse=False), None) is not None:
        raise SystemExit(f"{type(root).__name__} holds weights of its own beside its submodules; "
                         "qwen_edit.py does not know where to put them")
    for child in root.children():
        if child is inner:
            continue
        if any(m is inner for m in child.modules()):
            out += _beside(child, inner)
        else:
            out.append(child)
    return out


def release_after_encoding(pipe, kept):
    """What the text encoder kept loaded is only needed for the prompt: free it
    when the transformer first runs, so denoising has that memory back."""
    def free(module, args):
        handle.remove()
        gb = sum(generic.param_bytes(m) for m in kept) / generic.GB
        for m in kept:
            m.to("meta")
        device.empty_cache()
        log(f"prompt encoded; {gb:.2f} GB of the text encoder released")
    handle = pipe.transformer.register_forward_pre_hook(free)


def load(model, off, big_gb, plan, groups="auto"):
    """The pipeline with every component where it goes: generic.place's
    placement, except for the text encoder (text_encoder_to_disk says why)."""
    from diffusers import QwenImageEditPlusPipeline

    with open(os.path.join(model, "model_index.json")) as f:
        cls = json.load(f).get("_class_name")
    if cls != "QwenImageEditPlusPipeline":
        raise SystemExit(f"{model} holds {cls}, not QwenImageEditPlusPipeline (Qwen-Image-Edit-2509 or 2511)")
    dtypes = {"default": torch.bfloat16}
    for name in ("transformer", "text_encoder", "vae"):
        dtypes[name] = generic.stored_dtype(os.path.join(model, name)) or torch.bfloat16
    log("loading QwenImageEditPlusPipeline (weights are mmapped, not read)")
    pipe = QwenImageEditPlusPipeline.from_pretrained(model, dtype=dtypes)
    log("loaded; components:")
    kept = text_encoder_to_disk(pipe.text_encoder, off, big_gb, plan)
    generic.place("transformer", pipe.transformer, off, big_gb, plan, groups)
    generic.place("vae", pipe.vae, off, float("inf"), plan)  # 0.25 GB: always whole
    if not plan:
        pipe.vae.enable_tiling()
        if kept:
            release_after_encoding(pipe, kept)
    return pipe


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a Qwen-Image-Edit-2511 (or 2509) diffusers folder")
    ap.add_argument("--offload-dir", help="default: <model>-offload")
    ap.add_argument("--image", action="append", required=True,
                    help="an input image; give it up to three times. The prompt calls them picture 1, 2, 3")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative-prompt", help=f"default {NEGATIVE!r}, the model card's; only used with true CFG")
    ap.add_argument("--out", default="edited.png", help="several images (--count) are <out>-0.png, -1.png, ...")
    ap.add_argument("--steps", type=int, help=f"default: the folder's layer_swap.json, else {STEPS}")
    ap.add_argument("--true-cfg", type=float, help=f"default: the folder's layer_swap.json, else {TRUE_CFG:g}; "
                    "1 turns the negative pass off and halves the work")
    ap.add_argument("--width", type=int, help=f"multiple of {MULTIPLE}, with --height. Default: the last "
                    "image's shape at about one megapixel")
    ap.add_argument("--height", type=int)
    ap.add_argument("--reference-pixels", type=int, default=1024 * 1024,
                    help="area each input image is encoded at; the pipeline's own is 1024*1024. Less is fewer "
                         "transformer tokens per input image")
    ap.add_argument("--count", type=int, default=1, help="images to make from the one prompt")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--plan", action="store_true", help="load, print where each component would go, and stop")
    ap.add_argument("--big-gb", type=float, default=1.5, help="components above this go to disk")
    ap.add_argument("--max-swap-gb", type=float, default=6.0)
    ap.add_argument("--prefetch", type=int, default=0, metavar="N",
                    help="read the files of the next N transformer blocks while the current one computes")
    a = ap.parse_args(argv)
    if len(a.image) > 3:
        raise SystemExit(f"Qwen-Image-Edit takes one to three images; got {len(a.image)}")
    if a.count < 1:
        raise SystemExit("--count must be at least 1")
    recipe = folder_recipe(a.model)
    kw, passes = call_settings(a.steps if a.steps is not None else recipe.get("steps"),
                               a.true_cfg if a.true_cfg is not None else recipe.get("true_cfg"),
                               a.negative_prompt, a.width, a.height)
    if recipe:
        log(f"the folder's recipe (layer_swap.json): {json.dumps(recipe)}; options given override it")
    for path in a.image:
        if not os.path.isfile(path):
            raise SystemExit(f"no image at {path}")
    set_reference_pixels(a.reference_pixels)
    off = a.offload_dir or a.model.rstrip("/") + "-offload"
    watchdog(a.max_swap_gb)
    enable_prefetch(a.prefetch)

    pipe = load(a.model, off, a.big_gb, a.plan)
    if a.plan:
        return None
    from PIL import Image
    images = [Image.open(p).convert("RGB") for p in a.image]

    def on_step(p, i, t, state):
        log(f"denoise step {i + 1}/{p.scheduler.timesteps.shape[0]} done ({passes} transformer "
            f"pass{'es' if passes > 1 else ''} each)")
        if a.prefetch:
            log("read-ahead so far: {ready} blocks ready, {late} still being read, {missed} not started; "
                "{read} files read".format(**PREFETCH_STATS))
        return state

    log(f"generating from {len(images)} image{'s' if len(images) > 1 else ''} "
        f"({', '.join('x'.join(map(str, im.size)) for im in images)}): {kw['num_inference_steps']} steps, "
        f"true CFG {kw['true_cfg_scale']:g}, {kw['num_inference_steps'] * passes} transformer passes; "
        f"inputs encoded at {a.reference_pixels} pixels each")
    out = pipe(image=images, prompt=a.prompt, num_images_per_prompt=a.count,
               generator=torch.Generator("cpu").manual_seed(a.seed), output_type="pil",
               callback_on_step_end=on_step, **kw).images
    paths = generic.output_paths(a.out, len(out), ".png")
    for image, path in zip(out, paths):
        image.save(path)
        log(f"wrote {path} ({image.size[0]}x{image.size[1]})")
    device.empty_cache()
    return paths


if __name__ == "__main__":
    main()
