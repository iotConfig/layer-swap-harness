"""Generate a Wan 2.2 A14B clip on a Mac with far less RAM than the model.

Text to video, image to video, image + text, first + last image. Which one
runs follows from the model folder (T2V or I2V repo) and from --image.

Each A14B repo has two 14B transformers (a high-noise one for the early steps
and a low-noise one for the rest), 28.6 GB each as bfloat16, plus an 11 GB
umT5 text encoder. All three are split into groups on disk, one transformer
block on the GPU at a time, exactly as in ltx25.py, whose machinery this
reuses. Point --model at the bfloat16 copy made by to_bf16.py: the official
float32 files would be cast, and so copied into RAM, at load.

The official recipe is 40 steps with classifier-free guidance, i.e. 80 passes
over a 28.6 GB transformer. --steps and --guidance 1 (one pass per step, no
negative prompt) trade quality for time.

usage: wan.py --model models/Wan2.2-T2V-A14B-bf16 --prompt "..." --out clip.mp4
"""
import argparse
import json
import os

# First: ltx25 sets the GPU allocator limits before torch is imported, and
# patches group offloading to release GPU memory as each group leaves.
from ltx25 import GB, ON_GPU, PINNED, PREFETCH_STATS, enable_prefetch, log, release_pinned, to_disk, watchdog

import device
import numpy as np
import torch
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline
from diffusers.utils import encode_video
from PIL import Image, ImageOps

NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，"
            "多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，"
            "背景人很多，倒着走")  # the model card's default
RESERVE_GB = 4.0  # VAE (float32), the block being swapped, activations
MIN_GB = 5.0
TRANSFORMERS = ("transformer", "transformer_2")


def apply_budget(pipe, gb, off):
    """GPU cap, pinned blocks and decode tile size from one number. Only one of
    the two transformers runs at a time, so each may pin the same number of
    blocks; the first one's are released when the second takes over."""
    if gb < MIN_GB:
        raise SystemExit(f"--memory-gb must be at least {MIN_GB:g}")
    device.cap(gb)
    blocks = pipe.transformer.blocks
    block_gb = sum(p.numel() * p.element_size() for p in blocks[0].parameters()) / GB
    n = min(len(blocks), int((gb - RESERVE_GB) / block_gb))
    for name in TRANSFORMERS:
        PINNED.update((os.path.join(off, name), f"blocks_{i}_{i}") for i in range(n))
    if gb < 6.5:
        pipe.vae.enable_tiling(192, 192, 144, 144)
    log(f"memory budget {gb:g} GB: GPU allocator capped there; {n} of {len(blocks)} blocks "
        f"({block_gb:.2f} GB each) of the running transformer stay on the GPU; "
        f"decode tiles {192 if gb < 6.5 else 256} px")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="bfloat16 copy of a Wan 2.2 A14B diffusers repo")
    ap.add_argument("--offload-dir", help="default: <model>-offload")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--image", help="first frame (I2V repo; resized and centre-cropped to fit)")
    ap.add_argument("--last-image", help="last frame (I2V repo, with --image)")
    ap.add_argument("--out", default="wan.mp4")
    ap.add_argument("--width", type=int, default=416, help="multiple of 16")
    ap.add_argument("--height", type=int, default=240, help="multiple of 16")
    ap.add_argument("--frames", type=int, default=17, help="4k+1")
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--guidance", type=float, help="high-noise guidance scale; 1 disables guidance and halves "
                    "the work. Default: 4.0 for text to video, 3.5 for image to video")
    ap.add_argument("--guidance-2", type=float, help="low-noise guidance scale. Default: 3.0 (T2V), 3.5 (I2V)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-swap-gb", type=float, default=6.0)
    ap.add_argument("--prefetch", type=int, default=0, metavar="N",
                    help="read the files of the next N transformer blocks while the current one "
                         "computes (they wait in the system file cache, ~0.7 GB each); 0 = off")
    ap.add_argument("--memory-gb", type=float,
                    help="GPU memory the run may use. More keeps more transformer blocks loaded between "
                         "passes; less shrinks the decode tiles. Default: one block at a time.")
    a = ap.parse_args()
    off = a.offload_dir or a.model.rstrip("/") + "-offload"
    watchdog(a.max_swap_gb)
    enable_prefetch(a.prefetch)

    i2v = json.load(open(os.path.join(a.model, "model_index.json")))["_class_name"] == "WanImageToVideoPipeline"
    if i2v != bool(a.image):
        raise SystemExit("--image needs the I2V repo, and the I2V repo needs --image")
    if a.last_image and not a.image:
        raise SystemExit("--last-image needs --image")
    g1 = a.guidance if a.guidance is not None else (3.5 if i2v else 4.0)
    g2 = a.guidance_2 if a.guidance_2 is not None else (g1 if a.guidance is not None else (3.5 if i2v else 3.0))

    log("loading (weights are mmapped, not read)")
    vae = AutoencoderKLWan.from_pretrained(a.model, subfolder="vae", torch_dtype=torch.float32)
    cls = WanImageToVideoPipeline if i2v else WanPipeline
    pipe = cls.from_pretrained(a.model, vae=vae, torch_dtype=torch.bfloat16)
    log("loaded; splitting big components into on-disk groups")
    to_disk(pipe.text_encoder, os.path.join(off, "text_encoder"), "leaf_level")
    for name in TRANSFORMERS:
        to_disk(getattr(pipe, name), os.path.join(off, name), "block_level")
        log(f"{name}: groups on disk")
    pipe.vae.to(device.NAME)
    pipe.vae.enable_tiling()
    if a.memory_gb:
        apply_budget(pipe, a.memory_gb, off)

    boundary = pipe.config.boundary_ratio * pipe.scheduler.config.num_train_timesteps

    def on_step(p, i, t, kw):
        ts = p.scheduler.timesteps
        last = i + 1 == len(ts)
        log(f"denoise step {i + 1}/{len(ts)} done (t={float(t):.0f}, "
            f"{'high' if t >= boundary else 'low'}-noise transformer, {len(ON_GPU)} blocks pinned)")
        if a.prefetch:
            log("read-ahead so far: {ready} blocks ready, {late} still being read, {missed} not started; "
                "{read} files read".format(**PREFETCH_STATS))
        if last:
            release_pinned()  # decode needs the room
        elif t >= boundary > ts[i + 1]:
            release_pinned(os.path.join(off, "transformer"))  # the low-noise one takes over
        return kw

    images = {}
    if i2v:
        fit = lambda p: ImageOps.fit(Image.open(p).convert("RGB"), (a.width, a.height), Image.LANCZOS)
        images["image"] = fit(a.image)
        if a.last_image:
            images["last_image"] = fit(a.last_image)

    log(f"generating ({cls.__name__}, {a.steps} steps, guidance {g1:g}/{g2:g}, "
        f"{a.steps * (2 if max(g1, g2) > 1 else 1)} transformer passes)")
    frames = pipe(
        **images, prompt=a.prompt, negative_prompt=NEGATIVE,
        width=a.width, height=a.height, num_frames=a.frames,
        num_inference_steps=a.steps, guidance_scale=g1, guidance_scale_2=g2,
        generator=torch.Generator("cpu").manual_seed(a.seed),
        output_type="np", callback_on_step_end=on_step,
    ).frames[0]
    log("decoded; writing video")
    np.savez(a.out + ".npz", video=frames)  # raw frames first, so an encoder problem cannot cost the run
    encode_video(frames, fps=a.fps, output_path=a.out)
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
