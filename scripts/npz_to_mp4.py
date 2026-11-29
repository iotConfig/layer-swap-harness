"""Encode the raw frames a run saved (<out>.npz) as an mp4, and dump a few
frames as PNG for inspection. For when the encoder step failed or to re-encode.

usage: npz_to_mp4.py CLIP.mp4.npz [FPS]
"""
import sys

import numpy as np
from diffusers.utils import encode_video
from PIL import Image

src = sys.argv[1]
fps = int(sys.argv[2]) if len(sys.argv) > 2 else 16
v = np.load(src)["video"]
if v.dtype == np.uint8:
    v = v.astype(np.float32) / 255
v = v[:, : v.shape[1] // 2 * 2, : v.shape[2] // 2 * 2]  # x264 needs even sides
print("frames", v.shape, v.dtype, "min", float(v.min()), "max", float(v.max()), "mean", float(v.mean()))
out = src[:-4]
encode_video(v, fps=fps, output_path=out)
for i in (0, len(v) // 2, len(v) - 1):
    Image.fromarray((v[i].clip(0, 1) * 255).astype(np.uint8)).save(f"{out}.f{i}.png")
print("wrote", out)
