"""Diagnostic: is the Wan VAE clean on the Mac GPU?

Encodes real frames (a saved <clip>.npz) and decodes them again, on CPU and on
MPS with and without tiling, and reports the per-frame error of each against
the input and the MPS-vs-CPU difference. A decoder fault shows up here without
any transformer involved.

usage: wan_vae_roundtrip.py VAE_DIR FRAMES.npz WIDTH HEIGHT [OUT_PREFIX]
"""
import sys

import numpy as np
import torch
from diffusers import AutoencoderKLWan
from PIL import Image

vae_dir, src, w, h = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
prefix = sys.argv[5] if len(sys.argv) > 5 else None
v = np.load(src)["video"]
if v.dtype != np.uint8:
    v = (v.clip(0, 1) * 255).astype(np.uint8)
frames = np.stack([np.asarray(Image.fromarray(f).resize((w, h), Image.LANCZOS)) for f in v])
x = torch.from_numpy(frames).float().div(127.5).sub(1).permute(3, 0, 1, 2).unsqueeze(0)  # 1,3,T,H,W
vae = AutoencoderKLWan.from_pretrained(vae_dir, torch_dtype=torch.float32).eval()


def run(device, tiling):
    vae.to(device)
    vae.enable_tiling() if tiling else vae.disable_tiling()
    with torch.no_grad():
        z = vae.encode(x.to(device)).latent_dist.mode()
        y = vae.decode(z).sample
    return z.cpu(), y.cpu().clamp(-1, 1)


def per_frame(a, b):
    return " ".join(f"{e:.3f}" for e in (a - b).abs().mean(dim=(0, 1, 3, 4)).tolist())


ref_z, ref_y = run("cpu", False)
print("cpu, no tiling : error vs input per frame:", per_frame(ref_y, x))
for name, dev, tiling in (("cpu, tiling    ", "cpu", True), ("mps, no tiling ", "mps", False), ("mps, tiling    ", "mps", True)):
    z, y = run(dev, tiling)
    print(f"{name}: error vs input per frame:", per_frame(y, x))
    print(f"{name}: differs from cpu/no tiling per frame:", per_frame(y, ref_y),
          f"| latents max abs diff {float((z - ref_z).abs().max()):.4f}, finite {bool(torch.isfinite(y).all())}")
    if prefix:
        out = ((y[0].permute(1, 2, 3, 0) + 1) * 127.5).round().byte().numpy()
        for i in (0, len(out) - 1):
            Image.fromarray(out[i]).save(f"{prefix}.{name.strip().replace(', ', '-').replace(' ', '-')}.f{i}.png")
