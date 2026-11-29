"""Diagnostic: does the umT5 text encoder give the same embeddings when run
from on-disk groups on the Apple GPU as it does plainly on the CPU?

usage: wan_diag_text.py MODEL_DIR OFFLOAD_DIR
"""
import os
import sys

from ltx25 import log, to_disk

import torch
from diffusers import WanPipeline

model, off = sys.argv[1], sys.argv[2]
prompt = "A red fox trotting through a snowy pine forest at dawn, soft light, cinematic"
pipe = WanPipeline.from_pretrained(model, transformer=None, transformer_2=None, vae=None, torch_dtype=torch.bfloat16)
log("loaded")


def stats(name, e):
    e = e.float().cpu()
    print(f"{name}: shape {tuple(e.shape)} finite {bool(torch.isfinite(e).all())} mean {e.mean():.5f} "
          f"std {e.std():.5f} absmax {e.abs().max():.3f} nonzero rows {int((e.abs().sum(-1) > 0).sum())}", flush=True)
    return e


with torch.no_grad():
    cpu, _ = pipe.encode_prompt(prompt, do_classifier_free_guidance=False, device="cpu")
    cpu = stats("cpu", cpu)
    log("cpu done")
    to_disk(pipe.text_encoder, os.path.join(off, "text_encoder"), "leaf_level")
    gpu, _ = pipe.encode_prompt(prompt, do_classifier_free_guidance=False, device="mps")
    gpu = stats("mps+offload", gpu)
    log("mps done")
print("max abs diff", float((cpu - gpu).abs().max()), "cosine",
      float(torch.nn.functional.cosine_similarity(cpu.flatten(), gpu.flatten(), dim=0)))
