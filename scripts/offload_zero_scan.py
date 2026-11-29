"""Diagnostic: list offload group files that contain an all-zero tensor.

usage: offload_zero_scan.py GROUP_DIR [GROUP_DIR ...]
"""
import glob
import os
import sys

import torch
from safetensors import safe_open

for d in sys.argv[1:]:
    files = sorted(glob.glob(os.path.join(d, "*.safetensors")))
    bad = 0
    for f in files:
        with safe_open(f, "pt") as s:
            for k in s.keys():
                t = s.get_tensor(k)
                if t.numel() > 16 and not bool(t.float().abs().max() > 0):
                    bad += 1
                    print(f"  ZERO {os.path.basename(f)} {k} {tuple(t.shape)} {t.dtype}", flush=True)
    print(f"{d}: {len(files)} files, {bad} all-zero tensors", flush=True)
