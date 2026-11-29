"""Does from_pretrained keep weights memory-mapped, or copy them into RAM?

Loads one component and prints the process's physical footprint (anonymous
memory, which is what would go to swap) before and after. File-backed mmap
pages do not count towards footprint; copied weights do.

usage: ltx25_mmap_check.py MODEL_DIR [connectors|transformer|text_encoder]
"""
import os
import subprocess
import sys

import torch


def footprint_gb():
    out = subprocess.run(["footprint", "-p", str(os.getpid())], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "Footprint:" in line or "phys_footprint:" in line:
            v, unit = line.replace("phys_footprint:", "Footprint:").split("Footprint:")[1].split()[:2]
            return float(v) * {"KB": 2**-20, "MB": 2**-10, "GB": 1}[unit]
    return float("nan")


model, name = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "connectors"
print(f"before load: footprint {footprint_gb():.2f} GB")
if name == "text_encoder":
    from transformers import AutoModel
    m = AutoModel.from_pretrained(os.path.join(model, name), dtype=torch.bfloat16)
else:
    from diffusers import LTX2TextConnectors, LTX2VideoTransformer3DModel
    cls = LTX2TextConnectors if name == "connectors" else LTX2VideoTransformer3DModel
    m = cls.from_pretrained(model, subfolder=name, dtype=torch.bfloat16)
n = sum(p.numel() * p.element_size() for p in m.parameters()) / 2**30
print(f"after load:  footprint {footprint_gb():.2f} GB for {n:.1f} GB of weights ({type(m).__name__})")
