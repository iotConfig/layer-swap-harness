"""Download the parts of Lightricks/LTX-2.5-Diffusers the distilled pipeline needs.

Needs `hf auth login` and the licence accepted on the model page (gated repo).
Skips: the full/SFT transformer, the duplicate 8-shard transformer and
single-file connectors (the index files point at the 4-shard and 2-shard
sets), and the distilled LoRA (the distilled transformer already is the
default `transformer/`). Includes the 10 GB prompt enhancer.
"""
import sys

from huggingface_hub import snapshot_download

SKIP = [
    "transformer_full/*",
    "transformer/*-of-00008.safetensors",
    "connectors/diffusion_pytorch_model.safetensors",
    "*lora*.safetensors",
]

out = sys.argv[1] if len(sys.argv) > 1 else "models/LTX-2.5-Diffusers"
print(snapshot_download("Lightricks/LTX-2.5-Diffusers", local_dir=out, ignore_patterns=SKIP, max_workers=4))
