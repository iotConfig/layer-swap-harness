"""Download Qwen/Qwen-Image-Edit-2511 for qwen_edit.py.

57.7 GB: the transformer 40.9 GB, the Qwen2.5-VL text encoder 16.6 GB, the
VAE 0.25 GB, all bfloat16, so there is no to_bf16.py step. Apache-2.0 and not
gated: no `hf auth login` needed. The whole repo is used.
"""
import sys

from huggingface_hub import snapshot_download

out = sys.argv[1] if len(sys.argv) > 1 else "models/Qwen-Image-Edit-2511"
print(snapshot_download("Qwen/Qwen-Image-Edit-2511", local_dir=out, max_workers=4))
