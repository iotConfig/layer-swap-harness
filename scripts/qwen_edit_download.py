"""Download Qwen/Qwen-Image-Edit-2511 for qwen_edit.py, and optionally the Lightning LoRA.

    qwen_edit_download.py [folder]                 the model: 57.7 GB
    qwen_edit_download.py [folder] --lightning     also the 4-step Lightning LoRA (850 MB), then
                                                   fuse_lora.py makes a <folder>-Lightning-4steps

The model: the transformer 40.9 GB, the Qwen2.5-VL text encoder 16.6 GB, the
VAE 0.25 GB, all bfloat16, so there is no to_bf16.py step. Apache-2.0 and not
gated: no `hf auth login` needed. The whole repo is used.

The LoRA: lightx2v/Qwen-Image-Edit-2511-Lightning,
Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors, Apache-2.0. Fusing
writes a second transformer (38 GB) beside the first.
"""
import argparse
import os

from huggingface_hub import hf_hub_download, snapshot_download

LIGHTNING = ("lightx2v/Qwen-Image-Edit-2511-Lightning", "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("folder", nargs="?", default="models/Qwen-Image-Edit-2511")
ap.add_argument("--lightning", action="store_true", help="also fetch the 4-step Lightning LoRA and fuse it")
a = ap.parse_args()
print(snapshot_download("Qwen/Qwen-Image-Edit-2511", local_dir=a.folder, max_workers=4))
if a.lightning:
    loras = os.path.join(os.path.dirname(a.folder.rstrip("/")) or ".", "loras")
    lora = hf_hub_download(*LIGHTNING, local_dir=loras)
    print(lora)
    import fuse_lora
    fuse_lora.main(["--model", a.folder, "--lora", lora, "--out", a.folder.rstrip("/") + "-Lightning-4steps",
                    "--preset", "qwen-edit-lightning"])
