"""Download Wan 2.2 (T2V-A14B, I2V-A14B, Animate-2 distilled) in diffusers format.

All three ship byte-identical copies of the umT5 text encoder (11.4 GB) and
the VAE (same sha256), so those are fetched once, with the T2V repo, and
symlinked into the other two. About 275 GB instead of 298 GB.

usage: wan_download.py [MODELS_DIR]
"""
import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

out = Path(sys.argv[1] if len(sys.argv) > 1 else "models")
SHARED = ["text_encoder/*.safetensors", "vae/*.safetensors"]
REPOS = ["Wan2.2-T2V-A14B-Diffusers", "Wan2.2-I2V-A14B-Diffusers", "Wan2.2-Animate-2-14B-Distilled-Diffusers"]

for n, repo in enumerate(REPOS):
    snapshot_download("Wan-AI/" + repo, local_dir=out / repo, ignore_patterns=SHARED if n else None,
                      max_workers=4)
    print("done", repo, flush=True)

src = out / REPOS[0]
for repo in REPOS[1:]:
    for pat in SHARED:
        for f in src.glob(pat):
            link = out / repo / f.relative_to(src)
            if not link.exists():
                link.symlink_to(os.path.relpath(f, link.parent))
print("linked shared text encoder and VAE")
