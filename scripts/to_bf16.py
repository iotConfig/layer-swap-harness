"""Make a bfloat16 copy of a diffusers repo whose transformers ship as float32.

Loading float32 files with dtype=bfloat16 casts at load time, which copies the
whole model into RAM instead of mmapping it. So the cast is done once, here,
on disk: each safetensors shard is rewritten 64 MB at a time (the shard is
never held in memory). Tensors diffusers keeps in float32 anyway
(`_keep_in_fp32_modules` of the model class) stay float32, so the result is
what `from_pretrained(..., torch_dtype=bfloat16)` would have built.

Everything that is not a named component is symlinked from the source repo.

usage: to_bf16.py SRC_REPO DST_REPO COMPONENT [COMPONENT ...]
   eg: to_bf16.py models/Wan2.2-T2V-A14B-Diffusers models/Wan2.2-T2V-A14B-bf16 transformer transformer_2
"""
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path

import diffusers
import numpy as np
import torch
from safetensors import safe_open

CHUNK = 64 << 20


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def convert_file(src, dst, keep):
    header, base = read_header(src)
    meta = header.pop("__metadata__", None)
    out, plan, pos = {}, [], 0
    for k in sorted(header, key=lambda k: header[k]["data_offsets"][0]):
        e = header[k]
        a, b = e["data_offsets"]
        cast = e["dtype"] == "F32" and not any(m in k.split(".") for m in keep)
        size = (b - a) // 2 if cast else b - a
        out[k] = {"dtype": "BF16" if cast else e["dtype"], "shape": e["shape"], "data_offsets": [pos, pos + size]}
        plan.append((k, a, b, cast))
        pos += size
    if meta is not None:
        out["__metadata__"] = meta
    hb = json.dumps(out, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)

    data = np.memmap(src, dtype=np.uint8, mode="r", offset=base)
    tmp = dst.with_name(dst.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for _, a, b, cast in plan:
            for s in range(a, b, CHUNK):
                buf = np.array(data[s:min(b, s + CHUNK)])
                if cast:
                    t = torch.from_numpy(buf.view(np.float32)).to(torch.bfloat16)
                    buf = t.view(torch.int16).numpy()
                buf.tofile(f)
    del data
    os.replace(tmp, dst)

    # Check the largest cast tensor and two others against a fresh cast of the source.
    cast_keys = sorted((k for k, a, b, c in plan if c), key=lambda k: -np.prod(header[k]["shape"], dtype=np.int64))
    with safe_open(src, "pt") as fs, safe_open(dst, "pt") as fd:
        for k in cast_keys[:1] + cast_keys[-2:]:
            if not torch.equal(fs.get_tensor(k).to(torch.bfloat16), fd.get_tensor(k)):
                raise SystemExit(f"mismatch after conversion: {dst} {k}")
    return sum(c for *_, c in plan), len(plan)


def main():
    src, dst, comps = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    dst.mkdir(parents=True, exist_ok=True)
    for entry in src.iterdir():
        link = dst / entry.name
        if entry.name not in comps and not entry.name.startswith(".") and not link.exists():
            link.symlink_to(os.path.relpath(entry, dst))
    for comp in comps:
        (dst / comp).mkdir(exist_ok=True)
        cfg = json.loads((src / comp / "config.json").read_text())
        keep = getattr(getattr(diffusers, cfg["_class_name"]), "_keep_in_fp32_modules", None) or []
        print(f"{comp}: {cfg['_class_name']}, kept float32: {keep}", flush=True)
        for f in sorted((src / comp).iterdir()):
            out = dst / comp / f.name
            if f.suffix != ".safetensors":
                shutil.copyfile(f, out)
            elif out.exists():
                print(f"  {f.name}: already converted", flush=True)
            else:
                t = time.time()
                cast, total = convert_file(f, out, keep)
                print(f"  {f.name}: {cast}/{total} tensors cast, {f.stat().st_size / 1e9:.2f} -> "
                      f"{out.stat().st_size / 1e9:.2f} GB, {time.time() - t:.0f} s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
