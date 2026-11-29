"""Where does one transformer pass go? Runs wan.py with timers around the
group offloading of the transformer blocks and prints, per pass:

  read     safetensors opening the file. It maps the file lazily, so this
           is near zero: the bytes are read from disk during the next column
  to GPU   mapped tensors -> GPU, synchronised. Disk read + copy together;
           bench_onload.py separates the two
  compute  the block's forward, synchronised
  release  offload + emptying the allocator's cache
  other    the rest of the transformer's forward (embeddings, head)

A pass is one call of the transformer's forward, timed from its entry to its
synchronised return, so every row has the same boundaries. The scheduler, the
step callback and the load of the transformer's few non-block weights, which
happens just before forward is entered, are outside all rows.

The GPU is synchronised at each boundary so that time lands in the right
column; that makes the run slightly slower than an unprofiled one. The first
pass also pays one-off costs, so read the later ones.

usage: profile_pass.py [wan.py arguments]
   eg: profile_pass.py --model models/Wan2.2-T2V-A14B-bf16 --prompt "a fox" --steps 3 --guidance 1 --out /tmp/p.mp4
"""
import atexit
import os
import sys
import time

import ltx25  # noqa: F401  (patches group offloading; must come before torch use)
import device as gpu  # load_file below has a parameter named device
import safetensors.torch
import torch
from diffusers import WanTransformer3DModel
from diffusers.hooks import group_offloading

G = group_offloading.ModuleGroup
_onload, _offload, _load_file = G.onload_, G.offload_, safetensors.torch.load_file
now = time.perf_counter
passes = []       # one dict per transformer pass
open_pass = [None]  # the pass whose forward is running, if any
_forward = WanTransformer3DModel.forward
onload_end = {}   # id(group) -> time its onload finished
split = {}        # the read / to-GPU split of the load_file call in progress


def is_block(group):
    return str(group.group_id).startswith("blocks_") and "transformer" in os.path.basename(
        os.path.dirname(getattr(group, "safetensors_file_path", "")))


def load_file(path, device="cpu"):
    t0 = now()
    tensors = _load_file(path, device="cpu")
    t1 = now()
    if device != "cpu":
        tensors = {k: v.to(device) for k, v in tensors.items()}
        gpu.synchronize()
    split.update(read=t1 - t0, to_gpu=now() - t1, bytes=os.path.getsize(path))
    return tensors


def forward(self, *args, **kwargs):
    gpu.synchronize()
    p = dict(start=now(), read=0.0, to_gpu=0.0, compute=0.0, release=0.0, bytes=0, blocks=0)
    passes.append(p)
    open_pass[0] = p
    try:
        out = _forward(self, *args, **kwargs)
        gpu.synchronize()
        return out
    finally:
        p["end"] = now()
        open_pass[0] = None


def onload(self):
    p = open_pass[0]
    if p is None or not is_block(self):
        return _onload(self)
    split.clear()
    _onload(self)
    if split:  # empty when the group was already on the GPU (pinned)
        p["read"] += split["read"]
        p["to_gpu"] += split["to_gpu"]
        p["bytes"] += split["bytes"]
    onload_end[id(self)] = now()


def offload(self):
    p = open_pass[0]
    if p is None or not is_block(self) or id(self) not in onload_end:
        onload_end.pop(id(self), None)
        return _offload(self)
    gpu.synchronize()
    t = now()
    p["compute"] += t - onload_end.pop(id(self))
    _offload(self)
    p["release"] += now() - t
    p["blocks"] += 1


def report():
    print("\npass  blocks    GB   read  to GPU  compute  release  other   total   (seconds)")
    for i, p in enumerate(passes, 1):
        total = p.get("end", now()) - p["start"]
        parts = p["read"] + p["to_gpu"] + p["compute"] + p["release"]
        print(f"{i:4d}  {p['blocks']:6d}  {p['bytes'] / 2**30:4.1f}  {p['read']:5.1f}  {p['to_gpu']:6.1f}  "
              f"{p['compute']:7.1f}  {p['release']:7.1f}  {total - parts:5.1f}  {total:6.1f}", flush=True)
    for p in passes:
        if p["read"] > 0:
            print(f"read rate {p['bytes'] / 2**20 / p['read']:.0f} MB/s, "
                  f"to-GPU rate {p['bytes'] / 2**20 / max(p['to_gpu'], 1e-9):.0f} MB/s")


safetensors.torch.load_file = load_file
G.onload_, G.offload_ = onload, offload
WanTransformer3DModel.forward = forward  # before the pipeline is built: offloading hooks wrap what is there
atexit.register(report)

if __name__ == "__main__":
    import wan
    sys.argv = ["wan.py"] + sys.argv[1:]
    wan.main()
