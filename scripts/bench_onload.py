"""Split a group's disk -> GPU time into its parts, on cold files.

profile_pass.py cannot separate the disk from the copy: safetensors maps the
file lazily, so the bytes are only read while they are being copied to the
GPU. This times, on alternating group files of one folder:

  A  plain sequential read() of the whole file into memory        (the disk)
  C  those in-memory bytes -> tensors -> MPS, synchronised         (the copy)
  B  what group offloading does: load_file(mmap) -> MPS, synchronised

Pick a folder that has not been read recently, or the page cache answers.

usage: bench_onload.py GROUP_DIR [N_FILES_PER_METHOD]
"""
import glob
import os
import sys
import time

import safetensors.torch
import torch

files = sorted(glob.glob(os.path.join(sys.argv[1], "*.safetensors")), key=os.path.getsize, reverse=True)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
files = files[: 2 * n]
now = time.perf_counter
tot = dict(A=0.0, C=0.0, B=0.0, bytesAC=0, bytesB=0)
torch.zeros(1, device="mps")  # start the backend outside the timings

for i, f in enumerate(files):
    size = os.path.getsize(f)
    if i % 2 == 0:
        buf = bytearray(size)
        t0 = now()
        with open(f, "rb", buffering=0) as fh:
            view, got = memoryview(buf), 0
            while got < size:
                got += fh.readinto(view[got: got + (64 << 20)])
        t1 = now()
        tensors = {k: v.to("mps") for k, v in safetensors.torch.load(bytes(buf)).items()}
        torch.mps.synchronize()
        t2 = now()
        tot["A"] += t1 - t0
        tot["C"] += t2 - t1
        tot["bytesAC"] += size
    else:
        t0 = now()
        tensors = {k: v.to("mps") for k, v in safetensors.torch.load_file(f, device="cpu").items()}
        torch.mps.synchronize()
        tot["B"] += now() - t0
        tot["bytesB"] += size
    del tensors
    torch.mps.empty_cache()

mb = 2**20
print(f"A  sequential read      : {tot['bytesAC'] / mb / tot['A']:6.0f} MB/s  ({tot['A']:.1f} s for {tot['bytesAC'] / 2**30:.1f} GB)")
print(f"C  memory -> MPS        : {tot['bytesAC'] / mb / tot['C']:6.0f} MB/s  ({tot['C']:.1f} s, includes one bytes() copy and parsing)")
print(f"B  mmap -> MPS (current): {tot['bytesB'] / mb / tot['B']:6.0f} MB/s  ({tot['B']:.1f} s for {tot['bytesB'] / 2**30:.1f} GB)")
