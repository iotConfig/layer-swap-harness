"""Per-layer sequence state that stays resident until it exceeds its budget,
then spills to disk.

Two kinds of state:
  "kv"     attention keys/values, shape (B, heads, T, dim), growing along T.
           Spilled as append-only raw files with time as the leading axis, so
           each new token appends one slice instead of rewriting the cache.
  "fixed"  constant-size recurrent state (Qwen3.5 linear-attention layers).
           Spilled by overwriting.

Once spilling starts every layer spills: only the active layer's state is in
memory.
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np


class KVCache:
    def __init__(self, n_layers, budget=None, spill_dir=None):
        self.n = n_layers
        self.budget = budget
        self.mem: dict = {}
        self.kinds: dict = {}
        self.spilled = False
        self.meta: dict = {}
        self._dir = spill_dir
        self._own_dir = False
        self.peak_resident = 0
        self.disk_bytes = 0

    def _path(self, i, j):
        if self._dir is None:
            self._dir, self._own_dir = tempfile.mkdtemp(prefix="lsh-kv-"), True
        return Path(self._dir) / f"{i:04d}.{j}"

    def _write(self, i, arrays, kind):
        metas = []
        for j, a in enumerate(arrays):
            arr = np.array(a)
            if kind == "kv":
                arr = np.ascontiguousarray(arr.transpose(2, 0, 1, 3))  # T first
                metas.append((arr.shape[1:], arr.dtype))
                mode = "ab"
                self.disk_bytes += arr.nbytes
            else:
                arr = np.ascontiguousarray(arr)
                metas.append((arr.shape, arr.dtype))
                mode = "wb"
                if i not in self.meta:
                    self.disk_bytes += arr.nbytes
            with open(self._path(i, j), mode) as f:
                f.write(memoryview(arr).cast("B"))
        self.meta[i] = (kind, metas)

    def get(self, i):
        if i in self.mem:
            return self.mem[i]
        if i not in self.meta:
            return None
        kind, metas = self.meta[i]
        out = []
        for j, (shape, dt) in enumerate(metas):
            a = np.fromfile(self._path(i, j), dtype=dt)
            if kind == "kv":
                a = a.reshape((-1,) + shape).transpose(1, 2, 0, 3)
            else:
                a = a.reshape(shape)
            out.append(mx.array(a))
        return tuple(out)

    def put(self, i, state, new, kind):
        """state: the layer's full state; new: just this step's addition (for
        "kv") — only `new` is written once spilling."""
        if self.spilled:
            self._write(i, new if kind == "kv" else state, kind)
            return
        self.mem[i], self.kinds[i] = state, kind
        resident = sum(a.nbytes for s in self.mem.values() for a in s)
        self.peak_resident = max(self.peak_resident, resident)
        if self.budget is not None and resident > self.budget:
            self.spilled = True
            for j, s in self.mem.items():
                self._write(j, s, self.kinds[j])
            self.mem.clear()

    def close(self):
        self.mem.clear()
        if self._own_dir and self._dir:
            shutil.rmtree(self._dir, ignore_errors=True)
