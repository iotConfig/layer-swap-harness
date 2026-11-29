"""Optional weight quantization to cut disk I/O per layer swap.

The store keeps quantized weights packed in memory and expands them on the GPU
only while their layer runs (lsh/store.py), so this cuts both the bytes read
per swap and the bytes each resident layer costs. `dequantize` below is the
numpy reference, still used for row gathers and the streamed lm_head.

  q8: per-row symmetric int8.             stored I8  + `.__scale` (rows, 1)
  q4: 4-bit affine in groups of 32 along  stored U8 (two nibbles per byte)
      each row (~5 bits/weight).           + `.__scale`, `.__min` (rows, in/32)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

GROUP = 32
_CHUNK = 4 << 20  # weights per work item: small enough to stay in cache
_POOL = ThreadPoolExecutor(4)  # numpy releases the GIL; a 27B model is 27e9 weights


def _chunks(w, conv, fn):
    """Run fn(a, float32 rows) over row chunks on the pool. `conv` turns the
    stored rows into float32 chunk by chunk, so a BF16 matrix is never
    expanded whole (the 27B's lm_head would be 5 GB as float32)."""
    rows = max(1, _CHUNK // w.shape[1])

    def job(a):
        c = w[a:a + rows]
        fn(a, a + rows, conv(c) if conv else np.asarray(c, dtype=np.float32))

    list(_POOL.map(job, range(0, w.shape[0], rows)))


def quantize_q8(w, conv=None):
    q = np.empty(w.shape, np.int8)
    scale = np.empty((w.shape[0], 1), np.float16)

    def fn(a, b, c):
        sc = (np.abs(c).max(axis=1, keepdims=True) / 127.0).astype(np.float16)
        sc[sc == 0] = 1.0
        q[a:b] = np.clip(np.rint(c / sc.astype(np.float32)), -127, 127)
        scale[a:b] = sc

    _chunks(w, conv, fn)
    return q, scale


def quantize_q4(w, conv=None):
    rows, cols = w.shape
    assert cols % GROUP == 0
    data = np.empty((rows, cols // 2), np.uint8)
    scale = np.empty((rows, cols // GROUP), np.float16)
    mn = np.empty((rows, cols // GROUP), np.float16)

    def fn(a, b, c):
        g = c.reshape(-1, cols // GROUP, GROUP)
        # Round min/scale to f16 FIRST so codes are chosen against the values
        # the reader will actually use.
        lo = g.min(-1).astype(np.float16)
        sc = ((g.max(-1) - lo.astype(np.float32)) / 15.0).astype(np.float16)
        sc[sc == 0] = 1.0
        q = np.rint((g - lo.astype(np.float32)[..., None]) / sc.astype(np.float32)[..., None])
        q = np.clip(q, 0, 15).astype(np.uint8).reshape(-1, cols)
        data[a:b] = q[:, 0::2] | (q[:, 1::2] << 4)
        scale[a:b], mn[a:b] = sc, lo

    _chunks(w, conv, fn)
    return data, scale, mn


def dequantize(data, scale, mn, dtype):
    """Inverse of the above; works on any subset of rows."""
    if data.dtype == np.int8:
        return data.astype(dtype) * scale.astype(dtype)
    rows = data.shape[0]
    q = np.empty((rows, data.shape[1] * 2), np.uint8)
    q[:, 0::2] = data & 15
    q[:, 1::2] = data >> 4
    groups = scale.shape[1]
    out = q.reshape(rows, groups, -1).astype(dtype)
    out *= scale.astype(dtype)[..., None]
    out += mn.astype(dtype)[..., None]
    return out.reshape(rows, -1)
