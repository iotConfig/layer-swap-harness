"""Time GPU dequantization of one layer under different MLX buffer-cache limits.

usage: bench_dequant.py MODEL_DIR [LAYER]
"""
import sys
import time

import mlx.core as mx
import numpy as np

from lsh.index import ModelIndex
from lsh.store import LayerStore

idx = ModelIndex(sys.argv[1])
layer = int(sys.argv[2]) if len(sys.argv) > 2 else 0
store = LayerStore(idx, list(range(idx.n_layers)), np.dtype(np.float16), packed=True, prefetch=False)
store.get(layer, raw=True)
for limit_mb in (0, 512, 2048):
    mx.set_cache_limit(limit_mb << 20)
    mx.clear_cache()
    ts = []
    for _ in range(4):
        t = time.perf_counter()
        w = store.get(layer)
        mx.eval(*w.values())
        ts.append(time.perf_counter() - t)
        del w
    print(f"cache limit {limit_mb:5d} MB: " + " ".join(f"{x * 1e3:6.0f}" for x in ts) + " ms")
