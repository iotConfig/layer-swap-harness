"""Budgeted layer store: decides which layers are resident and swaps the rest.

Inference visits groups in a fixed cycle (layer 0..N-1, then the head, then
layer 0 again for the next token). For a cyclic access pattern LRU is the
worst possible policy — it evicts exactly the layer needed soonest. So
eviction here is Belady's: drop the resident group whose next use is furthest
away, which for a cycle is the one just finished. With room for k of N
groups that gives k hits per cycle where LRU gives none.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx


class BudgetError(RuntimeError):
    pass


class Packed:
    """A quantized matrix held as stored (q8 int8, or q4 nibbles + per-group
    scale/min) and expanded on the GPU on demand."""

    def __init__(self, data, scale, mn, dtype):
        self.data, self.scale, self.mn = mx.array(data), mx.array(scale), None if mn is None else mx.array(mn)
        self.dtype = dtype

    def arrays(self):
        return [a for a in (self.data, self.scale, self.mn) if a is not None]

    def dense(self, a=None, b=None):
        """Float matrix (lazy), or just rows a:b of it."""
        d, sc = self.data[a:b], self.scale[a:b].astype(self.dtype)
        if self.mn is None:
            return d.astype(self.dtype) * sc
        q = mx.stack([mx.bitwise_and(d, 15), mx.right_shift(d, 4)], axis=-1)
        q = q.reshape(d.shape[0], sc.shape[1], -1).astype(self.dtype)
        out = q * sc[..., None] + self.mn[a:b].astype(self.dtype)[..., None]
        return out.reshape(d.shape[0], -1)


class LayerStore:
    def __init__(self, index, order, dtype, budget=None, prefetch=True, nocache=False, packed=False):
        """`packed`: quantized weights stay packed while resident and are
        expanded only for the layer that is running. The budget then has to
        hold one expanded layer (`work`) on top of the packed residents."""
        self.index, self.order, self.dtype = index, list(order), dtype
        self.packed = packed
        self.pos = {g: i for i, g in enumerate(self.order)}
        self.sizes = {g: index.group_nbytes(g, dtype, packed) for g in self.order}
        self.budget = float("inf") if budget is None else budget
        self.work = 0
        if packed:
            self.work = max((index.group_nbytes(g, dtype) - self.sizes[g]
                             for g in self.order if isinstance(g, int)), default=0)
        biggest = max(self.sizes.values()) + self.work
        if biggest > self.budget:
            raise BudgetError(
                f"budget {self.budget / 2**20:.0f} MB is smaller than the largest "
                f"group ({biggest / 2**20:.0f} MB); one group must fit")
        self.nocache = nocache
        self.resident: dict = {}
        self.used = self.work  # bytes of resident weights (+ the expanded working layer)
        self.reserved = 0      # bytes of an in-flight prefetch
        self.transient = 0     # bytes lent out via reserve()
        self.high_water = 0
        self.pending = None    # (group, future)
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="prefetch") if prefetch else None
        self.loads = []        # one dict per disk load
        self.hits = self.evictions = self.prefetch_skipped = 0

    # -- internals ---------------------------------------------------------
    def _read(self, g):
        t = time.perf_counter()
        arrs = self.index.load_group_raw(g, self.dtype, nocache=self.nocache)
        return arrs, time.perf_counter() - t

    def _to_mx(self, arr, st_dtype):
        if st_dtype == "Q":
            p = Packed(*arr, getattr(mx, self.dtype.name))
            return p if self.packed else p.dense()
        a = mx.array(arr)
        if st_dtype == "BF16":  # stored as raw uint16
            a = a.view(mx.bfloat16)
        return a.astype(getattr(mx, self.dtype.name))

    def _mark(self):
        self.high_water = max(self.high_water, self.used + self.reserved + self.transient)

    def _make_room(self, need, cur):
        """Evict furthest-next-use groups (never `cur`) until `need` fits."""
        n = len(self.order)
        at = self.pos.get(cur, 0)
        while self.used + self.reserved + self.transient + need > self.budget:
            cands = [g for g in self.resident if g != cur]
            if not cands:
                raise BudgetError("cannot make room within the memory budget")
            victim = max(cands, key=lambda g: (self.pos[g] - at) % n)
            del self.resident[victim]
            self.used -= self.sizes[victim]
            self.evictions += 1

    def _drop_pending(self):
        if self.pending:
            self.pending[1].result()  # let the read finish, then discard it
            self.pending = None
            self.reserved = 0

    # -- public ------------------------------------------------------------
    def get(self, g, raw=False):
        """Return the group's weights as mx arrays, loading/evicting as needed.
        Packed weights come back expanded (lazily — they materialise when the
        block is evaluated and die with the caller's reference) unless `raw`."""
        w = self._get(g)
        if raw or not self.packed:
            return w
        return {k: v.dense() if isinstance(v, Packed) else v for k, v in w.items()}

    def _get(self, g):
        if g in self.resident:
            self.hits += 1
            return self.resident[g]
        t0 = time.perf_counter()
        prefetched = bool(self.pending and self.pending[0] == g)
        if prefetched:
            arrs, read_s = self.pending[1].result()
            self.pending = None
            self.reserved = 0
        else:
            self._drop_pending()
            self._make_room(self.sizes[g], g)
            arrs, read_s = self._read(g)
        self._make_room(self.sizes[g], g)
        w = {k: self._to_mx(a, dt) for k, (a, dt) in arrs.items()}
        mx.eval(*[a for v in w.values() for a in (v.arrays() if isinstance(v, Packed) else [v])])
        del arrs
        self.resident[g] = w
        self.used += self.sizes[g]
        self._mark()
        self.loads.append({
            "group": g, "read_s": read_s, "wait_s": time.perf_counter() - t0,
            "prefetched": prefetched, "disk_bytes": self.index.group_disk_bytes(g),
        })
        return w

    def prefetch(self, g, cur):
        """Start reading `g` in the background while `cur` computes."""
        if self.pool is None or g in self.resident or self.pending:
            return
        if self.work + self.sizes[cur] + self.sizes[g] + self.transient > self.budget:
            self.prefetch_skipped += 1  # budget only holds one layer: no overlap possible
            return
        self._make_room(self.sizes[g], cur)
        self.reserved = self.sizes[g]
        self._mark()
        self.pending = (g, self.pool.submit(self._read, g))

    def reserve(self, nbytes):
        """Borrow budget for a transient buffer (streamed lm_head chunks)."""
        self._drop_pending()
        self._make_room(nbytes, None)
        self.transient = nbytes
        self._mark()

    def release(self):
        self.transient = 0

    def close(self):
        self._drop_pending()
        if self.pool:
            self.pool.shutdown()
        self.resident.clear()
        self.used = self.work
