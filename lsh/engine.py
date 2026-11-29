"""Layer-by-layer executor: embed -> N blocks -> norm -> lm_head.

Only the groups the memory budget allows are resident. Each forward pass
visits every layer once and pushes ALL pending work through it — the whole
prompt, and every sequence in the batch — so the cost of a swap is amortised
over batch x tokens rather than paid per token per sequence.
"""
from __future__ import annotations

import resource
import sys
import time

import mlx.core as mx
import numpy as np

from .index import Config, ModelIndex
from .kv import KVCache
from . import model as llama
from . import qwen35
from .store import BudgetError, LayerStore, Packed

MB = 2**20
ARCH = {"llama": llama, "qwen3_5": qwen35}
ACT = np.dtype(np.float32)  # activations are always float32; --dtype is the resident WEIGHT dtype.
# Half-precision weights with full-precision activations keeps a BF16 checkpoint
# at its on-disk size in memory without the residual stream overflowing float16.


class Engine:
    def __init__(self, model_dir, budget_mb=None, kv_budget_mb=None, dtype="float32",
                 prefetch=True, no_page_cache=False, packed=None):
        self.cfg = Config.load(model_dir)
        self.arch = ARCH[self.cfg.arch]
        self.index = ModelIndex(model_dir)
        if self.index.n_layers != self.cfg.n_layers:
            raise ValueError("config.json layer count does not match the checkpoint")
        self.dtype = np.dtype(dtype)
        self.nocache = no_page_cache
        self.kv_budget = None if kv_budget_mb is None else int(kv_budget_mb * MB)
        budget = None if budget_mb is None else int(budget_mb * MB)
        if budget is not None:
            # Without this MLX keeps freed buffers in its own cache and an
            # evicted layer never actually leaves memory.
            mx.set_cache_limit(0)

        # Quantized weights stay packed in memory when there is a budget to
        # stretch; with no budget they are expanded once at load (faster).
        self.packed = (budget is not None) if packed is None else packed
        self.packed = self.packed and self.index.quantized
        self.head_entry = self.index.groups["head"]["weight"]
        head_bytes = self.head_entry.nbytes(self.dtype)
        self.row_bytes = head_bytes // self.cfg.vocab
        # The head is a normal swappable group if it fits; otherwise it is
        # streamed from disk in row chunks and never resident as a whole.
        head_res = self.index.group_nbytes("head", self.dtype, self.packed)
        work = max(self.index.group_nbytes(i, self.dtype) - self.index.group_nbytes(i, self.dtype, True)
                   for i in range(self.cfg.n_layers)) if self.packed else 0
        self.stream_head = budget is not None and head_res + work > budget
        order = list(range(self.cfg.n_layers)) + ([] if self.stream_head else ["head"])
        self.store = LayerStore(self.index, order, self.dtype, budget, prefetch, no_page_cache,
                                packed=self.packed)
        if self.stream_head:
            self.head_chunk = max(self.row_bytes, min(head_bytes, budget // 4))
            if self.head_chunk > budget:
                raise BudgetError("budget is smaller than one lm_head row")
        self.norm_w = mx.array(self.index.load_group("norm", self.dtype)["weight"])
        self.embed_entry = self.index.groups["embed"]["weight"]
        self.t = {"embed": 0.0, "layers": 0.0, "head": 0.0, "kv": 0.0}
        self.head_bytes_read = 0
        mx.reset_peak_memory()

    # -- pieces ------------------------------------------------------------
    def _embed(self, tokens):
        # Gather just the rows we need via mmap; the table is never loaded.
        t = time.perf_counter()
        flat = self.index.load_entry(self.embed_entry, ACT, ids=tokens.reshape(-1))
        h = mx.array(flat.reshape(tokens.shape + (self.cfg.hidden,)))
        self.t["embed"] += time.perf_counter() - t
        return h

    def _logits(self, x):
        t = time.perf_counter()
        if not self.stream_head:
            w = self.store.get("head", raw=True)["weight"]
            rows_of = w.dense if isinstance(w, Packed) else (lambda a, b: w[a:b])
            self.store.prefetch(0, "head")
            # In row chunks: with float16 weights MLX upcasts the operand to
            # float32, and doing the whole vocabulary at once doubles a 2.4 GB
            # matrix into a 4.8 GB transient (seen on Qwen3.8-27B).
            rows = max(1, (256 * MB) // (self.cfg.hidden * 4))
            parts = []
            for a in range(0, self.cfg.vocab, rows):
                o = x @ rows_of(a, a + rows).T
                mx.eval(o)
                parts.append(o)
            out = mx.concatenate(parts, axis=-1)
        else:
            rows = max(1, self.head_chunk // self.row_bytes)
            self.store.reserve(rows * self.row_bytes)
            parts = []
            for a in range(0, self.cfg.vocab, rows):
                w = mx.array(self.index.load_entry(
                    self.head_entry, self.dtype, rows=slice(a, a + rows), nocache=self.nocache))
                o = x @ w.T
                mx.eval(o)
                parts.append(o)
                del w
            self.store.release()
            self.head_bytes_read += self.head_entry.disk_bytes
            out = mx.concatenate(parts, axis=-1)
        self.t["head"] += time.perf_counter() - t
        return out

    def forward(self, tokens, kv, valid):
        """tokens: (B,T) new tokens. valid: (B,total) bool, False = padding.
        Returns float32 logits (B, vocab) for the last position."""
        b, t = tokens.shape
        total = valid.shape[1]
        past = total - t
        j = np.arange(total)[None, None, :]
        i = past + np.arange(t)[None, :, None]
        allowed = (j <= i) & (valid[:, None, :] | (j == i))  # pads only see themselves
        mask = None
        if not allowed.all():
            m = np.where(allowed, 0.0, -np.inf).astype(ACT)
            mask = mx.array(m[:, None])
        vnew = valid[:, past:]
        vnew = None if vnew.all() else mx.array(vnew[:, :, None].astype(ACT))
        h = self._embed(tokens)
        order = self.store.order
        for li in range(self.cfg.n_layers):
            w = self.store.get(li)
            self.store.prefetch(order[(li + 1) % len(order)], li)
            t0 = time.perf_counter()
            pk = kv.get(li)
            t1 = time.perf_counter()
            h, state, new, kind = self.arch.block(w, h, pk, mask, self.cfg, li, vnew)
            mx.eval(h, *state)
            t2 = time.perf_counter()
            kv.put(li, state, new, kind)
            del w, pk, state, new
            self.t["layers"] += t2 - t1
            self.t["kv"] += (t1 - t0) + (time.perf_counter() - t2)
        x = self.arch.final_norm(h[:, -1, :], self.norm_w, self.cfg.eps)
        return np.array(self._logits(x).astype(mx.float32))

    # -- generation --------------------------------------------------------
    def generate(self, prompts, max_new_tokens, temperature=0.0, seed=0, on_tokens=None):
        """prompts: list of token-id lists (batched, left-padded).
        Returns (list of generated id lists, timing dict)."""
        b = len(prompts)
        t0max = max(len(p) for p in prompts)
        tokens = np.zeros((b, t0max), np.int64)
        valid = np.zeros((b, t0max), bool)
        for r, p in enumerate(prompts):
            tokens[r, t0max - len(p):] = p
            valid[r, t0max - len(p):] = True
        rng = np.random.default_rng(seed)
        kv = KVCache(self.cfg.n_layers, self.kv_budget)
        outs, done = [[] for _ in range(b)], [False] * b
        try:
            start = time.perf_counter()
            logits = self.forward(tokens, kv, valid)
            first = time.perf_counter() - start
            for n in range(max_new_tokens):
                if temperature > 0:
                    z = logits.astype(np.float64) / temperature
                    p = np.exp(z - z.max(-1, keepdims=True))
                    p /= p.sum(-1, keepdims=True)
                    nxt = np.array([rng.choice(len(q), p=q) for q in p])
                else:
                    nxt = logits.argmax(-1)
                for r in range(b):
                    if not done[r]:
                        outs[r].append(int(nxt[r]))
                        done[r] = int(nxt[r]) in self.cfg.eos_ids
                if on_tokens:
                    on_tokens(outs)
                if all(done) or n == max_new_tokens - 1:
                    break
                valid = np.concatenate([valid, np.ones((b, 1), bool)], axis=1)
                logits = self.forward(nxt[:, None].astype(np.int64), kv, valid)
            elapsed = time.perf_counter() - start
        finally:
            kv_info = {"spilled": kv.spilled, "disk_mb": kv.disk_bytes / MB,
                       "peak_resident_mb": kv.peak_resident / MB}
            kv.close()
        n_new = sum(len(o) for o in outs)
        steps = max(len(o) for o in outs)
        timing = {
            "prompt_tokens": int(valid[:, :t0max].sum()), "new_tokens": n_new,
            "first_token_s": first, "total_s": elapsed,
            "decode_tok_per_s": (n_new - b) / (elapsed - first) if steps > 1 else None,
            "overall_tok_per_s": n_new / elapsed, "kv": kv_info,
        }
        return outs, timing

    def stats(self):
        s = self.store
        loads = s.loads
        rd = [x["read_s"] for x in loads] or [0.0]
        wt = [x["wait_s"] for x in loads] or [0.0]
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss = rss if sys.platform == "darwin" else rss * 1024
        return {
            "budget_mb": None if s.budget == float("inf") else s.budget / MB,
            "dtype": self.dtype.name,
            "model_weights_mb": (sum(s.sizes.values())
                                 + (self.head_entry.nbytes(self.dtype) if self.stream_head else 0)) / MB,
            "largest_group_mb": max(s.sizes.values()) / MB,
            "stream_head": self.stream_head,
            "packed": self.packed, "work_mb": s.work / MB,
            "store_high_water_mb": s.high_water / MB,
            "mlx_peak_mb": mx.get_peak_memory() / MB,
            "max_rss_mb": rss / MB,
            "layer_loads": len(loads), "cache_hits": s.hits, "evictions": s.evictions,
            "prefetched_loads": sum(x["prefetched"] for x in loads),
            "prefetch_skipped": s.prefetch_skipped,
            "load_read_s_mean": float(np.mean(rd)), "load_read_s_max": float(np.max(rd)),
            "load_wait_s_mean": float(np.mean(wt)),
            "load_read_s_total": float(np.sum(rd)), "load_wait_s_total": float(np.sum(wt)),
            "disk_read_mb": (sum(x["disk_bytes"] for x in loads) + self.head_bytes_read) / MB,
            "time_s": dict(self.t),
        }

    def close(self):
        self.store.close()
