"""Index a (possibly sharded) HF safetensors checkpoint by layer.

Only headers are read. Tensors are grouped into: "embed", each transformer
block (int key), "norm" (final norm) and "head" (lm_head, or the embedding
again when the weights are tied).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import quant, st

# Anchored on purpose: a vision-language checkpoint also carries
# `model.visual.merger.norm.weight`, `mtp.layers.0...` and friends, and an
# unanchored match would file those under the text decoder.
_PREFIX = r"^(?:model\.)?(?:language_model\.)?"
_LAYER = re.compile(_PREFIX + r"layers\.(\d+)\.(.+)$")
_EMBED = re.compile(_PREFIX + r"embed_tokens\.weight$")
_NORM = re.compile(_PREFIX + r"norm\.weight$")
_HEAD = re.compile(r"^(?:model\.)?lm_head\.weight$")
_AUX = (".__scale", ".__min")


@dataclass(frozen=True)
class Config:
    arch: str  # "llama" (Llama/Qwen2/Mistral...) or "qwen3_5" (Qwen3.5/3.8)
    hidden: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    vocab: int
    eps: float
    theta: float
    eos_ids: tuple
    tokenizer: str  # "bytes" or "hf"
    extra: dict     # architecture-specific fields

    @classmethod
    def load(cls, model_dir):
        d = Path(model_dir)
        top = json.loads((d / "config.json").read_text())
        c = top.get("text_config", top)
        eos = c.get("eos_token_id", top.get("eos_token_id"))
        gen = d / "generation_config.json"
        if gen.exists():
            eos = json.loads(gen.read_text()).get("eos_token_id", eos)
        eos = () if eos is None else tuple(eos) if isinstance(eos, list) else (eos,)
        arch = "qwen3_5" if c.get("model_type", "").startswith("qwen3_5") or "layer_types" in c else "llama"
        rope = c.get("rope_parameters") or {}
        extra = {}
        if arch == "qwen3_5":
            types = c["layer_types"]
            bad = set(types) - {"linear_attention", "full_attention"}
            if bad:
                raise ValueError(f"unsupported layer types: {bad}")
            extra = {
                "layer_types": tuple(types),
                "partial_rotary_factor": rope.get("partial_rotary_factor", c.get("partial_rotary_factor", 1.0)),
                "lin_k_heads": c["linear_num_key_heads"], "lin_v_heads": c["linear_num_value_heads"],
                "lin_k_dim": c["linear_key_head_dim"], "lin_v_dim": c["linear_value_head_dim"],
                "conv_kernel": c["linear_conv_kernel_dim"],
            }
            if c.get("hidden_act", "silu") != "silu":
                raise ValueError("only hidden_act=silu is supported")
        return cls(
            arch=arch, hidden=c["hidden_size"], n_layers=c["num_hidden_layers"],
            n_heads=c["num_attention_heads"],
            n_kv_heads=c.get("num_key_value_heads") or c["num_attention_heads"],
            head_dim=c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
            vocab=c["vocab_size"], eps=c.get("rms_norm_eps", 1e-6),
            theta=rope.get("rope_theta", c.get("rope_theta", 10000.0)), eos_ids=eos,
            tokenizer=top.get("lsh_tokenizer", "hf"), extra=extra,
        )


@dataclass(frozen=True)
class Entry:
    ref: st.TensorRef
    scale: st.TensorRef | None = None
    min: st.TensorRef | None = None

    @property
    def shape(self):
        s = self.ref.shape
        if self.scale is not None and self.ref.dtype == "U8":
            return (s[0], s[1] * 2)
        return s

    @property
    def disk_bytes(self):
        return self.ref.nbytes + sum(r.nbytes for r in (self.scale, self.min) if r)

    def nbytes(self, dtype):
        return int(np.prod(self.shape, dtype=np.int64)) * np.dtype(dtype).itemsize


class ModelIndex:
    def __init__(self, model_dir):
        self.dir = Path(model_dir)
        files = sorted(self.dir.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no .safetensors files in {self.dir}")
        refs = {}
        for f in files:
            refs.update(st.read_header(f)[0])
        self.files = files
        self.groups: dict = {}
        self.ignored: list = []  # tensors outside the text decoder (vision tower etc.)
        for name, ref in refs.items():
            if name.endswith(_AUX):
                continue
            e = Entry(ref, refs.get(name + ".__scale"), refs.get(name + ".__min"))
            m = _LAYER.match(name)
            if m:
                self.groups.setdefault(int(m.group(1)), {})[m.group(2)] = e
            elif _EMBED.match(name):
                self.groups["embed"] = {"weight": e}
            elif _HEAD.match(name):
                self.groups["head"] = {"weight": e}
            elif _NORM.match(name):
                self.groups["norm"] = {"weight": e}
            else:
                self.ignored.append(name)
        if "embed" not in self.groups or "norm" not in self.groups:
            raise ValueError("not a Llama/Qwen-style checkpoint: missing embed_tokens or final norm")
        self.tied = "head" not in self.groups
        if self.tied:
            self.groups["head"] = self.groups["embed"]
        self.n_layers = sum(1 for k in self.groups if isinstance(k, int))
        if sorted(k for k in self.groups if isinstance(k, int)) != list(range(self.n_layers)):
            raise ValueError("layer indices are not contiguous")

    def group_nbytes(self, g, dtype, packed=False):
        """Bytes the group occupies in memory. `packed` leaves quantized
        tensors as stored instead of expanded to `dtype`."""
        return sum(e.disk_bytes if packed and e.scale is not None else e.nbytes(dtype)
                   for e in self.groups[g].values())

    @property
    def quantized(self):
        return any(e.scale is not None for g in self.groups.values() for e in g.values())

    def group_disk_bytes(self, g):
        return sum(e.disk_bytes for e in self.groups[g].values())

    def load_entry(self, e, dtype, rows=None, ids=None, nocache=False):
        """Entry -> float ndarray. `rows` is a slice, `ids` an index array."""
        def rd(ref):
            if ids is not None:
                return st.gather_rows(ref, ids)
            return st.read_raw(ref, rows=rows, nocache=nocache)

        data = rd(e.ref)
        if e.scale is None:
            return st.to_float(data, e.ref.dtype, dtype)
        return quant.dequantize(data, rd(e.scale), rd(e.min) if e.min else None, dtype)

    def load_group(self, g, dtype, nocache=False):
        return {k: self.load_entry(e, dtype, nocache=nocache) for k, e in self.groups[g].items()}

    def load_group_raw(self, g, dtype, nocache=False):
        """Like load_group but leaves every tensor as stored, returning
        {name: (array, st_dtype)} or {name: ((data, scale, min|None), "Q")}
        for a quantized one. The caller converts on the GPU — numpy takes
        seconds to turn a 27B model's layer into floats, MLX does it in a
        view + cast."""
        out = {}
        for k, e in self.groups[g].items():
            if e.scale is None:
                out[k] = (st.read_raw(e.ref, nocache=nocache), e.ref.dtype)
            else:
                out[k] = (tuple(st.read_raw(r, nocache=nocache) if r else None
                                for r in (e.ref, e.scale, e.min)), "Q")
        return out
