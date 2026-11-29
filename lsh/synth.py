"""Generate a random Llama-style checkpoint, and convert checkpoints to q8/q4.

The synthetic model exists so the harness can be tested and benchmarked with
no download: it has the real tensor names and a sharded layout, and uses a
byte-level tokenizer.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from . import index, quant, st


def make_synthetic(out_dir, layers=4, hidden=64, heads=4, kv_heads=2, inter=None,
                   vocab=256, dtype="float16", seed=0, tied=False, bias=True, shards=2):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    inter = inter or hidden * 4
    rng = np.random.default_rng(seed)
    hd = hidden // heads
    dt = np.dtype(dtype)

    def mat(o, i):
        return (rng.standard_normal((o, i), dtype=np.float32) / np.sqrt(i)).astype(dt)

    def vec(n, base=0.0):
        return (base + 0.1 * rng.standard_normal(n, dtype=np.float32)).astype(dt)

    per_shard = -(-layers // shards)
    files = [dict() for _ in range(shards)]
    files[0]["model.embed_tokens.weight"] = mat(vocab, hidden) * np.float32(np.sqrt(hidden)).astype(dt)
    for li in range(layers):
        t, p = files[li // per_shard], f"model.layers.{li}."
        for name, o in (("q", hidden), ("k", kv_heads * hd), ("v", kv_heads * hd)):
            t[p + f"self_attn.{name}_proj.weight"] = mat(o, hidden)
            if bias:
                t[p + f"self_attn.{name}_proj.bias"] = vec(o)
        t[p + "self_attn.o_proj.weight"] = mat(hidden, hidden)
        t[p + "mlp.gate_proj.weight"] = mat(inter, hidden)
        t[p + "mlp.up_proj.weight"] = mat(inter, hidden)
        t[p + "mlp.down_proj.weight"] = mat(hidden, inter)
        t[p + "input_layernorm.weight"] = vec(hidden, 1.0)
        t[p + "post_attention_layernorm.weight"] = vec(hidden, 1.0)
    files[-1]["model.norm.weight"] = vec(hidden, 1.0)
    if not tied:
        files[-1]["lm_head.weight"] = mat(vocab, hidden)
    for n, t in enumerate(files):
        st.write_safetensors(out / f"model-{n + 1:05d}-of-{shards:05d}.safetensors", t)
    (out / "config.json").write_text(json.dumps({
        "model_type": "llama", "hidden_size": hidden, "num_hidden_layers": layers,
        "num_attention_heads": heads, "num_key_value_heads": kv_heads,
        "intermediate_size": inter, "vocab_size": vocab, "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0, "tie_word_embeddings": tied, "lsh_tokenizer": "bytes",
    }, indent=1))
    return out


def convert(src_dir, dst_dir, bits, log=None):
    """Rewrite a checkpoint with 2-D weight matrices quantized to 8 or 4 bits.
    Streams one tensor at a time."""
    assert bits in (4, 8)
    src, dst = Path(src_dir), Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.suffix != ".safetensors":
            shutil.copy2(f, dst / f.name)
    shards = sorted(src.glob("*.safetensors"))
    names = set().union(*(st.read_header(f)[0] for f in shards))
    tied = not any(index._HEAD.match(n) for n in names)
    for f in shards:
        refs, meta = st.read_header(f)
        if any(n.endswith(".__scale") for n in refs):
            raise ValueError(f"{f} is already quantized")
        specs, memo = [], {}

        def q(ref, four):
            if memo.get("name") != ref.name:
                raw = st.read_raw(ref)
                conv = lambda c, dt=ref.dtype: st.to_float(c, dt, np.float32)
                memo.clear()
                memo.update(name=ref.name,
                            out=quant.quantize_q4(raw, conv) if four else quant.quantize_q8(raw, conv))
                if log:
                    log(f"{f.name}: {ref.name} {ref.shape}")
            return memo["out"]

        for name, ref in refs.items():
            is_mat = len(ref.shape) == 2 and name.endswith("weight") and ref.dtype in ("F32", "F16", "BF16")
            # Only the swapped groups are quantized. An untied embedding is
            # read a few rows at a time, so packing it would cost quality and
            # save no I/O; tensors outside the text decoder are copied as-is.
            is_mat = is_mat and bool(index._LAYER.match(name) or index._HEAD.match(name)
                                     or (tied and index._EMBED.match(name)))
            if not is_mat:
                specs.append((name, ref.dtype, ref.shape, lambda ref=ref: st.read_raw(ref)))
                continue
            o, i = ref.shape
            if bits == 4 and i % quant.GROUP == 0:
                g = i // quant.GROUP
                specs.append((name, "U8", (o, i // 2), lambda ref=ref: q(ref, True)[0]))
                specs.append((name + ".__scale", "F16", (o, g), lambda ref=ref: q(ref, True)[1]))
                specs.append((name + ".__min", "F16", (o, g), lambda ref=ref: q(ref, True)[2]))
            else:
                specs.append((name, "I8", (o, i), lambda ref=ref: q(ref, False)[0]))
                specs.append((name + ".__scale", "F16", (o, 1), lambda ref=ref: q(ref, False)[1]))
        st.write_safetensors(dst / f.name, specs, {**meta, "lsh_quant": bits})
    return dst
