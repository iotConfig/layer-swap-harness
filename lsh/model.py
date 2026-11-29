"""Llama/Qwen2-style transformer block as a pure function of its weights.

Pre-norm RMSNorm, RoPE, grouped-query attention, SwiGLU MLP. Stateless on
purpose: the weights arrive as a dict that the caller may drop afterwards.
"""
from __future__ import annotations

import math

import mlx.core as mx


def rms_norm(x, w, eps):
    x32 = x.astype(mx.float32)
    y = x32 * mx.rsqrt(mx.mean(mx.square(x32), axis=-1, keepdims=True) + eps)
    return y.astype(x.dtype) * w


def linear(x, w, key):
    y = x @ w[key + ".weight"].T
    b = w.get(key + ".bias")
    return y if b is None else y + b


def rope(x, pos0, theta):
    """x: (B, heads, T, head_dim). HF convention (rotate halves)."""
    t, hd = x.shape[2], x.shape[3]
    inv = mx.power(theta, -mx.arange(0, hd, 2, dtype=mx.float32) / hd)
    f = mx.arange(pos0, pos0 + t, dtype=mx.float32)[:, None] * inv[None]
    cos, sin = mx.cos(f).astype(x.dtype), mx.sin(f).astype(x.dtype)
    x1, x2 = x[..., : hd // 2], x[..., hd // 2:]
    return mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def final_norm(x, w, eps):
    return rms_norm(x, w, eps)


def block(w, h, past, mask, cfg, li=None, valid=None):
    """Run one block.

    past: (k, v) from earlier tokens or None. mask: additive (B,1,T,total) or
    None. Returns (h, (k_all, v_all), (k_new, v_new), "kv").
    """
    b, t, _ = h.shape
    nh, nkv = cfg.n_heads, cfg.n_kv_heads
    hd = cfg.head_dim
    pos0 = 0 if past is None else past[0].shape[2]

    x = rms_norm(h, w["input_layernorm.weight"], cfg.eps)
    q = linear(x, w, "self_attn.q_proj").reshape(b, t, nh, hd).transpose(0, 2, 1, 3)
    k = linear(x, w, "self_attn.k_proj").reshape(b, t, nkv, hd).transpose(0, 2, 1, 3)
    v = linear(x, w, "self_attn.v_proj").reshape(b, t, nkv, hd).transpose(0, 2, 1, 3)
    q, k = rope(q, pos0, cfg.theta), rope(k, pos0, cfg.theta)
    k_new, v_new = k, v
    if past is not None:
        k = mx.concatenate([past[0], k], axis=2)
        v = mx.concatenate([past[1], v], axis=2)
    kr, vr = k, v
    if nkv != nh:
        kr, vr = mx.repeat(k, nh // nkv, axis=1), mx.repeat(v, nh // nkv, axis=1)
    att = (q @ kr.transpose(0, 1, 3, 2)) * (1.0 / math.sqrt(hd))
    if mask is not None:
        att = att + mask
    att = mx.softmax(att.astype(mx.float32), axis=-1).astype(h.dtype)
    out = (att @ vr).transpose(0, 2, 1, 3).reshape(b, t, cfg.hidden)
    h = h + linear(out, w, "self_attn.o_proj")

    x = rms_norm(h, w["post_attention_layernorm.weight"], cfg.eps)
    g = linear(x, w, "mlp.gate_proj")
    h = h + linear(g * mx.sigmoid(g) * linear(x, w, "mlp.up_proj"), w, "mlp.down_proj")
    return h, (k, v), (k_new, v_new), "kv"
