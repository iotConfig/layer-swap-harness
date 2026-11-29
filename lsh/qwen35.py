"""Qwen3.5 / Qwen3.8 text decoder block (model_type `qwen3_5`), ported from
transformers' modeling_qwen3_5.py.

Two kinds of layer alternate (three linear, one full, repeating):

  full_attention    GQA with RMS-normed q/k, RoPE on the first quarter of each
                    head, and a learned sigmoid gate on the attention output.
                    Per-sequence state: K/V, growing with the sequence.
  linear_attention  Gated DeltaNet: a depthwise causal conv over q/k/v, then a
                    recurrent "delta rule" memory. Per-sequence state: the last
                    kernel-1 conv inputs and one (heads, dk, dv) matrix — fixed
                    size however long the sequence gets.

The reference uses a chunked solver for multi-token passes; this uses the
plain recurrence for everything (same maths, one code path).
"""
from __future__ import annotations

import math

import mlx.core as mx

F32 = mx.float32


def norm(x, w, eps):
    """Qwen3.5 RMSNorm: weight is stored zero-centred, applied as (1 + w)."""
    x32 = x.astype(F32)
    y = x32 * mx.rsqrt(mx.mean(mx.square(x32), axis=-1, keepdims=True) + eps)
    return (y * (1.0 + w.astype(F32))).astype(x.dtype)


def final_norm(x, w, eps):
    return norm(x, w, eps)


def _silu(x):
    return x * mx.sigmoid(x)


def _rope(x, pos0, cfg):
    """Rotate only the first `partial_rotary_factor` of each head. Text-only:
    the three M-RoPE position streams are identical, so this is plain RoPE."""
    t, hd = x.shape[2], x.shape[3]
    rd = int(hd * cfg.extra["partial_rotary_factor"])
    inv = mx.power(cfg.theta, -mx.arange(0, rd, 2, dtype=F32) / rd)
    f = mx.arange(pos0, pos0 + t, dtype=F32)[:, None] * inv[None]
    cos, sin = mx.cos(f).astype(x.dtype), mx.sin(f).astype(x.dtype)
    x1, x2, rest = x[..., : rd // 2], x[..., rd // 2: rd], x[..., rd:]
    return mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], axis=-1)


def _full_attention(w, x, past, mask, cfg):
    b, t, _ = x.shape
    nh, nkv, hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    p = "self_attn."
    qg = (x @ w[p + "q_proj.weight"].T).reshape(b, t, nh, 2 * hd)
    q, gate = qg[..., :hd], qg[..., hd:].reshape(b, t, nh * hd)
    q = norm(q, w[p + "q_norm.weight"], cfg.eps).transpose(0, 2, 1, 3)
    k = norm((x @ w[p + "k_proj.weight"].T).reshape(b, t, nkv, hd),
             w[p + "k_norm.weight"], cfg.eps).transpose(0, 2, 1, 3)
    v = (x @ w[p + "v_proj.weight"].T).reshape(b, t, nkv, hd).transpose(0, 2, 1, 3)
    pos0 = 0 if past is None else past[0].shape[2]
    q, k = _rope(q, pos0, cfg), _rope(k, pos0, cfg)
    new = (k, v)
    if past is not None:
        k = mx.concatenate([past[0], k], axis=2)
        v = mx.concatenate([past[1], v], axis=2)
    kr, vr = mx.repeat(k, nh // nkv, axis=1), mx.repeat(v, nh // nkv, axis=1)
    att = (q @ kr.transpose(0, 1, 3, 2)) * (1.0 / math.sqrt(hd))
    if mask is not None:
        att = att + mask
    att = mx.softmax(att.astype(F32), axis=-1).astype(x.dtype)
    out = (att @ vr).transpose(0, 2, 1, 3).reshape(b, t, nh * hd)
    out = out * mx.sigmoid(gate)
    return out @ w[p + "o_proj.weight"].T, (k, v), new


def _linear_attention(w, x, past, cfg, valid):
    e = cfg.extra
    nk, nv, dk, dv, ker = e["lin_k_heads"], e["lin_v_heads"], e["lin_k_dim"], e["lin_v_dim"], e["conv_kernel"]
    p = "linear_attn."
    if valid is not None:
        x = x * valid  # padding must not write to the recurrent memory
    b, t, _ = x.shape
    mixed = (x @ w[p + "in_proj_qkv.weight"].T).astype(F32)
    z = (x @ w[p + "in_proj_z.weight"].T).reshape(b, t, nv, dv)
    beta = mx.sigmoid((x @ w[p + "in_proj_b.weight"].T).astype(F32))
    a = (x @ w[p + "in_proj_a.weight"].T).astype(F32)

    if past is None:
        conv_state = mx.zeros((b, ker - 1, mixed.shape[-1]), dtype=F32)
        state = mx.zeros((b, nv, dk, dv), dtype=F32)
    else:
        conv_state, state = past
    # depthwise causal conv: out[t] = sum_j weight[c, j] * in[t - (ker-1) + j]
    xc = mx.concatenate([conv_state, mixed], axis=1)
    cw = w[p + "conv1d.weight"].astype(F32).reshape(-1, ker)
    conv = sum(xc[:, j: j + t, :] * cw[:, j] for j in range(ker))
    conv = _silu(conv)
    conv_state = xc[:, -(ker - 1):, :]

    kd = nk * dk
    q = conv[..., :kd].reshape(b, t, nk, dk)
    k = conv[..., kd: 2 * kd].reshape(b, t, nk, dk)
    v = conv[..., 2 * kd:].reshape(b, t, nv, dv)
    g = -mx.exp(w[p + "A_log"].astype(F32)) * mx.logaddexp(a + w[p + "dt_bias"].astype(F32), 0.0)
    decay = mx.exp(g)
    if nv != nk:  # each key head serves nv/nk consecutive value heads
        q, k = mx.repeat(q, nv // nk, axis=2), mx.repeat(k, nv // nk, axis=2)
    q = q * mx.rsqrt(mx.sum(q * q, axis=-1, keepdims=True) + 1e-6) * (dk ** -0.5)
    k = k * mx.rsqrt(mx.sum(k * k, axis=-1, keepdims=True) + 1e-6)

    outs = []
    for i in range(t):
        k_t, v_t, q_t = k[:, i], v[:, i], q[:, i]
        state = state * decay[:, i][..., None, None]
        seen = mx.sum(state * k_t[..., None], axis=-2)          # what memory already predicts
        delta = (v_t - seen) * beta[:, i][..., None]            # write only the correction
        state = state + k_t[..., None] * delta[..., None, :]
        outs.append(mx.sum(state * q_t[..., None], axis=-2))
        if i % 32 == 31:
            mx.eval(state, *outs[-32:])  # keep the lazy graph bounded on long prompts
    core = mx.stack(outs, axis=1)  # (b, t, nv, dv)

    y = core * mx.rsqrt(mx.mean(mx.square(core), axis=-1, keepdims=True) + cfg.eps)
    y = w[p + "norm.weight"].astype(F32) * y * _silu(z.astype(F32))
    out = y.astype(x.dtype).reshape(b, t, nv * dv) @ w[p + "out_proj.weight"].T
    st = (conv_state, state)
    return out, st, st


def block(w, h, past, mask, cfg, li, valid):
    """Returns (h, state, new_state, kind). kind "kv" grows along the time
    axis; kind "fixed" is replaced wholesale each step."""
    x = norm(h, w["input_layernorm.weight"], cfg.eps)
    if cfg.extra["layer_types"][li] == "linear_attention":
        out, state, new = _linear_attention(w, x, past, cfg, valid)
        kind = "fixed"
    else:
        out, state, new = _full_attention(w, x, past, mask, cfg)
        kind = "kv"
    h = h + out
    x = norm(h, w["post_attention_layernorm.weight"], cfg.eps)
    g = x @ w["mlp.gate_proj.weight"].T
    h = h + (_silu(g) * (x @ w["mlp.up_proj.weight"].T)) @ w["mlp.down_proj.weight"].T
    return h, state, new, kind
