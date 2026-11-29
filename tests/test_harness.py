import json

import numpy as np
import pytest

from lsh import quant, st
from lsh.engine import MB, Engine
from lsh.index import Config, ModelIndex
from lsh.kv import KVCache
from lsh.store import BudgetError, LayerStore
from lsh.synth import convert, make_synthetic

PROMPTS = [list(b"hello world, this is a test"), list(b"layer swap")]


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return make_synthetic(tmp_path_factory.mktemp("m") / "tiny", layers=6, hidden=64,
                          heads=4, kv_heads=2, vocab=300, seed=1)


def run(model, prompts=PROMPTS, n=10, **kw):
    eng = Engine(model, **kw)
    outs, timing = eng.generate(prompts, n)
    s = eng.stats()
    eng.close()
    return outs, s, timing


# ---- an independent numpy implementation: no KV cache, no batching, no MLX ----
def ref_logits(model, ids):
    cfg, idx = Config.load(model), ModelIndex(model)
    f64 = np.float64

    def rms(x, w):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + cfg.eps) * w

    h = idx.load_entry(idx.groups["embed"]["weight"], f64)[ids]
    t, nh, nkv = len(ids), cfg.n_heads, cfg.n_kv_heads
    hd = cfg.hidden // nh
    inv = cfg.theta ** (-np.arange(0, hd, 2) / hd)
    ang = np.arange(t)[:, None] * inv[None]
    cos, sin = np.cos(ang), np.sin(ang)

    def rope(x):  # (heads, T, hd)
        a, b = x[..., : hd // 2], x[..., hd // 2:]
        return np.concatenate([a * cos - b * sin, b * cos + a * sin], -1)

    for li in range(cfg.n_layers):
        w = idx.load_group(li, f64)
        x = rms(h, w["input_layernorm.weight"])
        proj = lambda n: x @ w[f"self_attn.{n}_proj.weight"].T + w[f"self_attn.{n}_proj.bias"]
        q = rope(proj("q").reshape(t, nh, hd).transpose(1, 0, 2))
        k = rope(proj("k").reshape(t, nkv, hd).transpose(1, 0, 2))
        v = proj("v").reshape(t, nkv, hd).transpose(1, 0, 2)
        k, v = np.repeat(k, nh // nkv, 0), np.repeat(v, nh // nkv, 0)
        att = q @ k.transpose(0, 2, 1) / np.sqrt(hd)
        att = np.where(np.tril(np.ones((t, t), bool)), att, -np.inf)
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        h = h + (att @ v).transpose(1, 0, 2).reshape(t, -1) @ w["self_attn.o_proj.weight"].T
        x = rms(h, w["post_attention_layernorm.weight"])
        g = x @ w["mlp.gate_proj.weight"].T
        h = h + (g / (1 + np.exp(-g)) * (x @ w["mlp.up_proj.weight"].T)) @ w["mlp.down_proj.weight"].T
    x = rms(h[-1], idx.load_group("norm", f64)["weight"])
    return x @ idx.load_entry(idx.groups["head"]["weight"], f64).T


# ---- file format ----
def test_safetensors_roundtrip_and_row_reads(tmp_path):
    a = np.arange(60, dtype=np.float32).reshape(12, 5)
    b = np.arange(7, dtype=np.int8)
    st.write_safetensors(tmp_path / "x.safetensors", {"a": a, "b": b}, {"k": "v"})
    refs, meta = st.read_header(tmp_path / "x.safetensors")
    assert meta == {"k": "v"}
    assert np.array_equal(st.read_raw(refs["a"]), a)
    assert np.array_equal(st.read_raw(refs["b"], nocache=True), b)
    assert np.array_equal(st.read_raw(refs["a"], rows=slice(3, 9)), a[3:9])
    assert np.array_equal(st.gather_rows(refs["a"], [11, 0, 11]), a[[11, 0, 11]])


def test_bf16_decodes_to_the_right_floats():
    x = np.array([1.0, -2.5, 0.15625, 3e4], np.float32)
    bf16 = (x.view(np.uint32) >> 16).astype(np.uint16)
    assert np.allclose(st.to_float(bf16, "BF16", np.float32), x, rtol=1e-2)


def test_index_groups_sharded_checkpoint_by_layer(model):
    idx = ModelIndex(model)
    assert len(idx.files) == 2 and idx.n_layers == 6 and not idx.tied
    assert set(idx.groups) == {0, 1, 2, 3, 4, 5, "embed", "norm", "head"}
    assert "self_attn.q_proj.weight" in idx.groups[3] and "mlp.down_proj.weight" in idx.groups[3]


def test_bf16_checkpoint_matches_the_same_weights_stored_as_f32(tmp_path):
    # Real checkpoints are BF16, which the store converts on the GPU (uint16 view).
    src = make_synthetic(tmp_path / "f16", layers=2, hidden=32, heads=4, kv_heads=2, vocab=300, shards=1)
    refs, _ = st.read_header(next(src.glob("*.safetensors")))
    bf, f32 = [], {}
    for name, ref in refs.items():
        raw = (st.read_raw(ref).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        bf.append((name, "BF16", ref.shape, lambda raw=raw: raw))
        f32[name] = st.to_float(raw, "BF16", np.float32)
    for d, tensors in (("bf16", bf), ("f32", f32)):
        (tmp_path / d).mkdir()
        (tmp_path / d / "config.json").write_text((src / "config.json").read_text())
        st.write_safetensors(tmp_path / d / "model.safetensors", tensors)
    assert run(tmp_path / "bf16")[0] == run(tmp_path / "f32")[0]
    eng = Engine(tmp_path / "bf16")
    a = np.array(eng.store.get(0)["mlp.up_proj.weight"])
    eng.close()
    assert np.array_equal(a, f32["model.layers.0.mlp.up_proj.weight"])


# ---- correctness of the forward pass itself ----
def test_matches_independent_numpy_reference(model):
    ids = PROMPTS[0]
    eng = Engine(model)
    got = eng.forward(np.array([ids]), KVCache(6), np.ones((1, len(ids)), bool))[0]
    eng.close()
    want = ref_logits(model, ids)
    assert np.abs(got - want).max() < 2e-3 * np.abs(want).max()
    assert got.argmax() == want.argmax()


def test_incremental_kv_decoding_matches_full_recompute(model):
    outs, _, _ = run(model, [PROMPTS[0]], n=6)
    ids = list(PROMPTS[0])
    for tok in outs[0]:
        assert int(ref_logits(model, ids).argmax()) == tok
        ids.append(tok)


# ---- the point of the project: constrained == unconstrained ----
def test_constrained_run_swaps_and_matches_unconstrained(model):
    base, s0, _ = run(model)
    assert s0["evictions"] == 0 and s0["layer_loads"] == 7  # 6 layers + head, once each
    layer_mb = ModelIndex(model).group_nbytes(0, np.float32) / MB
    for budget in (layer_mb * 1.01, layer_mb * 2.5, layer_mb * 4.2):
        outs, s, _ = run(model, budget_mb=budget)
        assert outs == base
        assert s["evictions"] > 0 and s["layer_loads"] > 7
        assert s["store_high_water_mb"] <= budget + 1e-9


def test_more_budget_means_fewer_loads(model):
    layer_mb = ModelIndex(model).group_nbytes(0, np.float32) / MB
    loads = [run(model, budget_mb=layer_mb * m)[1]["layer_loads"] for m in (1.01, 3.1, 5.1)]
    assert loads[0] > loads[1] > loads[2]


def test_prefetch_does_not_change_output_and_is_used(model):
    layer_mb = ModelIndex(model).group_nbytes(0, np.float32) / MB
    on, s_on, _ = run(model, budget_mb=layer_mb * 2.5)
    off, s_off, _ = run(model, budget_mb=layer_mb * 2.5, prefetch=False)
    assert on == off
    assert s_on["prefetched_loads"] > 0 and s_off["prefetched_loads"] == 0


def test_budget_smaller_than_a_layer_is_refused(model):
    with pytest.raises(BudgetError):
        Engine(model, budget_mb=0.01)


def test_streamed_head_when_it_does_not_fit(tmp_path):
    # vocab large enough that lm_head is bigger than a layer
    m = make_synthetic(tmp_path / "bigvocab", layers=3, hidden=32, heads=4, kv_heads=2, vocab=4000)
    idx = ModelIndex(m)
    layer, head = idx.group_nbytes(0, np.float32), idx.group_nbytes("head", np.float32)
    assert head > 2 * layer
    base, _, _ = run(m)
    outs, s, _ = run(m, budget_mb=layer * 1.5 / MB)
    assert s["stream_head"] and outs == base
    assert s["store_high_water_mb"] <= layer * 1.5 / MB


def test_tied_embeddings(tmp_path):
    m = make_synthetic(tmp_path / "tied", layers=2, hidden=32, heads=4, kv_heads=4, vocab=300, tied=True)
    assert ModelIndex(m).tied
    base, _, _ = run(m)
    assert run(m, budget_mb=ModelIndex(m).group_nbytes(0, np.float32) * 1.1 / MB)[0] == base


# ---- batching and KV ----
def test_batched_prompts_match_running_them_one_at_a_time(model):
    batched, _, _ = run(model)
    assert batched == [run(model, [p])[0][0] for p in PROMPTS]


def test_kv_spill_to_disk_matches_resident(model):
    base, _, t0 = run(model)
    outs, _, t = run(model, kv_budget_mb=0.001)
    assert not t0["kv"]["spilled"] and t["kv"]["spilled"] and t["kv"]["disk_mb"] > 0
    assert outs == base


def test_float16_compute_runs(model):
    outs, s, _ = run(model, dtype="float16", n=4)
    assert s["dtype"] == "float16" and all(len(o) == 4 for o in outs)


# ---- eviction policy ----
def test_store_pins_early_layers_instead_of_thrashing(model):
    idx = ModelIndex(model)
    size = idx.group_nbytes(0, np.float32)
    s = LayerStore(idx, list(range(6)), np.dtype(np.float32), budget=size * 3 + 1, prefetch=False)
    for _ in range(3):
        for g in range(6):
            s.get(g)
    # 3 slots over a 6-cycle: after the cold pass, 3 hits and 3 loads per cycle.
    # (LRU would score 0 hits here — it always evicts the layer needed next.)
    assert s.hits == 3 * 2 and len(s.loads) == 6 + 3 * 2
    assert s.high_water <= size * 3 + 1
    s.close()


# ---- quantization ----
def test_quantization_error_bounds():
    w = np.random.default_rng(0).standard_normal((40, 64)).astype(np.float32)
    d8 = quant.dequantize(*quant.quantize_q8(w), None, np.float32)
    assert np.abs(d8 - w).max() <= np.abs(w).max() / 127
    d4 = quant.dequantize(*quant.quantize_q4(w), np.float32)
    assert np.abs(d4 - w).max() <= (w.max() - w.min()) / 15
    # row subsets dequantize the same as the full matrix
    data, sc, mn = quant.quantize_q4(w)
    assert np.array_equal(quant.dequantize(data[5:9], sc[5:9], mn[5:9], np.float32), d4[5:9])


@pytest.mark.parametrize("bits", [8, 4])
def test_gpu_dequantize_matches_numpy(bits):
    import mlx.core as mx
    from lsh.store import Packed
    w = np.random.default_rng(0).standard_normal((40, 64)).astype(np.float32)
    parts = quant.quantize_q4(w) if bits == 4 else quant.quantize_q8(w) + (None,)
    want = quant.dequantize(*parts, np.float32)
    p = Packed(*parts, mx.float32)
    assert np.allclose(np.array(p.dense()), want, atol=1e-6)
    assert np.allclose(np.array(p.dense(5, 9)), want[5:9], atol=1e-6)


def test_bf16_source_quantizes_like_f32():
    w = np.random.default_rng(0).standard_normal((40, 64)).astype(np.float32)
    bf = (w.view(np.uint32) >> 16).astype(np.uint16)
    exact = st.to_float(bf, "BF16", np.float32)
    a = quant.quantize_q4(bf, lambda c: st.to_float(c, "BF16", np.float32))
    assert all(np.array_equal(x, y) for x, y in zip(a, quant.quantize_q4(exact)))


@pytest.mark.parametrize("bits", [8, 4])
def test_packed_residency_matches_expanded_and_holds_more_layers(model, tmp_path, bits):
    q = convert(model, tmp_path / f"q{bits}", bits)
    idx = ModelIndex(q)
    dense, packed = (idx.group_nbytes(0, np.float32, p) / MB for p in (False, True))
    assert packed < dense * (0.3 if bits == 8 else 0.22)
    budget = dense * 2.2
    base, _, _ = run(q)
    out_f, s_f, _ = run(q, budget_mb=budget, packed=False)
    out_p, s_p, _ = run(q, budget_mb=budget, packed=True)
    assert out_f == base and out_p == base
    assert s_p["packed"] and not s_f["packed"]
    assert s_p["layer_loads"] < s_f["layer_loads"]
    assert s_p["store_high_water_mb"] <= budget


@pytest.mark.parametrize("bits", [8, 4])
def test_converted_model_is_smaller_and_self_consistent(model, tmp_path, bits):
    q = convert(model, tmp_path / f"q{bits}", bits)
    size = lambda d: sum(f.stat().st_size for f in d.glob("*.safetensors"))
    assert size(q) < size(model) * (0.62 if bits == 8 else 0.45)
    assert json.loads((q / "config.json").read_text())["hidden_size"] == 64
    base, _, _ = run(q)
    layer_mb = ModelIndex(q).group_nbytes(0, np.float32) / MB
    outs, s, _ = run(q, budget_mb=layer_mb * 1.5)
    assert outs == base and s["evictions"] > 0
    # 8-bit stays close to the float model's logits
    if bits == 8:
        ids = PROMPTS[0]
        f = lambda m: Engine(m).forward(np.array([ids]), KVCache(6), np.ones((1, len(ids)), bool))[0]
        a, b = f(model), f(q)
        assert np.corrcoef(a, b)[0, 1] > 0.99
