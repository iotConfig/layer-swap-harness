"""Qwen3.5/3.8 architecture, checked against the reference `transformers`
implementation. tests/data/qwen35-tiny was produced by
scripts/make_qwen35_ref.py (random weights, real tensor names, plus a vision
tower that must be ignored); ref.npz holds what transformers computed."""
from pathlib import Path

import numpy as np
import pytest

from lsh.engine import MB, Engine
from lsh.index import Config, ModelIndex
from lsh.kv import KVCache

MODEL = Path(__file__).parent / "data" / "qwen35-tiny"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="run scripts/make_qwen35_ref.py tests/data/qwen35-tiny")


@pytest.fixture(scope="module")
def ref():
    return np.load(MODEL / "ref.npz")


def gen(prompts, n=12, **kw):
    eng = Engine(MODEL, **kw)
    outs, timing = eng.generate(prompts, n)
    s = eng.stats()
    eng.close()
    return outs, s, timing


def test_index_takes_only_the_text_decoder():
    idx, cfg = ModelIndex(MODEL), Config.load(MODEL)
    assert cfg.arch == "qwen3_5" and idx.n_layers == cfg.n_layers == 8
    assert any("visual" in n for n in idx.ignored)
    assert idx.groups["norm"]["weight"].ref.name == "model.language_model.norm.weight"
    assert "linear_attn.conv1d.weight" in idx.groups[0] and "self_attn.q_norm.weight" in idx.groups[3]


@pytest.mark.parametrize("i", [0, 1, 2])
def test_logits_match_transformers(ref, i):
    ids = ref[f"prompt{i}"]
    eng = Engine(MODEL)
    got = eng.forward(ids[None], KVCache(8), np.ones((1, len(ids)), bool))[0]
    eng.close()
    want = ref[f"logits{i}"]
    assert np.abs(got - want).max() < 2e-3 * np.abs(want).max()
    assert got.argmax() == want.argmax()


@pytest.mark.parametrize("i", [0, 1, 2])
def test_greedy_generation_matches_transformers(ref, i):
    outs, _, _ = gen([ref[f"prompt{i}"].tolist()])
    assert outs[0] == ref[f"tokens{i}"].tolist()


def test_constrained_matches_unconstrained_and_swaps(ref):
    prompts = [ref["prompt0"].tolist(), ref["prompt1"].tolist()]
    base, s0, _ = gen(prompts)
    assert s0["evictions"] == 0
    idx = ModelIndex(MODEL)
    biggest = max(idx.group_nbytes(i, np.float32) for i in range(8)) / MB
    for mult in (1.01, 2.6):
        outs, s, _ = gen(prompts, budget_mb=biggest * mult)
        assert outs == base and s["evictions"] > 0
        assert s["store_high_water_mb"] <= biggest * mult + 1e-9


def test_batched_left_padding_matches_single(ref):
    prompts = [ref["prompt0"].tolist(), ref["prompt1"].tolist()]
    batched, _, _ = gen(prompts)
    assert batched[0] == ref["tokens0"].tolist() and batched[1] == ref["tokens1"].tolist()


def test_state_spill_matches_resident(ref):
    prompts = [ref["prompt0"].tolist()]
    outs, _, t = gen(prompts, kv_budget_mb=0.001)
    assert t["kv"]["spilled"] and outs[0] == ref["tokens0"].tolist()


def test_float16_weights_still_match_reference_tokens(ref):
    outs, s, _ = gen([ref["prompt0"].tolist()], dtype="float16", n=6)
    assert s["dtype"] == "float16" and outs[0] == ref["tokens0"].tolist()[:6]
