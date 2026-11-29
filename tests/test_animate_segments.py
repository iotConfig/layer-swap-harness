"""Animate-2 on clips longer than one segment: segment counts, attention in
slices, and the key/value cache in files. No model is loaded."""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("transformers")
pytest.importorskip("av")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import wan_animate  # noqa: E402


@pytest.mark.parametrize("frames, segment, n", [
    (17, 17, 1), (2, 17, 1), (18, 17, 2), (33, 17, 2), (34, 17, 3),
    (190, 17, 12),   # the whole dance
    (190, 81, 3),
])
def test_segments_share_one_frame_with_the_one_before(frames, segment, n):
    assert wan_animate.segments(frames, segment) == n


def test_attention_takes_several_heads_while_one_head_fits():
    # one head = 100 x 200 x 2 bytes = 40 kB
    assert wan_animate.attention_chunks(100, 200, 2, budget=130_000) == (3, 100)
    assert wan_animate.attention_chunks(100, 200, 2, budget=40_000) == (1, 100)
    assert wan_animate.attention_chunks(100, 200, 2, budget=10**9) == (8, 100)   # never more than 8 heads


def test_attention_takes_slices_of_rows_once_one_head_does_not_fit():
    assert wan_animate.attention_chunks(100, 200, 2, budget=39_999) == (1, 99)
    assert wan_animate.attention_chunks(100, 200, 2, budget=4_000) == (1, 10)
    assert wan_animate.attention_chunks(100, 200, 2, budget=1) == (1, 1)         # never no rows


def test_the_default_budget_is_the_one_the_command_line_sets(monkeypatch):
    monkeypatch.setattr(wan_animate, "SCORE_BYTES", 40_000)
    assert wan_animate.attention_chunks(100, 200, 2) == (1, 100)


def whole(query, key, value, mask=None):
    return torch.nn.functional.scaled_dot_product_attention(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), attn_mask=mask).transpose(1, 2)


@pytest.mark.parametrize("budget", [10**9, 30 * 21 * 4, 7 * 21 * 4, 1])
def test_attention_in_chunks_is_the_same_attention(monkeypatch, budget):
    torch.manual_seed(0)
    query, key, value = torch.randn(1, 30, 5, 8), torch.randn(1, 21, 5, 8), torch.randn(1, 21, 5, 8)
    monkeypatch.setattr(wan_animate, "SCORE_BYTES", budget)
    out = wan_animate.dispatch_attention_fn(query, key, value)
    assert torch.allclose(out, whole(query, key, value), atol=1e-6)


class BlockMask:
    """Stands in for a flex-attention mask: query row q sees keys up to q, and the last two rows see none."""

    @staticmethod
    def mask_mod(b, h, q, kv):
        return (kv <= q) & (q < 28)


@pytest.mark.parametrize("budget", [10**9, 7 * 40 * 4, 1])
def test_a_flex_mask_is_applied_whole_or_in_row_slices(monkeypatch, budget):
    torch.manual_seed(0)
    query, key, value = torch.randn(1, 30, 5, 8), torch.randn(1, 40, 5, 8), torch.randn(1, 40, 5, 8)
    monkeypatch.setattr(wan_animate, "SCORE_BYTES", budget)
    monkeypatch.setattr(wan_animate, "_dense_masks", {})
    out = wan_animate.dispatch_attention_fn(query, key, value, attn_mask=BlockMask(),
                                            backend=wan_animate.twa.AttentionBackendName.FLEX)
    q, kv = torch.arange(30).view(-1, 1), torch.arange(40).view(1, -1)
    dense = BlockMask.mask_mod(0, 0, q, kv)
    dense[28:, 0] = True   # rows that see nothing attend to the first key, as the dense path does
    assert torch.isfinite(out).all()
    assert torch.allclose(out, whole(query, key, value, dense), atol=1e-6)


def test_only_one_dense_mask_is_kept_however_many_mask_objects_pass_through(monkeypatch):
    # The pipeline makes new mask objects as it goes. Kept one per object, the dense copies filled a
    # 24 GB card by the second segment of a clip.
    torch.manual_seed(0)
    query, key, value = torch.randn(1, 30, 5, 8), torch.randn(1, 40, 5, 8), torch.randn(1, 40, 5, 8)
    monkeypatch.setattr(wan_animate, "SCORE_BYTES", 10**9)
    kept = {}
    monkeypatch.setattr(wan_animate, "_dense_masks", kept)
    flex = wan_animate.twa.AttentionBackendName.FLEX
    masks = [BlockMask() for _ in range(5)]   # all alive at once, so no two share an id
    for m in masks:
        wan_animate.dispatch_attention_fn(query, key, value, attn_mask=m, backend=flex)
    assert sum(torch.is_tensor(v) for v in kept.values()) == 1
    assert kept["for"] is masks[-1]


def test_a_different_mask_object_gets_its_own_mask_not_the_last_ones(monkeypatch):
    class SeesEverything:
        @staticmethod
        def mask_mod(b, h, q, kv):
            return (kv >= 0) & (q >= 0)

    torch.manual_seed(0)
    query, key, value = torch.randn(1, 30, 5, 8), torch.randn(1, 40, 5, 8), torch.randn(1, 40, 5, 8)
    monkeypatch.setattr(wan_animate, "SCORE_BYTES", 10**9)
    monkeypatch.setattr(wan_animate, "_dense_masks", {})
    flex = wan_animate.twa.AttentionBackendName.FLEX
    blocked = wan_animate.dispatch_attention_fn(query, key, value, attn_mask=BlockMask(), backend=flex)
    free = wan_animate.dispatch_attention_fn(query, key, value, attn_mask=SeesEverything(), backend=flex)
    assert torch.allclose(free, whole(query, key, value), atol=1e-6)
    assert not torch.allclose(free, blocked, atol=1e-6)


@pytest.fixture
def kv_cache(tmp_path, monkeypatch):
    cls = wan_animate.twa.WanAnimate2KVLayerCache
    for name in ("store", "get", "clear"):
        monkeypatch.setattr(cls, name, getattr(cls, name))   # put the class back afterwards
    wan_animate.kv_cache_to_disk(str(tmp_path))

    def make():
        c = cls.__new__(cls)
        c.key = c.value = None
        return c

    return make, tmp_path


def test_the_kv_cache_round_trips_through_a_file(kv_cache):
    make, folder = kv_cache
    a, b = make(), make()
    ka, va = torch.randn(1, 6, 4, dtype=torch.float32), torch.randn(1, 6, 2, dtype=torch.float32)
    kb, vb = ka + 1, va + 1
    a.store(ka, va)
    b.store(kb, vb)
    assert len(os.listdir(folder)) == 2                      # one file per layer
    assert all(os.path.getsize(folder / f) == ka.numel() * 4 + va.numel() * 4 for f in os.listdir(folder))
    assert a.key is True and a.value is True                 # markers: the tensors are not held
    key, value = (t.clone() for t in a.get())
    assert torch.equal(key, ka) and torch.equal(value, va)
    key, value = (t.clone() for t in b.get())                # the second layer did not overwrite the first
    assert torch.equal(key, kb) and torch.equal(value, vb)
    key, value = (t.clone() for t in a.get())                # and a file can be read again on the next pass
    assert torch.equal(key, ka) and torch.equal(value, va)


def test_the_kv_cache_keeps_bfloat16(kv_cache):
    make, _ = kv_cache
    c = make()
    k, v = torch.randn(2, 3, dtype=torch.bfloat16), torch.randn(2, 5, dtype=torch.bfloat16)
    c.store(k, v)
    key, value = c.get()
    assert key.dtype == value.dtype == torch.bfloat16
    assert torch.equal(key, k) and torch.equal(value, v)


def test_clearing_the_kv_cache_removes_its_file(kv_cache):
    make, folder = kv_cache
    c = make()
    with pytest.raises(RuntimeError, match="empty"):
        c.get()
    c.clear()                                                # clearing an empty cache is not an error
    c.store(torch.zeros(1, 2), torch.zeros(1, 2))
    c.clear()
    assert os.listdir(folder) == [] and c.key is None


def test_driving_frames_come_from_an_npz_as_they_were_given(tmp_path):
    import numpy as np
    video = np.arange(2 * 4 * 6 * 3, dtype=np.uint8).reshape(2, 4, 6, 3)
    path = str(tmp_path / "driving.npz")
    np.savez(path, video=video)
    frames = wan_animate.driving_frames(path)
    assert [f.size for f in frames] == [(6, 4), (6, 4)]          # PIL: width, height
    assert np.array_equal(np.stack([np.asarray(f) for f in frames]), video)


@pytest.mark.parametrize("video", ["float", "gray"])
def test_an_npz_that_is_not_frames_is_refused(tmp_path, video):
    import numpy as np
    bad = np.zeros((2, 4, 6, 3), dtype=np.float32) if video == "float" else np.zeros((2, 4, 6), dtype=np.uint8)
    path = str(tmp_path / "driving.npz")
    np.savez(path, video=bad)
    with pytest.raises(SystemExit, match="uint8"):
        wan_animate.driving_frames(path)
