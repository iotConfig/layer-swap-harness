"""scripts/generic.py: the rules it applies to a model it knows nothing about,
and a tiny random language model run through it from disk groups."""
import argparse
import inspect
import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")
if not (torch.backends.mps.is_available() or torch.cuda.is_available()):
    pytest.skip("the offloading path swaps groups onto a GPU", allow_module_level=True)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import generic  # noqa: E402
from lsh import st  # noqa: E402

import numpy as np  # noqa: E402


def test_stored_dtype_is_the_one_holding_most_bytes(tmp_path):
    st.write_safetensors(tmp_path / "a.safetensors", {"w": np.zeros((64, 64), np.float16),
                                                      "ids": np.zeros(8, np.int64)})
    st.write_safetensors(tmp_path / "b.safetensors", {"b": np.zeros(16, np.float32)})
    assert generic.stored_dtype(str(tmp_path)) is torch.float16
    assert generic.stored_dtype(str(tmp_path / "missing")) is None
    (tmp_path / "empty").mkdir()
    assert generic.stored_dtype(str(tmp_path / "empty")) is None


def test_offload_kind_follows_where_the_blocks_are():
    lin = lambda: torch.nn.Linear(64, 64)

    class Flat(torch.nn.Module):  # a diffusion transformer: blocks directly under it
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 4)
            self.blocks = torch.nn.ModuleList(lin() for _ in range(6))

    class Nested(torch.nn.Module):  # a language model: the blocks are two levels down
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.decoder = Flat()
            self.head = torch.nn.Linear(4, 4)

    class Heavy(torch.nn.Module):  # blocks directly under it, but most weight elsewhere
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Embedding(4096, 64)
            self.blocks = torch.nn.ModuleList(lin() for _ in range(2))

    class Spread(torch.nn.Module):  # two towers, neither holding most of it
        def __init__(self):
            super().__init__()
            self.a, self.b = Flat(), Flat()

    proj = 4 * 4 + 4
    assert generic.offload_plan(Flat()) == ("block_level", [], proj * 4)
    assert generic.offload_plan(Nested()) == ("block_level", ["model", "decoder"], 2 * proj * 4)
    assert generic.offload_plan(Heavy()) == ("leaf_level", [], 0)
    assert generic.offload_plan(Spread()) == ("leaf_level", [], 0)
    assert generic.offload_plan(torch.nn.Identity()) == ("leaf_level", [], 0)


def test_call_arguments_keep_what_was_given_and_refuse_what_the_pipeline_lacks():
    def call(self, prompt, width=1280, num_frames=81, guidance_scale=5.0):
        pass

    params = inspect.signature(call).parameters
    assert generic.call_arguments(params, {"prompt": "a fox", "width": None, "num_frames": 17}, {"guidance_scale": 1}) \
        == {"prompt": "a fox", "num_frames": 17, "guidance_scale": 1}
    with pytest.raises(SystemExit, match=r"no image, sigmas\. It accepts: prompt, width"):
        generic.call_arguments(params, {"prompt": "x", "image": object()}, {"sigmas": [1]})

    def open_ended(self, prompt, **kwargs):
        pass

    assert "image" in generic.call_arguments(inspect.signature(open_ended).parameters, {"image": 1}, {})


def test_extra_arguments_are_json_where_they_parse():
    assert generic.parse_extra(["guidance_scale_2=1", "sigmas=[1.0, 0.5]", "mode=fast", "flag=true"]) == \
        {"guidance_scale_2": 1, "sigmas": [1.0, 0.5], "mode": "fast", "flag": True}
    assert generic.parse_extra(None) == {}
    with pytest.raises(SystemExit, match="name=value"):
        generic.parse_extra(["steps"])


@pytest.fixture(scope="module")
def tiny_llm(tmp_path_factory):
    """A random GPT-2: not a layout lsh reads, input and output embeddings tied."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    folder = str(tmp_path_factory.mktemp("gpt"))
    words = ["<unk>", "<eos>"] + [f"w{i}" for i in range(62)]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>",
                                         eos_token="<eos>").save_pretrained(folder)
    torch.manual_seed(0)
    config = transformers.GPT2Config(vocab_size=len(words), n_embd=32, n_layer=3, n_head=2, n_positions=64,
                                     bos_token_id=1, eos_token_id=1)
    transformers.GPT2LMHeadModel(config).save_pretrained(folder)
    return folder


def generate(folder, off, big_gb, groups="auto"):
    a = argparse.Namespace(model=folder, prompt="w1 w2 w3 w4", plan=False, big_gb=big_gb, raw=True,
                           max_new_tokens=8, groups=groups)
    return generic.run_llm(a, str(off))


def test_an_unknown_language_model_gives_the_same_tokens_from_disk_groups(tiny_llm, tmp_path, capsys):
    """Whole on the GPU against one block, and one leaf layer, at a time from
    disk. The tied embeddings are the trap: two groups that share a weight once
    wrote a file of zeros for the second (see untie_shared), silently - this
    test failed with an empty answer before that function existed."""
    whole = generate(tiny_llm, tmp_path / "unused", big_gb=1.5)
    assert "GPU, whole" in capsys.readouterr().out and not (tmp_path / "unused").exists()
    assert whole.split()

    by_block = generate(tiny_llm, tmp_path / "block", big_gb=0)
    out = capsys.readouterr().out
    assert "one block at a time (blocks under transformer)" in out and "shared between layers copied" in out
    assert any(f.endswith(".safetensors") for f in os.listdir(tmp_path / "block" / "model" / "nested"))
    assert by_block == whole

    by_leaf = generate(tiny_llm, tmp_path / "leaf", big_gb=0, groups="leaf")
    assert "one leaf layer at a time" in capsys.readouterr().out
    assert any(f.endswith(".safetensors") for f in os.listdir(tmp_path / "leaf" / "model"))
    assert by_leaf == whole


def test_groups_block_is_refused_only_for_a_component_going_to_disk_without_blocks():
    with pytest.raises(SystemExit, match="no lists of blocks"):
        generic.place("x", torch.nn.Linear(8, 8), "/nowhere", big_gb=0, plan=True, groups="block")
    # the same component small enough for the GPU needs no blocks (Codex on #6)
    assert generic.place("x", torch.nn.Linear(8, 8), "/nowhere", big_gb=1.5, plan=True, groups="block") == "gpu"


def test_every_result_of_a_batched_call_gets_its_own_file():
    assert generic.output_paths("clips/out.mp4", 1) == ["clips/out.mp4"]
    assert generic.output_paths("clips/out.mp4", 2) == ["clips/out-0.mp4", "clips/out-1.mp4"]
    assert generic.output_paths("out.mp4", 1, ".png") == ["out.png"]
    assert generic.output_paths("out.mp4", 3, ".png") == ["out-0.png", "out-1.png", "out-2.png"]


def test_reading_a_video_stops_at_the_limit(tmp_path):
    av = pytest.importorskip("av")
    path = str(tmp_path / "v.mp4")
    with av.open(path, "w") as container:
        stream = container.add_stream("mpeg4", rate=8)
        stream.width, stream.height, stream.pix_fmt = 32, 32, "yuv420p"
        for i in range(12):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), i * 20, np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    assert len(generic.read_video(path, 5)) == 5
    assert len(generic.read_video(path, None)) == 12
    assert generic.read_video(path, 5)[0].size == (32, 32)


def test_call_arguments_are_logged_even_when_they_hold_images_or_frames():
    """A list of video frames in the call once went to json.dumps as it was and
    stopped the run before the pipeline was called (Codex on #6)."""
    import json
    from PIL import Image
    frames = [Image.new("RGB", (8, 6)) for _ in range(17)]
    shown = generic.loggable({"prompt": "a fox", "num_frames": 17, "sigmas": [1.0, 0.5, 0.25, 0.1, 0.0],
                              "video": frames, "image": frames[0], "pair": frames[:2],
                              "attention_kwargs": {"scale": 1}})
    assert json.loads(json.dumps(shown)) == {
        "prompt": "a fox", "num_frames": 17, "sigmas": [1.0, 0.5, 0.25, 0.1, 0.0],
        "video": "<17 x Image>", "image": "<Image 8x6>", "pair": ["<Image 8x6>", "<Image 8x6>"],
        "attention_kwargs": {"scale": 1}}


def test_run_py_sends_the_unknown_language_model_to_generic(tiny_llm):
    import run
    assert run.pick(tiny_llm, [], "/nowhere") == ("generic", tiny_llm)
