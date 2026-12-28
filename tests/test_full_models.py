"""The full (not distilled) LTX-2.5 and Animate-2 models: which settings and which pipeline a run gets.
No model is loaded."""
import json
import os
import sys

import pytest

# The runners need the video stack, which the harness itself does not declare.
torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("transformers")
pytest.importorskip("av")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import ltx25  # noqa: E402
import wan_animate  # noqa: E402


def test_distilled_ltx_keeps_its_schedule_and_runs_unguided():
    folder, call, steps, per_step = ltx25.denoise_settings(False, None)
    assert (folder, steps, per_step) == ("transformer", len(ltx25.DISTILLED_SIGMA_VALUES), 1)
    assert call["sigmas"] == ltx25.DISTILLED_SIGMA_VALUES
    assert call["guidance_scale"] == 1.0 and call["stg_scale"] == 0.0 and call["modality_scale"] == 1.0


def test_full_ltx_takes_a_step_count_and_leaves_guidance_to_the_pipeline():
    folder, call, steps, per_step = ltx25.denoise_settings(True, None)
    assert (folder, steps, per_step) == ("transformer_full", ltx25.FULL_STEPS, 3)
    # no sigmas and no guidance overrides: the pipeline defaults are the full model's values
    assert call == {"num_inference_steps": ltx25.FULL_STEPS}
    assert ltx25.denoise_settings(True, 12)[1:3] == ({"num_inference_steps": 12}, 12)


def test_steps_are_refused_where_they_would_be_ignored_or_make_no_sense():
    with pytest.raises(SystemExit, match="--full"):
        ltx25.denoise_settings(False, 20)
    with pytest.raises(SystemExit, match="at least 1"):
        ltx25.denoise_settings(True, 0)


def test_the_two_settings_do_not_share_a_dict():
    ltx25.denoise_settings(False, None)[1]["sigmas"] = None
    assert ltx25.denoise_settings(False, None)[1]["sigmas"] == ltx25.DISTILLED_SIGMA_VALUES


def test_guided_prompts_go_through_the_connectors_one_at_a_time():
    class Connectors(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.batches = []

        def forward(self, embeds, mask, padding_side="left"):
            self.batches.append((embeds.shape[0], padding_side))
            return embeds * 2, embeds + 1, mask

    c = Connectors()
    ltx25.one_prompt_at_a_time(c)
    embeds, mask = torch.arange(6.0).reshape(2, 3), torch.tensor([[1, 1, 0], [1, 0, 0]])
    video, audio, out_mask = c(embeds, mask, padding_side="right")
    assert c.batches == [(1, "right"), (1, "right")]            # never two rows at once
    assert torch.equal(video, embeds * 2) and torch.equal(audio, embeds + 1) and torch.equal(out_mask, mask)
    c(embeds[:1], mask[:1])
    assert c.batches[-1] == (1, "left")                          # a single prompt passes straight through


def animate_folder(root, blocks, scheduler):
    index = {"_blocks_class_name": blocks, "scheduler": ["diffusers", scheduler, {"subfolder": "scheduler"}]}
    (root / "modular_model_index.json").write_text(json.dumps(index))
    return str(root)


def test_animate_reads_its_pipeline_from_the_folder(tmp_path):
    full = animate_folder(tmp_path, "WanAnimate2Blocks", "DPMSolverMultistepScheduler")
    assert wan_animate.recipe(full) == ("WanAnimate2Blocks", "DPMSolverMultistepScheduler")
    distilled = animate_folder(tmp_path, "WanAnimate2DistilledBlocks", "FlowMatchEulerDiscreteScheduler")
    assert wan_animate.recipe(distilled) == wan_animate.DISTILLED


def test_an_animate_folder_without_the_file_is_the_distilled_model(tmp_path):
    assert wan_animate.recipe(str(tmp_path)) == wan_animate.DISTILLED


@pytest.mark.parametrize("blocks, scheduler, says", [
    ("SomethingElseBlocks", "FlowMatchEulerDiscreteScheduler", "pipeline blocks"),
    (None, "FlowMatchEulerDiscreteScheduler", "pipeline blocks"),
    ("WanAnimate2Blocks", "NoSuchScheduler", "scheduler"),
    ("WanAnimate2Blocks", "AutoencoderKLWan", "scheduler"),   # in diffusers, but not a scheduler
    ("WanAnimate2Blocks", None, "scheduler"),
])
def test_animate_refuses_a_pipeline_it_cannot_build(tmp_path, blocks, scheduler, says):
    with pytest.raises(SystemExit, match=says):
        wan_animate.recipe(animate_folder(tmp_path, blocks, scheduler))


def test_transformer_passes_are_named_by_step_and_branch():
    assert wan_animate.pass_label(0, 10, 1) == "driving video"
    assert wan_animate.pass_label(1, 10, 1) == "denoise step 1/10"
    assert wan_animate.pass_label(10, 10, 1) == "denoise step 10/10"
    # with guidance: two passes a step
    assert wan_animate.pass_label(1, 40, 2) == "denoise step 1/40, with the prompt"
    assert wan_animate.pass_label(2, 40, 2) == "denoise step 1/40, without it"
    assert wan_animate.pass_label(80, 40, 2) == "denoise step 40/40, without it"


def test_a_log_line_names_the_device_the_run_is_on(capsys):
    import device
    ltx25.log("hello")
    line = capsys.readouterr().out
    assert f"| {device.LABEL} " in line and line.rstrip().endswith("] hello")


class Group:
    def __init__(self, group_id, path):
        self.group_id, self.safetensors_file_path = group_id, path


@pytest.fixture
def read_ahead(monkeypatch):
    """ltx25's read-ahead state, emptied, with two blocks ahead and no reader thread."""
    for name in ("_block_files", "ON_GPU"):
        monkeypatch.setattr(ltx25, name, {})
    for name in ("_warm", "_done"):
        monkeypatch.setattr(ltx25, name, set())
    monkeypatch.setattr(ltx25, "_wanted", [])
    monkeypatch.setattr(ltx25, "PREFETCH", [2])
    monkeypatch.setattr(ltx25, "PREFETCH_STATS", dict(ready=0, late=0, missed=0, read=0))
    return ltx25


@pytest.mark.parametrize("group_id, expected", [
    ("blocks_7_7", ("blocks", 7)),                            # Wan
    ("transformer_blocks_7_7", ("transformer_blocks", 7)),    # LTX: the name has an underscore of its own
    ("blocks_6_7", None),                                     # two blocks in one group is not one block
    ("proj_out", None),
    ("encoder.block.3.layer.0", None),
])
def test_a_block_group_is_recognised_whatever_its_list_is_called(read_ahead, group_id, expected):
    found = read_ahead._block_index(Group(group_id, "/off/transformer/g.safetensors"))
    assert found == (expected and (("/off/transformer", expected[0]), expected[1]))


def test_a_group_that_is_not_on_disk_is_not_a_block(read_ahead):
    assert read_ahead._block_index(Group("blocks_7_7", None)) is None


def test_two_lists_in_one_folder_are_read_ahead_separately(read_ahead, tmp_path):
    files = {}
    for name in ("transformer_blocks", "audio_blocks"):
        for i in range(4):
            files[name, i] = tmp_path / f"{name}-{i}.safetensors"
            files[name, i].write_bytes(b"x")
            read_ahead._block_index(Group(f"{name}_{i}_{i}", str(files[name, i])))
    blocks = (str(tmp_path), "transformer_blocks")
    read_ahead._want_next((blocks, 2))
    assert read_ahead._wanted == [(blocks, 3), (blocks, 0)]   # its own list, wrapping round for the next pass
    assert read_ahead.PREFETCH_STATS["missed"] == 1


def test_a_block_that_stays_on_the_gpu_is_not_read_ahead(read_ahead, tmp_path):
    for i in range(4):
        f = tmp_path / f"{i}.safetensors"
        f.write_bytes(b"x")
        read_ahead._block_index(Group(f"transformer_blocks_{i}_{i}", str(f)))
    read_ahead.ON_GPU[(str(tmp_path), "transformer_blocks_3_3")] = object()
    blocks = (str(tmp_path), "transformer_blocks")
    read_ahead._want_next((blocks, 2))
    assert read_ahead._wanted == [(blocks, 0)]


def test_the_ltx_runner_takes_a_read_ahead_option():
    with open(ltx25.__file__) as f:
        source = f.read()
    assert 'ap.add_argument("--prefetch", type=int, default=0' in source
    assert "enable_prefetch(a.prefetch)" in source


class TinyLTX(torch.nn.Module):
    """Four blocks in a list with the name LTX's transformer gives its own."""

    def __init__(self):
        super().__init__()
        self.transformer_blocks = torch.nn.ModuleList([torch.nn.Linear(8, 8) for _ in range(4)])

    def forward(self, x):
        for block in self.transformer_blocks:
            x = torch.tanh(block(x))
        return x


def test_read_ahead_follows_real_offloaded_blocks_named_as_in_ltx(read_ahead, tmp_path):
    import device
    torch.manual_seed(0)
    model = TinyLTX()
    x = torch.randn(2, 8)
    expected = model(x)
    read_ahead.to_disk(model, str(tmp_path), "block_level")
    blocks = (str(tmp_path), "transformer_blocks")
    assert sorted(read_ahead._block_files[blocks]) == [0, 1, 2, 3]     # learnt at setup, as the files were written
    read_ahead.enable_prefetch(1)
    for _ in range(2):
        out = model(x.to(device.DEVICE))
    stats = read_ahead.PREFETCH_STATS
    assert stats["ready"] + stats["late"] + stats["missed"] == 8       # every block load of both passes was seen
    assert stats["ready"] + stats["late"] >= 6                         # and all but the first few were read ahead
    assert torch.allclose(out.float().cpu(), expected, atol=1e-4)


def test_the_first_frame_takes_the_strength_and_a_last_frame_stays_pinned(tmp_path):
    from PIL import Image
    for name in ("a.png", "b.png"):
        Image.new("RGB", (8, 8)).save(tmp_path / name)
    first, last = ltx25.image_conditions(str(tmp_path / "a.png"), str(tmp_path / "b.png"), 0.7)
    assert (first.index, first.strength) == (0, 0.7)
    assert (last.index, last.strength) == (-1, 1.0)
    assert [c.strength for c in ltx25.image_conditions(str(tmp_path / "a.png"), None)] == [1.0]
    assert ltx25.image_conditions(None, None) == []


@pytest.mark.parametrize("image, strength, match", [
    ("a.png", 0, "above 0"), ("a.png", 1.5, "at most 1"), (None, 0.7, "needs --image")])
def test_an_image_strength_that_means_nothing_is_refused(tmp_path, image, strength, match):
    from PIL import Image
    Image.new("RGB", (8, 8)).save(tmp_path / "a.png")
    with pytest.raises(SystemExit, match=match):
        ltx25.image_conditions(str(tmp_path / image) if image else None, None, strength)


def test_stochastic_sampling_changes_only_that_switch():
    from diffusers import FlowMatchEulerDiscreteScheduler
    base = FlowMatchEulerDiscreteScheduler(shift=3.0, use_dynamic_shifting=False)
    s = ltx25.stochastic(base)
    assert s.config.stochastic_sampling and not base.config.stochastic_sampling
    same = lambda c: {k: v for k, v in c.items() if k != "stochastic_sampling" and not k.startswith("_")}  # noqa: E731
    assert same(s.config) == same(base.config)
    # it really adds noise: two steps from the same state differ unless the generator is reseeded
    s.set_timesteps(sigmas=[1.0, 0.5, 0.0])
    x, v = torch.zeros(1, 4), torch.ones(1, 4)
    torch.manual_seed(1)
    a = s.step(v, s.timesteps[0], x, return_dict=False)[0]
    s._step_index = None
    torch.manual_seed(1)
    b = s.step(v, s.timesteps[0], x, return_dict=False)[0]
    assert torch.equal(a, b) and a.abs().sum() > 0


class _Tok:
    """A tokenizer that, like Gemma 4's, may or may not add <bos> itself."""
    bos_token, bos_token_id = "<bos>", 2

    def __init__(self, adds_bos):
        self.adds_bos = adds_bos

    def __call__(self, text, add_special_tokens=True):
        ids = [2] if self.adds_bos and add_special_tokens else []
        return type("Enc", (), {"input_ids": ids + [7] * len(text)})()


def _pipe(adds_bos):
    seen = []
    pipe = type("Pipe", (), {})()
    pipe.tokenizer = _Tok(adds_bos)
    pipe._get_gemma_prompt_embeds = lambda prompt, *a, **k: seen.append(prompt) or "embeds"
    return pipe, seen


def test_prompts_reach_gemma_after_a_bos_the_tokenizer_would_not_add():
    pipe, seen = _pipe(adds_bos=False)
    ltx25.bos_first(pipe)
    assert pipe._get_gemma_prompt_embeds(" a high five ", max_sequence_length=1024) == "embeds"
    pipe._get_gemma_prompt_embeds(["one", "<bos>two"])
    assert seen == [["<bos>a high five"], ["<bos>one", "<bos>two"]]


def test_a_tokenizer_that_adds_bos_is_left_alone():
    pipe, seen = _pipe(adds_bos=True)
    encode = pipe._get_gemma_prompt_embeds
    ltx25.bos_first(pipe)
    assert pipe._get_gemma_prompt_embeds is encode


def test_two_stage_runs_stage_one_at_half_size_and_refuses_sizes_it_cannot_halve():
    assert ltx25.two_stage_size(768, 512, full=False) == (384, 256)
    with pytest.raises(SystemExit, match="multiples of 64"):
        ltx25.two_stage_size(800, 512, full=False)      # 400 is not a multiple of 32
    with pytest.raises(SystemExit, match="--full"):
        ltx25.two_stage_size(768, 512, full=True)


def test_two_stage_encodes_the_prompt_once_for_both_calls():
    calls = []

    class Pipe:
        def encode_prompt(self, prompt=None, prompt_embeds=None, **kw):
            calls.append(prompt)
            return (torch.full((1, 2), float(len(calls))), None, None, None)

    pipe = Pipe()
    ltx25.encode_once(pipe)
    first = pipe.encode_prompt(prompt="a", prompt_embeds=None, device="cpu")
    again = pipe.encode_prompt(prompt="a", prompt_embeds=None, device="cpu")
    assert calls == ["a"] and again is first                          # stage 2 reused stage 1's encoding
    pipe.encode_prompt(prompt="b", prompt_embeds=None, device="cpu")
    pipe.encode_prompt(prompt="b", prompt_embeds=torch.zeros(1), device="cpu")
    assert calls == ["a", "b", "b"]                                   # another prompt, or given embeddings: encoded


def test_the_ltx_runner_takes_a_two_stage_option():
    with open(ltx25.__file__) as f:
        source = f.read()
    assert 'ap.add_argument("--two-stage", action="store_true"' in source
    assert "noise_scale=STAGE_2_DISTILLED_SIGMA_VALUES[0]" in source
