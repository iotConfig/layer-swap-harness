"""Qwen-Image-Edit-2511: the runner's settings, and a tiny random edit pipeline
(the real classes, built here, nothing downloaded) run whole and from disk groups."""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import generic  # noqa: E402
import qwen_edit  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
           "<|video_pad|>"]


def test_the_defaults_are_the_model_cards():
    kw, passes = qwen_edit.call_settings()
    assert kw == {"num_inference_steps": 40, "true_cfg_scale": 4.0, "negative_prompt": " "}
    assert passes == 2


def test_true_cfg_off_drops_the_negative_prompt_and_the_second_pass():
    kw, passes = qwen_edit.call_settings(steps=8, true_cfg=1.0, negative_prompt="blurry")
    assert kw == {"num_inference_steps": 8, "true_cfg_scale": 1.0} and passes == 1
    kw, _ = qwen_edit.call_settings(negative_prompt="", width=512, height=768)
    assert kw["negative_prompt"] == "" and (kw["width"], kw["height"]) == (512, 768)


@pytest.mark.parametrize("given, match", [
    (dict(steps=0), "at least 1"),
    (dict(width=512), "go together"),
    (dict(width=500, height=512), "multiple of 16"),
    (dict(width=512, height=0), "multiple of 16"),
])
def test_settings_the_pipeline_would_floor_or_ignore_are_refused(given, match):
    with pytest.raises(SystemExit, match=match):
        qwen_edit.call_settings(**given)


@pytest.fixture
def reference_pixels():
    """Leave the pipeline's module constant as it was found."""
    import diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus as edit_plus
    old = edit_plus.VAE_IMAGE_SIZE
    yield edit_plus
    edit_plus.VAE_IMAGE_SIZE = old


def test_reference_pixels_reach_the_pipeline(reference_pixels):
    old = qwen_edit.set_reference_pixels(128 * 128)
    assert reference_pixels.VAE_IMAGE_SIZE == 128 * 128 and old == 1024 * 1024
    with pytest.raises(SystemExit, match="at least"):
        qwen_edit.set_reference_pixels(100)


@pytest.fixture(scope="module")
def tiny_edit(tmp_path_factory):
    """A QwenImageEditPlusPipeline folder of random weights, stored as bfloat16 like the real one.

    The text encoder is shaped so that its decoder layers hold most of it, as
    Qwen2.5-VL-7B's do, so generic's placement finds them where it finds the
    real model's."""
    from diffusers import (AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline,
                           QwenImageTransformer2DModel)
    from tokenizers import Tokenizer, models, pre_tokenizers

    folder = str(tmp_path_factory.mktemp("qwen-edit"))
    words = ["<unk>"] + SPECIAL + [f"w{i}" for i in range(40)]
    vocab = {w: i for i, w in enumerate(words)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(SPECIAL)
    tokenizer = transformers.Qwen2Tokenizer(tokenizer_object=tok, unk_token="<unk>", eos_token="<|im_end|>",
                                            pad_token="<|endoftext|>")
    processor = transformers.Qwen2VLProcessor(
        image_processor=transformers.Qwen2VLImageProcessor(patch_size=14, temporal_patch_size=2, merge_size=2,
                                                           min_pixels=56 * 56, max_pixels=28 * 28 * 64),
        tokenizer=tokenizer, video_processor=transformers.Qwen2VLVideoProcessor())
    torch.manual_seed(0)
    config = transformers.Qwen2_5_VLConfig(
        text_config=dict(hidden_size=32, intermediate_size=256, num_hidden_layers=4, num_attention_heads=2,
                         num_key_value_heads=2, vocab_size=len(vocab), max_position_embeddings=4096,
                         bos_token_id=vocab["<|endoftext|>"], eos_token_id=vocab["<|im_end|>"],
                         rope_scaling={"mrope_section": [2, 2, 4], "rope_type": "default", "type": "default"}),
        vision_config=dict(depth=2, hidden_size=8, intermediate_size=8, num_heads=2, out_hidden_size=32,
                           patch_size=14, spatial_merge_size=2, temporal_patch_size=2, fullatt_block_indexes=[1]),
        image_token_id=vocab["<|image_pad|>"], video_token_id=vocab["<|video_pad|>"],
        vision_start_token_id=vocab["<|vision_start|>"], vision_end_token_id=vocab["<|vision_end|>"],
        bos_token_id=vocab["<|endoftext|>"], eos_token_id=vocab["<|im_end|>"])
    pipe = QwenImageEditPlusPipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(shift=3.0),
        vae=AutoencoderKLQwenImage(base_dim=8, z_dim=4, dim_mult=[1, 2, 4], num_res_blocks=1,
                                   temperal_downsample=[False, True], latents_mean=[0.0] * 4, latents_std=[1.0] * 4),
        text_encoder=transformers.Qwen2_5_VLForConditionalGeneration(config).eval(),
        tokenizer=tokenizer, processor=processor,
        transformer=QwenImageTransformer2DModel(patch_size=2, in_channels=16, out_channels=4, num_layers=3,
                                                attention_head_dim=16, num_attention_heads=2, joint_attention_dim=32,
                                                axes_dims_rope=(4, 6, 6), zero_cond_t=True))
    pipe.to(torch.bfloat16).save_pretrained(folder)
    Image.new("RGB", (80, 64), (200, 40, 40)).save(os.path.join(folder, "red.png"))
    Image.new("RGB", (64, 64), (40, 40, 200)).save(os.path.join(folder, "blue.png"))
    return folder


def edit(folder, out, *extra):
    return qwen_edit.main(["--model", folder, "--image", os.path.join(folder, "red.png"),
                           "--image", os.path.join(folder, "blue.png"), "--prompt", "w1 w2 w3",
                           "--out", str(out), "--steps", "2", "--width", "64", "--height", "64",
                           "--reference-pixels", str(64 * 64), *extra])


def test_what_the_text_encoder_keeps_loaded_is_everything_but_its_decoder_layers(tiny_edit):
    from transformers import Qwen2_5_VLForConditionalGeneration
    te = Qwen2_5_VLForConditionalGeneration.from_pretrained(os.path.join(tiny_edit, "text_encoder"))
    layers = te.model.language_model.layers
    kept = qwen_edit._beside(te, layers)
    ids = lambda modules: {id(p) for m in modules for p in m.parameters()}  # noqa: E731
    assert ids(kept) | ids([layers]) == ids([te]) and not ids(kept) & ids([layers])
    assert te.model.language_model.embed_tokens in kept and te.model.visual in kept and te.lm_head in kept
    # what generic.place would have done: the layers found, the embedding table left beside them
    assert generic.offload_plan(te)[:2] == ("block_level", ["model", "language_model"])
    assert generic.stored_dtype(os.path.join(tiny_edit, "transformer")) is torch.bfloat16


def test_an_edit_from_disk_groups_is_the_same_image_as_one_run_whole(tiny_edit, tmp_path, capsys, reference_pixels):
    whole = edit(tiny_edit, tmp_path / "whole.png", "--offload-dir", str(tmp_path / "unused"))
    out = capsys.readouterr().out
    assert out.count("GPU, whole") == 3 and not (tmp_path / "unused").exists()
    assert "denoise step 2/2 done (2 transformer passes each)" in out   # the line the ComfyUI bridge reads
    assert whole == [str(tmp_path / "whole.png")]
    assert Image.open(whole[0]).size == (64, 64)

    disk = edit(tiny_edit, tmp_path / "disk.png", "--offload-dir", str(tmp_path / "off"), "--big-gb", "0")
    out = capsys.readouterr().out
    assert "disk, one decoder layer at a time (4)" in out
    assert "prompt encoded; 0.00 GB of the text encoder released" in out
    for name in ("transformer", "text_encoder"):
        assert any(f.endswith(".safetensors") for f in os.listdir(tmp_path / "off" / name))
    a, b = np.asarray(Image.open(whole[0])), np.asarray(Image.open(disk[0]))
    assert np.array_equal(a, b)


def test_true_cfg_off_and_several_images(tiny_edit, tmp_path, capsys, reference_pixels):
    paths = edit(tiny_edit, tmp_path / "e.png", "--offload-dir", str(tmp_path / "unused"), "--true-cfg", "1",
                 "--count", "2")
    assert paths == [str(tmp_path / "e-0.png"), str(tmp_path / "e-1.png")]
    assert all(os.path.exists(p) for p in paths)
    assert "(1 transformer pass each)" in capsys.readouterr().out


def test_plan_loads_and_stops(tiny_edit, tmp_path, capsys, reference_pixels):
    assert edit(tiny_edit, tmp_path / "p.png", "--plan", "--big-gb", "0",
                "--offload-dir", str(tmp_path / "off")) is None
    out = capsys.readouterr().out
    assert "disk, one block at a time" in out and "disk, one decoder layer at a time" in out
    assert not (tmp_path / "p.png").exists() and not (tmp_path / "off").exists()


def test_inputs_are_checked_before_anything_loads(tiny_edit, tmp_path):
    with pytest.raises(SystemExit, match="one to three"):
        qwen_edit.main(["--model", tiny_edit, "--prompt", "p"] + ["--image", "x.png"] * 4)
    with pytest.raises(SystemExit, match="no image at"):
        qwen_edit.main(["--model", tiny_edit, "--prompt", "p", "--image", str(tmp_path / "missing.png")])


def test_another_pipeline_is_refused(tmp_path):
    (tmp_path / "model_index.json").write_text('{"_class_name": "QwenImagePipeline"}')
    with pytest.raises(SystemExit, match="not QwenImageEditPlusPipeline"):
        qwen_edit.load(str(tmp_path), str(tmp_path / "off"), 1.5, True)


def test_run_py_names_it_qwen_edit(tiny_edit, tmp_path):
    import run
    assert run.describe(tiny_edit) == ("qwen_edit", "QwenImageEditPlusPipeline")
    (tmp_path / "Qwen-Image-Edit-2511").symlink_to(tiny_edit)
    assert run.pick("qwen-edit", [], str(tmp_path)) == ("qwen_edit", str(tmp_path / "Qwen-Image-Edit-2511"))
    assert "qwen-edit      Qwen-Image-Edit-2511" in run.listing(str(tmp_path))
