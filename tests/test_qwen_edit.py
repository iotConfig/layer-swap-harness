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


def bytes_to_unicode():
    """GPT-2's byte -> printable character table, the alphabet of every byte-level BPE (Qwen's included)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


@pytest.fixture(scope="module")
def tiny_edit(tmp_path_factory):
    """A QwenImageEditPlusPipeline folder of random weights, stored as bfloat16 like the real one.
    Its text encoder's decoder layers hold about four fifths of it, as Qwen2.5-VL-7B's do."""
    from diffusers import (AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline,
                           QwenImageTransformer2DModel)
    folder = str(tmp_path_factory.mktemp("qwen-edit"))
    # Byte-level BPE with no merges: one token per byte, as Qwen's tokenizer is before its merges. (A
    # WordLevel model handed over as tokenizer_object is dropped by Qwen2Tokenizer, which then tokenizes
    # every word to nothing: the prompt never reached the model.)
    vocab = {c: i for i, c in enumerate(bytes_to_unicode().values())}
    vocab.update({s: len(vocab) + i for i, s in enumerate(SPECIAL)})
    tokenizer = transformers.Qwen2Tokenizer(vocab=vocab, merges=[], unk_token="<|endoftext|>",
                                            eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL[1:]})
    assert len(tokenizer("w1 w2")["input_ids"]) == 5                       # the words make tokens
    assert tokenizer.convert_tokens_to_ids("<|image_pad|>") == vocab["<|image_pad|>"]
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


def tiny_lora(path, targets, rank=4, alpha=8.0, prefix=""):
    """A random LoRA in lightx2v's layout (lora_down / lora_up / alpha) for the tiny transformer."""
    from safetensors.torch import save_file
    g = torch.Generator().manual_seed(1)
    sd = {}
    for name, (out_f, in_f) in targets.items():
        sd[f"{prefix}{name}.lora_down.weight"] = torch.randn(rank, in_f, generator=g).to(torch.bfloat16)
        sd[f"{prefix}{name}.lora_up.weight"] = (torch.randn(out_f, rank, generator=g) * 0.1).to(torch.bfloat16)
        sd[f"{prefix}{name}.alpha"] = torch.tensor(alpha, dtype=torch.bfloat16)
    save_file(sd, str(path))
    return sd


def transformer_tensors(folder):
    from safetensors.torch import load_file
    out = {}
    for n in sorted(os.listdir(os.path.join(folder, "transformer"))):
        if n.endswith(".safetensors"):
            out.update(load_file(os.path.join(folder, "transformer", n)))
    return out


# The tiny tokenizer makes one token a word; the pipeline drops the template's first 64 tokens,
# so one image and a short prompt would leave nothing to condition on.
LONG = " ".join(f"w{i}" for i in range(30))


def test_bf16_rounding_is_torchs():
    import fuse_lora
    x = torch.randn(4096, generator=torch.Generator().manual_seed(0)) * 1000
    x[:4] = torch.tensor([1.00390625, 1.01171875, -2.00390625, 0.0])  # halfway cases: round to even
    ours = np.frombuffer(fuse_lora.to_bytes(x.numpy(), "BF16"), dtype=np.uint16)
    theirs = x.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    assert np.array_equal(ours, theirs)


def test_a_fused_lora_is_the_weight_plus_its_product_and_nothing_else_moves(tiny_edit, tmp_path):
    import fuse_lora
    base = transformer_tensors(tiny_edit)
    targets = {"transformer_blocks.0.attn.to_q": tuple(base["transformer_blocks.0.attn.to_q.weight"].shape),
               "transformer_blocks.2.img_mlp.net.2": tuple(base["transformer_blocks.2.img_mlp.net.2.weight"].shape)}
    lora = tiny_lora(tmp_path / "l.safetensors", targets, prefix="diffusion_model.")
    out = tmp_path / "fused"
    fuse_lora.main(["--model", tiny_edit, "--lora", str(tmp_path / "l.safetensors"), "--out", str(out),
                    "--scale", "0.5"])
    fused = transformer_tensors(str(out))
    assert fused.keys() == base.keys()
    for key in base:
        module = key[:-len(".weight")]
        if module in targets:
            up = lora[f"diffusion_model.{module}.lora_up.weight"].float()
            down = lora[f"diffusion_model.{module}.lora_down.weight"].float()
            want = base[key].float() + 0.5 * 8.0 / 4 * (up @ down)
            assert fused[key].dtype is torch.bfloat16
            assert torch.allclose(fused[key].float(), want, rtol=2 ** -7, atol=1e-6)
            assert not torch.equal(fused[key], base[key])
        else:
            assert torch.equal(fused[key], base[key]), key
    for name in ("text_encoder", "vae", "processor", "scheduler", "model_index.json"):
        assert os.path.islink(out / name)                        # linked, not copied
    assert not os.path.islink(out / "transformer")


def test_a_preset_folder_runs_with_the_loras_recipe(tiny_edit, tmp_path, capsys, reference_pixels):
    import fuse_lora
    base = transformer_tensors(tiny_edit)
    tiny_lora(tmp_path / "l.safetensors",
              {"transformer_blocks.1.attn.to_k": tuple(base["transformer_blocks.1.attn.to_k.weight"].shape)})
    out = tmp_path / "lightning"
    fuse_lora.main(["--model", tiny_edit, "--lora", str(tmp_path / "l.safetensors"), "--out", str(out),
                    "--preset", "qwen-edit-lightning"])
    assert not os.path.islink(out / "scheduler")
    assert qwen_edit.folder_recipe(str(out)) == {"steps": 4, "true_cfg": 1.0, "loras": ["l.safetensors"]}
    capsys.readouterr()
    paths = qwen_edit.main(["--model", str(out), "--image", os.path.join(tiny_edit, "red.png"), "--prompt", LONG,
                            "--out", str(tmp_path / "e.png"), "--width", "64", "--height", "64",
                            "--reference-pixels", str(64 * 64), "--offload-dir", str(tmp_path / "off"),
                            "--big-gb", "0"])
    log = capsys.readouterr().out
    assert "denoise step 4/4 done (1 transformer pass each)" in log
    assert "the folder's recipe" in log and os.path.exists(paths[0])
    from diffusers import QwenImageEditPlusPipeline
    sched = QwenImageEditPlusPipeline.from_pretrained(str(out)).scheduler.config
    assert sched.time_shift_type == "exponential" and sched.use_dynamic_shifting
    # an option given beats the folder's recipe
    qwen_edit.main(["--model", str(out), "--image", os.path.join(tiny_edit, "red.png"), "--prompt", LONG,
                    "--out", str(tmp_path / "f.png"), "--width", "64", "--height", "64", "--steps", "2",
                    "--reference-pixels", str(64 * 64), "--offload-dir", str(tmp_path / "off")])
    assert "denoise step 2/2 done (1 transformer pass each)" in capsys.readouterr().out


def test_fusing_into_a_fused_folder_leaves_its_recipe_alone_and_inherits_it(tiny_edit, tmp_path):
    """Caught by Codex on #4: the source's layer_swap.json was linked into the output, and writing the
    output's recipe went through the link and overwrote the source's (Lightning lost its 4 steps)."""
    import fuse_lora
    base = transformer_tensors(tiny_edit)
    shape = tuple(base["transformer_blocks.1.attn.to_k.weight"].shape)
    tiny_lora(tmp_path / "a.safetensors", {"transformer_blocks.1.attn.to_k": shape})
    tiny_lora(tmp_path / "b.safetensors", {"transformer_blocks.0.attn.to_k": shape})
    first, second = tmp_path / "first", tmp_path / "second"
    fuse_lora.main(["--model", tiny_edit, "--lora", str(tmp_path / "a.safetensors"), "--out", str(first),
                    "--preset", "qwen-edit-lightning"])
    before = (first / "layer_swap.json").read_text()
    fuse_lora.main(["--model", str(first), "--lora", str(tmp_path / "b.safetensors"), "--out", str(second),
                    "--scale", "0.5"])
    assert (first / "layer_swap.json").read_text() == before                 # the source is untouched
    assert not os.path.islink(second / "layer_swap.json")
    assert qwen_edit.folder_recipe(str(second)) == {"steps": 4, "true_cfg": 1.0,
                                                    "loras": ["a.safetensors", "b.safetensors"]}
    assert os.path.realpath(second / "scheduler") == os.path.realpath(first / "scheduler")  # its scheduler too
    fused = transformer_tensors(str(second))
    once = transformer_tensors(str(first))
    assert torch.equal(fused["transformer_blocks.1.attn.to_k.weight"], once["transformer_blocks.1.attn.to_k.weight"])
    assert not torch.equal(fused["transformer_blocks.0.attn.to_k.weight"], base["transformer_blocks.0.attn.to_k.weight"])


def test_fusing_refuses_a_lora_for_another_model_and_an_existing_folder(tiny_edit, tmp_path):
    import fuse_lora
    tiny_lora(tmp_path / "l.safetensors", {"transformer_blocks.99.attn.to_q": (32, 32)})
    with pytest.raises(SystemExit, match="match no weight"):
        fuse_lora.main(["--model", tiny_edit, "--lora", str(tmp_path / "l.safetensors"), "--out", str(tmp_path / "o")])
    assert not (tmp_path / "o").exists()
    with pytest.raises(SystemExit, match="exists"):
        fuse_lora.main(["--model", tiny_edit, "--lora", str(tmp_path / "l.safetensors"), "--out", str(tmp_path)])


def test_run_py_names_it_qwen_edit(tiny_edit, tmp_path):
    import run
    assert run.describe(tiny_edit) == ("qwen_edit", "QwenImageEditPlusPipeline")
    (tmp_path / "Qwen-Image-Edit-2511").symlink_to(tiny_edit)
    assert run.pick("qwen-edit", [], str(tmp_path)) == ("qwen_edit", str(tmp_path / "Qwen-Image-Edit-2511"))
    assert "qwen-edit      Qwen-Image-Edit-2511" in run.listing(str(tmp_path))
