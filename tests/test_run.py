"""scripts/run.py: which runner and folder a name resolves to. Only the last test loads a model."""
import json
import os
import sys

import pytest

from lsh.synth import make_synthetic

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import run  # noqa: E402


def repo(root, name, cls):
    folder = root / name
    folder.mkdir()
    (folder / "model_index.json").write_text(json.dumps({"_class_name": cls}))
    return str(folder)


def unknown_llm(root, name):
    """config.json beside weights that lsh cannot index."""
    folder = root / name
    folder.mkdir()
    (folder / "config.json").write_text("{}")
    (folder / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")
    return str(folder)


@pytest.fixture
def models(tmp_path):
    made = {
        "ltx": repo(tmp_path, "LTX-2.5-Diffusers", "LTX2Pipeline"),
        "t2v": repo(tmp_path, "Wan2.2-T2V-A14B-bf16", "WanPipeline"),
        "t2v32": repo(tmp_path, "Wan2.2-T2V-A14B-Diffusers", "WanPipeline"),
        "i2v": repo(tmp_path, "Wan2.2-I2V-A14B-bf16", "WanImageToVideoPipeline"),
        "animate": repo(tmp_path, "Wan2.2-Animate-2-14B-Distilled-Diffusers", "WanAnimate2Pipeline"),
        "flux": repo(tmp_path, "Some-New-Model", "SomethingNewPipeline"),
        "llama": str(make_synthetic(tmp_path / "tiny-llama", layers=2, hidden=32, heads=2, kv_heads=1,
                                    vocab=300, seed=1)),
        "gpt": unknown_llm(tmp_path, "Some-New-LLM"),
    }
    (tmp_path / "Wan2.2-T2V-A14B-bf16-offload").mkdir()  # group files, no model_index.json
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "model_index.json").write_text("not json")
    (tmp_path / "half").mkdir()
    (tmp_path / "half" / "config.json").write_text("{}")  # no weights beside it
    (tmp_path / "notes.log").write_text("x")
    return str(tmp_path), made


def test_names_resolve_by_pipeline_class(models):
    root, made = models
    assert run.pick("ltx", [], root) == ("ltx25", made["ltx"])
    assert run.pick("animate", ["--image", "p.png", "--video", "d.mp4"], root) == ("wan_animate", made["animate"])


def test_wan_follows_image_and_prefers_the_bf16_copy(models):
    root, made = models
    assert run.pick("wan", ["--prompt", "a fox"], root) == ("wan", made["t2v"])
    assert run.pick("wan", ["--image", "a.png"], root) == ("wan", made["i2v"])
    assert run.pick("wan", ["--image=a.png"], root) == ("wan", made["i2v"])
    # --last-image alone is not --image: wan.py is left to refuse it
    assert run.pick("wan", ["--last-image", "a.png"], root) == ("wan", made["t2v"])


def test_animate_means_the_distilled_model_when_both_are_there(models, tmp_path):
    root, made = models
    full = repo(tmp_path, "Wan2.2-Animate-2-14B-Diffusers", "WanAnimate2Pipeline")
    assert run.pick("animate", [], root) == ("wan_animate", made["animate"])
    # the full one is reached by its folder name
    assert run.pick("Wan2.2-Animate-2-14B-Diffusers", [], root) == ("wan_animate", full)


def test_two_copies_that_no_rule_separates_are_still_refused(tmp_path):
    repo(tmp_path, "Animate-A", "WanAnimate2Pipeline")
    repo(tmp_path, "Animate-B", "WanAnimate2Pipeline")
    with pytest.raises(SystemExit, match="name the folder"):
        run.pick("animate", [], str(tmp_path))


def test_a_folder_is_taken_as_given(models):
    root, made = models
    assert run.pick(made["t2v32"], [], root) == ("wan", made["t2v32"])
    assert run.pick(made["animate"], [], "/nowhere") == ("wan_animate", made["animate"])
    assert run.pick("Wan2.2-T2V-A14B-Diffusers", [], root) == ("wan", made["t2v32"])  # by name inside models/


def test_a_language_model_lsh_reads_goes_to_lsh(models):
    root, made = models
    assert run.pick(made["llama"], [], "/nowhere") == ("lsh", made["llama"])
    assert run.pick("tiny-llama", ["--prompt", "hi"], root) == ("lsh", made["llama"])


def test_a_model_nothing_was_written_for_goes_to_generic(models):
    root, made = models
    assert run.pick("Some-New-Model", [], root) == ("generic", made["flux"])
    assert run.pick(made["gpt"], [], "/nowhere") == ("generic", made["gpt"])


def test_refusals_say_why(models, tmp_path):
    root, made = models
    for wrong in ("hunyuan", "broken", "half", "Wan2.2-T2V-A14B-bf16-offload"):
        with pytest.raises(SystemExit, match="not one of"):
            run.pick(wrong, [], root)
    with pytest.raises(SystemExit, match="no LTX2Pipeline folder"):
        run.pick("ltx", [], "/nowhere")
    repo(tmp_path, "Wan2.2-I2V-other-bf16", "WanImageToVideoPipeline")
    with pytest.raises(SystemExit, match="name the folder"):
        run.pick("wan", ["--image", "a.png"], root)


def test_dry_run_prints_the_command_and_passes_options_through(models, capsys):
    root, made = models

    def line(*argv):
        run.main([argv[0], "--models-dir", root, "--dry-run", *argv[1:]])
        return capsys.readouterr().out.strip()

    assert line("wan", "--prompt", "a red fox", "--steps", "4") == \
        f"wan.py --model {made['t2v']} --prompt 'a red fox' --steps 4"
    assert line("tiny-llama", "--prompt", "hi") == f"python -m lsh generate --model {made['llama']} --prompt hi"
    assert line("Some-New-Model", "--prompt", "hi") == f"generic.py --model {made['flux']} --prompt hi"
    # --generic overrides a model's own runner
    assert line("wan", "--generic", "--prompt", "hi") == f"generic.py --model {made['t2v']} --prompt hi"
    assert line("tiny-llama", "--generic", "--prompt", "hi") == f"generic.py --model {made['llama']} --prompt hi"


def test_model_must_come_first_and_only_once(models):
    root, _ = models
    with pytest.raises(SystemExit, match="name the model first"):
        run.main(["--prompt", "a fox", "wan"])
    with pytest.raises(SystemExit, match="leave it out"):
        run.main(["wan", "--models-dir", root, "--model", "x", "--prompt", "a fox"])


def test_list_shows_folders_and_what_runs_each(models, capsys):
    root, _ = models
    run.main(["--list", "--models-dir", root])
    out = capsys.readouterr().out
    rows = {line.split()[0]: line.split()[-1] for line in out.splitlines() if "->" in line}
    assert rows == {
        "LTX-2.5-Diffusers": "ltx25.py", "Wan2.2-T2V-A14B-bf16": "wan.py", "Wan2.2-T2V-A14B-Diffusers": "wan.py",
        "Wan2.2-I2V-A14B-bf16": "wan.py", "Wan2.2-Animate-2-14B-Distilled-Diffusers": "wan_animate.py",
        "Some-New-Model": "generic.py", "tiny-llama": "lsh", "Some-New-LLM": "generic.py",
    }
    assert "wan --image    Wan2.2-I2V-A14B-bf16" in out


def test_a_synthetic_language_model_generates_through_it(tmp_path, capsys):
    """End to end on the text side: same tokens as lsh's own command line."""
    from lsh.cli import main as lsh_main
    model = str(make_synthetic(tmp_path / "tiny", layers=2, hidden=32, heads=2, kv_heads=1, vocab=300, seed=1))
    args = ["--prompt", "hello", "--max-new-tokens", "4"]
    run.main([model, *args])
    through = capsys.readouterr().out
    lsh_main(["generate", "--model", model, *args])
    assert through == capsys.readouterr().out and through.strip()
