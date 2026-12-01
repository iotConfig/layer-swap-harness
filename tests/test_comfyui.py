"""The ComfyUI nodes' bridge to the harness: command lines, progress, running and stopping a run.
Neither ComfyUI nor torch is needed."""
import json
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "comfyui"))
import bridge  # noqa: E402  (by path: importing the package would import ComfyUI)


@pytest.fixture
def root(tmp_path):
    """A harness folder with a Python where the nodes look for one."""
    py = tmp_path / ".venv" / ("Scripts" if os.name == "nt" else "bin") / ("python.exe" if os.name == "nt" else "python")
    py.parent.mkdir(parents=True)
    py.write_text("")
    return str(tmp_path)


def after_model(line):
    """The command line from run.py on, whatever keeps the machine awake in front of it."""
    return line[next(i for i, x in enumerate(line) if x.endswith("run.py")):]


def option(line, name):
    return line[line.index(name) + 1]


def test_settings_are_the_defaults_with_what_was_given_laid_over():
    assert bridge.settings() == bridge.SETTINGS and bridge.settings() is not bridge.SETTINGS
    assert bridge.settings({"prefetch": 4})["prefetch"] == 4
    assert bridge.SETTINGS["prefetch"] == 1
    with pytest.raises(ValueError, match="unknown setting"):
        bridge.settings({"max_swap": 3})


def test_the_harness_python_is_its_own_environment_unless_told_otherwise(root, tmp_path):
    s = bridge.settings()
    assert bridge.python(s, root, {}) == os.path.join(root, ".venv", "bin", "python")
    other = tmp_path / "other-python"
    other.write_text("")
    assert bridge.python(s, root, {"LSH_PYTHON": str(other)}) == str(other)
    named = tmp_path / "named-python"
    named.write_text("")
    assert bridge.python(bridge.settings({"python": str(named)}), root, {"LSH_PYTHON": str(other)}) == str(named)


def test_a_python_that_is_not_there_is_said_plainly(tmp_path):
    with pytest.raises(bridge.Failed, match="no Python at"):
        bridge.python(bridge.settings(), str(tmp_path), {})
    with pytest.raises(bridge.Failed, match=r"\$LSH_PYTHON names"):
        bridge.python(bridge.settings(), str(tmp_path), {"LSH_PYTHON": str(tmp_path / "nope")})


def test_the_model_menu_lists_folders_by_the_pipeline_they_hold(tmp_path):
    for name, cls in (("b-animate", "WanAnimate2Pipeline"), ("a-animate", "WanAnimate2Pipeline"),
                      ("ltx", "LTX2Pipeline"), ("qwen", "QwenImageEditPlusPipeline"), ("broken", None)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "model_index.json").write_text(json.dumps({"_class_name": cls}) if cls else "{")
    (tmp_path / "not-a-model").mkdir()
    (tmp_path / "a-file").write_text("")
    assert bridge.models(str(tmp_path), bridge.ANIMATE) == ["a-animate", "b-animate"]
    assert bridge.models(str(tmp_path), bridge.LTX) == ["ltx"]
    assert bridge.models(str(tmp_path), bridge.QWEN_EDIT) == ["qwen"]
    assert bridge.models(str(tmp_path / "missing"), bridge.LTX) == []
    s = {"models_dir": str(tmp_path)}
    assert bridge.choices(bridge.LTX, s) == ["ltx"]
    assert len(bridge.choices(("NoSuchPipeline",), s)) == 1   # a menu is never empty


def test_the_animate_command_uses_every_driving_frame_and_the_settings(root):
    line = after_model(bridge.animate_command(
        "Animate-Distilled", "/w/image.png", "/w/driving.npz", "/w/out.mp4", "a dancer", 480, 832, 17, 0, 7,
        root=root))
    assert line[:2] == [os.path.join(root, "scripts", "run.py"), "Animate-Distilled"]
    assert option(line, "--models-dir") == os.path.join(root, "models")
    assert option(line, "--frames") == "0"                       # the whole clip, in segments
    assert (option(line, "--image"), option(line, "--video"), option(line, "--out")) == \
        ("/w/image.png", "/w/driving.npz", "/w/out.mp4")
    assert (option(line, "--width"), option(line, "--height"), option(line, "--segment-frames")) == ("480", "832", "17")
    assert (option(line, "--max-swap-gb"), option(line, "--prefetch"), option(line, "--attention-mb")) == ("10", "1", "700")
    assert "--kv-on-disk" in line
    # 0 = the model's own: say nothing and the runner reads it from the folder
    assert not {"--steps", "--guidance", "--negative-prompt"} & set(line)


def test_the_animate_command_passes_what_was_set(root):
    s = {"kv_on_disk": False, "prefetch": 0, "max_swap_gb": 6.5, "models_dir": "/elsewhere"}
    line = after_model(bridge.animate_command(
        "Full", "i", "d", "o", "p", 480, 832, 81, 40, 1, guidance=3.5, negative_prompt="blurry", s=s, root=root))
    assert "--kv-on-disk" not in line
    assert (option(line, "--steps"), option(line, "--guidance"), option(line, "--negative-prompt")) == ("40", "3.5", "blurry")
    assert (option(line, "--prefetch"), option(line, "--max-swap-gb"), option(line, "--models-dir")) == ("0", "6.5", "/elsewhere")


@pytest.mark.parametrize("segment", [4, 16, 18, 1])
def test_a_segment_length_the_model_cannot_make_is_refused_before_anything_starts(root, segment):
    with pytest.raises(bridge.Failed, match="4k\\+1"):
        bridge.animate_command("m", "i", "d", "o", "p", 480, 832, segment, 0, 1, root=root)


def test_the_ltx_command(root):
    line = after_model(bridge.ltx_command("LTX", "/w/o.mp4", "rain", 448, 320, 9, 24.0, 3, root=root))
    assert (option(line, "--frames"), option(line, "--fps"), option(line, "--seed")) == ("9", "24", "3")
    assert option(line, "--prefetch") == "1"
    assert not {"--full", "--steps", "--image", "--last-image", "--enhance", "--kv-on-disk"} & set(line)
    off = after_model(bridge.ltx_command("LTX", "o", "rain", 448, 320, 9, 24.0, 3, s={"prefetch": 0}, root=root))
    assert option(off, "--prefetch") == "0"
    line = after_model(bridge.ltx_command("LTX", "o", "rain", 448, 320, 17, 25.0, 3, full=True, steps=12,
                                          image="/w/a.png", last_image="/w/b.png", enhance=True, root=root))
    assert "--full" in line and "--enhance" in line
    assert (option(line, "--steps"), option(line, "--image"), option(line, "--last-image")) == ("12", "/w/a.png", "/w/b.png")


def test_ltx_refuses_what_the_runner_would_refuse_later(root):
    with pytest.raises(bridge.Failed, match="8k\\+1"):
        bridge.ltx_command("LTX", "o", "p", 448, 320, 10, 24.0, 3, root=root)
    with pytest.raises(bridge.Failed, match="distilled"):
        bridge.ltx_command("LTX", "o", "p", 448, 320, 9, 24.0, 3, steps=8, root=root)


def test_the_qwen_edit_command(root):
    line = after_model(bridge.qwen_edit_command("Qwen-Image-Edit-2511", ["/w/1.png", "/w/2.png"], "/w/out.png",
                                                "the cat on the sofa", 7, root=root))
    assert line[1] == "Qwen-Image-Edit-2511"
    assert [line[i + 1] for i, x in enumerate(line) if x == "--image"] == ["/w/1.png", "/w/2.png"]  # in order
    assert (option(line, "--out"), option(line, "--seed"), option(line, "--prefetch")) == ("/w/out.png", "7", "1")
    assert option(line, "--reference-pixels") == str(1024 * 1024)
    # 0 and empty = the runner's own (the model card's): say nothing
    assert not {"--steps", "--true-cfg", "--width", "--height", "--negative-prompt"} & set(line)
    line = after_model(bridge.qwen_edit_command("Q", ["a"], "o", "p", 1, steps=8, true_cfg=1.0, width=512,
                                                height=768, reference_size=512, negative_prompt="blurry",
                                                s={"prefetch": 0}, root=root))
    assert (option(line, "--steps"), option(line, "--true-cfg"), option(line, "--width"), option(line, "--height")) \
        == ("8", "1", "512", "768")
    assert (option(line, "--reference-pixels"), option(line, "--negative-prompt"), option(line, "--prefetch")) \
        == (str(512 * 512), "blurry", "0")


@pytest.mark.parametrize("given, match", [
    (dict(images=[]), "one to three"),
    (dict(images=["a", "b", "c", "d"]), "one to three"),
    (dict(width=512), "together"),
    (dict(width=500, height=512), "multiple of 16"),
    (dict(reference_size=32), "at least 64"),
])
def test_qwen_edit_refuses_what_the_runner_would_refuse_later(root, given, match):
    kw = {"images": ["a"], "width": 0, "height": 0, "reference_size": 1024, **given}
    with pytest.raises(bridge.Failed, match=match):
        bridge.qwen_edit_command("Q", kw.pop("images"), "o", "p", 1, root=root, **kw)


def test_the_run_does_not_inherit_the_setting_that_resets_the_mac():
    env = bridge.environment({"PATH": "/bin", "HOME": "/h", "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "1.0",
                              "PYTHONPATH": "/comfy", "VIRTUAL_ENV": "/comfy/.venv"})
    assert env == {"PATH": "/bin", "HOME": "/h"}


@pytest.mark.parametrize("line, at", [
    ("[ 324.9s | peak RSS 4.4 GB] segment 1/12: transformer pass 1/11 done (driving video)", (1, 132)),
    ("segment 3/12: transformer pass 11/11 done (denoise step 10/10)", (33, 132)),
    ("segment 12/12: transformer pass 11/11 done (denoise step 10/10)", (132, 132)),
    ("[ 90.0s | swap 2 GB] denoise step 4/8 done (2 blocks pinned)", (4, 8)),
    ("first pass: block 5/40 done", None),
    ("segment 12 decoded and saved (16 frames)", None),
])
def test_progress_is_read_from_the_runs_own_log(line, at):
    assert bridge.progress(line) == at


def script(tmp_path, body):
    path = tmp_path / "fake_run.py"
    path.write_text(body)
    return [sys.executable, "-u", str(path)]


def test_a_run_is_logged_and_its_progress_reported(tmp_path):
    line = script(tmp_path, "print('loading')\n"
                            "print('segment 1/2: transformer pass 1/2 done')\n"
                            "print('segment 2/2: transformer pass 2/2 done')\n"
                            "print('wrote out.mp4')\n")
    seen = []
    last = bridge.run(line, str(tmp_path / "run.log"), cwd=str(tmp_path), on_progress=lambda *p: seen.append(p))
    assert seen == [(1, 4), (4, 4)]
    assert last[-1] == "wrote out.mp4"
    assert (tmp_path / "run.log").read_text().splitlines()[0] == "loading"


def test_a_run_that_fails_says_how_and_shows_its_last_lines(tmp_path):
    line = script(tmp_path, "import sys\nprint('ABORT: swap grew by more than 10 GB')\nsys.exit(3)\n")
    with pytest.raises(bridge.Failed) as e:
        bridge.run(line, str(tmp_path / "run.log"), cwd=str(tmp_path))
    assert "exit code 3" in str(e.value) and "ABORT: swap grew" in str(e.value) and "run.log" in str(e.value)


def running(pid):
    """Whether the process is still executing. A zombie is not: where nothing
    reaps orphans (a container whose PID 1 does not), a killed child keeps its
    PID, and os.kill(pid, 0) would call that alive."""
    import subprocess
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(state) and not state.startswith("Z")


@pytest.mark.skipif(os.name == "nt", reason="process groups")
def test_cancelling_stops_the_run_and_what_it_started(tmp_path):
    # the run starts a child, as caffeinate starts the Python that holds the GPU; both must end
    line = script(tmp_path, "import subprocess, sys, time\n"
                            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
                            "print('child', c.pid, flush=True)\n"
                            "time.sleep(600)\n")
    started = time.time()
    with pytest.raises(bridge.Interrupted):
        bridge.run(line, str(tmp_path / "run.log"), cwd=str(tmp_path), poll=0.2,
                   interrupted=lambda: (tmp_path / "run.log").exists() and "child" in (tmp_path / "run.log").read_text())
    assert time.time() - started < 30
    child = int((tmp_path / "run.log").read_text().split()[1])
    for _ in range(50):
        if not running(child):
            break
        time.sleep(0.1)
    else:
        os.kill(child, 9)
        pytest.fail("the run's child outlived the cancel")


HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "comfyui")


@pytest.mark.parametrize("name, node", [("layer-swap-animate.json", "LayerSwapAnimate"),
                                         ("layer-swap-ltx.json", "LayerSwapLTX"),
                                         ("layer-swap-qwen-edit.json", "LayerSwapQwenEdit")])
def test_the_example_workflows_use_nodes_this_pack_has_and_give_every_widget_a_value(name, node):
    with open(os.path.join(HERE, "example_workflows", name)) as f:
        workflow = json.load(f)
    with open(os.path.join(HERE, "nodes.py")) as f:
        source = f.read()
    ours = [n for n in workflow["nodes"] if n["type"].startswith("LayerSwap")]
    assert node in [n["type"] for n in ours]
    for n in ours:
        assert f'"{n["type"]}": {n["type"]},' in source     # registered under that name
        assert len(n["widgets_values"]) >= 6
    linked = {link[3] for link in workflow["links"]}           # ids of nodes something is connected to
    assert all(n["id"] in linked for n in ours if n["type"] != "LayerSwapSettings")


def test_the_guide_names_files_that_exist():
    with open(os.path.join(HERE, "README.md")) as f:
        guide = f.read()
    for path in ("images/animate.png", "images/ltx.png", "example_workflows/layer-swap-animate.json",
                 "example_workflows/layer-swap-ltx.json", "example_workflows/layer-swap-qwen-edit.json"):
        assert path in guide
        assert os.path.exists(os.path.join(HERE, path))
