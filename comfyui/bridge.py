"""What the ComfyUI nodes need that is not ComfyUI: where the harness is, the
command line for a run, how far a run has got, and running it.

The nodes do not import the harness. They run scripts/run.py as its own
process, with the harness's own Python. Three reasons:

- the harness needs a development build of diffusers; ComfyUI's environment
  has none, and installing one there is how other custom nodes break;
- the harness sets the GPU allocator's limits before torch is imported, which
  cannot be done inside a ComfyUI that imported torch at start-up;
- a run that the swap guard stops, or that runs out of memory, ends that
  process and not ComfyUI.

Nothing here imports torch, numpy or comfy, so it is tested without them.
"""
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))  # realpath: custom_nodes holds a symlink
ANIMATE = ("WanAnimate2Pipeline",)
LTX = ("LTX2Pipeline",)
QWEN_EDIT = ("QwenImageEditPlusPipeline",)
SETTINGS = {
    "max_swap_gb": 10.0,    # the run stops itself when swap grows by more than this
    "prefetch": 1,          # transformer blocks read ahead
    "kv_on_disk": True,     # Animate: the driving video's key/value cache in files
    "attention_mb": 700.0,  # Animate: size of one block of attention scores
    "models_dir": "",       # "" = models/ in the harness
    "python": "",           # "" = .venv/bin/python in the harness, or $LSH_PYTHON
}
# Set by a shell, by ComfyUI's own launcher or by its virtual environment; none of it is the harness's.
# PYTORCH_MPS_HIGH_WATERMARK_RATIO in particular: above the default the Mac resets instead of failing.
NOT_INHERITED = ("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "PYTORCH_MPS_LOW_WATERMARK_RATIO",
                 "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "__PYVENV_LAUNCHER__")


class Failed(RuntimeError):
    """A run that ended without its result. The message ends with the last lines it printed."""


class Interrupted(Exception):
    """The caller asked for the run to stop, and it has."""


def settings(given=None):
    """The defaults with whatever a settings node gave laid over them."""
    out = dict(SETTINGS)
    for k, v in (given or {}).items():
        if k not in SETTINGS:
            raise ValueError(f"unknown setting {k!r}; known: {', '.join(SETTINGS)}")
        out[k] = v
    return out


def python(s, root=ROOT, environ=None):
    """The interpreter that has the harness's packages."""
    environ = os.environ if environ is None else environ
    for path, said_by in ((s["python"], "the settings node"), (environ.get("LSH_PYTHON", ""), "$LSH_PYTHON")):
        if path:
            if not os.path.exists(path):
                raise Failed(f"{said_by} names the Python {path}, which does not exist")
            return path
    name = os.path.join("Scripts", "python.exe") if os.name == "nt" else os.path.join("bin", "python")
    path = os.path.join(root, ".venv", name)
    if not os.path.exists(path):
        raise Failed(f"no Python at {path}. Create the harness's environment there, or name its Python in "
                     "a Layer-Swap Settings node or in $LSH_PYTHON")
    return path


def models_dir(s, root=ROOT):
    return s["models_dir"] or os.path.join(root, "models")


def models(folder, classes):
    """Names of the folders in `folder` whose model_index.json names one of these pipelines."""
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return []
    out = []
    for n in names:
        try:
            with open(os.path.join(folder, n, "model_index.json")) as f:
                if json.load(f).get("_class_name") in classes:
                    out.append(n)
        except (OSError, ValueError, AttributeError):
            pass
    return out


def choices(classes, s=None, root=ROOT):
    """What a node's model menu offers; never empty, because ComfyUI refuses an empty menu."""
    return models(models_dir(settings(s), root), classes) or ["(none found: set models_dir in Layer-Swap Settings)"]


def base(s, model, root):
    line = [python(s, root), "-W", "ignore", os.path.join(root, "scripts", "run.py"), model,
            "--models-dir", models_dir(s, root)]
    if sys.platform == "darwin":
        line = ["caffeinate", "-i", *line]  # a run is hours; the Mac must not sleep in the middle
    return line


def animate_command(model, image, driving, out, prompt, width, height, segment_frames, steps, seed,
                    guidance=0.0, negative_prompt="", s=None, root=ROOT):
    """steps 0 and guidance 0 mean the model's own (10 and off distilled, 40 and 3 full)."""
    s = settings(s)
    if segment_frames < 5 or segment_frames % 4 != 1:
        raise Failed(f"segment_frames must be 4k+1 and at least 5 (5, 9, 13, 17, ... 81); got {segment_frames}")
    line = base(s, model, root) + [
        "--image", image, "--video", driving, "--out", out, "--prompt", prompt,
        "--width", str(width), "--height", str(height), "--frames", "0",
        "--segment-frames", str(segment_frames), "--seed", str(seed),
        "--max-swap-gb", f"{s['max_swap_gb']:g}", "--prefetch", str(s["prefetch"]),
        "--attention-mb", f"{s['attention_mb']:g}"]
    if s["kv_on_disk"]:
        line.append("--kv-on-disk")
    if steps:
        line += ["--steps", str(steps)]
    if guidance:
        line += ["--guidance", f"{guidance:g}"]
    if negative_prompt.strip():
        line += ["--negative-prompt", negative_prompt]
    return line


def ltx_command(model, out, prompt, width, height, frames, fps, seed, full=False, steps=0,
                image=None, last_image=None, enhance=False, s=None, root=ROOT):
    """steps 0 means the model's own; steps are only the full model's to set."""
    s = settings(s)
    if frames < 9 or frames % 8 != 1:
        raise Failed(f"frames must be 8k+1 (9, 17, 25, ...); got {frames}")
    if steps and not full:
        raise Failed("steps are fixed for the distilled LTX model; leave steps at 0 or switch full on")
    line = base(s, model, root) + [
        "--out", out, "--prompt", prompt, "--width", str(width), "--height", str(height),
        "--frames", str(frames), "--fps", f"{fps:g}", "--seed", str(seed),
        "--max-swap-gb", f"{s['max_swap_gb']:g}", "--prefetch", str(s["prefetch"])]
    if full:
        line.append("--full")
    if steps:
        line += ["--steps", str(steps)]
    if image:
        line += ["--image", image]
    if last_image:
        line += ["--last-image", last_image]
    if enhance:
        line.append("--enhance")
    return line


def qwen_edit_command(model, images, out, prompt, seed, steps=0, true_cfg=0.0, width=0, height=0,
                      reference_size=1024, negative_prompt="", s=None, root=ROOT):
    """images: one to three image files, picture 1, 2, 3 to the prompt. steps, true_cfg, width and
    height 0 mean the runner's own (the model folder's layer_swap.json if it has one, as a fused
    Lightning folder does, else the model card's 40 steps and true CFG 4; the last image's shape at
    about one megapixel). Each input is encoded at about reference_size squared pixels."""
    s = settings(s)
    if not 1 <= len(images) <= 3:
        raise Failed(f"Qwen-Image-Edit takes one to three images; got {len(images)}")
    if bool(width) != bool(height):
        raise Failed("set width and height together, or leave both at 0 to follow the last image's shape")
    for name, v in (("width", width), ("height", height)):
        if v and v % 16:
            raise Failed(f"{name} must be a multiple of 16; got {v}")
    if reference_size < 64:
        raise Failed(f"reference_size must be at least 64; got {reference_size}")
    line = base(s, model, root)
    for image in images:
        line += ["--image", image]
    line += ["--out", out, "--prompt", prompt, "--seed", str(seed),
             "--reference-pixels", str(reference_size * reference_size),
             "--max-swap-gb", f"{s['max_swap_gb']:g}", "--prefetch", str(s["prefetch"])]
    if steps:
        line += ["--steps", str(steps)]
    if true_cfg:
        line += ["--true-cfg", f"{true_cfg:g}"]
    if width:
        line += ["--width", str(width), "--height", str(height)]
    if negative_prompt.strip():
        line += ["--negative-prompt", negative_prompt]
    return line


def environment(environ=None):
    environ = os.environ if environ is None else environ
    return {k: v for k, v in environ.items() if k not in NOT_INHERITED}


_ANIMATE_PASS = re.compile(r"segment (\d+)/(\d+): transformer pass (\d+)/(\d+) done")
_LTX_STEP = re.compile(r"denoise step (\d+)/(\d+) done")  # LTX-2.5 and Qwen-Image-Edit


def progress(line):
    """(done, total) if this line of a run's log says how far it is, else None."""
    m = _ANIMATE_PASS.search(line)
    if m:
        seg, n_seg, n, total = map(int, m.groups())
        return (seg - 1) * total + n, n_seg * total
    m = _LTX_STEP.search(line)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None


def stop(proc):
    """End the run and everything it started (caffeinate is the parent of the Python that holds the GPU)."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            proc.terminate()
        else:
            os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            proc.kill()
        else:
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        pass


def run(line, log_path, cwd=ROOT, on_progress=None, interrupted=None, environ=None, poll=1.0):
    """Run `line` to its end, copying what it prints to log_path.

    on_progress(done, total) is called as the log says so. interrupted() is
    asked about once a second; when it answers true the run is stopped and
    Interrupted is raised. A run that exits non-zero raises Failed."""
    proc = subprocess.Popen(line, cwd=cwd, env=environment(environ), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace",
                            start_new_session=os.name != "nt")
    lines, last = queue.Queue(), []

    def read():
        for text in proc.stdout:
            lines.put(text)
        lines.put(None)

    threading.Thread(target=read, daemon=True).start()
    try:
        with open(log_path, "a") as log:
            while True:
                try:
                    text = lines.get(timeout=poll)
                except queue.Empty:
                    text = ""
                if text is None:
                    break
                if interrupted and interrupted():
                    raise Interrupted()
                if not text:
                    continue
                log.write(text)
                log.flush()
                for part in text.replace("\r", "\n").splitlines():  # progress bars rewrite one line
                    if part.strip():
                        last = (last + [part.rstrip()])[-15:]
                        p = progress(part)
                        if p and on_progress:
                            on_progress(*p)
        code = proc.wait()
    finally:
        stop(proc)
    if code:
        raise Failed(f"the run ended with exit code {code}; its log is {log_path}\n" + "\n".join(last))
    return last
