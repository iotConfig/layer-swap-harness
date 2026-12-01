"""One command for every model here, video, image or text, including ones
nothing here was written for.

    run.py ltx      --prompt "..." [--image first.png] [--last-image last.png]
    run.py wan      --prompt "..." [--image first.png] [--last-image last.png]
    run.py animate  --prompt "..." --image person.png --video dance.mp4
    run.py qwen-edit --prompt "..." --image in.png [--image other.png] --out edited.png
    run.py Qwen3.8-27B --prompt "..." --dtype float16 --budget-mb 9000 --think off
    run.py <folder> ...              any model folder, or its name inside models/
    run.py --list                    the models found, and what runs each
    run.py wan --help                the options of that model's own runner

It names the model folder and hands everything else, unchanged, to what runs
it. Options and defaults therefore differ per runner; --help after the model
lists them. What a folder is follows from its contents, not its name:

  model_index.json naming LTX-2.5, Wan 2.2, Wan Animate-2 or Qwen-Image-Edit
        -> ltx25.py, wan.py, wan_animate.py, qwen_edit.py: tuned for that model
  model_index.json naming any other diffusers pipeline
        -> generic.py: loads it as it is and puts what is too big on disk
  config.json beside *.safetensors, a layout lsh reads (Llama-style, Qwen3.x)
        -> python -m lsh generate
  config.json beside *.safetensors, anything else
        -> generic.py, through transformers

So a new model needs no new code to be tried: point run.py at its folder.
generic.py is the fallback, not the fast path; its help says what it cannot
know about a model. --generic sends a model that has its own runner through
generic.py instead.

The names ltx, wan, animate and qwen-edit are looked up in --models-dir (default:
models/ beside scripts/) by pipeline class. "wan" means the image-to-video
repo when --image is given and the text-to-video repo otherwise. Where several
folders hold the same pipeline, the bfloat16 copy made by to_bf16.py wins,
then the distilled model over the full one (so "animate" is the distilled
Animate-2; the full one is run by its folder name). If that does not settle
it, name the folder. The full LTX-2.5 transformer lives in the same folder as
the distilled one: run.py ltx --full.

--dry-run prints the command line it would run and stops.
"""
import argparse
import importlib
import json
import os
import shlex
import sys

# pipeline class in model_index.json -> (name on the command line, script)
PIPELINES = {
    "LTX2Pipeline": ("ltx", "ltx25"),
    "WanPipeline": ("wan", "wan"),
    "WanImageToVideoPipeline": ("wan", "wan"),
    "WanAnimate2Pipeline": ("animate", "wan_animate"),
    "QwenImageEditPlusPipeline": ("qwen-edit", "qwen_edit"),
}
NAMES = sorted({name for name, _ in PIPELINES.values()})
LLM = "language model"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")


def lsh_reads(folder):
    """Whether the text harness can index this checkpoint (Llama-style or Qwen3.x)."""
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    try:
        from lsh.index import ModelIndex
        ModelIndex(folder)
        return True
    except Exception:
        return False


def describe(folder):
    """(runner, what it is) for a model folder, or None if it is not one.
    runner: ltx25, wan, wan_animate, qwen_edit, lsh or generic."""
    try:
        with open(os.path.join(folder, "model_index.json")) as f:
            cls = json.load(f).get("_class_name")
        if not isinstance(cls, str):
            return None
        return (PIPELINES[cls][1] if cls in PIPELINES else "generic"), cls
    except (ValueError, AttributeError):
        return None
    except OSError:
        pass  # no model_index.json: not a pipeline, maybe a language model
    try:
        files = os.listdir(folder)
    except OSError:
        return None
    if "config.json" not in files or not any(f.endswith(".safetensors") for f in files):
        return None
    return ("lsh" if lsh_reads(folder) else "generic"), LLM


def found(models_dir):
    """[(folder, runner, what it is)] for every folder in models_dir this can run."""
    try:
        names = sorted(os.listdir(models_dir))
    except OSError:
        return []
    out = []
    for n in names:
        d = describe(os.path.join(models_dir, n))
        if d:
            out.append((os.path.join(models_dir, n), *d))
    return out


def has_option(args, option):
    return any(a == option or a.startswith(option + "=") for a in args)


def wanted_classes(name, args):
    """The pipeline classes a name can mean, given the rest of the command line."""
    if name == "wan":
        return ["WanImageToVideoPipeline" if has_option(args, "--image") else "WanPipeline"]
    return [cls for cls, (n, _) in PIPELINES.items() if n == name]


def pick(model, args, models_dir):
    """(runner, folder) for a name or a folder. Raises SystemExit with the reason."""
    if model not in NAMES:
        for folder in (model, os.path.join(models_dir, model)):
            d = describe(folder)
            if d:
                return d[0], folder
        raise SystemExit(f"{model}: not one of {', '.join(NAMES)}, and not a folder (here or in {models_dir}) "
                         f"holding a diffusers pipeline (model_index.json) or a language model "
                         f"(config.json beside *.safetensors)")
    classes = wanted_classes(model, args)
    folders = [folder for folder, _, what in found(models_dir) if what in classes]
    # A name means the copy to reach for first: the bfloat16 one, then the distilled one.
    for mark in ("bf16", "distilled"):
        if len(folders) > 1:
            folders = [f for f in folders if mark in os.path.basename(f).lower()] or folders
    if not folders:
        raise SystemExit(f"no {' or '.join(classes)} folder in {models_dir}")
    if len(folders) > 1:
        raise SystemExit(f"{model} could be any of these; name the folder instead:\n  " + "\n  ".join(folders))
    return PIPELINES[classes[0]][1], folders[0]


def command(runner, folder, rest):
    if runner == "lsh":
        return ["python", "-m", "lsh", "generate", "--model", folder, *rest]
    return [f"{runner}.py", "--model", folder, *rest]


def listing(models_dir):
    lines = [f"models in {models_dir}:"]
    lines += [f"  {os.path.basename(folder):42} {what:26} -> {'lsh' if runner == 'lsh' else runner + '.py'}"
              for folder, runner, what in found(models_dir)] or ["  none"]
    lines.append("names:")
    for name, args, label in (("ltx", [], "ltx"), ("wan", [], "wan"),
                              ("wan", ["--image"], "wan --image"), ("animate", [], "animate"),
                              ("qwen-edit", [], "qwen-edit")):
        try:
            answer = os.path.basename(pick(name, args, models_dir)[1])
        except SystemExit as e:
            answer = f"({str(e).splitlines()[0]})"
        lines.append(f"  {label:14} {answer}")
    lines.append("anything else is named by its folder")
    return "\n".join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    own = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    own.add_argument("--models-dir", default=MODELS_DIR)
    own.add_argument("--dry-run", action="store_true")
    own.add_argument("--generic", action="store_true")
    own.add_argument("--list", action="store_true")
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return
    if argv[0].startswith("-"):
        a, rest = own.parse_known_args(argv)
        if a.list and not rest:
            print(listing(a.models_dir))
            return
        raise SystemExit(f"name the model first: run.py {{{','.join(NAMES)},FOLDER}} [options]")
    a, rest = own.parse_known_args(argv[1:])
    if has_option(rest, "--model"):
        raise SystemExit("--model is set by the name or folder given first; leave it out")
    runner, folder = pick(argv[0], rest, a.models_dir)
    if a.generic:
        runner = "generic"
    line = command(runner, folder, rest)
    if a.dry_run:
        print(" ".join(shlex.quote(x) for x in line))
        return
    if runner == "lsh":
        from lsh.cli import main as lsh_main  # ROOT is on sys.path: describe() put it there
        lsh_main(line[3:])
        return
    sys.argv = line
    importlib.import_module(runner).main()


if __name__ == "__main__":
    main()
