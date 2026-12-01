"""Bake a LoRA into a copy of a diffusers model's transformer, one tensor at a time.

    fuse_lora.py --model models/Qwen-Image-Edit-2511 \\
                 --lora Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors \\
                 --out models/Qwen-Image-Edit-2511-Lightning-4steps --preset qwen-edit-lightning

Why not diffusers' own load_lora_weights: it keeps the LoRA as extra layers
beside every Linear, which the group offloading here does not expect, and its
fuse_lora rewrites every weight in memory - 38 GB for Qwen-Image-Edit, on a
machine that has 16. This reads one tensor, adds the LoRA's product to it if it
has one, writes it, and moves on: memory is the largest single tensor.

The output is an ordinary model folder. The transformer is the fused copy (as
large as the original); every other component is a link to the original
folder, so nothing else is copied. --preset also writes the scheduler and the
step count and guidance the LoRA was distilled for (layer_swap.json, which the
runner reads as that folder's defaults), so the folder runs with the LoRA's
recipe without being told.

LoRA format: per targeted module `<module>.lora_down.weight` [r, in],
`<module>.lora_up.weight` [out, r] and optionally `<module>.alpha`. The change
is W += scale * alpha / r * up @ down, worked out in float32 and stored in the
weight's own dtype. Also accepted: `lora_A`/`lora_B` names, and a
`diffusion_model.` or `transformer.` prefix. A LoRA key that matches no weight
stops the run before anything is written.
"""
import argparse
import json
import math
import os
import re
import struct
import sys

import numpy as np

DTYPES = {"BF16": ("bfloat16", 2), "F16": ("float16", 2), "F32": ("float32", 4)}
RECIPE = "layer_swap.json"

# What a LoRA was distilled for. scheduler: the FlowMatchEulerDiscreteScheduler config; recipe: layer_swap.json.
PRESETS = {
    # lightx2v's own diffusers script (ModelTC/LightX2V-Qwen-Image-Lightning, generate_with_diffusers.py):
    # "We use shift=3 in distillation"; 4 steps, true CFG 1.0. The 8-step LoRA takes the same, with 8 steps.
    "qwen-edit-lightning": {
        "scheduler": {
            "_class_name": "FlowMatchEulerDiscreteScheduler", "base_image_seq_len": 256,
            "base_shift": math.log(3), "invert_sigmas": False, "max_image_seq_len": 8192,
            "max_shift": math.log(3), "num_train_timesteps": 1000, "shift": 1.0, "shift_terminal": None,
            "stochastic_sampling": False, "time_shift_type": "exponential", "use_beta_sigmas": False,
            "use_dynamic_shifting": True, "use_exponential_sigmas": False, "use_karras_sigmas": False,
        },
        "recipe": {"steps": 4, "true_cfg": 1.0},
    },
}


def read_header(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    return header, 8 + n


def read_tensor(f, start, info):
    """One tensor of an open safetensors file as a float32 numpy array (or raw, for other dtypes)."""
    a, b = info["data_offsets"]
    f.seek(start + a)
    raw = f.read(b - a)
    dtype = info["dtype"]
    if dtype == "BF16":
        u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).reshape(info["shape"])
    if dtype in ("F16", "F32"):
        return np.frombuffer(raw, dtype=DTYPES[dtype][0]).astype(np.float32).reshape(info["shape"])
    raise SystemExit(f"cannot fuse into a {dtype} tensor")


def to_bytes(x, dtype):
    """float32 array -> the bytes of `dtype`. BF16 rounds to nearest even, as torch does."""
    if dtype == "BF16":
        u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
        rounded = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
        return rounded.astype(np.uint16).tobytes()
    return np.ascontiguousarray(x, dtype=DTYPES[dtype][0]).tobytes()


def lora_modules(path, scale):
    """{module name: (up, down, factor)} from a LoRA file, factor = scale * alpha / rank."""
    header, start = read_header(path)
    header.pop("__metadata__", None)
    parts = {}
    for key in header:
        name = re.sub(r"^(diffusion_model|transformer)\.", "", key)
        m = re.fullmatch(r"(.+)\.(lora_down|lora_A|lora_up|lora_B)\.weight|(.+)\.alpha", name)
        if not m:
            raise SystemExit(f"{path}: {key} is not a lora_down/lora_up/alpha (or lora_A/lora_B) tensor")
        module, kind = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), "alpha")
        kind = {"lora_A": "lora_down", "lora_B": "lora_up"}.get(kind, kind)
        parts.setdefault(module, {})[kind] = key
    out = {}
    with open(path, "rb") as f:
        for module, p in parts.items():
            if "lora_down" not in p or "lora_up" not in p:
                raise SystemExit(f"{path}: {module} has {sorted(p)}, not both lora_down and lora_up")
            down = read_tensor(f, start, header[p["lora_down"]])
            up = read_tensor(f, start, header[p["lora_up"]])
            rank = down.shape[0]
            alpha = float(read_tensor(f, start, header[p["alpha"]]).reshape(-1)[0]) if "alpha" in p else rank
            out[module] = (up, down, scale * alpha / rank)
    return out


def fuse_file(src, dst, lora, used):
    """Copy one safetensors file, adding the LoRA product to each weight it targets. Same header,
    same offsets: the change keeps every tensor's shape and dtype."""
    header, start = read_header(src)
    with open(src, "rb") as f, open(dst + ".partial", "wb") as out:
        f.seek(0)
        out.write(f.read(start))  # the header, unchanged
        order = sorted((v["data_offsets"][0], k) for k, v in header.items() if k != "__metadata__")
        for _, key in order:
            info = header[key]
            a, b = info["data_offsets"]
            module = key[:-len(".weight")] if key.endswith(".weight") else None
            if module in lora:
                up, down, factor = lora[module]
                w = read_tensor(f, start, info)
                if w.shape != (up.shape[0], down.shape[1]):
                    raise SystemExit(f"{key} is {list(w.shape)}; the LoRA makes {[up.shape[0], down.shape[1]]}")
                data = to_bytes(w + factor * (up @ down), info["dtype"])
                used.add(module)
            else:
                f.seek(start + a)
                data = f.read(b - a)
            assert len(data) == b - a, key
            out.seek(start + a)
            out.write(data)
    os.replace(dst + ".partial", dst)


def weight_names(folder):
    names = set()
    for n in os.listdir(folder):
        if n.endswith(".safetensors"):
            header, _ = read_header(os.path.join(folder, n))
            names.update(k for k in header if k != "__metadata__")
    return names


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a diffusers model folder")
    ap.add_argument("--lora", required=True, help="the LoRA .safetensors file")
    ap.add_argument("--out", required=True, help="the new model folder (must not exist)")
    ap.add_argument("--component", default="transformer", help="the folder inside --model the LoRA is for")
    ap.add_argument("--scale", type=float, default=1.0, help="LoRA strength")
    ap.add_argument("--preset", choices=sorted(PRESETS),
                    help="also write the scheduler and recipe this LoRA was distilled for")
    a = ap.parse_args(argv)
    model = os.path.realpath(a.model)
    src = os.path.join(model, a.component)
    if not os.path.exists(os.path.join(model, "model_index.json")) or not os.path.isdir(src):
        raise SystemExit(f"{a.model}: not a diffusers folder with a {a.component}/ in it")
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; give a new folder")

    lora = lora_modules(a.lora, a.scale)
    factors = sorted({round(f, 6) for _, _, f in lora.values()})
    have = weight_names(src)
    missing = sorted(m for m in lora if m + ".weight" not in have)
    if missing:
        raise SystemExit(f"{len(missing)} of the LoRA's {len(lora)} modules match no weight in {src}, e.g. "
                         + ", ".join(missing[:3]))
    print(f"{len(lora)} modules, scale x alpha / rank = {', '.join(map(str, factors))}", flush=True)

    # A folder fused before carries a recipe. Never link it: writing ours would follow the link and
    # overwrite the source's. Inherit what it says unless a preset replaces it.
    try:
        with open(os.path.join(model, RECIPE)) as f:
            inherited = json.load(f)
    except FileNotFoundError:
        inherited = {}

    os.makedirs(a.out)
    for name in sorted(os.listdir(model)):
        if name in (a.component, RECIPE) or name.startswith(".") or (a.preset and name == "scheduler"):
            continue
        os.symlink(os.path.join(model, name), os.path.join(a.out, name))
    dst = os.path.join(a.out, a.component)
    os.makedirs(dst)
    used = set()
    names = sorted(os.listdir(src))
    for i, name in enumerate(names):
        path = os.path.join(src, name)
        if name.endswith(".safetensors"):
            print(f"[{i + 1}/{len(names)}] {name}", flush=True)
            fuse_file(path, os.path.join(dst, name), lora, used)
        else:
            with open(path, "rb") as f, open(os.path.join(dst, name), "wb") as out:
                out.write(f.read())
    assert used == set(lora), sorted(set(lora) - used)[:3]
    recipe = {k: inherited[k] for k in ("steps", "true_cfg", "preset") if k in inherited}
    recipe["loras"] = inherited.get("loras", []) + [{"file": os.path.basename(a.lora), "scale": a.scale}]
    recipe["fused_from"] = model
    if a.preset:
        preset = PRESETS[a.preset]
        os.makedirs(os.path.join(a.out, "scheduler"))
        with open(os.path.join(a.out, "scheduler", "scheduler_config.json"), "w") as f:
            json.dump(preset["scheduler"], f, indent=2)
        recipe.update(preset["recipe"], preset=a.preset)
    path = os.path.join(a.out, RECIPE)
    assert not os.path.islink(path)
    with open(path, "w") as f:
        json.dump(recipe, f, indent=2)
    print(f"wrote {a.out}: {a.component}/ fused, everything else linked to {model}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
