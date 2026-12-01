#!/usr/bin/env bash
# Set up layer-swap-harness in a virtual environment. See usage() for the options.
#
# Without a checkout, in the same way as Homebrew's installer:
#
#   /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/iotConfig/layer-swap-harness/HEAD/install.sh)"
#   /bin/bash -c "$(curl -fsSL .../install.sh)" -- --video     # options go after --
#
# it clones the repo into ./layer-swap-harness first (or reuses that folder, or
# the checkout it is run in). It downloads no models and installs nothing into
# ComfyUI: the README says which script fetches which model, and how large each
# one is.
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/iotConfig/layer-swap-harness.git}"
PYTHON="${PYTHON:-python3}"
video_flag="" comfy_dir="" run_tests=1

# Printed from here, not read back from "$0": under `bash -c "$(curl ...)"`
# there is no script file to read, and $0 is just "bash" (or "--").
usage() {
  cat <<'EOF'
Set up layer-swap-harness in a virtual environment (.venv).

  install.sh                 language models (MLX, Apple Silicon)
  install.sh --video         the video runners as well (PyTorch + diffusers)
  install.sh --video-only    the video runners alone (any OS, e.g. Linux + NVIDIA)
  install.sh --comfyui DIR   the video runners, and link the nodes into the
                             ComfyUI in DIR (add --video for MLX as well)
  install.sh --no-tests      skip the test run at the end

From curl, options go after --:
  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/iotConfig/layer-swap-harness/HEAD/install.sh)" -- --video

Outside a checkout it clones the repo into ./layer-swap-harness first.
It downloads no models.
EOF
}

say() { printf '\n==> %s\n' "$*"; }
die() { printf 'install.sh: %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --video) [ "$video_flag" = only ] || video_flag=also ;;
    --video-only) video_flag=only ;;
    # An empty value ("--comfyui=" or an unset variable) is refused: let through,
    # it would read as "no ComfyUI", install the wrong half and link nothing.
    --comfyui) [ -n "${2:-}" ] || die "--comfyui needs the ComfyUI folder"; comfy_dir="$2"; shift ;;
    --comfyui=*) comfy_dir="${1#--comfyui=}"
                 [ -n "$comfy_dir" ] || die "--comfyui needs the ComfyUI folder" ;;
    --no-tests) run_tests=0 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "install.sh: unknown option '$1' (try --help)" >&2; exit 2 ;;
  esac
  shift
done

# MLX unless the video runners alone were asked for (--video-only, or
# --comfyui without --video); the video runners whenever any of the three is given.
want_core=1 want_video=0
if [ -n "$video_flag" ] || [ -n "$comfy_dir" ]; then want_video=1; fi
if [ "$video_flag" = only ] || { [ -n "$comfy_dir" ] && [ "$video_flag" != also ]; }; then
  want_core=0
fi

# Check the ComfyUI folder before installing anything, so a typo costs nothing.
link=""
if [ -n "$comfy_dir" ]; then
  comfy_dir="${comfy_dir/#\~/$HOME}"
  [ -d "$comfy_dir" ] || die "no folder at $comfy_dir"
  comfy_dir="$(cd "$comfy_dir" && pwd)"
  [ -d "$comfy_dir/custom_nodes" ] && [ -d "$comfy_dir/comfy" ] \
    || die "$comfy_dir does not look like ComfyUI (no custom_nodes/ and comfy/ in it)"
  link="$comfy_dir/custom_nodes/layer-swap-harness"
fi

# Find the checkout: the script's own folder, the current folder (the curl
# one-liner run inside a checkout has no script file), or clone one.
here=""
if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "${BASH_SOURCE[0]}" ]; then
  here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
if { [ -z "$here" ] || [ ! -d "$here/lsh" ]; } && [ -d lsh ] && [ -f install.sh ]; then
  here="$(pwd)"
fi
if [ -z "$here" ] || [ ! -d "$here/lsh" ]; then
  command -v git >/dev/null || die "git is needed to fetch the repository"
  if [ -d layer-swap-harness/lsh ]; then
    say "Using the existing checkout in ./layer-swap-harness"
  else
    say "Cloning $REPO_URL"
    git clone --depth 1 "$REPO_URL" layer-swap-harness
  fi
  here="$(cd layer-swap-harness && pwd)"
fi
cd "$here"

# Something already at the link's place is left alone unless it is our link.
if [ -n "$link" ] && { [ -e "$link" ] || [ -L "$link" ]; }; then
  if [ -L "$link" ] && [ "$(cd "$link" 2>/dev/null && pwd -P)" = "$(cd comfyui && pwd -P)" ]; then
    :  # already linked to this checkout
  else
    die "$link already exists and is not a link to $here/comfyui; move it aside and run again"
  fi
fi

# Python 3.10 or newer.
command -v "$PYTHON" >/dev/null || die "$PYTHON not found; install Python 3.10+ or set PYTHON=/path/to/python"
"$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 10))' \
  || die "Python 3.10+ is needed; $PYTHON is $("$PYTHON" -V 2>&1)"

os="$(uname -s)" arch="$(uname -m)"
if [ "$want_core" = 1 ] && { [ "$os" != Darwin ] || [ "$arch" != arm64 ]; }; then
  die "the language-model harness runs on MLX, which needs an Apple Silicon Mac (this is $os $arch).
Use --video-only for the video runners on this machine."
fi

if [ -x .venv/bin/python ]; then
  say "Reusing .venv"
else
  say "Creating .venv with $("$PYTHON" -V 2>&1)"
  "$PYTHON" -m venv .venv
fi
pip=(.venv/bin/python -m pip install --disable-pip-version-check)

if [ "$want_core" = 1 ]; then
  say "Installing the language-model harness (mlx, numpy, tokenizers, pytest)"
  "${pip[@]}" mlx numpy pytest tokenizers
fi

if [ "$want_video" = 1 ]; then
  if [ "$os" = Linux ] && ! command -v nvidia-smi >/dev/null; then
    # No NVIDIA card: the CPU wheel, not gigabytes of CUDA libraries.
    say "No NVIDIA card found: installing the CPU build of torch and torchvision"
    "${pip[@]}" torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
  fi
  say "Installing the video runners (requirements-video.txt; diffusers builds from git)"
  "${pip[@]}" -r requirements-video.txt
fi

if [ "$run_tests" = 1 ]; then
  say "Running the tests"
  tests=()
  if [ "$want_core" = 0 ]; then
    tests=(tests/test_animate_segments.py tests/test_device.py
           tests/test_full_models.py tests/test_generic.py tests/test_qwen_edit.py)
  fi
  # The ${a[@]+...} form: macOS's bash 3.2 calls an empty array unbound under set -u.
  .venv/bin/python -m pytest -q ${tests[@]+"${tests[@]}"}
fi

if [ -n "$link" ]; then
  if [ -L "$link" ]; then
    say "ComfyUI nodes already linked: $link"
  else
    ln -s "$here/comfyui" "$link"
    say "Linked the ComfyUI nodes: $link -> $here/comfyui"
  fi
  echo "    Restart ComfyUI; the nodes are under layer-swap. Models go in $here/models"
  echo "    (comfyui/README.md, step 2, has the download commands and sizes)."
fi

say "Done. From $here:"
if [ "$want_core" = 1 ]; then
  cat <<'EOF'
  .venv/bin/python -m lsh make-synthetic --out models/synth-1g      # 480 MB, no download
  .venv/bin/python -m lsh generate --model models/synth-1g --budget-mb 130 --prompt "hello"
EOF
fi
if [ "$want_video" = 1 ]; then
  cat <<'EOF'
  .venv/bin/python scripts/run.py --list        # models found, and what each name means
  .venv/bin/python scripts/ltx25_download.py    # gated: needs `hf auth login` and the licence
EOF
fi
