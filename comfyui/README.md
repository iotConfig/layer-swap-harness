# Running the harness from ComfyUI

Four nodes put the layer-swap harness inside a ComfyUI workflow: a model
larger than the machine's memory, run one transformer block at a time, with
ordinary ComfyUI images in and out.

| node | what it makes |
|---|---|
| **Layer-Swap Animate (Wan Animate-2)** | a character image plus a driving video of a person moving → the character doing that movement |
| **Layer-Swap LTX-2.5** | a prompt (and optionally a first and last image) → video with sound |
| **Layer-Swap Qwen-Image-Edit-2511** | one to three images plus an instruction → the edited image |
| **Layer-Swap Settings** | optional: memory limits, read-ahead, where the models and the Python are |

Animate and LTX were tried on a 16 GB Apple Silicon Mac and on Linux with an
RTX 4090. Qwen-Image-Edit was run on the Mac outside ComfyUI; the node itself
has not been run with the real model yet (see step 6). Not tried on Windows.

## 1. Set up the harness (once)

The nodes do not install anything into ComfyUI. They start the harness as
its own program, with its own Python, so the harness needs its environment.
One command makes it and links the nodes into ComfyUI (step 3) as well:

```bash
cd /path/to/layer-swap-harness
./install.sh --comfyui /path/to/ComfyUI
```

It checks the folder really is ComfyUI before installing anything, and
leaves alone anything already at `custom_nodes/layer-swap-harness` that is
not its own link. By hand instead:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-video.txt
```

The folder must be called `.venv` and sit in the harness folder; that is
where the nodes look. (Somewhere else? Name its Python in a Layer-Swap
Settings node, or in the `LSH_PYTHON` environment variable.)

## 2. Get a model (once)

Models are diffusers folders inside `models/` in the harness folder, not the
single files in ComfyUI's own model folders.

**Animate** (43 GB download, open licence, no login):

```bash
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Wan-AI/Wan2.2-Animate-2-14B-Distilled-Diffusers', local_dir='models/Wan2.2-Animate-2-14B-Distilled-Diffusers')"
```

**LTX-2.5** (about 77 GB with the prompt enhancer): accept the licence on the
[model page](https://huggingface.co/Lightricks/LTX-2.5-Diffusers), log in
with `.venv/bin/hf auth login`, then:

```bash
.venv/bin/python scripts/ltx25_download.py
```

**Qwen-Image-Edit-2511** (57.7 GB download, Apache-2.0, no login; with
`--lightning`, also the 850 MB 4-step LoRA fused into a second folder, 38 GB):

```bash
.venv/bin/python scripts/qwen_edit_download.py --lightning
```

The first run of each model also writes its weights again as per-block
files next to it (`models/<name>-offload`, about the size of the model), so
keep twice the download free.

## 3. Add the nodes to ComfyUI (once)

`install.sh --comfyui` has done this already. Otherwise link the `comfyui`
folder of the harness into ComfyUI's `custom_nodes`. Either way, restart
ComfyUI:

```bash
ln -s /path/to/layer-swap-harness/comfyui /path/to/ComfyUI/custom_nodes/layer-swap-harness
```

The nodes are in the node menu under **layer-swap**. The model menu on each
node lists what it found in `models/`; it is read when ComfyUI starts, so
restart ComfyUI after adding a model.

## 4. Animate a character

Open `example_workflows/layer-swap-animate.json` (drag the file onto the
ComfyUI window, or pick it under Templates → layer-swap-harness).

![The Animate workflow](images/animate.png)

1. **Load Image**: the character. The first image is used; the clip takes
   its shape.
2. **Load Video** → **Get Video Components**: a clip of a person moving.
   Every frame is used, so a short clip is a short run. Its `images` go to
   `driving_video`.
3. **Layer-Swap Animate**: pick the model and write a prompt that says what
   is in the picture. Leave `steps` and `guidance` at 0 for the model's own
   (10 steps, no guidance for the distilled model). `width` and `height` set
   the size of the picture; the shape follows the image.
4. **Create Video** → **Save Video**: `frames` are ordinary ComfyUI images,
   so an upscaler or interpolator can go in between. Set `fps` to the
   driving clip's.
5. Press **Run**.

`segment_frames` is how many frames are made at a time (17 by default).
Memory follows this number, not the length of the clip; a 190-frame clip is
12 segments, one after the other.

## 5. Make an LTX-2.5 clip

Open `example_workflows/layer-swap-ltx.json`.

![The LTX workflow](images/ltx.png)

Write the prompt, including what should be heard. `frames` must be 8k+1 (9,
17, 25 … 257). `frames` and `audio` both go to **Create Video**. For a clip
that starts on a picture, connect a **Load Image** to `first_image`; another
to `last_image` makes it end on one. `full` switches from the distilled
model (8 steps) to the full one (30 steps of three passes), which needs
`transformer_full/` in the model folder (38 GB more; the download script
skips it).

## 6. Edit an image with Qwen-Image-Edit-2511

Open `example_workflows/layer-swap-qwen-edit.json`: two **Load Image** nodes
go into **Layer-Swap Qwen-Image-Edit-2511**, and a **Save Image** comes after
it.

1. **Load Image** into `image`, and up to two more into `image_2` and
   `image_3`. The prompt calls them picture 1, 2 and 3. One image is enough
   for an edit of that picture ("make it night").
2. Write the instruction in `prompt`.
3. Leave `steps`, `true_cfg`, `width` and `height` at 0 for the model card's
   recipe: 40 steps, true CFG 4, and the last image's shape at about one
   megapixel. `true_cfg` 1 does one transformer pass a step instead of two,
   with no negative prompt.
4. `reference_size` is the size each input image is encoded at (1024 means
   about 1024x1024). Every input becomes as many transformer tokens as a
   one-megapixel output, so on a small machine this is the first thing to
   lower.
5. Press **Run**. The edited image comes out of `image`.

**Faster: the Lightning LoRA.** `qwen_edit_download.py --lightning` fetches
it and fuses it into a second model folder, `Qwen-Image-Edit-2511-Lightning-4steps`,
which then appears in the node's model menu after a restart. With `steps` and
`true_cfg` left at 0 it runs its own recipe: 4 steps of one pass.

Measured on a 16 GB Mac, outside ComfyUI, with one 768x512 input, a 512x336
output and `reference_size` 512:

- Lightning: 4.5 minutes once its group files are written; the first run took
  10 minutes.
- The base model at 8 steps: 22 minutes, its first run.
- The model card's 40 steps would be over an hour.

The node itself has not been run inside ComfyUI with the real model.

## While it runs

- The progress bar on the node counts transformer passes (denoising steps
  for LTX and Qwen-Image-Edit). Nothing else in
  ComfyUI moves, because the work is in the harness's own process.
- **It is slow on a small machine.** That is the trade: it finishes.

  | | 16 GB Mac | RTX 4090 |
  |---|---|---|
  | Animate, 17 frames, 464x832 | about half an hour | 2.5 to 5 minutes |
  | Animate, 190 frames, 464x832 | 6 h 37 min | 50 minutes |
  | LTX-2.5, 73 frames, 768x512 | 29 minutes | 7 minutes |

- **Cancel** (the ✕ beside Run) stops the run within about a second and
  frees the GPU.
- The run's log is `<ComfyUI output>/layer-swap/<run>/run.log`. For Animate
  each finished segment is saved beside it, so a cancelled run keeps what it
  made. The node's second output, `run_folder`, is that folder.
- ComfyUI's own loaded models are unloaded before a run starts; on a small
  machine there is no room for both.

## Layer-Swap Settings

Optional. Connect it to the `settings` input of any of the other nodes.

| setting | default | what it does |
|---|---|---|
| `max_swap_gb` | 10 | The run stops itself if swap grows by more than this, instead of grinding the machine down. |
| `prefetch` | 1 | How many transformer blocks are read ahead from disk. 0 turns it off. |
| `kv_on_disk` | on | Animate: keeps the driving video's key/value cache in files. Needed above roughly 320x576. |
| `attention_mb` | 700 | Animate: memory for one block of attention scores. Lower it if the GPU runs out. |
| `models_dir` | empty | A different folder of models. Used for the run; the model menu still lists `models/`. |
| `python` | empty | The Python that has the harness's packages, if it is not `.venv` in the harness. |

## When it does not work

| what you see | why, and what to do |
|---|---|
| The model menu says `(none found: set models_dir in Layer-Swap Settings)` | No model in `models/` when ComfyUI started. Add one (step 2) and restart ComfyUI. |
| `no Python at …/.venv/bin/python` | Step 1 was skipped, or the environment is elsewhere: name its Python in Layer-Swap Settings. |
| `the run ended with exit code …` | The run itself failed. The last lines it printed are in the message; the whole log is the `run.log` it names. |
| The run stops with a swap message | The swap guard. Close other programs, lower the size or `segment_frames`, or raise `max_swap_gb` if the machine can take it. |
| `frames must be 8k+1` / `segment_frames must be 4k+1` | The models only make those lengths. |
| `width must be a multiple of 16` (Qwen-Image-Edit) | Set both to multiples of 16, or both to 0. |

## What the nodes cannot do

- There are no MODEL, VAE or CLIP outputs, so KSampler, ComfyUI's LoRA
  loaders and ControlNet nodes cannot be attached.
- They are not faster than running `scripts/run.py` yourself; they run it.
- On a Mac, `PYTORCH_MPS_HIGH_WATERMARK_RATIO` is not passed on to the run,
  whatever ComfyUI was started with. Raised, it resets the Mac.
