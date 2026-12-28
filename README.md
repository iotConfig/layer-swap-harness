# layer-swap-harness

Run a model whose weights do not fit in memory by executing it one layer at a
time: load a transformer block from disk, run it, drop it, load the next.
Speed is not the goal; finishing is.

There are two halves, and they share the idea but not the code:

- **Language models** — `lsh`, a small harness on Apple's MLX that reads
  Hugging Face **safetensors** checkpoints of two architectures:
  - `llama` — Llama / Qwen2 / Mistral / SmolLM2 (RMSNorm, RoPE, GQA, SwiGLU)
  - `qwen3_5` — Qwen3.5 / Qwen3.8 text decoder (Gated-DeltaNet linear
    attention interleaved with gated full attention). The vision tower is
    ignored.
- **Video and image models** — runners in `scripts/` for LTX-2.5, Wan 2.2,
  Wan Animate-2 and Qwen-Image-Edit-2511 on PyTorch, using diffusers' group
  offloading to keep the weights in per-block files on disk. They run on an
  Apple GPU or an NVIDIA card, and there are ComfyUI nodes for them.

## What to expect

This is an experiment with its measurements written down, not a fast tool.

- **It is slow.** On a 16 GB Mac, Qwen3.8-27B answers at about 17 to 55 s per
  token. A 5 second LTX-2.5 clip takes 12 to 18 minutes with the distilled
  model; the full model takes hours.
- **The drive decides the speed.** Every pass reads the model from disk: the
  same LTX-2.5 run took nearly three times as long at 970 MB/s as at
  3,330 MB/s. Use the fastest SSD you have.
- **The Mac figures come from one machine,** an M4 with 16 GB. Nothing here
  says how it behaves on yours.
- **Do not raise `PYTORCH_MPS_HIGH_WATERMARK_RATIO`.** At 1.0 the GPU's
  memory can take everything the machine has, and doing so reset the Mac
  these figures were measured on. The defaults are safe; the video runners
  also stop themselves if swap grows past `--max-swap-gb`.
- **The models are large and have their own licences.** Tens of gigabytes
  each (LTX-2.5 is 67 GB), and some are gated: you accept the licence on
  Hugging Face and log in yourself.
  The MIT licence here covers this code only.

## Quick start

`install.sh` creates `.venv`, installs what you ask for and runs the tests. It
downloads no models. One line, in the same way as Homebrew's installer: it
clones the repo into `./layer-swap-harness` and sets it up there.

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/iotConfig/layer-swap-harness/HEAD/install.sh)"
```

Options go after `--`, for example
`/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/iotConfig/layer-swap-harness/HEAD/install.sh)" -- --video`.
Or clone it yourself and run the script from the checkout:

```bash
git clone https://github.com/iotConfig/layer-swap-harness && cd layer-swap-harness
./install.sh                # language models (MLX, Apple Silicon)
./install.sh --video        # and the video runners
./install.sh --video-only   # the video runners alone, e.g. on Linux with an NVIDIA card
./install.sh --comfyui /path/to/ComfyUI   # the video runners, and the nodes linked into ComfyUI
```

Language models, on Apple Silicon. The synthetic model needs no download:

```bash
.venv/bin/python -m lsh make-synthetic --out models/synth-1g       # 480 MB, no download
.venv/bin/python -m lsh inspect  --model models/synth-1g           # layer sizes, minimum budget
.venv/bin/python -m lsh generate --model models/synth-1g --budget-mb 130 --prompt "hello"
.venv/bin/python -m lsh compare  --model models/synth-1g --budget-mb 130 --no-page-cache
.venv/bin/python -m lsh convert  --model models/synth-1g --out models/synth-1g-q4 --bits 4
.venv/bin/python -m pytest
```

`--budget-mb` caps resident weight bytes; it decides how many layers stay in
memory. `--kv-budget-mb` makes the KV cache spill to disk. `--prompt` can be
repeated to batch. `compare` runs unconstrained and constrained in separate
processes and exits non-zero unless the tokens are identical.

`--dtype` is the resident **weight** dtype; activations are always float32, so a
BF16 checkpoint sits in memory at its on-disk size without the residual stream
overflowing half precision. `--think off|on` is the Qwen3.x chat template.

Video models, on an Apple GPU or an NVIDIA card:

```bash
.venv/bin/python scripts/ltx25_download.py            # gated: needs `hf auth login` + licence
.venv/bin/python scripts/run.py --list                # models found, and what each name means
.venv/bin/python scripts/run.py ltx --prompt "..." --out clip.mp4
```

[One command for every model](#one-command-for-every-model) has the rest, and
[In ComfyUI](#in-comfyui) the nodes.

## Contents

- Language models: [Status](#status), [Qwen3.8-27B](#qwen38-27b-measured),
  [the synthetic model](#synthetic-model-measured),
  [how it works](#how-it-works),
  [why not an existing tool](#why-not-an-existing-tool), [limits](#limits)
- Video models: [LTX-2.5](#ltx-25-video-measured),
  [Wan 2.2](#wan-22-a14b-video-measured),
  [read-ahead](#read-ahead),
  [the full models](#the-full-models-not-only-the-distilled-ones),
  [Qwen-Image-Edit-2511](#qwen-image-edit-2511-image-editing-measured),
  [any other model](#a-model-nothing-here-was-written-for),
  [on an NVIDIA card](#on-an-nvidia-card-measured)

Everything below is the measurement log: what was run, on what, and what came
out, including the runs that failed.

## Licence

MIT — see [LICENSE](LICENSE).

## Status

- **Qwen3.8-27B runs on a 16 GB Mac.** 48.9 GB of half-precision weights, 6 GB
  resident budget, correct answer, ~55 s per token — or ~17 s per token after
  converting it to 4-bit (numbers below).
- The `qwen3_5` port matches the reference `transformers` implementation on a
  tiny random model: logits and greedy tokens, including a 149-token prompt.
- On a synthetic 944 MB `llama` model, constrained runs produce exactly the same
  tokens as the unconstrained run.
- **Not verified:** the `llama` path has never loaded a real checkpoint, and the
  27B cannot be compared with an unconstrained run of itself (that is the
  point), so its evidence is the reference match at small scale plus a sensible
  answer at full scale.

## Qwen3.8-27B, measured

M4, 16 GB. Model on a USB SSD (944 MB/s uncached sequential read).
`Qwen/Qwen3.8-27B` from Hugging Face, 53.0 GB BF16 in 18 shards.

```bash
.venv/bin/python -m lsh generate --model models/Qwen3.8-27B --dtype float16 \
  --budget-mb 6000 --no-page-cache --think off \
  --prompt "What is the capital of France? Answer in one short sentence."
# -> The capital of France is Paris.
```

| | |
|---|---|
| weights (text decoder, float16) | 48,875 MB: 64 layers × ~731 MB + 2,425 MB lm_head |
| budget / peak resident weights | 6,000 MB / 5,827 MB |
| peak MLX memory / process RSS | 7,437 MB / 5,401 MB |
| time | 451 s for 25 prompt + 8 new tokens; first token 63 s, then ~55 s/token |
| swapping | 488 layer loads, 32 hits, 361 GB read |
| per layer | 809 ms read, 799 ms blocked; compute only ~0.1 s |
| where the time went | 390 s waiting on disk, 57 s in layers, 20 s in lm_head |

It is entirely I/O-bound: 86% of the time is waiting for the drive, and prefetch
cannot hide a 0.8 s read behind 0.1 s of compute.

### The same model at 4 bits

```bash
.venv/bin/python -m lsh convert --model models/Qwen3.8-27B --out models/Qwen3.8-27B-q4 --bits 4
```

About 25 minutes; 19 GB on disk (layers and lm_head packed, embedding left as
BF16). Same command, prompt and 6 GB budget as above, same answer:

| | BF16 | 4-bit |
|---|---|---|
| total for 25 prompt + 8 new tokens | 451 s | 136 s |
| first token / per token after | 63 s / ~55 s | 20 s / ~17 s |
| read from disk | 361 GB | 85 GB |
| layer loads / hits | 488 / 32 | 373 / 147 |
| per load: read / blocked | 809 / 799 ms | 263 / 108 ms |
| waiting on disk / in layers / lm_head | 390 / 57 / 20 s | 40 / 90 / 6 s |
| peak MLX memory | 7,437 MB | 7,420 MB |

Two things changed. A layer is 229 MB to read instead of 731 MB, and it stays
packed while resident (expanded on the GPU only while it runs, ~0.1 s), so the
same 6 GB keeps about 16 groups per pass in memory instead of about 4. It is now compute-bound: two thirds of
the time is in the layers, a third of that is unpacking.

Caveats: 4-bit is lossy and its effect on answer quality has not been measured
— one prompt answered correctly is all the evidence there is. An earlier run of
the identical command took 248 s (layers 198 s) with nothing changed; it did not
reproduce, so treat the timing as ±2× until it has been run more than twice.

Remaining levers: a faster disk, batching several prompts per pass, and a
bigger budget.

## LTX-2.5 video, measured

A different route to the same idea: `scripts/ltx25.py` does not use the MLX
harness. It runs Lightricks' LTX-2.5 (22B audio+video model, 67 GB as BF16)
through diffusers on PyTorch/MPS, with diffusers' group offloading keeping the
weights in per-group files on disk — one of 48 transformer blocks on the GPU at
a time, one leaf layer at a time for the 22 GB Gemma text encoder.

```bash
.venv/bin/pip install git+https://github.com/huggingface/diffusers accelerate av
.venv/bin/python scripts/ltx25_download.py            # gated: needs `hf auth login` + licence
.venv/bin/python scripts/ltx25.py --model models/LTX-2.5-Diffusers --out fox.mp4 --prompt "..."
```

| | |
|---|---|
| clip | 448×320, 9 frames at 24 fps, with audio; distilled 8-step recipe |
| total | 1,288 s (21.5 min), after a one-off 8 min writing 65 GB of group files |
| text encoding + connectors | ~2 min |
| denoising | ~145 s per step × 8 |
| VAE decode + vocoder | 5 s |
| peak GPU memory / peak RSS | 5.6 GB / 4.0 GB, no swap growth |

The result is a recognisable shot of the prompt (a fox walking through a snowy
forest). The audio track was written but has not been listened to.

Three things were needed beyond the model card's example, all in the script:
the rotary position tables are built in float32 (MPS has no float64);
`torch.mps.empty_cache()` after every group leaves the GPU, without which the
allocator's cache grew until the run was swapping; and `prompt_enhancer` /
`processor` loaded as `None`. The script aborts if swap grows by 6 GB.

A second run at 768×512, 73 frames (3 s; 27× the pixel-frames) took 1,714 s
(28.6 min): ~5 min to the end of step 1, then ~193 s per step, 33 s to decode.
Peak GPU memory 4.1 GB while denoising and 7.2 GB during VAE decode, where swap
grew by 2.1 GB — decode, not the transformer, is what will run out first at
larger sizes. Each step re-reads the 35 GB transformer, so step time is
dominated by disk: 27× the work cost 1.33× the time.

The model's full default, 960×544 × 121 frames (5 s), also completes: 2,197 s
(36.6 min), ~249 s per step, 73 s to decode. Denoising held 3.2 GB of GPU
memory; decode peaked at 7.9 GB and swap grew by 4.0 GB, against the script's
6 GB abort limit — this size is close to the edge. (A 275 GB download was
writing to the same drive during this run, so the step time is pessimistic.)

### Memory budget

`--memory-gb N` caps the GPU allocator at N GB, keeps as many transformer
blocks as fit (after a 5 GB reserve) on the GPU across steps so they are not
re-read, releases them before decode, and shrinks the decode tiles below 9 GB
(384 px from 6.5 GB, 256 px under that — a rule of thumb, not measured per
level). Minimum 5. Without it the script swaps one block at a time as above.

Measured once, 448×320 × 9 frames at `--memory-gb 9`: 5 of 48 blocks pinned,
GPU 6.7 GB while denoising (peak 8.2), frames bit-identical to the unpinned
run — and **no faster on a 16 GB Mac**: ~143 s per step against ~145 s, 1,306 s
total against 1,288 s, with swap up 4.8 GB. The 3.6 GB given to pinned blocks
came out of the memory macOS was using to cache the same files. The option is
for machines with more RAM; on this one, leave it off. (A large download was
writing to the same drive during the run.)

### Image inputs and prompt enhancement

```bash
.venv/bin/python scripts/ltx25.py --model models/LTX-2.5-Diffusers --out clip.mp4 \
  --image first.png --last-image last.png --enhance --frames 25 --prompt "a fox walks through the snow"
```

`--image` and `--last-image` switch to `LTX2ConditionPipeline` (images are
resized and centre-cropped). `--enhance` rewrites the prompt with the repo's
Gemma 4 prompt enhancer, shown the first image when there is one. Needs
`torchvision`. Both measured at 448×320, 25 frames:

| run | total | result |
|---|---|---|
| first image | 1,358 s | opens on the still; the fox turns to camera as prompted |
| first + last image, `--enhance` | 1,286 s (enhancer: 28 s of it) | frame 1 matches the first still (mean abs diff 0.015); the last frame lands on the last still's scene and framing but not its exact pose (0.106) |

The enhancer is 10 GB and generates hundreds of tokens, so it cannot be
swapped per token, and putting it on the GPU whole cost 12 GB of swap in 30 s.
Half of it is one embedding table (`embed_tokens_per_layer`, 262144 × 8960)
that is only indexed: that stays memory-mapped on the CPU and the other 5 GB
goes on the GPU, in a separate process that exits before the pipeline loads.
5.2 GB GPU, no swap growth.

### Two-stage (`--two-stage`)

```bash
.venv/bin/python scripts/ltx25.py --model models/LTX-2.5-Diffusers --out clip.mp4 \
  --two-stage --width 768 --height 512 --frames 121 --prefetch 1 --prompt "..."
```

Lightricks' distilled two-stage recipe from the model card: the 8 distilled
steps at half the width and height, the `latent_upsampler` (x2, 4 s), then 3
refining steps at full size (`STAGE_2_DISTILLED_SIGMA_VALUES`) starting from the
upsampled latents. The prompt is encoded once for both calls. Width and height
must be multiples of 64; not with `--full`. Off by default: without the flag
output is unchanged.

Measured once, the same 768x512, 121-frame clip and seed, `--prefetch 1`, idle
Mac, drive in a 10 Gb/s USB case:

| | single-stage | two-stage |
|---|---|---|
| total | 1,115 s | 1,039 s |
| steps | 8 at 768x512 | 8 at 384x256 (~61 s each), then 3 at 768x512 (113-141 s each) |

Only 7% faster here, because a half-size step is still a full read of the
35 GB transformer: 61 s a step is the drive (~580 MB/s effective), not the
compute. On a faster drive the half-size steps should shrink towards their
compute time and the gain grow; that is not measured. The clip keeps the
prompted action; in one test the subject finishes it about a second later
than the single-stage clip, and one frame had a smeared hand.

Not covered: IC-LoRA control, HDR, the diffusion
decoder, the full (non-distilled) transformer, audio inputs.

Audio is unverified in all clips. The small clip's track peaks at full scale
and the large one's at 0.016; neither has been listened to.

## Wan 2.2 A14B video, measured

`scripts/wan.py` runs the Wan 2.2 A14B pair (two 14B transformers per repo,
28.6 GB each as bfloat16, plus an 11 GB umT5 text encoder) the same way as
LTX: diffusers on PyTorch/MPS, one transformer block on the GPU at a time,
groups on disk. It imports the offloading code from `scripts/ltx25.py`.

The official repos ship the transformers as float32 (57 GB each). Loading
those with a bfloat16 cast copies them into RAM, so `scripts/to_bf16.py`
rewrites them once on disk (about 5 minutes per transformer; tensors diffusers
keeps in float32 stay float32). bfloat16 transformers with a float32 VAE is
what the model card's own example runs.

    python scripts/wan_download.py models
    python scripts/to_bf16.py models/Wan2.2-T2V-A14B-Diffusers models/Wan2.2-T2V-A14B-bf16 transformer transformer_2
    python scripts/wan.py --model models/Wan2.2-T2V-A14B-bf16 --prompt "..." --steps 12 --out clip.mp4
    python scripts/wan.py --model models/Wan2.2-I2V-A14B-bf16 --image first.png --prompt "..." --out clip.mp4

All at 416x240, 17 frames, on the 16 GB M4, weights on a USB SSD:

| run | passes | total | per pass | GPU denoise / decode |
|---|---|---|---|---|
| text to video, 6 steps, no guidance | 6 | 815 s | ~125 s | 1.1 / 7.1 GB |
| text to video, 12 steps, guidance 4/3 | 24 | 3,100 s | ~125 s | 1.1 / 7.1 GB |
| image + text to video, 8 steps, guidance 3.5 | 16 | 2,061 s | ~128 s | 1.1 / 7.1 GB |
| first + last image + text, 8 steps, guidance 3.5 | 16 | 2,081 s | ~128 s | 1.1 / 7.1 GB |

The 12-step text clip shows the prompted fox in a snowy forest (its last
frame has coloured speckles, cause not established); the image clip keeps the
input still as frame 0 and moves the fox. The official recipe is 40 steps
with guidance, 80 passes, so about three hours at this size. With `--last-image`
the clip starts on the first still and ends on the last one (judged by eye,
not measured). `--memory-gb` is implemented but not yet run on Wan.

At this size a pass is nearly all weight reading. It will not stay that way:
832x480 x 81 frames is 32,760 tokens against 1,950 here, and the attention
matrix for that, built in one piece, would be about 86 GB. Full size needs
chunked attention, which is not written.

A trap worth recording: umT5 exposes its embedding table as two modules tied
to one weight. Leaf-level disk offloading made a group for each; the second
saved the tensor after the first had emptied it, and the run loaded that file
of zeros. Every prompt embedding was zero and the clip was flat grey, with no
error. `merge_tied_modules()` in `ltx25.py` prevents it,
`scripts/wan_diag_text.py` compares the encoder against the CPU, and
`scripts/offload_zero_scan.py` finds all-zero tensors in an offload folder.

### Wan Animate-2 (distilled)

    python scripts/wan_animate.py --model models/Wan2.2-Animate-2-14B-Distilled-Diffusers \
      --image person.png --video dance.mp4 --stride 3 --fps 8 --prompt "A man dancing in an empty room" --out clip.mp4

A character image plus a plain driving video; no pose or face tracks. One
31 GB transformer, already 16-bit on disk. Per 17-frame segment: one pass over
the driving video, then 10 denoising passes without guidance.

Measured once, 224x400 (the area of 240x416 at the image's shape), 17 frames:
1,848 s; 245 s for the driving-video pass, ~159 s per denoising pass; MPS
4.1-5.1 GB while denoising (the per-layer key/value cache of the driving video
stays on the GPU), 7.1 GB in decode; swap peaked at 3.9 GB. The character
follows the driving pose frame by frame (judged by eye on 5 frames). Coloured
blotches appear in the background of some frames, worst on frame 0; cause not
established.

Three things had to change for the Mac GPU, all patched from the script:
the rotary position tables are built in float64 (float32 here); the
generation pass uses flex attention, whose non-CUDA fallback needed 8.5 GB
for one call at this size (replaced by the same mask as a boolean matrix, 8
heads at a time - not checked numerically against the original); and
diffusers' `load_video` wants imageio (PyAV here). The key/value cache grows
with the token count: about 6.4 GB at 480x832x17 and 27 GB at 832x480x81.
`--kv-on-disk` keeps it in one file per layer instead of on the GPU, and every
attention call is done a few heads at a time, sized to the clip.

What the blotches are not (same clip, same seed):

- not random: a second run is bit-identical to the first;
- not the VAE: `scripts/wan_vae_roundtrip.py` encodes and decodes real frames
  and the Mac GPU matches the CPU exactly, with and without tiling;
- not the on-disk groups: `scripts/verify_offload.py` matches all 1,303
  transformer tensors in the group files to the checkpoint.

They cover whole latent frames (frame 0 and frames 9-12 of 17), so they are in
the transformer's output.

They are a small-size effect. The same clip and seed at 464x832 (asked for
480x832; the shape follows the image), with `--kv-on-disk`, measured once:

| | 224x400x17 | 464x832x17 |
|---|---|---|
| total | 1,848 s | 3,245 s |
| driving-video pass | 245 s | 458 s |
| each denoising pass | ~159 s | ~272 s |
| MPS, denoising / decode | 4.1-5.1 / 7.1 GB | ~7 / 8.1 GB |
| swap growth | - | +2.4 GB |
| blotches (by eye, all 17 frames) | frame 0, frames 9-12 | none |

The model is trained at 480p and above. That the larger clip is clean also
clears the attention replacement and 16-bit arithmetic of causing the
blotches, though it does not prove the replacement numerically exact.
`scripts/blotch_metric.py` is NOT a reliable detector: it reads about 2% on
frames of the clean clip that have motion.

### A clip longer than one segment

```bash
python scripts/run.py animate --image person.png --video dance.mp4 \
    --frames 0 --fps 24 --width 480 --height 832 --kv-on-disk --prefetch 1 \
    --max-swap-gb 10 --prompt "A man dancing in an empty room" --out dance.mp4
```

`--frames` is the whole clip (0 = every driving frame), `--segment-frames`
(default 17, always 4k+1) is how many are generated at a time. Each segment
after the first starts on the last frame of the one before, so 190 frames in
segments of 17 are 12 segments. Memory follows the segment, not the clip.

Measured once, distilled model, 190 frames at 464x832, 24 fps, on the 16 GB
M4 mini: **6 h 37 min**, about 33 minutes a segment (one driving-video pass,
ten denoising passes, a decode). Swap stayed between 7 and 8.6 GB. Frame to
frame the picture changes by 1.8 (mean absolute difference, 0-255) and by 2.2
to 4.1 across the eleven joins, under the largest ordinary change in the clip
(6.5). By eye on twelve frames: clean, the same person throughout. It has not
been compared against the driving video.

What that run needed, beyond one segment:

- **Each segment is written as it is decoded**, `<out>.segNN.npz`, so a run
  that dies in hour five keeps what it made. The files join by concatenation
  along frames.
- **The key/value cache is written as plain bytes through one reused buffer.**
  With safetensors' `save_file` every file written left its 150 MB behind in
  the process: 6 GB by the end of the driving-video pass, 13 GB after two
  passes, and the swap guard stopped the first whole-clip run in segment 1.
  Now 7.5 GB after two passes, and the frames are bit-identical. Why the
  memory was kept is not known; the same calls outside a run do not do it.
- **The driving frames and the CLIP image encoder stay off the GPU** while the
  transformer runs: 2.1 GB of pixels for 190 frames, 1.2 GB of encoder.
- **Attention in slices of rows** where one head's scores no longer fit
  `--attention-mb` (default 700).

**720x1280 in segments of 81 does not run here.** Preparation took 41 minutes
and the first transformer block ran out of memory with 7.9 GB already held.
Do NOT raise `PYTORCH_MPS_HIGH_WATERMARK_RATIO` to get past that: at 1.0 GPU
memory went from 5 to 11.5 GB, swap grew 8 GB in 30 seconds, and the Mac
reset. No block ever finished at that size, so there is no time per pass to
quote.

One 17-frame segment of the full model at 464x832, for scale: VAE encode
108 s, driving-video pass 85 s, each denoising pass about 130 s (81 of them),
decode 46 s; about 2.9 hours a segment.

### Where a pass goes

`scripts/profile_pass.py` runs `wan.py` with synchronised timers around the
transformer blocks. A pass is one call of the transformer's forward. Text to
video, 416x240x17, no guidance, three passes of a 26.2 GB transformer (the 40
blocks), which agreed to within a second:

| per pass | seconds | share |
|---|---|---|
| load: group file -> GPU | 47.5 | 71% |
| compute | 17.8-18.6 | 27% |
| release (offload + empty_cache) | 0.7 | 1% |
| rest of forward (embeddings, head) | < 0.1 | |
| total | 66.5-67.1 | |

The scheduler and step callback between passes add about a second more. The
load runs at 565 MB/s. `scripts/bench_onload.py` splits it on cold files
(6 files, 3.9 GB, per method): a plain sequential read manages 798 MB/s, a
copy from memory to the GPU 2,752 MB/s, and the mmap-then-copy that group
offloading does 555 MB/s. So of the 48 s roughly 33 s is the USB disk, 10 s
the copy to the GPU and 5 s the cost of reading through mmap page faults
instead of sequentially. Python is not on the list.

### Read-ahead

`--prefetch N` (`wan.py`, `wan_animate.py`, `ltx25.py`; off by default) has a thread read
the files of the next N transformer blocks while the current block computes.
It reads and discards: the bytes wait in the system file cache, about 0.7 GB
per block, where the normal load finds them. Same clip as the profile above,
four passes per run:

| read-ahead | seconds per pass |
|---|---|
| off | 66.5, 67.1, 66.6 |
| 2 blocks | 37.9, 35.4, 48.5, 33.6 |
| 4 blocks | 35.5, 33.7, 36.3, 32.8 |

The frames are bit-identical to the run without it. With 4 blocks a pass is
within a few seconds of what the disk alone allows: 26.2 GB at the 798 MB/s
measured above is 33 s. Past this point only a faster disk helps (see below:
it does, but not with 4 blocks).

A block is usually needed before its file has been read to the end (113 of
160 loads with 4 blocks ahead). The load then waits for the reader. The first
version did not, so both threads pulled the same file off the disk at once,
and passes ranged from 34 s to 108 s - worse than no read-ahead.

**The best N depends on the drive, and more is not safer.** The same clip
with the project moved to a faster drive, in two enclosures: USB at 10 Gb/s
(975 MB/s uncached sequential read, 8.6 GB file), then the same drive, a
Samsung 990 2TB, in a Thunderbolt enclosure at 40 Gb/s (3,330 MB/s, 17 GB
file):

| read-ahead | 798 MB/s | 975 MB/s | 3,330 MB/s |
|---|---|---|---|
| off | 66.5-67.1 | 58.5-59.1 | 33.7, 33.7, 33.4, 33.4 |
| 1 block | - | 30.4, 28.8, 30.4, 28.8 | 22.5, 22.2, 23.3, 22.9 |
| 4 blocks | 32.8-36.3 | 91.5, 89.6, 87.0, 84.0 and 30.2, 92.8, 89.9, 88.0 | 42.2, 42.2, 42.5, 42.4 |

Frames are bit-identical in every run, in all three columns.

At 3,330 MB/s the disk has stopped being the limit. With one block ahead a
pass is 16.6-17.5 s of compute and about 5 s copying to the GPU: three
quarters of it is the model. Without read-ahead the load moves about 1,700
MB/s, half what the drive can read, so the memory-mapped load is now the
slower party. Four blocks ahead is worse than none here too (42 s against
33), with all but 2 of 160 loads counted as ready and the load moving only
about 1,120 MB/s. The machine held 4.5 GB in swap for these runs, less than
for the 975 MB/s ones.

On the 975 MB/s drive in more detail. With one block ahead a pass is the
17-20 s of compute plus about 5 s copying to the GPU and 3-7 s waiting for
the reader; the disk is hidden. With four ahead, two runs both went wrong the
same way: the reader had finished nearly every file before it was needed (158
and 129 of 160 loads counted as ready), yet the load that followed moved only
about 380 MB/s - slower than this drive read cold, without read-ahead (660
MB/s). That is what reading each file a second time, against the reader,
would look like. The likely cause is that the files read ahead had left the
file cache again before their block came up: the machine held 8 GB in swap
throughout, and four blocks ahead is 2.6 GB of cache to keep. That is not
shown - nothing here measures what the cache held - and it does not explain
why the second run's first pass took 30 s, nor why the same thing happens at
3,330 MB/s with half the swap, which argues against memory pressure being
all of it. On the slower drive the reader
never got ahead (113 of 160 loads waited for it), so the question did not
arise. The first 4-block run on the faster drive began as a 587 GB content
comparison between the two drives ended; the second was made with both disks
idle, and came out the same.

Use `--prefetch 1` unless a run on the drive in hand shows more is better.

Animate, the 464x832x17 clip above with `--kv-on-disk`, one block ahead,
measured once:

| | off | 1 block |
|---|---|---|
| total | 3,245 s | 2,132 s |
| driving-video pass | 465 s | 338 s |
| each denoising pass | ~272 s | 149-219 s, mean 172 s |
| swap during the run | 2.4-5.6 GB | 1.7 to about 11 GB |

The frames are bit-identical. The two columns are not like for like: they
were run hours apart, and by the second the machine swapped on this clip
whatever the setting. A run without read-ahead that evening, stopped after 11
minutes, took 424 s for the driving-video pass and grew swap from 4.4 to
10.3 GB, so the swap is not the read-ahead's doing and its cause is not
found. Against that run the driving-video pass saves 86 s, not 127 s; there
is no same-evening figure for the denoising passes. The run needed
`--max-swap-gb 14`; at the default of 6 the watchdog stopped it (and a run
with 4 blocks ahead) within eight minutes.

LTX-2.5 distilled, the default clip (448x320, 9 frames, 8 steps), three runs
back to back on a drive reading about 970 MB/s:

| | off | 1 block | off again |
|---|---|---|---|
| total | 1,153 s | 524 s | 1,142 s |
| steps 2 to 8, each | 125-131 s, mean 128 s | 48-51 s, mean 49 s | 121-131 s, mean 128 s |
| to the end of step 1 (includes the text encoder) | 246 s | 167 s | 232 s |
| swap, start to highest | 4.5 to 7.8 GB | 5.6 to 8.2 GB | 4.9 to 6.0 GB |

The frames and the audio of all three are bit-identical. The two runs without
read-ahead agree to 1%, so the gain is not run-to-run spread. The reader's own
count says little here: at the end of nearly every step it reports the block
files as still being read, not ready, so most of the gain comes from a read
that has started, not one that has finished. The ComfyUI LTX node now passes
the setting (default 1).

The same evening and drive, each pair run back to back with read-ahead
first:

| | off | 1 block |
|---|---|---|
| distilled, 768x512, 73 frames: total | 1,490 s | 817 s |
| - steps 2 to 8, each | 155-173 s, mean 166 s | 81-83 s, mean 83 s |
| - swap, start to highest | 4.9 to 6.9 GB | 3.5 to 5.0 GB |
| full model, 448x320, 9 frames, 4 steps (3 passes a step): total | 1,800 s | 854 s |
| - steps 2 to 4, each | 385-391 s, mean 388 s | 151-157 s, mean 153 s |
| - swap, start to highest | 5.9 to 9.4 GB | 6.0 to 7.3 GB |

Frames and audio are bit-identical within each pair. Each of these was run
once. The full model's 1,800 s without read-ahead is nearly three times the
651 s in the table below, which was made on the 3,330 MB/s enclosure: at
970 MB/s the drive is what a pass waits for, and read-ahead recovers most of
it.

The full model at its own 30 steps, 448x320, 9 frames, 1 block of
read-ahead, run once on 28 November: 4,806 s (80 minutes). Step 1 took 410 s
and steps 2 to 30 took 150-154 s each, mean 151 s, the same per step as the
4-step run. Swap went from 7.7 GB at the start to 11.5 GB at its highest. A
first attempt was stopped by `--max-swap-gb 10` at step 27, when another
program on the Mac loaded a 4.5 GB model and swap rose by 7 GB in four
minutes. There is no 30-step run without read-ahead; at 388 s a step it
would take over three hours.

The same 30 steps on the larger clip, 768x512, 73 frames, 1 block of
read-ahead, run once the same day: 8,806 s (2 hours 27 minutes). Step 1 took
519 s and steps 2 to 30 took 278-306 s each, mean 284 s. Swap went from
4.2 GB at the start to 9.4 GB at its highest. That is eight times the frames
and nearly three times the pixels for 1.8 times the time.

A 5 second clip from the distilled model, 768x512, 121 frames at 24 fps,
1 block of read-ahead, run once the same day: 1,095 s (18 minutes). Step 1
took 251 s and steps 2 to 8 took 110-115 s each, mean 112 s; decoding took
57 s. Swap went from 4.0 GB at the start to 12.6 GB at its highest, reached
while decoding and writing the file, which is close to the 10 GB of growth
that `--max-swap-gb 10` allows.

The same 5 seconds at 448x320, run once straight after: 714 s (12 minutes).
Step 1 took 198 s and steps 2 to 8 took 68-73 s each, mean 70 s; decoding
took 20 s. Swap stayed between 5.8 and 7.5 GB, with no rise at decode.

Ten seconds at 448x320, 241 frames, run once the same evening: 895 s
(15 minutes). Step 1 took 213 s and steps 2 to 8 took 89-94 s each, mean
92 s; decoding took 37 s. Swap went from 5.5 GB to 9.1 GB at its highest,
reached during the steps and not at decode. Twice the frames took 1.25
times as long.

Ten seconds at 768x512, 241 frames, run once straight after: 1,704 s
(28 minutes). Step 1 took 302 s and steps 2 to 8 took 183-188 s each, mean
185 s; decoding took 104 s. Swap stayed near 6.9 GB through the steps and
went from 5.7 GB to 11.4 GB at its highest, reached while writing the file.
Twice the frames took 1.56 times as long as the 5 second clip at this size.

Not measured: Animate or LTX with more than one block ahead, LTX with image
inputs or the prompt enhancer with read-ahead, or use together with
`--memory-gb`.

These passes took 67 s; the clips above averaged about 125 s per pass at the
same size. Not explained - the earlier runs were not profiled.

## The full models, not only the distilled ones

Both video models above that ship a distilled version also run in their full
form. The transformers are the same size and shape, so the layer swapping is
unchanged; what differs is the sampling around them, and that costs passes.

```bash
.venv/bin/python scripts/run.py ltx --full --prompt "..." --out clip.mp4          # transformer_full/, 30 steps
.venv/bin/python scripts/run.py Wan2.2-Animate-2-14B-Diffusers --prompt "..." \
    --image person.png --video dance.mp4 --prefetch 1                             # 40 steps, guidance 3
```

| | distilled | full |
|---|---|---|
| LTX-2.5 | 8 steps, 1 transformer pass each | 30 steps (`--steps`), 3 passes each |
| Animate-2, per 17-frame segment | 1 + 10 passes | 1 + 40 x 2 passes (`--steps`, `--guidance`) |

- **LTX-2.5**: `--full` loads `transformer_full/` from the same model folder,
  with a step count, the pipeline's guidance defaults (its trained values) and
  the scheduler shifting the model card asks for. A step is one pass for the
  prompt and the negative prompt together, one with a block perturbed and one
  with audio and video isolated. Its group files go to
  `<model>-offload/transformer_full` (35 GB more).
- **Animate-2**: the folder's `modular_model_index.json` names the pipeline
  blocks and the scheduler, and `wan_animate.py` now builds what it names. The
  full model runs each step twice, with the prompt and without. `run.py
  animate` still means the distilled folder; the full one is named by its
  folder. Its group files are another 41 GB.

Measured, one run each, **4 steps only** (enough to show the pipeline works;
not the quality the full step count gives), Thunderbolt drive at 3,330 MB/s:

| model | clip | time | per pass | peak GPU memory |
|---|---|---|---|---|
| LTX-2.5 full | 448x320, 9 frames | 651 s | 42 s (125 s a step) | 4.9 GB |
| Animate-2 full, `--prefetch 1` | 208x372, 17 frames | 464 s | 34 s (101 s driving pass) | 4.1 GB denoising, 7.6 decoding |

At the full step counts that is about an hour for the LTX clip (30 x 125 s)
and about 46 minutes per Animate segment (81 passes). Neither was run.

What went wrong on the way, for LTX:

- With guidance the pipeline sends the connectors the negative and positive
  prompt as a batch of two. They hold the text encoder's hidden states from
  every layer, and two prompts' worth ran out of memory under `--memory-gb 6`.
  `ltx25.py` now runs the rows one at a time. `--full --memory-gb 6` still
  runs out there; the smallest budget that works was not looked for.
- The very first `--full` run was stopped by the swap guard (6 GB growth) in
  step 2. That run was also writing the 35 GB of group files; the next run,
  with the files in place, finished with swap falling. Not established which
  of the two it was.

## Qwen-Image-Edit-2511, image editing, measured

One to three input images and an instruction give one new image: "put the cat
from picture 1 on the sofa in picture 2", "make it night", "change the text on
the sign". `scripts/qwen_edit.py` runs it, and the 4-step Lightning LoRA cuts a
run to minutes.

```bash
.venv/bin/python scripts/qwen_edit_download.py --lightning   # 57.7 GB model + 850 MB LoRA, fused into a second folder
.venv/bin/python scripts/run.py Qwen-Image-Edit-2511-Lightning-4steps --image fox.png \
    --prompt "Make it night, with a full moon" --out night.png --prefetch 1        # 4 steps, its own recipe
.venv/bin/python scripts/run.py qwen-edit --image cat.png --image sofa.png \
    --prompt "Put the cat from picture 1 on the sofa in picture 2" --out edited.png --prefetch 1   # the base model
.venv/bin/python scripts/run.py qwen-edit --image cat.png --prompt "..." --plan   # what goes where; reads nothing
```

Both repos are Apache-2.0 and not gated. The model needs `torchvision`, which
the other runners did not: transformers will not load the Qwen2.5-VL processor
without it, although an edit never uses its video half. An existing `.venv`
gets it with `./install.sh --video` again, or
`.venv/bin/python -m pip install -r requirements-video.txt`.

M4, 16 GB, model on an external SSD (its read speed was not measured for these
runs; the drive decides the per-step time, as above). One
input (768x512), "make it night: a dark blue sky with a full moon...",
512x336 output, inputs encoded at 512x512 (`--reference-pixels 262144`),
`--prefetch 1`, one run each:

| | steps x passes | first run (writes group files) | again | per step | peak RSS |
|---|---|---|---|---|---|
| base model | 8 x 2 (true CFG 4) | 1,312 s | not run | 112 s | 4.0 GB |
| Lightning LoRA, fused | 4 x 1 | 593 s | **271 s** | 55.6 s | 1.7 GB again, 5.5 first |

- A step's time is the transformer read from disk, once per pass: 112 s for
  two passes, 55.6 s for one. The first step is 25-40 s longer.
- The first run of each folder writes its group files: about 90 s for the
  text encoder (12 GB) and 280 s for the transformer (38 GB). Afterwards the
  prompt is encoded in 14 s.
- GPU memory: 4.4 GB while the prompt is encoded, then 1.6 GB while
  denoising, once the text encoder's loaded parts are freed. Swap rose by up
  to 1.8 GB while encoding and went back down.
- The second Lightning run gave the same image, bit for bit.
- Not measured: the model card's 40 steps (about 75 minutes at 112 s a step
  at this size), a one-megapixel output, full-size reference images, more
  than one input, or any run without `--prefetch`.

Both edits did what was asked: night, a full moon, moonlit snow, and the fox
in the same pose and colouring. The 8-step base run simplified the forest
behind it to a single tree; the Lightning run kept the forest. That is one
prompt and one seed, not a comparison of the two.

How the components are placed:

- **Transformer** (40.9 GB, 60 blocks): on disk, one 0.68 GB block at a time,
  the same groups and files as the video runners, so `--prefetch` works.
- **Text encoder** (Qwen2.5-VL, 16.6 GB; it reads the images as well as the
  prompt): on disk, one of its 28 decoder layers at a time. Its vision tower,
  embeddings and output head (3.3 GiB) stay loaded while the prompt is
  encoded, and are freed when the transformer starts.
- **VAE** (0.25 GB): whole, with tiling.
- **Dtype**: everything loads in the dtype it is stored in. The pipeline
  hands the VAE its images in the transformer's dtype, so a float32 VAE (as
  `wan.py` uses) would not even run.

The defaults are the model card's: 40 steps and true CFG 4 with a one-space
negative prompt, which is two transformer passes a step. `--true-cfg 1`
halves that. `--steps`, `--width`/`--height` (multiples of 16) and `--count`
do what they say. Without `--width`/`--height` the output takes the last
image's shape at about one megapixel.

**The input images set the memory, not only the output.** The pipeline
encodes every input at about one megapixel, whatever the output size, and
each becomes as many transformer tokens as a one-megapixel output: two inputs
are three times the tokens of the output alone. `--reference-pixels` (default
`1048576`, the pipeline's own) lowers that, and is the first thing to turn
down on a small machine.

### The Lightning LoRA, and LoRAs in general

[lightx2v/Qwen-Image-Edit-2511-Lightning](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning)
is distilled to 4 steps without true CFG: 4 transformer passes where the
model card's recipe makes 80. `scripts/fuse_lora.py` bakes a LoRA into a copy
of the transformer:

```bash
.venv/bin/python scripts/fuse_lora.py --model models/Qwen-Image-Edit-2511 \
    --lora models/loras/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors \
    --out models/Qwen-Image-Edit-2511-Lightning-4steps --preset qwen-edit-lightning
```

- **Why a copy, and not diffusers' `load_lora_weights`.** That keeps the LoRA
  as extra layers beside every Linear, which the group offloading here does
  not expect. Its `fuse_lora` rewrites every weight in memory: 38 GB, on a
  16 GB machine.
- **What `fuse_lora.py` does instead.** It reads one tensor at a time, adds
  `scale x alpha / rank x up @ down` in float32, and writes it back in the
  weight's own dtype. Measured: 720 modules, 38 GB written in 107 s, 2.8 GB
  peak RSS.
- **The new folder** holds only the fused transformer. Every other component
  is a link to the original folder, which therefore has to stay.
- **`--preset qwen-edit-lightning`** adds the scheduler the LoRA was
  distilled with, from lightx2v's own diffusers script (exponential shift,
  `ln 3`). It also adds a `layer_swap.json` saying 4 steps and true CFG 1,
  which `qwen_edit.py` takes as the folder's defaults, as does the ComfyUI
  node with steps and true CFG at 0. `--steps` and `--true-cfg` still
  override it.
- **Disk:** the fused folder and its group files are another 76 GB. The text
  encoder's 12 GB of group files are written again for it, though they are
  the same.

Checked in the tests, on the tiny model:
- fused weights match an independent torch computation;
- every tensor the LoRA does not name is byte-identical;
- the bfloat16 rounding matches torch's exactly;
- a LoRA naming weights the model lacks is refused before anything is written;
- the preset folder runs 4 steps of one pass without being told.

What the tests check, besides: a tiny random pipeline built from the real
diffusers and transformers classes, run through `qwen_edit.py`, gives the same
image to the pixel whole and with both big components in groups on disk, on
this Mac's GPU and on the CPU. They also cover two inputs, true CFG on and off,
`--count`, `--plan`, and `run.py` finding the folder.

Found on the way:

- **The embedding table.** On the test model, `generic.py`'s placement found
  the text encoder's decoder layers and diffusers put the embedding table in
  the group that loads when the language model runs. But `Qwen2_5_VLModel`
  looks the prompt up in that table itself, before calling the language
  model, so on a GPU the run stopped with "Passed CPU tensor to MPS op". On
  the real 7B, `generic.py` would not even find the layers: they are 79% of
  it, under its 80% bar, and it would swap per leaf layer instead. Either
  way, only the decoder layers go to disk.
- **The tiny test tokenizer** had been turning every ordinary word into
  nothing, so the first tiny runs were conditioned on the images alone. It is
  now byte-level, checked to make tokens of words.
- **A harmless warning.** transformers warns `Unrecognized keys in
  rope_parameters ... {'mrope_section'}` on loading the text encoder. The
  edits above came out right regardless.

## One command for every model

`scripts/run.py` picks the model folder and hands the rest of the command
line, unchanged, to what runs it: `ltx25.py`, `wan.py`, `wan_animate.py` or
`qwen_edit.py` for the models above, `python -m lsh generate` for a language model
`lsh` reads, and `generic.py` for anything else (next section).

```bash
.venv/bin/python scripts/run.py --list                 # models found, and what each name means
.venv/bin/python scripts/run.py ltx     --prompt "..." --out clip.mp4
.venv/bin/python scripts/run.py wan     --prompt "..." --steps 8 --guidance 1 --prefetch 1
.venv/bin/python scripts/run.py wan     --prompt "..." --image first.png --last-image last.png
.venv/bin/python scripts/run.py animate --prompt "..." --image person.png --video dance.mp4 --kv-on-disk
.venv/bin/python scripts/run.py qwen-edit --prompt "..." --image in.png --out edited.png
.venv/bin/python scripts/run.py Qwen3.8-27B --prompt "..." --dtype float16 --budget-mb 6000 --think off
.venv/bin/python scripts/run.py wan --help             # that model's own options
.venv/bin/python scripts/run.py path/to/new-model --plan --prompt "..."   # a model nothing here knows
```

What a folder is follows from its contents: a `model_index.json` naming a
diffusers pipeline, or a `config.json` beside `*.safetensors` for a language
model. The names `ltx`, `wan`, `animate` and `qwen-edit` are matched to a folder in
`models/` by pipeline class; `wan` means the image-to-video repo when
`--image` is given, and the bfloat16 copy wins over the float32 original. Any
model can also be given as a folder, or as a folder's name inside `models/`,
which is the only way to name anything else. `--dry-run` prints the command
it would run; `--generic` sends a model that has its own runner through
`generic.py` instead.

It is a dispatcher, not a common interface: sizes, steps and budgets keep each
runner's defaults (`--help` after the model shows them), and an option one runner lacks
(`--memory-gb` on Animate, `--steps` on a language model) is refused by that
runner. Only `generate` is reached for language models; `inspect`, `compare`
and `convert` stay on `python -m lsh`.

Checked: 4-step Wan text-to-video clips through it, with and without
`--prefetch`, are bit-identical to the read-ahead runs above, which went
through `wan.py`'s own `main` under `profile_pass.py`. Qwen3.8-27B gives the
answer shown above (`The capital of France is Paris.`) through it. A
synthetic language model gives the same tokens either way (in the tests). LTX
and Animate were checked as far as `--help` and `--dry-run`, not with a clip.

### A model nothing here was written for

`scripts/generic.py` is where `run.py` sends any other diffusers pipeline or
transformers language model. Nothing in it names a model. For whatever it is
given, it:

- loads each component in the dtype its files are stored in (read from the
  safetensors headers), so nothing is cast, and so copied into RAM, at load;
- puts each component over `--big-gb` (1.5) on disk and swaps it one block at
  a time, finding the lists of blocks wherever they sit: directly under a
  diffusion transformer, under `model` in a language model, under `encoder`
  in a text encoder. What lies outside the lists stays loaded while the
  component runs. With no such lists it swaps per leaf layer;
- gives each layer its own copy of a weight two layers share;
- builds the pipeline call from the options given and refuses one the
  pipeline's signature lacks, listing those it has. `--arg name=value` passes
  anything else.

```bash
.venv/bin/python scripts/run.py path/to/model --plan --prompt x     # what would go where; reads nothing
.venv/bin/python scripts/run.py path/to/model --prompt "..." --steps 8 --width 416 --height 240 --frames 17
.venv/bin/python scripts/run.py path/to/llm   --prompt "..." --max-new-tokens 32
.venv/bin/python scripts/run.py wan --generic --prompt "..."        # a known model through the generic path
```

Measured, on models it has no code for:

| | through `generic.py` | through its own runner |
|---|---|---|
| Wan 2.2 T2V, 416x240x17, 4 steps, no guidance | frames bit-identical | - |
| Qwen3.8-27B, 8 new tokens | `The capital of France is Paris.` | the same |
| Qwen3.8-27B, time | 429 s writing 50 GB of layer files (once), then 1,608 s: about 200 s a token, 5.7 GB on the GPU | 565 s in all (`lsh`) |
| a random 3-layer GPT-2 (in the tests) | same tokens whole, per block and per leaf | - |

Two faults turned up doing this, both silent or nearly so:

- **A weight shared by two layers was written to disk as zeros for the
  second.** A language model's input embedding and output projection are one
  matrix. The test model answered with nothing at all. Hence the copy.
- **Per leaf layer fails where a model reads a layer's weight without calling
  the layer.** Qwen3.x does (`F.conv1d(..., self.conv.weight)`), and the first
  attempt stopped with the weight still on the CPU. Hence per block first.

What it cannot do, and "out of the box" does not cover:

- **A pipeline class the installed diffusers lacks.** Animate-2 ships only as
  a modular pipeline; `generic.py` stops and says so. That model has
  `wan_animate.py`.
- **A model's own quirks.** The step count and guidance it was distilled for,
  arithmetic Apple's GPU lacks (it turns off `double_precision` position
  tables and knows no other fix), attention that needs more memory than
  there is. LTX-2.5 runs through its own script with distilled sigmas that
  `generic.py` would not pick; LTX through `generic.py` was planned
  (`--plan`), not run.
- **Pipeline defaults.** Width, height, frames and steps are passed only if
  given; a pipeline's own defaults are usually sized for a large GPU.
- **A float32 checkpoint stays float32**: twice the disk reads of a bfloat16
  copy. `to_bf16.py` makes one.
- **Speed.** Read-ahead only for a component that is offloaded block by block, no
  `--memory-gb`, and for language models none of `lsh`'s budget or prefetch.

## In ComfyUI

`comfyui/` is a custom node pack. **Step by step, with screenshots and three
workflows to open: [comfyui/README.md](comfyui/README.md).** In short, install
the video runners and link the nodes into ComfyUI, then restart it:

```bash
./install.sh --comfyui /path/to/ComfyUI
```

Four nodes, under **layer-swap**:

| node | takes | gives |
|---|---|---|
| Layer-Swap Animate (Wan Animate-2) | the character IMAGE, the driving frames as an IMAGE batch, prompt, size, segment length | frames (IMAGE), the run's folder |
| Layer-Swap LTX-2.5 | prompt, size, frames, optionally a first and a last IMAGE | frames (IMAGE), sound (AUDIO), the run's folder |
| Layer-Swap Qwen-Image-Edit-2511 | one to three IMAGEs, an instruction, steps, true CFG, size, reference size | the edited image (IMAGE), the run's folder |
| Layer-Swap Settings | swap limit, read-ahead, key/value cache on disk, attention budget, models folder, Python | settings for the others (optional) |

The frames are ordinary ComfyUI images, so a Load Video goes in front and a
Video Combine, an upscaler or an interpolator behind. `steps` and `guidance`
at 0 mean the model's own.

**The nodes do not load the model into ComfyUI. They run `scripts/run.py` as
its own process**, with this repo's `.venv`, and read the frames it writes.
That is deliberate:

- the runners need a development build of diffusers. ComfyUI's environment
  has no diffusers at all, and nothing is installed into it;
- the runners set the GPU allocator's limits before torch is imported, which
  cannot be done inside a ComfyUI that imported torch when it started;
- a run the swap guard stops, or one that runs out of memory, ends that
  process and leaves ComfyUI up, with the last lines of the run in the error.

What follows from it:

- **No MODEL / VAE / CLIP outputs.** KSampler, ComfyUI's LoRA loaders and
  ControlNet nodes cannot be attached. The models are the diffusers folders
  in `models/` here, not the single files in ComfyUI's model folders.
- **ComfyUI's own models are unloaded before a run.** On 16 GB there is no
  room for both.
- **Cancel works**: it ends the run within about a second, and whatever the
  run started with it.
- **It is no faster.** The whole dance is still six and a half hours.
- A run's log is `<ComfyUI output>/layer-swap/<run>/run.log`; for Animate each
  finished segment is kept beside it, so a cancelled run keeps what it made.
- The model menu is read once, when ComfyUI starts, from `models/` here. A
  different `models_dir` in the settings node is used for the run but does
  not change the menu.
- `PYTORCH_MPS_HIGH_WATERMARK_RATIO` is not passed on to the run, whatever
  ComfyUI was started with. Raised, it resets the Mac.

Tried inside ComfyUI on Apple's GPU and, for the Animate node, on Linux with an
RTX 4090 (a rented pod, ComfyUI `c450ed2` in its own environment with torch
2.8 and no diffusers, the harness's `.venv` beside it with torch 2.15):

- the three nodes load, and the model menu lists the model;
- one 17-frame segment at 464x832 with the model's 10 steps came back as 17
  images in 312 s, including writing the group files. They are the frames a
  direct run of `scripts/run.py` gives on a 4090: 52.2 dB PSNR;
- a Python that does not exist in the settings node is an error naming it,
  and ComfyUI stays up;
- cancel ended the run 0.9 s after the interrupt and the card went back to
  what ComfyUI holds idle; a run queued after it worked.

The LTX node ran there too; the numbers are in the next section.

## On an NVIDIA card, measured

The video runners (`ltx25.py`, `wan.py`, `wan_animate.py`, `generic.py`) do
not name a GPU. `scripts/device.py` picks an NVIDIA card if there is one, else
Apple's, else the CPU; `LSH_DEVICE=cuda|mps|cpu` overrides. A log line says
which: `| CUDA  5.1 GB |` or `| MPS  5.1 GB |`.

One rented RTX 4090 (24 GB, so smaller than the 31 GB transformer), 46 GB of
RAM, no swap, torch 2.15.0+cu132, Animate-2 distilled, the same code and
inputs as on the Mac:

| run | RTX 4090 | M4, 16 GB |
|---|---|---|
| 5 frames, 224x400, 1 step (includes writing the 42 GB of group files on the pod) | 60 s | 2,326 s (model drive on USB) |
| 17 frames, 464x832, 10 steps | 153 s, ~12 s a pass | about half an hour, ~159 s a pass |
| the whole dance: 190 frames, 12 segments of 17, 464x832, 10 steps | 50.5 min, ~22 s a pass (a second, slower pod) | 6 h 37 min |

- **The picture is the same.** The 5-frame run against the Mac's: 50.2 dB
  PSNR, 97% of values within 2/255. Different arithmetic, same clip.
- **It worked unchanged.** No fix was needed on the card; both runs exited 0.
- **Most of the speed is RAM, not the card.** With 46 GB of RAM the group
  files stay in the system's file cache after the first pass, so a "read
  from disk" is a copy from memory. A pod with less RAM than the model would
  be reading its disk again; that was not measured.
- **The whole dance needed one fix.** The first attempt ran out of memory in
  its second segment: the dense form of the attention mask was kept once per
  mask object and never dropped, 22 GB of them. (That was the climb from 0.6
  to 10.5 GB seen in the 17-frame run.) With one mask kept, the allocator
  held 0.8-1.1 GB through all 12 segments. The Mac never showed it; why not
  was not established.
- **The whole dance is the same clip too**: 37.3 dB PSNR against the Mac's,
  over all 190 frames (36.3 dB over the last 17), same prompt and seed.
- **Two pods, two speeds.** The 17-frame run took ~12 s a pass, the dance
  ~22 s a pass on another rented 4090. Not looked into; the disk behind the
  group files is the likely difference.
- Peak process memory 7.9 GB for one segment, 9.9 GB for the dance (about 20 GB on a
  run that writes the group files).

LTX-2.5 (distilled, 8 steps) on a third rented 4090, unchanged code:

| | RTX 4090 | this Mac |
|---|---|---|
| 448x320, 9 frames | 464 s with ~95 s writing the 66 GB of group files; 368 s after | 1,288 s |
| 768x512, 73 frames | 411 s | 1,714 s |
| a denoise step | ~40 s and ~45 s | ~145 s and ~193 s |

- **A step costs the same at either size**, so the time is moving the
  transformer's 35 GB onto the card block by block, not computing. The card
  held 2.6 GB while denoising and 4.9 GB in the decode; the process 6-7 GB
  (25.8 GB on the run that wrote the group files).
- The clips show the prompt (a fox in a snowy forest) and carry a sound
  track; they were not compared with the Mac's frame by frame, and the sound
  was not listened to (peak 1.0 in the short clip, 0.04 in the long one).
- **Through the ComfyUI LTX node** the 9 frames and the sound are the direct
  run's exactly (largest difference 0), and cancel ended the run 0.2 s after
  the interrupt.

Wan 2.2 A14B on a fourth rented 4090, unchanged code (`to_bf16.py` first,
about 5 minutes for the four transformers, two at a time):

| | RTX 4090 | this Mac |
|---|---|---|
| text to video, 416x240, 17 frames, 12 steps with guidance (24 passes) | 606 s with ~95 s writing the group files; 592 s after | 3,100 s |
| image to video, same size, 8 steps with guidance (16 passes) | 483 s with ~97 s writing the group files | 2,061 s |
| text to video, 832x480, 81 frames, 6 steps without guidance (6 passes) | 276 s | not possible |
| a pass at 416x240 | 19.7 to 23.4 s | ~125 s |
| a pass at 832x480 x 81 frames | 39 s | - |

- **Full size runs on the card.** 32,760 tokens need no chunked attention
  there; the card held 4.1 GB in the decode and under 1 GB while denoising
  as the log samples it (every 30 s and at each step, so a peak inside a
  block is not seen).
- **The same run twice gives the same frames** (largest difference 0), and
  so does a run with read-ahead.
- **Read-ahead is not shown to help here.** One block ahead: 18.5 s a pass
  against 23.4 s for the run just before it, but the first run of the same
  clip, without read-ahead, was 19.7 s. The spread between two identical
  runs is as large as the gain.
- The clips show the prompt (a fox in a snowy forest); the image clip starts
  on the still it was given. Not compared with the Mac's frame by frame.

Not run on a card: the full LTX model, LTX with image inputs or the prompt
enhancer, Wan with a last image, the full Animate model, `--memory-gb`, a
card under 24 GB.

What differs from the Mac:

- **The swap guard guards nothing there.** The pod had no swap, so
  `--max-swap-gb` cannot fire and running out of memory is the container
  being killed. `--memory-gb` (LTX, Wan) caps the card: a fraction of the
  card's memory, where on a Mac it is a fraction of the recommended maximum.
- **The Mac's workarounds stay on.** Rotary tables in float32, attention a few
  heads at a time, the key/value cache on disk: an NVIDIA card needs none of
  them. Both runs above had them on. Raising `--attention-mb` and dropping
  `--kv-on-disk` should be faster on a card with room; not measured.
- **One block at a time is the wrong default for a 24 GB card.** `--memory-gb`
  keeps blocks loaded for LTX and Wan; Animate has no such option yet, so it
  loads all 31 GB every pass however large the card is.
- `lsh` (the language-model half) is MLX and stays Apple-only.

Setting up a pod: the image's Python refuses `pip install` outside a virtual
environment, so

```bash
python -m venv /workspace/venv && source /workspace/venv/bin/activate
pip install -r requirements-video.txt      # the versions measured here; brings the CUDA build of torch
```

Install and the 43 GB model download took about four minutes together.

## Synthetic model, measured

M4, 16 GB, internal SSD. `scripts/bench.sh`: synthetic 16 × 58 MB layers
(944 MB as float32, 480 MB on disk as float16), 16 new tokens, greedy,
constrained runs with `--no-page-cache`.

| run | decode tok/s | weights resident (peak) | process RSS (peak) | layer loads | read per load | blocked per load | output |
|---|---|---|---|---|---|---|---|
| unconstrained | 35.1 | 944 MB | 1057 MB | 17 | – | – | reference |
| budget 300 MB | 7.0 | 290 MB | 417 MB | 221 | 5.3 ms | 6.3 ms | identical |
| budget 130 MB | 5.9 | 116 MB | 243 MB | 272 | 5.3 ms | 6.3 ms | identical |
| budget 130 MB, no prefetch | 5.2 | 116 MB | 300 MB | 256 | 4.8 ms | 9.2 ms | – |
| budget 60 MB (one layer) | 4.8 | 58 MB | 242 MB | 272 | 4.8 ms | 9.3 ms | identical |
| budget 130 MB, 4 prompts batched | 23.3 | 116 MB | 246 MB | 272 | 5.4 ms | 6.3 ms | identical |
| budget 130 MB, KV spilled to disk | 5.8 | 116 MB | 244 MB | 272 | 5.5 ms | 5.6 ms | identical |
| budget 130 MB, 4-bit weights | 2.8 | 116 MB | 246 MB | 272 | 16.4 ms | 17.6 ms | identical* |

\* identical to the unconstrained run of the same 4-bit model.

What the numbers say:

- **It works**: a 944 MB model ran in 58 MB of resident weights (242 MB process
  total, of which ~60 MB is Python + MLX themselves).
- **Batching is the lever.** Four prompts cost the same 272 loads as one, so
  throughput went 5.9 → 23.3 tok/s. The prompt is likewise processed in one
  pass per layer rather than one pass per token.
- **Prefetch helps modestly here** (9.2 → 6.3 ms blocked per load). This model's
  per-layer compute is ~3 ms, so there is little compute to hide I/O behind;
  a real model with heavier layers has more.
- **The 4-bit row predates GPU unpacking.** It was measured when weights were
  dequantized in numpy at load (16 ms vs a 5 ms read, so slower). Weights now
  stay packed in memory and are expanded on the GPU per use: the same run
  measures 6.75 tok/s with 161 loads, still identical to its unconstrained run.
  The other rows were not re-run.
- "Process RSS" is `ru_maxrss` and includes transient read buffers (a layer
  exists briefly as both a numpy and an MLX array). The budget governs resident
  weights, not that transient.

## How it works

| piece | file | what it does |
|---|---|---|
| index | `lsh/st.py`, `lsh/index.py` | parses only the safetensors headers of every shard and groups tensors by layer; reads one tensor, a row range, or scattered rows (mmap) |
| store | `lsh/store.py` | the memory budget: resident set, eviction, one-thread background prefetch of the next layer |
| executor | `lsh/engine.py`, `lsh/model.py` | embed → blocks → norm → lm_head, with `mx.eval` after each block so its weights can be dropped |
| KV cache | `lsh/kv.py` | resident until over budget, then append-only files per layer |
| quantization | `lsh/quant.py`, `lsh/synth.py`, `Packed` in `lsh/store.py` | optional q8 / q4 conversion, streamed one tensor at a time; packed while resident, expanded on the GPU for the running layer |

Decisions worth knowing:

- **Eviction is Belady's, not LRU.** Layers are visited in a fixed cycle, and
  for a cycle LRU evicts exactly the layer needed soonest (0 hits). Evicting the
  layer whose next use is furthest away gives k hits per cycle with room for k.
- **The embedding table is never loaded** — only the rows for the current tokens
  are gathered through mmap. For small models it is the biggest tensor.
- **The lm_head is streamed in row chunks** when it does not fit the budget, so
  the minimum budget is one transformer block, not the vocabulary matrix.
- **`mx.set_cache_limit(0)` when a budget is set**; otherwise MLX keeps freed
  buffers and an evicted layer never leaves memory.
- **`--no-page-cache` (F_NOCACHE)** makes reads bypass the OS file cache.
  Without it a "swapped out" layer is still in RAM as cache and benchmarks lie.

## Why not an existing tool

- **llama.cpp mmap**: already runs models larger than RAM by letting the OS
  page weights. No explicit budget, no prefetch in layer order, and GGUF only.
  It is the right answer if you just want the model to run; try it first.
- **AirLLM**: the same idea as this project, on PyTorch (with an MLX path). It
  reloads every layer on every token with no resident set, prefetch or batching,
  and wants each layer pre-split into its own file.
- **HF accelerate disk offload**: needs PyTorch, and offloads by device map
  rather than by a byte budget.
- **MLX / mlx-lm**: loads lazily but assumes the model fits.

This is built on MLX (already installed, unified memory, lazy evaluation) with
its own ~100-line safetensors reader, because per-layer byte ranges are the
whole trick and the format is simple enough not to need a dependency.

## Limits

- Two architectures, text only. No GGUF, no Gemma/Phi variants, no images, and
  Qwen3.8's multi-token-prediction head is ignored.
- Linear-attention layers use the plain per-token recurrence, so a long prompt
  costs a Python loop step per token per layer.
- Greedy or plain temperature sampling only (no top-k / top-p), so sampled
  output will not match Qwen's recommended settings.
- `tests/data/qwen35-tiny` is produced by `scripts/make_qwen35_ref.py`, which
  needs `torch` and `transformers`; the tests themselves do not.
- Left-padded batching; sequences that finish early keep computing.
- Prefetch depth is one layer. Reads are sequential on one thread.
- The budget excludes the KV cache (separate flag), activations and the
  transient load buffer. With packed weights it does include one expanded
  layer, but not the intermediates of expanding it — MLX peaked at 7.4 GB
  against a 6 GB budget on the 27B.
- Not built for Qwen3.8-2.4T-A95B ("Max"): it is a mixture-of-experts model
  (`qwen3_5_moe_text`), 4.9 TB as BF16 or 2.5 TB as FP8, and neither the MoE
  layers nor the FP8 dtype is supported.
- Tests check the forward pass against an independent numpy implementation on a
  random model. That proves the maths is self-consistent with the Llama recipe;
  it does not prove agreement with a reference implementation on real weights.
