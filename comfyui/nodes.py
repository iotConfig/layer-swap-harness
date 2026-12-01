"""ComfyUI nodes that run the harness: models larger than this machine's memory,
one transformer block on the GPU at a time.

Install: link this folder into ComfyUI's custom_nodes/ (see the README). The
nodes take and return ordinary IMAGE batches, so they sit between a Load Video
and a Video Combine, or a Load Image and a Save Image, like any other; the models themselves do not appear as
MODEL / VAE / CLIP, and are read from the harness's models/ folder as
diffusers folders, not from ComfyUI's model folders.

A run is its own process (bridge.py says why) and can take hours. What it
prints is in <ComfyUI output>/layer-swap/<run>/run.log, and for Animate each
finished segment is kept there too.
"""
import os
import time

import numpy as np
import torch
from PIL import Image

import comfy.model_management as mm
import comfy.utils
import folder_paths

from . import bridge

SIZE = {"min": 64, "max": 2048, "step": 16}


def work_dir(kind):
    path = os.path.join(folder_paths.get_output_directory(), "layer-swap", f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(path, exist_ok=True)
    return path


def save_image(image, path):
    """The first image of a ComfyUI IMAGE batch ([n, height, width, 3], 0..1), as a PNG."""
    Image.fromarray((image[0].cpu().numpy().clip(0, 1) * 255).round().astype(np.uint8)).save(path)
    return path


def run(line, work):
    """Free ComfyUI's own models, run the harness, show its progress, stop it if the user cancels."""
    mm.unload_all_models()   # the harness needs the GPU to itself: on 16 GB there is no room for both
    mm.soft_empty_cache()
    bar = [None]

    def on_progress(done, total):
        if bar[0] is None:
            bar[0] = comfy.utils.ProgressBar(total)
        bar[0].update_absolute(done, total)

    try:
        bridge.run(line, os.path.join(work, "run.log"), on_progress=on_progress,
                   interrupted=mm.processing_interrupted)
    except bridge.Interrupted:
        mm.throw_exception_if_processing_interrupted()
        raise mm.InterruptProcessingException()
    except bridge.Failed as e:
        raise RuntimeError(f"{e}\nAnything the run finished is in {work}") from None


def load_frames(path):
    """A run's saved frames as a ComfyUI IMAGE batch."""
    video = np.load(path)["video"]
    return torch.from_numpy(np.ascontiguousarray(video, dtype=np.float32))


class LayerSwapSettings:
    @classmethod
    def INPUT_TYPES(cls):
        d = bridge.SETTINGS
        return {"required": {
            "max_swap_gb": ("FLOAT", {"default": d["max_swap_gb"], "min": 1.0, "max": 64.0, "step": 0.5,
                                      "tooltip": "The run stops itself when swap grows by more than this."}),
            "prefetch": ("INT", {"default": d["prefetch"], "min": 0, "max": 8,
                                 "tooltip": "Transformer blocks read ahead from disk. 0 = off."}),
            "kv_on_disk": ("BOOLEAN", {"default": d["kv_on_disk"],
                                       "tooltip": "Animate: keep the driving video's key/value cache in files. "
                                                  "Needed above roughly 320x576."}),
            "attention_mb": ("FLOAT", {"default": d["attention_mb"], "min": 50.0, "max": 8000.0, "step": 50.0,
                                       "tooltip": "Animate: memory for one block of attention scores."}),
            "models_dir": ("STRING", {"default": "", "tooltip": "Folder of diffusers model folders. "
                                                                 "Empty = models/ in the harness."}),
            "python": ("STRING", {"default": "", "tooltip": "The Python that has the harness's packages. "
                                                            "Empty = .venv in the harness."}),
        }}

    RETURN_TYPES = ("LSH_SETTINGS",)
    RETURN_NAMES = ("settings",)
    FUNCTION = "make"
    CATEGORY = "layer-swap"

    def make(self, **given):
        return (bridge.settings(given),)


class LayerSwapAnimate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The character to animate (the first image of the batch)."}),
                "driving_video": ("IMAGE", {"tooltip": "Frames of a person moving. Every frame is used."}),
                "model": (bridge.choices(bridge.ANIMATE), {"tooltip": "A Wan Animate-2 folder, distilled or full."}),
                "prompt": ("STRING", {"multiline": True, "default": "A person dancing in an empty room"}),
                "width": ("INT", {"default": 480, **SIZE,
                                  "tooltip": "With height, the target area; the shape follows the image."}),
                "height": ("INT", {"default": 832, **SIZE}),
                "segment_frames": ("INT", {"default": 17, "min": 5, "max": 81, "step": 4,
                                           "tooltip": "Frames generated at a time (4k+1). Memory follows this, "
                                                      "not the length of the clip."}),
                "steps": ("INT", {"default": 0, "min": 0, "max": 100,
                                  "tooltip": "0 = the model's own: 10 distilled, 40 full."}),
                "guidance": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1,
                                       "tooltip": "0 = the model's own: off distilled, 3 full. Above 1 every "
                                                  "step is two transformer passes."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
            },
            "optional": {
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "settings": ("LSH_SETTINGS",),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("frames", "run_folder")
    FUNCTION = "generate"
    CATEGORY = "layer-swap"
    DESCRIPTION = "Wan Animate-2 through the layer-swap harness. Hours, not minutes, on a 16 GB Mac."

    def generate(self, image, driving_video, model, prompt, width, height, segment_frames, steps, guidance,
                 seed, negative_prompt="", settings=None):
        if driving_video.shape[0] < 2:
            raise RuntimeError(f"the driving video needs at least 2 frames; it has {driving_video.shape[0]}")
        work = work_dir("animate")
        driving = os.path.join(work, "driving.npz")
        np.savez(driving, video=(driving_video.cpu().numpy().clip(0, 1) * 255).round().astype(np.uint8))
        out = os.path.join(work, "animate.mp4")
        line = bridge.animate_command(
            model, save_image(image, os.path.join(work, "image.png")), driving, out, prompt, width, height,
            segment_frames, steps, seed, guidance=guidance, negative_prompt=negative_prompt, s=settings)
        run(line, work)
        return (load_frames(out + ".npz"), work)


class LayerSwapLTX:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (bridge.choices(bridge.LTX), {"tooltip": "An LTX-2.5 diffusers folder."}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 448, **SIZE}),
                "height": ("INT", {"default": 320, **SIZE}),
                "frames": ("INT", {"default": 9, "min": 9, "max": 257, "step": 8, "tooltip": "8k+1"}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 60.0, "step": 1.0}),
                "full": ("BOOLEAN", {"default": False,
                                     "tooltip": "The full model (30 steps of three passes), not the distilled one."}),
                "steps": ("INT", {"default": 0, "min": 0, "max": 100,
                                  "tooltip": "Full model only. 0 = its own, 30."}),
                "enhance_prompt": ("BOOLEAN", {"default": False}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
            },
            "optional": {
                "first_image": ("IMAGE",),
                "last_image": ("IMAGE",),
                "settings": ("LSH_SETTINGS",),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("frames", "audio", "run_folder")
    FUNCTION = "generate"
    CATEGORY = "layer-swap"
    DESCRIPTION = "LTX-2.5 video with sound through the layer-swap harness."

    def generate(self, model, prompt, width, height, frames, fps, full, steps, enhance_prompt, seed,
                 first_image=None, last_image=None, settings=None):
        work = work_dir("ltx")
        out = os.path.join(work, "ltx.mp4")
        line = bridge.ltx_command(
            model, out, prompt, width, height, frames, fps, seed, full=full, steps=steps,
            image=save_image(first_image, os.path.join(work, "first.png")) if first_image is not None else None,
            last_image=save_image(last_image, os.path.join(work, "last.png")) if last_image is not None else None,
            enhance=enhance_prompt, s=settings)
        run(line, work)
        data = np.load(out + ".npz")
        audio = {"waveform": torch.from_numpy(data["audio"].astype(np.float32)).unsqueeze(0),
                 "sample_rate": int(data["audio_sample_rate"])}
        return (load_frames(out + ".npz"), audio, work)


class LayerSwapQwenEdit:
    @classmethod
    def INPUT_TYPES(cls):
        auto = {"default": 0, "min": 0, "max": 2048, "step": 16}
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Picture 1 to the prompt (the first image of the batch)."}),
                "model": (bridge.choices(bridge.QWEN_EDIT), {"tooltip": "A Qwen-Image-Edit-2511 diffusers folder, "
                                                                        "or one with a LoRA fused in (Lightning)."}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "steps": ("INT", {"default": 0, "min": 0, "max": 100,
                                  "tooltip": "0 = the model's own: 40, or 4 for a Lightning folder made by "
                                             "fuse_lora.py (its layer_swap.json says so)."}),
                "true_cfg": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1,
                                       "tooltip": "0 = the model's own: 4, or 1 for a Lightning folder. Above 1 "
                                                  "every step is two transformer passes; 1 is one pass and no "
                                                  "negative prompt."}),
                "width": ("INT", {**auto, "tooltip": "0, with height 0 = the last image's shape at about one "
                                                     "megapixel."}),
                "height": ("INT", auto),
                "reference_size": ("INT", {"default": 1024, "min": 64, "max": 2048, "step": 16,
                                           "tooltip": "Each input image is encoded at about this many pixels "
                                                      "squared. Less is fewer transformer tokens per input: the "
                                                      "main way to fit a smaller machine."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
            },
            "optional": {
                "image_2": ("IMAGE", {"tooltip": "Picture 2."}),
                "image_3": ("IMAGE", {"tooltip": "Picture 3 (picture 2 if image_2 is not connected)."}),
                "negative_prompt": ("STRING", {"multiline": True, "default": "",
                                               "tooltip": "Empty = the model card's (a single space)."}),
                "settings": ("LSH_SETTINGS",),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "run_folder")
    FUNCTION = "generate"
    CATEGORY = "layer-swap"
    DESCRIPTION = "Qwen-Image-Edit-2511 through the layer-swap harness: one to three images and an instruction."

    def generate(self, image, model, prompt, steps, true_cfg, width, height, reference_size, seed,
                 image_2=None, image_3=None, negative_prompt="", settings=None):
        work = work_dir("qwen-edit")
        inputs = [save_image(im, os.path.join(work, f"picture-{i + 1}.png"))
                  for i, im in enumerate(x for x in (image, image_2, image_3) if x is not None)]
        out = os.path.join(work, "edited.png")
        line = bridge.qwen_edit_command(model, inputs, out, prompt, seed, steps=steps, true_cfg=true_cfg,
                                        width=width, height=height, reference_size=reference_size,
                                        negative_prompt=negative_prompt, s=settings)
        run(line, work)
        edited = np.asarray(Image.open(out).convert("RGB"), dtype=np.float32) / 255.0
        return (torch.from_numpy(edited).unsqueeze(0), work)


NODE_CLASS_MAPPINGS = {
    "LayerSwapAnimate": LayerSwapAnimate,
    "LayerSwapLTX": LayerSwapLTX,
    "LayerSwapQwenEdit": LayerSwapQwenEdit,
    "LayerSwapSettings": LayerSwapSettings,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "LayerSwapAnimate": "Layer-Swap Animate (Wan Animate-2)",
    "LayerSwapLTX": "Layer-Swap LTX-2.5",
    "LayerSwapQwenEdit": "Layer-Swap Qwen-Image-Edit-2511",
    "LayerSwapSettings": "Layer-Swap Settings",
}
