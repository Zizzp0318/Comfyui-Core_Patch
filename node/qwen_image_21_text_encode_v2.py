"""MK Text Encode Qwen Image 2.1 V2.

Migrated from the official ``comfy_extras/nodes_qwen.py`` node
``TextEncodeQwenImage21`` (Text Encode Qwen Image 2.1).

Difference to the official node: the official one declares its reference
images as an ``io.Autogrow`` input (``TemplateNames`` with 16 slots), which the
frontend keeps collapsed behind a "+" button. This port declares all 16 slots
as plain optional inputs, so every reference image socket is always visible on
the node body.

Reference images are seen by the text encoder and spliced into the sequence as
VAE latents. The empty latent output matches the first reference image's size,
because sampling at any other size shifts the edit.
"""

import math

import torch

import comfy.model_management
import comfy.utils
import node_helpers
from comfy_api.latest import io

# Reference image slot count, identical to the official node's Autogrow template.
IMAGE_SLOT_COUNT = 16


def _collect_slots(kwargs, prefix, count):
    """Pull the flat optional slots back into an ordered {slot_name: value} dict.

    Unconnected slots are absent from kwargs (or None), so they are dropped here.
    """
    collected = {}
    for index in range(1, count + 1):
        name = "{}{}".format(prefix, index)
        value = kwargs.get(name)
        if value is not None:
            collected[name] = value
    return collected


class MKTextEncodeQwenImage21V2(io.ComfyNode):
    """Prompt + reference images -> positive / negative conditioning + image latent."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MKTextEncodeQwenImage21V2",
            display_name="MK 文本编码 Qwen Image 2.1 V2",
            category="model/conditioning/qwen image",
            description="Text encode for Qwen Image 2.1 with positive and negative prompt plus reference images, spliced into the sequence as VAE latents. All reference image slots are expanded instead of hidden behind the official node's autogrow button.",
            search_aliases=["qwen image 2.1 text encode", "qwen image text encode", "mk qwen image"],
            inputs=[
                io.Clip.Input("clip"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.String.Input("negative_prompt", multiline=True, dynamic_prompts=True),
                io.Vae.Input("vae", optional=True),
                io.Int.Input("resolution", default=1024, min=0, max=4096, step=32,
                             tooltip="Reference images are resized to about resolution x resolution pixels, at multiples of 32, preserving aspect ratio. 0 keeps each reference at its own size, rounded to a multiple of 32. "),
                *[io.Image.Input("image_{}".format(i), optional=True,
                                 tooltip="Reference image {} seen by the text encoder and spliced into the sequence as a VAE latent.".format(i))
                  for i in range(1, IMAGE_SLOT_COUNT + 1)],
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Conditioning.Output(display_name="negative"),
                io.Latent.Output(display_name="latent",
                                 tooltip="Empty latent on the first reference image's size, to match with sampling as any other size shifts the edit."),
            ],
        )

    @classmethod
    def execute(cls, clip, prompt, negative_prompt, vae=None, resolution=1024, **kwargs) -> io.NodeOutput:
        ref_latents = []
        images_vl = []
        images = _collect_slots(kwargs, "image_", IMAGE_SLOT_COUNT)
        latent_w = latent_h = resolution or 1024
        for name in sorted(images, key=lambda n: int(n.rsplit("_", 1)[-1])):
            image = images[name]
            # same resize for the text encoder and the VAE, so every vision slot covers 2x2 latents; one image per input
            samples = image[:1].movedim(-1, 1)
            if resolution > 0:
                ratio = samples.shape[3] / samples.shape[2]
                width = round(math.sqrt(resolution * resolution * ratio) / 32) * 32
                height = round(math.sqrt(resolution * resolution / ratio) / 32) * 32
            else:
                width, height = round(samples.shape[3] / 32) * 32, round(samples.shape[2] / 32) * 32
            width, height = max(32, width), max(32, height)
            if (width, height) == (samples.shape[3], samples.shape[2]):
                s = image[:1]
            else:
                s = comfy.utils.common_upscale(samples, width, height, "lanczos", "disabled").movedim(1, -1)
            if not images_vl:
                latent_w, latent_h = width, height
            rgb = s[:, :, :, :3]
            if s.shape[-1] > 3:
                rgb = rgb * s[:, :, :, 3:] + (1.0 - s[:, :, :, 3:])  # the vision tower sees alpha over white, the vae keeps all four
            images_vl.append(rgb)
            if vae is not None:
                ref_latents.append(vae.encode(s))

        keep_vision = len(ref_latents) == 0
        positive = clip.encode_from_tokens_scheduled(clip.tokenize(prompt, images=images_vl, keep_vision=keep_vision, prevent_empty_text=True))
        negative = clip.encode_from_tokens_scheduled(clip.tokenize(negative_prompt, images=images_vl, keep_vision=keep_vision, prevent_empty_text=True))
        if len(ref_latents) > 0:
            positive = node_helpers.conditioning_set_values(positive, {"reference_latents": ref_latents}, append=True)
            negative = node_helpers.conditioning_set_values(negative, {"reference_latents": ref_latents}, append=True)
        latent = torch.zeros([1, 64, latent_h // 16, latent_w // 16], device=comfy.model_management.intermediate_device())
        return io.NodeOutput(positive, negative, {"samples": latent})


NODE_CLASSES = [
    MKTextEncodeQwenImage21V2,
]
