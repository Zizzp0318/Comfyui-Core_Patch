"""MK MiniMax H3 Reference to Video V2.

Migrated from the official ``comfy_extras/nodes_minimax_h3.py`` node
``MiniMaxH3ReferenceToVideo`` (ref2va: prompt + reference images / videos /
audio -> conditioning + AV latent).

Difference to the official node: the official one declares its reference
material slots as ``io.Autogrow`` inputs, which the frontend keeps collapsed
behind a "+" button. This port declares every slot as a plain optional input,
so all reference material sockets are always visible on the node body.

The slot counts match the official Autogrow maxima: 9 images, 3 videos,
3 video soundtracks, 3 standalone audios.

References enter the presentation in fixed order: images, then videos (each
soundtrack's <Audio j> label right before its <Video k>), then standalone
audio. Ordinals are 1-based per type, so the prompt refers to them as
<Picture i> / <Video k> / <Audio j>.

Latents are NestedTensor pairs (video [B,24,T,H/16,W/16], audio [B,32,2,T40]).
"""

import math

import torch
import torch.nn.functional as F

import comfy.audio
import comfy.model_management
import comfy.nested_tensor
import comfy.utils
import node_helpers
import nodes
from comfy_api.latest import io

CANVAS_MULTIPLE = 32
BASE_SHORT_EDGE = 768
MAX_PIXELS = 768 * 1344
REF_IMAGE_SHORT_EDGE = 2048
FPS = 24
AUDIO_LATENT_FPS = 40

# Reference slot counts, identical to the official node's Autogrow maxima.
REF_IMAGE_COUNT = 9
REF_VIDEO_COUNT = 3
REF_VIDEO_AUDIO_COUNT = 3
REF_AUDIO_COUNT = 3


def align_frame_count(n):
    while n % 17 != 5:
        n += 1
    return n


def video_latent_t(frame_count):
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2


def temporal_shape(length):
    frame_count = align_frame_count(max(5, length))
    duration = frame_count / FPS
    return frame_count, video_latent_t(frame_count), round(duration * AUDIO_LATENT_FPS)


def adapt_canvas(width, height):
    """768-short-edge canvas with 768*1344 area cap, per-axis round to 32."""
    ratio = width / height
    if ratio >= 1.0:
        nom_w, nom_h = BASE_SHORT_EDGE * ratio, BASE_SHORT_EDGE
    else:
        nom_w, nom_h = BASE_SHORT_EDGE, BASE_SHORT_EDGE / ratio
    if nom_w * nom_h > MAX_PIXELS:
        s = math.sqrt(MAX_PIXELS / (nom_w * nom_h))
        nom_w, nom_h = nom_w * s, nom_h * s
    return (max(CANVAS_MULTIPLE, round(nom_w / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
            max(CANVAS_MULTIPLE, round(nom_h / CANVAS_MULTIPLE) * CANVAS_MULTIPLE))


def _resize(image, width, height, crop):
    # image [B, H, W, C] -> [B, height, width, 3]
    samples = image[..., :3].movedim(-1, 1)
    samples = comfy.utils.common_upscale(samples, width, height, "lanczos", crop)
    return samples.movedim(1, -1)


def _encode_ref_audio(audio_vae, audio):
    waveform = audio["waveform"]  # [B, C, L]
    sr = audio["sample_rate"]
    vae_sr = getattr(audio_vae, "audio_sample_rate", 32000)
    if sr != vae_sr:
        waveform = comfy.audio.resample(waveform, sr, vae_sr)
    z = audio_vae.encode(waveform[:1].movedim(1, -1))  # [1, 32, 2, T]
    return z, z.shape[-1]


def _av_latent(width, height, latent_t, audio_t, batch_size=1):
    video = torch.zeros([batch_size, 24, latent_t, height // 16, width // 16],
                        device=comfy.model_management.intermediate_device())
    audio = torch.zeros([batch_size, 32, 2, audio_t],
                        device=comfy.model_management.intermediate_device())
    return {"samples": comfy.nested_tensor.NestedTensor((video, audio))}


def _empty_av_latent(width, height, length, batch_size=1):
    frame_count, latent_t, audio_t = temporal_shape(length)
    return _av_latent(width, height, latent_t, audio_t, batch_size), frame_count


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


class MKMiniMaxH3ReferenceToVideoV2(io.ComfyNode):
    """ref2va: prompt + reference images / videos / audio -> conditioning + AV latent.

    Reference material slots are declared as plain optional inputs instead of
    Autogrow inputs, so every socket stays visible on the node.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MKMiniMaxH3ReferenceToVideoV2",
            display_name="MK MiniMax H3 参考转视频 V2",
            category="model/conditioning/minimax",
            description="<Picture i> / <Video k> / <Audio j> reference conditioning for MiniMax H3. Use the same tags when prompting. All reference slots are expanded instead of hidden behind the official node's autogrow button.",
            search_aliases=["minimax reference to video", "minimax ref2va", "mk minimax h3"],
            inputs=[
                io.Clip.Input("clip"),
                io.Vae.Input("vae", optional=True,
                             tooltip="Video VAE. Without it reference images/videos only condition the text encoder."),
                io.Vae.Input("audio_vae", optional=True,
                             tooltip="Audio VAE. Without it reference audio only conditions the text encoder."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Int.Input("width", default=1344, min=32, max=nodes.MAX_RESOLUTION, step=32),
                io.Int.Input("height", default=768, min=32, max=nodes.MAX_RESOLUTION, step=32),
                io.Int.Input("length", default=124, min=5, max=3600, step=17,
                             tooltip="Frame count at 24 fps, (124 = ~5s, trained range is ~124-362)"),
                io.Combo.Input("ref_image_size", options=["match", "max"], default="match",
                               tooltip="Reference image sizing. 'match' scales each ref (down only, keeping aspect) to the generation's pixel area; 'max' uses the reference pipeline's 2048px short edge for best identity fidelity. Reference tokens ride through every sampling step, so 'max' can be several times slower."),
                *[io.Image.Input("ref_image_{}".format(i), optional=True,
                                 tooltip="<Picture {}> reference image (downscaled to 2048 short edge if larger, never upscaled)".format(i))
                  for i in range(1, REF_IMAGE_COUNT + 1)],
                *[io.Image.Input("ref_video_{}".format(i), optional=True,
                                 tooltip="<Video {}> reference video frames at 24 fps (2-15s)".format(i))
                  for i in range(1, REF_VIDEO_COUNT + 1)],
                *[io.Audio.Input("ref_video_audio_{}".format(i), optional=True,
                                 tooltip="Soundtrack of reference video {}".format(i))
                  for i in range(1, REF_VIDEO_AUDIO_COUNT + 1)],
                *[io.Audio.Input("ref_audio_{}".format(i), optional=True,
                                 tooltip="<Audio {}> standalone reference audio".format(i))
                  for i in range(1, REF_AUDIO_COUNT + 1)],
            ],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output()],
        )

    @classmethod
    def execute(cls, clip, prompt, width, height, length, ref_image_size="match",
                vae=None, audio_vae=None, **kwargs) -> io.NodeOutput:
        latent, frame_count = _empty_av_latent(width, height, length)

        ref_images = _collect_slots(kwargs, "ref_image_", REF_IMAGE_COUNT)
        ref_videos = _collect_slots(kwargs, "ref_video_", REF_VIDEO_COUNT)
        ref_video_audios = _collect_slots(kwargs, "ref_video_audio_", REF_VIDEO_AUDIO_COUNT)
        ref_audios = _collect_slots(kwargs, "ref_audio_", REF_AUDIO_COUNT)

        ref_items = []   # for the tokenizer presentation, in request order
        ref_blocks = []  # for the DiT payload, same order

        for img in ref_images.values():
            h, w = img.shape[1], img.shape[2]
            if ref_image_size == "match":
                # aspect-preserving scale (down only) to the generation's pixel area
                scale = min(1.0, math.sqrt((width * height) / (w * h)))
            else:
                scale = min(1.0, REF_IMAGE_SHORT_EDGE / min(w, h))
            tw = max(CANVAS_MULTIPLE, round(w * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            th = max(CANVAS_MULTIPLE, round(h * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            resized = _resize(img[:1], tw, th, "disabled")
            ref_items.append({"type": "image", "data": resized})
            if vae is not None:
                z = vae.encode(resized)
                ref_blocks.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16, "latent": z})

        for name, video_frames in ref_videos.items():
            # index-paired soundtrack: ref_video_audio_N belongs to ref_video_N
            soundtrack = ref_video_audios.get("ref_video_audio_" + name.rsplit("_", 1)[-1])
            vh, vw = video_frames.shape[1], video_frames.shape[2]
            cw, ch = adapt_canvas(vw, vh)
            if vw * vh < cw * ch:
                cw = max(CANVAS_MULTIPLE, round(vw / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                ch = max(CANVAS_MULTIPLE, round(vh / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            frames = _resize(video_frames, cw, ch, "disabled")
            if frames.shape[0] > frame_count:
                frames = frames[:frame_count]
            n = frames.shape[0]
            if n < 5:
                raise ValueError("MiniMax H3 reference videos need at least 5 frames (~0.2s at 24 fps)")
            while n % 17 != 5:
                n -= 1
            frames = frames[:n]
            if soundtrack is not None:
                # the soundtrack gets its own <Audio j> label, emitted before <Video k>
                ref_items.append({"type": "audio"})
            # Qwen sees the video at 2 fps with timestamps
            sample_idx = list(range(0, frames.shape[0], FPS // 2))
            qwen_frames = frames[sample_idx]
            ref_items.append({"type": "video", "data": qwen_frames,
                              "timestamps": [i / 2.0 for i in range(len(sample_idx))]})
            if vae is None:
                continue
            z = vae.encode(frames)
            audio_latent, ref_audio_t = (None, 0)
            if soundtrack is not None and audio_vae is not None:
                audio_latent, ref_audio_t = _encode_ref_audio(audio_vae, soundtrack)
            ref_blocks.append({"kind": "video_audio" if ref_audio_t else "video",
                               "latent_t": z.shape[2], "latent_h": ch // 16, "latent_w": cw // 16,
                               "ref_audio_t": ref_audio_t, "latent": z, "audio_latent": audio_latent})

        for audio in ref_audios.values():
            ref_items.append({"type": "audio"})
            if audio_vae is not None:
                audio_latent, ref_audio_t = _encode_ref_audio(audio_vae, audio)
                ref_blocks.append({"kind": "audio", "ref_audio_t": ref_audio_t, "audio_latent": audio_latent})

        tokens = clip.tokenize(prompt, minimax_ref_items=ref_items)
        cond = clip.encode_from_tokens_scheduled(tokens)
        if ref_blocks:
            cond = node_helpers.conditioning_set_values(cond, {"minimax_refs": ref_blocks})
        return io.NodeOutput(cond, latent)


NODE_CLASSES = [
    MKMiniMaxH3ReferenceToVideoV2,
]
