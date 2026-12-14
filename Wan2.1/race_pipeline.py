# Portions adapted from Wan2.1, Copyright 2024-2025 The Alibaba Wan Team Authors.
"""Single-GPU Wan2.1 generation with RACE latent displacement correction.

Model preparation follows the official Wan2.1 T2V and I2V pipelines.
"""

import math

import torch
import torch.nn.functional as F
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm
from wan.utils.fm_solvers import (
    FlowDPMSolverMultistepScheduler,
    get_sampling_sigmas,
    retrieve_timesteps,
)
from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

from race_forward import apply_race


def make_scheduler(pipeline, solver, steps, shift):
    kwargs = dict(num_train_timesteps=pipeline.num_train_timesteps, shift=1,
                  use_dynamic_shifting=False)
    if solver == "unipc":
        scheduler = FlowUniPCMultistepScheduler(**kwargs)
        scheduler.set_timesteps(steps, device=pipeline.device, shift=shift)
    elif solver == "dpm++":
        scheduler = FlowDPMSolverMultistepScheduler(**kwargs)
        retrieve_timesteps(scheduler, device=pipeline.device,
                           sigmas=get_sampling_sigmas(steps, shift))
    else:
        raise ValueError(f"Unsupported solver: {solver}")
    return scheduler


def prepare_image(pipeline, image, size, frames, offload):
    """Preserve the input aspect ratio and construct Wan's first-frame mask."""
    image = to_tensor(image.convert("RGB")).sub_(0.5).div_(0.5).to(pipeline.device)
    aspect_ratio = image.shape[1] / image.shape[2]
    area = size[0] * size[1]
    stride_t, stride_h, stride_w = pipeline.vae_stride
    patch_t, patch_h, patch_w = pipeline.patch_size
    latent_h = int(math.sqrt(area * aspect_ratio) // stride_h // patch_h * patch_h)
    latent_w = int(math.sqrt(area / aspect_ratio) // stride_w // patch_w * patch_w)
    if min(latent_h, latent_w) < 1:
        raise ValueError("Input image aspect ratio is too extreme for the requested size")
    if patch_t != 1:
        raise ValueError("This I2V pipeline requires temporal patch size 1")
    height, width = latent_h * stride_h, latent_w * stride_w

    pipeline.clip.model.to(pipeline.device)
    clip_context = pipeline.clip.visual([image[:, None]])
    if offload:
        pipeline.clip.model.cpu()

    # Match the upstream CPU bicubic resize before VAE encoding.
    first_frame = F.interpolate(image[None].cpu(), size=(height, width), mode="bicubic")
    video = torch.cat([first_frame.transpose(0, 1), torch.zeros(3, frames - 1, height, width)], dim=1)
    conditioning = pipeline.vae.encode([video.to(pipeline.device)])[0]
    mask = torch.ones(1, frames, latent_h, latent_w, device=pipeline.device)
    mask[:, 1:] = 0
    mask = torch.cat([mask[:, :1].repeat_interleave(stride_t, dim=1), mask[:, 1:]], dim=1)
    mask = mask.view(1, -1, stride_t, latent_h, latent_w).transpose(1, 2)[0]
    return (latent_h, latent_w), {"clip_fea": clip_context, "y": [torch.cat([mask, conditioning])]}


@torch.no_grad()
def generate(pipeline, prompt, *, size=(832, 480), frames=81, steps=50, shift=5.0,
             solver="unipc", guidance_scale=5.0, threshold=0.2, seed=42,
             negative_prompt="", image=None, offload=True):
    """Generate one video (C, T, H, W), or one frame for text-to-image."""
    if getattr(pipeline, "sp_size", 1) != 1 or getattr(pipeline, "rank", 0) != 0:
        raise ValueError("This RACE pipeline supports single-GPU inference only")
    if steps < 2 or frames < 1 or (frames - 1) % pipeline.vae_stride[0]:
        raise ValueError("Use at least two steps and a frame count of 4n+1")
    if shift <= 0 or not math.isfinite(shift) or threshold < 0 or not math.isfinite(threshold):
        raise ValueError("Shift must be positive and threshold must be nonnegative and finite")
    is_i2v = pipeline.model.model_type == "i2v"
    if is_i2v != (image is not None):
        raise ValueError("Provide an image exactly when using an I2V model")
    if offload:
        pipeline.model.cpu()
        torch.cuda.empty_cache()

    text_device = torch.device("cpu") if pipeline.t5_cpu else pipeline.device
    pipeline.text_encoder.model.to(text_device)
    context = pipeline.text_encoder([prompt], text_device)
    context_null = pipeline.text_encoder([negative_prompt or pipeline.sample_neg_prompt], text_device)
    context = [item.to(pipeline.device) for item in context]
    context_null = [item.to(pipeline.device) for item in context_null]
    if offload:
        pipeline.text_encoder.model.cpu()

    if is_i2v:
        (latent_h, latent_w), conditioning = prepare_image(pipeline, image, size, frames, offload)
    else:
        latent_h, latent_w = size[1] // pipeline.vae_stride[1], size[0] // pipeline.vae_stride[2]
        conditioning = {}
    latent_t = (frames - 1) // pipeline.vae_stride[0] + 1
    patch_t, patch_h, patch_w = pipeline.patch_size
    if latent_t % patch_t or latent_h % patch_h or latent_w % patch_w:
        raise ValueError("Latent dimensions must be divisible by the transformer patch size")
    seq_len = latent_t * latent_h * latent_w // (patch_t * patch_h * patch_w)
    generator = torch.Generator(device=pipeline.device).manual_seed(seed)
    latent = torch.randn(pipeline.vae.model.z_dim, latent_t, latent_h, latent_w,
                         generator=generator, dtype=torch.float32, device=pipeline.device)
    scheduler = make_scheduler(pipeline, solver, steps, shift)
    conditional_args = dict(context=context, seq_len=seq_len, **conditioning)
    unconditional_args = dict(context=context_null, seq_len=seq_len, **conditioning)

    pipeline.model.to(pipeline.device)
    with (
        torch.autocast("cuda", dtype=pipeline.param_dtype),
        apply_race(pipeline.model, scheduler, threshold) as runtime,
    ):
        for timestep in tqdm(scheduler.timesteps, desc="RACE"):
            t = timestep.reshape(1).to(pipeline.device)
            conditional = pipeline.model([latent], t=t, **conditional_args)[0]
            unconditional = pipeline.model([latent], t=t, **unconditional_args)[0]
            velocity = unconditional + guidance_scale * (conditional - unconditional)
            next_latent = scheduler.step(
                velocity.unsqueeze(0), timestep, latent.unsqueeze(0),
                return_dict=False, generator=generator,
            )[0]
            # Apply displacement after the solver, without changing its velocity history.
            correction = runtime.consume_correction(guidance_scale)
            if correction is not None:
                next_latent = next_latent + correction.to(next_latent)
            latent = next_latent.squeeze(0)

    if offload:
        pipeline.model.cpu()
        torch.cuda.empty_cache()
    return pipeline.vae.decode([latent])[0]
