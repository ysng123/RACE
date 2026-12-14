"""RACE inference for the original HunyuanVideo transformer."""

from types import MethodType

import torch
from hyvideo.modules.attenion import get_cu_seqlens
from hyvideo.modules.modulate_layers import modulate

from race import RACETrajectory, SpectralGate


class HunyuanRACE:
    """One generation's cache; the sampler owns the active scheduler."""

    def __init__(self, pipeline, num_steps: int, threshold: float):
        self.pipeline = pipeline
        self.num_steps = num_steps
        self.gate = SpectralGate(
            threshold, num_steps, power=3.0, filter_endpoints=True
        )
        self.trajectory = RACETrajectory(num_steps)
        self.step = 0

    def reset(self):
        self.gate.reset()
        self.trajectory.reset()
        self.step = 0


def enable_race(pipeline, num_steps: int = 50, threshold: float = 0.19):
    """Attach RACE to this pipeline only; reset the returned cache before reuse."""
    cache = HunyuanRACE(pipeline, num_steps, threshold)
    transformer = pipeline.transformer
    transformer.race_cache = cache
    forward = MethodType(race_forward, transformer)
    if hasattr(transformer, "_hf_hook"):
        # Preserve Accelerate's CPU-offload wrapper around the model forward.
        transformer._old_forward = forward
    else:
        transformer.forward = forward
    return cache


def race_forward(
    self,
    x: torch.Tensor,
    t: torch.Tensor,
    text_states: torch.Tensor = None,
    text_mask: torch.Tensor = None,
    text_states_2: torch.Tensor = None,
    freqs_cos: torch.Tensor = None,
    freqs_sin: torch.Tensor = None,
    guidance: torch.Tensor = None,
    return_dict: bool = True,
):
    cache = self.race_cache
    step = cache.step
    # predict() replaces the scheduler, so do not cache a scheduler reference.
    scheduler = cache.pipeline.scheduler
    if step >= cache.num_steps:
        raise RuntimeError("Reset the RACE cache before starting another generation.")
    if step == 0:
        if x.shape[0] != 1:
            raise ValueError("This RACE entry point supports one video at a time.")
        if scheduler.config.solver != "euler" or not scheduler.config.reverse:
            raise ValueError("RACE requires the reverse Euler flow scheduler.")
        if len(scheduler.sigmas) != cache.num_steps + 1:
            raise ValueError("RACE and the scheduler must use the same step count.")

    state = x.detach()
    spatial_shape = tuple(
        size // patch for size, patch in zip(x.shape[2:], self.patch_size)
    )
    vec = self.time_in(t) + self.vector_in(text_states_2)
    if self.guidance_embed:
        if guidance is None:
            raise ValueError("This checkpoint requires embedded guidance.")
        vec = vec + self.guidance_in(guidance)
    img = self.img_in(x)

    shift, scale, *_ = self.double_blocks[0].img_mod(vec).chunk(6, dim=-1)
    feature = modulate(self.double_blocks[0].img_norm1(img), shift=shift, scale=scale)
    refresh = cache.gate.decide(feature, scheduler, step, spatial_shape=spatial_shape)

    raw_output = None
    if refresh:
        if self.text_projection == "linear":
            txt = self.txt_in(text_states)
        elif self.text_projection == "single_refiner":
            mask = text_mask if self.use_attention_mask else None
            txt = self.txt_in(text_states, t, mask)
        else:
            raise NotImplementedError(
                f"Unsupported text projection: {self.text_projection}"
            )

        img_length, txt_length = img.shape[1], txt.shape[1]
        cu_seqlens = get_cu_seqlens(text_mask, img_length)
        max_seqlen = img_length + txt_length
        freqs_cis = (freqs_cos, freqs_sin) if freqs_cos is not None else None
        for block in self.double_blocks:
            img, txt = block(
                img, txt, vec, cu_seqlens, cu_seqlens,
                max_seqlen, max_seqlen, freqs_cis,
            )
        merged = torch.cat((img, txt), dim=1)
        for block in self.single_blocks:
            merged = block(
                merged, vec, txt_length, cu_seqlens, cu_seqlens,
                max_seqlen, max_seqlen, (freqs_cos, freqs_sin),
            )
        raw_output = self.unpatchify(
            self.final_layer(merged[:, :img_length], vec), *spatial_shape
        )

    sigma = float(scheduler.sigmas[step])
    next_sigma = float(scheduler.sigmas[step + 1])
    output, correction = cache.trajectory.step(
        state, raw_output, refresh=refresh, sigma=sigma, next_sigma=next_sigma
    )
    if correction is not None:
        # Euler integrates h * output. Add the closed-interval displacement once;
        # the trajectory stores the raw network output, before this adjustment.
        output = output + correction.to(output) / (next_sigma - sigma)
    cache.step += 1
    return {"x": output} if return_dict else output
