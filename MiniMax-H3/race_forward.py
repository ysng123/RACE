"""RACE velocity prediction for the Diffusers MiniMax-H3 transformer."""

import math

import torch
from diffusers import MiniMaxH3Scheduler
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3TransformerOutput

from race import RACETrajectory, SpectralGate


class H3RACE:
    """A shared refresh decision, with separate video/audio RACE trajectories."""

    def __init__(self, threshold):
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and nonnegative")
        self.threshold = float(threshold)
        self.active = False
        self.records = []
        self.pending = (None, None)
        self.step = 0

    def begin(self, components, state, transformer):
        schedulers = (components.scheduler, components.audio_scheduler)
        for scheduler in schedulers:
            if not isinstance(scheduler, MiniMaxH3Scheduler):
                raise TypeError("RACE H3 requires the official MiniMaxH3Scheduler")
            if scheduler.sigmas is None or scheduler.timesteps is None:
                raise ValueError("Set both H3 schedules before starting RACE")
            sigmas = scheduler.sigmas
            if (len(sigmas) != len(scheduler.timesteps) + 1
                    or not torch.isfinite(sigmas).all()
                    or not (sigmas[:-1] > sigmas[1:]).all()
                    or float(sigmas[-1]) != 0.0):
                raise ValueError("Expected a finite, decreasing H3 sigma grid ending at zero")
            if scheduler.step_index is not None or scheduler.begin_index not in (None, 0):
                raise ValueError("Start a new H3 schedule; resuming mid-trajectory is unsupported")
        self.num_steps = len(components.scheduler.timesteps)
        if self.num_steps < 1 or len(components.audio_scheduler.timesteps) != self.num_steps:
            raise ValueError("Video and audio schedules must have the same number of evaluations")
        if not torch.equal(state.timesteps, components.scheduler.timesteps):
            raise ValueError("The loop must use the active video schedule")
        if not torch.equal(state.audio_timesteps, components.audio_scheduler.timesteps):
            raise ValueError("The loop must use the active audio schedule")

        dimensions = (state.num_latent_frames, state.latent_height, state.latent_width)
        patch = transformer.config.patch_size
        if any(size <= 0 or size % p for size, p in zip(dimensions, patch)):
            raise ValueError("Video latent dimensions must be positive multiples of patch_size")
        self.spatial_shape = tuple(size // p for size, p in zip(dimensions, patch))
        self.condition_rows = (state.num_condition_video_rows, state.num_condition_audio_rows)
        for latents, count in zip((state.latents, state.audio_latents), self.condition_rows):
            if latents.ndim != 2 or not 0 <= count < latents.shape[0]:
                raise ValueError("Expected packed latent rows with a nonempty generated suffix")
            if latents.dtype != torch.float32:
                raise ValueError("Keep H3 sampler latents in FP32, as in the official pipeline")
        if state.latents.shape[0] - self.condition_rows[0] != math.prod(self.spatial_shape):
            raise ValueError("Generated video rows do not match the patch grid")

        self.schedulers = schedulers
        self.trajectories = (RACETrajectory(self.num_steps), RACETrajectory(self.num_steps))
        self.gate = SpectralGate(self.threshold, self.num_steps, power=3.0)
        self.records = []
        self.pending = (None, None)
        self.step = 0
        self.active = True

    def end(self):
        """Release tensors even after interruption, retaining only scalar statistics."""
        self.active = False
        self.pending = (None, None)
        if hasattr(self, "gate"):
            self.gate.reset()
            for trajectory in self.trajectories:
                trajectory.reset()

    def summary(self):
        full = sum(record["refresh"] for record in self.records)
        return {
            "threshold": self.threshold,
            "completed_steps": self.step,
            "full_steps": full,
            "reuse_steps": len(self.records) - full,
            "refresh_steps": [record["step"] for record in self.records if record["refresh"]],
            "steps": list(self.records),
        }

    def apply_correction(self, state):
        if any(scheduler.step_index != self.step + 1 for scheduler in self.schedulers):
            raise RuntimeError("Both native schedulers must advance before applying RAIC")
        for name, count, correction in zip(
            ("latents", "audio_latents"), self.condition_rows, self.pending
        ):
            if correction is not None:
                latents = getattr(state, name)
                latents[count:] += correction[0].to(latents)
        self.pending = (None, None)
        self.step += 1

    def verify_step(self, i):
        if any(tr.step_index != i + 1 for tr in self.trajectories):
            raise RuntimeError("The native denoiser did not call the RACE transformer")


def video_probe(model, hidden_states, timestep, timestep_indices, token_tags, video_indices, count):
    """First-block AdaLN input, restricted to generated video rows (no attention).

    The projection/casting/AdaLN order matches the official H3 forward. Conditioning
    rows and text do not affect this row-wise operation. Full refresh uses the
    untouched native forward, so the gate cannot change its numerical result.
    """
    rows = video_indices[count:]
    embeds = model.proj_in(hidden_states[:, count:].to(model.proj_in.weight.dtype))
    embeds = embeds.to(model.context_embedder.weight.dtype)
    temb = model.time_proj(timestep)
    temb = model.time_embedder(temb.to(model.time_embedder.linear_1.weight.dtype))
    adaln_indices = (timestep_indices * 3 + token_tags).index_select(0, rows)
    block = model.transformer_blocks[0]
    shift, scale, *_ = block.adaln_proj(temb)
    return block.norm1(embeds) * (1.0 + scale.index_select(0, adaln_indices)) + shift.index_select(
        0, adaln_indices
    )


@torch.no_grad()
def race_forward(
    self, hidden_states, audio_hidden_states, encoder_hidden_states,
    timestep, timestep_indices, token_tags, position_ids,
    video_indices, audio_indices, text_indices, attention_kwargs=None, return_dict=True,
):
    cache = self._race
    if not cache.active:
        raise RuntimeError("Run RACE through its H3 denoising loop, not transformer.forward alone")
    if hidden_states.shape[0] != 1 or audio_hidden_states.shape[0] != 1:
        raise ValueError("This adapter supports one audio-video sample at a time")
    if attention_kwargs or getattr(self, "_hf_peft_config_loaded", False):
        raise ValueError("This adapter supports the base H3 checkpoint without LoRA or attention kwargs")
    i = cache.step
    if i >= cache.num_steps or any(tr.step_index != i for tr in cache.trajectories):
        raise RuntimeError("Expected exactly one transformer call per joint scheduler step")
    for scheduler in cache.schedulers:
        if scheduler.step_index != (None if i == 0 else i):
            raise RuntimeError("RACE and the H3 scheduler are out of sync")

    if cache.threshold == 0:
        refresh = True
    else:
        probe = video_probe(
            self, hidden_states, timestep, timestep_indices, token_tags,
            video_indices, cache.condition_rows[0],
        )
        refresh = cache.gate.decide(
            probe, cache.schedulers[0], i, spatial_shape=cache.spatial_shape
        )

    raw = (None, None)
    if refresh:
        raw = self._race_native_forward(
            hidden_states=hidden_states, audio_hidden_states=audio_hidden_states,
            encoder_hidden_states=encoder_hidden_states, timestep=timestep,
            timestep_indices=timestep_indices, token_tags=token_tags, position_ids=position_ids,
            video_indices=video_indices, audio_indices=audio_indices, text_indices=text_indices,
            attention_kwargs=attention_kwargs, return_dict=False,
        )

    outputs, corrections = [], []
    for latent, velocity, count, scheduler, trajectory in zip(
        (hidden_states, audio_hidden_states), raw, cache.condition_rows,
        cache.schedulers, cache.trajectories,
    ):
        # H3 predicts dx/dt with t = 1 - sigma, opposite to FLUX's dx/dsigma.
        # RACETrajectory accepts either coordinate; these positive increments
        # integrate the native H3 velocity without changing its sign.
        output, correction = trajectory.step(
            latent[:, count:], None if velocity is None else velocity[:, count:], refresh=refresh,
            sigma=1.0 - float(scheduler.sigmas[i]),
            next_sigma=1.0 - float(scheduler.sigmas[i + 1]),
        )
        if refresh:
            outputs.append(velocity)
        else:
            # Native H3's scheduler consumes only the generated suffix.
            outputs.append(torch.cat((torch.zeros_like(latent[:, :count]), output), dim=1))
        corrections.append(correction)
    cache.pending = tuple(corrections)
    cache.records.append({
        "step": i, "refresh": bool(refresh),
        "video_sigma": float(cache.schedulers[0].sigmas[i]),
        "audio_sigma": float(cache.schedulers[1].sigmas[i]),
        "corrected": corrections[0] is not None,
    })
    if return_dict:
        return MiniMaxH3TransformerOutput(sample=outputs[0], audio_sample=outputs[1])
    return tuple(outputs)
