"""RACE inference adapter for the Diffusers FLUX transformer."""

from types import MethodType

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.models.modeling_outputs import Transformer2DModelOutput

from race import RACETrajectory, SpectralGate


class _FluxTrajectory(RACETrajectory):
    """Preserve FLUX's normalized one-column least-squares arithmetic."""

    def _predict(self, state):
        anchor_state, anchor_output = self._history[-1]
        if len(self._history) == 1:
            return anchor_output.clone()
        old_state, old_output = self._history[0]
        secant = (old_state - anchor_state).reshape(1, -1)
        displacement = (state.detach().float() - anchor_state).reshape(-1)
        gram = torch.matmul(secant, secant.T) / displacement.numel()
        rhs = torch.mv(secant, displacement) / displacement.numel()
        coefficient = torch.mv(torch.linalg.pinv(gram, hermitian=True), rhs)
        output_secant = (old_output - anchor_output).reshape(1, -1)
        output = anchor_output.reshape(-1) + torch.mv(output_secant.T, coefficient)
        return output.reshape_as(anchor_output)


class _FluxRACE:
    def __init__(self, pipeline, threshold, num_steps):
        self.pipeline = pipeline
        self.gate = SpectralGate(threshold, num_steps)
        self.trajectory = _FluxTrajectory(num_steps)
        self.spatial_shape = None

    def reset(self):
        self.gate.reset()
        self.trajectory.reset()
        self.spatial_shape = None


@torch.no_grad()
def race_forward(self, hidden_states, encoder_hidden_states=None, pooled_projections=None,
                 timestep=None, img_ids=None, txt_ids=None, guidance=None,
                 joint_attention_kwargs=None, controlnet_block_samples=None,
                 controlnet_single_block_samples=None, return_dict=True,
                 controlnet_blocks_repeat=False):
    if hidden_states.shape[0] != 1:
        raise ValueError("this adapter expects one image per call")
    if joint_attention_kwargs or controlnet_block_samples is not None or controlnet_single_block_samples is not None:
        raise ValueError("this adapter supports plain FLUX inference without attention adapters or ControlNet")
    runtime = self._race
    trajectory = runtime.trajectory
    if trajectory.step_index == trajectory.num_steps:
        runtime.reset()
    step = trajectory.step_index
    scheduler = runtime.pipeline.scheduler
    if step > 0 and scheduler.step_index != step:
        raise ValueError("RACE expects one transformer call per Euler step; disable true CFG")
    state = hidden_states
    hidden_states = self.x_embedder(hidden_states)
    timestep = timestep.to(hidden_states.dtype) * 1000
    guidance = guidance.to(hidden_states.dtype) * 1000 if guidance is not None else None
    temb = (self.time_text_embed(timestep, pooled_projections) if guidance is None
            else self.time_text_embed(timestep, guidance, pooled_projections))
    img_ids = img_ids[0] if img_ids.ndim == 3 else img_ids
    txt_ids = txt_ids[0] if txt_ids.ndim == 3 else txt_ids
    if runtime.spatial_shape is None:
        runtime.spatial_shape = (int(img_ids[:, 1].max().item()) + 1,
                                 int(img_ids[:, 2].max().item()) + 1)
    modulated = self.transformer_blocks[0].norm1(hidden_states, emb=temb)[0]
    refresh = runtime.gate.decide(modulated, scheduler, step, spatial_shape=runtime.spatial_shape)

    raw_output = None
    if refresh:
        encoder_hidden_states = self.context_embedder(encoder_hidden_states)
        rotary = self.pos_embed(torch.cat((txt_ids, img_ids), dim=0))
        for block in self.transformer_blocks:
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states,
                temb=temb, image_rotary_emb=rotary,
            )
        for block in self.single_transformer_blocks:
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states,
                temb=temb, image_rotary_emb=rotary,
            )
        raw_output = self.proj_out(self.norm_out(hidden_states, temb))

    sigma, next_sigma = float(scheduler.sigmas[step]), float(scheduler.sigmas[step + 1])
    output, correction = trajectory.step(state, raw_output, refresh=refresh,
                                         sigma=sigma, next_sigma=next_sigma)
    if correction is not None:
        # Euler turns this velocity adjustment into the interval displacement.
        output = (output.float() + correction / (next_sigma - sigma)).to(output.dtype)
    return Transformer2DModelOutput(sample=output) if return_dict else (output,)


def enable_race(pipeline, *, threshold=0.3, num_steps=50):
    """Attach RACE to this pipeline instance; call again to reset after interruption.

    Use the same ``num_steps`` in the pipeline call. Plain guidance-distilled
    FLUX is supported; true classifier-free guidance must stay disabled.
    """
    if not isinstance(pipeline.scheduler, FlowMatchEulerDiscreteScheduler):
        raise ValueError("RACE FLUX requires FlowMatchEulerDiscreteScheduler")
    if getattr(pipeline.scheduler.config, "stochastic_sampling", False):
        raise ValueError("RACE FLUX requires deterministic Euler updates")
    pipeline.transformer._race = _FluxRACE(pipeline, threshold, num_steps)
    forward = MethodType(race_forward, pipeline.transformer)
    if hasattr(pipeline.transformer, "_hf_hook"):
        pipeline.transformer._old_forward = forward
    else:
        pipeline.transformer.forward = forward
    return pipeline
