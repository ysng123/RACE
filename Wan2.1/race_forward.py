# Portions adapted from Wan2.1, Copyright 2024-2025 The Alibaba Wan Team Authors.
"""RACE forward for the official Wan2.1 transformer."""

from contextlib import contextmanager
from types import MethodType

import torch
from wan.modules.model import sinusoidal_embedding_1d

from race import RACETrajectory, SpectralGate


class WanRACE:
    """Separate histories for the conditional and unconditional CFG calls."""

    def __init__(self, scheduler, threshold):
        self.scheduler = scheduler
        self.num_steps = len(scheduler.timesteps)
        self.call_index = 0
        self.trajectories = [RACETrajectory(self.num_steps) for _ in range(2)]
        self.gates = [SpectralGate(threshold, self.num_steps, power=3.0) for _ in range(2)]
        self.corrections = [None, None]

    def consume_correction(self, guidance_scale):
        conditional, unconditional = self.corrections
        self.corrections = [None, None]
        if conditional is None and unconditional is None:
            return None
        if conditional is None:
            conditional = torch.zeros_like(unconditional)
        if unconditional is None:
            unconditional = torch.zeros_like(conditional)
        return unconditional + guidance_scale * (conditional - unconditional)


def race_forward(self, x, t, context, seq_len, clip_fea=None, y=None):
    """Execute a full transformer call or extrapolate its raw output."""
    runtime = self.race_runtime
    step, branch = divmod(runtime.call_index, 2)
    if step >= runtime.num_steps or len(x) != 1:
        raise ValueError("RACE expects one video and two CFG calls per sampling step")
    if self.model_type == "i2v" and (clip_fea is None or y is None):
        raise ValueError("Wan I2V requires image features and conditioning latents")

    state = x[0].unsqueeze(0)
    model_input = x[0] if y is None else torch.cat([x[0], y[0]], dim=0)
    hidden = self.patch_embedding(model_input.unsqueeze(0))
    grid_shape = tuple(hidden.shape[2:])
    grid_sizes = torch.tensor([grid_shape], dtype=torch.long)
    hidden = hidden.flatten(2).transpose(1, 2)
    token_count = hidden.shape[1]
    if token_count > seq_len:
        raise ValueError("Wan token count exceeds seq_len")
    seq_lens = torch.tensor([token_count], dtype=torch.long)
    hidden = torch.cat(
        [hidden, hidden.new_zeros(1, seq_len - token_count, hidden.shape[-1])], dim=1
    )

    with torch.autocast("cuda", enabled=False):
        embedding = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t).float())
        modulation = self.time_projection(embedding).unflatten(1, (6, self.dim))
    shift, scale, *_ = (self.blocks[0].modulation + modulation).chunk(6, dim=1)
    metric = self.blocks[0].norm1(hidden).float() * (1 + scale) + shift
    refresh = runtime.gates[branch].decide(
        metric[:, :token_count], runtime.scheduler, step, spatial_shape=grid_shape
    )

    raw_output = None
    if refresh:
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)
        context = self.text_embedding(torch.stack([
            torch.cat([item, item.new_zeros(self.text_len - item.size(0), item.size(1))])
            for item in context
        ]))
        if clip_fea is not None:
            context = torch.cat([self.img_emb(clip_fea), context], dim=1)
        for block in self.blocks:
            hidden = block(
                hidden, e=modulation, seq_lens=seq_lens, grid_sizes=grid_sizes,
                freqs=self.freqs, context=context, context_lens=None,
            )
        raw_output = torch.stack(self.unpatchify(self.head(hidden, embedding), grid_sizes)).float()

    output, correction = runtime.trajectories[branch].step(
        state, raw_output, refresh=refresh,
        sigma=float(runtime.scheduler.sigmas[step]),
        next_sigma=float(runtime.scheduler.sigmas[step + 1]),
    )
    runtime.corrections[branch] = correction
    runtime.call_index += 1
    return [output[0].float()]


@contextmanager
def apply_race(model, scheduler, threshold):
    """Install RACE on one instance for one generation, then restore it."""
    if hasattr(model, "race_runtime"):
        raise ValueError("RACE is already active on this model")
    if model.model_type not in {"t2v", "i2v"}:
        raise ValueError("RACE supports Wan2.1 T2V and I2V transformers")
    original_forward = model.forward
    runtime = WanRACE(scheduler, threshold)
    model.race_runtime = runtime
    model.forward = MethodType(race_forward, model)
    try:
        yield runtime
    finally:
        model.forward = original_forward
        del model.race_runtime
