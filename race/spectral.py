"""Spectral refresh criterion adapted from SeaCache for flow-matching models."""

import math

import torch


def _filter(features, sigma, power, dims):
    """Separable, mean-normalized spectral filter on the spatial/temporal axes."""
    value = features.contiguous().float()
    spectrum = torch.fft.fftn(value, dim=dims)
    sigma = min(max(float(sigma), 1e-6), 1.0 - 1e-6)
    a, b = 1.0 - sigma, sigma
    response = 1.0
    for axis in dims:
        frequency = torch.fft.fftfreq(value.shape[axis], device=value.device, dtype=torch.float32)
        prior = 1.0 / (frequency.abs().pow(power) + 1e-16)
        gain = (a * prior) / (a * a * prior + b * b + 1e-16)
        shape = [1] * value.ndim
        shape[axis] = value.shape[axis]
        response = response * gain.reshape(shape)
    mean = response.mean()
    if torch.isfinite(mean) and mean > 0:
        response = response / mean
    return torch.fft.ifftn(spectrum * response, dim=dims).real.to(features.dtype)


class SpectralGate:
    """Refresh when accumulated relative change reaches a threshold.

    ``filter_endpoints`` preserves the upstream model's feature convention:
    HunyuanVideo filters every step; FLUX and Wan keep raw endpoint features.
    """

    def __init__(self, threshold: float, num_steps: int, power: float = 2.0,
                 filter_endpoints: bool = False):
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and nonnegative")
        if num_steps < 1:
            raise ValueError("num_steps must be positive")
        self.threshold = float(threshold)
        self.num_steps = num_steps
        self.power = power
        self.filter_endpoints = filter_endpoints
        self.reset()

    def reset(self):
        self._previous = None
        self._accumulated = 0.0

    @torch.no_grad()
    def decide(self, modulated, scheduler, step: int, *, spatial_shape):
        if not 0 <= step < self.num_steps:
            raise ValueError("step is outside the configured trajectory")
        if len(scheduler.sigmas) != self.num_steps + 1:
            raise ValueError("scheduler sigma grid does not match num_steps")
        endpoint = step in (0, self.num_steps - 1)
        metric = modulated
        if self.filter_endpoints or not endpoint:
            shaped = metric.reshape(metric.shape[0], *spatial_shape, metric.shape[-1])
            dims = tuple(range(-2, -2 - len(spatial_shape), -1))
            metric = _filter(shaped, scheduler.sigmas[step], self.power, dims).reshape_as(metric)
        refresh = endpoint or self._previous is None
        if not refresh:
            distance = (metric - self._previous).abs().mean() / (self._previous.abs().mean() + 1e-16)
            self._accumulated += float(distance)
            refresh = not self._accumulated < self.threshold
        if refresh:
            self._accumulated = 0.0
        self._previous = metric.detach()
        return refresh
