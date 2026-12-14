"""Solver-independent prediction and displacement correction for RACE."""

from collections import deque
import math

import torch


class RACETrajectory:
    """Keep two true (state, velocity) observations for one sampling trajectory.

    ``step`` returns a velocity and, at refresh steps, an optional displacement.
    The caller applies the displacement according to its sampler. Only raw model
    outputs enter the history; neither predictions nor corrections are cached.
    """

    def __init__(self, num_steps: int):
        if num_steps < 1:
            raise ValueError("num_steps must be positive")
        self.num_steps = num_steps
        self.reset()

    def reset(self):
        self.step_index = 0
        self._history = deque(maxlen=2)
        self._state_secant = None
        self._output_secant = None
        self._gram = None
        self._anchor_sigma = None
        self._sum_h = 0.0
        self._sum_sigma_h = 0.0
        self._reuse_count = 0

    def _predict(self, state):
        anchor_state, anchor_output = self._history[-1]
        if state.shape != anchor_state.shape:
            raise ValueError("state shape changed within a trajectory")
        if len(self._history) == 1:
            return anchor_output.clone()
        if self._state_secant is None:
            old_state, old_output = self._history[0]
            self._state_secant = old_state - anchor_state
            self._output_secant = old_output - anchor_output
            self._gram = torch.sum(self._state_secant * self._state_secant)
        displacement = state.detach().float() - anchor_state
        rhs = torch.sum(self._state_secant * displacement)
        coefficient = torch.where(self._gram != 0, rhs / self._gram, torch.zeros_like(rhs))
        return anchor_output + coefficient * self._output_secant

    @torch.no_grad()
    def step(self, state, raw_output, *, refresh: bool, sigma: float, next_sigma: float):
        """Advance once using the actual solver sigma grid.

        On a reuse step, pass ``raw_output=None``. The first and last steps must
        refresh, so every reuse interval is closed before sampling finishes.
        The returned correction is FP32 and has the units of a latent displacement.
        """
        if self.step_index >= self.num_steps:
            raise RuntimeError("trajectory finished; call reset() before sampling again")
        sigma, next_sigma = float(sigma), float(next_sigma)
        h = next_sigma - sigma
        if not math.isfinite(sigma) or not math.isfinite(next_sigma) or h == 0:
            raise ValueError("sigma grid must be finite with nonzero step sizes")
        if self.step_index in (0, self.num_steps - 1) and not refresh:
            raise ValueError("the first and last steps must refresh")
        if refresh != (raw_output is not None):
            raise ValueError("provide raw_output exactly when refresh=True")
        if refresh and raw_output.shape != state.shape:
            raise ValueError("state and velocity must have the same shape")
        if self._history and state.shape != self._history[-1][0].shape:
            raise ValueError("state shape changed within a trajectory")

        correction = None
        if refresh:
            if self._reuse_count:
                # Estimate the accumulated error before observing this endpoint.
                span = sigma - self._anchor_sigma
                if span == 0:
                    raise ValueError("a reuse interval must span distinct sigmas")
                residual = raw_output.detach().float() - self._predict(state)
                weight = (self._sum_sigma_h - self._anchor_sigma * self._sum_h) / span
                correction = residual * weight
            output = raw_output
            self._history.append((state.detach().float().clone(), raw_output.detach().float().clone()))
            self._state_secant = self._output_secant = self._gram = None
            self._anchor_sigma = sigma
            self._sum_h = h
            self._sum_sigma_h = sigma * h
            self._reuse_count = 0
        else:
            output = self._predict(state).to(state.dtype)
            self._sum_h += h
            self._sum_sigma_h += sigma * h
            self._reuse_count += 1
        self.step_index += 1
        return output, correction
