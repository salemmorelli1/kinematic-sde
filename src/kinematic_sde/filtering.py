"""Robust bootstrap posterior and a differentiable Gaussian reference."""

import math
from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor

from .config import DEFAULT, Bench
from .dynamics import DTYPE, INITIAL, INITIAL_SD, advance, drift, transition
from .simulation import Gauge, Reading


@dataclass(frozen=True)
class Gaussian:
    mean: Tensor
    cov: Tensor


@dataclass(frozen=True)
class Cloud:
    state: Tensor
    log_w: Tensor

    def moments(self) -> Gaussian:
        w = self.log_w.exp()
        mu = w @ self.state
        centered = self.state - mu
        return Gaussian(mu, (centered.T * w) @ centered)

    def ess(self) -> float:
        return float(torch.exp(-torch.logsumexp(2 * self.log_w, 0)))


def random_stream(seed: int, tick: int) -> torch.Generator:
    """Tie random innovations to the physical clock, independent of packet order."""
    return torch.Generator().manual_seed(10**12 + seed * 10000 + tick + 1)


def initial(seed: int, c: Bench = DEFAULT) -> Cloud:
    noise = torch.randn((c.particles, 3), dtype=DTYPE, generator=random_stream(seed, -1))
    return Cloud(
        INITIAL + INITIAL_SD * noise,
        torch.full((c.particles,), -math.log(c.particles), dtype=DTYPE),
    )


@lru_cache(maxsize=32)
def instrument(gauge: Gauge, c: Bench) -> tuple[Tensor, float]:
    if gauge == Gauge.PROBE:
        return torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE), c.probe_sd
    return drift(c)[1], c.accelerometer_sd


def systematic(cloud: Cloud, generator: torch.Generator) -> Tensor:
    n = cloud.state.shape[0]
    u = torch.rand((), generator=generator, dtype=DTYPE)
    grid = (torch.arange(n, dtype=DTYPE) + u) / n
    cdf = torch.cumsum(cloud.log_w.exp(), 0)
    cdf = cdf / cdf[-1]
    return cloud.state[torch.searchsorted(cdf, grid, right=True).clamp(max=n - 1)]


def update_cloud(
    old: Cloud, dt: int, readings: tuple[Reading, ...], rng: torch.Generator, c: Bench = DEFAULT
) -> Cloud:
    x, log_w = old.state, old.log_w
    if old.ess() < c.resample_fraction * c.particles:
        x = systematic(old, rng)
        log_w = torch.full_like(log_w, -math.log(c.particles))
    if dt:
        x = advance(x, dt, torch.randn(x.shape, dtype=DTYPE, generator=rng), c)
    for r in readings:
        h, sd = instrument(r.gauge, c)
        z = (x @ h - r.value) / sd
        # Cancel the common Gaussian normalizer but keep the wide component scale.
        density = -0.5 * z.square()
        if c.contamination:
            density = torch.logaddexp(
                density + math.log1p(-c.contamination), density / 81 + math.log(c.contamination / 9)
            )
        log_w = log_w + density
    if not readings:
        return Cloud(x, log_w)
    return Cloud(x, log_w - torch.logsumexp(log_w, 0))


def gaussian_prior() -> Gaussian:
    return Gaussian(INITIAL, torch.diag(INITIAL_SD.square()))


def gaussian_step(
    prev: Gaussian, dt: int, readings: tuple[Reading, ...], sigma: Tensor, c: Bench = DEFAULT
) -> tuple[Gaussian, Tensor]:
    """Propagate covariance and accumulate the negative innovation log likelihood."""
    f, root_q = transition(dt, c)
    mean = f @ prev.mean
    cov = f @ prev.cov @ f.T + sigma.square() * (root_q @ root_q.T)
    loss = sigma * 0
    for r in readings:
        h, sd = instrument(r.gauge, c)
        projected = cov @ h
        s = h @ projected + sd**2
        residual = r.value - h @ mean
        loss = loss + 0.5 * ((2 * math.pi * s).log() + residual.square() / s)
        mean = mean + projected * (residual / s)
        cov = cov - torch.outer(projected, projected) / s
    return Gaussian(mean, (cov + cov.T) / 2), loss
