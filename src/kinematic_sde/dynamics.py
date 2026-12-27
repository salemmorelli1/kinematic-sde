"""Exact linear Itô transitions and an independent Euler-Maruyama check."""

import math
from functools import lru_cache

import torch
from torch import Tensor

from .config import DEFAULT, Bench

DTYPE = torch.float64
INITIAL = torch.tensor([2.4, 0.10, 0.0], dtype=DTYPE)
INITIAL_SD = torch.tensor([0.25, 0.08, 0.04], dtype=DTYPE)


def drift(c: Bench = DEFAULT) -> Tensor:
    return torch.tensor(
        [[0.0, 1.0, 0.0], [-(c.omega**2), -2 * c.damping, 1.0], [0.0, 0.0, -c.relaxation]],
        dtype=DTYPE,
    )


@lru_cache(maxsize=256)
def transition(ms: int, c: Bench = DEFAULT) -> tuple[Tensor, Tensor]:
    """Return transition and unit-diffusion Cholesky factor. Treat cached values as read-only."""
    if ms < 0:
        raise ValueError("Negative elapsed time")
    eye = torch.eye(3, dtype=DTYPE)
    if ms == 0:
        return eye, torch.zeros_like(eye)
    a = drift(c)
    g = eye[:, 2:]
    # Integrate from the stationary covariance via the Lyapunov equation.
    p = torch.linalg.solve(torch.kron(a, eye) + torch.kron(eye, a), -(g @ g.T).flatten()).reshape(
        3, 3
    )
    f = torch.matrix_exp(a * (ms / 1000))
    q = p - f @ p @ f.T
    if ms < 500:
        # Avoid subtracting nearly equal covariances on very short intervals.
        m = torch.cat(
            (torch.cat((a, g @ g.T), dim=1), torch.cat((torch.zeros_like(a), -a.T), dim=1))
        )
        q = torch.matrix_exp(m * (ms / 1000))[:3, 3:] @ f.T
    return f, torch.linalg.cholesky((q + q.T) / 2)


def advance(x: Tensor, ms: int, innovations: Tensor, c: Bench = DEFAULT) -> Tensor:
    f, root_q = transition(ms, c)
    return x @ f.T + c.diffusion * (innovations @ root_q.T)


def euler_maruyama(
    x: Tensor,
    seconds: float,
    generator: torch.Generator,
    c: Bench = DEFAULT,
    max_step: float = 0.02,
) -> Tensor:
    if not math.isfinite(seconds) or seconds < 0 or not math.isfinite(max_step) or max_step <= 0:
        raise ValueError("Invalid interval")
    if not seconds:
        return x.clone()
    n = math.ceil(seconds / max_step)
    h = seconds / n
    f = torch.eye(3, dtype=DTYPE) + drift(c) * h
    g = torch.tensor([0.0, 0.0, math.sqrt(h) * c.diffusion], dtype=DTYPE)
    for _ in range(n):
        z = torch.randn((*x.shape[:-1], 1), dtype=DTYPE, generator=generator)
        x = x @ f.T + z * g
    return x
