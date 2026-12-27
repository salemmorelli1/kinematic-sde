"""Time-aware Bayesian change detection on an independent current meter."""

import math
from dataclasses import dataclass

import torch

from .dynamics import DTYPE


@dataclass(frozen=True)
class Change:
    recent: float
    run: int
    flag: bool


class CurrentMonitor:
    def __init__(self, tau: float, capacity: int = 96):
        if not math.isfinite(tau) or tau <= 0 or capacity < 4:
            raise ValueError("Invalid change monitor")
        self.tau = tau
        self.capacity = capacity
        self.last: float | None = None
        self.logp = torch.empty(0, dtype=DTYPE)
        self.length = torch.empty(0, dtype=torch.int64)
        self.stats = torch.empty(4, 0, dtype=DTYPE)
        self.count = 0

    def update(self, t: float, y: float) -> Change:
        if (
            not math.isfinite(y)
            or not math.isfinite(t)
            or (self.last is not None and t <= self.last)
        ):
            raise ValueError("Current readings must be finite and strictly increasing")
        # Score a reset under the prior, not the current run's posterior.
        prior = torch.tensor([[1.0], [0.035], [3.0], [0.007]], dtype=DTYPE)
        mu, k, a, b = torch.cat((prior, self.stats), dim=1)
        df = 2 * a
        scale2 = b * (1 + k) / (a * k)
        logpred = (
            torch.lgamma((df + 1) / 2)
            - torch.lgamma(df / 2)
            - 0.5 * torch.log(math.pi * df * scale2)
        )
        logpred -= 0.5 * (df + 1) * torch.log1p((y - mu).square() / (df * scale2))
        if self.last is None:
            weights = logpred
        else:
            gap = (t - self.last) / self.tau
            reset = math.log(-math.expm1(-gap))
            weights = torch.cat((torch.tensor([reset], dtype=DTYPE), self.logp - gap)) + logpred
        stats = torch.stack(
            ((k * mu + y) / (k + 1), k + 1, a + 0.5, b + k * (y - mu).square() / (2 * (k + 1)))
        )
        lengths = torch.cat((torch.ones(1, dtype=torch.int64), self.length + 1))
        if len(weights) > self.capacity:
            weights, keep = weights.topk(self.capacity)
            stats = stats[:, keep]
            lengths = lengths[keep]
        self.last = t
        self.count += 1
        self.stats = stats
        self.length = lengths
        self.logp = weights - torch.logsumexp(weights, 0)
        recent = float(self.logp.exp()[lengths <= 3].sum()) if self.count > 3 else 0.0
        return Change(recent, int(lengths[self.logp.argmax()]), recent >= 0.8)
