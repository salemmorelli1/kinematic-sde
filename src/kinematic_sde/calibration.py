"""Independent calibration trials, stratified by experiment and tick."""

import math
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache

from .config import CAL_SEEDS, DEFAULT, Bench, Profile
from .experiment import estimates
from .simulation import simulate

Table = tuple[tuple[float, ...], ...]


def quantile(ordered: tuple[float, ...], coverage: float) -> float:
    if not 0 < coverage < 1:
        raise ValueError("Invalid coverage")
    rank = math.ceil((len(ordered) + 1) * coverage)
    return ordered[rank - 1] if rank <= len(ordered) else math.inf


@lru_cache(maxsize=8)
def calibrate(profile: Profile, c: Bench = DEFAULT) -> Table:
    columns = []
    for seed in CAL_SEEDS:
        run = simulate(profile, seed, c)
        columns.append([abs(r.mm - float(run.truth[r.tick, 0])) / r.sd for r in estimates(run, c)])
    return tuple(tuple(sorted(scores)) for scores in zip(*columns, strict=True))


@dataclass
class Feedback:
    """An adaptive comparator with delayed simulator labels."""

    rate: float
    delay: float
    alpha: float = 0.1
    pending: deque[tuple[float, bool]] = field(default_factory=deque)

    def issue(self, t: float, scores: tuple[float, ...], sd: float, *, connected: bool) -> float:
        if connected:
            while self.pending and self.pending[0][0] <= t:
                _, miss = self.pending.popleft()
                self.alpha = max(0.025, min(0.30, self.alpha + self.rate * (0.10 - float(miss))))
        return sd * quantile(scores, 1 - self.alpha)

    def record(self, t: float, miss: bool) -> None:
        self.pending.append((t + self.delay, miss))
