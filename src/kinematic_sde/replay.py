"""Replay a bounded window of gauge arrivals, keeping issued reports immutable."""

import itertools
import math
from bisect import bisect_left
from dataclasses import dataclass

import torch

from .config import DEFAULT, Bench
from .dynamics import DTYPE
from .filtering import (
    Cloud,
    Gaussian,
    gaussian_prior,
    gaussian_step,
    initial,
    random_stream,
    update_cloud,
)
from .simulation import Gauge, Reading


@dataclass(frozen=True)
class Snapshot:
    cloud: Cloud
    gaussian: Gaussian
    nominal: Gaussian


@dataclass(frozen=True)
class Issued:
    posterior: Snapshot
    late: int
    replayed: int
    duplicates: int
    stale: int


class BenchReplay:
    def __init__(
        self, clock: tuple[int, ...], seed: int, c: Bench = DEFAULT, *, discard_late: bool = False
    ):
        if not clock or clock[0] != 0 or any(t <= s for s, t in itertools.pairwise(clock)):
            raise ValueError("Require an increasing bench clock beginning at zero")
        self.clock = clock
        self.seed = seed
        self.c = c
        self.discard_late = discard_late
        self.sigma = torch.tensor(c.diffusion, dtype=DTYPE)
        self.now = -1
        self.states = {-1: Snapshot(initial(seed, c), gaussian_prior(), gaussian_prior())}
        self.log: dict[int, dict[Gauge, Reading]] = {}

    def _step(self, prev: Snapshot, i: int, rows: tuple[Reading, ...]) -> Snapshot:
        dt = 0 if i == 0 else self.clock[i] - self.clock[i - 1]
        cloud = update_cloud(prev.cloud, dt, rows, random_stream(self.seed, i), self.c)
        variable, _ = gaussian_step(prev.gaussian, dt, rows, self.sigma, self.c)
        nominal, _ = gaussian_step(prev.nominal, 2000 if i else 0, rows, self.sigma, self.c)
        return Snapshot(cloud, variable, nominal)

    def issue(self, arrivals: tuple[Reading, ...]) -> Issued:
        i = self.now + 1
        if i >= len(self.clock):
            raise ValueError("End of experiment")
        cutoff = bisect_left(self.clock, self.clock[i] - 1000 * self.c.history_seconds)
        late = stale = duplicates = 0
        start = i
        additions: dict[int, dict[Gauge, Reading]] = {}
        for row in arrivals:
            if (
                not (0 <= row.tick <= row.received == i)
                or not isinstance(row.gauge, Gauge)
                or not math.isfinite(row.value)
            ):
                raise ValueError("Invalid synthetic reading or arrival tick")
            if row.tick < cutoff or (self.discard_late and row.tick < i):
                stale += 1
                continue
            values = additions.setdefault(row.tick, dict(self.log.get(row.tick, {})))
            if row.gauge in values:
                if values[row.gauge].value != row.value:
                    raise ValueError("Conflicting retransmission")
                duplicates += 1
                continue
            values[row.gauge] = row
            late += int(row.tick < i)
            start = min(start, row.tick)
        # Rewind once per batch. Avoid reapplying any reading in the checkpoint.
        state = self.states[start - 1]
        staged = {}
        for k in range(start, i + 1):
            records = additions.get(k, self.log.get(k, {}))
            rows = tuple(records[g] for g in sorted(records))
            state = self._step(state, k, rows)
            staged[k] = state
        self.states.update(staged)
        self.log.update(additions)
        self.states = {k: v for k, v in self.states.items() if k >= cutoff - 1}
        self.log = {k: v for k, v in self.log.items() if k >= cutoff}
        self.now = i
        return Issued(state, late, i - start, duplicates, stale)
