"""A vibrating fixture with two gauges and an independent current meter."""

from bisect import bisect_left
from dataclasses import dataclass
from enum import StrEnum
from random import Random

import torch
from torch import Tensor

from .config import DEFAULT, GAP, LOAD_AT, STEPS, Bench, Profile
from .dynamics import DTYPE, INITIAL, INITIAL_SD, advance, drift


class Gauge(StrEnum):
    PROBE = "probe"
    ACCEL = "accelerometer"


@dataclass(frozen=True, slots=True)
class Reading:
    tick: int
    received: int
    gauge: Gauge
    value: float

    @property
    def key(self) -> tuple[int, Gauge]:
        return self.tick, self.gauge


@dataclass(frozen=True)
class Trial:
    profile: Profile
    seed: int
    clock: tuple[int, ...]
    truth: Tensor
    packets: tuple[Reading, ...]
    drive: tuple[float | None, ...]


def simulate(profile: Profile, seed: int, c: Bench = DEFAULT) -> Trial:
    if not 0 <= seed <= 2**31 - 1:
        raise ValueError("Seed out of range")
    schedule = Random(seed * 17 + 1)
    clock = tuple(
        i * 2000 + (0 if i % 5 == 0 else schedule.choice((-400, -200, 0, 200, 400)))
        for i in range(STEPS + 1)
    )
    g = torch.Generator().manual_seed(seed * 17 + 2)
    noise = Random(seed * 17 + 3)
    network = Random(seed * 17 + 4)
    current = Random(seed * 17 + 5)
    z = torch.randn((len(clock), 3), dtype=DTYPE, generator=g)
    x = INITIAL + INITIAL_SD * z[0]
    history = [x]
    packets: list[Reading] = []
    monitor: list[float | None] = []
    h = drift(c)[1]
    for i, ms in enumerate(clock):
        loaded = profile == Profile.LOAD and ms >= LOAD_AT * 1000
        if i:
            origin = torch.tensor(
                [1.65 if loaded and clock[i - 1] >= LOAD_AT * 1000 else 0.0, 0.0, 0.0], dtype=DTYPE
            )
            x = advance(x - origin, ms - clock[i - 1], z[i], c) + origin
            history.append(x)
        silent = profile == Profile.OUTAGE and GAP[0] * 1000 <= ms < GAP[1] * 1000
        amps = current.gauss(1.48 if loaded else 1.0, 0.058)
        monitor.append(None if silent else amps)
        for gauge in Gauge:
            if (gauge == Gauge.PROBE and i % 4 == 3) or (gauge == Gauge.ACCEL and i % 3 == 1):
                continue
            value = (
                float(x[0])
                if gauge == Gauge.PROBE
                else float(h @ x) + (c.omega**2 * 1.65 if loaded else 0.0)
            )
            sd = c.probe_sd if gauge == Gauge.PROBE else c.accelerometer_sd
            noisy = noise.gauss(value, sd * (9 if noise.random() < c.contamination else 1))
            if silent:
                continue
            received = i
            if profile == Profile.DELAY and network.random() < 0.25:
                received = bisect_left(clock, ms + network.randint(10_000, 40_000))
            if profile == Profile.DELAY and 130_000 <= ms < 150_000:
                received = bisect_left(clock, 150_000)
            if received < len(clock):
                packets.append(Reading(i, received, gauge, noisy))
    return Trial(
        profile,
        seed,
        clock,
        torch.stack(history),
        tuple(sorted(packets, key=lambda p: (p.received, p.key))),
        tuple(monitor),
    )
