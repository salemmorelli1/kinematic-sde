"""Collect as-issued estimates without using the reference truth."""

from collections.abc import Iterator
from dataclasses import dataclass

from .config import DEFAULT, Bench
from .replay import BenchReplay, Issued
from .simulation import Reading, Trial


@dataclass(frozen=True)
class Estimate:
    tick: int
    mm: float
    velocity: float
    sd: float
    gaussian: float
    nominal: float
    batch: tuple[Reading, ...]
    issued: Issued


def estimates(
    trial: Trial, c: Bench = DEFAULT, *, discard_late: bool = False
) -> Iterator[Estimate]:
    arrivals: list[list[Reading]] = [[] for _ in trial.clock]
    for packet in trial.packets:
        arrivals[packet.received].append(packet)
    bench = BenchReplay(trial.clock, trial.seed, c, discard_late=discard_late)
    for i, batch in enumerate(arrivals):
        issued = bench.issue(tuple(batch))
        state = issued.posterior
        moment = state.cloud.moments()
        yield Estimate(
            i,
            float(moment.mean[0]),
            float(moment.mean[1]),
            max(0.03, float(moment.cov[0, 0].sqrt())),
            float(state.gaussian.mean[0]),
            float(state.nominal.mean[0]),
            tuple(batch),
            issued,
        )
