"""Issue uncertainty before evaluating the reference position."""

from dataclasses import dataclass

import torch

from .calibration import Feedback, calibrate, quantile
from .changepoint import CurrentMonitor
from .config import DEFAULT, GAP, Bench, Profile
from .dynamics import DTYPE
from .experiment import Estimate, estimates
from .simulation import Trial


@dataclass(frozen=True, slots=True)
class Point:
    time: float
    truth: float
    estimate: float
    velocity: float
    sd: float
    raw90: float
    split90: float
    split95: float
    adaptive90: float
    gaussian: float
    nominal: float
    current: float | None
    change: float | None
    alarm: bool
    ess: float
    late: int
    replayed: int
    count: int
    gap: bool
    particles: list[list[float]]
    readings: list[dict[str, str | float]]


def phase_sample(r: Estimate) -> list[list[float]]:
    cloud = r.issued.posterior.cloud
    cdf = cloud.log_w.exp().cumsum(0)
    grid = (torch.arange(64, dtype=DTYPE) + 0.5) / 64
    idx = torch.searchsorted(cdf / cdf[-1], grid)
    return [[round(float(v), 4) for v in pair] for pair in cloud.state[idx, :2].tolist()]


def analyze(trial: Trial, c: Bench = DEFAULT, *, display: bool = False) -> list[Point]:
    calibration = calibrate(trial.profile, c)
    feedback = Feedback(c.aci_rate, c.feedback_delay)
    monitor = CurrentMonitor(c.regime_duration)
    frames = []
    for r in estimates(trial, c):
        i = r.tick
        t = trial.clock[i] / 1000
        gap = trial.profile == Profile.OUTAGE and GAP[0] <= t < GAP[1]
        scores = calibration[i]
        adaptive = feedback.issue(t, scores, r.sd, connected=not gap)
        truth = float(trial.truth[i, 0])
        feedback.record(t, abs(r.mm - truth) > adaptive)
        current = trial.drive[i]
        detection = monitor.update(t, current) if current is not None else None
        arrivals = (
            [
                {
                    "time": trial.clock[p.tick] / 1000,
                    "gauge": p.gauge.value,
                    "value": round(p.value, 5),
                }
                for p in r.batch
            ]
            if display
            else []
        )
        frames.append(
            Point(
                t,
                truth,
                r.mm,
                r.velocity,
                r.sd,
                r.sd * 1.6448536269514722,
                r.sd * quantile(scores, 0.90),
                r.sd * quantile(scores, 0.95),
                adaptive,
                r.gaussian,
                r.nominal,
                current,
                detection.recent if detection else None,
                bool(detection and detection.flag),
                r.issued.posterior.cloud.ess(),
                r.issued.late,
                r.issued.replayed,
                len(r.batch),
                gap,
                phase_sample(r) if display else [],
                arrivals,
            )
        )
    return frames
