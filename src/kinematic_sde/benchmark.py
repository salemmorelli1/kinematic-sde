"""Reproduce the paired holdout study."""

import argparse
import json
import math
from collections.abc import Sequence
from statistics import fmean, stdev

from .analysis import Point, analyze
from .config import CAL_SEEDS, DEFAULT, LOAD_AT, TEST_SEEDS, Profile
from .experiment import estimates
from .simulation import simulate


def measure(points: Sequence[Point]) -> dict[str, float]:
    def rmse(key: str) -> float:
        return math.sqrt(fmean((float(getattr(p, key)) - p.truth) ** 2 for p in points))

    metrics = {
        "rmse": rmse("estimate"),
        "variable_kf": rmse("gaussian"),
        "fixed_kf": rmse("nominal"),
        "nees": fmean(((p.estimate - p.truth) / p.sd) ** 2 for p in points),
        "late": float(sum(p.late for p in points)),
        "replayed": float(sum(p.replayed for p in points)),
        "alerts": float(sum(p.alarm for p in points)),
    }
    for key in ("raw90", "split90", "adaptive90", "split95"):
        metrics[key] = fmean(abs(p.estimate - p.truth) <= float(getattr(p, key)) for p in points)
        metrics[key + "_width"] = 2 * fmean(float(getattr(p, key)) for p in points)
    return metrics


def summarize(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    result = {}
    for column in rows[0]:
        values = [row[column] for row in rows]
        result[column] = {
            "mean": round(fmean(values), 6),
            "se": round(stdev(values) / math.sqrt(len(rows)), 6),
        }
    return result


def study(seeds: range = TEST_SEEDS) -> dict[str, object]:
    if len(seeds) < 2 or set(seeds) & set(CAL_SEEDS):
        raise ValueError("Require two or more evaluation runs outside calibration")
    report = {}
    for profile in Profile:
        rows = []
        gaps = []
        for seed in seeds:
            trial = simulate(profile, seed)
            points = analyze(trial)
            row = measure(points)
            if profile == Profile.OUTAGE:
                gaps.append(measure([p for p in points if p.gap]))
            if profile == Profile.DELAY:
                discarded = estimates(trial, discard_late=True)
                baseline = math.sqrt(
                    fmean((r.mm - float(trial.truth[r.tick, 0])) ** 2 for r in discarded)
                )
                row.update(drop_rmse=baseline, paired_gain=baseline - row["rmse"])
            if profile == Profile.LOAD:
                row["within_10s"] = float(
                    any(p.alarm and LOAD_AT <= p.time <= LOAD_AT + 10 for p in points)
                )
                row["early_alert"] = float(any(p.alarm and p.time < LOAD_AT for p in points))
            rows.append(row)
        report[profile.value] = summarize(rows)
        if gaps:
            report["gap_only"] = summarize(gaps)
    return {
        "trials": len(seeds),
        "calibration_runs": len(CAL_SEEDS),
        "seed_first": seeds[0],
        "seed_last": seeds[-1],
        "particles": DEFAULT.particles,
        "results": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=len(TEST_SEEDS), choices=range(2, 51))
    args = parser.parse_args()
    print(json.dumps(study(TEST_SEEDS[: args.trials]), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
