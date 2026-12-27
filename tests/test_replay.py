from dataclasses import replace

import pytest
import torch

from kinematic_sde.config import DEFAULT, Profile
from kinematic_sde.experiment import estimates
from kinematic_sde.replay import BenchReplay
from kinematic_sde.simulation import Gauge, Reading, simulate


def test_delayed_equals_in_order_even_after_pruning():
    trial = simulate(Profile.DELAY, 29)
    ordered = replace(
        trial, packets=tuple(replace(p, received=p.tick) for p in reversed(trial.packets))
    )
    replay = list(estimates(trial))
    assert sum(x.issued.late for x in replay) > 30
    assert max(x.issued.replayed for x in replay) > 10
    actual = replay[-1].issued.posterior
    expected = list(estimates(ordered))[-1].issued.posterior
    assert torch.equal(actual.cloud.state, expected.cloud.state)
    assert torch.equal(actual.cloud.log_w, expected.cloud.log_w)
    assert torch.equal(actual.gaussian.mean, expected.gaussian.mean)
    assert torch.equal(actual.nominal.cov, expected.nominal.cov)


def test_rewind_both_gauges_one_batch():
    b = BenchReplay((0, 2000, 4500), 1)
    first = b.issue((Reading(0, 0, Gauge.ACCEL, -0.2),))
    old = first.posterior.cloud.state.clone()
    b.issue(())
    issued = b.issue((Reading(0, 2, Gauge.PROBE, 1.8), Reading(1, 2, Gauge.PROBE, 1.2)))
    assert (issued.late, issued.replayed) == (2, 2)
    assert torch.equal(first.posterior.cloud.state, old)
    assert len(b.log[0]) == 2


def test_atomic_duplicates_and_conflicts():
    b = BenchReplay((0, 1900, 3700), 3)
    x = Reading(0, 0, Gauge.PROBE, 2.5)
    assert b.issue((x, x)).duplicates == 1
    with pytest.raises(ValueError, match="Conflicting"):
        b.issue((Reading(1, 1, Gauge.ACCEL, 0.1), replace(x, received=1, value=0.75)))
    assert b.now == 0 and 1 not in b.log
    assert b.issue((replace(x, received=1),)).duplicates == 1


def test_window_boundary():
    b = BenchReplay((0, 2000, 4000, 6000), 5, DEFAULT.model_copy(update={"history_seconds": 4.0}))
    b.issue(())
    b.issue(())
    assert b.issue((Reading(0, 2, Gauge.PROBE, 2.1),)).late == 1
    assert b.issue((Reading(0, 3, Gauge.ACCEL, 0.3),)).stale == 1
    assert min(b.states) == 0 and 0 not in b.log
    with pytest.raises(ValueError):
        b.issue(())


def test_validation():
    with pytest.raises(ValueError):
        BenchReplay((0, 0), 1)
    b = BenchReplay((0, 2000), 3)
    for x in (Reading(1, 0, Gauge.PROBE, 1.0), Reading(0, 0, Gauge.PROBE, float("inf"))):
        with pytest.raises(ValueError):
            b.issue((x,))
    assert b.now == -1


def test_reference_cannot_influence_estimates():
    t = simulate(Profile.NORMAL, 30)
    altered = replace(t, truth=t.truth + 1000, drive=(None,) * len(t.clock))
    assert [x.mm for x in estimates(t)] == [x.mm for x in estimates(altered)]


def test_missing_readings_and_recovery():
    trial = simulate(Profile.OUTAGE, 27)
    trace = list(estimates(trial))
    assert all(not r.batch for r in trace if 100000 <= trial.clock[r.tick] < 190000)
    assert trace[85].sd > trace[49].sd
    assert trace[100].sd < trace[85].sd
    assert all(1 <= r.issued.posterior.cloud.ess() <= DEFAULT.particles + 1e-8 for r in trace)


def test_two_minute_gap():
    b = BenchReplay((0, 120000, 122000), 20)
    b.issue((Reading(0, 0, Gauge.PROBE, 2.4),))
    wide = b.issue(()).posterior.cloud.moments().cov[0, 0]
    narrow = b.issue((Reading(2, 2, Gauge.PROBE, 0.12),)).posterior.cloud.moments().cov[0, 0]
    assert torch.isfinite(wide) and wide > narrow > 0
