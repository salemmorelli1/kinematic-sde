import math

import pytest
import torch

from kinematic_sde.benchmark import study
from kinematic_sde.calibration import Feedback, quantile
from kinematic_sde.changepoint import CurrentMonitor
from kinematic_sde.config import CAL_SEEDS, TEST_SEEDS


def test_corrected_order_statistic():
    scores = tuple(range(1, 40))
    assert quantile(scores, 0.9) == 36 and quantile(scores, 0.95) == 38
    assert math.isinf(quantile((1, 2, 3), 0.9))
    with pytest.raises(ValueError):
        quantile(scores, 1.0)


def test_feedback_delay():
    f = Feedback(0.012, 10.0)
    scores = tuple(range(1, 40))
    assert f.issue(0, scores, 1.0, connected=True) == 36
    f.record(0, True)
    assert f.issue(9.9, scores, 1.0, connected=True) == 36
    assert f.issue(10, scores, 1.0, connected=False) == 36
    assert f.issue(14, scores, 1.0, connected=True) > 36
    assert f.alpha == pytest.approx(0.0892)
    assert not f.pending


def test_separate_trials():
    assert not set(TEST_SEEDS) & set(CAL_SEEDS)
    with pytest.raises(ValueError):
        study(CAL_SEEDS)


def test_detector_is_data_dependent_and_normalized():
    meter = CurrentMonitor(140, 20)
    for i in range(120):
        change = meter.update(i * 2, 1 + 0.04 * math.sin(i))
        assert not change.flag
    assert change.run > 110
    assert len(meter.logp) <= 20
    assert float(torch.logsumexp(meter.logp, 0)) == pytest.approx(0.0, abs=1e-12)
    assert meter.update(240.1, 1.54).flag
    with pytest.raises(ValueError):
        meter.update(240.1, 1.54)
