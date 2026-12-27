import math

import pytest
import torch
from pydantic import ValidationError

from kinematic_sde.config import DEFAULT, Bench
from kinematic_sde.dynamics import DTYPE, INITIAL, advance, euler_maruyama, transition
from kinematic_sde.filtering import (
    gaussian_prior,
    gaussian_step,
    initial,
    random_stream,
    systematic,
)
from kinematic_sde.simulation import Gauge, Reading


@pytest.mark.parametrize("t", [1, 1200, 4000, 90000, 120000])
def test_exact_drive_variance(t):
    f, root = transition(t)
    rate = DEFAULT.relaxation
    assert f[2, 2].item() == pytest.approx(math.exp(-rate * t / 1000))
    assert (root @ root.T)[2, 2].item() == pytest.approx(
        -math.expm1(-2 * rate * t / 1000) / (2 * rate)
    )
    assert torch.all(torch.diag(root) > 0)


def test_transition_semigroup():
    a, x = transition(3200)
    b, y = transition(1750)
    f, z = transition(4950)
    torch.testing.assert_close(f, b @ a)
    torch.testing.assert_close(z @ z.T, b @ x @ x.T @ b.T + y @ y.T)


def test_zero_and_negative_time():
    rng = random_stream(3, 0)
    assert torch.equal(advance(INITIAL, 0, torch.ones(3, dtype=DTYPE)), INITIAL)
    assert torch.equal(euler_maruyama(INITIAL, 0, rng), INITIAL)
    with pytest.raises(ValueError):
        transition(-1)
    with pytest.raises(ValueError):
        euler_maruyama(INITIAL, -1, rng)


def test_euler_maruyama_ou_moments():
    y = euler_maruyama(torch.zeros(15000, 3, dtype=DTYPE), 1.6, random_stream(42, 1))
    expected = (
        (DEFAULT.diffusion**2)
        * (1 - math.exp(-2 * DEFAULT.relaxation * 1.6))
        / (2 * DEFAULT.relaxation)
    )
    assert abs(float(y[:, 2].mean())) < 0.001
    assert float(y[:, 2].var()) == pytest.approx(expected, rel=0.04)


def test_resampling_and_moments():
    cloud = initial(21)
    assert cloud.ess() == pytest.approx(DEFAULT.particles)
    assert torch.equal(systematic(cloud, random_stream(8, 0)), cloud.state)
    assert (torch.linalg.eigvalsh(cloud.moments().cov) > 0).all()


def test_reference_gradient_matches_finite_difference():
    def nll(scale):
        state = gaussian_prior()
        loss = 0.0
        for i, v in enumerate([1.2, -0.5, -1.6, -2.1]):
            state, term = gaussian_step(state, 2000, (Reading(i, i, Gauge.PROBE, v),), scale)
            loss += term
        return loss

    s = torch.tensor(DEFAULT.diffusion, dtype=DTYPE, requires_grad=True)
    nll(s).backward()
    numerical = (nll(s.detach() + 1e-6) - nll(s.detach() - 1e-6)) / 2e-6
    assert abs(float(s.grad)) > 0.001
    torch.testing.assert_close(s.grad, numerical, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "field,value", [("omega", 0), ("diffusion", math.nan), ("particles", -1), ("bogus", 1)]
)
def test_invalid_configuration(field, value):
    with pytest.raises(ValidationError):
        Bench.model_validate({**DEFAULT.model_dump(), field: value})
