import math

import pytest
import torch

from deco_experiments.math import potentials
from deco_experiments.runners.online import legacy_deco_predictions


def test_default_prediction_uses_theorem9_and_correct_round_index():
    gradient = torch.tensor([0.6, 0.8], dtype=torch.float64)
    expected = -gradient * (2.0 * math.exp(0.25 - 0.75) * math.tanh(1 / 3))
    actual = potentials.Potential(epsilon=2.0).predict(gradient, 2)
    torch.testing.assert_close(actual, expected, rtol=1e-14, atol=1e-14)
    assert potentials.make_potential().name == "exponential"


@pytest.mark.parametrize("t", [0, 1, 2, 37, 512, 4096])
def test_exponential_potential_matches_harmonic_formula(t):
    reward = torch.tensor([-0.7, 0.0, 0.7], dtype=torch.float64)
    harmonic = math.fsum(1 / k for k in range(1, t + 1))
    expected = math.log(0.3) + reward.square() / (2 * max(t, 1)) - harmonic / 2
    actual = potentials.exponential_log_potential(reward, t, epsilon=0.3)
    torch.testing.assert_close(actual, expected, rtol=1e-14, atol=1e-14)


def test_exponential_fraction_is_derived_from_same_round_potential():
    x, t = 1.7, 4
    high = potentials.exponential_potential(x + 1, t)
    low = potentials.exponential_potential(x - 1, t)
    fraction = potentials.exponential_fraction(x, t)
    assert float(fraction) == pytest.approx(float((high - low) / (high + low)), rel=1e-14)
    assert float(fraction) == pytest.approx(math.tanh(x / t), rel=1e-14)


def test_exponential_initialization_clipping_and_unclipped_query():
    potential = potentials.ExponentialPotential(epsilon=3.0)
    assert float(potential.potential(0.0, 0)) == pytest.approx(3.0)
    zero = torch.zeros(2, dtype=torch.float64)
    assert torch.equal(potential.prediction(zero, 0), zero)
    initial_query = torch.tensor([0.5, 0.0], dtype=torch.float64)
    initial_bet = potentials.Potential(clip_query=False).predict(initial_query, 0)
    torch.testing.assert_close(initial_bet, torch.tensor([-math.exp(0.125) * math.tanh(0.5), 0.0], dtype=torch.float64))
    gradient = torch.tensor([3.0, 4.0], dtype=torch.float64)
    clipped = potentials.Potential().predict(gradient, 2)
    boundary = potentials.Potential().predict(gradient * 0.4, 2)
    torch.testing.assert_close(clipped, boundary)
    unclipped = potentials.Potential(clip_query=False).predict(gradient, 2)
    expected_norm = math.exp(25 / 4 - 0.75) * math.tanh(5 / 3)
    assert float(unclipped.norm()) == pytest.approx(expected_norm, rel=1e-14)
    assert float(unclipped.norm()) > float(clipped.norm())


@pytest.mark.parametrize("t", [1, 2, 5, 50])
def test_exponential_one_step_wealth_dominates_next_potential(t):
    states = torch.linspace(-(t - 1), t - 1, 17, dtype=torch.float64)
    outcomes = torch.linspace(-1, 1, 19, dtype=torch.float64)
    for state in states:
        wealth = potentials.exponential_potential(state, t - 1)
        bet = potentials.exponential_fraction(state, t)
        bound = wealth * (1 + outcomes * bet)
        next_potential = potentials.exponential_potential(state + outcomes, t)
        assert torch.all(next_potential <= bound * (1 + 2e-14))


def test_shifted_exponential_archive_behavior_is_preserved():
    gradient = torch.tensor([0.6, 0.8], dtype=torch.float64)
    expected = -gradient * (math.exp(1 / 6) / math.sqrt(3) * math.tanh(1 / 4))
    for name in ("shifted_exp", "shifted_exponential", "exp"):
        torch.testing.assert_close(potentials.Potential(name=name).predict(gradient, 2), expected)


def test_exponential_rejects_invalid_parameters():
    with pytest.raises(ValueError, match="nonnegative"):
        potentials.exponential_log_potential(0.0, -1)
    with pytest.raises(ValueError, match="positive"):
        potentials.exponential_log_potential(0.0, 1, epsilon=0)
    with pytest.raises(ValueError, match="t >= 1"):
        potentials.exponential_fraction(0.0, 0)


@pytest.mark.parametrize("version", ["i", "ii"])
def test_legacy_runner_exponential_uses_next_round_after_observations(version):
    rewards = torch.tensor([[0.6, 0.8]], dtype=torch.float64)
    wealth = torch.tensor([2.0], dtype=torch.float64)
    prediction = legacy_deco_predictions(rewards, wealth, 2, potential=potentials.Potential(), version=version)
    if version == "i":
        expected = 2.0 * torch.tanh(rewards / 3)
    else:
        expected = rewards * (math.exp(0.25 - 0.75) * math.tanh(1 / 3))
    torch.testing.assert_close(prediction, expected, rtol=1e-14, atol=1e-14)
