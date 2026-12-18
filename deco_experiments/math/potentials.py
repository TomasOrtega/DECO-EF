"""Coin-betting prediction maps for online linear losses."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch


def _unit(vector: torch.Tensor, eps: float = 1.0e-12) -> torch.Tensor:
    norm = vector.norm()
    if float(norm.cpu()) <= eps:
        return torch.zeros_like(vector)
    return vector / norm.clamp_min(eps)


def clip_by_norm(vector: torch.Tensor, radius: float) -> torch.Tensor:
    """Project ``vector`` onto the closed Euclidean ball of ``radius``."""

    if radius < 0:
        raise ValueError("radius must be nonnegative")
    norm = vector.norm()
    if float(norm.cpu()) == 0.0 or float(norm.cpu()) <= radius:
        return vector.detach().clone()
    return vector.detach() * (float(radius) / norm.clamp_min(1.0e-12))


def _safe_exp(log_value: torch.Tensor | float, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    value = torch.as_tensor(log_value, dtype=torch.float64, device=device)
    return torch.exp(value).to(dtype=dtype, device=device)


def _radial_prediction_from_log_magnitude(vector: torch.Tensor, log_magnitude: torch.Tensor | float) -> torch.Tensor:
    norm = vector.norm()
    if float(norm.cpu()) <= 1.0e-12:
        return torch.zeros_like(vector)
    magnitude = _safe_exp(log_magnitude, dtype=vector.dtype, device=vector.device)
    return magnitude * vector / norm.clamp_min(1.0e-12)


_HARMONIC_PREFIXES = [(0.0, 0.0)]


def harmonic_number(t: int) -> float:
    if t < 0:
        raise ValueError("t must be nonnegative")
    while len(_HARMONIC_PREFIXES) <= t:
        total, correction = _HARMONIC_PREFIXES[-1]
        increment = 1.0 / len(_HARMONIC_PREFIXES) - correction
        updated = total + increment
        _HARMONIC_PREFIXES.append((updated, (updated - total) - increment))
    return _HARMONIC_PREFIXES[t][0]


def exponential_fraction(reward: torch.Tensor | float, t: int) -> torch.Tensor:
    if t < 1:
        raise ValueError("exponential betting fraction requires t >= 1")
    return torch.tanh(torch.as_tensor(reward, dtype=torch.float64) / float(t))


def exponential_log_potential(reward: torch.Tensor | float, t: int, *, epsilon: float = 1.0) -> torch.Tensor:
    """Orabona--Pal Theorem 9, with F_0(x) = epsilon exp(x^2 / 2)."""
    if t < 0:
        raise ValueError("t must be nonnegative")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    reward_t = torch.as_tensor(reward, dtype=torch.float64)
    return math.log(epsilon) + reward_t.square() / (2.0 * max(t, 1)) - harmonic_number(t) / 2.0


def exponential_potential(reward: torch.Tensor | float, t: int, *, epsilon: float = 1.0) -> torch.Tensor:
    return torch.exp(exponential_log_potential(reward, t, epsilon=epsilon))


def shifted_exponential_fraction(gradient_sum_norm: torch.Tensor | float, t: int) -> torch.Tensor:
    value = torch.as_tensor(gradient_sum_norm, dtype=torch.float64)
    return torch.tanh(value / float(t + 1))


def shifted_exponential_log_potential(
    reward: torch.Tensor | float,
    t: int,
    *,
    epsilon: float = 1.0,
) -> torch.Tensor:
    """Stable log shifted-exponential potential."""

    if t < 0:
        raise ValueError("t must be nonnegative")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    reward_t = torch.as_tensor(reward, dtype=torch.float64)
    return math.log(epsilon) - 0.5 * math.log(t + 1.0) + reward_t.square() / (2.0 * (t + 1.0))


def shifted_exponential_potential(
    reward: torch.Tensor | float,
    t: int,
    *,
    epsilon: float = 1.0,
) -> torch.Tensor:
    return torch.exp(shifted_exponential_log_potential(reward, t, epsilon=epsilon))


def shifted_exponential_prediction(
    gradient_sum: torch.Tensor,
    t: int,
    *,
    radius: float = 1.0,
) -> torch.Tensor:
    """Bounded shifted-exponential surrogate used by low-level tests."""

    fraction = shifted_exponential_fraction(gradient_sum.norm(), t).to(dtype=gradient_sum.dtype, device=gradient_sum.device)
    return -radius * fraction * _unit(gradient_sum)


def log_beta(a: torch.Tensor | float, b: torch.Tensor | float) -> torch.Tensor:
    a_t = torch.as_tensor(a, dtype=torch.float64)
    b_t = torch.as_tensor(b, dtype=torch.float64)
    return torch.lgamma(a_t) + torch.lgamma(b_t) - torch.lgamma(a_t + b_t)


def kt_fraction(
    signed_gradient_sum: torch.Tensor | float,
    t: int,
    *,
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """Scalar KT betting fraction for gradients in [-1, 1]."""

    g = torch.as_tensor(signed_gradient_sum, dtype=torch.float64)
    denom = max(float(t), 1.0)
    return torch.clamp(-g / denom, min=-1.0 + eps, max=1.0 - eps)


def kt_prediction(
    gradient_sum: torch.Tensor,
    t: int,
    *,
    radius: float = 1.0,
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """Bounded vector KT-style surrogate used by low-level tests."""

    norm = gradient_sum.norm()
    if float(norm.cpu()) <= eps:
        return torch.zeros_like(gradient_sum)
    fraction = torch.clamp(norm / max(float(t), 1.0), max=1.0 - eps)
    return -radius * fraction.to(dtype=gradient_sum.dtype, device=gradient_sum.device) * gradient_sum / norm.clamp_min(eps)


def kt_log_potential(reward: torch.Tensor | float, t: int, *, epsilon: float = 1.0) -> torch.Tensor:
    """Stable log-domain KT potential for scalar cumulative reward."""

    if t < 0:
        raise ValueError("t must be nonnegative")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    reward_t = torch.as_tensor(reward, dtype=torch.float64).clamp(min=-float(t), max=float(t))
    heads = (t + reward_t) / 2.0
    tails = (t - reward_t) / 2.0
    return math.log(epsilon) + log_beta(heads + 0.5, tails + 0.5) - log_beta(0.5, 0.5) + t * math.log(2.0)


def kt_potential(reward: torch.Tensor | float, t: int, *, epsilon: float = 1.0) -> torch.Tensor:
    return torch.exp(kt_log_potential(reward, t, epsilon=epsilon))


@dataclass(frozen=True)
class ShiftedExponentialPotential:
    epsilon: float = 1.0

    def log_potential(self, reward: torch.Tensor | float, t: int) -> torch.Tensor:
        return shifted_exponential_log_potential(reward, t, epsilon=self.epsilon)

    def potential(self, reward: torch.Tensor | float, t: int) -> torch.Tensor:
        return shifted_exponential_potential(reward, t, epsilon=self.epsilon)

    def betting_fraction(self, reward: torch.Tensor | float, t: int) -> torch.Tensor:
        return shifted_exponential_fraction(reward, t)

    def bet(self, state: torch.Tensor, t: int) -> torch.Tensor:
        if t <= 0:
            raise ValueError("bet requires t >= 1")
        radius = state.norm()
        fraction = self.betting_fraction(radius, t)
        if float(torch.as_tensor(fraction).cpu()) <= 0.0:
            return torch.zeros_like(state)
        log_magnitude = torch.log(torch.as_tensor(fraction, dtype=torch.float64)) + self.log_potential(radius, t - 1)
        return _radial_prediction_from_log_magnitude(state, log_magnitude)

    def prediction(self, state: torch.Tensor, round_index: int) -> torch.Tensor:
        clipped = clip_by_norm(state, float(round_index))
        return self.bet(clipped, round_index + 1)


@dataclass(frozen=True)
class ExponentialPotential:
    epsilon: float = 1.0

    def log_potential(self, reward: torch.Tensor | float, t: int) -> torch.Tensor:
        return exponential_log_potential(reward, t, epsilon=self.epsilon)

    def potential(self, reward: torch.Tensor | float, t: int) -> torch.Tensor:
        return exponential_potential(reward, t, epsilon=self.epsilon)

    def betting_fraction(self, reward: torch.Tensor | float, t: int) -> torch.Tensor:
        return exponential_fraction(reward, t)

    def bet(self, state: torch.Tensor, t: int) -> torch.Tensor:
        if t < 1:
            raise ValueError("bet requires t >= 1")
        radius = state.norm()
        fraction = self.betting_fraction(radius, t)
        if float(fraction.cpu()) <= 0.0:
            return torch.zeros_like(state)
        log_magnitude = torch.log(fraction) + self.log_potential(radius, t - 1)
        return _radial_prediction_from_log_magnitude(state, log_magnitude)

    def prediction(self, state: torch.Tensor, round_index: int) -> torch.Tensor:
        return self.bet(clip_by_norm(state, float(round_index)), round_index + 1)


@dataclass(frozen=True)
class KTPotential:
    epsilon: float = 1.0

    def log_potential(self, reward: torch.Tensor | float, t: int) -> torch.Tensor:
        return kt_log_potential(reward, t, epsilon=self.epsilon)

    def potential(self, reward: torch.Tensor | float, t: int) -> torch.Tensor:
        return kt_potential(reward, t, epsilon=self.epsilon)

    def betting_fraction(self, reward: torch.Tensor | float, t: int) -> torch.Tensor:
        if t <= 0:
            raise ValueError("KT betting fraction requires t >= 1")
        value = torch.as_tensor(reward, dtype=torch.float64)
        return torch.clamp(value / float(t), min=-1.0, max=1.0)

    def bet(self, state: torch.Tensor, t: int) -> torch.Tensor:
        if t <= 0:
            raise ValueError("bet requires t >= 1")
        radius = state.norm()
        fraction = self.betting_fraction(radius, t)
        if float(torch.as_tensor(fraction).cpu()) <= 0.0:
            return torch.zeros_like(state)
        log_magnitude = torch.log(torch.as_tensor(fraction, dtype=torch.float64)) + self.log_potential(radius, t - 1)
        return _radial_prediction_from_log_magnitude(state, log_magnitude)

    def prediction(self, state: torch.Tensor, round_index: int) -> torch.Tensor:
        clipped = clip_by_norm(state, float(round_index))
        return self.bet(clipped, round_index + 1)


@dataclass(frozen=True)
class Potential:
    name: str = "exponential"
    epsilon: float = 1.0
    radius: float | None = None
    max_prediction_norm: float | None = None
    clip_query: bool = True

    def predict(self, gradient_sum: torch.Tensor, t: int) -> torch.Tensor:
        reward_state = -gradient_sum
        name = self.name.lower().replace("-", "_")
        if name == "exponential":
            potential = ExponentialPotential(self.epsilon)
            prediction = potential.prediction(reward_state, t) if self.clip_query else potential.bet(reward_state, t + 1)
        elif name in {"shifted_exp", "shifted_exponential", "exp"}:
            potential = ShiftedExponentialPotential(self.epsilon)
            prediction = potential.prediction(reward_state, t) if self.clip_query else potential.bet(reward_state, t + 1)
        elif name in {"kt", "krichevsky_trofimov"}:
            if not self.clip_query:
                raise ValueError("KT requires query clipping")
            prediction = KTPotential(self.epsilon).prediction(reward_state, t)
        else:
            raise ValueError(f"unknown potential {self.name!r}")
        if self.radius is not None:
            prediction = clip_by_norm(prediction, float(self.radius))
        if self.max_prediction_norm is not None:
            prediction = clip_by_norm(prediction, float(self.max_prediction_norm))
        return prediction

    def predict_coordinatewise(self, gradient_sum: torch.Tensor, t: int) -> torch.Tensor:
        """Coordinate-wise scalar coin-betting prediction for gradients in [-1, 1]."""

        multiplier = self.epsilon if self.radius is None else float(self.radius)
        name = self.name.lower().replace("-", "_")
        if name == "exponential":
            return torch.stack([self.predict(value.reshape(1), t)[0] for value in gradient_sum.reshape(-1)]).reshape_as(gradient_sum)
        if name in {"shifted_exp", "shifted_exponential", "exp"}:
            return -multiplier * torch.tanh(gradient_sum / float(t + 1))
        if name in {"kt", "krichevsky_trofimov"}:
            scale = max(float(t), 1.0)
            return -multiplier * torch.clamp(gradient_sum / scale, min=-1.0 + 1.0e-12, max=1.0 - 1.0e-12)
        raise ValueError(f"unknown potential {self.name!r}")


def make_potential(config: dict[str, Any] | None = None) -> Potential:
    config = dict(config or {})
    radius = config.get("radius")
    max_prediction_norm = config.get("max_prediction_norm", config.get("max_norm"))
    return Potential(
        name=str(config.get("name", config.get("kind", "exponential"))),
        epsilon=float(config.get("epsilon", config.get("endowment", 1.0))),
        radius=None if radius is None else float(radius),
        max_prediction_norm=None if max_prediction_norm is None else float(max_prediction_norm),
        clip_query=bool(config.get("clip_query", True)),
    )
