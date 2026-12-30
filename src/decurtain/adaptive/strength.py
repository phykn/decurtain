import math
from dataclasses import dataclass

import numpy as np
import torch

from .analysis import measure_quantile
from .constants import EPS, NORMAL_MAD_SCALE
from .profiles import project


@dataclass(frozen=True)
class _StripeStats:
    mode: int
    amplitude: float
    coherence: float


def estimate_strength(
    *,
    high_pass: torch.Tensor,
    selected_directions: tuple[int, ...],
    supported_directions: tuple[int, ...],
    score_weights: np.ndarray,
    selection_weights: np.ndarray,
    stripe_weights: np.ndarray,
) -> tuple[float, float]:
    """Return the confidence, and the evidence, which also counts how strong they are."""
    supported_indices = list(supported_directions)
    supported_scores = score_weights[supported_indices]
    supported_selection = selection_weights[supported_indices]
    score_strength = _measure_concentration(supported_scores)
    selection_strength = _measure_concentration(supported_selection)
    ambiguity = _measure_entropy(supported_scores)
    direction_confidence = math.sqrt(score_strength * selection_strength) * (
        1 - ambiguity
    )
    stripe_stats = _make_stripe_stats(
        high_pass=high_pass,
        selected_directions=selected_directions,
    )
    stripe_coherence = _average_stats(
        [stats.coherence for stats in stripe_stats], stripe_stats, stripe_weights
    )
    confidence = math.sqrt(direction_confidence * stripe_coherence)
    stripe_amplitude = _average_stats(
        [stats.amplitude for stats in stripe_stats],
        stripe_stats,
        stripe_weights,
    )
    high_pass_amplitude = float(high_pass.abs().mean().item())
    relative_amplitude = stripe_amplitude / (high_pass_amplitude + EPS)
    return confidence, confidence * relative_amplitude


def _make_stripe_stats(
    *,
    high_pass: torch.Tensor,
    selected_directions: tuple[int, ...],
) -> list[_StripeStats]:
    stats = []
    for mode in selected_directions:
        stripe_img = project(high_pass, mode)
        stripe_amp = float(stripe_img.abs().mean().item())
        residual_amp = float((high_pass - stripe_img).abs().mean().item())
        coherence = stripe_amp / (stripe_amp + residual_amp + EPS)
        stats.append(
            _StripeStats(
                mode=mode,
                amplitude=stripe_amp,
                coherence=coherence,
            )
        )
    return stats


def estimate_sigma(values: np.ndarray) -> float:
    if values.size == 0:
        return EPS

    centered = values - measure_quantile(values, 0.5)
    mad = measure_quantile(np.abs(centered), 0.5)
    if mad > EPS:
        return mad / NORMAL_MAD_SCALE

    std = float(np.std(values))
    if std > EPS:
        return std
    return EPS


def _measure_concentration(weights: np.ndarray) -> float:
    if len(weights) <= 1:
        return 1.0
    uniform_power = 1.0 / len(weights)
    power = float(np.sum(weights * weights))
    return min(1.0, max(0.0, (power - uniform_power) / (1.0 - uniform_power)))


def _measure_entropy(weights: np.ndarray) -> float:
    positive = weights[weights > 0.0]
    if positive.size <= 1:
        return 0.0
    entropy = -float(np.sum(positive * np.log(positive)))
    return min(1.0, max(0.0, entropy / math.log(len(weights))))


def _average_stats(
    values: list[float],
    stripe_stats: list[_StripeStats],
    selection_weights: np.ndarray,
) -> float:
    if not values:
        return 0.0
    weights = np.array(
        [selection_weights[stats.mode] for stats in stripe_stats], dtype=np.float64
    )
    total_weight = float(weights.sum())
    if total_weight <= EPS:
        return float(np.mean(values))
    return float(np.sum(weights * np.array(values, dtype=np.float64)) / total_weight)
