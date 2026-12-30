from dataclasses import dataclass

import numpy as np
import torch

from .analysis import extract_high_pass, make_analysis_tensor
from .constants import ALL_DIRECTIONS, EPS, MIN_DIRECTION_SCORE
from .directions import (
    make_score_weights,
    make_selection_weights,
    score_directions,
    select_directions,
)
from .profiles import MIN_PROFILE_REPETITION, make_profile, measure_repetition
from .strength import estimate_strength
from .structure import (
    MIN_PROFILE_DISTRIBUTED_PARTICIPATION,
    measure_distributed_repetition,
    measure_profile_distribution,
)


@dataclass(frozen=True)
class AdaptiveParams:
    directions: tuple[int, ...]
    confidence: float
    stripe_evidence: float


def estimate_adaptive_params(
    gray: np.ndarray,
    *,
    fixed_directions: tuple[int, ...] | None = None,
) -> AdaptiveParams:
    analysis = make_analysis_tensor(gray)
    high_pass = extract_high_pass(analysis)
    scores = score_directions(high_pass)
    score_weights = make_score_weights(scores)
    selection_weights = make_selection_weights(scores)
    if fixed_directions is None:
        selected, stripe_weights = _select_repeated_directions(
            analysis,
            high_pass,
            scores,
        )
    else:
        selected = fixed_directions
        stripe_weights = _restrict_weights(selection_weights, selected)
    confidence, stripe_evidence = estimate_strength(
        high_pass=high_pass,
        selected_directions=selected,
        supported_directions=tuple(scores),
        score_weights=score_weights,
        selection_weights=selection_weights,
        stripe_weights=stripe_weights,
    )
    return AdaptiveParams(
        directions=selected,
        confidence=confidence,
        stripe_evidence=stripe_evidence,
    )


def _select_repeated_directions(
    analysis: torch.Tensor,
    high_pass: torch.Tensor,
    scores: dict[int, float],
) -> tuple[tuple[int, ...], np.ndarray]:
    repeated_scores = {}
    for mode, score in scores.items():
        if score <= MIN_DIRECTION_SCORE:
            continue
        profile, _ = make_profile(analysis, mode)
        if (
            measure_profile_distribution(profile)
            < MIN_PROFILE_DISTRIBUTED_PARTICIPATION
        ):
            continue
        repetition = max(
            measure_distributed_repetition(profile),
            measure_repetition(high_pass, mode),
        )
        if repetition >= MIN_PROFILE_REPETITION:
            repeated_scores[mode] = score

    if not repeated_scores:
        return (), np.zeros(len(ALL_DIRECTIONS), dtype=np.float64)

    candidate_weights = make_selection_weights(repeated_scores)
    return select_directions(candidate_weights), candidate_weights


def _restrict_weights(
    weights: np.ndarray,
    directions: tuple[int, ...],
) -> np.ndarray:
    restricted = np.zeros_like(weights)
    if not directions:
        return restricted

    indices = list(directions)
    total = float(weights[indices].sum())
    if total > EPS:
        restricted[indices] = weights[indices] / total
    else:
        restricted[indices] = 1.0 / len(indices)
    return restricted
