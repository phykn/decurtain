"""Estimate stripes that change along the lines, for example from grain to grain.

This is the fit of whole lines with a value for each pixel. The stripes may change along
a line, a little at each pixel or a lot at a few of them. Each round solves a weighted
least squares problem, and steps at the edges of the scene or of the stripes lose their
weight in the next round.
"""

import math

import torch

from .constants import NORMAL_MAD_SCALE
from .profile_fit import measure_noise

# Rows averaged into one, which costs little detail along the stripes.
ROWS = 2
# Distances between the compared lines in pixels.
DISTANCES = (1, 2, 4)
ROUNDS = 12
SOLVER_STEPS = 8
# Usual change of a stripe from one row to the next, in noise levels. Larger changes
# count less and less, because stripes also end.
CHANGE = 0.17
CHANGE_REACH = 0.7
# Pulls stripes without any evidence to 0.
SHRINKAGE = 1e-2
# Stripes keep their steps over this distance along the lines, and so does the scene
# at the side angles, given as shifts per row. The excess is due to stripes.
CHECK_ROWS = 4
SIDE_SHIFTS = (-1.0, -0.5, 0.5, 1.0)
# In standard errors of steps without any stripes. Below this, the fit adds more error
# than it removes.
MIN_STRIPE_SCORE = 6.0


def fit_local_stripes(
    upright: torch.Tensor, without_pores: torch.Tensor, group: int = ROWS
) -> torch.Tensor | None:
    """Return the stripes at each pixel, or None if the scene hides them.

    Each group of rows is averaged into one. Pores along the stripes would pass for
    stripes, so they do not count for the decision.
    """
    if len(upright) < 2 * group * CHECK_ROWS or upright.shape[1] <= max(DISTANCES):
        return None
    rows = _average_rows(upright, group)
    noise = measure_noise(rows)
    if score_stripes(_average_rows(without_pores, group), noise) < MIN_STRIPE_SCORE:
        return None
    # The groups are centered between their first and last row.
    return torch.nn.functional.interpolate(
        _fit(rows, noise)[None, None],
        size=tuple(upright.shape),
        mode="bilinear",
        align_corners=False,
    )[0, 0]


def has_stripes(upright: torch.Tensor) -> bool:
    if len(upright) < 2 * ROWS * CHECK_ROWS or upright.shape[1] < 2:
        return False
    rows = _average_rows(upright, ROWS)
    return score_stripes(rows, measure_noise(rows)) >= MIN_STRIPE_SCORE


def _average_rows(upright: torch.Tensor, group: int) -> torch.Tensor:
    height, width = upright.shape
    return upright[: height // group * group].reshape(-1, group, width).mean(dim=1)


def score_stripes(rows: torch.Tensor, noise: float) -> float:
    """Tell how much more the steps are kept along the lines than at other angles."""
    limit = 2 * math.sqrt(2) * noise
    steps = (rows[:, 1:] - rows[:, :-1]).clamp_(-limit, limit).nan_to_num_(nan=0.0)
    width = steps.shape[1]

    def measure(shift: int) -> float:
        below = steps[CHECK_ROWS:, max(shift, 0) : width + min(shift, 0)]
        above = steps[:-CHECK_ROWS, max(-shift, 0) : width - max(shift, 0)]
        return float((below * above).mean())

    power = float(steps.square().mean())
    if power == 0.0:
        return 0.0
    scene = max(measure(round(shift * CHECK_ROWS)) for shift in SIDE_SHIFTS)
    return (measure(0) - scene) / power * math.sqrt(steps.numel())


def _fit(rows: torch.Tensor, noise: float) -> torch.Tensor:
    is_inside = rows.isfinite()
    values = torch.where(is_inside, rows, 0.0)
    steps = [values[:, reach:] - values[:, :-reach] for reach in DISTANCES]
    inside = [is_inside[:, reach:] & is_inside[:, :-reach] for reach in DISTANCES]
    typical = steps[0][inside[0]].abs().median()
    # Start with a reach that takes in the steps of the stripes, and end at the noise.
    last = math.sqrt(2) * noise
    first = max(last, 2 * float(typical) / NORMAL_MAD_SCALE)

    precision = 1 / (2 * noise**2 * len(DISTANCES))
    change = CHANGE * noise
    stripes = torch.zeros_like(values)
    for number in range(ROUNDS):
        progress = min(1.0, number / (0.6 * ROUNDS))
        scale = first * (last / first) ** progress
        across = []
        for reach, step, valid in zip(DISTANCES, steps, inside):
            rest = step - (stripes[:, reach:] - stripes[:, :-reach])
            weight = rest.square_().mul_(-0.5 / scale**2).exp_()
            across.append(weight.mul_(precision).mul_(valid))
        drift = (stripes[1:] - stripes[:-1]).div_(CHANGE_REACH * change)
        along = drift.square_().add_(1).square_().reciprocal_().div_(change**2)
        stripes = _solve(stripes, steps, across, along, SHRINKAGE / noise**2)
    return stripes


def _solve(
    stripes: torch.Tensor,
    steps: list[torch.Tensor],
    across: list[torch.Tensor],
    along: torch.Tensor,
    shrinkage: float,
) -> torch.Tensor:
    """Improve the stripes by conjugate gradients with a diagonal preconditioner."""

    def apply(x: torch.Tensor) -> torch.Tensor:
        result = shrinkage * x
        for reach, weight in zip(DISTANCES, across):
            pull = (x[:, reach:] - x[:, :-reach]).mul_(weight)
            result[:, reach:] += pull
            result[:, :-reach] -= pull
        pull = (x[1:] - x[:-1]).mul_(along)
        result[1:] += pull
        result[:-1] -= pull
        return result

    rest = -apply(stripes)
    diagonal = torch.full_like(stripes, shrinkage)
    for reach, step, weight in zip(DISTANCES, steps, across):
        pull = weight * step
        rest[:, reach:] += pull
        rest[:, :-reach] -= pull
        diagonal[:, reach:] += weight
        diagonal[:, :-reach] += weight
    diagonal[1:] += along
    diagonal[:-1] += along

    stripes = stripes.clone()
    scaled = rest / diagonal
    direction = scaled.clone()
    size = float((rest * scaled).sum())
    for _ in range(SOLVER_STEPS):
        if size <= 0:
            break
        change = apply(direction)
        length = size / float((direction * change).sum())
        stripes.add_(direction, alpha=length)
        rest.add_(change, alpha=-length)
        torch.div(rest, diagonal, out=scaled)
        last, size = size, float((rest * scaled).sum())
        direction.mul_(size / last).add_(scaled)
    return stripes
