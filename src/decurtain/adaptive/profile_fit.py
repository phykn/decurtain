"""Estimate stripes that keep their brightness along the whole lines.

Next to an edge of the scene, the step from one line to another is large, and elsewhere
it is the step of the stripes. The most common step between two lines is therefore
that of the stripes alone. Steps over several distances together give the brightness of
each line.

Two halves of the rows are fitted apart. Stripes are what both have in common, and
that share of the fit is kept for each stripe width.
"""

import math
from collections.abc import Sequence

import cv2
import numpy as np
import torch

from .constants import NORMAL_MAD_SCALE

# Relative to the range of the image.
MIN_NOISE = 1e-3
# Distances between the compared lines in pixels.
DISTANCES = (1, 2, 3, 4, 6)
# Reach of the most common step in noise levels, narrowed down in rounds.
REACHES = (2.0, 1.5, 1.0, 0.7, 0.7)
# The first rounds only need some of the rows.
SAMPLE_ROWS = 128
# Shorter lines, relative to the longest ones, are too short to tell.
MIN_LENGTH = 0.25
# The rows alternate between both fits in this many groups.
ROW_GROUPS = 4
WIDTH_BANDS = 10
# In shorter windows, single pores and grains look like stripes.
MIN_WINDOW = 256
# Relative to the usual step between lines.
MAX_STEP = 4.0
# Wider stripes, relative to their length, are taken for shading.
WIDEST_STRIPE = 0.064
MIN_WIDEST = 12.0


def measure_noise(upright: torch.Tensor) -> float:
    """Return the spread of the steps along the lines, which stripes do not have."""
    steps = (upright[1:] - upright[:-1]).abs().reshape(-1)
    steps = steps[:: max(1, steps.numel() // 2**18)]
    steps = steps[steps.isfinite()]
    if steps.numel() == 0:
        return MIN_NOISE
    # Images without noise still have rounding.
    return max(float(steps.median()) / NORMAL_MAD_SCALE, MIN_NOISE)


def fit_stripes(
    upright: torch.Tensor, noise: float, *, keeps_lines: bool = False
) -> torch.Tensor:
    """Return the stripes along the whole lines, then what is left in halves of them."""
    whole = _fit_windows(upright, len(upright), noise, keeps_lines)
    if len(upright) < 2 * MIN_WINDOW:
        return whole
    return whole + _fit_windows(upright - whole, len(upright) // 2, noise, keeps_lines)


def _fit_windows(
    upright: torch.Tensor, length: int, noise: float, keeps_lines: bool
) -> torch.Tensor:
    """Fit overlapping windows of this length, and fade from one to the next."""
    height, width = upright.shape
    starts = sorted({0, (height - length) // 2, height - length})
    groups = torch.arange(length) * ROW_GROUPS // length % 2
    fits = [
        _fit_profile(
            upright[start : start + length][groups == half], noise, keeps_lines
        )
        for half in (0, 1)
        for start in starts
    ]
    widest = max(MIN_WIDEST, WIDEST_STRIPE * length)
    fine = np.stack(fits)
    for _ in range(2):
        # The second round takes what the first one leaves of ramps and waves.
        fine = fine - cv2.GaussianBlur(
            fine,
            (0, 0),
            sigmaX=widest,
            sigmaY=0.01,
            borderType=cv2.BORDER_REFLECT,
        )
    first, second = np.split(np.fft.rfft(fine, axis=1), 2)
    mean = (first + second) / 2
    gain = _measure_common_share(first, second, mean, width, widest)
    profiles = np.fft.irfft(mean * gain, width, axis=1).astype(np.float32)

    fade = torch.minimum(torch.arange(length), torch.arange(length).flip(0)) + 1.0
    total, weight = torch.zeros(height, width), torch.zeros(height, 1)
    for start, profile in zip(starts, torch.from_numpy(profiles)):
        part = slice(start, start + length)
        total[part] += fade[:, None] * profile
        weight[part] += fade[:, None]
    return total / weight


def _measure_common_share(
    first: np.ndarray,
    second: np.ndarray,
    mean: np.ndarray,
    width: int,
    widest: float,
) -> np.ndarray:
    """Return the share of the power that both fits agree on, for each frequency."""
    edges = np.geomspace(0.25 / widest, 0.5, WIDTH_BANDS + 1)[1:-1]
    band = np.digitize(np.fft.rfftfreq(width), edges)
    common = np.bincount(band, (first * second.conj()).real.sum(axis=0), WIDTH_BANDS)
    total = np.bincount(band, (np.abs(mean) ** 2).sum(axis=0), WIDTH_BANDS)
    share = np.divide(common, total, out=np.zeros(WIDTH_BANDS), where=total > 0)
    return np.clip(share, 0.0, 1.0)[band]


def _fit_profile(rows: torch.Tensor, noise: float, keeps_lines: bool) -> np.ndarray:
    """Return the brightness of each line, up to a constant."""
    width = rows.shape[1]
    distances = [distance for distance in DISTANCES if distance < width]
    steps, weights = zip(
        *(_find_common_step(rows, distance, noise) for distance in distances)
    )
    # A step across the edge of a layer says nothing about the stripes.
    edges = np.pad(np.cumsum(_find_layer_edges(steps, keeps_lines)), (1, 0))
    weights = [
        np.where(edges[distance:] > edges[:-distance], 0.0, weight)
        for distance, weight in zip(distances, weights)
    ]
    levels = _add_up_steps(width, distances, steps, weights)
    # Lines are about as bright as the others, which holds back uncertain ones.
    fine = levels - cv2.GaussianBlur(levels[None], (0, 0), MIN_WIDEST)[0]
    variance = float(np.mean(fine**2))
    if variance == 0.0:
        return levels
    return _add_up_steps(width, distances, steps, weights, 1 / variance)


def _find_common_step(
    rows: torch.Tensor,
    distance: int,
    noise: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the most common step to the line at this distance, and its weight."""
    steps = rows[:, distance:] - rows[:, :-distance]
    is_inside = steps.isfinite()
    count = is_inside.sum(dim=0)
    # Far outside of any reach.
    steps.masked_fill_(~is_inside, math.inf)
    sample = steps[:: max(1, len(steps) // SAMPLE_ROWS)]
    ranks = (sample.isfinite().sum(dim=0) - 1).clamp_(min=0) // 2
    common = sample.sort(dim=0).values.gather(0, ranks[None])[0]
    common = torch.where(common.isfinite(), common, 0.0)
    for number, reach in enumerate(REACHES):
        # Full rows only for the last two rounds.
        part = steps if number >= len(REACHES) - 2 else sample
        rest = part - common
        share = torch.exp(rest.square() / (-2 * (reach * noise) ** 2))
        rest = torch.where(part.isfinite(), rest, 0.0)
        total = share.sum(dim=0).clamp_(min=1e-6)
        common = common + (share * rest).sum(dim=0) / total
    # The spread of the steps in reach tells how far to trust their mean.
    error = (share * rest).square().sum(dim=0) / total**2
    error += 0.05 * noise**2 / total.clamp(min=1.0)
    is_long = count >= MIN_LENGTH * len(rows)
    return common.numpy(), torch.where(is_long, 1 / error, 0.0).numpy()


def _find_layer_edges(steps: Sequence[np.ndarray], keeps_lines: bool) -> np.ndarray:
    """Return between which lines the brightness makes a step of the scene.

    It is far larger than usual. Next to each other, many lines within a wide stripe
    have no step at all, so the usual one is that at the best distance. After a single
    strong stripe, the brightness returns, and after the edge of a layer it does not.
    """
    usual = max(float(np.median(np.abs(step))) for step in steps) / NORMAL_MAD_SCALE
    is_edge, *_, is_far = (np.abs(step) > MAX_STEP * usual for step in steps)
    if not keeps_lines:
        reach = len(is_edge) - len(is_far) + 1
        padded = np.pad(is_far, reach - 1, constant_values=True)
        windows = np.lib.stride_tricks.sliding_window_view(padded, reach)
        is_edge = is_edge & windows.all(axis=1)
    return is_edge


def _add_up_steps(
    width: int,
    distances: list[int],
    steps: Sequence[np.ndarray],
    weights: Sequence[np.ndarray],
    prior: float = 0.0,
) -> np.ndarray:
    """Return the line levels that fit all steps best, by block elimination."""
    size = max(distances)
    count = -(-width // size)
    # Each block of lines only depends on itself and the next one.
    system = np.zeros((count * size, 2 * size + 1))
    target = np.zeros(count * size)
    lines = np.arange(width)
    for distance, step, weight in zip(distances, steps, weights):
        first, second = lines[:-distance], lines[distance:]
        weight = weight.astype(np.float64)
        system[first, 0] += weight
        system[second, 0] += weight
        system[first, distance] -= weight
        target[second] += weight * step
        target[first] -= weight * step
    # Keeps lines without any steps at 0.
    system[:, 0] += prior + 1e-4 * np.mean(system[:, 0]) + 1e-12

    row, col = np.indices((size, size))
    starts = np.arange(count)[:, None, None] * size
    upper = np.where(col >= row, system[starts + row, np.maximum(col - row, 0)], 0.0)
    diagonal = upper + np.triu(upper, 1).transpose(0, 2, 1)
    after = np.where(col <= row, system[starts + row, size + col - row], 0.0)

    levels = target.reshape(count, size, 1)
    for block in range(1, count):
        before = after[block - 1]
        solved = np.linalg.solve(
            diagonal[block - 1], np.hstack((before, levels[block - 1]))
        )
        diagonal[block] -= before.T @ solved[:, :-1]
        levels[block] -= before.T @ solved[:, -1:]
    levels[-1] = np.linalg.solve(diagonal[-1], levels[-1])
    for block in range(count - 2, -1, -1):
        rest = levels[block] - after[block] @ levels[block + 1]
        levels[block] = np.linalg.solve(diagonal[block], rest)
    return levels.reshape(-1)[:width]
