"""Test each straight line across the image for a stripe or a gap.

A line stands out if it is darker, or brighter, than both of its sides all along its
length. Grains, pores and layer boundaries do not. The scene shows through a stripe,
which only shifts the brightness, but not through a gap in the scene.
"""

import math
from dataclasses import dataclass
from itertools import pairwise

import cv2
import numpy as np

from .analysis import measure_quantile
from .angles import score_angles
from .constants import EPS, NORMAL_MAD_SCALE
from .geometry import locate_pixels, make_upright, undo_upright

# Distances to both sides in pixels.
WIDTHS = (3, 6, 12)
# Longer than most grains, so that the blocks of a line are independent.
BLOCK_LENGTH = 32
MIN_BLOCKS = 4
# In standard errors. Scenes without stripes rarely get beyond 4.
MIN_LINE_SCORE = 4.5
# How much of the scene beside a line shows in it: 1 for a stripe and 0 for a gap.
MIN_SHOW_THROUGH = 0.5
# The blurred edges of a line, on each side.
LINE_EDGE = 3
MAX_ROUNDS = 4
# The background and the clipping for the angle search.
BACKGROUND_SIGMA = 4.0
CLIP = 2.0
# Flatter lines are more likely layers than stripes.
MAX_ANGLE = math.radians(67.5)


@dataclass(frozen=True)
class StrongLines:
    """The image without its strong stripes, and where the scene has gaps."""

    clean: np.ndarray
    gaps: np.ndarray
    angle: float | None


def remove_strong_lines(values: np.ndarray) -> StrongLines:
    no_gaps = np.zeros(values.shape, bool)
    if min(values.shape) < MIN_BLOCKS * BLOCK_LENGTH:
        return StrongLines(values, no_gaps, None)
    angle = _find_angle(values)
    upright = make_upright(values.astype(np.float32), angle, fill=np.nan)

    stripes = np.zeros((2, upright.shape[1]))
    along = np.linspace(-1, 1, len(upright))[:, None]
    is_gap = np.zeros(upright.shape[1], bool)
    # Each round removes what it finds, because the strongest lines hide the others.
    for _ in range(MAX_ROUNDS):
        found, opened = np.zeros_like(is_gap), np.zeros_like(is_gap)
        for first, last, core, width in _find_lines(upright):
            shows = _measure_show_through(upright, core, width)
            if shows is None:
                continue
            target = found
            if shows < MIN_SHOW_THROUGH:
                target = opened
                first, last = _grow_gap(upright, first, last)
            target[max(first - LINE_EDGE, 0) : last + LINE_EDGE + 1] = True
        found &= ~(is_gap | opened)
        if not (found.any() or opened.any()):
            break
        is_gap |= opened
        upright = _bridge(upright, is_gap)
        mean, change = _measure_stripes(upright, found)
        stripes += mean, change
        upright = upright - (mean + along * change).astype(np.float32)

    gaps = undo_upright(np.broadcast_to(is_gap, upright.shape), angle, values.shape)
    if not stripes.any():
        return StrongLines(values, gaps, None)
    lines, along = locate_pixels(values.shape, angle)
    mean, change = (np.interp(lines, np.arange(len(part)), part) for part in stripes)
    return StrongLines(values - mean - along * change, gaps, angle)


def _bridge(upright: np.ndarray, is_gap: np.ndarray) -> np.ndarray:
    """Replace each gap by a blend of the lines on both sides."""
    if not is_gap.any() or is_gap.all():
        return upright
    cols, kept = np.arange(len(is_gap)), np.flatnonzero(~is_gap)
    after = np.searchsorted(kept, cols[is_gap])
    left = kept[np.maximum(after - 1, 0)]
    right = kept[np.minimum(after, len(kept) - 1)]
    share = (cols[is_gap] - left) / np.maximum(right - left, 1)
    bridged = upright.copy()
    bridged[:, is_gap] = upright[:, left] * (1 - share) + upright[:, right] * share
    return bridged


def fill_gaps(values: np.ndarray, gaps: np.ndarray) -> np.ndarray:
    """Bridge the gaps along the rows."""
    filled = values.copy()
    cols = np.arange(values.shape[1])
    for row in np.flatnonzero(gaps.any(axis=1) & ~gaps.all(axis=1)):
        gap = gaps[row]
        filled[row, gap] = np.interp(cols[gap], cols[~gap], values[row, ~gap])
    return filled


def _find_angle(values: np.ndarray) -> float:
    image = values.astype(np.float32)
    detail = image - cv2.GaussianBlur(image, (0, 0), BACKGROUND_SIGMA)
    limit = CLIP * measure_quantile(np.abs(detail), 0.5) / NORMAL_MAD_SCALE
    angles, scores = score_angles(np.clip(detail, -limit, limit))
    is_steep = np.abs(np.sin(angles)) < math.sin(MAX_ANGLE)
    return float(angles[is_steep][np.argmax(scores[is_steep])])


def _find_lines(upright: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Return the first, last and strongest line of each run, and its width."""
    count = upright.shape[1]
    best, widths = np.zeros(count), np.zeros(count, int)
    for width in WIDTHS:
        left, right = np.zeros(count), np.zeros(count)
        steps = upright[:, width:] - upright[:, :-width]
        score = _score_lines(steps)
        left[width:], right[:-width] = score, -score
        both = np.where(
            left * right > 0, np.sign(left) * np.minimum(abs(left), abs(right)), 0
        )
        # Close to the line, the scene beside it is still the same.
        widths[(widths == 0) & (abs(both) >= MIN_LINE_SCORE)] = width
        best = np.where(abs(both) > abs(best), both, best)
    state = np.where(abs(best) >= MIN_LINE_SCORE, np.sign(best), 0)
    bounds = np.flatnonzero(np.diff(state, prepend=0, append=0))
    runs = []
    for first, end in pairwise(bounds):
        if state[first]:
            core = first + int(np.argmax(abs(best[first:end])))
            runs.append((int(first), int(end) - 1, core, int(widths[core])))
    return runs


def _score_lines(steps: np.ndarray) -> np.ndarray:
    """Return the mean of each column in standard errors, from medians of blocks."""
    blocks = _measure_blocks(steps)
    count = np.isfinite(blocks).sum(axis=0)
    is_long = count >= max(MIN_BLOCKS, len(blocks) / 2)
    score = np.zeros(steps.shape[1])
    if not is_long.any():
        return score
    blocks = blocks[:, is_long]
    offset = np.nanmean(blocks, axis=0)
    # A few blocks can agree by chance, so the other lines tell how much is usual.
    own = _fit_along(blocks)[2]
    usual = np.median(np.abs(offset)) / NORMAL_MAD_SCALE
    score[is_long] = offset / np.maximum(np.maximum(own, usual), 1e-6)
    return score


def _fit_along(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a line to each column, from -1 to 1 along the image.

    Return its value in the middle, its slope and the standard error of the mean.
    """
    is_inside = np.isfinite(blocks)
    count = np.maximum(is_inside.sum(axis=0), 1)
    values = np.where(is_inside, blocks, 0.0)
    ends = np.linspace(-1, 1, len(blocks) + 1)
    along = np.where(is_inside, (ends[1:, None] + ends[:-1, None]) / 2, 0.0)
    offset = np.where(is_inside, along - along.sum(axis=0) / count, 0.0)
    change = (offset * values).sum(axis=0) / np.maximum((offset**2).sum(axis=0), EPS)
    mean = values.sum(axis=0) / count
    # A stripe can fade out, but a dark one does not become bright.
    change = np.clip(change, -abs(mean), abs(mean))
    rest = np.where(is_inside, values - mean - offset * change, 0.0)
    # A few blocks can agree by chance. This is the spread of the t distribution.
    freedom = np.maximum(count - 2, 1)
    error = np.sqrt((rest**2).sum(axis=0) / np.maximum(freedom - 2, 0.5) / count)
    return mean - change * along.sum(axis=0) / count, change, error


def _measure_blocks(steps: np.ndarray) -> np.ndarray:
    """Return the median of each block, or NaN where the line leaves the image."""
    blocks = np.array_split(steps, len(steps) // BLOCK_LENGTH)
    return np.stack([_measure_median(block) for block in blocks])


def _measure_median(block: np.ndarray) -> np.ndarray:
    """Return the same as np.median of the columns, which is slower."""
    ordered = np.sort(block, axis=0)
    median = (ordered[(len(block) - 1) // 2] + ordered[len(block) // 2]) / 2
    # NaN comes last.
    return np.where(np.isnan(ordered[-1]), np.nan, median).astype(block.dtype)


def _grow_gap(upright: np.ndarray, first: int, last: int) -> tuple[int, int]:
    """Extend a gap on both sides up to where the scene shows again."""

    def is_open(line: int, beside: int) -> bool:
        if not 0 <= beside < upright.shape[1]:
            return False
        shows = _measure_slope(upright[:, line], upright[:, beside])
        return shows is not None and shows < MIN_SHOW_THROUGH

    while is_open(first - 1, first - 1 - LINE_EDGE):
        first -= 1
    while is_open(last + 1, last + 1 + LINE_EDGE):
        last += 1
    return first, last


def _measure_show_through(upright: np.ndarray, core: int, width: int) -> float | None:
    sides = (upright[:, core - width] + upright[:, core + width]) / 2
    return _measure_slope(upright[:, core], sides)


def _measure_slope(line: np.ndarray, scene: np.ndarray) -> float | None:
    """Return how much of the scene shows in the line, or None if it is flat."""
    along = np.flatnonzero(np.isfinite(line) & np.isfinite(scene))
    if len(along) < MIN_BLOCKS * BLOCK_LENGTH / 2:
        return None
    # A stripe may change evenly along its length.
    line, scene = (
        part[along] - np.polyval(np.polyfit(along, part[along], 1), along)
        for part in (line, scene)
    )
    contrast = float(scene @ scene)
    # Single precision leaves this much of a flat scene.
    if contrast < len(along) * 1e-10:
        return None
    return float(scene @ line) / contrast


def _measure_stripes(upright: np.ndarray, found: np.ndarray) -> np.ndarray:
    """Return the brightness of the found lines relative to those beside them.

    It may change evenly along the lines, so the result has a mean and a change.
    """
    blocks = _measure_blocks(np.diff(upright, axis=1))
    mean, change, _ = _fit_along(blocks)

    # The median keeps the steps between layers, and leaves out narrow lines.
    reach = WIDTHS[-1]
    level = np.cumsum(np.pad([mean, change], ((0, 0), (1, 0))), axis=1)
    padded = np.pad(level, ((0, 0), (reach, reach)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * reach + 1, axis=1)
    return np.where(found, level - np.median(windows, axis=2), 0.0)
