"""Estimate the stripes at known angles.

The angles are those on the left and on the right side of the image.
"""

import numpy as np

from .constants import ALL_DIRECTIONS
from .local_fit import ROWS, fit_local_stripes, has_stripes
from .pores import fill_narrow_pores
from .profile_fit import fit_stripes, measure_noise
from .upright import Fan, fit_angles, is_flat, is_level, transpose_angles

# Both fits need two rows, and layers show over more than one line.
MIN_SIDE = 4
# Smaller images do not show how the angle changes from side to side.
MIN_FAN_SIDE = 512
# Single pores make up much of a line in images between these sides. In smaller ones,
# they are as long as the lines themselves.
PORE_SIDES = (128, 512)
# Relative to the mean step. It is about 0.85 for random stripes.
MIN_MEDIAN_STEP = 0.7


def estimate_stripes(
    values: np.ndarray,
    angles: tuple[float, float],
    *,
    reach: int = 2,
    process_size: int | None = None,
) -> np.ndarray:
    """Return the stripes along the whole lines, and those that change along them.

    The reach tells how far off the angles can be. The process size bounds the rows for
    the second kind.
    """
    if min(values.shape) < MIN_SIDE:
        return np.zeros(values.shape)
    # Strong lines there are more likely layers.
    keeps_lines = any(map(is_level, angles))
    is_transposed = is_flat(angles)
    if is_transposed:
        values, angles = values.T, transpose_angles(angles)
    if min(values.shape) >= MIN_FAN_SIDE:
        angles = fit_angles(values, angles, reach)
    fan = Fan.from_angles(values.shape, angles)
    upright = fan.make_upright(values)
    pores = fill_narrow_pores(values, ALL_DIRECTIONS) != values
    without_pores = fan.make_upright(np.where(pores, np.nan, values))

    smallest, largest = PORE_SIDES
    has_pores = min(values.shape) > smallest and len(values) < largest
    stripes = fit_stripes(
        without_pores if has_pores else upright,
        measure_noise(upright),
        keeps_lines=keeps_lines,
    )
    # Between a few strong stripes, the image keeps its brightness.
    middle = stripes[len(stripes) // 2].sort().values
    quarter = len(middle) // 4
    stripes -= middle[quarter : len(middle) - quarter].mean()
    group = ROWS
    if process_size is not None:
        group = max(ROWS, -(-len(values) // process_size))
    local = fit_local_stripes(
        (without_pores if keeps_lines else upright) - stripes,
        without_pores - stripes,
        group,
    )
    if local is not None:
        stripes = stripes + local
    estimate = fan.undo(stripes).astype(np.float64)
    return estimate.T if is_transposed else estimate


def estimate_fine_stripes(values: np.ndarray, angle: float) -> np.ndarray | None:
    """Return the stripes along the whole lines, or None if they may be layers.

    Fine stripes make a step at nearly every line, and layers only at their edges.
    """
    angles = (angle, angle)
    if is_flat(angles):
        stripes = estimate_fine_stripes(values.T, transpose_angles(angles)[0])
        return None if stripes is None else stripes.T
    if min(values.shape) >= MIN_FAN_SIDE:
        angles = fit_angles(values, angles)
    fan = Fan.from_angles(values.shape, angles)
    upright = fan.make_upright(values)
    stripes = fit_stripes(upright, measure_noise(upright))
    steps = stripes[len(stripes) // 2].diff().abs()
    if float(steps.median()) <= MIN_MEDIAN_STEP * float(steps.mean()):
        return None
    return fan.undo(stripes)


def shows_stripes(values: np.ndarray, angles: tuple[float, float]) -> bool:
    if is_flat(angles):
        return shows_stripes(values.T, transpose_angles(angles))
    if min(values.shape) < 2:
        return False
    return has_stripes(Fan.from_angles(values.shape, angles).make_upright(values))
