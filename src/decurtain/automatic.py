import math
from dataclasses import dataclass, replace

import numpy as np

from .adaptive import estimate_adaptive_params
from .adaptive.constants import PARALLEL_OFFSETS
from .adaptive.line_test import fill_gaps, remove_strong_lines
from .adaptive.lines import find_half_angles, find_stripe_angle, lines_continue
from .adaptive.removal import estimate_stripes, shows_stripes
from .preprocess import find_frame, validate_process_size

# Grains and pores alone rarely reach this.
AUTOMATIC_MIN_STRIPE_EVIDENCE = 0.18
# Angles measured in halves of the image can be further off.
HALF_ANGLE_REACH = 6


@dataclass(frozen=True)
class AutomaticResult:
    """Clean image and the stripes that were removed.

    ``angle`` is the angle of the stripes in degrees from vertical, if they have a single
    one. ``side_angles`` are those in radians on both sides of the image. ``directions``
    lists the solver directions, seen with stripes at any other angle turned upright.
    """

    clean: np.ndarray
    directions: tuple[int, ...]
    angle: float | None
    side_angles: tuple[float, float] | None = None


def automatic_clean(
    gray: np.ndarray,
    *,
    process_size: int | None = None,
    proj: bool,
) -> AutomaticResult:
    process_size_value = validate_process_size(process_size)
    values = _validate_gray(gray)
    if min(values.shape) < 2 or float(np.ptp(values)) < 1e-12:
        return AutomaticResult(
            clean=_clip_or_copy(values, proj),
            directions=(),
            angle=None,
        )

    source = values
    frame = find_frame(values)
    lines = remove_strong_lines(source[frame])
    filled = fill_gaps(lines.clean, lines.gaps)
    angle = find_stripe_angle(filled)
    inner, frame = frame, _extend_frame(source, frame, filled, angle, lines.angle)
    if frame != inner and (angle is not None or lines.angle is not None):
        inner = frame
        lines = remove_strong_lines(source[frame])
        filled = fill_gaps(lines.clean, lines.gaps)
        angle = find_stripe_angle(filled)
    values = values.copy()
    values[inner] = filled
    result = _clean_region(values[frame], angle, process_size_value)
    clean = values.copy()
    clean[frame] = result.clean
    clean[inner] = np.where(lines.gaps, source[inner], clean[inner])
    if lines.angle is not None and not result.directions:
        result = replace(
            result,
            directions=(0,),
            angle=math.degrees(lines.angle),
            side_angles=(lines.angle, lines.angle),
        )
    return replace(result, clean=_clip_or_copy(clean, proj))


def _extend_frame(
    values: np.ndarray,
    frame: tuple[slice, slice],
    inside: np.ndarray,
    angle: float | None,
    strong_angle: float | None,
) -> tuple[slice, slice]:
    """Take in the borders that have the stripes too, such as smooth layers.

    Without an angle, nothing tells a border from the scene, and all is taken in.
    """
    rows, cols = frame
    if values[frame].shape == values.shape:
        return frame
    angles = (angle, angle)
    if angle is None:
        found = find_half_angles(inside)
        if found is not None:
            angles = found
        elif strong_angle is not None:
            angles = (strong_angle, strong_angle)
        else:
            return np.s_[:, :]

    def has_lines(border: np.ndarray, pair: np.ndarray, edge: int) -> bool:
        return shows_stripes(border, angles) or any(
            lines_continue(pair, edge, each)
            for each in {*angles, strong_angle} - {None}
        )

    # Lines from the image run on into the rows above and below it.
    top, bottom, height = rows.start, rows.stop, len(values)
    if has_lines(values[:top, cols], values[: 2 * top, cols], top):
        rows = slice(0, rows.stop)
    start = max(2 * bottom - height, 0)
    if has_lines(values[bottom:, cols], values[start:, cols], bottom - start):
        rows = slice(rows.start, height)
    # The columns beside it have lines of their own.
    middle = (rows.stop - rows.start) // 2
    left, right = values[rows, : cols.start], values[rows, cols.stop :]
    if has_lines(left, left, middle):
        cols = slice(0, cols.stop)
    if has_lines(right, right, middle):
        cols = slice(cols.start, values.shape[1])
    return rows, cols


def _clean_region(
    values: np.ndarray,
    angle: float | None,
    process_size: int | None,
) -> AutomaticResult:
    """Clean along the measured angles, or along the clear directions without any."""
    found = find_half_angles(values) if angle is None else None
    directions: tuple[int, ...] = (0,)
    if found is not None:
        # They were measured in the middle of both halves.
        first, second = found
        spread = (second - first) / 2
        pairs = [(first - spread, second + spread)]
        angle = None
    elif angle is not None:
        pairs = [(angle, angle)]
    else:
        params = estimate_adaptive_params(values)
        if params.stripe_evidence < AUTOMATIC_MIN_STRIPE_EVIDENCE:
            return AutomaticResult(clean=values, directions=(), angle=None)
        directions = params.directions
        pairs = [(_get_mode_angle(mode),) * 2 for mode in directions]
        angle = pairs[0][0]
    clean = values
    for pair in pairs:
        clean = clean - estimate_stripes(
            clean,
            pair,
            reach=HALF_ANGLE_REACH,
            process_size=process_size,
        )
    return AutomaticResult(
        clean=clean,
        directions=directions,
        angle=None if angle is None else math.degrees(angle),
        side_angles=pairs[0],
    )


def _get_mode_angle(mode: int) -> float:
    row_step, col_step = PARALLEL_OFFSETS[mode]
    return math.atan2(col_step, row_step)


def _clip_or_copy(values: np.ndarray, proj: bool) -> np.ndarray:
    return np.clip(values, 0.0, 1.0) if proj else values.copy()


def _validate_gray(gray: np.ndarray) -> np.ndarray:
    try:
        array = np.asarray(gray)
    except (TypeError, ValueError):
        raise TypeError("gray must be a numeric array.") from None
    if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
        raise TypeError("gray must be a numeric array.")
    if array.ndim != 2 or 0 in array.shape:
        raise ValueError("gray must be a non-empty two-dimensional array.")
    values = np.asarray(array, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("gray must contain only finite values.")
    return values
