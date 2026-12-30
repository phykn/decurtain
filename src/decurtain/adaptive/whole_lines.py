"""Remove stripes of any width and depth that run from edge to edge.

The typical step from one line to the next leaves out the edges of grains and pores,
so the sum of these steps is the brightness of the stripes alone. The lines may fan
out: their slope changes evenly from the left to the right side.
"""

import cv2
import numpy as np

from .analysis import measure_quantile
from .constants import EPS, NORMAL_MAD_SCALE

# Along shorter lines, a few pores in a row look like a stripe.
MIN_LINE_LENGTH = 640
# Relative to the line length. Wider stripes are taken for shading.
WIDEST_STRIPE = 0.1
WIDTH_BANDS = 12
# In robust standard deviations. Larger steps are edges of the scene.
MAX_STEP = 2.0
# Lines at these angles to the stripes show what the scene alone adds up to.
SIDE_ANGLES = np.deg2rad([-30.0, -20.0, 20.0, 30.0])
# Fine stripes make a step at nearly every line, and layers only at their boundaries.
# This is the median step, relative to the largest one at the side angles.
MIN_MEDIAN_STEP = 1.8
LINE_STRIDE = 4
MIN_BORDER = 16
# Grains show through a stripe, but not through a gap between layers. This is the
# contrast along a line, relative to the typical one, and the reach of the gap's edges.
MIN_LINE_CONTRAST = 0.25
GAP_EDGE = 5
# Reduction of the image, step in degrees and number of steps to each side.
FIT_STAGES = ((4, 1.0, 2), (4, 0.5, 1), (2, 0.25, 1), (1, 0.12, 1), (1, 0.06, 1))
FIT_ROUNDS = 3


def remove_whole_lines(
    values: np.ndarray,
    clean: np.ndarray,
    angles: tuple[float, float],
) -> np.ndarray:
    """Remove from the clean image what is left of the stripes in the original one.

    The angles are those on the left and on the right side.
    """
    if abs(np.sin(angles).mean()) > np.sin(np.pi / 4):
        flipped = (np.pi / 2 - angles[0], np.pi / 2 - angles[1])
        return remove_whole_lines(values.T, clean.T, flipped).T
    if len(values) < MIN_LINE_LENGTH:
        return clean
    left, right = _fit_angles(values, angles)
    if not _have_fine_stripes(_get_steps(values, 1), left, right):
        return clean
    clean = clean - _estimate_stripes(clean, left, right)
    # Stripes also change along their length, or end inside the image.
    return clean - _estimate_by_parts(clean, left, right)


def _estimate_by_parts(values: np.ndarray, left: float, right: float) -> np.ndarray:
    """Estimate the stripes in overlapping halves of the lines, and blend them."""
    height, width = values.shape
    size = height // 2
    fade = np.minimum(np.arange(size) + 1, np.arange(size)[::-1] + 1)[:, None]
    total, weight = np.zeros_like(values), np.zeros((height, 1))
    _, slope, change, _ = _get_geometry(values.shape, left, right)
    for start in (0, (height - size) // 2, height - size):
        part = np.s_[start : start + size]
        # The slopes on both sides, in the middle row of this part.
        row = start + (size - height) / 2
        lines = (np.array([0, width]) - row * slope) / (1 + row * change)
        angles = np.arctan(slope + change * lines)
        total[part] += fade * _estimate_stripes(values[part], *angles)
        weight[part] += fade
    return total / weight


def _estimate_stripes(values: np.ndarray, left: float, right: float) -> np.ndarray:
    steps = _get_steps(values, 1)
    widest = WIDEST_STRIPE * len(values)
    is_gap = _find_gaps(values, left, right)
    power, spectrum, band, size = _measure_lines(steps, left, right, widest, is_gap)
    scene = np.max(
        [
            _measure_lines(steps, left + side, right + side, widest)[0]
            for side in SIDE_ANGLES
        ],
        axis=0,
    )
    gain = np.clip(1.0 - scene / np.maximum(power, EPS**2), 0.0, 1.0)
    stripes = np.fft.irfft(spectrum * gain[band], size)

    rows, slope, change, margin = _get_geometry(values.shape, left, right)
    lines = (np.arange(values.shape[1]) - rows * slope) / (1 + rows * change)
    return np.interp(lines + margin, np.arange(size), stripes)


def has_fine_stripes(values: np.ndarray, angles: tuple[float, float]) -> bool:
    """Tell whether most lines at about these angles differ from the next one."""
    if min(values.shape) < MIN_BORDER:
        return False
    if abs(np.sin(angles).mean()) > np.sin(np.pi / 4):
        return has_fine_stripes(
            values.T, (np.pi / 2 - angles[0], np.pi / 2 - angles[1])
        )
    return _have_fine_stripes(_get_steps(values, 1), *_fit_angles(values, angles))


def _have_fine_stripes(steps: np.ndarray, left: float, right: float) -> bool:
    def measure(side: float) -> float:
        followed = _follow_lines(steps, left + side, right + side, LINE_STRIDE)
        typical, is_long = _measure_steps(followed)
        return float(np.median(np.abs(typical[is_long])))

    return measure(0.0) > MIN_MEDIAN_STEP * max(map(measure, SIDE_ANGLES))


def _fit_angles(
    values: np.ndarray,
    angles: tuple[float, float],
) -> tuple[float, float]:
    """Return the angles at which the steps between the lines are the strongest."""
    best = angles
    for reduction, stride, reach in FIT_STAGES:
        steps = _get_steps(values, reduction)
        limit = MAX_STEP * measure_quantile(np.abs(steps), 0.5) / NORMAL_MAD_SCALE
        steps = np.clip(steps, -limit, limit)
        offsets = np.deg2rad(stride) * np.arange(-reach, reach + 1)
        for _ in range(FIT_ROUNDS):
            trials = [(best[0] + i, best[1] + j) for i in offsets for j in offsets]
            scores = [
                np.sum(np.nan_to_num(_follow_lines(steps, *trial)).mean(axis=0) ** 2)
                for trial in trials
            ]
            last, best = best, trials[int(np.argmax(scores))]
            if best == last:
                break
    return best


def _get_steps(values: np.ndarray, reduction: int) -> np.ndarray:
    image = values.astype(np.float32)
    if reduction == 1:
        image = cv2.GaussianBlur(image, (0, 0), 1.0)
    else:
        size = (image.shape[1] // reduction, image.shape[0] // reduction)
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return np.diff(image, axis=1)


def _get_geometry(
    shape: tuple[int, int],
    left: float,
    right: float,
) -> tuple[np.ndarray, float, float, int]:
    """Return the rows from the middle, the slope of the first line, and its change.

    A line is numbered by its column in the middle row. The margin counts those that
    pass outside of the image there.
    """
    height, width = shape
    rows = (np.arange(height) - (height - 1) / 2)[:, None]
    slopes = np.tan([left, right])
    margin = int(np.ceil(height / 2 * np.abs(slopes).max()))
    return rows, float(slopes[0]), float(slopes[1] - slopes[0]) / width, margin


def _follow_lines(
    steps: np.ndarray,
    left: float,
    right: float,
    stride: int = 1,
) -> np.ndarray:
    """Return the steps with one line in each column, and NaN outside of the image."""
    height, width = steps.shape
    shape = (height, width + 1)
    rows, slope, change, margin = _get_geometry(shape, left, right)
    lines = np.arange(-margin, width + 1 + margin, stride)
    cols = np.rint(lines + rows * (slope + change * lines)).astype(np.int32)
    followed = np.take_along_axis(steps, np.clip(cols, 0, width - 1), axis=1)
    followed[(cols < 0) | (cols >= width)] = np.nan
    return followed


def _find_gaps(values: np.ndarray, left: float, right: float) -> np.ndarray:
    """Tell for each step between two lines whether it is in or beside a gap."""
    followed = _follow_lines(values[:, :-1].astype(np.float32), left, right)
    contrast = np.full(followed.shape[1], np.inf, np.float32)
    is_inside = np.isfinite(followed).any(axis=0)
    inside = followed[:, is_inside]
    contrast[is_inside] = np.nanmedian(
        np.abs(inside - np.nanmedian(inside, axis=0)), axis=0
    )
    is_flat = contrast < MIN_LINE_CONTRAST * np.median(contrast[is_inside])
    kernel = np.ones((1, 2 * GAP_EDGE + 1), np.uint8)
    return cv2.dilate(is_flat[None].astype(np.uint8), kernel)[0] > 0


def _measure_steps(followed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the typical step at each line, and which lines are long enough."""
    lengths = np.isfinite(followed).sum(axis=0)
    ordered = np.sort(followed, axis=0)
    cols = np.arange(followed.shape[1])
    middle = np.maximum(lengths - 1, 0) // 2
    typical = (ordered[middle, cols] + ordered[lengths // 2, cols]) / 2
    rest = followed - typical
    limit = MAX_STEP * np.nanmedian(np.abs(rest)) / NORMAL_MAD_SCALE
    is_near = np.abs(rest) <= limit
    typical += np.where(is_near, rest, 0.0).sum(axis=0) / np.maximum(
        is_near.sum(axis=0), 1
    )
    # The lines across the corners are too short to tell.
    return typical, lengths >= lengths.max() / 4


def _measure_lines(
    steps: np.ndarray,
    left: float,
    right: float,
    widest: float,
    is_gap: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return the power by stripe width, the spectrum, the width of each part of it,
    and the number of lines."""
    typical, is_usable = _measure_steps(_follow_lines(steps, left, right))
    if is_gap is not None:
        is_usable &= ~is_gap
    # A constant step is shading.
    typical = np.where(is_usable, typical - np.median(typical[is_usable]), 0.0)

    level = np.concatenate(([0.0], np.cumsum(typical, dtype=np.float64)))
    level -= cv2.GaussianBlur(
        level[None], (0, 0), widest, borderType=cv2.BORDER_REFLECT
    )[0]
    spectrum = np.fft.rfft(level)
    edges = np.geomspace(0.25 / widest, 0.5, WIDTH_BANDS + 1)[1:-1]
    band = np.digitize(np.fft.rfftfreq(level.size), edges)
    total = np.bincount(band, np.abs(spectrum) ** 2 / level.size, WIDTH_BANDS)
    count = np.bincount(band, minlength=WIDTH_BANDS)
    return total / np.maximum(count, 1), spectrum, band, level.size
