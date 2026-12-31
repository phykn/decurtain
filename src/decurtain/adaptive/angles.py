"""Find the angle of faint stripes.

Pixels far apart along the stripes stay alike, while grains, pores and noise do not.
"""

import math

import cv2
import numpy as np

from .detail import (
    BACKGROUND_DIAMETER,
    isolate_faint_detail,
    measure_local_range,
    smooth_between_edges,
)
from .fourier import transform
from .geometry import get_line_length, is_flat_angle, is_level
from .lines import LONGEST_WINDOW
from .strength import estimate_sigma
from .whole_lines import remove_whole_lines

MIN_SEARCH_SIDE = 96
# This leaves out more around edges than the removal, because their traces look like
# stripes.
SEARCH_LIMITS = {"tolerance": 2.0, "edge_width": 7}
# With fewer usable pixels, a few that line up by chance decide the angle.
MIN_USABLE_SHARE = 0.1
# The search compares pixels from this distance up to half of the shorter side.
MIN_DISTANCE = 16
# In robust standard deviations over all angles. Without stripes, the best angle stays
# below about 7 by chance.
MIN_ANGLE_SCORE = 8.0
# Regular arrays line up along several directions, and stripes along one.
RIVAL_ANGLE = np.deg2rad(20.0)
MAX_RIVAL_RATIO = 0.5
# In layers and in long grains side by side, most edges run along one direction.
EDGE_ANGLE = np.deg2rad(10.0)
MAX_PARALLEL_EDGES = 0.5
# Smaller images show the faintest stripes too rarely to measure their angle.
MIN_HALF_SIDE = 256


def find_stripe_angle(values: np.ndarray) -> float | None:
    """Return the angle of faint stripes in radians from vertical, or None.

    Positive angles lean right going down, like the diagonal solver directions.
    """
    if min(values.shape) < MIN_SEARCH_SIDE:
        return None
    detail, usable = isolate_faint_detail(values, **SEARCH_LIMITS)
    if usable.mean() < MIN_USABLE_SHARE:
        return None
    # Along the image border, shading leaves a faint line in the detail.
    margin = BACKGROUND_DIAMETER // 2
    angles, scores = score_angles(detail[margin:-margin, margin:-margin])
    best = int(np.argmax(scores))
    angle = float(angles[best])
    is_elsewhere = np.abs(np.sin(angles - angle)) > np.sin(RIVAL_ANGLE)
    if (
        scores[best] < MIN_ANGLE_SCORE
        or scores[is_elsewhere].max() > MAX_RIVAL_RATIO * scores[best]
    ):
        return None
    if _has_parallel_edges(values, angle):
        # They may be the edges of strong stripes.
        scene = remove_whole_lines(values, values, (angle, angle))
        if is_level(angle) or _has_parallel_edges(scene, angle):
            return None
    return angle


def find_half_angles(
    values: np.ndarray,
    angle: float | None,
) -> tuple[bool, tuple[float, float]] | None:
    """Return how to halve the image and both angles, if one angle does not fit it.

    The halves lie side by side across the stripes, one below the other for flat ones.
    """
    for is_flat in (False, True) if angle is None else (is_flat_angle(angle),):
        # Overlapping halves would mix more angles.
        halves = np.array_split(values, 2, axis=0 if is_flat else 1)
        if min(min(half.shape) for half in halves) < MIN_HALF_SIDE:
            continue
        first = find_stripe_angle(halves[0])
        second = None if first is None else find_stripe_angle(halves[1])
        if first is None or second is None:
            continue
        change = abs(math.sin(first - second))
        if angle is None:
            is_split = change <= math.sin(RIVAL_ANGLE)
        else:
            # The stripes drift this far from the angle halfway between, over half of
            # the longest window.
            length = get_line_length(values.shape, angle)
            is_split = change / 2 * LONGEST_WINDOW / 2 * length > 1
        if is_split:
            return is_flat, (first, second)
    return None


def score_angles(detail: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Score each angle by the products of pixels that lie apart along it."""
    longest = min(detail.shape) // 2
    size = [cv2.getOptimalDFTSize(side + longest) for side in detail.shape]
    spectrum = transform(detail, size)
    power = cv2.mulSpectrums(spectrum, spectrum, 0, conjB=True)
    products = cv2.idft(power, flags=cv2.DFT_SCALE)

    angles, scores = [], []
    # Steep angles step along the rows, and flat ones along the columns.
    for table, (length, breadth), is_flat in (
        (products, detail.shape, False),
        (products.T, detail.shape[::-1], True),
    ):
        slopes = np.linspace(-1.0, 1.0, 4 * longest + 1)
        offsets = np.arange(table.shape[1]) - table.shape[1] // 2
        total, count = np.zeros_like(slopes), np.zeros_like(slopes)
        for distance in range(MIN_DISTANCE, longest):
            shifts = slopes * distance
            total += np.interp(shifts, offsets, np.fft.fftshift(table[distance]))
            count += (length - distance) * (breadth - np.abs(shifts))
        angle = np.arctan(slopes)
        angles.append(np.pi / 2 - angle if is_flat else angle)
        scores.append(total / np.sqrt(count))

    score = np.concatenate(scores)
    score -= np.median(score)
    return np.concatenate(angles), score / estimate_sigma(score)


def _has_parallel_edges(values: np.ndarray, angle: float) -> bool:
    """Tell whether most of the strong edges run along this angle."""
    background, edge_height = smooth_between_edges(values, SEARCH_LIMITS["tolerance"])
    is_edge = measure_local_range(background, 3) > edge_height
    col_slope = cv2.Scharr(background, cv2.CV_32F, 1, 0)[is_edge]
    row_slope = cv2.Scharr(background, cv2.CV_32F, 0, 1)[is_edge]
    slope = np.hypot(row_slope, col_slope)
    across = np.abs(col_slope * math.cos(angle) - row_slope * math.sin(angle))
    is_parallel = across >= math.cos(EDGE_ANGLE) * slope
    return bool(slope[is_parallel].sum() > MAX_PARALLEL_EDGES * slope.sum())
