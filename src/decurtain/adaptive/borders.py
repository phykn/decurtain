"""Tell whether the stripes run on into the borders of the image."""

import cv2
import numpy as np

from .angles import find_half_angles
from .geometry import is_level, locate_pixels
from .whole_lines import has_fine_stripes

# Correlation of the lines on both sides of a row. Without stripes it stays near 0.
MIN_LINE_MATCH = 0.2
# The least rows on each side, and the least lines.
MIN_CONTINUED = 16


def extend_frame(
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
        found = find_half_angles(inside, angle)
        if found is not None:
            angles = found[1]
        elif strong_angle is not None:
            angles = (strong_angle, strong_angle)
        else:
            return np.s_[:, :]

    def has_stripes(border: np.ndarray, pair: np.ndarray, edge: int) -> bool:
        return has_fine_stripes(border, angles) or any(
            lines_continue(pair, edge, each)
            for each in {*angles, strong_angle} - {None}
        )

    # Lines from the image run on into the rows above and below it.
    top, bottom, height = rows.start, rows.stop, len(values)
    if has_stripes(values[:top, cols], values[: 2 * top, cols], top):
        rows = slice(0, rows.stop)
    start = max(2 * bottom - height, 0)
    if has_stripes(values[bottom:, cols], values[start:, cols], bottom - start):
        rows = slice(rows.start, height)
    # The columns beside it have lines of their own.
    middle = (rows.stop - rows.start) // 2
    left, right = values[rows, : cols.start], values[rows, cols.stop :]
    if has_stripes(left, left, middle):
        cols = slice(0, cols.stop)
    if has_stripes(right, right, middle):
        cols = slice(cols.start, values.shape[1])
    return rows, cols


def lines_continue(values: np.ndarray, edge: int, angle: float) -> bool:
    """Tell whether the lines above a row are the same as those below it."""
    if min(edge, len(values) - edge, values.shape[1]) < MIN_CONTINUED:
        return False
    if is_level(angle):
        return False
    lines, _ = locate_pixels(values.shape, angle)
    lines = np.round(lines).astype(int)
    lines -= lines.min()
    detail = values - cv2.GaussianBlur(values, (0, 0), sigmaX=4.0, sigmaY=0.01)
    size = int(lines.max()) + 1
    profiles, are_long = [], np.ones(size, bool)
    for part in (np.s_[:edge], np.s_[edge:]):
        count = np.bincount(lines[part].ravel(), minlength=size)
        total = np.bincount(lines[part].ravel(), detail[part].ravel(), size)
        profiles.append(total / np.maximum(count, 1))
        are_long &= count >= count.max() / 2
    above, below = (part[are_long] for part in profiles)
    if len(above) < MIN_CONTINUED or not (np.ptp(above) and np.ptp(below)):
        return False
    # Values show a few strong lines, and ranks show faint lines between dark pores.
    ranks = [np.argsort(np.argsort(part)) for part in (above, below)]
    match = max(np.corrcoef(above, below)[0, 1], np.corrcoef(ranks)[0, 1])
    return bool(match > MIN_LINE_MATCH)
