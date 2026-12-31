"""Turn stripes upright, and split and join images across them."""

import math

import numpy as np

# The halves of an image share one part in this many.
HALF_OVERLAP = 8


def is_level(angle: float) -> bool:
    """Tell whether it is closer to horizontal than to any direction of the solver.

    Strong lines there are more likely layers, or the gaps between them, than stripes.
    """
    return abs(math.sin(angle)) > math.sin(math.radians(67.5))


def is_flat_angle(angle: float) -> bool:
    return abs(math.sin(angle)) > abs(math.cos(angle))


def get_line_length(shape: tuple[int, int], angle: float) -> float:
    height, width = shape
    return 1 / max(abs(math.cos(angle)) / height, abs(math.sin(angle)) / width)


def split_image(values: np.ndarray, is_flat: bool) -> list[np.ndarray]:
    """Return the left and right halves, or the upper and lower ones, with overlap."""
    size = values.shape[0 if is_flat else 1]
    reach = (size + size // HALF_OVERLAP) // 2
    if is_flat:
        return [values[:reach], values[-reach:]]
    return [values[:, :reach], values[:, -reach:]]


def join_halves(
    halves: list[np.ndarray],
    shape: tuple[int, int],
    is_flat: bool,
) -> np.ndarray:
    """Join the halves, and fade from one to the other where they overlap."""
    if is_flat:
        return join_halves([half.T for half in halves], shape[::-1], False).T
    first, second = halves
    overlap = first.shape[1] + second.shape[1] - shape[1]
    fade = (np.arange(overlap) + 0.5) / overlap
    middle = first[:, -overlap:] * (1 - fade) + second[:, :overlap] * fade
    return np.hstack((first[:, :-overlap], middle, second[:, overlap:]))


def make_upright(
    values: np.ndarray,
    angle: float,
    fill: float | None = None,
) -> np.ndarray:
    """Shift the rows by whole pixels until the stripes stand upright.

    Stripes flatter than 45 degrees need shifted columns, which become the rows. The
    corners outside of the image repeat its edge, or have the given value.
    """
    is_flat, shifts = _get_row_shifts(values.shape, angle)
    image = values.T if is_flat else values
    width = image.shape[1]
    cols = np.arange(width + shifts.max()) - shifts
    upright = np.take_along_axis(image, np.clip(cols, 0, width - 1), axis=1)
    if fill is not None:
        upright[(cols < 0) | (cols >= width)] = fill
    return upright


def undo_upright(
    upright: np.ndarray,
    angle: float,
    shape: tuple[int, int],
) -> np.ndarray:
    is_flat, shifts = _get_row_shifts(shape, angle)
    cols = np.arange(shape[0] if is_flat else shape[1]) + shifts
    image = np.take_along_axis(upright, cols, axis=1)
    return image.T if is_flat else image


def locate_pixels(
    shape: tuple[int, int],
    angle: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the column of each pixel in the upright image, before rounding, and its
    place along the line from -1 to 1."""
    is_flat, offsets = _get_row_offsets(shape, angle)
    cols = np.arange(shape[0] if is_flat else shape[1])
    lines = cols + (np.rint(offsets).max() - offsets)[:, None]
    along = np.broadcast_to(np.linspace(-1, 1, len(lines))[:, None], lines.shape)
    return (lines.T, along.T) if is_flat else (lines, along)


def _get_row_shifts(shape: tuple[int, int], angle: float) -> tuple[bool, np.ndarray]:
    is_flat, offsets = _get_row_offsets(shape, angle)
    offsets = np.rint(offsets).astype(int)
    return is_flat, (offsets.max() - offsets)[:, None]


def _get_row_offsets(shape: tuple[int, int], angle: float) -> tuple[bool, np.ndarray]:
    row_step, col_step = math.cos(angle), math.sin(angle)
    is_flat = abs(col_step) > abs(row_step)
    slope = row_step / col_step if is_flat else col_step / row_step
    return is_flat, np.arange(shape[1] if is_flat else shape[0]) * slope
