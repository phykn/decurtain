"""Find and remove faint stripes at any angle.

A stripe keeps its brightness along its length, while grains, pores and noise do not.
Pixels far apart along the stripes therefore stay alike, and averaging along the
stripes leaves the stripes alone.
"""

import math

import cv2
import numpy as np

from .analysis import measure_quantile
from .constants import EPS, NORMAL_MAD_SCALE
from .parallel import run_parallel
from .pores import fill_narrow_pores
from .strength import estimate_sigma
from .whole_lines import remove_whole_lines

MIN_SEARCH_SIDE = 96
# The background keeps edges higher than this many standard deviations of the detail.
# The search leaves out more around them, because their traces look like stripes.
BACKGROUND_DIAMETER = 15
SEARCH_LIMITS = {"tolerance": 2.0, "edge_width": 7}
REMOVAL_LIMITS = {"tolerance": 3.0, "edge_width": 3}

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

# A long window, relative to the line length, reveals the faintest stripes. A short
# one, in pixels, follows stripes that change from grain to grain.
LONGEST_WINDOW = 0.2
SHORTEST_WINDOW = 16.0
REMOVAL_PASSES = 3
MIN_COVERAGE = 0.3
# Smaller images show the faintest stripes too rarely to measure their angle.
MIN_HALF_SIDE = 256
HALF_OVERLAP = 8
# Share of the last and shortest window in what all windows remove.
MIN_UNEVEN_SHARE = 0.25
# Stripes cross the whole image. This is their strength in the weakest quarter of it,
# relative to the strongest one.
MIN_QUARTER_STRENGTH = 0.1
GAIN_BANDS = 24

# Correlation of the lines on both sides of a row. Without stripes it stays near 0.
MIN_LINE_MATCH = 0.2
# The least rows on each side, and the least lines.
MIN_CONTINUED = 16


def average_faint_stripes(
    values: np.ndarray,
    angle: float | None,
) -> tuple[np.ndarray, float | None, bool]:
    """Return the image without the stripes at this angle, the angle, and if uneven.

    Uneven stripes change from grain to grain, and the averages leave some of them.
    """
    if angle is None:
        return values, None, False
    clean, is_uneven = remove_stripes(values, angle)
    if not is_uneven:
        # The first round leaves up to half of strong stripes.
        clean, _ = remove_stripes(clean, angle)
    strengths = [
        np.std(quarter)
        for half in np.array_split(values - clean, 2)
        for quarter in np.array_split(half, 2, axis=1)
    ]
    if min(strengths) < MIN_QUARTER_STRENGTH * max(strengths):
        return values, None, False
    return clean, angle, is_uneven


def find_stripe_angle(values: np.ndarray) -> float | None:
    """Return the angle of faint stripes in radians from vertical, or None.

    Positive angles lean right going down, like the diagonal solver directions.
    """
    if min(values.shape) < MIN_SEARCH_SIDE:
        return None
    detail, usable = _isolate_faint_detail(values, **SEARCH_LIMITS)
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


def is_level(angle: float) -> bool:
    """Tell whether it is closer to horizontal than to any direction of the solver.

    Strong lines there are more likely layers, or the gaps between them, than stripes.
    """
    return abs(math.sin(angle)) > math.sin(math.radians(67.5))


def find_half_angles(
    values: np.ndarray,
    angle: float | None,
) -> tuple[bool, tuple[float, float]] | None:
    """Return how to halve the image and both angles, if one angle does not fit it.

    The halves lie side by side across the stripes, one below the other for flat ones.
    """
    for is_flat in (False, True) if angle is None else (_is_flat(angle),):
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
            length = _get_line_length(values.shape, angle)
            is_split = change / 2 * LONGEST_WINDOW / 2 * length > 1
        if is_split:
            return is_flat, (first, second)
    return None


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


def _is_flat(angle: float) -> bool:
    return abs(math.sin(angle)) > abs(math.cos(angle))


def _get_line_length(shape: tuple[int, int], angle: float) -> float:
    height, width = shape
    return 1 / max(abs(math.cos(angle)) / height, abs(math.sin(angle)) / width)


def remove_stripes(values: np.ndarray, angle: float) -> tuple[np.ndarray, bool]:
    length = _get_line_length(values.shape, angle)
    clean = values
    for window in np.geomspace(
        LONGEST_WINDOW * length, SHORTEST_WINDOW, REMOVAL_PASSES
    ):
        detail, usable = _isolate_faint_detail(clean, **REMOVAL_LIMITS)
        stripes = _average_along(detail, usable, angle, float(window))
        clean = clean - stripes
    return clean, bool(np.std(stripes) > MIN_UNEVEN_SHARE * np.std(values - clean))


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


def _isolate_faint_detail(
    values: np.ndarray,
    *,
    tolerance: float,
    edge_width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the detail between pores and edges, and the pixels that it covers."""
    filled = fill_narrow_pores(values)
    background, edge_height = _smooth_between_edges(filled, tolerance)
    usable = (filled == values) & (
        _measure_local_range(background, edge_width) <= edge_height
    )
    # Single precision halves the memory of the Fourier transforms.
    detail = (filled - background) * usable
    return detail.astype(np.float32), usable.astype(np.float32)


def _smooth_between_edges(
    values: np.ndarray,
    tolerance: float,
) -> tuple[np.ndarray, float]:
    """Return the smoothed image and the height of the edges that it keeps."""
    image = values.astype(np.float32)
    edge_height = tolerance * _measure_noise(image)
    background = cv2.bilateralFilter(
        image, BACKGROUND_DIAMETER, edge_height, BACKGROUND_DIAMETER / 3
    )
    return background, edge_height


def _measure_noise(image: np.ndarray) -> float:
    detail = np.abs(image - cv2.blur(image, (7, 7)))
    return measure_quantile(detail, 0.5) / NORMAL_MAD_SCALE


def _measure_local_range(values: np.ndarray, size: int) -> np.ndarray:
    kernel = np.ones((size, size), np.uint8)
    return cv2.morphologyEx(values, cv2.MORPH_GRADIENT, kernel)


def score_angles(detail: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Score each angle by the products of pixels that lie apart along it."""
    longest = min(detail.shape) // 2
    size = [cv2.getOptimalDFTSize(side + longest) for side in detail.shape]
    spectrum = _transform(detail, size)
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
    background, edge_height = _smooth_between_edges(values, SEARCH_LIMITS["tolerance"])
    is_edge = _measure_local_range(background, 3) > edge_height
    col_slope = cv2.Scharr(background, cv2.CV_32F, 1, 0)[is_edge]
    row_slope = cv2.Scharr(background, cv2.CV_32F, 0, 1)[is_edge]
    slope = np.hypot(row_slope, col_slope)
    across = np.abs(col_slope * math.cos(angle) - row_slope * math.sin(angle))
    is_parallel = across >= math.cos(EDGE_ANGLE) * slope
    return bool(slope[is_parallel].sum() > MAX_PARALLEL_EDGES * slope.sum())


def _average_along(
    detail: np.ndarray,
    usable: np.ndarray,
    angle: float,
    window: float,
) -> np.ndarray:
    """Average over a window along the stripes, as far as they exceed other detail."""
    height, width = detail.shape
    row_step, col_step = math.cos(angle), math.sin(angle)
    size = [
        cv2.getOptimalDFTSize(side + int(3 * window * abs(step)) + 1)
        for side, step in ((height, row_step), (width, col_step))
    ]
    row_freq = np.fft.fftfreq(size[0]).astype(np.float32)[:, None]
    col_freq = np.fft.rfftfreq(size[1]).astype(np.float32)[None, :]
    along = np.abs(row_freq * row_step + col_freq * col_step) * window
    across = np.abs(col_freq * row_step - row_freq * col_step)
    smoothing = cv2.exp(-2.0 * (np.pi * along) ** 2)
    spectrum = _transform_real(detail, size)

    # Stripes appear only at their exact angle. Noise and scene detail are equally
    # strong just beside it, which tells how much of each stripe width to trust.
    power = spectrum.real**2 + spectrum.imag**2
    bands = np.linspace(0.0, 0.5, GAIN_BANDS + 1)

    def average_power(selected: np.ndarray) -> np.ndarray:
        widths = across[selected]
        total, _ = np.histogram(widths, bands, weights=power[selected])
        count, _ = np.histogram(widths, bands)
        return total / np.maximum(count, 1)

    at_angle = average_power(along < 0.1)
    beside = average_power((along > 0.5) & (along < 1.0))
    gain = np.clip(1.0 - beside / np.maximum(at_angle, EPS**2), 0.0, 1.0)
    centers = (bands[1:] + bands[:-1]) / 2
    weights = smoothing * np.interp(across, centers, gain, left=0.0)

    average, coverage = run_parallel(
        lambda values: np.fft.irfft2(values, size),
        (
            spectrum * weights.astype(np.float32),
            _transform_real(usable, size) * smoothing,
        ),
    )
    crop = np.s_[:height, :width]
    return average[crop] / np.maximum(coverage[crop], MIN_COVERAGE)


def _transform_real(image: np.ndarray, size: list[int]) -> np.ndarray:
    """Return the same as np.fft.rfft2, which is slower."""
    spectrum = _transform(image, size, cv2.DFT_COMPLEX_OUTPUT)
    return spectrum[:, : size[1] // 2 + 1].view(np.complex64)[..., 0]


def _transform(image: np.ndarray, size: list[int], flags: int = 0) -> np.ndarray:
    padded = np.zeros(size, dtype=np.float32)
    padded[: image.shape[0], : image.shape[1]] = image
    return cv2.dft(padded, flags=flags, nonzeroRows=image.shape[0])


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
