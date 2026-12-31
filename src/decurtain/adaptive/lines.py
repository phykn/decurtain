"""Remove faint stripes at a known angle.

A stripe keeps its brightness along its length, while grains, pores and noise do not.
Averaging along the stripes therefore leaves the stripes alone.
"""

import math

import cv2
import numpy as np

from .constants import EPS
from .detail import isolate_faint_detail
from .fourier import transform_real
from .geometry import get_line_length
from .parallel import run_parallel

REMOVAL_LIMITS = {"tolerance": 3.0, "edge_width": 3}
# A long window, relative to the line length, reveals the faintest stripes. A short
# one, in pixels, follows stripes that change from grain to grain.
LONGEST_WINDOW = 0.2
SHORTEST_WINDOW = 16.0
REMOVAL_PASSES = 3
MIN_COVERAGE = 0.3
# Share of the last and shortest window in what all windows remove.
MIN_UNEVEN_SHARE = 0.25
# Stripes cross the whole image. This is their strength in the weakest quarter of it,
# relative to the strongest one.
MIN_QUARTER_STRENGTH = 0.1
GAIN_BANDS = 24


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


def remove_stripes(values: np.ndarray, angle: float) -> tuple[np.ndarray, bool]:
    length = get_line_length(values.shape, angle)
    clean = values
    for window in np.geomspace(
        LONGEST_WINDOW * length, SHORTEST_WINDOW, REMOVAL_PASSES
    ):
        detail, usable = isolate_faint_detail(clean, **REMOVAL_LIMITS)
        stripes = _average_along(detail, usable, angle, float(window))
        clean = clean - stripes
    return clean, bool(np.std(stripes) > MIN_UNEVEN_SHARE * np.std(values - clean))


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
    spectrum = transform_real(detail, size)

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
            transform_real(usable, size) * smoothing,
        ),
    )
    crop = np.s_[:height, :width]
    return average[crop] / np.maximum(coverage[crop], MIN_COVERAGE)
