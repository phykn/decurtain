"""Separate faint detail from the pores and edges around it."""

import cv2
import numpy as np

from .analysis import measure_quantile
from .constants import NORMAL_MAD_SCALE
from .pores import fill_narrow_pores

BACKGROUND_DIAMETER = 15


def isolate_faint_detail(
    values: np.ndarray,
    *,
    tolerance: float,
    edge_width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the detail between pores and edges, and the pixels that it covers.

    Edges are higher than the tolerance, in standard deviations of the detail.
    """
    filled = fill_narrow_pores(values)
    background, edge_height = smooth_between_edges(filled, tolerance)
    usable = (filled == values) & (
        measure_local_range(background, edge_width) <= edge_height
    )
    # Single precision halves the memory of the Fourier transforms.
    detail = (filled - background) * usable
    return detail.astype(np.float32), usable.astype(np.float32)


def smooth_between_edges(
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


def measure_local_range(values: np.ndarray, size: int) -> np.ndarray:
    kernel = np.ones((size, size), np.uint8)
    return cv2.morphologyEx(values, cv2.MORPH_GRADIENT, kernel)
