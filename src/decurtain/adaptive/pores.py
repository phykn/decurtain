import cv2
import numpy as np
import torch

from .profiles import project_quantile
from .strength import estimate_sigma

# Dark gaps narrower than this are pores, which are easily mistaken for dark stripes.
PORE_WIDTH = 13
MIN_PORE_DEPTH = 3.0
PORE_MARGIN = 1
# A stripe runs along at least this share of its line, and a pore ends before that.
MIN_STRIPE_COVERAGE = 0.85


def fill_narrow_pores(
    values: np.ndarray,
    stripe_directions: tuple[int, ...] = (),
) -> np.ndarray:
    """Raise narrow dark gaps to the level around them and keep all other pixels.

    A gap is deeper than MIN_PORE_DEPTH robust standard deviations. Darkness shared by
    a whole line in one of the stripe directions belongs to a stripe.
    """
    smooth = cv2.GaussianBlur(np.asarray(values, dtype=np.float32), (0, 0), 1.0)
    surroundings = cv2.morphologyEx(
        smooth,
        cv2.MORPH_CLOSE,
        _make_disk(PORE_WIDTH),
        borderType=cv2.BORDER_REPLICATE,
    )
    depth = surroundings - smooth
    level = np.full_like(depth, np.median(depth))
    for mode in stripe_directions:
        line_level = project_quantile(
            torch.as_tensor(depth), mode, 1 - MIN_STRIPE_COVERAGE
        ).numpy()
        level = np.maximum(level, line_level)
    excess = depth - level
    pores = excess > MIN_PORE_DEPTH * estimate_sigma(excess)
    pores = cv2.dilate(pores.astype(np.uint8), _make_disk(2 * PORE_MARGIN + 1))
    return np.where(pores > 0, surroundings - level, values)


def _make_disk(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
