import cv2
import numpy as np

from .analysis import measure_quantile
from .profiles import make_line_index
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
    typical = measure_quantile(depth, 0.5)
    level = np.full_like(depth, typical)
    for mode in stripe_directions:
        level = np.maximum(level, _get_stripe_level(depth, typical, mode))
    excess = depth - level
    pores = excess > MIN_PORE_DEPTH * estimate_sigma(excess)
    pores = cv2.dilate(pores.astype(np.uint8), _make_disk(2 * PORE_MARGIN + 1))
    return np.where(pores > 0, surroundings - level, values)


def _get_stripe_level(depth: np.ndarray, typical: float, mode: int) -> np.ndarray:
    """Return the depth that a stripe has along its line, and elsewhere the typical one."""
    lines, line_count = make_line_index(depth.shape, mode)
    lines = lines.numpy()
    lengths = np.bincount(lines.reshape(-1))
    ranks = ((lengths - 1) * (1 - MIN_STRIPE_COVERAGE)).astype(int)
    shallow = np.bincount(lines[depth <= typical], minlength=line_count)
    stripes = np.flatnonzero(shallow <= ranks)
    level = np.full(line_count, typical)
    if stripes.size:
        # Only these lines need sorting, which takes most of the time.
        on_stripe = np.isin(np.arange(line_count), stripes)[lines]
        line, value = lines[on_stripe], depth[on_stripe]
        value = value[np.lexsort((value, line))]
        starts = np.cumsum(lengths[stripes]) - lengths[stripes]
        level[stripes] = value[starts + ranks[stripes]]
    return level[lines]


def _make_disk(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
