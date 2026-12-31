"""Turn an image until its stripes stand upright, and turn the result back.

The lines may fan out: their slope changes evenly from the left to the right side.
Rows are only shifted and stretched, so noise and scene stay independent between them.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .analysis import measure_quantile
from .constants import NORMAL_MAD_SCALE

# The angles are fitted on some of the rows and lines.
FIT_ROWS = 256
LINE_STRIDE = 3
FIRST_PART = 256
# In robust standard deviations. Larger steps are edges of the scene.
MAX_STEP = 3.0

# Closer to horizontal than to any direction of the solver.
LEVEL_ANGLE = math.radians(67.5)


def is_level(angle: float) -> bool:
    """Tell whether strong lines at this angle are more likely layers than stripes."""
    return abs(math.sin(angle)) > math.sin(LEVEL_ANGLE)


def is_flat(angles: tuple[float, float]) -> bool:
    """Tell whether the lines are flatter than 45 degrees, and need a transposed image."""
    return abs(math.sin(angles[0]) + math.sin(angles[1])) > math.sqrt(2)


def transpose_angles(angles: tuple[float, float]) -> tuple[float, float]:
    return math.pi / 2 - angles[0], math.pi / 2 - angles[1]


@dataclass(frozen=True)
class Fan:
    """Lines numbered by their column in the middle row.

    The margin counts those that pass outside of the image there.
    """

    height: int
    width: int
    slope: float
    change: float
    margin: int

    @classmethod
    def from_angles(cls, shape: tuple[int, int], angles: tuple[float, float]) -> "Fan":
        height, width = shape
        left, right = (math.tan(angle) for angle in angles)
        margin = math.ceil(height / 2 * max(abs(left), abs(right)))
        return cls(height, width, left, (right - left) / width, margin)

    def _get_rows(self) -> torch.Tensor:
        middle = (self.height - 1) / 2
        return (torch.arange(self.height, dtype=torch.float32) - middle)[:, None]

    def make_upright(self, values: np.ndarray) -> torch.Tensor:
        """Return one line in each column, and NaN outside of the image."""
        image = torch.as_tensor(values, dtype=torch.float32)
        lines = torch.arange(
            -self.margin, self.width + self.margin, dtype=torch.float32
        )
        cols = lines + self._get_rows() * (self.slope + self.change * lines)
        # Rounding must not lose the first and last column.
        is_outside = (cols < -0.01) | (cols > self.width - 0.99)
        # Linear interpolation also averages some of the noise.
        cols = cols.clamp_(0, self.width - 1)
        left = cols.long().clamp_(max=self.width - 2)
        upright = torch.lerp(
            image.gather(1, left), image.gather(1, left + 1), cols - left
        )
        return upright.masked_fill_(is_outside, math.nan)

    def undo(self, upright: torch.Tensor) -> np.ndarray:
        """Return the values at the pixels, by cubic interpolation between the lines."""
        rows = self._get_rows()
        cols = torch.arange(self.width, dtype=torch.float32)
        lines = (cols - rows * self.slope) / (1 + rows * self.change) + self.margin
        first = lines.floor().long()
        t = lines - first
        weights = (
            t * (t * (2 - t) - 1) / 2,
            (t * t * (3 * t - 5) + 2) / 2,
            t * (t * (4 - 3 * t) + 1) / 2,
            t * t * (t - 1) / 2,
        )
        result = torch.zeros_like(lines)
        last = upright.shape[1] - 1
        for offset, weight in enumerate(weights, start=-1):
            result.addcmul_(upright.gather(1, (first + offset).clamp_(0, last)), weight)
        return result.numpy()


def fit_angles(
    values: np.ndarray,
    angles: tuple[float, float],
    reach: int = 2,
) -> tuple[float, float]:
    """Return the angles on both sides along which the image changes the least.

    Lines through short parts of the rows still match at slightly wrong angles. Longer
    and longer parts then narrow the angles down.
    """
    height = len(values)
    image = cv2.GaussianBlur(values.astype(np.float32), (0, 0), 1.0)
    row_stride = max(1, height // FIT_ROWS)
    steps = np.diff(image[row_stride // 2 :: row_stride], axis=1)
    limit = MAX_STEP * measure_quantile(np.abs(steps), 0.5) / NORMAL_MAD_SCALE
    steps = torch.from_numpy(np.where(np.abs(steps) < limit, steps, 0.0))
    rows = torch.arange(len(steps), dtype=torch.float32) * row_stride
    rows = (rows + row_stride // 2 - (height - 1) / 2)[:, None]
    lines = torch.arange(0, steps.shape[1], LINE_STRIDE, dtype=torch.float32)

    def score(slopes: tuple[float, float], parts: int) -> float:
        slope = slopes[0] + (slopes[1] - slopes[0]) * lines / values.shape[1]
        cols = (lines + rows * slope).round_().long()
        is_inside = (cols >= 0) & (cols < steps.shape[1])
        followed = steps.gather(1, cols.clamp_(0, steps.shape[1] - 1)) * is_inside
        return sum(
            float(part.sum(dim=0).square().sum())
            for part in followed.tensor_split(parts)
        )

    best = (math.tan(angles[0]), math.tan(angles[1]))
    parts = max(1, height // FIRST_PART)
    while True:
        # Half a stripe over the length of a part.
        stride = 2 * parts / height
        while True:
            trials = [
                (best[0] + stride * i, best[1] + stride * j)
                for i in range(-reach, reach + 1)
                for j in range(-reach, reach + 1)
            ]
            scores = [score(trial, parts) for trial in trials]
            last, best = best, trials[int(np.argmax(scores))]
            reach = 2
            if max(abs(best[0] - last[0]), abs(best[1] - last[1])) < 1.5 * stride:
                break
        if parts == 1:
            break
        parts = max(1, parts // 2)
    return math.atan(best[0]), math.atan(best[1])
