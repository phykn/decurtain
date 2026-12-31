import numbers

import cv2
import numpy as np

# Rec. 601 keeps RGB stripe estimation aligned with conventional luma.
_LUMA_R = 0.2989
_LUMA_G = 0.5870
_LUMA_B = 0.1140

# Relative to the typical row or column.
MAX_BORDER_TEXTURE = 0.3
# Relative to the row length.
TEXTURE_BLURS = (0.01, 0.05)


def rgb_to_luma(image: np.ndarray) -> np.ndarray:
    return _LUMA_R * image[..., 0] + _LUMA_G * image[..., 1] + _LUMA_B * image[..., 2]


def validate_process_size(process_size: int | None) -> int | None:
    if process_size is None:
        return None
    if isinstance(process_size, bool) or not isinstance(process_size, numbers.Integral):
        raise ValueError("process_size must be None or an integer greater than 1.")
    value = int(process_size)
    if value <= 1:
        raise ValueError("process_size must be None or an integer greater than 1.")
    return value


def find_frame(values: np.ndarray) -> tuple[slice, slice]:
    """Return the rows and columns inside empty borders, such as an information bar.

    Their lack of texture would hide the stripes in the rest of the image.
    """
    rows = _find_textured(values)
    return rows, _find_textured(values[rows].T)


def _find_textured(values: np.ndarray) -> slice:
    # Noise and shading are not texture. Smoothing along the rows keeps the ends in place.
    fine, coarse = (
        cv2.GaussianBlur(
            values.astype(np.float32),
            (0, 0),
            sigmaX=blur * values.shape[1],
            sigmaY=0.01,
            borderType=cv2.BORDER_REFLECT,
        )
        for blur in TEXTURE_BLURS
    )
    texture = np.median(np.abs(fine - coarse), axis=1)
    # Up to three quarters can be empty.
    typical = np.quantile(texture, 0.75)
    if typical == 0:
        return slice(0, len(values))
    is_textured = texture > MAX_BORDER_TEXTURE * typical
    # A few rows in a bar can be full of text, but they are much fewer than the image.
    # An even size would move the ends by a row.
    size = len(values) // 20 | 1
    # A short piece of the scene can lie between a gap and the edge.
    padded = np.pad(is_textured.astype(np.uint8), size, constant_values=1)
    opened = cv2.morphologyEx(
        padded[:, None], cv2.MORPH_OPEN, np.ones((size, 1), np.uint8)
    )
    textured = np.flatnonzero(opened[size:-size])
    if textured.size == 0:
        return slice(0, len(values))
    return slice(int(textured[0]), int(textured[-1]) + 1)
