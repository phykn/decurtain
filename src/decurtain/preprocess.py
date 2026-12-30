import numbers

import cv2
import numpy as np

# Rec. 601 keeps RGB stripe estimation aligned with conventional luma.
_LUMA_R = 0.2989
_LUMA_G = 0.5870
_LUMA_B = 0.1140

# Relative to the typical row or column.
MAX_BORDER_TEXTURE = 0.1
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


def prepare_solver_gray(*, gray: np.ndarray, process_size: int | None) -> np.ndarray:
    shape = compute_solver_shape(gray.shape, process_size)
    if shape == gray.shape:
        return gray
    # Cubic interpolation can overshoot the source range.
    return np.clip(resize_to_shape(gray, shape=shape), gray.min(), gray.max())


def compute_solver_shape(
    shape: tuple[int, int], process_size: int | None
) -> tuple[int, int]:
    if process_size is None:
        return shape
    height, width = shape
    long_edge = max(height, width)
    if process_size >= long_edge:
        return shape
    scale = process_size / long_edge
    if height >= width:
        return process_size, _scale_dim(width, scale)
    return _scale_dim(height, scale), process_size


def resize_to_shape(
    image: np.ndarray,
    *,
    shape: tuple[int, int],
) -> np.ndarray:
    if image.shape == shape:
        return np.asarray(image, dtype=np.float64).copy()

    array = np.asarray(image, dtype=np.float64)
    resized = cv2.resize(
        array,
        dsize=(shape[1], shape[0]),
        interpolation=cv2.INTER_CUBIC,
    )
    return np.asarray(resized, dtype=np.float64).reshape(shape)


def _scale_dim(dim: int, scale: float) -> int:
    if dim <= 1:
        return dim
    return max(2, int(np.floor(dim * scale + 1 / 2)))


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
