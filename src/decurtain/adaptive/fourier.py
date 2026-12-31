"""Fourier transforms of padded images in single precision."""

import cv2
import numpy as np


def transform(image: np.ndarray, size: list[int], flags: int = 0) -> np.ndarray:
    padded = np.zeros(size, dtype=np.float32)
    padded[: image.shape[0], : image.shape[1]] = image
    return cv2.dft(padded, flags=flags, nonzeroRows=image.shape[0])


def transform_real(image: np.ndarray, size: list[int]) -> np.ndarray:
    """Return the same as np.fft.rfft2, which is slower."""
    spectrum = transform(image, size, cv2.DFT_COMPLEX_OUTPUT)
    return spectrum[:, : size[1] // 2 + 1].view(np.complex64)[..., 0]
