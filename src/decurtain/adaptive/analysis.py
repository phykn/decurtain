import math

import numpy as np
import torch
import torch.nn.functional as F

from .constants import EPS

MIN_HIGH_PASS_KERNEL = 7
QUANTILE_SAMPLE = 2**14


def make_analysis_tensor(gray: np.ndarray) -> torch.Tensor:
    normalized = _normalize_gray(gray)
    return torch.as_tensor(normalized, dtype=torch.float32)


def extract_high_pass(tensor: torch.Tensor) -> torch.Tensor:
    height, width = tensor.shape
    if min(height, width) < 4:
        return tensor - tensor.mean()
    kernel = round(min(height, width) * 0.015)
    kernel = max(MIN_HIGH_PASS_KERNEL, min(31, kernel | 1))
    pad = kernel // 2
    blur = F.pad(tensor[None, None], pad=(pad, pad, pad, pad), mode="reflect")
    for window in ((kernel, 1), (1, kernel)):
        blur = F.avg_pool2d(blur, kernel_size=window, stride=1)
    return tensor - blur[0, 0]


def measure_quantile(values: np.ndarray, quantile: float) -> float:
    """Return the same as np.quantile, in a fraction of the time for large images.

    A sample bounds the quantile, and only the values between the bounds get sorted.
    """
    values = values.reshape(-1)
    stride = values.size // QUANTILE_SAMPLE
    if stride > 1:
        position = quantile * (values.size - 1)
        sample = np.sort(values[::stride])
        margin = 2 * math.sqrt(sample.size)
        low = sample[max(0, int(position / stride - margin))]
        high = sample[min(sample.size - 1, int(position / stride + margin))]
        middle = values[(values >= low) & (values <= high)]
        rank = position - np.count_nonzero(values < low)
        if 0 <= rank < middle.size - 1:
            values, quantile = middle, rank / (middle.size - 1)
    return float(np.quantile(values, quantile))


def _normalize_gray(gray: np.ndarray) -> np.ndarray:
    arr = np.asarray(gray, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("gray must have shape (H, W).")
    low = float(np.min(arr))
    high = float(np.max(arr))
    scale = high - low
    if scale <= EPS:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - low) / scale
