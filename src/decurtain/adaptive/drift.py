import math

import cv2
import numpy as np
import torch

from .analysis import extract_high_pass
from .constants import EPS, PARALLEL_OFFSETS
from .profiles import PROFILE_SIGNIFICANCE_RMS, make_profile


# Below this width, blurring would return a visible share of fine column noise.
MIN_DRIFT_SIGMA = 9.0
DRIFT_SIGMA_PER_PERIOD = 0.5
# Power of white noise with unit variance after _smooth, multiplied by sigma.
SMOOTHED_NOISE_POWER = 0.4065
# Line noise has few independent slow components, so its slow power scatters
# widely around the expected value. Two standard deviations cover that.
DRIFT_NOISE_MARGIN = 4.0


def restore_scene_drift(
    *,
    gray: np.ndarray,
    clean: np.ndarray,
    directions: tuple[int, ...],
) -> np.ndarray:
    """Return broad shading that the solver absorbed into its stripe component.

    Shading that is constant along a stripe direction satisfies the stripe model,
    so the solver alone cannot keep it. It varies much more slowly than the
    detected stripes, which is what separates the two here.
    """
    if not directions:
        return clean
    correction = gray - clean
    sigma = max(
        MIN_DRIFT_SIGMA,
        DRIFT_SIGMA_PER_PERIOD
        * max(_estimate_stripe_period(gray, mode) for mode in directions),
    )
    drift = _smooth(correction, sigma)
    drift_power = float(np.mean(drift * drift))
    if drift_power <= EPS * EPS:
        return clean

    # Random stripe offsets have a slow part of their own. Keep removing the
    # amount expected from white line noise, and restore only the excess.
    stripe = correction - drift
    noise_power = float(np.mean(stripe * stripe)) * SMOOTHED_NOISE_POWER / sigma
    return (
        clean + max(0.0, 1.0 - DRIFT_NOISE_MARGIN * noise_power / drift_power) * drift
    )


def _smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    """Blur twice over the remainder, which keeps ramps intact near the borders."""

    def blur(array: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(
            array, ksize=(0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT
        )

    smooth = blur(values)
    return smooth + blur(values - smooth)


def _estimate_stripe_period(gray: np.ndarray, mode: int) -> float:
    """Estimate the stripe period in pixels, measured across the stripes."""
    high_pass = extract_high_pass(torch.as_tensor(gray, dtype=torch.float32))
    profile, _ = make_profile(high_pass, mode)
    centered = profile - profile.mean()
    rms = torch.sqrt(torch.mean(centered * centered))
    significant = centered[centered.abs() >= PROFILE_SIGNIFICANCE_RMS * rms]
    sign_changes = int((significant[1:] * significant[:-1] < 0).sum().item())
    lines_per_pixel = math.hypot(*PARALLEL_OFFSETS[mode])
    return 2 * profile.numel() / max(1, sign_changes) / lines_per_pixel
