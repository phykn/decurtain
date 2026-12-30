"""Synthetic SEM cross-sections: grains with bright rims, round pores and long pores.

Angles are in degrees from vertical, and positive ones lean right going down.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class SemScene:
    image: np.ndarray
    grains: np.ndarray
    long_pores: np.ndarray


def make_sem_scene(
    seed: int,
    shape: tuple[int, int] = (256, 256),
    *,
    pore_angle: float | None = None,
    pore_width: tuple[int, int] = (1, 3),
    noise: float = 0.02,
) -> SemScene:
    """Draw a stripe-free scene, with long pores at random angles or along one."""
    rng = np.random.default_rng(seed)
    height, width = shape
    area = height * width
    image = np.full(shape, 0.4, np.float32)
    grains = np.zeros(shape, np.int32)
    for number in range(1, area // 450):
        center, radius = rng.uniform((0, 0), (width, height)), rng.uniform(5, 24)
        level = rng.uniform(0.45, 0.75)
        outline = _make_outline(rng)
        rim, body = (
            np.round(center + size * outline).astype(np.int32)
            for size in (radius, radius - 2)
        )
        cv2.fillPoly(image, [rim], level + rng.uniform(0.05, 0.15))
        cv2.fillPoly(image, [body], level)
        cv2.fillPoly(grains, [rim], number)
    for _ in range(area // 5000):
        center, radius = rng.uniform((0, 0), (width, height)), rng.uniform(3, 11)
        pore = np.round(center + radius * _make_outline(rng)).astype(np.int32)
        cv2.fillPoly(image, [pore], rng.uniform(0.05, 0.15))

    long_pores = np.zeros(shape, np.uint8)
    for _ in range(area // 5000):
        angle = rng.uniform(0, 180) if pore_angle is None else rng.normal(pore_angle, 1)
        half = rng.uniform(8, 35) * np.array(
            [np.sin(np.deg2rad(angle)), np.cos(np.deg2rad(angle))]
        )
        center = rng.uniform((0, 0), (width, height))
        ends = [np.round(center + end).astype(int).tolist() for end in (-half, half)]
        width_drawn = int(rng.integers(*pore_width, endpoint=True))
        cv2.line(long_pores, *ends, 1, width_drawn)
    image[long_pores > 0] = 0.1

    rows, cols = np.indices(shape)
    shading = rng.uniform(-0.05, 0.05, 2)
    image = cv2.GaussianBlur(image, (0, 0), 0.8).astype(np.float64)
    image += shading[0] * rows / height + shading[1] * cols / width
    image += noise * np.sqrt(np.clip(image, 0.05, 1) / 0.5) * rng.normal(size=shape)
    return SemScene(np.clip(image, 0, 1), grains, long_pores > 0)


def make_stripes(
    seed: int,
    shape: tuple[int, int],
    angle: float,
    *,
    strength: float,
    grains: np.ndarray | None = None,
) -> np.ndarray:
    """Return irregular stripes with this standard deviation, or some for each grain."""
    rng = np.random.default_rng(seed)
    across = measure_across(shape, angle)
    if grains is not None:
        across += rng.uniform(0, 1000, grains.max() + 1)[grains]
    offsets = np.arange(np.floor(across.min()), np.ceil(across.max()) + 1)
    fine = cv2.GaussianBlur(rng.normal(size=(1, offsets.size)), (0, 0), 1.5)
    profile = fine - cv2.GaussianBlur(fine, (0, 0), 6)
    stripes = np.interp(across, offsets, profile[0])
    stripes -= stripes.mean()
    return strength * stripes / stripes.std()


def make_fanned_stripes(
    seed: int,
    shape: tuple[int, int],
    angles: tuple[float, float],
    *,
    strength: float,
    blur: float = 1.5,
) -> np.ndarray:
    """Return straight stripes whose angle changes from the left to the right side.

    The blur is a standard deviation in pixels. Larger ones make wider stripes.
    """
    rng = np.random.default_rng(seed)
    height, width = shape
    rows, cols = np.indices(shape)
    left, right = np.tan(np.deg2rad(angles))
    rows = rows - height / 2
    # The column where the stripe through each pixel crosses the middle row.
    across = (cols - rows * left) / (1 + rows * (right - left) / width)
    offsets = np.arange(np.floor(across.min()), np.ceil(across.max()) + 1)
    fine = cv2.GaussianBlur(rng.normal(size=(1, offsets.size)), (0, 0), blur)
    profile = fine - cv2.GaussianBlur(fine, (0, 0), 4 * blur)
    stripes = np.interp(across, offsets, profile[0])
    stripes -= stripes.mean()
    return strength * stripes / stripes.std()


def make_streaks(seed: int, shape: tuple[int, int], angle: float) -> np.ndarray:
    """Return twelve strong streaks, bright or dark, with gaps between them."""
    rng = np.random.default_rng(seed)
    across = measure_across(shape, angle)
    streaks = np.zeros(shape)
    for center in rng.uniform(*np.quantile(across, (0.05, 0.95)), 12):
        distance = (across - center) / rng.uniform(1, 2.5)
        streaks += rng.choice((-0.2, 0.2)) * np.exp(-(distance**2))
    return streaks


def measure_across(shape: tuple[int, int], angle: float) -> np.ndarray:
    """Return the distance of each pixel from the line at this angle in the corner."""
    rows, cols = np.indices(shape)
    return cols * np.cos(np.deg2rad(angle)) - rows * np.sin(np.deg2rad(angle))


def _make_outline(rng: np.random.Generator) -> np.ndarray:
    turn = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    radius = 1 + sum(
        rng.normal(0, 0.12 / order) * np.cos(order * turn + rng.uniform(0, 2 * np.pi))
        for order in range(2, 6)
    )
    flattening = rng.uniform(0.55, 1)
    points = radius * np.array([np.cos(turn), flattening * np.sin(turn)])
    angle = rng.uniform(0, np.pi)
    rotation = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    return (np.array(rotation) @ points).T
