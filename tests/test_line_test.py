import numpy as np
import pytest
from sem_scene import make_sem_scene, measure_across

from decurtain import decurtain
from decurtain.adaptive.line_test import remove_strong_lines

SHAPES = ((256, 256), (700, 1000))
SEEDS = (0, 1, 2)


def _place_lines(seed: int, across: np.ndarray, count: int) -> np.ndarray:
    """Return the distance from each pixel to the nearest of these lines."""
    rng = np.random.default_rng(seed)
    low, high = np.quantile(across, (0.05, 0.95))
    centers = low + (high - low) * (np.arange(count) + rng.uniform(0.3, 0.7, count)) / (
        count
    )
    return np.min([np.abs(across - center) for center in centers], axis=0)


def _make_scene(seed: int, shape: tuple[int, int]) -> np.ndarray:
    return 255 * make_sem_scene(seed, shape, noise=0.012).image


def _to_uint8(values: np.ndarray) -> np.ndarray:
    return np.clip(np.round(values), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("angle", (0, 8, -30))
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("count", (1, 5))
def test_dark_lines_without_fine_stripes_are_removed(
    count: int,
    shape: tuple[int, int],
    angle: float,
) -> None:
    left = []
    for seed in SEEDS:
        scene = _make_scene(seed, shape)
        distance = _place_lines(seed, measure_across(shape, angle), count)
        striped = _to_uint8(scene - 45 * np.exp(-((distance / 1.8) ** 2)))
        target = _to_uint8(scene).astype(float)

        clean = decurtain(striped)

        left.append(np.std(clean - target) / np.std(striped - target))

    # In small images, a pore beside a line can hide it.
    assert np.mean(left) < 0.4


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("angle", (0, 8, -30))
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("half_width", (2, 6))
def test_gaps_without_stripes_are_not_filled(
    half_width: float,
    shape: tuple[int, int],
    angle: float,
    seed: int,
) -> None:
    distance = _place_lines(seed, measure_across(shape, angle), 4)
    gap = 1 / (1 + np.exp((distance - half_width) / 0.7))
    image = _to_uint8(_make_scene(seed, shape) * (1 - gap) + 20 * gap)

    clean = decurtain(image)

    assert np.abs(clean.astype(float) - image)[gap > 0.9].max() <= 1
    assert np.std(clean.astype(float) - image) < 1


@pytest.mark.parametrize("seed", range(10))
def test_scene_without_lines_stays_identical(seed: int) -> None:
    for pore_angle in (None, 0):
        image = make_sem_scene(seed, pore_angle=pore_angle).image

        lines = remove_strong_lines(image)

        assert lines.angle is None
        assert not lines.gaps.any()
        np.testing.assert_array_equal(lines.clean, image)
