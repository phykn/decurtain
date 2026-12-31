import cv2
import numpy as np
import pytest
from sem_scene import make_fanned_stripes, make_sem_scene, measure_across

from decurtain import decurtain
from decurtain.preprocess import find_frame

SHAPE = (700, 1000)
ANGLE = 8
SEEDS = range(3)


def _to_uint8(values: np.ndarray) -> np.ndarray:
    return np.clip(np.round(values), 0, 255).astype(np.uint8)


def _make_scene(seed: int) -> np.ndarray:
    return 255 * make_sem_scene(seed, SHAPE, noise=0.012).image


def _make_dark_lines(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    across = measure_across(SHAPE, ANGLE)
    lines = np.zeros(SHAPE)
    for center in rng.uniform(*np.quantile(across, (0.05, 0.95)), 6):
        lines -= 45 * np.exp(-(((across - center) / 1.5) ** 2))
    return lines


@pytest.mark.parametrize("seed", SEEDS)
def test_bar_with_a_faint_pattern_is_left_as_it_is(seed: int) -> None:
    rng = np.random.default_rng(seed)
    image = _make_scene(seed) + make_fanned_stripes(
        seed, SHAPE, (ANGLE, ANGLE), strength=3
    )
    pattern = cv2.GaussianBlur(rng.normal(size=(120, SHAPE[1])), (0, 0), 12)
    image[-120:] = 30 + 4 * pattern / pattern.std()
    image = _to_uint8(image)

    clean = decurtain(image)

    np.testing.assert_array_equal(clean[-115:], image[-115:])


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("border", (np.s_[:250], np.s_[:, :250]))
def test_dark_lines_are_removed_from_a_smooth_layer(border, seed: int) -> None:
    scene = _make_scene(seed)
    scene[border] = scene.mean() + 0.2 * (scene[border] - scene.mean())
    lines = _make_dark_lines(seed)
    image = _to_uint8(scene + lines)
    rows, cols = find_frame(image.astype(float))
    assert rows.start > 0 or cols.start > 0

    error = decurtain(image).astype(float) - _to_uint8(scene)

    assert np.std(error[border]) < 0.4 * np.std(lines[border])


@pytest.mark.parametrize("seed", SEEDS)
def test_stripes_are_removed_from_a_thin_smooth_edge(seed: int) -> None:
    scene = _make_scene(seed)
    scene[:20] = scene.mean() + 0.1 * (scene[:20] - scene.mean())
    stripes = make_fanned_stripes(seed, SHAPE, (ANGLE, ANGLE), strength=3)

    error = decurtain(_to_uint8(scene + stripes)).astype(float) - scene

    assert np.std(error[:20]) < 0.6 * np.std(stripes[:20])
