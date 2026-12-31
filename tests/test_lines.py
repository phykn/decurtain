import cv2
import numpy as np
import pytest
from sem_scene import make_sem_scene, make_stripes

from decurtain.adaptive.angles import find_stripe_angle
from decurtain.adaptive.geometry import (
    join_halves,
    make_upright,
    split_image,
    undo_upright,
)


@pytest.mark.parametrize("angle", (-80, -45, -10, 3, 26.565, 60, 90))
def test_search_finds_the_exact_angle(angle: float) -> None:
    scene = make_sem_scene(3, (200, 300)).image
    stripes = make_stripes(3, scene.shape, angle, strength=0.01)

    found = find_stripe_angle(scene + stripes)

    assert found is not None
    assert _get_angle_error(found, angle) < 0.5


@pytest.mark.parametrize(
    ("seed", "side", "noise"),
    ((162, 96, 0.02), (498, 128, 0.01), (670, 128, 0.02), (1084, 96, 0.02)),
)
def test_search_ignores_chance_alignments(seed: int, side: int, noise: float) -> None:
    # Among 4,800 small scenes without stripes, these reach the highest scores, 6 to 7.
    scene = make_sem_scene(seed, (side, side), noise=noise).image

    assert find_stripe_angle(scene) is None


def test_search_ignores_shading() -> None:
    for seed in range(6):
        scene = make_sem_scene(seed, noise=0.01).image
        shading = np.linspace(0.3, 1.2, scene.shape[1])

        assert find_stripe_angle(scene * shading) is None


def test_search_ignores_a_regular_array_of_dots() -> None:
    rows, cols = np.indices((256, 256)) % 16 - 8
    dots = np.where(rows**2 + cols**2 < 16, 0.65, 0.4)
    noise = np.random.default_rng(0).normal(0, 0.02, dots.shape)

    assert find_stripe_angle(cv2.GaussianBlur(dots, (0, 0), 1) + noise) is None


@pytest.mark.parametrize("angle", (0, 20, 45))
def test_search_ignores_wavy_layers(angle: float) -> None:
    for seed in range(4):
        rng = np.random.default_rng(seed)
        across, along = _get_axes(256, angle)
        layers = np.floor((across + 1.5 * np.sin(along / 25)) / 14).astype(int)
        levels = rng.uniform(0.3, 0.7, 64)
        image = cv2.GaussianBlur(levels[layers - layers.min()], (0, 0), 1)

        assert find_stripe_angle(image + rng.normal(0, 0.02, image.shape)) is None


def test_search_does_not_guess_from_a_few_pixels() -> None:
    # The slopes of these strong stripes count as edges, which leaves hardly any detail.
    across, _ = _get_axes(192, 45)
    for seed in range(10):
        noise = np.random.default_rng(seed).normal(0, 0.004, across.shape)
        stripes = 0.03 * np.sin(2 * np.pi * across / 12 + seed)

        found = find_stripe_angle(0.5 + stripes + noise)

        assert found is None or _get_angle_error(found, 45) < 0.5


@pytest.mark.parametrize("angle", (-89, -45, -30, 0, 6.6, 45, 60, 90, 128))
def test_upright_copy_can_be_undone(angle: float) -> None:
    image = np.random.default_rng(0).random((40, 60))
    radians = np.deg2rad(angle)

    upright = make_upright(image, radians)

    np.testing.assert_array_equal(undo_upright(upright, radians, image.shape), image)


@pytest.mark.parametrize("angle", (-60, -20, 10, 45, 75, 110))
def test_upright_copy_has_vertical_stripes(angle: float) -> None:
    across, _ = _get_axes(128, angle)

    upright = make_upright(np.sin(across / 8), np.deg2rad(angle))

    # Shifts by whole pixels leave steps of up to half a pixel.
    middle = upright[:, upright.shape[1] // 2]
    assert np.ptp(middle) < 0.2


def _get_axes(side: int, angle: float) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = np.indices((side, side))
    row_step, col_step = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    return cols * row_step - rows * col_step, rows * row_step + cols * col_step


def _get_angle_error(found: float, angle: float) -> float:
    return abs((np.rad2deg(found) - angle + 90) % 180 - 90)


@pytest.mark.parametrize("shape", ((300, 517), (518, 300)))
@pytest.mark.parametrize("is_flat", (False, True))
def test_joined_halves_give_the_image_back(
    is_flat: bool,
    shape: tuple[int, int],
) -> None:
    image = np.random.default_rng(0).random(shape)

    joined = join_halves(split_image(image, is_flat), shape, is_flat)

    np.testing.assert_allclose(joined, image, atol=1e-12)
