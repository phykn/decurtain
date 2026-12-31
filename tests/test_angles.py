import numpy as np
import pytest
from sem_scene import (
    SemScene,
    make_fanned_stripes,
    make_sem_scene,
    make_streaks,
    make_stripes,
    measure_across,
)

from decurtain import decurtain
from decurtain.adaptive.lines import find_stripe_angle

SEEDS = (0, 1)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("angle", (-72, -38, -13, 8, 17, 33, 52, 64, 90))
def test_faint_stripes_at_any_angle_are_removed(angle: float, seed: int) -> None:
    scene = make_sem_scene(seed).image
    target = _to_uint8(scene)
    # Half as strong as the noise.
    stripes = make_stripes(seed, scene.shape, angle, strength=0.01)
    striped = _to_uint8(scene + stripes)

    clean = decurtain(striped)

    assert _get_error(clean, target) < 0.8 * _get_error(striped, target)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("angle", (-70, 0, 12, 45))
def test_faint_stripes_in_small_images_are_removed(angle: float, seed: int) -> None:
    scene = make_sem_scene(seed, (128, 128)).image
    target = _to_uint8(scene)
    stripes = make_stripes(seed, scene.shape, angle, strength=0.015)
    striped = _to_uint8(scene + stripes)

    clean = decurtain(striped)

    assert _get_error(clean, target) < 0.9 * _get_error(striped, target)


@pytest.mark.parametrize("angle", (-70, 0, 12))
def test_strong_stripes_are_removed_further(angle: float) -> None:
    ratios = []
    for seed in range(4):
        scene = make_sem_scene(seed).image
        target = _to_uint8(scene)
        stripes = make_stripes(seed, scene.shape, angle, strength=0.1)
        striped = _to_uint8(scene + stripes)

        clean = decurtain(striped)

        ratios.append(_get_error(clean, target) / _get_error(striped, target))

    # One round of averages leaves more than 0.4.
    assert np.mean(ratios) < 0.38


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("angle", (-70, 12))
def test_tilted_stripes_that_differ_in_every_grain_are_removed(
    angle: float,
    seed: int,
) -> None:
    scene = make_sem_scene(seed, pore_angle=angle, noise=0.01)
    target = _to_uint8(scene.image)
    stripes = make_stripes(
        seed, target.shape, angle, strength=0.08, grains=scene.grains
    )
    striped = _to_uint8(scene.image + stripes)

    clean = decurtain(striped)

    # Averaging alone leaves more than this, and the solver alone fills the pores.
    assert _get_error(clean, target) < 0.8 * _get_error(striped, target)
    assert abs(_get_pore_change(clean, scene, target)) < 25


@pytest.mark.parametrize("angle", (0, 26.565, 45, -26.565, -45))
def test_strong_streaks_along_the_solver_directions_are_removed(angle: float) -> None:
    for seed in range(4):
        scene = make_sem_scene(seed).image
        target = _to_uint8(scene)
        striped = _to_uint8(scene + make_streaks(seed, scene.shape, angle))

        clean = decurtain(striped)

        assert _get_error(clean, target) < 0.85 * _get_error(striped, target)


def test_strong_streaks_are_removed_from_small_images() -> None:
    ratios = []
    for seed in range(8):
        scene = make_sem_scene(seed, (64, 64)).image
        target = _to_uint8(scene)
        striped = _to_uint8(scene + make_streaks(seed, scene.shape, angle=0))

        clean = decurtain(striped)

        ratios.append(_get_error(clean, target) / _get_error(striped, target))

    assert np.mean(ratios) < 0.45


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("angle", (0, 17, 26.565, 45, 90))
def test_narrow_pores_along_the_stripes_keep_their_depth(
    angle: float,
    seed: int,
) -> None:
    scene = make_sem_scene(seed, pore_angle=angle)
    target = _to_uint8(scene.image)
    stripes = make_stripes(seed, target.shape, angle, strength=0.015)
    striped = _to_uint8(scene.image + stripes)

    clean = decurtain(striped)

    assert _get_error(clean, target) < 0.8 * _get_error(striped, target)
    assert abs(_get_pore_change(clean, scene, target)) < 5


@pytest.mark.parametrize(
    ("pore_width", "strength", "is_uneven"),
    (((14, 22), 0.02, True), ((9, 14), 0.05, False)),
)
def test_wide_pores_along_the_stripes_keep_their_depth(
    pore_width: tuple[int, int],
    strength: float,
    is_uneven: bool,
) -> None:
    ratios = []
    for angle in (-38, 0, 12, 64):
        for seed in SEEDS:
            scene = make_sem_scene(
                seed, pore_angle=angle, pore_width=pore_width, noise=0.01
            )
            target = _to_uint8(scene.image)
            grains = scene.grains if is_uneven else None
            stripes = make_stripes(
                seed, target.shape, angle, strength=strength, grains=grains
            )
            striped = _to_uint8(scene.image + stripes)

            clean = decurtain(striped)

            ratios.append(_get_error(clean, target) / _get_error(striped, target))
            assert abs(_get_pore_change(clean, scene, target)) < 6

    # These pores cover a third of the image. In a few scenes, their edges add more
    # error than faint stripes that differ in every grain.
    assert np.mean(ratios) < (0.95 if is_uneven else 0.45)


@pytest.mark.parametrize("pore_angle", (None, 0, 17, 26.565, 45, 90))
def test_stripe_free_scenes_stay_identical(pore_angle: float | None) -> None:
    for seed in range(6):
        image = _to_uint8(make_sem_scene(seed, pore_angle=pore_angle).image)

        np.testing.assert_array_equal(decurtain(image), image)


@pytest.mark.parametrize("side", (48, 80))
def test_small_stripe_free_scenes_stay_identical(side: int) -> None:
    for seed in range(6):
        image = _to_uint8(make_sem_scene(seed, (side, side)).image)

        np.testing.assert_array_equal(decurtain(image), image)


@pytest.mark.parametrize("angle", (0, 30, 45))
@pytest.mark.parametrize("feature", ("crack", "boundary"))
def test_long_straight_features_stay_identical(feature: str, angle: float) -> None:
    for seed in range(3):
        scene = make_sem_scene(seed).image
        across = measure_across(scene.shape, angle)
        across -= np.median(across)
        if feature == "crack":
            # The scene does not show through a crack, as it does through a stripe.
            crack = np.exp(-((across / 1.5) ** 4))
            scene = scene * (1 - crack) + 0.15 * crack
        else:
            scene *= np.where(across > 0, 1.0, 0.6)
        image = _to_uint8(scene)

        np.testing.assert_array_equal(decurtain(image), image)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("is_flat", (False, True))
def test_stripes_that_fan_out_are_removed(is_flat: bool, seed: int) -> None:
    scene = make_sem_scene(seed, (1022, 1536), noise=0.01).image
    stripes = make_fanned_stripes(seed, scene.shape, (11.5, 4.9), strength=0.02)
    target, striped = _to_uint8(scene), _to_uint8(scene + stripes)
    if is_flat:
        target, striped = target.T, striped.T

    clean = decurtain(striped)

    # One angle for the whole image leaves more than 0.55.
    assert _get_error(clean, target) < 0.45 * _get_error(striped, target)
    # A seam would be a step between two neighboring lines straight across the image.
    left = (clean.astype(float) - target).mean(axis=1 if is_flat else 0)
    steps = np.abs(np.diff(left))
    middle = slice(len(steps) * 2 // 5, len(steps) * 3 // 5)
    assert steps[middle].max() < 1.5 * np.delete(steps, middle).max()


@pytest.mark.parametrize(
    ("is_flat", "seed", "strength", "likeness"),
    (
        (False, 0, 0.006, 0.3),
        (True, 0, 0.006, 0.3),
        # Here halves that overlap show no angle either.
        (False, 2, 0.004, 0.12),
        (True, 1, 0.004, 0.12),
    ),
)
def test_fanned_stripes_that_no_single_angle_fits_are_found(
    is_flat: bool,
    seed: int,
    strength: float,
    likeness: float,
) -> None:
    scene = make_sem_scene(seed, (1022, 1536), noise=0.012)
    shape = scene.image.shape
    variants = [
        make_fanned_stripes(seed + 100 * number, shape, (18, 0), strength=strength)
        for number in range(6)
    ]
    kinds = np.random.default_rng(seed).integers(0, 6, scene.grains.max() + 1)
    stripes = np.choose(kinds[scene.grains], variants)
    striped = _to_uint8(scene.image + stripes)
    if is_flat:
        stripes, striped = stripes.T, striped.T
    assert find_stripe_angle(striped / 255) is None

    removed = striped.astype(float) - decurtain(striped)

    # Noise that averages leave hides most of these faint stripes.
    assert np.corrcoef(removed.ravel(), stripes.ravel())[0, 1] > likeness


@pytest.mark.parametrize("tilt", (0, 1, 2))
@pytest.mark.parametrize("seed", (2, 3, 4, 5))
def test_gaps_between_layers_keep_their_depth(seed: int, tilt: float) -> None:
    rng = np.random.default_rng(seed)
    scene = make_sem_scene(seed, (300, 480), noise=0.01).image
    rows, cols = np.indices(scene.shape)
    depth = rows + np.tan(np.deg2rad(tilt)) * cols + np.sin(cols / 40)
    for number in range(5):
        distance = np.abs(depth - 60 * (number + rng.uniform(0.3, 0.7)))
        gap = 1 / (1 + np.exp((distance - rng.uniform(3, 7)) / 0.7))
        scene = scene * (1 - gap) + 0.08 * gap
    image = _to_uint8(scene)

    change = decurtain(image).astype(int) - image

    # The gaps are about 100 levels deep.
    assert abs(change[image < 45].mean()) < 3
    assert np.abs(change).max() < 20


def test_tilted_stripes_leave_colors_unchanged() -> None:
    scene = make_sem_scene(0).image
    stripes = make_stripes(0, scene.shape, 17, strength=0.01)
    tint = np.array([0.0, -0.05, 0.05])
    target = _to_uint8(scene[..., None] + tint)
    striped = _to_uint8((scene + stripes)[..., None] + tint)

    clean = decurtain(striped)

    assert clean.shape == striped.shape and clean.dtype == striped.dtype
    assert _get_error(clean, target) < 0.8 * _get_error(striped, target)
    inside = (striped > 20).all(axis=2) & (striped < 235).all(axis=2)
    for channel in (1, 2):
        before = striped[..., channel].astype(int) - striped[..., 0]
        after = clean[..., channel].astype(int) - clean[..., 0]
        assert np.abs(after - before)[inside].max() <= 1


def _to_uint8(values: np.ndarray) -> np.ndarray:
    return np.round(255 * np.clip(values, 0, 1)).astype(np.uint8)


def _get_pore_change(clean: np.ndarray, scene: SemScene, target: np.ndarray) -> float:
    """Return the mean change of the long pores, which are about 100 levels deep."""
    return float((clean.astype(float) - target)[scene.long_pores].mean())


def _get_error(image: np.ndarray, target: np.ndarray) -> float:
    return float(np.sqrt(np.mean((image.astype(float) - target) ** 2)))
