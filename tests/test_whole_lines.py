import cv2
import numpy as np
import pytest
from sem_scene import make_fanned_stripes, make_sem_scene

from decurtain import decurtain
from decurtain.preprocess import find_frame

SHAPE = (700, 1000)
SEEDS = (0, 1)


def _make_curtains(
    seed: int,
    angles: tuple[float, float],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return a scene and fine stripes, wide bands and faint shadows for it."""
    scene = 255 * make_sem_scene(seed, SHAPE, noise=0.012).image
    parts = {
        name: make_fanned_stripes(
            seed + 10 * number, SHAPE, angles, strength=strength, blur=blur
        )
        for number, (name, strength, blur) in enumerate(
            (("fine", 3, 1.5), ("band", 5, 8), ("shadow", 3, 20))
        )
    }
    return scene, parts


def _make_large_grains(seed: int, contrast: float) -> np.ndarray:
    """Return smooth grains, some of them longer than half of the image."""
    rng = np.random.default_rng(seed)
    image = np.full(SHAPE, 120, np.float32)
    height, width = SHAPE
    for number in range(140):
        is_pore = number >= 100
        center = (int(rng.integers(width)), int(rng.integers(height)))
        radius = int(rng.integers(3, 15) if is_pore else rng.integers(40, 160))
        level = 25.0 if is_pore else float(120 + contrast * rng.normal())
        cv2.circle(image, center, radius, level, -1, cv2.LINE_AA)
    return cv2.GaussianBlur(image, (0, 0), 1) + rng.normal(0, 2, SHAPE)


def _to_uint8(values: np.ndarray) -> np.ndarray:
    return np.clip(np.round(values), 0, 255).astype(np.uint8)


def _measure_left(change: np.ndarray, parts: dict[str, np.ndarray]) -> dict[str, float]:
    """Return the share of each part that is still in the image."""
    columns = np.stack([part.ravel() for part in parts.values()], axis=1)
    shares = np.linalg.lstsq(columns, change.ravel() - change.mean(), rcond=None)[0]
    return dict(zip(parts, shares))


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("angles", ((8, 8), (11.5, 4.9), (-20, -26)))
def test_wide_bands_and_shadows_are_removed(
    angles: tuple[float, float],
    seed: int,
) -> None:
    scene, parts = _make_curtains(seed, angles)
    target = _to_uint8(scene)

    clean = decurtain(_to_uint8(scene + sum(parts.values())))

    left = _measure_left(clean.astype(float) - target, parts)
    assert left["fine"] < 0.35
    assert left["band"] < 0.35
    assert left["shadow"] < 0.7


@pytest.mark.parametrize("seed", SEEDS)
def test_dark_lines_are_removed(seed: int) -> None:
    scene, parts = _make_curtains(seed, (8, 8))
    dark = np.minimum(
        make_fanned_stripes(seed + 50, SHAPE, (8, 8), strength=20, blur=2) + 30, 0
    )
    target = _to_uint8(scene)

    clean = decurtain(_to_uint8(scene + parts["fine"] + dark))

    left = _measure_left(clean.astype(float) - target, {"dark": dark - dark.mean()})
    assert left["dark"] < 0.4


@pytest.mark.parametrize("seed", SEEDS)
def test_dark_lines_that_fade_along_their_length_are_removed(seed: int) -> None:
    scene = _make_large_grains(seed, 20)
    fine = make_fanned_stripes(seed, SHAPE, (8, 8), strength=3)
    dark = np.minimum(
        make_fanned_stripes(seed + 50, SHAPE, (8, 8), strength=20, blur=2) + 30, 0
    )
    dark = dark * np.linspace(0, 2, SHAPE[0])[:, None]
    target = _to_uint8(scene)

    clean = decurtain(_to_uint8(scene + fine + dark))

    left = _measure_left(clean.astype(float) - target, {"dark": dark - dark.mean()})
    assert left["dark"] < 0.35


@pytest.mark.parametrize("kind", ("black", "noise", "text"))
def test_bar_below_the_image_hides_no_stripes(kind: str) -> None:
    scene, parts = _make_curtains(0, (11.5, 4.9))
    target = _to_uint8(scene)
    striped = _to_uint8(scene + 0.5 * sum(parts.values()))
    bar = np.zeros((230, SHAPE[1]), np.uint8)
    if kind == "noise":
        bar = _to_uint8(np.random.default_rng(0).normal(3, 1.5, bar.shape))
    if kind == "text":
        cv2.putText(
            bar,
            "HV 5.00 kV  WD 4.1 mm",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            255,
            3,
        )
        bar[120:128, 100:900] = 255

    clean = decurtain(np.vstack((striped, bar)))

    np.testing.assert_array_equal(clean[SHAPE[0] :], bar)
    before = np.std(striped.astype(float) - target)
    assert np.std(clean[: SHAPE[0]].astype(float) - target) < 0.75 * before


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("angles", ((0, 0), (11.5, 4.9)))
@pytest.mark.parametrize(
    ("contrast", "strengths"),
    ((8, (10, 8, 20)), (30, (15, 15, 20))),
)
def test_stripes_as_strong_as_the_grains_are_removed(
    contrast: float,
    strengths: tuple[float, float, float],
    angles: tuple[float, float],
    seed: int,
) -> None:
    scene = _make_large_grains(seed, contrast)
    fine, band = (
        make_fanned_stripes(seed + number, SHAPE, angles, strength=strength, blur=blur)
        for number, strength, blur in ((0, strengths[0], 1.5), (10, strengths[1], 8))
    )
    dark = np.minimum(
        make_fanned_stripes(seed + 50, SHAPE, angles, strength=1, blur=2) + 2, 0
    )
    striped = _to_uint8(scene + fine + band - strengths[2] * dark / dark.min())
    target = _to_uint8(scene).astype(float)

    clean = decurtain(striped)

    assert np.std(clean - target) < 0.45 * np.std(striped - target)


@pytest.mark.parametrize(("level", "noise"), ((3, 1.5), (20, 4)))
def test_noisy_bar_below_a_faint_scene_is_kept(level: float, noise: float) -> None:
    _, parts = _make_curtains(0, (11.5, 4.9))
    striped = _to_uint8(_make_large_grains(0, 10) + sum(parts.values()))
    rng = np.random.default_rng(1)
    bar = _to_uint8(rng.normal(level, noise, (230, SHAPE[1])))

    clean = decurtain(np.vstack((striped, bar)))

    np.testing.assert_array_equal(clean[SHAPE[0] :], bar)


@pytest.mark.parametrize("is_below", (False, True))
def test_smooth_layer_at_the_edge_is_cleaned_too(is_below: bool) -> None:
    scene, parts = _make_curtains(0, (11.5, 4.9))
    rows = np.s_[-200:] if is_below else np.s_[:200]
    rng = np.random.default_rng(1)
    scene[rows] = rng.normal(95, 3, scene[rows].shape)
    striped = _to_uint8(scene + parts["fine"])
    target = _to_uint8(scene).astype(float)

    clean = decurtain(striped)

    before = np.std(striped[rows] - target[rows])
    assert np.std(clean[rows] - target[rows]) < 0.5 * before


@pytest.mark.parametrize("shading", (12, 25))
def test_shaded_dark_bar_gets_no_stripes(shading: float) -> None:
    scene, parts = _make_curtains(0, (11.5, 4.9))
    noise = np.random.default_rng(1).normal(0, 1.5, (200, SHAPE[1]))
    bar = _to_uint8(12 + shading * np.linspace(-0.5, 0.5, SHAPE[1]) + noise)

    clean = decurtain(np.vstack((_to_uint8(scene + sum(parts.values())), bar)))

    np.testing.assert_array_equal(clean[SHAPE[0] :], bar)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("has_gaps", (False, True))
@pytest.mark.parametrize("texture", (0, 4))
def test_tilted_layers_without_stripes_are_kept(
    texture: float,
    has_gaps: bool,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    rows, cols = np.indices(SHAPE)
    tilt = np.deg2rad(8)
    across = cols * np.cos(tilt) - rows * np.sin(tilt) + 200
    ends = np.cumsum(rng.uniform(60, 250, 30))
    layers = rng.uniform(70, 180, 31)[np.digitize(across, ends)]
    grain = cv2.GaussianBlur(rng.normal(size=SHAPE), (0, 0), 2)
    layers += texture * grain / grain.std()
    if has_gaps:
        for end in ends:
            layers[np.abs(across - end) < 5] = 20
    layers = cv2.GaussianBlur(layers, (0, 0), 0.8) + rng.normal(0, 2, SHAPE)
    image = _to_uint8(layers)

    clean = decurtain(image)

    # The layers differ by about 40 levels.
    assert np.std(clean.astype(float) - image) < 6


def test_frame_leaves_out_borders_and_keeps_gaps() -> None:
    image = make_sem_scene(0, (300, 400)).image
    image[140:160] = 0.0
    image[:, 380:392] = 0.0

    assert find_frame(image) == (slice(0, 300), slice(0, 400))
    bordered = np.pad(image, ((0, 40), (25, 0)))
    assert find_frame(bordered) == (slice(0, 300), slice(25, 425))


@pytest.mark.parametrize("seed", range(4))
def test_gaps_between_upright_layers_are_not_filled_further(seed: int) -> None:
    # Fine stripes start the removal, which must not take the gaps for dark lines.
    scene, parts = _make_curtains(seed, (0, 0))
    rng = np.random.default_rng(seed)
    cols = np.arange(SHAPE[1])
    gaps = np.zeros(SHAPE[1])
    for number in range(4):
        distance = np.abs(cols - 250 * (number + rng.uniform(0.3, 0.7)))
        inside = np.clip((rng.uniform(4, 8) - distance) / 0.7, -50, 50)
        gaps = np.maximum(gaps, 1 / (1 + np.exp(-inside)))
    layered = scene * (1 - gaps) + 20 * gaps

    clean = decurtain(_to_uint8(layered + parts["fine"]))

    assert abs(clean[:, gaps > 0.9].mean() - layered[:, gaps > 0.9].mean()) < 15
