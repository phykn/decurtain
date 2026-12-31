from pathlib import Path

import cv2
import numpy as np
import pytest

from decurtain.adaptive import estimate_adaptive_params
from decurtain.automatic import automatic_clean


@pytest.mark.parametrize("process_size", (None, 64))
@pytest.mark.parametrize("proj", (False, True))
def test_final_output_removes_local_stripes_and_preserves_scene(
    process_size: int | None,
    proj: bool,
) -> None:
    _, cols = np.indices((96, 128))
    target = (
        0.25 + 0.3 * ((cols >= 24) & (cols < 48)) + 0.2 * ((cols >= 80) & (cols < 104))
    )
    contaminated = cols >= 64
    stripe = 0.025 * np.sin(2 * np.pi * 8 * cols / 128) * contaminated
    observed = target + stripe

    result = automatic_clean(observed, process_size=process_size, proj=proj)

    assert result.directions == (0,)
    error = result.clean - target
    input_rms = float(np.sqrt(np.mean(stripe[contaminated] ** 2)))
    residual_rms = float(np.sqrt(np.mean(error[contaminated] ** 2)))
    untouched_rms = float(np.sqrt(np.mean(error[~contaminated] ** 2)))
    # A no-op fails removal, and flattening the image fails preservation.
    assert residual_rms < 0.5 * input_rms
    assert untouched_rms < 1e-3

    edges = [23, 47, 79, 103]
    target_contrast = np.diff(target, axis=1)[:, edges]
    result_contrast = np.diff(result.clean, axis=1)[:, edges]
    np.testing.assert_allclose(result_contrast, target_contrast, atol=0.01)


@pytest.mark.parametrize("process_size", (None, 64))
@pytest.mark.parametrize("scene", ("text", "texture"))
def test_final_output_preserves_clean_text_and_texture(
    process_size: int | None,
    scene: str,
) -> None:
    rows, cols = np.indices((96, 128))
    if scene == "text":
        mask = np.zeros((96, 128), dtype=np.uint8)
        cv2.putText(mask, "TEST", (7, 55), cv2.FONT_HERSHEY_SIMPLEX, 1, 1, 2)
        target = np.where(mask, 0.65, 0.35)
    else:
        target = 0.4 + 0.06 * np.sin(2 * np.pi * rows / 15) * np.sin(
            2 * np.pi * cols / 19
        )

    result = automatic_clean(target, process_size=process_size, proj=True)

    assert result.directions == ()
    np.testing.assert_array_equal(result.clean, target)


@pytest.mark.parametrize("process_size", (None, 128))
@pytest.mark.parametrize("scene", ("ramp", "wave", "vignette"))
def test_final_output_keeps_shading_across_the_stripes(
    process_size: int | None,
    scene: str,
) -> None:
    rows, cols = np.indices((256, 256))
    target = {
        "ramp": 0.3 + 0.4 * cols / 256,
        "wave": 0.5 + 0.2 * np.sin(2 * np.pi * cols / 256),
        "vignette": 0.8 - 0.5 * ((rows - 128) ** 2 + (cols - 128) ** 2) / 32768,
    }[scene]
    stripe = 0.02 * np.sin(2 * np.pi * cols / 9)

    result = automatic_clean(target + stripe, process_size=process_size, proj=True)

    assert result.directions == (0,)
    input_rms = float(np.sqrt(np.mean(stripe**2)))
    error_rms = float(np.sqrt(np.mean((result.clean - target) ** 2)))
    assert error_rms < 0.5 * input_rms


def test_stripes_confined_to_grains_are_detected_in_sem_crops() -> None:
    # Curtaining on SEM grains changes from grain to grain, so detection must not
    # require one line profile along the whole image.
    path = Path(__file__).resolve().parents[1] / "asset" / "sample.jpeg"
    sample = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) / 255.0
    height, width = sample.shape
    missed = [
        (row, col)
        for row in range(0, height - 127, 48)
        for col in range(0, width - 127, 48)
        if estimate_adaptive_params(sample[row : row + 128, col : col + 128]).directions
        != (0,)
    ]
    assert missed == []


def test_grain_level_stripes_are_removed_from_large_sem_images() -> None:
    path = Path(__file__).resolve().parents[1] / "asset" / "sample.jpeg"
    sample = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)[:256, :256] / 255.0
    image = np.clip(
        cv2.resize(sample, (512, 512), interpolation=cv2.INTER_CUBIC), 0.0, 1.0
    )

    result = automatic_clean(image, proj=True)

    def stripe_strength(values: np.ndarray) -> float:
        bands = values[: values.shape[0] // 32 * 32].reshape(-1, 32, values.shape[1])
        return float(np.median(np.std(np.diff(bands.mean(axis=1), axis=1), axis=1)))

    assert result.directions == (0,)
    assert stripe_strength(result.clean) < 0.8 * stripe_strength(image)


def test_stripes_in_a_quarter_of_the_image_are_removed_there() -> None:
    rows, cols = np.indices((512, 512))
    scene = 0.5 + 0.1 * np.sin(rows / 40) * np.sin(cols / 50)
    noise = np.random.default_rng(0).normal(0.0, 0.03, scene.shape)
    stripe = 0.03 * np.sin(2 * np.pi * cols / 9) * ((rows < 256) & (cols < 256))
    image = np.clip(scene + noise + stripe, 0.0, 1.0)

    result = automatic_clean(image, proj=True)

    left = result.clean - np.clip(scene + noise, 0.0, 1.0)
    assert np.std(left) < 0.65 * np.std(stripe)


def test_stripes_are_removed_when_the_scene_uses_the_full_range() -> None:
    rows, cols = np.indices((192, 256))
    target = 0.5 + 0.08 * np.sin(rows / 20) + 0.04 * (cols >= 100)
    # Saturated grains and pores on both sides of the weak edge.
    target[20:60, 10:50] = 1.0
    target[120:160, 200:240] = 0.0
    target[120:160, 30:70] = 0.0
    target[20:60, 190:230] = 1.0
    stripe = 0.02 * np.sin(2 * np.pi * cols / 9)
    observed = np.clip(target + stripe, 0.0, 1.0)

    projected = automatic_clean(observed, proj=True)
    unprojected = automatic_clean(observed, proj=False)

    flat = (target > 0.1) & (target < 0.9)
    input_rms = float(np.sqrt(np.mean((observed - target)[flat] ** 2)))
    error_rms = float(np.sqrt(np.mean((projected.clean - target)[flat] ** 2)))
    assert projected.directions == (0,)
    assert error_rms < 0.6 * input_rms
    np.testing.assert_allclose(
        projected.clean, np.clip(unprojected.clean, 0.0, 1.0), atol=0.02
    )


@pytest.mark.parametrize("width", (2, 3, 5))
def test_sharp_stripes_wider_than_one_pixel_are_removed(width: int) -> None:
    rows, cols = np.indices((192, 256))
    target = 0.5 + 0.1 * np.sin(rows / 40) * np.cos(cols / 50)
    rng = np.random.default_rng(width)
    profile = np.repeat(rng.normal(size=256 // width + 1), width)[:256]
    stripe = 0.03 * (profile - profile.mean()) / profile.std()
    noise = rng.normal(0.0, 0.01, target.shape)

    result = automatic_clean(target + stripe[None, :] + noise, proj=True)

    error_rms = float(np.sqrt(np.mean((result.clean - target) ** 2)))
    assert result.directions == (0,)
    assert error_rms < 0.6 * 0.03


@pytest.mark.parametrize("width", (1, 3, 5))
def test_strong_streaks_among_faint_stripes_are_removed(width: int) -> None:
    rows, cols = np.indices((192, 256))
    rng = np.random.default_rng(width)
    target = 0.5 + 0.1 * np.sin(rows / 40) * np.cos(cols / 50)
    faint = rng.normal(0.0, 0.01, 256)[None, :]
    streak = np.zeros(256)
    for position, sign in ((40, 1), (110, -1), (190, 1)):
        streak[position : position + width] = 0.12 * sign
    observed = target + faint + streak[None, :] + rng.normal(0.0, 0.01, target.shape)

    result = automatic_clean(observed, proj=True)

    mask = streak != 0.0
    left = np.mean((result.clean - target)[:, mask] * np.sign(streak[mask]))
    assert result.directions == (0,)
    assert abs(left) < 0.25 * 0.12
