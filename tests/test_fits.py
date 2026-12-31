import numpy as np
import pytest
import torch
from sem_scene import make_fanned_stripes, make_sem_scene, make_stripes

from decurtain.adaptive.local_fit import fit_local_stripes
from decurtain.adaptive.profile_fit import fit_stripes, measure_noise
from decurtain.adaptive.removal import estimate_stripes
from decurtain.adaptive.upright import Fan, fit_angles


@pytest.mark.parametrize("angles", ((0, 0), (20, 20), (-6, 8), (30, 10)))
def test_fan_turns_lines_upright_and_back(angles: tuple[float, float]) -> None:
    shape = (300, 400)
    stripes = make_fanned_stripes(0, shape, angles, strength=0.1, blur=4)
    fan = Fan.from_angles(shape, tuple(np.deg2rad(angles)))

    upright = fan.make_upright(stripes)
    lines = torch.nanmean(upright, dim=0)

    assert float((upright - lines).nan_to_num().abs().max()) < 0.03
    restored = fan.undo(lines.nan_to_num().expand(upright.shape))
    assert np.std(restored - stripes) < 0.05 * np.std(stripes)


@pytest.mark.parametrize("angles", ((8, 8), (18, 0), (-6, 8)))
def test_angles_are_fitted_from_a_rough_start(angles: tuple[float, float]) -> None:
    scene = make_sem_scene(0, (700, 1000)).image
    striped = scene + make_fanned_stripes(0, scene.shape, angles, strength=0.015)
    start = tuple(np.deg2rad((angles[0] - 2, angles[1] + 2)))

    found = fit_angles(striped, start, reach=6)

    np.testing.assert_allclose(np.rad2deg(found), angles, atol=0.1)


@pytest.mark.parametrize(
    ("angle", "strength", "share"),
    ((8, 0.03, 0.2), (0, 0.015, 0.23), (-20, 0.015, 0.32), (0, 0.08, 0.13)),
)
def test_even_stripes_leave_little_error(
    angle: float,
    strength: float,
    share: float,
) -> None:
    for seed in range(2):
        scene = make_sem_scene(seed, (512, 512)).image
        stripes = make_stripes(seed, scene.shape, angle, strength=strength)

        found = estimate_stripes(scene + stripes, (np.deg2rad(angle),) * 2)

        assert np.std(found - stripes) < share * np.std(stripes)


def test_whole_fit_keeps_the_edges_of_layers() -> None:
    cols = np.arange(400)
    layers = 0.3 + 0.3 * (cols >= 120) - 0.2 * (cols >= 300)
    noise = np.random.default_rng(0).normal(0, 0.01, (256, 400))
    stripes = make_stripes(0, (256, 400), 0, strength=0.02)
    image = torch.as_tensor(layers + noise + stripes, dtype=torch.float32)

    found = fit_stripes(image, measure_noise(image)).numpy()

    assert np.std(found - stripes) < 0.25 * np.std(stripes)


def test_local_fit_needs_stripes_that_change_along_the_lines() -> None:
    scene = make_sem_scene(0, (512, 512))
    clean = torch.as_tensor(scene.image, dtype=torch.float32)
    stripes = make_stripes(0, (512, 512), 0, strength=0.06, grains=scene.grains)
    striped = clean + torch.as_tensor(stripes, dtype=torch.float32)

    assert fit_local_stripes(clean, clean) is None
    found = fit_local_stripes(striped, striped)
    assert found is not None
    assert np.std(found.numpy() - stripes) < 0.75 * np.std(stripes)


def test_working_size_changes_uneven_stripes_little() -> None:
    scene = make_sem_scene(0, (512, 512))
    stripes = make_stripes(0, (512, 512), 0, strength=0.06, grains=scene.grains)
    striped = scene.image + stripes

    native, small = (
        estimate_stripes(striped, (0.0, 0.0), process_size=size) for size in (None, 128)
    )

    assert np.std(small - native) > 0
    assert np.std(small - stripes) < 0.85 * np.std(stripes)


@pytest.mark.parametrize("angle", (0.0, 0.7, 1.3))
def test_stripes_can_be_estimated_in_images_of_any_size(angle: float) -> None:
    rng = np.random.default_rng(0)
    for shape in ((2, 2), (2, 40), (40, 2), (4, 4), (5, 90), (90, 5), (16, 16)):
        image = 0.5 + 0.1 * rng.normal(size=shape[1]) + 0.01 * rng.normal(size=shape)

        found = estimate_stripes(image, (angle, angle))

        assert found.shape == shape
        assert np.isfinite(found).all()
