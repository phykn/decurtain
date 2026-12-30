import numpy as np
import pytest

from decurtain.adaptive.analysis import measure_quantile
from decurtain.adaptive.constants import ALL_DIRECTIONS, PARALLEL_OFFSETS
from decurtain.adaptive.pores import MIN_STRIPE_COVERAGE, _get_stripe_level
from decurtain.adaptive.profiles import make_line_index


@pytest.mark.parametrize("quantile", (0.5, 0.75, 0.9))
@pytest.mark.parametrize("size", (7, 40_000, 200_003))
def test_quantiles_match_numpy(size: int, quantile: float) -> None:
    noise = np.abs(np.random.default_rng(0).normal(size=size)).astype(np.float32)
    ramp = np.linspace(0.0, 1.0, size)
    for values in (
        noise,
        np.round(8 * noise),
        np.maximum(noise, 0.7),
        ramp,
        ramp % 0.1,
    ):
        assert measure_quantile(values, quantile) == pytest.approx(
            float(np.quantile(values, quantile)), rel=1e-6
        )


@pytest.mark.parametrize("shape", ((1, 5), (2, 3), (9, 4), (30, 41)))
@pytest.mark.parametrize("mode", ALL_DIRECTIONS)
def test_line_index_joins_the_pixels_along_a_direction(
    mode: int,
    shape: tuple[int, int],
) -> None:
    index, line_count = make_line_index(shape, mode)
    row_step, col_step = PARALLEL_OFFSETS[mode]
    height, width = shape

    assert index.min() == 0
    assert index.max() == line_count - 1
    for row, col in np.ndindex(max(0, height - row_step), width):
        if 0 <= col + col_step < width:
            assert index[row, col] == index[row + row_step, col + col_step]
    # Within a row, each pixel is on a line of its own.
    assert all(len(np.unique(line)) == width for line in index.numpy())


@pytest.mark.parametrize("mode", ALL_DIRECTIONS)
def test_stripe_level_is_the_depth_that_most_of_a_line_reaches(mode: int) -> None:
    rng = np.random.default_rng(mode)
    lines, line_count = make_line_index((40, 53), mode)
    lines = lines.numpy()
    is_dark = rng.random(line_count) < 0.2
    depth = (rng.random(lines.shape) + 0.6 * is_dark[lines]).astype(np.float32)
    typical = float(np.median(depth))

    level = _get_stripe_level(depth, typical, mode)

    for line in np.unique(lines):
        values = np.sort(depth[lines == line])
        reached = values[int((values.size - 1) * (1 - MIN_STRIPE_COVERAGE))]
        assert np.all(level[lines == line] == max(np.float32(typical), reached))
