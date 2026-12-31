import inspect
import warnings

import numpy as np
import pytest
import torch

from decurtain import UniversalStripeRemover
from decurtain.automatic import AUTOMATIC_STRIPE_SIGMA
from decurtain.core import operators, solver
from decurtain.core.solver import SolveResult


@pytest.fixture()
def remover() -> UniversalStripeRemover:
    return UniversalStripeRemover(device="cpu")


class TestAdjointConsistency:
    """<Dx, y> must equal <x, D^T y> for all operator pairs."""

    SHAPE = (1, 16, 16)

    def test_forward_diff_adjoint_dim1(self) -> None:
        self._check_gradient_adjoint(dim=1)

    def test_forward_diff_adjoint_dim2(self) -> None:
        self._check_gradient_adjoint(dim=2)

    @pytest.mark.parametrize("mode", range(5))
    def test_dir_diff_adjoint(self, mode: int) -> None:
        torch.manual_seed(mode)
        x = torch.randn(self.SHAPE)
        y = torch.randn(self.SHAPE)

        out = torch.empty_like(x)
        operators.dir_diff(x=x, mode=mode, out=out)
        lhs = (out * y).sum().item()

        target = torch.zeros_like(x)
        operators.adjoint_dir(target=target, q=y, mode=mode, scale=1.0)
        rhs = (x * target).sum().item()

        assert lhs == pytest.approx(-rhs, abs=1e-5)

    def _check_gradient_adjoint(self, dim: int) -> None:
        torch.manual_seed(dim)
        x = torch.randn(self.SHAPE)
        y = torch.randn(self.SHAPE)

        fwd = torch.empty_like(x)
        operators.forward_diff(x=x, dim=dim, out=fwd)
        lhs = (fwd * y).sum().item()

        target = torch.zeros_like(x)
        operators.adjoint_1d(target=target, p=y, dim=dim, scale=1.0)
        rhs = (x * target).sum().item()

        assert lhs == pytest.approx(-rhs, abs=1e-5)


class TestDirections:
    def test_default_directions_are_all_modes(self) -> None:
        remover = UniversalStripeRemover(device="cpu")
        assert remover.directions == (0, 1, 2, 3, 4)

    def test_subset_directions_preserve_shape(self) -> None:
        remover = UniversalStripeRemover(device="cpu", directions=[1, 4])
        img = torch.rand(24, 24)
        result = remover.process(image=img, iterations=5)
        assert remover.directions == (1, 4)
        assert result.shape == img.shape
        assert torch.isfinite(result).all()

    @pytest.mark.parametrize(
        "directions",
        [
            [],
            [0, 0],
            [-1],
            [5],
            [1.5],
            ["0"],
            {0},
            [[0]],
            [True],
        ],
    )
    def test_invalid_directions(self, directions: object) -> None:
        with pytest.raises(ValueError, match="directions"):
            UniversalStripeRemover(device="cpu", directions=directions)


class TestConfiguration:
    def test_pdhg_step_sizes_satisfy_two_dimensional_operator_bound(self) -> None:
        remover = UniversalStripeRemover(device="cpu")

        assert remover.tau * remover.sigma * 8 < 1

    @pytest.mark.parametrize("name", ["mu1", "mu2"])
    @pytest.mark.parametrize("value", [0.0, -0.1, np.nan, np.inf, True, "bad"])
    def test_invalid_regularization_weight(self, name: str, value: object) -> None:
        kwargs = {name: value, "device": "cpu"}

        with pytest.raises(ValueError, match=name):
            UniversalStripeRemover(**kwargs)  # type: ignore[arg-type]


class TestProcess:
    @pytest.mark.parametrize("method", ("process", "process_tiled"))
    @pytest.mark.parametrize("shape", ((0, 8), (8, 0), (1, 0, 8), (0, 8, 8)))
    def test_empty_image_is_rejected(
        self,
        remover: UniversalStripeRemover,
        method: str,
        shape: tuple[int, ...],
    ) -> None:
        with pytest.raises(ValueError, match="shape"):
            getattr(remover, method)(np.empty(shape), iterations=1)

    @pytest.mark.parametrize("method", ("process", "process_tiled"))
    @pytest.mark.parametrize("axis", (0, 1))
    def test_flipped_numpy_input_matches_contiguous_copy(
        self,
        remover: UniversalStripeRemover,
        method: str,
        axis: int,
    ) -> None:
        image = np.flip(np.random.default_rng(70).random((13, 17)), axis=axis)
        original = image.copy()
        process = getattr(remover, method)
        kwargs = {"tiles": 2, "overlap": 2} if method == "process_tiled" else {}

        result = process(image, iterations=7, **kwargs)
        expected = process(original, iterations=7, **kwargs)

        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        np.testing.assert_array_equal(image, original)

    def test_grayscale_2d(self, remover: UniversalStripeRemover) -> None:
        img = torch.rand(32, 32)
        result = remover.process(image=img, iterations=10, proj=True)
        assert result.shape == (32, 32)
        assert result.dtype == torch.float32
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_solver_always_runs_requested_iterations(
        self,
    ) -> None:
        remover = UniversalStripeRemover(device="cpu", directions=[0])
        image = torch.full((24, 28), 0.4)

        info = remover._process_with_info(
            image,
            iterations=100,
            proj=True,
        )
        public = remover.process(
            image,
            iterations=100,
            proj=True,
        )

        assert torch.is_tensor(public)
        assert torch.is_tensor(info.clean)
        assert info.iterations == 100
        torch.testing.assert_close(public, info.clean)

    @pytest.mark.parametrize("directions", ((0,), (2, 3)))
    def test_longer_stripe_steps_reach_the_same_solution(
        self,
        directions: tuple[int, ...],
    ) -> None:
        rng = np.random.default_rng(0)
        image = 0.5 + 0.05 * rng.normal(size=40) + 0.02 * rng.normal(size=(32, 40))
        remover = UniversalStripeRemover(directions=directions, device="cpu")
        expected = remover.process(image, iterations=6000)

        remover.stripe_sigma = AUTOMATIC_STRIPE_SIGMA
        clean = remover.process(image, iterations=3000)

        # The squared norms of the operators for the clean image and the stripes.
        assert remover.tau * remover.sigma * 8 < 1
        assert remover.tau * remover.stripe_sigma * 5 < 1
        np.testing.assert_allclose(clean, expected, atol=2e-3)

    def test_manual_solver_does_not_expose_unused_tolerance(self) -> None:
        assert "tol" not in inspect.signature(UniversalStripeRemover.process).parameters
        assert (
            "tol"
            not in inspect.signature(UniversalStripeRemover.process_tiled).parameters
        )

    def test_batch_3d(self, remover: UniversalStripeRemover) -> None:
        img = torch.rand(3, 32, 32)
        result = remover.process(image=img, iterations=10)
        assert result.shape == (3, 32, 32)
        assert result.dtype == torch.float32

    def test_numpy_input(self, remover: UniversalStripeRemover) -> None:
        img = np.random.default_rng(0).random((32, 32), dtype=np.float32)
        result = remover.process(image=img, iterations=10)
        assert isinstance(result, torch.Tensor)
        assert result.shape == (32, 32)

    def test_invalid_shape(self, remover: UniversalStripeRemover) -> None:
        with pytest.raises(ValueError, match="shape"):
            remover.process(image=torch.rand(2, 3, 32, 32))

    def test_invalid_iterations(self, remover: UniversalStripeRemover) -> None:
        with pytest.raises(ValueError, match="iterations"):
            remover.process(image=torch.rand(32, 32), iterations=0)

    @pytest.mark.parametrize("iterations", [True, 1.5])
    def test_invalid_iteration_type(
        self,
        remover: UniversalStripeRemover,
        iterations: object,
    ) -> None:
        with pytest.raises(ValueError, match="iterations"):
            remover.process(
                image=torch.rand(32, 32),
                iterations=iterations,  # type: ignore[arg-type]
            )

    def test_invalid_non_finite(self, remover: UniversalStripeRemover) -> None:
        img = torch.rand(32, 32)
        img[0, 0] = torch.nan
        with pytest.raises(ValueError, match="NaN or Inf"):
            remover.process(image=img)

    @pytest.mark.parametrize(
        "image",
        [
            np.ones((8, 8), dtype=np.complex64),
            torch.ones(8, 8, dtype=torch.complex64),
        ],
    )
    def test_complex_input_is_rejected(
        self,
        remover: UniversalStripeRemover,
        image: np.ndarray | torch.Tensor,
    ) -> None:
        with pytest.raises(ValueError, match="real values"):
            remover.process(image=image)

    def test_constant_image(self, remover: UniversalStripeRemover) -> None:
        img = torch.full((32, 32), 0.5)
        result = remover.process(image=img, iterations=20)
        assert torch.allclose(result, img, atol=1e-3)

    @pytest.mark.parametrize("shape", [(1, 8), (8, 1)])
    def test_single_pixel_axis_returns_copy(
        self,
        remover: UniversalStripeRemover,
        shape: tuple[int, int],
    ) -> None:
        img = torch.rand(shape)

        result = remover.process(image=img, iterations=5)

        assert result is not img
        assert torch.equal(result, img)

    @pytest.mark.parametrize("proj", [False, True])
    def test_single_pixel_axis_honors_projection_and_cpu_output(
        self,
        proj: bool,
    ) -> None:
        input_device = "cuda" if torch.cuda.is_available() else "cpu"
        remover = UniversalStripeRemover(device=input_device)
        image = torch.tensor([[-0.5, 1.5]], device=input_device)

        result = remover.process(image=image, iterations=1, proj=proj)

        expected = image.clamp(0, 1) if proj else image
        assert result.device.type == "cpu"
        torch.testing.assert_close(result, expected.cpu())


class TestProcessTiled:
    @pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
    @pytest.mark.parametrize(
        ("shape", "tiles", "overlap"),
        (
            ((13, 17), 2, 0),
            ((13, 17), 2, 1),
            ((13, 17), 2, 4),
            ((9, 11), 4, 10_000),
            ((3, 8), 4, 0),
        ),
    )
    def test_tiling_preserves_identity_solver_output(
        self,
        remover: UniversalStripeRemover,
        monkeypatch: pytest.MonkeyPatch,
        dtype: torch.dtype,
        shape: tuple[int, int],
        tiles: int,
        overlap: int,
    ) -> None:
        def identity_solve(**kwargs: object) -> SolveResult:
            data = kwargs["data"]
            assert isinstance(data, torch.Tensor)
            return SolveResult(clean=data.clone(), iterations=1)

        monkeypatch.setattr(remover, "_run_solver", identity_solve)
        image = torch.from_numpy(np.random.default_rng(83).random(shape)).to(dtype)
        original = image.clone()

        result = remover.process_tiled(image, tiles, iterations=1, overlap=overlap)

        assert result.dtype == image.dtype
        assert result.device.type == "cpu"
        torch.testing.assert_close(result, image)
        torch.testing.assert_close(image, original, rtol=0, atol=0)

    def test_tile_weights_follow_row_major_order_in_merged_output(
        self,
        remover: UniversalStripeRemover,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def weighted_solve(**kwargs: object) -> SolveResult:
            data, mu1 = kwargs["data"], kwargs["mu1"]
            assert isinstance(data, torch.Tensor)
            assert isinstance(mu1, torch.Tensor)
            return SolveResult(clean=mu1[:, None, None].expand_as(data), iterations=1)

        monkeypatch.setattr(remover, "_run_solver", weighted_solve)
        result = remover.process_tiled(
            torch.zeros(5, 7),
            tiles=2,
            iterations=1,
            overlap=0,
            tile_mus=[(0.1, 0.01), (0.2, 0.01), (0.3, 0.01), (0.4, 0.01)],
        )
        expected = torch.tensor(
            [[0.1] * 4 + [0.2] * 3] * 3 + [[0.3] * 4 + [0.4] * 3] * 2
        )

        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_tiles_1_fallback(self, remover: UniversalStripeRemover) -> None:
        img = torch.rand(32, 32)
        result = remover.process_tiled(image=img, tiles=1, iterations=10)
        assert result.shape == (32, 32)

    def test_tiles_2(self, remover: UniversalStripeRemover) -> None:
        img = torch.rand(64, 64)
        result = remover.process_tiled(image=img, tiles=2, iterations=10, overlap=8)
        assert result.shape == (64, 64)
        assert result.dtype == torch.float32

    def test_tiles_overlap_clamped(self, remover: UniversalStripeRemover) -> None:
        img = torch.rand(32, 32)
        result = remover.process_tiled(image=img, tiles=4, iterations=5, overlap=10_000)
        assert result.shape == (32, 32)

    @pytest.mark.parametrize("proj", [False, True])
    def test_single_pixel_axis_honors_projection_and_cpu_output(
        self,
        proj: bool,
    ) -> None:
        input_device = "cuda" if torch.cuda.is_available() else "cpu"
        remover = UniversalStripeRemover(device=input_device)
        image = torch.tensor([[-0.5, 1.5]], device=input_device)

        result = remover.process_tiled(image=image, iterations=1, proj=proj)

        expected = image.clamp(0, 1) if proj else image
        assert result.device.type == "cpu"
        torch.testing.assert_close(result, expected.cpu())

    def test_invalid_batch(self, remover: UniversalStripeRemover) -> None:
        with pytest.raises(ValueError, match="shape"):
            remover.process_tiled(image=torch.rand(3, 32, 32), tiles=2)

    def test_invalid_tiles(self, remover: UniversalStripeRemover) -> None:
        with pytest.raises(ValueError, match="tiles"):
            remover.process_tiled(image=torch.rand(32, 32), tiles=0)

    def test_invalid_overlap(self, remover: UniversalStripeRemover) -> None:
        with pytest.raises(ValueError, match="overlap"):
            remover.process_tiled(image=torch.rand(32, 32), tiles=2, overlap=-1)

    @pytest.mark.parametrize("overlap", [0.5, True, np.nan])
    def test_invalid_overlap_type(
        self,
        remover: UniversalStripeRemover,
        overlap: object,
    ) -> None:
        with pytest.raises(ValueError, match="overlap"):
            remover.process_tiled(
                image=torch.rand(32, 32),
                tiles=2,
                overlap=overlap,  # type: ignore[arg-type]
            )

    def test_tile_mus_length_error_restores_mus(
        self, remover: UniversalStripeRemover
    ) -> None:
        original_mu1, original_mu2 = remover.mu1, remover.mu2

        with pytest.raises(ValueError, match="tile_mus"):
            remover.process_tiled(
                image=torch.rand(8, 8),
                tiles=2,
                iterations=1,
                overlap=0,
                tile_mus=[(1 / 6, 1 / 300)],
            )

        assert remover.mu1 == original_mu1
        assert remover.mu2 == original_mu2

    @pytest.mark.parametrize(
        "tile_mus",
        [
            [1 / 6, 1 / 300, 1 / 5, 1 / 240],
            [(1 / 6, 1 / 300, 1 / 5)] * 4,
            [("bad", 1 / 300)] * 4,
            [(True, 1 / 300)] * 4,
            [(np.nan, 1 / 300)] * 4,
            [(0.1, np.inf)] * 4,
            [(0.0, 1 / 300)] * 4,
            [(-0.1, 1 / 300)] * 4,
        ],
    )
    def test_malformed_tile_mus_raise_value_error(
        self,
        remover: UniversalStripeRemover,
        tile_mus: object,
    ) -> None:
        with pytest.raises(ValueError, match="tile_mus"):
            remover.process_tiled(
                image=torch.rand(8, 8),
                tiles=2,
                iterations=1,
                overlap=0,
                tile_mus=tile_mus,  # type: ignore[arg-type]
            )

    def test_tile_mus_validated_when_tiles_one(
        self,
        remover: UniversalStripeRemover,
    ) -> None:
        with pytest.raises(ValueError, match="tile_mus"):
            remover.process_tiled(
                image=torch.rand(8, 8),
                tiles=1,
                iterations=1,
                tile_mus=[(np.nan, 1 / 300)],
            )

    @pytest.mark.parametrize(
        ("shape", "tile_mus"),
        [
            ((1, 8), [(float("nan"), 0.1)] * 16),
            ((3, 8), [0.1] * 16),
            ((3, 8), [(True, 0.1)] * 16),
        ],
    )
    def test_malformed_tile_mus_raise_on_fallback_dimensions(
        self,
        remover: UniversalStripeRemover,
        shape: tuple[int, int],
        tile_mus: object,
    ) -> None:
        with pytest.raises(ValueError, match="tile_mus"):
            remover.process_tiled(
                image=torch.rand(shape),
                tiles=4,
                iterations=1,
                overlap=0,
                tile_mus=tile_mus,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("shape", [(1, 8), (3, 8)])
    def test_valid_tile_mus_raise_when_tiles_cannot_be_applied(
        self,
        remover: UniversalStripeRemover,
        shape: tuple[int, int],
    ) -> None:
        with pytest.raises(ValueError, match="cannot be applied"):
            remover.process_tiled(
                image=torch.rand(shape),
                tiles=4,
                iterations=1,
                overlap=0,
                tile_mus=[(1 / 6, 1 / 300)] * 16,
            )

    def test_tile_mus_restore_after_tile_processing_error(
        self,
        remover: UniversalStripeRemover,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        original_mu1, original_mu2 = remover.mu1, remover.mu2

        def fail_solve(**_: object) -> SolveResult:
            raise RuntimeError("forced tile failure")

        monkeypatch.setattr(remover, "_run_solver", fail_solve)

        with pytest.raises(RuntimeError, match="forced tile failure"):
            remover.process_tiled(
                image=torch.rand(8, 8),
                tiles=2,
                iterations=1,
                overlap=0,
                tile_mus=[(1 / 6, 1 / 300)] * 4,
            )

        assert remover.mu1 == original_mu1
        assert remover.mu2 == original_mu2

    def test_tile_mus_processes_tiles_in_one_batch(
        self,
        remover: UniversalStripeRemover,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        calls: list[dict[str, object]] = []

        def fake_solve(**kwargs: object) -> SolveResult:
            data = kwargs["data"]
            mu1 = kwargs.get("mu1")
            mu2 = kwargs.get("mu2")
            assert isinstance(data, torch.Tensor)
            assert isinstance(mu1, torch.Tensor)
            assert isinstance(mu2, torch.Tensor)
            calls.append(
                {
                    "shape": tuple(data.shape),
                    "mu1": mu1.detach().cpu().clone(),
                    "mu2": mu2.detach().cpu().clone(),
                }
            )
            return SolveResult(clean=data.cpu(), iterations=1)

        monkeypatch.setattr(remover, "_run_solver", fake_solve)

        tile_mus = [
            (1 / 6, 1 / 300),
            (1 / 5, 1 / 240),
            (1 / 4, 1 / 180),
            (1 / 3, 1 / 60),
        ]
        result = remover.process_tiled(
            image=torch.rand(8, 8),
            tiles=2,
            iterations=1,
            overlap=0,
            tile_mus=tile_mus,
        )

        assert result.shape == (8, 8)
        assert len(calls) == 1
        assert calls[0]["shape"][0] == 4
        assert torch.allclose(
            calls[0]["mu1"].reshape(-1),
            torch.tensor([1 / 6, 1 / 5, 1 / 4, 1 / 3]),
        )
        assert torch.allclose(
            calls[0]["mu2"].reshape(-1),
            torch.tensor([1 / 300, 1 / 240, 1 / 180, 1 / 60]),
        )


@pytest.mark.parametrize("method", ("process", "process_tiled"))
@pytest.mark.parametrize("dtype", (">f4", ">f8", ">u2", ">i4"))
@pytest.mark.parametrize("flipped", (False, True))
def test_numpy_byte_order_matches_native_input(
    method: str, dtype: str, flipped: bool
) -> None:
    image = np.arange(13 * 17).reshape(13, 17).astype(dtype)
    if flipped:
        image = image[::-1]
    original = image.copy()
    native = image.astype(image.dtype.newbyteorder("="))
    remover = UniversalStripeRemover(device="cpu", directions=[0])
    process = getattr(remover, method)
    kwargs = {"tiles": 2, "overlap": 2} if method == "process_tiled" else {}

    result = process(image, iterations=7, **kwargs)
    expected = process(native, iterations=7, **kwargs)

    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    np.testing.assert_array_equal(image, original)
    assert image.dtype == original.dtype


def test_manual_api_accepts_numpy_directions_read_only_and_longdouble() -> None:
    image = np.random.default_rng(0).random((16, 16))
    remover = UniversalStripeRemover(directions=np.arange(2), device="cpu")
    expected = remover.process(image, iterations=5)
    read_only = image.copy()
    read_only.flags.writeable = False

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        actual = remover.process(read_only, iterations=5)
    extended = remover.process(image.astype(np.longdouble), iterations=5)

    assert remover.directions == (0, 1)
    assert torch.equal(actual, expected)
    assert torch.equal(extended, expected)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_manual_api_accepts_float64_on_mps() -> None:
    image = np.random.default_rng(0).random((16, 16))
    result = UniversalStripeRemover(device="mps").process(image, iterations=5)
    expected = UniversalStripeRemover(device="cpu").process(image, iterations=5)
    assert result.dtype == torch.float32
    np.testing.assert_allclose(result.numpy(), expected.numpy(), atol=1e-4)


@pytest.mark.parametrize("directions", ((0,), (0, 1, 2)))
def test_bands_of_rows_do_not_change_the_result(
    monkeypatch: pytest.MonkeyPatch, directions: tuple[int, ...]
) -> None:
    image = np.random.default_rng(0).random((2, 150, 40))
    remover = UniversalStripeRemover(directions=directions, device="cpu")
    whole = remover.process(image, iterations=40)

    monkeypatch.setattr(solver, "MIN_BAND_PIXELS", 1)
    monkeypatch.setattr(solver, "BAND_ROWS", 32)

    assert torch.equal(remover.process(image, iterations=40), whole)
