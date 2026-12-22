import inspect
import warnings

import numpy as np
import pytest

import decurtain.ops as decurtain_ops
from decurtain import decurtain, preprocess


@pytest.fixture()
def gray_image() -> np.ndarray:
    """32x32 smooth gradient with synthetic horizontal stripes."""
    rng = np.random.default_rng(42)
    base = np.linspace(0, 1, 32).reshape(1, -1).repeat(32, axis=0)
    stripe = np.zeros_like(base)
    stripe[10, :] = 0.3
    stripe[20, :] = -0.2
    return np.clip(base + stripe + rng.normal(0, 0.01, base.shape), 0, 1)


class TestDecurtain:
    def test_decurtain_has_only_automatic_options(self) -> None:
        signature = inspect.signature(decurtain)

        assert tuple(signature.parameters) == ("image", "process_size", "proj")

    @pytest.mark.parametrize(
        "old_name",
        [
            "adaptive",
            "mu1",
            "mu2",
            "iterations",
            "tol",
            "tiles",
            "overlap",
            "device",
            "verbose",
            "directions",
        ],
    )
    def test_removed_wrapper_arguments_raise_type_error(self, old_name: str) -> None:
        with pytest.raises(TypeError):
            decurtain(np.ones((8, 8)), **{old_name: 1})

    def test_wrapper_forwards_native_gray_and_process_size_once(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        calls: list[tuple[tuple[int, int], int | None, bool]] = []

        def fake_automatic_clean(
            gray: np.ndarray,
            *,
            process_size: int | None,
            proj: bool,
        ) -> object:
            calls.append((gray.shape, process_size, proj))
            return type("Result", (), {"clean": gray - 0.1})()

        monkeypatch.setattr(decurtain_ops, "automatic_clean", fake_automatic_clean)

        image = np.linspace(0.0, 1.0, 12 * 18).reshape(12, 18)
        result = decurtain(image, process_size=9, proj=False)

        assert calls == [((12, 18), 9, False)]
        assert result.shape == image.shape

    def test_wrapper_normalizes_input_and_restores_float_dtype(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        seen: dict[str, object] = {}

        def fake_automatic_clean(
            gray: np.ndarray, *, process_size: int | None, proj: bool
        ) -> object:
            seen["dtype"] = gray.dtype
            seen["minimum"] = float(gray.min())
            seen["maximum"] = float(gray.max())
            return type("Result", (), {"clean": gray.copy()})()

        monkeypatch.setattr(decurtain_ops, "automatic_clean", fake_automatic_clean)

        image = np.linspace(20.0, 120.0, 16 * 16, dtype=np.float32).reshape(16, 16)
        result = decurtain(image)

        assert seen == {
            "dtype": np.dtype(np.float64),
            "minimum": 0.0,
            "maximum": 1.0,
        }
        assert result.dtype == image.dtype
        assert np.allclose(result, image)

    @pytest.mark.parametrize(
        ("dtype", "values"),
        [
            (
                np.int64,
                (np.iinfo(np.int64).min, np.iinfo(np.int64).max),
            ),
            (
                np.uint64,
                (np.iinfo(np.uint64).min, np.iinfo(np.uint64).max),
            ),
        ],
    )
    def test_identity_correction_preserves_64_bit_integer_endpoints_without_warning(
        self,
        monkeypatch: pytest.MonkeyPatch,
        dtype: type[np.integer],
        values: tuple[int, int],
    ) -> None:
        def fake_automatic_clean(
            gray: np.ndarray, *, process_size: int | None, proj: bool
        ) -> object:
            return type("Result", (), {"clean": gray.copy()})()

        monkeypatch.setattr(decurtain_ops, "automatic_clean", fake_automatic_clean)
        image = np.array([values, values], dtype=dtype)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = decurtain(image)

        assert result.dtype == image.dtype
        assert np.array_equal(result, image)

    @pytest.mark.parametrize("dtype", [np.int64, np.uint64])
    def test_nonzero_correction_does_not_wrap_64_bit_integer_maximum(
        self,
        monkeypatch: pytest.MonkeyPatch,
        dtype: type[np.integer],
    ) -> None:
        info = np.iinfo(dtype)

        def fake_automatic_clean(
            gray: np.ndarray, *, process_size: int | None, proj: bool
        ) -> object:
            clean = gray.copy()
            clean[1, 0] = max(0.0, clean[1, 0] - 0.1)
            return type("Result", (), {"clean": clean})()

        monkeypatch.setattr(decurtain_ops, "automatic_clean", fake_automatic_clean)
        image = np.array(
            [[info.min, info.max], [info.max // 2, info.min]],
            dtype=dtype,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = decurtain(image)

        assert result[0, 1] == info.max
        assert result[0, 1] != info.min

    def test_cross_zero_extreme_float_range_has_finite_normalization_and_inverse(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        seen: dict[str, float] = {}

        def fake_automatic_clean(
            gray: np.ndarray, *, process_size: int | None, proj: bool
        ) -> object:
            assert np.isfinite(gray).all()
            seen["minimum"] = float(gray.min())
            seen["maximum"] = float(gray.max())
            clean = gray.copy()
            clean[1, 0] -= 0.1
            return type("Result", (), {"clean": clean})()

        monkeypatch.setattr(decurtain_ops, "automatic_clean", fake_automatic_clean)
        image = np.array(
            [[-1e308, 1e308], [-5e307, 5e307]],
            dtype=np.float64,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = decurtain(image)

        assert seen == {"minimum": 0.0, "maximum": 1.0}
        assert np.isfinite(result).all()
        assert result[0, 0] == image[0, 0]
        assert result[0, 1] == image[0, 1]
        assert result[1, 0] == pytest.approx(-7e307)

    def test_grayscale_float64(self, gray_image: np.ndarray) -> None:
        result = decurtain(gray_image)

        assert result.shape == gray_image.shape
        assert result.dtype == gray_image.dtype

    def test_process_size_is_forwarded_without_resizing_wrapper_input(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        calls: list[tuple[tuple[int, int], int | None]] = []

        def fake_automatic_clean(
            gray: np.ndarray,
            *,
            process_size: int | None,
            proj: bool,
        ) -> object:
            calls.append((gray.shape, process_size))
            return type("Result", (), {"clean": gray - 0.25})()

        monkeypatch.setattr(decurtain_ops, "automatic_clean", fake_automatic_clean)

        image = np.linspace(0.0, 1.0, 16 * 20, dtype=np.float64).reshape(16, 20)
        result = decurtain(image, process_size=10, proj=False)

        assert calls == [((16, 20), 10)]
        assert result.shape == image.shape
        assert np.allclose(result, image - 0.25)

    @pytest.mark.parametrize("process_size", [None, 128])
    def test_process_size_is_forwarded_when_no_resize_is_needed(
        self,
        monkeypatch: pytest.MonkeyPatch,
        process_size: int | None,
    ) -> None:
        calls: list[int | None] = []

        def fake_automatic_clean(
            gray: np.ndarray,
            *,
            process_size: int | None,
            proj: bool,
        ) -> object:
            assert gray.shape == (80, 100)
            calls.append(process_size)
            return type("Result", (), {"clean": gray.copy()})()

        monkeypatch.setattr(decurtain_ops, "automatic_clean", fake_automatic_clean)

        image = np.random.default_rng(24).random((80, 100))
        result = decurtain(image, process_size=process_size)

        assert calls == [process_size]
        assert result.shape == image.shape
        assert np.allclose(result, image)

    def test_resize_to_shape_resizes_2d_images(self) -> None:
        image = np.random.default_rng(23).random((11, 13))
        result = preprocess.resize_to_shape(image, shape=(7, 9))

        assert result.shape == (7, 9)
        assert result.dtype == np.float64
        assert np.isfinite(result).all()

    def test_resize_to_shape_uses_cubic_interpolation(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        calls: list[dict[str, object]] = []

        def fake_resize(
            array: np.ndarray,
            *,
            dsize: tuple[int, int],
            interpolation: int,
        ) -> np.ndarray:
            calls.append({"dsize": dsize, "interpolation": interpolation})
            return np.zeros((dsize[1], dsize[0]), dtype=np.float64)

        monkeypatch.setattr(preprocess.cv2, "resize", fake_resize)

        result = preprocess.resize_to_shape(
            np.random.default_rng(25).random((11, 13)),
            shape=(7, 9),
        )

        assert result.shape == (7, 9)
        assert calls == [{"dsize": (9, 7), "interpolation": preprocess.cv2.INTER_CUBIC}]

    def test_rgb_uses_one_shared_luma_correction(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def fake_automatic_clean(
            gray: np.ndarray, *, process_size: int | None, proj: bool
        ) -> object:
            return type("Result", (), {"clean": gray - 0.125})()

        monkeypatch.setattr(decurtain_ops, "automatic_clean", fake_automatic_clean)

        image = np.linspace(0.0, 1.0, 12 * 18 * 3, dtype=np.float64).reshape(12, 18, 3)
        result = decurtain(image, process_size=9, proj=False)

        assert result.shape == image.shape
        assert np.allclose(result, image - 0.125)

    def test_projection_is_forwarded_and_applied(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        calls: list[bool] = []

        def fake_automatic_clean(
            gray: np.ndarray, *, process_size: int | None, proj: bool
        ) -> object:
            calls.append(proj)
            return type("Result", (), {"clean": gray - 0.75})()

        monkeypatch.setattr(decurtain_ops, "automatic_clean", fake_automatic_clean)

        image = np.linspace(0.0, 1.0, 8 * 8).reshape(8, 8)
        projected = decurtain(image, proj=True)
        unprojected = decurtain(image, proj=False)

        assert calls == [True, False]
        assert projected.min() >= 0.0
        assert projected.max() <= 1.0
        assert unprojected.min() < 0.0

    @pytest.mark.parametrize("process_size", [0, -1, 1.1, float("nan"), True])
    def test_invalid_process_size(self, process_size: object) -> None:
        with pytest.raises(ValueError, match="process_size"):
            decurtain(
                np.random.default_rng(21).random((8, 8)),
                process_size=process_size,  # type: ignore[arg-type]
            )

    def test_grayscale_uint8(self) -> None:
        image = (np.random.default_rng(1).random((32, 32)) * 255).astype(np.uint8)
        result = decurtain(image)

        assert result.dtype == np.uint8
        assert result.shape == image.shape

    def test_rgb(self) -> None:
        image = np.random.default_rng(2).random((32, 32, 3)).astype(np.float64)
        result = decurtain(image)

        assert result.shape == image.shape
        assert result.dtype == image.dtype

    def test_single_channel(self) -> None:
        image = np.random.default_rng(4).random((32, 32, 1)).astype(np.float32)
        result = decurtain(image)

        assert result.shape == image.shape
        assert result.dtype == image.dtype

    def test_constant_returns_copy_without_running_automatic(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def fail_automatic_clean(*_: object, **__: object) -> object:
            raise AssertionError("automatic_clean should not run for a constant image")

        monkeypatch.setattr(decurtain_ops, "automatic_clean", fail_automatic_clean)

        image = np.full((32, 32), 128, dtype=np.uint8)
        result = decurtain(image)

        assert np.array_equal(result, image)
        assert result is not image

    def test_nonconstant_subpicounit_range_runs_automatic_detection(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        seen: dict[str, float] = {}

        def fake_automatic_clean(
            gray: np.ndarray, *, process_size: int | None, proj: bool
        ) -> object:
            seen["minimum"] = float(gray.min())
            seen["maximum"] = float(gray.max())
            return type("Result", (), {"clean": gray.copy()})()

        monkeypatch.setattr(decurtain_ops, "automatic_clean", fake_automatic_clean)
        image = np.linspace(2e-13, 7e-13, 8 * 8, dtype=np.float64).reshape(8, 8)

        result = decurtain(image)

        assert seen == {"minimum": 0.0, "maximum": 1.0}
        assert np.array_equal(result, image)

    @pytest.mark.parametrize(
        "image",
        [
            np.random.default_rng(5).random((32, 32, 4)),
            np.random.default_rng(6).random(32),
            np.empty((0, 8)),
        ],
    )
    def test_invalid_shape(self, image: np.ndarray) -> None:
        with pytest.raises(ValueError, match="shape"):
            decurtain(image)

    @pytest.mark.parametrize(
        "image",
        [
            np.array([["bad"]]),
            np.array([[1.0 + 2.0j]]),
        ],
    )
    def test_invalid_numeric_type(self, image: np.ndarray) -> None:
        with pytest.raises(ValueError, match="numeric"):
            decurtain(image)

    def test_invalid_non_finite(self) -> None:
        image = np.random.default_rng(11).random((8, 8))
        image[0, 0] = np.inf

        with pytest.raises(ValueError, match="NaN or Inf"):
            decurtain(image)

    def test_reproducible_output_for_fixed_input(self, gray_image: np.ndarray) -> None:
        first = decurtain(gray_image)
        second = decurtain(gray_image)

        assert np.allclose(first, second, atol=1e-8)


@pytest.mark.parametrize("dtype", (np.uint8, np.uint16, np.int16))
def test_integer_output_is_rounded_without_a_brightness_bias(
    dtype: type[np.integer],
) -> None:
    cols = np.indices((64, 64))[1]
    offset = -110 if np.issubdtype(dtype, np.signedinteger) else 110
    image = (offset + 20 * (cols % 2) - 10).astype(dtype)

    result = decurtain(image)

    np.testing.assert_array_equal(result, np.full_like(image, offset))
