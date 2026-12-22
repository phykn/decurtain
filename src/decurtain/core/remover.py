import math
import numbers
from collections.abc import Sequence

import numpy as np
import torch

from .solver import SolveResult, solve_pdhg
from .tiling import TileGrid


DIRECTION_MODES = (0, 1, 2, 3, 4)


class UniversalStripeRemover:
    """Remove stripe noise from grayscale images with a PDHG solver."""

    def __init__(
        self,
        mu1: float = 1 / 3,
        mu2: float = 1 / 300,
        device: torch.device | str | None = None,
        directions: Sequence[int] | None = None,
    ) -> None:
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.mu1 = self._validate_positive_real(name="mu1", value=mu1)
        self.mu2 = self._validate_positive_real(name="mu2", value=mu2)
        self.directions = self._validate_directions(directions)
        self.tau = 0.35
        self.sigma = 0.35

    def process(
        self,
        image: torch.Tensor | np.ndarray,
        iterations: int = 500,
        proj: bool = True,
        verbose: bool = False,
    ) -> torch.Tensor:
        """Remove stripes from a grayscale image or batch.

        Args:
            image: Input tensor/array with shape ``(H, W)`` or ``(N, H, W)``.
            iterations: Number of PDHG iterations.
            proj: Whether to project the clean component onto ``[0, 1]``.
            verbose: Whether to print iteration progress.

        Returns:
            Clean estimate with the same rank as ``image``.
        """
        return self._process_with_info(
            image,
            iterations=iterations,
            proj=proj,
            verbose=verbose,
        ).clean

    def _process_with_info(
        self,
        image: torch.Tensor | np.ndarray,
        *,
        iterations: int,
        proj: bool,
        verbose: bool = False,
    ) -> SolveResult:
        self._validate_solver_params(iterations=iterations)

        input_tensor = self._prepare_image(image)

        if input_tensor.dim() not in {2, 3} or 0 in input_tensor.shape:
            raise ValueError("image must have shape (H, W) or (N, H, W).")
        if min(input_tensor.shape[-2:]) < 2:
            clean = self._make_solver_bypass_result(image=input_tensor, proj=proj)
            return SolveResult(clean=clean, iterations=0)

        squeeze_batch = input_tensor.dim() == 2
        if squeeze_batch:
            input_tensor = input_tensor.unsqueeze(0)

        result = self._run_solver(
            data=input_tensor,
            iterations=iterations,
            proj=proj,
            verbose=verbose,
        )
        clean = (result.clean.squeeze(0) if squeeze_batch else result.clean).cpu()
        return SolveResult(clean=clean, iterations=result.iterations)

    def process_tiled(
        self,
        image: torch.Tensor | np.ndarray,
        tiles: int = 1,
        iterations: int = 500,
        overlap: int = 64,
        proj: bool = True,
        verbose: bool = False,
        tile_mus: Sequence[tuple[float, float]] | None = None,
    ) -> torch.Tensor:
        """Remove stripes from a grayscale image tile-by-tile.

        Args:
            image: Input tensor/array with shape ``(H, W)`` or ``(1, H, W)``.
            tiles: Number of tiles per image side.
            iterations: Number of PDHG iterations per tile.
            overlap: Overlap width in pixels before cosine blending.
            proj: Whether to project the clean component onto ``[0, 1]``.
            verbose: Whether to print iteration progress.
            tile_mus: Optional ``(mu1, mu2)`` values in row-major tile order.

        Returns:
            A tensor with shape ``(H, W)``.
        """
        self._validate_solver_params(iterations=iterations)
        self._validate_tiling_params(tiles=tiles, overlap=overlap)

        input_tensor = self._prepare_image(image)

        if 0 in input_tensor.shape:
            raise ValueError("image must have shape (H, W) or (1, H, W).")
        if input_tensor.dim() == 2:
            image_2d = input_tensor
        elif input_tensor.dim() == 3 and input_tensor.shape[0] == 1:
            image_2d = input_tensor.squeeze(0)
        else:
            raise ValueError("image must have shape (H, W) or (1, H, W).")

        tile_mu_values = None
        if tile_mus is not None:
            tile_mu_values = self._validate_tile_mus(
                tile_mus=tile_mus,
                expected_count=tiles * tiles,
            )

        orig_h, orig_w = image_2d.shape
        if min(orig_h, orig_w) < 2:
            if tile_mu_values is not None:
                raise ValueError(
                    "tile_mus cannot be applied to tiles smaller than 2x2."
                )
            return self._make_solver_bypass_result(image=image_2d, proj=proj)

        grid = TileGrid.from_image(image_2d, tiles, overlap) if tiles > 1 else None
        if grid is None and tiles > 1 and tile_mu_values is not None:
            raise ValueError("tile_mus cannot be applied to tiles smaller than 2x2.")
        data = grid.batch if grid is not None else image_2d.unsqueeze(0)

        if verbose and grid is not None:
            tile_h, tile_w = data.shape[-2:]
            print(
                f"Tiling {tiles}x{tiles}: {tiles * tiles} tiles of "
                f"{tile_h}x{tile_w}, overlap={grid.overlap}"
            )

        mu1 = mu2 = None
        if tile_mu_values is not None:
            mus = torch.as_tensor(tile_mu_values, dtype=data.dtype)
            mu1, mu2 = mus[:, 0], mus[:, 1]
        clean = self._run_solver(
            data=data,
            iterations=iterations,
            proj=proj,
            verbose=verbose,
            mu1=mu1,
            mu2=mu2,
        ).clean
        return (grid.merge(clean) if grid is not None else clean.squeeze(0)).cpu()

    @staticmethod
    def _validate_tile_mus(
        tile_mus: Sequence[tuple[float, float]],
        expected_count: int,
    ) -> list[tuple[float, float]]:
        try:
            count = len(tile_mus)
        except TypeError as exc:
            raise ValueError(
                "tile_mus must be a sequence of (mu1, mu2) pairs."
            ) from exc
        if count != expected_count:
            raise ValueError("tile_mus length must match the number of tiles.")

        validated = []
        for entry in tile_mus:
            if (
                not isinstance(entry, Sequence)
                or isinstance(entry, (str, bytes))
                or len(entry) != 2
            ):
                raise ValueError("tile_mus entries must be 2-item numeric pairs.")
            mu1, mu2 = entry
            if (
                isinstance(mu1, bool)
                or isinstance(mu2, bool)
                or not isinstance(mu1, numbers.Real)
                or not isinstance(mu2, numbers.Real)
            ):
                raise ValueError("tile_mus entries must be finite numeric pairs.")
            mu1_float = float(mu1)
            mu2_float = float(mu2)
            if (
                not math.isfinite(mu1_float)
                or not math.isfinite(mu2_float)
                or mu1_float <= 0
                or mu2_float <= 0
            ):
                raise ValueError("tile_mus entries must be positive finite pairs.")
            validated.append((mu1_float, mu2_float))
        return validated

    def _run_solver(
        self,
        data: torch.Tensor,
        iterations: int,
        proj: bool,
        verbose: bool,
        mu1: torch.Tensor | float | None = None,
        mu2: torch.Tensor | float | None = None,
    ) -> SolveResult:
        return solve_pdhg(
            data=data,
            directions=self.directions,
            mu1=self.mu1 if mu1 is None else mu1,
            mu2=self.mu2 if mu2 is None else mu2,
            device=self.device,
            tau=self.tau,
            sigma=self.sigma,
            iterations=iterations,
            proj=proj,
            verbose=verbose,
        )

    @staticmethod
    def _make_solver_bypass_result(*, image: torch.Tensor, proj: bool) -> torch.Tensor:
        clean = image.clone()
        if proj:
            clean.clamp_(min=0, max=1)
        return clean.cpu()

    @staticmethod
    def _validate_solver_params(iterations: int) -> None:
        if (
            isinstance(iterations, bool)
            or not isinstance(iterations, numbers.Integral)
            or iterations <= 0
        ):
            raise ValueError(
                f"iterations must be a positive integer, got {iterations}."
            )

    @staticmethod
    def _validate_tiling_params(tiles: int, overlap: int) -> None:
        if (
            isinstance(tiles, bool)
            or not isinstance(tiles, numbers.Integral)
            or tiles <= 0
        ):
            raise ValueError(f"tiles must be a positive integer, got {tiles}.")
        if (
            isinstance(overlap, bool)
            or not isinstance(overlap, numbers.Integral)
            or overlap < 0
        ):
            raise ValueError(f"overlap must be a non-negative integer, got {overlap}.")

    @staticmethod
    def _validate_positive_real(*, name: str, value: object) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, numbers.Real)
            or not math.isfinite(float(value))
            or value <= 0
        ):
            raise ValueError(f"{name} must be a positive finite number, got {value}.")
        return float(value)

    @staticmethod
    def _validate_directions(directions: Sequence[int] | None) -> tuple[int, ...]:
        message = "directions must contain integers in the range 0..4."
        if directions is None:
            return DIRECTION_MODES
        if not isinstance(directions, (Sequence, np.ndarray)):
            raise ValueError("directions must be None or a sequence of integers.")

        try:
            values = tuple(directions)
        except TypeError as exc:
            raise ValueError(
                "directions must be None or a sequence of integers."
            ) from exc

        if not values:
            raise ValueError("directions must not be empty.")
        for mode in values:
            if not isinstance(mode, numbers.Integral) or isinstance(mode, bool):
                raise ValueError(message)
            if mode not in DIRECTION_MODES:
                raise ValueError(message)
        if len(set(values)) != len(values):
            raise ValueError("directions must not contain duplicates.")
        return tuple(int(mode) for mode in values)

    def _prepare_image(self, image: torch.Tensor | np.ndarray) -> torch.Tensor:
        if isinstance(image, np.ndarray):
            if not image.dtype.isnative:
                image = image.astype(image.dtype.newbyteorder("="))
            if image.dtype == np.longdouble:
                image = image.astype(np.float64)
            if not image.flags.writeable or any(s < 0 for s in image.strides):
                image = image.copy()
        tensor = image if isinstance(image, torch.Tensor) else torch.as_tensor(image)
        if tensor.is_complex():
            raise ValueError("image must contain real values.")
        if not tensor.is_floating_point():
            tensor = tensor.to(dtype=torch.float32)
        if not torch.isfinite(tensor).all():
            raise ValueError("image must not contain NaN or Inf values.")
        if torch.device(self.device).type == "mps" and tensor.dtype == torch.float64:
            tensor = tensor.to(dtype=torch.float32)  # MPS has no float64.
        return tensor
