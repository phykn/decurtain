import time
from dataclasses import dataclass

import numpy as np
import torch

from .adaptive import AdaptiveParams, estimate_adaptive_params, estimate_tile_mus
from .adaptive.analysis import extract_high_pass
from .adaptive.drift import restore_scene_drift
from .adaptive.profiles import MIN_PROFILE_REPETITION, project
from .adaptive.refine import RefineResult, refine_clean
from .adaptive.structure import extract_sparse_profile_structure
from .core import UniversalStripeRemover
from .preprocess import prepare_solver_gray, resize_to_shape, validate_process_size

AUTOMATIC_ITERATIONS = 1000
AUTOMATIC_TILES = 2
AUTOMATIC_OVERLAP = 64
AUTOMATIC_MIN_TILE_SIDE = 3
AUTOMATIC_FULL_FRAME_MAX_SIDE = 128
AUTOMATIC_MIN_CONFIDENCE = 0.1
AUTOMATIC_RESIZED_REFINEMENT_PASSES = 8
AUTOMATIC_CPU_MAX_PIXELS = 128 * 128
AUTOMATIC_MIN_WORKING_REDUCTION = 0.2
AUTOMATIC_MAX_RESIZED_RESIDUAL_RATIO = 0.5
AUTOMATIC_MIN_STRIPE_EVIDENCE = 0.02
AUTOMATIC_REGION_SIDE = 256
AUTOMATIC_MIN_REGIONS = 4


@dataclass(frozen=True)
class AutomaticResult:
    clean: np.ndarray
    directions: tuple[int, ...]
    mu1: float
    mu2: float
    confidence: float
    elapsed_seconds: float


def automatic_clean(
    gray: np.ndarray,
    *,
    process_size: int | None = None,
    proj: bool,
) -> AutomaticResult:
    process_size_value = validate_process_size(process_size)
    values = _validate_gray(gray)
    if min(values.shape) < 2 or float(np.ptp(values)) < 1e-12:
        return AutomaticResult(
            clean=_clip_or_copy(values, proj),
            directions=(),
            mu1=0.25,
            mu2=0.01,
            confidence=0.0,
            elapsed_seconds=0.0,
        )

    started = time.perf_counter()
    params = estimate_adaptive_params(values)
    if not _has_stripe_evidence(params):
        params = _estimate_regional_params(values) or params
    prepared = None
    if _has_stripe_evidence(params):
        prepared = _prepare_solver_input(
            values,
            directions=params.directions,
            proj=proj,
        )
    if prepared is None:
        clean, directions = values, ()
    else:
        solver_values, preserved_structure = prepared
        directions = params.directions
        solved = _solve_at_best_resolution(
            solver_values,
            params=params,
            process_size=process_size_value,
            proj=proj,
        )
        clean = solved + preserved_structure
    return AutomaticResult(
        clean=_clip_or_copy(clean, proj),
        directions=directions,
        mu1=params.mu1,
        mu2=params.mu2,
        confidence=params.confidence,
        elapsed_seconds=time.perf_counter() - started,
    )


def _clip_or_copy(values: np.ndarray, proj: bool) -> np.ndarray:
    return np.clip(values, 0.0, 1.0) if proj else values.copy()


def _solve_at_best_resolution(
    values: np.ndarray,
    *,
    params: AdaptiveParams,
    process_size: int | None,
    proj: bool,
) -> np.ndarray:
    """Solve at the requested size, or natively when that size is not safe."""
    working_values = prepare_solver_gray(gray=values, process_size=process_size)
    if _can_use_working_resolution(
        native_values=values,
        working_values=working_values,
        directions=params.directions,
    ):
        refined = _solve_and_refine(
            native_values=values,
            working_values=working_values,
            mu1=params.mu1,
            mu2=params.mu2,
            directions=params.directions,
            proj=proj,
        )
        if not refined.limited and _working_result_is_safe(
            source=values,
            clean=refined.clean,
            directions=params.directions,
        ):
            return refined.clean
    return _solve_and_refine(
        native_values=values,
        working_values=values,
        mu1=params.mu1,
        mu2=params.mu2,
        directions=params.directions,
        proj=proj,
    ).clean


def _has_stripe_evidence(params: AdaptiveParams) -> bool:
    return (
        bool(params.directions)
        and params.confidence >= AUTOMATIC_MIN_CONFIDENCE
        and params.stripe_evidence >= AUTOMATIC_MIN_STRIPE_EVIDENCE
        and params.profile_repetition >= MIN_PROFILE_REPETITION
    )


def _estimate_regional_params(values: np.ndarray) -> AdaptiveParams | None:
    """Look for one stripe direction shared by most regions of a large image.

    Curtaining that changes from grain to grain cancels out in line averages over
    a large field of view, although every region shows it clearly.
    """
    row_count, col_count = (
        max(1, round(side / AUTOMATIC_REGION_SIDE)) for side in values.shape
    )
    if row_count * col_count < AUTOMATIC_MIN_REGIONS:
        return None
    accepted: dict[int, list[AdaptiveParams]] = {}
    for band in np.array_split(values, row_count, axis=0):
        for region in np.array_split(band, col_count, axis=1):
            params = estimate_adaptive_params(region)
            if _has_stripe_evidence(params):
                accepted.setdefault(params.directions[0], []).append(params)
    if not accepted:
        return None

    mode, votes = max(accepted.items(), key=lambda item: len(item[1]))
    if len(votes) <= row_count * col_count / 2:
        return None
    return AdaptiveParams(
        directions=(mode,),
        mu1=float(np.median([vote.mu1 for vote in votes])),
        mu2=float(np.median([vote.mu2 for vote in votes])),
        confidence=float(np.median([vote.confidence for vote in votes])),
        stripe_evidence=float(np.median([vote.stripe_evidence for vote in votes])),
        profile_repetition=min(vote.profile_repetition for vote in votes),
    )


def _solve_and_refine(
    *,
    native_values: np.ndarray,
    working_values: np.ndarray,
    mu1: float,
    mu2: float,
    directions: tuple[int, ...],
    proj: bool,
) -> RefineResult:
    tiles = _select_tile_count(working_values.shape)
    tile_mus = (
        estimate_tile_mus(
            native_values,
            tiles=tiles,
            directions=directions,
        )
        if tiles > 1
        else None
    )
    remover = UniversalStripeRemover(
        mu1=mu1,
        mu2=mu2,
        directions=directions,
        device="cpu" if working_values.size <= AUTOMATIC_CPU_MAX_PIXELS else None,
    )
    solver_clean = remover.process_tiled(
        np.asarray(working_values, dtype=np.float32),
        tiles=tiles,
        iterations=AUTOMATIC_ITERATIONS,
        overlap=AUTOMATIC_OVERLAP,
        proj=proj,
        tile_mus=tile_mus,
    ).numpy()
    is_resized = working_values.shape != native_values.shape
    if is_resized:
        working_correction = working_values - solver_clean
        solver_clean = native_values - resize_to_shape(
            working_correction,
            shape=native_values.shape,
        )
    solver_clean = restore_scene_drift(
        gray=native_values,
        clean=np.asarray(solver_clean, dtype=np.float64),
        directions=directions,
    )
    refinement_passes = AUTOMATIC_RESIZED_REFINEMENT_PASSES if is_resized else 1
    return refine_clean(
        gray=native_values,
        clean=solver_clean,
        directions=directions,
        proj=proj,
        passes=refinement_passes,
    )


def _working_result_is_safe(
    *,
    source: np.ndarray,
    clean: np.ndarray,
    directions: tuple[int, ...],
) -> bool:
    source_high_pass = extract_high_pass(torch.as_tensor(source, dtype=torch.float32))
    clean_high_pass = extract_high_pass(torch.as_tensor(clean, dtype=torch.float32))
    for mode in directions:
        source_rms = float(project(source_high_pass, mode).square().mean().sqrt())
        clean_rms = float(project(clean_high_pass, mode).square().mean().sqrt())
        if clean_rms > source_rms * AUTOMATIC_MAX_RESIZED_RESIDUAL_RATIO:
            return False
    return True


def _can_use_working_resolution(
    *,
    native_values: np.ndarray,
    working_values: np.ndarray,
    directions: tuple[int, ...],
) -> bool:
    if working_values.shape == native_values.shape:
        return False
    reduction = 1.0 - working_values.size / native_values.size
    return reduction >= AUTOMATIC_MIN_WORKING_REDUCTION and _preserves_directions(
        working_values, directions=directions
    )


def _preserves_directions(
    values: np.ndarray,
    *,
    directions: tuple[int, ...],
) -> bool:
    working_params = estimate_adaptive_params(values)
    return all(mode in working_params.directions for mode in directions)


def _select_tile_count(shape: tuple[int, int]) -> int:
    if max(shape) <= AUTOMATIC_FULL_FRAME_MAX_SIDE:
        return 1
    core_shape = tuple((dim + AUTOMATIC_TILES - 1) // AUTOMATIC_TILES for dim in shape)
    if min(core_shape) < AUTOMATIC_MIN_TILE_SIDE:
        return 1
    return AUTOMATIC_TILES


def _prepare_solver_input(
    values: np.ndarray,
    *,
    directions: tuple[int, ...],
    proj: bool,
) -> tuple[np.ndarray, np.ndarray] | None:
    source = torch.as_tensor(values, dtype=torch.float32)
    structures = [extract_sparse_profile_structure(source, mode) for mode in directions]
    nonempty = [
        structure
        for structure in structures
        if float(structure.abs().max().item()) > 0.0
    ]
    # Projected sparse structures can overlap across modes. Preserve the input
    # rather than risk subtracting the same scene edge more than once.
    if len(directions) > 1 and nonempty:
        return None
    if not nonempty:
        return values, np.zeros_like(values)

    structure = nonempty[0].cpu().numpy().astype(np.float64)
    solver_values = values - structure
    # Edges along the whole image only add to its range. If the range grows without
    # them, they come from local grains or pores, and subtracting their average
    # would imprint it on the rows beside those.
    if float(np.ptp(solver_values)) > float(np.ptp(values)) + 1e-9:
        return values, np.zeros_like(values)
    if proj:
        shift = (float(solver_values.min()) + float(solver_values.max()) - 1.0) / 2.0
        solver_values = solver_values - shift
        structure = structure + shift
    return solver_values, structure


def _validate_gray(gray: np.ndarray) -> np.ndarray:
    try:
        array = np.asarray(gray)
    except (TypeError, ValueError):
        raise TypeError("gray must be a numeric array.") from None
    if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
        raise TypeError("gray must be a numeric array.")
    if array.ndim != 2 or 0 in array.shape:
        raise ValueError("gray must be a non-empty two-dimensional array.")
    values = np.asarray(array, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("gray must contain only finite values.")
    return values
