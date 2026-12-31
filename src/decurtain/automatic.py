import math
import time
from dataclasses import dataclass, replace

import numpy as np
import torch

from .adaptive import AdaptiveParams, estimate_adaptive_params
from .adaptive.analysis import extract_high_pass
from .adaptive.constants import ALL_DIRECTIONS
from .adaptive.drift import restore_scene_drift
from .adaptive.line_test import fill_gaps, remove_strong_lines
from .adaptive.lines import (
    MIN_SEARCH_SIDE,
    average_faint_stripes,
    find_half_angles,
    find_stripe_angle,
    is_level,
    join_halves,
    lines_continue,
    make_upright,
    split_image,
    undo_upright,
)
from .adaptive.pores import fill_narrow_pores
from .adaptive.profiles import project
from .adaptive.structure import extract_sparse_profile_structure
from .adaptive.whole_lines import has_fine_stripes, remove_whole_lines
from .core import UniversalStripeRemover
from .preprocess import (
    find_frame,
    prepare_solver_gray,
    resize_to_shape,
    validate_process_size,
)

AUTOMATIC_MU1 = 1 / 4
AUTOMATIC_MU2 = 1 / 300
AUTOMATIC_ITERATIONS = 500
# The squared norm of the operator on the stripes is 5, against 8 on the clean image.
# That allows a dual step 8 / 5 times as long, which saves a third of the iterations.
AUTOMATIC_STRIPE_SIGMA = 0.56
AUTOMATIC_CPU_MAX_PIXELS = 128 * 128
AUTOMATIC_MIN_WORKING_REDUCTION = 0.2
AUTOMATIC_MAX_RESIZED_RESIDUAL_RATIO = 0.5
# Relative to the strength that averaging removed.
AUTOMATIC_MAX_SOLVER_CHANGE = 1.05
# Grains and pores alone rarely reach this.
AUTOMATIC_MIN_STRIPE_EVIDENCE = 0.18


@dataclass(frozen=True)
class AutomaticResult:
    """Clean image and the stripes that were removed.

    ``angle`` is the angle of faint stripes in degrees from vertical. ``directions``
    lists the solver directions, seen with those stripes turned upright. An image
    cleaned by halves has no single angle, and the other values are from its first half.
    ``side_angles`` are the angles in radians on both sides of the image.
    """

    clean: np.ndarray
    directions: tuple[int, ...]
    angle: float | None
    confidence: float
    elapsed_seconds: float
    side_angles: tuple[float, float] | None = None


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
            angle=None,
            confidence=0.0,
            elapsed_seconds=0.0,
        )

    started = time.perf_counter()
    source = values
    frame = find_frame(values)
    lines = remove_strong_lines(source[frame])
    filled = fill_gaps(lines.clean, lines.gaps)
    angle = find_stripe_angle(filled)
    inner, frame = frame, _extend_frame(source, frame, filled, angle, lines.angle)
    if frame != inner and (angle is not None or lines.angle is not None):
        inner = frame
        lines = remove_strong_lines(source[frame])
        filled = fill_gaps(lines.clean, lines.gaps)
        angle = find_stripe_angle(filled)
    values = values.copy()
    values[inner] = filled
    result = _clean_region(
        values[frame],
        angle,
        process_size=process_size_value,
        proj=proj,
    )
    inside = result.clean
    if result.side_angles and not any(map(is_level, result.side_angles)):
        inside = remove_whole_lines(values[frame], inside, result.side_angles)
    clean = values.copy()
    clean[frame] = inside
    if result.directions:
        # Fine stripes hide some of the strong ones.
        clean[inner] = remove_strong_lines(clean[inner]).clean
    clean[inner] = np.where(lines.gaps, source[inner], clean[inner])
    if lines.angle is not None and not result.directions:
        result = replace(
            result,
            directions=(0,),
            angle=math.degrees(lines.angle),
            side_angles=(lines.angle, lines.angle),
        )
    return replace(
        result,
        clean=_clip_or_copy(clean, proj),
        elapsed_seconds=time.perf_counter() - started,
    )


def _extend_frame(
    values: np.ndarray,
    frame: tuple[slice, slice],
    inside: np.ndarray,
    angle: float | None,
    strong_angle: float | None,
) -> tuple[slice, slice]:
    """Take in the borders that have the stripes too, such as smooth layers.

    Without an angle, nothing tells a border from the scene, and all is taken in.
    """
    rows, cols = frame
    if values[frame].shape == values.shape:
        return frame
    angles = (angle, angle)
    if angle is None:
        found = find_half_angles(inside, angle)
        if found is not None:
            angles = found[1]
        elif strong_angle is not None:
            angles = (strong_angle, strong_angle)
        else:
            return np.s_[:, :]

    def has_stripes(border: np.ndarray, pair: np.ndarray, edge: int) -> bool:
        return has_fine_stripes(border, angles) or any(
            lines_continue(pair, edge, each)
            for each in {*angles, strong_angle} - {None}
        )

    # Lines from the image run on into the rows above and below it.
    top, bottom, height = rows.start, rows.stop, len(values)
    if has_stripes(values[:top, cols], values[: 2 * top, cols], top):
        rows = slice(0, rows.stop)
    start = max(2 * bottom - height, 0)
    if has_stripes(values[bottom:, cols], values[start:, cols], bottom - start):
        rows = slice(rows.start, height)
    # The columns beside it have lines of their own.
    middle = (rows.stop - rows.start) // 2
    left, right = values[rows, : cols.start], values[rows, cols.stop :]
    if has_stripes(left, left, middle):
        cols = slice(0, cols.stop)
    if has_stripes(right, right, middle):
        cols = slice(cols.start, values.shape[1])
    return rows, cols


def _clean_region(
    values: np.ndarray,
    angle: float | None,
    *,
    process_size: int | None,
    proj: bool,
) -> AutomaticResult:
    """Clean with one angle, or by halves where the angle changes across the image."""
    whole = None
    if angle is None:
        whole = _clean_at_angle(values, angle, process_size=process_size, proj=proj)
        if whole.directions:
            return whole
    found = find_half_angles(values, angle)
    if found is None:
        return whole or _clean_at_angle(
            values, angle, process_size=process_size, proj=proj
        )
    is_flat, half_angles = found
    halves = split_image(values, is_flat)
    if process_size is not None:
        process_size = math.ceil(
            process_size * max(halves[0].shape) / max(values.shape)
        )
    results = [
        _clean_region(half, half_angle, process_size=process_size, proj=proj)
        for half, half_angle in zip(halves, half_angles)
    ]
    clean = join_halves([result.clean for result in results], values.shape, is_flat)
    is_found = any(result.side_angles for result in results)
    return replace(
        results[0],
        clean=clean,
        angle=None,
        side_angles=half_angles if is_found else None,
    )


def _clean_at_angle(
    values: np.ndarray,
    angle: float | None,
    *,
    process_size: int | None,
    proj: bool,
) -> AutomaticResult:
    clean, angle, is_uneven = average_faint_stripes(values, angle)
    averaged_strength = float(np.std(values - clean))
    if angle is not None:
        values = make_upright(clean, angle)
    # The solver takes narrow pores for stripes, so it works on an image without them.
    # In a small image, a pore can be as long as the lines themselves.
    if min(values.shape) >= MIN_SEARCH_SIDE:
        values = fill_narrow_pores(values, ALL_DIRECTIONS)
    params = (
        estimate_adaptive_params(values)
        if angle is None
        else estimate_adaptive_params(values, fixed_directions=(0,))
    )
    directions = () if angle is None else (0,)
    is_flat = angle is not None and is_level(angle)
    is_clear = not is_flat and _has_stripe_evidence(params)
    if is_uneven or is_clear:
        prepared = _prepare_solver_input(
            values,
            directions=params.directions,
            proj=proj,
        )
        if prepared is not None:
            solver_values, preserved_structure = prepared
            directions = params.directions
            solved = _solve_at_best_resolution(
                solver_values,
                directions=params.directions,
                process_size=process_size,
                proj=proj,
            )
            change = solved + preserved_structure - values
            if angle is not None:
                change = undo_upright(change, angle, clean.shape)
            # A solver that changes more than averaging did starts to remove the scene.
            max_change = AUTOMATIC_MAX_SOLVER_CHANGE * averaged_strength
            if is_clear or float(np.std(change)) <= max_change:
                clean = clean + change
    return AutomaticResult(
        clean=_clip_or_copy(clean, proj),
        directions=directions,
        angle=None if angle is None else float(np.rad2deg(angle)),
        confidence=params.confidence,
        elapsed_seconds=0.0,
        side_angles=None if angle is None else (angle, angle),
    )


def _clip_or_copy(values: np.ndarray, proj: bool) -> np.ndarray:
    return np.clip(values, 0.0, 1.0) if proj else values.copy()


def _solve_at_best_resolution(
    values: np.ndarray,
    *,
    directions: tuple[int, ...],
    process_size: int | None,
    proj: bool,
) -> np.ndarray:
    """Solve at the requested size, or natively when that size is not safe."""
    working_values = prepare_solver_gray(gray=values, process_size=process_size)
    if _can_use_working_resolution(
        native_values=values,
        working_values=working_values,
        directions=directions,
    ):
        clean = _solve(
            native_values=values,
            working_values=working_values,
            directions=directions,
            proj=proj,
        )
        if _working_result_is_safe(source=values, clean=clean, directions=directions):
            return clean
    return _solve(
        native_values=values,
        working_values=values,
        directions=directions,
        proj=proj,
    )


def _has_stripe_evidence(params: AdaptiveParams) -> bool:
    return (
        bool(params.directions)
        and params.stripe_evidence >= AUTOMATIC_MIN_STRIPE_EVIDENCE
    )


def _solve(
    *,
    native_values: np.ndarray,
    working_values: np.ndarray,
    directions: tuple[int, ...],
    proj: bool,
) -> np.ndarray:
    remover = UniversalStripeRemover(
        mu1=AUTOMATIC_MU1,
        mu2=AUTOMATIC_MU2,
        directions=directions,
        device="cpu" if working_values.size <= AUTOMATIC_CPU_MAX_PIXELS else None,
    )
    remover.stripe_sigma = AUTOMATIC_STRIPE_SIGMA
    solver_clean = remover.process(
        np.asarray(working_values, dtype=np.float32),
        iterations=AUTOMATIC_ITERATIONS,
        proj=proj,
    ).numpy()
    if working_values.shape != native_values.shape:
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
    return _clip_or_copy(solver_clean, proj)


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
