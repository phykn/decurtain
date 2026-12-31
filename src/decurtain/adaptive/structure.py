import torch

from .constants import EPS
from .profiles import MIN_PROFILE_SIGN_CHANGES, measure_profile_repetition

MIN_PROFILE_DISTRIBUTED_PARTICIPATION = 0.15
SPARSE_EDGE_MAD_MULTIPLIER = 8.0
MIN_REPEATED_EDGE_MAGNITUDE_RATIO = 0.75
MIN_REPEATED_EDGE_PARTICIPATION = 0.15
MAX_REPEATED_EDGE_SPACING_CV = 0.25
MIN_REPEATED_EDGE_COVERAGE = 0.7
MIN_SAWTOOTH_RAMP_PARTICIPATION = 0.8
MAX_SAWTOOTH_RAMP_CLOSURE = 0.1


def measure_distributed_repetition(profile: torch.Tensor) -> float:
    residual_profile, _, _ = _split_sparse_profile(profile)
    return measure_profile_repetition(residual_profile)


def measure_profile_distribution(profile: torch.Tensor) -> float:
    _, sparse_edges, repeated_edges = _split_sparse_profile(profile)
    if repeated_edges:
        return 1.0

    residual = torch.diff(profile).masked_fill(sparse_edges, 0.0)
    if float(torch.sum(residual * residual).item()) <= EPS:
        return 0.0

    participation = _measure_participation(residual, residual.numel())
    return float(participation.clamp(min=0.0, max=1.0).item())


def _split_sparse_profile(
    profile: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    deltas = torch.diff(profile)
    no_edges = torch.zeros_like(deltas, dtype=torch.bool)
    if deltas.numel() == 0:
        return profile, no_edges, False

    median = torch.median(deltas)
    deviations = (deltas - median).abs()
    maximum = float(deviations.max().item())
    if maximum <= EPS:
        return profile, no_edges, False

    mad = float(torch.median(deviations).item())
    tolerance = max(EPS, maximum * 1e-6, abs(float(median.item())) * 2e-3)
    threshold = SPARSE_EDGE_MAD_MULTIPLIER * mad if mad > tolerance else tolerance
    sparse_edges = deviations > threshold
    is_repeated = _has_repeated_sparse_edges(deltas, sparse_edges)
    if is_repeated or _has_distributed_sawtooth_ramp(deltas, sparse_edges):
        return profile, no_edges, True
    residual_deltas = deltas.masked_fill(sparse_edges, 0.0)
    return _integrate_steps(residual_deltas), sparse_edges, False


def _integrate_steps(deltas: torch.Tensor) -> torch.Tensor:
    return torch.cat((deltas.new_zeros(1), torch.cumsum(deltas, dim=0)))


def _measure_participation(values: torch.Tensor, count: int) -> torch.Tensor:
    return values.abs().sum().square() / (count * torch.sum(values * values) + EPS)


def _measure_closure(values: torch.Tensor) -> torch.Tensor:
    return 1.0 - values.sum().abs() / (values.abs().sum() + EPS)


def _has_repeated_sparse_edges(
    deltas: torch.Tensor,
    sparse_edges: torch.Tensor,
) -> bool:
    indices = torch.nonzero(sparse_edges, as_tuple=False).flatten()
    if indices.numel() < 2:
        return False

    edge_values = deltas[sparse_edges]
    magnitudes = edge_values.abs()
    maximum = float(magnitudes.max().item())
    if maximum <= EPS:
        return False
    magnitude_ratio = float((magnitudes.min() / maximum).item())
    if magnitude_ratio < MIN_REPEATED_EDGE_MAGNITUDE_RATIO:
        return False
    participation = _measure_participation(magnitudes, deltas.numel())
    # Sparse low-frequency square profiles are indistinguishable from scene bars.
    # Only a dense, full-profile edge train is safe to classify automatically.
    if float(participation.item()) < MIN_REPEATED_EDGE_PARTICIPATION:
        return False

    gaps = torch.diff(indices.to(torch.float32))
    mean_gap = gaps.mean().clamp(min=1.0)
    covered_span = indices[-1] - indices[0] + mean_gap
    coverage = float((covered_span / deltas.numel()).item())
    if coverage < MIN_REPEATED_EDGE_COVERAGE:
        return False
    if gaps.numel() <= 1:
        return bool((edge_values[0] * edge_values[1] < 0).item())
    spacing_cv = float((gaps.std(unbiased=False) / mean_gap).item())
    if spacing_cv > MAX_REPEATED_EDGE_SPACING_CV:
        return False

    return bool(torch.all(edge_values[1:] * edge_values[:-1] < 0).item())


def _has_distributed_sawtooth_ramp(
    deltas: torch.Tensor,
    sparse_edges: torch.Tensor,
) -> bool:
    if not bool(sparse_edges.any()):
        return False

    residual = deltas[~sparse_edges]
    if residual.numel() < MIN_PROFILE_SIGN_CHANGES:
        return False
    if float(torch.sum(residual * residual).item()) <= EPS:
        return False
    # Same-sign jumps alone describe a staircase. Sawtooth resets must oppose a
    # distributed ramp between those jumps.
    if float((deltas[sparse_edges].sum() * residual.sum()).item()) >= -EPS:
        return False
    participation = _measure_participation(residual, residual.numel())
    closure = _measure_closure(residual)
    return (
        float(participation.item()) >= MIN_SAWTOOTH_RAMP_PARTICIPATION
        and float(closure.item()) <= MAX_SAWTOOTH_RAMP_CLOSURE
    )
