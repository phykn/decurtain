import torch

from .constants import EPS, PARALLEL_OFFSETS

PROFILE_BIN_COUNT = 8
PROFILE_SIGNIFICANCE_RMS = 0.25
MIN_PROFILE_SIGN_CHANGES = 3
MIN_PROFILE_ENERGY_PARTICIPATION = 2.5
MIN_PROFILE_REPETITION = 1.0


def project(tensor: torch.Tensor, mode: int) -> torch.Tensor:
    profile, line_index = make_profile(tensor, mode)
    return profile[line_index]


def measure_repetition(tensor: torch.Tensor, mode: int) -> float:
    profile, _ = make_profile(tensor, mode)
    return measure_profile_repetition(profile)


def measure_profile_repetition(profile: torch.Tensor) -> float:
    if profile.numel() < MIN_PROFILE_SIGN_CHANGES + 1:
        return 0.0

    centered = profile - profile.mean()
    rms = torch.sqrt(torch.mean(centered * centered))
    if float(rms.item()) <= EPS:
        return 0.0

    sign_changes = count_sign_changes(centered, rms)

    bin_count = min(PROFILE_BIN_COUNT, centered.numel())
    bin_ids = torch.div(
        torch.arange(centered.numel(), device=profile.device) * bin_count,
        centered.numel(),
        rounding_mode="floor",
    )
    bin_energy = torch.zeros(bin_count, dtype=profile.dtype, device=profile.device)
    bin_energy.scatter_add_(0, bin_ids, centered * centered)
    energy = bin_energy.sum()
    if float(energy.item()) <= EPS:
        return 0.0
    energy_shares = bin_energy / energy
    participation = float((1 / torch.sum(energy_shares * energy_shares)).item())

    sign_score = min(1.0, sign_changes / MIN_PROFILE_SIGN_CHANGES)
    participation_score = min(
        1.0,
        participation / MIN_PROFILE_ENERGY_PARTICIPATION,
    )
    return min(sign_score, participation_score)


def count_sign_changes(centered: torch.Tensor, rms: torch.Tensor) -> int:
    significant = centered[centered.abs() >= PROFILE_SIGNIFICANCE_RMS * rms]
    return int((significant[1:] * significant[:-1] < 0).sum().item())


def measure_shrinkage(tensor: torch.Tensor, mode: int) -> float:
    line_index, line_count = make_line_index(tensor.shape, mode)
    # Neighbors along a line lie in alternate rows, or in alternate columns if it
    # skips every other row.
    split_dim = 0 if PARALLEL_OFFSETS[mode][0] % 2 else 1

    profiles = []
    masks = []
    for start in (0, 1):
        half = (slice(None),) * split_dim + (slice(start, None, 2),)
        profile, counts = _average_lines(tensor[half], line_index[half], line_count)
        profiles.append(profile)
        masks.append(counts > 0)

    usable = masks[0] & masks[1]
    if int(usable.sum().item()) < 2:
        return 0.0

    first = profiles[0][usable]
    second = profiles[1][usable]
    first = first - first.mean()
    second = second - second.mean()
    full = (first + second) / 2
    variance = torch.mean(full * full)
    if float(variance.item()) <= EPS:
        return 0.0
    covariance = torch.mean(first * second)
    return float((covariance / variance).clamp(min=0.0, max=1.0).item())


def make_profile(
    tensor: torch.Tensor,
    mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    line_index, line_count = make_line_index(tensor.shape, mode)
    profile, _ = _average_lines(tensor, line_index, line_count)
    return profile, line_index


def _average_lines(
    values: torch.Tensor,
    line_index: torch.Tensor,
    line_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    line_index = line_index.reshape(-1)
    counts = torch.bincount(line_index, minlength=line_count)
    sums = torch.zeros(line_count, dtype=values.dtype)
    sums.scatter_add_(0, line_index, values.reshape(-1))
    return sums / counts.clamp(min=1), counts


def make_line_index(
    shape: torch.Size | tuple[int, int],
    mode: int,
) -> tuple[torch.Tensor, int]:
    """Number the lines along a direction, and return the line of each pixel."""
    row_step, col_step = PARALLEL_OFFSETS[mode]
    height, width = shape
    # In a single row, no line skips a row, and each pixel is a line of its own.
    row_step = min(row_step, height)
    row_lines = col_step * torch.arange(height)
    col_lines = -row_step * torch.arange(width)
    row_lines -= row_lines.min()
    col_lines -= col_lines.min()
    line_count = int(row_lines.max() + col_lines.max()) + 1
    return row_lines[:, None] + col_lines, line_count
