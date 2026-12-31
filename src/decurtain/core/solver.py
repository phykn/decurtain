from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import torch

from .operators import (
    DIRECTION_STEPS,
    adjoint_dir,
    adjoint_grad,
    dir_diff,
    forward_diff,
)

# A large image leaves the CPU cache in every iteration. Bands of rows stay in it, for
# this many iterations at a time, and give exactly the same result.
BAND_ROWS = 256
BAND_ITERATIONS = 16
MIN_BAND_PIXELS = 2**20


@dataclass(frozen=True)
class SolveResult:
    clean: torch.Tensor
    iterations: int


@torch.no_grad()
def solve_pdhg(
    *,
    data: torch.Tensor,
    directions: tuple[int, ...],
    mu1: torch.Tensor | float,
    mu2: torch.Tensor | float,
    device: torch.device | str,
    tau: float,
    sigma: float,
    stripe_sigma: float,
    iterations: int,
    proj: bool,
    verbose: bool,
) -> SolveResult:
    """Split data into a clean image and one stripe component per direction.

    Only the stripes are free variables. The clean image is always the rest of the data.
    The dual step is sigma for the clean image and stripe_sigma for the stripes.
    """
    data = data.to(device=device)
    grad_clip, sparse_clip = _match_batch(mu1, data), _match_batch(mu2, data)

    iterate = partial(
        _iterate,
        directions=directions,
        grad_clip=grad_clip,
        sparse_clip=sparse_clip,
        tau=tau,
        sigma=sigma,
        stripe_sigma=stripe_sigma,
        proj=proj,
    )
    is_split = data.device.type == "cpu" and data.numel() >= MIN_BAND_PIXELS
    if is_split:
        # In each iteration, a pixel reaches this many rows further.
        reach = max(DIRECTION_STEPS[mode][0] for mode in directions)
        iterate = partial(_iterate_in_bands, iterate, reach)
    at_once = BAND_ITERATIONS if is_split else iterations
    if verbose:
        at_once = 1
    # The dual variables of the gradient, and for each direction the stripes, both of
    # their dual variables, and what these add to them, now and one iteration earlier.
    state = [torch.zeros_like(data) for _ in range(2 + 5 * len(directions))]
    for done in range(0, iterations, at_once):
        count = min(at_once, iterations - done)
        if verbose:
            print(f"\rIteration: {done + 1} / {iterations}", end="")
        clean, *state = iterate(data, state, iterations=count)

    if verbose:
        print()

    return SolveResult(clean=clean, iterations=iterations)


def _iterate_in_bands(
    iterate: Callable[..., list[torch.Tensor]],
    reach: int,
    data: torch.Tensor,
    state: list[torch.Tensor],
    *,
    iterations: int,
) -> list[torch.Tensor]:
    """Return the same as iterate, from one band of rows after another."""
    height = data.shape[1]
    # More rows on both sides make up for the open borders of a band.
    margin = reach * iterations
    result = [torch.empty_like(data) for _ in range(1 + len(state))]
    for start in range(0, height, BAND_ROWS):
        stop = min(start + BAND_ROWS, height)
        first = max(0, start - margin)
        band = slice(first, min(height, stop + margin))
        parts = [part[:, band].clone() for part in state]
        after = iterate(data[:, band], parts, iterations=iterations)
        for whole, part in zip(result, after):
            whole[:, start:stop] = part[:, start - first : stop - first]
    return result


def _iterate(
    data: torch.Tensor,
    state: list[torch.Tensor],
    *,
    directions: tuple[int, ...],
    grad_clip: torch.Tensor | float,
    sparse_clip: torch.Tensor | float,
    tau: float,
    sigma: float,
    stripe_sigma: float,
    iterations: int,
    proj: bool,
) -> list[torch.Tensor]:
    """Return the clean image and the state after these iterations."""
    count = len(directions)
    grad_row, grad_col = state[:2]
    stripes, along_dual, sparse_dual, pulls, last_pulls = (
        state[first : first + count] for first in range(2, len(state), count)
    )
    clean, scratch = torch.empty_like(data), torch.empty_like(data)
    for _ in range(iterations):
        rest = data
        for stripe, pull, last_pull in zip(stripes, pulls, last_pulls):
            stripe.add_(pull, alpha=2 * tau).sub_(last_pull, alpha=tau)
            rest = torch.sub(rest, stripe, out=clean)
        if proj:
            torch.clamp(clean, min=0, max=1, out=scratch)
            clean.sub_(scratch)
            for stripe in stripes:
                stripe.add_(clean, alpha=1 / len(stripes))
            clean, scratch = scratch, clean

        forward_diff(x=clean, dim=1, out=scratch)
        grad_row.add_(scratch, alpha=sigma)
        forward_diff(x=clean, dim=2, out=scratch)
        grad_col.add_(scratch, alpha=sigma)
        torch.mul(grad_row, grad_row, out=scratch).addcmul_(grad_col, grad_col)
        scratch.sqrt_().div_(grad_clip).clamp_(min=1)
        grad_row.div_(scratch)
        grad_col.div_(scratch)

        pulls, last_pulls = last_pulls, pulls
        for mode, stripe, along, sparse, pull in zip(
            directions, stripes, along_dual, sparse_dual, pulls
        ):
            dir_diff(x=stripe, mode=mode, out=scratch)
            along.add_(scratch, alpha=stripe_sigma).clamp_(min=-1, max=1)
            sparse.add_(stripe, alpha=stripe_sigma)
            sparse.clamp_(min=-sparse_clip, max=sparse_clip)
            torch.neg(sparse, out=pull)
            adjoint_dir(target=pull, q=along, mode=mode, scale=1.0)

        # Without their mean, the pulls on all components keep the sum equal to data.
        total = scratch.zero_()
        adjoint_grad(target=total, p_h=grad_row, p_v=grad_col, scale=1.0)
        for pull in pulls:
            total.add_(pull)
        for pull in pulls:
            pull.sub_(total, alpha=1 / (len(pulls) + 1))
    return [
        clean,
        grad_row,
        grad_col,
        *stripes,
        *along_dual,
        *sparse_dual,
        *pulls,
        *last_pulls,
    ]


def _match_batch(mu: torch.Tensor | float, data: torch.Tensor) -> torch.Tensor | float:
    """Shape one weight per image for the batch. A single number is faster as it is."""
    return mu.to(data).reshape(-1, 1, 1) if isinstance(mu, torch.Tensor) else mu
