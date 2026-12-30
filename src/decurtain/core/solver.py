from dataclasses import dataclass

import torch

from .operators import adjoint_dir, adjoint_grad, dir_diff, forward_diff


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

    def make_zeros() -> list[torch.Tensor]:
        return [torch.zeros_like(data) for _ in directions]

    clean = data.clone()
    scratch = torch.empty_like(data)
    grad_row, grad_col = torch.zeros_like(data), torch.zeros_like(data)
    stripes, along_dual, sparse_dual = make_zeros(), make_zeros(), make_zeros()
    # What the dual variables add to each stripe, now and one iteration earlier.
    pulls, last_pulls = make_zeros(), make_zeros()

    for iteration in range(iterations):
        if verbose:
            print(f"\rIteration: {iteration + 1} / {iterations}", end="")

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

    if verbose:
        print()

    return SolveResult(clean=clean, iterations=iterations)


def _match_batch(mu: torch.Tensor | float, data: torch.Tensor) -> torch.Tensor | float:
    """Shape one weight per image for the batch. A single number is faster as it is."""
    return mu.to(data).reshape(-1, 1, 1) if isinstance(mu, torch.Tensor) else mu
