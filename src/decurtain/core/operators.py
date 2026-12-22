import torch

DIRECTION_STEPS = {
    0: (1, 0),
    1: (2, 1),
    2: (1, 1),
    3: (2, -1),
    4: (1, -1),
}


def forward_diff(
    x: torch.Tensor,
    dim: int,
    out: torch.Tensor,
) -> None:
    n = x.size(dim)
    torch.sub(
        x.narrow(dim=dim, start=1, length=n - 1),
        x.narrow(dim=dim, start=0, length=n - 1),
        out=out.narrow(dim=dim, start=0, length=n - 1),
    )
    out.narrow(dim=dim, start=n - 1, length=1).zero_()


def dir_diff(
    x: torch.Tensor,
    mode: int,
    out: torch.Tensor,
) -> None:
    ahead, base = _split_along(x, mode)
    out.zero_()
    torch.sub(ahead, base, out=_split_along(out, mode)[1])


def adjoint_1d(
    target: torch.Tensor,
    p: torch.Tensor,
    dim: int,
    scale: float,
) -> None:
    active = p.size(dim) - 1
    source = p.narrow(dim=dim, start=0, length=active)
    target.narrow(dim=dim, start=0, length=active).add_(source, alpha=scale)
    target.narrow(dim=dim, start=1, length=active).sub_(source, alpha=scale)


def adjoint_grad(
    target: torch.Tensor,
    p_h: torch.Tensor,
    p_v: torch.Tensor,
    scale: float,
) -> None:
    adjoint_1d(target=target, p=p_h, dim=1, scale=scale)
    adjoint_1d(target=target, p=p_v, dim=2, scale=scale)


def adjoint_dir(
    target: torch.Tensor,
    q: torch.Tensor,
    mode: int,
    scale: float,
) -> None:
    ahead, base = _split_along(target, mode)
    source = _split_along(q, mode)[1]
    ahead.sub_(source, alpha=scale)
    base.add_(source, alpha=scale)


def _split_along(x: torch.Tensor, mode: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return views of the pixels one step ahead in a direction, and their bases."""
    row_step, col_step = DIRECTION_STEPS[mode]
    height, width = x.shape[-2:]
    right, left = max(0, col_step), max(0, -col_step)
    ahead = x[:, row_step:, right : width - left]
    base = x[:, : height - row_step, left : width - right]
    return ahead, base
