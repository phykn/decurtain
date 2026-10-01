import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class TileGrid:
    batch: torch.Tensor
    shape: tuple[int, int]
    core_shape: tuple[int, int]
    tiles: int
    overlap: int

    @classmethod
    def from_image(
        cls,
        image: torch.Tensor,
        tiles: int,
        overlap: int,
    ) -> "TileGrid | None":
        height, width = image.shape
        pad_h, pad_w = (-height) % tiles, (-width) % tiles
        core_h, core_w = (height + pad_h) // tiles, (width + pad_w) // tiles
        if min(core_h, core_w) < 2:
            return None

        padded = _pad_reflect(image, pad_bottom=pad_h, pad_right=pad_w)
        margin = min(overlap, core_h // 4, core_w // 4)
        padded = _pad_reflect(padded, margin, margin, margin, margin)
        tile_h, tile_w = core_h + 2 * margin, core_w + 2 * margin
        batch = torch.stack(
            [
                padded[
                    row * core_h : row * core_h + tile_h,
                    col * core_w : col * core_w + tile_w,
                ]
                for row in range(tiles)
                for col in range(tiles)
            ]
        )
        return cls(batch, (height, width), (core_h, core_w), tiles, margin)

    def merge(self, clean: torch.Tensor) -> torch.Tensor:
        core_h, core_w = self.core_shape
        tile_h, tile_w = self.batch.shape[-2:]
        margin = self.overlap
        weight = _make_cosine_window(tile_h, tile_w, margin).to(
            device=clean.device, dtype=clean.dtype
        )
        canvas = torch.zeros(
            core_h * self.tiles + 2 * margin,
            core_w * self.tiles + 2 * margin,
            device=clean.device,
            dtype=clean.dtype,
        )
        weights = torch.zeros_like(canvas)
        for idx, tile in enumerate(clean):
            row, col = divmod(idx, self.tiles)
            y, x = row * core_h, col * core_w
            canvas[y : y + tile_h, x : x + tile_w] += tile * weight
            weights[y : y + tile_h, x : x + tile_w] += weight

        canvas /= weights.clamp(min=1e-9)
        height, width = self.shape
        return canvas[margin : margin + height, margin : margin + width]


def _pad_reflect(
    image: torch.Tensor,
    pad_top: int = 0,
    pad_bottom: int = 0,
    pad_left: int = 0,
    pad_right: int = 0,
) -> torch.Tensor:
    if pad_top == 0 and pad_bottom == 0 and pad_left == 0 and pad_right == 0:
        return image
    return F.pad(
        image.unsqueeze(0),
        (pad_left, pad_right, pad_top, pad_bottom),
        mode="reflect",
    ).squeeze(0)


def _make_cosine_window(height: int, width: int, margin: int) -> torch.Tensor:
    window = torch.ones(height, width)
    if margin > 0:
        ramp = (1 - torch.cos(torch.linspace(0, math.pi, steps=margin))) / 2
        window[:margin, :] *= ramp[:, None]
        window[-margin:, :] *= ramp.flip(0)[:, None]
        window[:, :margin] *= ramp[None, :]
        window[:, -margin:] *= ramp.flip(0)[None, :]
    return window
