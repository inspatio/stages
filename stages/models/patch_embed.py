from __future__ import annotations
from collections.abc import Callable
from torch import Tensor, nn


def _pair(value: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError("Expected a pair")
        return value
    return (int(value), int(value))


class PatchEmbed(nn.Module):

    def __init__(
        self,
        img_size: int | tuple[int, int],
        patch_size: int | tuple[int, int],
        in_chans: int,
        embed_dim: int,
        norm_layer: Callable[..., nn.Module] | None = None,
    ) -> None:
        super().__init__()
        self.img_size = _pair(img_size)
        self.patch_size = _pair(patch_size)
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=self.patch_size, stride=self.patch_size
        )
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, inputs: Tensor) -> Tensor:
        height, width = inputs.shape[-2:]
        patch_height, patch_width = self.patch_size
        if height % patch_height or width % patch_width:
            raise ValueError(
                f"Input {height}x{width} is not divisible by patch size {patch_height}x{patch_width}"
            )
        return self.norm(self.proj(inputs).flatten(2).transpose(1, 2))


__all__ = ["PatchEmbed"]
