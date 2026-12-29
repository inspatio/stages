from __future__ import annotations
import math


def omega_balanced_target_shape(
    aspect_ratio: float, image_resolution: int = 512, patch_size: int = 16
) -> tuple[int, int]:
    if aspect_ratio <= 0:
        raise ValueError("aspect_ratio must be positive")
    if image_resolution <= 0 or patch_size <= 0:
        raise ValueError("image_resolution and patch_size must be positive")
    if image_resolution % patch_size:
        raise ValueError("image_resolution must be divisible by patch_size")
    token_number = (image_resolution // patch_size) ** 2
    width_patches = math.sqrt(token_number / float(aspect_ratio))
    height_patches = token_number / width_patches
    width_patches = max(1, int(round(width_patches)))
    height_patches = max(1, int(round(height_patches)))
    return (height_patches * patch_size, width_patches * patch_size)


__all__ = ["omega_balanced_target_shape"]
