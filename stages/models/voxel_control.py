from __future__ import annotations
import math
import numpy as np


def positive_size(value, name="voxel_size"):
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or (not math.isfinite(value))
        or (value <= 0)
    ):
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def resolve_voxel_sizes(config, override=None, inference_options=None):
    if override is not None and inference_options is not None:
        raise ValueError("Use voxel_size_override or inference_options, not both")
    base = positive_size(config.voxel_size if override is None else override)
    static = dynamic = base
    if inference_options is not None:
        static = (
            base
            if inference_options.static_voxel_size is None
            else inference_options.static_voxel_size
        )
        dynamic = (
            base
            if inference_options.dynamic_voxel_size is None
            else inference_options.dynamic_voxel_size
        )
    if config.voxel_conditioning:
        if inference_options is not None and (not inference_options.voxel_fusion):
            raise ValueError("Voxel-conditioned models require voxel fusion")
        if not all(
            (
                config.voxel_size_min <= size <= config.voxel_size_max
                for size in (static, dynamic)
            )
        ):
            raise ValueError(
                f"voxel_size must be in [{config.voxel_size_min}, {config.voxel_size_max}]"
            )
    return (float(static), float(dynamic))
