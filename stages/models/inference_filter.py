from __future__ import annotations
import math
import torch
from torch.nn import functional as F


def depth_edge_scores(depth, valid):
    usable = valid & torch.isfinite(depth) & (depth > 0)
    d, mask = depth.float()[:, None], usable[:, None]
    upper = F.max_pool2d(d.masked_fill(~mask, -torch.inf), 3, 1, 1)
    lower = -F.max_pool2d((-d).masked_fill(~mask, -torch.inf), 3, 1, 1)
    relative = ((upper - lower) / torch.where(mask, d, 1.0))[:, 0]
    return relative.masked_fill(~usable, torch.inf)


@torch.no_grad()
def filter_candidates(
    raw: torch.Tensor,
    depth: torch.Tensor,
    valid: torch.Tensor,
    *,
    depth_filter: bool,
    depth_rtol: float,
    scale_filter: bool,
    scale_percentile: float,
):
    keep = valid.clone()
    stats = {"candidates_before_geometry_filter": int(valid.sum())}
    if depth_filter:
        keep &= depth_edge_scores(depth, valid) <= depth_rtol
    stats["depth_edge_filtered"] = int((valid & ~keep).sum())
    before_scale = keep
    if scale_filter:
        axes = raw[..., 4:7].float()
        usable = valid & torch.isfinite(axes).all(-1) & (axes > 0).all(-1)
        scale = axes.amax(-1)
        values = scale[usable]
        scale_keep = usable.clone()
        if values.numel():
            k = max(1, math.ceil(values.numel() * scale_percentile / 100))
            threshold = values.kthvalue(k).values
            scale_keep &= scale <= threshold
        keep = keep & scale_keep
    stats["large_scale_filtered"] = int((before_scale & ~keep).sum())
    stats["candidates_after_geometry_filter"] = int(keep.sum())
    return (keep, stats)
