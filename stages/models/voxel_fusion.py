from __future__ import annotations
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F


@dataclass
class FusionResult:
    gaussians: torch.Tensor
    representative: torch.Tensor
    inverse: torch.Tensor
    counts: torch.Tensor
    key_backend: str = "empty"


def _pack_integer_columns(
    columns: list[torch.Tensor], lower: list[int], upper: list[int]
) -> torch.Tensor | None:
    active = []
    capacity = 1
    for column, minimum, maximum in zip(columns, lower, upper):
        radix = maximum - minimum + 1
        if radix < 1:
            raise ValueError("Voxel key bounds are not ordered")
        capacity *= radix
        if capacity > 2**63:
            return None
        if radix > 1:
            active.append((column, minimum, radix))
    if not active:
        return torch.zeros_like(columns[0])
    first, minimum, _ = active[0]
    packed = first - minimum
    for column, minimum, radix in active[1:]:
        packed.mul_(radix).add_(column - minimum)
    return packed


@torch.no_grad()
def _occupied_voxel_groups(
    positions: torch.Tensor,
    groups: torch.Tensor,
    voxel_size: float,
    object_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    if positions.dtype not in (torch.float32, torch.float64):
        positions = positions.float()
    cell_values = torch.floor(positions / voxel_size)
    cell_lower, cell_upper = torch.aminmax(cell_values, dim=0)
    invalid_cells = (
        ~torch.isfinite(cell_lower)
        | ~torch.isfinite(cell_upper)
        | (cell_lower < -(2**63))
        | (cell_upper >= 2**63)
    ).any()
    cells = cell_values.long()
    del cell_values
    group_lower, group_upper = torch.aminmax(groups)
    columns = [groups, *cells.unbind(-1)]
    lower = [group_lower[None], cell_lower.long()]
    upper = [group_upper[None], cell_upper.long()]
    if object_ids is not None:
        object_lower, object_upper = torch.aminmax(object_ids)
        columns.append(object_ids)
        lower.append(object_lower[None])
        upper.append(object_upper[None])
    bounds = torch.cat([*lower, *upper, invalid_cells.long()[None]]).cpu().tolist()
    count = len(columns)
    if bounds[-1]:
        raise ValueError(
            "Gaussian voxel coordinates must be finite and lie in signed int64 range"
        )
    packed = _pack_integer_columns(columns, bounds[:count], bounds[count : 2 * count])
    if packed is None:
        _, inverse, counts = torch.unique(
            torch.stack(columns, -1),
            sorted=True,
            dim=0,
            return_inverse=True,
            return_counts=True,
        )
        return (inverse, counts, "multi_column")
    _, inverse, counts = torch.unique(
        packed, sorted=True, return_inverse=True, return_counts=True
    )
    return (inverse, counts, "packed_int64")


def voxel_average(values, inverse, counts, opacity=None):
    values = values.float()
    if opacity is None:
        total = values.new_zeros((len(counts), *values.shape[1:])).index_add(
            0, inverse, values
        )
        return total / counts.clamp_min(1).reshape((-1,) + (1,) * (values.ndim - 1))
    else:
        opacity = opacity.float().clamp_min(0)
        totals = opacity.new_zeros(len(counts)).index_add(0, inverse, opacity)
        denominator = totals[inverse]
        weights = torch.where(
            denominator > 0,
            opacity / torch.where(denominator > 0, denominator, 1.0),
            counts[inverse].float().reciprocal(),
        )
    weights = weights.reshape((-1,) + (1,) * (values.ndim - 1))
    return values.new_zeros((len(counts), *values.shape[1:])).index_add(
        0, inverse, values * weights
    )


def fuse_voxels(
    gaussians: torch.Tensor,
    groups: torch.Tensor,
    voxel_size: float = 0.002,
    object_ids: torch.Tensor | None = None,
    *,
    aggregation: str = "mean",
) -> FusionResult:
    if aggregation not in {"mean", "opacity_weighted"}:
        raise ValueError("aggregation must be mean or opacity_weighted")
    if not math.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("voxel_size must be finite and positive")
    if (
        gaussians.ndim != 2
        or gaussians.shape[1] not in (14, 23)
        or groups.shape != gaussians.shape[:1]
    ):
        raise ValueError("Expected gaussians [N,14] and groups [N]")
    integer_types = {torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8}
    if groups.dtype not in integer_types or groups.device != gaussians.device:
        raise ValueError(
            "Voxel group IDs must be integer tensors on the Gaussian device"
        )
    if object_ids is not None and (
        object_ids.shape != groups.shape
        or object_ids.dtype not in integer_types
        or object_ids.device != gaussians.device
    ):
        raise ValueError(
            "Object IDs must be integer [N] tensors on the Gaussian device"
        )
    n = len(gaussians)
    indices = torch.arange(n, device=gaussians.device, dtype=torch.long)
    if not n:
        return FusionResult(gaussians, indices, indices, indices)
    with torch.no_grad():
        inverse, counts, key_backend = _occupied_voxel_groups(
            gaussians[:, :3].detach(),
            groups.long(),
            voxel_size,
            None if object_ids is None else object_ids.long(),
        )
        representative = torch.full_like(counts, n)
        representative.scatter_reduce_(
            0, inverse, indices, reduce="amin", include_self=True
        )
    values = gaussians.float()
    quat = values[:, 7:11]
    reference = quat[representative][inverse].detach()
    sign = torch.where((quat.detach() * reference).sum(-1, keepdim=True) < 0, -1.0, 1.0)
    values = torch.cat((values[:, :7], quat * sign, values[:, 11:]), -1)
    fused = voxel_average(
        values,
        inverse,
        counts,
        gaussians[:, 3] if aggregation == "opacity_weighted" else None,
    )
    rotation = F.normalize(fused[:, 7:11], dim=-1, eps=1e-08)
    rotation = torch.where(
        fused[:, 7:11].norm(dim=-1, keepdim=True) > 1e-08,
        rotation,
        gaussians[representative, 7:11],
    )
    fused = torch.cat((fused[:, :7], rotation, fused[:, 11:]), -1)
    return FusionResult(fused, representative, inverse, counts, key_backend)
