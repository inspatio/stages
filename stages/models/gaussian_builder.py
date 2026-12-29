from __future__ import annotations
import torch


def unproject_depth(
    depth: torch.Tensor, cam_view: torch.Tensor, intrinsics: torch.Tensor
) -> torch.Tensor:
    if depth.ndim != 5 or depth.shape[2] != 1:
        raise ValueError("depth must have shape [B,V,1,H,W]")
    with torch.autocast(device_type=depth.device.type, enabled=False):
        z = depth[:, :, 0].float()
        h, w = z.shape[-2:]
        y, x = torch.meshgrid(
            torch.arange(h, device=z.device),
            torch.arange(w, device=z.device),
            indexing="ij",
        )
        fx, fy, cx, cy = intrinsics.float().unbind(-1)
        points = torch.stack(
            (
                (x - cx[..., None, None]) * z / fx[..., None, None],
                (y - cy[..., None, None]) * z / fy[..., None, None],
                z,
            ),
            dim=-1,
        )
        c2w = torch.linalg.inv(cam_view.float().transpose(-2, -1))
        return (
            torch.einsum("bvhwj,bvij->bvhwi", points, c2w[..., :3, :3])
            + c2w[..., None, None, :3, 3]
        )


def build_gaussians(
    attributes: torch.Tensor,
    depth: torch.Tensor,
    cam_view: torch.Tensor,
    intrinsics: torch.Tensor,
    xyz_residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    xyz = unproject_depth(depth, cam_view, intrinsics)
    if attributes.shape[:-1] != xyz.shape[:-1] or attributes.shape[-1] not in (11, 20):
        raise ValueError(
            "attributes must be [B,V,H,W,11]: quaternion, scale, opacity, RGB"
        )
    if xyz_residual is not None:
        if xyz_residual.shape != xyz.shape:
            raise ValueError("xyz_residual must be [B,V,H,W,3]")
        xyz = xyz + xyz_residual.float()
    a = attributes.float()
    raw = torch.cat((xyz, a[..., 7:8], a[..., 4:7], a[..., :4], a[..., 8:]), -1)
    valid = (
        torch.isfinite(xyz).all(-1)
        & torch.isfinite(depth[:, :, 0])
        & (depth[:, :, 0] > 0)
    )
    return (raw, valid)
