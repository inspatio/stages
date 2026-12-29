from __future__ import annotations
from contextlib import nullcontext
import torch
from torch import nn
from torch.nn import functional as F
from .attention import DecoderBlock


def plucker_rays(
    cam_view: torch.Tensor, intrinsics: torch.Tensor, image_hw: tuple[int, int]
) -> torch.Tensor:
    if cam_view.ndim != 4 or cam_view.shape[-2:] != (4, 4):
        raise ValueError("Expected context cam_view [B,V,4,4]")
    if intrinsics.shape != (*cam_view.shape[:2], 4):
        raise ValueError("Context intrinsics must have shape [B,V,4]")
    batch, views = cam_view.shape[:2]
    height, width = image_hw
    precision = (
        nullcontext()
        if cam_view.device.type == "meta"
        else torch.autocast(device_type=cam_view.device.type, enabled=False)
    )
    with precision:
        camera = cam_view.float()
        focal_x, focal_y, center_x, center_y = intrinsics.float().unbind(-1)
        y, x = torch.meshgrid(
            torch.arange(height, device=camera.device, dtype=torch.float32),
            torch.arange(width, device=camera.device, dtype=torch.float32),
            indexing="ij",
        )
        x_camera = (x[None, None] - center_x[..., None, None]) / focal_x[
            ..., None, None
        ]
        y_camera = (y[None, None] - center_y[..., None, None]) / focal_y[
            ..., None, None
        ]
        directions = F.normalize(
            torch.stack((x_camera, y_camera, torch.ones_like(x_camera)), dim=-1), dim=-1
        )
        c2w = torch.linalg.inv(camera.transpose(-2, -1))
        directions = torch.einsum("bvhwj,bvij->bvhwi", directions, c2w[..., :3, :3])
        origins = (
            c2w[..., :3, 3, None, None]
            .expand(batch, views, 3, height, width)
            .permute(0, 1, 3, 4, 2)
        )
        moment = torch.cross(origins, directions, dim=-1)
        return (
            torch.cat((moment, directions), dim=-1).permute(0, 1, 4, 2, 3).contiguous()
        )


class PatchAttentionBlock(nn.Module):

    def __init__(
        self, dim, num_heads, mlp_ratio, *, qk_norm=True, qkv_bias=True, ffn_bias=True
    ):
        super().__init__()
        self.self_attn = DecoderBlock.SelfAttnBlock(
            dim, num_heads, qkv_bias=qkv_bias, qk_norm=qk_norm
        )
        self.mlp = DecoderBlock.MlpBlock(dim, mlp_ratio, ffn_bias=ffn_bias)

    def forward(self, tokens):
        tokens = tokens + self.self_attn(tokens)
        return tokens + self.mlp(tokens)


class PairedPatchAttentionBlock(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio, **kwargs):
        super().__init__()
        self.global_block = PatchAttentionBlock(dim, num_heads, mlp_ratio, **kwargs)
        self.local_block = PatchAttentionBlock(dim, num_heads, mlp_ratio, **kwargs)

    def forward(self, tokens):
        batch, views, patches, channels = tokens.shape
        tokens = self.global_block(tokens.reshape(batch, views * patches, channels))
        tokens = self.local_block(tokens.reshape(batch * views, patches, channels))
        return tokens.reshape(batch, views, patches, channels)
