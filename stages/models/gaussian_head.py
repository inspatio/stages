from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F

_INTERPOLATE_MAX_ELEMENTS = 2**31 - 1


class STAGEsGaussianHead(nn.Module):

    def __init__(
        self,
        feature_dim: int = 2048,
        view_chunk_size: int = 24,
        scale_mode: str = "exp",
        max_scale: float = 0.05,
        sh_degree: int = 0,
        rgb_mode: str = "residual",
        rgb_residual_scale: float = 0.5,
        predict_xyz_residual: bool = False,
        xyz_residual_scale: float = 0.002,
        head_hidden_dims: tuple[int, int, int] | None = None,
        head_architecture: str = "dense",
        patch_size: int = 16,
        decoder_dim: int = 512,
        predict_velocity: bool = False,
        static_only: bool = False,
        use_mask_input: bool = False,
        voxel_conditioning: bool = False,
        attention_depth: int = 3,
        attention_heads: int = 16,
        attention_mlp_ratio: float = 4.0,
        attention_scope: str = "global_local",
        attention_qk_norm: bool = True,
        attention_qkv_bias: bool = True,
        attention_ffn_bias: bool = True,
    ):
        super().__init__()
        if head_hidden_dims is None:
            head_hidden_dims = (
                (256, 256, 128) if head_architecture == "dense" else (256, 128, 64)
            )
        if view_chunk_size < 1:
            raise ValueError("view_chunk_size must be positive")
        if not math.isfinite(rgb_residual_scale) or rgb_residual_scale <= 0:
            raise ValueError("rgb_residual_scale must be finite and positive")
        if (
            not isinstance(head_hidden_dims, (tuple, list))
            or len(head_hidden_dims) != 3
            or any(
                (
                    isinstance(value, bool) or not isinstance(value, int) or value < 1
                    for value in head_hidden_dims
                )
            )
        ):
            raise ValueError("head_hidden_dims must contain three positive integers")
        if not isinstance(predict_xyz_residual, bool):
            raise ValueError("predict_xyz_residual must be boolean")
        if (
            isinstance(xyz_residual_scale, bool)
            or not math.isfinite(xyz_residual_scale)
            or xyz_residual_scale <= 0
        ):
            raise ValueError("xyz_residual_scale must be finite and positive")
        self.predict_xyz_residual = predict_xyz_residual
        self.xyz_residual_scale = float(xyz_residual_scale)
        self.feature_dim = feature_dim
        self.use_mask_input = use_mask_input
        if use_mask_input and head_architecture != "patch_attention":
            raise ValueError("Mask conditioning requires patch_attention")
        self.static_only = static_only
        self.predict_velocity = predict_velocity
        self.head_architecture = head_architecture
        self.view_chunk_size = view_chunk_size
        self.scale_mode = scale_mode
        if type(sh_degree) is not int or sh_degree not in (0, 1):
            raise ValueError("sh_degree must be 0 or 1")
        self.sh_degree = sh_degree
        self.rgb_mode = rgb_mode
        self.rgb_residual_scale = float(rgb_residual_scale)
        self.max_scale = max_scale
        from .patch_embed import PatchEmbed
        from .patch_attention import PairedPatchAttentionBlock, PatchAttentionBlock

        for name, value in (
            ("feature_dim", feature_dim),
            ("patch_size", patch_size),
            ("decoder_dim", decoder_dim),
            ("attention_depth", attention_depth),
            ("attention_heads", attention_heads),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if feature_dim % attention_heads:
            raise ValueError("feature_dim must be divisible by attention_heads")
        if (
            isinstance(attention_mlp_ratio, bool)
            or not math.isfinite(attention_mlp_ratio)
            or attention_mlp_ratio <= 0
            or (int(feature_dim * attention_mlp_ratio) < 1)
        ):
            raise ValueError(
                "attention_mlp_ratio must be finite and give a positive hidden width"
            )
        for name, value in (
            ("attention_qk_norm", attention_qk_norm),
            ("attention_qkv_bias", attention_qkv_bias),
            ("attention_ffn_bias", attention_ffn_bias),
        ):
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be boolean")
        self.patch_size = patch_size
        self.attention_scope = attention_scope
        self.rgb_patch_embed = PatchEmbed(
            patch_size, patch_size, 3, feature_dim, norm_layer=nn.LayerNorm
        )
        self.plucker_patch_embed = PatchEmbed(
            patch_size, patch_size, 6, feature_dim, norm_layer=nn.LayerNorm
        )
        block_type = (
            PairedPatchAttentionBlock
            if attention_scope == "global_local"
            else PatchAttentionBlock
        )
        self.attention_blocks = nn.ModuleList(
            [
                block_type(
                    feature_dim,
                    attention_heads,
                    attention_mlp_ratio,
                    qk_norm=attention_qk_norm,
                    qkv_bias=attention_qkv_bias,
                    ffn_bias=attention_ffn_bias,
                )
                for _ in range(attention_depth)
            ]
        )
        self.decoder_projection = nn.Conv2d(feature_dim, decoder_dim, 1)
        pixel_dim = decoder_dim
        first, second, third = head_hidden_dims
        self.head = nn.Sequential(
            nn.Conv2d(pixel_dim, first, 3, padding=1),
            nn.GroupNorm(math.gcd(32, first), first),
            nn.GELU(),
            nn.Conv2d(first, second, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(second, third, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(third, 15 if predict_velocity else 11 if static_only else 12, 1),
        )
        if use_mask_input:
            self.mask_adapter = nn.Linear(1, feature_dim)
        if not isinstance(voxel_conditioning, bool) or (
            voxel_conditioning and head_architecture != "patch_attention"
        ):
            raise ValueError("voxel_conditioning requires patch_attention")
        self.voxel_conditioning = voxel_conditioning
        if voxel_conditioning:
            self.voxel_adapter = nn.Sequential(
                nn.Linear(1, 128), nn.SiLU(), nn.Linear(128, feature_dim)
            )

    def _pixel_head(self, features):
        return self.head(features)

    def _patch_tokens(
        self,
        features,
        images_rgb,
        intrinsics,
        cam_view,
        times=None,
        dynamic_mask=None,
        mask_input_used=None,
        voxel_condition=None,
    ):
        from .patch_attention import plucker_rays

        batch, views, _, height, width = images_rgb.shape
        if height % self.patch_size or width % self.patch_size:
            raise ValueError("Context image dimensions must be divisible by patch_size")
        grid = (height // self.patch_size, width // self.patch_size)
        if tuple(features[0].shape[-2:]) != grid:
            raise ValueError(
                "Context feature grid must equal the RGB/Plucker patch grid; no resampling is performed"
            )
        fused = (features[0] + features[1] + features[2] + features[3]) * 0.25
        fused = fused.flatten(3).transpose(2, 3)
        images = images_rgb.float()
        mean = images.new_tensor([0.485, 0.456, 0.406])[None, None, :, None, None]
        std = images.new_tensor([0.229, 0.224, 0.225])[None, None, :, None, None]
        rgb = (
            ((images - mean) / std)
            .flatten(0, 1)
            .to(self.rgb_patch_embed.proj.weight.dtype)
        )
        rays = plucker_rays(cam_view, intrinsics, (height, width))
        rays = rays.flatten(0, 1).to(self.plucker_patch_embed.proj.weight.dtype)
        tokens = (
            fused
            + self.rgb_patch_embed(rgb).reshape(batch, views, -1, self.feature_dim)
            + self.plucker_patch_embed(rays).reshape(batch, views, -1, self.feature_dim)
        )
        if self.use_mask_input:
            shape = (batch, views, 1, height, width)
            if dynamic_mask is None:
                dynamic_mask = images_rgb.new_zeros(shape)
                mask_input_used = torch.zeros(
                    batch, dtype=torch.bool, device=images_rgb.device
                )
            if dynamic_mask.shape != shape:
                raise ValueError(
                    "Mask conditioning requires a context-aligned binary mask [B,V,1,H,W]"
                )
            if mask_input_used is None:
                mask_input_used = torch.ones(
                    batch, dtype=torch.bool, device=images_rgb.device
                )
            if mask_input_used.shape != (batch,):
                raise ValueError("Mask input selection must have shape [B]")
            value = (dynamic_mask.detach() >= 0.5).float()
            patches = (
                F.adaptive_avg_pool2d(value.flatten(0, 1), grid)
                .flatten(2)
                .transpose(1, 2)
            )
            patches = patches.reshape(batch, views, -1, 1)
            update = self.mask_adapter(patches.to(self.mask_adapter.weight.dtype))
            update = update * mask_input_used[:, None, None, None]
            tokens = tokens + update.to(tokens)
        if self.voxel_conditioning:
            if (
                voxel_condition is None
                or voxel_condition.shape != (batch, 1)
                or (not torch.isfinite(voxel_condition).all())
            ):
                raise ValueError("voxel_condition must be finite [B,1]")
            update = self.voxel_adapter(
                voxel_condition.to(self.voxel_adapter[0].weight.dtype)
            )
            tokens = tokens + update[:, None, None, :].to(tokens)
        return tokens

    def _forward_patch_chunk(self, feature_maps, image_hw):
        projected = self.decoder_projection(feature_maps).contiguous(
            memory_format=torch.contiguous_format
        )
        pixels_per_view = projected.shape[1] * image_hw[0] * image_hw[1]
        if pixels_per_view > _INTERPOLATE_MAX_ELEMENTS:
            raise ValueError(
                "One resized decoder view exceeds the CUDA interpolation limit; reduce decoder_dim or input_area"
            )
        resize_views = _INTERPOLATE_MAX_ELEMENTS // pixels_per_view
        if projected.shape[0] <= resize_views:
            resized = F.interpolate(
                projected, size=image_hw, mode="bilinear", align_corners=False
            )
        else:
            resized = torch.cat(
                [
                    F.interpolate(
                        part, size=image_hw, mode="bilinear", align_corners=False
                    )
                    for part in projected.split(resize_views, dim=0)
                ],
                dim=0,
            )
        return self._pixel_head(resized)

    def _forward_patch_attention(
        self,
        features,
        images_rgb,
        intrinsics,
        cam_view,
        times=None,
        dynamic_mask=None,
        mask_input_used=None,
        voxel_condition=None,
    ):
        batch, views, _, height, width = images_rgb.shape
        tokens = self._patch_tokens(
            features,
            images_rgb,
            intrinsics,
            cam_view,
            times,
            dynamic_mask,
            mask_input_used,
            voxel_condition,
        )
        patches = tokens.shape[2]
        for index, block in enumerate(self.attention_blocks):
            grouped = tokens
            grouped = block(grouped)
            tokens = grouped.reshape(batch, views, patches, self.feature_dim)
        maps = tokens.permute(0, 1, 3, 2).reshape(
            batch * views,
            self.feature_dim,
            height // self.patch_size,
            width // self.patch_size,
        )
        outputs = []
        for start in range(0, batch * views, self.view_chunk_size):
            inputs = (maps[start : start + self.view_chunk_size], (height, width))
            outputs.append(self._forward_patch_chunk(*inputs))
        return torch.cat(outputs)

    def forward(
        self,
        features: tuple[torch.Tensor, ...],
        images_rgb: torch.Tensor,
        depth: torch.Tensor | None = None,
        intrinsics: torch.Tensor | None = None,
        cam_view: torch.Tensor | None = None,
        times: torch.Tensor | None = None,
        dynamic_mask: torch.Tensor | None = None,
        mask_input_used: torch.Tensor | None = None,
        voxel_condition: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        if images_rgb.ndim != 5 or images_rgb.shape[2] != 3:
            raise ValueError("Expected RGB images [B,V,3,H,W]")
        batch, views, _, height, width = images_rgb.shape
        if len(features) != 4 or any(
            (
                feature.ndim != 5
                or feature.shape[:3] != (batch, views, self.feature_dim)
                for feature in features
            )
        ):
            raise ValueError("Expected four context feature maps [B,V,feature_dim,h,w]")
        if len({tuple(feature.shape[-2:]) for feature in features}) != 1:
            raise ValueError("VGGT feature maps must share their patch grid")
        if (
            self.head_architecture == "dense"
            and (depth is None) != (intrinsics is None)
            or (depth is not None and intrinsics is None)
        ):
            raise ValueError("Depth and intrinsics must be supplied together")
        if (
            depth is not None
            and depth.shape != (batch, views, 1, height, width)
            or (intrinsics is not None and intrinsics.shape != (batch, views, 4))
        ):
            raise ValueError("Depth or intrinsics are not aligned with context RGB")
        flat_images = images_rgb.flatten(0, 1)
        if (
            cam_view is None
            or cam_view.shape != (batch, views, 4, 4)
            or intrinsics is None
        ):
            raise ValueError(
                "patch_attention requires context cam_view [B,V,4,4] and intrinsics"
            )
        raw = self._forward_patch_attention(
            features,
            images_rgb,
            intrinsics,
            cam_view,
            times,
            dynamic_mask,
            mask_input_used,
            voxel_condition,
        ).float()
        rotation_raw = raw[:, :4]
        norm = rotation_raw.norm(dim=1, keepdim=True)
        identity = torch.zeros_like(rotation_raw)
        identity[:, 0] = 1
        rotation = torch.where(
            norm > 1e-08, rotation_raw / norm.clamp_min(1e-08), identity
        )
        scales = (
            raw[:, 4:7]
            .clamp_max(math.log(self.max_scale))
            .exp()
            .clamp_max(self.max_scale)
        )
        opacity = raw[:, 7:8].sigmoid()
        color = (
            flat_images.float() + self.rgb_residual_scale * raw[:, 8:11].tanh()
        ).clamp(0, 1)
        attributes = torch.cat([rotation, scales, opacity, color], dim=1)
        attributes = attributes.permute(0, 2, 3, 1).reshape(
            batch, views, height, width, 11 + 9 * self.sh_degree
        )
        logits = (
            None
            if self.static_only
            else raw[:, 11:12].reshape(batch, views, 1, height, width)
        )
        outputs = (attributes, logits)
        return outputs
