from types import SimpleNamespace
import torch
from torch import nn
from third_party.vggt_omega.models.aggregator import (
    Aggregator,
    slice_expand_and_flatten as vggt_omega_slice_expand_and_flatten,
)
from third_party.vggt_omega.models.heads.camera_head import CameraHead
from third_party.vggt_omega.models.heads.dense_head import DenseHead
from third_party.vggt_omega.utils.pose_enc import encoding_to_camera


class STAGEsFrozenVGGT(nn.Module):
    def __init__(self, opt):
        super().__init__()
        self.layers = tuple(opt.intermediate_layers)
        self.feature_dim = 2048
        self.aggregator = Aggregator(
            patch_size=16,
            embed_dim=1024,
            depth=24,
            num_heads=16,
            mlp_ratio=4.0,
            cached_layer_indices=tuple(sorted(set(self.layers) | {23})),
        )
        self.camera_head = CameraHead(dim_in=2048)
        self.depth_head = DenseHead(
            dim_in=2048, patch_size=16, intermediate_layer_idx=list(self.layers)
        )
        state = torch.load(opt.checkpoint, map_location="cpu", weights_only=True)
        for module, prefix in [
            (self.aggregator, "aggregator."),
            (self.camera_head, "camera_head."),
            (self.depth_head, "dense_head."),
        ]:
            module.load_state_dict(
                {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)},
                strict=True,
            )
        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, images, images_all=None):
        if images_all is not None and images_all.shape != images.shape:
            raise ValueError("All input images must be context observations")
        b, v, c, h, w = images.shape
        outputs, start = self._run_vggt_omega_selected_layers(
            images, set(self.layers) | {23}
        )
        with torch.autocast(device_type=images.device.type, enabled=False):
            pose = self.camera_head([outputs[23].float()], patch_token_start=start)
            extrinsic, intrinsic = encoding_to_camera(
                pose.float(), image_size_hw=(h, w)
            )
            layers = [None] * 24
            for k, x in outputs.items():
                layers[k] = x.float()
            depth, confidence = self.depth_head(
                layers, images=images.float(), patch_token_start=start
            )
        cameras = (
            torch.eye(4, device=images.device).reshape(1, 1, 4, 4).repeat(b, v, 1, 1)
        )
        cameras[:, :, :3, :4] = extrinsic
        cameras = cameras.transpose(-2, -1)
        intrinsics = torch.stack(
            [
                intrinsic[..., 0, 0],
                intrinsic[..., 1, 1],
                intrinsic[..., 0, 2],
                intrinsic[..., 1, 2],
            ],
            -1,
        )
        features = tuple(
            outputs[i][:, :, start:]
            .reshape(b, v, h // 16, w // 16, 2048)
            .permute(0, 1, 4, 2, 3)
            .contiguous()
            for i in self.layers
        )
        depth = depth.permute(0, 1, 4, 2, 3).contiguous()
        confidence = confidence.unsqueeze(2)
        return SimpleNamespace(
            features=features,
            depth=depth,
            confidence=confidence,
            cam_view=cameras,
            intrinsics=intrinsics,
            cam_view_all=cameras,
            intrinsics_all=intrinsics,
            depth_all=depth,
            confidence_all=confidence,
        )

    def _run_vggt_omega_selected_layers(
        self, images: torch.Tensor, layer_indices: set[int]
    ) -> tuple[dict[int, torch.Tensor], int]:
        """Run VGGT-Omega Aggregator while only keeping requested layer outputs."""
        agg = self.aggregator
        B, S, C_in, H, W = images.shape
        if C_in != 3:
            raise ValueError(f"Expected 3 input channels, got {C_in}")
        images = (images - agg._resnet_mean) / agg._resnet_std
        images = images.view(B * S, C_in, H, W)
        camera_token = vggt_omega_slice_expand_and_flatten(agg.camera_token, B, S)
        register_token = vggt_omega_slice_expand_and_flatten(agg.register_token, B, S)
        patch_tokens = agg.patch_embed(images)
        if isinstance(patch_tokens, dict):
            patch_tokens = patch_tokens["x_norm_patchtokens"]
        tokens = torch.cat([camera_token, register_token, patch_tokens], dim=1)
        _, num_tokens, embed_dim = tokens.shape
        patch_grid_size = (H // agg.patch_size, W // agg.patch_size)
        with torch.no_grad():
            rope_sin, rope_cos = agg.rope_embed(
                H=patch_grid_size[0], W=patch_grid_size[1]
            )
            frame_rope = (
                rope_sin.to(device=patch_tokens.device, dtype=torch.float32),
                rope_cos.to(device=patch_tokens.device, dtype=torch.float32),
            )
        output_by_layer: dict[int, torch.Tensor] = {}
        for block_idx in range(agg.depth):
            tokens, frame_tokens = agg._run_frame_block(
                tokens, B, S, num_tokens, embed_dim, block_idx, frame_rope
            )
            tokens = agg._run_inter_frame_attention_block(
                tokens,
                B,
                S,
                num_tokens,
                embed_dim,
                block_idx,
                agg.inter_frame_attention_types[block_idx],
            )
            if block_idx in layer_indices:
                output_by_layer[block_idx] = torch.cat([frame_tokens, tokens], dim=-1)
        missing = layer_indices - output_by_layer.keys()
        if missing:
            raise ValueError(
                f"Requested VGGT-Omega layers not produced: {sorted(missing)}"
            )
        return (output_by_layer, agg.patch_token_start)
