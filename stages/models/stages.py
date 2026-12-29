from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from .vggt_wrapper import STAGEsFrozenVGGT
from .gaussian_head import STAGEsGaussianHead
from .gaussian_builder import build_gaussians
from .scene_manager import make_scene


def _profiled_call(name, function, *args, **kwargs):
    with torch.profiler.record_function(name):
        return function(*args, **kwargs)


@dataclass(frozen=True)
class InferenceOptions:
    mask_dilation_pixels: int = 2
    dynamic_threshold: float = 0.5
    static_voxel_size: float | None = None
    dynamic_voxel_size: float | None = None
    voxel_fusion: bool = True
    gs_depth_filter: bool = False
    gs_depth_preview: bool = False
    gs_depth_filter_rtol: float = 0.03
    gs_scale_filter: bool = False
    gs_scale_filter_percentile: float = 99.8

    def __post_init__(self):
        for name in ("gs_depth_filter", "gs_scale_filter", "gs_depth_preview"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        for name in ("gs_depth_filter_rtol", "gs_scale_filter_percentile"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or (not math.isfinite(value))
                or (value <= 0)
                or (name == "gs_scale_filter_percentile" and value > 100)
            ):
                raise ValueError(
                    f"{name} must be finite and positive; percentile must be <= 100"
                )
        if not isinstance(self.voxel_fusion, bool):
            raise ValueError("voxel_fusion must be a boolean")
        radius = self.mask_dilation_pixels
        if isinstance(radius, bool) or not isinstance(radius, int) or radius < 0:
            raise ValueError("mask_dilation_pixels must be a non-negative integer")
        threshold = self.dynamic_threshold
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or (not math.isfinite(threshold))
            or (not 0 <= threshold <= 1)
        ):
            raise ValueError("dynamic_threshold must be finite and in [0, 1]")
        for name in ("static_voxel_size", "dynamic_voxel_size"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or (not math.isfinite(value))
                or (value <= 0)
            ):
                raise ValueError(f"{name} must be finite and positive, or None")


@dataclass
class STAGEsConfig:
    voxel_fusion: bool = True
    static_only: bool = False
    predict_velocity: bool = False
    use_mask_input: bool = False
    voxel_size: float = 0.002
    voxel_aggregation: str = "mean"
    voxel_conditioning: bool = False
    voxel_size_min: float = 0.002
    voxel_size_max: float = 0.008
    voxel_size_reference: float = 0.002
    head_architecture: str = "patch_attention"
    view_chunk_size: int = 24
    scale_mode: str = "exp"
    max_scale: float = 0.05
    sh_degree: int = 0
    rgb_mode: str = "residual"
    rgb_residual_scale: float = 0.5
    predict_xyz_residual: bool = False
    xyz_residual_scale: float = 0.002
    head_hidden_dims: tuple[int, int, int] = (256, 128, 64)
    patch_size: int = 16
    decoder_dim: int = 512
    attention_depth: int = 3
    attention_heads: int = 16
    attention_mlp_ratio: float = 4.0
    attention_scope: str = "global_local"
    attention_qk_norm: bool = True
    attention_qkv_bias: bool = True
    attention_ffn_bias: bool = True


class STAGEs(nn.Module):

    def __init__(self, opt, config: STAGEsConfig | None = None, *, backbone=None):
        super().__init__()
        self.config = config or STAGEsConfig()
        self.backbone = backbone if backbone is not None else STAGEsFrozenVGGT(opt)
        self.head = STAGEsGaussianHead(
            feature_dim=self.backbone.feature_dim,
            predict_velocity=self.config.predict_velocity,
            static_only=self.config.static_only,
            use_mask_input=self.config.use_mask_input,
            voxel_conditioning=self.config.voxel_conditioning,
            head_architecture=self.config.head_architecture,
            patch_size=self.config.patch_size,
            decoder_dim=self.config.decoder_dim,
            attention_depth=self.config.attention_depth,
            attention_heads=self.config.attention_heads,
            attention_mlp_ratio=self.config.attention_mlp_ratio,
            attention_scope=self.config.attention_scope,
            attention_qk_norm=self.config.attention_qk_norm,
            attention_qkv_bias=self.config.attention_qkv_bias,
            attention_ffn_bias=self.config.attention_ffn_bias,
            view_chunk_size=self.config.view_chunk_size,
            scale_mode=self.config.scale_mode,
            max_scale=self.config.max_scale,
            sh_degree=self.config.sh_degree,
            rgb_mode=self.config.rgb_mode,
            rgb_residual_scale=self.config.rgb_residual_scale,
            predict_xyz_residual=self.config.predict_xyz_residual,
            xyz_residual_scale=self.config.xyz_residual_scale,
            head_hidden_dims=self.config.head_hidden_dims,
        )

    @torch.no_grad()
    def encode(self, data):
        images = data["images_all"]
        n = int(data["num_input_views"])
        return (images, self.backbone(images[:, :n], images))

    def _mask_condition(self, images, masks, labels, known, static, n):
        shape = images[:, :n, :1].shape
        value = (
            images.new_zeros(shape)
            if labels is None
            else labels[:, :n].detach().float()
        )
        valid = torch.zeros(shape, device=images.device, dtype=torch.bool)
        if labels is not None:
            valid = (
                masks[:, :n] if known is None else known[:, :n].bool() & masks[:, :n]
            )
        value = torch.where(static[:, None, None, None, None], 0.0, value)
        valid = valid & torch.isfinite(value)
        used = (valid | ~masks[:, :n]).flatten(1).all(1) & valid.flatten(1).any(1)
        value = (value >= 0.5) & valid & used[:, None, None, None, None]
        return (value, used)

    def forward(
        self,
        data: dict,
        *,
        prepared=None,
        inference_options: InferenceOptions | None = None,
        voxel_size_override: float | None = None,
    ):
        if self.config.static_only:
            if "is_static_scene" in data and (
                not bool(torch.as_tensor(data["is_static_scene"]).all())
            ):
                raise ValueError("static_only requires static scenes")
            data = dict(data, is_static_scene=True)
            data.pop("dynamic_masks_all", None)
            data.pop("dynamic_masks_valid_all", None)
            data.pop("object_ids_all", None)
        if inference_options is not None:
            if not isinstance(inference_options, InferenceOptions):
                raise TypeError(
                    "inference_options must be an InferenceOptions instance"
                )
        from .voxel_control import resolve_voxel_sizes

        static_voxel, dynamic_voxel = resolve_voxel_sizes(
            self.config, voxel_size_override, inference_options
        )
        images, geometry = (
            _profiled_call("STAGEs.encode", self.encode, data)
            if prepared is None
            else prepared
        )
        n = int(data["num_input_views"])
        context = images[:, :n]
        masks = data.get("masks_all")
        masks = (
            torch.ones_like(images[:, :, :1], dtype=torch.bool)
            if masks is None
            else masks.bool()
        )
        sky = data.get("sky_masks_all")
        if sky is not None:
            if False or inference_options is None:
                raise ValueError(
                    "sky_masks_all requires explicit inference_options and model.eval()"
                )
            if (
                sky.dtype != torch.bool
                or sky.shape != masks.shape
                or sky.device != masks.device
            ):
                raise ValueError(
                    "sky_masks_all must be bool, on the image device, and shaped [B,V,1,H,W]"
                )
        candidate_masks = masks if sky is None else masks & ~sky
        labels = data.get("dynamic_masks_all")
        known = data.get("dynamic_masks_valid_all")
        static = torch.as_tensor(
            data.get("is_static_scene", False), device=images.device
        ).reshape(-1)
        static = static.expand(images.shape[0])
        timestamps = data.get("timestamps", data.get("observation_frames"))
        if timestamps is None:
            raise ValueError(
                "STAGEs needs explicit timestamps, including for static scenes"
            )
        head_options = {}
        if self.config.voxel_conditioning:
            head_options["voxel_condition"] = images.new_full(
                (images.shape[0], 1),
                math.log2(static_voxel / self.config.voxel_size_reference),
                dtype=torch.float32,
            )
        mask_input_used = torch.zeros(
            images.shape[0], device=images.device, dtype=torch.bool
        )
        if self.config.use_mask_input:
            input_mask, mask_input_used = self._mask_condition(
                images, masks, labels, known, static, n
            )
            head_options.update(
                dynamic_mask=input_mask, mask_input_used=mask_input_used
            )
        if self.config.predict_velocity:
            first = timestamps[:, :n].amin(dim=1, keepdim=True)
            span = timestamps[:, :n].amax(dim=1, keepdim=True) - first
            span = torch.where(span > 0, span, torch.ones_like(span))
            normalized_times = ((timestamps[:, :n] - first) / span).float()
            if "times_all" in data:
                supplied = data["times_all"][:, :n].float()
                if not torch.allclose(
                    supplied, normalized_times, atol=1e-06, rtol=1e-06
                ):
                    raise ValueError(
                        "Context times must use the context-only normalized window"
                    )
                normalized_times = supplied
            head_options["times"] = normalized_times
        head_output = _profiled_call(
            "STAGEs.head",
            self.head,
            geometry.features,
            context,
            geometry.depth,
            geometry.intrinsics,
            cam_view=geometry.cam_view,
            **head_options,
        )
        attributes, logits = head_output[:2]
        if self.config.static_only:
            logits = context.new_full(
                (*context.shape[:2], 1, *context.shape[-2:]), -100.0
            )
        velocities = head_output[2] if self.config.predict_velocity else None
        raw, geometric_valid = _profiled_call(
            "STAGEs.build_gaussians",
            build_gaussians,
            attributes,
            geometry.depth,
            geometry.cam_view,
            geometry.intrinsics,
            xyz_residual=head_output[-1] if self.config.predict_xyz_residual else None,
        )
        dynamic_raw = dynamic_velocities = None
        if (
            inference_options is not None
            and self.config.voxel_conditioning
            and (static_voxel != dynamic_voxel)
            and (not bool(static.all()))
        ):
            dynamic_options = dict(
                head_options,
                voxel_condition=images.new_full(
                    (images.shape[0], 1),
                    math.log2(dynamic_voxel / self.config.voxel_size_reference),
                    dtype=torch.float32,
                ),
            )
            dynamic_output = _profiled_call(
                "STAGEs.dynamic_head",
                self.head,
                geometry.features,
                context,
                geometry.depth,
                geometry.intrinsics,
                cam_view=geometry.cam_view,
                **dynamic_options,
            )
            dynamic_raw, _ = _profiled_call(
                "STAGEs.build_dynamic_gaussians",
                build_gaussians,
                dynamic_output[0],
                geometry.depth,
                geometry.cam_view,
                geometry.intrinsics,
                xyz_residual=(
                    dynamic_output[-1] if self.config.predict_xyz_residual else None
                ),
            )
            dynamic_velocities = (
                dynamic_output[2] if self.config.predict_velocity else None
            )
        scenes, routing_masks = ([], [])
        for b in range(images.shape[0]):
            valid = geometric_valid[b] & candidate_masks[b, :n, 0]
            frame_ids = data.get("observation_frames", timestamps)[b, :n]
            cameras = data.get("camera_ids", data.get("observation_streams"))
            objects = data.get("object_ids_all")
            scene_names = data.get("scene_id", [""] * images.shape[0])
            routing_mask = None if labels is None else labels[b, :n]
            if True and routing_mask is not None and (known is not None):
                predicted = (
                    logits[b] >= 0
                    if inference_options is None
                    else logits[b].sigmoid() >= inference_options.dynamic_threshold
                )
                routing_mask = torch.where(
                    known[b, :n].bool(), routing_mask.bool(), predicted
                )
            scene_options = {}
            if inference_options is not None:
                if bool(static[b]):
                    routing_mask = torch.zeros_like(logits[b], dtype=torch.bool)
                else:
                    if routing_mask is None:
                        routing_mask = (
                            logits[b].sigmoid() >= inference_options.dynamic_threshold
                        )
                    else:
                        routing_mask = routing_mask.bool()
                    routing_mask = routing_mask & candidate_masks[b, :n]
                    radius = inference_options.mask_dilation_pixels
                    if radius:
                        routing_mask = (
                            F.max_pool2d(
                                routing_mask.float(),
                                kernel_size=2 * radius + 1,
                                stride=1,
                                padding=radius,
                            )
                            > 0
                        )
                    routing_mask = routing_mask & valid[:, None]
                scene_options = {
                    "static_voxel_size": static_voxel,
                    "dynamic_voxel_size": dynamic_voxel,
                }
            scene_raw = raw[b]
            scene_velocities = None if velocities is None else velocities[b]
            if dynamic_raw is not None:
                scene_raw = torch.where(
                    routing_mask[:, 0, :, :, None], dynamic_raw[b], scene_raw
                )
                if dynamic_velocities is not None:
                    scene_velocities = torch.where(
                        routing_mask[:, 0, :, :, None],
                        dynamic_velocities[b],
                        scene_velocities,
                    )
            geometry_filter_stats = None
            edge_scores = None
            if inference_options is not None and inference_options.gs_depth_preview:
                from .inference_filter import depth_edge_scores

                edge_scores = depth_edge_scores(geometry.depth[b, :n, 0], valid)
            if inference_options is not None and (
                inference_options.gs_depth_filter or inference_options.gs_scale_filter
            ):
                from .inference_filter import filter_candidates

                valid, geometry_filter_stats = _profiled_call(
                    "STAGEs.filter_candidates",
                    filter_candidates,
                    scene_raw,
                    geometry.depth[b, :n, 0],
                    valid,
                    depth_filter=inference_options.gs_depth_filter,
                    depth_rtol=inference_options.gs_depth_filter_rtol,
                    scale_filter=inference_options.gs_scale_filter,
                    scale_percentile=inference_options.gs_scale_filter_percentile,
                )
                routing_mask = routing_mask & valid[:, None]
            scene = _profiled_call(
                "STAGEs.make_scene",
                make_scene,
                scene_raw,
                valid,
                timestamps[b, :n],
                logits[b],
                dynamic_mask=routing_mask,
                is_static=bool(static[b]),
                voxel_size=static_voxel,
                frame_ids=frame_ids,
                camera_ids=None if cameras is None else cameras[b, :n],
                object_ids=None if objects is None else objects[b, :n],
                scene_id=(
                    scene_names if isinstance(scene_names, str) else scene_names[b]
                ),
                velocities=scene_velocities,
                voxel_fusion=self.config.voxel_fusion
                and (inference_options is None or inference_options.voxel_fusion),
                voxel_aggregation=self.config.voxel_aggregation,
                confidence=None,
                **scene_options,
            )
            if geometry_filter_stats is not None:
                scene.filter_statistics = geometry_filter_stats
            if edge_scores is not None:
                # Preserve a conservative boundary score for every fused GS.
                scene.depth_edge_scores = edge_scores.new_zeros(len(scene.gaussians))
                scene.depth_edge_scores.scatter_reduce_(
                    0, scene.candidate_to_fused, edge_scores[valid], reduce="amax"
                )
            scenes.append(scene)
            if inference_options is not None:
                routing_masks.append(routing_mask)
        result = {
            "voxel_size": static_voxel,
            "scenes": scenes,
            "dynamic_logits": None if self.config.static_only else logits,
            "geometry": geometry,
            "mask_input_used": mask_input_used,
        }
        if inference_options is not None:
            result["routing_masks"] = torch.stack(routing_masks)
        return result
