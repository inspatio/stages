from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .voxel_fusion import FusionResult, fuse_voxels, voxel_average


@dataclass
class STAGEsScene:
    gaussians: torch.Tensor
    is_dynamic: torch.Tensor
    timestamps: torch.Tensor
    source_frame_id: torch.Tensor
    source_camera_id: torch.Tensor
    source_pixel_id: torch.Tensor
    object_id: torch.Tensor | None
    dynamic_probability: torch.Tensor
    candidate_to_fused: torch.Tensor
    candidate_frame_id: torch.Tensor
    candidate_camera_id: torch.Tensor
    candidate_pixel_id: torch.Tensor
    counts: torch.Tensor
    observed_timestamps: torch.Tensor
    scene_id: str = ""
    velocities: torch.Tensor | None = None
    confidence: torch.Tensor | None = None
    filter_statistics: dict[str, int] | None = None
    track_motion: dict | None = None
    depth_edge_scores: torch.Tensor | None = None

    def reference_time(self, timestamp, *, random=False):
        times = self.observed_timestamps.sort().values
        time = torch.as_tensor(timestamp, device=times.device)
        if bool((times == time).any()):
            return times[(times == time).nonzero(as_tuple=True)[0][0]]
        if len(times) < 2 or bool(time < times[0]) or bool(time > times[-1]):
            raise ValueError(
                "Dynamic velocity rendering requires a time inside the context window"
            )
        right = torch.searchsorted(times, time)
        left = right - 1
        if random:
            return times[left + torch.randint(2, (), device=times.device)]
        return torch.where(
            time - times[left] <= times[right] - time, times[left], times[right]
        )

    def can_render(self, timestamp):
        if self.track_motion is not None:
            time = torch.as_tensor(
                timestamp, device=self.timestamps.device, dtype=torch.float64
            )
            return (
                not bool(self.is_dynamic.any())
                or bool((self.observed_timestamps == time).any())
                or any(
                    (
                        item["left"] < float(time) < item["right"]
                        for item in self.track_motion["intervals"]
                    )
                )
            )
        if not bool(self.is_dynamic.any()) or bool(self.observes(timestamp)):
            return True
        times = self.observed_timestamps
        return self.velocities is not None and bool(
            (timestamp >= times.min()) & (timestamp <= times.max())
        )

    def at(
        self, timestamp: float | torch.Tensor, *, reference_timestamp=None
    ) -> torch.Tensor:
        time = torch.as_tensor(
            timestamp,
            device=self.timestamps.device,
            dtype=torch.float64 if self.track_motion is not None else None,
        )
        if self.track_motion is not None:
            if not bool(self.is_dynamic.any()):
                return self.gaussians
            if bool((self.observed_timestamps == time).any()):
                return self.gaussians[~self.is_dynamic | (self.timestamps == time)]
            from stages.inference.track_motion import interpolate_dynamic

            dynamic = interpolate_dynamic(self, timestamp)
            return torch.cat((self.gaussians[~self.is_dynamic], dynamic))
        if self.velocities is None:
            return self.gaussians[~self.is_dynamic | (self.timestamps == time)]
        if not bool(self.is_dynamic.any()):
            return self.gaussians + self.velocities.sum() * 0
        reference = (
            self.reference_time(time)
            if reference_timestamp is None
            else torch.as_tensor(reference_timestamp, device=time.device)
        )
        if not bool(self.observes(reference)):
            raise ValueError("Motion reference must be an observed context timestamp")
        selected = ~self.is_dynamic | (self.timestamps == reference)
        gaussians = self.gaussians[selected].float()
        span = self.observed_timestamps.max() - self.observed_timestamps.min()
        span = torch.where(span > 0, span, torch.ones_like(span))
        delta = ((time - reference) / span).float()
        xyz = gaussians[:, :3] + self.velocities[selected].float() * delta
        return torch.cat((xyz, gaussians[:, 3:]), dim=-1)

    def observes(self, timestamp: float | torch.Tensor) -> torch.Tensor:
        return (
            self.observed_timestamps
            == torch.as_tensor(timestamp, device=self.timestamps.device)
        ).any()

    def statistics(self) -> dict[str, int | float]:
        candidates, fused = (len(self.candidate_to_fused), len(self.gaussians))
        result = {
            "candidates": candidates,
            "fused": fused,
            "fusion_ratio": 1 - fused / max(1, candidates),
            "mean_group_size": candidates / max(1, fused),
            "static_gaussians": int((~self.is_dynamic).sum()),
            "dynamic_gaussians": int(self.is_dynamic.sum()),
            "opacity_pruned": 0,
        }
        if self.filter_statistics is not None:
            result.update(self.filter_statistics)
        return result


def _fuse_scene_candidates(
    gaussians: torch.Tensor,
    groups: torch.Tensor,
    objects: torch.Tensor | None,
    static_size: float,
    dynamic_size: float,
    aggregation: str = "mean",
) -> FusionResult:
    if static_size == dynamic_size:
        return fuse_voxels(
            gaussians, groups, static_size, objects, aggregation=aggregation
        )
    inverse = torch.empty_like(groups, dtype=torch.long)
    fused_parts, representatives, counts = ([], [], [])
    offset = 0
    for selected, size in ((groups == -1, static_size), (groups != -1, dynamic_size)):
        indices = selected.nonzero(as_tuple=True)[0]
        part = fuse_voxels(
            gaussians[indices],
            groups[indices],
            size,
            None if objects is None else objects[indices],
            aggregation=aggregation,
        )
        inverse[indices] = part.inverse + offset
        fused_parts.append(part.gaussians)
        representatives.append(indices[part.representative])
        counts.append(part.counts)
        offset += len(part.gaussians)
    return FusionResult(
        torch.cat(fused_parts),
        torch.cat(representatives),
        inverse,
        torch.cat(counts),
        "separate_static_dynamic",
    )


def make_scene(
    raw: torch.Tensor,
    valid: torch.Tensor,
    timestamps: torch.Tensor,
    dynamic_logits: torch.Tensor,
    *,
    dynamic_mask: torch.Tensor | None = None,
    is_static: bool = False,
    voxel_size: float = 0.002,
    static_voxel_size: float | None = None,
    dynamic_voxel_size: float | None = None,
    frame_ids: torch.Tensor | None = None,
    camera_ids: torch.Tensor | None = None,
    object_ids: torch.Tensor | None = None,
    scene_id: str = "",
    velocities: torch.Tensor | None = None,
    voxel_fusion: bool = True,
    confidence: torch.Tensor | None = None,
    voxel_aggregation: str = "mean",
) -> STAGEsScene:
    static_size = voxel_size if static_voxel_size is None else static_voxel_size
    dynamic_size = voxel_size if dynamic_voxel_size is None else dynamic_voxel_size
    for name, size in (
        ("static_voxel_size", static_size),
        ("dynamic_voxel_size", dynamic_size),
    ):
        if (
            isinstance(size, bool)
            or not isinstance(size, (int, float))
            or (not math.isfinite(size))
            or (size <= 0)
        ):
            raise ValueError(f"{name} must be finite and positive")
    v, h, w = raw.shape[:3]
    if timestamps.shape != (v,) or not torch.isfinite(timestamps).all():
        raise ValueError(
            "One finite timestamp is required for every context observation"
        )
    probability = dynamic_logits.reshape(v, h, w).sigmoid()
    if is_static:
        dynamic = torch.zeros_like(valid, dtype=torch.bool)
    else:
        dynamic = (
            probability >= 0.5
            if dynamic_mask is None
            else dynamic_mask.reshape(v, h, w).bool()
        )
    frame_ids = torch.arange(v, device=raw.device) if frame_ids is None else frame_ids
    camera_ids = (
        torch.arange(v, device=raw.device) if camera_ids is None else camera_ids
    )
    frames = frame_ids[:, None, None].expand(v, h, w)[valid]
    cameras = camera_ids[:, None, None].expand(v, h, w)[valid]
    pixels = (
        torch.arange(h * w, device=raw.device).reshape(1, h, w).expand(v, -1, -1)[valid]
    )
    times = timestamps[:, None, None].expand(v, h, w)[valid]
    dyn = dynamic[valid]
    _, view_time_ids = torch.unique(timestamps, sorted=True, return_inverse=True)
    time_ids = view_time_ids[:, None, None].expand(v, h, w)[valid]
    groups = torch.where(dyn, time_ids, -1)
    objects = None if object_ids is None else object_ids.reshape(v, h, w)[valid]
    if voxel_fusion:
        fusion = _fuse_scene_candidates(
            raw[valid], groups, objects, static_size, dynamic_size, voxel_aggregation
        )
    else:
        candidates = raw[valid]
        identity = torch.arange(len(candidates), device=raw.device)
        fusion = FusionResult(
            candidates, identity, identity, torch.ones_like(identity), "disabled"
        )
    opacity = raw[valid][:, 3] if voxel_aggregation == "opacity_weighted" else None
    fused_velocity = None
    if velocities is not None:
        if velocities.shape != (v, h, w, 3):
            raise ValueError("Candidate velocities must have shape [V,H,W,3]")
        values = velocities[valid].float() * dyn[:, None]
        if voxel_fusion:
            fused_velocity = voxel_average(
                values, fusion.inverse, fusion.counts, opacity
            )
        else:
            fused_velocity = values
        fusion.gaussians = fusion.gaussians + velocities.sum() * 0
    idx = fusion.representative
    fused_confidence = None
    if confidence is not None:
        if confidence.shape != valid.shape:
            raise ValueError("Confidence must have shape [V,H,W]")
        values = confidence[valid].float()
        values = values.masked_fill(
            ~torch.isfinite(values) | (values <= 0), float("nan")
        )
        if voxel_fusion:
            fused_confidence = voxel_average(
                values, fusion.inverse, fusion.counts, opacity
            )
        else:
            fused_confidence = values
    probs = probability[valid].float()
    if voxel_fusion:
        probs = voxel_average(probs, fusion.inverse, fusion.counts, opacity)
    return STAGEsScene(
        fusion.gaussians,
        dyn[idx],
        times[idx],
        frames[idx],
        cameras[idx],
        pixels[idx],
        None if objects is None else objects[idx],
        probs,
        fusion.inverse,
        frames,
        cameras,
        pixels,
        fusion.counts,
        timestamps.unique(),
        scene_id,
        fused_velocity,
        fused_confidence,
    )
