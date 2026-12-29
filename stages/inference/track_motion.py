from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from stages.inference.color_space import linear_to_srgb, srgb_to_linear


def make_tracker(checkpoint, device):
    from .tracker import _OfflineCoTracker3

    root = Path(__file__).resolve().parents[2]
    return _OfflineCoTracker3(
        SimpleNamespace(
            cotracker_root=str(root / "third_party/co-tracker"),
            cotracker_checkpoint=str(checkpoint),
            compile_cotracker=False,
        ),
        device,
    )


def sample_depth_world(depth, camera, intrinsics, xy, mask):
    h, w = depth.shape
    finite = torch.isfinite(xy).all(-1)
    safe = torch.nan_to_num(xy).float()
    inside = finite & (safe[:, 0] >= 0) & (safe[:, 0] <= w - 1)
    inside &= (safe[:, 1] >= 0) & (safe[:, 1] <= h - 1)
    clipped = torch.stack((safe[:, 0].clamp(0, w - 1), safe[:, 1].clamp(0, h - 1)), -1)
    x0, y0 = clipped.floor().long().unbind(-1)
    x1, y1 = ((x0 + 1).clamp_max(w - 1), (y0 + 1).clamp_max(h - 1))
    z4 = torch.stack(
        (depth[y0, x0], depth[y0, x1], depth[y1, x0], depth[y1, x1]), -1
    ).float()
    good = inside & torch.isfinite(z4).all(-1) & (z4 > 0).all(-1)
    good &= z4.max(-1).values - z4.min(-1).values <= 0.1 * z4.min(-1).values
    good &= mask[y0, x0] & mask[y0, x1] & mask[y1, x0] & mask[y1, x1]
    grid = clipped / clipped.new_tensor([max(w - 1, 1), max(h - 1, 1)]) * 2 - 1
    z = F.grid_sample(
        depth.float()[None, None], grid[None, None], align_corners=True, mode="bilinear"
    )[0, 0, 0]
    fx, fy, cx, cy = intrinsics.float().unbind(-1)
    point = torch.stack(
        ((clipped[:, 0] - cx) * z / fx, (clipped[:, 1] - cy) * z / fy, z), -1
    )
    c2w = torch.linalg.inv(camera.float().T)
    world = point @ c2w[:3, :3].T + c2w[:3, 3]
    good &= torch.isfinite(world).all(-1)
    return (torch.nan_to_num(world), good, z)


def fill_local_motion(xyz, delta, good, regions, depths):
    from scipy.spatial import cKDTree

    result = torch.where(good[:, None], delta, 0).float()
    status = good.to(torch.uint8)
    points = xyz.detach().float().cpu().numpy()
    labels = regions.detach().cpu().numpy()
    valid = good.detach().cpu().numpy()
    z = depths.detach().float().cpu().numpy()
    for label in np.unique(labels[~valid]):
        if label <= 0:
            continue
        reference = np.flatnonzero((labels == label) & valid)
        missing = np.flatnonzero((labels == label) & ~valid)
        if not len(reference):
            continue
        tree = cKDTree(points[reference])
        for start in range(0, len(missing), 8192):
            ids = missing[start : start + 8192]
            distance, neighbors = tree.query(
                points[ids], k=list(range(1, min(4, len(reference)) + 1))
            )
            usable = np.isfinite(distance) & (distance <= 0.05 * z[ids, None])
            weights = np.where(usable, 1 / np.maximum(distance, 1e-08) ** 2, 0)
            total = weights.sum(-1, keepdims=True)
            weights /= np.maximum(total, 1e-30)
            target = torch.as_tensor(ids, device=xyz.device)
            neighbor = torch.as_tensor(reference[neighbors], device=xyz.device)
            values = (
                result[neighbor]
                * torch.as_tensor(weights, device=xyz.device, dtype=result.dtype)[
                    ..., None
                ]
            ).sum(1)
            result[target] = values
            status[target] = torch.as_tensor(
                np.where(total[:, 0] > 0, 2, 0), device=xyz.device, dtype=torch.uint8
            )
    return (result, status)


def _region_labels(mask, pixel_ids, objects=None):
    from scipy.ndimage import label

    labels, _ = label(mask.detach().cpu().numpy())
    regions = torch.as_tensor(labels.reshape(-1), device=pixel_ids.device)[
        pixel_ids
    ].long()
    if objects is not None:
        _, inverse = torch.unique(
            torch.stack((regions, objects.long()), -1), dim=0, return_inverse=True
        )
        regions = torch.where(regions > 0, inverse + 1, 0)
    return regions


def _pixel_gaussians(scene, frame, camera, timestamp, h, w):
    lookup = torch.full((h * w,), -1, device=scene.gaussians.device, dtype=torch.long)
    member = (scene.candidate_frame_id == frame) & (scene.candidate_camera_id == camera)
    ids = scene.candidate_to_fused[member]
    pixels = scene.candidate_pixel_id[member]
    valid = scene.is_dynamic[ids] & (scene.timestamps[ids] == timestamp)
    lookup[pixels[valid]] = ids[valid]
    return lookup


def _rgb_pairs(scene, li, ri, lp, rp):
    reverse = torch.full(
        (len(scene.gaussians),), -1, device=li.device, dtype=torch.long
    )
    reverse[ri] = rp
    valid = lp >= 0
    valid &= reverse[lp.clamp_min(0)] == li
    if scene.object_id is not None:
        valid &= scene.object_id[li] == scene.object_id[lp.clamp_min(0)]
    left = torch.where(valid, lp, -1)
    reverse.fill_(-1)
    reverse[left[valid]] = li[valid]
    return (left, reverse[ri])


@torch.inference_mode()
def build_track_motion(
    scene,
    images,
    geometry,
    timestamps,
    frame_ids,
    camera_ids,
    masks,
    *,
    checkpoint,
    query_chunk_size=1024,
    tracker=None,
    log=None,
    interpolation_attributes="xyz",
    interpolation_mode="nearest",
):
    if interpolation_attributes not in {"xyz", "xyz+rgb"}:
        raise ValueError("interpolation_attributes must be xyz or xyz+rgb")
    if interpolation_mode not in {"nearest", "continuous"}:
        raise ValueError("interpolation_mode must be nearest or continuous")
    continuous = interpolation_mode == "continuous"
    interpolate_rgb = interpolation_attributes == "xyz+rgb" or continuous
    if query_chunk_size < 1:
        raise ValueError("CoTracker query chunk size must be positive")
    device = scene.gaussians.device
    v, _, h, w = images.shape
    if (
        masks.shape != (v, h, w)
        or timestamps.shape != (v,)
        or frame_ids.shape != (v,)
        or (camera_ids.shape != (v,))
    ):
        raise ValueError("Track images, masks and observation metadata must align")
    times = sorted(timestamps.detach().cpu().unique().tolist())
    if len(times) < 2:
        raise ValueError("CoTracker interpolation requires at least two observed times")
    if not torch.isfinite(timestamps).all():
        raise ValueError("Track timestamps must be finite")
    keys = list(
        zip(camera_ids.detach().cpu().tolist(), frame_ids.detach().cpu().tolist())
    )
    if len(set(keys)) != len(keys):
        raise ValueError(
            "CoTracker requires unique (camera_id, source_frame_id) observations"
        )
    if geometry.depth.shape != (1, v, 1, h, w):
        raise ValueError("CoTracker depth must use the same context image grid")
    intervals, reports = ([], [])
    teacher = tracker

    def direction(source_time, target_time):
        nonlocal teacher
        indices = (scene.is_dynamic & (scene.timestamps == source_time)).nonzero(
            as_tuple=True
        )[0]
        delta = scene.gaussians.new_zeros((len(indices), 3), dtype=torch.float32)
        status = torch.zeros(len(indices), device=device, dtype=torch.uint8)
        partners = torch.full_like(indices, -1) if interpolate_rgb else None
        assigned = torch.zeros(len(indices), device=device, dtype=torch.bool)
        for view in (timestamps == source_time).nonzero(as_tuple=True)[0].tolist():
            member = (
                (scene.source_camera_id[indices] == camera_ids[view])
                & (scene.source_frame_id[indices] == frame_ids[view])
            ).nonzero(as_tuple=True)[0]
            if not len(member):
                continue
            assigned[member] = True
            target_views = (
                (timestamps == target_time) & (camera_ids == camera_ids[view])
            ).nonzero(as_tuple=True)[0]
            if len(target_views) != 1:
                raise ValueError(
                    "Each dynamic source camera needs the adjacent timestamp for CoTracker interpolation"
                )
            other = int(target_views[0])
            lookup = (
                _pixel_gaussians(
                    scene, frame_ids[other], camera_ids[other], target_time, h, w
                )
                if interpolate_rgb
                else None
            )
            ids = indices[member]
            pixels = scene.source_pixel_id[ids]
            xy = torch.stack((pixels % w, pixels // w), -1).float()
            source_world, source_valid, source_depth = sample_depth_world(
                geometry.depth[0, view, 0],
                geometry.cam_view[0, view],
                geometry.intrinsics[0, view],
                xy,
                masks[view],
            )
            objects = None if scene.object_id is None else scene.object_id[ids]
            regions = _region_labels(masks[view], pixels, objects)
            displacement = torch.zeros_like(source_world)
            reliable = torch.zeros(len(ids), device=device, dtype=torch.bool)
            if teacher is None:
                teacher = make_tracker(checkpoint, device)
            video = images[[view, other]][None].float() * 255
            for start in range(0, len(ids), query_chunk_size):
                stop = min(start + query_chunk_size, len(ids))
                queries = torch.cat(
                    (xy.new_zeros((stop - start, 1)), xy[start:stop]), -1
                )[None]
                if log is not None:
                    log(
                        f"CoTracker {source_time}→{target_time} camera={int(camera_ids[view])}: GS {start + 1}–{stop}/{len(ids)}"
                    )
                try:
                    with torch.autocast(device_type=device.type, enabled=False):
                        tracks, visibility, confidence = teacher(
                            video, queries, backward_tracking=False
                        )
                except torch.cuda.OutOfMemoryError as error:
                    raise RuntimeError(
                        "CoTracker 显存不足；请减小 --cotracker-query-chunk-size，这不会减少动态 GS 的输出数量。"
                    ) from error
                target_xy = tracks[0, 1].float()
                world, depth_valid, _ = sample_depth_world(
                    geometry.depth[0, other, 0],
                    geometry.cam_view[0, other],
                    geometry.intrinsics[0, other],
                    target_xy,
                    masks[other],
                )
                accepted = (
                    source_valid[start:stop]
                    & depth_valid
                    & (visibility[0, 1] > 0.8)
                    & (confidence[0, 1] > 0.5)
                    & torch.isfinite(confidence[0, 1])
                )
                displacement[start:stop] = world - source_world[start:stop]
                reliable[start:stop] = accepted
                if interpolate_rgb:
                    rounded = torch.nan_to_num(target_xy).round()
                    tx = rounded[:, 0].clamp(0, w - 1).long()
                    ty = rounded[:, 1].clamp(0, h - 1).long()
                    partners[member[start:stop]] = torch.where(
                        accepted, lookup[ty * w + tx], -1
                    )
            displacement, quality = fill_local_motion(
                scene.gaussians[ids, :3], displacement, reliable, regions, source_depth
            )
            delta[member], status[member] = (displacement, quality)
        if not assigned.all():
            raise ValueError(
                "Dynamic Gaussian provenance does not match the input observations"
            )
        return (indices, delta, status, partners)

    for left, right in zip(times, times[1:]):
        li, ld, ls, lp = direction(left, right)
        ri, rd, rs, rp = direction(right, left)
        interval = dict(
            left=left,
            right=right,
            left_indices=li,
            right_indices=ri,
            left_delta=ld,
            right_delta=rd,
            left_status=ls,
            right_status=rs,
        )
        if interpolate_rgb:
            lp, rp = _rgb_pairs(scene, li, ri, lp, rp)
            interval.update(left_rgb_partner=lp, right_rgb_partner=rp)
            if continuous:
                from .continuous_motion import prepare_pairs

                prepare_pairs(scene, interval, lp)
        intervals.append(interval)
        report = dict(left=left, right=right)
        for name, quality in (("left", ls), ("right", rs)):
            report[name] = dict(
                gaussians=len(quality),
                direct=int((quality == 1).sum()),
                filled=int((quality == 2).sum()),
                held=int((quality == 0).sum()),
            )
            if interpolate_rgb:
                paired = int((interval[f"{name}_rgb_partner"] >= 0).sum())
                report[name].update(rgb_paired=paired, rgb_held=len(quality) - paired)
        if continuous:
            for name in ("left", "right"):
                report[name]["rgb_candidate_pairs"] = report[name]["rgb_paired"]
                report[name]["rgb_paired"] = len(interval["pair_left"])
                report[name]["rgb_held"] = report[name]["gaussians"] - len(
                    interval["pair_left"]
                )
            report.update(
                pairs=len(interval["pair_left"]),
                left_unpaired=len(li) - len(interval["pair_left"]),
                right_unpaired=len(ri) - len(interval["pair_right"]),
            )
        reports.append(report)
        if log is not None:
            log(f"稠密运动区间 {left}→{right}: {report}")
    motion = dict(
        format=(
            "STAGEs.cotracker_motion.v2"
            if interpolate_rgb
            else "STAGEs.cotracker_motion.v1"
        ),
        interpolation_attributes=interpolation_attributes,
        intervals=intervals,
        report=dict(
            method="cotracker",
            query_mode="every_dynamic_gaussian_representative_pixel",
            interpolation_attributes=interpolation_attributes,
            query_chunk_size=query_chunk_size,
            checkpoint=str(checkpoint),
            visibility_threshold=0.8,
            confidence_threshold=0.5,
            depth_jump_relative_tolerance=0.1,
            fill_radius_relative_depth=0.05,
            reference_rule="nearest_observed_time_ties_left",
            blend="none",
            intervals=reports,
        ),
    )
    if interpolate_rgb:
        motion["report"].update(
            rgb_rule="reciprocal_nearest_pixel_final_gs_pairs",
            rgb_color_space="linear_rgb",
            rgb_fallback="reference_color",
        )
    motion["interpolation_mode"] = interpolation_mode
    motion["report"]["interpolation_mode"] = interpolation_mode
    if continuous:
        motion.update(
            format="STAGEs.cotracker_motion.v3", interpolation_attributes="all"
        )
        motion["report"].update(
            interpolation_attributes="all",
            reference_rule="fixed_interval_pairs",
            blend="paired_morph_unpaired_smoothstep_opacity",
            pair_position_tolerance_scales=3.0,
            pair_covariance_ratio_limit=16.0,
            rgb_fallback="source_color_with_opacity_fade",
        )
    scene.track_motion = motion
    return motion


def interpolate_dynamic(scene, timestamp, *, opacity_threshold=0.0):
    time = float(timestamp)
    for interval in scene.track_motion["intervals"]:
        if interval["left"] < time < interval["right"]:
            amount = (time - interval["left"]) / (interval["right"] - interval["left"])
            if scene.track_motion.get("interpolation_mode", "nearest") == "continuous":
                from .continuous_motion import interpolate

                return interpolate(scene, interval, amount, opacity_threshold)
            midpoint = interval["left"] + (interval["right"] - interval["left"]) * 0.5
            name, movement = (
                ("left", amount) if time <= midpoint else ("right", 1 - amount)
            )
            indices = interval[f"{name}_indices"]
            selected = scene.gaussians[indices, 3] >= opacity_threshold
            gs = scene.gaussians[indices[selected]].float().clone()
            gs[:, :3] += interval[f"{name}_delta"][selected].float() * movement
            if scene.track_motion.get("interpolation_attributes", "xyz") == "xyz+rgb":
                partner = interval[f"{name}_rgb_partner"][selected]
                paired = partner >= 0
                reference = indices[selected][paired]
                left_ids, right_ids = (
                    (reference, partner[paired])
                    if name == "left"
                    else (partner[paired], reference)
                )
                color_left = srgb_to_linear(scene.gaussians[left_ids, 11:14].float())
                color_right = srgb_to_linear(scene.gaussians[right_ids, 11:14].float())
                gs[paired, 11:14] = linear_to_srgb(
                    torch.lerp(color_left, color_right, amount)
                ).clamp(0, 1)
            return gs
    raise ValueError(
        "CoTracker query must lie strictly inside a prepared observed interval"
    )
