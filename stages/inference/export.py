from __future__ import annotations
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any
import numpy as np
from PIL import Image
import torch
from stages.models.scene_manager import STAGEsScene
from stages.inference.video import write_mp4


def ensure_output_layout(output_dir: str | Path) -> Path:
    root = Path(output_dir)
    for name in ("static", "dynamic", "cameras", "masks"):
        (root / name).mkdir(parents=True, exist_ok=True)
    return root


def write_gaussian_ply(gaussians: torch.Tensor, path: str | Path) -> None:
    if gaussians.ndim != 2 or gaussians.shape[1] != 14:
        raise ValueError("Gaussian PLY requires a tensor with shape [N, 14]")
    values = gaussians.detach().to(device="cpu", dtype=torch.float32).numpy()
    if not np.isfinite(values).all():
        raise ValueError("Cannot export nonfinite Gaussian parameters")
    if np.any(values[:, 4:7] <= 0):
        raise ValueError("Gaussian scales must be positive before PLY export")
    if np.any((values[:, 3] < 0) | (values[:, 3] > 1)):
        raise ValueError("Gaussian opacity must lie in [0, 1]")
    rotation_norm = np.linalg.norm(values[:, 7:11], axis=1)
    if np.any(rotation_norm <= 0):
        raise ValueError("Gaussian rotation quaternion must be nonzero")
    names = [
        "x",
        "y",
        "z",
        "nx",
        "ny",
        "nz",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    ]
    vertices = np.zeros(len(values), dtype=[(name, "<f4") for name in names])
    for axis, name in enumerate(("x", "y", "z")):
        vertices[name] = values[:, axis]
    for axis in range(3):
        vertices[f"f_dc_{axis}"] = (values[:, 11 + axis] - 0.5) / 0.28209479177387814
        vertices[f"scale_{axis}"] = np.log(values[:, 4 + axis])
    opacity = np.clip(values[:, 3].astype(np.float64), 1e-08, 1 - 1e-08)
    vertices["opacity"] = np.log(opacity) - np.log1p(-opacity)
    for axis in range(4):
        vertices[f"rot_{axis}"] = values[:, 7 + axis] / rotation_norm
    header = [
        "ply",
        "format binary_little_endian 1.0",
        "comment STAGEs 3D Gaussian splats; SH degree 0; quaternion WXYZ",
        f"element vertex {len(values)}",
    ]
    header.extend((f"property float {name}" for name in names))
    header.append("end_header\n")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write("\n".join(header).encode("ascii"))
            vertices.tofile(handle)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def dynamic_export_timeline(timestamps, interpolation_factor: int = 1) -> list[dict]:
    if (
        isinstance(interpolation_factor, bool)
        or not isinstance(interpolation_factor, int)
        or interpolation_factor < 1
    ):
        raise ValueError("interpolation_factor 必须是大于等于 1 的整数")
    times = sorted(set(timestamps))
    if any((not math.isfinite(value) for value in times)):
        raise ValueError("Observed timestamps must be finite")
    if interpolation_factor > 1 and len(times) < 2:
        raise ValueError("动态内插至少需要两个不同的观测时间戳")
    span = times[-1] - times[0] if len(times) > 1 else 1
    if not math.isfinite(span):
        raise ValueError("Context time span must be finite")
    result = []
    for index, left in enumerate(times):
        result.append(
            dict(
                timestamp=left,
                kind="original",
                reference_timestamp=left,
                reference_index=index,
                normalized_delta=0.0,
            )
        )
        if index + 1 == len(times):
            continue
        right = times[index + 1]
        for part in range(1, interpolation_factor):
            timestamp = left + (right - left) * (part / interpolation_factor)
            if not result[-1]["timestamp"] < timestamp < right:
                raise ValueError(
                    "内插时间戳精度不足，请先平移／缩放 --timestamps 或降低内插倍率"
                )
            reference_index = index if 2 * part <= interpolation_factor else index + 1
            reference = times[reference_index]
            result.append(
                dict(
                    timestamp=timestamp,
                    kind="interpolated",
                    reference_timestamp=reference,
                    reference_index=reference_index,
                    normalized_delta=(timestamp - reference) / span,
                )
            )
    width = max(6, len(str(max(0, len(result) - 1))))
    for index, record in enumerate(result):
        record["path"] = f"dynamic/time_{index:0{width}d}_{record['kind']}.ply"
        reference_index = record["reference_index"] * interpolation_factor
        record["reference_path"] = (
            f"dynamic/time_{reference_index:0{width}d}_original.ply"
        )
    return result


def write_velocities(velocities: torch.Tensor, path: Path) -> None:
    values = velocities.detach().to(device="cpu", dtype=torch.float32).numpy()
    if values.ndim != 2 or values.shape[1] != 3 or (not np.isfinite(values).all()):
        raise ValueError("Velocities must be finite with shape [N, 3]")
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.save(handle, values, allow_pickle=False)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def export_scene(
    scene: STAGEsScene,
    output_dir: str | Path,
    *,
    dynamic: bool,
    save_velocities: bool = False,
    interpolation_factor: int = 1,
    opacity_threshold: float = 0.01,
) -> dict[str, Any]:
    if (
        isinstance(opacity_threshold, bool)
        or not isinstance(opacity_threshold, (int, float))
        or (not math.isfinite(opacity_threshold))
        or (not 0 <= opacity_threshold <= 1)
    ):
        raise ValueError("opacity_threshold must be finite and in [0, 1]")
    opacity = scene.gaussians[:, 3].float()
    if not torch.isfinite(opacity).all() or bool(((opacity < 0) | (opacity > 1)).any()):
        raise ValueError("Gaussian opacity must be finite and lie in [0, 1]")
    keep_opacity = opacity >= opacity_threshold
    if not dynamic and bool(scene.is_dynamic.any()):
        raise ValueError(
            "A static reconstruction cannot contain dynamically routed Gaussians"
        )
    if not dynamic and interpolation_factor != 1:
        raise ValueError("动态内插只用于 --dynamic 模式")
    tracked = scene.track_motion is not None
    if tracked and save_velocities:
        raise ValueError(
            "CoTracker piecewise transport does not export model velocity files"
        )
    if save_velocities or (interpolation_factor > 1 and (not tracked)):
        if scene.velocities is None:
            raise ValueError("速度保存和动态内插需要支持 predict_velocity 的模型")
        if (
            scene.velocities.shape != (len(scene.gaussians), 3)
            or not torch.isfinite(scene.velocities).all()
        ):
            raise ValueError("Velocities must be finite with shape [N, 3]")
    observed = scene.observed_timestamps.detach().cpu().tolist()
    timeline = dynamic_export_timeline(observed, interpolation_factor)
    root = ensure_output_layout(output_dir)

    def write_depth_scores(scores, record):
        path = str(Path(record["path"]).with_suffix(".depth.bin"))
        values = scores.detach().float().cpu().numpy()
        if len(values) != record["gaussians"]:
            raise ValueError("Depth scores must match exported Gaussian rows")
        np.nan_to_num(values, nan=np.finfo(np.float32).max).astype("<f4").tofile(
            root / path
        )
        record["depth_edges_path"] = path

    def write_group(selected, record):
        record["gaussians_before_filter"] = int(selected.sum().item())
        selected = selected & keep_opacity
        gaussians = scene.gaussians[selected]
        delta = record.get("normalized_delta", 0.0)
        if delta:
            gaussians = gaussians.float().clone()
            gaussians[:, :3] += scene.velocities[selected].float() * delta
        write_gaussian_ply(gaussians, root / record["path"])
        record["gaussians"] = len(gaussians)
        if scene.depth_edge_scores is not None:
            write_depth_scores(scene.depth_edge_scores[selected], record)
        record["opacity_filtered"] = record["gaussians_before_filter"] - len(gaussians)
        if save_velocities:
            record["velocity_path"] = str(
                Path(record["path"]).with_suffix(".velocities.npy")
            )
            write_velocities(scene.velocities[selected], root / record["velocity_path"])
        return record

    static_file = write_group(~scene.is_dynamic, {"path": "static/scene.ply"})
    dynamic_files = []
    if dynamic:
        for record in timeline:
            if tracked and record["kind"] == "interpolated":
                from stages.inference.track_motion import interpolate_dynamic

                gs = interpolate_dynamic(
                    scene, record["timestamp"], opacity_threshold=opacity_threshold
                )
                interval = next(
                    (
                        item
                        for item in scene.track_motion["intervals"]
                        if item["left"] < record["timestamp"] < item["right"]
                    )
                )
                side = (
                    "left"
                    if record["reference_timestamp"] == interval["left"]
                    else "right"
                )
                continuous = (
                    scene.track_motion.get("interpolation_mode", "nearest")
                    == "continuous"
                )
                before = len(interval[f"{side}_indices"])
                stage = "reference_frame"
                if continuous:
                    before = len(interval["left_indices"]) + len(
                        interval["right_indices"]
                    )
                    endpoint_ids = torch.cat(
                        (interval["left_indices"], interval["right_indices"])
                    )
                    removed = int(
                        (scene.gaussians[endpoint_ids, 3] < opacity_threshold).sum()
                    )
                    record.update(
                        endpoint_gaussians_before_filter=before,
                        endpoint_opacity_filtered=removed,
                    )
                    from .continuous_motion import selection

                    pairs = len(selection(scene, interval, opacity_threshold)[0])
                    record["paired_gaussians"] = pairs
                    before -= len(interval["pair_left"])
                    stage = "fixed_endpoints"
                    record.pop("reference_timestamp", None)
                record.pop("normalized_delta", None)
                record.update(
                    source_timestamps=[interval["left"], interval["right"]],
                    gaussians_before_filter=before,
                    gaussians=len(gs),
                    opacity_filtered=before - len(gs),
                    opacity_filter_stage=stage,
                )
                write_gaussian_ply(gs, root / record["path"])
                if scene.depth_edge_scores is not None:
                    scores = scene.depth_edge_scores
                    if continuous:
                        pl, pr, ul, ur = selection(scene, interval, opacity_threshold)
                        li, ri = interval["left_indices"], interval["right_indices"]
                        scores = torch.cat(
                            (
                                torch.maximum(scores[li[pl]], scores[ri[pr]]),
                                scores[li[ul]],
                                scores[ri[ur]],
                            )
                        )
                    else:
                        ids = interval[f"{side}_indices"]
                        scores = scores[
                            ids[scene.gaussians[ids, 3] >= opacity_threshold]
                        ]
                    write_depth_scores(scores, record)
                dynamic_files.append(record)
                continue
            reference = scene.timestamps.new_tensor(record["reference_timestamp"])
            selected = scene.is_dynamic & (scene.timestamps == reference)
            dynamic_files.append(write_group(selected, record))
    result = {
        "static": static_file,
        "dynamic": dynamic_files,
        "statistics": scene.statistics(),
        "export_filter": {
            "opacity_threshold": float(opacity_threshold),
            "comparison": ">=",
        },
    }
    if tracked:
        result["motion"] = dict(
            scene.track_motion["report"],
            interpolation_factor=interpolation_factor,
            position_rule="Move only the nearest endpoint GS group toward the adjacent endpoint, scaled by fractional interval distance.",
            opacity_filter_stage="reference_frame",
        )
        if scene.track_motion.get("interpolation_mode", "nearest") == "continuous":
            result["motion"].update(
                position_rule="Fixed endpoint pairs morph; unmatched endpoints move and fade.",
                opacity_filter_stage="fixed_endpoints",
            )
    elif save_velocities or interpolation_factor > 1:
        result["motion"] = {
            "interpolation_factor": interpolation_factor,
            "time_origin": min(observed),
            "time_end": max(observed),
            "normalization_span": max(observed) - min(observed) or 1,
            "velocity_units": "VGGT world-coordinate displacement per normalized context window; not per second.",
            "position_rule": "xyz(t) = xyz(reference) + v * (t - reference) / normalization_span",
            "reference_rule": "Nearest observed time; ties choose the earlier time.",
            "velocity_layout": "float32 [N,3] (vx,vy,vz), rows match the corresponding PLY; static velocities are zero.",
        }
    return result


def _mask_array(value: torch.Tensor, count: int, label: str) -> np.ndarray:
    array = value.detach().float().cpu().numpy()
    if array.ndim == 5 and array.shape[0] == 1:
        array = array[0]
    if array.ndim == 4 and array.shape[1] == 1:
        array = array[:, 0]
    if array.ndim != 3 or array.shape[0] != count:
        raise ValueError(f"{label} must have shape [V,1,H,W] matching the observations")
    if not np.isfinite(array).all() or np.any((array < 0) | (array > 1)):
        raise ValueError(f"{label} must contain finite values in [0, 1]")
    return array


def save_masks(
    predicted_probs: torch.Tensor,
    routing_masks: torch.Tensor,
    observations: list[dict],
    output_dir: str | Path,
    *,
    threshold: float = 0.5,
) -> list[dict]:
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Mask prediction threshold must lie in [0, 1]")
    root = ensure_output_layout(output_dir)
    probability = _mask_array(
        predicted_probs, len(observations), "Predicted probabilities"
    )
    routing = _mask_array(routing_masks, len(observations), "Routing masks")
    if probability.shape != routing.shape:
        raise ValueError("Prediction and routing masks must use the same pixel grid")
    if np.any((routing != 0) & (routing != 1)):
        raise ValueError("Routing masks must be binary")
    for name in ("predicted", "probability", "routing"):
        (root / "masks" / name).mkdir(parents=True, exist_ok=True)
    records = []
    for index, observation in enumerate(observations):
        name = f"view_{index:06d}.png"
        paths = {
            kind: f"masks/{kind}/{name}"
            for kind in ("predicted", "probability", "routing")
        }
        Image.fromarray(
            ((probability[index] >= threshold) * 255).astype(np.uint8)
        ).save(root / paths["predicted"])
        Image.fromarray((probability[index] * 65535).round().astype(np.uint16)).save(
            root / paths["probability"]
        )
        Image.fromarray((routing[index] * 255).astype(np.uint8)).save(
            root / paths["routing"]
        )
        records.append(
            {
                "view_index": index,
                "timestamp": observation["timestamp"],
                "camera_id": observation.get("camera_id", index),
                **paths,
            }
        )
    return records
