from __future__ import annotations
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Sequence
import numpy as np
from PIL import Image, ImageOps
import torch
from stages.inference.image_geometry import omega_balanced_target_shape
from stages.inference.video import VideoTimeline, image_timeline, read_video_timeline

IMAGE_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
)
VIDEO_EXTENSIONS = frozenset(
    {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpeg", ".mpg", ".ts"}
)


@dataclass
class MediaBatch:
    data: dict
    observations: list[dict]
    streams: list[dict]

    @property
    def image_hw(self) -> tuple[int, int]:
        return tuple((int(value) for value in self.data["images_all"].shape[-2:]))

    @property
    def batch(self) -> dict:
        return self.data


def _natural_key(path: Path):
    return [
        int(part) if part.isdigit() else part.casefold()
        for part in re.split("(\\d+)", str(path))
    ]


def _arguments(paths: str | Path | Sequence[str | Path]) -> list[Path]:
    values = [paths] if isinstance(paths, (str, Path)) else list(paths)
    if not values:
        raise ValueError("At least one input path is required")
    result = [Path(value).expanduser().resolve() for value in values]
    for path in result:
        if not path.exists():
            raise FileNotFoundError(f"Media path does not exist: {path}")
    return result


def _expand(paths: Sequence[Path]) -> tuple[list[Path], str]:
    result = []
    for path in paths:
        if path.is_dir():
            children = sorted(
                (
                    item
                    for item in path.iterdir()
                    if item.is_file()
                    and item.suffix.lower() in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
                ),
                key=_natural_key,
            )
            if not children:
                raise ValueError(
                    f"No supported images or videos directly inside folder: {path}"
                )
            result.extend(children)
        elif path.suffix.lower() in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
            result.append(path)
        else:
            raise ValueError(f"Unsupported media extension: {path}")
    kinds = {
        "image" if path.suffix.lower() in IMAGE_EXTENSIONS else "video"
        for path in result
    }
    if len(kinds) != 1:
        raise ValueError(
            "Images and videos cannot be mixed in one input; pass only images or only videos"
        )
    if len(result) != len(set(result)):
        raise ValueError("A media file was supplied more than once")
    return (result, kinds.pop())


def _image(path: Path) -> Image.Image:
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).copy()


def _video_frames(path: Path, indices: Sequence[int]):
    import av

    selected = set(indices)
    decoded = 0
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {path}")
        for index, frame in enumerate(container.decode(container.streams.video[0])):
            if index in selected:
                decoded += 1
                yield Image.fromarray(frame.to_ndarray(format="rgb24"))
            if index >= indices[-1]:
                break
    if decoded != len(indices):
        raise ValueError(
            f"Could not decode all requested frames from {path}: expected {len(indices)}, got {decoded}"
        )


def _timeline(path: Path) -> VideoTimeline:
    try:
        timeline = read_video_timeline(path)
    except (ValueError, IndexError) as error:
        raise ValueError(f"Cannot read video timing for {path}: {error}") from error
    if not timeline.pts:
        raise ValueError(f"Video contains no frames: {path}")
    return timeline


def _sample_indices(count: int, num_frames: int | None) -> list[int]:
    if num_frames is None:
        return list(range(count))
    if num_frames > count:
        raise ValueError(
            f"Requested {num_frames} frames per video, but a video only contains {count} frames"
        )
    return np.linspace(0, count - 1, num_frames, dtype=np.int64).tolist()


def _sampled_timeline(timeline: VideoTimeline, indices: Sequence[int]) -> VideoTimeline:
    pts = [timeline.pts[index] for index in indices]
    end = timeline.pts[-1] + timeline.durations[-1]
    durations = [right - left for left, right in zip(pts, pts[1:])] + [end - pts[-1]]
    return VideoTimeline(pts, durations, timeline.time_base, timeline.rate)


def _assert_synchronized(
    reference: VideoTimeline, candidate: VideoTimeline, path: Path
) -> None:
    if len(reference.pts) != len(candidate.pts):
        raise ValueError(
            f"Multiple videos must have equal frame counts; {path} has {len(candidate.pts)}, expected {len(reference.pts)}"
        )
    if not math.isclose(
        float(reference.rate), float(candidate.rate), rel_tol=1e-05, abs_tol=1e-06
    ):
        raise ValueError(
            f"Multiple videos must have matching frame rates; {path} has {float(candidate.rate):g} FPS, expected {float(reference.rate):g}"
        )
    left = np.asarray(reference.pts, dtype=np.float64) * float(reference.time_base)
    right = np.asarray(candidate.pts, dtype=np.float64) * float(candidate.time_base)
    tolerance = max(1e-06, 0.001 / float(reference.rate))
    if not np.allclose(left, right, rtol=0, atol=tolerance):
        raise ValueError(
            f"Multiple videos must have synchronized presentation timestamps: {path}; align the streams before reconstruction"
        )
    end_left = float(
        (reference.pts[-1] + reference.durations[-1]) * reference.time_base
    )
    end_right = float(
        (candidate.pts[-1] + candidate.durations[-1]) * candidate.time_base
    )
    if not math.isclose(end_left, end_right, rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"Multiple videos must have matching durations: {path}")


def _match_stems(sources: Sequence[Path], masks: Sequence[Path]) -> list[Path]:
    lookup: dict[str, list[Path]] = {}
    for path in masks:
        lookup.setdefault(path.stem.casefold(), []).append(path)
    if len(sources) != len(masks):
        raise ValueError(
            f"Mask folder has {len(masks)} files but input has {len(sources)}; matching basenames are required"
        )
    result = []
    for source in sources:
        candidates = lookup.get(source.stem.casefold(), [])
        if len(candidates) != 1:
            raise ValueError(
                f"Mask folder must contain exactly one file with basename '{source.stem}' for {source}"
            )
        result.append(candidates[0])
    if len(set(result)) != len(result):
        raise ValueError(
            "Duplicate input basenames make mask-folder matching ambiguous; pass explicit ordered mask files instead"
        )
    return result


def _image_mask_records(
    mask_paths: Sequence[Path], sources: Sequence[Path]
) -> list[tuple[Image.Image, dict]]:
    files, kind = _expand(mask_paths)
    if kind == "image":
        if any((path.is_dir() for path in mask_paths)):
            files = _match_stems(sources, files)
        if len(files) != len(sources):
            raise ValueError(
                f"Expected one mask per input image ({len(sources)}), got {len(files)}"
            )
        return [(_image(path), {"path": str(path)}) for path in files]
    records = []
    for path in files:
        timeline = _timeline(path)
        records.extend(
            (
                (image.convert("L"), {"path": str(path), "frame_index": index})
                for index, image in enumerate(
                    _video_frames(path, range(len(timeline.pts)))
                )
            )
        )
    if len(records) != len(sources):
        raise ValueError(
            f"Mask videos must contain one frame per input image: expected {len(sources)}, got {len(records)}"
        )
    return records


def _mask_images_for_video(
    paths: Sequence[Path], native_count: int, indices: Sequence[int]
):
    files, kind = _expand(paths)
    if kind != "image":
        raise ValueError("This video mask group must contain image files")
    if len(files) == native_count:
        files = [files[index] for index in indices]
    elif len(files) != len(indices):
        raise ValueError(
            f"Video image masks must have either all {native_count} native frames or exactly {len(indices)} sampled frames, got {len(files)}"
        )
    return [(_image(path), {"path": str(path)}) for path in files]


def _video_mask_records(
    mask_paths: Sequence[Path],
    sources: Sequence[Path],
    timelines: Sequence[VideoTimeline],
    per_stream_indices: Sequence[Sequence[int]],
) -> list[list[tuple[Image.Image, dict]]]:
    if len(mask_paths) == 1 and mask_paths[0].is_dir() and (len(sources) > 1):
        groups = [mask_paths[0] / source.stem for source in sources]
        if all((path.is_dir() for path in groups)):
            return [
                _mask_images_for_video([path], len(timeline.pts), indices)
                for path, timeline, indices in zip(
                    groups, timelines, per_stream_indices
                )
            ]
    if (
        len(mask_paths) == len(sources)
        and len(sources) > 1
        and all((path.is_dir() for path in mask_paths))
    ):
        return [
            _mask_images_for_video([path], len(timeline.pts), indices)
            for path, timeline, indices in zip(
                mask_paths, timelines, per_stream_indices
            )
        ]
    files, kind = _expand(mask_paths)
    if kind == "video":
        if any((path.is_dir() for path in mask_paths)):
            files = _match_stems(sources, files)
        if len(files) != len(sources):
            raise ValueError(
                f"Expected one mask video per input video ({len(sources)}), got {len(files)}"
            )
        result = []
        for path, timeline, indices in zip(files, timelines, per_stream_indices):
            _assert_synchronized(timeline, _timeline(path), path)
            result.append(
                [
                    (image.convert("L"), {"path": str(path), "frame_index": int(index)})
                    for index, image in zip(indices, _video_frames(path, indices))
                ]
            )
        return result
    if len(sources) == 1:
        return [
            _mask_images_for_video(
                mask_paths, len(timelines[0].pts), per_stream_indices[0]
            )
        ]
    if any((path.is_dir() for path in mask_paths)):
        raise ValueError(
            "For multiple videos, image masks need one subfolder per video basename, or one mask folder argument per video"
        )
    native_counts = [len(timeline.pts) for timeline in timelines]
    sampled_counts = [len(indices) for indices in per_stream_indices]
    if len(files) == sum(native_counts):
        counts = native_counts
    elif len(files) == sum(sampled_counts):
        counts = sampled_counts
    else:
        raise ValueError(
            "The ordered mask-image list must cover every video's native frames or every video's sampled frames"
        )
    result, start = ([], 0)
    for count, native_count, indices in zip(counts, native_counts, per_stream_indices):
        result.append(
            _mask_images_for_video(files[start : start + count], native_count, indices)
        )
        start += count
    return result


def _target_shape(
    first: Image.Image, target_area: int, image_hw: Sequence[int] | None
) -> tuple[int, int]:
    if image_hw is not None:
        if len(image_hw) != 2 or any(
            (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value <= 0
                or value % 16
                for value in image_hw
            )
        ):
            raise ValueError(
                "image_hw must contain positive integer height/width, both multiples of 16"
            )
        return (int(image_hw[0]), int(image_hw[1]))
    if (
        isinstance(target_area, bool)
        or not isinstance(target_area, (int, np.integer))
        or target_area <= 0
    ):
        raise ValueError("target_area must be a positive integer number of pixels")
    reference_side = max(16, int(round(math.sqrt(target_area) / 16)) * 16)
    return omega_balanced_target_shape(first.height / first.width, reference_side, 16)


def _geometry(image: Image.Image, image_hw: tuple[int, int]) -> dict:
    height, width = (image.height, image.width)
    target_h, target_w = image_hw
    if width / height > target_w / target_h:
        crop_h, crop_w = (
            height,
            max(1, min(width, round(height * target_w / target_h))),
        )
    else:
        crop_h, crop_w = (
            max(1, min(height, round(width * target_h / target_w))),
            width,
        )
    top, left = ((height - crop_h) // 2, (width - crop_w) // 2)
    sy, sx = (target_h / crop_h, target_w / crop_w)
    return {
        "original_hw": [height, width],
        "crop_box": [top, left, crop_h, crop_w],
        "resize_hw": [target_h, target_w],
        "source_to_input": [
            [sx, 0.0, sx * (0.5 - left) - 0.5],
            [0.0, sy, sy * (0.5 - top) - 0.5],
            [0.0, 0.0, 1.0],
        ],
    }


def _transform(image: Image.Image, geometry: dict, *, nearest=False) -> Image.Image:
    top, left, height, width = geometry["crop_box"]
    target_h, target_w = geometry["resize_hw"]
    return image.crop((left, top, left + width, top + height)).resize(
        (target_w, target_h),
        Image.Resampling.NEAREST if nearest else Image.Resampling.BICUBIC,
    )


def _mask_tensor(
    image: Image.Image, geometry: dict, threshold: float, invert: bool
) -> torch.Tensor:
    if [image.height, image.width] != geometry["original_hw"]:
        raise ValueError(
            f"Mask size {[image.height, image.width]} does not match RGB size {geometry['original_hw']}; provide masks on the original RGB pixel grid"
        )
    if image.mode not in {"1", "L", "I", "I;16", "I;16B", "I;16L", "F"}:
        image = image.convert("L")
    values = np.asarray(_transform(image, geometry, nearest=True)).astype(np.float32)
    if not np.isfinite(values).all() or values.min() < 0:
        raise ValueError("Mask values must be finite and nonnegative")
    maximum = float(values.max())
    if image.mode == "F" and maximum > 1:
        raise ValueError("Floating-point masks must contain values in [0,1]")
    if maximum > 1:
        values /= 65535.0 if image.mode.startswith("I") or maximum > 255 else 255.0
    if values.max() > 1:
        raise ValueError(
            "Mask values must use a binary, 8-bit, 16-bit or [0,1] grayscale encoding"
        )
    binary = values >= threshold
    if invert:
        binary = ~binary
    return torch.from_numpy(np.ascontiguousarray(binary))[None]


def build_media_batch(
    inputs: str | Path | Sequence[str | Path],
    *,
    masks: str | Path | Sequence[str | Path] | None = None,
    dynamic: bool = False,
    num_frames: int | None = None,
    target_area: int = 512 * 512,
    image_hw: Sequence[int] | None = None,
    image_fps: float = 24.0,
    mask_threshold: float = 0.5,
    invert_mask: bool = False,
) -> MediaBatch:
    if num_frames is not None and (
        isinstance(num_frames, bool)
        or not isinstance(num_frames, int)
        or num_frames <= 0
    ):
        raise ValueError(
            "num_frames must be a positive integer, or omitted for all native frames"
        )
    if not math.isfinite(image_fps) or image_fps <= 0:
        raise ValueError("image_fps must be positive and finite")
    if not math.isfinite(mask_threshold) or not 0 < mask_threshold <= 1:
        raise ValueError("mask_threshold must be in (0,1]")
    sources, kind = _expand(_arguments(inputs))
    mask_paths = None if masks is None else _arguments(masks)
    if kind == "image" and num_frames is not None:
        raise ValueError(
            "num_frames applies to video inputs only; choose the desired image files explicitly"
        )
    observations, streams, rgb_values, valid_values, label_values = ([], [], [], [], [])
    target_hw = None

    def add(
        image,
        *,
        source,
        source_frame_index,
        camera_id,
        timestamp,
        time_seconds,
        mask=None,
    ):
        nonlocal target_hw
        if target_hw is None:
            target_hw = _target_shape(image, target_area, image_hw)
        geometry = _geometry(image, target_hw)
        rgb = (
            np.asarray(_transform(image.convert("RGB"), geometry), dtype=np.float32)
            / 255.0
        )
        rgb_values.append(torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1))
        if "A" in image.getbands():
            alpha = np.asarray(
                _transform(image.getchannel("A"), geometry, nearest=True)
            )
            valid_values.append(torch.from_numpy(np.ascontiguousarray(alpha > 0))[None])
        else:
            valid_values.append(torch.ones((1, *target_hw), dtype=torch.bool))
        observation = dict(
            source_path=str(source),
            source_frame_index=int(source_frame_index),
            camera_id=int(camera_id),
            timestamp=int(timestamp),
            time_seconds=float(time_seconds),
            **geometry,
        )
        if mask is not None:
            mask_image, provenance = mask
            try:
                label_values.append(
                    _mask_tensor(mask_image, geometry, mask_threshold, invert_mask)
                )
            except ValueError as error:
                raise ValueError(
                    f"Invalid mask for {source} frame {source_frame_index}: {error}"
                ) from error
            observation["mask_source"] = provenance
        observations.append(observation)

    if kind == "image":
        mask_records = (
            _image_mask_records(mask_paths, sources)
            if mask_paths
            else [None] * len(sources)
        )
        for index, (source, mask) in enumerate(zip(sources, mask_records)):
            add(
                _image(source),
                source=source,
                source_frame_index=index,
                camera_id=0,
                timestamp=index,
                time_seconds=index / image_fps,
                mask=mask,
            )
        streams.append(
            dict(
                camera_id=0,
                source_path=None,
                source_paths=[str(path) for path in sources],
                observation_indices=list(range(len(sources))),
                timeline=image_timeline(len(sources), image_fps),
            )
        )
    else:
        timelines = [_timeline(path) for path in sources]
        if dynamic:
            for source, timeline in zip(sources[1:], timelines[1:]):
                _assert_synchronized(timelines[0], timeline, source)
        per_stream_indices = [
            _sample_indices(len(timeline.pts), num_frames) for timeline in timelines
        ]
        mask_groups = (
            _video_mask_records(mask_paths, sources, timelines, per_stream_indices)
            if mask_paths
            else [[None] * len(indices) for indices in per_stream_indices]
        )
        for camera_id, (source, timeline, indices, mask_records) in enumerate(
            zip(sources, timelines, per_stream_indices, mask_groups)
        ):
            start = len(observations)
            for sample_id, (native_index, image, mask) in enumerate(
                zip(indices, _video_frames(source, indices), mask_records)
            ):
                add(
                    image,
                    source=source,
                    source_frame_index=native_index,
                    camera_id=camera_id,
                    timestamp=sample_id,
                    time_seconds=float(timeline.pts[native_index] * timeline.time_base),
                    mask=mask,
                )
            streams.append(
                dict(
                    camera_id=camera_id,
                    source_path=str(source),
                    source_frame_count=len(timeline.pts),
                    source_fps=float(timeline.rate),
                    observation_indices=list(range(start, len(observations))),
                    timeline=_sampled_timeline(timeline, indices),
                )
            )
    frames = torch.tensor(
        [[item["source_frame_index"] for item in observations]], dtype=torch.int64
    )
    cameras = torch.tensor(
        [[item["camera_id"] for item in observations]], dtype=torch.int64
    )
    times = torch.tensor(
        [[item["timestamp"] for item in observations]], dtype=torch.int64
    )
    data = dict(
        images_all=torch.stack(rgb_values)[None],
        masks_all=torch.stack(valid_values)[None],
        timestamps=times,
        observation_frames=frames,
        camera_ids=cameras,
        observation_streams=cameras,
        num_input_views=len(observations),
        is_static_scene=torch.tensor([not dynamic]),
        scene_id=[sources[0].parent.name or "scene"],
    )
    if label_values:
        data["dynamic_masks_all"] = torch.stack(label_values)[None]
        data["dynamic_masks_valid_all"] = data["masks_all"].clone()
    return MediaBatch(data, observations, streams)


__all__ = ["MediaBatch", "build_media_batch", "IMAGE_EXTENSIONS", "VIDEO_EXTENSIONS"]
