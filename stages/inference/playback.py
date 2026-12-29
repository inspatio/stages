"""Viewer timing: 1x means twelve original observations per second."""

import numpy as np
from fractions import Fraction
from .video import VideoTimeline


def viewer_playback(media, dynamic_frames):
    stream = media.streams[0]
    observations = [media.observations[i] for i in stream["observation_indices"]]
    count = len(observations)
    timestamps = [item["timestamp"] for item in observations]
    exported = [item["timestamp"] for item in dynamic_frames]
    duration = count / 12
    video = "source_fps" in stream
    if video:
        source_duration = stream["timeline"].duration_seconds
        default_speed = duration / source_duration
        seconds = np.interp(
            exported, timestamps, [item["time_seconds"] for item in observations]
        )
        frame_times = (seconds * default_speed).tolist()
    else:
        source_duration = duration
        default_speed = 1.0
        frame_times = [float(timestamp) / 12 for timestamp in exported]
    return {
        "frame_times": frame_times,
        "duration": duration,
        "default_speed": default_speed,
        "source_duration": source_duration,
        "source_fps": stream.get("source_fps"),
        "original_frames": count,
        "base_fps": 12,
    }


def mask_preview_timeline(media):
    # Concatenate camera streams while retaining each sampled frame's duration.
    pts, durations, offset = [], [], 0
    unit = Fraction(1, 1_000_000)
    for stream in media.streams:
        timeline = stream["timeline"]
        local = [round(value * timeline.time_base / unit) for value in timeline.pts]
        end = round(timeline.duration_seconds / float(unit))
        pts.extend(offset + value for value in local)
        durations.extend([b - a for a, b in zip(local, local[1:])] + [end - local[-1]])
        offset += end
    return VideoTimeline(pts, durations, unit, media.streams[0]["timeline"].rate)
