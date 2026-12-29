from dataclasses import dataclass
from contextlib import contextmanager, ExitStack
from fractions import Fraction
import os
from pathlib import Path
import tempfile
import numpy as np


@dataclass
class VideoTimeline:
    pts: list[int]
    durations: list[int]
    time_base: Fraction
    rate: Fraction

    @property
    def duration_seconds(self):
        return float((self.pts[-1] + self.durations[-1]) * self.time_base)


def read_video_timeline(path: Path) -> VideoTimeline:
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        time_base = Fraction(stream.time_base)
        rate = stream.average_rate or stream.guessed_rate
        pts = []
        last_duration = 0
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError(f"MP4 export requires video frame timestamps: {path}")
            pts.append(int(frame.pts * frame.time_base / time_base))
            last_duration = int(getattr(frame, "duration", 0) or 0)
        if not pts or any((b <= a for a, b in zip(pts, pts[1:]))):
            raise ValueError(f"MP4 export requires increasing video timestamps: {path}")
        if rate is None or rate <= 0:
            raise ValueError(f"MP4 export requires a valid video frame rate: {path}")
        durations = [b - a for a, b in zip(pts, pts[1:])]
        durations.append(
            last_duration
            or (durations[-1] if durations else max(1, round(1 / rate / time_base)))
        )
        start = pts[0]
        return VideoTimeline(
            [value - start for value in pts], durations, time_base, Fraction(rate)
        )


def image_timeline(count: int, fps: float) -> VideoTimeline:
    rate = Fraction(str(fps)).limit_denominator(1000000)
    return VideoTimeline(list(range(count)), [1] * count, 1 / rate, rate)


@contextmanager
def _mp4_writer(path: Path, timeline: VideoTimeline):
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.stem}.", suffix=".mp4"
    )
    os.close(fd)
    try:
        with av.open(temporary, mode="w", format="mp4") as container:
            stream = container.add_stream("libx264", rate=timeline.rate)
            stream.pix_fmt = "yuv420p"
            stream.time_base = timeline.time_base
            stream.codec_context.time_base = timeline.time_base
            stream.options = {"crf": "18", "preset": "medium", "bf": "0"}
            durations = dict(zip(timeline.pts, timeline.durations))

            def mux(packets):
                for packet in packets:
                    timestamp = int(packet.pts * packet.time_base / timeline.time_base)
                    packet.duration = round(
                        durations[timestamp] * timeline.time_base / packet.time_base
                    )
                    container.mux(packet)

            count = 0

            def write(rgb):
                nonlocal count
                index = count
                if index >= len(timeline.pts):
                    raise ValueError("Too many rendered MP4 frames")
                if index == 0:
                    stream.height, stream.width = rgb.shape[:2]
                frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                frame.pts = timeline.pts[index]
                frame.time_base = timeline.time_base
                mux(stream.encode(frame))
                count += 1

            yield write
            if count != len(timeline.pts):
                raise ValueError(
                    f"Expected {len(timeline.pts)} MP4 frames, got {count}"
                )
            mux(stream.encode())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_mp4(path: Path, timeline: VideoTimeline, frames):
    with _mp4_writer(path, timeline) as write:
        for rgb in frames:
            write(rgb)
