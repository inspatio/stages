"""GMOS motion masks, using a persistent worker on the pipeline's GPU."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from PIL import Image
import torch


def weight_paths(root):
    directory = root / "checkpoints/gmos"
    if directory.is_dir():
        return [directory / name for name in ("gmos.pth", "pi3.safetensors", "sam2.1_hiera_large.pt")]
    return [root / "checkpoints" / name for name in ("gmos.pth", "pi3.safetensors", "sam2.pt")]


def available(root):
    source = Path(os.environ.get("STAGES_GMOS_ROOT", str(root / "third_party/gmos")))
    return (source / "inference_gmos.py").is_file() and all(p.is_file() for p in weight_paths(root))


class GMOSWorker:
    def __init__(self, root, device):
        if not available(root):
            raise FileNotFoundError("Install the GMOS source and checkpoints first")
        self.root = root
        self.device = device
        self.process = None

    def run(self, frames, output):
        if self.process is None or self.process.poll() is not None:
            self.close()
            source = Path(os.environ.get("STAGES_GMOS_ROOT", self.root / "third_party/gmos"))
            index = self.device.index if self.device.index is not None else torch.cuda.current_device()
            visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            gpu = visible.split(",")[index].strip() if visible else str(index)
            self.process = subprocess.Popen(
                [os.environ.get("STAGES_GMOS_PYTHON", sys.executable), "-u",
                 Path(__file__).with_name("gmos_worker.py"), *weight_paths(self.root)],
                cwd=source, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            )
        self.process.stdin.write(json.dumps([str(frames), str(output)]) + "\n")
        self.process.stdin.flush()
        reply = self.process.stdout.readline()
        if not reply:
            raise RuntimeError(f"GMOS worker exited with code {self.process.wait()}")
        error = json.loads(reply)
        if error is not None:
            raise RuntimeError(f"GMOS: {error}")

    def close(self):
        if self.process is not None:
            self.process.stdin.close()
            self.process.wait()
            self.process.stdout.close()
            self.process = None


def predict(data, worker):
    masks = torch.zeros_like(data["images_all"][:, :, :1], dtype=torch.bool)
    cameras = data.get("camera_ids", data.get("observation_streams"))[0]
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        for camera in cameras.unique():
            indices = (cameras == camera).nonzero(as_tuple=True)[0]
            if len(indices) < 2:
                raise ValueError("GMOS needs at least two frames per camera")
            frames = folder / f"camera_{int(camera)}"
            frames.mkdir()
            for i, index in enumerate(indices):
                rgb = (
                    data["images_all"][0, index]
                    .detach()
                    .float()
                    .cpu()
                    .permute(1, 2, 0)
                    .numpy()
                )
                Image.fromarray((rgb * 255).round().astype(np.uint8)).save(
                    frames / f"{i:05d}.png"
                )
            output = folder / "masks"
            worker.run(frames, output)
            paths = sorted((output / "mos_frame" / frames.name).glob("*.png"))
            if len(paths) != len(indices):
                raise RuntimeError("GMOS returned an unexpected frame count")
            for index, path in zip(indices, paths):
                mask = np.asarray(Image.open(path)) > 0
                masks[0, index, 0] = torch.from_numpy(mask.copy()).to(masks.device)
    return masks
