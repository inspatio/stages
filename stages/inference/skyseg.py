from pathlib import Path
import math
import numpy as np
from PIL import Image
import torch

MODEL_URL = "https://huggingface.co/JianyuanWang/skyseg/resolve/main/skyseg.onnx"


class SkySegmenter:

    def __init__(self, checkpoint, threshold=32 / 255, *, device="cuda"):
        if not math.isfinite(threshold) or not 0 < threshold < 1:
            raise ValueError("skyseg threshold must be in (0,1)")
        self.threshold = threshold
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("skyseg requires a CUDA device; CPU inference is disabled")
        if not torch.cuda.is_available():
            raise RuntimeError("skyseg requires CUDA; CPU fallback is disabled")
        device_id = (
            self.device.index
            if self.device.index is not None
            else torch.cuda.current_device()
        )
        path = Path(checkpoint).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"skyseg 权重不存在：{path}；下载地址：{MODEL_URL}")
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError(
                "skyseg 需要 onnxruntime-gpu；请在推理环境安装 requirements.txt"
            ) from error
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError(
                "skyseg requires onnxruntime-gpu with CUDAExecutionProvider; CPU fallback is disabled"
            )
        ort.preload_dlls()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        self.session = ort.InferenceSession(
            str(path),
            sess_options=options,
            providers=[("CUDAExecutionProvider", {
                "device_id": device_id, "arena_extend_strategy": "kSameAsRequested",
            })],
        )
        self.session.disable_fallback()
        self.shrink_arena = ort.RunOptions()
        self.shrink_arena.add_run_config_entry(
            "memory.enable_memory_arena_shrinkage", f"gpu:{device_id}"
        )
        if "CUDAExecutionProvider" not in self.session.get_providers():
            raise RuntimeError(
                "skyseg CUDA session initialization failed; CPU fallback is disabled"
            )

    def predict(self, images):
        import cv2

        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError("skyseg images must have shape [B,V,3,H,W]")
        b, v, _, h, w = images.shape
        masks = []
        for index, frame in enumerate(images.detach().cpu().float().flatten(0, 1)):
            rgb = frame.permute(1, 2, 0).numpy()
            if not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
                raise ValueError("skyseg images must be finite RGB in [0,1]")
            rgb = (rgb * 255).astype(np.uint8)
            x = cv2.resize(rgb, (320, 320)).astype(np.float32) / 255
            x = (x - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
                [0.229, 0.224, 0.225], dtype=np.float32
            )
            x = x.transpose(2, 0, 1)[None].copy()
            score = np.asarray(
                self.session.run(
                    [self.session.get_outputs()[0].name],
                    {self.session.get_inputs()[0].name: x},
                    self.shrink_arena if index == b * v - 1 else None,
                )[0]
            ).squeeze()
            if score.ndim != 2 or not np.isfinite(score).all():
                raise ValueError(f"skyseg invalid output at observation {index}")
            lo, hi = (float(score.min()), float(score.max()))
            if hi - lo <= 1e-08:
                raise ValueError(
                    f"skyseg constant output at observation {index}; cannot normalize reliably"
                )
            score = ((score - lo) / (hi - lo) * 255).astype(np.uint8)
            score = cv2.resize(score, (w, h))
            masks.append(torch.from_numpy(score >= self.threshold * 255))
        return torch.stack(masks).reshape(b, v, 1, h, w)


def save_sky_masks(images, sky_masks, output):
    root = Path(output)
    directory = root / "sky_masks"
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for index, (image, mask) in enumerate(
        zip(images.flatten(0, 1), sky_masks.flatten(0, 1))
    ):
        mask = mask[0].cpu().numpy()
        rgb = (
            image.detach().cpu().permute(1, 2, 0).float().numpy().clip(0, 1) * 255
        ).astype(np.uint8)
        overlay = rgb.copy()
        overlay[mask] = (0.5 * rgb[mask] + np.array([127.5, 0, 0])).astype(np.uint8)
        name, overlay_name = (f"{index:06d}.png", f"{index:06d}_overlay.png")
        Image.fromarray(mask.astype(np.uint8) * 255).save(directory / name)
        Image.fromarray(overlay).save(directory / overlay_name)
        records.append(
            dict(
                observation_index=index,
                mask=f"sky_masks/{name}",
                overlay=f"sky_masks/{overlay_name}",
            )
        )
    return records
