"""Persistent STAGEs inference, independent of the source workspace."""

from pathlib import Path
from types import SimpleNamespace
import gc
import json
import torch
import numpy as np
from .models.stages import STAGEs, STAGEsConfig, InferenceOptions
from .inference.media import build_media_batch
from .inference.export import export_scene, save_masks

ROOT = Path(__file__).resolve().parents[1]


class Pipeline:
    def __init__(
        self,
        checkpoint=ROOT / "checkpoints/checkpoint.pt",
        config=ROOT / "config.json",
        backbone=None,
        device="cuda:0",
    ):
        self.sky_model = None
        self.gmos_worker = None
        self.tracker = None
        self.device = torch.device(device)
        config_path = Path(config).resolve()
        cfg = json.loads(config_path.read_text())
        path = Path(backbone or cfg["backbone"]["checkpoint"])
        if not path.is_absolute():
            path = config_path.parent / path
        opt = SimpleNamespace(
            checkpoint=str(path),
            intermediate_layers=cfg["backbone"]["intermediate_layers"],
        )
        self.model = STAGEs(opt, STAGEsConfig(**cfg["model"]))
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not state or not all(torch.is_tensor(v) for v in state.values()):
            raise ValueError("checkpoint.pt must contain only model tensors")
        self.model.head.load_state_dict(state, strict=True)
        self.model.to(self.device).eval().requires_grad_(False)

    def release_inference_memory(self):
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.synchronize(self.device)
                gc.collect()
                torch.cuda.empty_cache()

    @torch.inference_mode()
    def infer(
        self,
        inputs,
        output,
        *,
        dynamic=False,
        frames=12,
        static_precision=0.002,
        dynamic_precision=0.002,
        sky=True,
        depth_filter=True,
        scale_filter=True,
        interpolation=1,
        masks=None,
        target_area=512 * 512,
        depth_threshold=0.03,
        scale_percentile=99.8,
        opacity_threshold=0.05,
        viewer_depth_filter=False,
        mask_method="model",
        on_stage=None,
    ):
        inputs = [inputs] if isinstance(inputs, (str, Path)) else list(inputs)
        if frames < 1:
            raise ValueError("frames must be positive")
        if interpolation not in (1, 2, 4, 8):
            raise ValueError("interpolation must be 1, 2, 4 or 8")
        if interpolation > 1 and not dynamic:
            raise ValueError("Interpolation requires dynamic mode")
        def report(en, zh):
            if on_stage is None:
                print(zh, flush=True)
            else:
                on_stage(en, zh)

        report("Preparing input images and frames", "正在准备输入图像和帧")
        media = build_media_batch(
            inputs,
            masks=masks,
            dynamic=dynamic,
            num_frames=(
                frames
                if any(
                    Path(x).suffix.lower()
                    in {
                        ".mp4",
                        ".mov",
                        ".avi",
                        ".mkv",
                        ".webm",
                        ".m4v",
                        ".mpeg",
                        ".mpg",
                        ".ts",
                    }
                    for x in inputs
                )
                else None
            ),
            target_area=target_area,
        )
        data = {
            k: v.to(self.device) if torch.is_tensor(v) else v
            for k, v in media.data.items()
        }
        if mask_method not in ("model", "gmos"):
            raise ValueError("Unknown mask method")
        if dynamic and mask_method == "gmos":
            from .inference.gmos import GMOSWorker, predict

            report("Segmenting moving regions with GMOS", "使用 GMOS 分割动态区域")
            if self.gmos_worker is None:
                self.gmos_worker = GMOSWorker(ROOT, self.device)
            data["dynamic_masks_all"] = predict(data, self.gmos_worker)
            data["dynamic_masks_valid_all"] = torch.ones_like(data["dynamic_masks_all"])
        if sky:
            from .inference.skyseg import SkySegmenter

            report("Segmenting the sky", "正在分割天空区域")
            if self.sky_model is None:
                self.sky_model = SkySegmenter(
                    ROOT / "checkpoints/skyseg.onnx", device=str(self.device)
                )
            data["sky_masks_all"] = self.sky_model.predict(data["images_all"]).to(
                self.device
            )
        options = InferenceOptions(
            static_voxel_size=static_precision,
            dynamic_voxel_size=dynamic_precision,
            gs_depth_filter=depth_filter and not viewer_depth_filter,
            gs_depth_preview=viewer_depth_filter,
            gs_scale_filter=scale_filter,
            gs_depth_filter_rtol=depth_threshold,
            gs_scale_filter_percentile=scale_percentile,
        )
        report("Running STAGEs feed-forward reconstruction", "使用 STAGEs 进行前馈式重建")
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.device.type == "cuda",
        ):
            result = self.model(data, inference_options=options)
        scene = result["scenes"][0]
        if interpolation > 1:
            from .inference.track_motion import build_track_motion, make_tracker

            report("Predicting trajectories with CoTracker3", "使用 CoTracker3 进行轨迹预测")
            if self.tracker is None:
                self.tracker = make_tracker(
                    ROOT / "checkpoints/cotracker3_scaled_offline.pth", self.device
                )
            build_track_motion(
                scene,
                data["images_all"][0],
                result["geometry"],
                data["timestamps"][0],
                data["observation_frames"][0],
                data["camera_ids"][0],
                result["routing_masks"][0, :, 0],
                checkpoint=ROOT / "checkpoints/cotracker3_scaled_offline.pth",
                query_chunk_size=1024,
                interpolation_mode="continuous",
                tracker=self.tracker,
            )
        report("Exporting the Gaussian scene", "正在导出高斯场景")
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        manifest = export_scene(
            scene,
            output,
            dynamic=dynamic,
            interpolation_factor=interpolation,
            opacity_threshold=opacity_threshold,
        )
        from .inference.view_camera import first_frame_camera

        manifest["initial_camera"] = first_frame_camera(result["geometry"])
        if viewer_depth_filter:
            manifest["depth_filter"] = {
                "enabled": depth_filter,
                "threshold": depth_threshold,
            }
        if dynamic:
            from .inference.playback import viewer_playback, mask_preview_timeline

            report("Saving dynamic masks and preview video", "正在保存动态掩码和预览视频")
            manifest["playback"] = viewer_playback(media, manifest["dynamic"])
            save_masks(
                result["dynamic_logits"][0].sigmoid(),
                result["routing_masks"][0],
                media.observations,
                output,
            )
            from .inference.video import write_mp4

            masks_video = (
                ((result["dynamic_logits"][0, :, 0].sigmoid() >= 0.5).byte() * 255)
                .cpu()
                .numpy()
            )
            write_mp4(
                output / "mask.mp4",
                mask_preview_timeline(media),
                [np.repeat(frame[..., None], 3, axis=-1) for frame in masks_video],
            )
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
        return manifest
