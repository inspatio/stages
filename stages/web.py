"""Single-worker web inference with a resident model."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import importlib.util
import json
import uuid
import shutil
import threading
import logging
import time
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from .pipeline import Pipeline, ROOT
from .gpu_status import GPUStatus


class WebOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dynamic: bool = False
    frames: int = Field(default=12, ge=1)
    static_precision: Literal[0.001, 0.002, 0.004] = 0.001
    dynamic_precision: Literal[0.001, 0.002, 0.004] = 0.001
    sky: bool = True
    depth_filter: bool = True
    scale_filter: bool = True
    scale_percentile: float = Field(default=99.8, gt=0, le=100, allow_inf_nan=False)
    interpolation: Literal[1, 2, 4, 8] = 1
    mask_method: Literal["model", "gmos"] = "model"


def create_app(device):
    app = FastAPI(title="STAGEs")
    executor = ThreadPoolExecutor(max_workers=1)
    state = {"ready": False, "error": None}
    jobs = {}
    active_jobs = deque()
    jobs_lock = threading.Lock()
    pipeline = None
    gpu_status = GPUStatus(device)

    def load():
        nonlocal pipeline
        try:
            gpu_status.bind_device()
            pipeline = Pipeline(device=device)
            state["ready"] = True
            logging.getLogger("uvicorn.error").info("STAGEs model ready on %s", device)
        except Exception as exc:
            state["error"] = str(exc)
            logging.getLogger("uvicorn.error").exception("STAGEs model loading failed")

    executor.submit(load)
    app.mount("/assets", StaticFiles(directory=ROOT / "web"), name="assets")
    output = ROOT / "outputs/web"
    output.mkdir(parents=True, exist_ok=True)
    app.mount("/results", StaticFiles(directory=output), name="results")

    @app.get("/")
    def index():
        return FileResponse(ROOT / "web/index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/status")
    def status():
        return {
            **state,
            "sky": (ROOT / "checkpoints/skyseg.onnx").is_file()
            and importlib.util.find_spec("onnxruntime") is not None,
            "interpolation": (
                ROOT / "checkpoints/cotracker3_scaled_offline.pth"
            ).is_file()
            and importlib.util.find_spec("cotracker") is not None,
            "gmos": __import__(
                "stages.inference.gmos", fromlist=["available"]
            ).available(ROOT),
        }

    @app.get("/api/gpu")
    def gpu():
        # FastAPI runs this synchronous route in its thread pool, independently
        # of the model's single-worker inference queue.
        return gpu_status.snapshot()

    @app.get("/api/jobs/{job}")
    def job_status(job: str):
        with jobs_lock:
            if job not in jobs:
                raise HTTPException(404, "Unknown job")
            result = dict(jobs[job], queue_position=0, tasks_ahead=0)
            result["stages"] = list(result["stages"])
            if result["status"] == "queued":
                ahead = list(active_jobs)[: active_jobs.index(job)]
                # Position counts waiting jobs; tasks_ahead also includes the
                # currently running job. Completed/failed jobs never count.
                result["queue_position"] = 1 + sum(
                    jobs[key]["status"] == "queued" for key in ahead
                )
                result["tasks_ahead"] = len(ahead)
            return result

    def finish_job(job, result):
        with jobs_lock:
            jobs[job].update(result)
            active_jobs.remove(job)

    @app.post("/api/infer")
    def infer(files: list[UploadFile] = File(...), options: str = Form("{}")):
        if not state["ready"]:
            raise HTTPException(503, "Model is not ready")
        try:
            validated = WebOptions.model_validate_json(options)
        except ValidationError:
            raise HTTPException(400, "Invalid inference options")
        values = validated.model_dump()
        if not validated.dynamic:
            values.update(mask_method="model", frames=12)
        if validated.interpolation > 1 and not validated.dynamic:
            raise HTTPException(400, "Interpolation requires dynamic mode")
        capabilities = status()
        for enabled, key in [
            (validated.sky, "sky"),
            (validated.interpolation > 1, "interpolation"),
            (values["mask_method"] == "gmos", "gmos"),
        ]:
            if enabled and not capabilities[key]:
                raise HTTPException(
                    400, f"{key}: required weights or dependencies are unavailable"
                )
        job = uuid.uuid4().hex
        root = output / job
        root.mkdir()
        inputs = []
        for i, upload in enumerate(files):
            path = root / (str(i) + Path(upload.filename or "input").suffix.lower())
            with path.open("wb") as stream:
                shutil.copyfileobj(upload.file, stream)
            inputs.append(str(path))

        def run():
            def report_stage(en, zh):
                with jobs_lock:
                    jobs[job]["stages"].append({"at": time.time(), "en": en, "zh": zh})
                logging.getLogger("uvicorn.error").info("[%s] %s", job, zh)

            try:
                with jobs_lock:
                    jobs[job]["status"] = "running"
                manifest = (
                    pipeline.infer(
                        inputs, root / "scene", viewer_depth_filter=True,
                        on_stage=report_stage, **values
                    )
                    or {}
                )
                plys = sorted((root / "scene/static").glob("*.ply")) + sorted(
                    (root / "scene/dynamic").glob("*.ply")
                )
                result = {
                    "status": "done",
                    "files": [
                        f"/results/{job}/scene/" + str(p.relative_to(root / "scene"))
                        for p in plys
                    ],
                    "mask": (
                        f"/results/{job}/scene/mask.mp4" if values["dynamic"] else None
                    ),
                    "dynamic": values["dynamic"],
                    "initial_camera": manifest.get("initial_camera"),
                    "playback": manifest.get("playback"),
                    "depth_filter": {
                        **manifest.get("depth_filter", {}),
                        "scores": {
                            f"/results/{job}/scene/{entry['path']}": f"/results/{job}/scene/{entry['depth_edges_path']}"
                            for entry in [
                                manifest.get("static", {}),
                                *manifest.get("dynamic", []),
                            ]
                            if "depth_edges_path" in entry
                        },
                    },
                }
            except Exception as exc:
                logging.getLogger("uvicorn.error").exception("[%s] Reconstruction failed", job)
                result = {"status": "error", "error": str(exc)}
            # Run after the exception handler so its traceback no longer owns tensors.
            try:
                pipeline.release_inference_memory()
            except Exception as exc:
                logging.getLogger("uvicorn.error").exception("[%s] GPU cleanup failed", job)
                if result["status"] == "done":
                    result = {"status": "error", "error": f"GPU cleanup failed: {exc}"}
            finish_job(job, result)

        # Register and submit under the same lock, so simultaneous uploads
        # enter the displayed queue in exactly the executor's FIFO order.
        with jobs_lock:
            jobs[job] = {"status": "queued", "stages": []}
            active_jobs.append(job)
            try:
                executor.submit(run)
            except RuntimeError:
                active_jobs.remove(job)
                del jobs[job]
                raise HTTPException(503, "Inference service is shutting down")
        return {"job": job, **job_status(job)}

    @app.on_event("shutdown")
    def close():
        executor.shutdown(wait=True)
        if pipeline is not None and pipeline.gmos_worker is not None:
            pipeline.gmos_worker.close()

    return app
