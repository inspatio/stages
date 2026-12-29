"""Bounded, cached telemetry for the GPU used by the inference service."""

import csv
import io
import math
import subprocess
import threading
import time


class GPUStatus:
    def __init__(self, device):
        self.device = str(device)
        self._lock = threading.Lock()
        self._snapshot = None
        self._sampled_at = float("-inf")
        self._uuid = None

    def bind_device(self):
        """Resolve the logical device through CUDA, including visibility/order.

        Called by the model-loading worker, never by a telemetry request. Using
        the CUDA UUID avoids treating a logical CUDA index as an nvidia-smi index.
        Failure leaves monitoring unavailable without preventing model loading.
        """
        try:
            import torch

            device = torch.device(self.device)
            uuid = (
                str(torch.cuda.get_device_properties(device).uuid)
                if device.type == "cuda"
                else None
            )
            # PyTorch's _CUuuid string is a bare UUID, whereas nvidia-smi
            # requires the GPU- prefix (and returns it in query results).
            if uuid and not uuid.startswith(("GPU-", "MIG-")):
                uuid = "GPU-" + uuid
        except Exception:
            uuid = None
        with self._lock:
            self._uuid = uuid
            self._snapshot = None

    def snapshot(self):
        with self._lock:
            if self._snapshot is not None and time.monotonic() - self._sampled_at < 3:
                return self._snapshot
            payload = {
                "available": False,
                "device": self.device,
                "gpus": [],
                "error": None,
            }
            if self._uuid is None:
                payload.update(error="device_unavailable", sampled_at=time.time())
                return payload
            try:
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        "--id=" + self._uuid,
                        "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,uuid",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=10,
                )
                gpus = []
                for row in csv.reader(
                    io.StringIO(result.stdout), skipinitialspace=True
                ):
                    if not row:
                        continue
                    if len(row) != 9:
                        raise ValueError("Unexpected telemetry format")
                    if row[8].strip() != self._uuid:
                        continue

                    def number(value):
                        try:
                            parsed = float(value.strip())
                            return (
                                parsed
                                if math.isfinite(parsed) and parsed >= 0
                                else None
                            )
                        except ValueError:
                            return None

                    gpus.append(
                        dict(
                            index=int(row[0]),
                            name=row[1].strip(),
                            **dict(
                                zip(
                                    [
                                        "utilization_percent",
                                        "memory_used_mib",
                                        "memory_total_mib",
                                        "temperature_c",
                                        "power_watts",
                                        "power_limit_watts",
                                    ],
                                    map(number, row[2:8]),
                                )
                            )
                        )
                    )
                if len(gpus) > 1:
                    raise ValueError("Ambiguous inference GPU")
                payload.update(
                    available=bool(gpus), gpus=gpus, error=None if gpus else "no_gpu"
                )
            except subprocess.TimeoutExpired:
                payload["error"] = "timeout"
            except FileNotFoundError:
                payload["error"] = "command_missing"
            except subprocess.CalledProcessError:
                payload["error"] = "query_failed"
            except (OSError, ValueError):
                payload["error"] = "unavailable"
            payload["sampled_at"] = time.time()
            self._snapshot = payload
            self._sampled_at = time.monotonic()
            return payload
