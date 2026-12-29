#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse


def main():
    p = argparse.ArgumentParser(description="STAGEs image/video reconstruction")
    p.add_argument("--input", nargs="+", required=True)
    p.add_argument("--output", default="outputs/scene")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--checkpoint", default="checkpoints/checkpoint.pt")
    p.add_argument("--config", default="config.json")
    p.add_argument("--backbone")
    p.add_argument("--dynamic", action="store_true")
    p.add_argument("--frames", type=int, default=12)
    p.add_argument("--static-precision", type=float, default=0.002)
    p.add_argument("--dynamic-precision", type=float, default=0.002)
    p.add_argument("--interpolation", type=int, choices=[1, 2, 4, 8], default=1)
    p.add_argument("--sky", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--depth-filter", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument(
        "--scale-filter", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--depth-threshold", type=float, default=0.03)
    p.add_argument("--scale-percentile", type=float, default=99.8)
    p.add_argument("--opacity-threshold", type=float, default=0.05)
    p.add_argument("--target-area", type=int, default=512 * 512)
    p.add_argument("--mask-method", choices=["model", "gmos"], default="model")
    p.add_argument("--masks", nargs="+")
    p.add_argument(
        "--ssh",
        help="SSH host or configured alias; remote repository must already exist",
    )
    p.add_argument("--remote-dir")
    p.add_argument("--remote-python", default="python")
    a = p.parse_args()
    if a.ssh:
        from stages.remote import infer_remote

        return infer_remote(a)
    from stages.pipeline import Pipeline

    pipeline = Pipeline(a.checkpoint, a.config, a.backbone, a.device)
    args = vars(a)
    for k in [
        "checkpoint",
        "config",
        "backbone",
        "device",
        "ssh",
        "remote_dir",
        "remote_python",
    ]:
        args.pop(k)
    args["inputs"] = args.pop("input")
    pipeline.infer(**args)


if __name__ == "__main__":
    main()
