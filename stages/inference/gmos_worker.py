"""Keep the GMOS models resident across inference requests."""

import gc
import json
import os
from pathlib import Path
import sys
import traceback


def load_models(impl, weights):
    import torch
    from safetensors.torch import load_file

    encoder = impl.Pi3Encoder()
    proposer = impl.GMOSProposer()
    state = torch.load(weights[0], map_location="cpu", weights_only=False)["model_state_dict"]
    for model, params in (
        (encoder, load_file(weights[1])),
        (proposer, {k.removeprefix("module."): v for k, v in state.items()}),
    ):
        loaded = model.load_state_dict(params, strict=False)
        if loaded.missing_keys:
            raise RuntimeError(f"Missing GMOS parameters: {loaded.missing_keys[:5]}")
    predictor = impl.build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_l.yaml", weights[2], device="cpu"
    )
    impl.patch_predictor_cache_additive(predictor)
    return tuple(model.eval().requires_grad_(False).cuda() for model in (encoder, proposer, predictor))


def main():
    # Keep stdout exclusively for replies, including when dependencies print from C.
    replies = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.path.insert(0, os.getcwd())
    import inference_gmos as impl
    import torch

    models = None
    for line in sys.stdin:
        try:
            frames, output = json.loads(line)
            if models is None:
                models = load_models(impl, sys.argv[1:])
            with torch.inference_mode():
                impl.process_video(frames, *models, output, batch_size=1,
                                   device=torch.device("cuda"), stride=1, offload_cpu=True,
                                   preloaded_video=impl.LoadedImageDirVideo(frames, 8),
                                   seq_name=Path(frames).name)
            error = None
        except Exception as exc:
            traceback.print_exc()
            error = str(exc)
        gc.collect()
        torch.cuda.empty_cache()
        print(json.dumps(error), file=replies)


if __name__ == "__main__":
    main()
