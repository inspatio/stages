<h1 align="center">STAGEs: Static-Temporal Adaptive Gaussian Estimation</h1>

<p align="center">Official inference implementation of <strong>STAGEs</strong>.</p>

<p align="center"><a href="https://inspatio.github.io/stages/">Project Page</a> &nbsp;|&nbsp; <a href="https://huggingface.co/inspatio/stages">Hugging Face</a> &nbsp;|&nbsp; <a href="https://arxiv.org/abs/2612.42756">arXiv</a></p>

<p align="center"><img src="assets/teaser.png" alt="STAGEs reconstructs static and dynamic Gaussian scenes from one image, multiple images, one video, or synchronized videos." width="100%"></p>

STAGEs reconstructs a 3D Gaussian scene in a single forward pass, without input camera poses or per-scene optimization. It fuses static content across views and time, and moving content across views at each timestamp. The resulting layers support free-viewpoint exploration and playback in the browser.

## Installation

We recommend Linux with an NVIDIA GPU. We tested Python 3.12, PyTorch 2.11.0 and CUDA 12.8. If you authenticate with GitHub over SSH, use `git clone git@github.com:inspatio/stages.git` for the first step.

```bash
git clone https://github.com/inspatio/stages.git
cd stages

conda create -n stages -c conda-forge python=3.12 pip ffmpeg -y
conda activate stages
python -m pip install torch==2.11.0 torchvision==0.26.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Checkpoints

### Required for inference

All four input modes require only two checkpoints. The [inference configuration](config.json) is included in this repository.

| Component | Download | Local path |
| --- | --- | --- |
| STAGEs prediction head | [inspatio/stages](https://huggingface.co/inspatio/stages) | `checkpoints/checkpoint.pt` |
| VGGT-Omega backbone | [VGGT-Omega 1B/512](https://huggingface.co/facebook/VGGT-Omega) | `checkpoints/vggt_omega_1b_512.pt` |

Request access on the VGGT-Omega model page above. Once approved, run `hf auth login` with an account that can read both repositories. From the repository root, download and verify both files.

```bash
mkdir -p checkpoints
hf download inspatio/stages checkpoint.pt --local-dir checkpoints
hf download facebook/VGGT-Omega vggt_omega_1b_512.pt --local-dir checkpoints
head -n 2 SHA256SUMS | sha256sum -c -
```

Already have the weights? Place them at the paths above and run only the last command. Both files should report `OK`.

You can now start the [Web Viewer](#web-viewer). For [command-line inference](#inference), use `--no-sky` unless you install SkySeg.

### Optional components

Install only the features you need. The full setup uses all five additional checkpoints below. STAGEs predicts motion masks by default. The alternative GMOS pipeline requires all three files under `checkpoints/gmos/`. SkySeg and GMOS require CUDA.

| Feature | Download | Local path |
| --- | --- | --- |
| Sky segmentation | [SkySeg](https://huggingface.co/JianyuanWang/skyseg) | `checkpoints/skyseg.onnx` |
| Temporal interpolation | [CoTracker3 offline](https://huggingface.co/facebook/cotracker3/blob/main/scaled_offline.pth) | `checkpoints/cotracker3_scaled_offline.pth` |
| Motion segmentation | [GMOS multi-object weights](https://drive.google.com/file/d/1OUsz6VJBD6r-VrrV-Q1sonb_XwthrbIk/view) | `checkpoints/gmos/gmos.pth` |
| GMOS geometry encoder | [Pi3](https://huggingface.co/yyfz233/Pi3/blob/main/model.safetensors) | `checkpoints/gmos/pi3.safetensors` |
| GMOS mask propagation | [SAM 2.1 Hiera Large](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt) | `checkpoints/gmos/sam2.1_hiera_large.pt` |

<details>
<summary>Install optional components</summary>

```bash
# Sky segmentation
hf download JianyuanWang/skyseg skyseg.onnx --local-dir checkpoints

# Temporal interpolation
python -m pip install 'git+https://github.com/facebookresearch/co-tracker.git@82e02e8029753ad4ef13cf06be7f4fc5facdda4d'
hf download facebook/cotracker3 scaled_offline.pth --local-dir checkpoints
mv checkpoints/scaled_offline.pth checkpoints/cotracker3_scaled_offline.pth

# GMOS requires all three weights in checkpoints/gmos/.
mkdir -p checkpoints/gmos
# Save the GMOS multi-object weights from the table as checkpoints/gmos/gmos.pth.
hf download yyfz233/Pi3 model.safetensors --local-dir checkpoints/gmos
mv checkpoints/gmos/model.safetensors checkpoints/gmos/pi3.safetensors
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt \
  -o checkpoints/gmos/sam2.1_hiera_large.pt

sha256sum -c SHA256SUMS
```

The final command checks all seven files. Use `--ignore-missing` to check a subset.

</details>

## Web Viewer

**We recommend Scene Studio for inference and visualization.** Upload images or videos, reconstruct a scene and explore the result in the same browser tab. The server loads the model once and processes one reconstruction at a time.

```bash
python scripts/serve.py --device cuda:0 --port 7860
```

1. Open [Scene Studio](http://127.0.0.1:7860) and wait for **Model ready**.
2. Select **Static** for photos or **Dynamic** for a video or synchronized videos. Upload your files. If you installed CoTracker3, you can enable **Temporal interpolation** before clicking **Reconstruct scene**.
3. Drag to orbit, right-drag to pan, scroll to zoom and double-click to set the orbit center. For videos, scrub the timeline and toggle **Static GS**, **Dynamic GS** or **Interpolated frames** when available.

For a CPU test, replace `cuda:0` with `cpu`. In **Advanced options**, keep **Sky segmentation** off and use **Model prediction** for videos.

![Scene Studio showing a reconstructed brown bear, 4× temporal interpolation, Gaussian layers and the playback timeline.](assets/web-viewer.png)

<details>
<summary>Run Scene Studio on a remote GPU over SSH</summary>

Set up the repository, environment and checkpoints on the GPU host. Run the following command from your local checkout, replacing the host and paths with your own. The launcher starts the remote service and forwards port 7860 to your browser.

```bash
python scripts/serve.py --ssh gpu-host --remote-dir /path/to/stages \
  --remote-python /path/to/env/bin/python --device cuda:0 --port 7860
```

</details>

## Inference

Run from the repository root. Replace the example paths with your own images or videos. For a small CPU test, add `--device cpu` to any of the four examples below.

```bash
# Single image
python scripts/infer.py --input image.jpg --no-sky --output outputs/single

# Multiple photographs of the same static scene
python scripts/infer.py --input images/ --no-sky --output outputs/static

# Monocular video
python scripts/infer.py --input video.mp4 --dynamic --frames 12 \
  --no-sky --output outputs/video

# Synchronized multi-view videos
python scripts/infer.py --input cam00.mp4 cam01.mp4 --dynamic --frames 8 \
  --no-sky --output outputs/multiview
```

For multiple videos, align the frame counts, frame rates, timestamps and durations before inference. Each stream contributes the same number of frames sampled across the clip. Memory use grows with the total number of input images across cameras.

Each result contains `static/scene.ply` and `manifest.json` with the initial camera and scene statistics. Dynamic scenes also include per-time Gaussian layers in `dynamic/`, masks in `masks/` and a preview in `mask.mp4`.

### Important Options

| Option | Effect |
| --- | --- |
| `--dynamic --frames N` | Sample N frames per video and reconstruct moving content. The default is 12. |
| `--mask-method model` | Use STAGEs to predict motion masks. This is the default. |
| `--mask-method gmos` | Try GMOS if the mask preview misses moving objects. It needs at least two frames per camera. |
| `--masks PATH [PATH ...]` | Provide masks aligned to the input pixel grid. For videos, pass one mask video per camera in input order. |
| `--interpolation 1\|2\|4\|8` | Export observed frames only (1), or interpolate using CoTracker3. |
| `--no-sky` | Disable sky segmentation. Omit this flag after installing SkySeg to enable it. |
| `--static-precision`, `--dynamic-precision` | Control the fusion voxel sizes. Both default to 0.002 on the command line. |
| `--device cuda:N` | Select a GPU for reconstruction and auxiliary models. |

With all optional components installed, run motion segmentation and 2× temporal interpolation together.

```bash
python scripts/infer.py --input video.mp4 --dynamic --frames 12 \
  --mask-method gmos --interpolation 2 --output outputs/interpolated
```

Run `python scripts/infer.py --help` for additional filtering, checkpoint and remote execution options.

## Acknowledgements

We thank the authors of [VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega), [SkySeg](https://huggingface.co/JianyuanWang/skyseg), [GMOS](third_party/gmos), [Pi3](https://github.com/yyfz/Pi3), [SAM 2](https://github.com/facebookresearch/sam2) and [CoTracker](https://github.com/facebookresearch/co-tracker). The viewer uses [Three.js](https://threejs.org/) and [Spark](https://sparkjs.dev/).

## Citation

```bibtex
@misc{li2026stagesstatictemporaladaptivegaussian,
  title={STAGEs: Static-Temporal Adaptive Gaussian Estimation},
  author={Yinglong Li and Donghui Shen and Xiaoyu Zhang and Zhichao Ye and Hongyu Wu and Lili Wang and Aimin Hao and Guofeng Zhang and Haomin Liu},
  year={2026},
  eprint={2612.42756},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.42756}
}
```

## License

The original STAGEs code is licensed under the [Apache License 2.0](LICENSE).

Third-party components retain their own licenses. The required VGGT-Omega backbone is subject to the [FAIR Noncommercial Research License](third_party/vggt_omega/LICENSE). See the [third-party notices](licenses/NOTICE.md) for details.
