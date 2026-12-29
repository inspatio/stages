# License notices

The original STAGEs code is licensed under the [Apache License 2.0](../LICENSE) (`Apache-2.0`).

Copyright (c) 2026 Inspatio (adapted attention and patch embedding components).

## Third-party components

- **VGGT-Omega and its DINOv3-derived layers** are covered by the [FAIR Noncommercial Research License](../third_party/vggt_omega/LICENSE). Copyright Meta Platforms, Inc. and affiliates. See the individual file headers.
- **CoTracker** is an optional external dependency distributed under the [CoTracker license](CoTracker.md). Copyright Meta Platforms, Inc. and affiliates.
- **GMOS** inference code in `third_party/gmos` derives from revision `99d314acec331bfa3a023042d997a32df37335ec` with the image-sequence adapter used by the segmentation service. See the licenses for [GMOS](../third_party/gmos/LICENSE), [Pi3](../third_party/gmos/core/Pi3/LICENSE) and [SAM 2](../third_party/gmos/core/sam2/LICENSE).
- **Three.js** and **Spark** retain their respective [Three.js](Three) and [Spark](Spark) licenses.

Vendored backbone code has been adapted for inference. No upstream training scripts or datasets are included.
