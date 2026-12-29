"""Small camera metadata needed to open a reconstruction in its input view."""

import numpy as np


def first_frame_camera(geometry):
    # cam_view is the transpose of the OpenCV world-to-camera matrix.
    view = geometry.cam_view[0, 0].detach().float().cpu().numpy().T
    c2w = np.linalg.inv(view)
    intrinsics = geometry.intrinsics[0, 0].detach().float().cpu().numpy()
    depth = geometry.depth[0, 0, 0].detach().float().cpu().numpy()
    h, w = depth.shape
    if not np.isfinite(c2w).all() or not np.isfinite(intrinsics).all():
        raise ValueError("First-frame camera must be finite")
    fx, fy, cx, cy = intrinsics
    if fx <= 0 or fy <= 0:
        raise ValueError("First-frame focal lengths must be positive")
    u, v = (w - 1) / 2, (h - 1) / 2
    center = depth[int(v) : int(v) + 2, int(u) : int(u) + 2]
    valid = center[np.isfinite(center) & (center > 0)]
    source = "image_center_depth"
    if not len(valid):
        region = depth[max(0, int(v) - 2) : int(v) + 3, max(0, int(u) - 2) : int(u) + 3]
        valid = region[np.isfinite(region) & (region > 0)]
        source = "center_neighborhood_depth"
    if not len(valid):
        valid = depth[np.isfinite(depth) & (depth > 0)]
        source = "frame_median_depth"
    z = float(np.median(valid)) if len(valid) else 1.0
    if not len(valid):
        source = "unit_depth_fallback"
    point = np.array([(u - cx) * z / fx, (v - cy) * z / fy, z])
    pivot = c2w[:3, :3] @ point + c2w[:3, 3]
    return {
        "c2w": c2w.tolist(),
        "intrinsics": intrinsics.tolist(),
        "image_hw": [h, w],
        "orbit_center": pivot.tolist(),
        "orbit_center_source": source,
        "convention": "opencv",
    }
