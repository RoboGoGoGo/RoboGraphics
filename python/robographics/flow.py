"""Forward optical flow for visible rigid surfaces in two calibrated pinhole images."""

import numpy as np

from .core import pose
from .sensors import calibrated_camera


def rigid_flow(first, second, calibration, next_calibration, transforms, *, tolerance_m=0.002):
    """Return (du,dv) in pixels and a validity mask. Untracked objects are invalid.

    transforms maps instance IDs to (source, destination) object-to-world matrices.
    Use clean, rectified, global-shutter frames. Static objects still need a pose pair.
    """
    h, w = calibration["height"], calibration["width"]
    if (
        not 0 <= tolerance_m < np.inf
        or next_calibration["height"] != h
        or next_calibration["width"] != w
        or any(
            v.shape != (h, w) for v in (first.depth, second.depth, first.instance, second.instance)
        )
    ):
        raise ValueError("Expected aligned 2D images and a valid depth tolerance")
    src, dst = map(calibrated_camera, (calibration, next_calibration))
    fx, fy, cx, cy = src.intrinsics
    gx, gy, dx, dy = dst.intrinsics
    camera = np.asarray(calibration["camera_to_world_cv"])
    view = np.linalg.inv(next_calibration["camera_to_world_cv"])
    flow = np.zeros((h, w, 2), dtype=np.float32)
    valid = np.zeros((h, w), dtype=bool)
    if not transforms:
        return flow, valid
    y, x = np.nonzero((first.depth > 0) & np.isin(first.instance, list(transforms)))
    if not len(x):
        return flow, valid
    ids, idx = np.unique(first.instance[y, x], return_inverse=True)
    matrices = []
    for label in ids:
        a, b = (np.asarray(m, dtype=float) for m in transforms[int(label)])
        for m in (a, b):
            if m.shape != (4, 4) or not np.allclose(m, pose(m[:3, 3], m[:3, :3])):
                raise ValueError("Invalid tracked pose")
        matrices.append((view @ b @ np.linalg.inv(a) @ camera)[:3])
    z = first.depth[y, x]
    rays = np.stack([(x - cx) * z / fx, (y - cy) * z / fy, z, np.ones_like(z)], axis=1)
    p = np.einsum("nij,nj->ni", np.asarray(matrices)[idx], rays)
    inside = (p[:, 2] >= dst.near) & (p[:, 2] <= dst.far)
    u, v = (p[:, :2] / np.maximum(p[:, 2:], dst.near) * [gx, gy] + [dx, dy]).T
    inside &= (u >= -0.5) & (u < w - 0.5) & (v >= -0.5) & (v < h - 0.5)
    j = np.flatnonzero(inside)
    col, row = np.floor(u[j] + 0.5).astype(int), np.floor(v[j] + 0.5).astype(int)
    match = (first.instance[y[j], x[j]] == second.instance[row, col]) & (
        np.abs(second.depth[row, col] - p[j, 2]) <= tolerance_m
    )
    j = j[match]
    valid[y[j], x[j]] = True
    flow[y[j], x[j]] = np.stack((u[j] - x[j], v[j] - y[j]), axis=1)
    return flow, valid
