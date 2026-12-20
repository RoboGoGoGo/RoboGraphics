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
    _visible(first, second, dst, p, y, x, flow, valid, tolerance_m)
    return flow, valid


def _visible(first, second, dst, p, y, x, flow, valid, tolerance_m):
    gx, gy, dx, dy = dst.intrinsics
    h, w = valid.shape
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


def surface_flow(
    first, second, calibration, next_calibration, transforms, surfaces, *, tolerance_m=0.002
):
    """Combine rigid motion with triangle barycentric coordinates and particle advection.

    Each surfaces[id] is (xyz_t, xyz_next, faces, radius_m) in world coordinates.
    Supply indexed triangles and zero radius, or no faces and a positive particle
    support radius. Particle motion requires stable ordering. New particles may append.
    Returns flow, validity and a boolean mask identifying interpolated particle motion.
    """
    from ._native import track

    flow, valid = rigid_flow(
        first, second, calibration, next_calibration, transforms, tolerance_m=tolerance_m
    )
    estimated = np.zeros_like(valid)
    if not surfaces:
        return flow, valid, estimated
    fx, fy, cx, cy = calibrated_camera(calibration).intrinsics
    dst = calibrated_camera(next_calibration)
    cam = np.asarray(calibration["camera_to_world_cv"])
    view = np.linalg.inv(next_calibration["camera_to_world_cv"])
    for ident, (start, end, faces, radius) in surfaces.items():
        if ident in transforms or ident <= 0:
            raise ValueError("Use a distinct positive instance for each motion model")
        a, b = np.asarray(start), np.asarray(end)
        triangles = np.asarray(faces)
        if (
            a.ndim != 2
            or a.shape[1] != 3
            or b.ndim != 2
            or b.shape[1] != 3
            or len(b) < len(a)
            or not np.isfinite(a).all()
            or not np.isfinite(b).all()
            or not 0 <= radius < np.inf
            or (radius > 0) != (triangles.size == 0)
            or (
                not radius
                and (
                    a.shape != b.shape
                    or triangles.ndim != 2
                    or triangles.shape[1] != 3
                    or triangles.dtype.kind not in "iu"
                    or triangles.min() < 0
                    or triangles.max() >= len(a)
                )
            )
        ):
            raise ValueError(
                "Expected matching vertex tracks with valid faces or a particle radius"
            )
        y, x = np.nonzero((first.depth > 0) & (first.instance == ident))
        if not len(x) or not len(a):
            continue
        z = first.depth[y, x]
        local = np.stack(((x - cx) * z / fx, (y - cy) * z / fy, z), axis=1)
        points = local @ cam[:3, :3].T + cam[:3, 3]
        tracks = np.column_stack((a, b[: len(a)])).astype("<f4")
        raw = track(
            tracks.tobytes(),
            triangles.astype("<u4").tobytes(),
            points.astype("<f4").tobytes(),
            radius,
            min(0.0003, max(0.00001, tolerance_m)),
        )
        world = np.frombuffer(raw, "<f4").reshape(-1, 3)
        projected = world @ view[:3, :3].T + view[:3, 3]
        _visible(first, second, dst, projected, y, x, flow, valid, tolerance_m)
        if radius:
            estimated[y, x] = valid[y, x]
    return flow, valid, estimated


def recorded_surfaces(run, motion, index):
    """World-space correspondence inputs for the transition beginning at index."""
    result = {}
    for i, m in enumerate(run["mesh"]):
        name = run["aliases"].get(m["name"], m["name"])
        if not motion.vertices or name not in motion.vertices[index]:
            continue
        points = []
        for frame in (index, index + 1):
            p = np.reshape(motion.vertices[frame][name], (-1, 3))
            t = motion.frames[frame][name]
            points.append(p @ t[:3, :3].T + t[:3, 3])
        faces = np.reshape(m["faces"], (-1, 3))
        radius = 0.0
        if not len(faces):
            radius = m["radius"] * 1.25
            if name == "Water":
                initial = np.reshape(m["xyz"], (-1, 3))
                if len(initial) > 1:
                    d = np.linalg.norm(initial[1:] - initial[0], axis=1)
                    if np.any(d > 0):
                        radius = 1.72 * d[d > 0].min()
        result[i + 1] = (*points, faces, radius)
    return result
