"""Fit effective noise and exposure from registered TUM-format RGB-D and camera poses."""

import argparse
import itertools
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image
from robographics.exposure import Shutter
from robographics.sensors import SensorEffects
from scipy.optimize import nnls
from scipy.spatial.transform import Rotation


def patches(image, depth=False):
    # Remove affine shading or a slanted plane before measuring local variation.
    h, w = image.shape
    tiles = (
        image[: h // 7 * 7, : w // 7 * 7]
        .reshape(h // 7, 7, w // 7, 7)
        .transpose(0, 2, 1, 3)
        .reshape(-1, 49)
    )
    good = (tiles.min(1) > 0) & (np.ptp(tiles, axis=1) < (0.10 if depth else 24))
    tiles = tiles[good]
    mu = tiles.mean(1)
    xy = np.indices((7, 7)).reshape(2, -1) - 3
    d = tiles - mu[:, None]
    residual = d - ((d @ xy.T) / (xy**2).sum(1)) @ xy
    return np.column_stack((mu, np.sqrt((residual**2).sum(1) / 46)))


def edges(gray, z, K, rel, dt):
    # Use near-axis step edges and speed normal to the edge.
    dy, dx = np.gradient(gray)
    out = []
    for vert in (False, True):
        a, b = (dy, dx) if vert else (dx, dy)
        mag = np.abs(a)
        axis = 0 if vert else 1
        y, x = np.where(
            (mag >= 12)
            & (mag > np.roll(mag, 1, axis))
            & (mag >= np.roll(mag, -1, axis))
            & (np.abs(b) < 0.2 * mag)
            & (z > 0.5)
        )
        valid = (y >= 7) & (x >= 7) & (y < len(gray) - 7) & (x < gray.shape[1] - 7)
        x, y = x[valid], y[valid]
        step = np.arange(-7, 8)[None, :]
        row = gray[y[:, None] + step * int(vert), x[:, None] + step * int(not vert)]
        contrast = row[:, -1] - row[:, 0]
        g = np.diff(row, axis=1) * np.sign(contrast[:, None])
        good = (
            (abs(contrast) > 55)
            & (abs(g).sum(1) < 1.2 * abs(contrast))
            & (np.max(abs(g[:, [0, 1, -2, -1]]), axis=1) < 6)
        )
        weights = np.maximum(0, g[good] - 1.5)
        x, y = x[good], y[good]
        weights /= weights.sum(1, keepdims=True)
        t = np.arange(14)
        spread = weights @ (t * t) - (weights @ t) ** 2
        p = np.stack([x, y, np.ones_like(x)]) * z[y, x]
        q = K @ (rel[:3, :3] @ np.linalg.solve(K, p) + rel[:3, 3:4])
        speed = (q[int(vert)] / q[2] - (y if vert else x)) / dt
        out.append(np.column_stack([abs(speed), spread]))
    return np.concatenate(out)


def measurements(root, stride, K, scale):
    colors = np.loadtxt(root / "rgb.txt", dtype=str)
    depths = np.loadtxt(root / "depth.txt", dtype=str)
    stamps = depths[:, 0].astype(float)
    poses = np.loadtxt(root / "groundtruth.txt")

    def at(t):
        row = poses[abs(poses[:, 0] - t).argmin()]
        if abs(row[0] - t) > 0.012:
            return None
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(row[4:]).as_matrix()
        pose[:3, 3] = row[1:4]
        return pose, row[0]

    groups = [[], []]
    size = None
    cut = len(colors) * 2 // 3
    for i in range(0, len(colors), stride):
        t = float(colors[i, 0])
        j = abs(stamps - t).argmin()
        a, b = at(t - 0.015), at(t + 0.015)
        if abs(stamps[j] - t) > 0.02 or a is None or b is None or b[1] <= a[1]:
            continue
        with Image.open(root / colors[i, 1]) as im:
            rgb = np.asarray(im.convert("RGB"), float)
            if size and im.size != size:
                raise ValueError("Inconsistent RGB resolution")
            size = im.size
        with Image.open(root / depths[j, 1]) as im:
            z = np.asarray(im, float) / scale
        if rgb.shape[:2] != z.shape:
            raise ValueError("Register depth to RGB first")
        rel = np.linalg.solve(b[0], a[0])
        groups[int(i >= cut)].append(
            (
                np.concatenate([patches(c) for c in rgb.transpose(2, 0, 1)]),
                patches(z, True),
                edges(rgb @ [0.299, 0.587, 0.114], z, K, rel, b[1] - a[1]),
            )
        )
    if min(map(len, groups)) < 5:
        raise ValueError("Too few synchronized frames")
    return groups, size


def fit(groups, size, K):
    def estimate(idx, limits, quantile, x_power, y_power):
        train, test = [np.concatenate([r[idx] for r in rows]) for rows in groups]

        def bins(samples):
            result = {}
            for left, right in itertools.pairwise(limits):
                rows = samples[(samples[:, 0] >= left) & (samples[:, 0] < right)]
                if len(rows) >= 40:
                    result[left] = (np.median(rows[:, 0]), np.quantile(rows[:, 1], quantile))
            return result

        a, b = bins(train), bins(test)
        if len(a) < 3 or len(b) < 3:
            raise ValueError("Insufficient brightness, distance or edge motion diversity")

        def design(rows):
            x, y = np.asarray(list(rows.values())).T
            return np.column_stack((np.ones(len(x)), x**x_power)), y

        X, y = design(a)
        beta = nnls(X, y**y_power)[0]
        if beta[1] == 0:
            beta[0] = np.median(y) ** y_power
        Z, v = design(b)
        pred = (Z @ beta) ** (1 / y_power)
        metrics = {
            "fit_bins": len(a),
            "held_out_bins": len(b),
            "held_out_mae": float(np.mean(abs(pred - v))),
            "constant_mae": float(np.mean(abs(np.median(y) - v))),
        }
        return beta, metrics

    rgb, r = estimate(0, np.arange(10, 251, 20), 0.25, 1, 2)
    depth, d = estimate(1, np.arange(0.5, 5.1, 0.5), 0.5, 2, 1)
    blur, m = estimate(2, np.arange(0, 551, 50), 0.5, 2, 1)
    effects = SensorEffects(
        blur_sigma_px=float(np.sqrt(blur[0])),
        rgb_sigma=float(np.sqrt(rgb[0])),
        shot_noise=float(np.sqrt(rgb[1])),
        depth_sigma_m=float(depth[0]),
        depth_sigma_per_m2=float(depth[1]),
    )
    # Match variance of the actual discrete time samples, which include both endpoints.
    n = 5
    exposure = float(np.sqrt(blur[1] / np.var(np.linspace(0, 1, n))))
    shutter = Shutter(exposure, n) if exposure else Shutter()
    return {
        "format": "robographics.sensor/1",
        "fit_frames": len(groups[0]),
        "held_out_frames": len(groups[1]),
        "resolution": size,
        "K": K.tolist(),
        "effects": asdict(effects),
        "shutter": asdict(shutter),
        "edge_intercept_px2": float(blur[0]),
        "metrics": {"rgb_sigma_byte": r, "depth_sigma_m": d, "edge_variance_px2": m},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--stride", type=int, default=12)
    p.add_argument(
        "--intrinsics",
        nargs=4,
        type=float,
        default=[517.3, 516.5, 318.6, 255.3],
        metavar=("FX", "FY", "CX", "CY"),
    )
    p.add_argument("--units-per-metre", type=float, default=5000)
    args = p.parse_args()
    fx, fy, cx, cy = args.intrinsics
    if min(fx, fy, args.units_per_metre, args.stride) <= 0:
        p.error("Expected positive focal length, depth scale and stride")
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    groups, size = measurements(args.recording, args.stride, K, args.units_per_metre)
    profile = fit(groups, size, K)
    profile.update(
        recording=args.recording.name, stride=args.stride, units_per_metre=args.units_per_metre
    )
    args.output.write_text(json.dumps(profile, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
