"""Smooth free surfaces for RoboPhysics liquid particles using surface nets."""

from itertools import product

import numpy as np

from .core import DynamicMesh


def _density(p, spacing):
    # Keep lattice coordinates stable across moving particles. Bound the grid even for spray.
    step = 0.78 * spacing
    low, high = p.min(0), p.max(0)
    while True:
        size = np.ceil((high - low) / step) + 10
        if np.prod(size) <= 320000:
            break
        step *= 1.25
    size = size.astype(int)
    origin = (np.floor(low / step) - 4) * step
    radius = max(1.55, 1.72 * spacing / step)
    neighbors = np.array(list(product(range(-2, 3), repeat=3)))
    strides = np.array([size[1] * size[2], size[2], 1])
    values = np.zeros(np.prod(size))
    for start in range(0, len(p), 2048):
        xyz = (p[start : start + 2048] - origin) / step
        lattice = np.rint(xyz).astype(int)
        dist = (xyz - lattice)[:, None, :] - neighbors
        kernel = 1.0 - np.einsum("ijk,ijk->ij", dist, dist) / (radius * radius)
        ids = (lattice @ strides)[:, None] + neighbors @ strides
        values += np.bincount(
            ids.ravel(), weights=np.maximum(kernel.ravel(), 0) ** 3, minlength=len(values)
        )
    return values.reshape(size), origin, step


def _net(points, spacing):
    """Place a vertex at the mean crossing of each boundary cell's edges."""
    d, origin, step = _density(points, spacing)
    iso = 0.47
    grid = np.lib.stride_tricks.sliding_window_view(d, (2, 2, 2))
    inside = d >= iso
    crossing = np.zeros(grid.shape[:3], bool)
    for off in product((0, 1), repeat=3):
        crossing |= (grid[(..., *off)] >= iso) != inside[:-1, :-1, :-1]
    cells = np.argwhere(crossing)
    if not len(cells):
        return np.empty((0, 6), dtype="<f4")
    values = grid[tuple(cells.T)].reshape(-1, 8)
    corners = np.array(list(product((0, 1), repeat=3)))
    pos = np.zeros((len(cells), 3))
    normals = np.zeros_like(pos)
    count = np.zeros(len(cells))
    ids = np.full(crossing.shape, -1, dtype=int)
    ids[tuple(cells.T)] = np.arange(len(cells))
    triangles = []
    for axis in range(3):
        for j in np.flatnonzero(corners[:, axis] == 0):
            a, b = values[:, j], values[:, j + (4 >> axis)]
            normals[:, axis] += a - b
            hit = (a >= iso) != (b >= iso)
            pos[hit] += corners[j]
            pos[hit, axis] += (iso - a[hit]) / (b[hit] - a[hit])
            count += hit
            if j == 0 and hit.any():
                # The four cells sharing this lattice edge form one quad.
                u, v = np.eye(3, dtype=int)[[(axis + 1) % 3, (axis + 2) % 3]]
                ring = cells[hit, None, :] - np.array([[0, 0, 0], u, u + v, v])
                quad = ids[tuple(np.moveaxis(ring, -1, 0))]
                if np.any(quad < 0):
                    raise ValueError("Incomplete liquid boundary")
                inward = a[hit] < iso
                quad[inward] = quad[inward, ::-1]
                triangles.append(quad[:, [0, 1, 2, 0, 2, 3]].ravel())
    pos = origin + step * (cells + pos / count[:, None])
    norm = np.linalg.norm(normals, axis=1)
    normals[norm == 0] = (0, 0, 1)
    normals /= np.where(norm == 0, 1, norm)[:, None]
    packed = np.column_stack((pos, normals)).astype("<f4")
    return packed[np.concatenate(triangles)]


class LiquidSurface(DynamicMesh):
    """Variable topology, fixed physical particle spacing. No rest state or history."""

    def __init__(self, points, spacing):
        if not 0 < spacing < np.inf:
            raise ValueError("Expected a positive particle spacing in metres")
        self.spacing = float(spacing)
        self._coarse = self._surface = None
        self._capacity = 1
        self.version = 0
        self.update(points)

    def update(self, vertices):
        """Upload a new set of particle centers. The GPU layout grows geometrically."""
        p = np.asarray(vertices, dtype=float)
        if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
            raise ValueError("Expected finite XYZ particle centers")
        if (
            np.max(np.abs(p), initial=0.0) > 1.0e30
            or self.spacing < 1.0e-20
            or self.spacing > 1.0e30
        ):
            raise ValueError("Particle scale outside supported range")
        data = _net(p, self.spacing) if len(p) else np.empty((0, 6), dtype="<f4")
        self.triangles = len(data) // 3
        while self._capacity < self.triangles:
            self._capacity *= 2
        self._data = data.tobytes() + bytes(72 * (self._capacity - self.triangles))
        self.version += 1
