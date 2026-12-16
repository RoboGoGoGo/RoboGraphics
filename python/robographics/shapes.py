"""Procedural geometry in metres. Boxes take full dimensions, cylinders run along local Z."""

import numpy as np

from .core import Mesh, _vector


def box(size, bevel=0.0):
    half = _vector(size) * 0.5
    if not 0 <= bevel < min(half):
        raise ValueError("Bevel must be smaller than each half dimension")
    points, normals, faces = [], [], []

    def axis(h):
        if bevel == 0:
            return [-h, h]
        return [-h, -h + bevel, h - bevel, h]

    for k in range(3):
        for sign in (-1, 1):
            a, b = (k + 1) % 3, (k + 2) % 3
            for i, x in enumerate(axis(half[a])):
                for j, y in enumerate(axis(half[b])):
                    p = np.zeros(3)
                    p[k], p[a], p[b] = sign * half[k], x, y
                    n = np.zeros(3)
                    n[k] = sign
                    if bevel:
                        q = np.clip(p, -half + bevel, half - bevel)
                        n = p - q
                        p = q + bevel * n / np.linalg.norm(n)
                    m = len(points)
                    points.append(p)
                    normals.append(n)
                    if i and j:
                        d = len(axis(half[b]))
                        for tri in [(m - d - 1, m - 1, m), (m - d - 1, m, m - d)]:
                            faces.append(tri if sign > 0 else tri[::-1])
    return Mesh(points, faces, normals)


def _lathe(profile, sides):
    if type(sides) is not int or not 3 <= sides <= 512:
        raise ValueError("Use 3 to 512 sides")
    vertices, normals, faces = [], [], []
    ring = np.arange(sides) * 2 * np.pi / sides
    x, y = np.cos(ring), np.sin(ring)
    for j, (r, z, nr, nz) in enumerate(profile):
        vertices.extend(np.column_stack((r * x, r * y, np.full(sides, z))))
        normals.extend(np.column_stack((nr * x, nr * y, np.full(sides, nz))))
        if j == 0:
            continue
        r0, z0 = profile[j - 1][:2]
        if (r, z) == (r0, z0):
            continue
        for i in range(sides):
            a = (j - 1) * sides + i
            b = (j - 1) * sides + (i + 1) % sides
            if r0 > 0:
                faces.append((a, b, a + sides))
            if r > 0:
                faces.append((a + sides, b, b + sides))
    return Mesh(vertices, faces, normals)


def cylinder(radius, length, bevel=0.0, sides=40):
    r, h, b = radius, length / 2, bevel
    if not 0 <= b < min(r, h):
        raise ValueError("Invalid cylinder dimensions")
    return _lathe(
        [
            (0, -h, 0, -1),
            (r - b, -h, 0, -1),
            (r, b - h, 1, 0),
            (r, h - b, 1, 0),
            (r - b, h, 0, 1),
            (0, h, 0, 1),
        ],
        sides,
    )


def sphere(radius, sides=48):
    if not radius > 0 or type(sides) is not int or not 6 <= sides <= 512:
        raise ValueError("Invalid sphere")
    profile = [(0, -radius, 0, -1)]
    for angle in np.linspace(-np.pi / 2, np.pi / 2, sides // 2 + 1)[1:-1]:
        x, z = np.cos(angle), np.sin(angle)
        profile.append((radius * x, radius * z, x, z))
    profile.append((0, radius, 0, 1))
    return _lathe(profile, sides)
