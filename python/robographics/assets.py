"""Optional local mesh import. Geometry is converted once to metres and Z up."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .core import Material, Mesh, pose


@dataclass(frozen=True)
class Part:
    name: str
    mesh: Mesh
    material: Material
    local: np.ndarray


class Placement:
    """The live rigid root of an imported model."""

    def __init__(self, parts, matrices):
        self._parts, self._matrices = parts, matrices

    def set_pose(self, transform):
        root = _root(transform)
        for part, matrix in zip(self._parts, self._matrices, strict=True):
            np.matmul(root, part.local, out=matrix)


def _root(transform):
    if transform is None:
        return pose()
    root = np.asarray(transform, dtype=float)
    if root.shape != (4, 4) or not np.allclose(root[3], (0, 0, 0, 1)):
        raise ValueError("Expected a rigid 4x4 root pose")
    return pose(root[:3, 3], root[:3, :3])


@dataclass(frozen=True)
class Asset:
    parts: tuple[Part, ...]
    bounds: np.ndarray

    def add_to(self, scene, transform=None, *, first_instance=1):
        """Place the model and assign consecutive IDs in part order."""
        root = _root(transform)
        if type(first_instance) is not int or not 1 <= first_instance <= 16777216 - len(self.parts):
            raise ValueError("Invalid instance range")
        live = [
            scene.add(p.mesh, p.material, root @ p.local, instance=first_instance + i)
            for i, p in enumerate(self.parts)
        ]
        return Placement(self.parts, live)


def _surface(visual, gltf):
    mat = getattr(visual, "material", None)
    if mat is None:
        return Material(), {}
    if hasattr(mat, "to_pbr"):
        mat = mat.to_pbr()
    if not hasattr(mat, "baseColorFactor"):
        raise ValueError("Expected one material per mesh primitive")
    factor = np.ones(4) if mat.baseColorFactor is None else np.asarray(mat.baseColorFactor) / 255
    color = np.power(factor[:3], 1 / 2.2) * 255 if gltf else factor[:3] * 255
    rough = mat.roughnessFactor
    metal = mat.metallicFactor
    paint = Material(
        tuple(color),
        max(0.05, 1.0 if rough is None else rough),
        float(gltf) if metal is None else metal,
    )
    opts = {}
    if mat.alphaMode == "BLEND":
        from dataclasses import replace

        paint = replace(paint, opacity=float(factor[3]), blend_texture=True)
    if mat.baseColorTexture is not None:
        pixels = np.array(mat.baseColorTexture.convert("RGBA"))
        if mat.alphaMode == "MASK":
            cutoff = 0.5 if mat.alphaCutoff is None else mat.alphaCutoff
            pixels[..., 3] = np.where(pixels[..., 3] * factor[3] >= 255 * cutoff, 255, 0)
        elif gltf and mat.alphaMode != "BLEND":
            pixels[..., 3] = 255
        opts["texture"] = pixels
    elif mat.alphaMode == "MASK" and factor[3] < (
        0.5 if mat.alphaCutoff is None else mat.alphaCutoff
    ):
        opts["texture"] = np.zeros((1, 1, 4), np.uint8)
    if mat.metallicRoughnessTexture is not None:
        opts["metallic_roughness"] = np.asarray(mat.metallicRoughnessTexture.convert("RGB"))
    if opts:
        uv = getattr(visual, "uv", None)
        if uv is None:
            if mat.baseColorTexture is not None or mat.metallicRoughnessTexture is not None:
                raise ValueError("A textured mesh requires a UV set")
        else:
            coords = np.array(uv, dtype=float, copy=True)
            coords[:, 1] = 1 - coords[:, 1]
            opts["uv"] = coords
    return paint, opts


def load_asset(path, *, scale=1.0, up=None):
    """Load a static GLB, glTF, OBJ or STL. Scale gives metres per source unit."""
    import trimesh

    path = Path(path)
    ext = path.suffix.lower()
    if ext not in (".glb", ".gltf", ".obj", ".stl") or not path.is_file():
        raise ValueError("Expected a local GLB, glTF, OBJ or STL file")
    gltf = ext in (".glb", ".gltf")
    if up is None:
        up = "Y" if gltf else "Z"
    if up not in ("Y", "Z") or not 0 < scale < np.inf:
        raise ValueError("Choose Y or Z up and a positive scale")
    basis = np.eye(3) if up == "Z" else np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    model = trimesh.load_scene(path, process=False, allow_remote=False)
    parts = []
    cache = {}
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for node in model.graph.nodes_geometry:
        matrix, key = model.graph[node]
        source = model.geometry[key]
        if not isinstance(source, trimesh.Trimesh):
            continue
        linear = basis @ matrix[:3, :3]
        # Split the node into a rigid placement and a baked scale/shear.
        # A mirrored node needs reversed triangle winding.
        u, s, v = np.linalg.svd(linear)
        if s.min() <= 0:
            raise ValueError("Singular asset node")
        if np.linalg.det(u @ v) < 0:
            u[:, -1] *= -1
        rotation = u @ v
        stretch = rotation.T @ linear
        local = pose(scale * (basis @ matrix[:3, 3]), rotation)
        cache_key = (key, stretch.tobytes())
        if cache_key not in cache:
            points = scale * (source.vertices @ stretch.T)
            faces = np.asarray(source.faces)
            if np.linalg.det(stretch) < 0:
                faces = faces[:, ::-1]
            normals = None
            if "vertex_normals" in source._cache:
                normals = source.vertex_normals @ np.linalg.inv(stretch)
            material, opts = _surface(source.visual, gltf)
            if opts and "uv" not in opts:
                opts["uv"] = np.zeros((len(points), 2))
            mesh = Mesh(points, faces, normals, **opts)
            cache[cache_key] = (mesh, material, points)
        mesh, material, points = cache[cache_key]
        world = points @ rotation.T + local[:3, 3]
        lo = np.minimum(lo, world.min(axis=0))
        hi = np.maximum(hi, world.max(axis=0))
        parts.append(Part(str(node), mesh, material, local))
    if not parts:
        raise ValueError("No triangle geometry found")
    return Asset(tuple(parts), np.stack([lo, hi]))
