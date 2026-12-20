"""Sample one coherent visual domain per episode, independent of physics and actions."""

from dataclasses import dataclass, replace

import numpy as np

from .core import Material, Mesh, Scene, pose, unit
from .shapes import box, cylinder


@dataclass(frozen=True)
class Variation:
    scene: Scene
    cameras: tuple
    extras: dict
    seed: int


def _wall(center, radius, forward, image):
    horizontal = np.array([forward[0], forward[1], 0.0])
    direction = (
        unit(horizontal) if np.linalg.norm(horizontal) > 1.0e-6 else np.array([0.0, 1.0, 0.0])
    )
    x = np.cross(direction, [0, 0, 1]) * 6 * radius
    z = np.array([0.0, 0.0, 5 * radius])
    p = center + direction * 2.6 * radius
    return Mesh(
        [p - x - z, p + x - z, p + x + z, p - x + z],
        [[0, 1, 2], [0, 2, 3]],
        uv=[[0, 1], [1, 1], [1, 0], [0, 0]],
        texture=image,
    )


def vary(
    scene,
    cameras,
    *,
    seed,
    center=(0.0, 0.0, 0.0),
    radius=1.0,
    floor_z=None,
    clutter=0,
    backdrop=False,
    camera_jitter=0.015,
    protected=(),
):
    """Return a new scene sharing live poses. Use one seed for both trials of a pair.

    radius bounds the interaction zone in metres. Extra geometry is visual only.
    backdrop accepts True for a procedural texture or a uint8 image.
    """
    cameras = tuple(cameras)
    center = np.asarray(center, dtype=float)
    if (
        not cameras
        or type(seed) is not int
        or seed < 0
        or type(clutter) is not int
        or not 0 <= clutter <= 32
        or not 0 < radius < np.inf
        or not 0 <= camera_jitter < np.inf
        or center.shape != (3,)
        or not np.isfinite(center).all()
        or (floor_z is not None and not np.isfinite(floor_z))
    ):
        raise ValueError("Invalid scene variation")
    if clutter and floor_z is None:
        raise ValueError("Place clutter relative to a floor height")
    light_rng, finish_rng, cam_rng, prop_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)
    ]
    rand = light_rng.uniform
    angle = rand(0, 2 * np.pi)
    light = replace(
        scene.light,
        direction=(np.cos(angle), np.sin(angle), rand(0.45, 2.0)),
        target=tuple(center),
        radius=radius * 2.5,
        intensity=rand(1.7, 5.5),
        color=tuple(rand(0.72, 1.15, 3)),
        sky=tuple(rand(0.32, 0.85, 3)),
        ground=tuple(rand(0.06, 0.24, 3)),
        fill=tuple(rand(0.04, 0.38, 3)),
        reflection=rand(0.45, 1.5),
        rotation=rand(-np.pi, np.pi),
        softness=rand(0.6, 2.6),
    )
    result = Scene(light)
    result._arrays = scene._arrays.copy()
    result._revision = scene._revision
    ids = set()
    cache = {}
    for mesh, parts in scene._parts.items():
        group = []
        for transform, packed in parts:
            ident = packed[3]
            ids.add(ident)
            key = tuple(packed)
            if key not in cache:
                paint = packed.copy()
                if ident not in protected:
                    # Preserve the original hue for referring expressions.
                    paint[:3] = np.clip(
                        np.array(paint[:3]) * finish_rng.uniform(0.70, 1.18), 0, 1
                    ).tolist()
                    paint[4] = float(np.clip(paint[4] + finish_rng.uniform(-0.18, 0.18), 0.05, 1))
                    paint[7] *= finish_rng.uniform(0.8, 1.25)
                cache[key] = paint
            group.append((transform, cache[key]))
        result._parts[mesh] = group
    views = []
    for camera in cameras:
        offset = cam_rng.uniform(-camera_jitter, camera_jitter, 3)
        views.append(
            replace(
                camera,
                eye=tuple(camera.eye + offset),
                exposure=float(camera.exposure * cam_rng.uniform(0.77, 1.24)),
            )
        )
    extras = {}

    def add(name, mesh, material, transform):
        ident = max(ids, default=0) + 1
        ids.add(ident)
        extras[name] = ident
        result.add(mesh, material, transform, instance=ident)

    if backdrop is not False:
        if backdrop is True:
            texture = prop_rng.integers(75, 224, (1, 1, 3))
            texture = np.clip(texture + prop_rng.normal(0, 14, (64, 96, 1)), 0, 255).astype(
                np.uint8
            )
        else:
            texture = backdrop
        direction = np.subtract(views[0].target, views[0].eye)
        add(
            "backdrop", _wall(center, radius, direction, texture), Material((255, 255, 255)), pose()
        )
    if floor_z is not None:

        def paint():
            return Material(
                tuple(prop_rng.integers(70, 225, 3)),
                prop_rng.uniform(0.2, 0.9),
                finish=str(prop_rng.choice(["oak", "stone", "rubber", "fabric"])),
            )

        add(
            "floor",
            box((12 * radius, 12 * radius, 0.04 * radius)),
            paint(),
            pose([center[0], center[1], floor_z - 0.02 * radius]),
        )
        phase = prop_rng.uniform(0, 2 * np.pi)
        for i in range(clutter):
            theta = phase + 2 * np.pi * i / clutter
            x, y = center[:2] + radius * prop_rng.uniform(1.35, 2.0) * np.array(
                [np.cos(theta), np.sin(theta)]
            )
            h = radius * prop_rng.uniform(0.12, 0.55)
            r = radius * prop_rng.uniform(0.045, 0.09)
            mesh = cylinder(r, h, sides=16) if i % 2 else box((2 * r, 2 * r, h), r * 0.12)
            add(f"clutter.{i}", mesh, paint(), pose([x, y, floor_z + h / 2]))
    return Variation(result, tuple(views), extras, seed)
