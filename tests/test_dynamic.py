import numpy as np
import pytest
import robographics as rg
from robographics.motion import BondSurface, Motion, collision_rig


def test_live_geometry_and_rewind():
    p = np.array([[-0.1, 0, 0], [0.1, 0, 0], [0, 0, 0.1]])
    t = [0.0, 0.0, 0.0, *np.eye(3).ravel()]
    run = {
        "mesh": [
            {"name": "sheet", "xyz": p.ravel(), "faces": [0, 1, 2]},
            {"name": "water", "xyz": [0, 0, 0], "faces": [], "radius": 0.01},
        ],
        "frames": [
            {"poses": [t, t], "vertices": {"0": p.ravel(), "1": [0, 0, 0]}},
            {"poses": [t, t], "vertices": {"0": (p + 1).ravel(), "1": [0, 1, 0, 0, 2, 0]}},
        ],
        "aliases": {},
        "hz": 30,
    }
    rig = collision_rig(run, rg.Camera((0, -1, 0), (0, 0, 0)))
    m = Motion.from_record(run)
    w = rg.WorldBatch([rig.scene])
    snap = w.transforms()
    assert not snap[-1, :3].any()
    m.apply(rig, 1)
    assert w.transforms()[-1, 1, 3] == 2
    m.apply(rig, 0)
    np.testing.assert_array_equal(w.transforms(), snap)
    np.testing.assert_array_equal(w.transforms(), np.array(w._poses))


def test_bonds():
    points = np.eye(3)
    bonds = BondSurface(points, [[0, 1], [1, 2]], 0.01)
    original = bonds.mesh._data
    bonds.update({"material.position": points, "material.intact": [1, 0]})
    assert bonds.mesh._data != original
    bonds.update({"material.position": points, "material.intact": [1, 1]})
    assert bonds.mesh._data == original


@pytest.mark.parametrize("cull", [False, True])
def test_independent_surfaces(cull):
    p = np.array([[-0.1, 0, -0.1], [0.1, 0, -0.1], [0, 0, 0.1]])
    scenes = [rg.Scene(), rg.Scene()]
    meshes = [rg.DynamicMesh(p, [[0, 1, 2]]) for _ in scenes]
    for s, m in zip(scenes, meshes):
        s.add(m, instance=5)
    # Identical initial vertices must not alias across independent worlds.
    r = rg.Renderer(65, 65, culling=cull, quality="training")
    cam = rg.Camera((0, -1, 0), (0, 0, 0))
    w = r.prepare_worlds(scenes)
    before = r.render_worlds(w, cam)
    meshes[0].update(p + [3, 0, 0])
    moved = r.render_worlds(w, cam)
    assert not moved.instance[0].any() and moved.instance[1, 32, 32] == 5
    meshes[0].update(p)
    np.testing.assert_array_equal(r.render_worlds(w, cam).depth, before.depth)
    meshes[0].update(p, intact=[False])
    assert not r.render_worlds(w, cam).depth[0].any()
    with pytest.raises(ValueError):
        meshes[0].update(p[:2])
