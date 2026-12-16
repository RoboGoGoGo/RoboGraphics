import numpy as np
import pytest
import robographics as rg
from robographics.demo import MODELS, demo
from robographics.motion import Motion, collision_rig


def test_camera_metric_projection():
    cam = rg.Camera((0, -1, 0), (0, 0, 0), fovy=90, near=0.01, far=10)
    m = cam.matrix(200, 100)
    np.testing.assert_allclose((m @ [1, 0, 1, 1])[[0, 1, 3]], [0.5, 1, 1])
    for y, depth in [(-0.99, 0), (9, 1)]:
        p = m @ [0, y, 0, 1]
        assert p[2] / p[3] == pytest.approx(depth)


def test_invalid_inputs():
    for bad in (
        lambda: rg.box((1, 1, -1)),
        lambda: rg.sphere(0),
        lambda: rg.pose(rotation=np.zeros((3, 3))),
        lambda: rg.Mesh(np.eye(3), [[0, 1, 3]]),
        lambda: rg.Camera((0, 0, 1), (0, 0, 0)).matrix(90, 60),
        lambda: rg.Scene().add(rg.sphere(1), instance=0),
        lambda: rg.Material(roughness=-1).pack(1),
    ):
        with pytest.raises(ValueError):
            bad()


@pytest.mark.parametrize("name", MODELS)
def test_replay_does_not_accumulate_transforms(name):
    rig, motion = demo(name)
    assert motion.hz == 25 and len(motion.frames) == 51

    def state(index):
        motion.apply(rig, index)
        return np.stack([t for parts in rig.scene._parts.values() for t, _ in parts])

    initial = state(0)
    assert not np.array_equal(initial, state(20))
    np.testing.assert_array_equal(initial, state(0))


@pytest.mark.parametrize("name", MODELS)
def test_against_simulation(name):
    pytest.importorskip("robophysics")
    _, saved = demo(name)
    _, real = demo(name, simulate=True)
    for a, b in zip(saved.frames, real.frames, strict=True):
        for key, value in a.items():
            np.testing.assert_allclose(b[key], value, atol=1e-8)


def test_generic_task():
    viewer = pytest.importorskip("robophysics.viewer")
    run = viewer.record("push", [[2.0]] * 8)
    motion = Motion.from_record(run)
    rig = collision_rig(run, rg.Camera((0.1, -0.5, 0.15), (0.1, 0, 0)))
    motion.apply(rig, 8)
    assert motion.frames[8]["payload.body"][0, 3] > 0.095


def test_scene_counts_include_repeated_meshes():
    scene = rg.Scene()
    block = rg.box((1, 1, 1))
    for i in range(5):
        scene.add(block, instance=i + 1)
    cap = rg.cylinder(0.5, 0.25)
    scene.add(cap, instance=6)
    assert scene.mesh_count == 2
    assert scene.part_count == 6
    assert scene.triangle_count == 5 * block.triangles + cap.triangles
