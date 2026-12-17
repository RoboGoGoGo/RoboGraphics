import numpy as np
import pytest
import robographics as rg
from robographics.demo import demo
from robographics.viewer import orbit


def indirect(**kwargs):
    try:
        return rg.Renderer(129, 85, shadow_size=256, culling=True, **kwargs)
    except RuntimeError as exc:
        if "multi-draw" in str(exc):
            pytest.skip(str(exc))
        raise


def test_indirect_matches_reference():
    renderer = indirect()
    reference = rg.Renderer(129, 85, shadow_size=256)
    rig, _ = demo("workbench")
    cams = [orbit(rig.camera, yaw, 0, 0.8) for yaw in (-1.2, 0, 0.5)]
    for a, b in zip(
        renderer.render_batch(rig.scene, cams), reference.render_batch(rig.scene, cams), strict=True
    ):
        np.testing.assert_array_equal(a, b)
    door, _ = demo("door")
    worlds = rg.WorldBatch([door.scene, rig.scene, door.scene])
    for a, b in zip(
        renderer.render_worlds(worlds, cams), reference.render_worlds(worlds, cams), strict=True
    ):
        np.testing.assert_array_equal(a, b)


def test_lod_and_edge_visibility():
    r = indirect(lod_pixels=35)
    shape = rg.sphere(0.2, 24).with_lod(rg.box((0.4, 0.4, 0.4)))
    s = rg.Scene()
    t = s.add(shape, instance=52)
    for i in range(80):
        s.add(shape, transform=rg.pose((i + 10, 0, 0)), instance=i + 1)
    near = rg.Camera((0, -0.6, 0), (0, 0, 0))
    far = rg.Camera((0, -3, 0), (0, 0, 0))
    frame = r.render_batch(s, [near, far])
    assert abs(frame.normal[0, 42, 74, 0]) > 0.1
    assert abs(frame.normal[1, 42, 68, 0]) < 0.01
    assert frame.instance[1, 42, 68] == 52
    t[0, 3] = 0.4
    assert 52 in r.render(s, near).instance
    t[0, 3] = 4
    assert not r.render(s, near).instance.any()
