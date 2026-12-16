import numpy as np
import pytest
import robographics as rg
from robographics.demo import MODELS, demo
from robographics.viewer import preview


@pytest.fixture(scope="module")
def renderer():
    return rg.Renderer(161, 121, shadow_size=512)


def test_depth_occlusion_and_instancing(renderer):
    camera = rg.Camera((0, -1, 0), (0, 0, 0))
    scene = rg.Scene()
    mesh = rg.box((0.2, 0.2, 0.2))
    scene.add(mesh, instance=10)
    front = scene.add(mesh, rg.Material((220, 30, 20)), rg.pose((0, -0.25, 0)), instance=100001)
    f = renderer.render(scene, camera)
    assert f.rgb.shape == (121, 161, 3)
    assert f.instance[60, 80] == 100001 and f.depth[60, 80] == pytest.approx(0.65)
    np.testing.assert_allclose(f.normal[60, 80], [0, -1, 0], atol=0.005)
    assert f.instance[0, 0] == 0 and f.depth[0, 0] == 0
    np.testing.assert_array_equal(f.rgb, renderer.rgb(scene, camera))
    front[0, 3] = 0.3
    f2 = renderer.render(scene, camera)
    assert f2.depth[60, 80] == pytest.approx(0.9) and f2.instance[60, 80] == 10
    scene.add(mesh, transform=rg.pose((0, -0.5, 0)), instance=3)
    assert renderer.render(scene, camera).instance[60, 80] == 3
    assert f.instance[60, 80] == 100001


@pytest.mark.parametrize("name", MODELS)
def test_observations(renderer, name):
    rig, motion = demo(name)
    initial = renderer.render(rig.scene, rig.camera)
    motion.apply(rig, 24)
    final = renderer.render(rig.scene, rig.camera)
    assert (final.instance != initial.instance).sum() > 100
    np.testing.assert_array_equal(final.instance > 0, final.depth > 0)
    for channel in range(4):
        assert preview(renderer, rig.scene, rig.camera, channel).shape == initial.rgb.shape


def test_invalid_scene(renderer):
    with pytest.raises(ValueError):
        renderer.render(rg.Scene(), rg.Camera((1, 0, 0), (0, 0, 0)))
