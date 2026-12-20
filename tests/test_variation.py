import numpy as np
import pytest
import robographics as rg
from robographics.sensors import calibrated_camera
from robographics.variation import vary


def test_variation():
    camera = rg.Camera((0, -1, 0.4), (0, 0, 0.1))
    scene = rg.Scene()
    part = scene.add(rg.sphere(0.1), instance=7, transform=rg.pose((0, 0, 0.1)))

    def sample(seed):
        return vary(scene, [camera], seed=seed, radius=0.4, floor_z=0.0, clutter=4, backdrop=True)

    a, b, c = sample(8), sample(8), sample(9)
    assert len(a.extras) == 6 and scene.part_count == 1
    render = rg.Renderer(96, 72, shadow_size=128)

    def frame(domain):
        return render.render(domain.scene, domain.cameras[0])

    first = frame(a)
    np.testing.assert_array_equal(first.rgb, frame(b).rgb)
    assert not np.array_equal(first.rgb, frame(c).rgb)
    assert 7 in first.instance
    part[0, 3] = 2
    assert 7 not in frame(a).instance
    cam = a.cameras[0]
    restored = calibrated_camera(cam.calibration(96, 72))
    np.testing.assert_allclose(cam.matrix(96, 72), restored.matrix(96, 72), atol=1e-8)
    assert cam.exposure == restored.exposure


def test_coverage_and_lighting():
    r = rg.Renderer(100, 100, shadow_size=128)
    cam = rg.Camera((0, -1, 0), (0, 0, 0))
    panel = rg.Mesh([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]], [[0, 1, 2], [0, 2, 3]])
    s = rg.Scene()
    s.add(panel, rg.Material(opacity=0.4, finish="fabric"), instance=1)
    s.add(panel, rg.Material(finish="rubber"), instance=2, transform=rg.pose((0, 0.1, 0)))
    a = r.render(s, cam)
    assert (a.instance == 1).mean() == pytest.approx(0.4, abs=0.01)
    np.testing.assert_allclose(a.depth, np.where(a.instance == 1, 1, 1.1), atol=1.0e-5)
    s.light = rg.Light(color=(1.0, 0.0, 0.1), sky=(1.0, 0.0, 0.1), rotation=1.7, softness=2.0)
    b = r.render(s, cam)
    assert not np.array_equal(a.rgb, b.rgb)
    np.testing.assert_array_equal(a.depth, b.depth)
    with pytest.raises(ValueError):
        rg.Material(opacity=1.1).pack(1)
