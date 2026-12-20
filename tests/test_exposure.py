import numpy as np
import pytest
import robographics as rg
from robographics.exposure import Shutter
from robographics.motion import Motion, Rig
from robographics.sensors import SensorEffects, sensor_profile


def test_recorded_profile():
    effects, shutter = sensor_profile("freiburg1-room")
    assert 0.009 < shutter.exposure_s < 0.012
    rgb = np.zeros((100, 200, 3), dtype=np.uint8)
    rgb[:, 100:] = 180
    source = rg.Frame(
        rgb, np.full((100, 200), 2, np.float32), np.ones((100, 200), int), np.zeros_like(rgb)
    )
    cal = rg.Camera((0, -1, 0), (0, 0, 0)).calibration(200, 100)
    sample = effects.apply(source, cal, seed=0)
    assert sample.rgb[:, 99].mean() > 40
    assert sample.rgb[:, 110:].std() == pytest.approx(effects.rgb_sigma, abs=0.1)
    assert sample.depth.std() == pytest.approx(
        effects.depth_sigma_m + 4 * effects.depth_sigma_per_m2, rel=0.05
    )
    assert not source.rgb[:, 99].any()


def test_interpolate():
    cam = rg.Camera((0, -1, 0), (0, 0, 0))
    rig = Rig(cam, rg.Light())
    part = rig.add(rg.sphere(0.1), rg.Material(), rg.pose(), instance=1, parent="a")
    m = Motion(10, [{"a": rg.pose()}, {"a": rg.pose((0.2, 0, 0), np.diag([-1, -1, 1]))}])
    m.sample(rig, 0.05)
    np.testing.assert_allclose(part[:3, :3] @ part[:3, :3].T, np.eye(3), atol=1e-10)
    assert part[0, 3] == pytest.approx(0.1)
    assert abs(part[0, 1]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        m.sample(rig, -1.0)


def test_camera_noise():
    cam = rg.Camera((0, -1, 0), (0, 0, 0))
    depth = np.ones((7, 9), dtype=np.float32) * 0.562
    depth[:, 5:] = 1.2
    rgb = np.full((7, 9, 3), 155, dtype=np.uint8)
    f = rg.Frame(rgb, depth, np.ones((7, 9), dtype=np.uint32), rgb.astype(float))
    opts = SensorEffects(vignette=1, edge_dropout=1, depth_step_m=0.01)
    a = opts.apply(f, cam.calibration(9, 7), seed=3)
    assert a.rgb[0, 0, 0] < a.rgb[3, 4, 0]
    assert not a.depth[:, 4:6].any()
    assert a.depth[0, 1] == pytest.approx(0.56)
    assert a.instance.all()


def test_moving_camera_rows_and_rgb_integration():
    r = rg.Renderer(80, 80, quality="training")
    s = rg.Scene()
    p = s.add(rg.box((0.10, 0.04, 0.65)), instance=1)
    cams = [rg.Camera((0, -1, 0), (0, 0, 0))]
    seen = []

    def position(t):
        seen.append(t)
        p[0, 3] = t - 0.1

    observed = Shutter(0.06, 4, 0.1, 2).render(r, s, cams, 0.2, position)
    assert min(seen) >= 0 and max(seen) == seen[-1] == 0.2
    assert (
        np.nonzero(observed.instance[0, 20])[0].mean()
        < np.nonzero(observed.instance[0, 60])[0].mean()
    )
    assert observed.rgb[observed.instance == 0].any()
    assert not observed.depth[observed.instance == 0].any()
    reset = Shutter(0.1, 3, 0.1, 2).render(r, s, cams, 0.0, position)
    np.testing.assert_array_equal(reset.rgb, r.rgb_batch(s, cams))
