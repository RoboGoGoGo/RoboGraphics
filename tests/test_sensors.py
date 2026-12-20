import numpy as np
import pytest
from robographics import Frame
from robographics.sensors import SensorEffects, calibrated_camera


def test_sensor_projection_and_effects():
    cal = {
        "width": 11,
        "height": 7,
        "K": [[5, 0, 4], [0, 6, 3], [0, 0, 1]],
        "camera_to_world_cv": np.eye(4),
    }
    clip = calibrated_camera(cal).matrix(11, 7) @ [0.2, 0.5, 1, 1]
    np.testing.assert_allclose((clip[:2] / clip[3] * [5.5, -3.5] + [5, 3]), [5, 6])
    labels = np.arange(77, dtype=np.uint32).reshape(7, 11)
    rgb = np.repeat(labels[..., None], 3, axis=2).astype(np.uint8)
    frame = Frame(rgb, labels.astype(np.float32), labels, rgb.astype(float))
    bent = SensorEffects(inverse_k1=0.3).apply(frame, cal, seed=4)
    assert not np.array_equal(bent.depth, frame.depth)
    for a in (bent.rgb[:, :, 0], bent.instance, bent.normal[:, :, 1]):
        np.testing.assert_array_equal(a, bent.depth)
    noise = SensorEffects(rgb_sigma=2, depth_sigma_m=0.01, dropout=0.5)
    a = noise.apply(frame, cal, seed=3)
    b = noise.apply(frame, cal, seed=3)
    np.testing.assert_array_equal(a.rgb, b.rgb)
    np.testing.assert_array_equal(a.depth, b.depth)
    assert np.any(a.rgb != rgb) and 0 < np.count_nonzero(a.depth) < 76 and a.depth[0, 0] == 0
    with pytest.raises(ValueError):
        SensorEffects(inverse_k1=-1).apply(frame, cal, seed=2)
    with pytest.raises(ValueError):
        calibrated_camera(dict(cal, camera_to_world_cv=np.diag([1, 1, -1, 1])))


def test_mixed_resolutions_and_reuse(monkeypatch):
    from robographics.sensors import SensorRenderer

    calls = []

    class Fake:
        def __init__(self, width, height):
            self.shape = height, width

        def render_batch(self, scene, cameras):
            calls.append((self.shape, len(cameras)))
            values = np.broadcast_to(
                np.arange(len(cameras))[:, None, None], (len(cameras), *self.shape)
            )
            return Frame(values, values, values, values)

    monkeypatch.setattr("robographics.Renderer", Fake)
    cal = {
        "width": 64,
        "height": 32,
        "K": [[8, 0, 20], [0, 8, 10], [0, 0, 1]],
        "camera_to_world_cv": np.eye(4),
    }
    views = {"a": cal, "b": dict(cal, width=128), "c": cal}
    renderer = SensorRenderer()
    for _ in range(2):
        frames = renderer.render(None, views)
        assert list(frames) == list(views)
        assert frames["b"].rgb.shape == (32, 128)
        assert np.all(frames["c"].depth == 1)
    assert calls == [((32, 64), 2), ((32, 128), 1)] * 2
    assert len(renderer.renderers) == 2
