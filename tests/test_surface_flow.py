import numpy as np
import pytest
import robographics as rg
from robographics.flow import surface_flow


def test_nonrigid_and_particle_flow():
    camera = rg.Camera((0, -1, 0), (0, 0, 0), intrinsics=(100, 100, 5, 5))
    cal = camera.calibration(11, 11)
    ids = np.ones((11, 11), np.uint32)
    frame = rg.Frame(None, np.ones(ids.shape), ids, None)
    triangle = np.array([[-0.1, 0, -0.1], [0.1, 0, -0.1], [0, 0, 0.1]])
    target = triangle.copy()
    target[2, 0] += 0.02
    field = {1: (triangle, target, [[0, 1, 2]], 0.0)}
    flow, ok, est = surface_flow(frame, frame, cal, cal, {}, field)
    assert ok[5, 5] and not est.any()
    assert flow[5, 5, 0] == pytest.approx(1.0, abs=0.0001)
    assert flow[3, 5, 0] > flow[7, 5, 0]
    a = np.array([[0.0, 0, 0], [0.02, 0, 0]])
    b = np.vstack([a + [0.01, 0, 0], [0.5, 0.5, 0.5]])
    flow, ok, est = surface_flow(frame, frame, cal, cal, {}, {1: (a, b, [], 0.025)})
    assert np.array_equal(ok, est)
    np.testing.assert_allclose(flow[ok, 0], 1.0, atol=0.0001)
    assert ok[5, 5] and not ok[0, 0]
    with pytest.raises(ValueError):
        surface_flow(frame, frame, cal, cal, {}, {1: (a, b, [[0, 1, 3]], 0.0)})
