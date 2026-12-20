from io import BytesIO

import numpy as np
import pytest
from robographics.motion import Motion
from robographics.studio import Studio, _replay_bounds


def test_replay_bounds():
    data = {
        "mesh": [{"name": "part", "xyz": [0, 0, 1], "radius": 0.1}],
        "aliases": {"part": "object"},
    }
    frames = [{"object": np.eye(4)} for _ in range(3)]
    frames[1]["object"][0, 3] = 5
    motion = Motion(10, frames, [{}, {"object": [0, 2, 1]}, {"object": [-2, 0, 0]}])
    np.testing.assert_allclose(_replay_bounds(data, motion), [[-2.1, -0.1, -0.1], [5.1, 2.1, 1.1]])


def test_interactive_frame():
    s = Studio()
    meta = s.request("/scene", {"scene": "workbench"})
    assert meta["parts"] == 898
    p = {"scene": "gripper", "frame": "17", "size": "small", "angle": "62"}
    data = s.request("/npz", p)[0]
    with np.load(BytesIO(data), allow_pickle=False) as a:
        assert a["rgb"].shape == (400, 640, 3)
        y, x = np.argwhere(a["instance"] == 3)[0]
        pick = s.request("/inspect", {**p, "x": str(x), "y": str(y)})
        assert pick["instance"] == 3
        assert pick["depth"] == a["depth_m"][y, x]
        assert pick["rgb"] == a["rgb"][y, x].tolist()
        measured = s.request("/npz", {**p, "sensor": "freiburg1-room"})[0]
        with np.load(BytesIO(measured)) as b:
            np.testing.assert_array_equal(a["instance"], b["instance"])
            assert np.any(b["rgb"] != a["rgb"])
            assert np.any(b["depth_m"] != a["depth_m"])
    with pytest.raises(ValueError):
        s.request("/preview", {**p, "sensor": "file.json"})
    with pytest.raises(ValueError):
        s.request("/preview", {**p, "power": "nan"})
    with pytest.raises(ValueError):
        s.request("/scene", {"scene": "../unlisted"})
