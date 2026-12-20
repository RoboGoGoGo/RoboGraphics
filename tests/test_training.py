import json
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest
import robographics as rg
from robographics.exposure import Shutter
from robographics.flow import rigid_flow
from robographics.training import dataset, samples


def test_flow():
    cam = rg.Camera((0, -1, 0), (0, 0, 0), intrinsics=(100, 100, 3, 3))
    cal = cam.calibration(7, 7)
    a = rg.Frame(None, np.ones((7, 7)), np.ones((7, 7), dtype=np.uint32), None)
    b = rg.Frame(None, a.depth.copy(), a.instance.copy(), None)
    b.instance[2, 3] = 2
    b.depth[3, 3] = 0.5
    xy, ok = rigid_flow(a, b, cal, cal, {1: (np.eye(4), rg.pose((0.01, 0, 0)))})
    np.testing.assert_allclose(xy[ok], np.tile([1, 0], (ok.sum(), 1)), atol=1e-7)
    assert ok.sum() == 40 and not ok[2, 2] and not ok[3, 2] and not ok[:, -1].any()
    assert not np.any(xy[~ok])
    moved = rg.Camera((0.01, -1, 0), (0.01, 0, 0), intrinsics=cam.intrinsics)
    xy, ok = rigid_flow(a, a, cal, moved.calibration(7, 7), {1: (np.eye(4), np.eye(4))})
    np.testing.assert_allclose(xy[ok, 0], -1.0)


def trial():
    return {
        "hz": 10,
        "task": "slide",
        "instruction": "Slide the panel.",
        "seed": 3,
        "aliases": {},
        "mesh": [
            {"name": "panel", "xyz": [-0.2, 0, -0.2, 0.2, 0, -0.2, 0, 0, 0.2], "faces": [0, 1, 2]}
        ],
        "actions": ["effort"],
        "low": [-1.0],
        "high": [1.0],
        "units": ["N"],
        "names": ["travel"],
        "frames": [
            {
                "time": i * 0.1,
                "reward": i,
                "action": None if i == 0 else [i * 0.25],
                "state": [i * 0.04],
                "poses": [[i * 0.04, 0.0, 0.0, *np.eye(3).ravel()]],
                "success": i == 2,
            }
            for i in range(3)
        ],
    }


def test_aligned_training_data(tmp_path):
    archive = tmp_path / "episodes.zip"
    camera = rg.Camera((0, -1, 0), (0, 0, 0))
    views = {"room": camera, "moving": camera}
    renderer = rg.Renderer(64, 48, quality="training")
    with dataset(archive) as append:
        run = trial()
        a = append(renderer, run, views, mounts={"moving": "panel"}, classes={1: "part"})
        run["frames"][-1]["success"] = False
        b = append(
            renderer, run, views, mounts={"moving": "panel"}, shutter=Shutter(0.005, 2, 0.03, 3)
        )
        assert a["start_group"] == b["start_group"]
    rows = list(samples(archive))
    assert len(rows) == 2 and len(list(samples(archive, success_only=False))) == 4
    np.testing.assert_array_equal([s["action"].item() for s in rows], [0.25, 0.5])
    assert set(rows[0]["observations"]) == {
        "room_rgb",
        "room_depth_m",
        "moving_rgb",
        "moving_depth_m",
    }
    assert rows[0]["observations"]["room_rgb"].shape == (3, 48, 64)
    with ZipFile(archive) as z:
        root = a["folder"]
        meta = json.loads(z.read(root + "/task.json"))
        assert meta["classes"] == {"part": 1}
        assert len(meta["calibration"]) == 3
        assert meta["calibration"][2][1]["camera_to_world_cv"][0][3] == pytest.approx(0.08)
        with np.load(BytesIO(z.read(root + "/evaluation/flow_000000.npz"))) as f:
            assert f["valid"].any()
            assert f["flow_px"][0, :, :, 0].max() > 1.0
            np.testing.assert_allclose(f["flow_px"][1], 0, atol=1.0e-5)
        rolling = json.loads(z.read(b["folder"] + "/task.json"))
        assert not rolling["flow"]
        assert len(rolling["band_calibration"][1]) == 3
    with pytest.raises(FileExistsError), dataset(archive):
        pass


def test_no_partial_output(tmp_path):
    archive = tmp_path / "interrupted.zip"
    with pytest.raises(ValueError, match="control rate"), dataset(archive) as append:
        run = trial()
        run["frames"][-1]["time"] = 0.3
        append(None, run, {"side": rg.Camera((0, -1, 0), (0, 0, 0))})
    assert not archive.exists()
