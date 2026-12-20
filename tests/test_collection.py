import numpy as np
import pytest
from robographics.collection import RigBatch, intervals, record
from robographics.core import Renderer, pose
from robographics.gallery import cooperative


def test_rig_batch():
    rig = cooperative()
    renderer = Renderer(64, 48, quality="training")
    batch = RigBatch(renderer, rig, 2)
    poses = {
        "probe.0": np.stack([pose((-0.084, 0, 0.036))] * 2),
        "probe.1": np.stack([pose((0.084, 0, 0.036))] * 2),
        "crate.body": np.stack([pose((0, 0, h)) for h in (0.036, 0.127)]),
    }
    frames = renderer.render_worlds(batch.worlds, rig.camera, transforms=batch.transforms(poses))
    for i in range(2):
        rig.update({k: p[i] for k, p in poses.items()})
        np.testing.assert_array_equal(
            frames.instance[i], renderer.render(rig.scene, rig.camera).instance
        )


def test_intervals(tmp_path):
    pytest.importorskip("robophysics.collection")
    path = tmp_path / "recording.zip"
    summary = record(
        path, worlds=2, cycles=1, retries=0, device="cpu", chunk=5, width=64, height=48
    )
    last = {}
    n = 0
    for row in intervals(path):
        n += 1
        lane = row["lane"]
        if lane in last:
            for k, x in row["observation"].items():
                np.testing.assert_array_equal(x, last[lane]["next_observation"][k])
        assert "position_m" not in row["observation"]
        assert row["observation"]["rgb"].shape == (48, 64, 3)
        assert row["action"].shape == (4,)
        assert row["force_N"].shape == (2, 3)
        last[lane] = row
    assert n == summary["transitions"]
    assert all(x["terminal"] for x in last.values())
    assert last[1]["labels"]["failed"]
    assert all(row["lane"] == 0 for row in intervals(path, successful_only=True))
    with pytest.raises(FileExistsError):
        record(path)
