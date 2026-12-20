"""Exercise the shared rendering path for interactive tools and training archives."""

import json
from concurrent.futures import CancelledError
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest
from robographics.studio import SCENES, Studio
from robographics.studio_datasets import Library, generate, manifest, read
from robographics.training import samples


@pytest.fixture(scope="module")
def studio():
    return Studio()


@pytest.mark.parametrize("name", SCENES)
def test_standalone_gallery(studio, name):
    params = {"scene": name, "frame": "6", "size": "thumb", "grid": "1"}
    info = studio.request("/scene", params)
    assert info["exportable"] and len(info["commands"]) == info["frames"] - 1
    data = studio.request("/npz", params)[0]
    with np.load(BytesIO(data), allow_pickle=False) as frame:
        assert frame["rgb"].shape == (4, 200, 320, 3)
        assert frame["valid"].any()
        assert frame["particle_estimate"].any() == (name == "cascade")
        assert frame["views"].tolist() == list(info["views"])
        np.testing.assert_allclose(frame["time_s"], 6 / info["hz"])
        if "wrist" in info["views"]:
            cal = studio.request("/calibration", {**params, "frame": "22"})
            assert (
                not np.allclose(cal["wrist"]["camera_to_world_cv"], frame["camera_to_world_cv"][3])
                or name == "door"
            )


def test_shared_push_trials(tmp_path, studio):
    path = tmp_path / "push.zip"
    generate(studio, {"scene": "team_push", "paired": "1"}, path, lambda *_: None)
    a, b = manifest(path)
    assert a["final_success"] and not b["final_success"]
    assert a["start_group"] == b["start_group"] and a["pair"] == b["pair"]
    np.testing.assert_array_equal(read(path, {}), read(path, {"episode": 1}))
    for i in range(2):
        row = read(path, {"episode": i, "channel": "telemetry"})
        assert np.shape(row["commands"]) == (75, 960)
    with ZipFile(path) as z:
        loads = json.loads(z.read(a["folder"] + "/evaluation/physics.json"))["crate_forces_N"]
        assert (np.array(loads)[:, :, 1] < -1).all(axis=1).any()


def test_shared_lift_and_stair_telemetry(studio, tmp_path):
    stair = studio.request("/scene", {"scene": "stairs"})
    assert np.shape(stair["commands"]) == (125, 480)
    assert stair["gait"]["independent_worlds"] == 1
    info = studio.request("/scene", {"scene": "team_lift"})
    assert info["views"]["left"]["mount"] == "probe.0"
    assert info["views"]["right"]["mount"] == "probe.1"
    height, left, right, *_ = info["readings"][-1]
    assert height > 0.12 and left < 0 < right
    pytest.importorskip("robophysics.diversity")
    path = tmp_path / "team.zip"
    generate(
        studio,
        {"scene": "team_lift", "variationMode": "physics", "paired": "1", "physicsSeed": "42"},
        path,
        lambda *_: None,
    )
    a, b = manifest(path)
    assert a["start_group"] == b["start_group"] and a["physics_model"] == b["physics_model"]
    np.testing.assert_array_equal(read(path, {}), read(path, {"episode": 1}))
    assert not np.array_equal(read(path, {"frame": 20}), read(path, {"episode": 1, "frame": 20}))


def test_camera_and_variation(studio):
    p = {"scene": "kitchen", "variant": "17", "size": "thumb", "frame": "7"}
    cal = studio.request("/calibration", p)
    q = {**p, "offsets": json.dumps({"front": {"shiftY": 15, "fov": 52}})}
    changed = studio.request("/calibration", q)
    assert cal["front"] != changed["front"] and cal["overview"] == changed["overview"]
    a = studio.output(p)
    b = studio.output({**p, "variant": "18"})
    assert not np.array_equal(a, b)
    np.testing.assert_array_equal(studio.output(p), a)
    with pytest.raises(ValueError):
        studio.output({**p, "sensor": "wide", "channel": "flow"})
    with np.load(BytesIO(studio.output({**p, "frame": "22"}, npz=True)[0])) as terminal:
        assert "flow_px" not in terminal


def test_pair_alignment_and_reader(tmp_path, studio):
    path = tmp_path / "pair.zip"
    settings = {
        "scene": "warehouse",
        "paired": "1",
        "variant": "42",
        "shot": "wrist",
        "size": "thumb",
    }
    seen = []
    generate(studio, settings, path, lambda i, n: seen.append((i, n)))
    rows = manifest(path)
    assert [r["final_success"] for r in rows] == [True, False]
    assert rows[0]["start_group"] == rows[1]["start_group"]
    assert seen[-1] == (108, 108)
    assert len(list(samples(path))) == 53
    assert len(list(samples(path, success_only=False))) == 106
    with ZipFile(path) as z:
        for i, ep in enumerate(rows):
            task = json.loads(z.read(ep["folder"] + "/task.json"))
            assert task["mounts"] == {"wrist": "wrist"}
            assert task["randomized"] and task["seed"] == 42
            data = read(path, {"episode": i, "channel": "telemetry"})
            assert np.shape(data["commands"]) == (53, 150)
            assert len(data["times"]) == 54
    np.testing.assert_array_equal(read(path, {}), read(path, {"episode": 1}))
    assert not np.array_equal(read(path, {"frame": 23}), read(path, {"frame": 23, "episode": 1}))
    assert read(path, {"channel": "flow"}).shape == (96, 128, 3)
    with pytest.raises(ValueError):
        read(path, {"episode": -1})

    library = Library(studio, [path])
    try:
        library.state = {"status": "ready", "archive": 0}
        assert library.info()["archives"] == ["pair.zip"]
        path.rename(tmp_path / "moved.zip")
        assert library.info() == {"status": "idle", "archives": [None]}
    finally:
        library.close()


def test_cancel_never_publishes_partial_data(tmp_path, studio):
    path = tmp_path / "cancelled.zip"

    def stop(i, n):
        if i == 2:
            raise CancelledError

    with pytest.raises(CancelledError):
        generate(studio, {"scene": "kitchen"}, path, stop)
    assert not path.exists()


def test_fresh_physics_preserves_controls_and_contacts(tmp_path, studio):
    pytest.importorskip("robophysics.diversity")
    path = tmp_path / "live.zip"
    p = {
        "scene": "kitchen",
        "variationMode": "physics",
        "physicsSeed": "42",
        "count": "2",
        "paired": "1",
    }
    generate(studio, p, path, lambda *_: None)
    rows = manifest(path)
    assert [r["physics_seed"] for r in rows] == [42, 42, 43, 43]
    assert len({r["start_group"] for r in rows}) == 2
    assert len({r["physics_model"] for r in rows}) == 2
    assert len({r["seed"] for r in rows}) == 1
    assert rows[0]["pair"] == rows[1]["pair"] != rows[2]["pair"]
    np.testing.assert_array_equal(read(path, {}), read(path, {"episode": 1}))
    assert not np.array_equal(read(path, {"frame": 16}), read(path, {"episode": 1, "frame": 16}))
    with ZipFile(path) as z:
        folder = rows[0]["folder"]
        spec = json.loads(z.read(folder + "/evaluation/physics.json"))
        assert spec["seed"] == 42 and spec["example"] == "curved_pick"
        log = json.loads(z.read(folder + "/evaluation/contacts.json"))
        assert len(log) == 23 and any("impulse_Ns" in e for f in log for e in f)
    with pytest.raises(ValueError, match="profile"):
        generate(studio, dict(p, scene="beam"), tmp_path / "invalid.zip", lambda *_: None)
