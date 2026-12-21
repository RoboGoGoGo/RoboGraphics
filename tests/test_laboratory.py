"""Exercise the portable equipment and the Studio rendering path."""

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from robographics import laboratory
from robographics.studio import Studio

ARCHIVE = Path(__file__).resolve().parents[2] / "robophysics/docs/replays.zip"


@pytest.fixture(scope="module")
def studio():
    if not ARCHIVE.is_file():
        pytest.skip("Requires the sibling RoboPhysics replay library")
    return Studio(ARCHIVE)


def test_portable_assemblies():
    assert len(laboratory.catalog()) == 137
    for name in laboratory.catalog():
        header, vertices = laboratory._read(name + ".lab").split(b"\n", 1)
        parts = json.loads(header)["parts"]
        assert parts and all(p["count"] % 3 == 0 for p in parts)
        assert len(vertices) == sum(p["count"] * 24 for p in parts)
        assert np.isfinite(np.frombuffer(vertices, "<f4")).all()


def test_matched_views_and_compatibility(studio):
    for name in laboratory.catalog():
        key = "physics-" + name
        rig, motion, _ = studio.load(key)
        assert rig.fitted and rig.untracked.isdisjoint(rig.tracking)
        assert set(rig.labels.values()) >= {1, len(rig.recording["mesh"])}
        for i in (0, -1):
            motion.apply(rig, i)
            for group in rig.scene._parts.values():
                for matrix, paint in group:
                    assert np.isfinite(matrix).all(), name
                    assert paint[3] in rig.labels.values(), name
    assert not laboratory.compatible(dict(rig.recording, aliases={"Custom": "custom"}))
    assert not laboratory.compatible(dict(rig.recording, mesh=[]))


def test_moving_fittings(studio):
    for name in ("stir", "plunge", "button", "pump", "launch", "soft_landing"):
        rig, motion, _ = studio.load("physics-" + name)
        assert rig.hardware
        motion.apply(rig, 0)
        start = np.stack([part.copy() for part, *_ in rig.hardware])
        motion.sample(rig, 0.5 / motion.hz)
        motion.apply(rig, -1)
        end = np.stack([part for part, *_ in rig.hardware])
        assert not np.allclose(start, end), name
        motion.apply(rig, 0)
        np.testing.assert_allclose(start, [part for part, *_ in rig.hardware])


@pytest.mark.parametrize("name", ["team_lift", "stir", "hammock", "plunge", "servo"])
def test_native_sensor_switch(studio, name):
    args = {"scene": "physics-" + name, "size": "thumb", "frame": "1"}
    views = []
    for geometry in ("detailed", "collision"):
        params = dict(args, geometry=geometry)
        assert studio.request("/scene", params)["fitted"]
        with np.load(BytesIO(studio.request("/npz", params)[0])) as data:
            assert np.isfinite(data["depth_m"]).all()
            assert np.isfinite(data["normal"]).all()
            assert np.isfinite(data["flow_px"]).all()
            labels = json.loads(data["labels"].item())
            assert set(np.unique(data["instance"])) <= {0, *labels.values()}
            for label, ident in labels.items():
                if label.startswith("hardware."):
                    assert not data["valid"][data["instance"] == ident].any()
            views.append((data["rgb"], data["K"], data["camera_to_world_cv"]))
    assert not np.array_equal(views[0][0], views[1][0])
    for i in (1, 2):
        np.testing.assert_array_equal(views[0][i], views[1][i])
