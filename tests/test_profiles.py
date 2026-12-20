import numpy as np
import pytest
from robographics import profiles


def test_projection_and_sampling(monkeypatch):
    cal = {
        "width": 320,
        "height": 200,
        "K": [[120, 0, 161.5], [0, 120, 97.5], [0, 0, 1]],
        "camera_to_world_cv": np.eye(4),
    }
    hd = profiles.resized(cal, (1920, 1080))
    np.testing.assert_allclose(hd["K"], [[648, 0, 970.3], [0, 648, 528.7], [0, 0, 1]])
    np.testing.assert_allclose(profiles.resized(hd, (320, 200))["K"], cal["K"])
    assert profiles.policy_renderer().options["quality"] == "training"
    seen = []

    class Fake:
        def __init__(self, w, h, **options):
            assert (w, h) == (3840, 2160) and options == {"quality": "studio", "shadow_size": 2048}

        def render_worlds(self, worlds, camera, *, transforms, rgb_only):
            assert rgb_only and transforms is pose and worlds is scene
            seen.append(camera.intrinsics)
            return np.full((1, 2, 2, 3), 200 + 2 * len(seen), np.uint8)

    monkeypatch.setattr(profiles, "Renderer", Fake)
    pose, scene = object(), object()
    rgb = profiles.DemoRenderer((3840, 2160), 4).render(scene, pose, cal)
    assert np.all(rgb == 205) and rgb.dtype == np.uint8
    assert len(set(seen)) == 4 and cal["K"][0][2] == 161.5
    np.testing.assert_allclose(np.mean(seen, axis=0)[2:], [1941.1, 1057.9])


@pytest.mark.parametrize("size", [(True, 1), [1], None, "24x24", (0, 20), (4097, 24)])
def test_bad_dimensions(size):
    with pytest.raises(ValueError):
        profiles.resolution(size)
