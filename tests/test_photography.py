import numpy as np
import pytest
import robographics as rg
from robographics.photography import GLASS, OpticalMaterial, _snapshot, executable, photograph


def test_snapshot(tmp_path):
    s = rg.Scene()
    s.add(rg.LiquidSurface(np.indices((4, 4, 4)).reshape(3, -1).T * 0.01, 0.01), instance=1)
    data = _snapshot(tmp_path, s, {})
    assert data[0]["instances"][0][2]["ior"] == 1.333
    with pytest.raises(ValueError):
        _snapshot(tmp_path, s, {2: GLASS})
    with pytest.raises(ValueError):
        OpticalMaterial(transmission=1.1)


@pytest.mark.skipif(not executable(), reason="Requires Blender")
def test_photo_geometry():
    s = rg.Scene()
    s.add(rg.box((0.26, 0.05, 0.26)), rg.Material((255, 5, 0)), instance=1)
    cameras = [
        rg.Camera((0, -1, 0), (0, 0, 0), intrinsics=(120, 88, x, y))
        for x, y in ((55, 48), (104, 68))
    ]
    photos = photograph(s, cameras, width=160, height=120, samples=4, denoise=False)
    assert photos.shape == (2, 120, 160, 3)
    for image, cam in zip(photos, cameras, strict=True):
        r, g, _ = image.astype(float).transpose(2, 0, 1)
        y, x = np.where((r > 60) & (r > 1.7 * g))
        np.testing.assert_allclose(
            [(x.max() + x.min()) / 2, (y.max() + y.min()) / 2], cam.intrinsics[2:], atol=1
        )
        assert np.ptp(x) > np.ptp(y) * 1.2
