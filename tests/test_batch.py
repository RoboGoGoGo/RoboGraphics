"""Verify calibration, readback layout and repeated calls against single-camera captures."""

from dataclasses import replace

import numpy as np
import pytest
import robographics as rg
from robographics.demo import demo
from robographics.viewer import orbit


@pytest.mark.parametrize("size", [(96, 63), (128, 72)])
def test_batch_matches_serial_and_resizes(size):
    renderer = rg.Renderer(*size, shadow_size=256)
    rig, motion = demo()
    cameras = [
        replace(orbit(rig.camera, a, 0.1, 1), exposure=e, fovy=f)
        for a, e, f in ((0.1, 0.75, 28), (0.5, 1.2, 35), (-0.4, 1, 25))
    ]
    cached = renderer.prepare_cameras(cameras)
    assert len(cached) == 3
    baseline = [renderer.render(rig.scene, c) for c in cameras]
    frame = renderer.render_batch(rig.scene, cached)
    assert frame.depth.shape == (3, size[1], size[0])
    assert not np.array_equal(frame.instance[0], frame.instance[1])
    for i, reference in enumerate(baseline):
        for channel, expected in zip(frame, reference, strict=True):
            assert not channel.flags.writeable
            np.testing.assert_array_equal(channel[i], expected)
    np.testing.assert_array_equal(renderer.rgb_batch(rig.scene, reversed(cameras)), frame.rgb[::-1])
    motion.apply(rig, 24)
    rig.scene.light = rg.Light(direction=(1, -0.3, 0.8), radius=0.4)
    changed = renderer.render_batch(rig.scene, cached)
    assert not np.array_equal(changed.instance, frame.instance)
    again = renderer.render_batch(rig.scene, cameras[:1])
    for channel, single in zip(changed, again, strict=True):
        np.testing.assert_array_equal(channel[:1], single)
    np.testing.assert_array_equal(renderer.rgb(rig.scene, cameras[0]), changed.rgb[0])
    np.testing.assert_array_equal(frame.rgb[2], baseline[2].rgb)


def test_streaming_and_limits():
    r = rg.Renderer(64, 48, shadow_size=128)
    rig, _ = demo("gripper")
    cam = rig.camera
    assert r.max_batch_size == 256
    with pytest.raises(ValueError):
        r.render_batch(rig.scene, [])
    with pytest.raises(ValueError):
        r.rgb_batch(rig.scene, [cam] * 257)
    with pytest.raises(ValueError):
        r.render_batch(rig.scene, rg.CameraBatch(128, 96, [cam]))
    with pytest.raises(TypeError):
        r.render_batch(rig.scene, [cam, None])
    for n in [0, True, 1.5, 257]:
        with pytest.raises(ValueError):
            list(r.iter_batches(rig.scene, [cam], chunk_size=n))
    cameras = [orbit(cam, a, 0.1, 1) for a in np.linspace(-1.0, 1.0, 7)]
    batches = list(r.iter_batches(rig.scene, iter(cameras), chunk_size=3))
    assert [len(b.rgb) for b in batches] == [3, 3, 1]
    for a, b in zip(
        batches, r.iter_batches(rig.scene, cameras, chunk_size=3, rgb_only=True), strict=True
    ):
        np.testing.assert_array_equal(a.rgb, b)
    np.testing.assert_array_equal(
        np.concatenate([b.depth for b in batches]), r.render_batch(rig.scene, cameras).depth
    )
    assert list(r.iter_batches(rig.scene, [])) == []


def test_256_distinct_views():
    scene = rg.Scene()
    scene.add(rg.box((0.5, 0.4, 0.5)), instance=401)
    r = rg.Renderer(33, 31, shadow_size=128)
    cams = [rg.Camera((0, -1 - i * 0.003, 0), (0, 0, 0)) for i in range(257)]
    batches = list(r.iter_batches(scene, cams))
    assert [len(f.rgb) for f in batches] == [256, 1]
    for i, frame in enumerate(batches):
        np.testing.assert_array_equal(frame.instance[:, 15, 16], 401)
        expected = 0.8 + (i * 256 + np.arange(len(frame.rgb))) * 0.003
        np.testing.assert_allclose(frame.depth[:, 15, 16], expected, atol=1e-6)
        np.testing.assert_array_equal(frame.rgb[0], r.rgb(scene, cams[i * 256]))


def test_workbench_segments_and_motion():
    rig, motion = demo("workbench")
    renderer = rg.Renderer(320, 200, shadow_size=512)
    bank = renderer.prepare_cameras(
        [rig.camera, rg.Camera((0, 0, 0.42), (0, 0, 0), up=(0, 1, 0), fovy=28)]
    )
    initial = renderer.render_batch(rig.scene, bank)
    motion.apply(rig, 16)
    final = renderer.render_batch(rig.scene, bank)
    for views in (initial.instance, final.instance):
        assert set(range(1, 5)).issubset(np.unique(views[1]))
        assert set(range(10, 50)).issubset(np.unique(views[0]))
    assert (final.instance[1] != initial.instance[1]).sum() > 100
    # A jaw can hide a drawer as it closes. Any newly occluded pixels should
    # be nearer to the camera, while the rest of the storage keeps its IDs.
    storage = initial.instance[0] >= 8
    covered = storage & (initial.instance[0] != final.instance[0])
    assert covered.any()
    assert np.isin(final.instance[0][covered], [1, 2]).all()
    assert (final.depth[0][covered] < initial.depth[0][covered]).all()
    visible = storage & ~covered
    np.testing.assert_array_equal(final.depth[0][visible], initial.depth[0][visible])
