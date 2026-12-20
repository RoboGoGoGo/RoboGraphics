"""Run with an optional CUDA-enabled PyTorch installation on Linux."""

import gc
import sys

import numpy as np
import pytest
import robographics as rg
from robographics.demo import demo


def test_tensor_requires_explicit_opt_in():
    r = rg.Renderer(32, 32)
    with pytest.raises(RuntimeError, match="cuda"):
        r.render_tensor(None, None)


@pytest.fixture
def torch_cuda():
    if sys.platform != "linux":
        pytest.skip("Linux external memory transport")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    return torch


def compare(output, reference):
    for tensor, array in zip(output, reference, strict=True):
        assert tensor.is_cuda and tensor.is_contiguous()
        assert tensor.cpu().numpy().dtype == array.dtype
        np.testing.assert_array_equal(tensor.cpu().numpy(), array)


def test_reuse_and_lifetime(torch_cuda):
    r = rg.Renderer(129, 81, device="cuda")
    rig, motion = demo("door")
    cams = [rig.camera] * 3
    expected = r.render_batch(rig.scene, cams)
    saved = r.render_tensor(rig.scene, cams)
    compare(saved, expected)
    motion.apply(rig, 20)
    stream = torch_cuda.cuda.Stream()
    with torch_cuda.cuda.stream(stream):
        for n in (1, 5, 2):
            cameras = [rig.camera] * n
            rgb = r.render_tensor(rig.scene, cameras, rgb_only=True)
            np.testing.assert_array_equal(rgb.cpu().numpy(), r.rgb_batch(rig.scene, cameras))
    stream.synchronize()
    del r
    gc.collect()
    compare(saved, expected)


def test_tensor_worlds_and_splits(torch_cuda):
    r = rg.Renderer(64, 45, device="cuda", quality="training")
    mesh = rg.box((0.5, 0.4, 0.5))
    scenes = [rg.Scene() for _ in range(257)]
    for i, s in enumerate(scenes):
        s.add(mesh, instance=i + 1)
    worlds = r.prepare_worlds(scenes)
    poses = worlds.transforms()
    poses[:, 1, 3] = np.linspace(0, 0.5, len(scenes))
    cam = rg.Camera((0, -1, 0), (0, 0, 0))
    output = r.render_tensor(worlds, cam, transforms=poses)
    compare(output, r.render_worlds(worlds, cam, transforms=poses))
    resident = worlds.pose_buffer()
    resident[:] = poses
    compare(
        r.render_tensor(worlds, cam, transforms=resident),
        r.render_worlds(worlds, cam, transforms=resident),
    )
    resident[[2, 256]] = rg.pose((0.3, 0, 0))
    poses[[2, 256]] = rg.pose((0.3, 0, 0))
    compare(
        r.render_tensor(worlds, cam, transforms=resident),
        r.render_worlds(worlds, cam, transforms=poses),
    )
    poses[:, 1, 3] = np.linspace(0, 0.5, len(scenes))
    np.testing.assert_array_equal(output.instance[:, 22, 32].cpu().numpy(), np.arange(1, 258))
    np.testing.assert_allclose(
        output.depth[:, 22, 32].cpu().numpy(), 0.8 + poses[:, 1, 3], atol=1e-6
    )


def test_mismatched_adapter(torch_cuda, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        torch_cuda.cuda,
        "get_device_properties",
        lambda i: SimpleNamespace(uuid="00000000-0000-0000-0000-000000000000"),
    )
    with pytest.raises(RuntimeError, match="same GPU"):
        rg.Renderer(32, 32, device="cuda")


def test_device_transforms(torch_cuda):
    r = rg.Renderer(65, 43, device="cuda", quality="training", culling=True)
    s = rg.Scene()
    s.add(rg.box((0.2, 0.25, 0.2)), instance=3)
    w = rg.WorldBatch([s] * 275)
    poses = torch_cuda.as_tensor(w.transforms(), device="cuda")
    cam = rg.Camera((0, -1, 0), (0, 0, 0))
    for delta in (0.1, -0.2, 0.5):
        poses[:, 1, 3] = torch_cuda.arange(len(w), device="cuda") * 0.001 + delta
        saved = r.render_tensor(w, cam, transforms=poses)
        compare(saved, r.render_worlds(w, cam, transforms=poses.cpu().numpy()))
        np.testing.assert_allclose(
            saved.depth[:, 21, 32].cpu().numpy(), 0.875 + poses[:, 1, 3].cpu().numpy(), atol=2e-6
        )
    with pytest.raises(ValueError):
        r.render_tensor(w, cam, transforms=poses[:1])
    poses[0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        r.render_tensor(w, cam, transforms=poses)
