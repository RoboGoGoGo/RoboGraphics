"""A RoboPhysics CUDA rigid body drives each rendered world without host pose arrays."""

import robographics as rg
import torch
from robophysics.cuda_rigid import CudaBoxes


def main():
    count = 256
    boxes = CudaBoxes([0.2] * count, [0.04, 0.05, 0.03])
    boxes.position[:, 2] = torch.linspace(0.07, 0.21, count, device="cuda")
    poses = boxes.transforms()
    renderer = rg.Renderer(160, 120, device="cuda", quality="training")
    scene = rg.Scene()
    scene.add(rg.box((0.08, 0.10, 0.06), 0.003), instance=1)
    worlds = renderer.prepare_worlds([scene] * count)
    camera = renderer.prepare_cameras([rg.Camera((0, -0.55, 0.23), (0, 0, 0.11))])
    for _ in range(10):
        boxes.step()
        obs = renderer.render_tensor(worlds, camera, transforms=boxes.transforms(out=poses))
    assert obs.instance.eq(1).flatten(1).any(1).all()
    print(obs.rgb.device, obs.rgb.shape)


if __name__ == "__main__":
    main()
