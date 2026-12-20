# From robot motion to a training example

[Watch the tour](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/main/docs/studio-tour.mp4) or run `make robographics/run` from the workspace. From this repository use `make run`. Both commands return the shell prompt. The links below open the local server on port 8768.

## Gallery

Open [Warehouse transfer](http://127.0.0.1:8768/#gallery/warehouse). Drag the timeline to **2.30 s**. The gripper has lifted the relay. Select **See missed grasp** to inspect the same instant, camera and lighting with the jaw limit reduced from 3 N to 0.05 N. The episode summary reports the final outcome. **Next action** shows the first control tick after the displayed observation.

| Demo | What to inspect |
| --- | --- |
| [Warehouse transfer](http://127.0.0.1:8768/#gallery/warehouse) and [Missed grasp](http://127.0.0.1:8768/#gallery/weak) | Same initial state and goal, different effort limits and outcomes |
| [Twin picking cells](http://127.0.0.1:8768/#cameras/parallel) | Two independent recordings on one timeline with one wrist camera per arm |
| [Kitchen pickup](http://127.0.0.1:8768/#lab/kitchen) | Vacuum pickup, tool occlusion and appearance variation |
| [Water channel](http://127.0.0.1:8768/#gallery/cascade) and [Flexible beam](http://127.0.0.1:8768/#gallery/beam) | Flow on changing surfaces and the validity of correspondences |
| [Assembly bench](http://127.0.0.1:8768/#gallery/workbench) and [Parallel gripper](http://127.0.0.1:8768/#gallery/gripper) | The same jaw motion in context and in close-up |
| [Cabinet door](http://127.0.0.1:8768/#gallery/door) | A probe pushes the panel from inside as the hinge rotates |

All nine demonstrations ship with the package. **Physics** lists additional recordings when a RoboPhysics replay archive is available. Use `--replays PATH` for an explicit archive. Local models loaded with `--model PATH` support camera inspection. Training export requires recorded actions.

The gallery plays captured motion. Props such as racks, kitchen appliances and the cabinet pull add visual context. They have no collision or control behavior in these recordings. The twin cells cannot exchange objects or affect each other.

## Camera Studio

Open [the four cameras](http://127.0.0.1:8768/#cameras/warehouse). Select a tile, drag to orbit, scroll to zoom and adjust the lens or pan. Return to **4 views** to check the framing. Switch between RGB, depth, instance IDs, normals and forward optical flow with keys 1–5. Space toggles playback and the arrow keys step one observation.

![Synchronized room, front, overhead and wrist views of the SCARA](cameras.png)

**Save rig calibration** exports JSON for the current instant. **Export** offers images, animation and numerical NPZ arrays. In four-view mode NPZ arrays have a leading view dimension. Read `views` for the order, `K` for intrinsics, `camera_to_world_cv` for the pose and `depth_m` for optical-axis depth. Flow is in pixels toward the next observation. Check `valid` before using it. The `particle_estimate` mask marks approximations on particle surfaces. The last observation has no outgoing flow.

## Rendering Lab

Open [Kitchen pickup](http://127.0.0.1:8768/#lab/kitchen). Pick a part in the image and change its material. **Compare six seeds** previews lighting and material variations. Choose a seed to carry it into Data Generator. **Output → Sensor** adds measured RGB-D effects or a wide lens. The distorted lens disables rectified flow.

![Interactive and path-traced camera views of a kitchen suction pickup](rendering.png)

With [Blender configured](../README.md#path-traced-rgb), choose **Render comparison** and drag the divider over the same view. Glass applies to the Cycles photo. Studio training ZIPs use the live rasterizer.

## Data Generator

1. Open [Data Generator](http://127.0.0.1:8768/#data/warehouse), select **Include both grip trials**, **All four** and **256 × 160**. Keep one variation.
2. Choose **Generate ZIP**. Each arm trial has 54 observations and 53 actions. The pair gives 432 camera images and 106 transitions. The server publishes the ZIP in `runs/studio` after both trials finish.
3. Open **Browse saved episodes**. Scrub to 2.30 s and choose **Other trial**. Compare the saved wrist images and commands. Expand **Evaluation labels** to inspect state and reward. The browser reads the archive directly.
4. Use [the Python reader](training.md) for learning. Keep all variations of the same physical reset in one split.

![Recorded RGB observations and the corresponding action chunk in the episode library](episodes.png)

Choose one camera or all four, at 128 × 96, 256 × 160 or 480 × 300 per camera. A job accepts up to 256 visual variations subject to an 8 GiB estimated size limit and available disk space. For multiple variations with no first seed, the sequence starts at zero. Paired trials use the same seed. Appearance changes reuse the original motion.

Studio finds `runs/studio/episodes-*.zip` on launch and checks for `runs/freiburg-views.zip` and `runs/robot-views.zip`. To open other local archives, pass `--dataset PATH` once per file. A link such as `#data/warehouse/episodes-relay-pair.zip` opens a registered ZIP by name.

## Performance

Open [Performance](http://127.0.0.1:8768/#performance/warehouse) and choose a resolution, camera count, sensor and number of timed frames. **Run benchmark** reports views per second, median and 95th percentile capture times, and the timing trace. The JSON includes settings and available device telemetry. The measurement includes motion updates, rasterization, sensor effects and readback after two warm-ups. It excludes flow, encoding, browser transport and Cycles.

To reproduce the video, install the [Studio dependencies](../README.md#open-robographics-studio) and run `python examples/studio_tour.py` on a Vulkan host.
