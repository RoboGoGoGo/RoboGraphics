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
| [Shared crate push](http://127.0.0.1:8768/#gallery/team_push) and [One dog pushing](http://127.0.0.1:8768/#gallery/solo_push) | Compare crate travel, yaw and the two impulse totals in the same world. |
| [Cooperative lift](http://127.0.0.1:8768/#gallery/team_lift) | Read the crate height and pad loads. Inspect both moving cameras in Camera Studio. |
| [Stair approach](http://127.0.0.1:8768/#gallery/stairs) | Watch a 1.5 N s push at 750 ms, then the approach to 12 mm steps. |
| [Quadruped lanes](http://127.0.0.1:8768/#gallery/pack) | Eight independent dogs, with a camera mounted on the first chassis |

All fourteen demonstrations ship with the package. **Physics** lists additional recordings when a RoboPhysics replay archive is available. Use `--replays PATH` for an explicit archive. Local models loaded with `--model PATH` support camera inspection. Training export requires recorded actions.

The gallery plays captured motion. Props such as racks, kitchen appliances and the cabinet pull add visual context. They have no collision or control behavior in these recordings. The twin cells cannot exchange objects or affect each other.

## Laboratory geometry

[Open the parallel gripper](http://127.0.0.1:8768/#gallery/gripper) and advance to the final frame. Switch **Geometry** between **Collision meshes** and **RoboAssets**. The jaws and ball keep the same poses. Their visible outlines change with the surfaces attached to those poses. Use **RGB**, **Depth**, **Instances**, **Normals** or **Flow** on either view. The geometry selection also applies to exports.

| Collision geometry | Fitted hardware | Cycles |
| --- | --- | --- |
| ![Collision view](lab/gripper-collision-rgb.png) | ![Native color](lab/gripper-detailed-rgb.png) | ![Path-traced color](lab/gripper.png) |
| **Axial depth** | **Instance IDs** | **World normals** |
| ![Depth](lab/gripper-detailed-depth.png) | ![Instances](lab/gripper-detailed-instance.png) | ![Normals](lab/gripper-detailed-normal.png) |

The bottom row comes from the middle camera image's raster pass. A transparent panel uses a coverage mask shared by all raster channels. Cycles traces light through the acrylic and water. Its RGB values can therefore show objects behind the surface that receives a label.

**Physics** groups the recordings by category. Search for *Liquid* and open [Water relay](http://127.0.0.1:8768/#gallery/physics-relay). At 0.11 s the two sliders are coupled through the moving water surface. Switch to the collision view to see the particles.

![Water relay in the Studio gallery](lab/studio.png)

| [Servo arm](http://127.0.0.1:8768/#gallery/physics-servo) | [Hammock](http://127.0.0.1:8768/#gallery/physics-hammock) | [Sieve](http://127.0.0.1:8768/#gallery/physics-sieve) |
| --- | --- | --- |
| ![Servo](lab/servo.png) | ![Loaded fabric](lab/hammock.png) | ![Grain separation](lab/sieve.png) |
| [Soft grasp](http://127.0.0.1:8768/#gallery/physics-pinch) | [Orbital stirrer](http://127.0.0.1:8768/#gallery/physics-stir) | [Cooperative lift](http://127.0.0.1:8768/#gallery/team_lift) |
| ![Soft grasp](lab/pinch.png) | ![Stirrer](lab/stir.png) | ![Two pads and a crate](lab/team_lift.png) |

**What the IDs mean.** Rigid fittings inherit the recorded link ID. The bench and fixed hardware have separate labels. Components with additional motion, such as the stirrer crank, telescoping rods and changing liquid levels, have separate IDs and invalid flow. The hardware has no effect on forces, contacts or recorded rewards. Use the geometry recorded in the export settings when comparing masks.

**Coverage.** The package includes the fitted geometry for 137 laboratory models. Five offline demonstrations use it directly, including the gripper, door, beam, water channel and cooperative lift. The full library needs a matching RoboPhysics archive. The three robot trials retain their supplied meshes. Unrecognized mesh layouts use the recorded surfaces. Studio reads only JSON from the replay pages.

**Rebuild.** The [compiler](../examples/compile_lab.py) takes the geometry program from [RoboAssets](https://github.com/RoboGoGoGo/RoboAssets/tree/0ceec1d08b4c622f3e4bfb0c968c4399449a1123). It verifies the copy used by [RoboPhysics](https://github.com/RoboGoGoGo/RoboPhysics/tree/a5ff3f8f4cd528796f53565d9adabf764dd9a985) before compiling rigid surfaces with Node.js. RoboGraphics uses the resulting local triangles, normals and materials at runtime. The engine continues to supply motion, deforming vertices and particle positions. Run these commands with the sibling checkouts and an installed RoboGraphics package. The second command uses Blender 4.5 for the photos.

~~~sh
PYTHONPATH=../roboassets/src python examples/compile_lab.py
python examples/lab_views.py --out runs/lab --photos
~~~


**Shared crate push** and **One dog pushing** use the same starting state and
3 kg crate. The second trial disables the right gait while keeping its posture
controller active. Both trials advance over 30 cm. The gallery scores a trial
as successful when final progress is at least 30 cm and absolute yaw is at
most 10°. Reward is travel in metres minus 0.2 times absolute yaw in radians.
These are illustrative training criteria. The two controllers have no shared
planner. Select **Include both push trials** in Data Generator. Reshape each
action to (40, 2, 12) to recover 1 kHz torques in left then right order.
The evaluation sidecar contains each robot's force on the crate in world axes.

**Cooperative lift** uses two independently controlled vertical and horizontal slides.
The pads share a free body and a single contact solve. The gallery reports force components
on each pad in the world frame. The displayed columns and covers are visual details.
In [Data Generator](http://127.0.0.1:8768/#data/team_lift) select **Start + dynamics**
and **Include comparison control** for a matched trial with the right pad open.

**Stair approach** uses one robot with foot, leg and belly collision probes.
The controller applies joint torques at 1 kHz. Reshape each 25 Hz action to
(40, 12) in time-major order. The evaluation sidecar includes foot loads,
joint names and the lateral disturbance. The dog contacts three treads in five seconds.
Rebuild the shared and stair recordings from this module with the sibling RoboAssets and
[RoboPhysics](https://github.com/RoboGoGoGo/RoboPhysics/tree/b2b5e21856f654e27b81bbe32ee1f4b83eee2765) on PYTHONPATH.

```sh
python ../robophysics/benchmarks/locomotion.py stairs --seconds 5 --output stairs.npz
(cd ../robophysics && python -m benchmarks.team_push --walk both --output ../robographics/both.npz)
(cd ../robophysics && python -m benchmarks.team_push --walk left --output ../robographics/left.npz)
python examples/record_interactions.py stairs.npz both.npz left.npz
python examples/render_interactions.py
```

[![Eight floating-base inspection dogs in separate lanes](quadrupeds.png)](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/main/docs/quadrupeds.mp4)

Run `python examples/record_pack.py` with RoboAssets and RoboPhysics available to rebuild the dog trajectories. The simulation uses a 1 ms step, eight solver iterations, one spherical foot contact per leg and a flat floor. Only the twelve joints receive torque. The eight independent worlds are offset for display. The exported 25 Hz action contains eight commanded stride amplitudes in metres. The internal 1 kHz PD loop tracks diagonal foot trajectories. Reward is mean forward displacement. No pass condition is defined. The recording covers two seconds and omits body impacts and self-collisions.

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

Choose one camera or all four, at 128 × 96, 256 × 160 or 480 × 300 per camera. A job accepts up to 256 variations subject to an 8 GiB estimated size limit and available disk space. For multiple variations with no first seed, the sequence starts at zero. Paired trials use the same seed. Appearance changes reuse the original motion.

Studio finds `runs/studio/episodes-*.zip` on launch and checks for `runs/freiburg-views.zip` and `runs/robot-views.zip`. To open other local archives, pass `--dataset PATH` once per file. A link such as `#data/warehouse/episodes-relay-pair.zip` opens a registered ZIP by name.

### Physical variations

With [RoboPhysics 7a96114](https://github.com/RoboGoGoGo/RoboPhysics/tree/7a9611412128365e128ffa6ade1066446ff7a689) available, open [Kitchen pickup](http://127.0.0.1:8768/#data/kitchen), choose **Vary → Start + dynamics**, enable **Include comparison control** and enter eight variations. The preview keeps the original recording. Export runs two controls on the same sampled model for each seed, then renders the actual poses with the selected camera rig. Open the completed ZIP to inspect those trajectories.

| Mode | Effect across the batch |
| --- | --- |
| Appearance only | Stored motion, consecutive visual seeds |
| Start only | New placement or starting joint coordinate with nominal physical properties |
| Dynamics only | Same reset, newly sampled physical properties |
| Start + dynamics | Both physical changes with the chosen appearance held fixed |
| Physics + appearance | Both physical changes and consecutive visual seeds |

Physics seeds and visual seeds have separate controls. Each physical model is built independently on CPU. Matched controls run in two lanes. **Cooperative lift**, **Kitchen pickup**, **Assembly bench**, **Parallel gripper** and **Cabinet door** map to four native profiles. The full RoboPhysics replay library exposes thirteen supported profiles. The SCARA and dog recordings have appearance variation only.

For a fresh solve, `evaluation/physics.json` contains the sampled configuration, solver timing and comparison command. `evaluation/contacts.json` stores interval impulses for every physics tick with contact. Group by `start_group` for splitting, since several physical models can share a reset. Inspect the recorded outcome for each control.

## Performance

Open [Performance](http://127.0.0.1:8768/#performance/warehouse) and choose a resolution, camera count, sensor and number of timed frames. **Run benchmark** reports views per second, median and 95th percentile capture times, and the timing trace. The JSON includes settings and available device telemetry. The measurement includes motion updates, rasterization, sensor effects and readback after two warm-ups. It excludes flow, encoding, browser transport and Cycles.

To reproduce the video, install the [Studio dependencies](../README.md#open-robographics-studio) and run `python examples/studio_tour.py` on a Vulkan host.


### Shared crate push

The two robot models in the shared push come from the RoboAssets robot dog.
RoboPhysics advances their joints and a free crate. The renderer uses the
[packaged equipment](../python/robographics/data/push_equipment.json) from
[RoboAssets](https://github.com/RoboGoGoGo/RoboAssets/blob/main/docs/lab-models.md)
for the crate, protective bumpers and marked floor. Both the paired and
single-gait recordings use the same geometry.
