# Robot observations and actions

## Live batched feedback

Install both RoboGraphics and RoboPhysics. The CUDA path needs the CUDA
dependencies of both packages and a compatible Vulkan renderer. The CPU
option uses NumPy physics with ordinary renderer readback.

```sh
python -m robographics.collection lifts.zip --worlds 16 --cycles 3 --seed 1057
```

This records the cooperative grippers and a freely moving crate at 25 Hz.
Each lane changes payload density, link density and friction. Odd lanes start
with an intentionally short squeeze. Both pads must carry load to proceed.
Missed attempts trigger release, repositioning and a stronger grasp. The
expert uses simulated crate height. A vision policy can learn from the
camera, joint observations and target positions without access to that signal.

```python
from robographics.collection import intervals

for row in intervals("lifts.zip"):
    lane, step = row["lane"], row["step"]
    instruction = row["instruction"]
    rgb = row["observation"]["rgb"]
    action = row["action"]
    next_rgb = row["next_observation"]["rgb"]
```

Rows are interleaved by lane within each time step. Group by lane to form
episodes. `successful_only=True` keeps complete episodes including their
recovery attempts. The default also keeps terminal failures. Force is the
mean contact force on each pad in world axes over the commanded interval.
Use it as an outcome or as an input to the following step. Instance IDs,
crate position and rotation are separate ground truth.

The ZIP manifest contains per-lane lengths, physical parameters, the source
task, ordered action channels, instance labels, phase names and actual camera
calibration. Its top-level instruction, timing, camera and lengths describe
the repeated recording. The nested physics config describes the source
single-lift task. Each NPZ chunk contains T intervals and T+1 observations.
The end frame is repeated as the next chunk's start. Exclude padded intervals
with `valid`. The reader does this automatically.

For other rigid scenes, `RigBatch(renderer, rig, count, names=...)` in
`robographics.collection` composes the local visual transforms with named
[lanes, 4, 4] matrices from `WorldBatch.poses(links=True)`. Map rig parent
names to physics keys with `names`. With `device="cuda"` the placement
matrices go directly to `render_tensor`. Episode termination and validation
still synchronize with the host. Archive writes read each chunk back.

### Compare contact assumptions

[Watch a matched run](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/main/docs/contact-patches.mp4)
or reproduce it with the media extra. The two recordings use the same
controller and sampled dynamics with different contact radii. The point
model allows the box to rotate between the fingertips. The 5 mm patch
resists twisting. In the clip the left lane ends with a tipped crate after
two placements and the right lane completes six. The last frame stays visible
after a lane terminates. The bars show absolute mean pad force along x over
the preceding interval. The camera view shows the resulting state.

```sh
for r in 0 .005; do
  python -m robographics.collection "contact-$r.zip" --worlds 2 --cycles 6 \
    --width 448 --height 336 --seed 37 --patch-radius "$r"
done
python examples/compare_pads.py contact-0.zip contact-.005.zip comparison.mp4
```

In a separate 16-world run with seed 1057 and 5 mm patches all lanes completed
three placements. The reader returned 1,627 valid transitions. Projecting the
crate centre through the saved camera landed on a crate pixel with the front
surface closer than the centre in every before and after image. This check
covers this view of the scene. An occluded object may project behind another
instance in other camera configurations.

## Recorded episodes

[Generate paired episodes](../README.md#generate-robot-training-data) with
`python -m robographics.training` or record any RoboPhysics viewer run
in Python. This example uses the actual moving probe as a camera mount.
The room camera stays fixed. Both cameras capture each control boundary.

```python
import robographics as rg
from robographics.training import dataset
from robophysics.viewer import record

run = record("tripod_pick", seed=42)
renderer = rg.Renderer(160, 120)
cameras = {
    "room": rg.Camera((0.16, -0.42, 0.18), (0, 0, 0.07)),
    "tool": rg.Camera((0, -0.095, 0.05), (0, 0, -0.03)),
}
with dataset("tripod.zip") as append:
    append(renderer, run, cameras, mounts={"tool": "probe.0"},
           classes={1: "ball"}, seed=12)
```

Each call to `append` streams one episode. The writer publishes the ZIP
after all episodes complete and refuses to overwrite a file. Use a
separate camera name for each view. The cameras share the renderer's
resolution. Mounted camera eye, target and up vectors are link-local.
The mount value is an absolute frame name from `Motion.from_record(run)`.
Leave mounts out for fixed cameras. A custom `rig=` can bind detailed
meshes to those frames. Set `rig.labels` to a name-to-ID mapping.
Use `tracking={instance_id: frame_name}` for rigid flow on a custom rig.
A value of `None` explicitly identifies stationary geometry. Leave
untracked and deforming objects out of that mapping.

Supply `domain=` with the keyword arguments for
[visual variation](../README.md#lighting-and-visual-variation), excluding
the seed. The same `seed` determines the sampled visual domain and the
per-frame noise streams. Supply `shutter=` and `effects=` as described
in [camera timing](../README.md#camera-timing-and-measurement-errors).
A rolling exposure renders the scene once per band and exposure sample.
For event timing finer than a physics recording, record more frequently.
Pose interpolation cannot recover an impact between samples.

## Studio exports

[Generate a paired ZIP in Studio](studio.md#data-generator). The ZIP uses the same
layout as the Python writer. `task.json` includes `studio` settings for the scene,
camera controls, resolution and visual variation. Consult the saved calibration for
the actual camera poses at each observation.

For the warehouse SCARA the camera runs at 10 Hz and the actuator commands at
250 Hz. Reshape one 150-value action to `(25, 6)` in time order. Use the
action names and units from `task.json`. Each row contains shoulder, elbow,
quill, wrist and two jaw efforts. For **Twin picking cells**, reshape to
`(25, 2, 6)` in tick, cell, joint order. The independent trials share a
timeline and the combined success flag requires both transfers to pass.

The warehouse pair shares a reset and a visual seed. Its 106 transitions
include 53 from the failed trial. Use `samples(path, success_only=False)`
to retain both. A batch of visual variations supplies more views of those
same actions. It cannot establish generalization to new trajectories.

## Archive layout

`manifest.json` lists the episodes in capture order. Use its `folder` field
as a relative ZIP prefix. Each episode with N commands contains these files.

| File | Contents |
| --- | --- |
| `task.json` | Instruction, trial, seeds, view order, control rate, actions, units, limits, calibration, lighting, camera effects and label maps |
| `controls.npz` | N × A actions and N+1 timestamps in seconds |
| `observations/000000.npz` through frame N | `rgb` in uint8 V × H × W × 3 and `depth_m` in float32 V × H × W. Zero depth is missing. |
| `evaluation/outcomes.npz` | N+1 states, N rewards and N success flags where defined |
| `evaluation/000000.npz` through frame N | Instance IDs, local semantic IDs and world-space shading normals. Zero ID is background. |
| `evaluation/flow_000000.npz` through transition N−1 | Forward `flow_px` and boolean `valid` for rectified global-shutter recordings |
| `evaluation/physics.json` and `evaluation/contacts.json` | Original model specification and interval contacts for paired RoboPhysics imports |

At index t the agent observes the scene and applies `action[t]`. The reward
and success at index t describe observation t+1. The terminal observation
has no outgoing command. Never pair it with the next episode. Use
`samples(path, task=..., groups=...)` to stream one-step rows in this order.
It provides the instruction, channel-first RGB scaled to [0, 1], depth in
metres, validity masks and a single-step action chunk. It reads no files
from `evaluation/`. The ZIP is a RoboGraphics training format. The
RoboScenario sensor reader expects its own verified recording format.

Keep both trials of a `pair` together. Assign each `start_group` to one
dataset split across every task and variation. The group is a hash of
the recorded mesh geometry, reset poses and changing vertices at reset.
Different camera choices or control inputs alone do not create independent
starts. If a task has only one start group, collect different starting
layouts before reporting generalization. Numeric semantic IDs are local
to an episode. Use the `classes` map to remap names across episodes.

## Calibration and optical flow

Each calibration uses top-left pixel center (0, 0), right/down/forward
axes and a camera-to-world matrix in metres. `calibration` has one list
of views for fixed cameras or N+1 lists for moving cameras.
`band_calibration` gives row bounds, time and poses at each rolling
band's exposure endpoint for moving cameras.

`surface_flow` combines three correspondence models. `rigid_flow` unprojects clean axial depth, applies the source-to-target
rigid motion and projects into the next camera. A positive displacement
points right or down. Validity requires a visible point of the same
instance with depth agreement within 2 mm at the nearest pixel.
Invalid vectors are zero. Use the mask to distinguish them from stationary
pixels.

For a deforming mesh, the tracker locates the source triangle at each
visible point and follows its barycentric coordinates to the next frame.
This assumes fixed connectivity and vertex order. Liquid and grain
surfaces use a distance-weighted interpolation of nearby particle
displacements. Use `particle_estimate` to distinguish those pixels from
direct surface correspondences. A moving water boundary can disagree
with bulk fluid motion. Particle tracks must retain order, with newly
emitted particles appended at the end. The same destination visibility
check applies to all models. Breakable connectors and untracked custom
objects stay invalid. Flow is omitted for
rolling readout or radial distortion. With motion blur, flow follows
the geometry at exposure endpoints. Simulated dropouts affect measured
depth while clean geometry still supplies labels.
