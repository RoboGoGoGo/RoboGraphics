# RoboGraphics

**Turn robot motion into synchronized camera observations and action sequences.**
RoboGraphics renders RoboPhysics recordings and custom scenes with Rust, wgpu and WGSL.
Inspect a grasp from a moving wrist camera, compare a failed attempt at the same instant,
then [export both trials](docs/training.md) with instructions, controls, RGB-D and calibration.

[![Studio playing a SCARA relay transfer in the warehouse](docs/studio.png)](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/main/docs/studio-tour.mp4)

[Watch the 29-second tour](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/main/docs/studio-tour.mp4) · [Explore the five Studio tools](docs/studio.md) · [Cabinet door clip](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/main/docs/door.mp4) · [Parallel gripper clip](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/main/docs/gripper.mp4)

[Open Studio](#open-robographics-studio) · [Install](#install) · [Training data](#generate-robot-training-data) · [Visual variation](#lighting-and-visual-variation) · [Camera timing](#camera-timing-and-measurement-errors) · [Python example](#render-a-scene) · [Import models](#import-models) · [Camera outputs](#camera-outputs) · [Batched cameras](#batched-cameras) · [Independent worlds](#independent-worlds) · [CUDA tensors](#cuda-tensors) · [RoboPhysics](#use-robophysics) · [Benchmarks](#performance) · [Development](#development)

## Open RoboGraphics Studio

Run `make robographics/run` from the RoboGoGoGo workspace or `make run` from this repository
to open [Studio on port 8768](http://127.0.0.1:8768)
and get your terminal prompt back. Running it again reuses the active
server and its settings. Studio loads its browser interface and Python code together at startup.
After updating the checkout or changing launch options, finish any active exports and run
`make robographics/stop && make robographics/run` from the workspace or `make stop && make run` here.
For another port, pass the same `PORT=8870` to both commands. Background
logs are in `runs/studio/server-8768.log` for the default port.

Use `make foreground` to see logs in the terminal and stop with Ctrl+C.
With an installed package (`python -m pip install '.[studio]'`),
`python -m robographics studio` runs in the foreground. Add `--background`
to detach or `--stop` to stop a server started from the same directory.

[Gallery](docs/studio.md#gallery) has fourteen offline demonstrations. Camera Studio renders
four synchronized views. Rendering Lab compares materials, lighting and sensor settings.
Data Generator saves training ZIPs and opens the recorded observations alongside the actions.
Performance measures capture times on your local GPU.

With the sibling RoboPhysics recording library, open **Physics** and search
by experiment or category. The 137 laboratory recordings have matched
**RoboAssets** and **Collision meshes** views. Change **Geometry** at a
paused frame to inspect the effect of a housing, jaw or fixture on visibility.

| [Cooperative lift](http://127.0.0.1:8768/#gallery/team_lift) | [Water relay](http://127.0.0.1:8768/#gallery/physics-relay) | [Motor startup](http://127.0.0.1:8768/#gallery/physics-motor) |
| --- | --- | --- |
| ![Pads lifting a wooden crate](docs/lab/team_lift.png) | ![Wave between sliders in an acrylic tank](docs/lab/relay.png) | ![Copper winding, rotor and shaft supports](docs/lab/motor.png) |

These are Cycles renders of the recorded motion. The [geometry guide](docs/studio.md#laboratory-geometry)
compares the native camera channels and explains the limits of the labels.

[**Watch two dogs push one crate**](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/main/docs/team_push.mp4) or [switch between the paired trials in Studio](http://127.0.0.1:8768/#gallery/team_push). Two walking dogs kept yaw under 1°. Leaving the right dog standing turned the same crate 28.6°.

[Cooperative lift](http://127.0.0.1:8768/#gallery/team_lift) shows the forces on two pads sharing a crate. [Watch the lift](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/main/docs/team_lift.mp4) or [export a comparison](http://127.0.0.1:8768/#data/team_lift) with one pad left open.
[Stair approach](http://127.0.0.1:8768/#gallery/stairs) follows one dog after a lateral push. [Watch the steps](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/main/docs/stairs.mp4). Each observation interval retains 40 twelve-joint torque commands.

[Watch eight inspection dogs](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/main/docs/quadrupeds.mp4) or [open their synchronized cameras](http://127.0.0.1:8768/#cameras/pack).
The [recording script](examples/record_pack.py) uses RoboAssets geometry and
RoboPhysics floating-base dynamics in eight independent worlds. To collect
fresh manipulation trajectories, use [Data Generator's physics controls](docs/studio.md#physical-variations).

The gallery includes two attempts at the same relay transfer. The front
SCARA uses a 3 N closing limit per jaw in **Warehouse transfer** and 0.05 N
in **Missed grasp**. The second trial misses the grasp. The adjacent arms
are parked. **Twin picking cells** shows both independent trials side by side
with separate wrist cameras. Each 10 Hz sample from one arm retains all 25
six-axis effort commands applied at 250 Hz. The score is a binary terminal pass.
In **Kitchen pickup** a vacuum cup lifts a spherical payload dressed as an orange. The countertop,
warehouse racks and other props are visual context. **Water channel** and
**Flexible beam** use changing geometry from recorded simulation.

[Rebuild the gallery](examples/record_gallery.py) with the sibling packages
on PYTHONPATH. The bundled `data/gallery.zip`, `data/interactions.zip` and `data/pack.zip` adapt native part geometry from
[RoboAssets](https://github.com/RoboGoGoGo/RoboAssets/tree/4e229a044288c10a1d15179aa47a09cac381db45),
[RoboScenario's SCARA trials](https://github.com/RoboGoGoGo/RoboScenario/tree/9525908a943561325669ed2b6a76e8da53da6b07)
and [RoboPhysics recordings](https://github.com/RoboGoGoGo/RoboPhysics/tree/a173ab1fa8bb69e933cb903ffacc46e39df7bb8d)
by RoboGoGoGo. The quadruped simulation uses [RoboPhysics 7a96114](https://github.com/RoboGoGoGo/RoboPhysics/tree/7a9611412128365e128ffa6ade1066446ff7a689). Geometry and recordings are repacked under
[CC BY 4.0](LICENSE-CONTENT) with link poses, controls and additional scenery.

Select a scene, drag to orbit, scroll to zoom and click a pixel to read
its instance, distance along the optical axis and RGB. Space starts or
pauses playback. The arrow keys step through frames. Keys 1–5 switch
channels. F enlarges the view and R resets the camera and lighting.
Export a PNG, an MP4 of the selected channel or a calibrated NPZ with
RGB, metric depth, instance IDs, world-space normals and forward optical
flow where available. For complete sequences use **Data Generator → Generate ZIP**.

`make run` also finds a sibling RoboPhysics checkout. To load its replay library or your own local model
explicitly, run the command below with the desired options. Install the
`assets` extra for mesh files. No models are uploaded.

```sh
python -m robographics studio --replays ../robophysics/docs/replays.zip --model docs/sensor.glb
```

For a remote GPU, use `make run ARGS=--no-browser` and forward port 8768
over SSH. The server listens on loopback only. A Vulkan driver is still
needed on the rendering machine.

### Path-traced RGB

Install Blender 4.5 with Cycles and the `studio` extra. Put `blender` on
PATH or set `ROBOGRAPHICS_BLENDER` to its executable. Studio then enables
**Rendering Lab → Render comparison** and **Export → Path-traced RGB** in single view.
Pick a quality, or click an object in the
viewport first and enable glass for that part. Preview stays interactive
using the GPU rasterizer. Photos use a separate background process and can
take seconds or minutes. Run `make run ARGS="--photo-device CUDA"` for
NVIDIA hardware or leave the default CPU setting. Use `--environment room.exr`
for a local equirectangular HDR panorama. The default uses Blender's studio EXR.

![Path-traced parallel gripper with a refracting glass ball](docs/glass.png)

```python
from robographics.demo import demo
from robographics.photography import GLASS, photograph

rig, motion = demo("gripper")
motion.apply(rig, 19)
rgb = photograph(rig.scene, rig.camera, samples=24, materials={3: GLASS})
```

`photograph` returns a stack of uint8 RGB images in camera order. It uses
the calibrated perspective views, current meshes and scene light, indirect
illumination, reflections and dielectric transmission. Liquid surfaces use
a water material. `OpticalMaterial` controls roughness, index of refraction,
transmission, fine surface wear and a tangent-space normal map for UV meshes.
Use closed geometry for solid glass. The override changes appearance only.

For selected training episodes pass `photo={"samples": 16, "materials": {3: GLASS}}`
to `append` or pass `--photo CPU` to `robographics.training`. Each exposure
sample launches one job for all its cameras. Depth, masks, normals and flow
use the rasterized front surface, including at glass. They do not follow
refracted rays. Edge antialiasing and tone mapping differ from the preview.

## Install

The project builds from source. Use Python 3.10 or newer, a recent stable Rust toolchain with Cargo, a native linker and a working graphics driver. On Linux the Vulkan loader and a compatible Vulkan driver must be visible to the process. The tested platform is Linux x86-64 with NVIDIA Vulkan.

```sh
git clone https://github.com/RoboGoGoGo/RoboGraphics.git
cd RoboGraphics
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[demo,viewer]'
```

The base install (`python -m pip install .`) uses NumPy and builds the native extension with maturin. Add `demo` for PNG output with Pillow or `viewer` for an SDL window through pygame-ce. Two small pose recordings ship in the wheel, so the examples work independently of the simulator.

### Try the interactive viewer

```sh
python -m robographics door
python -m robographics gripper
python -m robographics workbench
```

Drag to orbit, scroll to zoom and press **Tab** to cycle through the four channels. **Space** pauses playback, **←** and **→** step through samples, **R** resets the camera and timeline, and **Esc** closes the window.

### Run without a display

Use fresh output paths. A GPU driver is still required. The NPZ command needs only the base install.

```sh
python -m robographics door --frame 24 --output cabinet.png
python -m robographics gripper --frame 20 --output sensors.npz
```

```python
import numpy as np

with np.load("sensors.npz", allow_pickle=False) as frame:
    ball = frame["instance"] == 3
    print("Nearest visible ball surface in metres", frame["depth"][ball].min())
```

## Generate robot training data

With RoboPhysics installed, [collect repeated lift and release episodes](docs/training.md#live-batched-feedback)
using `python -m robographics.collection lifts.zip --worlds 8 --cycles 3`.
[Watch the point and finite contact comparison](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/main/docs/contact-patches.mp4).
Each lane includes calibrated RGB-D observations, force intervals, actions,
failed attempts and recovery labels. Add `--device cpu` for NumPy physics.

After [installing RoboGraphics](#install), run these commands in a fresh
directory. They create the paired physics archive, replay each command,
then capture a side view and an oblique view. Use new output paths.

```sh
git clone https://github.com/RoboGoGoGo/RoboPhysics.git
cd RoboPhysics
git checkout a173ab1fa8bb69e933cb903ffacc46e39df7bb8d
python -m pip install -e '.[fast]'
python -m scripts.record_robot_trials build/trials.zip --variants 3 --seed 42
python -m robographics.training build/trials.zip build/views.zip --randomize --noise --seed 42
```

The eight tasks produce **64 episodes, 1,440 transitions and 3,008 images**
including reset and terminal observations. The paired trials share the
starting state, lighting, cameras and noise seed. One control channel
changes. The exporter checks the replayed state, action order, timestamps,
rewards, success and instance mapping against the source. The images use
the recorded collision geometry, with visible connectors for the breakable
strip. Omit `--randomize` to preserve the source side camera. Omit `--noise`
for clean depth and color.

```python
from robographics.training import samples

row = next(samples("build/views.zip", task="tripod-pick"))
print(row["instruction"])
print(row["observations"]["side_rgb"].shape)  # (3, 96, 128)
print(row["action"].shape)                    # (1, 4)
```

The reader selects successful episodes by default and keeps evaluation
labels out of policy inputs. Select compatible action names and units
before batching. Use `success_only=False` to study failures. See the
[recording guide](docs/training.md) for camera mounts, split groups,
custom scenes, archive fields and optical flow limitations. The exporter
tracks moving triangles and marks estimated liquid and grain motion
separately in each flow file.

## Render a scene

Each mesh contains positions and normals in local coordinates. Poses are 4 × 4 rigid transforms in metres, with the translation in the last column. World Z points up by default.

```python
import robographics as rg

scene = rg.Scene(light=rg.Light(target=(0, 0, 0.05), radius=0.45))
scene.add(rg.box((0.7, 0.6, 0.04), bevel=0.003),
          rg.Material((163, 116, 77), finish="oak_cross"),
          rg.pose((0, 0, -0.02)), instance=1)
part = rg.sphere(0.055)
ball = scene.add(part, rg.Material((222, 102, 31), roughness=0.28),
                 rg.pose((0, 0, 0.055)), instance=2)
camera = rg.Camera((0.3, -0.4, 0.22), (0, 0, 0.04), fovy=36)
renderer = rg.Renderer(640, 480)
frame = renderer.render(scene, camera)
print(renderer.adapter, frame.rgb.shape, frame.depth.shape)

ball[0, 3] += 0.04
rgb = renderer.rgb(scene, camera)
```

Reuse the renderer, scene and meshes. Repeated references to one `Mesh` share a draw call. Moving a part updates its transform while geometry stays resident. Adding a part or switching scenes rebuilds the geometry buffers. Use `rgb()` when only color needs to cross into Python.

- `box(size, bevel)` takes full dimensions. `cylinder(radius, length, bevel)` runs along local Z. `sphere(radius)` is centered on the origin.
- `Mesh(vertices, faces, normals=None)` accepts N × 3 positions, M × 3 triangle indices and optional per-vertex normals. Omitting normals gives flat shading.
- `Material` takes sRGB values in 0–255, roughness in 0.05–1 and metallic fraction in 0–1. Finishes include `plain`, `oak`, `oak_cross`, `brushed` and `stone`.
- The shaders use a GGX lighting model, procedural studio reflections, tone mapping and a filtered directional shadow map. Set the light target and radius to cover the interaction area.

### Lighting and visual variation

Change the direct light `color`, hemispherical `sky` and `ground` radiance,
opposing `fill` and the intensity (`reflection`) and rotation (`rotation` in
radians) of the studio reflections. `softness` sets the shadow filter radius
in texels. All lighting colors use linear RGB. The `fabric` and `rubber`
finishes stay attached to the part. Opacity uses deterministic screen-door
coverage in the camera and shadow passes. A transmitted pixel keeps the
background object's depth, ID and normal. This approximation can produce
visible stipple and does not model refraction or multiple glass layers.

```python
from robographics.variation import vary

domain = vary(scene, [camera], seed=73, center=(0, 0, 0.05), radius=0.35,
              backdrop=True, camera_jitter=0.01, protected=(2,))
view = renderer.render(domain.scene, domain.cameras[0])
calibration = domain.cameras[0].calibration(renderer.width, renderer.height)
```

Sample once per episode. Reuse the seed for matched trials. The new scene
shares live poses and deforming meshes with the original. It samples lighting,
exposure, eye offsets in metres, material brightness, roughness and texture
scale. `protected` fixes the materials of named instance IDs. Pass your own
RGB image as `backdrop` or use `True` for a procedural wall behind the target.
For scenes without a floor mesh, set `floor_z` and `clutter` to add a plane
and props outside the interaction radius. These are visual occluders with
IDs in `domain.extras`. They add no physical contacts.

## GPU visibility and detail

Use `Renderer(320, 240, culling=True)` on adapters with multi-draw indirect and indirect first-instance support. A compute shader tests transformed mesh bounds against each camera frustum, then writes draw commands in placement order. Studio shadows retain full geometry, including off-camera casters. Small dense scenes can use the default direct path.

```python
import robographics as rg

scene = rg.Scene()
mesh = rg.sphere(0.1, 48).with_lod(rg.sphere(0.1, 12))
scene.add(mesh, instance=1)
camera = rg.Camera((0, -3, 1), (0, 0, 0))
renderer = rg.Renderer(320, 240, lod_pixels=32)
frame = renderer.render(scene, camera)
```

A positive `lod_pixels` enables culling and chooses the simpler untextured mesh when its projected bounds fit below the vertical pixel threshold. This can change silhouettes, depth and normals. Leave the threshold at zero for full-detail sensors. The geometry buffers store both meshes.

Run `python examples/visibility.py` to compare the paths. In one 1,024-sphere grid on an RTX A6000 at 320 × 240, training RGB medians over 30 frames were 0.63 ms direct, 0.46 ms culled and 0.49 ms culled with a 40-pixel threshold. Culling alone preserved all four channels exactly. This narrow view favors culling.

## Import models

[![An imported machine vision camera with cooling fins, a textured nameplate and a recessed lens](docs/sensor.jpg)](docs/sensor.glb)

[Download the sample GLB](docs/sensor.glb) · [Generate and render the model](examples/asset.py)

The original inspection camera above was built in code, exported as a 68-part GLB, then loaded back through the same API you can use for your models. The picture comes from the native renderer. The model represents the exterior of a camera and has no simulated electronics or optical internals.

Install `python -m pip install '.[assets]'` from the checkout for local GLB, glTF, OBJ and STL files. The optional loader uses trimesh and Pillow. Rendering an already prepared scene requires neither library.

```python
import robographics as rg

sensor = rg.load_asset("docs/sensor.glb")
scene = rg.Scene(rg.Light(radius=0.19))
mount = sensor.add_to(scene, first_instance=10)
camera = rg.Camera((0.23, -0.26, 0.14), (0, -0.02, 0.037), fovy=20)
renderer = rg.Renderer(640, 384)
frame = renderer.render(scene, camera)
mount.set_pose(rg.pose((0.01, 0, 0)))
moved = renderer.render(scene, camera)
```

- Assets are converted to metres and Z up. GLB and glTF default to Y up, OBJ and STL to Z up. Supply `scale=0.001` for millimetres. Node scales and reflections are baked into geometry.
- Reuse an `Asset` to place multiple copies. Each placement takes consecutive instance IDs in `asset.parts` order. `asset.bounds` gives minimum and maximum coordinates in the asset frame.
- The renderer supports base color, roughness and metallic factors, RGB/RGBA base color maps and packed glTF metallic-roughness maps. Alpha masks cut holes in color, depth, labels, normals and shadows. glTF `BLEND` uses the same screen-door transparency as `Material(opacity=...)`.
- For your own mesh, pass `uv=coordinates, texture=rgb` to `Mesh`. UVs use the upper-left image origin and repeat outside the unit square. Textures are uint8 arrays. Alpha values under 128 are discarded. For `metallic_roughness=map`, green modulates roughness and blue modulates metallic strength.

## Camera outputs

![Same gripper exposure shown as RGB, axial depth, object IDs and world-space normals](docs/channels.jpg)

`Renderer.render` returns four read-only NumPy arrays from the same camera pass. The panel above uses display colors for depth, labels and normals.

| Field | Shape and dtype | Meaning |
| --- | --- | --- |
| `rgb` | H × W × 3 · uint8 | Tone-mapped RGB |
| `depth` | H × W · float32 | Optical-axis distance in metres |
| `instance` | H × W · uint32 | User-assigned ID, 1 through 16,777,215 |
| `normal` | H × W × 3 · float32 | Camera-facing world-space shading normal, quantized to 8 bits per component |

All channels are zero on background pixels. Rows start at the top. `fovy` is the vertical field of view in degrees. `near` and `far` use metres. Depth and IDs cover rendered surfaces, including decorative geometry. They do not guarantee physical contact. In the gripper model IDs 1 and 2 denote the jaws, 3 the ball and 4 the stage.

### Projection and calibration

Use `Camera(eye, target, intrinsics=(fx, fy, cx, cy))` for a rectified camera with known pixel intrinsics. Focal lengths can differ. The principal point uses the top-left pixel center as (0, 0). Pass intrinsics for the output resolution. For a parallel projection, use `Camera(eye, target, ortho_height=0.4)` to show 40 cm vertically at every depth. Both preserve metric axial depth. Cameras in one batch can use different projections.

### Camera timing and measurement errors

```python
import robographics as rg
from robographics.demo import demo
from robographics.exposure import Shutter
from robographics.sensors import SensorEffects

rig, motion = demo("gripper")
renderer = rg.Renderer(320, 240)
shutter = Shutter(exposure_s=0.006, samples=3, readout_s=0.01, bands=4)
frames = shutter.render(renderer, rig.scene, [rig.camera], 1 / motion.hz,
                        lambda t: motion.sample(rig, t))
effects = SensorEffects(shot_noise=0.25, vignette=0.3, depth_sigma_per_m2=0.003,
                        depth_step_m=0.001, edge_dropout=0.15)
cal = rig.camera.calibration(renderer.width, renderer.height)
observed = effects.apply(rg.Frame(*(v[0] for v in frames)), cal, seed=42)
```

Use a `rig, motion` pair from the [RoboPhysics example](#use-robophysics).
The timestamp marks the last row's exposure end. Earlier bands read earlier
states. The shutter renders actual intermediate geometry, interpolating
rigid poses and recorded vertices, and averages gamma-decoded RGB samples.
Depth, masks and normals use each band's exposure endpoint. Samples before
reset clamp to reset. For moving cameras pass a function returning the
cameras at time `t` in seconds. Each exposure costs `samples × bands` renders.

`SensorEffects` also supports radial distortion (`inverse_k1`), RGB read noise
(`rgb_sigma` in byte units), constant depth noise (`depth_sigma_m`) and
independent `dropout`. The depth standard deviation increases by
`depth_sigma_per_m2 × depth²`. Edge dropout acts at depth jumps over 2 cm.
Missing measurements use zero. These synthetic perturbations need calibration
against the intended camera before drawing conclusions about real sensors.

### Measure noise and motion blur from recordings

In Studio, choose **Output → Sensor → Freiburg RGB-D**. The selection applies to
playback, inspection and exports. In training use `--profile freiburg1-room`
or `--profile path/to/profile.json` in place of `--noise`. In Python,
`effects, shutter = robographics.sensors.sensor_profile("freiburg1-room")`.
The scene keeps its own calibration. The profile applies pixel-space effects
at the output resolution and uses five exposure samples.

The [example profile](python/robographics/freiburg1-room.json) uses every
12th frame of the TUM RGB-D Freiburg 1 room recording, 640 × 480. We fit
the first 76 sampled frames and evaluated the final 38. The estimator
removes a plane from each low-contrast 7 × 7 patch. It uses the lower
quartile of RGB residuals and median depth residuals within each bin.
For isolated edges, registered depth and camera poses estimate velocity
across the edge. The fit separates a static Gaussian spread from motion
variance. The resulting 10.14 ms interval matches the variance with five
discrete samples. The recording does not establish the physical shutter time.

| Held-out mean absolute error across bins | Constant from fitting frames | Profile |
| --- | ---: | ---: |
| Depth residual standard deviation | 3.92 mm | 0.25 mm |
| Edge spread variance | 1.135 px² | 0.322 px² |
| RGB residual standard deviation | 0.19 byte levels | 0.19 byte levels |

These errors compare fitted statistics to recording statistics. Scene texture,
depth registration, camera processing and lighting all affect the estimates.
The profile uses constant RGB noise and leaves rolling readout, distortion and
dropout disabled. Transfer to a different camera or policy needs separate
evaluation.

Install the `calibration` extra to fit a local TUM-format recording. Use
`rgb.txt` and `depth.txt` timestamp lists with registered images and
`groundtruth.txt` with camera-to-world poses in metres and xyzw quaternions.
Replace the example intrinsics and depth scale for another sensor.

```sh
python examples/calibrate_rgbd.py /path/to/rgbd_dataset_freiburg1_room profile.json \
  --intrinsics 517.3 516.5 318.6 255.3 --units-per-metre 5000
```

## Batched cameras

[![Four synchronized views of a gripper closing on a ball at an assembly bench](docs/workbench.webp)](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/main/docs/workbench.mp4)

**[Watch the four-camera clip](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/main/docs/workbench.mp4)** · [Camera setup and recording code](examples/workbench.py)

The workbench uses 898 parts, 67 distinct meshes and 105,480 triangles per pass. All four cameras capture the same gripper trajectory at each step. The clip shows the first 20 samples at half speed. The workbench, drawers, power supply and trays add visible surfaces and occlusions only. RoboPhysics still simulates the original gripper task. IDs 1–4 match the gripper example. Each drawer has an ID from 10–49 and each occupied tray slot has a part ID from 50–89.

Capture one scene pose from many viewpoints. A batch shares the mesh buffers, transform upload and shadow map. Each camera has its own projection and exposure. The renderer submits the views together and waits for one readback. Results follow camera order, with a leading view axis on every channel.

```python
from robographics import Renderer
from robographics.demo import demo
from robographics.viewer import orbit

rig, motion = demo("door")
renderer = Renderer(160, 120)
cameras = [orbit(rig.camera, (i - 127.5) / 128, 0, 1.1) for i in range(256)]
bank = renderer.prepare_cameras(cameras)  # reuse while only the scene moves
motion.apply(rig, 16)
frames = renderer.render_batch(rig.scene, bank)
print(frames.rgb.shape, frames.depth.shape)  # (256, 120, 160, 3) (256, 120, 160)
rgb = renderer.rgb_batch(rig.scene, bank)   # read back only color
```

Pass a list of `Camera` objects directly when the cameras move. For larger sets, stream the original cameras in groups and process each result before moving the scene.

```python
for group in renderer.iter_batches(rig.scene, cameras, chunk_size=32):
    print(group.instance.shape)
```

Batch calls automatically split large requests and return a single ordered result. Use `iter_batches` to avoid allocating the entire result. Check `renderer.max_batch_size` for the maximum per submission at this resolution. Each submission handles up to 256 views, reduced as needed to fit 128 MiB of row-aligned staging space, with a minimum of one view. The renderer retains its largest allocation for reuse. Render targets, meshes and NumPy results take additional space. At 160 × 120, 256 views need 90 MiB of staging space and return 107.8 MiB of arrays for all channels or 14.1 MiB for RGB alone. Use `rgb_only=True` with `iter_batches` to stream color.

## Independent worlds

Use a different scene, pose, light and camera per observation. Prepare the scenes once. RoboGraphics shares identical mesh data across worlds and keeps the draw lists separate. Each world has its own shadow pass in the default `studio` mode. Set `quality="training"` to skip shadow rendering while keeping material shading, depth, labels and normals.

```python
import robographics as rg
from robographics.demo import demo

runs = [demo("door"), demo("workbench")]
renderer = rg.Renderer(320, 240, quality="training")
worlds = renderer.prepare_worlds([rig.scene for rig, _ in runs])
cameras = renderer.prepare_cameras([rig.camera for rig, _ in runs])

for i, (rig, motion) in enumerate(runs):
    motion.apply(rig, 8 * i)
frame = renderer.render_worlds(worlds, cameras)
print(frame.rgb.shape)  # (2, 240, 320, 3)
```

A single `Camera` broadcasts across worlds. Pass `rgb_only=True` for just the color array. Changes to live poses and lights are picked up at capture. If you add parts, prepare the worlds again. For vectorized updates, `worlds.transforms()` returns a copy of the placement matrices in world, mesh and instance order. Change them and pass `transforms=poses` to override live poses for one call. Geometry must fit the device buffer limits. All views in a call use the renderer's resolution.

Run `python examples/worlds.py --worlds 256` to benchmark a moving ball per stage, including pose upload and RGB readback. Add `--quality studio` for shadows or `--all` for all sensor channels.

### Repeated stations and sparse motion

Use `scene.place(other_scene, transform, id_offset=100)` to copy a station's
poses and materials while sharing its meshes. Assign distinct ID ranges to
each copy. Dynamic meshes still share their vertex updates. Repeated
stations use the destination scene's lighting.

When only a few placements move, `pose_buffer()` keeps an independent pose
snapshot on the GPU and uploads changed rows between captures. For example,
with `worlds` and `cameras` from the example above, move the panel in world 0.

```python
poses = worlds.pose_buffer()
panel = worlds.placement_indices(world=0, instances=[1])
moved = poses[panel]
moved[:, 0, 3] += 0.01
poses[panel] = moved
frame = renderer.render_worlds(worlds, cameras, transforms=poses)
```

Reads return copies. Assign whole 4 × 4 matrices back to mark changes.
The snapshot overrides live poses until omitted. A renderer switching
snapshots, reloading geometry or receiving many edits uploads all rows.
This also works with streamed and CUDA tensor outputs.

[The assembly line benchmark](examples/workcell.py) runs eight independently
posed worlds, each with nine stations, 8,082 parts and 949,320 triangles.
One camera faces the central station per world. The first and last frames
matched across all four channels. Run `python examples/workcell.py --steps 50`.
On an RTX A6000, 320 × 240 training mode with NumPy readback, after three
warm-ups, the timings for all eight views were as follows.

| Submission | Median | p95 |
| --- | ---: | ---: |
| All poses and direct draws | 6.76 ms | 8.11 ms |
| All poses and GPU culling | 5.80 ms | 6.08 ms |
| Sparse pose updates and GPU culling | 3.72 ms | 4.00 ms |

This workload benefits from many off-camera parts and static objects.
Measure your own layout before choosing culling.

### Stream large world batches

```python
for start, frames in renderer.iter_worlds(worlds, cameras, chunk_size=8):
    print(start, frames.rgb.shape)
```

Use a prepared `WorldBatch` and a shared camera or one camera per world.
Results start at the zero-based world index `start`. Pass `rgb_only=True`
for color alone or `tensor=True` for CUDA output. Consume each chunk
before the next for bounded pixel storage. Finish the stream before
another capture on the same renderer. Meshes and instance transforms
for the entire batch stay resident. CUDA pose submissions also split at
the available transfer capacity. To measure this path run
`python examples/worlds.py --worlds 256 --chunk 32 --all --cuda`.

## CUDA tensors

On Linux with an NVIDIA Vulkan driver and a CUDA-enabled PyTorch installation, use `device="cuda"` to enable tensor capture. The base package has no PyTorch dependency. The renderer checks that Vulkan and the current CUDA device refer to the same physical GPU. A mismatch raises an error.

```python
import numpy as np
import robographics as rg
from robographics.demo import demo

rig, motion = demo("workbench")
renderer = rg.Renderer(320, 240, quality="training", device="cuda")
worlds = renderer.prepare_worlds([rig.scene] * 256)
camera = renderer.prepare_cameras([rig.camera])

# Pick a different recorded state for each world.
template = renderer.prepare_worlds([rig.scene])

poses = []
for step in range(len(motion.frames)):
    motion.apply(rig, step)
    poses.append(template.transforms())
states = np.stack(poses)[np.arange(len(worlds)) % len(poses)]
obs = renderer.render_tensor(worlds, camera, transforms=states.reshape(-1, 4, 4))
print(obs.rgb.device, obs.rgb.shape)  # cuda:0, (256, 240, 320, 3)
policy_input = obs.rgb.permute(0, 3, 1, 2).float() / 255
```

Use `rgb_only=True` to return a single RGB tensor. A single `Scene` with a list of cameras works too. Tensor fields have the same shapes, units and dtypes as batched NumPy output. To pass a result to another DLPack consumer, use the PyTorch tensor directly.

Vulkan writes an exportable, device-local buffer. The renderer waits for completion, copies pixels on the GPU into PyTorch-owned storage and unpacks channels on the current CUDA stream. Results survive later captures. This synchronous path avoids host pixel readback. Use one renderer per thread and keep capture outside CUDA graphs.

For live poses, pass a floating-point CUDA tensor of shape `(N, 4, 4)` as `transforms` on the renderer's GPU. Supply one matrix per placement in prepared world order. The renderer packs and copies matrices on the GPU. The finite-value check reads a single boolean on the host, and the CUDA and Vulkan queues synchronize before sharing buffers.

[Run the CUDA pose example](examples/device_poses.py) with the RoboPhysics CUDA extra and CUDA-enabled PyTorch installed. It reuses the output of `CudaBoxes.transforms(out=poses)` across ten steps in 256 worlds.

```sh
python -m pip install "robophysics[cuda] @ git+https://github.com/RoboGoGoGo/RoboPhysics.git@d456cbcab4bb276525d2d55520295fc93eb66a66"
python examples/device_poses.py
```

## Use RoboPhysics

Install the simulator separately to regenerate motion or supply controls from its viewer.

```sh
python -m pip install "git+https://github.com/RoboGoGoGo/RoboPhysics.git@a173ab1fa8bb69e933cb903ffacc46e39df7bb8d"
python -m robographics door --simulate --frame 16 --output fresh.npz
```

Use `--actions actions.json` for a saved sequence of control vectors from the matching door or gripper task. A fresh simulation runs before playback. Importing RoboPhysics alone loads no RoboGraphics resources.

```python
from robographics.demo import demo
from robographics import Renderer

rig, motion = demo("gripper", actions=[[4.0]] * 10)
renderer = Renderer(320, 240)
for step in range(len(motion.frames)):
    motion.apply(rig, step)
    frame = renderer.render(rig.scene, rig.camera)
    print(step / motion.hz, frame.instance.max())
```

The command-line demo binds the two stock models by name. Studio also recognizes the shared laboratory recordings. For a custom task, start with the recorded collision surfaces. Each pose moves its associated mesh.

```python
from robophysics.viewer import record
from robographics import Camera, Renderer
from robographics.motion import Motion, collision_rig

run = record("push", [[2.0]] * 12)
rig = collision_rig(run, Camera((0.15, -0.52, 0.2), (0.15, 0, 0.025)))
Motion.from_record(run).apply(rig, 12)
frame = Renderer(320, 240).render(rig.scene, rig.camera)
```

### Deforming surfaces, particles and fracture

Use `collision_rig(run, camera)` and `Motion.from_record(run)` for the
RoboPhysics replay format. `motion.apply(rig, i)` restores rigid transforms,
local triangle vertices and particle positions at frame `i`. Instance IDs
follow the mesh order starting at one. `rig.labels` maps names to IDs.
Each liquid or granular group has one ID. Granular particles use instanced
spheres with the recorded radius. Use `particle_sides=16` for finer silhouettes.
The rig reserves space for the largest sample, including inlet growth.

For RoboPhysics `Water` groups the renderer reconstructs a continuous
surface from the particle density using surface nets. Supply
`smooth_water=False` for individual spheres. For live simulation, add
`rg.LiquidSurface(points, spacing)` to a scene and call `mesh.update(points)`
as the particle positions and count change. Use the initial lattice spacing
in metres. Surface generation runs on the CPU with a bounded grid. The GPU
buffer grows as needed. The surface can smooth out isolated droplets.
Its depth and masks describe the reconstructed surface.

For live data, add a `robographics.DynamicMesh(vertices, faces)` to a scene
once, then call `mesh.update(vertices, intact=mask)`. Supply an optional
boolean per triangle to hide torn faces. Vertex count and face indices
stay fixed. Each update recomputes face normals and writes the changed
mesh into the resident GPU buffer, including updated culling bounds.
Separate dynamic meshes can start with identical geometry and evolve
independently in prepared worlds.

To show breakable connectors alongside the physical node spheres, create
`BondSurface(network.points, network.bonds, network.radius * 0.5)` from
`robographics.motion` using a RoboPhysics `BondedMaterial`. Add its `mesh`
with a distinct instance ID. Call `surface.update(world.observe())` on
each step, using the live `material.position` and `material.intact` arrays.
The connectors are visual. The generic viewer recording contains node
poses alone and cannot reconstruct broken bonds.

## Performance

Measured on one NVIDIA RTX A6000 with Vulkan, Linux x86-64, Python 3.12 and a release build. Each row uses 100 timed frames after 10 warm-up frames per mode. The benchmark updates poses, submits both render passes and waits for readback into NumPy. It excludes initialization, physics stepping, window presentation and video encoding.

| Scene | Resolution | RGB frames/s | All four channels, frames/s | All channels median / p95 |
| --- | --- | ---: | ---: | ---: |
| Cabinet | 160 × 120 | 4,088 | 3,316 | 0.30 / 0.32 ms |
| Cabinet | 1280 × 720 | 1,070 | 247 | 4.05 / 4.58 ms |
| Cabinet | 1920 × 1080 | 484 | 126 | 7.94 / 8.25 ms |
| Gripper | 1920 × 1080 | 477 | 125 | 7.95 / 8.24 ms |

These are single-camera throughputs for small scenes. The recorded motion advances at 25 Hz. Actual performance depends on the scene, hardware, driver and memory traffic.

```sh
python examples/benchmark.py door --width 1920 --height 1080
python examples/benchmark.py gripper --width 1920 --height 1080
python examples/benchmark.py door --width 1920 --height 1080 --profile
```

The [profiler](examples/benchmark.py) inserts an extra synchronization point to isolate readback. In a separate 1080p cabinet run with all channels, median wall times were 0.57 ms to submit and finish rendering, 2.08 ms to copy and map the buffers, and 5.28 ms to pack the host arrays. These timings include driver and CPU work. They are not GPU hardware timestamps.

### Many views of one pose

[The camera benchmark](examples/multiview.py) checks every channel of every view against individual renders at one pose. It then times 20 poses after three warm-ups per mode on the RTX A6000. Both modes reuse prepared cameras, update the scene once per pose and include NumPy readback. Rates count individual views. Latencies cover the whole set.

| Scene | Views × resolution | Channels | One at a time, views/s | Batched views/s | Batch median / p95 |
| --- | --- | --- | ---: | ---: | ---: |
| Cabinet | 256 × 160 × 120 | RGB | 5,476 | 33,214 | 7.65 / 8.18 ms |
| Cabinet | 256 × 160 × 120 | All | 3,957 | 5,169 | 49.67 / 51.45 ms |
| Cabinet | 32 × 320 × 240 | RGB | 4,639 | 12,433 | 2.67 / 2.77 ms |
| Cabinet | 32 × 320 × 240 | All | 2,206 | 3,601 | 8.85 / 9.26 ms |
| Workbench | 256 × 160 × 120 | RGB | 3,038 | 20,269 | 12.70 / 12.92 ms |
| Workbench | 256 × 160 × 120 | All | 2,569 | 4,689 | 54.43 / 55.19 ms |
| Workbench | 4 groups of 64 × 160 × 120 | All | 2,569 | 7,922 | 32.35 / 32.70 ms |

**Choosing a batch size.** For RGB on this workbench, one batch of 256 was fastest among the tested sizes. For all four channels, processing four groups of 64 separately reduced median time for the same 256 views by 41%. A separate eight-pose run with `--profile` measured 38.27 ms median for host packing at 256, versus 16.07 ms total for four groups of 64. Grouping helps when you can consume each result immediately. The benchmark discards outputs after readback and excludes concatenation.

In separate Linux processes rendering eight workbench poses, peak resident memory was 565 MiB for groups of 64 and 780 MiB for groups of 256. Each process prepared the cameras once and released each result before reading the next group. These figures include the Python process and driver mappings. GPU memory usage is separate.

```sh
python examples/multiview.py --name workbench --views 256 --chunk 64
python examples/multiview.py --name workbench --views 256 --chunk 64 --profile --steps 8
python examples/multiview.py --views 256
python examples/multiview.py --views 32 --width 320 --height 240
```

### Independent worlds on CUDA

Measured on one RTX A6000 with Vulkan, Linux, Python 3.12 and PyTorch 2.7.1 with CUDA 12.6. Each row covers 256 worlds at 320 × 240, with three warm-ups and 20 timed steps. Timings include CPU pose updates, rendering, device copies, tensor unpacking and CUDA synchronization. They exclude simulation, initialization and policy inference. Workbench worlds share static geometry and use staggered poses from the same 51-sample recording. Rates count observations, with one per world per step.

| Scene | Quality | Output | Observations/s | Median / p95 per 256 |
| --- | --- | --- | ---: | ---: |
| Ball and stage | Training | RGB | 39,497 | 6.46 / 6.59 ms |
| Ball and stage | Training | All | 13,680 | 18.18 / 24.41 ms |
| Ball and stage | Studio | RGB | 22,925 | 10.92 / 12.22 ms |
| Workbench | Training | RGB | 10,511 | 24.38 / 24.85 ms |
| Workbench | Training | All | 7,744 | 32.61 / 34.89 ms |
| Workbench | Studio | RGB | 7,832 | 32.42 / 33.48 ms |
| Workbench | Studio | All | 6,162 | 41.38 / 42.75 ms |

```sh
python examples/worlds.py --cuda
python examples/worlds.py --cuda --scene workbench
python examples/worlds.py --cuda --scene workbench --all
python examples/worlds.py --cuda --scene workbench --quality studio
```

## Development

From the checkout with a recent Rust toolchain and Python virtual environment, run the local checks below. The renderer tests need a graphics adapter. The window test uses SDL's dummy display. Physics comparisons run when RoboPhysics is installed.

```sh
python -m pip install maturin '.[test,viewer,media]'
maturin develop --release
cargo fmt --check
cargo clippy --release -- -D warnings
python -m pytest -q
maturin build --release --locked
```

[Regenerate the pose recordings](examples/record.py) with `python examples/record.py` and RoboPhysics installed. [Render the mechanism clips](examples/gallery.py) with `python examples/gallery.py` and generate the four-camera clip with `python examples/workbench.py`. Use `maturin develop --release` after native changes.

### Current limits

Each renderer has a fixed resolution. Independent worlds use one camera each per call. CUDA tensor output requires Linux, PyTorch and matching Vulkan and NVIDIA devices. Imported assets use static triangle meshes. Animated geometry can be supplied through dynamic meshes and motion recordings. Skinning, imported animation tracks and native CAD solids are unsupported. Studio renders on the host. Tangent-space normal maps and refractive surfaces require the optional photo backend. The supplied sensor profile is fitted to a single indoor recording. Live sensor accuracy remains unverified.

## Licensing of original work

Original software is available under [Apache-2.0](LICENSE); original
documentation and media are available under [CC BY 4.0](LICENSE-CONTENT).
See [LICENSING.md](LICENSING.md) for scope, existing licenses and third-party
exceptions.

### Calibrated robot sensors

`robographics.sensors.calibrated_camera(calibration)` accepts pixel intrinsics
K, width, height and a camera_to_world_cv transform with axes right, down,
forward. Render at the declared dimensions. For optional synthetic sensor
effects call `SensorEffects(...).apply(frame, calibration, seed=42)` from
the same module on one view. The inverse radial coefficient maps normalized
observed coordinates to ideal coordinates by multiplying by 1 + k₁r².
Nearest sampling keeps IDs and depth aligned. RGB noise uses byte units,
depth noise uses metres, and dropout is a probability of losing depth.
Record the settings and seed alongside calibration. These are simulated
perturbations without a measured device response.
