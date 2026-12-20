//! Persistent headless renderer. Positions and normals are local to each mesh.
//! Instances carry rigid transforms, reflectance, surface parameters and object IDs.
mod correspondence;
mod cull;
#[cfg(target_os = "linux")]
mod interop;
mod surfaces;
mod targets;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::sync::mpsc;
use std::time::Instant;
use targets::{Targets, MAX_VIEWS, UNIFORM_SIZE, UNIFORM_STRIDE};
use wgpu::{self as g, util::DeviceExt};

const ATTR: [g::VertexAttribute; 2] = g::vertex_attr_array![0=>Float32x3,1=>Float32x3];
const INST: [g::VertexAttribute; 6] = g::vertex_attr_array![
  2=>Float32x4,3=>Float32x4,4=>Float32x4,5=>Float32x4,6=>Float32x4,7=>Float32x4];
const OUTPUTS: [g::TextureFormat; 4] = [
    g::TextureFormat::Rgba8Unorm,
    g::TextureFormat::R32Float,
    g::TextureFormat::R32Uint,
    g::TextureFormat::Rgba8Unorm,
];
const DEPTH: g::TextureFormat = g::TextureFormat::Depth32Float;

type Planes<'py> = (
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
);

type Draw = (std::ops::Range<u32>, std::ops::Range<u32>, usize);

struct Model {
    vertices: g::Buffer,
    meshes: Vec<(std::ops::Range<u32>, usize)>,
    instances: g::Buffer,
    draws: Vec<Vec<Draw>>,
    offsets: Vec<usize>,
    surfaces: Option<surfaces::Surfaces>,
    culling: Option<cull::Culling>,
}

#[pyclass]
struct Engine {
    #[pyo3(get)]
    adapter: String,
    #[pyo3(get, set)]
    profile: bool,
    #[pyo3(get)]
    stages_ms: Option<(f64, f64, f64)>,
    device: g::Device,
    queue: g::Queue,
    camera: g::Buffer,
    shader: g::ShaderModule,
    shadow: g::RenderPipeline,
    color: g::RenderPipeline,
    shadow_bind: Vec<g::BindGroup>,
    training: bool,
    color_bind: Vec<g::BindGroup>,
    sampler: g::Sampler,
    light_depth: g::TextureView,
    depth: g::TextureView,
    targets: Targets,
    #[pyo3(get)]
    max_batch_size: u32,
    model: Option<Model>,
    #[cfg(target_os = "linux")]
    exchange: Option<interop::Exchange>,
}

fn pipeline(
    device: &g::Device,
    code: &g::ShaderModule,
    shadow: bool,
    textured: bool,
) -> g::RenderPipeline {
    let targets = OUTPUTS.map(|format| {
        Some(g::ColorTargetState {
            format,
            blend: None,
            write_mask: g::ColorWrites::ALL,
        })
    });
    device.create_render_pipeline(&g::RenderPipelineDescriptor {
        label: Some(if shadow { "shadow map" } else { "camera" }),
        layout: None,
        vertex: g::VertexState {
            module: code,
            entry_point: Some(match (shadow, textured) {
                (true, true) => "mask_vertex",
                (true, false) => "light_vertex",
                (false, true) => "textured_vertex",
                (false, false) => "vertex",
            }),
            buffers: &[
                g::VertexBufferLayout {
                    array_stride: 24,
                    step_mode: g::VertexStepMode::Vertex,
                    attributes: &ATTR,
                },
                g::VertexBufferLayout {
                    array_stride: 96,
                    step_mode: g::VertexStepMode::Instance,
                    attributes: &INST,
                },
                g::VertexBufferLayout {
                    array_stride: 8,
                    step_mode: g::VertexStepMode::Vertex,
                    attributes: &g::vertex_attr_array![8=>Float32x2],
                },
            ][..if textured { 3 } else { 2 }],
            compilation_options: Default::default(),
        },
        primitive: Default::default(),
        depth_stencil: Some(g::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: true,
            depth_compare: g::CompareFunction::Less,
            stencil: Default::default(),
            bias: if shadow {
                g::DepthBiasState {
                    constant: 2,
                    slope_scale: 1.5,
                    clamp: 0.0,
                }
            } else {
                Default::default()
            },
        }),
        multisample: Default::default(),
        fragment: {
            Some(g::FragmentState {
                module: code,
                entry_point: Some(if shadow && !textured {
                    "light_fragment"
                } else if shadow {
                    "mask_fragment"
                } else if textured {
                    "textured_fragment"
                } else {
                    "fragment"
                }),
                targets: if shadow { &[] } else { &targets },
                compilation_options: Default::default(),
            })
        },
        multiview: None,
        cache: None,
    })
}

fn camera_binding(buffer: &g::Buffer, layer: u32) -> g::BindGroupEntry<'_> {
    g::BindGroupEntry {
        binding: 0,
        resource: g::BindingResource::Buffer(g::BufferBinding {
            buffer,
            offset: u64::from(layer) * UNIFORM_STRIDE,
            size: g::BufferSize::new(UNIFORM_SIZE),
        }),
    }
}

impl Engine {
    fn reserve(&mut self, count: u32) {
        if count > self.targets.extent.depth_or_array_layers {
            self.targets = Targets::new(
                &self.device,
                g::Extent3d {
                    depth_or_array_layers: count,
                    ..self.targets.extent
                },
            );
        }
        if self.color_bind.len() >= count as usize {
            return;
        }
        let layout = self.color.get_bind_group_layout(0);
        for layer in self.color_bind.len() as u32..count {
            self.shadow_bind
                .push(self.device.create_bind_group(&g::BindGroupDescriptor {
                    label: Some("world shadow"),
                    layout: &self.shadow.get_bind_group_layout(0),
                    entries: &[camera_binding(&self.camera, layer)],
                }));
            self.color_bind
                .push(self.device.create_bind_group(&g::BindGroupDescriptor {
                    label: Some("camera"),
                    layout: &layout,
                    entries: &[
                        camera_binding(&self.camera, layer),
                        g::BindGroupEntry {
                            binding: 1,
                            resource: g::BindingResource::TextureView(&self.light_depth),
                        },
                        g::BindGroupEntry {
                            binding: 2,
                            resource: g::BindingResource::Sampler(&self.sampler),
                        },
                    ],
                }));
        }
    }
}

#[pymethods]
impl Engine {
    #[new]
    fn new(
        width: u32,
        height: u32,
        shadow_size: u32,
        training: bool,
        cuda: bool,
        culling: bool,
    ) -> PyResult<Self> {
        if width == 0
            || height == 0
            || width > 4096
            || height > 4096
            || !(64..=4096).contains(&shadow_size)
        {
            return Err(PyValueError::new_err(
                "Expected dimensions in 1..4096 and shadow size in 64..4096",
            ));
        }
        let instance = g::Instance::new(&g::InstanceDescriptor {
            backends: g::Backends::PRIMARY,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&g::RequestAdapterOptions {
            power_preference: g::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .ok_or_else(|| {
            PyRuntimeError::new_err(
                "No graphics adapter found. Check Vulkan, Metal or DX12 drivers.",
            )
        })?;
        let info = adapter.get_info();
        let features = if culling {
            g::Features::MULTI_DRAW_INDIRECT | g::Features::INDIRECT_FIRST_INSTANCE
        } else {
            g::Features::empty()
        };
        if !adapter.features().contains(features) {
            return Err(PyRuntimeError::new_err(
                "GPU culling needs multi-draw indirect and indirect first instance",
            ));
        }
        let desc = g::DeviceDescriptor {
            required_features: features,
            ..Default::default()
        };
        let (device, queue) = if cuda {
            #[cfg(target_os = "linux")]
            {
                interop::open(&adapter, &desc)?
            }
            #[cfg(not(target_os = "linux"))]
            {
                return Err(PyRuntimeError::new_err("CUDA interop requires Linux"));
            }
        } else {
            pollster::block_on(adapter.request_device(&desc, None))
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        };
        device.push_error_scope(g::ErrorFilter::Validation);
        let code = device.create_shader_module(g::include_wgsl!("render.wgsl"));
        let shadow = pipeline(&device, &code, true, false);
        let color = pipeline(&device, &code, false, false);
        if let Some(err) = pollster::block_on(device.pop_error_scope()) {
            return Err(PyRuntimeError::new_err(err.to_string()));
        }
        let camera = device.create_buffer(&g::BufferDescriptor {
            label: Some("camera and light"),
            size: UNIFORM_STRIDE * u64::from(MAX_VIEWS),
            usage: g::BufferUsages::UNIFORM | g::BufferUsages::COPY_DST | g::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let extent = g::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let surface = |size, format, usage| {
            device.create_texture(&g::TextureDescriptor {
                label: None,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: g::TextureDimension::D2,
                format,
                usage: g::TextureUsages::RENDER_ATTACHMENT | usage,
                view_formats: &[],
            })
        };
        let light_depth = surface(
            g::Extent3d {
                width: shadow_size,
                height: shadow_size,
                ..extent
            },
            DEPTH,
            g::TextureUsages::TEXTURE_BINDING,
        )
        .create_view(&Default::default());
        let depth =
            surface(extent, DEPTH, g::TextureUsages::empty()).create_view(&Default::default());
        let targets = Targets::new(&device, extent);
        let sampler = device.create_sampler(&g::SamplerDescriptor {
            compare: Some(g::CompareFunction::LessEqual),
            mag_filter: g::FilterMode::Linear,
            min_filter: g::FilterMode::Linear,
            ..Default::default()
        });
        #[cfg(target_os = "linux")]
        let exchange = if cuda {
            let size = u64::from(width)
                * u64::from(height)
                * u64::from(targets::limit(width, height))
                * 16;
            Some(interop::Exchange::new(
                &device,
                &queue,
                size.max(32 * 1024 * 1024),
            )?)
        } else {
            None
        };
        Ok(Self {
            #[cfg(target_os = "linux")]
            exchange,
            adapter: format!("{} ({:?})", info.name, info.backend),
            device,
            queue,
            camera,
            shader: code,
            shadow,
            color,
            shadow_bind: Vec::new(),
            training,
            color_bind: Vec::new(),
            sampler,
            light_depth,
            depth,
            targets,
            max_batch_size: targets::limit(width, height),
            model: None,
            profile: false,
            stages_ms: None,
        })
    }

    #[cfg(target_os = "linux")]
    fn export_cuda(&self) -> PyResult<(i32, u64, Vec<u8>)> {
        self.exchange
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CUDA not enabled"))?
            .export()
    }

    /// Mesh ranges are shared across worlds. Each world has its own ordered draws.
    fn upload(
        &mut self,
        vertices: &[u8],
        counts: Vec<(u32, usize, u32)>,
        uv: &[u8],
        maps: Vec<surfaces::Maps<'_>>,
        worlds: Vec<Vec<(usize, u32)>>,
    ) -> PyResult<()> {
        let (mut v, mut i) = (0u32, 0u32);
        let invalid = || PyValueError::new_err("Invalid mesh or instance counts");
        let mut meshes = Vec::new();
        let cull = self
            .device
            .features()
            .contains(g::Features::MULTI_DRAW_INDIRECT);
        let mut bounds = std::collections::HashMap::new();
        for (n, material, extra) in counts {
            if n == 0 || n % 3 != 0 {
                return Err(invalid());
            }
            let end = v.checked_add(n).ok_or_else(invalid)?;
            if material >= maps.len().max(1) {
                return Err(invalid());
            }
            meshes.push((v..end, material));
            let last = end.checked_add(extra).ok_or_else(invalid)?;
            if extra % 3 != 0 || last as usize * 24 > vertices.len() {
                return Err(invalid());
            }
            if cull {
                bounds.insert(
                    v,
                    (
                        cull::limits(&vertices[v as usize * 24..last as usize * 24]),
                        extra,
                    ),
                );
            }
            v = last;
        }
        let mut draws = Vec::new();
        let mut offsets = vec![0];
        for world in worlds {
            if world.is_empty() {
                return Err(invalid());
            }
            let mut ranges = Vec::new();
            for (mesh, n) in world {
                if n == 0 {
                    return Err(invalid());
                }
                let last = i.checked_add(n).ok_or_else(invalid)?;
                let (vertices, material) = meshes.get(mesh).ok_or_else(invalid)?;
                ranges.push((vertices.clone(), i..last, *material));
                i = last;
            }
            draws.push(ranges);
            offsets.push(i as usize * 96);
        }
        let size = u64::from(i) * 96;
        let limit = self.device.limits().max_buffer_size;
        if v == 0
            || i == 0
            || u64::from(v) * 24 != vertices.len() as u64
            || size > limit
            || vertices.len() as u64 > limit
        {
            return Err(invalid());
        }
        let textured = !maps.is_empty();
        if textured && uv.len() != v as usize * 8 {
            return Err(invalid());
        }
        let switch = textured != self.model.as_ref().is_some_and(|m| m.surfaces.is_some());
        let pair = switch.then(|| {
            (
                pipeline(&self.device, &self.shader, false, textured),
                pipeline(&self.device, &self.shader, true, textured),
            )
        });
        let (color, shadow) = pair
            .as_ref()
            .map_or((&self.color, &self.shadow), |(c, s)| (c, s));
        let surfaces = if textured {
            Some(self.surfaces(uv, maps, color, shadow)?)
        } else {
            None
        };
        if let Some((color, shadow)) = pair {
            self.color = color;
            self.shadow = shadow;
            self.shadow_bind.clear();
            self.color_bind.clear();
        }
        let vertices = self
            .device
            .create_buffer_init(&g::util::BufferInitDescriptor {
                label: Some("mesh geometry"),
                contents: vertices,
                usage: g::BufferUsages::VERTEX | g::BufferUsages::COPY_DST,
            });
        let instances = self.device.create_buffer(&g::BufferDescriptor {
            label: Some("instance data"),
            size,
            usage: g::BufferUsages::VERTEX | g::BufferUsages::COPY_DST | g::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let culling = if cull {
            Some(cull::Culling::new(
                &self.device,
                &self.camera,
                &instances,
                &draws,
                &bounds,
            )?)
        } else {
            None
        };
        self.model = Some(Model {
            culling,
            vertices,
            meshes,
            instances,
            draws,
            offsets,
            surfaces,
        });
        Ok(())
    }

    /// Replace only the selected triangle data. The layout and draw order stay fixed.
    fn update_mesh(&self, index: usize, data: &[u8]) -> PyResult<()> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("No scene"))?;
        let (range, _) = model
            .meshes
            .get(index)
            .ok_or_else(|| PyValueError::new_err("Unknown mesh"))?;
        if data.len() != range.len() * 24 {
            return Err(PyValueError::new_err("Mesh size changed"));
        }
        self.queue
            .write_buffer(&model.vertices, u64::from(range.start) * 24, data);
        if let Some(culling) = &model.culling {
            let extent = cull::limits(data)
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>();
            for (mesh, instances, _) in model.draws.iter().flatten() {
                if mesh == range {
                    for i in instances.clone() {
                        self.queue
                            .write_buffer(&culling.bounds, u64::from(i) * 48, &extent);
                    }
                }
            }
        }
        Ok(())
    }

    /// Full initialization or sorted partial updates to resident placement rows.
    fn write_placements(&self, indices: Vec<u32>, rows: &[u8]) -> PyResult<()> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("No scene"))?;
        let size = model.instances.size();
        if indices.is_empty() {
            if rows.len() as u64 != size {
                return Err(PyValueError::new_err("Invalid placement buffer"));
            }
            self.queue.write_buffer(&model.instances, 0, rows);
            return Ok(());
        }
        if rows.len() != indices.len() * 96
            || indices.windows(2).any(|p| p[0] >= p[1])
            || (u64::from(indices[indices.len() - 1]) + 1) * 96 > size
        {
            return Err(PyValueError::new_err("Invalid placement indices"));
        }
        let mut start = 0;
        for end in 1..=indices.len() {
            if end == indices.len() || indices[end] != indices[end - 1] + 1 {
                self.queue.write_buffer(
                    &model.instances,
                    96 * u64::from(indices[start]),
                    &rows[96 * start..96 * end],
                );
                start = end;
            }
        }
        Ok(())
    }

    #[pyo3(signature = (camera, instances, all, first, tensor))]
    fn render<'py>(
        &mut self,
        py: Python<'py>,
        camera: &[u8],
        instances: Option<&[u8]>,
        all: bool,
        first: usize,
        tensor: bool,
    ) -> PyResult<Planes<'py>> {
        let count = camera.len() / UNIFORM_STRIDE as usize;
        if count == 0
            || count > self.max_batch_size as usize
            || camera.len() != count * UNIFORM_STRIDE as usize
        {
            return Err(PyValueError::new_err("Invalid camera batch"));
        }
        self.reserve(count as u32);
        let model = self
            .model
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("Upload a scene first"))?;
        let independent = model.draws.len() > 1;
        let end = first.saturating_add(if independent { count } else { 1 });
        let from_cuda = instances.is_some_and(<[u8]>::is_empty) && tensor;
        if end > model.draws.len()
            || (!from_cuda
                && instances
                    .is_some_and(|data| data.len() != model.offsets[end] - model.offsets[first]))
        {
            return Err(PyValueError::new_err(
                "Unexpected camera or instance buffer size",
            ));
        }
        let start = Instant::now();

        let mut cmd = self.device.create_command_encoder(&Default::default());
        if from_cuda {
            #[cfg(target_os = "linux")]
            self.exchange
                .as_mut()
                .ok_or_else(|| PyRuntimeError::new_err("CUDA not enabled"))?
                .poses(
                    &mut cmd,
                    &model.instances,
                    model.offsets[first] as u64,
                    (model.offsets[end] - model.offsets[first]) as u64,
                )?;
            #[cfg(not(target_os = "linux"))]
            return Err(PyRuntimeError::new_err("CUDA not enabled"));
        } else if let Some(instances) = instances {
            self.queue
                .write_buffer(&model.instances, model.offsets[first] as u64, instances);
        }
        if let Some(cull) = &mut model.culling {
            let spans: Vec<_> = (0..count)
                .map(|layer| {
                    let w = if independent { first + layer } else { 0 };
                    (
                        model.offsets[w] / 96,
                        (model.offsets[w + 1] - model.offsets[w]) / 96,
                    )
                })
                .collect();
            let mut uniforms = camera.to_vec();
            cull.encode(
                &self.device,
                &mut cmd,
                &self.camera,
                &model.instances,
                &spans,
                &mut uniforms,
            )?;
            self.queue.write_buffer(&self.camera, 0, &uniforms);
        } else {
            self.queue.write_buffer(&self.camera, 0, camera);
        }
        // A single scene shares one shadow map across views. Independent
        // worlds overwrite it just before the corresponding color pass.
        for layer in 0..count {
            let world = if independent { first + layer } else { 0 };
            for shadow in [true, false] {
                if shadow && (self.training || (!independent && layer > 0)) {
                    continue;
                }
                let targets = self.targets.views[layer].each_ref().map(|view| {
                    Some(g::RenderPassColorAttachment {
                        view,
                        resolve_target: None,
                        ops: g::Operations {
                            load: g::LoadOp::Clear(g::Color::TRANSPARENT),
                            store: g::StoreOp::Store,
                        },
                    })
                });

                let mut pass = cmd.begin_render_pass(&g::RenderPassDescriptor {
                    label: None,
                    color_attachments: if shadow { &[] } else { &targets },
                    depth_stencil_attachment: Some(g::RenderPassDepthStencilAttachment {
                        view: if shadow {
                            &self.light_depth
                        } else {
                            &self.depth
                        },
                        depth_ops: Some(g::Operations {
                            load: g::LoadOp::Clear(1.0),
                            store: g::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                pass.set_pipeline(if shadow { &self.shadow } else { &self.color });
                pass.set_bind_group(
                    0,
                    if shadow {
                        &self.shadow_bind[layer]
                    } else {
                        &self.color_bind[layer]
                    },
                    &[],
                );
                pass.set_vertex_buffer(0, model.vertices.slice(..));
                pass.set_vertex_buffer(1, model.instances.slice(..));
                if let Some(s) = &model.surfaces {
                    pass.set_vertex_buffer(2, s.uv.slice(..));
                }
                let mut current = None;
                let mut groups = model.draws[world].iter().peekable();
                while let Some((vertices, instances, material)) = groups.next() {
                    if let Some(s) = &model.surfaces {
                        if current != Some(*material) {
                            pass.set_bind_group(1, &s.groups[*material][usize::from(shadow)], &[]);
                            current = Some(*material);
                        }
                    }
                    if let Some(cull) = model.culling.as_ref().filter(|_| !shadow) {
                        let index = cull.starts[layer] + instances.start
                            - (model.offsets[world] / 96) as u32;
                        // Indirect commands already carry vertex ranges. Preserve draw order
                        // while combining adjacent meshes using the same texture bindings.
                        let mut end = instances.end;
                        while let Some((_, span, _)) = groups.next_if(|(_, _, m)| m == material) {
                            end = span.end;
                        }
                        pass.multi_draw_indirect(
                            &cull.commands,
                            16 * u64::from(index),
                            end - instances.start,
                        );
                    } else {
                        pass.draw(vertices.clone(), instances.clone())
                    }
                }
            }
        }
        // Profiling only: a fence separates drawing from the copy to host memory.
        // Production renders submit both passes and the copy together.
        if self.profile {
            self.queue.submit([cmd.finish()]);
            self.device.poll(g::Maintain::Wait);
            cmd = self.device.create_command_encoder(&Default::default());
        }
        let rendered = Instant::now();
        let planes = if all { 4 } else { 1 };
        if tensor {
            #[cfg(target_os = "linux")]
            if let Some(exchange) = self.exchange.as_mut() {
                exchange.copy(&mut cmd, &self.targets, count as u32, planes);
                self.queue.submit([cmd.finish()]);
                let device = &self.device;
                py.allow_threads(move || {
                    device.poll(g::Maintain::Wait);
                });
                let empty = PyBytes::new(py, &[]);
                return Ok((empty.clone(), empty.clone(), empty));
            }
            return Err(PyRuntimeError::new_err("CUDA not enabled"));
        }
        let plane = self.targets.copy(&mut cmd, count as u32, planes);
        self.queue.submit([cmd.finish()]);
        let slice = self.targets.staging.slice(..plane * planes as u64);
        let (send, recv) = mpsc::channel();
        slice.map_async(g::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
        let device = &self.device;
        py.allow_threads(move || {
            device.poll(g::Maintain::Wait);
            recv.recv()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
        })?;
        let mapped = Instant::now();
        // Keep RGB, scalar planes and normals in separate allocations. Consumers
        // retaining just RGB will not retain 20 extra bytes per pixel.
        let data = slice.get_mapped_range();
        let pitch = self.targets.pitch as usize;
        let width = self.targets.extent.width as usize;
        let pixels = width * self.targets.extent.height as usize * count;
        let plane = plane as usize;
        let result = (|| -> PyResult<Planes<'py>> {
            let color = PyBytes::new_with(py, 3 * pixels, |rgb| {
                for (src, dst) in data[..plane]
                    .chunks_exact(pitch)
                    .zip(rgb.chunks_exact_mut(3 * width))
                {
                    for (rgba, pixel) in src
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(dst.as_chunks_mut::<3>().0.iter_mut())
                    {
                        pixel.copy_from_slice(&rgba[..3]);
                    }
                }
                Ok(())
            })?;
            if !all {
                return Ok((color, PyBytes::new(py, &[]), PyBytes::new(py, &[])));
            }
            let scalar = if pitch == width * 4 {
                PyBytes::new(py, &data[plane..3 * plane])
            } else {
                PyBytes::new_with(py, 8 * pixels, |measurements| {
                    for (src, dst) in data[plane..3 * plane]
                        .chunks_exact(pitch)
                        .zip(measurements.chunks_exact_mut(4 * width))
                    {
                        dst.copy_from_slice(&src[..4 * width]);
                    }
                    Ok(())
                })?
            };
            let normals = PyBytes::new_with(py, 12 * pixels, |normals| {
                for (src, dst) in data[3 * plane..]
                    .chunks_exact(pitch)
                    .zip(normals.chunks_exact_mut(12 * width))
                {
                    for (rgba, pixel) in src
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(dst.as_chunks_mut::<12>().0.iter_mut())
                    {
                        // Background has zero alpha, occupied pixels have alpha 255.
                        for (value, axis) in rgba[..3]
                            .iter()
                            .zip(pixel.as_chunks_mut::<4>().0.iter_mut())
                        {
                            let n = (2.0 * f32::from(*value) - f32::from(rgba[3])) * (1.0 / 255.0);
                            axis.copy_from_slice(&n.to_le_bytes());
                        }
                    }
                }
                Ok(())
            })?;
            Ok((color, scalar, normals))
        })();
        drop(data);
        self.targets.staging.unmap();
        self.stages_ms = self.profile.then(|| {
            (
                (rendered - start).as_secs_f64() * 1e3,
                (mapped - rendered).as_secs_f64() * 1e3,
                mapped.elapsed().as_secs_f64() * 1e3,
            )
        });
        result
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(correspondence::track, m)?)?;
    m.add_class::<Engine>()
}
