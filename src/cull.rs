//! Conservative GPU visibility and screen-space level of detail.
use super::{g, Draw};
use g::util::DeviceExt;
use pyo3::{exceptions::PyValueError, PyResult};

pub struct Culling {
    pub pipeline: g::ComputePipeline,
    pub(super) bounds: g::Buffer,
    pub commands: g::Buffer,
    group: g::BindGroup,
    pub starts: Vec<u32>,
}

pub fn limits(vertices: &[u8]) -> [f32; 8] {
    let mut bounds = [f32::INFINITY; 8];
    bounds[4..].fill(f32::NEG_INFINITY);
    for vertex in vertices.as_chunks::<24>().0 {
        for (j, bytes) in vertex[..12].as_chunks::<4>().0.iter().enumerate() {
            let p = f32::from_le_bytes(*bytes);
            bounds[j] = bounds[j].min(p);
            bounds[4 + j] = bounds[4 + j].max(p);
        }
    }
    bounds[3] = 0.;
    bounds[7] = 0.;
    bounds
}

fn bind(
    device: &g::Device,
    pipeline: &g::ComputePipeline,
    buffers: [&g::Buffer; 4],
) -> g::BindGroup {
    let entries: Vec<_> = buffers
        .iter()
        .enumerate()
        .map(|(i, b)| g::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&g::BindGroupDescriptor {
        label: Some("visibility"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

fn buffer(device: &g::Device, n: u64) -> g::Buffer {
    device.create_buffer(&g::BufferDescriptor {
        label: Some("indirect commands"),
        size: 16 * n,
        usage: g::BufferUsages::INDIRECT | g::BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

impl Culling {
    pub fn new(
        device: &g::Device,
        camera: &g::Buffer,
        instances: &g::Buffer,
        draws: &[Vec<Draw>],
        bounds: &std::collections::HashMap<u32, ([f32; 8], u32)>,
    ) -> PyResult<Self> {
        if instances.size() > u64::from(device.limits().max_storage_buffer_binding_size) {
            return Err(PyValueError::new_err(
                "Culling instance storage limit exceeded",
            ));
        }
        let mut data = Vec::new();
        for (vertices, range, _) in draws.iter().flatten() {
            let (limits, extra) = bounds[&vertices.start];
            let mut record = Vec::new();
            for x in limits {
                record.extend(x.to_le_bytes());
            }
            for x in [
                vertices.start,
                vertices.end - vertices.start,
                vertices.end,
                extra,
            ] {
                record.extend(x.to_le_bytes());
            }
            for _ in range.clone() {
                data.extend(&record);
            }
        }
        let bounds = device.create_buffer_init(&g::util::BufferInitDescriptor {
            label: Some("local bounds"),
            contents: &data,
            usage: g::BufferUsages::STORAGE | g::BufferUsages::COPY_DST,
        });
        let pipeline = device.create_compute_pipeline(&g::ComputePipelineDescriptor {
            label: Some("visibility"),
            layout: None,
            module: &device.create_shader_module(g::include_wgsl!("cull.wgsl")),
            entry_point: Some("cull"),
            compilation_options: Default::default(),
            cache: None,
        });
        let commands = buffer(device, 1);
        let group = bind(device, &pipeline, [camera, instances, &bounds, &commands]);
        Ok(Self {
            pipeline,
            bounds,
            commands,
            group,
            starts: Vec::new(),
        })
    }

    pub fn encode(
        &mut self,
        device: &g::Device,
        cmd: &mut g::CommandEncoder,
        camera: &g::Buffer,
        instances: &g::Buffer,
        spans: &[(usize, usize)],
        raw: &mut [u8],
    ) -> PyResult<()> {
        self.starts.clear();
        let mut total = 0usize;
        let mut peak = 0;
        for (&(start, count), row) in spans.iter().zip(raw.as_chunks_mut::<256>().0) {
            if count > 65535 * 64
                || (total + count) * 16 > device.limits().max_storage_buffer_binding_size as usize
            {
                return Err(PyValueError::new_err(
                    "Too many draws. Reduce the submission size",
                ));
            }
            self.starts.push(total as u32);
            for (j, x) in [total, start, count].into_iter().enumerate() {
                let pos = (59 + j) * 4;
                row[pos..pos + 4].copy_from_slice(&(x as f32).to_le_bytes());
            }
            total += count;
            peak = peak.max(count);
        }
        if self.commands.size() < 16 * total as u64 {
            self.commands = buffer(device, total as u64);
            self.group = bind(
                device,
                &self.pipeline,
                [camera, instances, &self.bounds, &self.commands],
            );
        }
        let mut pass = cmd.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(peak.div_ceil(64) as u32, spans.len() as u32, 1);
        Ok(())
    }
}
