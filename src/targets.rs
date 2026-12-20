//! Reusable attachment arrays and plane-major staging storage for one submission.
use super::OUTPUTS;
use wgpu as g;

pub const MAX_VIEWS: u32 = 256;
pub const UNIFORM_SIZE: u64 = 240;
pub const UNIFORM_STRIDE: u64 = 256;

pub struct Targets {
    pub textures: [g::Texture; 4],
    pub views: Vec<[g::TextureView; 4]>,
    pub staging: g::Buffer,
    pub pitch: u32,
    pub extent: g::Extent3d,
}

pub fn stride(width: u32) -> u32 {
    (width * 4).next_multiple_of(g::COPY_BYTES_PER_ROW_ALIGNMENT)
}

pub fn limit(width: u32, height: u32) -> u32 {
    // At the maximum supported resolution even a single capture needs 256 MiB.
    let per_view = u64::from(stride(width)) * u64::from(height) * 4;
    ((128 * 1024 * 1024 / per_view) as u32).clamp(1, MAX_VIEWS)
}

impl Targets {
    pub fn new(device: &g::Device, extent: g::Extent3d) -> Self {
        let textures = OUTPUTS.map(|format| {
            device.create_texture(&g::TextureDescriptor {
                label: Some("camera layers"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: g::TextureDimension::D2,
                format,
                usage: g::TextureUsages::RENDER_ATTACHMENT | g::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        });
        let views = (0..extent.depth_or_array_layers)
            .map(|layer| {
                textures.each_ref().map(|texture| {
                    texture.create_view(&g::TextureViewDescriptor {
                        dimension: Some(g::TextureViewDimension::D2),
                        base_array_layer: layer,
                        array_layer_count: Some(1),
                        ..Default::default()
                    })
                })
            })
            .collect();
        let pitch = stride(extent.width);
        let staging = device.create_buffer(&g::BufferDescriptor {
            label: Some("camera readback"),
            size: u64::from(pitch)
                * u64::from(extent.height)
                * u64::from(extent.depth_or_array_layers)
                * 4,
            usage: g::BufferUsages::MAP_READ | g::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            textures,
            views,
            staging,
            pitch,
            extent,
        }
    }

    pub fn copy(&self, cmd: &mut g::CommandEncoder, count: u32, planes: usize) -> u64 {
        // Only copy active layers. Buffers can be larger after a previous batch.
        let size = g::Extent3d {
            depth_or_array_layers: count,
            ..self.extent
        };
        let plane = u64::from(self.pitch) * u64::from(size.height) * u64::from(count);
        for (i, texture) in self.textures.iter().take(planes).enumerate() {
            cmd.copy_texture_to_buffer(
                texture.as_image_copy(),
                g::TexelCopyBufferInfo {
                    buffer: &self.staging,
                    layout: g::TexelCopyBufferLayout {
                        offset: i as u64 * plane,
                        bytes_per_row: Some(self.pitch),
                        rows_per_image: Some(size.height),
                    },
                },
                size,
            );
        }
        plane
    }
}
