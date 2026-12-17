//! Shared sRGB base color and linear roughness/metallic maps.
//! Untextured scenes keep the original vertex layout and shader.

use super::{g, Engine};
use g::util::DeviceExt;
use pyo3::types::PyBytesMethods;
use pyo3::{exceptions::PyValueError, PyResult};

pub type Image<'a> = (u32, u32, pyo3::Bound<'a, pyo3::types::PyBytes>);
pub type Maps<'a> = (Image<'a>, Image<'a>);

pub struct Surfaces {
    pub uv: g::Buffer,
    pub groups: Vec<[g::BindGroup; 2]>,
}

impl Engine {
    fn image(&self, (w, h, data): Image<'_>, srgb: bool) -> PyResult<g::TextureView> {
        let limit = self.device.limits().max_texture_dimension_2d;
        if w == 0
            || h == 0
            || w > limit
            || h > limit
            || (w * h * 4) as usize != data.as_bytes().len()
        {
            return Err(PyValueError::new_err("Invalid RGBA texture dimensions"));
        }
        let texture = self.device.create_texture_with_data(
            &self.queue,
            &g::TextureDescriptor {
                label: Some("surface map"),
                size: g::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                dimension: g::TextureDimension::D2,
                mip_level_count: 1,
                sample_count: 1,
                format: if srgb {
                    g::TextureFormat::Rgba8UnormSrgb
                } else {
                    g::TextureFormat::Rgba8Unorm
                },
                usage: g::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            g::util::TextureDataOrder::LayerMajor,
            data.as_bytes(),
        );
        Ok(texture.create_view(&Default::default()))
    }

    pub fn surfaces(
        &self,
        uv: &[u8],
        maps: Vec<Maps<'_>>,
        color: &g::RenderPipeline,
        shadow: &g::RenderPipeline,
    ) -> PyResult<Surfaces> {
        let uv = self
            .device
            .create_buffer_init(&g::util::BufferInitDescriptor {
                label: Some("texture coordinates"),
                contents: uv,
                usage: g::BufferUsages::VERTEX,
            });
        let sampler = self.device.create_sampler(&g::SamplerDescriptor {
            mag_filter: g::FilterMode::Linear,
            min_filter: g::FilterMode::Linear,
            address_mode_u: g::AddressMode::Repeat,
            address_mode_v: g::AddressMode::Repeat,
            ..Default::default()
        });
        let mut groups = Vec::new();
        for (base, params) in maps {
            let base = self.image(base, true)?;
            let params = self.image(params, false)?;
            let entries = [
                g::BindGroupEntry {
                    binding: 0,
                    resource: g::BindingResource::TextureView(&base),
                },
                g::BindGroupEntry {
                    binding: 1,
                    resource: g::BindingResource::Sampler(&sampler),
                },
                g::BindGroupEntry {
                    binding: 2,
                    resource: g::BindingResource::TextureView(&params),
                },
            ];
            let group = |pipeline: &g::RenderPipeline, n| {
                self.device.create_bind_group(&g::BindGroupDescriptor {
                    label: Some("material"),
                    layout: &pipeline.get_bind_group_layout(1),
                    entries: &entries[..n],
                })
            };
            groups.push([group(color, 3), group(shadow, 2)]);
        }
        Ok(Surfaces { uv, groups })
    }
}
