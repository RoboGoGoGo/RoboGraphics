//! Linux Vulkan -> CUDA handoff. Only the optional tensor path uses raw Vulkan.
//! Textures stay owned by wgpu. A dedicated exportable allocation backs one
//! transfer buffer, reused after the CUDA consumer has finished its device copy.
use super::{g, Targets};
use ash::{khr, vk};
use pyo3::{exceptions::PyRuntimeError, PyResult};
use wgpu::hal::api::Vulkan;

fn err(e: impl std::fmt::Display) -> pyo3::PyErr {
    PyRuntimeError::new_err(format!("Vulkan CUDA interop: {e}"))
}

pub fn open(
    adapter: &g::Adapter,
    desc: &g::DeviceDescriptor<'_>,
) -> PyResult<(g::Device, g::Queue)> {
    // SAFETY: use the same adapter, features, queue and required extensions
    // as the normal wgpu-hal device, adding external_memory_fd.
    unsafe {
        let hal = adapter.as_hal::<Vulkan, _, _>(|adapter| {
            let a = adapter.ok_or_else(|| err("expected Vulkan"))?;
            let mut extensions = a.required_device_extensions(desc.required_features);
            if !extensions.contains(&khr::external_memory_fd::NAME) {
                extensions.push(khr::external_memory_fd::NAME);
            }
            let mut features = a.physical_device_features(&extensions, desc.required_features);
            let names = extensions
                .iter()
                .map(|name| name.as_ptr())
                .collect::<Vec<_>>();
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(0)
                .queue_priorities(&[1.])];
            let create = features.add_to_device_create(
                vk::DeviceCreateInfo::default()
                    .queue_create_infos(&queues)
                    .enabled_extension_names(&names),
            );
            let raw = a
                .shared_instance()
                .raw_instance()
                .create_device(a.raw_physical_device(), &create, None)
                .map_err(err)?;
            a.device_from_raw(
                raw,
                None,
                &extensions,
                desc.required_features,
                &desc.memory_hints,
                0,
                0,
            )
            .map_err(err)
        })?;
        adapter
            .create_device_from_hal::<Vulkan>(hal, desc, None)
            .map_err(err)
    }
}

const FD: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;

pub struct Exchange {
    // The wgpu handle keeps the borrowed ash dispatch table and device alive.
    device: g::Device,
    source: Option<g::Buffer>,
    capacity: u64,
    raw: ash::Device,
    external: khr::external_memory_fd::Device,
    queue: u32,
    buffer: vk::Buffer,
    allocation: vk::DeviceMemory,
    uuid: [u8; 16],
    size: u64,
    released: bool,
}

impl Exchange {
    pub fn new(device: &g::Device, queue: &g::Queue, bytes: u64) -> PyResult<Self> {
        // SAFETY: all resources belong to this logical device. The partially
        // constructed owner cleans up on every error path.
        unsafe {
            let mut exchange = device.as_hal::<Vulkan, _, _>(|d| {
                let d = d.ok_or_else(|| err("expected Vulkan"))?;
                let inst = d.shared_instance().raw_instance();
                let physical = d.raw_physical_device();
                let raw = d.raw_device();
                let mut id = vk::PhysicalDeviceIDProperties::default();
                inst.get_physical_device_properties2(
                    physical,
                    &mut vk::PhysicalDeviceProperties2::default().push_next(&mut id),
                );
                let mut support = vk::ExternalBufferProperties::default();
                inst.get_physical_device_external_buffer_properties(
                    physical,
                    &vk::PhysicalDeviceExternalBufferInfo::default()
                        .usage(
                            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
                        )
                        .handle_type(FD),
                    &mut support,
                );
                if !support
                    .external_memory_properties
                    .external_memory_features
                    .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
                {
                    return Err(err("driver cannot export device memory"));
                }
                let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(FD);
                let buf = raw
                    .create_buffer(
                        &vk::BufferCreateInfo::default()
                            .size(bytes)
                            .usage(
                                vk::BufferUsageFlags::TRANSFER_DST
                                    | vk::BufferUsageFlags::TRANSFER_SRC,
                            )
                            .push_next(&mut external),
                        None,
                    )
                    .map_err(err)?;
                let req = raw.get_buffer_memory_requirements(buf);
                let mut result = Self {
                    device: device.clone(),
                    source: None,
                    capacity: bytes,
                    raw: raw.clone(),
                    external: khr::external_memory_fd::Device::new(inst, raw),
                    queue: d.queue_family_index(),
                    buffer: buf,
                    allocation: vk::DeviceMemory::null(),
                    uuid: id.device_uuid,
                    size: req.size,
                    released: false,
                };
                let types = inst.get_physical_device_memory_properties(physical);
                let index = types
                    .memory_types_as_slice()
                    .iter()
                    .enumerate()
                    .position(|(i, t)| {
                        (req.memory_type_bits & (1 << i)) != 0
                            && t.property_flags
                                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    })
                    .ok_or_else(|| err("no device-local memory"))?;
                let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buf);
                let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(FD);
                let info = vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(index as u32)
                    .push_next(&mut dedicated)
                    .push_next(&mut export);
                result.allocation = raw.allocate_memory(&info, None).map_err(err)?;
                raw.bind_buffer_memory(buf, result.allocation, 0)
                    .map_err(err)?;
                Ok::<_, pyo3::PyErr>(result)
            })?;
            // Initialize every byte before exposing the buffer to either API.
            // Release ownership to CUDA for the first optional pose upload.
            let mut cmd = device.create_command_encoder(&Default::default());
            cmd.as_hal_mut::<Vulkan, _, _>(|encoder| {
                let c = encoder.unwrap().raw_handle();
                exchange
                    .raw
                    .cmd_fill_buffer(c, exchange.buffer, 0, bytes, 0);
                let barrier = vk::BufferMemoryBarrier::default()
                    .buffer(exchange.buffer)
                    .size(vk::WHOLE_SIZE)
                    .src_queue_family_index(exchange.queue)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE);
                exchange.raw.cmd_pipeline_barrier(
                    c,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[barrier],
                    &[],
                );
            });
            queue.submit([cmd.finish()]);
            device.poll(g::Maintain::Wait);
            exchange.released = true;
            // SAFETY: this buffer was created and initialized above on the same
            // device with transfer source and destination usage. wgpu now owns
            // the buffer. Exchange still owns and frees the dedicated memory.
            let handle = g::hal::vulkan::Device::buffer_from_raw(exchange.buffer);
            exchange.source = Some(device.create_buffer_from_hal::<Vulkan>(
                handle,
                &g::BufferDescriptor {
                    label: Some("CUDA pose upload"),
                    size: bytes,
                    usage: g::BufferUsages::COPY_SRC | g::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            ));
            Ok(exchange)
        }
    }

    pub fn poses(
        &mut self,
        cmd: &mut g::CommandEncoder,
        dst: &g::Buffer,
        offset: u64,
        bytes: u64,
    ) -> PyResult<()> {
        if !self.released || bytes > self.capacity {
            return Err(err("Reduce the pose batch size"));
        }
        // SAFETY: CUDA finished writing before this call. Take ownership for
        // the copy. The frame transfer below releases this allocation again.
        unsafe {
            cmd.as_hal_mut::<Vulkan, _, _>(|encoder| {
                let c = encoder.unwrap().raw_handle();
                let acquire = vk::BufferMemoryBarrier::default()
                    .buffer(self.buffer)
                    .size(vk::WHOLE_SIZE)
                    .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                    .dst_queue_family_index(self.queue)
                    .dst_access_mask(
                        vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
                    );
                self.raw.cmd_pipeline_barrier(
                    c,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[acquire],
                    &[],
                );
            });
        }
        cmd.copy_buffer_to_buffer(self.source.as_ref().unwrap(), 0, dst, offset, bytes);
        self.released = false;
        Ok(())
    }

    pub fn export(&self) -> PyResult<(i32, u64, Vec<u8>)> {
        // SAFETY: OPAQUE_FD is enabled at allocation. The recipient owns fd.
        let fd = unsafe {
            self.external.get_memory_fd(
                &vk::MemoryGetFdInfoKHR::default()
                    .memory(self.allocation)
                    .handle_type(FD),
            )
        }
        .map_err(err)?;
        Ok((fd, self.size, self.uuid.to_vec()))
    }

    pub fn copy(
        &mut self,
        cmd: &mut g::CommandEncoder,
        targets: &Targets,
        count: u32,
        planes: usize,
    ) {
        let extent = vk::Extent3D {
            width: targets.extent.width,
            height: targets.extent.height,
            depth: 1,
        };
        let plane = u64::from(count) * u64::from(extent.width) * u64::from(extent.height) * 4;
        assert!(plane * planes as u64 <= self.size);
        let layers = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(count);
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(count);
        let mut before = Vec::new();
        let mut after = Vec::new();
        // SAFETY: just-rendered color layers in this encoder have COLOR_TARGET
        // usage. Restore the exact layout before returning control to wgpu.
        // Handles never escape the submission or outlive their owners.
        unsafe {
            for texture in &targets.textures[..planes] {
                let image = texture.as_hal::<Vulkan, _, _>(|t| t.unwrap().raw_handle());
                let barrier = vk::ImageMemoryBarrier::default()
                    .image(image)
                    .subresource_range(range)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
                before.push(
                    barrier
                        .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
                );
                after.push(
                    barrier
                        .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE),
                );
            }
            cmd.as_hal_mut::<Vulkan, _, _>(|encoder| {
                let c = encoder.unwrap().raw_handle();
                let barrier = vk::BufferMemoryBarrier::default()
                    .buffer(self.buffer)
                    .size(vk::WHOLE_SIZE);
                let acquire = [barrier
                    .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                    .dst_queue_family_index(self.queue)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
                let release = [barrier
                    .src_queue_family_index(self.queue)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
                let all = vk::PipelineStageFlags::ALL_COMMANDS;
                let transfer = vk::PipelineStageFlags::TRANSFER;
                self.raw.cmd_pipeline_barrier(
                    c,
                    all,
                    transfer,
                    vk::DependencyFlags::empty(),
                    &[],
                    if self.released { &acquire } else { &[] },
                    &before,
                );
                for (i, src) in before.iter().enumerate() {
                    let region = vk::BufferImageCopy::default()
                        .buffer_offset(plane * i as u64)
                        .image_extent(extent)
                        .image_subresource(layers);
                    self.raw.cmd_copy_image_to_buffer(
                        c,
                        src.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        self.buffer,
                        &[region],
                    );
                }
                self.raw.cmd_pipeline_barrier(
                    c,
                    transfer,
                    all,
                    vk::DependencyFlags::empty(),
                    &[],
                    &release,
                    &after,
                );
            });
        }
        self.released = true;
    }
}

impl Drop for Exchange {
    fn drop(&mut self) {
        // SAFETY: wait for wgpu to release its handle before freeing memory.
        // A partially constructed exchange still owns the raw buffer.
        unsafe {
            if let Some(source) = self.source.take() {
                source.destroy();
                drop(source);
                self.device.poll(g::Maintain::Wait);
            } else {
                self.raw.destroy_buffer(self.buffer, None);
            }
            self.raw.free_memory(self.allocation, None);
        }
    }
}
