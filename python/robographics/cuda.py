"""Optional, synchronous Vulkan to PyTorch CUDA transfer with device-owned outputs."""

import ctypes as ct
import os
import uuid
import weakref
from typing import NamedTuple

try:
    import torch
except ImportError as exc:
    raise ImportError("Install a CUDA build of PyTorch to use device='cuda'") from exc


class TensorFrame(NamedTuple):
    rgb: torch.Tensor
    depth: torch.Tensor
    instance: torch.Tensor
    normal: torch.Tensor


# CUDA driver ABI. The handle union includes two pointer-sized Win32 fields,
# even on Linux where only the first int (OPAQUE_FD) is used.
class _Handle(ct.Union):
    _fields_ = [("fd", ct.c_int), ("win32", ct.c_void_p * 2)]


class _Import(ct.Structure):
    _fields_ = [
        ("type", ct.c_int),
        ("handle", _Handle),
        ("size", ct.c_uint64),
        ("flags", ct.c_uint),
        ("reserved", ct.c_uint * 16),
    ]


class _Mapping(ct.Structure):
    _fields_ = [
        ("offset", ct.c_uint64),
        ("size", ct.c_uint64),
        ("flags", ct.c_uint),
        ("reserved", ct.c_uint * 16),
    ]


def _check(status):
    if status:
        raise RuntimeError(f"CUDA external memory operation failed with driver error {status}")


def _release(driver, index, pointer, external, owner):
    # Keep the Vulkan allocation (owner) alive until CUDA has released its import.
    with torch.cuda.device(index):
        driver.cuMemFree_v2(pointer)
        driver.cuDestroyExternalMemory(external)


class CudaOutput:
    def __init__(self, engine, width, height):
        self.width, self.height = width, height
        self._source = None
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch cannot access CUDA")
        self.index = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(self.index)
        device_id = uuid.UUID(str(props.uuid)).bytes
        self.driver = driver = ct.CDLL("libcuda.so.1")
        driver.cuImportExternalMemory.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(_Import)]
        driver.cuExternalMemoryGetMappedBuffer.argtypes = [
            ct.POINTER(ct.c_uint64),
            ct.c_void_p,
            ct.POINTER(_Mapping),
        ]
        driver.cuMemcpyDtoDAsync_v2.argtypes = [ct.c_uint64, ct.c_uint64, ct.c_size_t, ct.c_void_p]
        driver.cuMemFree_v2.argtypes = [ct.c_uint64]
        driver.cuDestroyExternalMemory.argtypes = [ct.c_void_p]
        # Initialize the current primary context before calling the driver directly.
        torch.empty(1, device=self.index)
        external = ct.c_void_p()
        self.pointer = ct.c_uint64()
        fd, self.capacity, vk_id = engine.export_cuda()
        try:
            if bytes(vk_id) != device_id:
                raise RuntimeError("Vulkan and the current CUDA device must select the same GPU")
            desc = _Import(type=1, handle=_Handle(fd=fd), size=self.capacity, flags=1)
            _check(driver.cuImportExternalMemory(ct.byref(external), ct.byref(desc)))
        except BaseException:
            os.close(fd)
            raise
        # On success CUDA owns the file descriptor.
        try:
            mapping = _Mapping(size=self.capacity)
            _check(
                driver.cuExternalMemoryGetMappedBuffer(
                    ct.byref(self.pointer), external, ct.byref(mapping)
                )
            )
        except BaseException:
            driver.cuDestroyExternalMemory(external)
            raise
        weakref.finalize(self, _release, driver, self.index, self.pointer, external, engine)

    @torch.no_grad()
    def prepare(self, worlds, transforms):
        if (
            not isinstance(transforms, torch.Tensor)
            or transforms.device.index != self.index
            or transforms.shape != (len(worlds._poses), 4, 4)
            or not transforms.is_floating_point()
        ):
            raise ValueError("Expected CUDA poses (placements,4,4) on the renderer device")
        with torch.cuda.device(self.index):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Capture must run outside CUDA graphs")
            if self._source is not worlds:
                self._packed = torch.empty(
                    worlds._rows.shape, device=self.index, dtype=torch.float32
                )
                self._packed[:, 16:].copy_(torch.from_numpy(worlds._rows[:, 16:]))
                self._source = worlds
            self._packed[:, :16].view(-1, 4, 4).copy_(transforms.transpose(1, 2))
            if not torch.isfinite(self._packed).all():
                raise ValueError("Nonfinite CUDA pose")

    def upload(self, lo, hi):
        with torch.cuda.device(self.index):
            rows = self._packed[lo:hi]
            if rows.nbytes > self.capacity:
                raise ValueError("Reduce world count or use fewer mesh placements")
            stream = torch.cuda.current_stream()
            _check(
                self.driver.cuMemcpyDtoDAsync_v2(
                    self.pointer, rows.data_ptr(), rows.nbytes, stream.cuda_stream
                )
            )
            stream.synchronize()

    def allocate(self, count, full):
        shape = (count, self.height, self.width)
        rgb = torch.empty((*shape, 3), dtype=torch.uint8, device=self.index)
        if not full:
            return rgb
        return TensorFrame(
            rgb,
            torch.empty(shape, dtype=torch.float32, device=self.index),
            torch.empty(shape, dtype=torch.uint32, device=self.index),
            torch.empty((*shape, 3), dtype=torch.float32, device=self.index),
        )

    def copy(self, output, start, stop, full):
        # Vulkan has fenced this transfer. Copy into PyTorch-owned storage so
        # retained tensors are independent of subsequent renders and engine lifetime.
        with torch.cuda.device(self.index):
            stream = torch.cuda.current_stream()
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Synchronous Vulkan interop cannot run inside a CUDA graph")
            raw = torch.empty(
                (4 if full else 1, stop - start, self.height, self.width, 4),
                dtype=torch.uint8,
                device=self.index,
            )
            if raw.nbytes > self.capacity:
                raise RuntimeError("CUDA transfer exceeds the Vulkan allocation")
            _check(
                self.driver.cuMemcpyDtoDAsync_v2(
                    raw.data_ptr(), self.pointer, raw.nbytes, stream.cuda_stream
                )
            )
            stream.synchronize()
            rgb = output.rgb if full else output
            rgb[start:stop].copy_(raw[0, ..., :3])
            if full:
                output.depth[start:stop].copy_(raw[1].view(torch.float32).squeeze(-1))
                output.instance[start:stop].copy_(raw[2].view(torch.uint32).squeeze(-1))
                normals = output.normal[start:stop]
                normals.copy_(raw[3, ..., :3])
                normals.mul_(2).sub_(raw[3, ..., 3:]).mul_(1 / 255)
