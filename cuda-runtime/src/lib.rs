//! A small, dependency-free wrapper around the CUDA driver API (`libcuda.so`).
//!
//! Only the calls needed by the rattle-ptx benchmark are exposed: context
//! setup, device allocation and memset, PTX module loading, kernel launch,
//! host/device copies and CUDA-event timing. Every FFI call is checked and a
//! [`CudaError`] carries the driver's own error string.

use std::ffi::{CStr, CString};
use std::fmt;
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::ptr;

pub const CUDA_SUCCESS: CuResult = 0;

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuDeviceptr = u64;

pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUstream = *mut c_void;

#[allow(non_snake_case)]
#[link(name = "cuda")]
extern "C" {
    fn cuInit(flags: c_uint) -> CuResult;
    fn cuDeviceGet(device: *mut CuDevice, ordinal: c_int) -> CuResult;
    fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: CuDevice) -> CuResult;
    fn cuDeviceTotalMem_v2(bytes: *mut usize, dev: CuDevice) -> CuResult;
    fn cuCtxCreate_v2(pctx: *mut CUcontext, flags: c_uint, dev: CuDevice) -> CuResult;
    fn cuCtxDestroy_v2(ctx: CUcontext) -> CuResult;
    fn cuCtxSynchronize() -> CuResult;
    fn cuMemAlloc_v2(dptr: *mut CuDeviceptr, bytesize: usize) -> CuResult;
    fn cuMemFree_v2(dptr: CuDeviceptr) -> CuResult;
    fn cuMemcpyHtoD_v2(dst: CuDeviceptr, src: *const c_void, bytesize: usize) -> CuResult;
    fn cuMemcpyDtoH_v2(dst: *mut c_void, src: CuDeviceptr, bytesize: usize) -> CuResult;
    fn cuMemsetD32_v2(dst: CuDeviceptr, ui: c_uint, n: usize) -> CuResult;
    fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CuResult;
    fn cuModuleUnload(module: CUmodule) -> CuResult;
    fn cuModuleGetFunction(hfunc: *mut CUfunction, hmod: CUmodule, name: *const c_char)
        -> CuResult;
    fn cuLaunchKernel(
        f: CUfunction,
        grid_dim_x: c_uint,
        grid_dim_y: c_uint,
        grid_dim_z: c_uint,
        block_dim_x: c_uint,
        block_dim_y: c_uint,
        block_dim_z: c_uint,
        shared_mem_bytes: c_uint,
        stream: CUstream,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CuResult;
    fn cuEventCreate(event: *mut CUevent, flags: c_uint) -> CuResult;
    fn cuEventRecord(event: CUevent, stream: CUstream) -> CuResult;
    fn cuEventElapsedTime(pms: *mut f32, start: CUevent, end: CUevent) -> CuResult;
    fn cuEventDestroy_v2(event: CUevent) -> CuResult;
    fn cuGetErrorString(error: CuResult, pstr: *mut *const c_char) -> CuResult;
}

/// A CUDA driver error, with the driver's description where available.
#[derive(Debug, Clone)]
pub struct CudaError {
    pub code: CuResult,
    pub context: &'static str,
    pub message: String,
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "CUDA error {} in {}: {}",
            self.code, self.context, self.message
        )
    }
}

impl std::error::Error for CudaError {}

/// Deterministic 64-bit FNV-1a hash of a byte slice.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn check(code: CuResult, context: &'static str) -> Result<(), CudaError> {
    if code == CUDA_SUCCESS {
        return Ok(());
    }
    let mut pstr: *const c_char = ptr::null();
    let mut message = format!("driver returned code {code}");
    unsafe {
        if cuGetErrorString(code, &mut pstr) == CUDA_SUCCESS && !pstr.is_null() {
            if let Ok(s) = CStr::from_ptr(pstr).to_str() {
                message = s.to_string();
            }
        }
    }
    Err(CudaError {
        code,
        context,
        message,
    })
}

/// A CUDA context bound to one device (device 0 by default).
pub struct Cuda {
    ctx: CUcontext,
    device: CuDevice,
    name: String,
    total_mem: usize,
}

impl Cuda {
    /// Initialize the driver and create a context on device 0.
    pub fn new() -> Result<Self, CudaError> {
        Self::with_device(0)
    }

    pub fn with_device(ordinal: c_int) -> Result<Self, CudaError> {
        unsafe {
            check(cuInit(0), "cuInit")?;
            let mut device: CuDevice = 0;
            check(cuDeviceGet(&mut device, ordinal), "cuDeviceGet")?;
            let mut ctx: CUcontext = ptr::null_mut();
            check(cuCtxCreate_v2(&mut ctx, 0, device), "cuCtxCreate_v2")?;

            let mut buf = [0 as c_char; 256];
            let name =
                if cuDeviceGetName(buf.as_mut_ptr(), buf.len() as c_int, device) == CUDA_SUCCESS {
                    CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned()
                } else {
                    "unknown".to_string()
                };

            let mut total_mem = 0usize;
            check(
                cuDeviceTotalMem_v2(&mut total_mem, device),
                "cuDeviceTotalMem_v2",
            )?;

            Ok(Self {
                ctx,
                device,
                name,
                total_mem,
            })
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn device(&self) -> CuDevice {
        self.device
    }

    pub fn total_memory_bytes(&self) -> usize {
        self.total_mem
    }

    /// Block until all preceding work in the context has finished.
    pub fn synchronize(&self) -> Result<(), CudaError> {
        unsafe { check(cuCtxSynchronize(), "cuCtxSynchronize") }
    }

    /// Allocate `bytes` of device memory in the current context.
    pub fn alloc(&self, bytes: usize) -> Result<DeviceBuffer, CudaError> {
        let mut dptr: CuDeviceptr = 0;
        unsafe {
            check(cuMemAlloc_v2(&mut dptr, bytes), "cuMemAlloc_v2")?;
        }
        Ok(DeviceBuffer { ptr: dptr, bytes })
    }

    /// Load a PTX module, asserting that the exact bytes handed to the driver
    /// match the digest of the correspondence-checked artifact.
    pub fn load_module_checked(&self, image: &CStr, expected: u64) -> Result<Module, CudaError> {
        let actual = fnv1a64(image.to_bytes());
        if actual != expected {
            return Err(CudaError {
                code: -1,
                context: "ptx digest",
                message: format!("expected {expected:#018x}, got {actual:#018x}"),
            });
        }
        self.load_module(image)
    }

    /// Load a PTX module from a NUL-terminated image.
    pub fn load_module(&self, image: &CStr) -> Result<Module, CudaError> {
        let mut module: CUmodule = ptr::null_mut();
        unsafe {
            check(
                cuModuleLoadData(&mut module, image.as_ptr() as *const c_void),
                "cuModuleLoadData",
            )?;
        }
        Ok(Module { module })
    }
}

impl Drop for Cuda {
    fn drop(&mut self) {
        unsafe {
            cuCtxDestroy_v2(self.ctx);
        }
    }
}

/// A device allocation, freed on drop.
pub struct DeviceBuffer {
    ptr: CuDeviceptr,
    bytes: usize,
}

impl DeviceBuffer {
    pub fn as_ptr(&self) -> CuDeviceptr {
        self.ptr
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Set `n` consecutive 32-bit words to the bit pattern `bits`.
    pub fn memset_d32(&self, bits: u32, n: usize) -> Result<(), CudaError> {
        unsafe { check(cuMemsetD32_v2(self.ptr, bits, n), "cuMemsetD32_v2") }
    }

    /// Set `n` consecutive f32 slots to the given value.
    pub fn memset_f32(&self, value: f32, n: usize) -> Result<(), CudaError> {
        self.memset_d32(value.to_bits(), n)
    }

    /// Copy host f32 values into the device buffer.
    pub fn upload_f32(&self, src: &[f32]) -> Result<(), CudaError> {
        let nbytes = std::mem::size_of_val(src);
        assert!(nbytes <= self.bytes, "upload exceeds allocation");
        unsafe {
            check(
                cuMemcpyHtoD_v2(self.ptr, src.as_ptr() as *const c_void, nbytes),
                "cuMemcpyHtoD_v2",
            )
        }
    }

    /// Copy device f32 values back into a host slice.
    pub fn download_f32(&self, dst: &mut [f32]) -> Result<(), CudaError> {
        self.download_f32_at(0, dst)
    }

    /// Copy `dst.len()` f32 values starting at element `elem_offset` back into a
    /// host slice. Used to verify a large device buffer in bounded chunks.
    pub fn download_f32_at(&self, elem_offset: usize, dst: &mut [f32]) -> Result<(), CudaError> {
        let nbytes = std::mem::size_of_val(dst);
        let offset_bytes = elem_offset * std::mem::size_of::<f32>();
        assert!(
            offset_bytes + nbytes <= self.bytes,
            "download exceeds allocation"
        );
        unsafe {
            check(
                cuMemcpyDtoH_v2(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr + offset_bytes as u64,
                    nbytes,
                ),
                "cuMemcpyDtoH_v2",
            )
        }
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        unsafe {
            cuMemFree_v2(self.ptr);
        }
    }
}

/// A loaded PTX module, unloaded on drop.
pub struct Module {
    module: CUmodule,
}

impl Module {
    pub fn function(&self, name: &str) -> Result<Function, CudaError> {
        let cname = CString::new(name).expect("kernel name has no NUL");
        let mut func: CUfunction = ptr::null_mut();
        unsafe {
            check(
                cuModuleGetFunction(&mut func, self.module, cname.as_ptr()),
                "cuModuleGetFunction",
            )?;
        }
        Ok(Function { func })
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        unsafe {
            cuModuleUnload(self.module);
        }
    }
}

/// A kernel entry point.
#[derive(Clone, Copy)]
pub struct Function {
    func: CUfunction,
}

impl Function {
    /// Launch on the default stream.
    ///
    /// `args` holds one pointer per kernel parameter, each pointing at the
    /// argument value (the layout CUDA expects for `cuLaunchKernel`).
    pub fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), CudaError> {
        unsafe {
            check(
                cuLaunchKernel(
                    self.func,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    shared_mem_bytes,
                    ptr::null_mut(),
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel",
            )
        }
    }
}

/// A CUDA event for timing kernel execution.
pub struct Event {
    event: CUevent,
}

impl Event {
    pub fn new() -> Result<Self, CudaError> {
        let mut event: CUevent = ptr::null_mut();
        unsafe {
            check(cuEventCreate(&mut event, 0), "cuEventCreate")?;
        }
        Ok(Self { event })
    }

    /// Record this event on the default stream.
    pub fn record(&self) -> Result<(), CudaError> {
        unsafe { check(cuEventRecord(self.event, ptr::null_mut()), "cuEventRecord") }
    }

    /// Milliseconds elapsed from `self` (start) to `end`.
    pub fn elapsed_ms(&self, end: &Event) -> Result<f32, CudaError> {
        let mut ms = 0.0f32;
        unsafe {
            check(
                cuEventElapsedTime(&mut ms, self.event, end.event),
                "cuEventElapsedTime",
            )?;
        }
        Ok(ms)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        unsafe {
            cuEventDestroy_v2(self.event);
        }
    }
}
