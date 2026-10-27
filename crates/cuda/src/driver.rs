//! Minimal CUDA driver API bindings: device, context, module, memory, launches.
//!
//! Every OS thread gets its own non-blocking CUDA stream, and every launch, copy and memset goes
//! through the calling thread's stream. Work issued by one thread therefore runs in order, while
//! different threads (e.g. rollout collection and training) run concurrently on the GPU instead of
//! serializing on the legacy default stream.

use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, Weak};

type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuStream = *mut c_void;
pub type DevPtr = u64;

const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
const CU_STREAM_NON_BLOCKING: c_uint = 1;

unsafe extern "C" {
    fn cuInit(flags: c_uint) -> CuResult;
    fn cuDeviceGetCount(count: *mut c_int) -> CuResult;
    fn cuDeviceGet(dev: *mut CuDevice, ordinal: c_int) -> CuResult;
    fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: CuDevice) -> CuResult;
    fn cuDeviceGetAttribute(value: *mut c_int, attr: c_int, dev: CuDevice) -> CuResult;
    fn cuDevicePrimaryCtxRetain(ctx: *mut CuContext, dev: CuDevice) -> CuResult;
    fn cuDevicePrimaryCtxRelease_v2(dev: CuDevice) -> CuResult;
    fn cuCtxGetCurrent(ctx: *mut CuContext) -> CuResult;
    fn cuCtxSetCurrent(ctx: CuContext) -> CuResult;
    fn cuStreamCreateWithPriority(stream: *mut CuStream, flags: c_uint, priority: c_int) -> CuResult;
    fn cuCtxGetStreamPriorityRange(least: *mut c_int, greatest: *mut c_int) -> CuResult;
    fn cuStreamDestroy_v2(stream: CuStream) -> CuResult;
    fn cuStreamSynchronize(stream: CuStream) -> CuResult;
    fn cuStreamBeginCapture_v2(stream: CuStream, mode: c_int) -> CuResult;
    fn cuStreamEndCapture(stream: CuStream, graph: *mut *mut c_void) -> CuResult;
    fn cuGraphInstantiateWithFlags(exec: *mut *mut c_void, graph: *mut c_void, flags: u64) -> CuResult;
    fn cuGraphLaunch(exec: *mut c_void, stream: CuStream) -> CuResult;
    fn cuGraphExecDestroy(exec: *mut c_void) -> CuResult;
    fn cuGraphDestroy(graph: *mut c_void) -> CuResult;
    fn cuModuleLoadData(module: *mut CuModule, image: *const c_void) -> CuResult;
    fn cuModuleUnload(module: CuModule) -> CuResult;
    fn cuModuleGetFunction(f: *mut CuFunction, module: CuModule, name: *const c_char) -> CuResult;
    fn cuMemAlloc_v2(ptr: *mut DevPtr, bytes: usize) -> CuResult;
    fn cuMemFree_v2(ptr: DevPtr) -> CuResult;
    fn cuMemAllocHost_v2(ptr: *mut *mut c_void, bytes: usize) -> CuResult;
    fn cuMemFreeHost(ptr: *mut c_void) -> CuResult;
    fn cuMemcpyHtoDAsync_v2(dst: DevPtr, src: *const c_void, bytes: usize, stream: CuStream) -> CuResult;
    fn cuMemcpyDtoHAsync_v2(dst: *mut c_void, src: DevPtr, bytes: usize, stream: CuStream) -> CuResult;
    fn cuMemcpyDtoDAsync_v2(dst: DevPtr, src: DevPtr, bytes: usize, stream: CuStream) -> CuResult;
    fn cuMemsetD32Async(dst: DevPtr, value: c_uint, count: usize, stream: CuStream) -> CuResult;
    fn cuLaunchKernel(
        f: CuFunction,
        gx: c_uint,
        gy: c_uint,
        gz: c_uint,
        bx: c_uint,
        by: c_uint,
        bz: c_uint,
        shared_bytes: c_uint,
        stream: CuStream,
        params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CuResult;
    fn cuGetErrorName(err: CuResult, name: *mut *const c_char) -> CuResult;
}

#[derive(Debug)]
pub struct CudaError {
    pub code: i32,
    pub call: &'static str,
}

impl std::fmt::Display for CudaError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let mut name: *const c_char = std::ptr::null();
        // SAFETY: cuGetErrorName writes a pointer to a static string (or fails and leaves it null)
        let ok = unsafe { cuGetErrorName(self.code, &mut name) } == 0 && !name.is_null();
        let name = if ok { unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned() } else { "unknown".into() };
        write!(f, "{} failed: {} ({})", self.call, name, self.code)
    }
}

impl std::error::Error for CudaError {}

fn check(code: CuResult, call: &'static str) -> Result<(), CudaError> {
    if code == 0 { Ok(()) } else { Err(CudaError { code, call }) }
}

/// CUDA errors after setup mean a bug or a dead GPU: fail loudly
#[track_caller]
fn must(code: CuResult, call: &'static str) {
    if let Err(e) = check(code, call) {
        panic!("{e}");
    }
}

static FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nn.fatbin"));

macro_rules! kernels {
    ($($name:ident),* $(,)?) => {
        pub(crate) struct Kernels { $(pub $name: CuFunction,)* }
        impl Kernels {
            fn load(module: CuModule) -> Result<Self, CudaError> {
                Ok(Self { $($name: {
                    let mut f = std::ptr::null_mut();
                    let name = concat!(stringify!($name), "\0");
                    // SAFETY: module is loaded, name is NUL-terminated
                    check(unsafe { cuModuleGetFunction(&mut f, module, name.as_ptr() as *const c_char) }, "cuModuleGetFunction")?;
                    f
                },)* })
            }
        }
    };
}

kernels!(
    gemm_nt, gemm_nn, gemm_tn, gemm_tt, gemm_nt_w, gemm_nn_w, gemm_tn_w, gemm_tt_w, gemm_nt_x, gemm_nn_x, gemm_tn_x, gemm_tt_x, gemm_reduce, act_backward, scale, axpy, col_sums_partial, col_sums_final, sumsq_partial, gather_rows,
    gemm_tn_async, gemm_tn_async_w, gemm_tn_async_x,
    ppo_policy_loss, ppo_value_loss, action_logp, ppo_kl, normalize_obs, sample_actions, reduce_block_stats, norm_clip_ctl, adam_step_ctl,
    adam_prepare, adam_finite_partial, adam_prepare_flags, norm_clip_adam_ctl, split_actor_value, pack_actor_value_grads,
    action_logp_scatter, nonzero_col_groups,
    gemm_nt_z, gemm_nn_z, gemm_tn_z, gemm_tt_z,
);

/// This thread's stream per Gpu instance. On thread exit, streams of a Gpu that still exists are
/// handed back to it and destroyed (so per-iteration worker threads don't accumulate streams);
/// streams of a dropped Gpu were already destroyed by its Drop.
struct ThreadStreams(Vec<(u64, CuStream, Weak<Gpu>)>);

impl Drop for ThreadStreams {
    fn drop(&mut self) {
        for (_, s, gpu) in self.0.drain(..) {
            if let Some(gpu) = gpu.upgrade() {
                gpu.release_stream(s);
            }
        }
    }
}

thread_local! {
    static STREAMS: RefCell<ThreadStreams> = const { RefCell::new(ThreadStreams(Vec::new())) };
    static HIGH_PRIORITY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FINE_GRAINED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While on, this thread waits for its previous work before launching each large kernel, so it
/// never has more than one big kernel queued. On Windows (WDDM), work another thread submits
/// otherwise waits behind everything this thread has queued: measured on an RTX 5070 Ti, a
/// 0.23 ms inference took 34 ms next to a training loop, and 0.4 ms with this on. It costs the
/// thread itself only launch latency (a few µs per kernel).
pub fn set_fine_grained_submission(on: bool) {
    FINE_GRAINED.set(on);
}

/// Set while latency-sensitive work (rollout inference) runs on another thread. Fine-grained
/// submission only waits while this is set: once collection is done for the iteration, training
/// submits at full speed.
static LATENCY_WORK_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_latency_work_active(on: bool) {
    LATENCY_WORK_ACTIVE.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn fine_grained_submission() -> bool {
    FINE_GRAINED.get() && LATENCY_WORK_ACTIVE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Streams this thread creates from now on get the GPU's highest scheduling priority, so its
/// kernels are scheduled ahead of normal-priority work (e.g. latency-sensitive inference while
/// training runs). Call before the thread's first GPU call.
pub fn use_high_priority_streams() {
    HIGH_PRIORITY.set(true);
}

/// A kernel argument
#[derive(Clone, Copy, Debug)]
pub(crate) enum Arg {
    I(i32),
    F(f32),
    U(u64),
    /// Device pointer (0 = null)
    P(DevPtr),
}

/// One GPU with its primary context and the rlf kernels loaded
pub struct Gpu {
    device: CuDevice,
    ctx: CuContext,
    /// Unique per instance: a primary context can be recreated at the same address after release
    id: u64,
    /// Live streams of this Gpu (one per thread using it), destroyed on thread exit or drop
    streams: Mutex<Vec<usize>>,
    me: Weak<Gpu>,
    module: CuModule,
    pub(crate) k: Kernels,
    pub name: String,
    pub sm_count: u32,
}

// SAFETY: the driver API is thread-safe; every call first makes the context current on its thread
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

impl Gpu {
    /// Opens GPU `ordinal`. Fails (instead of panicking) when there is no usable CUDA device.
    pub fn new(ordinal: i32) -> Result<Arc<Self>, CudaError> {
        // SAFETY: plain driver API calls with valid out-pointers
        unsafe {
            check(cuInit(0), "cuInit")?;
            let mut count = 0;
            check(cuDeviceGetCount(&mut count), "cuDeviceGetCount")?;
            if ordinal >= count {
                return Err(CudaError { code: 101, call: "cuDeviceGet" });
            }
            let mut device = 0;
            check(cuDeviceGet(&mut device, ordinal), "cuDeviceGet")?;
            let mut name_buf = [0 as c_char; 256];
            check(cuDeviceGetName(name_buf.as_mut_ptr(), 256, device), "cuDeviceGetName")?;
            let name = CStr::from_ptr(name_buf.as_ptr()).to_string_lossy().into_owned();
            let mut sm = 0;
            check(cuDeviceGetAttribute(&mut sm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device), "cuDeviceGetAttribute")?;
            let mut ctx = std::ptr::null_mut();
            check(cuDevicePrimaryCtxRetain(&mut ctx, device), "cuDevicePrimaryCtxRetain")?;
            check(cuCtxSetCurrent(ctx), "cuCtxSetCurrent")?;
            let mut module = std::ptr::null_mut();
            check(cuModuleLoadData(&mut module, FATBIN.as_ptr() as *const c_void), "cuModuleLoadData")?;
            let k = Kernels::load(module)?;
            static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
            let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(Arc::new_cyclic(|me| Self { device, ctx, id, streams: Mutex::new(Vec::new()), me: me.clone(), module, k, name, sm_count: sm as u32 }))
        }
    }

    /// This thread's stream as a raw handle (context made current), for queueing work from other
    /// CUDA libraries in order with ours
    pub fn raw_stream(&self) -> *mut c_void {
        self.stream()
    }

    /// Makes the context current on this thread and returns this thread's stream
    #[inline]
    pub(crate) fn stream(&self) -> CuStream {
        // Query the actual thread context so callers may still use other CUDA libraries.
        // Rebinding an already-current context can block on concurrent driver work (WDDM).
        let mut current = std::ptr::null_mut();
        // SAFETY: valid out-pointer; self.ctx stays valid for the life of self.
        must(unsafe { cuCtxGetCurrent(&mut current) }, "cuCtxGetCurrent");
        if current != self.ctx {
            must(unsafe { cuCtxSetCurrent(self.ctx) }, "cuCtxSetCurrent");
        }
        STREAMS.with_borrow_mut(|ts| {
            if let Some(&(_, s, _)) = ts.0.iter().find(|(id, _, _)| *id == self.id) {
                return s;
            }
            let mut s = std::ptr::null_mut();
            let (mut least, mut greatest) = (0, 0);
            // SAFETY: context is current; valid out-pointers
            must(unsafe { cuCtxGetStreamPriorityRange(&mut least, &mut greatest) }, "cuCtxGetStreamPriorityRange");
            let priority = if HIGH_PRIORITY.get() { greatest } else { least };
            must(unsafe { cuStreamCreateWithPriority(&mut s, CU_STREAM_NON_BLOCKING, priority) }, "cuStreamCreateWithPriority");
            self.streams.lock().unwrap().push(s as usize);
            ts.0.push((self.id, s, self.me.clone()));
            s
        })
    }

    /// Finishes and destroys a stream of an exiting thread
    fn release_stream(&self, s: CuStream) {
        let mut streams = self.streams.lock().unwrap();
        if let Some(i) = streams.iter().position(|&x| x == s as usize) {
            streams.swap_remove(i);
            // SAFETY: the stream belongs to this live context and is no longer used by any thread
            unsafe {
                cuCtxSetCurrent(self.ctx);
                cuStreamSynchronize(s);
                cuStreamDestroy_v2(s);
            }
        }
    }

    /// Records the GPU work `f` queues on this thread's stream into a CUDA graph instead of running
    /// it. Launching the graph later replays the same kernels and copies with the same arguments
    /// (addresses included) in one submission, which saves the per-call launch overhead.
    ///
    /// `f` must not wait for the GPU (no blocking upload/download, no sync) and must not allocate
    /// device memory; run the work once normally first so every buffer already has its size.
    pub fn capture(self: &Arc<Self>, f: impl FnOnce()) -> Result<GraphExec, CudaError> {
        // Thread-local mode: other threads (the learner) keep working normally during the capture
        const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
        let stream = self.stream();
        // SAFETY: the stream belongs to this thread; capture ends below on every path
        check(unsafe { cuStreamBeginCapture_v2(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) }, "cuStreamBeginCapture")?;
        f();
        let mut graph = std::ptr::null_mut();
        // SAFETY: ends the capture begun above
        check(unsafe { cuStreamEndCapture(stream, &mut graph) }, "cuStreamEndCapture")?;
        let mut exec = std::ptr::null_mut();
        // SAFETY: graph is the valid captured graph; the executable copy no longer needs it
        let r = check(unsafe { cuGraphInstantiateWithFlags(&mut exec, graph, 0) }, "cuGraphInstantiate");
        unsafe { cuGraphDestroy(graph) };
        r?;
        Ok(GraphExec { gpu: self.clone(), exec })
    }

    /// Waits until all work this thread has queued is done
    pub fn sync(&self) {
        let s = self.stream();
        // SAFETY: stream belongs to this thread and context
        must(unsafe { cuStreamSynchronize(s) }, "cuStreamSynchronize");
    }

    /// Launches `f` with `args` in kernel parameter order
    pub(crate) fn launch(&self, f: CuFunction, grid: (u32, u32, u32), block: u32, args: &[Arg]) {
        // Each argument lives in its own 8-byte slot; the driver reads as many bytes as the kernel
        // parameter has (4 for int/float, 8 for pointers), little endian
        let mut slots: Vec<u64> = args
            .iter()
            .map(|a| match *a {
                Arg::I(v) => v as u32 as u64,
                Arg::F(v) => v.to_bits() as u64,
                Arg::U(v) => v,
                Arg::P(p) => p,
            })
            .collect();
        let mut ptrs: Vec<*mut c_void> = slots.iter_mut().map(|s| s as *mut u64 as *mut c_void).collect();
        let stream = self.stream();
        // SAFETY: f belongs to our module; the driver copies the argument slots at launch
        must(
            unsafe { cuLaunchKernel(f, grid.0, grid.1, grid.2, block, 1, 1, 0, stream, ptrs.as_mut_ptr(), std::ptr::null_mut()) },
            "cuLaunchKernel",
        );
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: last owner; buffers hold an Arc<Gpu>, so they are all freed already. Thread
        // caches may still list these streams, but ids are never reused, so they are never looked up.
        unsafe {
            cuCtxSetCurrent(self.ctx);
            for &s in self.streams.lock().unwrap().iter() {
                cuStreamSynchronize(s as CuStream);
                cuStreamDestroy_v2(s as CuStream);
            }
            cuModuleUnload(self.module);
            cuDevicePrimaryCtxRelease_v2(self.device);
        }
    }
}

/// Device memory holding `len` values of T
pub struct DeviceBuffer<T: Copy> {
    gpu: Arc<Gpu>,
    ptr: DevPtr,
    len: usize,
    _t: PhantomData<T>,
}

impl<T: Copy> DeviceBuffer<T> {
    /// Zero-initialized. The zeroing is complete when this returns, so the buffer may be used
    /// from any thread's stream right away (buffers are often created on one thread and then
    /// written by another, e.g. rollouts created by the trainer and filled by the collector).
    pub fn zeros(gpu: &Arc<Gpu>, len: usize) -> Self {
        assert_eq!(std::mem::size_of::<T>(), 4, "DeviceBuffer only holds 4-byte values");
        let stream = gpu.stream();
        let mut ptr = 0;
        if len > 0 {
            // SAFETY: valid out-pointer, nonzero size
            must(unsafe { cuMemAlloc_v2(&mut ptr, len * 4) }, "cuMemAlloc");
            must(unsafe { cuMemsetD32Async(ptr, 0, len, stream) }, "cuMemsetD32Async");
            // Allocation is rare (setup, `ensure` growth), so this wait costs nothing in steady state
            must(unsafe { cuStreamSynchronize(stream) }, "cuStreamSynchronize");
        }
        Self { gpu: gpu.clone(), ptr, len, _t: PhantomData }
    }

    pub fn from_slice(gpu: &Arc<Gpu>, data: &[T]) -> Self {
        let mut b = Self::zeros(gpu, data.len());
        b.upload(data);
        b
    }

    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn ptr(&self) -> DevPtr {
        self.ptr
    }
    /// Device address of element `i`
    pub fn at(&self, i: usize) -> DevPtr {
        assert!(i <= self.len);
        self.ptr + (i * 4) as u64
    }

    /// Copies `data` into the start of the buffer. Returns once the copy is complete, so `data`
    /// can be changed right away (also when it is pinned, where the DMA would otherwise still run).
    /// Use a `HostBuffer` (pinned) source for large or frequent transfers: it is copied by DMA,
    /// while pageable memory goes through the driver's shared staging buffer.
    pub fn upload(&mut self, data: &[T]) {
        assert!(data.len() <= self.len, "upload of {} values into a buffer of {}", data.len(), self.len);
        if data.is_empty() {
            return;
        }
        let stream = self.gpu.stream();
        // SAFETY: bounds checked above; the stream sync keeps `data` borrowed until the copy is done
        must(unsafe { cuMemcpyHtoDAsync_v2(self.ptr, data.as_ptr() as *const c_void, data.len() * 4, stream) }, "cuMemcpyHtoDAsync");
        must(unsafe { cuStreamSynchronize(stream) }, "cuStreamSynchronize");
    }

    /// Starts copying the first `count` values of pinned `src` into this buffer and returns
    /// without waiting.
    ///
    /// # Safety
    /// `src` must not be written or dropped until this thread has synchronized (`Gpu::sync`, or
    /// any download), since the DMA may still be reading it.
    pub unsafe fn upload_async(&mut self, src: &HostBuffer<T>, count: usize) {
        assert!(src.is_pinned(), "upload_async needs pinned memory");
        assert!(count <= self.len && count <= src.len());
        if count == 0 {
            return;
        }
        let stream = self.gpu.stream();
        // SAFETY: bounds checked; the caller keeps `src` alive and unchanged until the next sync
        must(unsafe { cuMemcpyHtoDAsync_v2(self.ptr, src.as_ptr() as *const c_void, count * 4, stream) }, "cuMemcpyHtoDAsync");
    }

    /// Starts copying the first `count` values of this buffer into pinned `dst` and returns
    /// without waiting.
    ///
    /// # Safety
    /// `dst` must not be read, written or dropped until this thread has synchronized
    /// (`Gpu::sync`), since the DMA may still be writing it.
    pub unsafe fn download_async(&self, dst: &mut HostBuffer<T>, count: usize) {
        assert!(dst.is_pinned(), "download_async needs pinned memory");
        assert!(count <= self.len && count <= dst.len());
        if count == 0 {
            return;
        }
        let stream = self.gpu.stream();
        // SAFETY: bounds checked; the caller leaves `dst` alone until the next sync
        must(unsafe { cuMemcpyDtoHAsync_v2(dst.as_mut_ptr() as *mut c_void, self.ptr, count * 4, stream) }, "cuMemcpyDtoHAsync");
    }

    /// Copies `out.len()` values starting at element `offset` into `out`, after the work this
    /// thread queued before
    pub fn download_at(&self, offset: usize, out: &mut [T]) {
        assert!(offset + out.len() <= self.len);
        if out.is_empty() {
            return;
        }
        let stream = self.gpu.stream();
        // SAFETY: bounds checked; the stream sync completes the copy before `out` is used
        must(unsafe { cuMemcpyDtoHAsync_v2(out.as_mut_ptr() as *mut c_void, self.ptr + (offset * 4) as u64, out.len() * 4, stream) }, "cuMemcpyDtoHAsync");
        must(unsafe { cuStreamSynchronize(stream) }, "cuStreamSynchronize");
    }

    /// `download_async` from element `offset` of this buffer
    ///
    /// # Safety
    /// As for `download_async`: leave `dst` alone until this thread has synchronized.
    pub unsafe fn download_async_at(&self, offset: usize, dst: &mut HostBuffer<T>, count: usize) {
        assert!(dst.is_pinned(), "download_async needs pinned memory");
        assert!(offset + count <= self.len && count <= dst.len());
        if count == 0 {
            return;
        }
        let stream = self.gpu.stream();
        // SAFETY: bounds checked; the caller leaves `dst` alone until the next sync
        must(unsafe { cuMemcpyDtoHAsync_v2(dst.as_mut_ptr() as *mut c_void, self.ptr + (offset * 4) as u64, count * 4, stream) }, "cuMemcpyDtoHAsync");
    }

    /// Copies `count` values from device address `src` into the start of this buffer
    pub fn copy_from_ptr_pub(&mut self, src: DevPtr, count: usize) {
        self.copy_from_ptr(src, count);
    }

    /// Copies `count` values from the start of this buffer to element `offset` of `dst`
    pub fn copy_into(&self, dst: &mut DeviceBuffer<T>, offset: usize, count: usize) {
        assert!(count <= self.len && offset + count <= dst.len);
        if count == 0 {
            return;
        }
        let stream = self.gpu.stream();
        // SAFETY: both ranges are in bounds
        must(unsafe { cuMemcpyDtoDAsync_v2(dst.ptr + (offset * 4) as u64, self.ptr, count * 4, stream) }, "cuMemcpyDtoDAsync");
    }

    /// Copies `count` values from device address `src` (which must hold at least that many) into
    /// the start of this buffer
    pub(crate) fn copy_from_ptr(&mut self, src: DevPtr, count: usize) {
        assert!(count <= self.len);
        if count == 0 {
            return;
        }
        let stream = self.gpu.stream();
        // SAFETY: destination bounds checked; callers pass a source range they own
        must(unsafe { cuMemcpyDtoDAsync_v2(self.ptr, src, count * 4, stream) }, "cuMemcpyDtoDAsync");
    }

    /// Copies `count` values starting at element `offset` of `src` (device) into the start of this buffer
    pub fn copy_range_from(&mut self, src: &DeviceBuffer<T>, offset: usize, count: usize) {
        assert!(count <= self.len && offset + count <= src.len);
        if count == 0 {
            return;
        }
        let stream = self.gpu.stream();
        // SAFETY: both ranges are in bounds
        must(unsafe { cuMemcpyDtoDAsync_v2(self.ptr, src.ptr + (offset * 4) as u64, count * 4, stream) }, "cuMemcpyDtoDAsync");
    }

    /// Copies the start of the buffer into `out`, after the work this thread queued before
    pub fn download(&self, out: &mut [T]) {
        assert!(out.len() <= self.len);
        if out.is_empty() {
            return;
        }
        let stream = self.gpu.stream();
        // SAFETY: bounds checked above; the stream sync completes the copy before `out` is used
        must(unsafe { cuMemcpyDtoHAsync_v2(out.as_mut_ptr() as *mut c_void, self.ptr, out.len() * 4, stream) }, "cuMemcpyDtoHAsync");
        must(unsafe { cuStreamSynchronize(stream) }, "cuStreamSynchronize");
    }

    pub fn to_vec(&self) -> Vec<T>
    where
        T: Default,
    {
        let mut v = vec![T::default(); self.len];
        self.download(&mut v);
        v
    }

    pub fn copy_from(&mut self, src: &DeviceBuffer<T>, count: usize) {
        assert!(count <= self.len && count <= src.len);
        if count == 0 {
            return;
        }
        let stream = self.gpu.stream();
        // SAFETY: both ranges are in bounds
        must(unsafe { cuMemcpyDtoDAsync_v2(self.ptr, src.ptr, count * 4, stream) }, "cuMemcpyDtoDAsync");
    }

    pub fn fill_zero(&mut self) {
        if self.len > 0 {
            let stream = self.gpu.stream();
            // SAFETY: whole allocation
            must(unsafe { cuMemsetD32Async(self.ptr, 0, self.len, stream) }, "cuMemsetD32Async");
        }
    }

    /// Makes sure the buffer holds at least `len` values (reallocates, contents are not kept)
    pub fn ensure(&mut self, len: usize) {
        if self.len < len {
            *self = Self::zeros(&self.gpu, len);
        }
    }
}

impl<T: Copy> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            // Work queued on this thread may still use the memory
            self.gpu.sync();
            // SAFETY: allocated by cuMemAlloc and freed exactly once
            unsafe { cuMemFree_v2(self.ptr) };
        }
    }
}

/// Page-locked ("pinned") host memory: the GPU copies to and from it by DMA, without going through
/// the driver's staging buffer. Falls back to ordinary memory if pinning fails (e.g. too much
/// memory is already pinned), which only costs speed.
pub struct HostBuffer<T: Copy> {
    ptr: *mut T,
    len: usize,
    pinned: bool,
    fallback: Vec<T>,
    gpu: Option<Arc<Gpu>>,
}

// SAFETY: the buffer exclusively owns its memory; access follows normal borrow rules
unsafe impl<T: Copy + Send> Send for HostBuffer<T> {}
unsafe impl<T: Copy + Sync> Sync for HostBuffer<T> {}

impl<T: Copy + Default> HostBuffer<T> {
    /// `len` default values, pinned if `gpu` is given and pinning succeeds
    pub fn new(gpu: Option<&Arc<Gpu>>, len: usize) -> Self {
        assert_eq!(std::mem::size_of::<T>() % 4, 0);
        if let Some(g) = gpu {
            if len > 0 {
                g.stream();
                let mut p: *mut c_void = std::ptr::null_mut();
                // SAFETY: valid out-pointer; the memory is initialized right below
                if unsafe { cuMemAllocHost_v2(&mut p, len * std::mem::size_of::<T>()) } == 0 && !p.is_null() {
                    let ptr = p as *mut T;
                    for i in 0..len {
                        // SAFETY: within the fresh allocation
                        unsafe { ptr.add(i).write(T::default()) };
                    }
                    return Self { ptr, len, pinned: true, fallback: Vec::new(), gpu: Some(g.clone()) };
                }
            }
        }
        let mut fallback = vec![T::default(); len];
        Self { ptr: fallback.as_mut_ptr(), len, pinned: false, fallback, gpu: None }
    }
}

impl<T: Copy> HostBuffer<T> {
    pub fn is_pinned(&self) -> bool {
        self.pinned
    }

    /// Starts copying `count` values from device address `src` into the start of this pinned
    /// buffer, without waiting (also recordable into a CUDA graph).
    ///
    /// # Safety
    /// `src` must hold `count` values, and this buffer must not be read, written or dropped until
    /// the thread has synchronized.
    pub unsafe fn fill_from_device_async(&mut self, gpu: &Gpu, src: DevPtr, count: usize) {
        assert!(self.pinned, "fill_from_device_async needs pinned memory");
        assert!(count <= self.len);
        if count == 0 {
            return;
        }
        let stream = gpu.stream();
        // SAFETY: bounds of this buffer checked; the caller guarantees the source and the wait
        must(unsafe { cuMemcpyDtoHAsync_v2(self.ptr as *mut c_void, src, count * std::mem::size_of::<T>(), stream) }, "cuMemcpyDtoHAsync");
    }
}

impl<T: Copy> std::ops::Deref for HostBuffer<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.pinned {
            // SAFETY: ptr/len describe our live, initialized pinned allocation
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        } else {
            &self.fallback
        }
    }
}

impl<T: Copy> std::ops::DerefMut for HostBuffer<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.pinned {
            // SAFETY: as above, and &mut self guarantees exclusive access
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        } else {
            &mut self.fallback
        }
    }
}

impl<T: Copy> Drop for HostBuffer<T> {
    fn drop(&mut self) {
        if self.pinned {
            if let Some(g) = &self.gpu {
                g.stream();
            }
            // SAFETY: allocated by cuMemAllocHost and freed exactly once; no transfer is pending
            // (uploads and downloads complete before returning)
            unsafe { cuMemFreeHost(self.ptr as *mut c_void) };
        }
    }
}

/// An instantiated CUDA graph (see `Gpu::capture`)
pub struct GraphExec {
    gpu: Arc<Gpu>,
    exec: *mut c_void,
}

// SAFETY: a graph executable may be launched from any thread; we only launch it from one at a time
unsafe impl Send for GraphExec {}

impl GraphExec {
    /// Queues the recorded work on this thread's stream (does not wait)
    pub fn launch(&self) {
        let stream = self.gpu.stream();
        // SAFETY: exec is a live instantiated graph of this context
        must(unsafe { cuGraphLaunch(self.exec, stream) }, "cuGraphLaunch");
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        self.gpu.sync();
        // SAFETY: destroyed exactly once, after this thread's queued launches finished
        unsafe { cuGraphExecDestroy(self.exec) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_restores_context_after_external_change() {
        let gpu = match Gpu::new(0) {
            Ok(g) => g,
            Err(e) => return println!("skipping: no CUDA GPU ({e})"),
        };
        let values = [1.0f32, -0.0, -3.5, f32::MIN_POSITIVE];
        let data = DeviceBuffer::from_slice(&gpu, &values);
        for _ in 0..3 {
            // SAFETY: clearing this thread's current context does not destroy the context.
            must(unsafe { cuCtxSetCurrent(std::ptr::null_mut()) }, "cuCtxSetCurrent");
            let got = data.to_vec();
            assert!(got.iter().zip(&values).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }
}
