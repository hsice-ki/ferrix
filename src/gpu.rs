//! Device setup, arch-aware kernel module loading, and the kernel profiler.
use cudarc::driver::{
    sys::{CUdevice_attribute as A, CUevent_flags},
    CudaContext, CudaEvent, CudaFunction, CudaModule, CudaStream,
};
use cudarc::nvrtc::Ptx;
use serde_json::{json, Value};
use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    sync::Arc,
};

pub type E = Box<dyn std::error::Error>;
pub type R<T = ()> = Result<T, E>;

include!(concat!(env!("OUT_DIR"), "/kernels_gen.rs"));

/// Launch `$f` on `$g.stream`: grid (x,y), block x, dynamic smem bytes; then the args (locals only, no temporaries).
macro_rules! launch {
    ($g:expr, $f:expr, ($gx:expr, $gy:expr), $bx:expr, $sm:expr; $($a:expr),+ $(,)?) => {{
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: ($gx as u32, $gy as u32, 1),
            block_dim: ($bx as u32, 1, 1),
            shared_mem_bytes: $sm as u32,
        };
        let mut lb = $g.stream.launch_builder(&$f);
        $( lb.arg($a); )+
        unsafe { lb.launch(cfg)?; }
        Ok::<(), $crate::gpu::E>(())
    }};
}

#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub name: String,
    pub cc: (i32, i32),
    pub sms: i32,
    pub core_clock_khz: i32,
    pub mem_clock_khz: i32,
    pub bus_bits: i32,
    pub smem_block: i32,
    pub smem_sm: i32,
    pub l2_bytes: i32,
    pub vram_total: usize,
    pub peak_bw_gbs: f64,
    pub peak_fp32_tflops: f64,
}

impl GpuInfo {
    pub fn json(&self) -> Value {
        json!({"name": self.name, "cc": format!("sm_{}{}", self.cc.0, self.cc.1), "sms": self.sms,
               "core_clock_mhz": self.core_clock_khz / 1000, "mem_clock_mhz": self.mem_clock_khz / 1000,
               "bus_bits": self.bus_bits, "smem_per_block": self.smem_block, "smem_per_sm": self.smem_sm,
               "l2_bytes": self.l2_bytes, "vram_total_mib": self.vram_total >> 20,
               "peak_bw_gbs": self.peak_bw_gbs, "peak_fp32_tflops": self.peak_fp32_tflops})
    }
}

pub struct Gpu {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    pub module: Arc<CudaModule>,
    pub info: GpuInfo,
    /// "cubin sm_86" or "ptx compute_60 (JIT)"
    pub module_kind: String,
}

impl Gpu {
    pub fn new(ordinal: usize) -> R<Self> {
        let ctx = CudaContext::new(ordinal)?;
        // single stream, so cudarc's cross-stream event tracking is pure overhead
        unsafe { ctx.disable_event_tracking() };
        let at = |a| ctx.attribute(a);
        let cc = ctx.compute_capability()?;
        let (sms, mem_clock_khz, bus_bits) = (at(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?, at(A::CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)?, at(A::CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH)?);
        let core_clock_khz = at(A::CU_DEVICE_ATTRIBUTE_CLOCK_RATE)?;
        let cores_per_sm = match cc {
            (6, 0) | (7, _) | (8, 0) => 64,
            _ => 128,
        };
        let info = GpuInfo {
            name: ctx.name()?,
            cc,
            sms,
            core_clock_khz,
            mem_clock_khz,
            bus_bits,
            smem_block: at(A::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?,
            smem_sm: at(A::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)?,
            l2_bytes: at(A::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)?,
            vram_total: ctx.total_mem()?,
            // double data rate: 2 transfers per memory clock
            peak_bw_gbs: 2.0 * mem_clock_khz as f64 * 1e3 * (bus_bits as f64 / 8.0) / 1e9,
            peak_fp32_tflops: sms as f64 * cores_per_sm as f64 * 2.0 * core_clock_khz as f64 * 1e3 / 1e12,
        };
        let arch = (cc.0 * 10 + cc.1) as u32;
        let (ptx, module_kind) = match CUBINS.iter().find(|(a, _)| *a == arch) {
            Some((a, bytes)) => (Ptx::from_binary(bytes.to_vec()), format!("cubin sm_{a}")),
            None => (Ptx::from_src(PTX), "ptx compute_60 (JIT)".to_string()),
        };
        let module = ctx.load_module(ptx)?;
        let stream = ctx.default_stream();
        Ok(Self { ctx, stream, module, info, module_kind })
    }

    /// The mma kernel only exists in sm_80+ cubins; the compute_60 PTX (JIT) contains an empty stub.
    pub fn tc_capable(&self) -> bool {
        self.info.cc.0 >= 8 && self.module_kind.starts_with("cubin")
    }

    pub fn func(&self, name: &str) -> R<CudaFunction> {
        Ok(self.module.load_function(name)?)
    }

    pub fn vram_used(&self) -> R<usize> {
        let (free, total) = self.ctx.mem_get_info()?;
        Ok(total - free)
    }
}

#[derive(Default, Clone, Debug)]
pub struct Agg {
    pub calls: u64,
    pub ms: f64,
    pub bytes: u64,
    pub flops: u64,
}

struct Rec {
    name: &'static str,
    bytes: u64,
    flops: u64,
    a: CudaEvent,
    b: CudaEvent,
}

/// Counts every launch; when `on`, brackets each with CUDA events for per-kernel GPU time.
/// Event pairs add host overhead, so wall-clock benchmarks run with it off.
#[derive(Default)]
pub struct Prof {
    pub on: Cell<bool>,
    pub launches: Cell<u64>,
    recs: RefCell<Vec<Rec>>,
}

impl Prof {
    pub fn timed<T>(&self, gpu: &Gpu, name: &'static str, bytes: u64, flops: u64, f: impl FnOnce() -> R<T>) -> R<T> {
        self.launches.set(self.launches.get() + 1);
        if !self.on.get() {
            return f();
        }
        let a = gpu.stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        let r = f()?;
        let b = gpu.stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        self.recs.borrow_mut().push(Rec { name, bytes, flops, a, b });
        Ok(r)
    }

    /// Wait for the GPU, fold recorded events into per-name totals, and clear.
    pub fn drain(&self) -> R<BTreeMap<&'static str, Agg>> {
        let mut m: BTreeMap<&'static str, Agg> = BTreeMap::new();
        for r in self.recs.borrow_mut().drain(..) {
            r.b.synchronize()?;
            let e = m.entry(r.name).or_default();
            e.calls += 1;
            e.ms += r.a.elapsed_ms(&r.b)? as f64;
            e.bytes += r.bytes;
            e.flops += r.flops;
        }
        Ok(m)
    }
}
