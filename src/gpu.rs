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

/// One member of the tensor-core GEMM tile family (kernel `tc_<bm>x<bn>x<bk>_s<st>` in ferrix.cu).
#[derive(Clone, Copy, Debug)]
pub struct TcVariant {
    pub name: &'static str,
    pub bm: usize,
    pub bn: usize,
    pub bk: usize,
    pub st: usize,
    pub wm: usize,
    pub wn: usize,
    /// split-K factor (1 = plain kernel; > 1 launches `splitk_reduce` afterwards)
    pub splits: usize,
}
impl TcVariant {
    pub fn threads(&self) -> usize { 32 * self.wm * self.wn }
    pub fn smem(&self) -> usize { self.st * (self.bm + self.bn) * (self.bk + 8) * 2 }
}
macro_rules! tcv { ($n:literal, $bm:expr, $bn:expr, $bk:expr, $st:expr, $wm:expr, $wn:expr) => { TcVariant { name: $n, bm: $bm, bn: $bn, bk: $bk, st: $st, wm: $wm, wn: $wn, splits: 1 } };
    ($n:literal, $bm:expr, $bn:expr, $bk:expr, $st:expr, $wm:expr, $wn:expr, $k:expr) => { TcVariant { name: $n, bm: $bm, bn: $bn, bk: $bk, st: $st, wm: $wm, wn: $wn, splits: $k } }; }
/// Floats of split-K workspace: splits x M x N must fit (largest case: 4 splits x TMAX x 2048).
pub const SPLITK_WS_FLOATS: usize = 4 * crate::model::TMAX * 2048;

/// Upload attempts before a weight is reported as corrupt (Gpu::upload_verified).
pub const UPLOAD_TRIES: usize = 3;

/// The bytes of a plain-data slice, for the bitwise compare in Gpu::upload_verified.
fn as_bytes<T: cudarc::driver::DeviceRepr>(v: &[T]) -> &[u8] {
    // SAFETY: DeviceRepr types are plain data (no padding, no pointers); the slice covers exactly the bytes of v.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
pub const TC_VARIANTS: &[TcVariant] = &[
    tcv!("tc_64x64x32_s3", 64, 64, 32, 3, 2, 2),
    tcv!("tc_64x64x32_s4", 64, 64, 32, 4, 2, 2),
    tcv!("tc_64x64x64_s3", 64, 64, 64, 3, 2, 2),
    tcv!("tc_128x64x32_s3", 128, 64, 32, 3, 2, 2),
    tcv!("tc_64x128x32_s3", 64, 128, 32, 3, 2, 2),
    tcv!("tc_128x64x64_s3", 128, 64, 64, 3, 2, 2),
    tcv!("tc_128x128x32_s3", 128, 128, 32, 3, 2, 4),
    tcv!("tc_128x128x32_s4", 128, 128, 32, 4, 2, 4),
    tcv!("tc_128x128x64_s2", 128, 128, 64, 2, 2, 4),
    tcv!("tc_128x256x32_s3", 128, 256, 32, 3, 2, 4),
    tcv!("tc_256x128x32_s3", 256, 128, 32, 3, 4, 2),
    tcv!("tc_32x128x32_s4", 32, 128, 32, 4, 1, 4),
    tcv!("tc_64x64x32_s3_k2", 64, 64, 32, 3, 2, 2, 2),
    tcv!("tc_64x64x32_s3_k3", 64, 64, 32, 3, 2, 2, 3),
    tcv!("tc_64x64x32_s3_k4", 64, 64, 32, 3, 2, 2, 4),
    tcv!("tc_64x64x32_s4_k2", 64, 64, 32, 4, 2, 2, 2),
    tcv!("tc_64x64x32_s4_k3", 64, 64, 32, 4, 2, 2, 3),
    tcv!("tc_128x64x32_s3_k2", 128, 64, 32, 3, 2, 2, 2),
    tcv!("tc_128x64x32_s3_k3", 128, 64, 32, 3, 2, 2, 3),
    tcv!("tc_64x128x32_s3_k2", 64, 128, 32, 3, 2, 2, 2),
    tcv!("tc_16x64x64_s4", 16, 64, 64, 4, 1, 2),
    tcv!("tc_32x32x32_s6", 32, 32, 32, 6, 1, 1),
    tcv!("tc_32x32x64_s4", 32, 32, 64, 4, 1, 1),
    tcv!("tc_32x64x64_s4", 32, 64, 64, 4, 1, 2),
    tcv!("tc_16x64x64_s6", 16, 64, 64, 6, 1, 2),
    tcv!("tc_16x64x32_s8", 16, 64, 32, 8, 1, 2),
    tcv!("tc_16x32x64_s8", 16, 32, 64, 8, 1, 1),
    tcv!("tc_16x128x64_s4", 16, 128, 64, 4, 1, 4),
    tcv!("tc_128x64x32_s2", 128, 64, 32, 2, 2, 2),
    tcv!("tc_64x128x32_s2", 64, 128, 32, 2, 2, 2),
    tcv!("tc_64x64x32_s2", 64, 64, 32, 2, 2, 2),
    tcv!("tc_128x128x32_s2", 128, 128, 32, 2, 2, 4),
    tcv!("tc_128x128x32_s2w4", 128, 128, 32, 2, 2, 2),
    tcv!("tc_128x128x32_s3w4", 128, 128, 32, 3, 2, 2),
    tcv!("tc_128x64x32_s2w4m", 128, 64, 32, 2, 4, 1),
    tcv!("tc_64x128x32_s2w4n", 64, 128, 32, 2, 1, 4),
    tcv!("tc_64x32x32_s6", 64, 32, 32, 6, 2, 2),
    tcv!("tc_64x128x32_s5", 64, 128, 32, 5, 2, 2),
    tcv!("tc_64x128x32_s6", 64, 128, 32, 6, 2, 2),
    tcv!("tc_64x128x32_s6w8", 64, 128, 32, 6, 2, 4),
    tcv!("tc_64x128x64_s3", 64, 128, 64, 3, 2, 2),
    tcv!("tc_64x64x32_s4_h", 64, 64, 32, 4, 2, 2),
    tcv!("tc_64x128x32_s6_h", 64, 128, 32, 6, 2, 2),
    tcv!("tc_64x64x32_s6", 64, 64, 32, 6, 2, 2),
    tcv!("tc_64x64x32_s8", 64, 64, 32, 8, 2, 2),
    tcv!("tc_64x64x64_s4", 64, 64, 64, 4, 2, 2),
    tcv!("tc_64x128x64_s3w8", 64, 128, 64, 3, 2, 4),
    tcv!("tc_64x64x32_s6_h", 64, 64, 32, 6, 2, 2),
    tcv!("tc_64x128x64_s3_h", 64, 128, 64, 3, 2, 2),
    tcv!("tc_64x128x64_s3w16", 64, 128, 64, 3, 4, 4),
    tcv!("tc_64x256x64_s2w8", 64, 256, 64, 2, 2, 4),
    tcv!("tc_64x32x64_s4", 64, 32, 64, 4, 2, 2),
    tcv!("tc_64x64x64_s3w8", 64, 64, 64, 3, 2, 4),
    tcv!("tc_128x192x64_s2w16", 128, 192, 64, 2, 4, 4),
];

/// Fused gate+up GEMM with SwiGLU epilogue (kernels `dual_*`, prefill MLP): block tile bm x bn of the intermediate, bk-deep stages.
#[derive(Clone, Copy, Debug)]
pub struct DualVariant { pub name: &'static str, pub bm: usize, pub bn: usize, pub bk: usize, pub stages: usize, pub wm: usize, pub wn: usize }
impl DualVariant {
    pub fn threads(&self) -> usize { 32 * self.wm * self.wn }
    /// dynamic shared memory: the A tile plus the gate and up B tiles, per stage
    pub fn smem(&self) -> usize { self.stages * (self.bm + 2 * self.bn) * (self.bk + 8) * 2 }
}
pub const DUAL_VARIANTS: &[DualVariant] = &[
    DualVariant { name: "dual_128x64x32_s2", bm: 128, bn: 64, bk: 32, stages: 2, wm: 2, wn: 2 },
    DualVariant { name: "dual_64x64x32_s2", bm: 64, bn: 64, bk: 32, stages: 2, wm: 2, wn: 2 },
    DualVariant { name: "dual_128x32x32_s2", bm: 128, bn: 32, bk: 32, stages: 2, wm: 2, wn: 1 },
    DualVariant { name: "dual_128x64x32_s3", bm: 128, bn: 64, bk: 32, stages: 3, wm: 2, wn: 2 },
    DualVariant { name: "dual_64x64x32_s4", bm: 64, bn: 64, bk: 32, stages: 4, wm: 2, wn: 2 },
    DualVariant { name: "dual_64x64x32_s6", bm: 64, bn: 64, bk: 32, stages: 6, wm: 2, wn: 2 },
    DualVariant { name: "dual_64x128x32_s3", bm: 64, bn: 128, bk: 32, stages: 3, wm: 2, wn: 4 },
    DualVariant { name: "dual_64x64x32_s3", bm: 64, bn: 64, bk: 32, stages: 3, wm: 2, wn: 2 },
    DualVariant { name: "dual_64x64x64_s3", bm: 64, bn: 64, bk: 64, stages: 3, wm: 2, wn: 2 },
    DualVariant { name: "dual_64x128x64_s2", bm: 64, bn: 128, bk: 64, stages: 2, wm: 2, wn: 4 },
    DualVariant { name: "dual_64x128x64_s2w16", bm: 64, bn: 128, bk: 64, stages: 2, wm: 4, wn: 4 },
    DualVariant { name: "dual_128x96x64_s2w12", bm: 128, bn: 96, bk: 64, stages: 2, wm: 4, wn: 3 },
    DualVariant { name: "dual_128x64x64_s2w8", bm: 128, bn: 64, bk: 64, stages: 2, wm: 2, wn: 4 },
    DualVariant { name: "dual_256x64x32_s2w8", bm: 256, bn: 64, bk: 32, stages: 2, wm: 4, wn: 2 },
];

/// Decode GEMV variants: kernel name, warps per block, rows per warp, K / 256 or 0. 0 means any K % 256 == 0 (K is a kernel
/// argument); a nonzero kc means the kernel needs K == kc * 256 (the fixed-K `gv_*` candidates, fastest where they fit).
/// The shared-memory `gemv` kernel (any K % 256 == 0) is variant 0 and the bit-exact reference for the others.
pub const GEMV_VARIANTS: &[(&str, usize, usize, usize)] = &[
    ("gemv", 8, 1, 0),
    ("gvk_w8_r1_g8", 8, 1, 0), ("gvk_w8_r1_g12", 8, 1, 0), ("gvk_w8_r2_g8", 8, 2, 0), ("gvk_w8_r2_g12", 8, 2, 0),
    ("gvk_w4_r1_g8", 4, 1, 0), ("gvk_w4_r1_g12", 4, 1, 0), ("gvk_w4_r2_g8", 4, 2, 0), ("gvk_w16_r1_g8", 16, 1, 0),
    ("gv_w8_r1_k4", 8, 1, 4), ("gv_w8_r2_k4", 8, 2, 4), ("gv_w4_r1_k4", 4, 1, 4), ("gv_w16_r1_k4", 16, 1, 4),
    ("gv_w8_r1_k8", 8, 1, 8), ("gv_w8_r2_k8", 8, 2, 8), ("gv_w4_r1_k8", 4, 1, 8),
    ("gv_w8_r1_k14", 8, 1, 14), ("gv_w4_r1_k14", 4, 1, 14),
    ("gv_w8_r1_k10", 8, 1, 10), ("gv_w4_r1_k10", 4, 1, 10), ("gv_w8_r1_k16", 8, 1, 16), ("gv_w4_r1_k16", 4, 1, 16),
];

/// Prefill tile for the quantized matrices of a GGUF file (kernels `<name>_q4`, `_q5`, `_q6` and `_q8` in ferrix.cu, for sm_80+, and with `_odd` for a K that is
/// no multiple of 2048): block tile bm x bn x bk
/// with `st` stages of x and two of the unpacked weights. `mats` is 1, 2 for gate and up with SwiGLU (Q4_K and Q8_0 only), or 3 for up to three matrices of
/// any type that read the same x (one kernel, without the type).
pub struct QTile { pub name: &'static str, pub mats: usize, pub bm: usize, pub bn: usize, pub bk: usize, pub st: usize, pub wm: usize, pub wn: usize }
impl QTile {
    pub fn threads(&self) -> usize { 32 * self.wm * self.wn }
    pub fn smem(&self) -> usize { (self.st * self.bm + if self.mats == 2 { 4 } else { 2 } * self.bn) * (self.bk + 8) * 2 }
    /// Which kernel of Gpu::load_q_tiles is for matrices of K columns and type `ty`: 0 to 3 are Q4_K, Q5_K, Q6_K and Q8_0.
    pub fn kernel(&self, ty: usize, k: usize) -> usize { let at = if self.mats == 3 { 0 } else { ty }; if ty < 3 && k % 2048 != 0 { at + 4 } else { at } }
}
/// The first entry of each `mats` is the reference that the others must match bit for bit.
pub const Q_TILES: &[QTile] = &[
    QTile { name: "tq_64x128x64_s2w8", mats: 1, bm: 64, bn: 128, bk: 64, st: 2, wm: 2, wn: 4 },
    QTile { name: "tq_64x96x64_s2w12", mats: 1, bm: 64, bn: 96, bk: 64, st: 2, wm: 4, wn: 3 },
    QTile { name: "tq_64x64x64_s2w4", mats: 1, bm: 64, bn: 64, bk: 64, st: 2, wm: 2, wn: 2 },
    QTile { name: "tq_64x128x32_s2w8", mats: 1, bm: 64, bn: 128, bk: 32, st: 2, wm: 2, wn: 4 },
    QTile { name: "tq_64x64x32_s3w4", mats: 1, bm: 64, bn: 64, bk: 32, st: 3, wm: 2, wn: 2 },
    QTile { name: "tq_128x64x32_s2w4", mats: 1, bm: 128, bn: 64, bk: 32, st: 2, wm: 2, wn: 2 },
    QTile { name: "tq_128x128x64_s2w8", mats: 1, bm: 128, bn: 128, bk: 64, st: 2, wm: 2, wn: 4 },
    QTile { name: "tq_128x128x32_s2w8", mats: 1, bm: 128, bn: 128, bk: 32, st: 2, wm: 2, wn: 4 },
    QTile { name: "tq_192x128x64_s2w8", mats: 1, bm: 192, bn: 128, bk: 64, st: 2, wm: 4, wn: 2 },
    QTile { name: "tq_192x128x32_s2w8", mats: 1, bm: 192, bn: 128, bk: 32, st: 2, wm: 4, wn: 2 },
    QTile { name: "tq_128x192x64_s2w16", mats: 1, bm: 128, bn: 192, bk: 64, st: 2, wm: 4, wn: 4 },
    QTile { name: "dq_64x64x32_s2w4", mats: 2, bm: 64, bn: 64, bk: 32, st: 2, wm: 2, wn: 2 },
    QTile { name: "dq_64x48x32_s2w6", mats: 2, bm: 64, bn: 48, bk: 32, st: 2, wm: 2, wn: 3 },
    QTile { name: "dq_64x64x64_s2w8", mats: 2, bm: 64, bn: 64, bk: 64, st: 2, wm: 2, wn: 4 },
    QTile { name: "dq_128x64x32_s2w8", mats: 2, bm: 128, bn: 64, bk: 32, st: 2, wm: 2, wn: 4 },
    QTile { name: "dq_128x96x64_s2w12", mats: 2, bm: 128, bn: 96, bk: 64, st: 2, wm: 4, wn: 3 },
    QTile { name: "dq_192x64x64_s2w8", mats: 2, bm: 192, bn: 64, bk: 64, st: 2, wm: 4, wn: 2 },
    QTile { name: "dq_192x64x32_s2w8", mats: 2, bm: 192, bn: 64, bk: 32, st: 2, wm: 4, wn: 2 },
    QTile { name: "iq_64x128x64_s2w8", mats: 3, bm: 64, bn: 128, bk: 64, st: 2, wm: 2, wn: 4 },
    QTile { name: "iq_64x64x64_s2w4", mats: 3, bm: 64, bn: 64, bk: 64, st: 2, wm: 2, wn: 2 },
    QTile { name: "iq_128x64x32_s2w4", mats: 3, bm: 128, bn: 64, bk: 32, st: 2, wm: 2, wn: 2 },
    QTile { name: "iq_128x128x64_s2w8", mats: 3, bm: 128, bn: 128, bk: 64, st: 2, wm: 2, wn: 4 },
    QTile { name: "iq_128x128x32_s2w8", mats: 3, bm: 128, bn: 128, bk: 32, st: 2, wm: 2, wn: 4 },
    QTile { name: "iq_192x128x64_s2w8", mats: 3, bm: 192, bn: 128, bk: 64, st: 2, wm: 4, wn: 2 },
    QTile { name: "iq_192x128x32_s2w8", mats: 3, bm: 192, bn: 128, bk: 32, st: 2, wm: 4, wn: 2 },
    QTile { name: "iq_128x192x64_s2w16", mats: 3, bm: 128, bn: 192, bk: 64, st: 2, wm: 4, wn: 4 },
];

/// Decode kernels for the quantized matrices of a GGUF file and one request (`q_gemv_*`, `q_gemv3_*` and `q_swiglu_*` in ferrix.cu, for K = 2048 and 6144):
/// name, warps per block at K = 2048.
pub const Q_KERNELS: [(&str, usize); 2] = [("w8_r1", 8), ("w4_r2", 4)];
/// What the decode tuner times for each launch of quantized matrices: name, index in Q_KERNELS or Q8 or QT, blocks per SM.
pub const Q_VARIANTS: &[(&str, usize, usize)] = &[("q_w8_r1_x1", 0, 1), ("q_w8_r1_x2", 0, 2), ("q_w8_r1_x3", 0, 3), ("q_w8_r1_x128", 0, 128),
    ("q_w4_r2_x1", 1, 1), ("q_w4_r2_x2", 1, 2), ("q_w4_r2_x3", 1, 3), ("q_w4_r2_x128", 1, 128), ("q8_x1", Q8, 1), ("q8_x2", Q8, 2), ("q8_x3", Q8, 3), ("qt_x1", QT, 1), ("qt_x2", QT, 2), ("qt_x3", QT, 3)];
/// In Q_VARIANTS: the kernels for Q8_0, and those of QT_KERNELS.
pub const Q8: usize = Q_KERNELS.len();
pub const QT: usize = Q8 + 1;
/// Decode kernels for Q4_K, Q5_K and Q6_K matrices and up to eight requests (`qt_gemv_k*` and `qt_swiglu_k*` in ferrix.cu, for sm_80+): K / 256, warps per
/// block, and those of the kernel for gate and up with SwiGLU (Q4_K only), 0 if there is none. A matrix of a K without a kernel is held as fp16.
pub const QT_KERNELS: [(usize, usize, usize); 7] = [(4, 4, 4), (8, 8, 4), (10, 10, 10), (14, 7, 0), (16, 8, 0), (24, 8, 0), (36, 12, 0)];
/// The shared memory of one of them (QT_SMEM in ferrix.cu, for Q6_K, the largest, and for two matrices of Q4_K).
pub fn qt_smem(kc: usize, warps: usize, swiglu: bool) -> usize { if swiglu { warps * 2 * (2048 + 1024) + kc * 256 } else { warps * (3072 + 1024) + kc * 512 } }
/// Decode kernels for Q8_0 matrices (`q8_gemv_k*` and `q8_swiglu_k*` in ferrix.cu, for sm_80+): K / 256, warps per block, and whether there is one for gate
/// and up with SwiGLU. A matrix of another K is held as fp16.
pub const Q8_KERNELS: [(usize, usize, bool); 8] = [(4, 4, true), (8, 4, true), (10, 10, true), (14, 7, false), (16, 8, false), (24, 8, false), (36, 12, false), (32, 16, false)];
/// The matrices of one `q_gemv_*` or `qt_gemv*` launch (QDims in ferrix.cu): ggml type (1 = fp16), rows, the end of each one's range of blocks, whether y is
/// fp32, and how many of their first rows to multiply (0: all).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct QDims { pub ty: [i32; 3], pub n: [i32; 3], pub end: [i32; 3], pub f32: i32, pub first: i32 }
// SAFETY: eleven i32 without padding, the layout of the C struct
unsafe impl cudarc::driver::DeviceRepr for QDims {}

/// The part of an activation that this card has and the one it gets from the other, of `rows` rows: 32-bit words and places in a row (TradeDims in ferrix.cu).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct TradeDims { pub own: i32, pub own_at: i32, pub other: i32, pub other_at: i32, pub width: i32, pub rows: i32, pub cap: i32, pub way: i32 }
// SAFETY: eight i32 without padding, the layout of the C struct
unsafe impl cudarc::driver::DeviceRepr for TradeDims {}

/// dn_scan variants: kernel name, column slices per head, threads per block (64 / rows per thread x widest slice / 4).
pub const SCAN_VARIANTS: &[(&str, usize, usize)] = &[("dn_scan", 4, 128), ("dn_scan_s5", 5, 112), ("dn_scan_s7", 7, 80), ("dn_scan_s8", 8, 64),
    ("dn_scan_s3", 3, 176), ("dn_scan_s6", 6, 96), ("dn_scan_s8r2", 8, 128)];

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

#[derive(Clone)]
pub struct Gpu {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    pub module: Arc<CudaModule>,
    pub info: GpuInfo,
    /// "cubin sm_86" or "ptx compute_60 (JIT)"
    pub module_kind: String,
}

impl Gpu {
    /// Open the device named by FERRIX_GPU, or the first of two: unset = 0, digits = index, "GPU-<uuid>" = UUID (as nvidia-smi prints it).
    pub fn select() -> R<Self> { Self::new(Self::named()?.map_or(0, |c| c[0])) }

    /// Open the devices that a model may run on: those named by FERRIX_GPU, one or two with a comma between them. Unset: the card with the fastest memory, and
    /// the next one if it can work with that (tensor cores, a quarter of the speed).
    pub fn select_all() -> R<Vec<Self>> {
        if let Some(cards) = Self::named()? { return cards.into_iter().map(Self::new).collect(); }
        use cudarc::driver::{result::device, CudaContext};
        let mut cards = Vec::new();
        for i in 0..CudaContext::device_count()? {
            let d = device::get(i)?;
            let at = |a| unsafe { device::get_attribute(d, a) };
            let gbs = at(A::CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)? as f64 * at(A::CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH)? as f64;
            cards.push((i as usize, gbs, at(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?));
        }
        cards.sort_by(|a, b| b.1.total_cmp(&a.1));
        let Some(&(first, most, _)) = cards.first() else { return Err("no CUDA device".into()) };
        let mut open = vec![Self::new(first)?];
        for &(i, gbs, cc) in cards.iter().skip(1).take(1) { if cc >= 8 && open[0].tc_capable() && gbs * 4.0 >= most { open.push(Self::new(i)?); } }
        Ok(open)
    }

    /// The indices in FERRIX_GPU. None: it is not set. Every way to a card begins here.
    fn named() -> R<Option<Vec<usize>>> {
        // SAFETY: loading the driver's library runs nothing but its own start. Without it, cudarc panics at the first call
        if !unsafe { cudarc::driver::sys::is_culib_present() } { return Err("there is no NVIDIA driver on this machine (its library libcuda was not found): install it, and check with nvidia-smi".into()); }
        let Ok(list) = std::env::var("FERRIX_GPU") else { return Ok(None) };
        let cards = list.split(',').map(|s| Self::index_of(s.trim())).collect::<R<Vec<_>>>()?;
        if cards.len() > 2 || (cards.len() == 2 && cards[0] == cards[1]) { return Err(format!("FERRIX_GPU={list}: one card, or two different ones").into()); }
        Ok(Some(cards))
    }

    fn index_of(sel: &str) -> R<usize> {
        use cudarc::driver::{result::device, CudaContext};
        let n = CudaContext::device_count()? as usize;
        if let Ok(i) = sel.parse::<usize>() {
            if i < n { return Ok(i); }
            return Err(format!("FERRIX_GPU={sel}: only {n} CUDA device(s) present").into());
        }
        let want: String = sel.trim_start_matches("GPU-").replace('-', "").to_ascii_lowercase();
        let mut seen = Vec::new();
        for i in 0..n {
            let u = device::get_uuid(device::get(i as i32)?)?;
            let hex: String = u.bytes.iter().map(|b| format!("{:02x}", *b as u8)).collect();
            if hex == want { return Ok(i); }
            seen.push(format!("{i}=GPU-{}", hex.get(0..8).unwrap_or("")));
        }
        Err(format!("FERRIX_GPU={sel}: no device with that UUID (present: {})", seen.join(", ")).into())
    }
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
            None if arch < PTX_ARCH => return Err(format!("{} is older than this build supports (compute capability {}.{}): it was made with CUDA 13, which has dropped Pascal and Volta. Build Ferrix with CUDA 12.9", info.name, cc.0, cc.1).into()),
            None => (Ptx::from_src(PTX), format!("ptx compute_{PTX_ARCH} (JIT)")),
        };
        let module = ctx.load_module(ptx)?;
        let stream = ctx.new_stream()?; // not the default stream: CUDA cannot capture a graph on it (decode graph, graph.rs)
        Ok(Self { ctx, stream, module, info, module_kind })
    }

    /// The mma kernel only exists in sm_80+ cubins; the PTX (JIT) contains an empty stub.
    pub fn tc_capable(&self) -> bool {
        self.info.cc.0 >= 8 && self.module_kind.starts_with("cubin")
    }

    /// Largest dynamic shared-memory block this card allows with an opt-in, in bytes (48 KB default on every card).
    pub fn smem_optin(&self) -> R<usize> { Ok(self.ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as usize) }

    /// Load every tile variant that fits this GPU's shared memory (opt-in limit), raising each kernel's dynamic smem cap.
    pub fn load_tc_variants(&self) -> R<Vec<Option<CudaFunction>>> {
        let optin = self.ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as usize;
        TC_VARIANTS
            .iter()
            .map(|v| -> R<Option<CudaFunction>> {
                if !self.tc_capable() || v.smem() > optin { return Ok(None); }
                let f = self.func(v.name)?;
                f.set_attribute(cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, v.smem() as i32)?;
                Ok(Some(f))
            })
            .collect()
    }

    /// Load every fused gate+up variant that fits this GPU's shared memory (opt-in limit), raising each kernel's dynamic smem cap.
    pub fn load_dual_variants(&self) -> R<Vec<Option<CudaFunction>>> {
        let optin = self.ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as usize;
        DUAL_VARIANTS
            .iter()
            .map(|v| -> R<Option<CudaFunction>> {
                if !self.tc_capable() || v.smem() > optin { return Ok(None); }
                let f = self.func(v.name)?;
                f.set_attribute(cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, v.smem() as i32)?;
                Ok(Some(f))
            })
            .collect()
    }

    /// The kernels of every Q_TILES entry that fits this GPU, for Q4_K, Q5_K, Q6_K and Q8_0, and `_odd` ones for the first three (QTile::kernel); a tile of three
    /// matrices has one kernel instead of four, in the first place.
    pub fn load_q_tiles(&self) -> R<Vec<[Option<CudaFunction>; 7]>> {
        let optin = self.ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as usize;
        let one = |v: &QTile, ty: &str, odd: &str| -> R<Option<CudaFunction>> {
            if !self.tc_capable() || v.smem() > optin || (v.mats == 2 && ty != "_q4" && ty != "_q8") || (v.mats == 3 && ty != "_q4") { return Ok(None); }
            let f = self.func(&format!("{}{}{odd}", v.name, if v.mats == 3 { "" } else { ty }))?;
            f.set_attribute(cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, v.smem() as i32)?;
            Ok(Some(f))
        };
        Q_TILES.iter().map(|v| Ok([one(v, "_q4", "")?, one(v, "_q5", "")?, one(v, "_q6", "")?, one(v, "_q8", "")?, one(v, "_q4", "_odd")?, one(v, "_q5", "_odd")?, one(v, "_q6", "_odd")?])).collect()
    }

    /// Launch quantized tile `v`: Y[m,n] = X[m,k] W[n,k]^T, or silu(X W^T) * (X Wu^T) for a tile of two matrices.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_q_tile(&self, f: &CudaFunction, v: &QTile, x: &cudarc::driver::CudaSlice<u16>, w: &cudarc::driver::CudaSlice<u8>, wu: &cudarc::driver::CudaSlice<u8>,
                         y: &mut cudarc::driver::CudaSlice<u16>, m: usize, n: usize, k: usize) -> R<()> {
        let (mi, ni, ki) = (m as i32, n as i32, k as i32);
        let cfg = cudarc::driver::LaunchConfig { grid_dim: (n.div_ceil(v.bn) as u32, m.div_ceil(v.bm) as u32, 1), block_dim: (v.threads() as u32, 1, 1), shared_mem_bytes: v.smem() as u32 };
        use cudarc::driver::PushKernelArg;
        let mut lb = self.stream.launch_builder(f);
        lb.arg(x).arg(w).arg(wu).arg(&mut *y).arg(&mi).arg(&ni).arg(&ki);
        unsafe { lb.launch(cfg)?; }
        Ok(())
    }

    /// Launch quantized tile `v` of three matrices: ys[i] = X[m,k] ws[i]^T, with their ggml types and rows in `d` (its `end` is set here).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_q3_tile(&self, f: &CudaFunction, v: &QTile, x: &cudarc::driver::CudaSlice<u16>, ws: [&cudarc::driver::CudaSlice<u8>; 3], ys: [&mut cudarc::driver::CudaSlice<u16>; 3],
                          mut d: QDims, m: usize, k: usize) -> R<()> {
        use cudarc::driver::PushKernelArg;
        let (mi, ki, mut blocks) = (m as i32, k as i32, 0);
        for i in 0..3 { blocks += (d.n[i] as usize).div_ceil(v.bn) as i32; d.end[i] = blocks; }
        let cfg = cudarc::driver::LaunchConfig { grid_dim: (blocks as u32, m.div_ceil(v.bm) as u32, 1), block_dim: (v.threads() as u32, 1, 1), shared_mem_bytes: v.smem() as u32 };
        let mut lb = self.stream.launch_builder(f);
        lb.arg(x).arg(ws[0]).arg(ws[1]).arg(ws[2]);
        for y in ys { lb.arg(y); }
        lb.arg(&mi).arg(&ki).arg(&d);
        unsafe { lb.launch(cfg)?; }
        Ok(())
    }

    /// Launch fused gate+up variant `v`: Y[m,n] = silu(X Wg^T) * (X Wu^T) with n = intermediate size and k = hidden size.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dual(&self, f: &CudaFunction, v: &DualVariant, x: &cudarc::driver::CudaSlice<u16>, wg: &cudarc::driver::CudaSlice<u8>,
                       wu: &cudarc::driver::CudaSlice<u8>, y: &mut cudarc::driver::CudaSlice<u16>, m: usize, n: usize, k: usize) -> R<()> {
        use cudarc::driver::PushKernelArg;
        let (mi, ni, ki) = (m as i32, n as i32, k as i32);
        let cfg = cudarc::driver::LaunchConfig { grid_dim: (n.div_ceil(v.bn) as u32, m.div_ceil(v.bm) as u32, 1), block_dim: (v.threads() as u32, 1, 1), shared_mem_bytes: v.smem() as u32 };
        let mut lb = self.stream.launch_builder(f);
        lb.arg(x).arg(wg).arg(wu).arg(&mut *y).arg(&mi).arg(&ni).arg(&ki);
        unsafe { lb.launch(cfg)?; }
        Ok(())
    }

    /// Launch tile variant `v` for Y[m,n] = X[m,k] W[n,k]^T; split-K variants add the fixed-order reduction. `ws` is the
    /// split-K workspace (SPLITK_WS_FLOATS floats). Returns Ok(false) without launching if the variant cannot run this shape.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_tc(&self, f: &CudaFunction, reduce: &CudaFunction, v: &TcVariant, x: &cudarc::driver::CudaSlice<u16>, w: &cudarc::driver::CudaSlice<u8>,
                     y: &mut cudarc::driver::CudaSlice<u16>, ws: &mut cudarc::driver::CudaSlice<f32>, m: usize, n: usize, k: usize) -> R<bool> {
        use cudarc::driver::PushKernelArg;
        if k % v.bk != 0 || n % 2 != 0 || (v.splits > 1 && (v.splits * m * n > SPLITK_WS_FLOATS || k / v.bk < v.splits)) { return Ok(false); }
        let (mi, ni, ki) = (m as i32, n as i32, k as i32);
        let cfg = cudarc::driver::LaunchConfig { grid_dim: (n.div_ceil(v.bn) as u32, m.div_ceil(v.bm) as u32, v.splits as u32), block_dim: (v.threads() as u32, 1, 1), shared_mem_bytes: v.smem() as u32 };
        let mut lb = self.stream.launch_builder(f);
        lb.arg(x).arg(w).arg(&mut *y).arg(&mut *ws).arg(&mi).arg(&ni).arg(&ki);
        unsafe { lb.launch(cfg)?; }
        if v.splits > 1 {
            let (si, blocks) = (v.splits as i32, (m * n / 2).div_ceil(256).min(4096) as u32);
            let mut rb = self.stream.launch_builder(reduce);
            rb.arg(&*ws).arg(&mut *y).arg(&mi).arg(&ni).arg(&si);
            unsafe { rb.launch(cudarc::driver::LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?; }
        }
        Ok(true)
    }

    pub fn func(&self, name: &str) -> R<CudaFunction> {
        Ok(self.module.load_function(name)?)
    }

    /// A kernel for tensor cores whose launches bring `smem` bytes of shared memory. Another card never launches it.
    pub fn func_smem(&self, name: &str, smem: usize) -> R<CudaFunction> {
        let f = self.func(name)?;
        if self.tc_capable() { f.set_attribute(cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)?; }
        Ok(f)
    }

    /// Upload `host`, read it back and compare the bytes (#51, #64). On the RTX 3060 the GPU copy path flipped one bit in
    /// about 1 of every 1.6 GB copied, so a copy that reads back wrong is uploaded again, up to UPLOAD_TRIES times. The
    /// compare is bitwise: NaN and -0.0 are checked as they are stored.
    pub fn upload_verified<T: cudarc::driver::DeviceRepr>(&self, name: &str, host: &[T]) -> R<cudarc::driver::CudaSlice<T>> {
        for attempt in 1..=UPLOAD_TRIES {
            let dev = self.stream.clone_htod(host)?;
            self.stream.synchronize()?;
            let back = self.stream.clone_dtoh(&dev)?;
            self.stream.synchronize()?;
            if as_bytes(&back) == as_bytes(host) { return Ok(dev); }
            eprintln!("ferrix: {name} read back wrong (try {attempt} of {UPLOAD_TRIES})");
        }
        Err(format!("{name}: upload read back wrong {UPLOAD_TRIES} times").into())
    }

    /// Read a device buffer to the host. A device-to-host copy can flip one bit (issue #64) while the device data stays right, so
    /// the value is kept only when two reads agree; a third read decides when the first two differ.
    pub fn read_verified<T: cudarc::driver::DeviceRepr + PartialEq>(&self, name: &str, dev: &cudarc::driver::CudaSlice<T>) -> R<Vec<T>> {
        let a = self.stream.clone_dtoh(dev)?;
        let b = self.stream.clone_dtoh(dev)?;
        if a == b { return Ok(a); }
        let c = self.stream.clone_dtoh(dev)?;
        if c == a || c == b {
            eprintln!("ferrix: {name} read back faulted once; kept the value that two reads agreed on");
            return Ok(c);
        }
        Err(format!("{name}: three reads of one device buffer all differ").into())
    }

    /// Value `i` of a buffer, read as `read_verified` reads.
    pub fn read_one(&self, name: &str, dev: &cudarc::driver::CudaSlice<f32>, i: usize) -> R<f32> {
        let read = || -> R<u32> { Ok(self.stream.clone_dtoh(&dev.slice(i..i + 1))?[0].to_bits()) };
        let (a, b) = (read()?, read()?);
        if a == b { return Ok(f32::from_bits(a)); }
        let c = read()?;
        if c == a || c == b { Ok(f32::from_bits(c)) } else { Err(format!("{name}: three reads of one device buffer all differ").into()) }
    }

    /// Copy token ids, and what goes with them, to the device and check the copy by reading it back. A host-to-device copy can flip one bit (issue #64),
    /// so a mismatch is copied again, up to UPLOAD_TRIES times.
    pub fn ids_upload_verified(&self, host: &[i32], dev: &mut cudarc::driver::CudaSlice<i32>) -> R { self.put_verified("token ids", host, dev) }

    /// Write `host` to the start of `dev` and compare what arrived.
    pub fn put_verified<T: cudarc::driver::DeviceRepr + Clone + Default + PartialEq>(&self, what: &str, host: &[T], dev: &mut cudarc::driver::CudaSlice<T>) -> R {
        for attempt in 1..=UPLOAD_TRIES {
            self.stream.memcpy_htod(host, &mut dev.slice_mut(..host.len()))?;
            self.stream.synchronize()?;
            let back = self.stream.clone_dtoh(&dev.slice(..host.len()))?;
            if back == *host { return Ok(()); }
            eprintln!("ferrix: {what} read back wrong (try {attempt} of {UPLOAD_TRIES})");
        }
        Err(format!("{what}: upload read back wrong {UPLOAD_TRIES} times").into())
    }

    pub fn vram_used(&self) -> R<usize> {
        let (free, total) = self.ctx.mem_get_info()?;
        Ok(total - free)
    }

    pub fn vram_free(&self) -> R<usize> { Ok(self.ctx.mem_get_info()?.0) }
}

/// A large page of the host.
pub const HUGE: usize = 2 << 20;
/// Page-locked memory of the host that every card reaches.
/// `own`: allocated here and registered with the driver, not by it.
pub struct HostMem { ptr: *mut u8, bytes: usize, own: Option<std::alloc::Layout> }
// SAFETY: the allocation belongs to the driver, not to a thread, and only this struct points to it
unsafe impl Send for HostMem {}
// SAFETY: a shared one gives its address and single words; whoever writes through the address answers for that
unsafe impl Sync for HostMem {}

impl HostMem {
    pub fn new(gpu: &Gpu, bytes: usize) -> R<Self> {
        let m = Self::raw(gpu, bytes)?;
        // SAFETY: the allocation has `bytes` bytes
        unsafe { m.ptr.write_bytes(0, bytes); }
        Ok(m)
    }

    /// `new` for memory that is written before it is read: not cleared.
    pub fn raw(gpu: &Gpu, bytes: usize) -> R<Self> {
        use cudarc::driver::{result, sys};
        gpu.ctx.bind_to_thread()?;
        let ptr = unsafe { result::malloc_host(bytes, sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP)? } as *mut u8;
        Ok(Self { ptr, bytes, own: None })
    }

    /// `raw` in pages of 2 MiB where the system gives them: a CPU core that walks through many MiB finds its way there twice as fast as in the driver's
    /// 4 KiB pages. `touch` gets the address and must write to every page, on the CPUs that will use it: that decides which memory it is.
    pub fn huge(gpu: &Gpu, bytes: usize, touch: impl FnOnce(u64)) -> R<Self> {
        use cudarc::driver::sys;
        let own = std::alloc::Layout::from_size_align(bytes.max(1).next_multiple_of(HUGE), HUGE)?;
        // SAFETY: the size is not 0
        let ptr = unsafe { std::alloc::alloc(own) };
        if ptr.is_null() { return Err(format!("no memory for {} MiB", bytes >> 20).into()); }
        #[cfg(target_os = "linux")]
        {
            unsafe extern "C" { fn madvise(at: *mut u8, bytes: usize, advice: i32) -> i32; }
            // SAFETY: the allocation above. 14 is MADV_HUGEPAGE; without it the pages are small and the rest works as well
            unsafe { madvise(ptr, own.size(), 14); }
        }
        touch(ptr as u64);
        gpu.ctx.bind_to_thread()?;
        // SAFETY: as above
        if let Err(e) = unsafe { sys::cuMemHostRegister_v2(ptr as *mut _, own.size(), sys::CU_MEMHOSTREGISTER_PORTABLE | sys::CU_MEMHOSTREGISTER_DEVICEMAP) }.result() {
            unsafe { std::alloc::dealloc(ptr, own); }
            return Err(e.into());
        }
        Ok(Self { ptr, bytes, own: Some(own) })
    }

    /// `huge` that four threads clear: about 3 ms for 16 MiB, where `raw` takes 9 to 14. For memory that is needed while somebody waits.
    pub fn quick(gpu: &Gpu, bytes: usize) -> R<Self> {
        let part = bytes.max(1).next_multiple_of(HUGE).div_ceil(4);
        Self::huge(gpu, bytes, |at| std::thread::scope(|s| {
            for i in 0..4 {
                let (from, to) = ((i * part).min(bytes), ((i + 1) * part).min(bytes));
                // SAFETY: a part of the allocation that no other thread writes
                s.spawn(move || unsafe { (at as *mut u8).add(from).write_bytes(0, to - from) });
            }
        }))
    }

    pub fn len(&self) -> usize { self.bytes }

    pub fn words_len(&self) -> usize { self.bytes / 4 }

    /// Where it is, for kernels too.
    pub fn at(&self) -> u64 { self.ptr as u64 }

    /// Word `i`, which a kernel may have written.
    pub fn word(&self, i: usize) -> u32 {
        assert!(i * 4 < self.bytes);
        // SAFETY: in range, aligned and initialized
        unsafe { (self.ptr as *const u32).add(i).read_volatile() }
    }

    pub fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the whole allocation, initialized; &mut self: no other reference to it
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.bytes) }
    }

    /// The first `n` words.
    pub fn words(&mut self, n: usize) -> &mut [f32] {
        assert!(n * 4 <= self.bytes);
        // SAFETY: in range, aligned (page-locked memory starts at a page) and initialized; &mut self: no other reference to it
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut f32, n) }
    }
}

impl Drop for HostMem {
    fn drop(&mut self) {
        // SAFETY: allocated in `raw` or `huge`, and nothing uses it any more
        match self.own {
            Some(own) => unsafe { let _ = cudarc::driver::sys::cuMemHostUnregister(self.ptr as *mut _); std::alloc::dealloc(self.ptr, own); },
            None => { let _ = unsafe { cudarc::driver::result::free_host(self.ptr as *mut _) }; }
        }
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
