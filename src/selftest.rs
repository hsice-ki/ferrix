//! Kernel-level self tests on random data, run before any model run.
//! gemm-test: fp32 CUDA-core GEMM and tensor-core GEMM vs an f64 host reference on sampled outputs,
//! over the model's real shapes plus awkward ones (M not a multiple of the tile, N = 16), with timing.
use crate::gpu::{Gpu, R};
use crate::metrics;
use cudarc::driver::{sys::CUevent_flags, PushKernelArg};
use serde_json::{json, Value};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f(&mut self) -> f32 { (self.next() >> 40) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0 }
    fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
}
fn to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
}
fn from_bf16(u: u16) -> f64 { f32::from_bits((u as u32) << 16) as f64 }

pub fn gemm_test(label: &str) -> R {
    let g = Gpu::new(0)?;
    let (f32k, tck) = (g.func("gemm")?, g.func("gemm_tc")?);
    let tc = g.tc_capable();
    println!("gpu {} | module {} | tensor-core path {}", g.info.name, g.module_kind, if tc { "ON" } else { "OFF (arch/module)" });
    let shapes: [(usize, usize, usize); 9] = [
        (5, 16, 1024), (70, 200, 256), (65, 4096, 1024), (128, 6144, 1024), (512, 6144, 1024),
        (512, 3584, 1024), (512, 1024, 3584), (300, 1024, 2048), (512, 2048, 1024),
    ];
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let mut rows = Vec::new();
    let mut all_pass = true;
    println!("{:<18} {:>10} {:>10} {:>10} | {:>9} {:>9} {:>7} | {:>9} {:>9}", "M,N,K", "relL2 fp32", "relL2 tc", "tc-vs-fp32", "fp32 ms", "tc ms", "speedup", "fp32 GF/s", "tc GF/s");
    for &(m, n, k) in &shapes {
        let x: Vec<u16> = (0..m * k).map(|_| to_bf16(rng.f())).collect();
        let w: Vec<u16> = (0..n * k).map(|_| to_bf16(rng.f())).collect();
        let (dx, dw) = (g.stream.clone_htod(&x)?, g.stream.clone_htod(&w)?);
        let mut y1 = g.stream.alloc_zeros::<u16>(m * n)?;
        let mut y2 = g.stream.alloc_zeros::<u16>(m * n)?;
        let (mi, ni, ki) = (m as i32, n as i32, k as i32);
        let run32 = |y: &mut cudarc::driver::CudaSlice<u16>| -> R { launch!(g, f32k, (n.div_ceil(64), m.div_ceil(64)), 256, 0; &dx, &dw, y, &mi, &ni, &ki) };
        let runtc = |y: &mut cudarc::driver::CudaSlice<u16>| -> R { launch!(g, tck, (n.div_ceil(64), m.div_ceil(64)), 128, 0; &dx, &dw, y, &mi, &ni, &ki) };
        run32(&mut y1)?;
        if tc { runtc(&mut y2)?; }
        g.stream.synchronize()?;
        let (h1, h2) = (g.stream.clone_dtoh(&y1)?, g.stream.clone_dtoh(&y2)?);
        // sampled f64 reference: all columns of a few rows incl. first and last, plus random entries
        let mut pts: Vec<(usize, usize)> = Vec::new();
        for r in [0, m - 1, m / 2] { for c in 0..n.min(96) { pts.push((r, c)); } }
        for _ in 0..512 { pts.push((rng.below(m), rng.below(n))); }
        let (mut e1, mut e2, mut nr) = (0f64, 0f64, 0f64);
        for &(r, c) in &pts {
            let refv: f64 = (0..k).map(|i| from_bf16(x[r * k + i]) * from_bf16(w[c * k + i])).sum();
            e1 += (from_bf16(h1[r * n + c]) - refv).powi(2);
            e2 += (from_bf16(h2[r * n + c]) - refv).powi(2);
            nr += refv * refv;
        }
        let (rel1, rel2) = ((e1 / nr).sqrt(), (e2 / nr).sqrt());
        let maxdiff = if tc { h1.iter().zip(&h2).map(|(a, b)| (from_bf16(*a) - from_bf16(*b)).abs()).fold(0.0, f64::max) } else { 0.0 };
        let scale = (nr / pts.len() as f64).sqrt();
        // time: warm-up then 20 launches between one event pair
        let time = |f: &dyn Fn(&mut cudarc::driver::CudaSlice<u16>) -> R, y: &mut cudarc::driver::CudaSlice<u16>| -> R<f64> {
            for _ in 0..50 { f(y)?; } // long warm-up; tiny shapes are one-block latency bound regardless (FINDINGS F5)
            let a = g.stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
            for _ in 0..20 { f(y)?; }
            let b = g.stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
            b.synchronize()?;
            Ok(a.elapsed_ms(&b)? as f64 / 20.0)
        };
        let t1 = time(&run32, &mut y1)?;
        let t2 = if tc { time(&runtc, &mut y2)? } else { f64::NAN };
        let fl = 2.0 * (m * n * k) as f64;
        // pass: tensor-core error must be about the fp32 kernel's error (both are bf16-output limited), and finite
        let pass = !tc || (rel2.is_finite() && rel2 <= rel1 * 1.5 + 1e-4);
        all_pass &= pass;
        println!("{:<18} {:>10.5} {:>10.5} {:>10.5} | {:>9.4} {:>9.4} {:>6.1}x | {:>9.0} {:>9.0} {}", format!("{m},{n},{k}"), rel1, rel2, maxdiff / scale.max(1e-30), t1, t2, t1 / t2, fl / t1 / 1e6, fl / t2 / 1e6, if pass { "" } else { "FAIL" });
        rows.push(json!({"m": m, "n": n, "k": k, "fp32": {"rel_l2": rel1, "ms": t1, "gflop_s": fl / t1 / 1e6},
            "tc": {"rel_l2": rel2, "ms": t2, "gflop_s": fl / t2 / 1e6}, "tc_vs_fp32_max_abs_over_rms": maxdiff / scale.max(1e-30), "sampled_points": pts.len(), "pass": pass}));
    }
    let mut row = metrics::header(label, "gemm-test", &g.info, &g.module_kind);
    row["tc_path"] = Value::Bool(tc);
    row["shapes"] = Value::Array(rows);
    row["pass"] = Value::Bool(all_pass);
    metrics::append("results/kernels.jsonl", &row)?;
    println!("{}", if all_pass { "PASS" } else { "FAIL" });
    if all_pass { Ok(()) } else { Err("gemm-test failed".into()) }
}
