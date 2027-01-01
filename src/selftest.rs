//! Kernel-level self tests on random data, run before any model run.
//! gemm-test: fp32 CUDA-core GEMM and tensor-core GEMM vs an f64 host reference on sampled outputs,
//! over the model's real shapes plus awkward ones (M not a multiple of the tile, N = 16), with timing.
use crate::gpu::{Gpu, R};
use crate::model::{Engine, Prompt, CHUNK_REF, CHUNK_STEP, TMAX, TMAX_CAP};
use crate::rules::{Editor, Edits, Known, TOP};
use crate::sched::{Request, Sched};
/// Most keys the simple attention kernel can score on sm_86: 4 bytes per key and its static part fill the 99 KB of shared memory a block may use.
const SIMPLE_KEYS: usize = 25_056;
use crate::metrics;
use crate::sample::{draw, Sampler, Sampling, STATE_WORDS};
use crate::weights::{f16_bits, f16_value};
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

pub fn gemm_test(label: &str) -> R {
    let g = Gpu::select()?;
    let v = &crate::gpu::TC_VARIANTS[crate::model::tc_ref_index(1)];
    let (f32k, tck, ws) = (g.func("gemm")?, g.func(v.name)?, g.stream.alloc_zeros::<f32>(1)?);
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
        let x: Vec<u16> = (0..m * k).map(|_| f16_bits(rng.f())).collect();
        let w: Vec<u16> = (0..n * k).map(|_| f16_bits(rng.f())).collect();
        let (dx, dw) = (g.stream.clone_htod(&x)?, g.stream.clone_htod(&w)?);
        let mut y1 = g.stream.alloc_zeros::<u16>(m * n)?;
        let mut y2 = g.stream.alloc_zeros::<u16>(m * n)?;
        let (mi, ni, ki) = (m as i32, n as i32, k as i32);
        let run32 = |y: &mut cudarc::driver::CudaSlice<u16>| -> R { launch!(g, f32k, (n.div_ceil(64), m.div_ceil(64)), 256, 0; &dx, &dw, y, &mi, &ni, &ki) };
        let runtc = |y: &mut cudarc::driver::CudaSlice<u16>| -> R { launch!(g, tck, (n.div_ceil(v.bn), m.div_ceil(v.bm)), v.threads(), v.smem(); &dx, &dw, y, &ws, &mi, &ni, &ki) };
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
            let refv: f64 = (0..k).map(|i| f16_value(x[r * k + i]) * f16_value(w[c * k + i])).sum();
            e1 += (f16_value(h1[r * n + c]) - refv).powi(2);
            e2 += (f16_value(h2[r * n + c]) - refv).powi(2);
            nr += refv * refv;
        }
        let (rel1, rel2) = ((e1 / nr).sqrt(), (e2 / nr).sqrt());
        let maxdiff = if tc { h1.iter().zip(&h2).map(|(a, b)| (f16_value(*a) - f16_value(*b)).abs()).fold(0.0, f64::max) } else { 0.0 };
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
        let pass = !tc || rel2 <= 0.0007; // sums of 64 products in fp16 cost 0.0005, rounding the output to fp16 0.0002 (a NaN fails too)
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

fn gauss(r: &mut Rng) -> f32 {
    let (u1, u2) = ((r.f() as f64 * 0.5 + 0.5).max(1e-12), r.f() as f64 * 0.5 + 0.5);
    ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
}

/// Host f64 gated delta rule (same math as the recurrent kernel and HF torch_recurrent_gated_delta_rule). Value head hh reads
/// key head hh / (h / hk); the qkv row is [q: hk x 128][k: hk x 128][v: h x 128].
fn ref_deltanet(qkv: &[u16], a: &[u16], bt: &[u16], a_log: &[f32], dt: &[f32], t: usize, h: usize, hk: usize) -> (Vec<f64>, Vec<f64>) {
    let mut out = vec![0f64; t * h * 128];
    let mut sall = vec![0f64; h * 128 * 128];
    let rowlen = (2 * hk + h) * 128;
    let rr = h / hk;
    for hh in 0..h {
        let kh = hh / rr;
        let s = &mut sall[hh * 128 * 128..(hh + 1) * 128 * 128];
        for tt in 0..t {
            let r = &qkv[tt * rowlen..(tt + 1) * rowlen];
            let q: Vec<f64> = (0..128).map(|d| f16_value(r[kh * 128 + d])).collect();
            let k: Vec<f64> = (0..128).map(|d| f16_value(r[hk * 128 + kh * 128 + d])).collect();
            let v: Vec<f64> = (0..128).map(|d| f16_value(r[2 * hk * 128 + hh * 128 + d])).collect();
            let qs = 1.0 / (q.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt() / (128f64).sqrt();
            let ks = 1.0 / (k.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
            let x = f16_value(a[tt * h + hh]) + dt[hh] as f64;
            let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
            let decay = (-(a_log[hh] as f64).exp() * sp).exp();
            let beta = 1.0 / (1.0 + (-f16_value(bt[tt * h + hh])).exp());
            for x in s.iter_mut() { *x *= decay; }
            for c in 0..128 {
                let kv: f64 = (0..128).map(|i| s[i * 128 + c] * k[i] * ks).sum();
                let delta = (v[c] - kv) * beta;
                for i in 0..128 { s[i * 128 + c] += k[i] * ks * delta; }
                out[(tt * h + hh) * 128 + c] = (0..128).map(|i| s[i * 128 + c] * q[i] * qs).sum();
            }
        }
    }
    (out, sall)
}

/// One DeltaNet head layout (h value heads over hk key heads): chunked prefill kernels vs the recurrent kernel vs an f64 host
/// reference, random gates and inputs, including state carry across two calls (split) and partial chunks.
fn deltanet_case(g: &Gpu, mut rng: Rng, h: usize, hk: usize, rows: &mut Vec<Value>) -> R<bool> {
    let (rec, prep, chunk, scan) = (g.func("deltanet")?, g.func("dn_prep_qkv")?, g.func("dn_chunk")?, g.func("dn_scan")?);
    let (conv_k, conv_state_k, conv_prep) = (g.func("conv_silu")?, g.func("conv_state")?, g.func("dn_conv_prep")?);
    let rowlen = (2 * hk + h) * 128;
    let hki = hk as i32;
    // (tokens, split point or 0): split runs the same tokens as two calls, carrying the state
    let cases: [(usize, usize); 7] = [(5, 0), (64, 0), (100, 0), (200, 130), (300, 128), (512, 0), (333, 77)];
    let a_log: Vec<f32> = (0..h).map(|_| (0.01 + rng.f().abs() * 15.99).ln()).collect();
    let dt: Vec<f32> = (0..h).map(|_| gauss(&mut rng) * 0.5).collect();
    let (d_alog, d_dt) = (g.stream.clone_htod(&a_log)?, g.stream.clone_htod(&dt)?);
    let mut pass_all = true;
    println!("{:<12} {:>12} {:>12} | {:>11} {:>11} | {:>9} {:>9} {:>7}", "T (split)", "out chunk", "out recur", "state chunk", "state recur", "chunk ms", "recur ms", "speedup");
    for &(t, split) in &cases {
        let qkv: Vec<u16> = (0..t * rowlen).map(|_| f16_bits(gauss(&mut rng))).collect();
        let a: Vec<u16> = (0..t * h).map(|_| f16_bits(gauss(&mut rng) * 2.0)).collect();
        let bt: Vec<u16> = (0..t * h).map(|_| f16_bits(gauss(&mut rng))).collect();
        let (dqkv, da, db) = (g.stream.clone_htod(&qkv)?, g.stream.clone_htod(&a)?, g.stream.clone_htod(&bt)?);
        let mk = |n: usize| g.stream.alloc_zeros::<f32>(n);
        let (mut dq, mut dk, mut dv, mut du, mut dw) = (mk(h * t * 128)?, mk(h * t * 128)?, mk(h * t * 128)?, mk(h * t * 128)?, mk(h * t * 128)?);
        let (mut dg, mut dbeta, mut dcum) = (mk(h * t)?, mk(h * t)?, mk(h * t)?);
        let (mut daq, mut dcl) = (mk(h * t.div_ceil(64) * 64 * 64)?, mk(h * t.div_ceil(64))?);
        let mut s_chunk = mk(h * 128 * 128)?;
        let mut s_rec = mk(h * 128 * 128)?;
        let mut o_chunk = g.stream.alloc_zeros::<u16>(t * h * 128)?;
        let mut o_rec = g.stream.alloc_zeros::<u16>(t * h * 128)?;
        let hi = h as i32;
        let spans: Vec<(usize, usize)> = if split == 0 { vec![(0, t)] } else { vec![(0, split), (split, t)] };
        for &(s0, s1) in &spans {
            let n = s1 - s0;
            let ni = n as i32;
            let (qv, av, bv) = (dqkv.slice(s0 * rowlen..s1 * rowlen), da.slice(s0 * h..s1 * h), db.slice(s0 * h..s1 * h));
            // chunked: scratch is sized for the whole test so any n fits
            launch!(g, prep, (n, h), 128, 0; &qv, &av, &bv, &d_alog, &d_dt, &mut dq, &mut dk, &mut dv, &mut dg, &mut dbeta, &ni, &hi, &hki)?;
            launch!(g, chunk, (h, n.div_ceil(64)), 128, 0; &dq, &dk, &dv, &dg, &dbeta, &mut du, &mut dw, &mut daq, &mut dcum, &mut dcl, &ni, &hi)?;
            let mut ov = o_chunk.slice_mut(s0 * h * 128..s1 * h * 128);
            launch!(g, scan, (h, 4), 128, 0; &dq, &dk, &du, &dw, &daq, &dcum, &dcl, &mut s_chunk, &mut ov, &ni, &hi)?;
            let mut ov2 = o_rec.slice_mut(s0 * h * 128..s1 * h * 128);
            launch!(g, rec, (h, 4), 32, 0; &qv, &av, &bv, &d_alog, &d_dt, &mut s_rec, &mut ov2, &ni, &hi, &hki)?;
        }
        g.stream.synchronize()?;
        let (hc, hr) = (g.stream.clone_dtoh(&o_chunk)?, g.stream.clone_dtoh(&o_rec)?);
        let (sc, sr) = (g.stream.clone_dtoh(&s_chunk)?, g.stream.clone_dtoh(&s_rec)?);
        let (ro, rs) = ref_deltanet(&qkv, &a, &bt, &a_log, &dt, t, h, hk);
        let rel = |x: f64, y: f64, acc: &mut (f64, f64)| { acc.0 += (x - y).powi(2); acc.1 += y * y; };
        let (mut oc, mut or_, mut s_c, mut s_r) = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0));
        for i in 0..ro.len() { rel(f16_value(hc[i]), ro[i], &mut oc); rel(f16_value(hr[i]), ro[i], &mut or_); }
        for i in 0..rs.len() { rel(sc[i] as f64, rs[i], &mut s_c); rel(sr[i] as f64, rs[i], &mut s_r); }
        let f = |a: (f64, f64)| (a.0 / a.1.max(1e-30)).sqrt();
        let (e_oc, e_or, e_sc, e_sr) = (f(oc), f(or_), f(s_c), f(s_r));
        // time one whole-sequence call of each (single call regardless of split)
        let n = t;
        let ni = n as i32;
        let run_c = |dq: &mut cudarc::driver::CudaSlice<f32>, dk: &mut cudarc::driver::CudaSlice<f32>, dv: &mut cudarc::driver::CudaSlice<f32>, dg: &mut cudarc::driver::CudaSlice<f32>, dbeta: &mut cudarc::driver::CudaSlice<f32>,
                     du: &mut cudarc::driver::CudaSlice<f32>, dw: &mut cudarc::driver::CudaSlice<f32>, daq: &mut cudarc::driver::CudaSlice<f32>, dcum: &mut cudarc::driver::CudaSlice<f32>, dcl: &mut cudarc::driver::CudaSlice<f32>,
                     s: &mut cudarc::driver::CudaSlice<f32>, o: &mut cudarc::driver::CudaSlice<u16>| -> R {
            launch!(g, prep, (n, h), 128, 0; &dqkv, &da, &db, &d_alog, &d_dt, &mut *dq, &mut *dk, &mut *dv, &mut *dg, &mut *dbeta, &ni, &hi, &hki)?;
            launch!(g, chunk, (h, n.div_ceil(64)), 128, 0; &*dq, &*dk, &*dv, &*dg, &*dbeta, &mut *du, &mut *dw, &mut *daq, &mut *dcum, &mut *dcl, &ni, &hi)?;
            launch!(g, scan, (h, 4), 128, 0; &*dq, &*dk, &*du, &*dw, &*daq, &*dcum, &*dcl, &mut *s, &mut *o, &ni, &hi)
        };
        let time_ev = |f: &mut dyn FnMut() -> R| -> R<f64> {
            for _ in 0..5 { f()?; }
            let e0 = g.stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
            for _ in 0..20 { f()?; }
            let e1 = g.stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
            e1.synchronize()?;
            Ok(e0.elapsed_ms(&e1)? as f64 / 20.0)
        };
        let t_c = time_ev(&mut || run_c(&mut dq, &mut dk, &mut dv, &mut dg, &mut dbeta, &mut du, &mut dw, &mut daq, &mut dcum, &mut dcl, &mut s_chunk, &mut o_chunk))?;
        // per-kernel breakdown of the chunked path (same buffers, state values do not affect timing)
        let t_prep = time_ev(&mut || launch!(g, prep, (n, h), 128, 0; &dqkv, &da, &db, &d_alog, &d_dt, &mut dq, &mut dk, &mut dv, &mut dg, &mut dbeta, &ni, &hi, &hki))?;
        let t_chunk = time_ev(&mut || launch!(g, chunk, (h, n.div_ceil(64)), 128, 0; &dq, &dk, &dv, &dg, &dbeta, &mut du, &mut dw, &mut daq, &mut dcum, &mut dcl, &ni, &hi))?;
        let t_scan = time_ev(&mut || launch!(g, scan, (h, 4), 128, 0; &dq, &dk, &du, &dw, &daq, &dcum, &dcl, &mut s_chunk, &mut o_chunk, &ni, &hi))?;
        let t_r = time_ev(&mut || launch!(g, rec, (h, 4), 32, 0; &dqkv, &da, &db, &d_alog, &d_dt, &mut s_rec, &mut o_rec, &ni, &hi, &hki))?;
        // pass: chunked is as close to the f64 reference as the recurrent kernel (both are limited by the fp16 output), finite
        let pass = e_oc.is_finite() && e_oc <= e_or * 1.5 + 1e-4 && e_sc <= e_sr * 3.0 + 1e-5;
        pass_all &= pass;
        let name = if split == 0 { format!("{t}") } else { format!("{t} ({split})") };
        println!("{:<12} {:>12.5} {:>12.5} | {:>11.2e} {:>11.2e} | {:>9.4} {:>9.4} {:>6.1}x | prep {:.3} chunk {:.3} scan {:.3} {}", name, e_oc, e_or, e_sc, e_sr, t_c, t_r, t_r / t_c, t_prep, t_chunk, t_scan, if pass { "" } else { "FAIL" });
        rows.push(json!({"tokens": t, "split": split, "out_rel_l2": {"chunked": e_oc, "recurrent": e_or}, "state_rel_l2": {"chunked": e_sc, "recurrent": e_sr},
            "ms": {"chunked": t_c, "recurrent": t_r, "prep": t_prep, "chunk": t_chunk, "scan": t_scan}, "pass": pass}));
    }
    // every dn_scan slicing must give bit-identical output and state to the 4-slice kernel (columns are independent)
    for t in [333usize, 735, 2048] {
        let qkv: Vec<u16> = (0..t * rowlen).map(|_| f16_bits(gauss(&mut rng))).collect();
        let a: Vec<u16> = (0..t * h).map(|_| f16_bits(gauss(&mut rng) * 2.0)).collect();
        let bt: Vec<u16> = (0..t * h).map(|_| f16_bits(gauss(&mut rng))).collect();
        let (dqkv, da, db) = (g.stream.clone_htod(&qkv)?, g.stream.clone_htod(&a)?, g.stream.clone_htod(&bt)?);
        let mk = |n: usize| g.stream.alloc_zeros::<f32>(n);
        let (mut dq, mut dk, mut dv, mut du, mut dw) = (mk(h * t * 128)?, mk(h * t * 128)?, mk(h * t * 128)?, mk(h * t * 128)?, mk(h * t * 128)?);
        let (mut dg, mut dbeta, mut dcum) = (mk(h * t)?, mk(h * t)?, mk(h * t)?);
        let (mut daq, mut dcl) = (mk(h * t.div_ceil(64) * 64 * 64)?, mk(h * t.div_ceil(64))?);
        let (ti, hi) = (t as i32, h as i32);
        launch!(g, prep, (t, h), 128, 0; &dqkv, &da, &db, &d_alog, &d_dt, &mut dq, &mut dk, &mut dv, &mut dg, &mut dbeta, &ti, &hi, &hki)?;
        launch!(g, chunk, (h, t.div_ceil(64)), 128, 0; &dq, &dk, &dv, &dg, &dbeta, &mut du, &mut dw, &mut daq, &mut dcum, &mut dcl, &ti, &hi)?;
        let mut base: Option<(Vec<u16>, Vec<f32>)> = None;
        for &(name, ns, thr) in crate::gpu::SCAN_VARIANTS {
            let f = g.func(name)?;
            let mut st = mk(h * 128 * 128)?;
            let mut o = g.stream.alloc_zeros::<u16>(t * h * 128)?;
            launch!(g, f, (h, ns), thr, 0; &dq, &dk, &du, &dw, &daq, &dcum, &dcl, &mut st, &mut o, &ti, &hi)?;
            g.stream.synchronize()?;
            let (ho, hs) = (g.stream.clone_dtoh(&o)?, g.stream.clone_dtoh(&st)?);
            let same = match &base { None => true, Some((bo, bs)) => *bo == ho && *bs == hs };
            if base.is_none() { base = Some((ho, hs)); }
            let ms = {
                for _ in 0..5 { launch!(g, f, (h, ns), thr, 0; &dq, &dk, &du, &dw, &daq, &dcum, &dcl, &mut st, &mut o, &ti, &hi)?; }
                let e0 = g.stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
                for _ in 0..20 { launch!(g, f, (h, ns), thr, 0; &dq, &dk, &du, &dw, &daq, &dcum, &dcl, &mut st, &mut o, &ti, &hi)?; }
                let e1 = g.stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
                e1.synchronize()?;
                e0.elapsed_ms(&e1)? as f64 / 20.0
            };
            println!("dn_scan variant {name:<11} ({} blocks, {t} tokens): {ms:.4} ms, bit-identical to dn_scan: {same}", h * ns);
            if !same { pass_all = false; }
            rows.push(json!({"scan_variant": name, "blocks": h * ns, "t": t, "ms": ms, "bit_identical_to_s4": same}));
        }
    }
    // fused conv+prep must be bit-identical to conv_silu followed by dn_prep_qkv, with a nonzero conv state
    {
        let (t, cdim) = (200usize, rowlen);
        let raw: Vec<u16> = (0..t * cdim).map(|_| f16_bits(gauss(&mut rng) * 2.0)).collect();
        let stv: Vec<u16> = (0..cdim * 3).map(|_| f16_bits(gauss(&mut rng) * 2.0)).collect();
        let cw: Vec<f32> = (0..cdim * 4).map(|_| gauss(&mut rng) * 0.5).collect();
        let a: Vec<u16> = (0..t * h).map(|_| f16_bits(gauss(&mut rng) * 2.0)).collect();
        let bt: Vec<u16> = (0..t * h).map(|_| f16_bits(gauss(&mut rng))).collect();
        let (draw, dst, dcw, da, db) = (g.stream.clone_htod(&raw)?, g.stream.clone_htod(&stv)?, g.stream.clone_htod(&cw)?, g.stream.clone_htod(&a)?, g.stream.clone_htod(&bt)?);
        let mk = |n: usize| g.stream.alloc_zeros::<f32>(n);
        let mut conv_out = g.stream.alloc_zeros::<u16>(t * cdim)?;
        let (mut q1, mut k1, mut v1, mut g1, mut b1) = (mk(h * t * 128)?, mk(h * t * 128)?, mk(h * t * 128)?, mk(h * t)?, mk(h * t)?);
        let (mut q2, mut k2, mut v2, mut g2, mut b2) = (mk(h * t * 128)?, mk(h * t * 128)?, mk(h * t * 128)?, mk(h * t)?, mk(h * t)?);
        let (ti, ci, hi) = (t as i32, cdim as i32, h as i32);
        launch!(g, conv_k, (t * cdim / 256, 1), 256, 0; &draw, &dst, &dcw, &mut conv_out, &ti, &ci)?;
        launch!(g, prep, (t, h), 128, 0; &conv_out, &da, &db, &d_alog, &d_dt, &mut q1, &mut k1, &mut v1, &mut g1, &mut b1, &ti, &hi, &hki)?;
        launch!(g, conv_prep, (t, h), 128, 0; &draw, &dst, &dcw, &da, &db, &d_alog, &d_dt, &mut q2, &mut k2, &mut v2, &mut g2, &mut b2, &ti, &hi, &hki)?;
        let _ = &conv_state_k;
        g.stream.synchronize()?;
        let mut maxd = 0f32;
        for (x, y) in [(&q1, &q2), (&k1, &k2), (&v1, &v2), (&g1, &g2), (&b1, &b2)] {
            let (hx, hy) = (g.stream.clone_dtoh(x)?, g.stream.clone_dtoh(y)?);
            maxd = hx.iter().zip(&hy).map(|(p, q)| (p - q).abs()).fold(maxd, f32::max);
        }
        println!("fused conv+prep vs conv_silu + dn_prep_qkv: max |diff| = {maxd:e}");
        if maxd != 0.0 { pass_all = false; println!("FAIL: fused conv+prep differs"); }
        rows.push(json!({"fused_conv_prep_max_abs_diff": maxd}));
    }
    Ok(pass_all)
}

/// deltanet-test: the 0.8B and 2B layout (16 value heads over 16 key heads) and the 4B layout (32 value heads over 16 key heads,
/// each key head shared by two value heads).
pub fn deltanet_test(label: &str) -> R {
    let g = Gpu::select()?;
    let mut rows = Vec::new();
    let mut pass_all = true;
    for (h, hk, seed) in [(16usize, 16usize, 0xD1B54A32D192ED03u64), (32, 16, 0x4B42_0026_0000_0001)] {
        println!("-- {h} value heads over {hk} key heads");
        pass_all &= deltanet_case(&g, Rng(seed), h, hk, &mut rows)?;
    }
    let mut row = metrics::header(label, "deltanet-test", &g.info, &g.module_kind);
    row["shapes"] = Value::Array(rows);
    row["pass"] = Value::Bool(pass_all);
    metrics::append("results/kernels.jsonl", &row)?;
    println!("{}", if pass_all { "PASS" } else { "FAIL" });
    if pass_all { Ok(()) } else { Err("deltanet-test failed".into()) }
}

/// attn-test: flash-style tensor-core attention vs the simple fp32 kernel vs an f64 host reference on sampled rows. Past SIMPLE_KEYS the
/// simple kernel cannot run (its columns read NaN) and the f64 reference alone decides. 4 query heads per KV head, then 8 on some of the cases.
pub fn attn_test(label: &str) -> R {
    attn_shape(label, 8, usize::MAX)?;
    attn_shape(label, 16, 5)
}

fn attn_shape(label: &str, heads: usize, most: usize) -> R {
    let g = Gpu::select()?;
    if !g.tc_capable() { println!("tensor-core path not available on this GPU/module: nothing to test"); return Ok(()); }
    let (simple, fa) = (g.func("attn")?, g.func("attn_fa")?);
    fa.set_attribute(cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, crate::model::FA_SMEM as i32)?;
    // the device cache holds V / 16; the f64 reference uses V itself
    let cache = |v: &[u16], div: f64| -> Vec<u16> { v.iter().map(|&u| f16_bits((f16_value(u) / div) as f32)).collect() };
    let kvh = 2usize;
    let per = (heads / (4 * kvh)) as i32;
    let mut rng = Rng(0xA5A5_1234_DEAD_BEEF);
    // the last four: short tails (t < 16), then the same past the simple kernel's reach (#31)
    let cases: [(usize, usize); 11] = [(16, 0), (100, 0), (512, 0), (37, 100), (128, 300), (64, 0), (200, 512), (2, 300), (15, 1000), (13, 25_050), (5, 65_000)];
    // then one dominant key in front of 65,000 faint ones, with small V: the fp16 partial sums of P V are smallest there
    let cases: Vec<(usize, usize, bool)> = cases.iter().map(|&(t, pos0)| (t, pos0, false)).chain([(5, 65_000, true)]).take(most).collect();
    let scale = 1.0f32 / 16.0;
    let mut rows = Vec::new();
    let mut pass_all = true;
    println!("{:<12} {:>11} {:>11} | {:>9} {:>9} {:>7} | {:>9} {:>9}", "T (pos0)", "relL2 fa", "relL2 simple", "fa ms", "simple ms", "speedup", "fa GF/s", "simple GF/s");
    for &(t, pos0, peaked) in &cases {
        let ctx = pos0 + t;
        let (maxlen, has_simple) = (ctx.next_multiple_of(1024), ctx <= SIMPLE_KEYS);
        let mut q: Vec<u16> = (0..t * heads * 256).map(|_| f16_bits(gauss(&mut rng))).collect();
        let kc: Vec<u16> = (0..kvh * maxlen * 256).map(|_| f16_bits(gauss(&mut rng))).collect();
        let vc: Vec<u16> = (0..kvh * maxlen * 256).map(|_| f16_bits(gauss(&mut rng) * if peaked { 0.01 } else { 1.0 })).collect();
        if peaked { // every query leans towards key 5 of its KV head
            for (i, x) in q.iter_mut().enumerate() {
                let kvhh = (i / 256) % heads / (heads / kvh);
                *x = f16_bits((f16_value(*x) + 0.7 * f16_value(kc[(kvhh * maxlen + 5) * 256 + i % 256])) as f32);
            }
        }
        let (dq, dk, dv) = (g.stream.clone_htod(&q)?, g.stream.clone_htod(&cache(&kc, 1.0))?, g.stream.clone_htod(&cache(&vc, 16.0))?);
        let mut o_fa = g.stream.alloc_zeros::<u16>(t * heads * 256)?;
        let mut o_si = g.stream.alloc_zeros::<u16>(t * heads * 256)?;
        let (p0, ml, ti, hi, ki) = (pos0 as i32, maxlen as i32, t as i32, heads as i32, kvh as i32);
        let run_fa = |o: &mut cudarc::driver::CudaSlice<u16>| -> R { launch!(g, fa, (t.div_ceil(crate::model::FA_ROWS), heads / 4), 256, crate::model::FA_SMEM; &dq, &dk, &dv, o, &p0, &ml, &ti, &hi, &scale, &per) };
        let run_si = |o: &mut cudarc::driver::CudaSlice<u16>| -> R { launch!(g, simple, (t, heads), 256, ctx * 4; &dq, &dk, &dv, o, &p0, &ml, &hi, &ki, &scale) };
        run_fa(&mut o_fa)?;
        if has_simple { run_si(&mut o_si)?; }
        g.stream.synchronize()?;
        let (h_fa, h_si) = (g.stream.clone_dtoh(&o_fa)?, g.stream.clone_dtoh(&o_si)?);
        let mut pts: Vec<(usize, usize)> = vec![(0, 0), (t - 1, heads - 1), (t / 2, 3)];
        for _ in 0..21 { pts.push((rng.below(t), rng.below(heads))); }
        let (mut e1, mut e2, mut nr) = (0f64, 0f64, 0f64);
        for &(tt, hh) in &pts {
            let kvhh = hh / (heads / kvh);
            let pos = pos0 + tt;
            let qrow: Vec<f64> = (0..256).map(|d| f16_value(q[(tt * heads + hh) * 256 + d])).collect();
            let sc: Vec<f64> = (0..=pos).map(|j| (0..256).map(|d| qrow[d] * f16_value(kc[(kvhh * maxlen + j) * 256 + d])).sum::<f64>() * scale as f64).collect();
            let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
            let ex: Vec<f64> = sc.iter().map(|x| (x - mx).exp()).collect();
            let z: f64 = ex.iter().sum();
            for d in 0..256 {
                let r: f64 = (0..=pos).map(|j| ex[j] * f16_value(vc[(kvhh * maxlen + j) * 256 + d])).sum::<f64>() / z;
                e1 += (f16_value(h_fa[(tt * heads + hh) * 256 + d]) - r).powi(2);
                e2 += (f16_value(h_si[(tt * heads + hh) * 256 + d]) - r).powi(2);
                nr += r * r;
            }
        }
        let (rel_fa, rel_si) = ((e1 / nr).sqrt(), if has_simple { (e2 / nr).sqrt() } else { f64::NAN });
        let time = |f: &dyn Fn(&mut cudarc::driver::CudaSlice<u16>) -> R, o: &mut cudarc::driver::CudaSlice<u16>| -> R<f64> {
            for _ in 0..10 { f(o)?; }
            let a = g.stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
            for _ in 0..20 { f(o)?; }
            let b = g.stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
            b.synchronize()?;
            Ok(a.elapsed_ms(&b)? as f64 / 20.0)
        };
        let (t_fa, t_si) = (time(&run_fa, &mut o_fa)?, if has_simple { time(&run_si, &mut o_si)? } else { f64::NAN });
        let fl = (4 * heads * 256) as f64 * (t * ctx) as f64 - (4 * heads * 256) as f64 * (t * (t - 1) / 2) as f64; // causal pairs
        let pass = rel_fa <= 0.0009; // the fp16 sums cost up to 0.0007, rounding the output 0.0002 (a NaN fails too)
        pass_all &= pass;
        println!("{:<12} {:>11.5} {:>11.5} | {:>9.4} {:>9.4} {:>6.1}x | {:>9.0} {:>9.0} {}", format!("{t} ({pos0}){}", if peaked { "p" } else { "" }), rel_fa, rel_si, t_fa, t_si, t_si / t_fa, fl / t_fa / 1e6, fl / t_si / 1e6, if pass { "" } else { "FAIL" });
        rows.push(json!({"tokens": t, "pos0": pos0, "peaked": peaked, "rel_l2": {"fa": rel_fa, "simple": rel_si}, "ms": {"fa": t_fa, "simple": t_si}, "sampled_rows": pts.len(), "pass": pass}));
    }
    // decode (one token, #31): split-KV kernels vs the simple decode kernel and an f64 reference on every head
    let (dec_part, dec_merge) = (g.func("attn_dec_part")?, g.func("attn_dec_merge")?);
    let maxd = 65_600usize;
    simple.set_attribute(cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, (4 * SIMPLE_KEYS) as i32)?;
    let qd: Vec<u16> = (0..heads * 256).map(|_| f16_bits(gauss(&mut rng))).collect();
    let kcd: Vec<u16> = (0..kvh * maxd * 256).map(|_| f16_bits(gauss(&mut rng))).collect();
    let vcd: Vec<u16> = (0..kvh * maxd * 256).map(|_| f16_bits(gauss(&mut rng))).collect();
    let (dq, dk, dv) = (g.stream.clone_htod(&qd)?, g.stream.clone_htod(&cache(&kcd, 1.0))?, g.stream.clone_htod(&cache(&vcd, 16.0))?);
    let mut o_new = g.stream.alloc_zeros::<u16>(heads * 256)?;
    let mut o_si = g.stream.alloc_zeros::<u16>(heads * 256)?;
    let mut part = g.stream.alloc_zeros::<f32>(crate::model::dec_part_len(heads))?;
    println!("\n{:<12} {:>11} {:>11} | {:>9} {:>7}", "ctx (decode)", "relL2 dec", "relL2 simple", "repeats", "splits");
    let mut dec_pass = true;
    for &ctx in [1usize, 2, 37, 256, 257, 1025, 4097, 8193, 16385, SIMPLE_KEYS, 65_537].iter().take(most.saturating_add(1)) {
        let has_simple = ctx <= SIMPLE_KEYS;
        let (p0, ml, hi, ki, lc) = ((ctx - 1) as i32, maxd as i32, heads as i32, kvh as i32, ctx as i32);
        let splits = crate::model::dec_splits(ctx) as i32;
        let run_new = |part: &mut cudarc::driver::CudaSlice<f32>, o: &mut cudarc::driver::CudaSlice<u16>| -> R {
            launch!(g, dec_part, (splits, heads / 4), 256, 0; &dq, &dk, &dv, &mut *part, &lc, &ml, &splits, &scale, &per)?;
            launch!(g, dec_merge, (heads, 1), 256, 0; &*part, o, &splits)
        };
        run_new(&mut part, &mut o_new)?;
        if has_simple { launch!(g, simple, (1, heads), 256, ctx * 4; &dq, &dk, &dv, &mut o_si, &p0, &ml, &hi, &ki, &scale)?; }
        g.stream.synchronize()?;
        let (h_new, h_si) = (g.stream.clone_dtoh(&o_new)?, g.stream.clone_dtoh(&o_si)?);
        let (mut e_new, mut e_si, mut nr) = (0f64, 0f64, 0f64);
        for hh in 0..heads {
            let kvhh = hh / (heads / kvh);
            let qrow: Vec<f64> = (0..256).map(|d| f16_value(qd[hh * 256 + d])).collect();
            let sc: Vec<f64> = (0..ctx).map(|j| (0..256).map(|d| qrow[d] * f16_value(kcd[(kvhh * maxd + j) * 256 + d])).sum::<f64>() * scale as f64).collect();
            let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
            let ex: Vec<f64> = sc.iter().map(|x| (x - mx).exp()).collect();
            let z: f64 = ex.iter().sum();
            for d in 0..256 {
                let r: f64 = (0..ctx).map(|j| ex[j] * f16_value(vcd[(kvhh * maxd + j) * 256 + d])).sum::<f64>() / z;
                e_new += (f16_value(h_new[hh * 256 + d]) - r).powi(2);
                e_si += (f16_value(h_si[hh * 256 + d]) - r).powi(2);
                nr += r * r;
            }
        }
        let (rel_new, rel_si) = ((e_new / nr).sqrt(), if has_simple { (e_si / nr).sqrt() } else { f64::NAN });
        let mut diff = 0usize;
        for _ in 0..20 {
            run_new(&mut part, &mut o_new)?;
            g.stream.synchronize()?;
            if g.stream.clone_dtoh(&o_new)? != h_new { diff += 1; }
        }
        let pass = rel_new.is_finite() && rel_new <= 0.01 && (!has_simple || rel_new <= rel_si * 4.0 + 1e-3) && diff == 0;
        dec_pass &= pass;
        println!("{:<12} {:>11.5} {:>11.5} | {:>9} {:>7} {}", ctx, rel_new, rel_si, if diff == 0 { "identical".to_string() } else { format!("{diff} differ") }, splits, if pass { "" } else { "FAIL" });
        rows.push(json!({"decode_ctx": ctx, "rel_l2": {"dec": rel_new, "simple": rel_si}, "repeats": 20, "differ": diff, "splits": splits, "pass": pass}));
    }
    pass_all &= dec_pass;
    let mut row = metrics::header(label, "attn-test", &g.info, &g.module_kind);
    row["shapes"] = Value::Array(rows);
    row["heads"] = json!([heads, kvh]);
    row["pass"] = Value::Bool(pass_all);
    metrics::append("results/kernels.jsonl", &row)?;
    println!("{}", if pass_all { "PASS" } else { "FAIL" });
    if pass_all { Ok(()) } else { Err("attn-test failed".into()) }
}

/// gemm-tune: every tensor-core tile variant on the model's prefill GEMM shapes: accuracy vs f64 and time.
/// `shapes` (name, N, K) replaces the default Qwen3.5-0.8B list when not empty.
pub fn gemm_tune(label: &str, ms: &[usize], shapes: &[(String, usize, usize)]) -> R {
    use crate::gpu::TC_VARIANTS;
    let g = Gpu::select()?;
    if !g.tc_capable() { println!("no tensor-core path on this GPU"); return Ok(()); }
    let fns = g.load_tc_variants()?;
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    // (op name, N, K): the prefill GEMMs of Qwen3.5-0.8B
    let default: [(&str, usize, usize); 6] = [("in_qkv", 6144, 1024), ("mlp gate/up", 3584, 1024), ("mlp down", 1024, 3584), ("in_z", 2048, 1024), ("out_proj", 1024, 2048), ("q_proj", 4096, 1024)];
    let ops: Vec<(String, usize, usize)> = if shapes.is_empty() { default.iter().map(|&(o, n, k)| (o.to_string(), n, k)).collect() } else { shapes.to_vec() };

    let mut rows = Vec::new();
    print!("{:<12} {:>4} |", "op", "M");
    for v in TC_VARIANTS { print!(" {:>9}", v.name.trim_start_matches("tc_")); }
    println!(" | best");
    for (op, n, k) in &ops {
        let (n, k) = (*n, *k);
        for &m in ms {
            let x: Vec<u16> = (0..m * k).map(|_| f16_bits(rng.f())).collect();
            let w: Vec<u16> = (0..n * k).map(|_| f16_bits(rng.f())).collect();
            let dx = g.stream.clone_htod(&x)?;
            let mut pts: Vec<(usize, usize)> = Vec::new();
            for r in [0, m - 1, m / 2] { for c in 0..96.min(n) { pts.push((r, c)); } }
            for _ in 0..256 { pts.push((rng.below(m), rng.below(n))); }
            let refv: Vec<f64> = pts.iter().map(|&(r, c)| (0..k).map(|i| f16_value(x[r * k + i]) * f16_value(w[c * k + i])).sum()).collect();
            let nr: f64 = refv.iter().map(|v| v * v).sum();
            let mut base_out: Option<Vec<u16>> = None;
            let mut res = Vec::new();
            let mut ws = g.stream.alloc_zeros::<f32>(crate::gpu::SPLITK_WS_FLOATS)?;
            let reduce = g.func("splitk_reduce")?;
            let wbytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
            let dwb = g.stream.clone_htod(&wbytes)?;
            for (vi, v) in TC_VARIANTS.iter().enumerate() {
                let Some(f) = &fns[vi] else { res.push(None); continue; };
                let mut y = g.stream.alloc_zeros::<u16>(m * n)?;
                let mut run = |y: &mut cudarc::driver::CudaSlice<u16>| -> R<bool> { g.launch_tc(f, &reduce, v, &dx, &dwb, y, &mut ws, m, n, k) };
                if !run(&mut y)? { res.push(None); continue; }
                g.stream.synchronize()?;
                let h = g.stream.clone_dtoh(&y)?;
                let e: f64 = pts.iter().zip(&refv).map(|(&(r, c), rv)| (f16_value(h[r * n + c]) - rv).powi(2)).sum();
                let rel = (e / nr).sqrt();
                let diff = match &base_out { None => 0.0, Some(b) => b.iter().zip(&h).map(|(a, c)| (f16_value(*a) - f16_value(*c)).abs()).fold(0.0, f64::max) };
                if base_out.is_none() { base_out = Some(h); }
                for _ in 0..30 { run(&mut y)?; }
                let a = g.stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
                for _ in 0..100 { run(&mut y)?; }
                let b = g.stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
                b.synchronize()?;
                let ms_ = a.elapsed_ms(&b)? as f64 / 100.0;
                res.push(Some((ms_, rel, diff)));
            }
            let fl = 2.0 * (m * n * k) as f64;
            let best = res.iter().enumerate().filter_map(|(i, r)| r.map(|r| (i, r.0))).min_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            print!("{:<12} {:>4} |", op, m);
            for r in &res { match r { Some((t, _, _)) => print!(" {:>9.0}", fl / t / 1e6), None => print!(" {:>9}", "-") } }
            let bytes = ((n * k + m * k + m * n) * 2) as f64;
            let bw = best.map(|(_, t)| bytes / t / 1e6).unwrap_or(0.0);
            println!(" | {} {:.0} GB/s = {:.0}% of 360", best.map(|(i, _)| TC_VARIANTS[i].name).unwrap_or("-"), bw, bw / 3.6);
            let maxrel = res.iter().flatten().map(|r| r.1).fold(0.0, f64::max);
            let minrel = res.iter().flatten().map(|r| r.1).fold(f64::MAX, f64::min);
            rows.push(json!({"op": op, "m": m, "n": n, "k": k,
                "variants": TC_VARIANTS.iter().zip(&res).map(|(v, r)| match r { Some((t, rel, d)) => json!({"name": v.name, "ms": t, "gflop_s": fl / t / 1e6, "rel_l2": rel, "max_abs_vs_first": d}), None => json!({"name": v.name, "skipped": true}) }).collect::<Vec<_>>(),
                "best": best.map(|(i, _)| TC_VARIANTS[i].name), "rel_l2_min": minrel, "rel_l2_max": maxrel}));
        }
    }
    let mut row = metrics::header(label, "gemm-tune", &g.info, &g.module_kind);
    row["shapes"] = Value::Array(rows);
    metrics::append("results/kernels.jsonl", &row)?;
    println!("(GFLOP/s; accuracy per variant in results/kernels.jsonl)");
    Ok(())
}

/// kernel-info: registers, local-memory spill, static shared memory and resident blocks per SM of every tuned kernel.
pub fn kernel_info(label: &str) -> R {
    let g = Gpu::select()?;
    // (kernel, threads per block, dynamic smem bytes)
    let mut list: Vec<(String, u32, u32)> = vec![
        ("dn_prep_qkv".into(), 128, 0), ("dn_conv_prep".into(), 128, 0), ("dn_chunk".into(), 128, 0), ("dn_scan".into(), 128, 0), ("dn_scan_s5".into(), 112, 0), ("dn_scan_s7".into(), 80, 0), ("dn_scan_s8".into(), 64, 0),
        ("deltanet".into(), 32, 0), ("deltanet_1".into(), 128, 0), ("gated_rmsnorm".into(), 256, 0), ("attn_fa".into(), 256, crate::model::FA_SMEM as u32), ("attn_dec_part".into(), 256, 0), ("attn_dec_merge".into(), 256, 0),
    ];
    for v in crate::gpu::TC_VARIANTS { list.push((v.name.into(), v.threads() as u32, v.smem() as u32)); }
    println!("{:<20} {:>5} {:>6} {:>7} {:>9} {:>8} | blocks/SM", "kernel", "regs", "spill", "smem(s)", "smem(dyn)", "threads");
    let mut rows = Vec::new();
    for (name, threads, dynsmem) in &list {
        let f = g.func(name)?;
        let optin = g.ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as u32;
        if *dynsmem > 48 * 1024 {
            if *dynsmem > optin { continue; }
            f.set_attribute(cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, *dynsmem as i32)?;
        }
        let (regs, spill, ssm) = (f.num_regs()?, f.local_size_bytes()?, f.shared_size_bytes()?);
        let blocks = f.occupancy_max_active_blocks_per_multiprocessor(*threads, *dynsmem as usize, None).map(|b| b as i32).unwrap_or(-1);
        println!("{:<20} {:>5} {:>6} {:>7} {:>9} {:>8} | {}", name, regs, spill, ssm, dynsmem, threads, blocks);
        rows.push(json!({"kernel": name, "regs": regs, "local_spill_bytes": spill, "static_smem": ssm, "dyn_smem": dynsmem, "threads": threads, "blocks_per_sm": blocks}));
    }
    let mut row = metrics::header(label, "kernel-info", &g.info, &g.module_kind);
    row["kernels"] = Value::Array(rows);
    metrics::append("results/kernels.jsonl", &row)?;
    Ok(())
}

/// argmax-test: the greedy-token kernel against a host argmax on vocabulary-sized fp32 rows (lowest index wins a tie, -inf is a
/// masked token). A NaN or +inf logit anywhere must give -1, and a row of -inf only must give no index (0x7fffffff).
pub fn argmax_test() -> R {
    const N: usize = 248_320; // the Qwen3.5 vocabulary
    const NONE: i32 = 0x7fffffff;
    let g = Gpu::select()?;
    let f = g.func("argmax_f32")?;
    let mut next = g.stream.alloc_zeros::<i32>(1)?;
    let (mut bad, mut cases) = (0usize, 0usize);
    let mut check = |name: &str, x: &[f32], want: i32| -> R {
        let dx = g.stream.clone_htod(x)?;
        let n = x.len() as i32;
        launch!(g, f, (1, 1), 1024, 0; &dx, &n, &mut next)?;
        let got = g.stream.clone_dtoh(&next)?[0];
        cases += 1;
        if got != want { bad += 1; println!("{name}: got {got}, want {want} <-- MISMATCH"); }
        Ok(())
    };
    let host = |x: &[f32]| x.iter().enumerate().fold((f32::NEG_INFINITY, NONE), |b, (i, &v)| if v > b.0 { (v, i as i32) } else { b }).1;

    let mut rng = Rng(0x10_0001);
    for _ in 0..8 {
        let x: Vec<f32> = (0..N).map(|_| rng.f() * 20.0).collect();
        check("random", &x, host(&x))?;
        let tied: Vec<f32> = x.iter().map(|v| (v / 8.0).round()).collect();
        check("random with many ties", &tied, host(&tied))?;
        // structured output sets banned tokens to -inf
        let mut masked: Vec<f32> = x.iter().map(|&v| if rng.below(2) == 0 { f32::NEG_INFINITY } else { v }).collect();
        for p in [0, N / 2, N - 1, host(&x) as usize] { masked[p] = f32::NEG_INFINITY; }
        check("-inf first, middle, last, at the max", &masked, host(&masked))?;
        for v in [f32::NAN, -f32::NAN, f32::INFINITY] {
            for p in [0, N / 2, N - 1, host(&x) as usize, rng.below(N)] {
                let mut y = x.clone();
                y[p] = v;
                check(&format!("{v} at {p}"), &y, -1)?;
            }
        }
    }
    let mut x = vec![0.0f32; N];
    check("all equal", &x, 0)?;
    // two equal maxima: in one thread's stride, and with the lower index in the higher thread
    for (a, b) in [(5, 1029), (700, 1030), (0, N - 1), (N - 2, N - 1)] {
        (x[a], x[b]) = (1.0, 1.0);
        check(&format!("tie at {a} and {b}"), &x, a as i32)?;
        (x[a], x[b]) = (0.0, 0.0);
    }
    for p in [0, N - 1] {
        x[p] = 1.0;
        check(&format!("max at {p}"), &x, p as i32)?;
        x[p] = 0.0;
    }
    // a larger finite value after the bad one in the same thread's stride must not hide it
    (x[5], x[1029]) = (f32::NAN, f32::MAX);
    check("NaN, then f32::MAX in the same stride", &x, -1)?;
    check("all NaN", &vec![f32::NAN; N], -1)?;
    check("all +inf", &vec![f32::INFINITY; N], -1)?;
    let mut masked = vec![f32::NEG_INFINITY; N];
    check("all -inf", &masked, NONE)?;
    masked[N - 1] = f32::MIN;
    check("only the last token not masked", &masked, N as i32 - 1)?;

    println!("argmax-test: {bad} mismatch(es) in {cases} cases");
    println!("{}", if bad == 0 { "PASS" } else { "FAIL" });
    if bad > 0 { return Err("argmax-test: the greedy token is wrong".into()); }
    Ok(())
}

/// gemv-var: check every decode GEMV variant against the reference `gemv`, bit for bit, on every decode shape of Qwen3.5-0.8B
/// (N x K). Each variant runs `reps` times. Any bit difference from `gemv`, or more
/// than one output hash across reps, fails the test (issue #52).
pub fn gemv_var_test(reps: usize) -> R {
    use std::hash::Hasher;
    let g = Gpu::select()?;
    // Qwen3.5 0.8B (first nine), then the 2B (hidden 2048) and 4B (hidden 2560) projections (N, K). K = 9216 (KC 36) leaves a
    // partial last group for both G = 8 and G = 12.
    let shapes = [(248320usize, 1024usize), (3584, 1024), (1024, 3584), (6144, 1024), (2048, 1024), (16, 1024), (1024, 2048), (4096, 1024), (512, 1024),
        (6144, 2048), (4096, 2048), (512, 2048), (2048, 2048), (2048, 6144), (2048, 9216), (8192, 2560), (4096, 2560), (1024, 2560), (9216, 2560), (2560, 4096), (2560, 9216), (32, 2560)];
    let mut bad = 0usize;
    for &(n, k) in &shapes {
        let mut rng = Rng(0x52_0001 ^ ((n as u64) << 20) ^ k as u64);
        let x: Vec<u16> = (0..k).map(|_| f16_bits(rng.f())).collect();
        let w: Vec<u16> = (0..n * k).map(|_| f16_bits(rng.f() * 0.05)).collect();
        let dx = g.stream.clone_htod(&x)?;
        let dw = g.stream.clone_htod(&w)?;
        let (ni, ki) = (n as i32, k as i32);
        let refv = g.func("gemv")?;
        let mut y0 = g.stream.alloc_zeros::<u16>(n)?;
        launch!(g, refv, (n.div_ceil(8), 1), 256, k * 4; &dx, &dw, &mut y0, &ni, &ki)?;
        let reference = g.stream.clone_dtoh(&y0)?;
        for &(name, warps, rpw, kc) in crate::gpu::GEMV_VARIANTS {
            if name == "gemv" || (kc != 0 && kc * 256 != k) || k % 256 != 0 { continue; }
            let f = g.func(name)?;
            let (mut diff, mut hs) = (0usize, std::collections::BTreeSet::new());
            for _ in 0..reps {
                let mut y = g.stream.alloc_zeros::<u16>(n)?;
                launch!(g, f, (n.div_ceil(warps * rpw), 1), 32 * warps, 0; &dx, &dw, &mut y, &ni, &ki)?;
                let out = g.stream.clone_dtoh(&y)?;
                diff += out.iter().zip(&reference).filter(|(a, b)| a != b).count();
                let mut h = std::collections::hash_map::DefaultHasher::new();
                for v in &out { h.write_u16(*v); }
                hs.insert(h.finish());
            }
            let flag = if diff > 0 || hs.len() > 1 { bad += 1; "<-- MISMATCH" } else { "" };
            println!("N={n:<5} K={k:<5} {name:<14} elems differing from gemv: {diff} over {reps} runs, distinct outputs: {} {flag}", hs.len());
        }
        // the decode MLP kernel (gate + up + SwiGLU in one launch) against gemv(gate), gemv(up), swiglu
        if let Some(name) = [(4usize, "gvs_w8_k4"), (8, "gvs_w8_k8"), (10, "gvs_w8_k10")].iter().find(|(kc, _)| k == kc * 256 && n < 20000).map(|p| p.1) {
            let wu: Vec<u16> = (0..n * k).map(|_| f16_bits(rng.f() * 0.05)).collect();
            let dwu = g.stream.clone_htod(&wu)?;
            let (mut yg, mut yu, mut ya) = (g.stream.alloc_zeros::<u16>(n)?, g.stream.alloc_zeros::<u16>(n)?, g.stream.alloc_zeros::<u16>(n)?);
            launch!(g, refv, (n.div_ceil(8), 1), 256, k * 4; &dx, &dw, &mut yg, &ni, &ki)?;
            launch!(g, refv, (n.div_ceil(8), 1), 256, k * 4; &dx, &dwu, &mut yu, &ni, &ki)?;
            let (sw, nl) = (g.func("swiglu")?, n as i64);
            launch!(g, sw, (n.div_ceil(256), 1), 256, 0; &yg, &yu, &mut ya, &nl)?;
            let reference = g.stream.clone_dtoh(&ya)?;
            let mut y = g.stream.alloc_zeros::<u16>(n)?;
            let fused = g.func(name)?;
            launch!(g, fused, (n.div_ceil(8), 1), 256, 0; &dx, &dw, &dwu, &mut y, &ni)?;
            let diff = g.stream.clone_dtoh(&y)?.iter().zip(&reference).filter(|(a, b)| a != b).count();
            let flag = if diff > 0 { bad += 1; "<-- MISMATCH" } else { "" };
            println!("N={n:<5} K={k:<5} {name:<14} elems differing from gemv, gemv, swiglu: {diff} {flag}");
        }
    }
    println!("gemv-var: {bad} variant(s) with mismatch");
    if bad > 0 { return Err(format!("gemv-var: {bad} variant(s) with mismatch").into()); }
    Ok(())
}

/// gemm-var: the tensor-core GEMM tiles against the K order they must keep (#55, #61; kpart_allowed in model.rs). For each
/// bucket and K partition, every tile of that partition must give the bits of its reference tile: all plain tiles sum K in one
/// order, and a split-K tile must match the tile with its own split count and BK 32. Above bucket 128 only plain tiles run.
pub fn gemm_var_test() -> R {
    let g = Gpu::select()?;
    let fs = g.load_tc_variants()?;
    let reduce = g.func("splitk_reduce")?;
    let shapes = [(6144usize, 1024usize), (2048, 1024), (1024, 2048), (3584, 1024), (1024, 3584), (4096, 1024), (512, 1024), (32, 1024), (64, 2560)];
    let (mut bad, mut checks, mut faults, mut split_diff) = (0usize, 0usize, 0usize, 0usize);
    let mut rng = Rng(0x55_0002);
    for &(n, k) in &shapes {
        let x: Vec<u16> = (0..TMAX_CAP * k).map(|_| f16_bits(rng.f())).collect();
        let wb: Vec<u8> = (0..n * k).flat_map(|_| f16_bits(rng.f() * 0.05).to_le_bytes()).collect();
        let dx = g.stream.clone_htod(&x)?;
        let dw = g.stream.clone_htod(&wb)?;
        let mut ws = g.stream.alloc_zeros::<f32>(crate::gpu::SPLITK_WS_FLOATS)?;
        for &bucket in crate::model::TUNE_BUCKETS.iter().filter(|&&b| b <= TMAX_CAP / 2 || b == TMAX_CAP) {
            for kp in [1usize, 2, 3, 4] {
                if bucket > 128 && kp > 1 { continue; } // split-K tiles are checked up to M 128, where they were ever candidates
                let r = crate::model::tc_ref_index(kp);
                let mut yref = g.stream.alloc_zeros::<u16>(bucket * n)?;
                if !g.launch_tc(fs[r].as_ref().unwrap(), &reduce, &crate::gpu::TC_VARIANTS[r], &dx, &dw, &mut yref, &mut ws, bucket, n, k)? { continue; }
                let reference = read_verified(&g, &yref, &mut faults)?;
                if kp == 1 && (bucket == 128 || bucket == 512) {
                    // #61: which split-K tiles change the bits against the plain tile. Report only: split-K is not a candidate.
                    for (vi, v) in crate::gpu::TC_VARIANTS.iter().enumerate().filter(|(_, v)| v.splits > 1) {
                        let Some(f) = fs[vi].as_ref() else { continue };
                        let mut y = g.stream.alloc_zeros::<u16>(bucket * n)?;
                        if !g.launch_tc(f, &reduce, v, &dx, &dw, &mut y, &mut ws, bucket, n, k)? { continue; }
                        let out = read_verified(&g, &y, &mut faults)?;
                        let diff = out.iter().zip(&reference).filter(|(a, b)| a != b).count();
                        if diff > 0 {
                            split_diff += 1;
                            println!("INFO N={n:<5} K={k:<5} M={bucket:<5} {:<18} differs from plain {} in {diff} elements", v.name, crate::gpu::TC_VARIANTS[r].name);
                        }
                    }
                }
                for (vi, v) in crate::gpu::TC_VARIANTS.iter().enumerate() {
                    if vi == r || v.splits != kp || (kp > 1 && v.bk != 32) { continue; }
                    let Some(f) = fs[vi].as_ref() else { continue };
                    let mut y = g.stream.alloc_zeros::<u16>(bucket * n)?;
                    if !g.launch_tc(f, &reduce, v, &dx, &dw, &mut y, &mut ws, bucket, n, k)? { continue; }
                    let out = read_verified(&g, &y, &mut faults)?;
                    checks += 1;
                    let diff = out.iter().zip(&reference).filter(|(a, b)| a != b).count();
                    if diff > 0 {
                        bad += 1;
                        println!("N={n:<5} K={k:<5} M={bucket:<5} partition={kp} {:<18} differs from {} in {diff} elements <-- MISMATCH", v.name, crate::gpu::TC_VARIANTS[r].name);
                    }
                }
            }
        }
    }
    println!("gemm-var: split-K variants that differ from plain at M 128 and 512: {split_diff} (informational, not counted)");
    println!("gemm-var: {bad} variant(s) with mismatch over {checks} checks ({faults} readback faults corrected)");
    println!("{}", if bad == 0 { "PASS" } else { "FAIL" });
    if bad > 0 { return Err("gemm-var: a tile changes the K order".into()); }
    Ok(())
}

/// Read a device buffer to the host twice. A copy fault (issue #64) corrupts one transfer, not the device data, so the two
/// reads disagree and a third read decides. Reads that still disagree are an error.
fn read_verified(g: &Gpu, y: &cudarc::driver::CudaSlice<u16>, faults: &mut usize) -> R<Vec<u16>> {
    let a = g.stream.clone_dtoh(y)?;
    let b = g.stream.clone_dtoh(y)?;
    if a == b { return Ok(a); }
    *faults += 1;
    let c = g.stream.clone_dtoh(y)?;
    if c == a || c == b { return Ok(c); }
    Err("readback: three reads of one device buffer all differ".into())
}

/// chunk-test <model>: how a prompt is cut into prefill calls must not change the bits (issue #81). One engine with buffers for the longest calls of
/// any card (TMAX_CAP). For prompts of 2048 and 8192 tokens, prompts 1 and 9 tokens longer (what is left after some chunks would run the kernels of
/// very short calls, see chunk_end), a 1000-token prompt (a partial last chunk for most sizes) and one of 32773 tokens, the final logits of every
/// chunk (the longest prompt: from 512 tokens on) must match CHUNK_REF's bit for bit, and so must those of a cut that uses every size in turn.
/// Above TMAX every seventh multiple of 64 and the longest call are checked. Fails with the list of chunks that differ.
pub fn chunk_test(dir: &std::path::Path) -> R {
    let mut e = Engine::load(dir, Some(32_773), Some(TMAX_CAP))?;
    let mut bad = Vec::new();
    // A call without logits stops the last layer after its K and V (K17). A capture runs every layer in full: both must store the same bytes.
    let toks: Vec<u32> = (0..8201u32).map(|i| (i * 7919 + 1) % 4096).collect();
    let mut kv = |full: bool| -> R<(Vec<u16>, u64)> {
        e.reset(0)?;
        e.take_last_kv(0)?;
        let (l0, mut pos) = (e.launches(), 0);
        for end in [64, 1088, 5184, toks.len()] {
            let mut cap = Vec::new();
            e.forward(0, &toks[pos..end], pos, false, full.then_some(&mut cap))?;
            pos = end;
        }
        let launches = e.launches() - l0;
        Ok((e.take_last_kv(0)?, launches))
    };
    let ((skip, skip_launches), (full, full_launches)) = (kv(false)?, kv(true)?);
    let differ = skip.iter().zip(&full).filter(|(a, b)| a != b).count();
    let written = skip.iter().filter(|&&x| x != 0).count();
    println!("last layer K and V after 4 calls: {differ} of {written} non-zero values differ between the skip ({skip_launches} launches) and the full layer ({full_launches})");
    if differ != 0 || written == 0 || skip_launches >= full_launches { bad.push("last layer K and V with the skip".to_string()); }
    for n in [2048, 2049, 2057, 1000, 8192, 8201, 32_773] {
        let toks: Vec<u32> = (0..n as u32).map(|i| (i * 7919 + 1) % 4096).collect();
        let mut run = |ends: &[usize]| -> R<Vec<u32>> {
            e.reset(0)?;
            e.prefill_calls(0, &toks, ends)?;
            Ok(e.read_logits()?.iter().map(|x| x.to_bits()).collect())
        };
        let ends = |chunk: &dyn Fn(usize) -> usize| -> Vec<usize> {
            let (mut v, mut pos) = (Vec::new(), 0);
            while pos < n { pos = crate::model::chunk_end(pos, n, chunk(v.len())); v.push(pos); }
            v
        };
        let reference = run(&ends(&|_| CHUNK_REF))?;
        let sizes = TMAX_CAP / CHUNK_STEP;
        let first = if n > 8192 { CHUNK_REF } else { CHUNK_STEP };
        let cuts = (first..=TMAX_CAP).step_by(CHUNK_STEP).filter(|c| *c <= TMAX || c % (7 * CHUNK_STEP) == 0 || *c == TMAX_CAP).map(|c| (c.to_string(), ends(&|_| c)))
            .chain([("mixed".to_string(), ends(&|i| CHUNK_STEP * (i * 7 % sizes + 1)))]);
        for (name, cut) in cuts {
            let same = run(&cut)? == reference;
            println!("chunk {name:>5} on {n:>5} tokens: last-token logits {} the chunk {CHUNK_REF} bits", if same { "match" } else { "DIFFER from" });
            if !same { bad.push(format!("chunk {name} on {n} tokens")); }
        }
    }
    if bad.is_empty() { println!("PASS chunk invariance: every chunk reproduces the chunk {CHUNK_REF} bits"); return Ok(()); }
    Err(format!("FAIL chunk invariance: {}", bad.join(", ")).into())
}

fn logits_hash(e: &Engine) -> R<u64> {
    use std::hash::Hasher;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for x in e.read_logits()? { h.write_u32(x.to_bits()); }
    Ok(h.finish())
}

/// 16 greedy tokens after the prefill that just ran, and the hash of the logits of the last one.
fn decode_16(e: &mut Engine, len: usize) -> R<(Vec<u32>, u64)> {
    let mut toks = Vec::new();
    for pos in len..len + 16 {
        let tok = e.read_token()?;
        e.forward_decode(0, tok, pos)?;
        toks.push(e.read_token()?);
    }
    Ok((toks, logits_hash(e)?))
}

/// Milliseconds to the first token of `toks`, through the slot (`session`) or read in full from a zero state, and the tokens reused.
fn first_token_ms(e: &mut Engine, toks: &[u32], session: bool) -> R<(f64, usize)> {
    e.even()?; // two cards: what the prompt before still has to bring to the other one is not part of this one
    e.sync()?;
    let t = std::time::Instant::now();
    let reused = if session { e.prefill_session(0, toks)? } else { e.reset(0)?; e.prefill(0, toks, None)?; 0 };
    e.read_token()?;
    Ok((t.elapsed().as_secs_f64() * 1e3, reused))
}

fn mid(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// cache-test <model>: a prefill that reuses what a slot holds (Engine::prefill_session) must give the bits of reset + prefill, and must not make any prompt
/// slower than that. Bits: 200 token lists, each an edit of the one before (append, change inside, shorter, equal, unrelated), then prompts over 4096
/// tokens, then every tail of 64 to 191 tokens after a saved state. All run through one slot first, then each is read again from a zero state; the last-token
/// logits must be equal, and where something was reused so must 16 decoded tokens and the logits of the last. Time to the first token, for prompts of 64 to
/// 8192 tokens: a fresh one through the slot, and the next turn after it, each against reading in full; more than 3% or 1 ms slower fails.
pub fn cache_test(dir: &std::path::Path) -> R {
    let mut e = Engine::load(dir, Some(16_384), None)?;
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = move |n: usize| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed % n as u64) as usize };
    macro_rules! words { ($n:expr) => { (0..$n).map(|_| rnd(4096) as u32).collect::<Vec<u32>>() } }
    let mut cases: Vec<(String, Vec<u32>)> = Vec::new();
    let mut cur = words!(300);
    cases.push(("first".into(), cur.clone()));
    for i in 0..200 {
        let kind = if cur.len() > 600 { [2, 4][rnd(2)] } else { rnd(5) };
        match kind {
            0 => { let n = 1 + rnd(200); cur.extend(words!(n)); }
            1 => {
                let at = rnd(cur.len());
                cur[at] = (cur[at] + 1) % 4096;
                if rnd(2) == 0 { let keep = at + 1 + rnd(cur.len() - at); cur.truncate(keep); }
                let n = rnd(100);
                cur.extend(words!(n));
            }
            2 => { let n = 1 + rnd(cur.len()); cur.truncate(n); }
            3 => {}
            _ => { let n = 1 + rnd(400); cur = words!(n); }
        }
        cases.push((format!("edit {i} ({})", ["append", "change", "shorter", "equal", "unrelated"][kind]), cur.clone()));
    }
    let mut long = words!(5000);
    for (name, edit) in ["new", "append", "change at 4500", "shorter", "equal", "change at 100", "unrelated", "append", "new 4160", "append"].into_iter().zip(0..) {
        match edit {
            1 | 9 => long.extend(words!(100)),
            2 => long[4500] = (long[4500] + 1) % 4096,
            3 => long.truncate(4200),
            5 => long[100] = (long[100] + 1) % 4096,
            6 => long = words!(4500),
            7 => long.extend(words!(10)),
            8 => long = words!(4160), // a state can fall on the end of a call here
            _ => {}
        }
        cases.push((format!("long {name}"), long.clone()));
    }
    // a prompt that leaves a state at 256; each tail then parts from the one before right there, so it resumes there and reads exactly `tail` tokens
    const AT: usize = 256;
    let mut base = words!(AT + 100);
    base[AT] = 0;
    cases.push(("tail base".into(), base.clone()));
    let tails = cases.len();
    for tail in 64..=191 {
        let mut toks = base[..AT].to_vec();
        toks.push(tail as u32);
        toks.extend(words!(tail - 1));
        cases.push((format!("tail {tail}"), toks));
    }

    let mut got = Vec::new();
    let (mut resumed, mut reused, mut total) = (0, 0, 0);
    for (i, (name, toks)) in cases.iter().enumerate() {
        let from = e.prefill_session(0, toks)?;
        if i >= tails && from != AT { return Err(format!("FAIL cache-test: {name} resumed at {from}, not at {AT}").into()); }
        (resumed, reused, total) = (resumed + usize::from(from > 0), reused + from, total + toks.len());
        let hash = logits_hash(&e)?;
        got.push((from, hash, if from > 0 { Some(decode_16(&mut e, toks.len())?) } else { None }));
    }
    // a token list that comes twice is read in full once
    let mut fresh: std::collections::HashMap<&[u32], (u64, Option<(Vec<u32>, u64)>)> = Default::default();
    let mut bad = 0;
    for ((name, toks), (from, hash, decoded)) in cases.iter().zip(&got) {
        if !fresh.get(&toks[..]).is_some_and(|f| decoded.is_none() || f.1.is_some()) {
            e.reset(0)?;
            e.prefill(0, toks, None)?;
            let h = logits_hash(&e)?;
            let d = if decoded.is_some() { Some(decode_16(&mut e, toks.len())?) } else { None };
            fresh.insert(toks, (h, d));
        }
        let want = &fresh[&toks[..]];
        let what = if want.0 != *hash { "logits" } else if decoded.is_some() && *decoded != want.1 { "16 decoded tokens" } else { continue };
        bad += 1;
        println!("{name}: {} tokens, resumed at {from}, {what} DIFFER from a fresh prefill", toks.len());
    }
    println!("cache-test: {} prompts, {resumed} resumed from a saved state, {reused} of {total} prompt tokens reused, {} saved states per slot", cases.len(), crate::model::SAVED_STATES);
    if resumed == 0 { return Err("FAIL cache-test: nothing was reused, so nothing was tested".into()); }
    if bad > 0 { return Err(format!("FAIL cache-test: {bad} prompts differ from a fresh prefill").into()); }
    println!("PASS cache-test: last-token logits and, where reused, 16 decoded tokens equal a fresh prefill bit for bit");

    let mut slow = Vec::new();
    for len in [64, 128, 256, 512, 1024, 2048, 8192] {
        let hist = words!(len);
        // the next turn of a chat: it parts from the history a little before its end, and goes on
        let mut next = hist[..len - 4].to_vec();
        next.extend(words!(36));
        let mut ms: [Vec<f64>; 4] = Default::default(); // full, fresh, turn in full, turn
        let mut kept = 0;
        for rep in 0..=if len < 2048 { 8 } else { 2 } {
            // the full read leaves nothing held, so the prompt after it is a fresh one; which of the two goes first alternates
            let before = if rep % 2 == 1 { Some(first_token_ms(&mut e, &hist, false)?.0) } else { None };
            let new = first_token_ms(&mut e, &hist, true)?.0;
            let (turn, from) = first_token_ms(&mut e, &next, true)?;
            let turn_full = first_token_ms(&mut e, &next, false)?.0;
            let full = match before { Some(t) => t, None => first_token_ms(&mut e, &hist, false)?.0 };
            kept = from;
            if rep > 0 { for (v, t) in ms.iter_mut().zip([full, new, turn_full, turn]) { v.push(t); } }
        }
        let [full, new, turn_full, turn] = ms.map(mid);
        println!("first token {len:>5} tok: fresh {new:>6.1} ms, in full {full:>6.1} ms | next turn {turn:>6.1} ms, in full {turn_full:>6.1} ms ({kept} reused)");
        for (what, ours, theirs) in [("fresh prompt", new, full), ("next turn", turn, turn_full)] {
            if ours > theirs + (0.03 * theirs).max(1.0) { slow.push(format!("{what} of {len} tokens: {ours:.1} ms against {theirs:.1} ms")); }
        }
    }
    let mut restore = Vec::new();
    for _ in 0..9 { restore.push(e.time_restore(0)?); }
    println!("restore of a saved state with its check: {:.2} ms (a save is written by the prefill; its cost is in the fresh prompts above)", mid(restore));
    if !slow.is_empty() { return Err(format!("FAIL cache-test: slower than reading in full: {}", slow.join("; ")).into()); }
    println!("PASS cache-test: no first token is slower through the slot than reading in full");
    Ok(())
}

/// The f64 reference of the sampling filters, by a full sort: the kept token ids in id order and each one's weight.
fn ref_filters(x: &[f32], s: &Sampling) -> (Vec<u32>, Vec<f64>) {
    let mut ids: Vec<u32> = (0..x.len() as u32).filter(|&i| x[i as usize].is_finite()).collect();
    ids.sort_by(|&a, &b| x[b as usize].partial_cmp(&x[a as usize]).unwrap().then(a.cmp(&b)));
    let Some(&first) = ids.first() else { return (Vec::new(), Vec::new()) };
    let (best, k) = (x[first as usize] as f64, s.top_k as usize);
    if k > 0 && k < ids.len() {
        let last = x[ids[k - 1] as usize];
        ids.retain(|&i| x[i as usize] >= last);
    }
    let w = |i: u32| ((x[i as usize] as f64 - best) / s.temperature).exp();
    if s.top_p < 1.0 {
        let need = s.top_p * ids.iter().rev().map(|&i| w(i)).sum::<f64>();
        let (mut before, mut n) = (0.0, 0);
        while n < ids.len() && (n == 0 || before < need) { before += w(ids[n]); n += 1; }
        ids.truncate(n);
    }
    ids.retain(|&i| w(i) >= s.min_p);
    ids.sort();
    let weights = ids.iter().map(|&i| w(i)).collect();
    (ids, weights)
}

/// What the kernels kept, from the state and weights they left (the predicate of smp_draw in ferrix.cu): ids and probabilities.
fn gpu_kept(x: &[f32], st: &[u64], q: &[u64]) -> (Vec<u32>, Vec<f64>) {
    let (kkey, vkey, keep, total) = ((st[0] >> 32) as u32, (st[1] >> 32) as u32, st[4], st[6] as f64);
    let (mut ids, mut probs, mut rank) = (Vec::new(), Vec::new(), 0u64);
    for (i, (&v, &w)) in x.iter().zip(q).enumerate() {
        let u = (v + 0.0).to_bits();
        let key = if !v.is_finite() { 0 } else if u >> 31 == 1 { !u } else { u | 0x8000_0000 };
        if key == 0 || key < kkey || key < vkey { continue; }
        if key == vkey { rank += 1; if rank > keep { continue; } }
        if w >> 63 == 1 { continue; } // under min-p
        ids.push(i as u32);
        probs.push(w as f64 / total);
    }
    (ids, probs)
}

/// sample-test <model> [--dump DIR]: the sampling kernels on real and made-up logits rows against `ref_filters`, 100,000 draws against the expected
/// distribution, one request alone and among others, and the time per token. `--dump` writes the real rows and kept sets for eval/checks/sampling.sh.
pub fn sample_test(dir: &std::path::Path, dump: Option<&std::path::Path>) -> R {
    const ROWS: usize = 8;
    let tk = crate::tok::Tok::load(dir)?;
    let mut e = Engine::load(dir, Some(4096), None)?;
    let v = e.core.cfg.vocab;
    let prompts = ["The capital of France is", "def fibonacci(n):", "Once upon a time, in a small village,", "2 + 2 =", "The three laws of thermodynamics are",
        "Dear Sir or Madam,", "import numpy as np\n", "In 1969, humans first", "Translate to German: Good morning.\nAnswer:"];
    let mut rows: Vec<(String, Vec<f32>)> = Vec::new();
    for (i, p) in prompts.iter().enumerate() {
        e.reset(0)?;
        e.prefill(0, &tk.encode(p)?, None)?;
        rows.push((format!("real{i}"), e.read_logits()?));
    }
    let real = rows.len();
    let mut rng = Rng(0x9E3779B97F4A7C15);
    rows.push(("flat".into(), vec![0.5; v]));
    let mut one: Vec<f32> = (0..v).map(|_| rng.f()).collect();
    one[v / 3] = 40.0;
    rows.push(("dominant".into(), one));
    rows.push(("ties".into(), (0..v).map(|_| rng.below(4) as f32 - 1.0).collect()));
    rows.push(("wide".into(), (0..v).map(|_| rng.f() * 30.0).collect()));
    let holes = rows[0].1.iter().enumerate().map(|(i, &x)| if i % 10 != 0 { f32::NEG_INFINITY } else { x }).collect();
    rows.push(("-inf".into(), holes));
    let mut three = vec![f32::NEG_INFINITY; v];
    (three[7], three[5000], three[v - 1]) = (1.0, 2.0, 2.0);
    rows.push(("three".into(), three));
    rows.push(("none".into(), vec![f32::NEG_INFINITY; v]));
    // broken rows: one NaN, one +inf, and a NaN among -inf only
    let broken = |base: &[f32], at: usize, bad: f32| { let mut x = base.to_vec(); x[at] = bad; x };
    let nan = rows.len();
    rows.push(("nan".into(), broken(&rows[0].1, v / 2, f32::NAN)));
    rows.push(("+inf".into(), broken(&rows[0].1, v - 1, f32::INFINITY)));
    rows.push(("nan in -inf".into(), broken(&vec![f32::NEG_INFINITY; v], 9, f32::NAN)));
    let set = |temperature, top_k, top_p, min_p| Sampling { temperature, top_k, top_p, min_p, seed: 7 };
    let settings = [set(1.0, 0, 1.0, 0.0), set(0.7, 20, 1.0, 0.0), set(1.0, 1, 1.0, 0.0), set(0.8, 0, 0.9, 0.0), set(2.0, 0, 0.99, 0.0),
        set(1.0, 0, 1.0, 0.05), set(1.5, 40, 0.95, 0.02), set(1.0, 1000, 0.95, 0.0), set(5.0, 100_000, 0.999, 0.0), set(1.0, 300_000, 0.5, 0.0),
        set(1.0, 0, 0.0, 0.0), set(1.0, 0, 1.0, 1.0), set(1e-4, 0, 0.9, 0.0), set(3.0, 0, 0.5, 0.0)];
    if let Some(d) = dump {
        std::fs::create_dir_all(d)?;
        for (i, (_, x)) in rows.iter().take(real).enumerate() { std::fs::write(d.join(format!("row{i}.f32")), x.iter().flat_map(|a| a.to_le_bytes()).collect::<Vec<u8>>())?; }
        std::fs::write(d.join("settings.json"), json!({"rows": real, "settings": settings.iter().map(|s| json!([s.temperature, s.top_k, s.top_p, s.min_p])).collect::<Vec<_>>()}).to_string())?;
    }

    let g = &e.core.gpu;
    let mut sm = Sampler::new(g, v, ROWS + 1)?;
    let mut out = g.stream.alloc_zeros::<i32>(ROWS + 1)?;
    let upload = |names: &[usize]| g.upload_verified("logits rows", &names.iter().flat_map(|&r| rows[r].1.iter().copied()).collect::<Vec<f32>>());
    let run = |sm: &mut Sampler, lg: &cudarc::driver::CudaSlice<f32>, reqs: &[(Sampling, u64)], out: &mut cudarc::driver::CudaSlice<i32>| -> R<Vec<i32>> {
        sm.run(g, &e.core.prof, lg, reqs, out)?;
        g.stream.synchronize()?;
        Ok(g.read_verified("sampled tokens", out)?[..reqs.len()].to_vec())
    };

    // 0. what rules do to rows (rules.rs): changed logits and masks to the bit, log probabilities against f64
    let whole: Vec<usize> = (0..nan).collect();
    let mut wrong = 0;
    for batch in whole.chunks(ROWS) {
        let mut lg = upload(batch)?;
        let edits: Vec<Edits> = batch.iter().map(|&r| {
            let add = (0..[0, 1, 700][r % 3]).map(|_| (rng.below(v) as u32, rng.f() * 100.0)).collect();
            let mut allow = llguidance::toktrie::SimpleVob::alloc(v - r % 40); // a tokenizer may have fewer tokens than a row has logits
            for t in 0..allow.len() { if rng.below(3) == 0 { allow.allow_token(t as u32); } }
            Edits::new(add, (r % 4 != 1).then_some(allow))
        }).collect();
        let tops = Editor::new(g, v, ROWS)?.run(g, &e.core.prof, &mut lg, &edits, Some(TOP))?;
        g.stream.synchronize()?;
        let got = g.read_verified("edited logits", &lg)?;
        for (i, &r) in batch.iter().enumerate() {
            let x = &rows[r].1;
            wrong += (0..v).filter(|&t| { let want = if edits[i].allows(t as u32) { x[t] + edits[i].added(t as u32) } else { f32::NEG_INFINITY }; got[i * v + t].to_bits() != want.to_bits() }).count();
            let mut order: Vec<usize> = (0..v).filter(|&t| x[t] > f32::NEG_INFINITY).collect();
            if order.is_empty() { continue; }
            order.sort_by(|&a, &b| x[b].total_cmp(&x[a]).then(a.cmp(&b)));
            let sum = x[order[0]] as f64 + order.iter().map(|&t| (x[t] as f64 - x[order[0]] as f64).exp()).sum::<f64>().ln();
            let known = tops.known(i, order[0] as u32, TOP, &edits[i], || Err("the highest logit is not in the list".into()))?;
            let good = known.top.iter().map(|p| p.0 as usize).eq(order.iter().copied().take(TOP)) && known.top.iter().all(|p| (p.1 as f64 - (x[p.0 as usize] as f64 - sum)).abs() < 1e-5) && known.logprob == known.top[0].1;
            if !good { return Err(format!("sample-test: the log probabilities of row {} are wrong: {:?}", rows[r].0, known).into()); }
        }
    }
    if wrong > 0 { return Err(format!("sample-test: {wrong} edited logits are wrong").into()); }
    println!("FEATURE sample-test: {nan} rows with changed logits and masks are right to the bit, their log probabilities within 1e-5");

    // 1. every row under every setting; a batch mixes rows and settings
    let pairs: Vec<(usize, usize)> = (0..rows.len()).flat_map(|r| (0..settings.len()).map(move |s| (r, s))).collect();
    let (mut bad, mut worst, mut drawn) = (Vec::new(), 0f64, Vec::new());
    let limit_p = v as f64 * 2f64.powi(-44); // the mass the fixed-point weights can cut off (ferrix.cu, smp_weight)
    for (b, batch) in pairs.chunks(ROWS).enumerate() {
        let lg = upload(&batch.iter().map(|p| p.0).collect::<Vec<_>>())?;
        let reqs: Vec<(Sampling, u64)> = batch.iter().enumerate().map(|(j, p)| (settings[p.1], (b * ROWS + j) as u64)).collect();
        let toks = run(&mut sm, &lg, &reqs, &mut out)?;
        let (state, q) = sm.internals(g)?;
        for (j, &(r, si)) in batch.iter().enumerate() {
            let (x, s, pos) = (&rows[r].1, &reqs[j].0, reqs[j].1);
            drawn.push(toks[j]);
            if r >= nan { // a broken row has no kept set: only the -1
                if toks[j] != -1 { bad.push(format!("{} setting {si}: token {} want -1", rows[r].0, toks[j])); }
                continue;
            }
            let (ids, weights) = ref_filters(x, s);
            let (got, probs) = gpu_kept(x, &state[j * STATE_WORDS..(j + 1) * STATE_WORDS], &q[j * v..(j + 1) * v]);
            let sum: f64 = weights.iter().sum();
            let target = draw(s.seed, pos) as f64 / 18_446_744_073_709_551_616.0 * sum;
            let mut cum = 0.0;
            let want = ids.iter().zip(&weights).find(|&(_, &w)| { cum += w; cum > target }).map_or(0x7fff_ffff, |p| *p.0 as i32);
            let diff = if got == ids { probs.iter().zip(&weights).map(|(p, w)| (p - w / sum).abs()).fold(0.0, f64::max) } else { f64::INFINITY };
            if got == ids { worst = worst.max(diff); }
            if got != ids || diff > limit_p || toks[j] != want {
                bad.push(format!("{} setting {si}: kept {} want {}, probability diff {diff:.1e}, token {} want {want}", rows[r].0, got.len(), ids.len(), toks[j]));
            }
            if let Some(d) = dump.filter(|_| r < real) { std::fs::write(d.join(format!("kept{r}_{si}.u32")), got.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>())?; }
        }
    }
    for b in bad.iter().take(20) { println!("MISMATCH {b}"); }
    println!("FEATURE sample-test kept sets: {} rows x {} settings, {} mismatches, largest probability difference {worst:.1e} (limit {limit_p:.1e})", rows.len(), settings.len(), bad.len());
    let mut pass = bad.is_empty();

    // 2. 100,000 draws (positions 0.. of one seed) from one row, with a small top-k and with the whole vocabulary
    const DRAWS: usize = 100_000;
    let lg = upload(&[2; ROWS])?;
    for s in [set(1.5, 50, 0.95, 0.0), set(1.2, 0, 0.9, 0.0)] {
        let mut seen = vec![0u32; v];
        for first in (0..DRAWS).step_by(ROWS) {
            let reqs: Vec<(Sampling, u64)> = (0..ROWS).map(|j| (s, (first + j) as u64)).collect();
            for t in run(&mut sm, &lg, &reqs, &mut out)? { *seen.get_mut(t as usize).ok_or("sample-test: no token drawn")? += 1; }
        }
        let (ids, weights) = ref_filters(&rows[2].1, &s);
        let sum: f64 = weights.iter().sum();
        let (mut chi, mut bins, mut rest_e, mut rest_o, mut inside) = (0f64, 0usize, 0f64, 0f64, 0u64);
        for (&i, &w) in ids.iter().zip(&weights) {
            let (want, got) = (DRAWS as f64 * w / sum, seen[i as usize] as f64);
            inside += got as u64;
            if want >= 5.0 { chi += (got - want).powi(2) / want; bins += 1; } else { rest_e += want; rest_o += got; }
        }
        if rest_e > 0.0 { chi += (rest_o - rest_e).powi(2) / rest_e; bins += 1; }
        // the 99.9% point of chi-square with bins - 1 degrees of freedom (Wilson-Hilferty)
        let df = (bins.max(2) - 1) as f64;
        let limit = df * (1.0 - 2.0 / (9.0 * df) + 3.0902 * (2.0 / (9.0 * df)).sqrt()).powi(3);
        let ok = chi <= limit && inside == DRAWS as u64;
        pass &= ok;
        println!("FEATURE sample-test draws: top-k {} top-p {}: {DRAWS} draws over {} kept tokens, chi-square {chi:.1} (limit {limit:.1}, {df} degrees of freedom), {} outside the kept set{}",
            s.top_k, s.top_p, ids.len(), DRAWS as u64 - inside, if ok { "" } else { " FAIL" });
    }

    // 3. the same draw alone and as one of 8 rows
    let names: Vec<usize> = (0..ROWS).collect();
    let reqs: Vec<(Sampling, u64)> = (0..ROWS).map(|j| (settings[[1, 3, 4, 6, 7, 8, 0, 13][j]], 1000 + j as u64)).collect();
    let together = run(&mut sm, &upload(&names)?, &reqs, &mut out)?;
    let mut alone = Vec::new();
    for j in 0..ROWS { alone.extend(run(&mut sm, &upload(&[j])?, &reqs[j..=j], &mut out)?); }
    pass &= together == alone;
    println!("FEATURE sample-test alone = one of {ROWS} rows: {}", if together == alone { "same tokens" } else { "DIFFERENT tokens FAIL" });

    // a broken row among 8 good ones gives -1 and changes no other token
    for r in [nan, nan + 1] {
        let (mut names9, mut reqs9) = (names.clone(), reqs.clone());
        names9.insert(3, r);
        reqs9.insert(3, (settings[6], 2000));
        let mut got = run(&mut sm, &upload(&names9)?, &reqs9, &mut out)?;
        let at = got.remove(3);
        let ok = at == -1 && got == together;
        pass &= ok;
        println!("FEATURE sample-test {} row among {ROWS} good ones: token {at}, the other tokens {}{}", rows[r].0, if got == together { "unchanged" } else { "CHANGED" }, if ok { "" } else { " FAIL" });
    }

    // 4. time of one sampled token (one row), as the decode loop pays it: record upload, launches, wait
    let lg = upload(&[2])?;
    let mut times = Vec::new();
    for (name, s) in [("temperature", set(1.0, 0, 1.0, 0.0)), ("top-k 20", set(0.8, 20, 1.0, 0.0)), ("top-p 0.9", set(0.8, 0, 0.9, 0.0)), ("top-k 20 top-p 0.9 min-p 0.05", set(0.8, 20, 0.9, 0.05))] {
        for i in 0..20 { run(&mut sm, &lg, &[(s, i)], &mut out)?; }
        let t = std::time::Instant::now();
        for i in 0..200 { sm.run(g, &e.core.prof, &lg, &[(s, i)], &mut out)?; g.stream.synchronize()?; }
        times.push(format!("{name} {:.0} us", t.elapsed().as_secs_f64() * 1e6 / 200.0));
    }
    println!("FEATURE sample-test time per token on {}: {}", g.info.name, times.join(" | "));
    e.profile(true);
    for i in 0..50 { run(&mut sm, &lg, &[(set(0.8, 20, 0.9, 0.05), i)], &mut out)?; }
    e.profile(false);
    let kernels: Vec<String> = e.take_prof()?.iter().map(|(n, a)| format!("{n} {:.0} us x{}", a.ms * 1e3 / a.calls as f64, a.calls / 50)).collect();
    println!("FEATURE sample-test kernel time with all filters: {}", kernels.join(" | "));
    println!("HASH sample-test tokens {}", drawn.iter().chain(&together).fold(0xcbf29ce484222325u64, |h, &t| (h ^ t as u64).wrapping_mul(0x100000001b3)));
    if !pass { return Err("FAIL sample-test".into()); }
    println!("PASS");
    Ok(())
}

/// The token ids of the nine suite prompts, shortest first.
const BATCH_PROMPTS: &str = include_str!("../eval/batch_prompts.json");

/// What one request of batch-test gave: its tokens and the fp32 logits behind each.
#[derive(Default)]
struct Reply { toks: Vec<u32>, logits: Vec<Vec<f32>> }

/// Prompt, tokens to generate, sampling.
type Ask = (Vec<u32>, usize, Option<Sampling>);

/// Each request by itself, by the path of one slot, from a zero state.
fn alone_run(e: &mut Engine, reqs: &[Ask]) -> R<Vec<Reply>> {
    let mut alone = Vec::new();
    for (prompt, n, sampling) in reqs {
        e.reset(0)?;
        e.prefill(0, prompt, None)?;
        let mut r = Reply::default();
        for k in 0..*n {
            if k > 0 { e.forward_decode(0, r.toks[k - 1], prompt.len() + k - 1)?; }
            if let Some(s) = sampling { e.sample(s, k as u64)?; }
            r.toks.push(e.read_token()?);
            r.logits.push(e.read_logits()?);
        }
        alone.push(r);
    }
    for s in 0..e.slots() { e.forget(s); }
    Ok(alone)
}

/// (steps, fp32 logits that differ, replies that differ)
fn differ(alone: &[Reply], got: &[Reply]) -> (usize, usize, usize) {
    let (mut steps, mut words, mut toks) = (0, 0, 0);
    for (a, g) in alone.iter().zip(got) {
        toks += usize::from(a.toks != g.toks);
        steps += g.logits.len();
        words += a.logits.len().abs_diff(g.logits.len());
        words += a.logits.iter().zip(&g.logits).map(|(x, y)| x.iter().zip(y).filter(|(p, q)| p.to_bits() != q.to_bits()).count()).sum::<usize>();
    }
    (steps, words, toks)
}

/// One run of the scheduler in `slots` slots over `reqs`: `start` requests are read before the first step, then at most one
/// joins before each step and is read beside the answers. Returns every reply, the most requests that shared a step, the steps in which one ran while
/// another was still being read, and the prompt tokens that were not read again.
fn batch_run(e: &mut Engine, slots: usize, start: usize, reqs: &[Ask]) -> R<(Vec<Reply>, usize, usize, usize)> {
    let mut replies: Vec<Reply> = reqs.iter().map(|_| Reply::default()).collect();
    let mut queue = reqs.iter().enumerate();
    let mut sched: Sched<(usize, Vec<u32>)> = Sched::new(false);
    let (mut most, mut mixed, mut done, mut reused) = (0, 0, 0, 0);
    let mut on_tok = |job: &mut (usize, Vec<u32>), t: u32, _: Option<Known>| {
        job.1.push(t);
        true
    };
    let mut first = true;
    while done < reqs.len() {
        let mut ended = Vec::new();
        for _ in 0..if first { start } else { 1 } {
            if sched.busy() >= slots { break; }
            let Some((i, (prompt, n, sampling))) = queue.next() else { break };
            let slot = sched.free_slot(e, slots, prompt).ok_or("batch-test: no free slot")?;
            let r = Request { job: (i, Vec::new()), prompt: prompt.clone(), n: *n, stops: Vec::new(), sampling: *sampling, rules: None };
            sched.admit(slot, r);
        }
        loop {
            ended.extend(sched.read(e, &mut on_tok, Some(&mut |job: &(usize, Vec<u32>), row| replies[job.0].logits.push(row))));
            if !first || sched.reading() == 0 { break; }
        }
        first = false;
        sched.live = true; // from here on prompts are cut by the clock, as in the server
        most = most.max(sched.running());
        mixed += usize::from(sched.running() > 0 && sched.reading() > 0);
        ended.extend(sched.step(e, &mut on_tok, Some(&mut |job: &(usize, Vec<u32>), row| replies[job.0].logits.push(row))));
        for ((i, toks), r) in ended {
            reused += r?;
            replies[i].toks = toks;
            done += 1;
        }
    }
    Ok((replies, most, mixed, reused))
}

/// picture-test <model> <folder>: the pictures of eval/dump_pictures.py. Where the folder is of the same model: how far patches, rows and logits are from Hugging
/// Face fp32, beside bf16 there; the rows must be nearer than bf16 and the most likely token the same. For all models: a prompt read again from what the slot
/// holds, the next turn after it, and all pictures at once beside a text must give the tokens and logits of each alone from a zero state.
pub fn picture_test(dir: &std::path::Path, refs: &std::path::Path) -> R {
    use crate::{picture::{put_in, Picture}, read_f32, rel_l2, top1};
    const N: usize = 32;
    let (mut e, slots) = most_slots(Some(4), |slots| Engine::load_slots(dir, Some(4_608), None, slots))?;
    let most = e.pictures().ok_or("picture-test: this model reads no pictures here")?;
    let tk = crate::tok::Tok::load(dir)?;
    let pad = tk.id("<|image_pad|>").ok_or("no <|image_pad|>")?;
    let mut folders: Vec<_> = std::fs::read_dir(refs)?.filter_map(|d| Some(d.ok()?.path())).filter(|d| d.join("ids.json").exists()).collect();
    folders.sort();
    if folders.is_empty() { return Err(format!("picture-test: no pictures in {}", refs.display()).into()); }
    let (mut bad, mut asks, mut kept, mut want) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let greedy = |e: &mut Engine, slot: usize, prompt: &[u32]| crate::run(e, slot, true, prompt, N, &[], None, |_| true);
    for d in &folders {
        let name = d.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
        let file = std::fs::read_dir(d)?.filter_map(|f| Some(f.ok()?.path())).find(|f| f.extension().is_some_and(|x| x == "png" || x == "jpg")).ok_or("no picture in the folder")?;
        let file = std::fs::read(file)?;
        let t = std::time::Instant::now();
        let p = Picture::read(&file, most)?;
        let read_ms = t.elapsed().as_secs_f64() * 1e3;
        let patches = p.patches();
        // the first run brings what stays on the card
        let mut ms = [0.0; 2];
        for (i, ms) in ms.iter_mut().enumerate() {
            let one = if i == 0 { p.clone() } else { Picture::again(&p) };
            let t = std::time::Instant::now();
            e.see(&one, None)?;
            *ms = t.elapsed().as_secs_f64() * 1e3;
            if one.seen.get() != p.seen.get() { bad.push(format!("{name}: seen twice, other rows")); }
        }
        println!("{name}: {} x {} tokens, file read in {read_ms:.0} ms, seen in {:.0} ms, then {:.0} ms", p.rows, p.cols, ms[0], ms[1]);
        let mut ids: Vec<u32> = serde_json::from_slice(&std::fs::read(d.join("ids.json"))?)?;
        ids.dedup_by(|a, b| *a == pad && *b == pad);
        let prompt = put_in(&ids, pad, std::slice::from_ref(&p))?;
        e.forget(0);
        let first = greedy(&mut e, 0, &prompt)?;
        println!("{name}: {} tokens of prompt in {:.0} ms: {:?}", prompt.len(), first.prefill_ms, tk.decode(&first.out)?);
        let file = |n: &str| read_f32(&d.join(n).to_string_lossy());
        let (rows, ours) = (file("rows.bin")?, p.seen.get().ok_or("not seen")?);
        if rows.len() == ours.len() && file("logits_last.bin")?.len() == e.core.cfg.whole().vocab {
            // Hugging Face has each patch twice, once for each frame, colour by colour
            let half = |c: &[f32]| c.chunks_exact(512).flat_map(|c| c[..256].to_vec()).collect::<Vec<_>>();
            let theirs = half(&file("pixels.bin")?);
            let far = patches.iter().zip(&theirs).map(|(a, b)| (f16_value(*a) as f32 - b).abs() * 127.5).fold(0.0, f32::max);
            e.forget(0);
            e.prefill_session(0, &prompt)?;
            let (logits, l32, lbf, rbf) = (e.read_logits()?, file("logits_last.bin")?, file("logits_last_bf16.bin")?, file("rows_bf16.bin")?);
            let [r, rb, l, lb] = [rel_l2(ours, &rows), rel_l2(&rbf, &rows), rel_l2(&logits, &l32), rel_l2(&lbf, &l32)];
            let theirs: Vec<u32> = serde_json::from_slice(&std::fs::read(d.join("greedy.json"))?)?;
            let same = first.out.iter().zip(&theirs).take_while(|(a, b)| a == b).count();
            println!("{name}: against Hugging Face fp32: pixels at most {far:.1} of 255 away, rows {r:.5} (bf16 {rb:.5}), logits {l:.5} (bf16 {lb:.5}), {same} of {} tokens the same", theirs.len());
            if patches.len() != theirs_len(&d.join("pixels.bin"))? / 8 || r > rb || top1(&logits) != top1(&l32) { bad.push(format!("{name}: too far from Hugging Face")); }
        }
        let again = greedy(&mut e, 0, &prompt)?;
        if again.out != first.out { bad.push(format!("{name}: read again with {} tokens reused, other tokens", again.reused)); }
        // a shorter prompt has no saved state (save_points)
        if again.reused == 0 && prompt.len() >= 2 * CHUNK_STEP { bad.push(format!("{name}: read again, nothing reused")); }
        // the next turn, after the picture and the answer
        let next = [&prompt[..], &first.out, &ids[ids.len().saturating_sub(24)..]].concat();
        let after = greedy(&mut e, 0, &next)?;
        e.forget(1);
        if greedy(&mut e, 1, &next)?.out != after.out { bad.push(format!("{name}: the next turn has other tokens than alone")); }
        e.forget_all();
        asks.push((prompt, N, None));
        kept.push(p);
    }
    asks.push((tk.encode("The history of the printing press begins with")?, N, None));
    for a in &asks {
        e.forget_all();
        want.push(batch_run(&mut e, 1, 1, std::slice::from_ref(a))?.0.remove(0));
    }
    e.forget_all();
    let (got, together, _, _) = batch_run(&mut e, slots, 2, &asks)?;
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        if g.toks != w.toks || g.logits.iter().flatten().map(|x| x.to_bits()).ne(w.logits.iter().flatten().map(|x| x.to_bits())) { bad.push(format!("request {i} of {together} at once: other tokens or logits than alone")); }
    }
    drop(kept);
    for b in &bad { println!("FAILED {b}"); }
    println!("FEATURE picture-test {} pictures, {together} requests at once, {} checks failed", folders.len(), bad.len());
    if bad.is_empty() { Ok(()) } else { Err("picture-test failed".into()) }
}

/// Bytes of a file.
fn theirs_len(f: &std::path::Path) -> R<usize> { Ok(std::fs::metadata(f)?.len() as usize) }

/// Decode steps until the experts of new texts are on the card.
const LATER: usize = 200;

/// Total decode tokens per second of `b` requests with prompts of `len` tokens, after WARM steps: STEPS steps timed. With experts also after LATER more steps,
/// when those of these texts are on the card. With `profile`, then the GPU time of each kernel in PROFILED more steps.
fn batch_speed(e: &mut Engine, b: usize, text: &[u32], len: usize, profile: bool) -> R<(f64, f64)> {
    const WARM: usize = 8;
    const STEPS: usize = 64;
    const PROFILED: usize = 8;
    e.forget_all();
    let mut sched: Sched<()> = Sched::new(false);
    let made = std::cell::Cell::new(0);
    let mut on_tok = |_: &mut (), _: u32, _: Option<Known>| { made.set(made.get() + 1); true };
    for i in 0..b {
        // each request its own text, so that no two read the same cache lines of the KV cache
        let prompt: Vec<u32> = (0..len).map(|j| text[(i * 37 + j) % text.len()]).collect();
        let r = Request { job: (), prompt, n: 1 + (WARM + 2 * STEPS + LATER + PROFILED) * (1 + crate::model::draft::GUESSES), stops: Vec::new(), sampling: None, rules: None };
        sched.admit(i, r);
    }
    while sched.reading() > 0 {
        if let Some((_, r)) = sched.read(e, &mut on_tok, None).pop() { r?; return Err("batch-test: a speed request ended at its first token".into()); }
    }
    let mut run = |e: &mut Engine, sched: &mut Sched<()>, steps: usize| -> R {
        for _ in 0..steps {
            for (_, r) in sched.step(e, &mut on_tok, None) { r?; }
        }
        Ok(())
    };
    run(e, &mut sched, WARM)?;
    let mut timed = |e: &mut Engine, sched: &mut Sched<()>| -> R<f64> {
        e.sync()?;
        let (t, before) = (std::time::Instant::now(), made.get());
        run(e, sched, STEPS)?;
        Ok((made.get() - before) as f64 / t.elapsed().as_secs_f64())
    };
    let first = timed(e, &mut sched)?;
    let later = if e.core.experts().is_none() { first } else {
        for _ in 0..LATER { for (_, r) in sched.step(e, &mut |_, _, _| true, None) { r?; } }
        timed(e, &mut sched)?
    };
    if profile {
        e.profile(true);
        run(e, &mut sched, PROFILED)?;
        e.profile(false);
        let (table, ms) = crate::metrics::prof_table(&e.take_prof()?, &e.core.gpu.info);
        println!("-- {b} requests, {PROFILED} steps: {:.3} ms of kernels a step --", ms / PROFILED as f64);
        crate::metrics::print_prof(&table);
    }
    Ok((first, later))
}

/// Milliseconds until all of several short prompts have their first token: one prompt after the other, and in one call.
fn prompts_at_once(e: &mut Engine, text: &[u32]) -> R {
    let n = e.slots().min(4);
    let mut said = Vec::new();
    for len in [32usize, 128, 512] {
        if n * len > e.together() { continue; }
        let mut ms = [Vec::new(), Vec::new()];
        for round in 0..6 {
            for (how, ms) in ms.iter_mut().enumerate() {
                for s in 0..n { e.forget(s); }
                // other texts every time, the same for both ways
                let prompts: Vec<Vec<u32>> = (0..n).map(|s| (0..len).map(|j| text[(round * 977 + s * 131 + j) % text.len()]).collect()).collect();
                e.sync()?;
                let t = std::time::Instant::now();
                let mut all = prompts.iter().enumerate().map(|(s, p)| Ok((s, e.read_begin(s, p, &[])?))).collect::<R<Vec<_>>>()?;
                for group in all.chunks_mut(if how == 0 { 1 } else { n }) {
                    let mut call: Vec<Prompt> = group.iter_mut().map(|(slot, r)| Prompt { slot: *slot, toks: &prompts[*slot], r }).collect();
                    while call.iter().any(|p| !p.r.done()) { e.read_call(&mut call, None)?; }
                    for i in 0..call.len() { e.last_of(i)?; e.read_token()?; }
                }
                if round > 0 { ms.push(t.elapsed().as_secs_f64() * 1e3); }
            }
        }
        let [one, all] = ms.map(mid);
        said.push(format!("{len} tokens: {one:.1} and {all:.1}"));
    }
    println!("FEATURE batch-test ms until {n} prompts have their first tokens, one after the other and in one call: {}", said.join(", "));
    for s in 0..n { e.forget(s); }
    Ok(())
}

/// The share of `b` times the speed of one request that `b` requests together must reach: every model and quantization, every card.
const LEAST_SHARE: f64 = 0.70;

/// Total decode speed by the number of requests. An error if the most requests (up to 8) reach less than LEAST_SHARE. Without guesses, then with them.
fn batch_speeds(e: &mut Engine, most_slots: usize, text: &[u32]) -> R {
    e.guesses(false);
    if e.together() > 0 { prompts_at_once(e, text)?; }
    let counts: Vec<usize> = [1, 2, 4, 8].into_iter().filter(|&b| b <= most_slots).collect();
    let most = *counts.last().unwrap();
    let mut low = Vec::new();
    for len in [128usize, 1024] {
        let (mut speeds, mut one) = (Vec::new(), 0.0);
        let mut later = Vec::new();
        for &b in &counts {
            let (first, then) = batch_speed(e, b, text, len, len == 128 && (b == 1 || b == most))?;
            speeds.push((b, first));
            later.push(format!("{b}: {then:.1} ({:.0}%)", 100.0 * then / (b as f64 * later.first().map_or(then, |_: &String| one))));
            if b == 1 { one = then; }
        }
        let share = |&(b, tps): &(usize, f64)| tps / (b as f64 * speeds[0].1);
        let line: Vec<String> = speeds.iter().map(|s| format!("{}: {:.1} ({:.0}%)", s.0, s.1, 100.0 * share(s))).collect();
        println!("FEATURE batch-test decode tok/s in total at {len} tokens of context, by requests (share of as many times one request): {}", line.join(", "));
        if e.core.experts().is_some() { println!("FEATURE batch-test the same {LATER} steps later: {}", later.join(", ")); }
        let s = share(speeds.last().unwrap());
        // shortcut: experts that no two requests share take their time from the RAM of the host, which no batch makes faster; a goal for them comes with #113
        if s < LEAST_SHARE && e.core.experts().is_none() { low.push(format!("{:.0}% at {len} tokens", 100.0 * s)); }
    }
    e.guesses(true);
    if e.can_guess() {
        let speeds = counts.iter().map(|&b| Ok(format!("{b}: {:.1}", batch_speed(e, b, text, 128, false)?.1))).collect::<R<Vec<_>>>()?;
        println!("FEATURE batch-test the same with guesses, at 128 tokens of context: {}", speeds.join(", "));
    }
    if low.is_empty() { return Ok(()); }
    println!("FEATURE FAIL batch-test: {most} requests reach {} of {most} times one request, less than {:.0}%", low.join(" and "), 100.0 * LEAST_SHARE);
    Err(format!("batch-test: {most} requests at once are too slow").into())
}

/// A large model on a small card holds fewer slots (the 4B on 12 GB): the engine with the most that fit, from `start_at` down (a count that fits loads once).
fn load_most(dir: &std::path::Path, start_at: Option<usize>) -> R<(Engine, usize)> {
    most_slots(start_at, |slots| Engine::load_slots(dir, Some(8192), None, slots))
}

fn most_slots(start_at: Option<usize>, load: impl Fn(usize) -> R<Engine>) -> R<(Engine, usize)> {
    const SLOTS: usize = 9;
    let mut slots = start_at.unwrap_or(SLOTS).clamp(2, SLOTS);
    if slots < SLOTS { println!("FEATURE batch-test more than {slots} slots are not tested here"); }
    loop {
        match load(slots) {
            Err(m) if slots > 2 && m.to_string().contains("does not fit") => {
                println!("FEATURE batch-test {slots} slots are not tested: {m}");
                slots -= 1;
            }
            e => return Ok((e?, slots)),
        }
    }
}

/// batch-speed <model> [slots]: the speed part of batch-test alone.
pub fn batch_speed_test(dir: &std::path::Path, start_at: Option<usize>) -> R {
    let (mut e, most_slots) = load_most(dir, start_at)?;
    let file: Value = serde_json::from_str(BATCH_PROMPTS)?;
    let text: Vec<u32> = serde_json::from_value(file["long"].clone())?;
    batch_speeds(&mut e, most_slots, &text)
}

/// The nine suite prompts and one of 7,000 tokens, with different numbers of tokens to generate; every second one is sampled.
fn asks() -> R<Vec<Ask>> {
    let file: Value = serde_json::from_str(BATCH_PROMPTS)?;
    let mut reqs = ["fr", "p1", "p2", "p3", "p4", "med", "p5", "p6", "long"].iter().enumerate().map(|(i, name)| -> R<_> {
        let ids: Vec<u32> = serde_json::from_value(file[name].clone())?;
        let sampling = (i % 2 == 1).then(|| Sampling { temperature: 0.8, top_k: 40, top_p: 0.95, min_p: 0.0, seed: 100 + i as u64 });
        // different lengths, so requests leave at different steps; the fifth (245 tokens) passes 256 keys, where the attention kernel changes, on the way
        Ok((ids, 14 + 5 * ((i * 4) % 9), sampling))
    }).collect::<R<Vec<_>>>()?;
    let deep = (0..7000).map(|i| reqs[8].0[i % reqs[8].0.len()]).collect();
    reqs.push((deep, 14, Some(Sampling { temperature: 0.8, top_k: 40, top_p: 0.95, min_p: 0.0, seed: 109 })));
    Ok(reqs)
}

/// Tokens of a first turn of `five_chats`.
const TURN: usize = 1500;
/// More chats than two slots, two turns each: the second turn finds the first one in RAM.
fn five_chats(text: &[u32]) -> Vec<Ask> {
    (0..2).flat_map(|turn| (0..5).map(move |i| (i, turn))).map(|(i, turn)| ((0..TURN + 200 * turn).map(|j| text[(i * 101 + j * 3) % text.len()]).collect(), 6, None)).collect()
}

/// batch-test <model>: what a request gets must not depend on what runs next to it (--slots). The nine suite prompts and one of 7,000 tokens, which takes
/// several prefill calls with decode steps of the others between them, run alone, then together in 2, 4, 8 and 9 slots (9: a step in two groups), joining
/// between decode steps and ending at different lengths, every second one sampled: every token and every step's fp32 logits must be those of the run alone, bit for bit.
/// The same for prompts with a common start, which only one of them may read. Then the total decode speed of 1, 2, 4 and 8 requests (batch_speeds).
pub fn batch_test(dir: &std::path::Path, start_at: Option<usize>) -> R {
    let reqs = asks()?;
    let (mut e, most_slots) = load_most(dir, start_at)?;

    let alone = alone_run(&mut e, &reqs)?;
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    for r in &alone { for row in &r.logits { for x in row { std::hash::Hasher::write_u32(&mut hash, x.to_bits()); } } }
    println!("HASH batch-test-alone {:016x}", std::hash::Hasher::finish(&hash));

    let mut failed = 0;
    // these runs start full: on a slow model the first answers end before the last request has been read beside them
    let mut runs: Vec<(usize, usize)> = [(2, 2), (4, 4), (8, 8), (9, 9)].into_iter().filter(|r| r.0 <= most_slots).collect();
    if runs.last().is_some_and(|r| r.0 < most_slots) { runs.push((most_slots, most_slots)); }
    for (slots, start) in runs {
        e.forget_all(); // the run before had the same prompts
        let (got, most, mixed, _) = batch_run(&mut e, slots, start, &reqs)?;
        let (steps, words, toks) = differ(&alone, &got);
        let ok = words == 0 && toks == 0 && most == slots.min(reqs.len()) && mixed > 0;
        failed += usize::from(!ok);
        println!("FEATURE batch-test {slots} slots: {} requests, up to {most} in a step, {mixed} steps beside a prompt still being read, {steps} steps of fp32 logits against alone: {words} differing words, {toks} replies differ{}", got.len(), if ok { "" } else { " FAIL" });
    }

    // twelve prompts with the same first 3,000 tokens: only the first of them reads those, the others copy them from its slot, whether it is still reading,
    // answering or done. When it is read before another one is there, the second reads them too: only then is it known where the shared part ends.
    const SHARED: usize = 3000;
    let text = &reqs[8].0;
    let same: Vec<Ask> = (0..12).map(|i| {
        let own = (0..90 + 40 * i).map(|j| text[(i * 37 + j) % text.len()]);
        ((0..SHARED).map(|j| text[j * 7 % text.len()]).chain(own).collect(), 6 + i, None)
    }).collect();
    let alone = alone_run(&mut e, &same)?;
    for (slots, start) in [(2, 2), (4, 1), (8, 8)].into_iter().filter(|r| r.0 <= most_slots) {
        for s in 0..e.slots() { e.forget(s); }
        let (got, _, _, reused) = batch_run(&mut e, slots, start, &same)?;
        let (steps, words, toks) = differ(&alone, &got);
        let ok = words == 0 && toks == 0 && reused >= (same.len() - if start > 1 { 1 } else { 2 }) * (SHARED - 2 * crate::model::CHUNK_STEP);
        failed += usize::from(!ok);
        println!("FEATURE batch-test {slots} slots: {} prompts with the same first {SHARED} tokens, {reused} tokens copied and not read, {steps} steps of fp32 logits against alone: {words} differing words, {toks} replies differ{}", same.len(), if ok { "" } else { " FAIL" });
    }

    // other kernels read a prompt of under 16 tokens: a longer one that begins like it, in the same slot, must not keep its K and V
    let long: Vec<u32> = text.iter().cycle().take(1000).copied().collect();
    let alone = alone_run(&mut e, &[(long.clone(), 1, None)])?;
    e.prefill_session(0, &long)?;
    for n in [1, 9] {
        e.prefill_session(1, &long[..n])?;
        let reused = e.prefill_session(1, &long)?;
        let words = alone[0].logits[0].iter().zip(&e.read_logits()?).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
        let ok = words == 0 && reused > 0;
        failed += usize::from(!ok);
        println!("FEATURE batch-test a prompt of {n} tokens, then in its slot one that begins with it, {reused} tokens copied from another slot: {words} differing words{}", if ok { "" } else { " FAIL" });
    }

    // more chats than slots, two turns each: the second turn finds the first one in RAM
    let chats = five_chats(text);
    let alone = alone_run(&mut e, &chats)?;
    let (got, _, _, reused) = batch_run(&mut e, 2, 1, &chats)?;
    let (steps, words, toks) = differ(&alone, &got);
    let ok = words == 0 && toks == 0 && reused >= 5 * (TURN - 2 * crate::model::CHUNK_STEP);
    failed += usize::from(!ok);
    println!("FEATURE batch-test 2 slots: 5 chats of two turns, {} of them wait in RAM, {reused} tokens not read again, {steps} steps of fp32 logits against alone: {words} differing words, {toks} replies differ{}", e.parked()[0], if ok { "" } else { " FAIL" });

    // a chat of two turns that lost its slot, and then its last message changed: read again from the turn before; and the chat as it was is still there
    let words_of = |from: usize, n: usize| (from..from + n).map(|j| text[j * 5 % text.len()]);
    let one: Vec<u32> = words_of(0, 1500).collect();
    let two: Vec<u32> = one.iter().copied().chain(words_of(1500, 800)).collect();
    let edited: Vec<u32> = two[..1700].iter().copied().chain(words_of(4001, 500)).collect();
    let want: Vec<Vec<u32>> = [&edited, &two].iter().map(|p| alone_run(&mut e, &[((*p).clone(), 1, None)]).map(|a| a[0].logits[0].iter().map(|x| x.to_bits()).collect())).collect::<R<_>>()?;
    e.forget_all();
    e.prefill_session(0, &one)?;
    e.prefill_session(0, &two)?;
    e.prefill_session(0, &words_of(9000, 900).collect::<Vec<_>>())?;
    for (p, want, least, what) in [(&edited, &want[0], one.len(), "its last message changed"), (&two, &want[1], two.len(), "as it was")] {
        let reused = e.prefill_session(0, p)?;
        let words = want.iter().zip(&e.read_logits()?).filter(|(a, b)| **a != b.to_bits()).count();
        let ok = words == 0 && reused + 2 * crate::model::CHUNK_STEP >= least;
        failed += usize::from(!ok);
        println!("FEATURE batch-test a chat from RAM, {what}: {reused} of {} tokens not read again, {words} differing words{}", p.len(), if ok { "" } else { " FAIL" });
        e.prefill_session(0, &words_of(9000, 900).collect::<Vec<_>>())?;
    }
    e.forget_all();

    if e.core.experts().is_some() {
        // a chat rests while another request runs: its KV cache makes room for experts, and is back for the second turn. It leaves a part per step, and with guesses
        // an answer has half as many steps as tokens
        let three = [chats[0].clone(), (reqs[0].0.clone(), 160, None), chats[5].clone()];
        let alone = alone_run(&mut e, &three)?;
        let mut got = batch_run(&mut e, 2, 1, &three[..1])?.0;
        e.age();
        got.extend(batch_run(&mut e, 2, 1, &three[1..2])?.0);
        let away = e.parked()[1];
        let (last, _, _, reused) = batch_run(&mut e, 2, 1, &three[2..])?;
        got.extend(last);
        let (steps, words, toks) = differ(&alone, &got);
        let ok = words == 0 && toks == 0 && away > 0 && reused >= TURN - 2 * crate::model::CHUNK_STEP;
        failed += usize::from(!ok);
        println!("FEATURE batch-test the KV caches of {away} chats that rest are in RAM, {reused} tokens of the next turn not read again, {steps} steps of fp32 logits against alone: {words} differing words, {toks} replies differ{}", if ok { "" } else { " FAIL" });
    }

    let speed = batch_speeds(&mut e, most_slots, &reqs[8].0);
    if failed > 0 { return Err(format!("batch-test: {failed} runs failed").into()); }
    speed
}

/// Milliseconds to the first token of prompts of some lengths, and decode tok/s behind the first and the last of them.
fn pair_speeds(e: &mut Engine, text: &[u32], what: &str) -> R {
    e.guesses(false); // the text repeats itself, so all of them would be right; guess-test has their speed
    let (mut first, mut second, mut decode) = (Vec::new(), Vec::new(), Vec::new());
    for len in [64usize, 512, 2048, 4096, 16_384] {
        let prompt: Vec<u32> = text.iter().cycle().take(len).copied().collect();
        let mut ms = Vec::new();
        for _ in 0..if len < 4096 { 7 } else { 3 } { ms.push(first_token_ms(e, &prompt, false)?.0); }
        first.push(format!("{len}: {:.1} ms ({:.0} tok/s)", mid(ms.clone()), len as f64 / mid(ms) * 1e3));
        // as a server does it: with saved states, and up to the second token, in front of which the cards bring the states to where the answer is written
        let mut both = [Vec::new(), Vec::new()];
        for rep in 0..if len < 4096 { 7 } else { 3 } {
            // another text each time, of which no slot and no chat in RAM has the start, in an empty slot
            let prompt: Vec<u32> = text.iter().cycle().skip(1 + 37 * (first.len() * 7 + rep)).take(len).copied().collect();
            e.forget(0);
            e.sync()?;
            let t = std::time::Instant::now();
            e.prefill_session(0, &prompt)?;
            let tok = e.read_token()?;
            both[0].push(t.elapsed().as_secs_f64() * 1e3);
            e.forward_decode(0, tok, len)?;
            e.read_token()?;
            both[1].push(t.elapsed().as_secs_f64() * 1e3);
        }
        let [one, two] = both.map(mid);
        second.push(format!("{len}: {one:.1} and {two:.1} ms"));
        if len != 512 && len != 16_384 { continue; }
        let mut tok = e.read_token()?;
        let mut ms = Vec::new();
        for pos in len..len + 100 {
            let t = std::time::Instant::now();
            e.forward_decode(0, tok, pos)?;
            tok = e.read_token()?;
            ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        decode.push(format!("{:.1} at {len}", 1e3 / mid(ms.split_off(8))));
    }
    let (mut many, slots) = (Vec::new(), e.slots());
    for b in [2, 4, 8].into_iter().filter(|&b| b <= slots) { many.push(format!("{b}: {:.0}", batch_speed(e, b, text, 128, false)?.0)); }
    println!("PAIR speed {what}, with saved states, first and second token {}", second.join(", "));
    println!("PAIR speed {what}: first token {} | decode tok/s {} | requests at once, tok/s of all {}", first.join(", "), decode.join(", "), many.join(", "));
    Ok(())
}

/// pair-test <model> [layout ...]: on the two cards of FERRIX_GPU every token and logit must be that of the first card alone, bit for bit, for each layout (none: the
/// one the engine picks): the requests of batch-test one by one, then together in slots, then with a bit flipped on the way between the cards. And the speed of both.
pub fn pair_test(dir: &std::path::Path, layouts: &[String]) -> R {
    const CTX: usize = 16_640;
    let mut reqs = asks()?;
    // prompts whose last call is one token, which the decode kernels read
    for len in [1, 2049] { reqs.push((reqs[8].0.iter().cycle().take(len).copied().collect(), 14, None)); }
    let load = |slots: usize, cards: usize, par: Option<&str>| {
        let mut gpus = Gpu::select_all()?;
        if gpus.len() != 2 { return Err("pair-test needs FERRIX_GPU=<card>,<card>".into()); }
        gpus.truncate(cards);
        Engine::load_on(dir, Some(CTX), None, slots, gpus, par)
    };
    let (mut e, slots) = most_slots(Some(8), |slots| load(slots, 1, None))?;
    let alone = alone_run(&mut e, &reqs)?;
    let chats = five_chats(&reqs[8].0);
    let chats_alone = alone_run(&mut e, &chats)?;
    let cards = e.cards();
    pair_speeds(&mut e, &reqs[8].0, &cards)?;
    drop(e);
    let mut failed = 0;
    let picked: Vec<Option<&str>> = if layouts.is_empty() { vec![None] } else { layouts.iter().map(|l| Some(l.as_str())).collect() };
    for par in picked {
        let what = par.unwrap_or("auto");
        // a layout may have room for fewer slots than the first card alone
        let (mut e, slots) = most_slots(Some(slots), |slots| load(slots, 2, par))?;
        let kind = e.layout();
        // an engine that finds a mistake of its own goes on with another layout
        if par.is_some_and(|p| p.split(':').next() != Some(kind)) { failed += 1; println!("PAIR {what}: runs as {kind} FAIL"); }
        let mut check = |name: &str, want: &[Reply], got: &[Reply]| {
            let (steps, words, toks) = differ(want, got);
            failed += usize::from(words + toks > 0);
            println!("PAIR {what}, {name}: {steps} steps of fp32 logits against one card: {words} differing words, {toks} replies differ{}", if words + toks > 0 { " FAIL" } else { "" });
        };
        check("one by one", &alone, &alone_run(&mut e, &reqs)?);
        check(&format!("in {slots} slots"), &alone, &batch_run(&mut e, slots, 2, &reqs)?.0);
        e.forget_all();
        let (got, _, _, reused) = batch_run(&mut e, 2, 1, &chats)?;
        let waited = e.parked()[0];
        check(&format!("5 chats of two turns, {waited} of them wait in RAM, {reused} tokens not read again"), &chats_alone, &got);
        e.forget_all();
        let before = e.flips();
        e.flip_next()?;
        check("a flipped bit on the way", &alone[9..], &alone_run(&mut e, &reqs[9..])?);
        let mut found = vec![("the second turns read little", waited > 0 && reused >= 5 * (TURN - 2 * crate::model::CHUNK_STEP)), ("the flipped bit was found", e.flips() == before + match kind { "both" | "turns" => 2, "one" => 0, _ => 1 })];
        if ["rows", "both", "turns"].contains(&kind) {
            // the second card does not take part in a step: an error within seconds, and the next request is right again
            let t = std::time::Instant::now();
            found.push(("a card that stays away is an error", e.half_step(0, 1, 7100)? && t.elapsed().as_secs() < 15));
            for s in 0..e.slots() { e.forget(s); }
            check("after a card stayed away", &alone[9..], &alone_run(&mut e, &reqs[9..])?);
        }
        for (name, ok) in found { println!("PAIR {what}, {name}: {}", if ok { "yes" } else { "no FAIL" }); failed += usize::from(!ok); }
        let cards = e.cards();
        pair_speeds(&mut e, &reqs[8].0, &format!("{what} on {cards}"))?;
    }
    if failed > 0 { return Err(format!("FAIL pair-test: {failed} checks").into()); }
    println!("PASS pair-test");
    Ok(())
}

/// expert-test <model>: the logits must not depend on where the experts run. The same answer is decoded with no place for them on the card, with a few, and
/// with all that fit, each time from empty places, so that experts move in and out meanwhile.
pub fn expert_test(dir: &std::path::Path, text: &std::path::Path) -> R {
    use std::hash::Hasher;
    const N: usize = 160;
    let tk = crate::tok::Tok::load(dir)?;
    let prompt = tk.encode("Explain step by step how a refrigerator moves heat from a cold place to a warm one, then write a short Python function that converts Celsius to Kelvin.")?;
    let text = tk.encode(&std::fs::read_to_string(text)?)?;
    if text.len() < 4 * 4096 { return Err(format!("the text has {} tokens, and the prompts take {}", text.len(), 4 * 4096).into()); }
    let mut e = Engine::load(dir, Some(4160), None)?;
    if e.core.experts().is_none() { return Err("this model has no experts".into()); }
    let all = e.core.experts().unwrap().seat(0)?;
    let mut answer: Vec<u32> = Vec::new();
    let mut want: Vec<u64> = Vec::new();
    let mut bad = 0;
    // no places twice: the second time decides whether a difference comes from the places or from the run
    // the last time with what the one before left on the card
    let plain = [(0, false), (0, false), (37.min(all), false), (all, false), (all, false), (all, false)];
    e.guesses(true);
    // a model that guesses gives the same logits with its guesses, from empty places and then from full ones
    let guessing = if e.can_guess() { &[(0, true), (37.min(all), true), (all, true), (all, true)][..] } else { &[] };
    for (run, &(places, guess)) in plain.iter().chain(guessing).enumerate() {
        if run != 5 && run != 9 { e.core.experts().unwrap().seat(places)?; }
        e.reset(0)?;
        e.prefill(0, &prompt, None)?;
        let first = e.read_token()?;
        if answer.is_empty() { answer.push(first); }
        e.guesses(guess);
        e.core.experts().unwrap().counts();
        e.core.experts().unwrap().read_ns();
        let mut got = Vec::new();
        // the logits are read for every token, but not timed
        let mut ms = 0.0;
        for i in 0..N {
            let t = std::time::Instant::now();
            e.forward_decode(0, answer[i], prompt.len() + i)?;
            let next = e.read_token()?;
            ms += t.elapsed().as_secs_f64() * 1e3;
            if answer.len() == i + 1 { answer.push(next); }
            let mut h = std::collections::hash_map::DefaultHasher::new();
            for x in e.read_logits()? { h.write_u32(x.to_bits()); }
            got.push(h.finish());
        }
        let [picks, misses, copies, work, reads] = e.core.experts().unwrap().counts();
        let [file, bytes] = e.core.experts().unwrap().read_ns();
        if want.is_empty() { want.clone_from(&got); }
        let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        bad += differ;
        if guess {
            let [made, right] = e.guesses(true);
            println!("{places:3} places, {right} of {made} guesses right: {differ} of {N} tokens have other logits, {:.1} tok/s", N as f64 / ms * 1e3);
            continue;
        }
        println!("{places:3} places: {differ} of {N} tokens have other logits, {:.1}% of the picks on the card, {:.1} copies per token, {:.1} tok/s; CPU {:.1} us per expert, {:.2} ms per token; {:.1} reads of the file per token, {:.2} ms in it and {:.2} ms at the bytes for each", 100.0 - misses as f64 * 100.0 / picks.max(1) as f64, copies as f64 / N as f64, N as f64 * 1e3 / ms,
            work as f64 / 1e3 / misses.max(1) as f64, work as f64 / 1e6 / N as f64, reads as f64 / N as f64, file as f64 / 1e6 / reads.max(1) as f64, bytes as f64 / 1e6 / reads.max(1) as f64);
    }
    for places in [0, all] {
        e.core.experts().unwrap().seat(places)?;
        for (l, differ) in e.core.check_rows()? {
            bad += differ;
            println!("{places:3} places, layer {l}: {differ} values of 75 rows differ between a prompt call and decode steps");
        }
        // every cut of a prompt, with whatever the ones before left on the card; the long ones reach the sparse attention of Qwen4
        let mut want = None;
        for ends in [&[600][..], &[64, 600], &[512, 600], &[64, 128, 320, 576, 600], &[1024, 2048, 2600], &[64, 960, 1984, 2112, 2600]] {
            let n = ends[ends.len() - 1];
            if ends[0] == 1024 { want = None; }
            e.reset(0)?;
            e.prefill_calls(0, &text[..n], ends)?;
            let got: Vec<u32> = e.read_logits()?.iter().map(|x| x.to_bits()).collect();
            let want = want.get_or_insert_with(|| got.clone());
            let differ = got.iter().zip(want.iter()).filter(|(a, b)| a != b).count();
            bad += differ;
            println!("{places:3} places, prompt cut at {ends:?}: {differ} logits differ");
        }
    }
    for (n, differ, ms) in e.core.check_head()? {
        bad += differ;
        println!("{n} rows of logits: {differ} differ when two cards share the lm_head; {:.3} ms on one card, {:.3} ms on two", ms[0], ms[1]);
    }
    if e.core.experts().unwrap().two() {
        // the second card does not take part in a step: an error within seconds, and the next request is right again
        let step = |e: &mut Engine, i: usize| -> R<u32> { e.forward_decode(0, answer[i], prompt.len() + i)?; e.read_token() };
        e.reset(0)?;
        e.prefill(0, &prompt, None)?;
        for i in 0..20 { step(&mut e, i)?; }
        let t = std::time::Instant::now();
        e.core.experts().unwrap().absent.set(true);
        // the first tokens may be guesses that the last step has checked
        let error = (20..21 + crate::model::draft::GUESSES).any(|i| step(&mut e, i).is_err()) && t.elapsed().as_secs() < 15;
        e.core.experts().unwrap().absent.set(false);
        e.reset(0)?;
        e.prefill(0, &prompt, None)?;
        let mut differ = usize::from(e.read_token()? != answer[0]);
        for i in 0..N - 1 { differ += usize::from(step(&mut e, i)? != answer[i + 1]); }
        bad += differ + usize::from(!error);
        println!("a second card that stays away is an error: {}; {differ} of {N} tokens differ in the next answer", if error { "yes" } else { "no" });
    }
    // a bit that changed in RAM: a copy to the card notices, and the bytes are read again; so does the check that runs beside the answers
    for seen in ["a copy to the card", "the check"] {
        let read = |e: &mut Engine| -> R<Vec<u32>> { e.reset(0)?; e.prefill(0, &text[..600], None)?; Ok(e.read_logits()?.iter().map(|x| x.to_bits()).collect()) };
        let want = read(&mut e)?;
        let m = e.core.experts().unwrap();
        let id = m.flip(0);
        let fixed = seen == "the check" && m.kept().check(id)?;
        m.seat(0)?;
        let differ = read(&mut e)?.iter().zip(&want).filter(|(a, b)| a != b).count();
        let left = e.core.experts().unwrap().kept().check(id)?;
        let good = differ == 0 && !left && fixed == (seen == "the check");
        bad += usize::from(!good);
        println!("a bit of expert {id} of layer 0 changed in RAM, and {seen} finds it: {differ} logits differ, {}", if good { "repaired" } else { "NOT repaired" });
    }
    // other texts than those below, as the runs before this one
    e.core.experts().unwrap().forget_use();
    for (prompt, ..) in asks()?.iter().take(8) { e.reset(0)?; e.prefill(0, prompt, None)?; }
    e.core.experts().unwrap().note();
    for n in [64, 512, 1024, 4096] {
        let read = |e: &mut Engine, i: usize| -> R<f64> {
            e.reset(0)?;
            e.core.gpu.stream.synchronize()?;
            let t = std::time::Instant::now();
            e.prefill(0, &text[i * n..(i + 1) * n], None)?;
            e.read_token()?;
            Ok(n as f64 / t.elapsed().as_secs_f64())
        };
        // no limit: with one, a place more or less for the KV cache would empty all of them
        e.core.experts().unwrap().seat(usize::MAX)?;
        let mut speeds = vec![read(&mut e, 0)?];
        e.core.experts().unwrap().seat(usize::MAX)?;
        e.warm()?;
        for i in 0..4 { speeds.push(read(&mut e, i)?); }
        println!("prompt of {n} tokens: {:.0} tok/s with no expert on the card, {:.0} tok/s as the first one after a load, then {:.0}, {:.0} and {:.0} tok/s for the next parts of the text", speeds[0], speeds[1], speeds[2], speeds[3], speeds[4]);
        e.profile(true);
        read(&mut e, 0)?;
        let (table, total) = metrics::prof_table(&e.take_prof()?, &e.core.gpu.info);
        e.profile(false);
        println!("kernels of a prompt of {n} tokens, {total:.1} ms:");
        metrics::print_prof(&table);
    }
    // the first answer after a start, and the same one again
    e.core.experts().unwrap().seat(usize::MAX)?;
    e.warm()?;
    let mut speeds = Vec::new();
    for _ in 0..2 {
        e.reset(0)?;
        e.prefill(0, &prompt, None)?;
        let mut tok = e.read_token()?;
        e.core.experts().unwrap().counts();
        let t = std::time::Instant::now();
        for i in 0..N { e.forward_decode(0, tok, prompt.len() + i)?; tok = e.read_token()?; }
        speeds.push((N as f64 / t.elapsed().as_secs_f64(), e.core.experts().unwrap().counts()[4]));
    }
    println!("first answer after a load: {:.1} tok/s with {} reads of the file, the same one again {:.1} tok/s with {}", speeds[0].0, speeds[0].1, speeds[1].0, speeds[1].1);
    e.reset(0)?;
    e.prefill(0, &prompt, None)?;
    for i in 0..N - 40 { e.forward_decode(0, answer[i], prompt.len() + i)?; }
    e.core.gpu.stream.synchronize()?;
    e.profile(true);
    let from = N - 40;
    for i in from..N { e.forward_decode(0, answer[i], prompt.len() + i)?; }
    let (table, total) = metrics::prof_table(&e.take_prof()?, &e.core.gpu.info);
    e.profile(false);
    println!("kernels of {} tokens, {:.2} ms per token; moe.merge holds the wait for the CPU:", N - from, total / (N - from) as f64);
    metrics::print_prof(&table);
    println!("{}", tk.decode(&answer)?);
    if e.can_guess() {
        // other kinds of text: greedy answers of 200 tokens, from what the places have
        for ask in ["Write a Python class for a binary search tree with insert, delete and in-order iteration.", "Give me a JSON list of the eight planets with name, diameter_km and moons.", "Tell me a short story about a lighthouse keeper who finds a letter.", "Explain what caused the French Revolution.",
            "Print this file again, with `load` renamed to `read_config` and nothing else changed:\n```python\nimport json\nimport os\n\nDEFAULTS = {\"host\": \"localhost\", \"port\": 8080, \"debug\": False}\n\ndef load(path):\n    if not os.path.exists(path):\n        return dict(DEFAULTS)\n    with open(path) as f:\n        data = json.load(f)\n    unknown = set(data) - set(DEFAULTS)\n    if unknown:\n        raise ValueError(f\"unknown keys: {sorted(unknown)}\")\n    return {**DEFAULTS, **data}\n\ndef main():\n    config = load(\"config.json\")\n    print(f\"starting on {config['host']}:{config['port']}\")\n\nif __name__ == \"__main__\":\n    main()\n```"] {
            let ask = tk.encode(&format!("<|im_start|>user\n{ask}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"))?;
            let (mut all, mut made, mut right): (Vec<(Vec<u32>, f64)>, u64, u64) = (Vec::new(), 0, 0);
            for guess in [false, true, false] {
                e.reset(0)?;
                e.prefill(0, &ask, None)?;
                e.guesses(guess);
                let mut out = vec![e.read_token()?];
                let t = std::time::Instant::now();
                for i in 0..200 { e.forward_decode(0, out[i], ask.len() + i)?; out.push(e.read_token()?); }
                all.push((out, 200.0 / t.elapsed().as_secs_f64()));
                if guess { [made, right] = e.guesses(true); }
            }
            // the run with guesses stands between the two others
            let (plain, differ) = ((all[0].1 + all[2].1) / 2.0, all.iter().filter(|a| a.0 != all[0].0).count());
            bad += differ;
            println!("{plain:.1} tok/s, with guesses {:.1} ({:+.0}%), {right} of {made} right; {differ} of 3 answers differ: {:?}", all[1].1, (all[1].1 / plain - 1.0) * 100.0, tk.decode(&all[0].0[..12])?);
        }
        let mut drawn = Vec::new();
        for guess in [false, true] {
            e.reset(0)?;
            e.prefill(0, &prompt, None)?;
            e.guesses(guess);
            let mut out = vec![answer[0]];
            for i in 0..100 {
                let lane = crate::model::Lane { slot: 0, tok: out[i], pos: prompt.len() + i, sampling: Some((Sampling { temperature: 0.8, top_k: 40, top_p: 0.95, min_p: 0.0, seed: 7 }, i as u64)) };
                out.push(e.step(&[lane], &mut [], None)?[0].as_ref().ok_or("a broken row")?[0]);
            }
            drawn.push(out);
        }
        let [made, right] = e.guesses(true);
        let differ = drawn[0].iter().zip(&drawn[1]).filter(|(a, b)| a != b).count();
        bad += differ;
        println!("drawn with temperature 0.8, {right} of {made} guesses right: {differ} of 100 tokens differ");
    }
    println!("{}", if bad == 0 { "PASS" } else { "FAIL" });
    if bad == 0 { Ok(()) } else { Err("expert-test failed".into()) }
}

/// guess-test <model> [-n N] [--slots N]: answers must have the bits that they have without guesses. The prompts of eval/mtp_prompts.json, first one by one: greedy
/// answers of at most N tokens without guesses, with them and without again, by kind of text. Then 1, 2, 3, 4, 6 and 8 of those that are N tokens long at once, every
/// second one sampled.
pub fn guess_test(dir: &std::path::Path, n: usize, slots: usize) -> R {
    use std::hash::Hasher;
    let tk = crate::tok::Tok::load(dir)?;
    let list: Vec<Value> = serde_json::from_str(include_str!("../eval/mtp_prompts.json"))?;
    let prompts = list.iter().map(|p| -> R<(String, Vec<u32>)> {
        let (Some(kind), Some(user)) = (p["kind"].as_str(), p["user"].as_str()) else { return Err("prompts: every entry needs kind and user".into()) };
        Ok((kind.into(), tk.encode(&format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"))?))
    }).collect::<R<Vec<_>>>()?;
    let mut e = Engine::load_slots(dir, Some(4096), None, slots)?;
    // FERRIX_DRAFT=0: the same runs in an engine without that layer, for A-B-A
    if !e.can_guess() && std::env::var("FERRIX_DRAFT").map_or(true, |v| v != "0") { return Err("this model has no layer that guesses".into()); }
    // where a reply ends for a user too
    let stops = [e.core.cfg.eos.as_slice(), &tk.encode("<|im_end|>")?].concat();
    // tokens of a reply, what its logits hash to, and the seconds behind its first token
    let alone = |e: &mut Engine, prompt: &[u32], sampling: Option<Sampling>, guess: bool, logits: bool| -> R<(Vec<u32>, u64, f64)> {
        let (mut out, mut h) = (Vec::new(), std::collections::hash_map::DefaultHasher::new());
        e.guesses(guess);
        e.reset(0)?;
        e.prefill(0, prompt, None)?;
        let mut t = std::time::Instant::now();
        for k in 0..n {
            if k > 0 { e.forward_decode(0, out[k - 1], prompt.len() + k - 1)?; }
            if let Some(s) = &sampling { e.sample(s, k as u64)?; }
            out.push(e.read_token()?);
            if logits { for x in e.read_logits()? { h.write_u32(x.to_bits()); } }
            if k == 0 { t = std::time::Instant::now(); }
            if stops.contains(&out[k]) { break; }
        }
        Ok((out, h.finish(), t.elapsed().as_secs_f64()))
    };
    let mut bad = 0;
    // by kind: tokens, seconds without and with guesses, guesses made and right
    let mut kinds: std::collections::BTreeMap<&str, (usize, f64, f64, u64, u64)> = Default::default();
    let mut long = Vec::new();
    for (i, (kind, prompt)) in prompts.iter().enumerate() {
        let (a, b) = (alone(&mut e, prompt, None, false, false)?, alone(&mut e, prompt, None, true, false)?);
        let [made, right] = e.guesses(false);
        // the first run also brought the experts of the text to the card, so its time does not count
        let c = alone(&mut e, prompt, None, false, false)?;
        if a.0.len() == n { long.push(prompt); }
        if i == 0 { continue; } // the graphs were captured
        bad += usize::from(b.0 != a.0) + usize::from(c.0 != a.0);
        for k in [kind.as_str(), "all"] {
            let s = kinds.entry(k).or_default();
            *s = (s.0 + a.0.len() - 1, s.1 + c.2, s.2 + b.2, s.3 + made, s.4 + right);
        }
    }
    let gpu = e.core.gpu.info.name.clone();
    for (kind, (count, plain, with, made, right)) in &kinds {
        let tokens = *count as f64;
        println!("FEATURE guess-test {gpu} {kind}: {:.1} tok/s, with guesses {:.1} ({:+.0}%); {right} of {made} guesses right ({:.0}%), {:.2} a token", tokens / plain, tokens / with, (plain / with - 1.0) * 100.0, 100.0 * *right as f64 / (*made).max(1) as f64, *made as f64 / tokens);
    }
    println!("FEATURE guess-test {bad} of {} replies have other tokens", 2 * (prompts.len() - 1));
    if e.can_guess() && kinds["all"].4 == 0 { return Err("guess-test: no guess was right, so nothing was tested".into()); }
    let sampling = |i: usize| (i % 2 == 1).then(|| Sampling { temperature: 0.8, top_k: 40, top_p: 0.95, min_p: 0.0, seed: 100 + i as u64 });
    let some: Vec<&Vec<u32>> = long.iter().step_by((long.len() / 8).max(1)).copied().take(8).collect();
    let want = some.iter().enumerate().map(|(i, p)| alone(&mut e, p, sampling(i), false, true)).collect::<R<Vec<_>>>()?;
    for s in 0..slots { e.forget(s); }
    for b in [1, 2, 3, 4, 6, 8].into_iter().filter(|&b| b <= slots.min(some.len())) {
        let (mut speeds, mut count) = (Vec::new(), [0; 2]);
        // the logits are compared in runs of their own, which reading them slows down
        for (guess, logits) in [(false, false), (true, false), (false, false), (true, true)] {
            if speeds.len() == 2 && !guess { count = e.guesses(false); }
            e.guesses(guess);
            let mut sched: Sched<(usize, Vec<u32>)> = Sched::new(false);
            let mut hashes: Vec<_> = some.iter().map(|_| std::collections::hash_map::DefaultHasher::new()).collect();
            let mut on_tok = |job: &mut (usize, Vec<u32>), t: u32, _: Option<Known>| { job.1.push(t); true };
            for (i, p) in some.iter().take(b).enumerate() { sched.admit(i, Request { job: (i, Vec::new()), prompt: p.to_vec(), n, stops: stops.clone(), sampling: sampling(i), rules: None }); }
            let (mut ended, mut t) = (Vec::new(), None);
            while sched.busy() > 0 {
                let mut keep = |job: &(usize, Vec<u32>), row: Vec<f32>| for x in row { hashes[job.0].write_u32(x.to_bits()); };
                if sched.reading() > 0 { ended.extend(sched.read(&mut e, &mut on_tok, logits.then_some(&mut keep))); continue; }
                t.get_or_insert_with(std::time::Instant::now);
                ended.extend(sched.step(&mut e, &mut on_tok, logits.then_some(&mut keep)));
            }
            let took = t.ok_or("no step")?.elapsed().as_secs_f64();
            let mut tokens = 0;
            for ((i, toks), r) in ended {
                r?;
                tokens += toks.len() - 1;
                bad += usize::from(toks != want[i].0) + usize::from(logits && hashes[i].finish() != want[i].1);
            }
            if !logits { speeds.push(tokens as f64 / took); }
            for s in 0..slots { e.forget(s); }
        }
        let ([made, right], plain) = (count, speeds[2]);
        println!("FEATURE guess-test {gpu} {b} at once: {plain:.1} tok/s, with guesses {:.1} ({:+.0}%); {right} of {made} right; replies or logits that differ so far: {bad}", speeds[1], (speeds[1] / plain - 1.0) * 100.0);
    }
    println!("{}", if bad == 0 { "PASS" } else { "FAIL" });
    if bad == 0 { Ok(()) } else { Err("guess-test failed".into()) }
}
