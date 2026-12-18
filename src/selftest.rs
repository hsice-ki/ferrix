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
    let g = Gpu::select()?;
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

fn gauss(r: &mut Rng) -> f32 {
    let (u1, u2) = ((r.f() as f64 * 0.5 + 0.5).max(1e-12), r.f() as f64 * 0.5 + 0.5);
    ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
}

/// Host f64 gated delta rule (same math as the recurrent kernel and HF torch_recurrent_gated_delta_rule).
fn ref_deltanet(qkv: &[u16], a: &[u16], bt: &[u16], a_log: &[f32], dt: &[f32], t: usize, h: usize) -> (Vec<f64>, Vec<f64>) {
    let mut out = vec![0f64; t * h * 128];
    let mut sall = vec![0f64; h * 128 * 128];
    let rowlen = 3 * h * 128;
    for hh in 0..h {
        let s = &mut sall[hh * 128 * 128..(hh + 1) * 128 * 128];
        for tt in 0..t {
            let r = &qkv[tt * rowlen..(tt + 1) * rowlen];
            let q: Vec<f64> = (0..128).map(|d| from_bf16(r[hh * 128 + d])).collect();
            let k: Vec<f64> = (0..128).map(|d| from_bf16(r[h * 128 + hh * 128 + d])).collect();
            let v: Vec<f64> = (0..128).map(|d| from_bf16(r[2 * h * 128 + hh * 128 + d])).collect();
            let qs = 1.0 / (q.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt() / (128f64).sqrt();
            let ks = 1.0 / (k.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
            let x = from_bf16(a[tt * h + hh]) + dt[hh] as f64;
            let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
            let decay = (-(a_log[hh] as f64).exp() * sp).exp();
            let beta = from_bf16(to_bf16((1.0 / (1.0 + (-from_bf16(bt[tt * h + hh])).exp())) as f32));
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

/// deltanet-test: chunked prefill kernels vs the recurrent kernel vs an f64 host reference, random gates and inputs,
/// including state carry across two calls (split) and partial chunks.
pub fn deltanet_test(label: &str) -> R {
    let g = Gpu::select()?;
    let (rec, prep, chunk, scan) = (g.func("deltanet")?, g.func("dn_prep_qkv")?, g.func("dn_chunk")?, g.func("dn_scan")?);
    let (conv_k, conv_state_k, conv_prep) = (g.func("conv_silu")?, g.func("conv_state")?, g.func("dn_conv_prep")?);
    let h = 16usize;
    let mut rng = Rng(0xD1B54A32D192ED03);
    // (tokens, split point or 0): split runs the same tokens as two calls, carrying the state
    let cases: [(usize, usize); 7] = [(5, 0), (64, 0), (100, 0), (200, 130), (300, 128), (512, 0), (333, 77)];
    let a_log: Vec<f32> = (0..h).map(|_| (0.01 + rng.f().abs() * 15.99).ln()).collect();
    let dt: Vec<f32> = (0..h).map(|_| gauss(&mut rng) * 0.5).collect();
    let (d_alog, d_dt) = (g.stream.clone_htod(&a_log)?, g.stream.clone_htod(&dt)?);
    let mut rows = Vec::new();
    let mut pass_all = true;
    println!("{:<12} {:>12} {:>12} | {:>11} {:>11} | {:>9} {:>9} {:>7}", "T (split)", "out chunk", "out recur", "state chunk", "state recur", "chunk ms", "recur ms", "speedup");
    for &(t, split) in &cases {
        let qkv: Vec<u16> = (0..t * 3 * h * 128).map(|_| to_bf16(gauss(&mut rng))).collect();
        let a: Vec<u16> = (0..t * h).map(|_| to_bf16(gauss(&mut rng) * 2.0)).collect();
        let bt: Vec<u16> = (0..t * h).map(|_| to_bf16(gauss(&mut rng))).collect();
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
            let (qv, av, bv) = (dqkv.slice(s0 * 3 * h * 128..s1 * 3 * h * 128), da.slice(s0 * h..s1 * h), db.slice(s0 * h..s1 * h));
            // chunked: scratch is sized for the whole test so any n fits
            launch!(g, prep, (n, h), 128, 0; &qv, &av, &bv, &d_alog, &d_dt, &mut dq, &mut dk, &mut dv, &mut dg, &mut dbeta, &ni, &hi)?;
            launch!(g, chunk, (h, n.div_ceil(64)), 128, 0; &dq, &dk, &dv, &dg, &dbeta, &mut du, &mut dw, &mut daq, &mut dcum, &mut dcl, &ni, &hi)?;
            let mut ov = o_chunk.slice_mut(s0 * h * 128..s1 * h * 128);
            launch!(g, scan, (h, 4), 128, 0; &dq, &dk, &du, &dw, &daq, &dcum, &dcl, &mut s_chunk, &mut ov, &ni, &hi)?;
            let mut ov2 = o_rec.slice_mut(s0 * h * 128..s1 * h * 128);
            launch!(g, rec, (h, 4), 32, 0; &qv, &av, &bv, &d_alog, &d_dt, &mut s_rec, &mut ov2, &ni, &hi)?;
        }
        g.stream.synchronize()?;
        let (hc, hr) = (g.stream.clone_dtoh(&o_chunk)?, g.stream.clone_dtoh(&o_rec)?);
        let (sc, sr) = (g.stream.clone_dtoh(&s_chunk)?, g.stream.clone_dtoh(&s_rec)?);
        let (ro, rs) = ref_deltanet(&qkv, &a, &bt, &a_log, &dt, t, h);
        let rel = |x: f64, y: f64, acc: &mut (f64, f64)| { acc.0 += (x - y).powi(2); acc.1 += y * y; };
        let (mut oc, mut or_, mut s_c, mut s_r) = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0));
        for i in 0..ro.len() { rel(from_bf16(hc[i]), ro[i], &mut oc); rel(from_bf16(hr[i]), ro[i], &mut or_); }
        for i in 0..rs.len() { rel(sc[i] as f64, rs[i], &mut s_c); rel(sr[i] as f64, rs[i], &mut s_r); }
        let f = |a: (f64, f64)| (a.0 / a.1.max(1e-30)).sqrt();
        let (e_oc, e_or, e_sc, e_sr) = (f(oc), f(or_), f(s_c), f(s_r));
        // time one whole-sequence call of each (single call regardless of split)
        let n = t;
        let ni = n as i32;
        let run_c = |dq: &mut cudarc::driver::CudaSlice<f32>, dk: &mut cudarc::driver::CudaSlice<f32>, dv: &mut cudarc::driver::CudaSlice<f32>, dg: &mut cudarc::driver::CudaSlice<f32>, dbeta: &mut cudarc::driver::CudaSlice<f32>,
                     du: &mut cudarc::driver::CudaSlice<f32>, dw: &mut cudarc::driver::CudaSlice<f32>, daq: &mut cudarc::driver::CudaSlice<f32>, dcum: &mut cudarc::driver::CudaSlice<f32>, dcl: &mut cudarc::driver::CudaSlice<f32>,
                     s: &mut cudarc::driver::CudaSlice<f32>, o: &mut cudarc::driver::CudaSlice<u16>| -> R {
            launch!(g, prep, (n, h), 128, 0; &dqkv, &da, &db, &d_alog, &d_dt, &mut *dq, &mut *dk, &mut *dv, &mut *dg, &mut *dbeta, &ni, &hi)?;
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
        let t_prep = time_ev(&mut || launch!(g, prep, (n, h), 128, 0; &dqkv, &da, &db, &d_alog, &d_dt, &mut dq, &mut dk, &mut dv, &mut dg, &mut dbeta, &ni, &hi))?;
        let t_chunk = time_ev(&mut || launch!(g, chunk, (h, n.div_ceil(64)), 128, 0; &dq, &dk, &dv, &dg, &dbeta, &mut du, &mut dw, &mut daq, &mut dcum, &mut dcl, &ni, &hi))?;
        let t_scan = time_ev(&mut || launch!(g, scan, (h, 4), 128, 0; &dq, &dk, &du, &dw, &daq, &dcum, &dcl, &mut s_chunk, &mut o_chunk, &ni, &hi))?;
        let t_r = time_ev(&mut || launch!(g, rec, (h, 4), 32, 0; &dqkv, &da, &db, &d_alog, &d_dt, &mut s_rec, &mut o_rec, &ni, &hi))?;
        // pass: chunked is as close to the f64 reference as the recurrent kernel (both are bf16-output limited), finite
        let pass = e_oc.is_finite() && e_oc <= e_or * 1.5 + 1e-4 && e_sc <= e_sr * 3.0 + 1e-5;
        pass_all &= pass;
        let name = if split == 0 { format!("{t}") } else { format!("{t} ({split})") };
        println!("{:<12} {:>12.5} {:>12.5} | {:>11.2e} {:>11.2e} | {:>9.4} {:>9.4} {:>6.1}x | prep {:.3} chunk {:.3} scan {:.3} {}", name, e_oc, e_or, e_sc, e_sr, t_c, t_r, t_r / t_c, t_prep, t_chunk, t_scan, if pass { "" } else { "FAIL" });
        rows.push(json!({"tokens": t, "split": split, "out_rel_l2": {"chunked": e_oc, "recurrent": e_or}, "state_rel_l2": {"chunked": e_sc, "recurrent": e_sr},
            "ms": {"chunked": t_c, "recurrent": t_r, "prep": t_prep, "chunk": t_chunk, "scan": t_scan}, "pass": pass}));
    }
    // every dn_scan slicing must give bit-identical output and state to the 4-slice kernel (columns are independent)
    {
        let t = 333usize;
        let qkv: Vec<u16> = (0..t * 3 * h * 128).map(|_| to_bf16(gauss(&mut rng))).collect();
        let a: Vec<u16> = (0..t * h).map(|_| to_bf16(gauss(&mut rng) * 2.0)).collect();
        let bt: Vec<u16> = (0..t * h).map(|_| to_bf16(gauss(&mut rng))).collect();
        let (dqkv, da, db) = (g.stream.clone_htod(&qkv)?, g.stream.clone_htod(&a)?, g.stream.clone_htod(&bt)?);
        let mk = |n: usize| g.stream.alloc_zeros::<f32>(n);
        let (mut dq, mut dk, mut dv, mut du, mut dw) = (mk(h * t * 128)?, mk(h * t * 128)?, mk(h * t * 128)?, mk(h * t * 128)?, mk(h * t * 128)?);
        let (mut dg, mut dbeta, mut dcum) = (mk(h * t)?, mk(h * t)?, mk(h * t)?);
        let (mut daq, mut dcl) = (mk(h * t.div_ceil(64) * 64 * 64)?, mk(h * t.div_ceil(64))?);
        let (ti, hi) = (t as i32, h as i32);
        launch!(g, prep, (t, h), 128, 0; &dqkv, &da, &db, &d_alog, &d_dt, &mut dq, &mut dk, &mut dv, &mut dg, &mut dbeta, &ti, &hi)?;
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
            println!("dn_scan variant {name:<11} ({} blocks): {ms:.4} ms, bit-identical to dn_scan: {same}", h * ns);
            if !same { pass_all = false; }
            rows.push(json!({"scan_variant": name, "blocks": h * ns, "t": t, "ms": ms, "bit_identical_to_s4": same}));
        }
    }
    // fused conv+prep must be bit-identical to conv_silu followed by dn_prep_qkv, with a nonzero conv state
    {
        let (t, cdim) = (200usize, 3 * h * 128);
        let raw: Vec<u16> = (0..t * cdim).map(|_| to_bf16(gauss(&mut rng) * 2.0)).collect();
        let stv: Vec<u16> = (0..cdim * 3).map(|_| to_bf16(gauss(&mut rng) * 2.0)).collect();
        let cw: Vec<f32> = (0..cdim * 4).map(|_| gauss(&mut rng) * 0.5).collect();
        let a: Vec<u16> = (0..t * h).map(|_| to_bf16(gauss(&mut rng) * 2.0)).collect();
        let bt: Vec<u16> = (0..t * h).map(|_| to_bf16(gauss(&mut rng))).collect();
        let (draw, dst, dcw, da, db) = (g.stream.clone_htod(&raw)?, g.stream.clone_htod(&stv)?, g.stream.clone_htod(&cw)?, g.stream.clone_htod(&a)?, g.stream.clone_htod(&bt)?);
        let mk = |n: usize| g.stream.alloc_zeros::<f32>(n);
        let mut conv_out = g.stream.alloc_zeros::<u16>(t * cdim)?;
        let (mut q1, mut k1, mut v1, mut g1, mut b1) = (mk(h * t * 128)?, mk(h * t * 128)?, mk(h * t * 128)?, mk(h * t)?, mk(h * t)?);
        let (mut q2, mut k2, mut v2, mut g2, mut b2) = (mk(h * t * 128)?, mk(h * t * 128)?, mk(h * t * 128)?, mk(h * t)?, mk(h * t)?);
        let (ti, ci, hi) = (t as i32, cdim as i32, h as i32);
        launch!(g, conv_k, (t * cdim / 256, 1), 256, 0; &draw, &dst, &dcw, &mut conv_out, &ti, &ci)?;
        launch!(g, prep, (t, h), 128, 0; &conv_out, &da, &db, &d_alog, &d_dt, &mut q1, &mut k1, &mut v1, &mut g1, &mut b1, &ti, &hi)?;
        launch!(g, conv_prep, (t, h), 128, 0; &draw, &dst, &dcw, &da, &db, &d_alog, &d_dt, &mut q2, &mut k2, &mut v2, &mut g2, &mut b2, &ti, &hi)?;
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
    let mut row = metrics::header(label, "deltanet-test", &g.info, &g.module_kind);
    row["shapes"] = Value::Array(rows);
    row["pass"] = Value::Bool(pass_all);
    metrics::append("results/kernels.jsonl", &row)?;
    println!("{}", if pass_all { "PASS" } else { "FAIL" });
    if pass_all { Ok(()) } else { Err("deltanet-test failed".into()) }
}

/// attn-test: flash-style tensor-core attention vs the simple fp32 kernel vs an f64 host reference on sampled rows.
pub fn attn_test(label: &str) -> R {
    let g = Gpu::select()?;
    if !g.tc_capable() { println!("tensor-core path not available on this GPU/module: nothing to test"); return Ok(()); }
    let (simple, fa) = (g.func("attn")?, g.func("attn_fa")?);
    fa.set_attribute(cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, crate::model::FA_SMEM as i32)?;
    let (heads, kvh, maxlen) = (8usize, 2usize, 1024usize);
    let mut rng = Rng(0xA5A5_1234_DEAD_BEEF);
    let cases: [(usize, usize); 7] = [(16, 0), (100, 0), (512, 0), (37, 100), (128, 300), (64, 0), (200, 512)];
    let scale = 1.0f32 / 16.0;
    let mut rows = Vec::new();
    let mut pass_all = true;
    println!("{:<12} {:>11} {:>11} | {:>9} {:>9} {:>7} | {:>9} {:>9}", "T (pos0)", "relL2 fa", "relL2 simple", "fa ms", "simple ms", "speedup", "fa GF/s", "simple GF/s");
    for &(t, pos0) in &cases {
        let ctx = pos0 + t;
        let q: Vec<u16> = (0..t * heads * 256).map(|_| to_bf16(gauss(&mut rng))).collect();
        let kc: Vec<u16> = (0..kvh * maxlen * 256).map(|_| to_bf16(gauss(&mut rng))).collect();
        let vc: Vec<u16> = (0..kvh * maxlen * 256).map(|_| to_bf16(gauss(&mut rng))).collect();
        let (dq, dk, dv) = (g.stream.clone_htod(&q)?, g.stream.clone_htod(&kc)?, g.stream.clone_htod(&vc)?);
        let mut o_fa = g.stream.alloc_zeros::<u16>(t * heads * 256)?;
        let mut o_si = g.stream.alloc_zeros::<u16>(t * heads * 256)?;
        let (p0, ml, ti, hi, ki) = (pos0 as i32, maxlen as i32, t as i32, heads as i32, kvh as i32);
        let run_fa = |o: &mut cudarc::driver::CudaSlice<u16>| -> R { launch!(g, fa, (t.div_ceil(64), heads), 128, crate::model::FA_SMEM; &dq, &dk, &dv, o, &p0, &ml, &ti, &hi, &ki, &scale) };
        let run_si = |o: &mut cudarc::driver::CudaSlice<u16>| -> R { launch!(g, simple, (t, heads), 256, ctx * 4; &dq, &dk, &dv, o, &p0, &ml, &hi, &ki, &scale) };
        run_fa(&mut o_fa)?;
        run_si(&mut o_si)?;
        g.stream.synchronize()?;
        let (h_fa, h_si) = (g.stream.clone_dtoh(&o_fa)?, g.stream.clone_dtoh(&o_si)?);
        let mut pts: Vec<(usize, usize)> = vec![(0, 0), (t - 1, heads - 1), (t / 2, 3)];
        for _ in 0..21 { pts.push((rng.below(t), rng.below(heads))); }
        let (mut e1, mut e2, mut nr) = (0f64, 0f64, 0f64);
        for &(tt, hh) in &pts {
            let kvhh = hh / (heads / kvh);
            let pos = pos0 + tt;
            let qrow: Vec<f64> = (0..256).map(|d| from_bf16(q[(tt * heads + hh) * 256 + d])).collect();
            let sc: Vec<f64> = (0..=pos).map(|j| (0..256).map(|d| qrow[d] * from_bf16(kc[(kvhh * maxlen + j) * 256 + d])).sum::<f64>() * scale as f64).collect();
            let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
            let ex: Vec<f64> = sc.iter().map(|x| (x - mx).exp()).collect();
            let z: f64 = ex.iter().sum();
            for d in 0..256 {
                let r: f64 = (0..=pos).map(|j| ex[j] * from_bf16(vc[(kvhh * maxlen + j) * 256 + d])).sum::<f64>() / z;
                e1 += (from_bf16(h_fa[(tt * heads + hh) * 256 + d]) - r).powi(2);
                e2 += (from_bf16(h_si[(tt * heads + hh) * 256 + d]) - r).powi(2);
                nr += r * r;
            }
        }
        let (rel_fa, rel_si) = ((e1 / nr).sqrt(), (e2 / nr).sqrt());
        let time = |f: &dyn Fn(&mut cudarc::driver::CudaSlice<u16>) -> R, o: &mut cudarc::driver::CudaSlice<u16>| -> R<f64> {
            for _ in 0..10 { f(o)?; }
            let a = g.stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
            for _ in 0..20 { f(o)?; }
            let b = g.stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
            b.synchronize()?;
            Ok(a.elapsed_ms(&b)? as f64 / 20.0)
        };
        let (t_fa, t_si) = (time(&run_fa, &mut o_fa)?, time(&run_si, &mut o_si)?);
        let fl = (4 * heads * 256) as f64 * (t * ctx) as f64 - (4 * heads * 256) as f64 * (t * (t - 1) / 2) as f64; // causal pairs
        let pass = rel_fa.is_finite() && rel_fa <= 0.01 && rel_fa <= rel_si * 4.0 + 1e-3;
        pass_all &= pass;
        println!("{:<12} {:>11.5} {:>11.5} | {:>9.4} {:>9.4} {:>6.1}x | {:>9.0} {:>9.0} {}", format!("{t} ({pos0})"), rel_fa, rel_si, t_fa, t_si, t_si / t_fa, fl / t_fa / 1e6, fl / t_si / 1e6, if pass { "" } else { "FAIL" });
        rows.push(json!({"tokens": t, "pos0": pos0, "rel_l2": {"fa": rel_fa, "simple": rel_si}, "ms": {"fa": t_fa, "simple": t_si}, "sampled_rows": pts.len(), "pass": pass}));
    }
    let mut row = metrics::header(label, "attn-test", &g.info, &g.module_kind);
    row["shapes"] = Value::Array(rows);
    row["pass"] = Value::Bool(pass_all);
    metrics::append("results/kernels.jsonl", &row)?;
    println!("{}", if pass_all { "PASS" } else { "FAIL" });
    if pass_all { Ok(()) } else { Err("attn-test failed".into()) }
}

/// gemm-tune: every tensor-core tile variant on the model's prefill GEMM shapes: accuracy vs f64 and time.
pub fn gemm_tune(label: &str) -> R {
    use crate::gpu::TC_VARIANTS;
    let g = Gpu::select()?;
    if !g.tc_capable() { println!("no tensor-core path on this GPU"); return Ok(()); }
    let fns = g.load_tc_variants()?;
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    // (op name, N, K): the prefill GEMMs of Qwen3.5-0.8B
    let ops: [(&str, usize, usize); 6] = [("in_qkv", 6144, 1024), ("mlp gate/up", 3584, 1024), ("mlp down", 1024, 3584), ("in_z", 2048, 1024), ("out_proj", 1024, 2048), ("q_proj", 4096, 1024)];
    let ms = [128usize, 256, 512];
    let mut rows = Vec::new();
    print!("{:<12} {:>4} |", "op", "M");
    for v in TC_VARIANTS { print!(" {:>9}", v.name.trim_start_matches("tc_")); }
    println!(" | best");
    for &(op, n, k) in &ops {
        for &m in &ms {
            let x: Vec<u16> = (0..m * k).map(|_| to_bf16(rng.f())).collect();
            let w: Vec<u16> = (0..n * k).map(|_| to_bf16(rng.f())).collect();
            let dx = g.stream.clone_htod(&x)?;
            let mut pts: Vec<(usize, usize)> = Vec::new();
            for r in [0, m - 1, m / 2] { for c in 0..96.min(n) { pts.push((r, c)); } }
            for _ in 0..256 { pts.push((rng.below(m), rng.below(n))); }
            let refv: Vec<f64> = pts.iter().map(|&(r, c)| (0..k).map(|i| from_bf16(x[r * k + i]) * from_bf16(w[c * k + i])).sum()).collect();
            let nr: f64 = refv.iter().map(|v| v * v).sum();
            let mut base_out: Option<Vec<u16>> = None;
            let mut res = Vec::new();
            let mut ws = g.stream.alloc_zeros::<f32>(crate::gpu::SPLITK_WS_FLOATS)?;
            let reduce = g.func("splitk_reduce")?;
    let tcf = g.load_tc_variants()?;
            let wbytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
            let dwb = g.stream.clone_htod(&wbytes)?;
            for (vi, v) in crate::gpu::TC_VARIANTS.iter().enumerate() {
                let Some(f) = &fns[vi] else { res.push(None); continue; };
                let mut y = g.stream.alloc_zeros::<u16>(m * n)?;
                let mut run = |y: &mut cudarc::driver::CudaSlice<u16>| -> R<bool> { g.launch_tc(f, &reduce, v, &dx, &dwb, y, &mut ws, m, n, k) };
                if !run(&mut y)? { res.push(None); continue; }
                g.stream.synchronize()?;
                let h = g.stream.clone_dtoh(&y)?;
                let e: f64 = pts.iter().zip(&refv).map(|(&(r, c), rv)| (from_bf16(h[r * n + c]) - rv).powi(2)).sum();
                let rel = (e / nr).sqrt();
                let diff = match &base_out { None => 0.0, Some(b) => b.iter().zip(&h).map(|(a, c)| (from_bf16(*a) - from_bf16(*c)).abs()).fold(0.0, f64::max) };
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
            println!(" | {}", best.map(|(i, _)| TC_VARIANTS[i].name).unwrap_or("-"));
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
        ("deltanet".into(), 32, 0), ("gated_rmsnorm".into(), 256, 0), ("attn_fa".into(), 128, crate::model::FA_SMEM as u32),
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

/// det-test (issue #51): run each tensor-core GEMM variant on fixed inputs many times and count distinct output hashes.
/// Any count above 1 means a kernel is nondeterministic on its own.
pub fn det_test(reps: usize) -> R {
    use std::hash::Hasher;
    let g = Gpu::select()?;
    if !g.tc_capable() { println!("tensor-core path not available: nothing to test"); return Ok(()); }
    let reduce = g.func("splitk_reduce")?;
    let tcf = g.load_tc_variants()?;
    let mut rng = Rng(0x51D1_0000_0001);
    let shapes: [(usize, usize, usize); 3] = [(5, 1024, 2048), (5, 6144, 1024), (5, 1024, 3584)];
    for &(m, n, k) in &shapes {
        let x: Vec<u16> = (0..m * k).map(|_| to_bf16(gauss(&mut rng))).collect();
        let w: Vec<u16> = (0..n * k).map(|_| to_bf16(gauss(&mut rng))).collect();
        let wb: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let dx = g.stream.clone_htod(&x)?;
        let dw = g.stream.clone_htod(&wb)?;
        for (vi, v) in crate::gpu::TC_VARIANTS.iter().enumerate() {
            let Some(f) = tcf[vi].as_ref() else { continue };
            let mut ws = g.stream.alloc_zeros::<f32>(crate::gpu::SPLITK_WS_FLOATS)?;
            let mut hashes = std::collections::BTreeMap::<u64, usize>::new();
            for _ in 0..reps {
                let mut y = g.stream.alloc_zeros::<u16>(m * n)?;
                if !g.launch_tc(f, &reduce, v, &dx, &dw, &mut y, &mut ws, m, n, k)? { break; }
                g.stream.synchronize()?;
                let host = g.stream.clone_dtoh(&y)?;
                let mut h = std::collections::hash_map::DefaultHasher::new();
                for e in &host { h.write_u16(*e); }
                *hashes.entry(h.finish()).or_default() += 1;
            }
            if hashes.is_empty() { continue; }
            println!("M={m:<3} N={n:<5} K={k:<5} {:<22} {} distinct output(s) over {reps} runs {}", v.name, hashes.len(),
                     if hashes.len() > 1 { "<-- NONDETERMINISTIC" } else { "" });
        }
    }
    Ok(())
}

/// elem-det: run each elementwise / norm / rope / argmax kernel `reps` times on the same inputs (fresh outputs,
/// no syncs between reps beyond the readback) and count distinct output hashes. Any kernel with >1 hash is nondeterministic.
pub fn elem_det_test(reps: usize) -> R {
    use std::hash::Hasher;
    let g = Gpu::select()?;
    let mut rng = Rng(0x2545F4914F6CDD1D);
    let (t, heads, d) = (64usize, 8usize, 256usize);
    let n = t * heads * d;
    let hist = |v: &[u16]| { let mut h = std::collections::hash_map::DefaultHasher::new(); for x in v { h.write_u16(*x); } h.finish() };
    let rnd = |rng: &mut Rng, len: usize| -> Vec<u16> { (0..len).map(|_| to_bf16(rng.f())).collect() };
    let x0 = rnd(&mut rng, n);
    let z0 = rnd(&mut rng, n);
    let g0 = rnd(&mut rng, n);
    let u0 = rnd(&mut rng, n);
    let qg0 = rnd(&mut rng, t * heads * 512);
    let w: Vec<f32> = (0..d).map(|_| rng.f() * 0.1).collect();
    let inv: Vec<f32> = (0..d / 2).map(|i| 1.0 / 1e6f32.powf(i as f32 / 128.0)).collect();
    let (di, ni) = (d as i32, n as i64);
    let (hi, th, rot) = (heads as i32, 0i32, 64i32);
    let eps = 1e-6f32;
    let dw = g.stream.clone_htod(&w)?;
    let dinv = g.stream.clone_htod(&inv)?;
    let rows = (t * heads) as i64;
    let embed_table: Vec<u16> = rnd(&mut rng, 4096 * d);
    let fq: Vec<f32> = (0..heads * t * 128).map(|_| rng.f()).collect();
    let fk: Vec<f32> = (0..heads * t * 128).map(|_| rng.f()).collect();
    let fv: Vec<f32> = (0..heads * t * 128).map(|_| rng.f()).collect();
    let fg: Vec<f32> = (0..heads * t).map(|_| -0.1 * (rng.f() + 1.0)).collect();
    let fb: Vec<f32> = (0..heads * t).map(|_| 0.5 * (rng.f() + 1.0)).collect();
    let names = ["rmsnorm", "swiglu", "add", "sigmoid_gate", "rope", "gated_rmsnorm", "add_rmsnorm", "kv_store", "embed", "argmax", "dn_chunk", "conv_silu", "conv_state", "gemv", "splitk_reduce"];
    let mut bad = 0;
    for name in names {
        let f = g.func(if name == "argmax" { "argmax_bf16" } else { name })?;
        let mut hs = std::collections::BTreeMap::new();
        for _ in 0..reps {
            let out_hash = match name {
                "rmsnorm" => {
                    let dx = g.stream.clone_htod(&x0)?;
                    let mut y = g.stream.alloc_zeros::<u16>(n)?;
                    let (xs, ys) = (d as i64, d as i64);
                    launch!(g, f, (t * heads, 1), 256, 0; &dx, &xs, &mut y, &ys, &dw, &di, &eps)?;
                    hist(&g.stream.clone_dtoh(&y)?)
                }
                "swiglu" => {
                    let (dg, du) = (g.stream.clone_htod(&g0)?, g.stream.clone_htod(&u0)?);
                    let mut o = g.stream.alloc_zeros::<u16>(n)?;
                    launch!(g, f, (n.div_ceil(256).min(4096), 1), 256, 0; &dg, &du, &mut o, &ni)?;
                    hist(&g.stream.clone_dtoh(&o)?)
                }
                "add" => {
                    let mut dh = g.stream.clone_htod(&x0)?;
                    let dx = g.stream.clone_htod(&u0)?;
                    launch!(g, f, (n.div_ceil(256).min(4096), 1), 256, 0; &mut dh, &dx, &ni)?;
                    hist(&g.stream.clone_dtoh(&dh)?)
                }
                "sigmoid_gate" => {
                    let (da, dq) = (g.stream.clone_htod(&x0)?, g.stream.clone_htod(&qg0)?);
                    let mut o = g.stream.alloc_zeros::<u16>(n)?;
                    launch!(g, f, (t, 1), 256, 0; &da, &dq, &mut o, &hi)?;
                    hist(&g.stream.clone_dtoh(&o)?)
                }
                "rope" => {
                    let mut dx = g.stream.clone_htod(&x0)?;
                    launch!(g, f, (t * heads, 1), 32, 0; &mut dx, &hi, &th, &dinv, &rot)?;
                    hist(&g.stream.clone_dtoh(&dx)?)
                }
                "add_rmsnorm" => {
                    let mut dh = g.stream.clone_htod(&x0)?;
                    let dx = g.stream.clone_htod(&u0)?;
                    let mut y = g.stream.alloc_zeros::<u16>(n)?;
                    launch!(g, f, (t * heads, 1), 256, 0; &mut dh, &dx, &mut y, &dw, &di, &eps)?;
                    hist(&g.stream.clone_dtoh(&y)?)
                }
                "kv_store" => {
                    let (dk, dv) = (g.stream.clone_htod(&x0)?, g.stream.clone_htod(&u0)?);
                    let mut kc = g.stream.alloc_zeros::<u16>(heads * t * d)?;
                    let mut vc = g.stream.alloc_zeros::<u16>(heads * t * d)?;
                    let (p0, ml) = (0i32, t as i32);
                    launch!(g, f, (t, heads), 256, 0; &dk, &dv, &mut kc, &mut vc, &p0, &ml, &hi)?;
                    let mut h = hist(&g.stream.clone_dtoh(&kc)?);
                    h ^= hist(&g.stream.clone_dtoh(&vc)?);
                    h
                }
                "embed" => {
                    let vocab = 4096usize;
                    let table: Vec<u16> = embed_table.clone();
                    let dt = g.stream.clone_htod(&table)?;
                    let toks: Vec<i32> = (0..t).map(|i| ((i * 37) % vocab) as i32).collect();
                    let dtok = g.stream.clone_htod(&toks)?;
                    let mut o = g.stream.alloc_zeros::<u16>(t * d)?;
                    let di2 = d as i32;
                    launch!(g, f, (t, 1), 256, 0; &dt, &dtok, &mut o, &di2)?;
                    hist(&g.stream.clone_dtoh(&o)?)
                }
                "argmax" => {
                    let dx = g.stream.clone_htod(&x0)?;
                    let mut o = g.stream.alloc_zeros::<i32>(1)?;
                    let nn = n as i32;
                    launch!(g, f, (1, 1), 1024, 0; &dx, &nn, &mut o)?;
                    let v = g.stream.clone_dtoh(&o)?;
                    hist(&v.iter().map(|&x| x as u16).collect::<Vec<u16>>())
                }
                "dn_chunk" => {
                    let nch = t.div_ceil(64);
                    let (dq, dk, dv) = (g.stream.clone_htod(&fq)?, g.stream.clone_htod(&fk)?, g.stream.clone_htod(&fv)?);
                    let (dg, db) = (g.stream.clone_htod(&fg)?, g.stream.clone_htod(&fb)?);
                    let mut du = g.stream.alloc_zeros::<f32>(heads * t * 128)?;
                    let mut dw = g.stream.alloc_zeros::<f32>(heads * t * 128)?;
                    let mut daq = g.stream.alloc_zeros::<f32>(heads * nch * 64 * 64)?;
                    let mut dcum = g.stream.alloc_zeros::<f32>(heads * t)?;
                    let mut dcl = g.stream.alloc_zeros::<f32>(heads * nch)?;
                    let (ti2, hi2) = (t as i32, heads as i32);
                    launch!(g, f, (heads, nch), 128, 0; &dq, &dk, &dv, &dg, &db, &mut du, &mut dw, &mut daq, &mut dcum, &mut dcl, &ti2, &hi2)?;
                    let mut h = std::collections::hash_map::DefaultHasher::new();
                    for buf in [g.stream.clone_dtoh(&du)?, g.stream.clone_dtoh(&dw)?, g.stream.clone_dtoh(&daq)?, g.stream.clone_dtoh(&dcum)?, g.stream.clone_dtoh(&dcl)?] {
                        for x in buf { h.write_u32(x.to_bits()); }
                    }
                    h.finish()
                }
                "conv_silu" => {
                    let mut rng = Rng(0x5EED0001);
                    let c = 256usize;
                    let cw: Vec<f32> = (0..c * 4).map(|_| rng.f() * 0.5).collect();
                    let stv: Vec<u16> = (0..c * 3).map(|_| to_bf16(rng.f())).collect();
                    let dx = g.stream.clone_htod(&x0[..t * c])?;
                    let dst = g.stream.clone_htod(&stv)?;
                    let dw2 = g.stream.clone_htod(&cw)?;
                    let mut o = g.stream.alloc_zeros::<u16>(t * c)?;
                    let (ti3, ci3) = (t as i32, c as i32);
                    launch!(g, f, ((t * c).div_ceil(256).min(4096), 1), 256, 0; &dx, &dst, &dw2, &mut o, &ti3, &ci3)?;
                    hist(&g.stream.clone_dtoh(&o)?)
                }
                "conv_state" => {
                    let mut rng = Rng(0x5EED0001);
                    let c = 256usize;
                    let stv: Vec<u16> = (0..c * 3).map(|_| to_bf16(rng.f())).collect();
                    let dx = g.stream.clone_htod(&x0[..t * c])?;
                    let mut dst = g.stream.clone_htod(&stv)?;
                    let (ti3, ci3) = (t as i32, c as i32);
                    launch!(g, f, (c.div_ceil(128), 1), 128, 0; &dx, &mut dst, &ti3, &ci3)?;
                    hist(&g.stream.clone_dtoh(&dst)?)
                }
                "gemv" => {
                    let mut rng = Rng(0x5EED0001);
                    let (nn2, kk2) = (1024usize, 1024usize);
                    let dx = g.stream.clone_htod(&x0[..kk2])?;
                    let dw3 = g.stream.clone_htod(&rnd(&mut rng, nn2 * kk2))?;
                    let mut y = g.stream.alloc_zeros::<u16>(nn2)?;
                    let (n3, k3) = (nn2 as i32, kk2 as i32);
                    launch!(g, f, (nn2.div_ceil(8), 1), 256, kk2 * 4; &dx, &dw3, &mut y, &n3, &k3)?;
                    hist(&g.stream.clone_dtoh(&y)?)
                }
                "splitk_reduce" => {
                    let mut rng = Rng(0x5EED0001);
                    let (m4, n4, s4) = (5usize, 1024usize, 3usize);
                    let ws: Vec<f32> = (0..s4 * m4 * n4).map(|_| rng.f()).collect();
                    let dws = g.stream.clone_htod(&ws)?;
                    let mut y = g.stream.alloc_zeros::<u16>(m4 * n4)?;
                    let (m5, n5, s5) = (m4 as i32, n4 as i32, s4 as i32);
                    launch!(g, f, ((m4 * n4 / 2).div_ceil(256), 1), 256, 0; &dws, &mut y, &m5, &n5, &s5)?;
                    hist(&g.stream.clone_dtoh(&y)?)
                }
                _ => {
                    let dx = g.stream.clone_htod(&x0)?;
                    let dz = g.stream.clone_htod(&z0)?;
                    let mut o = g.stream.alloc_zeros::<u16>(n)?;
                    launch!(g, f, ((rows as usize).div_ceil(8), 1), 256, 0; &dx, &dz, &dw, &mut o, &rows, &eps)?;
                    hist(&g.stream.clone_dtoh(&o)?)
                }
            };
            *hs.entry(out_hash).or_insert(0usize) += 1;
        }
        println!("{name:<16} distinct={} counts={:?}", hs.len(), hs.values().collect::<Vec<_>>());
        if hs.len() > 1 { bad += 1; }
    }
    println!("elem-det: {} of {} kernels nondeterministic over {reps} reps", bad, names.len());
    Ok(())
}


/// repeat-forward <model> <ref_dir> --n N: load once, run the same prompt N times in this process (reset + full prefill),
/// hash the logits bits. Separates in-process nondeterminism (buffer reuse across runs) from per-process effects (issue #51).
pub fn repeat_forward(model: &std::path::Path, refd: &str, n: usize, cap: bool) -> R {
    use std::hash::Hasher;
    let ids: Vec<u32> = serde_json::from_slice(&std::fs::read(format!("{refd}/ids.json"))?)?;
    let t = ids.len();
    let mut e = crate::model::Engine::load(model, (t + 64).max(256))?;
    if std::env::var_os("FERRIX_WARM").is_some() { e.reset()?; e.forward(&ids[..8.min(t)], 0, false, None)?; e.reset()?; }  // debug: warm-up forward before measuring (issue #51)
    let mut hs = std::collections::BTreeMap::new();
    for _ in 0..n {
        e.reset()?;
        let mut c = Vec::new();
        e.forward(&ids, 0, true, if cap { Some(&mut c) } else { None })?;
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for x in e.read_logits()? { h.write_u32(x.to_bits()); }
        *hs.entry(h.finish()).or_insert(0usize) += 1;
    }
    println!("repeat-forward: t={t}, {n} in-process runs, distinct logits hashes={} counts={:?} first={:x}", hs.len(), hs.values().collect::<Vec<_>>(), hs.keys().next().copied().unwrap_or(0));
    Ok(())
}
