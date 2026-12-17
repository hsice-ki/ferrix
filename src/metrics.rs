//! Result rows. Every run appends one JSON line to results/*.jsonl, keyed by label and git state,
//! so changes can be compared (and regressions bisected) later. See docs/MEASUREMENTS.md.
use crate::gpu::{Agg, GpuInfo, R};
use serde_json::{json, Value};
use std::{collections::BTreeMap, io::Write, path::Path, process::Command};

fn git(args: &[&str]) -> String {
    Command::new("git").args(args).output().ok().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default()
}

/// Fields shared by every row: when, what code, what machine.
pub fn header(label: &str, kind: &str, gpu: &GpuInfo, module_kind: &str) -> Value {
    json!({
        "label": label, "kind": kind,
        "unix_time": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        "git": git(&["rev-parse", "--short", "HEAD"]),
        "dirty": !git(&["status", "--porcelain", "--", "src", "kernels", "build.rs", "Cargo.toml"]).is_empty(),
        "gpu": gpu.json(), "kernel_module": module_kind,
        "cuda": "12.x", "ferrix_version": env!("CARGO_PKG_VERSION"),
    })
}

/// Upsert: a row with the same (label, kind) replaces the old one; otherwise it is appended.
pub fn append(path: &str, row: &Value) -> R {
    if let Some(d) = Path::new(path).parent() { std::fs::create_dir_all(d)?; }
    let key = |v: &Value| (v["label"].clone(), v["kind"].clone());
    let mut lines: Vec<String> = std::fs::read_to_string(path).unwrap_or_default().lines()
        .filter(|l| serde_json::from_str::<Value>(l).map(|v| key(&v) != key(row)).unwrap_or(true)).map(String::from).collect();
    lines.push(row.to_string());
    let mut f = std::fs::File::create(path)?;
    writeln!(f, "{}", lines.join("\n"))?;
    Ok(())
}

pub fn dist(v: &[f64]) -> Value {
    if v.is_empty() { return json!({}); }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |p: f64| s[((s.len() - 1) as f64 * p).round() as usize];
    json!({"n": s.len(), "mean": s.iter().sum::<f64>() / s.len() as f64, "min": s[0], "p50": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": s[s.len() - 1]})
}

/// Per-kernel table: calls, GPU time, share, achieved bandwidth and FLOP/s with % of the card's peak.
pub fn prof_table(p: &BTreeMap<&'static str, Agg>, gpu: &GpuInfo) -> (Value, f64) {
    let total: f64 = p.values().map(|a| a.ms).sum();
    let mut rows: Vec<(&&str, &Agg)> = p.iter().collect();
    rows.sort_by(|a, b| b.1.ms.partial_cmp(&a.1.ms).unwrap());
    let v = rows
        .iter()
        .map(|(n, a)| {
            let gbs = if a.ms > 0.0 { a.bytes as f64 / (a.ms / 1e3) / 1e9 } else { 0.0 };
            let gfl = if a.ms > 0.0 { a.flops as f64 / (a.ms / 1e3) / 1e9 } else { 0.0 };
            json!({"op": n, "calls": a.calls, "gpu_ms": a.ms, "share_pct": 100.0 * a.ms / total.max(1e-9),
                   "avg_us": 1e3 * a.ms / a.calls.max(1) as f64, "bytes": a.bytes, "gb_s": gbs,
                   "bw_pct_peak": 100.0 * gbs / gpu.peak_bw_gbs, "gflop_s": gfl,
                   "fp32_pct_peak": 100.0 * gfl / (gpu.peak_fp32_tflops * 1e3)})
        })
        .collect();
    (Value::Array(v), total)
}

pub fn print_prof(table: &Value) {
    println!("{:<18} {:>6} {:>10} {:>6} {:>9} {:>8} {:>6} {:>9}", "op", "calls", "gpu_ms", "%", "avg_us", "GB/s", "%bw", "GFLOP/s");
    for r in table.as_array().unwrap() {
        println!("{:<18} {:>6} {:>10.3} {:>6.1} {:>9.1} {:>8.1} {:>6.1} {:>9.1}", r["op"].as_str().unwrap(), r["calls"], r["gpu_ms"].as_f64().unwrap(), r["share_pct"].as_f64().unwrap(), r["avg_us"].as_f64().unwrap(), r["gb_s"].as_f64().unwrap(), r["bw_pct_peak"].as_f64().unwrap(), r["gflop_s"].as_f64().unwrap());
    }
}
