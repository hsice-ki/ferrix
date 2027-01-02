// Compiles kernels/ferrix.cu with nvcc of CUDA 12 or 13: one cubin per native arch, plus PTX of the oldest one that the driver JIT-compiles on any newer GPU not
// in the cubin list.
use std::{env, fmt::Write, fs, path::PathBuf, process::Command, sync::Mutex, thread};

const NATIVE_ARCHS: &[u32] = &[60, 70, 75, 80, 86, 89];
/// Without Pascal and Volta, which nvcc 13 has dropped.
const NATIVE_ARCHS_13: &[u32] = &[75, 80, 86, 89, 90, 100, 120];

fn main() {
    println!("cargo:rerun-if-changed=kernels/ferrix.cu");
    println!("cargo:rerun-if-changed=kernels/iq2.inc");
    println!("cargo:rerun-if-changed=kernels/iq3.inc");
    println!("cargo:rerun-if-changed=build.rs");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let nvcc = env::var("CUDA_PATH").map(|p| format!("{p}/bin/nvcc")).unwrap_or_else(|_| "/usr/local/cuda/bin/nvcc".into());
    let version = Command::new(&nvcc).arg("--version").output().unwrap_or_else(|e| panic!("cannot run {nvcc}: {e}")).stdout;
    let version = String::from_utf8_lossy(&version).into_owned();
    let major: u32 = version.split("release ").nth(1).and_then(|v| v.split('.').next()?.parse().ok()).unwrap_or_else(|| panic!("{nvcc} --version names no release: {version}"));
    let minor: u32 = version.split("release ").nth(1).and_then(|v| v.split(',').next()?.split('.').nth(1)?.parse().ok()).unwrap_or(0);
    let mut archs = if major >= 13 { NATIVE_ARCHS_13.to_vec() } else { NATIVE_ARCHS.to_vec() };
    // RTX 50: nvcc knows sm_120 from 12.8 on
    if major == 12 && minor >= 8 { archs.push(120); }
    // nvcc 12.9 rejects gcc > 14, nvcc 13.0 gcc > 15: use the newest supported host compiler that exists.
    let ccbin = ["g++-15", "g++-14", "g++-13", "g++-12"].into_iter().skip(usize::from(major < 13)).find(|c| Command::new(c).arg("--version").output().is_ok_and(|o| o.status.success()));
    let run = |args: &[String]| {
        let mut cmd = Command::new(&nvcc);
        cmd.arg("-Wno-deprecated-gpu-targets");
        if let Some(c) = ccbin { cmd.args(["-ccbin", c]); }
        let st = cmd.args(args).status().unwrap_or_else(|e| panic!("cannot run {nvcc}: {e}"));
        assert!(st.success(), "nvcc failed: {args:?}");
    };
    let ptx = out.join("ferrix.ptx");
    let mut todo: Vec<[String; 6]> = vec![["-ptx".into(), "-O3".into(), format!("-arch=compute_{}", archs[0]), "-o".into(), ptx.display().to_string(), "kernels/ferrix.cu".into()]];
    let mut code = format!("pub static PTX: &str = include_str!({:?});\n/// The oldest arch the PTX runs on.\npub const PTX_ARCH: u32 = {};\npub static CUBINS: &[(u32, &[u8])] = &[\n", ptx.display().to_string(), archs[0]);
    for &a in &archs {
        let cubin = out.join(format!("ferrix_sm{a}.cubin"));
        todo.push(["-cubin".into(), "-O3".into(), format!("-arch=sm_{a}"), "-o".into(), cubin.display().to_string(), "kernels/ferrix.cu".into()]);
        writeln!(code, "    ({a}, include_bytes!({:?})),", cubin.display().to_string()).unwrap();
    }
    code.push_str("];\n");
    // side by side, at most 8 (memory): one after another they take up to ten minutes
    let jobs = env::var("NUM_JOBS").ok().and_then(|n| n.parse().ok()).unwrap_or(1).clamp(1, 8);
    let todo = Mutex::new(todo.into_iter());
    let next = || todo.lock().unwrap().next();
    thread::scope(|s| for _ in 0..jobs { s.spawn(|| while let Some(args) = next() { run(&args) }); });
    fs::write(out.join("kernels_gen.rs"), code).unwrap();
}
