// Compiles kernels/ferrix.cu with nvcc (CUDA 12.x only; 13 drops Pascal): one cubin per native arch
// plus compute_60 PTX that the driver JIT-compiles on any newer GPU not in the cubin list.
use std::{env, fmt::Write, fs, path::PathBuf, process::Command};

const NATIVE_ARCHS: &[u32] = &[60, 70, 75, 80, 86, 89];

fn main() {
    println!("cargo:rerun-if-changed=kernels/ferrix.cu");
    println!("cargo:rerun-if-changed=build.rs");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let nvcc = env::var("CUDA_PATH").map(|p| format!("{p}/bin/nvcc")).unwrap_or_else(|_| "/usr/local/cuda/bin/nvcc".into());
    // nvcc 12.9 rejects gcc > 14: use the newest supported host compiler that exists.
    let ccbin = ["g++-14", "g++-13", "g++-12"].into_iter().find(|c| Command::new(c).arg("--version").output().is_ok_and(|o| o.status.success()));
    let run = |args: &[String]| {
        let mut cmd = Command::new(&nvcc);
        cmd.arg("-Wno-deprecated-gpu-targets");
        if let Some(c) = ccbin { cmd.args(["-ccbin", c]); }
        let st = cmd.args(args).status().unwrap_or_else(|e| panic!("cannot run {nvcc}: {e}"));
        assert!(st.success(), "nvcc failed: {args:?}");
    };
    let ptx = out.join("ferrix.ptx");
    run(&["-ptx".into(), "-O3".into(), "-arch=compute_60".into(), "-o".into(), ptx.display().to_string(), "kernels/ferrix.cu".into()]);
    let mut code = format!("pub static PTX: &str = include_str!({:?});\npub static CUBINS: &[(u32, &[u8])] = &[\n", ptx.display().to_string());
    for &a in NATIVE_ARCHS {
        let cubin = out.join(format!("ferrix_sm{a}.cubin"));
        run(&["-cubin".into(), "-O3".into(), format!("-arch=sm_{a}"), "-o".into(), cubin.display().to_string(), "kernels/ferrix.cu".into()]);
        writeln!(code, "    ({a}, include_bytes!({:?})),", cubin.display().to_string()).unwrap();
    }
    code.push_str("];\n");
    fs::write(out.join("kernels_gen.rs"), code).unwrap();
}
