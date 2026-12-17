mod tok;
mod weights;

use cudarc::driver::{result, sys::CUdevice_attribute as A, CudaContext};
use std::path::PathBuf;

type R = Result<(), Box<dyn std::error::Error>>;

fn probe() -> R {
    let ctx = CudaContext::new(0)?;
    let attr = |a| ctx.attribute(a);
    let (major, minor) = (attr(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?, attr(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?);
    let (free, total) = result::mem_get_info()?;
    println!("gpu: {}", ctx.name()?);
    println!("sm_{major}{minor}, {} SMs", attr(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?);
    println!("smem/block {} B, smem/SM {} B", attr(A::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?, attr(A::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)?);
    println!("mem clock {} kHz, bus {} bit", attr(A::CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)?, attr(A::CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH)?);
    println!("vram free/total {} / {} MiB", free >> 20, total >> 20);
    Ok(())
}

fn main() -> R {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("info") => {
            let st = weights::Safetensors::open(&PathBuf::from(&a[1]).join("model.safetensors"))?;
            let total: usize = st.tensors.values().map(|t| t.numel() * t.dtype.size()).sum();
            println!("{} tensors, {} bytes", st.tensors.len(), total);
            let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
            for (n, t) in &st.tensors {
                let b = st.bytes(n).unwrap();
                println!("{n} {:?} {:?} {} {}", t.dtype, t.shape, hex(&b[..b.len().min(16)]), hex(&b[b.len().saturating_sub(16)..]));
            }
            Ok(())
        }
        // tokenize <model_dir> <text>: prints ids, then the decoded round trip
        Some("tokenize") => {
            let t = tok::Tok::load(&PathBuf::from(&a[1]))?;
            let ids = t.encode(&a[2])?;
            println!("{}", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" "));
            print!("{}\n", t.decode(&ids)?);
            Ok(())
        }
        _ => probe(),
    }
}
