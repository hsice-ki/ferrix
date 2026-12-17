use cudarc::driver::{result, sys::CUdevice_attribute as A, CudaContext};

fn main() -> Result<(), Box<dyn std::error::Error>> {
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
