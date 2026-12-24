//! Unit tests. `cargo test --release` runs the table checks (no GPU needed). The `#[ignore]` tests launch kernels and need a
//! CUDA card: `cargo test --release -- --ignored --test-threads=1`.
use crate::gpu::{QDims, DUAL_VARIANTS, GEMV_VARIANTS, Q_KERNELS, Q_TILES, Q_VARIANTS, SCAN_VARIANTS, TC_VARIANTS};
use crate::model::{call_cap, chunk_end, m_bucket, pick_ctx, plan_calls, q_split, tc_ref_index, CallRec, CHUNK_STEP, ATTN_STATIC_SMEM, DEC_SPLIT_KEYS, FA_SMEM, TMAX, TMAX_CAP, SCAN_BUCKETS, TUNE_BUCKETS};
use crate::weights::{f16_bits, f16_value, Dtype};

const CU: &str = include_str!("../kernels/ferrix.cu");
/// largest dynamic shared memory per block on sm_86 with the opt-in (99 KB)
const SMEM_SM86: usize = 99 * 1024;

/// `name` appears in ferrix.cu as a whole identifier (not as a prefix of a longer kernel name)
fn in_cu(name: &str) -> bool {
    CU.match_indices(name).any(|(i, _)| !CU[i + name.len()..].starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_'))
}

/// `<prefix>_<bm>x<bn>x<bk>_s<stages>[w<warps>][_h]` -> (bm, bn, bk, stages, warps)
fn parse_tile(name: &str, prefix: &str) -> (usize, usize, usize, usize, Option<usize>) {
    let rest = name.strip_prefix(prefix).and_then(|r| r.strip_prefix('_')).unwrap_or_else(|| panic!("{name}: prefix {prefix}"));
    let rest = rest.strip_suffix("_h").unwrap_or(rest);
    let rest = match rest.rsplit_once("_k") { Some((a, k)) if k.chars().all(|c| c.is_ascii_digit()) => a, _ => rest };
    let (dims, st) = rest.split_once("_s").unwrap_or_else(|| panic!("{name}: no _s"));
    let d: Vec<usize> = dims.split('x').map(|p| p.parse().unwrap_or_else(|_| panic!("{name}: dim {p}"))).collect();
    assert_eq!(d.len(), 3, "{name}");
    let (stages, warps) = match st.split_once('w') {
        Some((s, w)) => (s.parse().unwrap(), Some(w.trim_end_matches(|c: char| c.is_ascii_alphabetic()).parse().unwrap())), // trailing m/n = warp layout
        None => (st.parse().unwrap(), None),
    };
    (d[0], d[1], d[2], stages, warps)
}

#[test]
fn kernel_names_are_unique_and_exist_in_cu() {
    let names: Vec<&str> = TC_VARIANTS.iter().map(|v| v.name)
        .chain(DUAL_VARIANTS.iter().map(|v| v.name))
        .chain(GEMV_VARIANTS.iter().map(|v| v.0))
        .chain(SCAN_VARIANTS.iter().map(|v| v.0))
        .collect();
    let mut seen = std::collections::HashSet::new();
    for n in &names {
        assert!(seen.insert(*n), "duplicate kernel name {n}");
        assert!(in_cu(n), "{n} is in a variant table but not in kernels/ferrix.cu");
    }
}

#[test]
fn tc_names_match_fields() {
    for v in TC_VARIANTS {
        let (bm, bn, bk, st, warps) = parse_tile(v.name, "tc");
        assert_eq!((bm, bn, bk, st), (v.bm, v.bn, v.bk, v.st), "{}", v.name);
        if let Some(w) = warps { assert_eq!(v.threads() / 32, w, "{} warps", v.name); }
    }
}

#[test]
fn dual_names_match_fields() {
    for v in DUAL_VARIANTS {
        let (bm, bn, bk, st, warps) = parse_tile(v.name, "dual");
        assert_eq!((bm, bn, bk, st), (v.bm, v.bn, v.bk, v.stages), "{}", v.name);
        if let Some(w) = warps { assert_eq!(v.threads() / 32, w, "{} warps", v.name); }
    }
}

#[test]
fn tile_geometry_is_launchable() {
    let tiles = TC_VARIANTS.iter().map(|v| (v.name, v.bm, v.bn, v.bk, v.st, v.wm, v.wn, v.threads(), v.smem()))
        .chain(DUAL_VARIANTS.iter().map(|v| (v.name, v.bm, v.bn, v.bk, v.stages, v.wm, v.wn, v.threads(), v.smem())));
    for (name, bm, bn, bk, st, wm, wn, threads, smem) in tiles {
        assert!(st >= 2, "{name}: cp.async pipeline needs 2+ stages");
        assert_eq!(bk % 16, 0, "{name}: bk must be whole k16 steps");
        assert_eq!(bm % (16 * wm), 0, "{name}: warp rows must be whole m16 tiles");
        assert_eq!(bn % (8 * wn), 0, "{name}: warp columns must be whole n8 tiles");
        assert!(threads <= 1024, "{name}: {threads} threads");
        assert!(smem <= SMEM_SM86, "{name}: {smem} B shared memory is over the sm_86 limit");
    }
}

#[test]
fn k_order_reference_is_a_plain_tile() {
    let r = &TC_VARIANTS[tc_ref_index(1)];
    assert_eq!(r.splits, 1, "the K-order reference must not be split-K");
    for v in TC_VARIANTS.iter().filter(|v| v.splits > 1) {
        assert!(v.name.ends_with(&format!("_k{}", v.splits)), "{}: name must carry its split factor", v.name);
    }
}

#[test]
fn gemv_names_match_fields() {
    for &(name, warps, rows, kc) in GEMV_VARIANTS {
        if kc == 0 && !name.starts_with("gv_") { continue; }
        if let Some(rest) = name.strip_prefix("gv_") {
            let p: Vec<&str> = rest.split('_').collect();
            assert_eq!(p.len(), 3, "{name}");
            assert_eq!(p[0], format!("w{warps}"), "{name}");
            assert_eq!(p[1], format!("r{rows}"), "{name}");
            assert_eq!(p[2], format!("k{kc}"), "{name}");
        }
    }
}

#[test]
fn quantized_decode_table_matches_the_kernels() {
    for (name, warps) in Q_KERNELS { assert!(CU.contains(&format!("\nQ_VARIANT({name}, {warps}, ")), "{name}"); }
    for (name, k, per_sm) in Q_VARIANTS { assert_eq!(*name, format!("q_{}_x{per_sm}", Q_KERNELS[*k].0)); }
    for v in Q_TILES {
        assert!(CU.contains(&format!("\nQ_{}({}, {}, {}, {}, {}, {}, {}, ", ["TILE", "DUAL_TILE", "TRIPLE_TILE"][v.mats - 1], v.name, v.bm, v.bn, v.bk, v.st, v.wm, v.wn)), "{}", v.name);
        assert!(v.smem() <= SMEM_SM86 && v.threads() <= 1024 && v.bm % (16 * v.wm) == 0 && v.bn % (16 * v.wn) == 0, "{}", v.name);
    }
    // blocks of qkv, z and ab of the 2B, and more matrices than blocks
    assert_eq!(q_split(&[8_650_752, 2_359_296, 131_072], 28), [21, 27, 28]);
    assert_eq!(q_split(&[5, 5, 5], 1), [1, 2, 3]);
}

#[test]
fn m_buckets_cover_every_prompt_length() {
    assert!(TUNE_BUCKETS.windows(2).all(|w| w[0] < w[1]), "buckets must be strictly ascending");
    assert_eq!((*TUNE_BUCKETS.last().unwrap(), *SCAN_BUCKETS.last().unwrap()), (TMAX_CAP, TMAX_CAP));
    for t in 1..=TMAX_CAP {
        let b = m_bucket(t);
        assert!(b >= t && TUNE_BUCKETS.contains(&b), "t={t} -> bucket {b}");
    }
}

/// Cards of any SM count (issue #92): the call capacity is one of the tuned buckets, so every call of a card runs a kernel that was timed on it, and
/// the wave costs of that card lead to a valid cut.
#[test]
fn every_sm_count_gets_a_valid_cut() {
    assert_eq!([20, 28, 46, 82, 108, 110, 122, 126, 128, 132].map(call_cap), [2048, 2048, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096]);
    for sms in 1..=300usize {
        for cap in [call_cap(sms), call_cap(sms) / 2, TMAX] { // halved where memory is short
            assert!(TUNE_BUCKETS.contains(&cap) && SCAN_BUCKETS.contains(&cap), "{sms} SMs: {cap}");
            // attention blocks (2 per 32 tokens) run in waves of one block per SM; each wave takes the same time
            let c: Vec<CallRec> = (1..=cap / CHUNK_STEP).map(|i| i * CHUNK_STEP).map(|tokens| CallRec { tokens, ms: (tokens / 16).div_ceil(sms) as f64, ms_per_ki: 0.01 }).collect();
            for len in [1, 63, 64, 1000, 4097, 40_000] {
                let s = cut(len, &c);
                assert_eq!(s.iter().sum::<usize>(), len);
                let (last, rest) = s.split_last().unwrap();
                assert!(rest.iter().all(|n| n % 64 == 0 && *n <= cap) && *last <= cap && (*last >= 64 || s.len() == 1), "{sms} SMs, prompt {len}: {s:?}");
            }
        }
    }
}

/// Calls of every size: 8 ms fixed, 0.08 ms per token and `extra` for sizes that fill the card badly.
fn calls(extra: impl Fn(usize) -> f64, ms_per_ki: impl Fn(usize) -> f64) -> Vec<CallRec> {
    (1..=TMAX / CHUNK_STEP).map(|i| i * CHUNK_STEP).map(|t| CallRec { tokens: t, ms: 8.0 + 0.08 * t as f64 + extra(t), ms_per_ki: ms_per_ki(t) }).collect()
}

/// Sizes of the calls that plan_calls cuts a prompt into.
fn cut(len: usize, c: &[CallRec]) -> Vec<usize> {
    let mut pos = 0;
    plan_calls(len, c).into_iter().map(|e| { let n = e - pos; pos = e; n }).collect()
}

#[test]
fn a_prompt_is_cut_into_the_fastest_calls() {
    // 640 is the fastest size per token, 1024 the next (as on the RTX 3050)
    let c = calls(|t| if t % 640 == 0 { 0.0 } else { 6.0 }, |_| 0.0);
    assert_eq!(cut(1024, &c), [1024], "one call beats 640 + 384");
    assert_eq!(cut(6400, &c), [640; 10]);
    let long = cut(262_144, &c);
    assert!(long.iter().filter(|&&n| n == 640).count() > 400, "{} calls", long.len());
    // deeper in the prompt the size with the cheaper attention takes over
    let c = calls(|_| 0.0, |t| if t == 896 { 0.5 } else { 0.001 * t as f64 });
    let deep = cut(200_000, &c);
    assert_eq!((deep[0], deep[deep.len() - 2]), (1024, 896), "{deep:?}");
}

#[test]
fn a_cut_covers_the_prompt_and_is_the_cheapest() {
    let c = calls(|t| (t * 37 % 11) as f64, |t| (t * 13 % 7) as f64 * 0.1);
    let cost = |sizes: &[usize]| {
        let mut pos = 0;
        sizes.iter().map(|&n| { let r = c.iter().find(|r| r.tokens >= n).unwrap(); let t = r.ms + r.ms_per_ki * pos as f64 / 1024.0; pos += n; t }).sum::<f64>()
    };
    for len in (1..2200).chain([32_773, 262_081, 262_144]) {
        let s = cut(len, &c);
        assert_eq!(s.iter().sum::<usize>(), len);
        let (last, rest) = s.split_last().unwrap();
        assert!(rest.iter().all(|n| n % 64 == 0 && *n <= TMAX) && *last <= TMAX, "prompt {len}: {s:?}");
        assert!(*last >= 64 || s.len() == 1, "prompt {len} ends in {last} tokens");
        for chunk in (64..=TMAX).step_by(64) { // no fixed chunk is faster
            let (mut pos, mut fixed) = (0, Vec::new());
            while pos < len { let e = chunk_end(pos, len, chunk); fixed.push(e - pos); pos = e; }
            assert!(cost(&s) <= cost(&fixed) + 1e-6, "prompt {len}: {s:?} against chunks of {chunk}");
        }
    }
}

#[test]
fn context_is_the_models_or_what_fits() {
    const GIB: usize = 1 << 30;
    let (max, kv) = (262_144, 12_288); // Qwen3.5 0.8B and 2B
    assert_eq!(pick_ctx(None, max, kv, 11 * GIB, usize::MAX), Ok(max), "room for all of it");
    let small = pick_ctx(None, max, kv, 2 * GIB, usize::MAX).unwrap();
    assert!(small < max && small * kv < 2 * GIB, "cut to the free memory");
    assert_eq!(pick_ctx(Some(small), max, kv, 2 * GIB, usize::MAX), Ok(small), "auto and an explicit request share one limit");
    assert!(pick_ctx(Some(small + 1), max, kv, 2 * GIB, usize::MAX).is_err());
    assert!(pick_ctx(Some(max + 1), max, kv, 99 * GIB, usize::MAX).is_err(), "past the model's positions");
    assert_eq!(pick_ctx(None, max, kv, 11 * GIB, 12_000), Ok(12_000), "no flash kernel: shared memory is the limit");
    assert!(pick_ctx(Some(12_001), max, kv, 11 * GIB, 12_000).is_err());
    assert_eq!(pick_ctx(None, max, kv, 0, usize::MAX), Ok(0), "no free memory");
}

#[test]
fn fp16_conversion_rounds_to_nearest_even() {
    for u in 0..0x7c00u16 { // every finite magnitude, and the midpoint to the next one (after 65504: 65520, the first value that becomes infinity)
        let (x, next) = (f16_value(u) as f32, if u == 0x7bff { 65536.0 } else { f16_value(u + 1) as f32 });
        assert_eq!((f16_bits(x), f16_bits(-x)), (u, u | 0x8000), "{x}");
        let mid = (x + next) / 2.0;
        assert_eq!(f16_bits(f32::from_bits(mid.to_bits() - 1)), u, "below {mid}");
        assert_eq!(f16_bits(mid), u + (u & 1), "{mid}");
        assert_eq!(f16_bits(f32::from_bits(mid.to_bits() + 1)), u + 1, "above {mid}");
    }
    assert_eq!((f16_bits(f32::INFINITY), f16_bits(f32::NEG_INFINITY)), (0x7c00, 0xfc00));
    assert!(f16_value(f16_bits(f32::NAN)).is_nan());
}

#[test]
fn attention_fits_sm86_shared_memory() {
    assert!(FA_SMEM <= SMEM_SM86);
    assert!(4 * DEC_SPLIT_KEYS + ATTN_STATIC_SMEM <= 48 * 1024, "the simple kernel needs no opt-in next to the flash kernel");
}

#[test]
fn a_prompt_never_ends_in_a_short_chunk() {
    for chunk in (64..=TMAX).step_by(64) {
        for len in (1..3000).chain([262_081, 262_143, 262_144]) {
            let (mut pos, mut last) = (0, 0);
            while pos < len {
                assert_eq!(pos % 64, 0, "the DeltaNet blocks start at multiples of 64");
                let end = chunk_end(pos, len, chunk);
                assert!(end > pos && end <= len && end - pos <= TMAX, "chunk {chunk}, prompt {len}: {pos}..{end}");
                (last, pos) = (end - pos, end);
            }
            assert!(last >= 64 || last == len, "chunk {chunk}, prompt {len}: ends in {last} tokens");
        }
    }
}

/// GPU: every tile variant gives the same bits as the plain reference tile at every M bucket.
#[test]
#[ignore = "needs a CUDA card"]
fn gpu_gemm_variants_are_bit_identical() {
    crate::selftest::gemm_var_test().unwrap();
}

/// GPU: every decode GEMV variant gives the same bits as the reference `gemv`.
#[test]
#[ignore = "needs a CUDA card"]
fn gpu_gemv_variants_are_bit_identical() {
    crate::selftest::gemv_var_test(2).unwrap();
}

/// A GGUF file with one string, one array and a 2 x 256 Q4_K tensor, written to a temporary file.
fn small_gguf(cut: usize) -> std::path::PathBuf {
    let mut f = b"GGUF".to_vec();
    let text = |f: &mut Vec<u8>, s: &str| { f.extend((s.len() as u64).to_le_bytes()); f.extend(s.as_bytes()); };
    f.extend(3u32.to_le_bytes()); f.extend(1u64.to_le_bytes()); f.extend(2u64.to_le_bytes());
    text(&mut f, "general.architecture"); f.extend(8u32.to_le_bytes()); text(&mut f, "qwen35");
    text(&mut f, "list"); f.extend(9u32.to_le_bytes()); f.extend(5u32.to_le_bytes()); f.extend(2u64.to_le_bytes()); f.extend(7i32.to_le_bytes()); f.extend((-1i32).to_le_bytes());
    text(&mut f, "blk.3.attn_q.weight"); f.extend(2u32.to_le_bytes()); f.extend(256u64.to_le_bytes()); f.extend(2u64.to_le_bytes()); f.extend(12u32.to_le_bytes()); f.extend(0u64.to_le_bytes());
    f.resize(f.len().next_multiple_of(32), 0);
    f.extend((0..288u32).map(|i| i as u8));
    f.truncate(f.len() - cut);
    let p = std::env::temp_dir().join(format!("ferrix-test-{}-{cut}.gguf", std::process::id()));
    std::fs::write(&p, f).unwrap();
    p
}

#[test]
fn a_gguf_file_reads_as_hugging_face_tensors() {
    let p = small_gguf(0);
    let w = crate::weights::Weights::open(&p).unwrap();
    let name = "model.language_model.layers.3.self_attn.q_proj.weight";
    assert_eq!((w.tensors[name].dtype, &w.tensors[name].shape[..]), (Dtype::Q4K, &[2, 256][..]));
    assert_eq!(w.bytes(name).unwrap(), (0..288u32).map(|i| i as u8).collect::<Vec<_>>());
    let m = w.meta.as_ref().unwrap();
    assert_eq!((&m["general.architecture"], &m["list"]), (&serde_json::json!("qwen35"), &serde_json::json!([7, -1])));
    drop(w);
    std::fs::remove_file(p).unwrap();
    for cut in [1, 288, 320, 400] { // a file that ends early is an error, not a crash
        let p = small_gguf(cut);
        assert!(crate::weights::Weights::open(&p).is_err(), "{cut} bytes short");
        std::fs::remove_file(p).unwrap();
    }
}

#[test]
fn gguf_values_go_back_to_the_hugging_face_ones() {
    use crate::gguf::hf_value;
    assert_eq!(hf_value("model.language_model.norm.weight", 1.25), 0.25);
    assert_eq!(hf_value("model.language_model.layers.3.self_attn.q_norm.weight", 1.25), 0.25);
    assert_eq!(hf_value("model.language_model.layers.0.linear_attn.norm.weight", 1.25), 1.25);
    assert!((hf_value("model.language_model.layers.0.linear_attn.A_log", -4.0) - 4f32.ln()).abs() < 1e-7);
}

/// GPU: the block formats of a Q4_K_M file unpack to the values that llama.cpp's own reader (gguf-py, dequantize) gives, as fp16. The hashes come from there.
#[test]
#[ignore = "needs a CUDA card"]
fn gpu_unpack_matches_gguf_py() {
    use cudarc::driver::PushKernelArg;
    let gpu = crate::gpu::Gpu::select().unwrap();
    let unpack = gpu.func("unpack").unwrap();
    for (dtype, blocks, want) in [(Dtype::Q8_0, 24, 0x9ace0bd7ef12df51u64), (Dtype::Q4K, 3, 0x00e8cfcd2fd65e58), (Dtype::Q5K, 3, 0x3314f367e76718d8), (Dtype::Q6K, 3, 0x2fb601ba67763023)] {
        let size = dtype.block().1;
        let mut b: Vec<u8> = (0..(size * blocks) as u32).map(|i| ((i * 37 + 11) ^ (i >> 3)) as u8).collect();
        for (k, b) in b.chunks_exact_mut(size).enumerate() {
            let (d, m) = ((0x1c00 + k as u16 * 77).to_le_bytes(), (0x1a55 + k as u16 * 31).to_le_bytes());
            match dtype {
                Dtype::Q6K => b[208..].copy_from_slice(&d),
                Dtype::Q8_0 => b[..2].copy_from_slice(&d),
                _ => { b[..2].copy_from_slice(&d); b[2..4].copy_from_slice(&m); }
            }
        }
        let (n, ty) = (768i64, dtype.ggml());
        let src = gpu.upload_verified("blocks", &b).unwrap();
        let mut dst = gpu.stream.alloc_zeros::<u16>(768).unwrap();
        (|| -> crate::gpu::R { launch!(gpu, unpack, (3, 1), 256, 0; &src, &mut dst, &n, &ty) })().unwrap();
        gpu.stream.synchronize().unwrap();
        let got = gpu.read_verified("values", &dst).unwrap().iter().fold(0xcbf29ce484222325u64, |h, &u| (h ^ u as u64).wrapping_mul(0x100000001b3));
        assert_eq!(got, want, "{dtype:?}");
    }
}

/// Random blocks of a quantized type with scales of a size that weights have.
fn random_blocks(dtype: Dtype, blocks: usize, rnd: &mut dyn FnMut() -> u64) -> Vec<u8> {
    let size = dtype.block().1;
    let mut b: Vec<u8> = (0..size * blocks).map(|_| rnd() as u8).collect();
    for b in b.chunks_exact_mut(size) {
        let (d, m) = ((0x1000 + (rnd() % 0x800) as u16).to_le_bytes(), (0x1400 + (rnd() % 0x800) as u16).to_le_bytes());
        if dtype == Dtype::Q6K { b[208..].copy_from_slice(&d); } else { b[..2].copy_from_slice(&d); b[2..4].copy_from_slice(&m); }
    }
    b
}
fn xorshift(mut seed: u64) -> impl FnMut() -> u64 { move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed >> 20 } }

/// GPU: every prefill tile for quantized matrices gives the bits of the fp16 tile on the same weights unpacked, for whole and partial tiles. Gate and up
/// with SwiGLU give those of the three separate kernels, and three matrices in one launch (two quantized, one fp16) those of three launches.
#[test]
#[ignore = "needs a CUDA card"]
fn gpu_quantized_tiles_match_the_fp16_ones() {
    use cudarc::driver::PushKernelArg;
    let gpu = crate::gpu::Gpu::select().unwrap();
    if !gpu.tc_capable() { return; }
    let (tc, tiles) = (gpu.load_tc_variants().unwrap(), gpu.load_q_tiles().unwrap());
    let f = |n: &str| gpu.func(n).unwrap();
    let (reduce, to_planes, unpack, swiglu, r) = (f("splitk_reduce"), f("to_planes"), f("unpack"), f("swiglu"), tc_ref_index(1));
    let mut rnd = xorshift(0x9e3779b97f4a7c15);
    let mut run = |n: usize, k: usize, ti: usize, dtype: Dtype| -> crate::gpu::R {
        let s = &gpu.stream;
        let mut ws = s.alloc_zeros::<f32>(crate::gpu::SPLITK_WS_FLOATS)?;
        let (len, ni, si, ty, blocks) = ((n * k) as i64, n as i32, (k / 256) as i32, dtype.ggml(), n * k / 256);
        let mut mats = Vec::new();
        for _ in 0..2 {
            let src = gpu.upload_verified("blocks", &random_blocks(dtype, blocks, &mut rnd))?;
            let (mut planes, mut half) = (s.alloc_zeros::<u8>(dtype.bytes(n * k))?, s.alloc_zeros::<u8>(n * k * 2)?);
            launch!(gpu, to_planes, (blocks.div_ceil(256), 1), 256, 0; &src, &mut planes, &ni, &si, &ty)?;
            launch!(gpu, unpack, (blocks.min(4096), 1), 256, 0; &src, &mut half, &len, &ty)?;
            mats.push((planes, half));
        }
        let x = s.clone_htod(&(0..520 * k).map(|_| f16_bits(rnd() as i32 as f32 / i32::MAX as f32)).collect::<Vec<u16>>())?;
        for m in [2usize, 37, 64, 200, 520] {
            let mut want = Vec::new();
            for (_, half) in &mats {
                let mut y = s.alloc_zeros::<u16>(m * n)?;
                assert!(gpu.launch_tc(tc[r].as_ref().unwrap(), &reduce, &TC_VARIANTS[r], &x, half, &mut y, &mut ws, m, n, k)?);
                want.push(y);
            }
            let (mut fused, len) = (s.alloc_zeros::<u16>(m * n)?, (m * n) as i64);
            launch!(gpu, swiglu, ((m * n).div_ceil(256), 1), 256, 0; &want[0], &want[1], &mut fused, &len)?;
            let want = [s.clone_dtoh(&want[0])?, s.clone_dtoh(&fused)?, s.clone_dtoh(&want[1])?];
            for (v, fs) in Q_TILES.iter().zip(&tiles) {
                let Some(f) = &fs[if v.mats == 3 { 0 } else { ti }] else { continue };
                let mut y = [s.alloc_zeros::<u16>(m * n)?, s.alloc_zeros::<u16>(m * n)?, s.alloc_zeros::<u16>(m * n)?];
                let [y0, y1, y2] = &mut y;
                let checks: &[(usize, usize)] = if v.mats == 3 { // (output, wanted)
                    gpu.launch_q3_tile(f, v, &x, [&mats[0].0, &mats[1].0, &mats[0].1], [y0, y1, y2], QDims { ty: [ty, ty, 1], n: [ni; 3], ..Default::default() }, m, k)?;
                    &[(0, 0), (1, 2), (2, 0)]
                } else {
                    gpu.launch_q_tile(f, v, &x, &mats[0].0, &mats[v.mats - 1].0, y0, m, n, k)?;
                    if v.mats == 2 { &[(0, 1)] } else { &[(0, 0)] }
                };
                for &(o, w) in checks {
                    let diff = s.clone_dtoh(&y[o])?.iter().zip(&want[w]).filter(|(a, b)| a != b).count();
                    assert_eq!(diff, 0, "{dtype:?} {n}x{k} M={m} {} output {o}: values that differ of {}", v.name, m * n);
                }
            }
        }
        Ok(())
    };
    for (ti, dtype) in [Dtype::Q4K, Dtype::Q5K, Dtype::Q6K].into_iter().enumerate() {
        for (n, k) in [(274, 2048), (130, 6144)] { run(n, k, ti, dtype).unwrap(); }
    }
}

/// GPU: the planes that decode reads hold the values of the file, every q_gemv and q_swiglu kernel gives the same bits for any number of blocks, and
/// the products are those of a sum in fp64.
#[test]
#[ignore = "needs a CUDA card"]
fn gpu_quantized_gemv_matches_fp64() {
    use cudarc::driver::PushKernelArg;
    let gpu = crate::gpu::Gpu::select().unwrap();
    let f = |n: &str| gpu.func(n).unwrap();
    let mut rnd = xorshift(0x9e3779b97f4a7c15);
    let run = |n: usize, k: usize, dtype: Dtype, rnd: &mut dyn FnMut() -> u64| -> crate::gpu::R {
        let blocks = n * k / 256;
        let b = random_blocks(dtype, blocks, rnd);
        let s = &gpu.stream;
        let (len, ni, ki, si, ty) = ((n * k) as i64, n as i32, k as i32, (k / 256) as i32, dtype.ggml());
        let (src, mut planes, mut half) = (gpu.upload_verified("blocks", &b)?, s.alloc_zeros::<u8>(b.len())?, s.alloc_zeros::<u16>(n * k)?);
        let (to_planes, unpack, embed) = (f("to_planes"), f("unpack"), f("embed_q"));
        launch!(gpu, to_planes, (blocks.div_ceil(256), 1), 256, 0; &src, &mut planes, &ni, &si, &ty)?;
        launch!(gpu, unpack, (blocks, 1), 256, 0; &src, &mut half, &len, &ty)?;
        let rows = s.clone_htod(&(0..ni).collect::<Vec<i32>>())?;
        let mut w = s.alloc_zeros::<f32>(n * k)?;
        launch!(gpu, embed, (n, 1), 32, 0; &planes, &rows, &mut w, &ni, &ki, &ty)?;
        let (w, h) = (s.clone_dtoh(&w)?, s.clone_dtoh(&half)?);
        assert!(w.iter().zip(&h).all(|(w, &h)| f16_bits(*w) == h), "{dtype:?} {n}x{k}: planes and file differ");

        let x: Vec<u16> = (0..k).map(|_| f16_bits(rnd() as i32 as f32 / i32::MAX as f32)).collect();
        // y = W x and the sum of |w x|, which bounds the rounding error
        let sums = |w: &dyn Fn(usize) -> f64| -> Vec<(f64, f64)> {
            (0..n).map(|r| (0..k).map(|j| w(r * k + j) * f16_value(x[j])).fold((0.0, 0.0), |a, p| (a.0 + p, a.1 + p.abs()))).collect()
        };
        let (want, want_half) = (sums(&|i| w[i] as f64), sums(&|i| f16_value(h[i])));
        let dx = s.clone_htod(&x)?;
        let mut first: Option<Vec<Vec<u32>>> = None;
        for (name, warps) in Q_KERNELS {
            for blocks in [1i32, 3, 40] {
                // the matrix twice and its fp16 copy, as in_qkv, in_z and in_ab share a launch
                let mut y = [s.alloc_zeros::<f32>(n)?, s.alloc_zeros::<f32>(n)?, s.alloc_zeros::<f32>(n)?];
                let d = QDims { ty: [ty, ty, 1], n: [ni; 3], end: [blocks, blocks + 1, blocks * 2 + 1], f32: 1 };
                let (g, threads, smem) = if k == 2048 { (f(&format!("q_gemv_{name}")), 32 * warps, 0) } else { (f(&format!("q_gemv3_{name}")), 48 * warps, n * 12) };
                let [y0, y1, y2] = &mut y;
                launch!(gpu, g, (blocks * 2 + 1, 1), threads, smem; &dx, &planes, &planes, &half, y0, y1, y2, &d)?;
                let y = y.iter().map(|y| Ok(s.clone_dtoh(y)?)).collect::<crate::gpu::R<Vec<Vec<f32>>>>()?;
                for (y, want) in [(&y[0], &want), (&y[1], &want), (&y[2], &want_half)] {
                    for (r, (y, w)) in y.iter().zip(want).enumerate() { assert!((*y as f64 - w.0).abs() <= 1e-6 * w.1, "{dtype:?} {n}x{k} {name} row {r}: {y} for {}", w.0); }
                }
                let bits: Vec<Vec<u32>> = y.iter().map(|y| y.iter().map(|v| v.to_bits()).collect()).collect();
                assert!(*first.get_or_insert_with(|| bits.clone()) == bits, "{dtype:?} {n}x{k}: {name} with {blocks} blocks gives other bits");
                if dtype != Dtype::Q4K || k != 2048 { continue; }
                let (g, mut act, zero) = (f(&format!("q_swiglu_{name}")), s.alloc_zeros::<u16>(n)?, 0u64);
                launch!(gpu, g, (blocks, 1), 32 * warps, 0; &dx, &planes, &planes, &zero, &mut act, &zero, &zero, &d)?;
                for (r, (&a, y)) in s.clone_dtoh(&act)?.iter().zip(&y[0]).enumerate() {
                    let v = f16_value(f16_bits(*y)) as f32;
                    assert_eq!(a, f16_bits(v / (1.0 + (-v).exp()) * v), "{name} swiglu row {r}");
                }
            }
        }
        Ok(())
    };
    for dtype in [Dtype::Q4K, Dtype::Q5K, Dtype::Q6K] {
        for (n, k) in [(37, 2048), (21, 6144)] { run(n, k, dtype, &mut rnd).unwrap(); }
    }
}
