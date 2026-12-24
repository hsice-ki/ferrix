//! Unit tests. `cargo test --release` runs the table checks (no GPU needed). The `#[ignore]` tests launch kernels and need a
//! CUDA card: `cargo test --release -- --ignored --test-threads=1`.
use crate::gpu::{DUAL_VARIANTS, GEMV_VARIANTS, SCAN_VARIANTS, TC_VARIANTS};
use crate::model::{call_cap, chunk_end, m_bucket, pick_ctx, plan_calls, tc_ref_index, CallRec, CHUNK_STEP, ATTN_STATIC_SMEM, DEC_SPLIT_KEYS, FA_SMEM, TMAX, TMAX_CAP, SCAN_BUCKETS, TUNE_BUCKETS};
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
