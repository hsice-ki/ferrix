//! Qwen3.5 and Qwen4 text models: config, weights on GPU, forward pass (prefill and decode share one path).
use crate::gpu::{Agg, Gpu, HostMem, Prof, QDims, DUAL_VARIANTS, GEMV_VARIANTS, qt_smem, Q8, Q8_KERNELS, QT, QT_KERNELS, Q_KERNELS, Q_TILES, Q_VARIANTS, R, SCAN_VARIANTS, SPLITK_WS_FLOATS, TC_VARIANTS, UPLOAD_TRIES};
use crate::graph::{DecodeGraph, Kernels};
use crate::pages::{Space, PIECE};
use crate::rules::{Editor, Edits, Rules};
use crate::sample::{Sampler, Sampling};
use crate::watch::{InRam, Watch};
use crate::weights::{f16_bits, Dtype, Weights};
use cudarc::driver::{result, CudaFunction, CudaSlice, CudaView, CudaViewMut, DevicePtr, PushKernelArg};
use serde_json::Value;
use std::{borrow::Cow, cell::{Cell, RefCell}, collections::{BTreeMap, HashMap}, path::Path, time::Instant};

/// Tokens that the prefill buffers hold on every card.
pub const TMAX: usize = 1024;
/// Most tokens per prefill call on any card.
pub const TMAX_CAP: usize = 4096;
/// Most tokens of one prefill call on a card with `sms` SMs, if its memory allows (Core::cap). The kernels split a call into blocks by tokens, so a
/// card with more SMs needs longer calls to fill them: 28 SMs gain 2 to 3% from calls of up to 2048 tokens and nothing more from longer ones. Which
/// of the sizes up to this are used is measured (CallRec).
pub fn call_cap(sms: usize) -> usize { if sms <= 28 { TMAX_CAP / 2 } else { TMAX_CAP } }
/// Prefill GEMM M buckets: each tile is autotuned at exactly its M, and a forward call of t rows uses the smallest bucket >= t.
pub const TUNE_BUCKETS: &[usize] = &[16, 32, 48, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480, 512, 640, 768, 896, 960, 1024,
    1280, 1536, 1792, 2048, 2560, 3072, 3584, 4096];
/// Version of the tuner's rules: the K order (kpart_allowed, tc_ref_index), which shapes and which prefill calls are timed. Part of the tune-cache
/// key, so a table tuned under other rules is never replayed.
const TUNE_RULES: u32 = 7;
/// dn_scan slicing buckets (by forward-call length).
pub const SCAN_BUCKETS: &[usize] = &[64, 128, 256, 512, 1024, 2048, 4096];
/// Prefill chunks are multiples of this: the DeltaNet chunk blocks then start at the same absolute positions for every way to cut a prompt, so the
/// bits cannot depend on the cut. A prefill call of every such size up to Core::cap is timed at load (CallRec).
pub const CHUNK_STEP: usize = 64;
/// Fused gate+up+SwiGLU variant (index into DUAL_VARIANTS) for prefill buckets the autotune has no pick for.
pub const DUAL_DEFAULT: usize = 0;
/// Chunk used without measured calls, and the reference: calls of every size must give the logits of CHUNK_REF calls bit for bit.
pub const CHUNK_REF: usize = 512;
/// Context at which the tuner times the attention kernel, to know what depth costs a call.
const CHUNK_DEEP: usize = 8192;
/// Call sizes whose attention time per token grows with depth by at most this factor of the best are timed again for CHUNK_BUSY_MS without a pause.
const CHUNK_GOOD: f64 = 1.05;
const CHUNK_BUSY_MS: f64 = 200.0;
/// What one prefill call of `tokens` tokens without logits costs (every call but a prompt's last), measured at load.
#[derive(Clone, Debug)]
pub struct CallRec {
    pub tokens: usize,
    /// at the start of a prompt, in ms (median)
    pub ms: f64,
    /// attention time it gains for every 1024 tokens in front of it, in ms
    pub ms_per_ki: f64,
}
/// Ends of the prefill calls that take a prompt of `len` tokens the least time, by the `calls` measured (every multiple of CHUNK_STEP, ascending).
/// How evenly the blocks of a call fill the card depends on its size, so the best cut depends on the card, the prompt length and the depth. A prompt
/// never ends in a call of under 64 tokens (see chunk_end).
pub fn plan_calls(len: usize, calls: &[CallRec]) -> Vec<usize> {
    let cost = |c: &CallRec, i: usize| c.ms + c.ms_per_ki * (i * CHUNK_STEP) as f64 / 1024.0;
    // best[i]: least time to take the first i steps, and the step where the last of these calls starts
    let mut best = vec![(0.0, 0)];
    for i in 1..=len / CHUNK_STEP {
        let from = calls.iter().filter_map(|c| i.checked_sub(c.tokens / CHUNK_STEP).map(|j| (best[j].0 + cost(c, j), j)));
        let b = from.min_by(|a, b| a.0.total_cmp(&b.0)).expect("a call of CHUNK_STEP tokens");
        best.push(b);
    }
    // the last call takes what is left: 64 tokens up to the largest call, or all of a shorter prompt
    let last = |i: usize| {
        let left = len - i * CHUNK_STEP;
        if i > 0 && left < 64 { return None; }
        calls.iter().find(|c| c.tokens >= left).map(|c| (best[i].0 + cost(c, i), i))
    };
    let (_, mut i) = (0..best.len()).filter_map(last).min_by(|a, b| a.0.total_cmp(&b.0)).expect("a call that ends the prompt");
    let mut ends = vec![len];
    while i > 0 { ends.push(i * CHUNK_STEP); i = best[i].1; }
    ends.reverse();
    ends
}
/// Saved states a slot keeps, each the DeltaNet and conv states after some prompt tokens (18.6 MiB on the 0.8B and 2B, 49 MiB on the 4B), allocated at load and
/// so taken from the context. One slot has one KV cache, so the states that stay valid lie along one prompt: the end of a start that many prompts share, a
/// second such start further on (a group with its own long context), the turn before and the newest turn.
pub const SAVED_STATES: usize = 4;
/// Where to resume a prompt of `len` tokens whose first `common` tokens are those held: the furthest saved state (positions in `saved`, 0: empty) inside
/// them that leaves at least CHUNK_STEP tokens to read; 0: from the start. Resuming always pays: it spares a CHUNK_STEP of reading or more, about 3 ms on
/// the test cards by the call times of the load, and a restore takes well under 1 ms (cache-test prints it).
pub fn resume_point(saved: &[usize], common: usize, len: usize) -> usize {
    saved.iter().copied().filter(|&p| p <= common && p + CHUNK_STEP <= len).max().unwrap_or(0)
}
/// Positions, ascending, at which a prefill that reads from `pos` on saves the state: near each of `ends`, token counts of the prompt behind which another
/// prompt may part from it: its own end, where the next turn goes on, the end of what it shares with a prompt before it, and what the caller expects to
/// be shared. Each is a multiple of CHUNK_STEP with at least CHUNK_STEP of those tokens after it, so every prompt that shares them can resume there. A save
/// adds no copy: the dn_scan of the call around it writes the state out as it passes (dn_scan_keep). Even the closest state, CHUNK_STEP above the one below
/// it, spares a later prompt 3 ms of reading; cache-test times what saving costs.
pub fn save_points(pos: usize, ends: &[usize]) -> Vec<usize> {
    let mut v: Vec<usize> = ends.iter().map(|x| x.saturating_sub(CHUNK_STEP) / CHUNK_STEP * CHUNK_STEP).filter(|&p| p > pos).collect();
    v.sort_unstable();
    v.dedup();
    v
}
/// Which of the saved states (positions, 0: empty) the state at `new` replaces; None: `new` is not kept. When all are in use, the one that goes is the cheapest
/// to lose: the one with the fewest tokens after the state below it, which are what a prompt then reads again. The furthest, the newest turn, always stays.
pub fn save_over(saved: &[usize], new: usize) -> Option<usize> {
    if saved.contains(&new) { return None; }
    if let Some(i) = saved.iter().position(|&p| p == 0) { return Some(i); }
    let mut all = saved.to_vec();
    all.push(new);
    all.sort_unstable();
    let lose = (0..all.len() - 1).min_by_key(|&i| all[i] - if i == 0 { 0 } else { all[i - 1] })?;
    saved.iter().position(|&p| p == all[lose])
}
/// End of the prefill chunk that starts at `pos` in a prompt of `len` tokens: `pos + chunk`, moved so that the prompt never ends in a chunk of under
/// 64 tokens. Calls of under 16 tokens run other kernels, whose bits differ, and which prompts end in one would depend on the chunk, so on the card.
pub fn chunk_end(pos: usize, len: usize, chunk: usize) -> usize {
    let left = len - pos;
    if left <= chunk || left >= chunk + 64 { return pos + chunk.min(left); }
    if left <= TMAX { len } else { pos + chunk - 64 }
}
/// Bucket of a forward call of t rows: the smallest tuned bucket >= t.
pub fn m_bucket(t: usize) -> usize { TUNE_BUCKETS.iter().copied().find(|&b| t <= b).unwrap_or(TMAX_CAP) }
/// K order (#61, #55). Every plain tile sums K in the same order, so all plain tiles give the same bits. A split-K tile sums its partials
/// in another order, and a split pick at one bucket made the 128-row K order differ from the 160-row one. Tuned tiles are
/// therefore plain at every M. Split-K tiles stay in the kernels, where the tests check them against their own partition.
pub fn kpart_allowed(v: &crate::gpu::TcVariant) -> bool {
    v.splits == 1
}
/// Reference tile of a K partition: tc_64x64x32_s3 for plain, tc_64x64x32_s3_k<kp> for split-K (same BK 32 and partition).
pub fn tc_ref_index(kp: usize) -> usize {
    let name = if kp == 1 { "tc_64x64x32_s3".to_string() } else { format!("tc_64x64x32_s3_k{kp}") };
    crate::gpu::TC_VARIANTS.iter().position(|v| v.name == name).expect("reference tile of the K partition")
}
#[path = "moe.rs"]
pub mod moe;
#[path = "multi.rs"]
pub mod multi;
#[path = "qwen4.rs"]
pub mod qwen4;
#[path = "draft.rs"]
pub mod draft;
#[path = "embed.rs"]
pub mod embed;
#[path = "steer.rs"]
pub mod steer;
#[path = "park.rs"]
pub mod park;
#[path = "shelf.rs"]
pub mod shelf;
#[path = "relay.rs"]
pub mod relay;
#[path = "vision.rs"]
pub mod vision;
use multi::Part;
const D_HEAD: usize = 256;
/// attention score scale, 1 / sqrt(D_HEAD)
const ATTN_SCALE: f32 = 1.0 / 16.0;
const LIN_DK: usize = 128;
/// Floats per value head behind the live DeltaNet state of a slot: the updates of up to 3 decoded tokens that the state lacks (DN_TAIL in the kernels)
pub const DN_TAIL: usize = 32 + 3 * 2 * LIN_DK;
/// split-KV decode attention (#31): keys per split, max splits (partial buffer per kv head), fp32 words per partial
pub const DEC_SPLIT_KEYS: usize = 256;
pub const DEC_MAX_SPLITS: usize = 64;
pub const DEC_PART: usize = 258;
// attn_s, attn_dec_part_s and attn_dec_merge_s (ferrix.cu) pick the path and the splits of each row with these numbers
const _: () = assert!(DEC_SPLIT_KEYS == 256 && DEC_MAX_SPLITS == 64);
/// Static shared memory of the simple attention kernel (red[32] + qs[256] floats), on top of its per-key scores.
pub const ATTN_STATIC_SMEM: usize = 1152;
/// Tokens that the KV cache of a model with experts gets memory for at a time: with fewer, the 2 MiB pieces of its parts would not be full.
const KV_STEP: usize = 4096;
/// Tokens behind the last one that have memory too: kernels read keys in tiles of 32, and a step may hold guesses.
const KV_SPARE: usize = 32;
/// Rows of the buffers for prompt calls beside answers, with experts and more than one slot: one of the steps, one for short prompts, the others share memory
/// that the experts have until a prompt needs it.
const SETS: [usize; 5] = [BATCH_MAX, 512, 1024, 2048, 4096];
/// The first set that shares.
const BIG: usize = 2;
/// Steps without a long prompt after which the experts get that memory back.
const CALM: usize = 16;
/// VRAM the KV cache may not take: tuner scratch, split-K workspace and decode graphs are allocated after it.
const VRAM_RESERVE: usize = 256 << 20;
/// Starts to read the model's files, before the card is set up, which takes a while too. With experts the files may not fit in RAM.
/// What is wrong with the model is said by the load itself.
pub(crate) fn read_ahead(dir: &Path) {
    let Ok(st) = Weights::open(dir) else { return };
    if Cfg::load(dir, &st).is_ok_and(|c| c.moe.is_none()) { st.read_ahead(); }
}

/// Notes what the card holds now as the end of the step `part`. The wait returns freed memory of the stream to the pool.
/// shortcut: the driver counts the whole card, so another program on it moves the numbers; sum the slices if that matters.
fn mark(gpu: &Gpu, mem: &mut Vec<(&'static str, usize)>, part: &'static str) -> R {
    gpu.stream.synchronize()?;
    mem.push((part, gpu.vram_used()?));
    Ok(())
}

/// What each step of `marks` added, in MiB, and what `total` MiB holds beyond the last mark (`other`, if anything).
pub fn mem_parts(marks: &[(&'static str, usize)], total: usize) -> Vec<(&'static str, i64)> {
    let mut before = 0;
    let mut parts: Vec<_> = marks.iter().map(|&(part, used)| {
        let used = (used >> 20) as i64;
        (part, used - std::mem::replace(&mut before, used))
    }).collect();
    if total as i64 != before { parts.push(("other", total as i64 - before)); }
    parts
}

/// Refuse a model whose `weights` bytes do not leave VRAM_RESERVE of the `free` bytes, before anything is uploaded.
pub fn check_weights(weights: usize, free: usize) -> Result<(), String> {
    if free >= weights + VRAM_RESERVE { return Ok(()); }
    Err(format!("this model does not fit on this card: its weights need {} MiB, plus {} MiB for working buffers, and {} MiB are free", weights.div_ceil(1 << 20), VRAM_RESERVE >> 20, free >> 20))
}
/// Whether the matrices of the mixers are Q8_0: in a Q8_0 file, and in one whose experts have fewer bits.
pub fn q8_mixers(tensors: &std::collections::BTreeMap<String, crate::weights::TensorInfo>) -> bool { tensors.iter().any(|(n, t)| n.ends_with(".self_attn.q_proj.weight") && t.dtype == Dtype::Q8_0) }
/// Quantized matrices that the kernels read as they are; every other matrix is held as fp16. Q8_0 ones stay what they are on a card with tensor cores (in_a | in_b
/// is so small that fp16 costs nothing). Q4_K, Q5_K and Q6_K ones do unless the mixers are Q8_0 (`q8`): no launch has both kinds (`one_kind`). The lm_head has a
/// launch of its own.
fn keeps_planes(name: &str, dtype: Dtype, n: usize, k: usize, use_tc: bool, q8: bool) -> bool {
    let has_kernel = match dtype {
        // K = 256: the `up` matrices of Qwen4, which have a kernel of their own (hc_up_mix)
        Dtype::Q8_0 => use_tc && n >= 256 && (k == 256 || Q8_KERNELS.iter().any(|v| v.0 * 256 == k)),
        Dtype::Q4K | Dtype::Q5K | Dtype::Q6K => (!q8 || name == HEAD) && (k == 2048 || k == 6144 || use_tc && (k == 256 && dtype == Dtype::Q4K && n >= 256 || QT_KERNELS.iter().any(|v| v.0 * 256 == k))),
        _ => false,
    };
    has_kernel && n % 16 == 0
}
/// The lm_head of a model that has one beside the embedding.
const HEAD: &str = "lm_head.weight";
/// A matrix that is kept quantized also needs an fp16 copy for the CUDA-core prefill kernel; the embedding and the lm_head never go through a prefill GEMM.
fn needs_half(name: &str, use_tc: bool) -> bool { !use_tc && !name.ends_with("embed_tokens.weight") && name != HEAD }
/// What one tensor of the file takes on the card: matrices as fp16 or as their quantized bytes, vectors and the conv filter as fp32.
pub fn card_bytes(name: &str, dtype: Dtype, shape: &[usize], use_tc: bool, q8: bool) -> usize {
    let n = shape.iter().product::<usize>();
    match *shape {
        [rows, k] if keeps_planes(name, dtype, rows, k, use_tc, q8) => dtype.bytes(n) + if needs_half(name, use_tc) { n * 2 } else { 0 },
        _ if name.contains(".mlp.experts.") || name.ends_with(".ngram_embedding.weight") => 0, // those stay in RAM (moe.rs, qwen4.rs)
        [_, _] if dtype == Dtype::F32 => n * 4,
        [_, _] => n * 2,
        _ => n * 4,
    }
}
/// Tokens of context to allocate: `want`, or for None the model's full context cut to what `free` bytes hold with VRAM_RESERVE kept back.
/// `kv_bytes` is the KV cache of one token; `smem_keys` bounds the context where the flash attention kernel is not used.
pub fn pick_ctx(want: Option<usize>, max_pos: usize, kv_bytes: usize, free: usize, smem_keys: usize) -> Result<usize, String> {
    let fit = free.saturating_sub(VRAM_RESERVE) / kv_bytes;
    match want {
        None => Ok(max_pos.min(fit).min(smem_keys)),
        Some(n) if n > max_pos => Err(format!("context {n}: this model supports at most {max_pos} tokens")),
        Some(n) if n > smem_keys => Err(format!("context {n}: without the flash attention kernel this card can score at most {smem_keys} keys (#31)")),
        Some(n) if n > fit => Err(format!("context {n} needs {} MiB of KV cache; {fit} tokens fit in this card's free memory", (n * kv_bytes) >> 20)),
        Some(n) => Ok(n),
    }
}
/// `pick_ctx` for each of `slots` equal contexts (--slots): the free memory is split between them, after the `state` bytes that every slot beside the first
/// takes. A context holds at least one prefill call of `tmax` tokens. One slot is `pick_ctx` as it always was; more that do not fit are refused.
pub fn slot_ctx(want: Option<usize>, max_pos: usize, kv_bytes: usize, free: usize, smem_keys: usize, slots: usize, state: usize, tmax: usize) -> Result<usize, String> {
    if slots == 1 { return Ok(pick_ctx(want, max_pos, kv_bytes, free, smem_keys)?.max(tmax)); }
    let extra = state.saturating_mul(slots - 1);
    let least = extra.saturating_add(slots.saturating_mul(want.unwrap_or(tmax).max(tmax)).saturating_mul(kv_bytes)).saturating_add(VRAM_RESERVE);
    if least > free {
        return Err(format!("--slots {slots} does not fit: with {} tokens of context each they need {} MiB, and {} MiB are free", want.unwrap_or(tmax).max(tmax), least >> 20, free >> 20));
    }
    Ok(pick_ctx(want, max_pos, kv_bytes * slots, free - extra, smem_keys)?.max(tmax))
}
/// Bytes that `heads` DeltaNet value heads move per decoded token: the state is read, and written on every 4th token.
fn dn_token_bytes(heads: usize) -> u64 { (heads * LIN_DK * LIN_DK * 5) as u64 }
/// Split-KV decode: splits for a context of `ctx` keys (one per DEC_SPLIT_KEYS, at most DEC_MAX_SPLITS).
pub fn dec_splits(ctx: usize) -> usize { ctx.div_ceil(DEC_SPLIT_KEYS).min(DEC_MAX_SPLITS) }
/// Floats in the split-KV partial buffer: one {m, l, acc[DEC_PART - 2]} per split and query head.
pub fn dec_part_len(heads: usize) -> usize { heads * DEC_MAX_SPLITS * DEC_PART }
/// dynamic smem of attn_fa: 3 pairs of a K and a V tile of 32 x 264 fp16 values
pub const FA_SMEM: usize = 3 * 2 * 32 * 264 * 2;
/// query rows per attn_fa block (one block per 4 query heads and FA_ROWS positions)
pub const FA_ROWS: usize = 32;

#[derive(Debug, Clone)]
pub struct Cfg {
    pub hidden: usize,
    pub inter: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub vocab: usize,
    pub eps: f32,
    pub rope_theta: f64,
    pub rot_dim: usize,
    pub lin_heads: usize,
    /// DeltaNet key heads (q and k); lin_heads (the value heads) is a whole multiple of it (4B: 2x)
    pub lin_k_heads: usize,
    pub conv_k: usize,
    /// tokens that end the text
    pub eos: Vec<u32>,
    /// longest context the model was trained for (config.json, max_position_embeddings)
    pub max_pos: usize,
    pub linear: Vec<bool>,
    /// format of the weights in the file: "bf16", or for a GGUF its quantization, like "Q4_K_M"
    pub precision: String,
    /// where `layers` start in the model, and how many it has: a card of two holds some of them
    pub from: usize,
    pub of: usize,
    /// a mixture of experts; `inter` is then the shared expert's
    pub moe: Option<moe::Cfg>,
    /// Qwen4, whose residual is four streams (Cfg::width)
    pub q4: Option<qwen4::Cfg>,
    /// this card holds some of the rows of every matrix: the counts above are its own, except `hidden`
    pub share: Option<multi::Share>,
}

impl Cfg {
    fn load(dir: &Path, st: &Weights) -> R<Self> {
        if let Some(m) = &st.meta { return Self::from_gguf(m, st); }
        let v: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
        let t = &v["text_config"];
        let u = |k: &str| t[k].as_u64().ok_or_else(|| format!("config.json: missing {k}"));
        let rp = &t["rope_parameters"];
        let head_dim = u("head_dim")? as usize;
        let c = Cfg {
            hidden: u("hidden_size")? as usize,
            inter: u("intermediate_size")? as usize,
            layers: u("num_hidden_layers")? as usize,
            heads: u("num_attention_heads")? as usize,
            kv_heads: u("num_key_value_heads")? as usize,
            vocab: u("vocab_size")? as usize,
            eps: t["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            rope_theta: rp["rope_theta"].as_f64().ok_or("rope_theta")?,
            rot_dim: (head_dim as f64 * rp["partial_rotary_factor"].as_f64().unwrap_or(1.0)) as usize,
            lin_heads: u("linear_num_value_heads")? as usize,
            lin_k_heads: u("linear_num_key_heads")? as usize,
            conv_k: u("linear_conv_kernel_dim")? as usize,
            eos: vec![u("eos_token_id")? as u32],
            max_pos: u("max_position_embeddings")? as usize,
            linear: t["layer_types"].as_array().ok_or("layer_types")?.iter().map(|x| x == "linear_attention").collect(),
            precision: if st.tensors.values().any(|t| t.dtype == Dtype::Q8_0) { "Q8_0" } else { "bf16" }.into(),
            from: 0,
            of: u("num_hidden_layers")? as usize,
            q4: None,
            moe: None, // shortcut: experts run from a GGUF file only; the layout of a bf16 checkpoint is another one
            share: None,
        };
        c.supported(head_dim, u("linear_key_head_dim")? as usize, u("linear_value_head_dim")? as usize)
    }

    fn from_gguf(m: &crate::gguf::Meta, st: &Weights) -> R<Self> {
        let get = |k: &str| m.get(k).ok_or_else(|| format!("GGUF: missing {k}"));
        let arch = get("general.architecture")?;
        let arch = arch.as_str().filter(|a| ["qwen35", "qwen35moe", "qwen4exp"].contains(a)).ok_or_else(|| format!("GGUF: architecture {arch} is not supported, only qwen35, qwen35moe and qwen4exp"))?;
        let u = |k: &str| -> R<usize> { Ok(get(&format!("{arch}.{k}"))?.as_u64().ok_or_else(|| format!("GGUF: {k} is not a count"))? as usize) };
        let f = |k: &str| -> R<f64> { Ok(get(&format!("{arch}.{k}"))?.as_f64().ok_or_else(|| format!("GGUF: {k} is not a number"))?) };
        let q4 = if arch == "qwen4exp" { Some(qwen4::Cfg::read(m)?) } else { None };
        let moe = if arch != "qwen35" { Some(moe::Cfg { experts: u("expert_count")?, used: u("expert_used_count")?, inter: u("expert_feed_forward_length")? }) } else { None };
        let embed = st.tensors.get("model.language_model.embed_tokens.weight").ok_or("GGUF: no token_embd.weight")?;
        let layers = crate::gguf::layers(m).ok_or("GGUF: missing block_count")? as usize;
        // the converter names <|im_end|> as the end; the base model ends a text with <|endoftext|>
        let end = get("tokenizer.ggml.tokens")?.as_array().and_then(|t| t.iter().position(|t| t == "<|endoftext|>"));
        let eos = get("tokenizer.ggml.eos_token_id")?.as_u64().map(|x| x as u32);
        let c = Cfg {
            hidden: u("embedding_length")?,
            inter: u(if moe.is_some() { "expert_shared_feed_forward_length" } else { "feed_forward_length" })?,
            layers,
            heads: u("attention.head_count")?,
            kv_heads: u("attention.head_count_kv")?,
            vocab: embed.shape[0],
            eps: f("attention.layer_norm_rms_epsilon")? as f32,
            rope_theta: f("rope.freq_base")?,
            rot_dim: u("rope.dimension_count")?,
            lin_heads: u("ssm.time_step_rank")?,
            lin_k_heads: u("ssm.group_count")?,
            conv_k: u("ssm.conv_kernel")?,
            eos: eos.into_iter().chain(end.map(|i| i as u32)).collect(),
            max_pos: u("context_length")?.min(if q4.is_some() { qwen4::most_ctx(u("ssm.time_step_rank")?) } else { usize::MAX }),
            linear: (0..layers).map(|i| st.tensors.contains_key(&format!("model.language_model.layers.{i}.linear_attn.A_log"))).collect(),
            precision: match get("general.file_type")?.as_u64() {
                Some(15) => "Q4_K_M".into(),
                Some(7) => "Q8_0".into(),
                Some(19) => "IQ2_XXS".into(),
                t => return Err(format!("GGUF: file type {t:?} is not supported, only Q4_K_M (15), Q8_0 (7) and IQ2_XXS (19)").into()),
            },
            from: 0,
            of: layers,
            moe,
            q4,
            share: None,
        };
        let lin_dv = u("ssm.inner_size")? / c.lin_heads.max(1);
        c.supported(u("attention.key_length")?, u("ssm.state_size")?, lin_dv)
    }

    fn supported(self, head_dim: usize, lin_dk: usize, lin_dv: usize) -> R<Self> {
        let c = self;
        // Shape family the kernels cover: 4 or a multiple of 4 query heads per KV head, DeltaNet value heads a whole multiple of the key heads (0.8B and 2B: equal; 4B: 2x).
        let ok = head_dim == D_HEAD
            && c.kv_heads > 0 && c.heads % (4 * c.kv_heads) == 0
            && lin_dk == LIN_DK
            && lin_dv == LIN_DK
            && c.lin_k_heads > 0 && c.lin_heads % c.lin_k_heads == 0
            && c.conv_k == 4
            && c.hidden % 256 == 0
            && c.inter % 256 == 0
            && c.layers == c.linear.len();
        if !ok {
            return Err(format!("unsupported model shape for the current kernels: {c:?}").into());
        }
        Ok(c)
    }
    /// Values of a row of the residual.
    pub fn width(&self) -> usize { self.hidden * if self.q4.is_some() { qwen4::STREAMS } else { 1 } }
    fn conv_dim(&self) -> usize { (2 * self.lin_k_heads + self.lin_heads) * LIN_DK }
    /// Values of a K, with the index of Qwen4 behind it, and of a V for `ctx` tokens.
    fn kv_len(&self, ctx: usize) -> [usize; 2] { let n = self.kv_heads * ctx * D_HEAD; [n + if self.q4.is_some() { qwen4::index_len(ctx) } else { 0 }, n] }
    /// Where the `i`-th K of a slot is in its Space. A V lies behind each; both begin with a piece.
    fn kv_at(&self, ctx: usize, i: usize) -> usize { i * self.kv_len(ctx).iter().map(|n| (n * 2).next_multiple_of(PIECE)).sum::<usize>() }
    /// Tokens that get memory when `n` are wanted.
    fn kv_step(&self, n: usize, ctx: usize) -> usize { (n + KV_SPARE).next_multiple_of(KV_STEP).min(ctx) }
    /// The bytes of a slot's Space that the first `n` tokens are in, with `full` pairs of K and V.
    fn kv_parts(&self, ctx: usize, full: usize, n: usize) -> Vec<std::ops::Range<usize>> {
        let (row, mut all) = (D_HEAD * 2, Vec::new());
        for (at, len) in (0..full).flat_map(|i| { let at = self.kv_at(ctx, i); [(at, self.kv_len(ctx)[0]), (at + (self.kv_len(ctx)[0] * 2).next_multiple_of(PIECE), 0)] }) {
            if n == 0 { break; }
            all.extend((0..self.kv_heads).map(|h| at + h * ctx * row..at + (h * ctx + n) * row));
            if self.q4.is_some() && len > 0 {
                let index = at + self.kv_heads * ctx * row;
                all.extend([index..index + qwen4::group_at(n + 4) * 2, index + qwen4::group_at(ctx) * 2..at + len * 2]);
            }
        }
        all
    }
    /// Recurrent states of a slot: one for each recurrent layer, and Qwen4's for the convolution of the n-gram layer.
    fn states(&self) -> usize { self.linear.iter().filter(|x| **x).count() + usize::from(self.q4.is_some()) }
    /// fp16 and fp32 values of the `i`-th of them, without what only decode steps keep there.
    fn state_len(&self, i: usize) -> [usize; 2] {
        if self.q4.is_some() && i + 1 == self.states() { [qwen4::PAST * self.width(), 2] } else { [self.conv_dim() * 3, self.lin_heads * LIN_DK * LIN_DK] }
    }
    /// Where it is in Saved::ram: each has its sum behind it.
    fn state_at(&self, i: usize) -> usize { (0..i).map(|i| self.state_len(i)).map(|[a, b]| a * 2 + b * 4 + 8).sum() }
    /// Bytes of the largest, up to where another one can begin: the kernels read 16 bytes at a time.
    fn state_most(&self) -> usize { [0, self.states() - 1].map(|i| self.state_at(i + 1) - self.state_at(i)).into_iter().max().unwrap_or(0).next_multiple_of(256) }
    /// Groups of 4 query heads, which the attention kernels take per block, and how many of them share a KV head.
    fn head_groups(&self) -> (i32, i32) { ((self.heads / 4) as i32, (self.heads / (4 * self.kv_heads)) as i32) }
    /// The model with only these of its layers.
    fn part(&self, r: std::ops::Range<usize>) -> Self { Self { layers: r.len(), linear: self.linear[r.clone()].to_vec(), from: r.start, ..self.clone() } }
}

/// The layer that a tensor of the text model belongs to; None: the embedding table or the final norm.
fn layer_of(name: &str) -> Option<usize> { name.split_once(".layers.")?.1.split('.').next()?.parse().ok() }

/// How the names of the kernels start whose times the tuner compares, one by one or as whole prompt calls (autotune_calls).
const TUNED: [&str; 14] = ["tc_", "dual_", "tq_", "dq_", "iq_", "gemm", "gemv", "gv", "lm_head", "q_", "q8_", "qt_", "dn_", "attn"];

/// Name and code of those kernels in a cubin, an ELF file with a section `.text.<name>` for each kernel (issue #124). All of the file if it is none.
pub fn tuned_code(cubin: &[u8]) -> Vec<(&[u8], &[u8])> {
    let int = |at: usize, n: usize| cubin.get(at..at + n).map(|b| b.iter().rev().fold(0, |v, &x| v << 8 | x as usize));
    let sections = || -> Option<Vec<(&[u8], &[u8])>> {
        if !cubin.starts_with(b"\x7fELF\x02\x01") { return None; }
        let (table, each, n, names) = (int(0x28, 8)?, int(0x3a, 2)?, int(0x3c, 2)?, int(0x3e, 2)?);
        let names = int(table + names * each + 0x18, 8)?;
        let mut all = Vec::new();
        for at in (0..n).map(|i| table + i * each) {
            let name = cubin.get(names + int(at, 4)?..)?;
            let name = &name[..name.iter().position(|&b| b == 0)?];
            let Some(name) = name.strip_prefix(b".text.") else { continue };
            let start = int(at + 0x18, 8)?;
            if TUNED.iter().any(|t| name.starts_with(t.as_bytes())) { all.push((name, cubin.get(start..start + int(at + 0x20, 8)?)?)); }
        }
        // in an order that does not depend on the other kernels
        all.sort_unstable();
        Some(all)
    };
    sections().filter(|s| !s.is_empty()).unwrap_or_else(|| vec![(b"", cubin)])
}

/// Where Ferrix keeps what it learned about a card or a model.
fn cache_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("FERRIX_CACHE_DIR").map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("LOCALAPPDATA").map(|d| std::path::PathBuf::from(d).join("ferrix")))
        .or_else(|| std::env::var_os("XDG_CACHE_HOME").map(|d| std::path::PathBuf::from(d).join("ferrix")))
        .or_else(|| std::env::var_os("HOME").map(|d| std::path::PathBuf::from(d).join(".cache").join("ferrix")))
}

/// The file with the use of the experts of these layers (moe::Shared::keep_use), whatever the card. By the path of the model: one with other weights and the
/// same shape uses other experts.
fn use_path(st: &Weights, layers: &std::ops::Range<usize>) -> Option<std::path::PathBuf> {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let (path, _) = st.place(&format!("model.language_model.layers.{}.mlp.experts.gate_proj.weight", layers.start))?;
    std::path::absolute(path).ok()?.hash(&mut h);
    Some(cache_dir()?.join("experts").join(format!("{}-{}-{:016x}.json", layers.start, layers.end, h.finish())))
}

/// Tuning cache file for this GPU, this model and this kernel build (issues #36, #24). FERRIX_CACHE_DIR overrides the folder.
/// The key is GPU name, SM count, compute capability, the model's shape and a hash of the kernels that the tuner times (`tuned_code`), so a new card,
/// a new model or a change of one of those gets its own table and re-tunes automatically.
fn tune_cache_path(info: &crate::gpu::GpuInfo, cfg: &Cfg, cap: usize) -> Option<std::path::PathBuf> {
    use std::hash::{Hash, Hasher};
    let base = cache_dir()?;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for (arch, bytes) in crate::gpu::CUBINS { arch.hash(&mut h); tuned_code(bytes).hash(&mut h); }
    // bucket and split-K rules pick the table layout: a change must re-tune, never replay a stale table
    TUNE_BUCKETS.hash(&mut h); SCAN_BUCKETS.hash(&mut h); TUNE_RULES.hash(&mut h); cap.hash(&mut h);
    cfg.hidden.hash(&mut h); cfg.inter.hash(&mut h); cfg.layers.hash(&mut h); cfg.heads.hash(&mut h); cfg.kv_heads.hash(&mut h);
    cfg.precision.hash(&mut h); cfg.vocab.hash(&mut h); cfg.lin_k_heads.hash(&mut h); cfg.lin_heads.hash(&mut h); cfg.conv_k.hash(&mut h); cfg.rot_dim.hash(&mut h); cfg.linear.hash(&mut h);
    if cfg.from > 0 { cfg.from.hash(&mut h); }
    if let Some(m) = &cfg.moe { m.hash(&mut h); }
    if let Some(q) = &cfg.q4 { q.hash(&mut h); }
    if let Some(s) = &cfg.share { s.rows().hash(&mut h); }
    let model = format!("h{}-i{}-l{}-q{}kv{}-lk{}lv{}", cfg.hidden, cfg.inter, cfg.layers, cfg.heads, cfg.kv_heads, cfg.lin_k_heads, cfg.lin_heads);
    let name: String = info.name.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    Some(base.join("tune").join(format!("{name}-{}sm-cc{}{}-{model}-{:016x}.json", info.sms, info.cc.0, info.cc.1, h.finish())))
}

/// Fingerprint stored in a tuning cache file's first row (issue #36 guard), if present.
fn cache_fingerprint(p: &Path) -> Option<String> { cache_field(p, "fingerprint") }

/// A string field of a tuning cache file's first row (the prefill "fingerprint", the "decode_fingerprint").
fn cache_field(p: &Path, key: &str) -> Option<String> {
    let text = std::fs::read_to_string(p).ok()?;
    serde_json::from_str::<Value>(text.lines().next()?).ok()?[key].as_str().map(String::from)
}

/// Timed repeats per candidate in the tuners; the median of these is compared, candidates interleaved so clock drift hits all alike.
const TUNE_REPS: usize = 7;
/// A candidate replaces the default only if its median is at least 2% faster: run-to-run noise on one shape is about that size.
const TUNE_MARGIN: f64 = 0.02;
/// A tile whose first two times are both over this multiple of the fastest one is not timed again.
const TUNE_DROP: f64 = 1.25;

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// Index of the fastest median, unless the default (an index into `meds`) is within TUNE_MARGIN of it: then the default stays.
fn pick_stable(meds: &[f64], default: Option<usize>) -> usize {
    let best = (0..meds.len()).min_by(|&x, &y| meds[x].total_cmp(&meds[y])).unwrap();
    match default { Some(d) if d != best && meds[best] >= meds[d] * (1.0 - TUNE_MARGIN) => d, _ => best }
}

/// Weight matrix [n, k] on the device: row-major fp16 (converted once from the model's bf16), or the quantized values of a GGUF file.
pub struct W {
    /// fp16 rows, or the planes of a quantized matrix (`to_planes` in ferrix.cu)
    pub buf: CudaSlice<u8>,
    pub n: usize,
    pub k: usize,
    /// type of `buf`
    dtype: Dtype,
    /// fp16 copy of a quantized matrix for prefill on a card without tensor cores: the `gemm` kernel there reads fp16 only
    half: Option<CudaSlice<u8>>,
    /// `buf` is part of another matrix, which frees it
    lent: bool,
}

impl Drop for W {
    fn drop(&mut self) { if self.lent { give_back(&mut self.buf); } }
}

/// Values `r` of `all`, for an owner that must not free them (give_back).
///
/// # Safety
/// `all` must stay where it is until the last use.
unsafe fn lend<T>(all: &CudaSlice<T>, r: std::ops::Range<usize>) -> CudaSlice<T> {
    assert!(r.end <= all.len());
    let s = all.stream().clone();
    let at = all.device_ptr(&s).0 + (r.start * std::mem::size_of::<T>()) as u64;
    unsafe { s.upgrade_device_ptr::<T>(at, r.len()) }
}

/// Part of another slice for a while (`lend`).
struct Lent<T>(CudaSlice<T>);

impl<T> Drop for Lent<T> {
    fn drop(&mut self) { give_back(&mut self.0); }
}

/// Let go of memory that belongs to another slice, without freeing it.
fn give_back<T>(lent: &mut CudaSlice<T>) {
    if let Ok(none) = lent.stream().clone().null::<T>() { let _ = std::mem::replace(lent, none).leak(); }
}

impl W {
    /// `bytes` of the file on the card. `planes`: kept quantized, which the whole matrix decides, and with `half` in fp16 as well.
    fn load(gpu: &Gpu, name: &str, dtype: Dtype, bytes: &[u8], (n, k): (usize, usize), planes: bool, half: bool) -> R<W> {
        if planes && n % 16 != 0 { return Err(format!("{name}: {n} rows on one card, the quantized kernels take multiples of 16").into()); }
        let (s, mut raw, len, blocks) = (&gpu.stream, gpu.upload_verified(name, bytes)?, (n * k) as i64, div_ceil(n * k, 256).min(4096));
        if matches!(dtype, Dtype::Iq2Xxs | Dtype::Iq2Xs | Dtype::Iq2S | Dtype::Iq3Xxs) { return Err(format!("{name}: {dtype:?} is supported in experts only").into()); }
        if matches!(dtype, Dtype::Bf16 | Dtype::F16) {
            if dtype == Dtype::Bf16 { let to_half = gpu.func("to_half")?; launch!(gpu, to_half, (blocks, 1), 256, 0; &mut raw, &len)?; }
            return Ok(W { buf: raw, n, k, dtype: Dtype::F16, half: None, lent: false });
        }
        let ty = dtype.ggml();
        // shortcut: without tensor cores the kernels for Q4_K, Q5_K and Q6_K cover K = 2048 and 6144 (the 2B), and other widths become fp16; extend q_gemv for
        // them if such a card has to hold one of the other models
        let half = if planes && !half { None } else {
            let (mut half, unpack) = (s.alloc_zeros::<u8>(n * k * 2)?, gpu.func("unpack")?);
            launch!(gpu, unpack, (blocks, 1), 256, 0; &raw, &mut half, &len, &ty)?;
            Some(half)
        };
        if !planes { return Ok(W { buf: half.unwrap(), n, k, dtype: Dtype::F16, half: None, lent: false }); }
        let (mut buf, ni, si, to_planes) = (s.alloc_zeros::<u8>(bytes.len())?, n as i32, (k / 256) as i32, gpu.func("to_planes")?);
        launch!(gpu, to_planes, (div_ceil(n * k / 256, 256).min(4096), 1), 256, 0; &raw, &mut buf, &ni, &si, &ty)?;
        Ok(W { buf, n, k, dtype, half, lent: false })
    }

    /// Rows `r` of a matrix, which must live longer. None: they do not lie in one piece.
    fn rows(&self, r: std::ops::Range<usize>) -> Option<W> {
        let bytes = if self.half.is_some() { return None } else if r == (0..self.n) { 0..self.buf.len() } else if self.quantized() { return None } else { r.start * self.k * 2..r.end * self.k * 2 };
        // SAFETY: the matrix lives longer
        Some(W { buf: unsafe { lend(&self.buf, bytes) }, n: r.len(), k: self.k, dtype: self.dtype, half: None, lent: true })
    }
    fn quantized(&self) -> bool { self.dtype != Dtype::F16 }
    /// The decode kernels for Q8_0 take it as the first of several matrices.
    fn as_q8(&self) -> bool { matches!(self.dtype, Dtype::Q8_0 | Dtype::F16) }
    /// Q4_K, Q5_K or Q6_K with a kernel for one request alone (Q_KERNELS)
    fn by_row(&self) -> bool { !self.as_q8() && matches!(self.k, 2048 | 6144) }
    /// gate and up of a type and shape that one kernel runs with SwiGLU
    fn swiglu_q(&self, up: &W) -> bool {
        let has_kernel = match self.dtype { Dtype::Q4K => QT_KERNELS.iter().any(|v| v.0 * 256 == self.k && v.2 > 0), Dtype::Q8_0 => Q8_KERNELS.iter().any(|v| v.0 * 256 == self.k && v.2), _ => false };
        has_kernel && (up.dtype, up.n, up.k) == (self.dtype, self.n, self.k)
    }
    fn fp16(&self) -> &CudaSlice<u8> { self.half.as_ref().unwrap_or(&self.buf) }
    fn bytes(&self) -> usize { self.dtype.bytes(self.n * self.k) }
    /// the type as QTile::kernel counts it
    fn q_index(&self) -> usize { match self.dtype { Dtype::Q5K => 1, Dtype::Q6K => 2, Dtype::Q8_0 => 3, _ => 0 } }
}

enum Mixer {
    Linear { qkv: W, z: W, ab: W, conv_w: CudaSlice<f32>, a_log: CudaSlice<f32>, dt_bias: CudaSlice<f32>, norm_w: CudaSlice<f32>, out: W },
    Attn { q: W, k: W, v: W, o: W, q_norm: CudaSlice<f32>, k_norm: CudaSlice<f32>, index: Option<qwen4::Index> },
}

struct Layer {
    in_norm: CudaSlice<f32>,
    post_norm: CudaSlice<f32>,
    gate: W,
    up: W,
    down: W,
    /// the router of a layer with experts; gate, up and down are then the shared expert's
    route: Option<moe::Route>,
    mixer: Mixer,
    /// Qwen4: in front of the mixer and of the experts; in_norm and post_norm are then the norms of these
    hc: Option<[qwen4::Hc; 2]>,
    /// of the layer that guesses: the tokens that its K and V hold, the last ones of a text (draft.rs). None: Core::max_ctx
    cells: Option<usize>,
}

enum LState {
    /// `s`: the state [heads][128][128], then the tail [heads][DN_TAIL]. Qwen4 has one more behind those of the layers, for the convolution of the n-gram layer
    Lin { conv: CudaSlice<u16>, s: CudaSlice<f32> },
    /// `k`: behind the keys what the index of Qwen4 has (qwen4::index_len)
    Attn { k: CudaSlice<u16>, v: CudaSlice<u16> },
}

struct Kern {
    add_row: CudaFunction, embed: CudaFunction, rmsnorm: CudaFunction, add_rms: CudaFunction, rope: CudaFunction, kv_store: CudaFunction, attn: CudaFunction,
    attn_dec_part: CudaFunction, attn_dec_merge: CudaFunction, rope_at: CudaFunction,
    sigmoid_gate: CudaFunction, attn_fa: CudaFunction, swiglu: CudaFunction, add: CudaFunction, gemm: CudaFunction,
    dn_scan_keep: CudaFunction, count_diff: CudaFunction, conv_silu: CudaFunction, conv_state: CudaFunction, conv_step: CudaFunction, deltanet: CudaFunction, deltanet_1: CudaFunction,
    /// tensor-core GEMM tile variants (index = position in TC_VARIANTS; None if it does not fit this GPU)
    tcv: Vec<Option<CudaFunction>>,
    /// fused gate+up+SwiGLU variants (index = position in DUAL_VARIANTS; None if it does not fit this GPU)
    dual: Vec<Option<CudaFunction>>,
    reduce: CudaFunction,
    /// decode GEMV variants, index = position in GEMV_VARIANTS (0 = shared-memory reference kernel `gemv`)
    gemv_v: Vec<CudaFunction>,
    /// decode gate + up + SwiGLU kernels by K / 256 (kernels `gvs_*`)
    gvs: Vec<(usize, CudaFunction)>,
    /// prefill tiles for quantized matrices (Gpu::load_q_tiles), index = position in Q_TILES, then QTile::kernel; None if it does not fit this GPU
    qt: Vec<[Option<CudaFunction>; 7]>,
    /// decode kernels for quantized matrices, index = position in Q_KERNELS: q_gemv (K = 2048), q_gemv3 (K = 6144), q_swiglu
    q: Vec<[CudaFunction; 3]>,
    /// the same for Q8_0, index = position in Q8_KERNELS: one to three matrices, and gate and up with SwiGLU
    q8: Vec<(CudaFunction, Option<CudaFunction>)>,
    /// and for the other types and more than one request, index = position in QT_KERNELS
    qs: Vec<(CudaFunction, Option<CudaFunction>)>,
    embed_q: CudaFunction,
    embed_rows: CudaFunction,
    dn_prep: CudaFunction, dn_conv_prep: CudaFunction, dn_chunk: CudaFunction, scan: Vec<CudaFunction>, gated_rmsnorm: CudaFunction, heads_to_file: CudaFunction, argmax: CudaFunction, gemv_f: Vec<CudaFunction>, rmsnorm_f: CudaFunction, split_cols: CudaFunction,
    word_sum: CudaFunction,
}

struct Bufs {
    /// [tmax][3], the positions of the tokens of a call with pictures (vision::Turn)
    turn: CudaSlice<i32>,
    tok: CudaSlice<i32>, h: CudaSlice<f32>, xn: CudaSlice<u16>, tmp: CudaSlice<u16>,
    qkv: CudaSlice<u16>, conv: CudaSlice<u16>, z: CudaSlice<u16>, a: CudaSlice<u16>, bb: CudaSlice<u16>,
    dn: CudaSlice<u16>, gn: CudaSlice<u16>,
    qg: CudaSlice<u16>, q: CudaSlice<u16>, kp: CudaSlice<u16>, vp: CudaSlice<u16>, att: CudaSlice<u16>, att2: CudaSlice<u16>,
    mg: CudaSlice<u16>, mu: CudaSlice<u16>, ma: CudaSlice<u16>,
    /// prefill only: in_a | in_b in one GEMM output [T][2 * lh], split into a and bb after it
    ab: CudaSlice<u16>,
    // chunked DeltaNet scratch (fp32): q, k, v, u, w [H][tmax][128]; g, beta, cum [H][tmax]; Aq [H][chunks][64][64]; clast [H][chunks]
    dq: CudaSlice<f32>, dk: CudaSlice<f32>, dv: CudaSlice<f32>, du: CudaSlice<f32>, dw: CudaSlice<f32>,
    dg: CudaSlice<f32>, dbeta: CudaSlice<f32>, dcum: CudaSlice<f32>, daq: CudaSlice<f32>, dcl: CudaSlice<f32>,
    last: CudaSlice<u16>, last_n: CudaSlice<u16>, logits: CudaSlice<f32>, next: CudaSlice<i32>,
    /// on a card with a share of the rows: the activations of both cards (Core::whole)
    all: CudaSlice<u16>,
    /// Qwen4: a row of qwen4::LOW values per token, how much each stream takes of the output of the block that runs
    lo: CudaSlice<u16>,
    /// `qg`, `q`, `att` and `att2` of full attention are parts of `dv`, `du` and `daq`, which only the DeltaNet and the experts write
    shared: bool,
    /// `logits` and `next` are those of another set; or all of it lies in a Space
    guest: bool,
    placed: bool,
}

impl Drop for Bufs {
    fn drop(&mut self) {
        if self.shared { for b in [&mut self.qg, &mut self.q, &mut self.att, &mut self.att2] { give_back(b); } }
        if self.guest { give_back(&mut self.logits); give_back(&mut self.next); }
        if !self.placed { return; }
        give_back(&mut self.tok);
        give_back(&mut self.turn);
        for b in [&mut self.xn, &mut self.tmp, &mut self.qkv, &mut self.conv, &mut self.z, &mut self.a, &mut self.bb, &mut self.dn, &mut self.gn, &mut self.kp, &mut self.vp, &mut self.mg, &mut self.mu, &mut self.ma,
            &mut self.ab, &mut self.last, &mut self.last_n, &mut self.all, &mut self.lo] { give_back(b); }
        for b in [&mut self.h, &mut self.dq, &mut self.dk, &mut self.dv, &mut self.du, &mut self.dw, &mut self.dg, &mut self.dbeta, &mut self.dcum, &mut self.daq, &mut self.dcl] { give_back(b); }
    }
}

/// `n` zeros, or with `from` the next `n` values of a Space, whose first byte and next free one these are.
fn zeros<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(s: &std::sync::Arc<cudarc::driver::CudaStream>, from: Option<(u64, &Cell<usize>)>, n: usize) -> R<CudaSlice<T>> {
    let Some((at, next)) = from else { return Ok(s.alloc_zeros(n)?) };
    let here = next.get();
    next.set((here + n * std::mem::size_of::<T>()).next_multiple_of(4096));
    // SAFETY: the addresses are reserved; Engine::take_set gets memory for them before a kernel sees them, and Drop for Bufs does not free them
    Ok(unsafe { s.upgrade_device_ptr(at + here as u64, n) })
}

pub struct Core {
    pub gpu: Gpu,
    k: Kern,
    pub prof: Prof,
    pub cfg: Cfg,
    /// out_proj has its columns in the order of the file (`file_heads`)
    file_heads: bool,
    /// without values if `words` has them
    embed: W,
    /// the embedding table in RAM
    words: Option<embed::Embed>,
    /// the lm_head where it is not the embedding, or the rows of it on a card with a share of them; None: `embed`
    table: Option<W>,
    /// the experts of a mixture of experts and the CPU threads that run them
    moe: Option<moe::Moe>,
    q4: Option<qwen4::Parts>,
    /// steps have guesses
    drafts: Option<draft::Kernels>,
    /// the way to the card with the other rows
    trade: Option<multi::Trade>,
    final_norm: CudaSlice<f32>,
    inv_freq: CudaSlice<f32>,
    layers: Vec<Layer>,
    pub max_ctx: usize,
    /// most tokens of a prefill call here: call_cap, halved while the buffers would leave no room for the model's full context. The kernels are tuned
    /// up to this
    pub cap: usize,
    /// capacity of the prefill buffers: `cap`, or more when --chunk asks for longer calls. Those run the kernels picked for `cap`
    pub tmax: usize,
    /// tokens that a DeltaNet layer takes at a time: with experts at most TMAX, because its buffers take the place of experts
    tdn: usize,
    /// with experts the saved states lie in RAM: two of them on the card, on their way there or back
    stage: Option<CudaSlice<u8>>,
    /// prefill GEMM variant: tensor-core mma (sm_80+ cubin only) or the fp32 CUDA-core fallback
    pub use_tc: bool,
    /// prefill DeltaNet: chunked parallel kernels (t > 1) or the sequential recurrent kernel for every t
    pub use_chunked: bool,
    /// prefill attention: tensor-core flash kernel (t >= 16, sm_80+) or the simple one-block-per-token kernel
    pub use_fa: bool,
    /// split-K partial-sum workspace shared by every tuned GEMM (SPLITK_WS_FLOATS floats)
    ws: RefCell<CudaSlice<f32>>,
    dec_partials: RefCell<CudaSlice<f32>>,
    /// autotuned tile choice per (N, K, M bucket) -> index into TC_VARIANTS; unlisted shapes use variant 0
    pub tune: HashMap<(usize, usize, usize), usize>,
    /// the same for quantized matrices: (`q_label`, M bucket) -> index into Q_TILES; unlisted = the first tile that fits
    pub q_tune: HashMap<(String, usize), usize>,
    pub tune_log: Vec<(String, String)>,
    /// autotuned dn_scan slicing per prompt-length bucket (index into SCAN_VARIANTS; unlisted = 0)
    pub scan_pick: HashMap<usize, usize>,
    /// autotuned decode GEMV kernel per (N, K) (index into GEMV_VARIANTS; unlisted = 0)
    pub gemv_pick: HashMap<(usize, usize), usize>,
    /// autotuned kernel per decode launch of quantized matrices (`q_label` -> index into Q_VARIANTS; unlisted = 0)
    pub q_pick: HashMap<String, usize>,
    /// more than one slot, or guesses: QT_KERNELS take the place of Q_KERNELS, for one request too
    batched: bool,
    /// autotuned gate+up+SwiGLU path per prompt-length bucket: Some(index into DUAL_VARIANTS) for the fused tile, None for the
    /// unfused kernels; unlisted buckets use DUAL_DEFAULT
    pub dual_pick: HashMap<usize, Option<usize>>,
    pub gemv_detail: Vec<GemvRec>,
    /// GB/s at which the tuner's decode GEMV reads the largest matrix (lm_head, far larger than any L2); 0 when not timed
    pub read_gbs: f64,
    pub scan_detail: Vec<ScanRec>,
    pub tune_detail: Vec<TuneRec>,
    pub tune_ms: f64,
    /// bytes of weights touched once per decoded token (all layer matrices + lm_head)
    pub weight_bytes: u64,
    /// prefill chunk pinned by --chunk, or the longest call for a model with experts
    pin: Option<usize>,
    /// measured prefill calls, every multiple of CHUNK_STEP up to `cap`; empty until tuned
    pub calls: Vec<CallRec>,
    /// VRAM in use on the card after each step of the load, for `bench` (`mark`)
    pub mem: Vec<(&'static str, usize)>,
    /// `--control-vector`: a direction per layer of this card (steer.rs); empty without
    steer: Vec<Option<CudaSlice<f32>>>,
}

/// One autotune decision: the shape, every candidate's time, and the winner (also written to results/autotune.jsonl).
/// `launch` is the label of quantized matrices (`q_label`).
#[derive(Clone, Debug)]
pub struct TuneRec {
    pub launch: Option<String>,
    pub n: usize,
    pub k: usize,
    pub bucket: usize,
    pub cands: Vec<(&'static str, f64)>,
    pub chosen: &'static str,
    pub chosen_tflops: f64,
    pub fell_back: bool,
}

/// One decode-GEMV autotune decision: matrix shape, microseconds per call of every candidate (weights rotated to defeat L2), winner.
/// `launch` is the label of a launch of quantized matrices (`q_label`); `n` is then the sum of their rows.
#[derive(Clone, Debug)]
pub struct GemvRec {
    pub launch: Option<String>,
    pub n: usize,
    pub k: usize,
    pub instances: usize,
    pub cands: Vec<(&'static str, f64)>,
    pub chosen: &'static str,
    pub gb_s: f64,
}

/// One dn_scan autotune decision (prompt-length bucket, every candidate's time, the winner).
#[derive(Clone, Debug)]
pub struct ScanRec {
    pub bucket: usize,
    pub cands: Vec<(&'static str, f64)>,
    pub chosen: &'static str,
    pub fell_back: bool,
}

/// The GPU state of one conversation; nothing in it belongs to the model. `--slots` of them.
struct Slot {
    /// the live DeltaNet and conv states, and the KV cache: the slot's KV range is all of the context
    st: Vec<LState>,
    /// decode-token graphs (they hold this slot's buffer addresses), [context <= DEC_SPLIT_KEYS (plain attention), longer (split-KV attention)]; captured on first use
    graphs: [Option<DecodeGraph>; 2],
    /// the prompt tokens whose KV entries are those a prefill of them wrote (Engine::prefill_session)
    held: Vec<u32>,
    /// the pictures of its text, and what the position of a token behind them has beside its place in the text
    pics: Vec<vision::Placed>,
    shift: i32,
    /// Qwen4: all tokens up to the last one, for the n-grams of the next
    log: Vec<u32>,
    saved: Vec<Saved>,
    /// a token was decoded since the last reset or restore: the live states may lack updates that only the decode kernels know of
    ahead: bool,
    /// with a decoder of its own (multi::Decoder): how many of the KV entries it has, and whether it has the live states
    given: usize,
    live: bool,
    /// with experts: where the KV cache is, and for how many tokens of it there is memory
    kv: Option<Space>,
    backed: usize,
    /// since when nobody uses the slot; and what it holds of the KV cache, with its sums, if that is in RAM (park.rs)
    idle: Option<Instant>,
    away: Option<(Vec<HostMem>, Vec<u64>)>,
}

/// The DeltaNet and conv states after the first `pos` held tokens (0: empty). Only prefill makes them: the decode kernels give other bits.
/// With experts, for which the card has too little memory anyway, they are in `ram`: for each layer the two states and the `word_sum` that the card made of them.
struct Saved { pos: usize, st: Vec<(CudaSlice<u16>, CudaSlice<f32>)>, ram: Option<HostMem> }

impl Slot {
    /// The KV entries from `pos` on are about to be written: what was held from there is gone.
    fn cut(&mut self, pos: usize) {
        self.given = self.given.min(pos);
        self.held.truncate(pos);
        for s in &mut self.saved { if s.pos > pos { s.pos = 0; } }
    }
}

/// Room for the saved states of one slot.
fn saves(gpu: &Gpu, cfg: &Cfg) -> R<Vec<Saved>> {
    let s = &gpu.stream;
    (0..SAVED_STATES).map(|_| -> R<Saved> {
        if cfg.moe.is_some() { return Ok(Saved { pos: 0, st: Vec::new(), ram: None }); }
        let lin = cfg.linear.iter().filter(|x| **x);
        let mut st = lin.map(|_| -> R<_> { Ok((s.alloc_zeros::<u16>(cfg.conv_dim() * 3)?, s.alloc_zeros::<f32>(cfg.lin_heads * LIN_DK * LIN_DK)?)) }).collect::<R<Vec<_>>>()?;
        Ok(Saved { pos: 0, st, ram: None })
    }).collect()
}

/// What a prompt call reads of one prompt: `t` tokens from `pos0` on, in the rows of the call from `row` on.
#[derive(Clone)]
struct Seg {
    slot: usize,
    row: usize,
    t: usize,
    pos0: usize,
    turn: vision::Turn,
    /// (tokens of the part in front of the state, saved state that takes it); at most two (Engine::next_end)
    at: Vec<(usize, usize)>,
}

/// A prompt call on its way through the layers (Engine::forward_launches).
#[derive(Clone)]
struct Call {
    segs: Vec<Seg>,
    t: usize,
    /// the prompts end here
    logits: bool,
    /// the next layer, and how many recurrent ones are in front of it
    layer: usize,
    lin: usize,
    /// it goes no further than to this layer now
    stop: usize,
    /// its buffers (SETS)
    set: usize,
    /// for Bufs::turn, and the pictures in it
    turns: Option<std::sync::Arc<Vec<i32>>>,
    shown: Vec<vision::Shown>,
    took: std::time::Duration,
}

/// A Seg with what one layer needs: the state of its slot, and the saved ones.
/// `pos0`: the place of its first token among the keys, which the layer that guesses counts from the first one that it has.
struct Of<'a> { row: usize, t: usize, pos0: usize, turn: vision::Turn, st: &'a mut LState, at: Vec<(usize, usize)>, saved: &'a mut [Saved] }

impl Call {
    /// The parts of the call in state `li` of their slots.
    fn parts<'a>(&self, slots: &'a mut [Slot], li: usize) -> Vec<Of<'a>> {
        slots.iter_mut().enumerate().filter_map(|(i, s)| {
            let g = self.segs.iter().find(|g| g.slot == i)?;
            Some(Of { row: g.row, t: g.t, pos0: g.pos0, turn: g.turn, st: &mut s.st[li], at: g.at.clone(), saved: &mut s.saved })
        }).collect()
    }
}

/// Rows of the largest batched kernel: more requests than this decode in groups.
pub const BATCH_MAX: usize = 8;

/// One request's next decode token: `tok` at position `pos` of slot `slot`; with `sampling`, its settings and the position of the drawn token in the answer.
#[derive(Clone, Copy)]
pub struct Lane { pub slot: usize, pub tok: u32, pub pos: usize, pub sampling: Option<(Sampling, u64)> }

/// A prompt on its way into a slot (Engine::read_begin, read_call).
pub struct Reading {
    /// tokens taken from what the slot held
    pub reused: usize,
    at: usize,
    /// where the calls that are left end
    ends: std::collections::VecDeque<usize>,
    /// (position, saved state that takes it)
    snaps: Vec<(usize, usize)>,
}

impl Reading {
    /// Tokens of the prompt in the slot.
    pub fn at(&self) -> usize { self.at }
    /// Where the next call ends, if it takes at most `most` tokens.
    fn next_end(&self, most: Option<usize>) -> usize {
        let Some(&planned) = self.ends.front() else { return self.at };
        let end = most.map_or(planned, |n| chunk_end(self.at, planned, n));
        // a call saves two states at most
        let inside: Vec<usize> = self.saves().filter(|&p| p <= end).collect();
        if inside.len() > 2 { inside[1] } else { end }
    }
    /// All of the prompt is read.
    pub fn done(&self) -> bool { self.ends.is_empty() }
    /// Where the calls that are left save states, ascending.
    pub fn saves(&self) -> impl Iterator<Item = usize> + '_ { self.snaps.iter().map(|s| s.0).filter(|&p| p > self.at) }
}

/// A prompt in a prefill call (Engine::read_call).
pub struct Prompt<'a> { pub slot: usize, pub toks: &'a [u32], pub r: &'a mut Reading }

/// Buffers for calls of up to `rows` tokens. None: they are in use (Engine::b). `bytes` of Engine::big, or 0: they have memory of their own.
struct Set { rows: usize, b: Option<Bufs>, bytes: usize }

/// What a decode step of several requests needs beside the engine's buffers (--slots above 1). Qwen4 decodes one request this way too, with its results where a
/// prompt leaves them (Bufs).
struct Batch {
    /// per layer, the device address of each slot's (conv state, DeltaNet state) or (K, V), in slot order
    tabs: Vec<(CudaSlice<u64>, CudaSlice<u64>)>,
    /// batched GEMV by rows - 2: [fp16 out, fp32 out, gate and up with SwiGLU]
    gemv: Vec<[CudaFunction; 3]>,
    rope: CudaFunction, kv_store: CudaFunction, attn: CudaFunction, dec_part: CudaFunction, dec_merge: CudaFunction, conv_step: CudaFunction, deltanet: CudaFunction,
    last_n: CudaSlice<u16>, logits: CudaSlice<f32>, next: CudaSlice<i32>, part: CudaSlice<f32>,
    /// Slot::shift by slot
    shift: CudaSlice<i32>,
    /// one graph per number of rows, rows - 1; captured on first use
    graphs: [Option<DecodeGraph>; BATCH_MAX],
}

pub struct Engine {
    pub core: Core,
    b: Bufs,
    /// with experts and more than one slot: the buffers by size (SETS), and which of them `b` is. A prompt call can then stop between two layers and let others by
    sets: Vec<Set>,
    set: usize,
    /// the memory of the large ones
    big: Option<Space>,
    /// calls that have stopped
    open: Vec<Call>,
    /// there is memory that the experts could have, and the steps since then
    loose: bool,
    calm: usize,
    /// where the prompts of the last call end, if there were several
    row_ends: Vec<usize>,
    slots: Vec<Slot>,
    /// None with one slot, unless steps have guesses
    batch: Option<Batch>,
    /// the layer that guesses the next token
    draft: Option<draft::Draft>,
    /// count of 32-bit words in which a restored state differs from the saved one (count_diff)
    diff: CudaSlice<i32>,
    use_graph: bool,
    /// built at the first sampled token: greedy allocates and launches nothing for it
    sampler: Option<Sampler>,
    editor: Option<Editor>,
    /// the layers before these run on another card, which leaves their output in `b.h`
    fed: bool,
    /// the embedding rows of a prompt that came as vectors (`give_rows`); empty: a prompt of tokens
    given: Vec<f32>,
    /// the card with the layers after these, or with the other rows of the same ones
    next: Option<Box<multi::Next>>,
    /// with rows on two cards: the logits of both, made when one is sampled (gather_logits)
    all_logits: Option<CudaSlice<f32>>,
    /// the layers, counted in the model, whose KV cache is part of another engine's
    lent: std::ops::Range<usize>,
    /// what decodes instead of this engine, which then only reads prompts
    decoder: Option<Box<multi::Decoder>>,
    /// where a decoder has the layer that guesses: the slot of the prompt that ended last, its length, the tokens of its last call and the last ones of those. Their
    /// hidden states are still in `b.h` of the card that ended it
    tail: Option<(usize, usize, usize, Vec<u32>)>,
    /// chats that lost their slot
    park: park::Park,
    /// chats in files, if somebody wants that
    shelf: Option<shelf::Shelf>,
    /// reads pictures
    tower: Option<vision::Tower>,
    /// looks after the weights in RAM
    _watch: Option<Watch>,
}

impl Drop for Engine {
    fn drop(&mut self) {
        // kernels may still use what has no owner that waits for them (Space)
        if self.core.moe.is_some() { let _ = self.core.gpu.stream.synchronize(); }
        for l in self.slots.iter_mut().filter(|s| s.kv.is_some()).flat_map(|s| &mut s.st) { if let LState::Attn { k, v } = l { give_back(k); give_back(v); } }
        for s in &mut self.slots {
            for l in s.st.iter_mut().take(self.lent.end).skip(self.lent.start) { if let LState::Attn { k, v } = l { give_back(k); give_back(v); } }
        }
    }
}

/// What else is loaded on the card of an engine.
#[derive(Clone, Copy)]
enum Beside<'a> {
    Nothing,
    /// an engine that decodes will come: the prefill buffers stay small, to leave it room
    Decoder,
    /// the engine that reads the prompts: this one only decodes, with the matrices of that one where it can
    Reader(&'a Engine),
}

/// Bytes of the KV cache (fp16 K and V) that a token takes in `layers` full-attention layers.
fn kv_bytes(cfg: &Cfg, layers: usize) -> usize { layers * (2 * cfg.kv_heads * D_HEAD * 2 + if cfg.q4.is_some() { qwen4::index_len(1024) * 2 / 1024 } else { 0 }) }

/// Name of a decode launch of quantized matrices in the tune table: ggml type and rows of each matrix, and K.
fn q_label(ws: &[&W], swiglu: bool) -> String {
    let parts: Vec<String> = ws.iter().map(|w| format!("{:?}:{}", w.dtype, w.n)).collect();
    format!("{}x{}{}", parts.join("+"), ws[0].k, if swiglu { " swiglu" } else { "" })
}

/// The entries of Q_VARIANTS for launches whose first matrix is `w`.
fn q_variants(w: &W) -> Vec<usize> {
    (0..Q_VARIANTS.len()).filter(|&vi| match Q_VARIANTS[vi].1 { Q8 => w.as_q8(), QT => !w.as_q8() && !w.by_row(), _ => w.by_row() }).collect()
}

/// Where each matrix's blocks end in a launch of about `blocks` blocks: shared out by bytes, one block each at least.
pub fn q_split(bytes: &[usize], blocks: usize) -> Vec<usize> {
    let total: usize = bytes.iter().sum();
    let mut n: Vec<usize> = bytes.iter().map(|b| ((blocks * b + total / 2) / total).max(1)).collect();
    n[0] = blocks.saturating_sub(n[1..].iter().sum()).max(1);
    n.iter().scan(0, |end, n| { *end += n; Some(*end) }).collect()
}

/// What a decode launch of quantized matrices is told: their types and rows, and where each one's blocks end among `blocks` (gate and up share all). T: the
/// type of y.
fn q_dims<T>(ws: &[&W], swiglu: bool, blocks: usize) -> QDims {
    let ends = if swiglu { vec![blocks] } else { q_split(&ws.iter().map(|w| w.bytes()).collect::<Vec<_>>(), blocks) };
    let mut d = QDims { f32: (std::mem::size_of::<T>() == 4) as i32, end: [*ends.last().unwrap() as i32; 3], ..Default::default() };
    for (i, w) in ws.iter().enumerate() { (d.ty[i], d.n[i]) = (w.dtype.ggml(), w.n as i32); }
    for (i, &e) in ends.iter().enumerate() { d.end[i] = e as i32; }
    d
}

/// `n` values in [-1, 1) as fp16 bits: the activations the tuners multiply with.
fn noise_f16(seed: &mut u64, n: usize) -> Vec<u16> {
    (0..n).map(|_| { *seed ^= *seed << 13; *seed ^= *seed >> 7; *seed ^= *seed << 17; f16_bits(((*seed >> 40) as f32 / 16777216.0 - 0.5) * 2.0) }).collect()
}

fn bf16_to_f32(bits: &[u8]) -> Vec<f32> {
    bits.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect()
}

/// `b` with the value heads of each run of `per * keys` heads of `head` bytes reordered from [per][keys] to [keys][per].
pub fn group_heads(b: &[u8], head: usize, keys: usize, per: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(b.len());
    for run in b.chunks_exact(head * keys * per) {
        for i in 0..keys * per { out.extend_from_slice(&run[(i % per * keys + i / per) * head..][..head]); }
    }
    out
}

/// Whether the out_proj matrices keep the order of the file: a block of Q4_K, Q5_K or Q6_K has the columns of two heads. The heads are then put in that order in
/// front of them (Core::heads).
fn file_heads(cfg: &Cfg, st: &Weights) -> bool { st.meta.is_some() && cfg.lin_heads > cfg.lin_k_heads && st.tensors.iter().any(|(n, t)| n.ends_with(".linear_attn.out_proj.weight") && t.dtype.block().0 > LIN_DK) }

/// The bytes of a tensor with its DeltaNet value heads in the order of the Hugging Face model, those of one key head side by side. The GGUF converter stores
/// them as [value heads per key head][key heads], which is another order when there are more of them than key heads (Qwen3.5 4B).
fn head_order<'a>(cfg: &Cfg, st: &'a Weights, name: &str) -> R<Cow<'a, [u8]>> {
    let (t, b) = (st.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?, st.bytes(name).unwrap());
    let (keys, per, row) = (cfg.lin_k_heads, cfg.lin_heads / cfg.lin_k_heads, t.shape[1..].iter().product::<usize>());
    if st.meta.is_none() || per == 1 { return Ok(b.into()); }
    // rows in front of the value heads, and values per head
    let (skip, head) = match name.split_once(".linear_attn.").map_or("", |n| n.1) {
        "in_proj_qkv.weight" | "conv1d.weight" => (2 * keys * LIN_DK, LIN_DK * row),
        "in_proj_z.weight" => (0, LIN_DK * row),
        "in_proj_a.weight" | "in_proj_b.weight" | "A_log" | "dt_bias" => (0, row),
        "out_proj.weight" if !file_heads(cfg, st) => (0, LIN_DK),
        _ => return Ok(b.into()),
    };
    if head % t.dtype.block().0 != 0 { return Err(format!("{name}: a {:?} block spans two DeltaNet value heads, which is not supported; a Q8_0 file of this model is", t.dtype).into()); }
    let (front, rest) = b.split_at(t.dtype.bytes(skip * row));
    Ok([front, &group_heads(rest, t.dtype.bytes(head), keys, per)].concat().into())
}

fn f32s(cfg: &Cfg, st: &Weights, name: &str) -> R<Vec<f32>> {
    let b = &*head_order(cfg, st, name)?;
    let t = &st.tensors[name];
    let mut v = match t.dtype {
        Dtype::Bf16 => bf16_to_f32(b),
        Dtype::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        Dtype::F16 => b.chunks_exact(2).map(|c| crate::weights::f16_value(u16::from_le_bytes([c[0], c[1]])) as f32).collect(),
        d => return Err(format!("{name}: {d:?} not supported").into()),
    };
    if st.meta.is_some() { for x in &mut v { *x = crate::gguf::hf_value(name, *x); } }
    Ok(v)
}

impl Core {
    /// Where a prompt call leaves recurrent layer `lin` of saved state `to`: there, or on its way to RAM as the `j`-th of the call (`stow`).
    fn save_to(&self, to: &Saved, lin: usize, j: usize) -> R<(Lent<u16>, Lent<f32>)> {
        // SAFETY: both live as long as the engine
        let Some(stage) = &self.stage else { let (a, b) = to.st.get(lin).ok_or("no saved state")?; return Ok(unsafe { (Lent(lend(a, 0..a.len())), Lent(lend(b, 0..b.len()))) }) };
        let (s, [conv, st]) = (&self.gpu.stream, self.cfg.state_len(lin));
        let at = stage.device_ptr(s).0 + (j * self.cfg.state_most()) as u64;
        // SAFETY: as above; a block of `stage` holds the states of any layer
        Ok(unsafe { (Lent(s.upgrade_device_ptr(at, conv)), Lent(s.upgrade_device_ptr(at + conv as u64 * 2, st))) })
    }

    /// Send what `save_to` gave a place for on to RAM, with its sum, once the card has written it.
    fn stow(&self, to: &mut Saved, lin: usize, j: usize) -> R {
        let Some(stage) = &self.stage else { return Ok(()) };
        if to.ram.is_none() { to.ram = Some(HostMem::quick(&self.gpu, self.cfg.state_at(self.cfg.states()))?); }
        let (s, [conv, st], ram) = (&self.gpu.stream, self.cfg.state_len(lin), to.ram.as_ref().unwrap());
        let (bytes, at) = (conv * 2 + st * 4, stage.device_ptr(s).0 + (j * self.cfg.state_most()) as u64);
        let (words, sum) = ((bytes / 4) as i64, at + bytes as u64);
        assert!(self.cfg.state_at(lin) + bytes + 8 <= ram.len());
        // SAFETY: inside the block and inside `ram`, which nobody reads or frees before the stream was waited for
        unsafe {
            result::memset_d8_async(sum, 0, 8, s.cu_stream())?;
            launch!(self.gpu, self.k.word_sum, (div_ceil(bytes / 4, 256).min(4096), 1), 256, 0; &at, &words, &sum)?;
            result::memcpy_dtoh_async(std::slice::from_raw_parts_mut((ram.at() as *mut u8).add(self.cfg.state_at(lin)), bytes + 8), at, s.cu_stream())?;
        }
        Ok(())
    }

    /// The key heads, if the kernel in front of out_proj has to put the heads in the order of the file, else 0.
    fn file_order(&self) -> i32 { if self.file_heads && self.cfg.share.is_none() { self.cfg.lin_k_heads as i32 } else { 0 } }

    /// The heads of `t` tokens as out_proj takes them, whole on each of two cards.
    fn heads<'a>(&self, own: &'a CudaSlice<u16>, all: &'a mut CudaSlice<u16>, t: usize) -> R<&'a CudaSlice<u16>> {
        let x = self.whole(Part::Heads, own, all, t)?;
        if self.file_heads && self.cfg.share.is_some() {
            let [heads, keys] = [self.cfg.whole().lin_heads, self.cfg.whole().lin_k_heads].map(|x| x as i32);
            launch!(self.gpu, self.k.heads_to_file, (t, 1), 256, 0; x, &heads, &keys)?;
        }
        Ok(x)
    }

    /// The mixer of a DeltaNet layer for `t` tokens of a call, from its token `from` on: at most `tdn` of them, as its buffers hold no more. `lin`: how many
    /// recurrent layers are in front of it.
    #[allow(clippy::too_many_arguments)]
    fn linear(&self, m: &Mixer, of: &mut [Of], b: &mut Bufs, (x, y): (&CudaSlice<u16>, &mut CudaSlice<u16>), from: usize, t: usize, lin: usize) -> R {
        let Mixer::Linear { qkv, z, ab, conv_w, a_log, dt_bias, norm_w, out } = m else { return Err("not a DeltaNet layer".into()) };
        let c = self;
        let (cd, lh) = (c.cfg.conv_dim(), c.cfg.lin_heads);
        if qkv.quantized() && (t == 1 || c.use_tc) {
            c.same_x_q("lin.in", x, [qkv, z, ab], [&mut b.qkv, &mut b.z, &mut b.ab], t)?;
        } else {
            c.gemm("lin.in_qkv", x, qkv, &mut b.qkv, t)?;
            c.gemm("lin.in_z", x, z, &mut b.z, t)?;
            // one GEMM for in_a | in_b (the two N = lh GEMMs each run a single block over K at short prompts)
            c.gemm("lin.in_ab", x, ab, &mut b.ab, t)?;
        }
        let (av, bv) = c.ab_views(&b.ab, &mut b.a, &mut b.bb, t)?;
        let (hi, hki) = (lh as i32, c.cfg.lin_k_heads as i32);
        let sbytes = (lh * LIN_DK * LIN_DK * 8) as u64;
        let chunked = t > 1 && c.use_chunked;
        let all = t;
        // each prompt's rows of this piece; one kernel after the other uses the buffers in between
        for o in of.iter_mut() {
            let (row, end) = (o.row.max(from), (o.row + o.t).min(from + all));
            if row >= end { continue; }
            // of its part: the tokens in front of these rows
            let (t, before) = (end - row, row - o.row);
            let row = row - from;
            let saves: Vec<(usize, usize)> = o.at.iter().filter(|k| k.0 > before && k.0 <= before + t).map(|&(at, i)| (at - before, i)).collect();
            let LState::Lin { conv, s } = &mut *o.st else { return Err("layer kind / state mismatch".into()) };
            let ti = t as i32;
            // SAFETY: both are gone before `b`
            let (qkv, mut dn) = unsafe { (Lent(lend(&b.qkv, row * cd..(row + t) * cd)), Lent(lend(&b.dn, row * lh * LIN_DK..(row + t) * lh * LIN_DK))) };
            let (av, bv) = (av.slice(row * lh..(row + t) * lh), bv.slice(row * lh..(row + t) * lh));
            if chunked {
                // conv + SiLU + l2norm + gates in one kernel (reads the conv state before it is rolled)
                c.prof.timed(&c.gpu, "lin.dn_conv_prep", (t * cd * 6 + t * lh * 12) as u64, (t * cd * 8) as u64, || launch!(c.gpu, c.k.dn_conv_prep, (t, lh), 128, 0; &qkv.0, &*conv, conv_w, &av, &bv, a_log, dt_bias, &mut b.dq, &mut b.dk, &mut b.dv, &mut b.dg, &mut b.dbeta, &ti, &hi, &hki))?;
                c.conv_state(&qkv.0.slice(0..t * cd), conv, t)?;
                let mut to = saves.iter().enumerate().map(|(j, k)| c.save_to(&o.saved[k.1], lin, j)).collect::<R<Vec<_>>>()?;
                // a saved conv state: the last inputs in front of it
                for (to, k) in to.iter_mut().zip(&saves) { c.conv_state(&qkv.0.slice(0..k.0 * cd), &mut to.0.0, k.0)?; }
                let nch = div_ceil(t, 64);
                let (tf, hf) = (t * lh * LIN_DK, lh);
                c.prof.timed(&c.gpu, "lin.dn_chunk", (tf * 20 + hf * nch * 64 * 64 * 4) as u64, (hf * nch * (4 * 64 * 64 * LIN_DK + 4 * 32 * 64 * LIN_DK)) as u64, || launch!(c.gpu, c.k.dn_chunk, (lh, nch), 128, 0; &b.dq, &b.dk, &b.dv, &b.dg, &b.dbeta, &mut b.du, &mut b.dw, &mut b.daq, &mut b.dcum, &mut b.dcl, &ti, &hi))?;
                if let Some(&(at0, _)) = saves.first() {
                    // every slicing gives the same bits, so the one kernel that keeps states stands in for the tuned one
                    let at1 = saves.get(1).map_or(0, |k| k.0);
                    let (k0, c0, k1, c1) = (&to[0].1.0, (at0 / CHUNK_STEP) as i32 - 1, &to[to.len() - 1].1.0, (at1 / CHUNK_STEP) as i32 - 1);
                    let (_, ns, thr) = SCAN_VARIANTS[0];
                    c.prof.timed(&c.gpu, "lin.dn_scan", (tf * 16 + hf * nch * 64 * 64 * 4) as u64 + sbytes, (lh * nch * 4 * 917_504 * 2) as u64, || launch!(c.gpu, c.k.dn_scan_keep, (lh, ns), thr, 0; &b.dq, &b.dk, &b.du, &b.dw, &b.daq, &b.dcum, &b.dcl, &mut *s, &mut dn.0, &ti, &hi, k0, &c0, k1, &c1))?;
                    for (j, k) in saves.iter().enumerate() { c.stow(&mut o.saved[k.1], lin, j)?; }
                } else {
                    let vi = c.scan_pick.get(&scan_bucket(t.min(c.cap))).copied().unwrap_or(0);
                    let (_, ns, thr) = SCAN_VARIANTS[vi];
                    c.prof.timed(&c.gpu, "lin.dn_scan", (tf * 16 + hf * nch * 64 * 64 * 4) as u64 + sbytes, (lh * nch * 4 * 917_504 * 2) as u64, || launch!(c.gpu, c.k.scan[vi], (lh, ns), thr, 0; &b.dq, &b.dk, &b.du, &b.dw, &b.daq, &b.dcum, &b.dcl, &mut *s, &mut dn.0, &ti, &hi))?;
                }
            } else if t == 1 {
                c.conv_roll(&qkv.0, conv, conv_w, &mut b.conv, t)?;
                c.prof.timed(&c.gpu, "lin.deltanet", dn_token_bytes(lh), (lh * LIN_DK * LIN_DK * 8) as u64, || launch!(c.gpu, c.k.deltanet_1, (lh, 1), 128, 0; &b.conv, &av, &bv, a_log, dt_bias, &mut *s, &mut dn.0, &hi, &hki))?;
            } else {
                c.conv_roll(&qkv.0, conv, conv_w, &mut b.conv, t)?;
                c.prof.timed(&c.gpu, "lin.deltanet", sbytes + (t * cd * 2) as u64, (t * lh * LIN_DK * LIN_DK * 8) as u64, || launch!(c.gpu, c.k.deltanet, (lh, LIN_DK / 32), 32, 0; &b.conv, &av, &bv, a_log, dt_bias, &mut *s, &mut dn.0, &ti, &hi, &hki))?;
            }
        }
        let (rows, order) = ((t * lh) as i64, c.file_order());
        let eps = c.cfg.eps;
        c.prof.timed(&c.gpu, "lin.gated_norm", (t * lh * LIN_DK * 6) as u64, 0, || launch!(c.gpu, c.k.gated_rmsnorm, (div_ceil(rows as usize, 8), 1), 256, 0; &b.dn, &b.z, norm_w, &mut b.gn, &rows, &eps, &hi, &order))?;
        c.gemm("lin.out_proj", c.heads(&b.gn, &mut b.all, t)?, out, y, t)
    }

    /// One decoder layer of `t` tokens, those of the prompts `of`: `xn` holds the normed input. Adds the mixer to `h` and leaves the MLP output in `tmp`,
    /// which the caller adds (Core::whole). Without `full` a full-attention layer stops after storing its K and V. `lin` as in `linear`.
    fn layer(&self, l: &Layer, of: &mut [Of], b: &mut Bufs, t: usize, full: bool, lin: usize) -> R {
        let (c, hd) = (self, self.cfg.hidden);
        match &l.mixer {
            Mixer::Linear { .. } => {
                let mut from = 0;
                while from < t {
                    // a single token runs other kernels, so none may be left over
                    let n = match t - from { left if left <= c.tdn => left, left if left - c.tdn < CHUNK_STEP => c.tdn - CHUNK_STEP, _ => c.tdn };
                    // SAFETY: both are gone before `b`
                    let (x, mut y) = unsafe { (Lent(lend(&b.xn, from * hd..(from + n) * hd)), Lent(lend(&b.tmp, from * hd..(from + n) * hd))) };
                    c.linear(&l.mixer, of, b, (&x.0, &mut y.0), from, n, lin)?;
                    from += n;
                }
            }
            Mixer::Attn { q, k, v, o, q_norm, k_norm, index } => {
                let (nh, kvh) = (c.cfg.heads, c.cfg.kv_heads);
                // the three quantized matrices run in one launch, without `full` too: K and V must come out of the same kernel either way
                if q.quantized() && (t == 1 || c.use_tc) {
                    c.same_x_q("attn.qkv_proj", &b.xn, [q, k, v], [&mut b.qg, &mut b.kp, &mut b.vp], t)?;
                } else {
                    if full { c.gemm("attn.q_proj", &b.xn, q, &mut b.qg, t)?; }
                    c.gemm("attn.k_proj", &b.xn, k, &mut b.kp, t)?;
                    c.gemm("attn.v_proj", &b.xn, v, &mut b.vp, t)?;
                }
                if full { c.rmsnorm("attn.q_norm", &b.qg, D_HEAD * 2, &mut b.q, D_HEAD, q_norm, t * nh, D_HEAD)?; }
                // k_norm in place: input and output are the same buffer, so go through qg-free scratch `att2`
                c.rmsnorm("attn.k_norm", &b.kp, D_HEAD, &mut b.att2, D_HEAD, k_norm, t * kvh, D_HEAD)?;
                let (rot, mc) = (c.cfg.rot_dim as i32, c.keys(l) as i32);
                let (nhi, kvhi) = (nh as i32, kvh as i32);
                if let Some(ix) = index { c.index_in(ix, b, t, full && of.iter().any(|o| o.pos0 + o.t > qwen4::ALL_KEYS))?; }
                for o in of.iter_mut() {
                    let (t, pos0, row, p0, turn) = (o.t, o.pos0, o.row, o.pos0 as i32, o.turn);
                    let LState::Attn { k: kc, v: vc } = &mut *o.st else { return Err("layer kind / state mismatch".into()) };
                    // its rows of the call. SAFETY: all are gone before `b`
                    let (mut bq, mut bk, bv, mut att) = unsafe { (Lent(lend(&b.q, row * nh * D_HEAD..(row + t) * nh * D_HEAD)), Lent(lend(&b.att2, row * kvh * D_HEAD..(row + t) * kvh * D_HEAD)), Lent(lend(&b.vp, row * kvh * D_HEAD..(row + t) * kvh * D_HEAD)), Lent(lend(&b.att, row * nh * D_HEAD..(row + t) * nh * D_HEAD))) };
                    let ([rows, cols], turns) = (vision::thirds(rot), b.turn.slice(3 * if let vision::Turn::Rows(r) = turn { r } else { 0 }..));
                    let rope = |name: &'static str, x: &mut CudaSlice<u16>, heads: i32| c.prof.timed(&c.gpu, name, (t * heads as usize * rot as usize * 4) as u64, 0, || match turn {
                        vision::Turn::From(p) => launch!(c.gpu, c.k.rope, (t * heads as usize, 1), 32, 0; &mut *x, &heads, &p, &c.inv_freq, &rot),
                        vision::Turn::Rows(_) => launch!(c.gpu, c.k.rope_at, (t * heads as usize, 1), 32, 0; &mut *x, &heads, &turns, &c.inv_freq, &rot, &rows, &cols),
                    });
                    if full { rope("attn.rope_q", &mut bq.0, nhi)?; }
                    rope("attn.rope_k", &mut bk.0, kvhi)?;
                    c.prof.timed(&c.gpu, "attn.kv_store", (t * kvh * D_HEAD * 8) as u64, 0, || launch!(c.gpu, c.k.kv_store, (t, kvh), 256, 0; &bk.0, &bv.0, &mut *kc, &mut *vc, &p0, &mc, &kvhi))?;
                    let picks = match index { Some(ix) => c.index_rows(ix, b, kc, row, t, pos0, full)?, None => false };
                    if !full { continue; } // the output, the MLP and the add after it would not be read
                    let ctxlen = pos0 + t;
                    // unique bytes only: K and V once per kv head, q in, out (re-reads across the 4 q heads hit L2)
                    let kv_bytes = (kvh * ctxlen * D_HEAD * 4 + t * nh * D_HEAD * 4) as u64;
                    // the simple kernel holds one score per key in shared memory, so next to the flash kernel it only gets short contexts (#31)
                    if c.use_tc && c.use_fa && (t >= 16 || (t > 1 && ctxlen > DEC_SPLIT_KEYS)) {
                        c.prof.timed(&c.gpu, "attn.fa", kv_bytes, (4 * nh * D_HEAD * (t * pos0 + t * (t + 1) / 2)) as u64, || if picks { c.attn_picks(&bq.0, &b.dk, kc, vc, &mut att.0, pos0, t) } else { c.attn_flash(&bq.0, kc, vc, &mut att.0, pos0, c.max_ctx, t) })?;
                    } else if c.use_fa && t == 1 && ctxlen > DEC_SPLIT_KEYS {
                        // split-KV decode (#31), past one split (ctx > 256): at one split it is 2 blocks and slower than attn
                        let splits = dec_splits(ctxlen) as i32;
                        let (ctxi, (groups, per)) = (ctxlen as i32, c.cfg.head_groups());
                        let mut part = c.dec_partials.borrow_mut();
                        c.prof.timed(&c.gpu, "attn.dec_part", kv_bytes, (4 * nh * ctxlen * D_HEAD) as u64, || launch!(c.gpu, c.k.attn_dec_part, (splits, groups), 256, 0; &bq.0, &*kc, &*vc, &mut *part, &ctxi, &mc, &splits, &ATTN_SCALE, &per))?;
                        c.prof.timed(&c.gpu, "attn.dec_merge", (nh * splits as usize * DEC_PART * 4) as u64, 0, || launch!(c.gpu, c.k.attn_dec_merge, (nh, 1), 256, 0; &*part, &mut att.0, &splits))?;
                    } else {
                        c.prof.timed(&c.gpu, "attn.core", kv_bytes, (4 * t * nh * ctxlen * D_HEAD) as u64, || launch!(c.gpu, c.k.attn, (t, nh), 256, ctxlen * 4; &bq.0, &*kc, &*vc, &mut att.0, &p0, &mc, &nhi, &kvhi, &ATTN_SCALE))?;
                    }
                }
                if !full { return Ok(()); }
                c.prof.timed(&c.gpu, "attn.gate", (t * nh * D_HEAD * 6) as u64, 0, || launch!(c.gpu, c.k.sigmoid_gate, (t, 1), 256, 0; &b.att, &b.qg, &mut b.att2, &nhi))?;
                c.gemm("attn.o_proj", c.whole(Part::Attn, &b.att2, &mut b.all, t)?, o, &mut b.tmp, t)?;
            }
        }
        if c.q4.is_some() { c.hyper_mid(b, l, t, false)?; }
        else { c.add_rms("add.mixer+norm.post", &mut b.h, c.whole(Part::Hidden, &b.tmp, &mut b.all, t)?, &mut b.xn, &l.post_norm, t, hd)?; }
        let moe = c.moe.as_ref().zip(l.route.as_ref());
        let grouped = match moe {
            Some((m, route)) if t > 1 => Some(m.post_rows(&c.prof, route, &b.xn, t)?),
            Some((m, route)) => { m.post(&c.prof, route, &b.xn, 1)?; None }
            None => None,
        };
        if !c.gate_up(&b.xn, &l.gate, &l.up, &mut b.ma, t)? {
            c.gemm("mlp.gate", &b.xn, &l.gate, &mut b.mg, t)?;
            c.gemm("mlp.up", &b.xn, &l.up, &mut b.mu, t)?;
            c.swiglu(b, t)?;
        }
        c.gemm("mlp.down", c.whole(Part::Inter, &b.ma, &mut b.all, t)?, &l.down, &mut b.tmp, t)?;
        match (moe, grouped) {
            // the DeltaNet's buffers are free until the next layer
            (Some((m, route)), Some(grouped)) => {
                let s = &c.gpu.stream;
                let out = moe::RowsOut { of: [&b.dq, &b.dk, &b.dv, &b.du].map(|d| d.device_ptr(s).0) };
                m.merge_rows(&c.prof, route.layer, &b.xn, &mut b.tmp, t, grouped, b.daq.device_ptr(s).0, out)?;
            }
            (Some((m, _)), None) => m.merge(&c.prof, &mut b.tmp, 1)?,
            _ => {}
        }
        Ok(())
    }

    /// ma = silu(mg) * mu for `t` rows.
    fn swiglu(&self, b: &mut Bufs, t: usize) -> R {
        let n = (t * self.cfg.inter) as i64;
        self.prof.timed(&self.gpu, "mlp.swiglu", (n * 6) as u64, 0, || launch!(self.gpu, self.k.swiglu, (div_ceil(n as usize, 256).min(4096), 1), 256, 0; &b.mg, &b.mu, &mut b.ma, &n))
    }

    /// h = the embedding rows of the `t` tokens in `tok`, as fp32.
    /// `at`: of a step, where its rows are if the table is in RAM (Core::sent_rows).
    fn embed_rows(&self, b: &mut Bufs, t: usize, at: Option<usize>) -> R {
        let d = self.cfg.hidden as i32;
        self.prof.timed(&self.gpu, "embed", (t * self.cfg.hidden * 4) as u64, 0, || {
            if self.words.is_some() { let (rows, ty) = (self.sent_rows(b, at), self.rows_type()); return launch!(self.gpu, self.k.embed_rows, (t, self.cfg.width() / self.cfg.hidden), 256, 0; &rows, &mut b.h, &d, &ty); }
            if !self.embed.quantized() { return launch!(self.gpu, self.k.embed, (t, 1), 256, 0; &self.embed.buf, &b.tok, &mut b.h, &d); }
            let (n, ty) = (self.embed.n as i32, self.embed.dtype.ggml());
            launch!(self.gpu, self.k.embed_q, (t, 1), 32, 0; &self.embed.buf, &b.tok, &mut b.h, &n, &d, &ty)
        })
    }

    /// y[n rows][N] = x[n rows][K] W^T with the batched GEMV: the bits of the decode GEMV on each row. `f32`: y holds fp32 (the logits).
    fn gemv_batch<T: cudarc::driver::DeviceRepr>(&self, name: &'static str, bt: &Batch, n: usize, f32: bool, x: &CudaSlice<u16>, w: &W, y: &CudaSlice<T>) -> R {
        if w.quantized() { return self.gemv_q(name, false, x, &[w], &[y], n); }
        if w.k % 256 != 0 { return Err(format!("batched GEMV: {name} has K = {}", w.k).into()); }
        let (ni, ki) = (w.n as i32, w.k as i32);
        if n == 1 {
            let vi = self.gemv_pick.get(&(w.n, w.k)).copied().unwrap_or(0);
            let ((_, warps, rpw, _), f) = (GEMV_VARIANTS[vi], if f32 { &self.k.gemv_f[vi] } else { &self.k.gemv_v[vi] });
            return self.prof.timed(&self.gpu, name, (w.n * w.k * 2) as u64, (2 * w.n * w.k) as u64, || launch!(self.gpu, f, (div_ceil(w.n, warps * rpw), 1), 32 * warps, if vi == 0 { w.k * 4 } else { 0 }; x, &w.buf, y, &ni, &ki));
        }
        let f = &bt.gemv[n - 2][usize::from(f32)];
        // y is only written; the launch builder takes its address
        self.prof.timed(&self.gpu, name, (w.n * w.k * 2) as u64, (2 * n * w.n * w.k) as u64, || launch!(self.gpu, f, (div_ceil(w.n, 4), 1), 128, 0; x, &w.buf, y, &ni, &ki))
    }

    /// `layer` for one token of each of `n` requests (rows). `li`: the layer's index, for the slots' state addresses.
    fn layer_batch(&self, l: &Layer, li: usize, bt: &mut Batch, b: &mut Bufs, n: usize) -> R {
        let (c, hd) = (self, self.cfg.hidden);
        let slot = b.tok.slice(2 * n..3 * n);
        match &l.mixer {
            Mixer::Linear { qkv, z, ab, conv_w, a_log, dt_bias, norm_w, out } => {
                let (cd, lh) = (c.cfg.conv_dim(), c.cfg.lin_heads);
                // the launches of the one-request path: three quantized matrices that read the same x go in one
                if qkv.quantized() {
                    c.gemv_q("lin.in", false, &b.xn, &[qkv, z, ab], &[&b.qkv, &b.z, &b.ab], n)?;
                } else {
                    c.gemv_batch("lin.in_qkv", bt, n, false, &b.xn, qkv, &b.qkv)?;
                    c.gemv_batch("lin.in_z", bt, n, false, &b.xn, z, &b.z)?;
                    c.gemv_batch("lin.in_ab", bt, n, false, &b.xn, ab, &b.ab)?;
                }
                let (conv, st) = (&bt.tabs[li].0, &bt.tabs[li].1);
                let ci = cd as i32;
                let (guesses, run) = (&c.drafts, b.tok.slice(if c.drafts.is_some() { 3 * n..4 * n } else { 0..n }));
                c.prof.timed(&c.gpu, "lin.conv", (n * cd * 12) as u64, (n * cd * 8) as u64, || match guesses {
                    Some(k) => launch!(c.gpu, k.conv, (div_ceil(cd, 256), n), 256, 0; &b.qkv, conv, conv_w, &mut b.conv, &slot, &run, &ci),
                    None => launch!(c.gpu, bt.conv_step, (div_ceil(cd, 256), n), 256, 0; &b.qkv, conv, conv_w, &mut b.conv, &slot, &ci),
                })?;
                let (hi, hki) = (lh as i32, c.cfg.lin_k_heads as i32);
                let (ab, ld) = (b.ab.slice(c.cfg.first_head()..), ab.n as i32);
                c.prof.timed(&c.gpu, "lin.deltanet", dn_token_bytes(n * lh), (n * lh * LIN_DK * LIN_DK * 8) as u64, || match guesses {
                    Some(k) => launch!(c.gpu, k.deltanet, (lh, n), 128, 0; &b.conv, &ab, a_log, dt_bias, st, &mut b.dn, &slot, &run, &hi, &hki, &ld),
                    None => launch!(c.gpu, bt.deltanet, (lh, n), 128, 0; &b.conv, &ab, a_log, dt_bias, st, &mut b.dn, &slot, &hi, &hki, &ld),
                })?;
                let (rows, order) = ((n * lh) as i64, c.file_order());
                let eps = c.cfg.eps;
                c.prof.timed(&c.gpu, "lin.gated_norm", (n * lh * LIN_DK * 6) as u64, 0, || launch!(c.gpu, c.k.gated_rmsnorm, (div_ceil(n * lh, 8), 1), 256, 0; &b.dn, &b.z, norm_w, &mut b.gn, &rows, &eps, &hi, &order))?;
                c.gemv_batch("lin.out_proj", bt, n, false, c.heads(&b.gn, &mut b.all, n)?, out, &b.tmp)?;
            }
            Mixer::Attn { o, q_norm, index, .. } => {
                let (nh, kvh) = (c.cfg.heads, c.cfg.kv_heads);
                c.keys_batch(l, li, bt, b, n)?;
                let (pos, slot) = (b.tok.slice(n..2 * n), b.tok.slice(2 * n..3 * n));
                // the cell up to which a row attends
                let last = if l.cells.is_some() { b.tok.slice(4 * n..5 * n) } else { b.tok.slice(n..2 * n) };
                c.rmsnorm("attn.q_norm", &b.qg, D_HEAD * 2, &mut b.q, D_HEAD, q_norm, n * nh, D_HEAD)?;
                let (rot, keys, nhi, kvhi) = (c.cfg.rot_dim as i32, c.keys(l), nh as i32, kvh as i32);
                let mc = keys as i32;
                c.prof.timed(&c.gpu, "attn.rope_q", (n * nh * rot as usize * 4) as u64, 0, || launch!(c.gpu, bt.rope, (n * nh, 1), 32, 0; &mut b.q, &nhi, &pos, &slot, &bt.shift, &c.inv_freq, &rot))?;
                let (kc, vc) = (&bt.tabs[li].0, &bt.tabs[li].1);
                // each row takes the path it takes alone: the plain kernel up to DEC_SPLIT_KEYS keys, the split-KV pair above; the other returns at once
                c.prof.timed(&c.gpu, "attn.core", 0, 0, || launch!(c.gpu, bt.attn, (n, nh), 256, DEC_SPLIT_KEYS * 4; &b.q, kc, vc, &mut b.att, &last, &slot, &mc, &nhi, &kvhi, &ATTN_SCALE))?;
                let picks = match index { Some(ix) => c.index_step(ix, bt, b, li, n)?, None => false };
                if keys > DEC_SPLIT_KEYS && !picks {
                    let (kc, vc) = (&bt.tabs[li].0, &bt.tabs[li].1);
                    let (splits, len, (groups, per)) = (dec_splits(keys), dec_part_len(nh) as i32, c.cfg.head_groups());
                    c.prof.timed(&c.gpu, "attn.dec_part", 0, 0, || launch!(c.gpu, bt.dec_part, (splits, n * groups as usize), 256, 0; &b.q, kc, vc, &mut bt.part, &last, &slot, &mc, &groups, &len, &ATTN_SCALE, &per))?;
                    c.prof.timed(&c.gpu, "attn.dec_merge", 0, 0, || launch!(c.gpu, bt.dec_merge, (nh, n), 256, 0; &bt.part, &mut b.att, &last, &nhi, &len))?;
                }
                c.prof.timed(&c.gpu, "attn.gate", (n * nh * D_HEAD * 6) as u64, 0, || launch!(c.gpu, c.k.sigmoid_gate, (n, 1), 256, 0; &b.att, &b.qg, &mut b.att2, &nhi))?;
                c.gemv_batch("attn.o_proj", bt, n, false, c.whole(Part::Attn, &b.att2, &mut b.all, n)?, o, &b.tmp)?;
            }
        }
        if c.q4.is_some() { c.hyper_mid(b, l, n, true)?; }
        else { c.add_rms("add.mixer+norm.post", &mut b.h, c.whole(Part::Hidden, &b.tmp, &mut b.all, n)?, &mut b.xn, &l.post_norm, n, hd)?; }
        let moe = c.moe.as_ref().zip(l.route.as_ref());
        if let Some((m, route)) = moe { m.post(&c.prof, route, &b.xn, n)?; }
        if l.gate.swiglu_q(&l.up) {
            c.gemv_q("mlp.gate_up_swiglu", true, &b.xn, &[&l.gate, &l.up], &[&b.ma], n)?;
        } else if n == 1 && c.gate_up_gemv(&b.xn, &l.gate, &l.up, &mut b.ma, 1)? {
        } else if n == 1 || l.gate.quantized() || l.up.quantized() {
            c.gemv_batch("mlp.gate", bt, n, false, &b.xn, &l.gate, &b.mg)?;
            c.gemv_batch("mlp.up", bt, n, false, &b.xn, &l.up, &b.mu)?;
            c.swiglu(b, n)?;
        } else {
            if l.gate.n != l.up.n || l.gate.k % 256 != 0 { return Err("batched gate and up: unsupported matrices".into()); }
            let (ni, ki) = (l.gate.n as i32, l.gate.k as i32);
            let f = &bt.gemv[n - 2][2];
            c.prof.timed(&c.gpu, "mlp.gate_up_swiglu", (2 * l.gate.n * l.gate.k * 2) as u64, (4 * n * l.gate.n * l.gate.k) as u64, || launch!(c.gpu, f, (div_ceil(l.gate.n, 8), 1), 256, 0; &b.xn, &l.gate.buf, &l.up.buf, &mut b.ma, &ni, &ki))?;
        }
        c.gemv_batch("mlp.down", bt, n, false, c.whole(Part::Inter, &b.ma, &mut b.all, n)?, &l.down, &b.tmp)?;
        if let Some((m, _)) = moe { m.merge(&c.prof, &mut b.tmp, n)?; }
        Ok(())
    }

    /// The start of `layer_batch` in a full-attention layer: the products with `xn`, and K and V into the slots' caches.
    fn keys_batch(&self, l: &Layer, li: usize, bt: &Batch, b: &mut Bufs, n: usize) -> R {
        let Mixer::Attn { q, k, v, k_norm, index, .. } = &l.mixer else { return Err("a layer without K and V".into()) };
        let (c, kvh) = (self, self.cfg.kv_heads);
        let (pos, slot) = (b.tok.slice(n..2 * n), b.tok.slice(2 * n..3 * n));
        let cell = if l.cells.is_some() { b.tok.slice(3 * n..4 * n) } else { b.tok.slice(n..2 * n) };
        if q.quantized() {
            c.gemv_q("attn.qkv_proj", false, &b.xn, &[q, k, v], &[&b.qg, &b.kp, &b.vp], n)?;
        } else {
            c.gemv_batch("attn.q_proj", bt, n, false, &b.xn, q, &b.qg)?;
            c.gemv_batch("attn.k_proj", bt, n, false, &b.xn, k, &b.kp)?;
            c.gemv_batch("attn.v_proj", bt, n, false, &b.xn, v, &b.vp)?;
        }
        c.rmsnorm("attn.k_norm", &b.kp, D_HEAD, &mut b.att2, D_HEAD, k_norm, n * kvh, D_HEAD)?;
        let (rot, mc, kvhi) = (c.cfg.rot_dim as i32, c.keys(l) as i32, kvh as i32);
        c.prof.timed(&c.gpu, "attn.rope_k", (n * kvh * rot as usize * 4) as u64, 0, || launch!(c.gpu, bt.rope, (n * kvh, 1), 32, 0; &mut b.att2, &kvhi, &pos, &slot, &bt.shift, &c.inv_freq, &rot))?;
        let (kc, vc) = (&bt.tabs[li].0, &bt.tabs[li].1);
        c.prof.timed(&c.gpu, "attn.kv_store", (n * kvh * D_HEAD * 8) as u64, 0, || launch!(c.gpu, bt.kv_store, (n, kvh), 256, 0; &b.att2, &b.vp, kc, vc, &cell, &slot, &mc, &kvhi))?;
        if let Some(ix) = index { c.index_keys(ix, bt, b, li, n)?; }
        Ok(())
    }

    /// Final norm of the last of `t` rows of `h` (into `last_n`), logits and greedy argmax. `step`: Moe::step was told of them.
    fn head(&self, b: &mut Bufs, t: usize, step: bool) -> R {
        let (c, hd) = (self, self.cfg.hidden);
        if c.q4.is_some() { c.hyper_top(b, Some(t - 1), 1)?; return c.lm_head(b, step); }
        c.rmsnorm_f("norm.final", &b.h.slice((t - 1) * hd..t * hd), &mut b.last_n, &c.final_norm, 1, hd)?;
        c.lm_head(b, step)
    }

    /// Logits and greedy argmax of the normed row in `last_n`.
    fn lm_head(&self, b: &mut Bufs, step: bool) -> R {
        let c = self;
        if step && c.far_logits(1, &b.last_n, &b.logits)? { return c.greedy(&b.logits, &mut b.next, 1); }
        // fp32 logits (not rounded): the tied embedding read once, one warp per vocab row.
        let e = c.head_rows();
        let (nv, kv) = (e.n as i32, e.k as i32);
        if e.quantized() { c.gemv_q("lm_head", false, &b.last_n, &[e], &[&b.logits], 1)?; }
        else { c.prof.timed(&c.gpu, "lm_head", (e.n * e.k * 2) as u64, (2 * e.n * e.k) as u64, || {
            // same autotuned variant as the GEMV would use for this shape, fp32 output (index 0 = reference kernel)
            let vi = c.gemv_pick.get(&(e.n, e.k)).copied().unwrap_or(0);
            let (_, warps, rpw, _) = GEMV_VARIANTS[vi];
            launch!(c.gpu, c.k.gemv_f[vi], (div_ceil(e.n, warps * rpw), 1), 32 * warps, if vi == 0 { e.k * 4 } else { 0 }; &b.last_n, &e.buf, &mut b.logits, &nv, &kv)
        })?; }
        c.greedy(&b.logits, &mut b.next, 1)
    }

    /// Logits of the `n` rows `x` of a decode step into y[n][vocab].
    fn step_logits(&self, bt: &Batch, n: usize, x: &CudaSlice<u16>, y: &CudaSlice<f32>) -> R {
        if self.far_logits(n, x, y)? { return Ok(()); }
        self.gemv_batch("lm_head", bt, n, true, x, self.head_rows(), y)
    }

    /// The same with a second card that has the last rows of the matrix. False: there is none.
    fn far_logits(&self, n: usize, x: &CudaSlice<u16>, y: &CudaSlice<f32>) -> R<bool> {
        let Some((m, first)) = self.moe.as_ref().and_then(|m| Some((m, m.first_rows()?))) else { return Ok(false) };
        let w = self.head_rows();
        m.post_head(&self.prof, x, n)?;
        self.prof.timed(&self.gpu, "lm_head", (w.bytes() / w.n * first) as u64, (2 * n * first * w.k) as u64, || self.launch_q(self.q_vi(&[w], false), false, x, &[w], &[y], 0, n, first))?;
        m.merge_head(&self.prof, y, n)?;
        Ok(true)
    }

    /// The matrix of the lm_head: the embedding, or this card's rows of it.
    fn head_rows(&self) -> &W { self.table.as_ref().unwrap_or(&self.embed) }

    /// The most likely token of `n` rows of logits.
    fn greedy(&self, logits: &CudaSlice<f32>, next: &mut CudaSlice<i32>, n: usize) -> R {
        self.argmax(logits, next, n, self.cfg.vocab)?;
        self.best(logits, next, n)
    }

    /// The highest of each of `n` rows of `vocab` logits.
    fn argmax(&self, logits: &CudaSlice<f32>, next: &mut CudaSlice<i32>, n: usize, vocab: usize) -> R {
        let nv = vocab as i32;
        self.prof.timed(&self.gpu, "argmax", (n * vocab * 4) as u64, 0, || launch!(self.gpu, self.k.argmax, (n, 1), 1024, 0; logits, &nv, &mut *next))
    }

    /// The experts of a mixture of experts.
    pub fn experts(&self) -> Option<&moe::Moe> { self.moe.as_ref() }

    /// For tests: values that the experts of a prompt call give other bits than those of decode steps, by layer. One layer of each kind of file types.
    pub fn check_rows(&self) -> R<Vec<(i32, usize)>> {
        let Some(m) = &self.moe else { return Ok(Vec::new()) };
        let mut kinds = std::collections::HashSet::new();
        self.layers.iter().filter_map(|l| l.route.as_ref()).filter(|r| kinds.insert(m.kind(r))).map(|r| Ok((r.layer, m.check_rows(r)?))).collect()
    }

    /// For tests: by the rows of a step, how many logits get other bits when two cards share the lm_head, and the milliseconds with one card and with two.
    pub fn check_head(&self) -> R<Vec<(usize, usize, [f64; 2])>> {
        let Some(m) = self.moe.as_ref().filter(|m| m.first_rows().is_some()) else { return Ok(Vec::new()) };
        let (w, s) = (self.head_rows(), &self.gpu.stream);
        let x = s.clone_htod(&noise_f16(&mut 1, BATCH_MAX * w.k))?;
        let y = [s.alloc_zeros::<f32>(BATCH_MAX * w.n)?, s.alloc_zeros::<f32>(BATCH_MAX * w.n)?];
        (1..=BATCH_MAX).map(|n| {
            let mut ms = [f64::MAX; 2];
            for i in 0..16 {
                s.synchronize()?;
                let t = Instant::now();
                if i % 2 == 0 { self.gemv_q("lm_head", false, &x, &[w], &[&y[0]], n)?; } else { m.far_head(n)?; self.far_logits(n, &x, &y[1])?; }
                s.synchronize()?;
                ms[i % 2] = ms[i % 2].min(t.elapsed().as_secs_f64() * 1e3);
            }
            let [a, b] = [s.clone_dtoh(&y[0].slice(..n * w.n))?, s.clone_dtoh(&y[1].slice(..n * w.n))?];
            Ok((n, a.iter().zip(&b).filter(|(a, b)| a.to_bits() != b.to_bits()).count(), ms))
        }).collect()
    }

    pub fn deltanet_name(&self) -> &'static str { if self.use_chunked { "chunked64_fp32" } else { "recurrent_seq" } }
    pub fn attn_name(&self) -> &'static str { if self.use_tc && self.use_fa { "flash_mma_fp16_q32k32" } else { "simple_fp32" } }
    pub fn gemm_name(&self) -> &'static str {
        if !self.use_tc { "fp32_tiled_64x64x16" } else if self.tune.is_empty() { "mma_fp16_64x64x32_s3" } else { "mma_fp16_autotuned" }
    }
    /// Ends of the prefill calls for a prompt of `len` tokens: calls of `chunk` tokens when it is given or pinned, else the fastest cut by the
    /// calls measured at load.
    pub fn prefill_ends(&self, len: usize, chunk: Option<usize>) -> Vec<usize> {
        match chunk.or(self.pin) {
            None if !self.calls.is_empty() => plan_calls(len, &self.calls),
            c => chunk_ends(len, c.unwrap_or(CHUNK_REF)),
        }
    }

    /// With experts the time of a call depends on where they are, so `calls` has a running mean of what calls took, by powers of two of their tokens. The
    /// engine waits for the card in every layer of such a call, so its time is that of the call.
    fn time_call(&mut self, tokens: usize, took: std::time::Duration) {
        if tokens < CHUNK_STEP { return; }
        let (tokens, ms) = (1 << tokens.ilog2(), took.as_secs_f64() * 1e3);
        match self.calls.binary_search_by_key(&tokens, |c| c.tokens) {
            Ok(i) => self.calls[i].ms += (ms - self.calls[i].ms) / 4.0,
            Err(i) => self.calls.insert(i, CallRec { tokens, ms, ms_per_ki: 0.0 }),
        }
    }
}

/// Tokens of a prompt that says nothing, for timing and comparing.
fn probe(len: usize) -> Vec<u32> { (0..len as u32).map(|i| (i * 7919 + 1) % 4096).collect() }

/// Ends of the prefill calls of `chunk` tokens each for a prompt of `len` tokens.
fn chunk_ends(len: usize, chunk: usize) -> Vec<usize> {
    let mut ends = Vec::new();
    while ends.last().map_or(0, |&e| e) < len { ends.push(chunk_end(ends.last().map_or(0, |&e| e), len, chunk)); }
    ends
}

/// The longest of the prefill `calls` at position `pos` that takes at most `ms` milliseconds by the times of the load, the shortest if none does: (tokens, its
/// milliseconds). None: nothing was timed.
fn call_within(calls: &[CallRec], ms: f64, pos: usize) -> Option<(usize, f64)> {
    let mut calls = calls.iter().map(|c| (c.tokens, c.ms + c.ms_per_ki * pos as f64 / 1024.0));
    let first = calls.next()?;
    Some(calls.filter(|c| c.1 <= ms).last().unwrap_or(first))
}

/// Prompt-length bucket for the dn_scan choice.
pub fn scan_bucket(t: usize) -> usize { SCAN_BUCKETS.iter().copied().find(|&b| t <= b).unwrap_or(TMAX_CAP) }

pub fn div_ceil(a: usize, b: usize) -> usize { a.div_ceil(b) }

impl Core {
    /// Tokens that the K and V of a layer have room for.
    fn keys(&self, l: &Layer) -> usize { l.cells.unwrap_or(self.max_ctx) }
}

impl Engine {
    /// Load and tune. `max_ctx` is the context to allocate; None takes the model's full context, or as much of it as this card's memory holds.
    /// `chunk` pins the prefill chunk (a multiple of 64, at most TMAX_CAP); None times it at load (issue #81).
    pub fn load(dir: &Path, max_ctx: Option<usize>, chunk: Option<usize>) -> R<Self> { Self::load_slots(dir, max_ctx, chunk, 1) }
    /// `load` with `slots` conversations that can decode in one step (`step`); `max_ctx` is the context of each.
    pub fn load_slots(dir: &Path, max_ctx: Option<usize>, chunk: Option<usize>, slots: usize) -> R<Self> {
        read_ahead(dir);
        Self::load_on(dir, max_ctx, chunk, slots, Gpu::select_all()?, std::env::var("FERRIX_PAR").ok().as_deref())
    }

    /// `par`: how to use two cards, for tests (multi::Layout); None: the engine picks.
    pub fn load_on(dir: &Path, max_ctx: Option<usize>, chunk: Option<usize>, nslots: usize, mut gpus: Vec<Gpu>, par: Option<&str>) -> R<Self> {
        if let Some(c) = chunk {
            if c == 0 || c % 64 != 0 || c > TMAX_CAP { return Err(format!("--chunk {c}: must be a multiple of 64 and at most {TMAX_CAP}").into()); }
        }
        if nslots == 0 { return Err("--slots 0: at least one".into()); }
        let st = Weights::open_to_load(dir)?;
        let cfg = Cfg::load(dir, &st)?;
        let first = gpus.remove(0);
        let mut e = match gpus.pop() {
            // shortcut: a model with an lm_head of its own runs on the first card
            Some(second) if cfg.moe.is_none() && !st.tensors.contains_key(HEAD) => Self::load_pair(&st, &cfg, [first, second], max_ctx, chunk, nslots, par)?,
            second => Self::load_part(&st, cfg, first, second, max_ctx, chunk, true, nslots, &|ctx| Ok(ctx))?,
        };
        e.graph_identity()?;
        e.size_tower()?;
        e.mark("pictures and checks")?;
        Ok(e)
    }

    fn mark(&mut self, part: &'static str) -> R {
        mark(&self.core.gpu, &mut self.core.mem, part)
    }

    /// The layers of `cfg` on one card, tuned as a model of their own. `agree` turns the context that fits here into the one to allocate.
    #[allow(clippy::too_many_arguments)]
    /// `second`: another card, for experts only.
    fn load_part(st: &Weights, cfg: Cfg, gpu: Gpu, second: Option<Gpu>, max_ctx: Option<usize>, chunk: Option<usize>, draft: bool, nslots: usize, agree: &dyn Fn(usize) -> R<usize>) -> R<Self> {
        let mut e = Self::begin(st, cfg, gpu, chunk, draft, nslots, Beside::Nothing)?;
        let (all, one_way) = (&e.core.table, e.batches(nslots));
        if let (Some(g), Some(m)) = (second, &mut e.core.moe) {
            // a matrix whose kernel for one request rounds in another way than that for several stays whole
            if let Some(w) = all.as_ref().filter(|w| w.as_q8() && w.quantized() || w.by_row() && one_way) { m.share_head(st, w, &g)?; }
            m.second = Some(g);
        }
        e.mark("slots, experts and draft")?;
        let ctx = agree(e.room(max_ctx, None)?)?;
        e.open(ctx, None)?;
        e.mark("KV cache and states")?;
        e.tune(chunk)?;
        e.mark("tuner and graphs")?;
        Ok(e)
    }

    /// The first step of loading: everything but what grows with the context. `draft`: with the layer that guesses, if the file has one.
    fn begin(st: &Weights, cfg: Cfg, gpu: Gpu, chunk: Option<usize>, draft: bool, nslots: usize, beside: Beside) -> R<Self> {
        let lender = if let Beside::Reader(e) = beside { Some(e) } else { None };
        // Dev override for A-B-A runs only: FERRIX_GEMM=fp32. The default is chosen from the detected arch.
        let use_tc = gpu.tc_capable() && std::env::var("FERRIX_GEMM").map(|v| v != "fp32").unwrap_or(true); // FERRIX_GEMM=tc64 pins the 64x64x32 tile (A side of A-B-A), =fp32 the CUDA-core kernel
        let s = gpu.stream.clone();
        let mut mem = Vec::new();
        mark(&gpu, &mut mem, "context and driver")?;
        let p = "model.language_model.";
        let q8 = use_tc && q8_mixers(&st.tensors);
        if cfg.q4.is_some() && (!use_tc || std::env::var("FERRIX_ATTN").is_ok_and(|v| v == "simple")) { return Err("Qwen4 needs a card with tensor cores (RTX 30 or later), and the flash attention kernel".into()); }
        // a step with guesses is one of the batched kinds, which need the flash attention path
        let on = draft && use_tc && std::env::var("FERRIX_ATTN").map_or(true, |v| v != "simple");
        let names = if on { draft::Names::of(st, &cfg) } else { None };
        let guesses = names.is_some();
        let here = |n: &str| (n.starts_with(p) || n == HEAD || guesses && n.starts_with("mtp.")) && layer_of(n).is_none_or(|i| (cfg.from..cfg.from + cfg.layers + usize::from(guesses)).contains(&i));
        let lent = |name: &str, n: usize, rows: Option<&[std::ops::Range<usize>]>| -> Option<W> {
            let w = lender?.matrix(name)?;
            match rows { None => w.rows(0..n), Some([r]) => w.rows(r.clone()), _ => None }
        };
        let table = format!("{p}embed_tokens.weight");
        // only the rows of the tokens at hand are read, so with experts the table does not take their memory; a tied one is the output matrix too
        let in_ram = cfg.moe.is_some() && st.tensors.contains_key(HEAD) && st.tensors.get(&table).is_some_and(|t| embed::Embed::takes(t.dtype));
        let upload = st.tensors.iter().filter(|(n, _)| here(n) && !(in_ram && **n == table))
            .filter(|(n, t)| lent(n, t.shape[0], cfg.rows_of(n).as_deref()).is_none())
            .map(|(n, t)| { let all = card_bytes(n, t.dtype, &t.shape, use_tc, q8); cfg.rows_of(n).map_or(all, |r| all / t.shape[0] * r.iter().map(|r| r.len()).sum::<usize>()) }).sum();
        check_weights(upload, gpu.vram_free()?)?;
        let wh = cfg.whole().clone();
        let mut weight_bytes = 0u64;
        let mat = |name: &str, dtype: Dtype, bytes: &[u8], n: usize, k: usize, planes: bool| W::load(&gpu, name, dtype, bytes, (n, k), planes, needs_half(name, use_tc));
        let raw = |name: &str, n: usize, k: usize| -> R<(Dtype, Cow<[u8]>)> {
            let t = st.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
            if t.shape != [n, k] { return Err(format!("{name}: expected [{n},{k}], got {:?} {:?}", t.dtype, t.shape).into()); }
            let bytes = head_order(&wh, st, name)?;
            if t.dtype == Dtype::F32 { return Ok((Dtype::F16, bytes.chunks_exact(4).flat_map(|b| f16_bits(f32::from_le_bytes([b[0], b[1], b[2], b[3]])).to_le_bytes()).collect::<Vec<u8>>().into())); }
            // `down` of the hyper-connections is as wide as Qwen4's streams, and has kernels for Q8_0 only
            let five = t.dtype == Dtype::Q5K;
            if guesses && layer_of(name) == Some(cfg.layers) && (q8 && five || t.dtype == Dtype::Q4K && cfg.q4.is_some() && k == wh.width()) { return Ok((Dtype::Q8_0, crate::gguf::to_q8(&bytes, five).into())); }
            Ok((t.dtype, bytes))
        };
        // the [n, k] matrix of the model, or the rows of it that this card holds
        let some = |name: &str, n: usize, k: usize, rows: Option<Vec<std::ops::Range<usize>>>| -> R<W> {
            if let Some(w) = lent(name, n, rows.as_deref()) { return Ok(w); }
            let (dtype, bytes) = raw(name, n, k)?;
            let planes = keeps_planes(name, dtype, n, k, use_tc, q8);
            let Some(rows) = rows else { return mat(name, dtype, &bytes, n, k, planes) };
            mat(name, dtype, &multi::pick(&bytes, dtype.bytes(k), &rows), rows.iter().map(|r| r.len()).sum(), k, planes)
        };
        let mut w = |name: &str, n: usize, k: usize| -> R<W> {
            let m = some(name, n, k, cfg.rows_of(name))?;
            weight_bytes += m.bytes() as u64;
            Ok(m)
        };
        let f = |name: &str| -> R<CudaSlice<f32>> {
            let all = f32s(&wh, st, name)?;
            let per = all.len() / st.tensors[name].shape[0];
            Ok(gpu.upload_verified(name, &cfg.rows_of(name).map_or_else(|| all.clone(), |r| multi::pick(&all, per, &r)))?)
        };
        // in_a then in_b stacked along N ([2 * lh, hd]) for the prefill GEMM, whole on both of two cards: it is that small. Not counted in weight_bytes.
        let cat = |a: &str, b: &str, n: usize, k: usize| -> R<W> {
            let ((da, va), (db, vb)) = (raw(a, n, k)?, raw(b, n, k)?);
            if da != db { return Err(format!("{a} is {da:?} and {b} is {db:?}: expected one type").into()); }
            mat(a, da, &[&*va, &*vb].concat(), 2 * n, k, keeps_planes(a, da, 2 * n, k, use_tc, q8))
        };
        // the sizes of the model
        let (hd, it, lh) = (wh.hidden, wh.inter, wh.lin_heads);
        if cfg.q4.is_some() && !in_ram { return Err(format!("{table}: Qwen4 takes IQ4_NL or Q8_0 only").into()); }
        let words = if in_ram { let (dtype, bytes) = raw(&table, wh.vocab, hd)?; let at = st.place(&table).ok_or("no place for the embedding table")?; Some(embed::Embed::new(InRam::of(&bytes, at, |_| {})?, dtype, hd)) } else { None };
        let embed = if in_ram { W { buf: s.null()?, n: wh.vocab, k: hd, dtype: Dtype::F32, half: None, lent: false } } else { w(&table, wh.vocab, hd)? };
        // a hyper-connection of Qwen4; `down` has `rows` rows in the file and gets rows of zeros up to a number that the quantized kernels take
        let hyper = |down: &str, rows: usize, up: &str| -> R<qwen4::Hc> {
            let ((n, k), (dtype, bytes)) = ((qwen4::LOW, wh.width()), raw(down, rows, wh.width())?);
            let mut bytes = bytes.into_owned();
            bytes.resize(dtype.bytes(n * k), 0);
            qwen4::Hc::new(mat(down, dtype, &bytes, n, k, keeps_planes(down, dtype, n, k, use_tc, q8))?, some(up, k, 256, None)?)
        };
        let mut more = 0; // bytes of those
        let mut layers = Vec::new();
        // the one that guesses is one more full-attention layer
        for i in 0..cfg.layers + usize::from(guesses) {
            let l = names.as_ref().filter(|_| i == cfg.layers).map_or_else(|| format!("{p}layers.{}.", cfg.from + i), |n| n.layer.clone());
            let mixer = if i < cfg.layers && cfg.linear[i] {
                let cd = wh.conv_dim();
                let vd = lh * LIN_DK;
                Mixer::Linear {
                    qkv: w(&format!("{l}linear_attn.in_proj_qkv.weight"), cd, hd)?,
                    z: w(&format!("{l}linear_attn.in_proj_z.weight"), vd, hd)?,
                    ab: cat(&format!("{l}linear_attn.in_proj_a.weight"), &format!("{l}linear_attn.in_proj_b.weight"), lh, hd)?,
                    conv_w: f(&format!("{l}linear_attn.conv1d.weight"))?,
                    a_log: f(&format!("{l}linear_attn.A_log"))?,
                    dt_bias: f(&format!("{l}linear_attn.dt_bias"))?,
                    norm_w: f(&format!("{l}linear_attn.norm.weight"))?,
                    out: w(&format!("{l}linear_attn.out_proj.weight"), hd, vd)?,
                }
            } else {
                Mixer::Attn {
                    q: w(&format!("{l}self_attn.q_proj.weight"), wh.heads * D_HEAD * 2, hd)?,
                    k: w(&format!("{l}self_attn.k_proj.weight"), wh.kv_heads * D_HEAD, hd)?,
                    v: w(&format!("{l}self_attn.v_proj.weight"), wh.kv_heads * D_HEAD, hd)?,
                    o: w(&format!("{l}self_attn.o_proj.weight"), hd, wh.heads * D_HEAD)?,
                    q_norm: f(&format!("{l}self_attn.q_norm.weight"))?,
                    k_norm: f(&format!("{l}self_attn.k_norm.weight"))?,
                    // the one that guesses keeps fewer tokens than it takes for the index to leave any out
                    index: if cfg.q4.is_none() || i == cfg.layers { None } else {
                        let ix = |part: &str| format!("{l}self_attn.indexer.{part}.weight");
                        Some(qwen4::Index { q: w(&ix("q_proj"), 512, hd)?, k: w(&ix("k_proj"), 128, hd)?, q_norm: f(&ix("q_layernorm"))?, k_norm: f(&ix("k_layernorm"))? })
                    },
                }
            };
            let hc = if cfg.q4.is_none() { None } else {
                let [a, b] = ["attn", "mlp"].map(|x| hyper(&format!("{l}{x}_hyper_connection.down_inject.weight"), 256 + qwen4::STREAMS, &format!("{l}{x}_hyper_connection.input_mix_weight_up.weight")));
                let hc = [a?, b?];
                more += hc[0].bytes() + hc[1].bytes();
                Some(hc)
            };
            let norms = if hc.is_some() { ["attn_hyper_connection.hc_norm", "mlp_hyper_connection.hc_norm"] } else { ["input_layernorm", "post_attention_layernorm"] };
            let route = match &cfg.moe {
                Some(_) => {
                    let mut rows = f32s(&wh, st, &format!("{l}mlp.gate.weight"))?;
                    rows.extend(f32s(&wh, st, &format!("{l}mlp.shared_expert_gate.weight"))?);
                    Some(moe::Route { layer: i as i32, w: gpu.upload_verified("router", &rows)? })
                }
                None => None,
            };
            let mlp = format!("{l}mlp.{}", if route.is_some() { "shared_expert." } else { "" });
            layers.push(Layer {
                in_norm: f(&format!("{l}{}.weight", norms[0]))?,
                post_norm: f(&format!("{l}{}.weight", norms[1]))?,
                gate: w(&format!("{mlp}gate_proj.weight"), it, hd)?,
                up: w(&format!("{mlp}up_proj.weight"), it, hd)?,
                down: w(&format!("{mlp}down_proj.weight"), hd, it)?,
                route,
                mixer,
                hc,
                cells: (i == cfg.layers).then_some(draft::CELLS),
            });
        }
        // one launch runs all of them, with one kernel
        for (i, l) in layers.iter().enumerate() {
            let mixer = match &l.mixer { Mixer::Linear { qkv, z, .. } => vec![qkv, z], Mixer::Attn { q, k, v, .. } => vec![q, k, v] };
            for ws in [mixer, vec![&l.gate, &l.up]] {
                if ws.iter().any(|w| w.dtype == Dtype::Q8_0) && ws.iter().any(|w| !w.as_q8()) { return Err(format!("layer {i} has {:?} side by side, which no kernel takes", ws.iter().map(|w| w.dtype).collect::<Vec<_>>()).into()); }
            }
        }
        let guess = if let Some(g) = &names {
            let layer = layers.pop().ok_or("no layer that guesses")?;
            let (dtype, both) = raw(&g.both, hd, 2 * hd)?;
            // its columns are the embedding's, then the hidden state's
            let half = |i: usize| -> R<W> {
                let row = dtype.bytes(hd);
                let bytes: Vec<u8> = both.chunks_exact(2 * row).flat_map(|r| &r[i * row..(i + 1) * row]).copied().collect();
                mat("eh_proj", dtype, &bytes, hd, hd, keeps_planes("eh_proj", dtype, hd, hd, use_tc, q8))
            };
            let top = if cfg.q4.is_some() { Some(hyper(&format!("{}nextn.hc_head_down.weight", g.layer), 256, &format!("{}nextn.hc_head_up.weight", g.layer))?) } else { None };
            Some((layer, draft::Parts { embed: half(0)?, hidden: half(1)?, embed_norm: f(&g.norms[0])?, hidden_norm: f(&g.norms[1])?, top_norm: f(&g.norms[2])?, top }))
        } else { None };
        let final_norm = f(&format!("{p}{}.weight", if cfg.q4.is_some() { "hyper_connection_mixer.hc_norm" } else { "norm" }))?;
        let q4 = match &cfg.q4 {
            Some(c) => {
                let (top, l) = (format!("{p}hyper_connection_mixer.input_mix_weight_"), format!("{p}layers.{}.ple.", c.layer));
                let top = hyper(&format!("{top}down.weight"), 256, &format!("{top}up.weight"))?;
                more += top.bytes();
                let v = |part: &str| f(&format!("{l}{part}.weight"));
                Some((top, qwen4::Ngram { key: w(&format!("{l}key_proj.weight"), wh.width(), hd)?, value: w(&format!("{l}value_proj.weight"), hd, hd)?, norm_key: v("norm_key")?, norm_query: v("norm_query")?, norm_out: v("norm_conv")?, conv: v("conv1d")? }))
            }
            None => None,
        };
        // a tied lm_head is the embedding: already counted once in weight_bytes by `w`, and it is read once per token
        let own = match &cfg.share {
            Some(s) => Some(match embed.rows(s.vocab.clone()) { Some(w) => w, None => some(&table, wh.vocab, hd, Some(vec![s.vocab.clone()]))? }),
            None if st.tensors.contains_key(HEAD) => Some(some(HEAD, wh.vocab, hd, None)?),
            None => None,
        };
        if let Some(t) = &own { weight_bytes = weight_bytes + t.bytes() as u64 - embed.bytes() as u64; }
        weight_bytes += more as u64;
        // inv_freq = 1 / theta^(2i/rot), computed in f32 like torch
        let half = cfg.rot_dim / 2;
        let inv: Vec<f32> = (0..half).map(|i| 1.0f32 / (cfg.rope_theta as f32).powf((2 * i) as f32 / cfg.rot_dim as f32)).collect();
        let inv_freq = gpu.upload_verified("inv_freq", &inv)?;

        let g = &gpu;
        let k = Kern {
            embed: g.func("embed_f32")?, embed_q: g.func("embed_q")?, embed_rows: g.func("embed_rows")?,
            qt: g.load_q_tiles()?,
            q: Q_KERNELS.iter().map(|v| Ok([g.func(&format!("q_gemv_{}", v.0))?, g.func(&format!("q_gemv3_{}", v.0))?, g.func(&format!("q_swiglu_{}", v.0))?])).collect::<R<Vec<_>>>()?,
            qs: QT_KERNELS.iter().map(|v| Ok((g.func_smem(&format!("qt_gemv_k{}", v.0), qt_smem(v.0, v.1, false))?, if v.2 > 0 { Some(g.func_smem(&format!("qt_swiglu_k{}", v.0), qt_smem(v.0, v.2, true))?) } else { None }))).collect::<R<Vec<_>>>()?,
            q8: Q8_KERNELS.iter().map(|v| Ok((g.func(&format!("q8_gemv_k{}", v.0))?, if v.2 { Some(g.func(&format!("q8_swiglu_k{}", v.0))?) } else { None }))).collect::<R<Vec<_>>>()?,
            rmsnorm: g.func("rmsnorm")?, split_cols: g.func("split_cols")?, rmsnorm_f: g.func("rmsnorm_fin")?, add_rms: g.func("add_rmsnorm_f32")?, rope: g.func("rope")?, kv_store: g.func("kv_store")?,
            attn_dec_part: g.func("attn_dec_part")?, attn_dec_merge: g.func("attn_dec_merge")?, rope_at: g.func("rope_at")?,
            attn: g.func("attn")?, attn_fa: g.func("attn_fa")?, sigmoid_gate: g.func("sigmoid_gate")?, swiglu: g.func("swiglu")?, add: g.func("add_f32")?, add_row: g.func("add_row")?,
            gemm: g.func("gemm")?, dn_scan_keep: g.func("dn_scan_keep")?, count_diff: g.func("count_diff")?, conv_silu: g.func("conv_silu")?, conv_state: g.func("conv_state")?, conv_step: g.func("conv_step")?,
            deltanet: g.func("deltanet")?, deltanet_1: g.func("deltanet_1")?, tcv: g.load_tc_variants()?, dual: g.load_dual_variants()?, reduce: g.func("splitk_reduce")?, gvs: [(4, "gvs_w8_k4"), (8, "gvs_w8_k8"), (10, "gvs_w8_k10")].iter().map(|&(kc, n)| g.func(n).map(|f| (kc, f))).collect::<R<Vec<_>>>()?, gemv_v: GEMV_VARIANTS.iter().map(|v| g.func(v.0)).collect::<Result<Vec<_>, _>>()?, dn_prep: g.func("dn_prep_qkv")?, dn_conv_prep: g.func("dn_conv_prep")?, dn_chunk: g.func("dn_chunk")?, scan: SCAN_VARIANTS.iter().map(|v| g.func(v.0)).collect::<Result<Vec<_>, _>>()?, gated_rmsnorm: g.func(if cfg.q4.is_some() { "gated_rmsnorm_sigmoid" } else { "gated_rmsnorm" })?, heads_to_file: g.func("heads_to_file")?, argmax: g.func("argmax_f32")?, gemv_f: GEMV_VARIANTS.iter().map(|v| if v.0 == "gemv" { g.func("lm_head_f32") } else { g.func(&format!("{}_f", v.0)) }).collect::<Result<Vec<_>, _>>()?,
            word_sum: g.func("word_sum")?,
        };
        if gpu.tc_capable() {
            k.attn_fa.set_attribute(cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, FA_SMEM as i32)?;
        }
        let z = |n: usize| -> R<CudaSlice<u16>> { Ok(s.alloc_zeros::<u16>(n)?) };
        // the sizes of this card
        let (hv, cd, it, lh) = (cfg.heads * D_HEAD, cfg.conv_dim(), cfg.inter, cfg.lin_heads);
        let all = cfg.share.as_ref().map_or(0, |s| s.widest());
        let experts = cfg.moe.is_some();
        let tdn = |tmax: usize| if experts { tmax.min(TMAX) } else { tmax };
        // what others use of the DeltaNet's buffers for all tokens of a call: Qwen4's streams, and the experts' rows (moe::RowsOut)
        let streams = if cfg.q4.is_some() { cfg.width() } else { 0 };
        let (outs, mids) = cfg.moe.as_ref().map_or((0, 0), |m| (moe::USED_MAX / 4 * hd, moe::USED_MAX * m.inter / 2));
        // with experts memory matters most: what the attention needs for `tmax` tokens fits into buffers that it does not use otherwise
        let shared = experts && 2 * outs >= 2 * hv && 2 * mids >= hv;
        // `from`: a Space, and the first byte of it that is free; `other`: a set whose logits these are too
        let ngrams = st.tensors.get(qwen4::TABLE).map_or(0, |t| qwen4::words(t.dtype));
        let bufs = |tmax: usize, from: Option<(u64, &Cell<usize>)>, other: Option<&Bufs>| -> R<Bufs> {
            let tdn = tdn(tmax);
            let (z, f, apart) = (|n: usize| zeros::<u16>(&s, from, n), |n: usize| zeros::<f32>(&s, from, n), |n: usize| if shared { Ok(s.null::<u16>()?) } else { zeros::<u16>(&s, from, n) });
            // the scores of the index for a step's tokens, in a set for steps only
            let scores = if cfg.q4.is_some() { BATCH_MAX * cfg.max_pos.div_ceil(4) } else { 0 };
            let mut b = Bufs {
            turn: zeros::<i32>(&s, from, 3 * tmax)?,
            tok: zeros::<i32>(&s, from, (tmax * (1 + ngrams)).max(if in_ram { BATCH_MAX * (4 + ngrams + hd) } else { 0 }))?, h: f(tmax * cfg.width())?, xn: z(tmax * hd)?, tmp: z(tmax * hd)?,
            qkv: z((tdn * cd).max(tmax * streams))?, conv: z((tdn * cd).max(tmax * streams))?, z: z(tdn * lh * LIN_DK)?, a: z(tdn * lh)?, bb: z(tdn * lh)?, ab: z(tdn * 2 * wh.lin_heads)?,
            dn: z(tdn * lh * LIN_DK)?, gn: z(tdn * lh * LIN_DK)?,
            qg: apart(tmax * hv * 2)?, q: apart(tmax * hv)?, kp: z(tmax * cfg.kv_heads * D_HEAD)?, vp: z(tmax * cfg.kv_heads * D_HEAD)?,
            att: apart(tmax * hv)?, att2: apart(tmax * hv)?,
            mg: z(tmax * it)?, mu: z(tmax * it)?, ma: z(tmax * it)?,
            dq: f((lh * tdn * LIN_DK).max(tmax * outs).max(scores))?, dk: f((lh * tdn * LIN_DK).max(tmax * outs))?, dv: f((lh * tdn * LIN_DK).max(tmax * outs))?,
            du: f((lh * tdn * LIN_DK).max(tmax * outs))?, dw: f(lh * tdn * LIN_DK)?,
            dg: f(lh * tdn)?, dbeta: f(lh * tdn)?, dcum: f(lh * tdn)?,
            daq: f((lh * tdn * 64).max(tmax * mids))?, dcl: f(lh * tdn.div_ceil(64))?,
            last: z(hd)?, last_n: z(hd)?,
            // SAFETY: a set lives as long as the others (Engine)
            logits: match other { Some(o) => unsafe { lend(&o.logits, 0..o.logits.len()) }, None => f(cfg.vocab)? }, next: match other { Some(o) => unsafe { lend(&o.next, 0..1) }, None => zeros::<i32>(&s, from, 1)? },
            all: z((tmax * all).max(1))?,
            lo: z(if cfg.q4.is_some() { tmax * qwen4::LOW } else { 1 })?,
            shared: false,
            guest: other.is_some(),
            placed: from.is_some(),
        };
            if shared {
                let n = tmax * hv;
                // SAFETY: inside the buffer (above), which lives as long as `b`; Drop for Bufs lets go of the parts first
                let part = |of: &CudaSlice<f32>, at: usize, n: usize| { assert!((at + n) * 2 <= of.len() * 4); unsafe { s.upgrade_device_ptr::<u16>(of.device_ptr(&s).0 + at as u64 * 2, n) } };
                (b.qg, b.q, b.att, b.att2) = (part(&b.dv, 0, 2 * n), part(&b.du, 0, n), part(&b.du, n, n), part(&b.daq, 0, n));
                b.shared = true;
            }
            Ok(b)
        };
        mark(&gpu, &mut mem, "weights")?;
        // before anything is sized: the saved states come out of the context
        let saved = if lender.is_none() { saves(&gpu, &cfg)? } else { Vec::new() };
        let use_chunked = std::env::var("FERRIX_DELTANET").map(|v| v != "seq").unwrap_or(true); // dev override for A-B-A
        let use_fa = std::env::var("FERRIX_ATTN").map(|v| v != "simple").unwrap_or(true); // dev override for A-B-A
        s.synchronize()?;
        let kv_bytes = kv_bytes(&cfg, cfg.linear.iter().filter(|x| !**x).count());
        // Longer calls are up to 3% faster, but not worth a shorter context: the buffers shrink until the model's full context fits next to them.
        // The size asked for with --ctx does not count here, so that one model has one tune table on a card.
        // With experts long calls matter most: each call copies the experts that are not on the card once, whatever its length.
        let mut cap = if lender.is_some() { CHUNK_STEP } else if let Beside::Decoder = beside { TMAX } else if use_tc && cfg.moe.is_some() { TMAX_CAP } else if use_tc { call_cap(gpu.info.sms as usize) } else { TMAX }; // without tensor cores nothing is timed and calls stay at CHUNK_REF
        // With experts and slots only the buffers for steps and for short prompts stay: the experts have the memory of the others until a long prompt comes.
        let (mut sets, mut big) = (Vec::new(), None);
        let (b, tmax) = if experts && nslots > 1 {
            let first = bufs(SETS[0], None, None)?;
            let space = Space::new(&gpu, 8 << 30)?;
            sets.push(Set { rows: SETS[0], b: None, bytes: 0 });
            for (i, rows) in SETS.into_iter().enumerate().skip(1) {
                let end = Cell::new(0);
                let b = bufs(rows, (i >= BIG).then_some((space.at(), &end)), Some(&first))?;
                sets.push(Set { rows, b: Some(b), bytes: end.get() });
            }
            big = Some(space);
            (first, SETS[SETS.len() - 1])
        } else { loop {
            let tmax = cap.max(chunk.unwrap_or(0).next_multiple_of(TMAX));
            let b = bufs(tmax, None, None);
            // with experts the longest calls matter more than the context, whose memory comes from the experts
            if cap <= TMAX || (b.is_ok() && (experts || pick_ctx(None, cfg.max_pos, kv_bytes, gpu.vram_free()?, usize::MAX)? == cfg.max_pos)) { break (b?, tmax); }
            drop(b);
            s.synchronize()?; // freed memory leaves the pool only here; else the smaller buffers would land in the big blocks and keep all of them
            cap /= 2;
        } };
        mark(&gpu, &mut mem, "prefill buffers")?;
        let stage = if experts { Some(s.alloc_zeros::<u8>(2 * cfg.state_most())?) } else { None };
        let batch = if nslots > 1 || cfg.q4.is_some() || guesses {
            // the batched decode is the flash-attention path's: split-KV attention
            if !use_fa || wh.hidden % 256 != 0 || wh.inter % 256 != 0 { return Err(format!("--slots {nslots}: this model and these settings run with one slot only").into()); }
            let rows = if !guesses { nslots.min(BATCH_MAX) } else if nslots == 1 { draft::ROWS } else { BATCH_MAX };
            Some(Batch {
                tabs: Vec::new(),
                gemv: (2..=rows).map(|b| -> R<_> { Ok([gpu.func(&format!("gvb{b}"))?, gpu.func(&format!("gvb{b}_f"))?, gpu.func(&format!("gvbs{b}"))?]) }).collect::<R<Vec<_>>>()?,
                rope: gpu.func("rope_s")?, kv_store: gpu.func("kv_store_s")?, attn: gpu.func("attn_s")?, dec_part: gpu.func("attn_dec_part_s")?,
                dec_merge: gpu.func("attn_dec_merge_s")?, conv_step: gpu.func("conv_step_s")?, deltanet: gpu.func("deltanet_s")?,
                last_n: z(rows * hd)?, logits: s.alloc_zeros::<f32>(rows * cfg.vocab)?, next: s.alloc_zeros::<i32>(rows)?,
                part: s.alloc_zeros::<f32>(rows * dec_part_len(cfg.heads))?, shift: s.alloc_zeros::<i32>(nslots)?, graphs: Default::default(),
            })
        } else {
            None
        };
        let mut saved = Some(saved);
        let slots = (0..nslots).map(|_| Slot { st: Vec::new(), graphs: [None, None], held: Vec::new(), pics: Vec::new(), shift: 0, log: Vec::new(), saved: saved.take().unwrap_or_default(), ahead: false, given: 0, live: false, kv: None, backed: 0, idle: None, away: None }).collect();
        // with experts the saved states of all slots go to RAM, once there are some
        let aside = if cfg.moe.is_some() { nslots * SAVED_STATES * cfg.state_at(cfg.states()) } else { 0 };
        let moe = cfg.moe.map(|m| moe::Moe::load(&gpu, st, m, wh.hidden, cfg.from..cfg.from + cfg.layers, guesses, use_path(st, &(cfg.from..cfg.from + cfg.layers)), aside)).transpose()?;
        // the table of Qwen4 takes RAM that the experts left
        let q4 = match (q4, &cfg.q4) { (Some((top, ngram)), Some(c)) => Some(qwen4::Parts::new(&gpu, st, c, (top, ngram), aside)?), _ => None };
        let trade = if cfg.share.is_some() { Some(multi::Trade::new(&gpu, batch.as_ref().map_or(1, |b| b.next.len()))?) } else { None };
        let cfg_moe = cfg.moe.is_some();
        let drafts = if guesses { Some(draft::Kernels::new(&gpu, cfg.q4.is_some())?) } else { None };
        let core = Core { file_heads: file_heads(&wh, st), gpu, k, drafts, prof: Prof::default(), cfg, embed, words, table: own, moe, q4, trade, final_norm, inv_freq, layers, max_ctx: 0, cap, tmax, tdn: tdn(tmax), stage, use_tc, use_chunked, use_fa, ws: RefCell::new(s.null()?), dec_partials: RefCell::new(s.null()?), tune: HashMap::new(), q_tune: HashMap::new(), tune_log: Vec::new(), scan_pick: HashMap::new(), gemv_pick: HashMap::new(), q_pick: HashMap::new(), batched: false, dual_pick: HashMap::new(), gemv_detail: Vec::new(), read_gbs: 0.0, scan_detail: Vec::new(), tune_detail: Vec::new(), tune_ms: 0.0, weight_bytes,
            // the time of a call depends on the experts it finds on the card: nothing to tune, and a long call copies the fewest
            pin: chunk.or(cfg_moe.then_some(cap)), calls: Vec::new(), mem, steer: Vec::new() };
        let use_graph = std::env::var("FERRIX_GRAPH").map(|v| v != "off").unwrap_or(true); // dev override for A-B-A
        let draft = guess.map(|(layer, parts)| draft::Draft::new(&core.gpu, layer, parts, core.cfg.width(), nslots)).transpose()?;
        let tower = if core.cfg.from > 0 || lender.is_some() { None } else { vision::Tower::open(&core.gpu, st, core.cfg.hidden).unwrap_or_else(|e| { eprintln!("ferrix: no pictures: {e}"); None }) };
        if draft.is_some() { eprintln!("ferrix: this model guesses its next tokens, and checks them in the same step"); }
        Ok(Self { core, b, sets, set: 0, big, open: Vec::new(), loose: false, calm: 0, row_ends: Vec::new(), slots, batch, draft, diff: s.null()?, use_graph, sampler: None, editor: None, fed: false, given: Vec::new(), tail: None, next: None, all_logits: None, lent: lender.map_or(0..0, |l| l.core.cfg.from..l.core.cfg.from + l.core.cfg.layers), decoder: None, tower, park: Default::default(), _watch: None, shelf: None })
    }

    /// The matrix that was loaded from the tensor `name`, if it was loaded as it is.
    fn matrix(&self, name: &str) -> Option<&W> {
        // the layer that guesses is not among them, whatever its number
        let part = name.strip_prefix("model.language_model.")?.split('.').rev().find(|p| *p != "weight")?;
        if part == "embed_tokens" { return Some(&self.core.embed); }
        let l = self.core.layers.get(layer_of(name)?.checked_sub(self.core.cfg.from)?)?;
        match (part, &l.mixer) {
            ("gate_proj", _) => Some(&l.gate),
            ("up_proj", _) => Some(&l.up),
            ("down_proj", _) => Some(&l.down),
            ("in_proj_qkv", Mixer::Linear { qkv, .. }) => Some(qkv),
            ("in_proj_z", Mixer::Linear { z, .. }) => Some(z),
            ("out_proj", Mixer::Linear { out, .. }) => Some(out),
            ("q_proj", Mixer::Attn { q, .. }) => Some(q),
            ("k_proj", Mixer::Attn { k, .. }) => Some(k),
            ("v_proj", Mixer::Attn { v, .. }) => Some(v),
            ("o_proj", Mixer::Attn { o, .. }) => Some(o),
            _ => None,
        }
    }

    /// Bytes per token of the KV cache that this engine allocates.
    fn kv_token(&self) -> usize {
        let c = &self.core.cfg;
        kv_bytes(c, (0..c.layers).filter(|i| !c.linear[*i] && !self.lent.contains(&(c.from + i))).count())
    }

    /// Bytes of the DeltaNet and conv states of a slot with `saved` saved ones.
    fn state_bytes(&self, saved: usize) -> usize {
        let c = &self.core.cfg;
        let ngram = if c.q4.is_some() { (1 + saved) * qwen4::PAST * c.width() * 2 } else { 0 };
        let (tail, guesses) = if self.draft.is_some() { (draft::TAIL, draft::slot_bytes(c)) } else { (DN_TAIL, 0) };
        c.linear.iter().filter(|x| **x).count() * ((1 + saved) * (c.conv_dim() * 3 * 2 + c.lin_heads * LIN_DK * LIN_DK * 4) + c.lin_heads * tail * 4) + ngram + guesses
    }

    /// The context that fits here, or `want` if it does, for this engine and for one that decodes on the same card.
    fn room(&self, want: Option<usize>, decoder: Option<&Engine>) -> R<usize> {
        let c = &self.core;
        let smem_keys = if c.use_tc && c.use_fa { usize::MAX } else { (c.gpu.smem_optin()? - ATTN_STATIC_SMEM) / 4 };
        let (kv, st) = decoder.map_or((0, 0), |d| (d.kv_token(), d.state_bytes(0)));
        // live and saved states of one slot, and what the sampler takes per row
        let state = self.state_bytes(SAVED_STATES) + st + c.cfg.vocab * 8;
        // the KV cache takes its memory from the experts when a text needs it, and `open` sees how much that can be
        if c.moe.is_some() { return if want.is_some_and(|n| n > c.cfg.max_pos) { pick_ctx(want, c.cfg.max_pos, 1, usize::MAX, usize::MAX).map_err(Into::into) } else { Ok(want.unwrap_or(0)) }; }
        // the tuner prefills prompts of one of the longest calls, so the context must hold one
        let pictures = self.tower.as_ref().map_or(0, |t| t.bytes(vision::ROOM));
        Ok(slot_ctx(want, c.cfg.max_pos, self.kv_token() + kv, c.gpu.vram_free()?.saturating_sub(st + pictures), smem_keys, self.slots.len(), state, c.tmax)?)
    }

    /// The second step of loading: the slots, with `max_ctx` tokens of context each. `lender` as in `begin`: its slots have the KV cache of its layers.
    /// With experts `max_ctx` is what the user asks for, 0: as many as fit.
    fn open(&mut self, max_ctx: usize, lender: Option<&Engine>) -> R {
        let (kv_token, fulls) = (self.kv_token(), self.fulls());
        let Engine { core: c, slots, batch, draft, diff, sets, .. } = self;
        let (gpu, cfg) = (&c.gpu, &c.cfg);
        let s = gpu.stream.clone();
        let z = |n: usize| -> R<CudaSlice<u16>> { Ok(s.alloc_zeros::<u16>(n)?) };
        let (cd, lh) = (cfg.conv_dim(), cfg.lin_heads);
        c.ws = RefCell::new(s.alloc_zeros::<f32>(SPLITK_WS_FLOATS)?);
        c.dec_partials = RefCell::new(s.alloc_zeros::<f32>(dec_part_len(cfg.heads))?);
        *diff = s.alloc_zeros::<i32>(1)?;
        // where steps have guesses, the states keep what lets them take a wrong one back
        let (tail, lost) = if draft.is_some() { (draft::TAIL, draft::GUESSES) } else { (DN_TAIL, 0) };
        // first what every slot always has: the rest of the card is for the experts and for texts
        let mut states = slots.iter().map(|_| -> R<_> {
            let mut all = cfg.linear.iter().filter(|x| **x).map(|_| -> R<_> { Ok(LState::Lin { conv: z(cd * (3 + lost))?, s: s.alloc_zeros::<f32>(lh * (LIN_DK * LIN_DK + tail))? }) }).collect::<R<Vec<_>>>()?;
            if cfg.q4.is_some() { all.push(LState::Lin { conv: z((qwen4::PAST + lost) * cfg.width())?, s: s.alloc_zeros::<f32>(2)? }); }
            Ok(all.into_iter())
        }).collect::<R<Vec<_>>>()?;
        if let Some(d) = draft { d.open(gpu, cfg, slots.len())?; }
        let mut max_ctx = max_ctx;
        if let Some(m) = &mut c.moe {
            s.synchronize()?;
            m.open(c.tmax, VRAM_RESERVE, kv_token)?;
            // every slot can have all of its context at the same time, and a long prompt its buffers; the pieces of a K, a V and an index begin where they like
            let room = m.memory().saturating_sub(sets.iter().map(|s| s.bytes.next_multiple_of(PIECE)).max().unwrap_or(0)) / slots.len();
            let fit = room.saturating_sub(fulls * if cfg.q4.is_some() { 5 } else { 2 } * PIECE) / kv_token / KV_STEP * KV_STEP;
            if max_ctx.max(c.tmax) > fit { return Err(format!("a context of {} tokens for each of {} slots does not fit: {fit} do", max_ctx.max(c.tmax), slots.len()).into()); }
            max_ctx = if max_ctx == 0 { fit.min(cfg.max_pos) } else { max_ctx.max(c.tmax) };
        }
        let keys = max_ctx * D_HEAD;
        c.max_ctx = max_ctx;
        if !(c.use_tc && c.use_fa) && 4 * max_ctx + ATTN_STATIC_SMEM > 48 * 1024 { // past the default limit the simple kernel must opt in
            c.k.attn.set_attribute(cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 4 * max_ctx as i32)?;
        }
        for (i, slot) in slots.iter_mut().enumerate() {
            if c.moe.is_some() { slot.kv = Some(Space::new(gpu, cfg.kv_at(max_ctx, fulls))?); }
            // the `n`-th K and V of the slot, in its Space
            let theirs_at = |n: usize| -> LState {
                let (at, [k, v]) = (slot.kv.as_ref().unwrap().at() + cfg.kv_at(max_ctx, n) as u64, cfg.kv_len(max_ctx));
                // SAFETY: reserved; Engine::back_kv gets memory for the tokens that a launch reads or writes, and Drop for Engine does not free these
                unsafe { LState::Attn { k: s.upgrade_device_ptr(at, k), v: s.upgrade_device_ptr(at + (k * 2).next_multiple_of(PIECE) as u64, v) } }
            };
            let mut full = 0;
            for li in 0..cfg.layers {
                let theirs = lender.and_then(|l| l.slots[i].st.get((cfg.from + li).checked_sub(l.core.cfg.from)?));
                slot.st.push(match theirs {
                    _ if cfg.linear[li] => states[i].next().ok_or("no state for a recurrent layer")?,
                    _ if slot.kv.is_some() => { full += 1; theirs_at(full - 1) }
                    // SAFETY: the engine that decodes for another one is dropped with it (multi::Decoder), and does not free these (Drop for Engine)
                    Some(LState::Attn { k, v }) => { let r = cfg.first_kv() * keys..(cfg.first_kv() + cfg.kv_heads) * keys; unsafe { LState::Attn { k: lend(k, r.clone()), v: lend(v, r) } } }
                    _ => LState::Attn { k: z(cfg.kv_heads * keys + if cfg.q4.is_some() { qwen4::index_len(max_ctx) } else { 0 })?, v: z(cfg.kv_heads * keys)? },
                });
            }
            slot.st.extend(&mut states[i]);
            if i > 0 && lender.is_none() { slot.saved = saves(gpu, cfg)?; }
        }
        if let Some(bt) = batch {
            // that of the layer that guesses is the last one
            for li in 0..slots[0].st.len() + usize::from(draft.is_some()) {
                let (a, b): (Vec<u64>, Vec<u64>) = slots.iter().enumerate().map(|(i, sl)| match sl.st.get(li).unwrap_or_else(|| &draft.as_ref().unwrap().st[i]) {
                    LState::Lin { conv, s: st } => (conv.device_ptr(&s).0, st.device_ptr(&s).0),
                    LState::Attn { k, v } => (k.device_ptr(&s).0, v.device_ptr(&s).0),
                }).unzip();
                bt.tabs.push((gpu.upload_verified("slot table", &a)?, gpu.upload_verified("slot table", &b)?));
            }
        }
        Ok(s.synchronize()?)
    }

    /// Pairs of K and V in a slot.
    fn fulls(&self) -> usize { self.core.cfg.linear.iter().filter(|x| !**x).count() }

    /// With experts: have memory for the first `n` tokens of the KV cache of slot `slot`, and some behind them.
    fn back_kv(&mut self, slot: usize, n: usize) -> R {
        let full = self.fulls();
        let (c, sl) = (&self.core, &mut self.slots[slot]);
        sl.idle = None;
        // read_begin has brought it back if it is wanted
        if sl.away.take().is_some() { sl.cut(0); }
        let (Some(m), Some(kv)) = (&c.moe, &mut sl.kv) else { return Ok(()) };
        if (n + KV_SPARE).min(c.max_ctx) <= sl.backed { return Ok(()); }
        let n = c.cfg.kv_step(n, c.max_ctx);
        m.back(kv, &c.cfg.kv_parts(c.max_ctx, full, n))?;
        sl.backed = n;
        Ok(())
    }

    /// Slot `slot` holds no more than `n` tokens from now on: the experts can have the memory behind them.
    fn trim(&mut self, slot: usize, n: usize) -> R {
        let full = self.fulls();
        let (c, sl) = (&self.core, &mut self.slots[slot]);
        let (Some(m), Some(kv)) = (&c.moe, &mut sl.kv) else { return Ok(()) };
        let n = if n == 0 { 0 } else { c.cfg.kv_step(n, c.max_ctx) };
        if n >= sl.backed { return Ok(()); }
        m.keep(kv, &c.cfg.kv_parts(c.max_ctx, full, n))?;
        (sl.backed, self.loose, self.calm) = (n, true, 0);
        Ok(())
    }

    /// The experts get what texts and prompt calls left: `now`, or once CALM steps went by without either.
    fn tidy(&mut self, now: bool) -> R {
        if self.core.moe.is_none() || !self.loose && self.resting().is_none() { return Ok(()); }
        self.calm += 1;
        if !now && self.calm < CALM || self.open.iter().any(|c| c.set >= BIG) { return Ok(()); }
        if let Some(slot) = self.resting() {
            self.send_away(slot)?;
            self.calm = CALM; // the next one in the next step
            return Ok(());
        }
        let Some(m) = &self.core.moe else { return Ok(()) };
        if let Some(big) = &mut self.big { m.keep(big, &[])?; }
        self.loose = false;
        m.fill()
    }

    /// The buffers for `t` rows, 1: those of the steps. They are Engine::b from now on.
    fn take_set(&mut self, t: usize) -> R<usize> {
        if self.sets.is_empty() { return Ok(0); }
        let i = if t == 1 { 0 } else { self.free_set(t).ok_or_else(|| format!("no buffers for a prompt call of {t} tokens"))? };
        if i >= BIG {
            let (m, big) = (self.core.moe.as_ref().ok_or("no experts")?, self.big.as_mut().ok_or("no memory for long calls")?);
            m.back(big, std::slice::from_ref(&(0..self.sets[i].bytes)))?;
            (self.loose, self.calm) = (true, 0);
        }
        self.use_set(i);
        Ok(i)
    }

    /// The smallest buffers for a prompt call of `t` tokens that no call has which stopped on its way.
    fn free_set(&self, t: usize) -> Option<usize> { (1..self.sets.len()).find(|&i| self.sets[i].rows >= t && !self.open.iter().any(|c| c.set == i || c.set >= BIG && i >= BIG)) }

    fn use_set(&mut self, i: usize) {
        if self.sets.is_empty() || i == self.set { return; }
        let Some(b) = self.sets[i].b.take() else { return };
        self.sets[self.set].b = Some(std::mem::replace(&mut self.b, b));
        self.set = i;
    }

    /// Before a decode step of a token at `pos` in each of `lanes` (slot, pos).
    fn before_step(&mut self, lanes: impl Iterator<Item = (usize, usize)>) -> R {
        if self.core.moe.is_none() { return Ok(()); }
        for (slot, pos) in lanes { self.back_kv(slot, pos + 1)?; }
        self.tidy(false)?;
        self.take_set(1).map(|_| ())
    }

    /// Whether steps take the kernels for several rows, for one request too (Core::batched), when there are `slots`.
    fn batches(&self, slots: usize) -> bool { (slots > 1 || self.draft.is_some()) && self.core.use_tc }

    /// The last step of loading.
    fn tune(&mut self, chunk: Option<usize>) -> R {
        self.tune_at_load(chunk)?;
        if self.batches(self.slots.len()) {
            // after the tuning, whose table is the same for any number of slots; its decode graphs hold the other kernels
            self.core.batched = true;
            self.slots[0].graphs = [None, None];
            if let Some(bt) = &mut self.batch { bt.graphs = Default::default(); }
        }
        if self.draft.is_some() { self.tune_draft(); }
        if let Some(m) = &self.core.moe {
            let mut all = vec![m.kept()];
            if let Some(w) = &self.core.words { all.push(w.ram.clone()); }
            if let Some(t) = self.core.q4.as_ref().and_then(qwen4::Parts::in_ram) { all.push(t); }
            self._watch = Some(Watch::over(all)?);
        }
        self.warm()
    }

    /// With experts: read the first tokens of the vocabulary, short pieces that every text has, so that experts in much use are on the card when a prompt comes.
    /// And time a short call, which is all that a prompt may take between two steps of answers until longer ones are known.
    pub fn warm(&mut self) -> R {
        if self.core.moe.is_none() { return Ok(()); }
        let toks: Vec<u32> = (0..TMAX as u32).collect();
        self.forward(0, &toks, 0, false, None)?;
        let t = std::time::Instant::now();
        self.forward(0, &toks[..CHUNK_STEP], 0, false, None)?;
        self.core.time_call(CHUNK_STEP, t.elapsed());
        self.reset(0)?;
        // the next prompt goes here and needs a step at least
        self.trim(0, 1)?;
        self.loose = true;
        self.tidy(true)?;
        if let Some(m) = &self.core.moe {
            let t = std::time::Instant::now();
            m.recall()?;
            eprintln!("ferrix: the experts that texts use most are on the card, in {:.1} s", t.elapsed().as_secs_f64());
        }
        Ok(())
    }

    /// Tuning at load: replay a table (FERRIX_TUNE_FILE, or the per-GPU cache when its fingerprint matches), or time everything and
    /// cache it (issue #36). The prefill calls come from the table, or are timed here unless `chunk` pins the chunk (issue #81).
    fn tune_at_load(&mut self, chunk: Option<usize>) -> R {
        if !(self.core.use_tc && std::env::var("FERRIX_GEMM").map(|v| v == "tc" || v.is_empty()).unwrap_or(true)) {
            return Ok(());
        }
        if let Ok(path) = std::env::var("FERRIX_TUNE_FILE") {
            self.load_tuning(&path)?;
            eprintln!("ferrix: GEMM/scan tuning replayed from {path} ({} tile choices, no timing)", self.core.tune.len());
            return Ok(());
        }
        // Per-GPU cache (issue #36): a card + kernel build seen before replays its table, no timing.
        let cache = tune_cache_path(&self.core.gpu.info, &self.core.cfg, self.core.cap);
        // Guard: a cached table is replayed only if a fixed forward reproduces the fingerprint stored with it.
        // A mismatch (other model, changed picks, or a nondeterministic result) re-tunes.
        if let Some(p) = cache.as_ref().filter(|p| p.exists()) {
            match self.load_tuning(&p.to_string_lossy()) {
                Err(m) => eprintln!("ferrix: tuning cache {} cannot be read ({m}); re-tuning", p.display()),
                Ok(calls_in_file) => {
                    let stored = cache_fingerprint(p);
                    let stored_dec = cache_field(p, "decode_fingerprint");
                    let now = format!("{:016x}", self.fingerprint()?);
                    let now_dec = format!("{:016x}", self.guard_decode_fingerprint()?);
                    // a table without measured prefill calls is stale: they are replayed with the rest (unless the chunk is pinned)
                    if stored.as_deref() == Some(now.as_str()) && stored_dec.as_deref() == Some(now_dec.as_str()) && (calls_in_file || chunk.is_some()) {
                        eprintln!("ferrix: GEMM/scan/GEMV tuning replayed from cache {} (no timing, fingerprint {now} and decode fingerprint {now_dec} match; delete it to re-tune)", p.display());
                        return Ok(());
                    }
                    eprintln!("ferrix: tuning cache {} fingerprint mismatch (stored {stored:?}, now {now}; decode stored {stored_dec:?}, now {now_dec}; prefill calls in file: {calls_in_file}); re-tuning", p.display());
                }
            }
            self.clear_tuning();
        }
        eprintln!("ferrix: timing the kernels for this model and card; this takes a while on the first launch");
        self.take_set(self.core.cap)?;
        self.autotune()?;
        self.autotune_dual()?;
        if self.core.use_chunked { self.autotune_scan()?; }
        self.autotune_gemv()?;
        if chunk.is_none() && self.core.moe.is_none() { self.autotune_calls()?; }
        // a pinned run writes no cache: a cache file always holds the prefill calls
        if let Some(p) = cache.filter(|_| chunk.is_none()) {
            let mut row = crate::metrics::header("cache", "autotune", &self.core.gpu.info, &self.core.gpu.module_kind);
            row["gemm_tuning"] = crate::tuning_json(self);
            row["fingerprint"] = Value::from(format!("{:016x}", self.fingerprint()?));
            row["decode_fingerprint"] = Value::from(format!("{:016x}", self.guard_decode_fingerprint()?));
            if let Some(dir) = p.parent() { std::fs::create_dir_all(dir)?; }
            // temp file in the same folder, then rename: a crash mid-write never leaves a truncated table at the cache path
            let tmp = p.with_extension(format!("json.tmp{}", std::process::id()));
            std::fs::write(&tmp, format!("{row}\n"))?;
            if let Err(e) = std::fs::rename(&tmp, &p) { let _ = std::fs::remove_file(&tmp); return Err(e.into()); }
        }
        eprintln!("ferrix: GEMM autotune picked {} tile choices for {} shapes in {:.0} ms (see docs/ARCHITECTURE.md)", self.core.tune_detail.len(), self.core.tune_detail.iter().map(|r| (&r.launch, r.n, r.k)).collect::<std::collections::HashSet<_>>().len(), self.core.tune_ms);
        Ok(())
    }

    /// Zero the recurrent and conv state for a new sequence. The KV cache is not cleared: attention never reads past the tokens stored so far,
    /// and clearing a full-context cache would add milliseconds to every prompt.
    pub fn reset(&mut self, slot: usize) -> R {
        self.drop_leg(slot);
        let s = self.core.gpu.stream.clone();
        (self.slots[slot].ahead, self.slots[slot].live) = (false, false);
        if let Some(d) = &mut self.draft { d.forget(slot); }
        for l in self.slots[slot].st.iter_mut() {
            match l {
                LState::Lin { conv, s: st } => { s.memset_zeros(conv)?; s.memset_zeros(st)?; }
                LState::Attn { .. } => {}
            }
        }
        if let Some(n) = &mut self.next { n.e.reset(slot)?; }
        self.place(slot, &[])
    }

    /// Estimated bytes moved per decoded token at context length `ctx` (weights + recurrent state + KV read).
    pub fn decode_bytes(&self, ctx: usize) -> u64 {
        if let Some(d) = &self.decoder { return d.e.decode_bytes(ctx); }
        let c = &self.core.cfg;
        let nlin = c.linear.iter().filter(|x| **x).count() as u64;
        let natt = c.layers as u64 - nlin;
        let state = nlin * dn_token_bytes(c.lin_heads);
        let kv = natt * 2 * (c.kv_heads * ctx * D_HEAD * 2) as u64;
        self.core.weight_bytes + state + kv + self.next.as_ref().map_or(0, |n| n.e.decode_bytes(ctx))
    }

    /// Adds the bits of the logits to `h`: what the identity checks compare.
    fn hash_logits(&mut self, h: &mut std::collections::hash_map::DefaultHasher) -> R {
        for x in self.read_logits()? { std::hash::Hasher::write_u32(h, x.to_bits()); }
        Ok(())
    }

    /// Hash of the logits of a fixed 16-token forward under the current kernel picks (issue #36 cache guard).
    pub fn fingerprint(&mut self) -> R<u64> {
        use std::hash::Hasher;
        let toks: Vec<u32> = (0..16u32).map(|i| (i * 7919 + 1) % 4096).collect();
        self.reset(0)?;
        self.forward(0, &toks, 0, true, None)?;
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.hash_logits(&mut h)?;
        self.reset(0)?;
        Ok(h.finish())
    }

    /// Decode fingerprint for the cache guard; 0 when the context is too short to run the four decode steps (autotune_gemv skips them too).
    fn guard_decode_fingerprint(&mut self) -> R<u64> {
        if self.core.max_ctx < 20 {
            eprintln!("ferrix: max_ctx {} < 20: decode fingerprint skipped, the cache guard checks the prefill fingerprint only", self.core.max_ctx);
            return Ok(0);
        }
        self.decode_fingerprint()
    }

    /// Hash of the logits of a 16-token prefill and four decode steps (issue #52). The decode steps run the GEMV picks.
    fn decode_fingerprint(&mut self) -> R<u64> {
        use std::hash::Hasher;
        let toks: Vec<u32> = (0..20u32).map(|i| (i * 7919 + 1) % 4096).collect();
        self.reset(0)?;
        self.forward(0, &toks[..16], 0, false, None)?;
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for (i, &t) in toks[16..].iter().enumerate() {
            self.forward(0, &[t], 16 + i, true, None)?;
            self.hash_logits(&mut h)?;
        }
        self.reset(0)?;
        Ok(h.finish())
    }

    /// The decode graph must give the same logits, bit for bit, as plain launches: 12 tokens across the 256-key point where the
    /// attention kernel changes. On any difference the graph is switched off for this run, or the engine that decodes for this one (multi::Decoder).
    fn graph_identity(&mut self) -> R {
        if !self.use_graph { return Ok(()); }
        use std::hash::Hasher;
        let toks: Vec<u32> = (0..262u32).map(|i| (i * 7919 + 1) % 4096).collect();
        let run = |e: &mut Self, graph: bool| -> R<Vec<u64>> {
            e.reset(0)?;
            e.forward(0, &toks[..250], 0, false, None)?;
            let mut hs = Vec::new();
            for (i, &t) in toks[250..].iter().enumerate() {
                if graph { e.forward_decode(0, t, 250 + i)?; } else { e.forward(0, &[t], 250 + i, true, None)?; }
                let mut h = std::collections::hash_map::DefaultHasher::new();
                e.hash_logits(&mut h)?;
                hs.push(h.finish());
            }
            Ok(hs)
        };
        let plain = run(self, false)?;
        let graph = run(self, true)?;
        self.reset(0)?;
        let diff = plain.iter().zip(&graph).filter(|(a, b)| a != b).count();
        eprintln!("decode graph identity: {} tokens across ctx 256, {diff} differ{}", plain.len(), if diff == 0 { "" } else if self.decoder.is_some() { " -> prompts and answers in one layout" } else { " -> graph off" });
        if diff > 0 && self.decoder.take().is_some() {
            if self.by_turns() { self.next = None; }
            return self.graph_identity();
        }
        if diff > 0 { self.graphs_off(); }
        Ok(())
    }

    /// Drop every tuning pick so a fresh autotune starts clean.
    fn clear_tuning(&mut self) {
        let c = &mut self.core;
        c.tune.clear(); c.q_tune.clear(); c.tune_log.clear(); c.tune_detail.clear(); c.scan_pick.clear(); c.scan_detail.clear();
        c.gemv_pick.clear(); c.q_pick.clear(); c.gemv_detail.clear(); c.dual_pick.clear(); c.calls.clear(); c.tune_ms = 0.0;
    }

    /// Replay a recorded tuning table (a `kind: autotune` row of results/autotune.jsonl for this GPU) instead of timing anything.
    /// Used so profiling and A-B-A runs execute exactly the kernels a normal run chose (timing under a profiler picks differently).
    /// Returns whether the table carries the prefill calls (`prefill_calls`); without them the chunk is CHUNK_REF. An empty list counts: it says that
    /// calls of another size change the bits on this card (autotune_calls), and timing them again would not help.
    fn load_tuning(&mut self, path: &str) -> R<bool> {
        let text = std::fs::read_to_string(path)?;
        let gpu = self.core.gpu.info.name.clone();
        let row = text.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter(|v| v["kind"] == "autotune" && v["gpu"]["name"] == gpu.as_str()).last()
            .ok_or_else(|| format!("{path}: no autotune row for {gpu}"))?;
        let find = |name: &str| TC_VARIANTS.iter().position(|v| v.name == name);
        let (mut tune, mut q_tune, mut log, mut detail) = (HashMap::new(), HashMap::new(), Vec::new(), Vec::new());
        for c in row["gemm_tuning"]["choices"].as_array().into_iter().flatten() {
            let (n, k, b) = (c["n"].as_u64().unwrap_or(0) as usize, c["k"].as_u64().unwrap_or(0) as usize, c["m_bucket"].as_u64().unwrap_or(0) as usize);
            if let Some(l) = c["launch"].as_str() {
                let vi = Q_TILES.iter().position(|v| Some(v.name) == c["chosen"].as_str()).ok_or("unknown tile in tuning file")?;
                if self.core.k.qt[vi][0].is_none() { return Err(format!("{path}: tile {} does not fit this GPU", Q_TILES[vi].name).into()); }
                q_tune.insert((l.to_string(), b), vi);
                log.push((format!("{l}@M{b}"), format!("{} (replayed)", Q_TILES[vi].name)));
                detail.push(TuneRec { launch: Some(l.to_string()), n, k, bucket: b, cands: Vec::new(), chosen: Q_TILES[vi].name, chosen_tflops: c["chosen_tflops"].as_f64().unwrap_or(0.0), fell_back: false });
                continue;
            }
            let mut vi = find(c["chosen"].as_str().unwrap_or("")).ok_or("unknown tile in tuning file")?;
            let substituted = TC_VARIANTS[vi].splits > 1;
            if substituted {
                // K order (#61): a pinned table may not put split-K into use. The plain reference takes its place, and the record says so.
                eprintln!("ferrix: tuning file picks split-K {} for {n}x{k}@M{b}; the plain reference {} is used (K order is plain at every M)", TC_VARIANTS[vi].name, TC_VARIANTS[tc_ref_index(1)].name);
                vi = tc_ref_index(1);
            }
            if self.core.k.tcv[vi].is_none() { return Err(format!("{}: tile {} does not fit this GPU", path, TC_VARIANTS[vi].name).into()); }
            tune.insert((n, k, b), vi);
            log.push((format!("{n}x{k}@M{b}"), format!("{} (replayed)", TC_VARIANTS[vi].name)));
            detail.push(TuneRec { launch: None, n, k, bucket: b, cands: Vec::new(), chosen: TC_VARIANTS[vi].name, chosen_tflops: c["chosen_tflops"].as_f64().unwrap_or(0.0), fell_back: substituted });
        }
        let mut scan = HashMap::new();
        for c in row["gemm_tuning"]["scan_choices"].as_array().into_iter().flatten() {
            let name = c["chosen"].as_str().unwrap_or("");
            if let Some(vi) = SCAN_VARIANTS.iter().position(|v| v.0 == name) { scan.insert(c["t_bucket"].as_u64().unwrap_or(0) as usize, vi); }
        }
        let (mut gp, mut qp) = (HashMap::new(), HashMap::new());
        for c in row["gemm_tuning"]["gemv_choices"].as_array().into_iter().flatten() {
            let name = c["chosen"].as_str().unwrap_or("");
            if let Some(l) = c["launch"].as_str() {
                qp.insert(l.to_string(), Q_VARIANTS.iter().position(|v| v.0 == name).ok_or("unknown decode kernel in tuning file")?);
                continue;
            }
            if let Some(vi) = GEMV_VARIANTS.iter().position(|v| v.0 == name) { gp.insert((c["n"].as_u64().unwrap_or(0) as usize, c["k"].as_u64().unwrap_or(0) as usize), vi); }
        }
        self.core.gemv_pick = gp;
        self.core.q_pick = qp;
        self.core.read_gbs = row["gemm_tuning"]["gemv_choices"].as_array().into_iter().flatten()
            .max_by_key(|c| c["n"].as_u64().unwrap_or(0) * c["k"].as_u64().unwrap_or(0)).and_then(|c| c["gb_s"].as_f64()).unwrap_or(0.0);
        self.core.tune = tune;
        self.core.q_tune = q_tune;
        self.core.tune_log = log;
        self.core.tune_detail = detail;
        self.core.scan_pick = scan;
        let mut dual = HashMap::new();
        for c in row["gemm_tuning"]["dual_choices"].as_array().into_iter().flatten() {
            let name = c["chosen"].as_str().unwrap_or("");
            let bucket = c["m_bucket"].as_u64().unwrap_or(0) as usize;
            if name == "unfused" { dual.insert(bucket, None); } else if let Some(vi) = DUAL_VARIANTS.iter().position(|v| v.name == name) { dual.insert(bucket, Some(vi)); }
        }
        self.core.dual_pick = dual;
        let num = |v: &Value| v.as_f64().ok_or_else(|| format!("{path}: prefill_calls: a number is missing"));
        let calls = row["gemm_tuning"]["prefill_calls"].as_array().into_iter().flatten()
            .map(|c| Ok(CallRec { tokens: num(&c["tokens"])? as usize, ms: num(&c["ms"])?, ms_per_ki: num(&c["ms_per_1024_depth"])? }))
            .collect::<Result<Vec<_>, String>>()?;
        if !calls.is_empty() && !calls.iter().map(|c| c.tokens).eq((1..=self.core.cap / CHUNK_STEP).map(|i| i * CHUNK_STEP)) {
            return Err(format!("{path}: prefill_calls must hold every multiple of {CHUNK_STEP} up to {}", self.core.cap).into());
        }
        self.core.calls = calls;
        // one card of two that share the rows never finds that out alone
        Ok(row["gemm_tuning"]["prefill_calls"].is_array() && !(self.core.calls.is_empty() && self.core.cfg.share.is_some()))
    }

    /// Time every tile variant on each distinct prefill GEMM shape (real weights, random activations) and keep the fastest.
    /// Costs a few hundred ms at load. The pick is cross-checked against variant 0 so a bad kernel can never be selected.
    fn autotune(&mut self) -> R {
        let t0 = Instant::now();
        let c = &self.core;
        let s = c.gpu.stream.clone();
        let mut shapes: Vec<(usize, usize)> = Vec::new();
        let mut ws: Vec<&W> = vec![c.head_rows()];
        for l in &c.layers {
            ws.extend([&l.gate, &l.up, &l.down]);
            match &l.mixer {
                Mixer::Linear { qkv, z, ab, out, .. } => ws.extend([qkv, z, ab, out]),
                Mixer::Attn { q, k, v, o, .. } => ws.extend([q, k, v, o]),
            }
        }
        ws.retain(|w| !w.quantized()); // those have their own tiles (autotune_q_tiles)
        for w in &ws { if w.n != c.cfg.vocab && !shapes.contains(&(w.n, w.k)) { shapes.push((w.n, w.k)); } }
        let (maxk, maxn) = (shapes.iter().map(|x| x.1).max().unwrap_or(0), shapes.iter().map(|x| x.0).max().unwrap_or(0));
        let mut seed = 0x2545F4914F6CDD1Du64;
        let x = s.clone_htod(&noise_f16(&mut seed, c.cap * maxk))?;
        let mut y = s.alloc_zeros::<u16>(c.cap * maxn)?;
        let mut yref = s.alloc_zeros::<u16>(c.cap * maxn)?;
        let mut tune = HashMap::new();
        let mut log = Vec::new();
        let mut detail: Vec<TuneRec> = Vec::new();
        // K order (#61): every candidate is a plain tile (kpart_allowed), so every bucket sums K in one order.
        let ridx = tc_ref_index(1);
        for &(n, k) in &shapes {
            let w = ws.iter().find(|w| w.n == n && w.k == k).unwrap();
            for &bucket in TUNE_BUCKETS.iter().filter(|&&b| b <= c.cap) {
                let run = |vi: usize, y: &mut CudaSlice<u16>| -> R<bool> { c.gpu.launch_tc(c.k.tcv[vi].as_ref().unwrap(), &c.k.reduce, &TC_VARIANTS[vi], &x, &w.buf, y, &mut c.ws.borrow_mut(), bucket, n, k) };
                let mut live: Vec<usize> = Vec::new();
                for (vi, v) in TC_VARIANTS.iter().enumerate() {
                    if c.k.tcv[vi].is_none() || !kpart_allowed(v) { continue; }
                    if run(vi, &mut y)? { live.push(vi); } // warm-up; also skips shapes a tile cannot run
                }
                let meds = c.time_tiles(&live, ridx, |vi| run(vi, &mut y).map(|_| ()))?;
                let cands: Vec<(&'static str, f64)> = live.iter().zip(&meds).map(|(&vi, &m)| (TC_VARIANTS[vi].name, m)).collect();
                if live.is_empty() {
                    eprintln!("autotune: no GEMM tile runs {n}x{k}@M{bucket}; using the reference tile {}", TC_VARIANTS[ridx].name);
                    tune.insert((n, k, bucket), ridx); // no candidate runs here: the reference tile does
                    continue;
                }
                // the reference tile is the default; another tile must beat it by TUNE_MARGIN
                let bi = pick_stable(&meds, live.iter().position(|&vi| vi == ridx));
                let (mut vi, t) = (live[bi], meds[bi]);
                let mut fell_back = false;
                if vi != ridx {
                    // The winner must give the reference's bits on the full output. Plain tiles do, and a split tile must match the
                    // reference of its own partition; a different K order is rejected, not accepted within a tolerance.
                    let (rv, rf) = (&TC_VARIANTS[ridx], c.k.tcv[ridx].as_ref().unwrap());
                    c.gpu.launch_tc(rf, &c.k.reduce, rv, &x, &w.buf, &mut yref, &mut c.ws.borrow_mut(), bucket, n, k)?;
                    let (wv, wf) = (&TC_VARIANTS[vi], c.k.tcv[vi].as_ref().unwrap());
                    c.gpu.launch_tc(wf, &c.k.reduce, wv, &x, &w.buf, &mut y, &mut c.ws.borrow_mut(), bucket, n, k)?;
                    s.synchronize()?;
                    let (a, r) = (s.clone_dtoh(&y)?, s.clone_dtoh(&yref)?);
                    if a[..bucket * n] != r[..bucket * n] {
                        eprintln!("autotune: {} is not bit-identical to {} on {n}x{k}@{bucket}; using {}", wv.name, rv.name, rv.name);
                        vi = ridx;
                        fell_back = true;
                    }
                }
                tune.insert((n, k, bucket), vi);
                detail.push(TuneRec { launch: None, n, k, bucket, cands, chosen: TC_VARIANTS[vi].name, chosen_tflops: 2.0 * (bucket * n * k) as f64 / (t / 1e3) / 1e12, fell_back });
                log.push((format!("{n}x{k}@M{bucket}"), format!("{} ({:.1} TFLOP/s)", TC_VARIANTS[vi].name, 2.0 * (bucket * n * k) as f64 / (t / 1e3) / 1e12)));
            }
        }
        let q_tune = c.autotune_q_tiles([&mut self.b.qkv, &mut self.b.conv, &mut self.b.dn], &mut log, &mut detail)?;
        self.core.tune = tune;
        self.core.q_tune = q_tune;
        self.core.tune_log = log;
        self.core.tune_detail = detail;
        self.core.tune_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    /// Gate+up+SwiGLU path per prompt-length bucket (t >= 16): a fused dual tile, or the unfused gate, up and swiglu kernels (None).
    /// The fused epilogue rounds like the unfused path, so every candidate gives the same bits; the pick only changes speed. The
    /// unfused path is the reference: a fused tile must beat it by TUNE_MARGIN and match its bits to be kept.
    fn autotune_dual(&mut self) -> R {
        if self.core.layers[0].gate.quantized() { return Ok(()); } // timed by autotune_q_tiles
        let t0 = Instant::now();
        let b = &mut self.b;
        let c = &self.core;
        let s = c.gpu.stream.clone();
        let (n, k) = (c.cfg.inter, c.cfg.hidden);
        let (gate, up) = (&c.layers[0].gate, &c.layers[0].up);
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let x = s.clone_htod(&noise_f16(&mut seed, c.cap * k))?;
        let mut y = s.alloc_zeros::<u16>(c.cap * n)?;
        let mut yref = s.alloc_zeros::<u16>(c.cap * n)?;
        // candidates: each fused tile that fits this GPU, then the unfused path (None, the reference)
        let mut live: Vec<Option<usize>> = (0..DUAL_VARIANTS.len()).filter(|&vi| c.k.dual[vi].is_some()).map(Some).collect();
        live.push(None);
        let rpos = live.len() - 1;
        let run = |cand: Option<usize>, bucket: usize, y: &mut CudaSlice<u16>, b: &mut Bufs| -> R<()> {
            match cand {
                Some(vi) => c.gpu.launch_dual(c.k.dual[vi].as_ref().unwrap(), &DUAL_VARIANTS[vi], &x, &gate.buf, &up.buf, y, bucket, n, k),
                None => {
                    c.gemm("mlp.gate", &x, gate, &mut b.mg, bucket)?;
                    c.gemm("mlp.up", &x, up, &mut b.mu, bucket)?;
                    let nn = (bucket * n) as i64;
                    launch!(c.gpu, c.k.swiglu, (div_ceil(bucket * n, 256).min(4096), 1), 256, 0; &b.mg, &b.mu, y, &nn)?;
                    Ok(())
                }
            }
        };
        let mut pick = HashMap::new();
        let mut log = Vec::new();
        for &bucket in TUNE_BUCKETS.iter().filter(|&&bk| bk <= c.cap) {
            for &cand in &live { run(cand, bucket, &mut y, &mut *b)?; } // warm-up
            // interleaved: each round times every candidate once; the median over rounds is compared
            let mut times: Vec<Vec<f64>> = vec![Vec::new(); live.len()];
            for _ in 0..TUNE_REPS {
                for (ci, &cand) in live.iter().enumerate() {
                    let a = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                    run(cand, bucket, &mut y, &mut *b)?;
                    let e = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                    e.synchronize()?;
                    times[ci].push(a.elapsed_ms(&e)? as f64);
                }
            }
            let meds: Vec<f64> = times.iter_mut().map(|t| median(t)).collect();
            let bi = pick_stable(&meds, Some(rpos));
            let mut chosen = live[bi];
            if chosen.is_some() {
                // the fused output must equal the unfused bits on the full bucket, or the unfused path is kept
                run(None, bucket, &mut yref, &mut *b)?;
                run(chosen, bucket, &mut y, &mut *b)?;
                s.synchronize()?;
                let (a, r) = (s.clone_dtoh(&y)?, s.clone_dtoh(&yref)?);
                if a[..bucket * n] != r[..bucket * n] {
                    eprintln!("autotune: fused {} is not bit-identical to the unfused path on {n}x{k}@{bucket}; using the unfused path", DUAL_VARIANTS[chosen.unwrap()].name);
                    chosen = None;
                }
            }
            let name = chosen.map(|vi| DUAL_VARIANTS[vi].name).unwrap_or("unfused");
            pick.insert(bucket, chosen);
            log.push((format!("gate+up {n}x{k}@M{bucket}"), format!("{name} ({:.3} ms)", meds[bi])));
        }
        self.core.dual_pick = pick;
        self.core.tune_log.extend(log);
        self.core.tune_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    /// Prefill `toks` from position 0, in chunks of `chunk` tokens or, for None, cut the fastest way for this prompt (Core::prefill_ends).
    pub fn prefill(&mut self, slot: usize, toks: &[u32], chunk: Option<usize>) -> R {
        self.fits(toks.len())?;
        let mut ends = self.prefill_ends(toks.len(), chunk);
        // one token takes the decode path, whose graph reads the table: a prompt of vectors must not end in a call of one
        if let (false, [.., before, last]) = (self.given.is_empty(), &mut ends[..]) {
            if *last - *before == 1 { *before -= 1; }
        }
        self.prefill_calls(slot, toks, &ends)
    }

    /// The next prompts are these rows of `hidden` values, not the embeddings of their tokens, which only count them.
    pub fn give_rows(&mut self, rows: Vec<f32>) -> R {
        // shortcut: one card; Qwen4 also hashes the ids of the prompt for its n-gram table
        if self.core.q4.is_some() || self.next.is_some() || self.decoder.is_some() { return Err("--embeds: not for Qwen4, and not on two cards".into()); }
        self.given = rows;
        Ok(())
    }

    fn fits(&self, len: usize) -> R {
        let ctx = self.core.max_ctx;
        if len > ctx { return Err(format!("the prompt has {len} tokens, longer than this context of {ctx} tokens").into()); }
        Ok(())
    }

    /// Prefill `toks` from position 0 in calls that end at `ends`. Logits are computed after the last one only.
    pub fn prefill_calls(&mut self, slot: usize, toks: &[u32], ends: &[usize]) -> R {
        loop {
            let mut pos = 0;
            for &end in ends {
                self.forward(slot, &toks[pos..end], pos, end == toks.len(), None)?;
                pos = end;
            }
            if !self.again()? { return Ok(()); }
            self.reset(slot)?;
        }
    }

    /// Prefill `toks`, reading only what the slot's held tokens and saved states do not already cover (C02, C03). The logits, the states and the KV entries
    /// are those of `reset` and `prefill`, bit for bit: a saved state sits at a multiple of CHUNK_STEP, where the calls of any cut give the same bits.
    /// The calls are those of a prompt of the tokens left to read, whatever is saved. Returns the number of tokens taken from the slot.
    pub fn prefill_session(&mut self, slot: usize, toks: &[u32]) -> R<usize> {
        let mut r = self.read_begin(slot, toks, &[])?;
        while !r.done() { self.read_call(&mut [Prompt { slot, toks, r: &mut r }], None)?; }
        Ok(r.reused)
    }

    /// `prefill_session` up to its first call; `read_call` runs the calls. Other slots may read or decode between two calls. Where another slot holds a longer
    /// start of the prompt than this one, that is copied from there and not read. `shared`: lengths of starts that other prompts are likely to have too.
    pub fn read_begin(&mut self, slot: usize, toks: &[u32], shared: &[usize]) -> R<Reading> {
        self.fits(toks.len())?;
        self.even()?;
        let mut ends = shared.to_vec();
        ends.push(toks.len());
        if self.reuse() {
            self.park(slot, toks)?;
            self.unpark(slot, toks)?;
            self.slots[slot].idle = None;
            ends.extend((0..self.slots.len()).map(|s| self.held(s, toks).0).max());
            self.copy_start(slot, toks)?;
        }
        let pos = loop {
            let pos = self.resume(slot, toks);
            let Some(i) = self.slots[slot].saved.iter().position(|s| pos > 0 && s.pos == pos) else { self.reset(slot)?; break 0 };
            if self.restore(slot, i)? { break pos; }
            // RAM has lost it: the next one, or the whole prompt
            self.slots[slot].saved[i].pos = 0;
        };
        let mut saved: Vec<usize> = self.slots[slot].saved.iter().map(|s| s.pos).collect();
        self.slots[slot].cut(pos);
        self.trim(slot, toks.len())?;
        self.slots[slot].log = self.plain(&toks[..pos]).into_owned();
        if let Some(d) = &mut self.decoder { d.e.slots[slot].log.clone_from(&self.slots[slot].log); }
        self.place(slot, toks)?;
        // which saved state each save point of this prompt takes
        saved.iter_mut().for_each(|p| if *p > pos { *p = 0 });
        let mut snaps: Vec<(usize, usize)> = Vec::new();
        for at in if self.reuse() { save_points(pos, &ends) } else { Vec::new() } {
            if let Some(i) = save_over(&saved, at) {
                saved[i] = at;
                snaps.retain(|s| s.1 != i);
                snaps.push((at, i));
            }
        }
        for &(_, i) in &snaps { self.slots[slot].saved[i].pos = 0; } // empty until written
        // the cuts are timed for a prompt that starts at position 0; deeper ones change the speed only
        let ends = self.prefill_ends(toks.len() - pos, None).into_iter().map(|e| pos + e).collect();
        Ok(Reading { reused: pos, at: pos, ends, snaps })
    }

    /// Whether saved states may be used. Where the load could not show that the cut leaves the bits alone (no tensor cores, or autotune_calls found a
    /// difference), nothing is reused. A pinned chunk is timed by no load; chunk-test covers every pinned size. The recurrent dev path (FERRIX_DELTANET=seq)
    /// saves nothing.
    fn reuse(&self) -> bool { self.core.use_tc && self.core.use_chunked && (self.core.pin.is_some() || !self.core.calls.is_empty()) }

    /// Tokens of the prompt `toks` that slot `slot` need not read again (resume_point).
    fn resume(&self, slot: usize, toks: &[u32]) -> usize {
        if !self.reuse() { return 0; }
        let saved: Vec<usize> = self.slots[slot].saved.iter().map(|s| s.pos).collect();
        resume_point(&saved, self.held(slot, toks).0, toks.len())
    }

    /// Tokens of the prompt `toks` that no slot need read again.
    pub fn known(&self, toks: &[u32]) -> usize { self.in_slots(toks).max(if self.reuse() { self.park.find(toks).max(self.shelf.as_ref().and_then(|s| s.find(toks))).map_or(0, |x| x.0) } else { 0 }) }

    /// Those of them that a slot has.
    fn in_slots(&self, toks: &[u32]) -> usize { (0..self.slots.len()).map(|s| self.resume(s, toks)).max().unwrap_or(0) }

    /// Give slot `slot` the longest start of `toks` that any slot can resume from: the KV entries and the saved state, checked on the card. The other slot may
    /// be answering or still reading: what it holds of its prompt does not change.
    fn copy_start(&mut self, slot: usize, toks: &[u32]) -> R {
        let pos = self.in_slots(toks);
        if pos == self.resume(slot, toks) { return Ok(()); }
        let from = (0..self.slots.len()).find(|&s| self.resume(s, toks) == pos).ok_or("no slot to copy from")?;
        let own = self.held(slot, toks).0;
        self.slots[slot].cut(own);
        let saved: Vec<usize> = self.slots[slot].saved.iter().map(|s| s.pos).collect();
        let (own, to) = (own.min(pos), save_over(&saved, pos).unwrap_or(0));
        self.slots[slot].saved[to].pos = 0;
        if self.slots[from].away.is_some() {
            self.come_back(from)?;
            self.rest(from);
        }
        self.back_kv(slot, pos)?;
        let i = self.slots[from].saved.iter().position(|s| s.pos == pos).ok_or("the state to copy is gone")?;
        self.copy_slot([from, slot], own..pos, [i, to])?;
        let s = &mut self.slots[slot];
        s.held.truncate(own);
        s.held.extend_from_slice(&toks[own..pos]);
        s.saved[to].pos = pos;
        Ok(())
    }

    /// Copy the KV entries of the tokens `keys` and a saved state (`saved`: which, and where to) from one slot to another, checked on the card.
    fn copy_slot(&mut self, [from, slot]: [usize; 2], keys: std::ops::Range<usize>, [i, to]: [usize; 2]) -> R {
        if let Some(n) = &mut self.next { n.e.copy_slot([from, slot], keys.clone(), [i, to])?; }
        let (own, pos) = (keys.start, keys.end);
        if self.core.stage.is_some() {
            // the sums go along, so whoever takes the state from the copy sees whether it is whole
            self.core.gpu.stream.synchronize()?;
            let [a, b] = self.slots.get_disjoint_mut([from, slot])?;
            let (Some(a), b) = (&a.saved[i].ram, &mut b.saved[to].ram) else { return Err("the state to copy is gone".into()) };
            if b.is_none() { *b = Some(HostMem::raw(&self.core.gpu, a.len())?); }
            // SAFETY: two allocations of one length, and the card is idle
            unsafe { std::ptr::copy_nonoverlapping(a.at() as *const u8, b.as_ref().unwrap().at() as *mut u8, a.len()); }
        }
        for attempt in 1..=UPLOAD_TRIES {
            self.core.gpu.stream.clone().memset_zeros(&mut self.diff)?;
            let [a, b] = self.slots.get_disjoint_mut([from, slot])?;
            let (c, diff) = (&self.core, &mut self.diff);
            if own < pos {
                for (a, b) in a.st.iter().zip(&mut b.st) {
                    let (LState::Attn { k: ka, v: va }, LState::Attn { k: kb, v: vb }) = (a, b) else { continue };
                    for h in 0..c.cfg.kv_heads {
                        let part = (h * c.max_ctx + own) * D_HEAD..(h * c.max_ctx + pos) * D_HEAD;
                        c.copy_counted(&ka.slice(part.clone()), &mut kb.slice_mut(part.clone()), diff)?;
                        c.copy_counted(&va.slice(part.clone()), &mut vb.slice_mut(part), diff)?;
                    }
                    if c.cfg.q4.is_some() {
                        let part = c.cfg.kv_heads * c.max_ctx * D_HEAD;
                        let part = part + qwen4::group_at(own)..part + qwen4::group_at(pos);
                        c.copy_counted(&ka.slice(part.clone()), &mut kb.slice_mut(part), diff)?;
                    }
                }
            }
            for ((ca, sa), (cb, sb)) in a.saved[i].st.iter().zip(&mut b.saved[to].st) {
                c.copy_counted(&ca.as_view(), &mut cb.as_view_mut(), diff)?;
                c.copy_counted(&sa.as_view(), &mut sb.as_view_mut(), diff)?;
            }
            if c.gpu.read_verified("copied start check", &self.diff)?[0] == 0 { return Ok(()); }
            eprintln!("ferrix: the start copied from slot {from} differs from its source (try {attempt} of {UPLOAD_TRIES})");
        }
        Err(format!("the start copied from slot {from} differs from its source {UPLOAD_TRIES} times").into())
    }

    /// The next prefill call of the prompts in `parts`, which `read_begin` started: one of any length, or several that end in this call (`together`). With
    /// `within` it takes about that many milliseconds at most: it reads fewer tokens, or with `cuts` it stops between two layers and goes on when it is asked
    /// for the same prompts again. True: it is over, and those that it ended have their logits (`last_of`).
    pub fn read_call(&mut self, parts: &mut [Prompt], within: Option<f64>) -> R<bool> {
        self.row_ends.clear();
        if let ([p], false) = (&mut *parts, self.cuts()) {
            let cut = within.and_then(|ms| self.window(ms, p.r.at));
            if !self.see_all(&p.toks[p.r.at..p.r.next_end(cut.map(|c| c.1))], within)? { return Ok(false); }
            let Some((calls, n, _)) = cut else { return self.read_one(p, None).map(|_| true) };
            for i in 0..calls {
                // a picture in the next part has its own turn
                if i > 0 && p.toks[p.r.at..p.r.next_end(Some(n))].iter().any(|&t| crate::picture::of_token(t).is_some()) { break; }
                if self.read_one(p, Some(n))? { break; }
            }
            return Ok(true);
        }
        let ends: Vec<usize> = parts.iter().map(|p| if parts.len() == 1 { p.r.next_end(None) } else { p.toks.len() }).collect();
        for (p, &end) in parts.iter().zip(&ends) { if !self.see_all(&p.toks[p.r.at..end], within)? { return Ok(false); } }
        if let ([p], [end]) = (&mut *parts, &ends[..]) && end - p.r.at == 1 { return self.read_one(p, None).map(|_| true); }
        self.read_ends()?;
        let t = Instant::now();
        let mut call = match self.open.iter().position(|c| c.segs.iter().map(|g| g.slot).eq(parts.iter().map(|p| p.slot))) {
            Some(i) => self.open.swap_remove(i),
            None => {
                let new: Vec<_> = parts.iter().zip(&ends).map(|(p, &end)| (p.slot, &p.toks[p.r.at..end], p.r.at, &p.r.snaps[..])).collect();
                self.begin_call(&new, parts.iter().zip(&ends).all(|(p, &end)| end == p.toks.len()))?
            }
        };
        self.use_set(call.set);
        let over = self.forward_launches(&mut call, None, within.filter(|_| self.cuts()))?;
        call.took += t.elapsed();
        if !over { self.open.push(call); return Ok(false); }
        self.ended(&call);
        if self.core.moe.is_some() { self.core.time_call(call.t, call.took); }
        if parts.len() > 1 { self.row_ends = call.segs.iter().map(|g| g.row + g.t).collect(); }
        for (p, end) in parts.iter_mut().zip(ends) { self.has_read(p, end); }
        Ok(true)
    }

    /// Calls can stop between two layers.
    pub fn cuts(&self) -> bool { !self.sets.is_empty() }

    /// How many tokens one call can take of several prompts.
    pub fn together(&self) -> usize {
        let c = &self.core;
        if c.use_tc && c.use_fa && c.use_chunked && self.next.is_none() && self.decoder.is_none() { c.tdn.min(c.tmax) } else { 0 }
    }

    /// The slots of the calls that have stopped.
    pub fn stopped(&self) -> impl Iterator<Item = Vec<usize>> + '_ { self.open.iter().map(|c| c.segs.iter().map(|g| g.slot).collect()) }

    /// Whether there are buffers for a call of `t` tokens beside the calls that have stopped.
    pub fn takes(&self, t: usize) -> bool { !self.cuts() || self.free_set(t.min(self.core.tmax)).is_some() }

    /// Most tokens of a call that is read beside a long one.
    pub fn short(&self) -> usize { self.sets.get(BIG - 1).map_or(0, |s| s.rows) }

    /// The calls of slot `slot` that have stopped do not go on. The slot must read its prompt from the start, or from a saved state.
    pub fn give_up(&mut self, slot: usize) { self.open.retain(|c| c.segs.iter().all(|g| g.slot != slot)); }

    /// The logits and the most likely token of the `i`-th prompt of the last call are those of `read_token` and `read_logits` from now on.
    pub fn last_of(&mut self, i: usize) -> R {
        let Some(&end) = self.row_ends.get(i) else { return Ok(()) };
        self.core.head(&mut self.b, end, false)
    }

    /// The next prefill call of one prompt, of at most `most` tokens. True: it was the last.
    fn read_one(&mut self, p: &mut Prompt, most: Option<usize>) -> R<bool> {
        if p.r.done() { return Ok(true); }
        let (at, end) = (p.r.at, p.r.next_end(most));
        let t = std::time::Instant::now();
        self.forward_saving(p.slot, &p.toks[at..end], at, end == p.toks.len(), None, &p.r.snaps)?;
        if end == p.toks.len() && self.again()? {
            self.forget(p.slot);
            *p.r = self.read_begin(p.slot, p.toks, &[])?;
            return Ok(false);
        }
        if self.core.moe.is_some() { self.core.time_call(end - at, t.elapsed()); }
        self.has_read(p, end);
        Ok(p.r.done())
    }

    /// The slot has the tokens of the prompt up to `end`.
    fn has_read(&mut self, p: &mut Prompt, end: usize) {
        let s = &mut self.slots[p.slot];
        // K and V of a prompt of under 16 tokens come from other kernels, and nothing goes on from under CHUNK_STEP tokens
        if end >= CHUNK_STEP { s.held.extend_from_slice(&p.toks[s.held.len()..end]); }
        for &(at, i) in &p.r.snaps { if at > p.r.at && at <= end { s.saved[i].pos = at; } }
        p.r.at = end;
        while p.r.ends.front().is_some_and(|&e| e <= end) { p.r.ends.pop_front(); }
    }

    /// Drop everything the slot holds: after a request that failed, its states may be what made it fail.
    pub fn forget(&mut self, slot: usize) {
        self.slots[slot].cut(0);
        self.rest(slot);
    }

    /// Copy saved state `i` into the slot's live DeltaNet and conv states, and check the copy on the card. False: RAM no longer has what the card gave it.
    fn restore(&mut self, slot: usize, i: usize) -> R<bool> {
        self.even()?;
        if let Some(n) = &mut self.next { n.e.restore(slot, i)?; }
        if self.core.stage.is_some() { return self.fetch_state(slot, i); }
        for attempt in 1..=UPLOAD_TRIES {
            self.core.gpu.stream.clone().memset_zeros(&mut self.diff)?;
            let Slot { st, saved, ahead, live: given, .. } = &mut self.slots[slot];
            (*ahead, *given) = (false, false);
            if let Some(d) = &mut self.draft { d.forget(slot); }
            let live = st.iter_mut().filter_map(|l| if let LState::Lin { conv, s } = l { Some((conv, s)) } else { None });
            for ((conv, s), (sc, ss)) in live.zip(&saved[i].st) {
                self.core.copy_counted(&sc.as_view(), &mut conv.slice_mut(..sc.len()), &mut self.diff)?;
                self.core.copy_counted(&ss.as_view(), &mut s.slice_mut(..ss.len()), &mut self.diff)?;
                self.core.gpu.stream.memset_zeros(&mut s.slice_mut(ss.len()..))?;
            }
            if self.core.gpu.read_verified("restored state check", &self.diff)?[0] == 0 { return Ok(true); }
            eprintln!("ferrix: restored state differs from the saved one (try {attempt} of {UPLOAD_TRIES})");
        }
        Err(format!("restored state differs from the saved one {UPLOAD_TRIES} times").into())
    }

    /// `restore` from RAM.
    fn fetch_state(&mut self, slot: usize, i: usize) -> R<bool> {
        let Engine { core: c, slots, draft, diff, .. } = self;
        let Slot { st, saved, ahead, live, .. } = &mut slots[slot];
        (*ahead, *live) = (false, false);
        if let Some(d) = draft { d.forget(slot); }
        let (Some(ram), Some(stage), s) = (&saved[i].ram, &c.stage, &c.gpu.stream) else { return Ok(false) };
        let (at, sums) = (stage.device_ptr(s).0, s.alloc_zeros::<u64>(c.cfg.states())?);
        for attempt in 1..=UPLOAD_TRIES {
            s.clone().memset_zeros(diff)?;
            s.clone().memset_zeros(&mut { unsafe { Lent(lend(&sums, 0..sums.len())) } }.0)?;
            let to = st.iter_mut().filter_map(|l| if let LState::Lin { conv, s } = l { Some((conv, s)) } else { None });
            for (lin, (conv, st)) in to.enumerate() {
                let [nc, ns] = c.cfg.state_len(lin);
                let bytes = nc * 2 + ns * 4;
                // SAFETY: the block of this layer in `ram`, which lives until the stream was waited for below; the first block of `stage`
                let (from, a, b) = unsafe {
                    result::memcpy_htod_async(at, std::slice::from_raw_parts((ram.at() as *const u8).add(c.cfg.state_at(lin)), bytes), s.cu_stream())?;
                    (sums.device_ptr(s).0 + lin as u64 * 8, Lent(s.upgrade_device_ptr::<u16>(at, nc)), Lent(s.upgrade_device_ptr::<f32>(at + nc as u64 * 2, ns)))
                };
                let words = (bytes / 4) as i64;
                launch!(c.gpu, c.k.word_sum, (div_ceil(bytes / 4, 256).min(4096), 1), 256, 0; &at, &words, &from)?;
                c.copy_counted(&a.0.as_view(), &mut conv.slice_mut(..nc), diff)?;
                c.copy_counted(&b.0.as_view(), &mut st.slice_mut(..ns), diff)?;
                if st.len() > ns { s.memset_zeros(&mut st.slice_mut(ns..))?; }
            }
            let (got, wrong) = (c.gpu.read_verified("sums of a state", &sums)?, c.gpu.read_verified("restored state check", diff)?[0]);
            let want = |lin: usize| { let [a, b] = c.cfg.state_len(lin); let at = (c.cfg.state_at(lin) + a * 2 + b * 4) / 4; u64::from(ram.word(at)) | u64::from(ram.word(at + 1)) << 32 };
            if wrong == 0 && got.iter().enumerate().all(|(lin, &x)| x == want(lin)) { return Ok(true); }
            eprintln!("ferrix: a saved state from RAM is not what the card sent there (try {attempt} of {UPLOAD_TRIES})");
        }
        Ok(false)
    }

    /// Milliseconds to restore the slot's first saved state, check included (for cache-test).
    pub fn time_restore(&mut self, slot: usize) -> R<f64> {
        self.sync()?;
        let t = Instant::now();
        self.restore(slot, 0)?;
        Ok(t.elapsed().as_secs_f64() * 1e3)
    }

    /// Whether a prompt of `len` tokens has the logits of one read in CHUNK_REF-token calls when it is cut behind `n` tokens, for each n of `cuts` (0: not cut).
    pub(super) fn same_cuts(&mut self, len: usize, cuts: impl Iterator<Item = usize>) -> R<bool> {
        let probe = probe(len);
        let logits = |e: &mut Self, ends: &[usize]| -> R<Vec<u32>> {
            e.reset(0)?;
            e.prefill_calls(0, &probe, ends)?;
            Ok(e.read_logits()?.iter().map(|x| x.to_bits()).collect())
        };
        let ends = self.core.prefill_ends(len, Some(CHUNK_REF));
        let reference = logits(self, &ends)?;
        for n in cuts {
            if logits(self, &[n, len][usize::from(n == 0)..])? != reference {
                eprintln!("autotune: a prompt of {n} + {} tokens has other logits than one of {CHUNK_REF}-token calls; using those", len - n);
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Time a prefill call of every size, so that plan_calls can cut any prompt the fastest way (issues #81, #31). Deeper in a prompt only attention
    /// gets slower, so its kernel is timed alone at two depths. If calls of other sizes change a bit of the logits, none is recorded and the chunk
    /// stays CHUNK_REF.
    fn autotune_calls(&mut self) -> R {
        let t0 = Instant::now();
        let s = self.core.gpu.stream.clone();
        let cap = self.core.cap;
        let sizes: Vec<usize> = (1..=cap / CHUNK_STEP).map(|i| i * CHUNK_STEP).collect();
        let probe = probe(cap);
        // one prompt, cut as n | cap - n and as one call, runs every size. With some of the rows of the matrices a card has no logits to compare (Engine::join_rows)
        if self.core.cfg.share.is_none() && !self.same_cuts(cap, (0..=cap / 2).step_by(CHUNK_STEP))? { return Ok(()); }
        // interleaved: each round times every size once, after a warm-up round. Sizes above TMAX take long enough for 3 rounds to be exact. A call waits for the one before it (the token upload is checked),
        // so its wall time is what it adds to a prompt.
        let mut times: Vec<Vec<f64>> = vec![Vec::new(); sizes.len()];
        for rep in 0..=TUNE_REPS {
            for (i, &n) in sizes.iter().enumerate().filter(|(_, n)| rep <= 3 || **n <= TMAX) {
                self.reset(0)?;
                s.synchronize()?;
                let a = Instant::now();
                self.forward(0, &probe[..n], 0, false, None)?;
                s.synchronize()?;
                if rep > 0 { times[i].push(a.elapsed().as_secs_f64() * 1e3); }
            }
        }
        self.reset(0)?;
        // attention kernel alone: [no context, CHUNK_DEEP tokens of it], on a scratch KV cache. It holds copies of the probe's own keys and values:
        // at its power limit a card clocks by what the numbers draw, and zeros draw less (F44).
        let c = &self.core;
        let mut attn: Vec<[Vec<f64>; 2]> = vec![[Vec::new(), Vec::new()]; sizes.len()];
        let kv = self.slots[0].st.iter().find_map(|l| if let LState::Attn { k, v } = l { Some((k, v)) } else { None });
        if let (true, Some((k, v))) = (c.use_fa, kv) {
            let keys = CHUNK_DEEP + cap;
            let (mut kc, mut vc) = (s.alloc_zeros::<u16>(c.cfg.kv_heads * keys * D_HEAD)?, s.alloc_zeros::<u16>(c.cfg.kv_heads * keys * D_HEAD)?);
            for (from, to) in [(k, &mut kc), (v, &mut vc)] {
                for (h, at) in (0..c.cfg.kv_heads).flat_map(|h| (0..keys).step_by(cap).map(move |at| (h, at))) {
                    let (n, src, dst) = (cap.min(keys - at) * D_HEAD, h * c.max_ctx * D_HEAD, (h * keys + at) * D_HEAD);
                    s.memcpy_dtod(&from.slice(src..src + n), &mut to.slice_mut(dst..dst + n))?;
                }
            }
            for rep in 0..=TUNE_REPS {
                for (i, &n) in sizes.iter().enumerate().filter(|(_, n)| rep <= 3 || **n <= TMAX) {
                    for (di, pos0) in [0, CHUNK_DEEP].into_iter().enumerate() {
                        let a = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                        c.attn_flash(&self.b.q, &kc, &vc, &mut self.b.att, pos0, keys, n)?;
                        let b = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                        b.synchronize()?;
                        if rep > 0 { attn[i][di].push(a.elapsed_ms(&b)? as f64); }
                    }
                }
            }
            // The best of these sizes decide how a long prompt is cut. They are timed again as such a prompt runs them, back to back: the card then
            // reaches its power limit, and the sizes that keep it busiest lose the most clock. Twice, in opposite order, so that a card that warms up
            // favours none of them.
            let deep: Vec<f64> = attn.iter_mut().map(|a| median(&mut a[1])).collect();
            let growth: Vec<f64> = (0..sizes.len()).map(|i| (deep[i] - median(&mut attn[i][0])) / sizes[i] as f64).collect();
            let best = growth.iter().copied().fold(f64::INFINITY, f64::min);
            let good: Vec<usize> = (0..sizes.len()).filter(|&i| growth[i] <= best * CHUNK_GOOD).collect();
            for &i in &good { attn[i][1] = vec![0.0]; } // the mean of the two
            for &i in good.iter().chain(good.iter().rev()) {
                let runs = (CHUNK_BUSY_MS / deep[i]).ceil() as usize;
                let a = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                for _ in 0..runs { c.attn_flash(&self.b.q, &kc, &vc, &mut self.b.att, CHUNK_DEEP, keys, sizes[i])?; }
                let b = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                b.synchronize()?;
                attn[i][1][0] += a.elapsed_ms(&b)? as f64 / (2 * runs) as f64;
            }
        }
        // full-attention layers that score keys in a call without logits: not the last layer, which only stores its K and V then
        let layers = c.cfg.linear[..c.cfg.layers - 1].iter().filter(|x| !**x).count() as f64;
        let calls: Vec<CallRec> = sizes.iter().enumerate().map(|(i, &tokens)| {
            let [near, deep] = &mut attn[i];
            let ms_per_ki = if near.is_empty() { 0.0 } else { layers * (median(deep) - median(near)) / (CHUNK_DEEP / 1024) as f64 };
            CallRec { tokens, ms: median(&mut times[i]), ms_per_ki }
        }).collect();
        let list: Vec<String> = calls.iter().map(|r| format!("{}: {:.2} ms, +{:.3} ms per 1024 of depth", r.tokens, r.ms, r.ms_per_ki)).collect();
        eprintln!("ferrix: prefill chunk times ({})", list.join("; "));
        let c = &mut self.core;
        c.calls = calls;
        c.tune_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    /// Pick the dn_scan column-slice count per prompt-length bucket by timing every variant on synthetic data, and require the
    /// winner's output to be bit-identical to variant 0 (columns are independent, so every slicing must agree exactly).
    fn autotune_scan(&mut self) -> R {
        let t0 = Instant::now();
        let c = &self.core;
        let b = &mut self.b;
        let s = c.gpu.stream.clone();
        let (lh, hi) = (c.cfg.lin_heads, c.cfg.lin_heads as i32);
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut rnd = |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (((seed >> 40) as f32 / 16777216.0) - 0.5) * 2.0 * scale }).collect() };
        let nbig = lh * c.tdn * LIN_DK;
        s.memcpy_htod(&rnd(nbig, 0.1), &mut b.dq)?;
        s.memcpy_htod(&rnd(nbig, 0.1), &mut b.dk)?;
        s.memcpy_htod(&rnd(nbig, 1.0), &mut b.du)?;
        s.memcpy_htod(&rnd(nbig, 0.3), &mut b.dw)?;
        s.memcpy_htod(&rnd(lh * c.tdn * 64, 0.05), &mut b.daq)?;
        // cumulative log-decay inside a chunk: decreasing, small
        let cum: Vec<f32> = (0..lh * c.tdn).map(|i| -0.01 * ((i % 64) + 1) as f32).collect();
        s.memcpy_htod(&cum, &mut b.dcum)?;
        s.memcpy_htod(&vec![-0.64f32; lh * (c.tdn / 64)], &mut b.dcl)?;
        let mut st = s.alloc_zeros::<f32>(lh * LIN_DK * LIN_DK)?;
        let mut pick = HashMap::new();
        let mut detail = Vec::new();
        for &bucket in SCAN_BUCKETS.iter().filter(|&&b| b <= c.cap.min(c.tdn)) {
            let ti = bucket as i32;
            let mut cands: Vec<(&'static str, f64)> = Vec::new();
            let mut outs: Vec<Vec<u16>> = Vec::new();
            let mut run = |vi: usize, st: &mut CudaSlice<f32>, dn: &mut CudaSlice<u16>| -> R { let (_, ns, thr) = SCAN_VARIANTS[vi]; launch!(c.gpu, c.k.scan[vi], (lh, ns), thr, 0; &b.dq, &b.dk, &b.du, &b.dw, &b.daq, &b.dcum, &b.dcl, st, dn, &ti, &hi) };
            for vi in 0..SCAN_VARIANTS.len() {
                s.memset_zeros(&mut st)?;
                run(vi, &mut st, &mut b.dn)?; // warm-up, from zero state: this output is the one compared
                s.synchronize()?;
                outs.push(s.clone_dtoh(&b.dn)?[..bucket * lh * LIN_DK].to_vec());
            }
            // interleaved: each round times every variant once; the median over rounds is compared
            let mut times: Vec<Vec<f64>> = vec![Vec::new(); SCAN_VARIANTS.len()];
            for _ in 0..TUNE_REPS {
                for vi in 0..SCAN_VARIANTS.len() {
                    let a = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                    run(vi, &mut st, &mut b.dn)?;
                    let e = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                    e.synchronize()?;
                    times[vi].push(a.elapsed_ms(&e)? as f64);
                }
            }
            let meds: Vec<f64> = times.iter_mut().map(|t| median(t)).collect();
            for (vi, &(name, _, _)) in SCAN_VARIANTS.iter().enumerate() { cands.push((name, meds[vi])); }
            // the baseline slicing (variant 0) is the default; another must beat it by TUNE_MARGIN
            let mut vi = pick_stable(&meds, Some(0));
            let mut fell_back = false;
            if outs[vi] != outs[0] { eprintln!("autotune: {} output differs from the baseline slicing at T={bucket}; using the baseline", cands[vi].0); vi = 0; fell_back = true; }
            pick.insert(bucket, vi);
            detail.push(ScanRec { bucket, cands, chosen: SCAN_VARIANTS[vi].0, fell_back });
        }
        s.synchronize()?;
        self.core.scan_pick = pick;
        self.core.scan_detail = detail;
        self.core.tune_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    /// Pick the decode GEMV kernel per matrix shape: time every applicable variant over the model's real weights of that shape,
    /// rotated so the L2 cache cannot serve them (decode reads each weight once per token), and require bit-identical output to
    /// the reference kernel (same element-to-lane mapping, so every variant must agree exactly).
    fn autotune_gemv(&mut self) -> R {
        let t0 = Instant::now();
        let c = &self.core;
        let s = c.gpu.stream.clone();
        let mut by_shape: Vec<((usize, usize), Vec<&W>)> = Vec::new();
        let mut ws: Vec<&W> = vec![c.head_rows()];
        for l in &c.layers {
            ws.extend([&l.gate, &l.up, &l.down]);
            match &l.mixer {
                Mixer::Linear { qkv, z, ab, out, .. } => { ws.extend([qkv, z, out]); if !qkv.quantized() { ws.push(ab); } }
                Mixer::Attn { q, k, v, o, .. } => ws.extend([q, k, v, o]),
            }
        }
        for w in ws.into_iter().filter(|w| !w.quantized()) {
            match by_shape.iter_mut().find(|(sh, _)| *sh == (w.n, w.k)) {
                Some((_, v)) => v.push(w),
                None => by_shape.push(((w.n, w.k), vec![w])),
            }
        }
        let mut seed = 0xD1B54A32D192ED03u64;
        let maxk = by_shape.iter().map(|x| x.0 .1).max().unwrap_or(1);
        let x = s.clone_htod(&noise_f16(&mut seed, maxk))?;
        let maxn = by_shape.iter().map(|x| x.0 .0).max().unwrap_or(1);
        let mut y = s.alloc_zeros::<u16>(maxn)?;
        let (mut pick, mut detail) = (HashMap::new(), Vec::new());
        let (mut pairs, mut differ) = (0usize, 0usize);
        for ((n, k), insts) in &by_shape {
            let rot: Vec<&&W> = insts.iter().take(8).collect();
            let (ni, ki) = (*n as i32, *k as i32);
            let mut cands: Vec<(&'static str, f64)> = Vec::new();
            let mut outs: Vec<Vec<u16>> = Vec::new();
            let mut idx: Vec<usize> = Vec::new();
            for (vi, &(name, warps, rpw, kc)) in GEMV_VARIANTS.iter().enumerate() {
                if kc != 0 && kc * 256 != *k { continue; }
                if kc == 0 && k % 256 != 0 { continue; }
                let mut run = |w: &W, y: &mut CudaSlice<u16>| -> R { launch!(c.gpu, c.k.gemv_v[vi], (div_ceil(*n, warps * rpw), 1), 32 * warps, if vi == 0 { *k * 4 } else { 0 }; &x, &w.buf, y, &ni, &ki) };
                run(rot[0], &mut y)?;
                s.synchronize()?;
                outs.push(s.clone_dtoh(&y)?[..*n].to_vec());
                let mut tmin = f64::MAX;
                for _ in 0..4 {
                    let a = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                    for w in &rot { run(w, &mut y)?; }
                    let e = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                    e.synchronize()?;
                    tmin = tmin.min(a.elapsed_ms(&e)? as f64 * 1e3 / rot.len() as f64);
                }
                cands.push((name, tmin));
                idx.push(vi);
            }
            for o in outs.iter().skip(1) { pairs += 1; differ += usize::from(o != &outs[0]); }
            let Some(bi) = (0..cands.len()).min_by(|&p, &q| cands[p].1.partial_cmp(&cands[q].1).unwrap()) else {
                eprintln!("autotune: gemv {n}x{k}: no variant fits (K % 256 != 0); using the reference kernel");
                continue;
            };
            let mut vi = idx[bi];
            if outs[bi] != outs[0] { eprintln!("autotune: gemv {} differs from the reference kernel on {n}x{k}; using the reference", cands[bi].0); vi = 0; }
            pick.insert((*n, *k), vi);
            let t_us = cands.iter().find(|c| c.0 == GEMV_VARIANTS[vi].0).map(|c| c.1).unwrap_or(1.0);
            detail.push(GemvRec { launch: None, n: *n, k: *k, instances: insts.len(), chosen: GEMV_VARIANTS[vi].0, gb_s: (*n * *k * 2) as f64 / (t_us * 1e-6) / 1e9, cands });
        }
        let q_pick = c.autotune_q(&mut detail)?;
        self.core.gemv_pick = pick;
        self.core.q_pick = q_pick;
        self.core.read_gbs = detail.iter().max_by_key(|r| r.n * r.k).map_or(0.0, |r| r.gb_s);
        self.core.gemv_detail = detail;
        self.core.tune_ms += t0.elapsed().as_secs_f64() * 1e3;
        // Issue #52: decode logits under the live picks, and under each variant forced on every shape it fits (reference elsewhere).
        eprintln!("gemv identity: {pairs} variant/shape pairs on the real weights, {differ} differ from the reference");
        if self.core.max_ctx < 20 { return Ok(()); }
        let live_map = self.core.gemv_pick.clone();
        let shapes: Vec<(usize, usize)> = live_map.keys().copied().collect();
        let live = self.decode_fingerprint()?;
        let (mut sets, mut other) = (0usize, Vec::new());
        for (vi, &(name, _, _, kc)) in GEMV_VARIANTS.iter().enumerate() {
            let fit = |k: usize| kc == 0 || kc * 256 == k;
            if !shapes.iter().any(|&(_, k)| fit(k)) { continue; }
            self.core.gemv_pick = shapes.iter().map(|&(n, k)| ((n, k), if fit(k) { vi } else { 0 })).collect();
            sets += 1;
            let fp = self.decode_fingerprint()?;
            if fp != live { other.push(format!("{name} {fp:016x}")); }
        }
        self.core.gemv_pick = live_map;
        eprintln!("decode logits fingerprint {live:016x}: {sets} forced GEMV sets, {} with another fingerprint{}", other.len(), other.iter().map(|s| format!(" ({s})")).collect::<String>());
        Ok(())
    }

    /// Replace the greedy pick of the last logits with a sampled token: `pos` is its position in the answer.
    pub fn sample(&mut self, s: &Sampling, pos: u64) -> R {
        if let Some(d) = self.decoder.as_mut().filter(|d| d.last) { return d.e.sample(s, pos); }
        if self.by_rows() { self.gather_logits(1)?; }
        self.sample_last(s, pos)
    }

    fn sample_last(&mut self, s: &Sampling, pos: u64) -> R {
        let Engine { core: c, b, sampler, batch, all_logits, .. } = self.end_mut();
        if sampler.is_none() { *sampler = Some(Sampler::new(&c.gpu, c.cfg.whole().vocab, batch.as_ref().map_or(1, |b| b.next.len()))?); }
        sampler.as_mut().unwrap().run(&c.gpu, &c.prof, all_logits.as_ref().unwrap_or(&b.logits), &[(*s, pos)], &mut b.next)
    }

    /// The token behind the last logits: the most likely one, or with `sampling` the drawn one (see `sample`), as far as `rules` allow it. They are told of it.
    pub fn pick(&mut self, sampling: Option<(Sampling, u64)>, rules: Option<&mut Rules>) -> R<u32> {
        let Some(rules) = rules else {
            if let Some((s, pos)) = &sampling { self.sample(s, *pos)?; }
            return self.read_token();
        };
        if let Some(d) = self.decoder.as_mut().filter(|d| d.last) { return d.e.pick(sampling, Some(rules)); }
        if self.by_rows() { self.gather_logits(1)?; }
        let edits = rules.rows(&[]);
        let tops = {
            let Engine { core: c, b, batch, editor, all_logits, .. } = self.end_mut();
            let (v, rows) = (c.cfg.whole().vocab, batch.as_ref().map_or(1, |b| b.next.len()));
            if editor.is_none() { *editor = Some(Editor::new(&c.gpu, v, rows)?); }
            let logits = all_logits.as_mut().unwrap_or(&mut b.logits);
            let tops = editor.as_mut().unwrap().run(&c.gpu, &c.prof, logits, &edits, rules.top)?;
            c.argmax(logits, &mut b.next, 1, v)?;
            tops
        };
        if let Some((s, pos)) = &sampling { self.sample_last(s, *pos)?; }
        let tok = match edits[0].force { Some(t) => t, None => self.read_token()? };
        let known = match rules.top {
            None => None,
            Some(most) => {
                let e = self.end();
                e.settle()?;
                let logits = e.all_logits.as_ref().unwrap_or(&e.b.logits);
                Some(tops.known(0, tok, most, &edits[0], || e.core.gpu.read_one("a logit", logits, tok as usize))?)
            }
        };
        rules.took(tok, known);
        Ok(tok)
    }

    // The host copy must wait for the GPU: forward() only enqueues work (issue #51).
    pub fn read_token(&self) -> R<u32> {
        let e = self.end();
        e.settle()?;
        let tok = e.core.gpu.read_verified("next token", &e.b.next)?[0] as u32;
        // argmax gives -1 for a NaN or +inf logit and no index when every logit is -inf; the usual cause is a value past the fp16 range
        if tok as usize >= self.core.cfg.whole().vocab { return Err("no next token: a logit is NaN or +infinity, or all are -infinity (most likely an activation is larger than fp16 can hold, 65504)".into()); }
        Ok(tok)
    }

    pub fn read_logits(&self) -> R<Vec<f32>> {
        let e = self.end();
        e.settle()?;
        let mut all = e.core.gpu.read_verified("logits", &e.b.logits)?;
        if let Some(n) = e.next.as_ref().filter(|_| e.by_rows()) { all.extend(n.e.read_logits()?); }
        Ok(all)
    }

    pub fn take_prof(&self) -> R<BTreeMap<&'static str, Agg>> {
        let mut all = self.core.prof.drain()?;
        for (name, a) in self.next.iter().map(|n| &n.e).chain(self.decoder.iter().map(|d| &d.e)).map(|e| e.take_prof()).collect::<R<Vec<_>>>()?.into_iter().flatten() {
            let e = all.entry(name).or_default();
            *e = Agg { calls: e.calls + a.calls, ms: e.ms + a.ms, bytes: e.bytes + a.bytes, flops: e.flops + a.flops };
        }
        Ok(all)
    }

    /// The last layer's K, then V, read back and then cleared: chunk-test compares them with and without the skip of forward_launches.
    pub fn take_last_kv(&mut self, slot: usize) -> R<Vec<u16>> {
        let Engine { core: c, slots, next, .. } = self.end_mut();
        let Some(LState::Attn { k, v }) = slots[slot].st.get_mut(c.cfg.layers - 1) else { return Err("the last layer is not full attention".into()) };
        c.gpu.stream.synchronize()?;
        let mut out = c.gpu.read_verified("last layer K", k)?;
        out.extend(c.gpu.read_verified("last layer V", v)?);
        c.gpu.stream.memset_zeros(k)?;
        c.gpu.stream.memset_zeros(v)?;
        if let Some(n) = next { out.extend(n.e.take_last_kv(slot)?); }
        Ok(out)
    }

    /// Run `toks` at positions pos0.. through the model. With `logits`, computes last-token logits + greedy argmax; without, a full-attention
    /// last layer only stores its K and V (unless `cap` is set), so only the KV cache and the DeltaNet states hold results.
    /// `cap` receives the fp32 hidden state after every layer, for verification.
    pub fn forward(&mut self, slot: usize, toks: &[u32], pos0: usize, logits: bool, cap: Option<&mut Vec<Vec<f32>>>) -> R {
        self.forward_saving(slot, toks, pos0, logits, cap, &[])
    }

    /// `forward`, keeping the DeltaNet and conv states after `p` prompt tokens in saved state `i` for each `(p, i)` of `snaps` with p in this call.
    fn forward_saving(&mut self, slot: usize, toks: &[u32], pos0: usize, logits: bool, cap: Option<&mut Vec<Vec<f32>>>, snaps: &[(usize, usize)]) -> R {
        self.tail = None;
        let text = self.plain(toks).into_owned();
        if let Some(d) = &mut self.decoder {
            d.last = false;
            d.e.look_up(slot, &text, pos0, &mut Vec::new()); // guesses come from the prompt too
            if logits && d.e.draft.is_some() { self.tail = Some((slot, pos0 + toks.len(), toks.len(), toks[toks.len().saturating_sub(draft::END)..].to_vec())); }
        }
        self.slots[slot].live = false;
        if self.by_turns() { return self.leg(slot, toks, pos0, logits, cap, snaps); }
        if self.by_rows() {
            self.read_ends_before(std::iter::once(slot))?;
            self.tell();
            let mut other = cap.is_some().then(Vec::new); // both cards must run the same layers
            return self.both(|e| e.forward_saving(slot, toks, pos0, logits, cap, snaps), |e| e.forward_saving(slot, toks, pos0, logits, other.as_mut(), snaps));
        }
        if (self.core.q4.is_some() || self.draft.is_some()) && toks.len() == 1 {
            if cap.is_some() { return Err("no capture of one token of Qwen4, or where steps have guesses (FERRIX_DRAFT=0)".into()); }
            self.slots[slot].cut(pos0);
            return self.decode_rows(&[toks[0] as i32, pos0 as i32, slot as i32], 1, false);
        }
        let call = self.begin_call(&[(slot, toks, pos0, snaps)], logits)?;
        self.launch_all(&call, cap)?;
        self.ended(&call);
        Ok(())
    }

    /// Have buffers and memory for a prompt call of these parts (slot, tokens, their place in the text, states to save), and send the tokens. It is then to be
    /// launched. `logits`: all of them end their prompts.
    fn begin_call(&mut self, parts: &[(usize, &[u32], usize, &[(usize, usize)])], logits: bool) -> R<Call> {
        self.read_ends_before(parts.iter().map(|p| p.0))?;
        let t: usize = parts.iter().map(|p| p.1.len()).sum();
        let (mut segs, mut ids) = (Vec::new(), Vec::new());
        let ((turns, of), shown) = (self.turns(parts, t), Self::shows(parts)?);
        for (&(slot, toks, pos0, snaps), turn) in parts.iter().zip(of) {
            if toks.is_empty() || t > self.core.tmax || pos0 + toks.len() > self.core.max_ctx {
                return Err(format!("forward: t={t} pos0={pos0} out of range (tmax {}, max_ctx {})", self.core.tmax, self.core.max_ctx).into());
            }
            self.slots[slot].cut(pos0);
            self.back_kv(slot, pos0 + toks.len())?;
            let at = snaps.iter().filter(|s| s.0 > pos0 && s.0 <= pos0 + toks.len()).map(|&(p, i)| (p - pos0, i)).collect();
            segs.push(Seg { slot, row: ids.len(), t: toks.len(), pos0, turn, at });
            ids.extend(self.plain(toks).iter().map(|&x| x as i32));
        }
        let set = self.take_set(t)?;
        let own = ids.clone();
        for &(slot, toks, pos0, _) in parts { let toks = self.plain(toks); self.look_up(slot, &toks, pos0, &mut ids); }
        if t == 1 { self.core.add_rows(&own, &mut ids)?; } else { self.core.send_rows(&mut self.b, &own)?; }
        self.core.gpu.ids_upload_verified(&ids, &mut self.b.tok)?;
        if let Some(m) = &self.core.moe { if t == 1 { m.step(usize::from(logits))?; } else { m.wake(); } }
        Ok(Call { segs, t, logits, layer: 0, lin: 0, stop: usize::MAX, set, turns, shown, took: Default::default() })
    }

    /// `forward_launches` here and, on two cards, for the layers behind them.
    fn launch_all(&mut self, call: &Call, mut cap: Option<&mut Vec<Vec<f32>>>) -> R {
        self.forward_launches(&mut call.clone(), cap.as_deref_mut(), None)?;
        self.pass_on(call.t, call.t > 1, |e| e.launch_all(call, cap))
    }

    /// One decode token (greedy, with logits). Replays a CUDA graph of the token's launches when it can, else runs `forward`.
    pub fn forward_decode(&mut self, slot: usize, tok: u32, pos: usize) -> R {
        if self.decoder.is_some() { return self.hand_over(slot, pos)?.forward_decode(slot, tok, pos); }
        // with guesses the first card decides what a step has
        if self.by_rows() && self.draft.is_none() { return self.both(|e| e.forward_decode(slot, tok, pos), |e| e.forward_decode(slot, tok, pos)); }
        if !self.use_graph || !self.core.graph_ok() || pos + 1 > self.core.max_ctx { return self.forward(slot, &[tok], pos, true, None); }
        self.slots[slot].cut(pos);
        if self.draft.is_some() { return self.decode_ahead(slot, tok, pos); }
        if self.core.q4.is_some() { return self.decode_rows(&[tok as i32, pos as i32, slot as i32], 1, true); }
        let mut ids = vec![tok as i32];
        self.core.add_rows(&[tok as i32], &mut ids)?;
        self.before_step(std::iter::once((slot, pos)))?;
        self.core.gpu.ids_upload_verified(&ids, &mut self.b.tok)?;
        self.replay(slot, pos)
    }

    /// The launches of the decode token at `pos` from a CUDA graph, captured on first use.
    fn replay(&mut self, slot: usize, pos: usize) -> R {
        let (ctx, turn) = (pos + 1, pos as i32 + self.slots[slot].shift);
        let long = ctx > DEC_SPLIT_KEYS;
        if self.slots[slot].graphs[long as usize].is_none() {
            let (stream, k) = (self.core.gpu.stream.clone(), &self.core.k);
            let kernels = Kernels { rope: k.rope.cu_function(), kv_store: k.kv_store.cu_function(), attn: k.attn.cu_function(), dec_part: k.attn_dec_part.cu_function(), dec_merge: k.attn_dec_merge.cu_function() };
            let al = self.core.layers.iter().filter(|l| matches!(l.mixer, Mixer::Attn { .. })).count();
            let g = DecodeGraph::capture(&stream, &kernels, al, long, || {
                let before = self.core.prof.launches.get();
                let one = Seg { slot, row: 0, t: 1, pos0: pos, turn: vision::Turn::From(turn), at: Vec::new() };
                self.forward_launches(&mut Call { segs: vec![one], t: 1, logits: true, layer: 0, lin: 0, stop: usize::MAX, set: 0, turns: None, shown: Vec::new(), took: Default::default() }, None, None)?;
                Ok(self.core.prof.launches.get() - before)
            })?;
            self.slots[slot].graphs[long as usize] = Some(g);
        }
        self.slots[slot].ahead = true;
        let g = self.slots[slot].graphs[long as usize].as_mut().unwrap();
        self.core.prof.launches.set(self.core.prof.launches.get() + g.launches);
        self.core.gpu.ctx.bind_to_thread()?;
        if let Some(m) = &self.core.moe { m.step(1)?; }
        g.run(pos, turn, ctx, if long { dec_splits(ctx) } else { 0 })?;
        self.pass_on(1, false, |e| e.replay(slot, pos))
    }

    pub fn slots(&self) -> usize { self.slots.len() }

    /// Length of the common start of `toks` and the tokens slot `slot` holds, and the number it holds: which free slot saves a new prompt the most reading.
    pub fn held(&self, slot: usize, toks: &[u32]) -> (usize, usize) {
        let held = &self.slots[slot].held;
        (held.iter().zip(toks).take_while(|(a, b)| a == b).count(), held.len())
    }

    /// The next tokens of each lane, in lane order: one, and more where guesses were right. None where a row is broken (see read_token). Lanes share one read of
    /// the weights, BATCH_MAX at a time; a lane alone runs `forward_decode`. Every lane gets the bits of `forward_decode`, whatever runs next to it. `logits`
    /// takes the logits of all these tokens in turn. `rules`: those of each lane, or nothing at all; they are told of the tokens.
    pub fn step(&mut self, lanes: &[Lane], rules: &mut [Option<&mut Rules>], mut logits: Option<&mut Vec<Vec<f32>>>) -> R<Vec<Option<Vec<u32>>>> {
        let mut seen = std::collections::HashSet::new();
        if let Some(l) = lanes.iter().find(|l| l.slot >= self.slots.len() || l.pos >= self.core.max_ctx || !seen.insert(l.slot)) {
            return Err(format!("step: slot {} at position {} (of {} slots, context {})", l.slot, l.pos, self.slots.len(), self.core.max_ctx).into());
        }
        if self.decoder.is_some() {
            for l in lanes { self.hand_over(l.slot, l.pos)?; }
            return self.decoder.as_mut().unwrap().e.step(lanes, rules, logits);
        }
        let vocab = self.core.cfg.whole().vocab;
        let token = |t: i32| (t >= 0 && (t as usize) < vocab).then_some(t as u32);
        let mut out = Vec::with_capacity(lanes.len());
        for (g, group) in lanes.chunks(BATCH_MAX).enumerate() {
            let rules = rules.get_mut(g * BATCH_MAX..).unwrap_or_default();
            if let [l] = group {
                self.forward_decode(l.slot, l.tok, l.pos)?;
                if let Some(Some(r)) = rules.first_mut() {
                    out.push(Some(vec![self.pick(l.sampling, Some(r))?]));
                    if let Some(all) = logits.as_deref_mut() { all.push(self.read_logits()?); }
                    continue;
                }
                if let Some((s, at)) = &l.sampling { self.sample(s, *at)?; }
                let end = self.end();
                end.settle()?;
                out.push(token(end.core.gpu.read_verified("next token", &end.b.next)?[0]).map(|t| vec![t]));
                if let Some(all) = logits.as_deref_mut() { all.push(self.read_logits()?); }
                continue;
            }
            for l in group { self.slots[l.slot].cut(l.pos); }
            // the sampled lanes take the first rows: the sampler draws rows 0.. and leaves the greedy pick of the others
            let mut order: Vec<usize> = (0..group.len()).collect();
            order.sort_by_key(|&i| group[i].sampling.is_none());
            let toks = self.ahead(&order.iter().map(|&i| (group[i].slot, group[i].tok, group[i].pos)).collect::<Vec<_>>())?;
            // a row per token: its lane, and which of the lane's it is
            let rows: Vec<(&Lane, usize, u32)> = order.iter().zip(&toks).flat_map(|(&i, t)| t.iter().enumerate().map(move |(j, &t)| (&group[i], j, t))).collect();
            let n = rows.len();
            let ids: Vec<i32> = rows.iter().map(|r| r.2 as i32).chain(rows.iter().map(|r| (r.0.pos + r.1) as i32)).chain(rows.iter().map(|r| r.0.slot as i32)).collect();
            self.decode_rows(&ids, n, true)?;
            let reqs: Vec<(Sampling, u64)> = rows.iter().filter_map(|r| r.0.sampling.map(|(s, at)| (s, at + r.1 as u64))).collect();
            // while the cards work: what the rules make of each row
            let ruled = rules.iter().take(group.len()).any(Option::is_some);
            let most = rules.iter().flatten().filter_map(|r| r.top).max();
            let mut edits = Vec::new();
            if ruled { for (&i, t) in order.iter().zip(&toks) { match &mut rules[i] { Some(r) => edits.extend(r.rows(&t[1..])), None => edits.extend(t.iter().map(|_| Edits::default())) } } }
            if self.by_rows() && (logits.is_some() || !reqs.is_empty() || ruled) { self.gather_logits(n)?; }
            let end = self.end_mut();
            let Engine { core: c, batch, sampler, editor, all_logits, .. } = &mut *end;
            let bt = batch.as_mut().ok_or("step: one slot")?;
            let lg = all_logits.as_mut().unwrap_or(&mut bt.logits);
            let mut tops = None;
            if ruled {
                if editor.is_none() { *editor = Some(Editor::new(&c.gpu, vocab, bt.next.len())?); }
                tops = Some(editor.as_mut().unwrap().run(&c.gpu, &c.prof, lg, &edits, most)?);
                c.argmax(lg, &mut bt.next, n, vocab)?;
            }
            let lg = &*lg;
            if !reqs.is_empty() {
                if sampler.is_none() { *sampler = Some(Sampler::new(&c.gpu, vocab, bt.next.len())?); }
                sampler.as_mut().unwrap().run(&c.gpu, &c.prof, lg, &reqs, &mut bt.next)?;
            }
            c.gpu.stream.synchronize()?;
            let mut next = c.gpu.read_verified("next tokens", &bt.next)?;
            for (next, e) in next.iter_mut().zip(&edits) { if let Some(t) = e.force { *next = t as i32; } }
            let mut known = Vec::new();
            if let (Some(tops), Some(most)) = (&tops, most) {
                for (row, e) in edits.iter().enumerate() {
                    known.push(token(next[row]).map(|t| tops.known(row, t, most, e, || c.gpu.read_one("a logit", lg, row * vocab + t as usize))).transpose()?);
                }
            }
            let all = match logits { Some(_) => c.gpu.read_verified("logits", lg)?, None => Vec::new() };
            end.settle()?;
            let (mut got, mut first) = (vec![(0, None); group.len()], 0);
            for (&i, toks) in order.iter().zip(&toks) {
                let mut own: Vec<u32> = Vec::new();
                // the token of a row counts if the row's own token was the one of the row in front of it
                for (j, &t) in toks.iter().enumerate() { if j > 0 && own.last() != Some(&t) { break; } let Some(t) = token(next[first + j]) else { break }; own.push(t); }
                if let Some(d) = &mut self.draft { d.checked(group[i].slot, toks, group[i].pos, own.len()); }
                if let Some(Some(r)) = rules.get_mut(i) {
                    for (j, &t) in own.iter().enumerate() {
                        let k = r.top.and_then(|most| Some(known[first + j].as_ref()?.first(most)));
                        r.took(t, k);
                    }
                }
                got[i] = (first, (!own.is_empty()).then_some(own));
                first += toks.len();
            }
            for (first, own) in got {
                if let Some(l) = logits.as_deref_mut() { for row in first..first + own.as_ref().map_or(1, Vec::len) { l.push(all[row * vocab..(row + 1) * vocab].to_vec()); } }
                out.push(own);
            }
        }
        Ok(out)
    }

    /// One decode step of `n` rows, two at least except in Qwen4 and where steps have guesses; `ids`: their tokens, then positions, then slots.
    fn decode_rows(&mut self, ids: &[i32], n: usize, graph: bool) -> R {
        if self.by_rows() {
            self.tell();
            return self.both(|e| e.decode_rows(ids, n, graph), |e| e.decode_rows(ids, n, graph));
        }
        self.before_step((0..n).map(|i| (ids[2 * n + i] as usize, ids[n + i] as usize)))?;
        let mut all = Cow::from(ids);
        if let Some(d) = &mut self.draft { all.to_mut().extend(d.begin(&ids[2 * n..])); }
        if self.core.q4.is_some() || self.draft.is_some() { for i in 0..n { self.look_up(ids[2 * n + i] as usize, &[ids[i] as u32], ids[n + i] as usize, all.to_mut()); } }
        if self.core.words.is_some() { self.core.add_rows(&ids[..n], all.to_mut())?; }
        self.core.gpu.ids_upload_verified(&all, &mut self.b.tok)?;
        for &s in &ids[2 * n..] { self.slots[s as usize].ahead = true; }
        self.decode_batch(n, graph)?;
        self.pass_on(n, false, |e| e.decode_rows(ids, n, graph))
    }

    /// The launches of `decode_rows`, ids, positions and slots already in `b.tok`: a CUDA graph per `n`, or plain launches.
    fn decode_batch(&mut self, n: usize, graph: bool) -> R {
        if !graph || !self.use_graph || !self.core.graph_ok() {
            if let Some(m) = &self.core.moe { m.step(n)?; }
            return self.batch_launches(n);
        }
        if self.batch.as_ref().is_some_and(|bt| bt.graphs[n - 1].is_none()) {
            let stream = self.core.gpu.stream.clone();
            let g = DecodeGraph::fixed(&stream, || {
                let before = self.core.prof.launches.get();
                self.batch_launches(n)?;
                Ok(self.core.prof.launches.get() - before)
            })?;
            self.batch.as_mut().unwrap().graphs[n - 1] = Some(g);
        }
        let g = self.batch.as_mut().and_then(|bt| bt.graphs[n - 1].as_mut()).ok_or("step: one slot")?;
        self.core.prof.launches.set(self.core.prof.launches.get() + g.launches);
        if let Some(m) = &self.core.moe { m.step(n)?; }
        g.replay()
    }

    /// `forward_launches` for one token of each of `n` requests: the same kernels where they take rows, the batched ones elsewhere.
    fn batch_launches(&mut self, n: usize) -> R {
        let Engine { core: c, b, batch, fed, next, draft, .. } = self;
        let bt = batch.as_mut().ok_or("step: one slot")?;
        let keep = |b: &Bufs| draft.as_ref().map_or(Ok(()), |d| c.keep(&b.h, d.kept(), c.kept_norm(), Some((&b.tok.slice(2 * n..3 * n), false)), n));
        let hd = c.cfg.hidden;
        if !*fed { c.embed_rows(b, n, Some(c.rows_at(n)))?; }
        if c.q4.is_some() {
            for (li, l) in c.layers.iter().enumerate() {
                c.enter(b, li, li > 0, n, qwen4::Past::Step(&bt.tabs[c.cfg.layers].0))?;
                c.layer_batch(l, li, bt, b, n)?;
            }
            c.hyper_add(b, n)?;
            keep(b)?;
            c.hyper_top(b, None, n)?;
            c.step_logits(bt, n, &b.xn, if n == 1 { &b.logits } else { &bt.logits })?;
            return if n == 1 { c.greedy(&b.logits, &mut b.next, 1) } else { c.greedy(&bt.logits, &mut bt.next, n) };
        }
        c.rmsnorm_f("norm.input", &b.h.slice(0..n * hd), &mut b.xn, &c.layers[0].in_norm, n, hd)?;
        for (li, l) in c.layers.iter().enumerate() {
            c.layer_batch(l, li, bt, b, n)?;
            let out = c.whole(Part::Hidden, &b.tmp, &mut b.all, n)?;
            c.end_layer(li, &mut b.h, out, &mut b.xn, n, hd)?;
        }
        if next.is_some() { return Ok(()); }
        keep(b)?;
        c.rmsnorm_f("norm.final", &b.h.slice(0..n * hd), &mut bt.last_n, &c.final_norm, n, hd)?;
        c.step_logits(bt, n, &bt.last_n, if n == 1 { &b.logits } else { &bt.logits })?;
        if n == 1 { c.greedy(&b.logits, &mut b.next, 1) } else { c.greedy(&bt.logits, &mut bt.next, n) }
    }

    /// The launches of a call for the layers of this card, from the one on where it stands, with the ids of its tokens or the rows of `h` already there and
    /// everything range-checked. With `within` it stops between two layers when the next one would end later than that many milliseconds from now. True: it is
    /// through. If one prompt ends in it, its logits are there; for several, see `last_of`.
    fn forward_launches(&mut self, call: &mut Call, mut cap: Option<&mut Vec<Vec<f32>>>, within: Option<f64>) -> R<bool> {
        let Engine { core: c, b, slots, fed, next, given, .. } = self;
        let (t, logits, hd, first, start) = (call.t, call.logits, c.cfg.hidden, call.layer, Instant::now());
        if first == 0 {
            for g in &call.segs {
                let ahead = &mut slots[g.slot].ahead;
                if t > 1 && *ahead { return Err("a prompt can only be read after a reset or a restored state, not after decoded tokens".into()); }
                *ahead = t == 1;
            }
            if let Some(turns) = &call.turns { c.gpu.put_verified("positions", turns, &mut b.turn)?; }
            if !*fed {
                c.embed_rows(b, t, (t == 1).then_some(1))?;
                for s in &call.shown { c.show(b, s)?; }
                // a prompt of vectors: its rows go over those of the placeholder tokens
                let at = call.segs[0].pos0 * hd;
                if at < given.len() { c.gpu.put_verified("embeddings", &given[at..at + t * hd], &mut b.h)?; }
            }
            // layers after the first get their input norm from the previous layer's fused add (see add.mlp below)
            if c.q4.is_none() { c.rmsnorm_f("norm.input", &b.h.slice(0..t * hd), &mut b.xn, &c.layers[0].in_norm, t, hd)?; }
        }
        for (li, l) in c.layers.iter().enumerate().skip(first) {
            if li >= call.stop { return Ok(false); }
            if let Some(ms) = within.filter(|_| li > first) {
                c.gpu.stream.synchronize()?;
                let took = start.elapsed().as_secs_f64() * 1e3;
                if took + took / (li - first) as f64 > ms { return Ok(false); }
            }
            if c.q4.is_some() { c.enter(b, li, li > 0 && cap.is_none(), t, qwen4::Past::Call(&mut call.parts(slots, c.cfg.layers)))?; }
            // Without logits nothing reads the last layer's output (the next call's embed overwrites h): a full-attention last layer only stores its K
            // and V. A capture wants every layer's output.
            let full = logits || cap.is_some() || c.cfg.from + li + 1 < c.cfg.of;
            c.layer(l, &mut call.parts(slots, li), b, t, full, call.lin)?;
            (call.layer, call.lin) = (li + 1, call.lin + usize::from(c.cfg.linear[li]));
            if !full { return Ok(true); } // the final add would not be read
            if c.q4.is_none() {
                let out = c.whole(Part::Hidden, &b.tmp, &mut b.all, t)?;
                c.end_layer(li, &mut b.h, out, &mut b.xn, t, hd)?;
            } else if cap.is_some() || li + 1 == c.cfg.layers { c.hyper_add(b, t)?; }
            if let Some(cap) = cap.as_deref_mut() {
                c.gpu.stream.synchronize()?;
                cap.push(c.gpu.stream.clone_dtoh(&b.h.slice(..t * c.cfg.width()))?);
            }
        }
        if logits && next.is_none() && call.segs.len() == 1 { c.head(b, t, t == 1)?; }
        Ok(true)
    }
}

impl Core {
    /// Copy `src` into `dst` (same length, a whole number of 32-bit words) and add the words that then differ to `diff`. A device-to-device copy can flip
    /// a bit (issue #64), and the check stays on the card: saved states never pass through host memory.
    fn copy_counted<T: cudarc::driver::DeviceRepr>(&self, src: &CudaView<T>, dst: &mut CudaViewMut<T>, diff: &mut CudaSlice<i32>) -> R {
        self.gpu.stream.memcpy_dtod(src, dst)?;
        let words = src.len() * std::mem::size_of::<T>() / 4;
        let n = words as i64;
        launch!(self.gpu, self.k.count_diff, (div_ceil(words, 256).min(4096), 1), 256, 0; src, &mut *dst, &n, &mut *diff)?;
        Ok(())
    }

    /// Split the merged in_a | in_b output (`ab`, rows of 2 * all value heads) into `a` and `bb` of this card's: one exact strided copy per matrix.
    fn split_ab(&self, ab: &CudaSlice<u16>, a: &mut CudaSlice<u16>, bb: &mut CudaSlice<u16>, t: usize) -> R {
        let (lh, all, at) = (self.cfg.lin_heads, self.cfg.whole().lin_heads, self.cfg.first_head());
        let (ti, ld, lhi, at_a, at_b) = (t as i32, (2 * all) as i32, lh as i32, at as i32, (all + at) as i32);
        let blocks = div_ceil(t * lh, 256).min(4096);
        self.prof.timed(&self.gpu, "lin.split_ab", (t * 2 * lh * 2) as u64, 0, || {
            launch!(self.gpu, self.k.split_cols, (blocks, 1), 256, 0; ab, &mut *a, &ti, &ld, &at_a, &lhi)?;
            launch!(self.gpu, self.k.split_cols, (blocks, 1), 256, 0; ab, &mut *bb, &ti, &ld, &at_b, &lhi)
        })
    }

    /// Fused gate+up+SwiGLU for a prefill chunk (t >= 16 on tensor cores). Returns false when the caller must run the unfused
    /// gate, up and swiglu kernels (decode, short chunks, no tensor cores, or no fused variant fits this GPU).
    fn gate_up_fused(&self, x: &CudaSlice<u16>, gate: &W, up: &W, y: &mut CudaSlice<u16>, t: usize) -> R<bool> {
        if self.use_tc && t > 1 && gate.swiglu_q(up) { return self.gemm_q("mlp.gate_up_swiglu", x, &[gate, up], &mut [y], t).map(|_| true); }
        if !self.use_tc || t < 16 || gate.k % 32 != 0 || gate.n % 2 != 0 || gate.quantized() || up.quantized() { return Ok(false); }
        let vi = match self.dual_pick.get(&m_bucket(t.min(self.cap))).copied().unwrap_or(Some(DUAL_DEFAULT)) { Some(vi) => vi, None => return Ok(false) };
        let Some(f) = self.k.dual.get(vi).and_then(|f| f.as_ref()) else { return Ok(false) };
        let bytes = (2 * gate.n * gate.k * 2 + t * gate.k * 2 + t * gate.n * 2) as u64;
        let flops = (4 * t * gate.n * gate.k) as u64;
        self.prof.timed(&self.gpu, "mlp.gate_up_swiglu", bytes, flops, || self.gpu.launch_dual(f, &DUAL_VARIANTS[vi], x, &gate.buf, &up.buf, y, t, gate.n, gate.k))?;
        Ok(true)
    }

    /// Gate, up and SwiGLU in one launch where a fused kernel covers the shape (prefill GEMM or decode GEMV); false otherwise.
    fn gate_up(&self, x: &CudaSlice<u16>, gate: &W, up: &W, y: &mut CudaSlice<u16>, t: usize) -> R<bool> {
        Ok(self.gate_up_fused(x, gate, up, y, t)? || self.gate_up_gemv(x, gate, up, y, t)?)
    }

    /// The decode graph needs the flash-attention path, 4 query heads per KV head, and no per-kernel profiling.
    fn graph_ok(&self) -> bool { self.use_fa && !self.prof.on.get() }

    /// The a and b gate columns of the in_a | in_b output for `t` tokens. At t == 1 the row is [a | b] and is read in place;
    /// longer chunks are split into `a` and `bb` first.
    fn ab_views<'a>(&self, ab: &'a CudaSlice<u16>, a: &'a mut CudaSlice<u16>, bb: &'a mut CudaSlice<u16>, t: usize) -> R<(CudaView<'a, u16>, CudaView<'a, u16>)> {
        let (lh, all, at) = (self.cfg.lin_heads, self.cfg.whole().lin_heads, self.cfg.first_head());
        if t == 1 { return Ok((ab.slice(at..at + lh), ab.slice(all + at..all + at + lh))); }
        self.split_ab(ab, a, bb, t)?;
        Ok((a.slice(0..t * lh), bb.slice(0..t * lh)))
    }

    /// Short conv + SiLU of `t` tokens, then roll the conv state. At t == 1 both are one launch (bit-identical to the two).
    fn conv_roll(&self, qkv: &CudaSlice<u16>, conv: &mut CudaSlice<u16>, conv_w: &CudaSlice<f32>, out: &mut CudaSlice<u16>, t: usize) -> R {
        let cd = self.cfg.conv_dim();
        let (ti, ci) = (t as i32, cd as i32);
        if t == 1 {
            return self.prof.timed(&self.gpu, "lin.conv", (cd * 12) as u64, (cd * 8) as u64, || launch!(self.gpu, self.k.conv_step, (div_ceil(cd, 256), 1), 256, 0; qkv, &mut *conv, conv_w, &mut *out, &ci));
        }
        let blocks = div_ceil(t * cd, 256).min(4096);
        self.prof.timed(&self.gpu, "lin.conv", (t * cd * 4 + cd * 8) as u64, (t * cd * 8) as u64, || launch!(self.gpu, self.k.conv_silu, (blocks, 1), 256, 0; qkv, &*conv, conv_w, &mut *out, &ti, &ci))?;
        self.conv_state(&qkv.slice(0..t * cd), conv, t)
    }

    /// Roll the conv state by the `t` new tokens (the chunked path calls this after `dn_conv_prep`, which reads the old state).
    fn conv_state(&self, qkv: &CudaView<u16>, conv: &mut CudaSlice<u16>, t: usize) -> R {
        let (ti, ci) = (t as i32, self.cfg.conv_dim() as i32);
        let cd = self.cfg.conv_dim();
        self.prof.timed(&self.gpu, "lin.conv_state", (cd * 12) as u64, 0, || launch!(self.gpu, self.k.conv_state, (div_ceil(cd, 128), 1), 128, 0; qkv, &mut *conv, &ti, &ci))
    }

    /// Decode (t = 1): gate GEMV, up GEMV and SwiGLU in one launch. Returns false when no kernel covers this K.
    fn gate_up_gemv(&self, x: &CudaSlice<u16>, gate: &W, up: &W, y: &mut CudaSlice<u16>, t: usize) -> R<bool> {
        if t != 1 || gate.n != up.n || gate.k != up.k || gate.k % 256 != 0 { return Ok(false); }
        if gate.swiglu_q(up) { return self.gemv_q("mlp.gate_up_swiglu", true, x, &[gate, up], &[&*y], 1).map(|_| true); }
        if gate.quantized() || up.quantized() { return Ok(false); }
        let Some((_, f)) = self.k.gvs.iter().find(|(kc, _)| *kc * 256 == gate.k) else { return Ok(false) };
        let n = gate.n as i32;
        let bytes = (2 * gate.n * gate.k * 2 + gate.k * 2 + gate.n * 2) as u64;
        self.prof.timed(&self.gpu, "mlp.gate_up_swiglu", bytes, (4 * gate.n * gate.k) as u64, || launch!(self.gpu, f, (div_ceil(gate.n, 8), 1), 256, 0; x, &gate.buf, &up.buf, y, &n))?;
        Ok(true)
    }

    /// Three matrices that read the same x, the first of them quantized, in one launch.
    fn same_x_q(&self, name: &'static str, x: &CudaSlice<u16>, ws: [&W; 3], mut ys: [&mut CudaSlice<u16>; 3], t: usize) -> R {
        if t == 1 { self.gemv_q(name, false, x, &ws, &ys.each_ref().map(|y| &**y), 1) } else { self.gemm_q(name, x, &ws, &mut ys, t) }
    }

    /// Prefill of `t` rows: Y = X W^T for a quantized matrix or for each of three, or gate and up with SwiGLU for two.
    fn gemm_q(&self, name: &'static str, x: &CudaSlice<u16>, ws: &[&W], ys: &mut [&mut CudaSlice<u16>], t: usize) -> R {
        let vi = match self.q_tune.get(&(q_label(ws, ws.len() == 2), m_bucket(t.min(self.cap)))) { Some(&vi) => vi, None => *self.q_tiles(ws).first().ok_or("no quantized tile fits this GPU")? };
        let (n, k, bytes): (usize, usize, usize) = (ws.iter().map(|w| w.n).sum(), ws[0].k, ws.iter().map(|w| w.bytes()).sum());
        self.prof.timed(&self.gpu, name, (bytes + t * (n + k) * 2) as u64, (2 * t * n * k) as u64, || self.launch_q_tile(vi, x, ws, ys, t))
    }

    fn launch_q_tile(&self, vi: usize, x: &CudaSlice<u16>, ws: &[&W], ys: &mut [&mut CudaSlice<u16>], t: usize) -> R {
        let (f, v, k) = (self.q_tile_fn(vi, ws).unwrap(), &Q_TILES[vi], ws[0].k);
        if let ([a, b, c], [ya, yb, yc]) = (ws, &mut *ys) {
            let d = QDims { ty: [a, b, c].map(|w| w.dtype.ggml()), n: [a, b, c].map(|w| w.n as i32), ..Default::default() };
            return self.gpu.launch_q3_tile(f, v, x, [&a.buf, &b.buf, &c.buf], [&mut **ya, &mut **yb, &mut **yc], d, t, k);
        }
        self.gpu.launch_q_tile(f, v, x, &ws[0].buf, &ws[ws.len() - 1].buf, ys[0], t, ws[0].n, k)
    }

    fn q_tile_fn(&self, vi: usize, ws: &[&W]) -> Option<&CudaFunction> {
        // with fp16 matrices beside them, the type of the quantized ones counts
        let w = ws.iter().find(|w| w.quantized()).unwrap_or(&ws[0]);
        self.k.qt[vi][Q_TILES[vi].kernel(w.q_index(), w.k)].as_ref()
    }

    /// The Q_TILES entries that run these matrices on this GPU.
    fn q_tiles(&self, ws: &[&W]) -> Vec<usize> {
        (0..Q_TILES.len()).filter(|&vi| Q_TILES[vi].mats == ws.len() && self.q_tile_fn(vi, ws).is_some()).collect()
    }

    /// Median time of each candidate in ms. Interleaved: each round times every candidate once. Tiles that are far behind after two rounds are not
    /// timed again; the reference tile `keep` always is.
    fn time_tiles(&self, live: &[usize], keep: usize, mut run: impl FnMut(usize) -> R) -> R<Vec<f64>> {
        let s = &self.gpu.stream;
        let mut times: Vec<Vec<f64>> = vec![Vec::new(); live.len()];
        for rep in 0..TUNE_REPS {
            let best = times.iter().map(|t| t.iter().copied().fold(f64::MAX, f64::min)).fold(f64::MAX, f64::min);
            for (ci, &vi) in live.iter().enumerate() {
                if rep >= 2 && vi != keep && times[ci].iter().all(|&t| t > TUNE_DROP * best) { continue; }
                let a = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                run(vi)?;
                let b = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                b.synchronize()?;
                times[ci].push(a.elapsed_ms(&b)? as f64);
            }
        }
        Ok(times.iter_mut().map(|t| median(t)).collect())
    }

    /// `autotune` for the quantized matrices: every Q_TILES entry on each distinct prefill launch and M bucket. A tile that does not give the bits of
    /// the reference tile is never picked. `spare`: prompt buffers for the outputs, as experts leave little of the card free.
    fn autotune_q_tiles(&self, spare: [&mut CudaSlice<u16>; 3], log: &mut Vec<(String, String)>, detail: &mut Vec<TuneRec>) -> R<HashMap<(String, usize), usize>> {
        // name, matrices, and most tokens of a launch
        let mut launches: Vec<(String, Vec<&W>, usize)> = Vec::new();
        for l in &self.layers {
            let mut ws: Vec<Vec<&W>> = if l.gate.swiglu_q(&l.up) { vec![vec![&l.gate, &l.up]] } else { vec![vec![&l.gate], vec![&l.up]] };
            ws.push(vec![&l.down]);
            let (some, all) = match &l.mixer {
                Mixer::Linear { qkv, z, ab, out, .. } => (vec![vec![qkv, z, ab], vec![out]], vec![]),
                Mixer::Attn { q, k, v, o, .. } => (vec![], vec![vec![q, k, v], vec![o]]),
            };
            ws.extend(all);
            ws.extend(l.hc.iter().flatten().flat_map(|h| h.both()).map(|w| vec![w]));
            for (ws, most) in ws.into_iter().map(|ws| (ws, self.cap)).chain(some.into_iter().map(|ws| (ws, self.cap.min(self.tdn)))).filter(|ws| ws.0[0].quantized()) {
                let label = q_label(&ws, ws.len() == 2);
                match launches.iter_mut().find(|l| l.0 == label) { Some(l) => l.2 = l.2.max(most), None => launches.push((label, ws, most)) }
            }
        }
        let mut pick = HashMap::new();
        if launches.is_empty() { return Ok(pick); }
        let s = &self.gpu.stream;
        let maxk = launches.iter().map(|l| l.1[0].k).max().unwrap();
        let mut seed = 0x2545F4914F6CDD1Du64;
        let x = s.clone_htod(&noise_f16(&mut seed, self.cap * maxk))?;
        // one output per matrix, except that gate and up share the first
        let len = |i: usize| launches.iter().filter_map(|l| Some(l.2 * l.1.get(i)?.n)).max().unwrap_or(1);
        let mut own = (0..3).map(|i| Ok(s.alloc_zeros::<u16>(len(i))?)).collect::<R<Vec<_>>>()?;
        let mut more = (0..3).map(|i| Ok(if spare[i].len() < len(i) { Some(s.alloc_zeros::<u16>(len(i))?) } else { None })).collect::<R<Vec<_>>>()?;
        let mut y: Vec<_> = spare.into_iter().zip(&mut more).map(|(b, m)| m.as_mut().unwrap_or(b)).collect();
        let mut yref: Vec<_> = own.iter_mut().collect();
        let run = |vi: usize, ws: &[&W], y: &mut [&mut CudaSlice<u16>], t: usize| self.launch_q_tile(vi, &x, ws, &mut y[..if ws.len() == 2 { 1 } else { ws.len() }], t);
        for (label, ws, most) in &launches {
            let (live, n, k) = (self.q_tiles(ws), ws.iter().map(|w| w.n).sum::<usize>(), ws[0].k);
            let reference = *live.first().ok_or("no quantized tile fits this GPU")?;
            for &bucket in TUNE_BUCKETS.iter().filter(|&&b| b <= *most) {
                for &vi in &live { run(vi, ws, &mut y, bucket)?; } // warm-up
                let meds = self.time_tiles(&live, reference, |vi| run(vi, ws, &mut y, bucket))?;
                let bi = pick_stable(&meds, Some(0));
                let (mut vi, mut fell_back) = (live[bi], false);
                if vi != reference {
                    run(reference, ws, &mut yref, bucket)?;
                    run(vi, ws, &mut y, bucket)?;
                    let mut same = true;
                    for (i, w) in ws.iter().enumerate().take(if ws.len() == 2 { 1 } else { ws.len() }) {
                        let (a, r) = (s.clone_dtoh(&*y[i])?, s.clone_dtoh(&*yref[i])?);
                        same &= a[..bucket * w.n] == r[..bucket * w.n];
                    }
                    if !same {
                        eprintln!("autotune: {} is not bit-identical to {} on {label}@{bucket}; using {}", Q_TILES[vi].name, Q_TILES[reference].name, Q_TILES[reference].name);
                        (vi, fell_back) = (reference, true);
                    }
                }
                let tflops = 2.0 * (bucket * n * k) as f64 / (meds[bi] / 1e3) / 1e12;
                pick.insert((label.clone(), bucket), vi);
                detail.push(TuneRec { launch: Some(label.clone()), n, k, bucket, cands: live.iter().zip(&meds).map(|(&vi, &m)| (Q_TILES[vi].name, m)).collect(), chosen: Q_TILES[vi].name, chosen_tflops: tflops, fell_back });
                log.push((format!("{label}@M{bucket}"), format!("{} ({tflops:.1} TFLOP/s)", Q_TILES[vi].name)));
            }
        }
        Ok(pick)
    }

    /// Decode for `n` requests: y_i[n][N_i] = x[n][K] W_i^T for up to three matrices, the first of them quantized or all fp16, in one launch. y is fp16, or fp32 where T
    /// has 4 bytes. With `swiglu`, W is gate and up and there is one y, their SwiGLU in fp16. A row gets the same bits for every `n`.
    fn gemv_q<T>(&self, name: &'static str, swiglu: bool, x: &CudaSlice<u16>, ws: &[&W], ys: &[&CudaSlice<T>], n: usize) -> R {
        let (rows, bytes): (usize, usize) = (ws.iter().map(|w| w.n).sum(), ws.iter().map(|w| w.bytes()).sum());
        let run = |vi: Option<usize>, row: usize, n: usize| self.prof.timed(&self.gpu, name, bytes as u64, (2 * n * rows * ws[0].k) as u64, || self.launch_q(vi, swiglu, x, ws, ys, row, n, 0));
        let vi = self.q_vi(ws, swiglu);
        if vi.is_none() || !ws[0].by_row() { return run(vi, 0, n); }
        // shortcut: without tensor cores each request reads the weights for itself; add a batched q_gemv if such a card has to serve several from a GGUF file
        (0..n).try_for_each(|row| run(vi, row, 1))
    }

    /// The entry of Q_VARIANTS for a decode launch of quantized matrices; None: the kernels on tensor cores take the place of those for one request.
    fn q_vi(&self, ws: &[&W], swiglu: bool) -> Option<usize> {
        if self.batched && ws[0].by_row() { return None; }
        Some(self.q_pick.get(&q_label(ws, swiglu)).copied().unwrap_or(q_variants(ws[0])[0]))
    }

    /// `gemv_q` of one matrix for the rows `row`..`row + n` of x and y.
    fn gemv_rows(&self, name: &'static str, x: &CudaSlice<u16>, w: &W, y: &CudaSlice<u16>, row: usize, n: usize) -> R {
        self.prof.timed(&self.gpu, name, w.bytes() as u64, (2 * n * w.n * w.k) as u64, || self.launch_q(self.q_vi(&[w], false), false, x, &[w], &[y], row, n, 0))
    }

    /// The launch of `gemv_q` for rows `row`..`row + n`: entry `vi` of Q_VARIANTS, of which those of Q_KERNELS take one row, or None for the kernels on tensor
    /// cores in their place. `first`: of one matrix alone, only so many of its first rows, a multiple of 16; 0 for all.
    #[allow(clippy::too_many_arguments)]
    fn launch_q<T>(&self, vi: Option<usize>, swiglu: bool, x: &CudaSlice<u16>, ws: &[&W], ys: &[&CudaSlice<T>], row: usize, n: usize, first: usize) -> R {
        use cudarc::driver::PushKernelArg;
        let (s, k) = (&self.gpu.stream, ws[0].k);
        // shortcut: one block per SM for every card in place of Q_KERNELS, the fastest on the RTX 3050 and the RTX 3060; time others at load when a card is slow
        let (_, kind, per_sm) = vi.map_or(("", QT, 1), |vi| Q_VARIANTS[vi]);
        let pair = |all: &'_ [(CudaFunction, Option<CudaFunction>)], at: Option<usize>| -> R<(usize, CudaFunction)> {
            let i = at.ok_or_else(|| format!("quantized decode: no kernel for {k} columns"))?;
            Ok((i, if swiglu { all[i].1.clone().ok_or_else(|| format!("quantized decode: no SwiGLU kernel for {k} columns"))? } else { all[i].0.clone() }))
        };
        // of q_gemv3, which has a warp per 2048 columns, whose sums meet in shared memory
        let mut wide = false;
        let (f, warps, mut smem) = match kind {
            Q8 => { let (i, f) = pair(&self.k.q8, Q8_KERNELS.iter().position(|v| v.0 * 256 == k))?; (f, Q8_KERNELS[i].1, 0) }
            QT => {
                let (i, f) = pair(&self.k.qs, QT_KERNELS.iter().position(|v| v.0 * 256 == k))?;
                let (kc, one, two) = QT_KERNELS[i];
                let warps = if swiglu { two } else { one };
                (f, warps, qt_smem(kc, warps, swiglu))
            }
            ki => { wide = k == 6144; (self.k.q[ki][if swiglu { 2 } else { usize::from(wide) }].clone(), if wide { Q_KERNELS[ki].1 * 3 / 2 } else { Q_KERNELS[ki].1 }, 0) }
        };
        let d = QDims { first: first as i32, ..q_dims::<T>(ws, swiglu, self.gpu.info.sms as usize * per_sm) };
        if wide { smem = (ws[0].n / d.end[0] as usize + 1) * 12; }
        let cfg = cudarc::driver::LaunchConfig { grid_dim: (d.end[2] as u32, 1, 1), block_dim: (32 * warps as u32, 1, 1), shared_mem_bytes: smem as u32 };
        let (null, rows) = (0u64, n as i32);
        let from = x.device_ptr(s).0 + (row * ws[0].k * 2) as u64;
        let to: Vec<u64> = ys.iter().zip(ws).map(|(y, w)| y.device_ptr(s).0 + (row * w.n * std::mem::size_of::<T>()) as u64).collect();
        let mut lb = s.launch_builder(&f);
        lb.arg(&from);
        for i in 0..3 { match ws.get(i) { Some(w) => lb.arg(&w.buf), None => lb.arg(&null) }; }
        for i in 0..3 { lb.arg(to.get(i).unwrap_or(&null)); }
        lb.arg(&d);
        if kind >= Q8 { lb.arg(&rows); }
        unsafe { lb.launch(cfg)?; }
        Ok(())
    }

    /// The decode launches of quantized matrices as `forward_launches` runs them: label, SwiGLU, and the matrices of every layer with that launch.
    fn q_launches<'a>(&'a self) -> Vec<(String, bool, Vec<Vec<&'a W>>)> {
        let mut out: Vec<(String, bool, Vec<Vec<&'a W>>)> = Vec::new();
        let mut add = |swiglu: bool, ws: Vec<&'a W>| {
            if !ws[0].quantized() && ws.len() != 2 { return; } // the pairs of fp16 matrices are Qwen4's
            let label = q_label(&ws, swiglu);
            match out.iter_mut().find(|l| l.0 == label) { Some(l) => l.2.push(ws), None => out.push((label, swiglu, vec![ws])) }
        };
        add(false, vec![self.head_rows()]);
        if let Some(q) = &self.q4 { add(false, q.pair()); }
        for l in &self.layers {
            if let Mixer::Attn { index: Some(ix), .. } = &l.mixer { add(false, vec![&ix.q, &ix.k]); }
            match &l.mixer {
                Mixer::Linear { qkv, z, ab, out, .. } => { add(false, vec![qkv, z, ab]); add(false, vec![out]); }
                Mixer::Attn { q, k, v, o, .. } => { add(false, vec![q, k, v]); add(false, vec![o]); }
            }
            if l.gate.swiglu_q(&l.up) { add(true, vec![&l.gate, &l.up]); } else { add(false, vec![&l.gate]); add(false, vec![&l.up]); }
            add(false, vec![&l.down]);
        }
        out
    }

    /// Time every entry of Q_VARIANTS on each decode launch of quantized matrices, with the weights of up to 8 layers in turn as in `autotune_gemv`.
    /// All entries must give the same bits; one that does not is never picked.
    fn autotune_q(&self, detail: &mut Vec<GemvRec>) -> R<HashMap<String, usize>> {
        let (s, launches) = (&self.gpu.stream, self.q_launches());
        let mut pick = HashMap::new();
        let Some(maxn) = launches.iter().flat_map(|l| &l.2[0]).map(|w| w.n).max() else { return Ok(pick) };
        let mut seed = 0xD1B54A32D192ED03u64;
        let x = s.clone_htod(&noise_f16(&mut seed, launches.iter().map(|l| l.2[0][0].k).max().unwrap()))?;
        let y = [s.alloc_zeros::<u32>(maxn)?, s.alloc_zeros::<u32>(maxn)?, s.alloc_zeros::<u32>(maxn)?];
        let (mut differ, mut tried) = (0, 0);
        for (label, swiglu, insts) in launches {
            let rot = &insts[..insts.len().min(8)];
            let run = |vi: usize, ws: &[&W]| self.launch_q(Some(vi), swiglu, &x, ws, &y.each_ref()[..if swiglu { 1 } else { ws.len() }], 0, 1, 0);
            let live = q_variants(rot[0][0]);
            tried = live.len();
            let mut us = vec![f64::MAX; live.len()];
            for &vi in &live { run(vi, &rot[0])?; } // warm-up
            for _ in 0..4 {
                for (&vi, best) in live.iter().zip(&mut us) {
                    let a = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                    for ws in rot { run(vi, ws)?; }
                    let e = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                    e.synchronize()?;
                    *best = best.min(a.elapsed_ms(&e)? as f64 * 1e3 / rot.len() as f64);
                }
            }
            let mut outs = Vec::new();
            for &vi in &live {
                run(vi, &rot[0])?;
                outs.push([s.clone_dtoh(&y[0])?, s.clone_dtoh(&y[1])?, s.clone_dtoh(&y[2])?]);
            }
            let same: Vec<bool> = outs.iter().map(|o| *o == outs[0]).collect();
            differ += same.iter().filter(|s| !**s).count();
            let best = (0..us.len()).filter(|&i| same[i]).min_by(|&a, &b| us[a].total_cmp(&us[b])).unwrap();
            let vi = live[best];
            let ws = &rot[0];
            detail.push(GemvRec { launch: Some(label.clone()), n: ws.iter().map(|w| w.n).sum(), k: ws[0].k, instances: insts.len(), chosen: Q_VARIANTS[vi].0,
                gb_s: ws.iter().map(|w| w.bytes()).sum::<usize>() as f64 / us[best] / 1e3, cands: live.iter().zip(&us).map(|(&vi, &t)| (Q_VARIANTS[vi].0, t)).collect() });
            pick.insert(label, vi);
        }
        eprintln!("quantized decode: {} launches x {} kernels on the real weights, {differ} differ", pick.len(), tried);
        Ok(pick)
    }

    fn gemm(&self, name: &'static str, x: &CudaSlice<u16>, w: &W, y: &mut CudaSlice<u16>, t: usize) -> R {
        if t == 1 && w.quantized() { return self.gemv_q(name, false, x, &[w], &[&*y], 1); }
        if self.use_tc && w.quantized() { return self.gemm_q(name, x, &[w], &mut [y], t); }
        let (m, n, k) = (t as i32, w.n as i32, w.k as i32);
        let bytes = (w.n * w.k * 2 + t * w.k * 2 + t * w.n * 2) as u64;
        let flops = (2 * t * w.n * w.k) as u64;
        self.prof.timed(&self.gpu, name, bytes, flops, || {
            if t == 1 {
                let vi = self.gemv_pick.get(&(w.n, w.k)).copied().unwrap_or(0);
                let (_, warps, rpw, _) = GEMV_VARIANTS[vi];
                launch!(self.gpu, self.k.gemv_v[vi], (div_ceil(w.n, warps * rpw), 1), 32 * warps, if vi == 0 { w.k * 4 } else { 0 }; x, &w.buf, y, &n, &k)
            } else if self.use_tc && w.k % 32 == 0 && w.n % 2 == 0 {
                let bucket = m_bucket(t.min(self.cap));
                let vi = self.tune.get(&(w.n, w.k, bucket)).copied().unwrap_or(0);
                let (v, f) = (&TC_VARIANTS[vi], self.k.tcv[vi].as_ref().unwrap());
                let ok = self.gpu.launch_tc(f, &self.k.reduce, v, x, &w.buf, y, &mut self.ws.borrow_mut(), t, w.n, w.k)?;
                if !ok { return Err(format!("tuned tile {} cannot run {}x{} at M={t}", v.name, w.n, w.k).into()); }
                Ok(())
            } else {
                launch!(self.gpu, self.k.gemm, (div_ceil(w.n, 64), div_ceil(t, 64)), 256, 0; x, w.fp16(), y, &m, &n, &k)
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    /// Flash attention (sm_80+) of the `t` queries at positions pos0.. over a KV cache with room for `maxlen` tokens.
    fn attn_flash(&self, q: &CudaSlice<u16>, kc: &CudaSlice<u16>, vc: &CudaSlice<u16>, out: &mut CudaSlice<u16>, pos0: usize, maxlen: usize, t: usize) -> R {
        let (p0, mc, ti, nhi, (groups, per)) = (pos0 as i32, maxlen as i32, t as i32, self.cfg.heads as i32, self.cfg.head_groups());
        launch!(self.gpu, self.k.attn_fa, (div_ceil(t, FA_ROWS), groups as usize), 256, FA_SMEM; q, kc, vc, &mut *out, &p0, &mc, &ti, &nhi, &ATTN_SCALE, &per)
    }

    fn rmsnorm(&self, name: &'static str, x: &CudaSlice<u16>, xs: usize, y: &mut CudaSlice<u16>, ys: usize, w: &CudaSlice<f32>, rows: usize, d: usize) -> R {
        let (xs, ys, di, eps) = (xs as i64, ys as i64, d as i32, self.cfg.eps);
        self.prof.timed(&self.gpu, name, (rows * d * 4) as u64, 0, || launch!(self.gpu, self.k.rmsnorm, (rows, 1), 256, 0; x, &xs, y, &ys, w, &di, &eps))
    }

    /// h += x, then xn = rmsnorm(h) in one kernel (bit-identical to `add` followed by `rmsnorm`).
    #[allow(clippy::too_many_arguments)]
    /// RMSNorm of fp32 residual rows -> fp16.
    fn rmsnorm_f(&self, name: &'static str, x: &cudarc::driver::CudaView<f32>, y: &mut CudaSlice<u16>, w: &CudaSlice<f32>, rows: usize, d: usize) -> R {
        let (di, eps) = (d as i32, self.cfg.eps);
        self.prof.timed(&self.gpu, name, (rows * d * 6) as u64, 0, || launch!(self.gpu, self.k.rmsnorm_f, (rows, 1), 256, 0; x, y, w, &di, &eps))
    }

    fn add_rms(&self, name: &'static str, h: &mut CudaSlice<f32>, x: &CudaSlice<u16>, xn: &mut CudaSlice<u16>, w: &CudaSlice<f32>, rows: usize, d: usize) -> R {
        let (di, eps) = (d as i32, self.cfg.eps);
        self.prof.timed(&self.gpu, name, (rows * d * 8) as u64, 0, || launch!(self.gpu, self.k.add_rms, (rows, 1), 256, 0; h, x, xn, w, &di, &eps))
    }

    fn add(&self, name: &'static str, h: &mut CudaSlice<f32>, x: &CudaSlice<u16>, n: usize) -> R {
        let n = n as i64;
        self.prof.timed(&self.gpu, name, (n * 6) as u64, 0, || launch!(self.gpu, self.k.add, (div_ceil(n as usize, 256).min(4096), 1), 256, 0; h, x, &n))
    }
}
