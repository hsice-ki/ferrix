//! Unit tests. `cargo test --release` runs the table checks (no GPU needed). The `#[ignore]` tests launch kernels and need a
//! CUDA card: `cargo test --release -- --ignored --test-threads=1`.
use crate::batch::{parse, Input, Request};
use crate::chat::{message, Conversation, Model, Part, Template};
use crate::gpu::{QDims, DUAL_VARIANTS, GEMV_VARIANTS, qt_smem, Q8, Q8_KERNELS, QT, QT_KERNELS, Q_KERNELS, Q_TILES, Q_VARIANTS, SCAN_VARIANTS, TC_VARIANTS};
use crate::json::J;
use crate::model::{card_bytes, DN_TAIL, resume_point, save_over, save_points, SAVED_STATES, call_cap, check_weights, chunk_end, m_bucket, pick_ctx, slot_ctx, plan_calls, q_split, tc_ref_index, CallRec, CHUNK_STEP, ATTN_STATIC_SMEM, DEC_SPLIT_KEYS, FA_SMEM, TMAX, TMAX_CAP, SCAN_BUCKETS, TUNE_BUCKETS};
use crate::weights::{f16_bits, f16_value, Dtype};
use crate::model::multi::plan_pair;
use crate::{kl, more, num, nums};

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
    for (name, k, per_sm) in Q_VARIANTS { assert_eq!(*name, if *k == Q8 { format!("q8_x{per_sm}") } else if *k == QT { format!("qt_x{per_sm}") } else { format!("q_{}_x{per_sm}", Q_KERNELS[*k].0) }); }
    for (kc, warps, swiglu) in Q8_KERNELS {
        assert!(warps >= 4 && CU.contains(&format!("\nQ8_GEMV({kc}, {warps}, {})", kc / warps)), "K = {kc} x 256");
        assert_eq!(swiglu, CU.contains(&format!("\nQ8_SWIGLU({kc}, {warps}, {})", kc / warps)), "K = {kc} x 256");
    }
    for (kc, warps, two) in QT_KERNELS {
        assert!(warps >= 4 && CU.contains(&format!("\nQT_GEMV({kc}, {warps}, {}, ", kc / warps)), "K = {kc} x 256");
        assert_eq!(two > 0, CU.contains(&format!("\nQT_SWIGLU({kc}, ")), "K = {kc} x 256");
        assert!(two == 0 || two >= 4 && CU.contains(&format!("\nQT_SWIGLU({kc}, {two}, {})", kc / two)), "K = {kc} x 256");
        // QT_SMEM(14, warps, kc / warps, 1) and QT_SMEM(12, two, kc / two, 2) in ferrix.cu
        assert_eq!(qt_smem(kc, warps, false), warps * (16 * 4 * 48 + 1024 + kc / warps * 16 * 32));
        assert!(two == 0 || qt_smem(kc, two, true) == two * (2 * 16 * 4 * 32 + 2 * 1024 + kc / two * 8 * 32));
        assert!(qt_smem(kc, warps, false) <= SMEM_SM86);
    }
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
fn two_cards_overlap_the_calls_of_a_prompt() {
    let c = calls(|_| 0.0, |_| 0.0);
    // the second card waits for the first call only: 2 x 512 beat 1024 when a call costs little beside its tokens
    let cheap: Vec<CallRec> = c.iter().map(|c| CallRec { ms: 0.08 * c.tokens as f64 + 1.0, ..c.clone() }).collect();
    assert!(plan_pair(1024, &cheap, &cheap, 0.0).len() > 1);
    // calls that cost the same whatever their size: as few as can be
    let flat: Vec<CallRec> = c.iter().map(|c| CallRec { ms: 50.0, ..c.clone() }).collect();
    assert_eq!(plan_pair(4096, &flat, &flat, 0.0).len(), 4);
    for len in [1, 63, 64, 65, 1000, 1088, 4097, 32_773, 262_144] {
        let ends = plan_pair(len, &c, &cheap, 0.001);
        assert_eq!(*ends.last().unwrap(), len);
        let starts: Vec<usize> = std::iter::once(0).chain(ends.iter().copied()).take(ends.len()).collect();
        assert!(starts.iter().all(|s| s % CHUNK_STEP == 0) && starts.iter().zip(&ends).all(|(s, e)| s < e), "{len}: {ends:?}");
        assert!(starts.len() == 1 || len - starts[starts.len() - 1] >= 64, "{len}: a prompt never ends in a short call");
    }
}

#[test]
fn two_cards_read_a_prompt_in_turns() {
    use crate::model::relay::turns;
    let fast = calls(|_| 0.0, |_| 0.0);
    let slow: Vec<CallRec> = fast.iter().map(|c| CallRec { ms: 1.5 * c.ms, ..c.clone() }).collect();
    let one = |t: usize| fast[t / CHUNK_STEP - 1].ms;
    // a short prompt: the faster card alone
    assert_eq!(turns(64, [&fast, &slow], 24, 3.0, [0.0; 2], 0.0), (one(64), vec![64], 0));
    assert_eq!(turns(64, [&slow, &fast], 24, 3.0, [0.0; 2], 0.0), (one(64), vec![64], 1));
    // the card that ends it computes the token too
    assert_eq!(turns(64, [&fast, &slow], 24, 3.0, [100.0, 0.0], 0.0).2, 1);
    // what one card reads in one call goes faster in two
    let (ms, ends, _) = turns(1024, [&fast, &slow], 24, 3.0, [0.0; 2], 0.0);
    assert!(ends.len() == 2 && ms < 0.75 * one(1024), "{ends:?}: {ms} ms");
    // if the copies take too long, it does not
    assert_eq!(turns(1024, [&fast, &slow], 24, 3000.0, [0.0; 2], 0.0).1, [1024]);
    // nor if two calls take longer than expected by more than they win
    assert_eq!(turns(1024, [&fast, &slow], 24, 3.0, [0.0; 2], one(1024)).1, [1024]);
    // a long one goes at the speed of both together
    let both = 16.0 / (1.0 / one(1024) + 1.0 / (1.5 * one(1024)));
    let ms = turns(16_384, [&fast, &slow], 24, 3.0, [0.0; 2], 0.0).0;
    assert!((0.99..1.08).contains(&(ms / both)), "{ms} ms, {both} at best");
    for len in [1, 63, 64, 65, 1000, 1088, 2058, 4097, 32_773, 262_144] {
        let ends = turns(len, [&fast, &slow], 24, 3.0, [0.0; 2], 0.0).1;
        assert_eq!(*ends.last().unwrap(), len);
        let starts: Vec<usize> = std::iter::once(0).chain(ends.iter().copied()).take(ends.len()).collect();
        assert!(starts.iter().all(|s| s % CHUNK_STEP == 0) && starts.iter().zip(&ends).all(|(s, e)| s < e && e - s <= TMAX), "{len}: {ends:?}");
        assert!(starts.len() == 1 || len - starts[starts.len() - 1] >= 64, "{len}: a prompt never ends in a short call");
    }
}

/// The sizes of the 4B (key heads with two value heads each) and of the 0.8B.
fn two_models() -> [crate::model::Cfg; 2] {
    [(2560, 9216, 4, 16, 32, 32), (1024, 3584, 2, 16, 16, 24)].map(|(hidden, inter, kv_heads, lin_k_heads, lin_heads, layers)| crate::model::Cfg {
        hidden, inter, layers, heads: 4 * kv_heads, kv_heads, vocab: 248_320, eps: 1e-6, rope_theta: 1e7, rot_dim: 64, lin_heads, lin_k_heads, conv_k: 4, eos: vec![],
        max_pos: 262_144, linear: (0..layers).map(|i| i % 4 != 3).collect(), precision: "bf16".into(), from: 0, of: layers, moe: None, q4: None, share: None,
    })
}

/// Name and shape of the tensors of one DeltaNet and one attention layer.
fn layer_tensors(c: &crate::model::Cfg) -> [Vec<(&'static str, Vec<usize>)>; 2] {
    let (hd, it, conv, vd) = (c.hidden, c.inter, (2 * c.lin_k_heads + c.lin_heads) * 128, c.lin_heads * 128);
    let mlp = vec![("mlp.gate_proj.weight", vec![it, hd]), ("mlp.up_proj.weight", vec![it, hd]), ("mlp.down_proj.weight", vec![hd, it]), ("input_layernorm.weight", vec![hd])];
    let lin = vec![("linear_attn.in_proj_qkv.weight", vec![conv, hd]), ("linear_attn.conv1d.weight", vec![conv, 1, 4]), ("linear_attn.in_proj_z.weight", vec![vd, hd]), ("linear_attn.in_proj_a.weight", vec![c.lin_heads, hd]),
        ("linear_attn.A_log", vec![c.lin_heads]), ("linear_attn.dt_bias", vec![c.lin_heads]), ("linear_attn.out_proj.weight", vec![hd, vd])];
    let attn = vec![("self_attn.q_proj.weight", vec![c.heads * 512, hd]), ("self_attn.k_proj.weight", vec![c.kv_heads * 256, hd]), ("self_attn.v_proj.weight", vec![c.kv_heads * 256, hd]), ("self_attn.o_proj.weight", vec![hd, c.heads * 256])];
    [[lin, mlp.clone()].concat(), [attn, mlp].concat()]
}

#[test]
fn two_cards_hold_every_row_once() {
    for cfg in two_models() {
        for share in 1..32 {
            let cards = cfg.split(share as f64 / 32.0).unwrap();
            for (name, shape) in layer_tensors(&cfg).concat() {
                let name = format!("model.language_model.layers.0.{name}");
                let rows: Vec<_> = cards.iter().map(|c| c.rows_of(&name)).collect();
                if name.contains("layernorm") || name.contains("in_proj_a") { assert!(rows.iter().all(|r| r.is_none()), "{name}: whole on both"); continue; }
                let mut all: Vec<usize> = rows.into_iter().flat_map(|r| r.unwrap()).flatten().collect();
                all.sort_unstable();
                assert!(all.into_iter().eq(0..shape[0]), "{name} at {share} of 32");
            }
            assert_eq!(cards.iter().map(|c| c.vocab).sum::<usize>(), cfg.vocab);
            assert!(cards.iter().all(|c| c.heads == 4 * c.kv_heads && c.kv_heads > 0 && c.lin_heads * cfg.lin_k_heads == c.lin_k_heads * cfg.lin_heads && c.hidden == cfg.hidden));
        }
    }
    // few KV heads go where they balance best
    let [large, small] = two_models();
    assert_eq!([(&small, 0.625), (&large, 0.625), (&large, 0.5)].map(|(c, r)| c.split(r).unwrap()[0].kv_heads), [1, 3, 2]);
}

#[test]
fn the_best_layout_for_two_cards() {
    use crate::model::multi::{plans, rival, Card, Layout, Trades};
    let tensors = |c: &crate::model::Cfg| -> std::collections::BTreeMap<String, crate::weights::TensorInfo> {
        let kinds = layer_tensors(c);
        let of = |i: usize| kinds[usize::from(!c.linear[i])].iter().map(move |(n, s)| (format!("layers.{i}.{n}"), s.clone()));
        (0..c.layers).flat_map(of).chain([("embed_tokens.weight".to_string(), vec![c.vocab, c.hidden])])
            .map(|(n, shape)| (format!("model.language_model.{n}"), crate::weights::TensorInfo { dtype: Dtype::Bf16, shape, start: 0, end: 0, shard: 0 })).collect()
    };
    // the RTX 3060 and the RTX 3050 of the test machine, and the exchanges measured there
    let cards = [Card { free: 11_900 << 20, gbs: 360.0, tflops: 13.2 }, Card { free: 7_900 << 20, gbs: 224.0, tflops: 9.1 }];
    let link = Trades { token: 1.3, prompt: 0.2 };
    let [large, small] = two_models();
    let best = |c: &crate::model::Cfg, cards: [Card; 2], link: Trades, slots: usize, want: Option<usize>, only: Option<&str>| { let p = plans(&tensors(c), c, cards, link, slots, want, only, None); (p[0].layout, p[0].ctx, p) };
    let alone = |c: &crate::model::Cfg| best(c, cards, link, 1, None, Some("one:0")).1;
    // the small model fits in every way: prompts in turns, answers by rows
    let (layout, ctx, _) = best(&small, cards, Trades { token: 0.7, prompt: 0.1 }, 1, None, None);
    assert!(matches!(layout, Layout::Turns(20)) && ctx == 262_144, "{layout} {ctx}");
    // the 4B too, but no layout may hold less context than the RTX 3060 alone
    assert!((90_000..102_000).contains(&alone(&large)), "{}", alone(&large));
    let (layout, ctx, all) = best(&large, cards, link, 1, None, None);
    assert!(matches!(layout, Layout::Both(18.., 20)) && ctx >= alone(&large), "{layout} {ctx}");
    assert!(all.iter().filter(|p| p.ctx >= alone(&large)).all(|p| p.ms >= all[0].ms));
    // two cards are far ahead with the 4B, and close with the 0.8B: that is timed
    assert!(rival(&all).is_none());
    let all = best(&small, cards, Trades { token: 1.1, prompt: 0.1 }, 1, None, None).2;
    assert!(matches!(rival(&all).unwrap().layout, Layout::One(0)) && matches!(all[0].layout, Layout::Turns(_)));
    let all = best(&small, cards, Trades { token: 1.6, prompt: 0.1 }, 1, None, None).2;
    assert!(matches!(all[0].layout, Layout::One(0)) && matches!(rival(&all).unwrap().layout, Layout::Turns(_)));
    // more context than that costs speed: rows alone, then layers alone
    assert!(matches!(best(&large, cards, link, 1, Some(150_000), None).0, Layout::Rows(20)), "{}", best(&large, cards, link, 1, Some(150_000), None).0);
    assert!(matches!(best(&large, cards, link, 1, Some(262_144), None).0, Layout::Pipe(_)));
    // a slow way between the cards, or a second card that is full: one card
    assert_eq!(best(&large, cards, Trades { token: 12.0, prompt: 2.0 }, 1, None, None).0, Layout::One(0));
    assert_eq!(best(&large, [cards[0], Card { free: 2 << 30, ..cards[1] }], link, 1, None, None).0, Layout::One(0));
    // the faster card is the second
    assert_eq!(best(&small, [cards[1], cards[0]], Trades { token: 12.0, prompt: 2.0 }, 1, None, None).0, Layout::One(1));
    assert!(matches!(best(&small, [cards[1], cards[0]], link, 1, None, None).0, Layout::Turns(12)));
    // no card holds it alone
    let (half, ctx, _) = best(&large, [Card { free: 7 << 30, ..cards[0] }, Card { free: 7 << 30, ..cards[1] }], link, 1, None, None);
    assert!(matches!(half, Layout::Pipe(_)) && ctx > 50_000, "{half} {ctx}");
    // FERRIX_PAR
    assert_eq!(best(&large, cards, link, 1, Some(4096), Some("both:14:18")).0, Layout::Both(14, 18));
    assert!(matches!(best(&large, cards, link, 1, Some(4096), Some("pipe")).0, Layout::Pipe(_)));
    assert!(best(&large, cards, link, 4, Some(16_640), None).1 >= 16_640);
    assert!(plans(&tensors(&large), &large, cards, link, 1, None, Some("columns"), None).is_empty());
    // a layer that guesses makes one answer faster on one card and on two, and takes room on each
    let all = plans(&tensors(&large), &large, cards, link, 1, None, None, Some(400 << 20));
    assert!(!matches!(all[0].layout, Layout::One(_)) && all[0].ms < best(&large, cards, link, 1, None, None).2[0].ms, "{}", all[0].layout);
    assert!(all.iter().find(|p| p.layout == Layout::One(0)).unwrap().ctx < alone(&large));
    assert_eq!(plans(&tensors(&large), &large, cards, link, 4, None, Some("one:0"), Some(400 << 20))[0].ms, best(&large, cards, link, 4, None, Some("one:0")).2[0].ms);
}

#[test]
fn two_cards_overlap_the_calls_of_a_turn() {
    use crate::model::multi::overlapped;
    // half a model on each of two equal cards: 1 ms to begin with and 1 ms per 64 tokens
    let half = |deep: f64| -> Vec<CallRec> { (1..=32).map(|i| CallRec { tokens: 64 * i, ms: 1.0 + i as f64, ms_per_ki: deep }).collect() };
    let (deep, half) = (half(1.0), half(0.0));
    let (k, n, ms) = overlapped(&half, &half, 0.0, 50.0, 0).unwrap();
    let one = half.iter().filter(|c| 2.0 * c.ms <= 50.0).map(|c| c.tokens).max().unwrap();
    assert!(ms <= 50.0 && k > 2 && k * n > one * 5 / 4, "{k} calls of {n} tokens in {ms} ms, one card reads {one}");
    assert_eq!(overlapped(&half, &half, 0.0, 0.5, 0).unwrap().1, 64, "the shortest when none fits");
    // deeper in a prompt a call takes longer
    let (k2, n2, _) = overlapped(&deep, &deep, 0.0, 50.0, 8192).unwrap();
    assert!(k2 * n2 < k * n);
    assert!(overlapped(&[], &[], 0.0, 50.0, 0).is_none());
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
fn slots_split_the_free_memory_or_are_refused() {
    const GIB: usize = 1 << 30;
    let (max, kv, state, tmax) = (262_144, 12_288, 95 << 20, 4096); // Qwen3.5 0.8B
    for want in [None, Some(1024), Some(max)] {
        let one = pick_ctx(want, max, kv, 11 * GIB, usize::MAX).map(|c| c.max(tmax));
        assert_eq!(slot_ctx(want, max, kv, 11 * GIB, usize::MAX, 1, state, tmax), one, "one slot is what it was");
    }
    let four = slot_ctx(None, max, kv, 4 * GIB, usize::MAX, 4, state, tmax).unwrap();
    assert!(four >= tmax && 4 * (four * kv) + 3 * state <= 4 * GIB, "four contexts and their state fit");
    assert_eq!(slot_ctx(Some(four), max, kv, 4 * GIB, usize::MAX, 4, state, tmax), Ok(four), "--ctx is the context of one slot");
    assert!(slot_ctx(Some(four + 1), max, kv, 4 * GIB, usize::MAX, 4, state, tmax).is_err());
    let no = slot_ctx(None, max, kv, 4 * GIB, usize::MAX, 1000, state, tmax).unwrap_err();
    assert!(no.contains("--slots 1000 does not fit"), "{no}");
    assert!(slot_ctx(None, max, kv, 4 * GIB, usize::MAX, usize::MAX, state, tmax).is_err(), "no overflow");
}

#[test]
fn weights_that_do_not_fit_are_refused_with_both_numbers() {
    let (weights, reserve) = (8000 << 20, 256 << 20);
    assert_eq!(check_weights(weights, weights + reserve), Ok(()));
    let e = check_weights(weights, weights + reserve - 1).unwrap_err();
    assert!(e.contains("8000 MiB") && e.contains("8255 MiB are free"), "{e}");
    assert!(check_weights(weights, 0).is_err());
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
fn experts_come_early_if_a_token_will_pick_them() {
    let mut s = crate::model::moe::Seats::new(8, 2);
    for id in 0..2 { let (p, _) = s.place_for(id, ..).unwrap(); s.settle(p, true); }
    s.count_rows(&[4096, 4000, 900, 2000, 100, 3, 0, 0], 4096);
    assert_eq!(s.likely(4096, 0..2), [3, 2, 4]);
    assert_eq!(s.likely(40, 0..2), [3, 2]); // one of 40 tokens will pick expert 4
    s.count_rows(&[0, 0, 0, 4096, 0, 0, 0, 0], 4096);
    assert!(!s.likely(4096, 0..2).contains(&3)); // it will get a place
}

#[test]
fn one_token_of_a_prompt_moves_no_expert() {
    let mut s = crate::model::moe::Seats::new(2, 1);
    let (p, _) = s.place_for(0, ..).unwrap();
    s.settle(p, true);
    s.count_rows(&[0, 1], 1);
    assert_eq!(s.place_near(1, 1), None);
    assert_eq!(s.place_for(1, ..), Some((0, Some(0)))); // one of an answer does
}

#[test]
fn a_prompt_brings_an_expert_over_from_the_second_card() {
    let mut s = crate::model::moe::Seats::new(6, 4); // two places on each card
    for id in 0..4 { let (p, _) = s.place_for(id, ..).unwrap(); s.settle(p, true); }
    s.count_rows(&[10, 0, 0, 200, 0, 90], 256);
    assert_eq!(s.place_near(2, 2), None); // in no more use than those on the first card
    assert_eq!(s.place_near(3, 2), Some((1, Some(1))));
    assert_eq!(s.place_near(3, 2), None); // on its way
    assert_eq!(s.place_near(5, 2), Some((0, Some(0)))); // one that no card has takes a place as before
    assert_eq!(s.place_for(1, 2..), Some((3, None))); // the place that 3 left is free
}

#[test]
fn the_tuner_knows_its_kernels() {
    use crate::gpu::{CUBINS, DUAL_VARIANTS, GEMV_VARIANTS, SCAN_VARIANTS, TC_VARIANTS};
    // sm_80 and later have all of them
    for (arch, cubin) in CUBINS.iter().filter(|c| c.0 >= 80) {
        let code = crate::model::tuned_code(cubin);
        let has = |name: &str| code.iter().any(|c| c.0 == name.as_bytes() && !c.1.is_empty());
        let names = TC_VARIANTS.iter().map(|v| v.name).chain(DUAL_VARIANTS.iter().map(|v| v.name)).chain(SCAN_VARIANTS.iter().map(|v| v.0)).chain(GEMV_VARIANTS.iter().map(|v| v.0));
        for name in names.chain(["q_gemv_w8_r1", "q8_gemv_k8", "tq_64x64x64_s2w4_q8", "attn_fa", "dn_chunk"]) { assert!(has(name), "{name} is not in the cubin for sm_{arch}"); }
        assert!(!has("moe_post") && !has("hc_down"));
    }
    assert_eq!(crate::model::tuned_code(b"other"), [(&b""[..], &b"other"[..])]);
}

#[test]
fn embedding_rows_from_ram() {
    use crate::{model::embed::Embed, weights::Dtype};
    // rows of 64 values: two blocks of 34 or 18 bytes
    for (dtype, len) in [(Dtype::Q8_0, 68), (Dtype::Iq4Nl, 36)] {
        let (path, bytes) = (std::env::temp_dir().join(format!("ferrix-rows-{len}-{}", std::process::id())), (0..3 * len).map(|i| i as u8).collect::<Vec<_>>());
        std::fs::write(&path, &bytes).unwrap();
        let e = Embed::new(crate::watch::InRam::of(&bytes, (&path, 0), |_| {}).unwrap(), dtype, 64);
        std::fs::remove_file(path).unwrap();
        let row = |t: usize| bytes[t * len..(t + 1) * len].chunks(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        assert_eq!(e.rows(&[2, 0, 2]).unwrap(), row(2).chain(row(0)).chain(row(2)).collect::<Vec<_>>());
        assert!(e.rows(&[3]).is_err() && e.rows(&[-1]).is_err());
    }
}

#[test]
fn text_that_comes_again_is_a_guess() {
    use crate::model::draft::seen;
    assert_eq!(seen(&[7, 1, 2, 3, 9, 9, 1, 2], 3), (&[3, 9, 9][..], 2));
    assert_eq!(seen(&[5, 1, 2, 3, 4, 8, 1, 2, 6, 5, 1, 2], 2), (&[3, 4][..], 3)); // the longest place, not the last one
    assert_eq!(seen(&[4, 4, 4], 3), (&[4][..], 2)); // what follows ends with the text
    assert_eq!(seen(&[1, 2, 3], 3), (&[][..], 0));
}

#[test]
fn the_state_tail_is_the_kernels_one() {
    assert!(CU.contains(&format!("\n#define DN_GUESS {}", crate::model::draft::GUESSES)));
    assert!(CU.contains(&format!("\n#define DN_HOLD {}", (DN_TAIL - 32) / 256)) && CU.contains("\n#define DN_TAIL (32 + DN_HOLD * 2 * DK)"));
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

fn msgs(json: &str) -> Vec<J> {
    match J::parse(json).unwrap() { J::Arr(a) => a, v => panic!("not a list: {v:?}") }
}

#[test]
fn template_writes_qwen35_turns() {
    let off = Template { thinks_by_default: false, skips_other_arguments: false, qwen4: false };
    let one = [message("user", "  hi\n\n")];
    let asked = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n";
    let seen = [crate::chat::message_with(2, "hi")];
    let marks = "<|vision_start|><|image_pad|><|vision_end|>".repeat(2);
    assert_eq!(off.render(&seen, &[], None).unwrap(), format!("<|im_start|>user\n{marks}hi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    let four = Template { thinks_by_default: true, skips_other_arguments: false, qwen4: true }.render(&seen, &[], None).unwrap();
    assert!(four.contains(&format!("<|im_start|>user\n{marks}hi<|im_end|>\n")), "{four}");
    assert!(off.render(&msgs(r#"[{"role":"system","content":[{"type":"image_url"}]},{"role":"user","content":"a"}]"#), &[], None).is_err());
    assert_eq!(off.render(&one, &[], None).unwrap(), format!("{asked}<think>\n\n</think>\n\n"));
    assert_eq!(off.render(&one, &[], Some(true)).unwrap(), format!("{asked}<think>\n"));
    assert_eq!(Template { thinks_by_default: true, skips_other_arguments: false, qwen4: false }.render(&one, &[], None).unwrap(), format!("{asked}<think>\n"));
    // an old answer loses its thinking, whether it came as a field or inside the text; an empty system turn is kept
    for answer in [r#""content":"four","reasoning_content":"2+2""#, r#""content":"<think>\n2+2\n</think>\n\nfour""#] {
        let h = msgs(&format!(r#"[{{"role":"system","content":""}},{{"role":"user","content":"a"}},{{"role":"assistant",{answer}}},{{"role":"user","content":"b"}}]"#));
        assert_eq!(off.render(&h, &[], None).unwrap(), "<|im_start|>system\n<|im_end|>\n<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\nfour<|im_end|>\n<|im_start|>user\nb<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    }
    for (bad, why) in [("[]", "No messages provided."), (r#"[{"role":"system","content":"s"}]"#, "No user query found in messages."),
        (r#"[{"role":"user","content":"u"},{"role":"system","content":"s"}]"#, "System message must be at the beginning."),
        (r#"[{"role":"user","content":"u"},{"role":"robot","content":"s"}]"#, "Unexpected message role.")] {
        assert_eq!(off.render(&msgs(bad), &[], None).unwrap_err(), why);
    }
}

#[test]
fn template_writes_tools_calls_and_results() {
    let t = Template { thinks_by_default: false, skips_other_arguments: false, qwen4: false };
    let tools = msgs(r#"[{"type":"function","function":{"name":"f","parameters":{"z":1,"a":"é"}}}]"#);
    let h = msgs(r#"[{"role":"user","content":"go"},{"role":"assistant","content":"","reasoning_content":"r","tool_calls":[{"function":{"name":"f","arguments":{"z":1.0,"a":true,"l":[1,"x"]}}},{"name":"g","arguments":{}}]},{"role":"tool","content":"one"},{"role":"tool","content":"two"}]"#);
    let out = t.render(&h, &tools, None).unwrap();
    assert!(out.starts_with("<|im_start|>system\n# Tools\n\n"));
    assert!(out.contains("<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"f\", \"parameters\": {\"z\": 1, \"a\": \"é\"}}}\n</tools>"), "key order is the request's");
    assert!(out.ends_with("<|im_start|>user\ngo<|im_end|>\n<|im_start|>assistant\n<think>\nr\n</think>\n\n<tool_call>\n<function=f>\n<parameter=z>\n1.0\n</parameter>\n<parameter=a>\nTrue\n</parameter>\n<parameter=l>\n[1, \"x\"]\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=g>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\none\n</tool_response>\n<tool_response>\ntwo\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"), "{out}");
}

#[test]
fn the_gguf_template_leaves_out_arguments_that_are_not_an_object() {
    let h = msgs(r#"[{"role":"user","content":"go"},{"role":"assistant","content":"","tool_calls":[{"name":"s","arguments":"{}"},{"name":"n","arguments":null},{"name":"o","arguments":{"a":1}}]}]"#);
    let gguf = Template { thinks_by_default: false, skips_other_arguments: true, qwen4: false };
    let out = gguf.render(&h, &[], None).unwrap();
    assert!(out.contains("<tool_call>\n<function=s>\n</function>\n</tool_call>\n<tool_call>\n<function=n>\n</function>\n</tool_call>\n<tool_call>\n<function=o>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call><|im_end|>"), "{out}");
    let folder = Template { thinks_by_default: false, skips_other_arguments: false, qwen4: false };
    assert!(folder.render(&h, &[], None).unwrap_err().contains("must be a JSON object"));
}

/// The prompts that Hugging Face writes with the template of Qwen4 35B-A3B (render_jinja_template of transformers).
#[test]
fn template_writes_qwen4_turns() {
    let t = Template { thinks_by_default: true, skips_other_arguments: false, qwen4: true };
    let one = msgs(r#"[{"role":"user","content":" Hi \n"}]"#);
    assert_eq!(t.render(&one, &[], None).unwrap(), "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n Hi \n<|im_end|>\n<|im_start|>assistant\n<think>");
    assert_eq!(t.render(&one, &[], Some(false)).unwrap(), "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n Hi \n<|im_end|>\n<|im_start|>assistant\n<think></think>");
    // texts in parts, results that arrive out of order, a tool without its wrapper, a system message later on
    let h = msgs(r#"[{"role":"system","content":"Be brief. "},{"role":"user","content":[{"type":"text","text":"Add "},{"type":"text","text":"1 and 2, then 3 and 4"}]},
        {"role":"assistant","content":" \nSure. ","reasoning_content":"\nTwo calls.\n","tool_calls":[{"id":"a","type":"function","function":{"name":"add","arguments":{"x":1,"y":true,"note":"é \"q\"","l":[1,{"k":null}]}}},{"id":"b","type":"function","function":{"name":"add","arguments":{}}}]},
        {"role":"tool","tool_call_id":"b","content":"7"},{"role":"tool","tool_call_id":"a","content":"3\n"},{"role":"assistant","content":"3 and 7"},{"role":"developer","content":"Now in French."},{"role":"user","content":"Again"}]"#);
    let tools = msgs(r#"[{"type":"function","function":{"name":"add","description":"Adds <two> numbers","parameters":{"type":"object","properties":{"x":{"type":"number"}}}}},{"name":"bare","parameters":{}}]"#);
    let want = concat!("<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        "{\"type\": \"function\", \"function\": {\"name\": \"add\", \"description\": \"Adds <two> numbers\", \"parameters\": {\"type\": \"object\", \"properties\": {\"x\": {\"type\": \"number\"}}}}}\n{\"type\": \"function\", \"function\": {\"name\": \"bare\", \"parameters\": {}}}\n</tools>\n\n",
        "If you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n",
        "<|im_start|>system\nBe brief. <|im_end|>\n<|im_start|>user\nAdd 1 and 2, then 3 and 4<|im_end|>\n<|im_start|>assistant\n<think>Two calls.</think>Sure.<tool_call>\n<function=add>\n<parameter=x>\n1\n</parameter>\n<parameter=y>\ntrue\n</parameter>\n",
        "<parameter=note>\né \"q\"\n</parameter>\n<parameter=l>\n[1, {\"k\": null}]\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=add>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\n3\n\n<|im_end|>\n<|im_start|>tool\n7\n<|im_end|>\n",
        "<|im_start|>assistant\n<think></think>3 and 7<|im_end|>\n<|im_start|>system\nNow in French.<|im_end|>\n<|im_start|>user\nAgain<|im_end|>\n<|im_start|>assistant\n<think>");
    assert_eq!(t.render(&h, &tools, None).unwrap(), want);
    // a result that names no call: all stay where they are
    let h = msgs(r#"[{"role":"user","content":"Q"},{"role":"assistant","content":null,"tool_calls":[{"id":"a","function":{"name":"f","arguments":{}}},{"id":"b","function":{"name":"g","arguments":null}}]},{"role":"tool","tool_call_id":"b","content":"B"},{"role":"tool","tool_call_id":"zz","content":"?"}]"#);
    assert!(t.render(&h, &[], None).unwrap().ends_with("<|im_start|>assistant\n<think></think><tool_call>\n<function=f>\n</function>\n</tool_call><tool_call>\n<function=g>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\nB\n<|im_end|>\n<|im_start|>tool\n?\n<|im_end|>\n<|im_start|>assistant\n<think>"));
}

/// The template of a GGUF file comes from its metadata: an unknown one there is refused like an unknown file.
#[test]
fn a_gguf_file_brings_its_own_template() {
    let mut f = b"GGUF".to_vec();
    f.extend(3u32.to_le_bytes());
    f.extend([0u64, 1].map(u64::to_le_bytes).concat());
    for (key, value) in [("tokenizer.chat_template", "{{ messages }}")] {
        f.extend((key.len() as u64).to_le_bytes());
        f.extend(key.as_bytes());
        f.extend(8u32.to_le_bytes());
        f.extend((value.len() as u64).to_le_bytes());
        f.extend(value.as_bytes());
    }
    f.resize(f.len().next_multiple_of(32), 0);
    let path = std::env::temp_dir().join(format!("ferrix-template-{}.gguf", std::process::id()));
    std::fs::write(&path, f).unwrap();
    let e = Template::load(&path).unwrap_err();
    std::fs::remove_file(&path).unwrap();
    assert!(e.contains("hash") && e.contains("chat is refused"), "{e}");
}

#[test]
fn json_prints_as_python_does() {
    let v = J::parse(r#"{"b":[1, -0, 1.50, 1e-5, 0.0001, 1e16, 1.0e2, -0.0, 12345678901234567890123],"a":"\u00e9\u001f\n\"","b2":null}"#).unwrap();
    let mut s = String::new();
    v.dump(&mut s);
    assert_eq!(s, r#"{"b": [1, 0, 1.5, 1e-05, 0.0001, 1e+16, 100.0, -0.0, 12345678901234567890123], "a": "é\u001f\n\"", "b2": null}"#);
    assert!(J::parse("{\"a\":1,}").is_err());
}

#[test]
fn an_unknown_template_is_refused() {
    let dir = std::env::temp_dir().join(format!("ferrix-template-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("chat_template.jinja"), "{{ messages }}").unwrap();
    let e = Template::load(&dir).unwrap_err();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(e.contains("chat is refused"), "{e}");
}

#[test]
fn decoding_stops_on_any_stop_id_or_limit() {
    let stops = [7, 9];
    assert!(more(true, 1, &stops, 1, 8, 1, 8));
    assert!(more(true, 7, &[], 1, 8, 1, 8), "no stop ids: go on");
    assert!(!more(true, 7, &stops, 1, 8, 1, 8) && !more(true, 9, &stops, 1, 8, 1, 8));
    assert!(!more(false, 1, &stops, 1, 8, 1, 8), "the caller has left");
    assert!(!more(true, 1, &stops, 8, 8, 1, 8) && !more(true, 1, &stops, 1, 8, 8, 8));
}

/// Ids below 256 are bytes, so a character can arrive over several tokens; 500 ends the turn, 501 and 502 are the think tags.
fn bytes(ids: &[u32]) -> String {
    String::from_utf8_lossy(&ids.iter().filter(|&&i| i < 256).map(|&i| i as u8).collect::<Vec<_>>()).into_owned()
}

/// (thinking, answer) of a reply made of these pieces; `<` and `>` stand for the think tags and `.` for the end of the turn.
/// Also checks that the pieces handed out add up to the two texts.
fn split(thinking: bool, reply: &str) -> (String, String) {
    let model = Model::new(Template { thinks_by_default: false, skips_other_arguments: false, qwen4: false }, |t| Some(match t { "<|im_end|>" => 500, "<think>" => 501, _ => 502 }), &[499]).unwrap();
    let mut c = Conversation::new(&model, Some(thinking));
    c.begin();
    let mut out = [String::new(), String::new()];
    let mut add = |(p, s): (Part, String)| out[(p == Part::Answer) as usize] += &s;
    for id in reply.bytes().map(|b| match b { b'<' => 501, b'>' => 502, b'.' => 500, b => b as u32 }) {
        if let Some(piece) = c.push(id, &bytes) { add(piece); }
    }
    c.end(&bytes).into_iter().for_each(&mut add);
    let (t, a) = c.reply();
    assert_eq!([t, a], [out[0].as_str(), out[1].as_str()], "{reply}");
    assert_eq!(c.messages[0].get("reasoning_content").and_then(J::str), Some(t));
    (t.into(), a.into())
}

#[test]
fn a_reply_splits_into_thinking_and_answer() {
    let pair = |t: &str, a: &str| (t.to_string(), a.to_string());
    assert_eq!(split(true, "why\n>\n\nyes."), pair("why", "yes"));
    assert_eq!(split(true, "<\nwhy\n>\n\nyes"), pair("why", "yes"), "the model wrote the tag itself");
    assert_eq!(split(false, "<\nwhy\n>\n\nyes"), pair("why", "yes"));
    assert_eq!(split(false, "\n\nplain\n\ntext\n"), pair("", "plain\n\ntext"));
    assert_eq!(split(true, "cut off by the lim"), pair("cut off by the lim", ""));
    assert_eq!(split(true, ">\n\nonly"), pair("", "only"));
    assert_eq!(split(true, "t>."), pair("t", ""));
    assert_eq!(split(true, "t>a>b"), pair("t", "ab"), "a second end tag belongs to the answer (the fake decoder writes nothing for it)");
    assert_eq!(split(true, "né€>né€"), pair("né€", "né€"), "characters split over tokens");
    let half = Conversation::new(&Model::new(Template { thinks_by_default: true, skips_other_arguments: false, qwen4: false }, |_| Some(0), &[1]).unwrap(), None);
    assert!(half.thinking, "no --think: the template decides");
}

#[test]
fn a_bad_batch_line_keeps_its_place() {
    let file = b"{\"custom_id\":\"a\",\"prompt\":\"hi\",\"max_tokens\":3}\n\nnot json\r\n{\"custom_id\":\"c\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"enable_thinking\":true}\r\n{\"custom_id\":\"a\",\"prompt\":\"again\"}\n{\"custom_id\":\"e\",\"prompt\":\"p\",\"temperature\":1}\n\xff\n";
    let jobs = parse(file);
    assert_eq!(jobs.iter().map(|j| j.line).collect::<Vec<_>>(), [1, 3, 4, 5, 6, 7]);
    assert_eq!(jobs.iter().map(|j| j.request.is_ok()).collect::<Vec<_>>(), [true, false, true, false, false, false]);
    assert!(matches!(&jobs[0].request, Ok(Request { input: Input::Prompt(p), max_tokens: Some(3) }) if p == "hi"));
    assert!(matches!(&jobs[2].request, Ok(Request { input: Input::Chat { messages, think: Some(true), .. }, max_tokens: None }) if messages.len() == 1));
    assert_eq!((jobs[2].id.as_str(), jobs[4].id.as_str()), (Some("c"), Some("e")));
    for bad in ["[1]", "{}", r#"{"prompt":"p","messages":[]}"#, r#"{"prompt":1}"#, r#"{"prompt":"p","max_tokens":0}"#, r#"{"prompt":"p","tools":[]}"#, r#"{"messages":"x"}"#] {
        assert!(parse(bad.as_bytes())[0].request.is_err(), "{bad}");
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

/// GPU: the greedy-token kernel matches a host argmax and reports a NaN or +inf logit.
#[test]
#[ignore = "needs a CUDA card"]
fn gpu_argmax_reports_a_broken_logit() {
    crate::selftest::argmax_test().unwrap();
}

/// What a slot does with one prompt after another, positions only; returns where it resumed.
fn session(saved: &mut [usize; SAVED_STATES], common: usize, len: usize) -> usize {
    let pos = resume_point(saved, common, len);
    for s in saved.iter_mut() { if *s > pos { *s = 0; } }
    for at in save_points(pos, &[common, len]) {
        assert!(at % CHUNK_STEP == 0 && at > pos && at + CHUNK_STEP <= len, "save at {at}, read from {pos} of {len}");
        if let Some(i) = save_over(saved, at) { saved[i] = at; }
    }
    pos
}

#[test]
fn saved_states_keep_a_shared_start_and_the_newest_turn() {
    let (mut saved, shared) = ([0; SAVED_STATES], 5000);
    assert_eq!(session(&mut saved, 0, shared + 300), 0);
    // the second agent reads everything: only now is it known where the shared start ends
    assert_eq!(session(&mut saved, shared, shared + 500), 0);
    assert_eq!(session(&mut saved, shared, shared + 40), 4928);
    // one agent goes on for many turns: each resumes near the end of the turn before, and the shared start stays
    let mut len = shared + 40;
    for turn in 0..50 {
        let next = len + 100 + turn * 13 % 300;
        let pos = session(&mut saved, len - 4, next);
        assert!(len - pos < 2 * CHUNK_STEP, "turn {turn}: resumed at {pos} after {len} tokens");
        len = next;
    }
    assert_eq!(session(&mut saved, shared, shared + 100), 4928);
    // a prompt that shares nothing starts again, and nothing of the old one is left
    assert_eq!(session(&mut saved, 3, 700), 0);
    assert_eq!(saved.iter().filter(|&&p| p > 0).collect::<Vec<_>>(), [&576]);
}

#[test]
fn saved_state_choice() {
    assert_eq!(resume_point(&[128, 0, 512, 320], 511, 1000), 320);
    assert_eq!(resume_point(&[128, 0, 512, 320], 600, 575), 320); // 512 would leave 63 tokens
    assert_eq!(resume_point(&[128, 0, 512, 320], 100, 1000), 0);
    assert_eq!(save_points(0, &[0, 127]), Vec::<usize>::new());
    assert_eq!(save_points(0, &[0, 128]), [64]);
    assert_eq!(save_points(0, &[1000, 300, 2000, 310]), [192, 896, 1920]);
    assert_eq!(save_points(1920, &[2000, 2000]), Vec::<usize>::new());
    assert_eq!(save_over(&[64, 0, 0, 0], 64), None);
    assert_eq!(save_over(&[64, 0, 0, 0], 128), Some(1));
    // full: the closest after the one below goes, never the furthest
    assert_eq!(save_over(&[1920, 2240, 2304, 2900], 3200), Some(2));
    assert_eq!(save_over(&[1920, 2240, 2600, 2900], 2944), Some(3));
    assert_eq!(save_over(&[1920, 2240, 2600, 2900], 1984), None);
}

#[test]
fn a_numeric_flag_is_read_or_refused() {
    let a: Vec<String> = ["--p", "64,1024", "--n", "8", "--bad", "64,abc", "--end"].map(String::from).to_vec();
    assert_eq!(nums(&a, "--p", &[128usize]).unwrap(), [64, 1024]);
    assert_eq!(nums(&a, "--absent", &[128usize]).unwrap(), [128]);
    assert_eq!((num(&a, "--n", 1usize).unwrap(), num(&a, "--absent", 1usize).unwrap()), (8, 1));
    assert!(nums(&a, "--bad", &[1usize]).unwrap_err().to_string().contains("'abc' is not a number"));
    assert!(num(&a, "--p", 1usize).is_err(), "a list where one number is wanted");
    assert!(num(&a, "--end", 1usize).is_err(), "a flag without a value");
}

#[test]
fn kl_of_two_logit_rows() {
    let p = [0.0f32, 0.0];
    assert_eq!(kl(&p, &p), 0.0);
    assert_eq!(kl(&p, &[5.0, 5.0]), 0.0, "a shift of every logit is the same distribution");
    // (1/2, 1/2) against (3/4, 1/4): ln(4/3) / 2
    assert!((kl(&p, &[3f32.ln(), 0.0]) - (4f64 / 3.0).ln() / 2.0).abs() < 1e-7);
    assert!(kl(&[1000.0, 0.0], &[999.0, 0.0]).abs() < 1e-12, "large logits do not overflow");
}

#[test]
fn sampling_settings_are_honoured_or_refused() {
    let parse = |s: &str| crate::sample::Sampling::parse(&s.split_whitespace().map(String::from).collect::<Vec<_>>());
    for greedy in ["", "--temperature 0", "-n 5 --temperature 0.0"] { assert_eq!(parse(greedy), Ok(None), "{greedy}"); }
    let s = parse("--temperature 0.8 --top-k 300000 --top-p 0.9 --min-p 0.05 --seed 18446744073709551615").unwrap().unwrap();
    assert_eq!((s.temperature, s.top_k, s.top_p, s.min_p, s.seed), (0.8, 300_000, 0.9, 0.05, u64::MAX));
    let d = parse("--temperature 2 --seed 3").unwrap().unwrap();
    assert_eq!((d.top_k, d.top_p, d.min_p), (0, 1.0, 0.0));
    for bad in ["--temperature -1", "--temperature nan", "--temperature inf", "--temperature", "--temperature x", "--temperature 1 --top-k -3",
                "--temperature 1 --top-k 1.5", "--temperature 1 --top-p 1.1", "--temperature 1 --top-p 0.99999999", "--temperature 1 --min-p -0.1", "--temperature 1 --seed -1",
                "--temperature 1 --seed", "--top-k 5", "--top-p 0.9", "--min-p 0.1", "--seed 4", "--temperature 0 --top-k 5"] {
        assert!(parse(bad).is_err(), "{bad} was accepted");
    }
}

#[test]
fn draw_is_splitmix64_of_seed_and_position() {
    // the first two outputs of splitmix64 from state 0
    assert_eq!(crate::sample::draw(0, 0), 0xE220_A839_7B1D_CDAF);
    assert_eq!(crate::sample::draw(0, 1), 0x6E78_9E6A_A1B9_65F4);
}

#[test]
fn http_requests_are_read_within_limits() {
    use crate::serve::{read_request, MAX_BODY};
    let read = |text: &[u8]| read_request(&mut &text[..], std::time::Instant::now() + std::time::Duration::from_secs(5), false, || {});
    let r = read(b"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\ncontent-length: 4\r\n\r\n{\"a\"rest").unwrap().unwrap();
    assert_eq!((r.method.as_str(), r.path.as_str(), r.body.as_slice()), ("POST", "/v1/completions", &b"{\"a\""[..]));
    assert!(read(b"GET /v1/models HTTP/1.1\r\n\r\n").unwrap().is_some());
    assert!(read(b"").unwrap().is_none());
    let too_long = format!("POST / HTTP/1.1\r\nContent-Length: {}\r\n\r\n", MAX_BODY + 1);
    let big_head = format!("GET / HTTP/1.1\r\nX: {}\r\n\r\n", "y".repeat(20_000));
    let cases: [(&[u8], u16); 12] = [
        (b"nonsense\r\n\r\n", 400), (b"GET / HTTP/2\r\n\r\n", 400), (b"GET / HTTP/1.1\r\nbad header\r\n\r\n", 400), (b"GET / HTTP/1.1\r\n", 400),
        (b"POST / HTTP/1.1\r\n\r\n", 411), (b"POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n", 400), (b"POST / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nxx", 400),
        (b"POST / HTTP/1.1\r\nContent-Length: 99999999999999999999999\r\n\r\n", 413), (b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n", 411),
        (b"POST / HTTP/1.1\r\nContent-Length: 10\r\n\r\nshort", 400), (too_long.as_bytes(), 413), (big_head.as_bytes(), 431),
    ];
    for (text, status) in cases {
        assert_eq!(read(text).unwrap_err().status, status, "{:?}", String::from_utf8_lossy(&text[..text.len().min(80)]));
    }
    // a web page of another site, also one whose name was rebound to 127.0.0.1
    for head in ["Host: evil.example", "Host: evil.example:8000", "Host: 127.0.0.1.evil.example", "Origin: http://evil.example", "Origin: null"] {
        assert_eq!(read(format!("GET /v1/models HTTP/1.1\r\n{head}\r\n\r\n").as_bytes()).unwrap_err().status, 403, "{head}");
    }
    for head in ["Host: 127.0.0.1", "Host: LocalHost:8000", "Host: [::1]:8000", "Origin: http://localhost:3000"] {
        assert!(read(format!("GET /v1/models HTTP/1.1\r\n{head}\r\n\r\n").as_bytes()).is_ok(), "{head}");
    }
    // with --host any name may reach the server (requests need the key), but a page must come from the server itself
    let open = |head: &str| read_request(&mut format!("GET / HTTP/1.1\r\n{head}\r\n\r\n").as_bytes(), std::time::Instant::now() + std::time::Duration::from_secs(5), true, || {}).map(|_| ()).map_err(|e| e.status);
    for (head, ok) in [("Host: 192.168.1.5:8000", true), ("Origin: http://192.168.1.5:8000\r\nHost: 192.168.1.5:8000", true),
        ("Host: mybox:8000\r\nOrigin: http://localhost:3000", true), ("Host: 192.168.1.5:8000\r\nOrigin: http://evil.example", false), ("Origin: null", false)] {
        assert_eq!(open(head), if ok { Ok(()) } else { Err(403) }, "{head}");
    }
}

#[test]
fn stop_strings_are_cut_even_when_split() {
    let run = |stops: &[&str], pieces: &[&str]| {
        let mut s = crate::serve::Stops::new(stops.iter().map(|x| x.to_string()).collect());
        let mut out = String::new();
        for p in pieces {
            let (text, hit) = s.push(p);
            out += &text;
            if hit { return (out, true); }
        }
        (out + &s.flush(), false)
    };
    assert_eq!(run(&["END"], &["a END b"]), ("a ".into(), true));
    assert_eq!(run(&["END"], &["a E", "N", "D b"]), ("a ".into(), true));
    assert_eq!(run(&["END"], &["a E", "Nx"]), ("a ENx".into(), false));
    assert_eq!(run(&["END"], &["tail EN"]), ("tail EN".into(), false));
    assert_eq!(run(&["cd", "bc"], &["abcd"]), ("a".into(), true));
    assert_eq!(run(&["ü€"], &["xü", "€y"]), ("x".into(), true));
    assert_eq!(run(&[], &["any", "thing"]), ("anything".into(), false));
    // nothing that could become the stop string leaves early
    let mut s = crate::serve::Stops::new(vec!["\n\nUser:".into()]);
    assert_eq!(s.push("hi\n"), ("hi".into(), false));
    assert_eq!(s.push("\nUs"), ("".into(), false));
}

#[test]
fn request_fields_are_honoured_or_named() {
    use crate::serve::{params, Input};
    let p = |chat, body: &str| params(chat, body.as_bytes(), "m");
    let ok = p(false, r#"{"model":"m","prompt":"hi","max_tokens":5,"temperature":0.5,"top_k":3,"top_p":0.9,"min_p":0.1,"seed":9,"stop":"x","stream":true,"stream_options":{"include_usage":true},"n":1,"logprobs":false}"#).unwrap();
    let s = ok.sampling.unwrap();
    assert_eq!((ok.max_tokens, s.temperature, s.top_k, s.top_p, s.min_p, s.seed, ok.stop, ok.stream, ok.usage), (Some(5), 0.5, 3, 0.9, 0.1, 9, vec!["x".to_string()], true, true));
    assert!(p(false, r#"{"prompt":"hi","temperature":0,"top_p":0.5,"seed":1}"#).unwrap().sampling.is_none(), "temperature 0 is greedy");
    assert_eq!(p(false, r#"{"prompt":"hi","max_tokens":null}"#).unwrap().sampling.unwrap().temperature, 1.0, "the API default");
    let chat = p(true, r#"{"messages":[{"role":"user","content":[{"type":"text","text":"a"}]}],"enable_thinking":true,"max_completion_tokens":7}"#).unwrap();
    assert!(matches!(chat.input, Input::Chat { think: Some(true), .. }) && chat.max_tokens == Some(7));
    // what coding agents send without being told about this server, and the ways to switch the thinking
    assert!(p(false, r#"{"prompt":"a","store":false,"user":"u","metadata":{}}"#).is_ok());
    for (more, want) in [(r#""store":false"#, None), (r#""chat_template_kwargs":{"enable_thinking":false,"preserve_thinking":true}"#, Some(false)), (r#""chat_template_kwargs":{}"#, None), (r#""reasoning_effort":"medium","store":true"#, Some(true)),
        (r#""reasoning_effort":"none""#, Some(false)), (r#""enable_thinking":true,"chat_template_kwargs":{"enable_thinking":true},"reasoning_effort":"high""#, Some(true))] {
        assert!(matches!(p(true, &format!(r#"{{"messages":[],{more}}}"#)).unwrap().input, Input::Chat { think, .. } if think == want), "{more}");
    }
    for (chat, body, named) in [
        (false, r#"{"prompt":"a","model":"other"}"#, "model"), (false, r#"{"prompt":["a","b"]}"#, "prompt"), (false, r#"{}"#, "prompt"),
        (false, r#"{"prompt":"a","temperature":-1}"#, "temperature"), (false, r#"{"prompt":"a","top_p":2}"#, "top_p"), (false, r#"{"prompt":"a","top_k":-1}"#, "top_k"),
        (false, r#"{"prompt":"a","min_p":"x"}"#, "min_p"), (false, r#"{"prompt":"a","seed":-1}"#, "seed"), (false, r#"{"prompt":"a","max_tokens":0}"#, "max_tokens"),
        (false, r#"{"prompt":"a","stop":[""]}"#, "stop"), (false, r#"{"prompt":"a","stop":5}"#, "stop"), (false, r#"{"prompt":"a","n":0}"#, "n"),
        (false, r#"{"prompt":"a","logit_bias":{"x":1}}"#, "logit_bias"), (false, r#"{"prompt":"a","logit_bias":{"5":101}}"#, "logit_bias"), (false, r#"{"prompt":"a","presence_penalty":3}"#, "presence_penalty"),
        (false, r#"{"prompt":"a","logprobs":6}"#, "logprobs"), (true, r#"{"messages":[],"logprobs":true,"top_logprobs":21}"#, "top_logprobs"), (true, r#"{"messages":[],"top_logprobs":2}"#, "top_logprobs"),
        (true, r#"{"messages":[],"response_format":{"type":"json_schema"}}"#, "response_format"), (true, r#"{"messages":[],"thinking_token_budget":-1}"#, "thinking_token_budget"), (true, r#"{"messages":[],"priority":"high"}"#, "priority"), (false, r#"{"prompt":"a","stream_options":{"include_usage":true}}"#, "stream_options"),
        (false, r#"{"prompt":"a","stream":true,"stream_options":{"other":1}}"#, "stream_options"), (false, r#"{"prompt":"a","messages":[]}"#, "messages"),
        (true, r#"{"messages":[],"tools":[]}"#, "tools"), (true, r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{}}]}]}"#, "messages"),
        (true, r#"{"messages":[{"role":"user","content":"a","name":"x"}]}"#, "messages"), (true, r#"{"messages":[1]}"#, "messages"),
        (true, r#"{"messages":[],"max_tokens":1,"max_completion_tokens":2}"#, "max_completion_tokens"),
        (true, r#"{"messages":[],"chat_template_kwargs":{"preserve_thinking":false}}"#, "chat_template_kwargs"), (true, r#"{"messages":[],"chat_template_kwargs":{"other":1}}"#, "chat_template_kwargs"),
        (true, r#"{"messages":[],"enable_thinking":false,"reasoning_effort":"high"}"#, "reasoning_effort"), (true, r#"{"messages":[],"reasoning_effort":1}"#, "reasoning_effort"), (false, r#"{"prompt":"a","chat_template_kwargs":{}}"#, "chat_template_kwargs"),
    ] {
        let r = p(chat, body).unwrap_err();
        assert_eq!((r.status, r.param.as_deref()), (400, Some(named)), "{body}: {}", r.message);
    }
    for body in [&b"{"[..], b"[1]", b"\xff\xfe", "[".repeat(100_000).as_bytes()] {
        assert_eq!(params(false, body, "m").unwrap_err().status, 400);
    }
}

#[test]
fn events_are_one_line_of_data() {
    assert_eq!(crate::serve::event(&serde_json::json!({"text": "a\nb\r\n\ndata: x"})), "data: {\"text\":\"a\\nb\\r\\n\\ndata: x\"}\n\n");
}

/// The does-not-fit refusal counts a quantized matrix as its own bytes, not as bf16.
#[test]
fn a_quantized_matrix_counts_as_its_own_bytes() {
    let (n, k) = (2048usize, 6144usize);
    let q4 = Dtype::Q4K.bytes(n * k);
    assert!(q4 < n * k);
    assert_eq!(card_bytes("mlp.down_proj.weight", Dtype::Q4K, &[n, k], true, false), q4);
    assert_eq!(card_bytes("mlp.down_proj.weight", Dtype::Q4K, &[n, k], false, false), q4 + n * k * 2);
    assert_eq!(card_bytes("embed_tokens.weight", Dtype::Q4K, &[n, k], false, false), q4);
    assert_eq!(card_bytes("mlp.down_proj.weight", Dtype::Bf16, &[n, k], true, false), n * k * 2);
    assert_eq!(card_bytes("mlp.down_proj.weight", Dtype::Q4K, &[n, 512], true, false), n * 512 * 2);
    // the widths of the 0.8B and the 4B have kernels on tensor cores only
    assert_eq!([true, false].map(|tc| card_bytes("mlp.down_proj.weight", Dtype::Q6K, &[2560, 9216], tc, false)), [Dtype::Q6K.bytes(2560 * 9216), 2560 * 9216 * 2]);
    assert_eq!(card_bytes("norm.weight", Dtype::F32, &[k], true, false), k * 4);
    // Q8_0 stays quantized on a card with tensor cores, but for the 32 rows of in_a | in_b
    let q8 = Dtype::Q8_0.bytes(n * k);
    assert_eq!(card_bytes("mlp.down_proj.weight", Dtype::Q8_0, &[n, k], true, true), q8);
    assert_eq!(card_bytes("mlp.down_proj.weight", Dtype::Q8_0, &[n, k], true, false), q8);
    assert_eq!(card_bytes("mlp.down_proj.weight", Dtype::Q8_0, &[n, k], false, false), n * k * 2);
    assert_eq!(card_bytes("linear_attn.in_proj_a.weight", Dtype::Q8_0, &[16, k], true, true), 16 * k * 2);
    assert_eq!(card_bytes("mlp.down_proj.weight", Dtype::Q4K, &[n, k], true, true), n * k * 2);
    // the lm_head runs alone, so beside Q8_0 matrices it stays what it is
    assert_eq!(card_bytes("lm_head.weight", Dtype::Q6K, &[n, k], true, true), Dtype::Q6K.bytes(n * k));
}

/// A block of Q5_K with scales, minima and values that differ, against the formula of ggml; Q8_0 is off by half a step at most.
#[test]
fn q5k_becomes_q8() {
    use crate::weights::{f16_bits, f16_value};
    let (d, dmin) = (0.01f32, 0.03f32);
    let (scale, min): ([u8; 8], [u8; 8]) = (std::array::from_fn(|i| 7 * i as u8 + 3), std::array::from_fn(|i| 63 - 8 * i as u8));
    let q = |i: usize| (i * 13 % 32) as u8;
    let mut b = vec![0u8; 176];
    b[..2].copy_from_slice(&f16_bits(d).to_le_bytes());
    b[2..4].copy_from_slice(&f16_bits(dmin).to_le_bytes());
    for j in 0..4 {
        b[4 + j] = scale[j] | scale[4 + j] >> 4 << 6;
        b[8 + j] = min[j] | min[4 + j] >> 4 << 6;
        b[12 + j] = scale[4 + j] & 15 | min[4 + j] << 4;
    }
    for i in 0..256 { // 64 values share 32 bytes, the first 32 of them the low halves
        let (part, at) = (i / 32, i % 32);
        b[48 + part / 2 * 32 + at] |= (q(i) & 15) << (part % 2 * 4);
        b[16 + at] |= (q(i) >> 4) << part;
    }
    // the same with the low bits alone is a block of Q4_K
    let four = [&b[..16], &b[48..]].concat();
    let half = |x: f32| f16_value(f16_bits(x)) as f32;
    for (b, five) in [(b, true), (four, false)] {
        let out = crate::gguf::to_q8(&b, five);
        assert_eq!(out.len(), 8 * 34);
        for i in 0..256 {
            let (block, q) = (&out[i / 32 * 34..], if five { q(i) } else { q(i) & 15 });
            let unit = f16_value(u16::from_le_bytes([block[0], block[1]])) as f32;
            let (got, want) = (unit * f32::from(block[2 + i % 32] as i8), half(d) * f32::from(scale[i / 32]) * f32::from(q) - half(dmin) * f32::from(min[i / 32]));
            assert!((got - want).abs() <= unit * 0.6, "{i}: {got} instead of {want}");
        }
    }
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
    w.let_go(w.bytes(name).unwrap());
    assert_eq!(w.bytes(name).unwrap()[287], 287u32 as u8);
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

/// The GGUF converter's order of the value heads, [value heads per key head][key heads], goes back to the Hugging Face one.
#[test]
fn value_heads_go_back_to_their_key_heads() {
    use crate::model::group_heads;
    // three key heads with two value heads each, two bytes per head; the second digit is the key head. Two rows, as in out_proj.
    let stored = [0, 0, 1, 1, 2, 2, 10, 10, 11, 11, 12, 12];
    assert_eq!(group_heads(&stored.repeat(2), 2, 3, 2), [0, 0, 10, 10, 1, 1, 11, 11, 2, 2, 12, 12].repeat(2));
    assert_eq!(group_heads(&stored, 4, 3, 1), stored);
}

/// `--quantize q8_0`: the matrices of the text model become the blocks that llama.cpp makes (d = largest / 127, round half away from zero); the rest stays.
#[test]
fn bf16_matrices_round_to_q8_0_blocks() {
    // 127 makes d = 1, so the halves show the rounding; the second block is all zeros
    let mut x = vec![0f32; 64];
    x[..6].copy_from_slice(&[127.0, 0.5, -0.5, 1.5, -2.5, -127.0]);
    let bf16: Vec<u8> = x.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
    let (up, norm, sight) = ("model.language_model.layers.0.mlp.up_proj.weight", "model.language_model.norm.weight", "model.visual.blocks.0.mlp.weight");
    let head = serde_json::json!({
        up: {"dtype": "BF16", "shape": [2, 32], "data_offsets": [0, 128]},
        norm: {"dtype": "BF16", "shape": [64], "data_offsets": [128, 256]},
        sight: {"dtype": "BF16", "shape": [2, 32], "data_offsets": [256, 384]},
    }).to_string();
    let dir = std::env::temp_dir().join(format!("ferrix-test-q8-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.safetensors"), [&(head.len() as u64).to_le_bytes()[..], head.as_bytes(), &bf16.repeat(3)].concat()).unwrap();
    let mut w = crate::weights::Weights::open(&dir).unwrap();
    w.quantize().unwrap();
    let mut want = vec![0u8; 68];
    want[..8].copy_from_slice(&[0x00, 0x3c, 127, 1, 0xff, 2, 0xfd, 0x81]);
    assert_eq!((w.tensors[up].dtype, w.bytes(up).unwrap()), (Dtype::Q8_0, &want[..]));
    for other in [norm, sight] { assert_eq!((w.tensors[other].dtype, w.bytes(other).unwrap()), (Dtype::Bf16, &bf16[..])); }
    assert!(w.place(up).is_none() && w.place(norm).is_some());
    assert!(w.quantize().is_err(), "nothing is left to round");
    drop(w);
    std::fs::remove_dir_all(dir).unwrap();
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

/// GPU: a token at a time, with updates held behind the state, the DeltaNet kernels of decode give the outputs of `deltanet` for all tokens at once, and its
/// state on every 4th token, when none is held. The same for two rows whose states lack different numbers of updates.
#[test]
#[ignore = "needs a CUDA card"]
fn gpu_held_delta_updates_keep_the_bits() {
    use cudarc::driver::{DevicePtr, PushKernelArg};
    const T: usize = 12;
    let gpu = crate::gpu::Gpu::select().unwrap();
    let mut rnd = xorshift(0x9e3779b97f4a7c15);
    let mut run = |h: usize, hk: usize| -> crate::gpu::R {
        let s = &gpu.stream;
        let mut vals = |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| rnd() as i32 as f32 / i32::MAX as f32 * scale).collect() };
        let half = |v: Vec<f32>| s.clone_htod(&v.into_iter().map(f16_bits).collect::<Vec<u16>>());
        let (row, whole, out) = ((2 * hk + h) * 128, h * 128 * 128, h * 128);
        let (qkv, a, bt) = (half(vals(T * row, 1.0))?, half(vals(T * h, 4.0))?, half(vals(T * h, 4.0))?);
        let (a_log, dt, start) = (s.clone_htod(&vals(h, 1.0))?, s.clone_htod(&vals(h, 2.0))?, vals(whole, 1.0));
        let (hi, hki, ti, ld) = (h as i32, hk as i32, T as i32, 2 * h as i32);
        let live = || s.clone_htod(&[&start[..], &vec![0.0; h * DN_TAIL]].concat());
        let bits = |v: Vec<f32>| v[..whole].iter().map(|x| x.to_bits()).collect::<Vec<u32>>();

        let (mut st, mut y) = (live()?, s.alloc_zeros::<u16>(T * out)?);
        let all = gpu.func("deltanet")?;
        launch!(gpu, all, (h, 4), 32, 0; &qkv, &a, &bt, &a_log, &dt, &mut st, &mut y, &ti, &hi, &hki)?;
        let (want, want_state) = (s.clone_dtoh(&y)?, bits(s.clone_dtoh(&st)?));

        let (one, mut st, mut y) = (gpu.func("deltanet_1")?, live()?, s.alloc_zeros::<u16>(out)?);
        for t in 0..T {
            let (q, a, bt) = (qkv.slice(t * row..), a.slice(t * h..), bt.slice(t * h..));
            launch!(gpu, one, (h, 1), 128, 0; &q, &a, &bt, &a_log, &dt, &mut st, &mut y, &hi, &hki)?;
            assert!(s.clone_dtoh(&y)? == want[t * out..][..out], "{h} heads, token {t}: other bits");
        }
        assert!(bits(s.clone_dtoh(&st)?) == want_state, "{h} heads: other state");

        // slot 1 is one token ahead of slot 0; the rows take the slots in turn
        let (two, st, mut y) = (gpu.func("deltanet_s")?, [live()?, live()?], s.alloc_zeros::<u16>(2 * out)?);
        let ab: Vec<u16> = s.clone_dtoh(&a)?.chunks(h).zip(s.clone_dtoh(&bt)?.chunks(h)).flat_map(|(a, b)| [a, b].concat()).collect();
        let (x, tab) = (s.clone_dtoh(&qkv)?, s.clone_htod(&[st[0].device_ptr(s).0, st[1].device_ptr(s).0])?);
        let (abs, slot) = (s.clone_htod(&ab)?, s.clone_htod(&[1i32])?);
        launch!(gpu, two, (h, 1), 128, 0; &qkv, &abs, &a_log, &dt, &tab, &mut y, &slot, &hi, &hki, &ld)?;
        for t in 0..T - 1 {
            let slots = [t % 2, 1 - t % 2];
            let xs = s.clone_htod(&slots.map(|i| &x[(t + i) * row..][..row]).concat())?;
            let abs = s.clone_htod(&slots.map(|i| &ab[(t + i) * 2 * h..][..2 * h]).concat())?;
            let slot = s.clone_htod(&slots.map(|i| i as i32))?;
            launch!(gpu, two, (h, 2), 128, 0; &xs, &abs, &a_log, &dt, &tab, &mut y, &slot, &hi, &hki, &ld)?;
            let y = s.clone_dtoh(&y)?;
            for (r, i) in slots.into_iter().enumerate() { assert!(y[r * out..][..out] == want[(t + i) * out..][..out], "{h} heads, slot {i}, token {}: other bits", t + i); }
        }
        assert!(bits(s.clone_dtoh(&st[1])?) == want_state, "{h} heads, slot 1: other state");
        Ok(())
    };
    for (h, hk) in [(16, 16), (32, 16)] { run(h, hk).unwrap(); }
}

/// Random blocks of a quantized type for `values` weights, with scales of a size that weights have.
fn random_blocks(dtype: Dtype, values: usize, rnd: &mut dyn FnMut() -> u64) -> Vec<u8> {
    let size = dtype.block().1;
    let mut b: Vec<u8> = (0..dtype.bytes(values)).map(|_| rnd() as u8).collect();
    for b in b.chunks_exact_mut(size) {
        let (d, m) = ((0x1000 + (rnd() % 0x800) as u16).to_le_bytes(), (0x1400 + (rnd() % 0x800) as u16).to_le_bytes());
        if dtype == Dtype::Q6K { b[208..].copy_from_slice(&d); } else { b[..2].copy_from_slice(&d); }
        if matches!(dtype, Dtype::Q4K | Dtype::Q5K) { b[2..4].copy_from_slice(&m); }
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
            let src = gpu.upload_verified("blocks", &random_blocks(dtype, n * k, &mut rnd))?;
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
                let Some(f) = &fs[v.kernel(ti, k)] else { continue };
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
        for (n, k) in [(274, 2048), (130, 6144), (274, 1024), (144, 3584), (144, 2560)] { run(n, k, ti, dtype).unwrap(); }
    }
    for (n, k) in [(272, 1024), (144, 3584), (144, 2560)] { run(n, k, 3, Dtype::Q8_0).unwrap(); }
    // the `up` matrices of Qwen4's hyper-connections
    run(272, 256, 0, Dtype::Q4K).unwrap();
}

/// GPU: the planes that decode reads hold the values of the file, and the q_*, qt_* and q8_* kernels give the products of a sum in fp64. Each kernel gives the
/// same bits for any number of blocks, and on tensor cores for any number of requests.
#[test]
#[ignore = "needs a CUDA card"]
fn gpu_quantized_gemv_matches_fp64() {
    use cudarc::driver::PushKernelArg;
    let gpu = crate::gpu::Gpu::select().unwrap();
    let f = |n: &str| gpu.func(n).unwrap();
    let mut rnd = xorshift(0x9e3779b97f4a7c15);
    let run = |n: usize, k: usize, dtype: Dtype, rnd: &mut dyn FnMut() -> u64| -> crate::gpu::R {
        let blocks = n * k / 256;
        let b = random_blocks(dtype, n * k, rnd);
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

        const B: usize = 8;
        let x: Vec<u16> = (0..B * k).map(|_| f16_bits(rnd() as i32 as f32 / i32::MAX as f32)).collect();
        // y = x W^T and the sum of |w x|, which bounds the rounding error
        let sums = |w: &dyn Fn(usize) -> f64| -> Vec<(f64, f64)> {
            (0..B * n).map(|i| (0..k).map(|j| w(i % n * k + j) * f16_value(x[i / n * k + j])).fold((0.0, 0.0), |a, p| (a.0 + p, a.1 + p.abs()))).collect()
        };
        let (want, want_half) = (sums(&|i| w[i] as f64), sums(&|i| f16_value(h[i])));
        let dx = s.clone_htod(&x)?;
        let q8 = Q8_KERNELS.iter().find(|v| dtype == Dtype::Q8_0 && v.0 * 256 == k);
        let qt = QT_KERNELS.iter().find(|v| dtype != Dtype::Q8_0 && v.0 * 256 == k);
        for tc in [false, true] {
            if tc && (!gpu.tc_capable() || n % 16 != 0) || !tc && !matches!((dtype, k), (Dtype::Q4K | Dtype::Q5K | Dtype::Q6K, 2048 | 6144)) { continue; }
            let mut first: Option<Vec<Vec<u32>>> = None; // of all rows
            let q = |blocks: i32| Q_KERNELS.map(|(name, warps)| (name, warps, 1usize, blocks));
            let cases = if tc { [(8, 1), (8, 3), (8, 40), (5, 3), (1, 3), (1, 40)].map(|(rows, blocks)| ("tensor cores", 8, rows, blocks)).to_vec() } else { [q(1), q(3), q(40)].concat() };
            for (name, warps, rows, blocks) in cases {
                // the matrix twice and its fp16 copy, as in_qkv, in_z and in_ab share a launch
                let mut y = [s.alloc_zeros::<f32>(rows * n)?, s.alloc_zeros::<f32>(rows * n)?, s.alloc_zeros::<f32>(rows * n)?];
                let d = QDims { ty: [ty, ty, 1], n: [ni; 3], end: [blocks, blocks + 1, blocks * 2 + 1], f32: 1, first: 0 };
                let (mut act, zero, ri) = (s.alloc_zeros::<u16>(rows * n)?, 0u64, rows as i32);
                let swiglu = if tc { q8.is_some_and(|v| v.2) || dtype == Dtype::Q4K && qt.is_some_and(|v| v.2 > 0) } else { dtype == Dtype::Q4K && k == 2048 };
                let [y0, y1, y2] = &mut y;
                if tc {
                    let (g, gs, threads, gate, [smem, smem2]) = match (q8, qt) {
                        (Some((kc, warps, _)), _) => (f(&format!("q8_gemv_k{kc}")), swiglu.then(|| f(&format!("q8_swiglu_k{kc}"))), 32 * warps, 32 * warps, [0, 0]),
                        (_, Some(&(kc, warps, two))) => {
                            let smem = [qt_smem(kc, warps, false), qt_smem(kc, two, true)];
                            (gpu.func_smem(&format!("qt_gemv_k{kc}"), smem[0])?, if swiglu { Some(gpu.func_smem(&format!("qt_swiglu_k{kc}"), smem[1])?) } else { None }, 32 * warps, 32 * two, smem)
                        }
                        _ => panic!("no kernel for {k} columns"),
                    };
                    launch!(gpu, g, (blocks * 2 + 1, 1), threads, smem; &dx, &planes, &planes, &half, y0, y1, y2, &d, &ri)?;
                    let d = QDims { end: [blocks; 3], ..d };
                    if let Some(gs) = gs { launch!(gpu, gs, (blocks, 1), gate, smem2; &dx, &planes, &planes, &zero, &mut act, &zero, &zero, &d, &ri)?; }
                } else {
                    let (g, threads, smem) = if k == 2048 { (f(&format!("q_gemv_{name}")), 32 * warps, 0) } else { (f(&format!("q_gemv3_{name}")), 48 * warps, n * 12) };
                    let gs = f(&format!("q_swiglu_{name}"));
                    launch!(gpu, g, (blocks * 2 + 1, 1), threads, smem; &dx, &planes, &planes, &half, y0, y1, y2, &d)?;
                    if swiglu { launch!(gpu, gs, (blocks, 1), 32 * warps, 0; &dx, &planes, &planes, &zero, &mut act, &zero, &zero, &d)?; }
                }
                let what = format!("{dtype:?} {n}x{k} {name}, {rows} requests, {blocks} blocks");
                let y = y.iter().map(|y| Ok(s.clone_dtoh(y)?)).collect::<crate::gpu::R<Vec<Vec<f32>>>>()?;
                for (y, want) in [(&y[0], &want), (&y[1], &want), (&y[2], &want_half)] {
                    for (r, (y, w)) in y.iter().zip(want).enumerate() { assert!((*y as f64 - w.0).abs() <= 1e-6 * w.1, "{what}, value {r}: {y} for {}", w.0); }
                }
                let bits: Vec<Vec<u32>> = y.iter().map(|y| y.iter().map(|v| v.to_bits()).collect()).collect();
                let first = first.get_or_insert_with(|| bits.clone());
                assert!(first.iter().zip(&bits).all(|(a, b)| a[..b.len()] == b[..]), "{what}: other bits");
                if !swiglu { continue; }
                for (r, (&a, y)) in s.clone_dtoh(&act)?.iter().zip(&y[0]).enumerate() {
                    let v = f16_value(f16_bits(*y)) as f32;
                    assert_eq!(a, f16_bits(v / (1.0 + (-v).exp()) * v), "{what}: swiglu value {r}");
                }
            }
        }
        Ok(())
    };
    for dtype in [Dtype::Q4K, Dtype::Q5K, Dtype::Q6K] {
        for (n, k) in [(37, 2048), (21, 6144), (112, 2048), (64, 6144)] { run(n, k, dtype, &mut rnd).unwrap(); }
        for (kc, ..) in QT_KERNELS { if ![8, 24].contains(&kc) { run(48, kc * 256, dtype, &mut rnd).unwrap(); } }
    }
    for (kc, ..) in Q8_KERNELS { run(if kc == 4 { 112 } else { 48 }, kc * 256, Dtype::Q8_0, &mut rnd).unwrap(); }
}

// ---- tool calls ----
const TOOL_SET: &str = r#"[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"s":{"type":"string"},"t":{"type":"string"},"i":{"type":"integer"},"x":{"type":"number"},"b":{"type":"boolean"},"z":{"type":"null"},"o":{"type":"object"},"a":{"type":"array"},"m":{"anyOf":[{"type":"integer"},{"type":"null"}]},"u":{"type":["string","null"]}}}}},{"type":"function","function":{"name":"g"}}]"#;

fn dumped(v: &J) -> String {
    let mut s = String::new();
    v.dump(&mut s);
    s
}

/// The assistant turn the model's template writes for calls sent back over the API: what the model learned to write.
fn written(content: &str, calls: &[(&str, &str)]) -> String {
    let calls: Vec<_> = calls.iter().map(|(name, args)| serde_json::json!({"id": "call_1", "type": "function", "function": {"name": name, "arguments": args}})).collect();
    let body = format!(r#"{{"messages":[{{"role":"user","content":"go"}},{{"role":"assistant","content":{},"tool_calls":{}}},{{"role":"tool","tool_call_id":"call_1","content":"ok"}}],"tools":{TOOL_SET}}}"#,
        serde_json::json!(content), serde_json::Value::Array(calls));
    let crate::serve::Input::Chat { messages, tools, .. } = crate::serve::params(true, body.as_bytes(), "m").unwrap().input else { panic!("not a chat") };
    let out = Template { thinks_by_default: false, skips_other_arguments: false, qwen4: false }.render(&messages, &tools, None).unwrap();
    let turn = out.split_once("<|im_start|>user\ngo<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n").unwrap().1;
    turn.split_once("<|im_end|>\n<|im_start|>user\n<tool_response>\nok\n</tool_response>").unwrap().0.to_string()
}

#[test]
fn tool_calls_survive_the_template_and_the_parser() {
    let tools = msgs(TOOL_SET);
    let sets = [
        r#"{}"#, r#"{"s":""}"#, r#"{"s":"Paris"}"#, r#"{"s":"line one\nline two\n\nline four"}"#, r#"{"s":"ends in a newline\n"}"#, r#"{"s":"\nstarts with one"}"#,
        r#"{"s":"\n\n"}"#, r#"{"s":"  spaced  "}"#, r#"{"s":"héllo 日本語 🎉 \" \\ \t"}"#, r#"{"s":"a < b && c > d <b>"}"#, r#"{"s":"x</parameter>y","t":"</function>"}"#,
        r#"{"s":"<tool_call>\n<function=g>\n</function>\n</tool_call>"}"#, r#"{"s":"null","t":"true"}"#, r#"{"s":"None","t":"123"}"#, r#"{"s":"{\"k\": 1}"}"#,
        r#"{"i":0}"#, r#"{"i":-42}"#, r#"{"i":9007199254740993}"#, r#"{"x":1.5}"#, r#"{"x":-0.25}"#, r#"{"x":1e-7}"#, r#"{"x":3}"#, r#"{"x":1.0}"#,
        r#"{"b":true}"#, r#"{"b":false}"#, r#"{"z":null}"#, r#"{"m":null}"#, r#"{"m":7}"#, r#"{"u":null}"#, r#"{"u":"text"}"#,
        r#"{"o":{"k":{"n":[1,2,{"q":null}]},"é":"\n"}}"#, r#"{"o":{}}"#, r#"{"a":[]}"#, r#"{"a":[1,"two",true,null,[3.5]]}"#,
        r#"{"s":"first","i":2,"b":true,"a":[0],"t":"last"}"#, r#"{"not_declared":"5"}"#,
    ];
    for set in sets {
        let text = written("", &[("f", set)]);
        let (content, calls) = crate::tools::parse(&text, &tools);
        assert_eq!((content, calls.len()), ("", 1), "{set}: {text:?}");
        assert_eq!((calls[0].name.as_str(), dumped(&calls[0].args)), ("f", dumped(&J::parse(set).unwrap())), "{set}: {text:?}");
    }
    let text = written("Let me look.", &[("f", r#"{"s":"a","i":1}"#), ("g", "{}"), ("f", r#"{"b":false}"#)]);
    let (content, calls) = crate::tools::parse(&text, &tools);
    assert_eq!(content, "Let me look.");
    assert_eq!(calls.iter().map(|c| (c.name.as_str(), dumped(&c.args))).collect::<Vec<_>>(), [("f", r#"{"s": "a", "i": 1}"#.to_string()), ("g", "{}".to_string()), ("f", r#"{"b": false}"#.to_string())]);
}

#[test]
fn a_reply_that_is_not_a_well_formed_call_stays_text() {
    let tools = msgs(TOOL_SET);
    let good = "<tool_call>\n<function=f>\n<parameter=s>\nParis\n</parameter>\n</function>\n</tool_call>";
    for bad in [
        "", "plain text", "</tool_call>", "<tool_call>", "<tool_call>\n</tool_call>", "<function=f>\n</function>", "<tool_call>\n{\"name\": \"f\"}\n</tool_call>",
        "<tool_call>\n<function=>\n</function>\n</tool_call>", "<tool_call>\n<function=f\n</function>\n</tool_call>", "<tool_call>\n<function=f>\n</tool_call>",
        "<tool_call>\n<function=f>\n<parameter=s>\nParis\n</parameter>\n</function>\n", "<tool_call>\n<function=f>\n<parameter=s>\nParis\n",
        "<tool_call>\n<function=f>\n<parameter=s>\nParis\n</function>\n</tool_call>", "<tool_call>\n<function=f>\n<parameter=s>\n1\n<parameter=t>\n2\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=f>\nwords\n</function>\n</tool_call>", &format!("{good} That is all."), &format!("{good}\nand\n<tool_call>\n</tool_call>"),
    ] {
        assert_eq!(crate::tools::parse(bad, &tools), (bad, Vec::new()), "{bad:?}");
    }
    // forms the template does not write but that still say one thing; a value that is not of its type stays text
    for (text, args) in [
        ("<tool_call><function=f><parameter=s>Paris</parameter></function></tool_call>", r#"{"s": "Paris"}"#),
        ("<tool_call>\n<function=f>\n<parameter=s>\n</parameter>\n</function>\n</tool_call>\n\n", r#"{"s": ""}"#),
        ("<tool_call>\n<function=f>\n<parameter=i>\nfive\n</parameter>\n<parameter=x>\n1e999\n</parameter>\n<parameter=b>\nyes\n</parameter>\n</function>\n</tool_call>", r#"{"i": "five", "x": "1e999", "b": "yes"}"#),
        ("<tool_call>\n<function=f>\n<parameter=i>\n1.5\n</parameter>\n<parameter=o>\n[1]\n</parameter>\n<parameter=b>\ntrue\n</parameter>\n</function>\n</tool_call>", r#"{"i": "1.5", "o": "[1]", "b": true}"#),
        ("<tool_call>\n<function=f>\n<parameter=i>\n1\n</parameter>\n<parameter=i>\n2\n</parameter>\n</function>\n</tool_call>", r#"{"i": 2}"#),
        ("<tool_call>\n<function=unknown>\n<parameter=i>\n1\n</parameter>\n</function>\n</tool_call>", r#"{"i": "1"}"#),
    ] {
        let (content, calls) = crate::tools::parse(text, &tools);
        assert_eq!((content, calls.len()), ("", 1), "{text:?}");
        assert_eq!(dumped(&calls[0].args), args, "{text:?}");
    }
    // text that opens a call and does not finish it, in front of a whole one
    let (content, calls) = crate::tools::parse("I write <tool_call> blocks.\n\n<tool_call>\n<function=g>\n</function>\n</tool_call>", &tools);
    assert_eq!((content, calls.len()), ("I write <tool_call> blocks.", 1));
}

#[test]
fn a_streamed_reply_holds_back_what_could_be_a_call() {
    let tools = msgs(TOOL_SET);
    let good = "<tool_call>\n<function=f>\n<parameter=s>\né\n</parameter>\n</function>\n</tool_call>";
    let replies = [
        good.to_string(), format!("Sure.\n\n{good}"), format!("Two: {good}\n{good}"), format!("{good} no"), format!("é <tool_call> é\n\n{good}"),
        "a < b <tool_cal and <tool\n\n".into(), "<tool_call>\n<function=f>\n<parameter=s>\ncut off".into(), "ünï  <".into(), "  \n ".into(), String::new(),
    ];
    for reply in &replies {
        let (content, calls) = crate::tools::parse(reply, &tools);
        let cuts: Vec<usize> = (0..=reply.len()).filter(|&i| reply.is_char_boundary(i)).collect();
        // every split into three pieces, which holds every split into two; then one character at a time
        let mut splits: Vec<Vec<usize>> = cuts.iter().flat_map(|&a| cuts.iter().filter(move |&&b| b >= a).map(move |&b| vec![0, a, b, reply.len()])).collect();
        splits.push(cuts.clone());
        for split in splits {
            let mut hold = crate::tools::Hold::new(tools.clone(), usize::MAX);
            let mut sent = String::new();
            for w in split.windows(2) { sent += &hold.push(&reply[w[0]..w[1]]); }
            assert!(!sent.contains("<tool_call>") && content.starts_with(&sent), "{reply:?} split {split:?}: sent {sent:?} of {content:?}");
            let (rest, got) = hold.end();
            assert_eq!((sent + &rest, &got), (content.to_string(), &calls), "{reply:?} split {split:?}");
        }
    }
    let mut hold = crate::tools::Hold::new(tools, usize::MAX);
    assert_eq!((hold.push("Hi a < b"), hold.push(" x\n"), hold.push("<tool"), hold.push("s>")), ("Hi a < b".into(), " x".into(), "".into(), "\n<tools>".into()));
}

#[test]
fn tool_fields_are_honoured_or_named() {
    use crate::serve::{params, Input};
    let tool = r#"{"type":"function","function":{"name":"f","parameters":{"z":1,"a":2}}}"#;
    let ask = r#"{"role":"user","content":"u"}"#;
    let tools_of = |more: &str| match params(true, format!(r#"{{"messages":[{ask}]{more}}}"#).as_bytes(), "m").unwrap().input { Input::Chat { tools, .. } => tools, i => panic!("{i:?}") };
    for more in [format!(r#","tools":[{tool}]"#), format!(r#","tools":[{tool}],"tool_choice":"auto""#)] {
        assert_eq!(tools_of(&more).iter().map(dumped).collect::<Vec<_>>(), [r#"{"type": "function", "function": {"name": "f", "parameters": {"z": 1, "a": 2}}}"#], "key order is the request's");
    }
    for more in ["".to_string(), format!(r#","tools":[{tool}],"tool_choice":"none""#), r#","tool_choice":"auto""#.into(), r#","tools":null"#.into()] {
        assert!(tools_of(&more).is_empty(), "{more}");
    }
    for (more, named) in [
        (r#""tool_choice":"required""#.to_string(), "tool_choice"), (r#""tool_choice":{"type":"function","function":{"name":"f"}}"#.into(), "tool_choice"), (r#""tool_choice":"any""#.into(), "tool_choice"),
        (r#""tools":[]"#.into(), "tools"), (r#""tools":{}"#.into(), "tools"), (r#""tools":[1]"#.into(), "tools"), (r#""tools":[{"type":"function","function":{}}]"#.into(), "tools"),
        (r#""tools":[{"function":{"name":"f"}}]"#.into(), "tools"),
    ] {
        let e = params(true, format!(r#"{{"messages":[{ask}],{more}}}"#).as_bytes(), "m").unwrap_err();
        assert_eq!((e.status, e.param.as_deref()), (400, Some(named)), "{more}: {}", e.message);
    }
    assert_eq!(params(false, br#"{"prompt":"a","tools":[]}"#, "m").unwrap_err().param.as_deref(), Some("tools"));
    for message in [
        r#"{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":{}}}]}"#, r#"{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":"[1]"}}]}"#,
        r#"{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":"{"}}]}"#, r#"{"role":"assistant","tool_calls":[{"function":{"arguments":"{}"}}]}"#,
        r#"{"role":"assistant","tool_calls":[{"type":"custom","function":{"name":"f","arguments":"{}"}}]}"#, r#"{"role":"assistant","tool_calls":[1]}"#,
        r#"{"role":"assistant","tool_calls":"f"}"#, r#"{"role":"user","content":"u","tool_calls":[]}"#, r#"{"role":"user","content":"u","tool_call_id":"1"}"#,
    ] {
        let e = params(true, format!(r#"{{"messages":[{message}]}}"#).as_bytes(), "m").unwrap_err();
        assert_eq!((e.status, e.param.as_deref()), (400, Some("messages")), "{message}: {}", e.message);
    }
}

/// Every refusal in serve.rs goes out under its own code: a 403 once went out as 500, because `status_line` did not know it.
#[test]
fn every_refusal_has_its_status_line() {
    let source = include_str!("serve.rs");
    let codes: std::collections::BTreeSet<u16> = source.split("refusal(").skip(1).filter_map(|s| s.get(..3)?.parse().ok()).collect();
    assert!(codes.len() > 5 && codes.contains(&403), "{codes:?}");
    for c in codes { assert!(crate::serve::status_line(c).starts_with(&format!("{c} ")), "{c} goes out as {}", crate::serve::status_line(c)); }
}

#[test]
fn parallel_tool_calls_false_brings_one_call() {
    let tool = r#"{"type":"function","function":{"name":"f","parameters":{"properties":{"x":{"type":"string"}}}}}"#;
    let ask = |more: &str| crate::serve::params(true, format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"tools":[{tool}]{more}}}"#).as_bytes(), "m");
    let call = "<tool_call>\n<function=f>\n<parameter=x>\na\n</parameter>\n</function>\n</tool_call>";
    for (more, calls) in [("", 2), (r#","parallel_tool_calls":true"#, 2), (r#","parallel_tool_calls":false"#, 1)] {
        let crate::serve::Input::Chat { tools, most_calls, .. } = ask(more).unwrap().input else { panic!("not a chat") };
        let mut hold = crate::tools::Hold::new(tools, most_calls);
        assert_eq!(hold.push(&format!("{call}\n{call}")), "");
        let (text, got) = hold.end();
        assert_eq!((text.as_str(), got.len()), ("", calls), "{more}");
    }
    assert!(ask(r#","parallel_tool_calls":1"#).is_err());
}

/// The codebooks of ggml: that of its IQ2 types, and that of IQ3_XXS.
fn books() -> &'static [Vec<u16>; 2] {
    static ALL: std::sync::OnceLock<[Vec<u16>; 2]> = std::sync::OnceLock::new();
    ALL.get_or_init(|| [include_str!("../kernels/iq2.inc"), include_str!("../kernels/iq3.inc")].map(|t| t.lines().filter(|l| !l.starts_with("//")).flat_map(|l| l.split(',')).filter_map(|n| n.parse().ok()).collect()))
}

/// Value `i` of a tensor in one of ggml's types with blocks, as ggml's dequantize_row computes it.
fn ggml_weight(src: &[u8], i: usize, ty: Dtype) -> f64 {
    let (b, j) = (&src[i / 256 * ty.block().1..], i % 256);
    let half = |at: usize| f16_value(u16::from_le_bytes([b[at], b[at + 1]]));
    if ty == Dtype::Q6K {
        let (part, col) = (j / 128, j % 32);
        let low = b[part * 64 + j % 64] >> (j % 128 / 64 * 4) & 15;
        let high = b[128 + part * 32 + col] >> (j / 32 % 4 * 2) & 3;
        return half(208) * f64::from(b[192 + j / 16] as i8) * (f64::from(low | high << 4) - 32.0);
    }
    let (h, word) = (j / 32, |at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]));
    // seven signs of eight are in the file: the eighth makes the number of minuses even
    let signed = |v: u16, seven: u32, i: usize| f64::from(v) * if (if i < 7 { seven >> i & 1 } else { (seven & 127).count_ones() & 1 }) == 1 { -1.0 } else { 1.0 };
    let (book, scale) = (|from: usize, at: usize| [8, 25, 43][(books()[0][from + at] >> (j % 8 * 2) & 3) as usize], |at: usize| half(0) * (0.5 + f64::from(b[at + j / 32] >> (j / 16 % 2 * 4) & 15)) * 0.25);
    match ty {
        Dtype::Q8_0 => { let b = &src[i / 32 * 34..]; return f16_value(u16::from_le_bytes([b[0], b[1]])) * f64::from(b[2 + i % 32] as i8); }
        Dtype::Iq2Xxs => { let s = word(6 + h * 8); return half(0) * (0.5 + f64::from(s >> 28)) * 0.25 * signed(book(0, b[2 + h * 8 + j % 32 / 8].into()), s >> (j % 32 / 8 * 7), j % 8); }
        Dtype::Iq2Xs => { let v = word(2 + j / 8 * 2); return scale(66) * signed(book(256, (v & 511) as usize), v >> 9, j % 8); }
        Dtype::Iq2S => {
            let at = usize::from(b[2 + j / 8]) | usize::from(b[66 + h] >> (j / 8 % 4 * 2) & 3) << 8;
            return scale(74) * f64::from(book(768, at)) * if b[34 + j / 8] >> (j % 8) & 1 == 1 { -1.0 } else { 1.0 };
        }
        Dtype::Iq3Xxs => {
            let (s, v) = (word(66 + h * 4), books()[1][b[2 + j / 4] as usize] >> (j % 4 * 3) & 7);
            return half(0) * (0.5 + f64::from(s >> 28)) * 0.5 * signed([4, 12, 20, 28, 36, 44, 52, 62][v as usize], s >> (j % 32 / 8 * 7), j % 8);
        }
        _ => {}
    }
    let (row, col, five) = (j / 32, j % 32, ty == Dtype::Q5K);
    let low = b[if five { 48 } else { 16 } + row / 2 * 32 + col] >> (row % 2 * 4) & 15;
    let q = if five { low | (b[16 + col] >> row & 1) << 4 } else { low };
    let (s, m, h) = (&b[4..8], &b[8..12], &b[12..16]);
    let (sc, mn) = if row < 4 { (s[row] & 63, m[row] & 63) } else { ((h[row - 4] & 15) | (s[row - 4] >> 2 & 48), (h[row - 4] >> 4) | (m[row - 4] >> 2 & 48)) };
    half(0) * f64::from(sc) * f64::from(q) - half(2) * f64::from(mn)
}

/// An expert on the CPU: the packed matrix gives the product of the file's weights, and every arithmetic gives the same bits.
#[test]
fn expert_rows() {
    use crate::model::moe::{Ints, Math, Planes};
    let mut rnd = xorshift(0x9E37_79B9_7F4A_7C15);
    for (ty, n, k) in [(Dtype::Q4K, 24, 2048), (Dtype::Q5K, 24, 2048), (Dtype::Q4K, 64, 512), (Dtype::Q5K, 64, 512), (Dtype::Q6K, 64, 512), (Dtype::Q8_0, 24, 2048), (Dtype::Q8_0, 64, 512), (Dtype::Iq2Xxs, 24, 2048), (Dtype::Iq2Xxs, 64, 512),
        (Dtype::Iq2Xs, 24, 2048), (Dtype::Iq2Xs, 64, 512), (Dtype::Iq2S, 24, 2048), (Dtype::Iq2S, 64, 512), (Dtype::Iq3Xxs, 64, 512)] {
        let (p, file) = (Planes { ty, n, k }, random_blocks(ty, n * k, &mut rnd));
        let mut m = vec![0xAAu8; p.bytes()];
        p.pack(&file, &mut m);
        // all of about the same size; and with one far larger than the rest, a half of zeros, and one of the smallest numbers
        for uneven in [false, true] {
            let mut x: Vec<u16> = (0..k).map(|_| f16_bits((rnd() % 20_000) as f32 / 10_000.0 - 1.0)).collect();
            if uneven { x[300] = f16_bits(-900.0); x[..32].fill(0); x[128..160].fill(0x8003); }
            let sums = [Math::Plain, Math::best()].map(|math| {
                let (mut ints, mut y) = (Ints::default(), vec![0f32; n]);
                ints.set(math, &p, &x);
                math.rows(&p, &m, 0, &ints, &mut y);
                y
            });
            let largest: Vec<f64> = x.chunks_exact(32).map(|x| x.iter().map(|x| f16_value(*x).abs()).fold(0.0, f64::max)).collect();
            for r in 0..n {
                let terms: Vec<f64> = (0..k).map(|c| ggml_weight(&file, r * k + c, ty) * f16_value(x[c])).collect();
                let (exact, size, y) = (terms.iter().sum::<f64>(), terms.iter().map(|t| t.abs()).sum::<f64>(), sums[0][r]);
                // x is rounded to 2^-15 of the largest of its 32 columns at most
                let rounded: f64 = (0..k).map(|c| ggml_weight(&file, r * k + c, ty).abs() * largest[c / 32] / 32_768.0).sum();
                assert!((f64::from(y) - exact).abs() < rounded + size * 1e-6, "{ty:?} {n}x{k} row {r}: {y} instead of {exact}");
                assert_eq!(sums[1][r].to_bits(), y.to_bits(), "{ty:?} {n}x{k} row {r}: {:?} has other bits", Math::best());
            }
            // infinity and NaN stay visible in every row
            x[k - 1] = 0x7c00;
            for math in [Math::Plain, Math::best()] {
                let (mut ints, mut y) = (Ints::default(), vec![0f32; n]);
                ints.set(math, &p, &x);
                math.rows(&p, &m, 0, &ints, &mut y);
                assert!(y.iter().all(|y| y.is_nan()), "{ty:?} {n}x{k}: {math:?} hides an infinite value");
            }
        }
    }
}

/// All experts lie in RAM when it has room for them, or when nobody knows; else as many as the user allows or the free RAM holds, and never too few.
#[test]
fn expert_ram() {
    use crate::model::moe::frames_for;
    let (one, gib) = (73 << 20, 1 << 30);
    assert_eq!([Some(19 * gib), None, Some(12 * gib)].map(|free| frames_for(one, 256, 0, free).unwrap()), [256, 256, 140]);
    assert_eq!([8 * gib, 100 * gib].map(|asked| frames_for(one, 256, asked, Some(40 * gib)).unwrap()), [112, 256]);
    assert!(frames_for(one, 256, gib, Some(40 * gib)).unwrap_err().contains("at least 3504 MiB"));
    assert!(frames_for(one, 256, 0, Some(4 * gib)).is_err());
}

/// The threads for the experts run on cores of one socket that this process may use, one on each.
#[cfg(target_os = "linux")]
#[test]
fn expert_cpus() {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let list = status.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:")).unwrap().trim();
    let allowed: Vec<usize> = list.split(',').flat_map(|r| { let (a, b) = r.split_once('-').unwrap_or((r, r)); a.parse().unwrap()..=b.parse::<usize>().unwrap() }).collect();
    let id = |cpu: usize, what: &str| std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/{what}")).unwrap().trim().to_string();
    let team = crate::model::moe::team_cpus();
    assert!(!team.is_empty() && team.iter().all(|c| allowed.contains(c)), "team {team:?}, allowed {list}");
    assert!(team.iter().all(|&c| id(c, "physical_package_id") == id(team[0], "physical_package_id")), "team {team:?} is on more than one socket");
    let cores: std::collections::HashSet<String> = team.iter().map(|&c| id(c, "core_id")).collect();
    assert_eq!(cores.len(), team.len(), "team {team:?} has two threads on a core");
}

#[test]
fn room_on_a_node_is_free_memory_and_file_pages() {
    let text = "\nNode 1 MemTotal:       32968184 kB\nNode 1 MemFree:          100 kB\nNode 1 Active:   9 kB\nNode 1 Active(file):    20 kB\nNode 1 Inactive(file):  3 kB\n";
    assert_eq!(crate::model::moe::node_room(text), Some(123 * 1024));
    assert_eq!(crate::model::moe::node_room("Node 1 MemFree: 5 kB"), None);
}

/// The Kelvin sign is a K after NFC, which Qwen3.5's tokenizer applies and Qwen4's does not.
#[test]
fn only_qwen35_normalizes_text() {
    for (pre, want) in [("qwen35", &[0u32][..]), ("qwen4", &[1, 2, 3])] {
        let meta = [("model", serde_json::json!("gpt2")), ("pre", pre.into()), ("tokens", serde_json::json!(["K", "\u{e2}", "\u{126}", "\u{aa}"])), ("token_type", serde_json::json!([1, 1, 1, 1])), ("merges", serde_json::json!([]))];
        let t = crate::tok::Tok::from_gguf(&meta.into_iter().map(|(k, v)| (format!("tokenizer.ggml.{k}"), v)).collect()).unwrap();
        assert_eq!(t.encode("\u{212a}").unwrap(), want, "{pre}");
    }
}

#[test]
fn the_use_of_experts_is_kept() {
    use crate::model::moe::read_use;
    let path = std::env::temp_dir().join(format!("ferrix-use-{}", std::process::id()));
    for (text, want) in [("[[1,2,3],[0,5.5,0]]", Some(vec![1.0, 2.0, 3.0, 0.0, 5.5, 0.0])), ("[[1,2],[3,4]]", None), ("[[1,2,3]]", None), ("[[1,-2,3],[0,0,0]]", None), ("[[1,2", None)] {
        std::fs::write(&path, text).unwrap();
        assert_eq!(read_use(&path, 2, 3), want, "{text}");
    }
    std::fs::remove_file(&path).unwrap();
    assert_eq!(read_use(&path, 2, 3), None);
}

#[test]
fn what_a_request_asks_of_its_logits_is_read() {
    let p = |chat, body: &str| crate::serve::params(chat, body.as_bytes(), "m").unwrap();
    let a = p(false, r#"{"prompt":"a","n":3,"priority":-2,"logit_bias":{"7":-100,"9":1.5},"presence_penalty":0.5,"frequency_penalty":-1,"logprobs":2}"#);
    assert_eq!((a.n, a.priority, a.asks.bias, a.asks.presence, a.asks.frequency, a.asks.top), (3, -2, vec![(7, -100.0), (9, 1.5)], 0.5, -1.0, Some(2)));
    let ask = r#""messages":[{"role":"user","content":"u"}],"tools":[{"type":"function","function":{"name":"f"}}]"#;
    assert_eq!(p(true, &format!("{{{ask}}}")).asks.call, None);
    assert_eq!(p(true, &format!(r#"{{{ask},"tool_choice":"required"}}"#)).asks.call, Some(None));
    assert_eq!(p(true, &format!(r#"{{{ask},"tool_choice":{{"type":"function","function":{{"name":"f"}}}}}}"#)).asks.call, Some(Some("f".into())));
    let b = p(true, r#"{"messages":[],"logprobs":true,"thinking_token_budget":0,"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"z":1,"a":2}}}}"#).asks;
    assert_eq!((b.top, b.budget, b.json.as_ref().map(dumped).as_deref()), (Some(0), Some(0), Some(r#"{"z": 1, "a": 2}"#)), "keys stay in the order sent");
    assert!(p(true, r#"{"messages":[],"response_format":{"type":"text"}}"#).asks.json.is_none());
}

#[test]
fn the_queue_takes_the_lowest_priority_and_then_the_first() {
    use crate::serve::next_of;
    assert_eq!(next_of([5, 0, 9, 0].into_iter()), Some(1));
    assert_eq!(next_of([3, 3].into_iter()), Some(0));
    assert_eq!(next_of(std::iter::empty()), None);
}

#[test]
fn only_a_known_key_opens_the_server() {
    use crate::serve::{key_ok, read_request};
    let keys = ["alpha".to_string(), "beta2".to_string()];
    for (given, ok) in [(Some("alpha"), true), (Some("beta2"), true), (Some("alph"), false), (Some("alphaa"), false), (Some(""), false), (Some("ALPHA"), false), (None, false), (Some("alpha,beta2"), false)] {
        assert_eq!(key_ok(&keys, given), ok, "{given:?}");
    }
    assert!(key_ok(&[], None) && key_ok(&[], Some("x")));
    let key = |head: &str| read_request(&mut format!("GET / HTTP/1.1\r\n{head}\r\n\r\n").as_bytes(), std::time::Instant::now() + std::time::Duration::from_secs(5), false, || {}).unwrap().unwrap().key;
    assert_eq!((key("Authorization: Bearer abc"), key("authorization: bearer  abc "), key("X-Api-Key: abc")), (Some("abc".into()), Some("abc".into()), Some("abc".into())));
    assert_eq!((key("Authorization: Basic abc"), key("Accept: x")), (None, None));
}

#[test]
fn health_and_metrics_say_what_happened() {
    use std::sync::atomic::Ordering::Relaxed;
    let s = crate::stats::Stats::new();
    assert_eq!(s.health(), (false, "loading"));
    s.ready.store(true, Relaxed);
    assert_eq!(s.health(), (true, "ok"));
    for _ in 0..3 { s.end("error"); }
    assert_eq!(s.health(), (false, "failing"));
    s.end("stop");
    assert_eq!(s.health(), (true, "ok"));
    s.beat(0, 2);
    s.first.add(0.03);
    s.first.add(100.0);
    let text = s.text(4, 8);
    for line in ["ferrix_requests_running 2", "ferrix_requests_waiting 4", "ferrix_slots 8", "ferrix_requests_total{end=\"error\"} 3", "ferrix_first_token_seconds_bucket{le=\"0.025\"} 0",
        "ferrix_first_token_seconds_bucket{le=\"0.05\"} 1", "ferrix_first_token_seconds_bucket{le=\"60\"} 1", "ferrix_first_token_seconds_bucket{le=\"+Inf\"} 2", "ferrix_first_token_seconds_count 2", "ferrix_first_token_seconds_sum 100.03"] {
        assert!(text.lines().any(|l| l == line), "{line} is missing in\n{text}");
    }
}

/// Tokens of one byte each, 0 to 255, and 256 as the one that ends a reply.
fn letters() -> crate::rules::Grammars {
    let words = (0..256u32).map(|b| vec![b as u8]).chain([b"\xffend".to_vec()]).collect();
    crate::rules::Grammars::of(words, &[256]).unwrap()
}

/// Whether a grammar takes a whole reply.
fn takes(g: &crate::rules::Grammars, grammar: &str, reply: &str) -> bool {
    let mut m = g.start(grammar.into()).unwrap();
    reply.bytes().all(|b| m.compute_mask_or_eos().unwrap().is_allowed(b as u32) && m.consume_token(b as u32).is_ok()) && m.compute_mask_or_eos().unwrap().is_allowed(256)
}

#[test]
fn a_grammar_holds_json_and_calls_in_shape() {
    use crate::{json::J, rules::grammar};
    let g = letters();
    let schema = J::parse(r##"{"type":"object","properties":{"z":{"type":"integer"},"a":{"$ref":"#/$defs/x"}},"required":["z","a"],"additionalProperties":false,"$defs":{"x":{"enum":["u","v"]}}}"##).unwrap();
    let json = grammar("\n\n", Some(&schema), &[], true, "\n");
    for (reply, ok) in [(r#"{"z": 3, "a": "u"}"#, true), ("\n\n{\"z\":3,\"a\":\"v\"}", true), (r#"{"a": "u", "z": 3}"#, false), (r#"{"z": 3}"#, false), (r#"{"z": 3, "a": "w"}"#, false), ("Sure: {}", false),
        ("{\n\t\"z\": 3,\n\n    \"a\": \"u\"\n}", true), ("{\"z\":  3, \"a\": \"u\"}", false), ("{\n\n\n\"z\": 3, \"a\": \"u\"}", false)] {
        assert_eq!(takes(&g, &json, reply), ok, "{reply}");
    }
    let tool = J::parse(r#"{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"s":{"type":"string"},"n":{"type":"number"},"e":{"type":"string","enum":["a b","c"]}},"required":["s"]}}}"#).unwrap();
    let bare = J::parse(r#"{"type":"function","function":{"name":"g"}}"#).unwrap();
    let f = |inner: &str| format!("<tool_call>\n<function=f>\n{inner}</function>\n</tool_call>");
    let s = "<parameter=s>\nany </text>\nof <two> lines\n</parameter>\n";
    let n = "<parameter=n>\n1.5\n</parameter>\n";
    let empty = "<tool_call>\n<function=g>\n</function>\n</tool_call>";
    let calls = grammar("", None, &[&tool, &bare], true, "\n");
    for (reply, ok) in [(f(s), true), (f(&format!("{s}{n}")), true), (format!("{s}{empty}").replace(s, &format!("{}\n", f(s))), true), (empty.into(), true), (f(n), false), (f(&format!("{n}{s}")), false),
        (f(&format!("{s}<parameter=n>\nhi\n</parameter>\n")), false), (f(&format!("{s}<parameter=e>\na b\n</parameter>\n")), true), (f(&format!("{s}<parameter=e>\na\n</parameter>\n")), false), ("hello".into(), false)] {
        assert_eq!(takes(&g, &calls, &reply), ok, "{reply}");
    }
    let one = grammar("", None, &[&bare], false, "\n");
    assert!(takes(&g, &one, empty) && !takes(&g, &one, &format!("{empty}\n{empty}")));
    // what the grammar lets through is what the reader of calls reads
    let reply = f(&format!("{s}{n}"));
    let (text, found) = crate::tools::parse(&reply, std::slice::from_ref(&tool));
    assert_eq!((text, found.len(), dumped(&found[0].args).as_str()), ("", 1, r#"{"s": "any </text>\nof <two> lines", "n": 1.5}"#));
    assert!(g.start(grammar("", Some(&J::parse(r#"{"type":"nonsense"}"#).unwrap()), &[], true, "")).is_err());
}

#[test]
fn rules_follow_a_reply_and_the_guesses_in_front_of_it() {
    use crate::rules::Rules;
    let g = letters();
    let digits = || g.start("start: /[0-9]+/ \"x\"".into()).unwrap();
    let mut r = Rules::new(vec![256]);
    assert!(!r.any());
    r.keep_to(digits());
    // the first row, then those behind the guesses 1 and x; the last guess cannot come
    let allowed = |e: &crate::rules::Edits, c: char| e.allows(c as u32);
    let rows = r.rows(&['1' as u32, 'x' as u32, '5' as u32]);
    assert_eq!(rows.len(), 4);
    assert!(allowed(&rows[0], '7') && !allowed(&rows[0], 'x') && allowed(&rows[1], 'x') && !allowed(&rows[2], '5') && rows[2].allows(256));
    // looking ahead changed nothing
    assert!(!allowed(&r.rows(&[])[0], 'x'));
    for t in ['4' as u32, 'x' as u32] { r.took(t, None); }
    assert!(r.rows(&[])[0].allows(256) && r.failed.is_none());
    // thinking first: free, two tokens at most, then its end is written, and the grammar holds from there on
    let mut r = Rules::new(vec![256]);
    r.keep_to(digits());
    r.think(vec![10, 200], Some(2));
    assert!(r.any());
    let rows = r.rows(&['a' as u32, 'b' as u32, 10, 200, '3' as u32]);
    assert_eq!(rows.iter().map(|e| e.force).collect::<Vec<_>>(), [None, None, Some(10), Some(200), None, None]);
    assert!(rows[0].allows('q' as u32) && !allowed(&rows[4], 'x') && allowed(&rows[5], 'x'));
    for t in ['a' as u32, 200] { r.took(t, None); } // it ended by itself
    assert!(r.rows(&[])[0].force.is_none() && !allowed(&r.rows(&[])[0], 'x'));
    // the penalties count the reply and the guesses
    let mut r = Rules::new(vec![256]);
    (r.bias, r.presence, r.frequency) = (vec![(5, 2.0)], 0.5, 0.25);
    r.took(5, None);
    let rows = r.rows(&[5, 6]);
    assert_eq!(rows.iter().map(|e| (e.added(5), e.added(6))).collect::<Vec<_>>(), [(1.25, 0.0), (1.0, 0.0), (1.0, -0.75)]);
}

#[test]
fn the_other_two_apis_say_the_same_as_a_chat() {
    let chat = |f: fn(serde_json::Map<String, serde_json::Value>) -> Result<serde_json::Value, crate::serve::Refusal>, body: &str| f(serde_json::from_str(body).unwrap());
    let v = chat(crate::messages::to_chat, r#"{"model":"m","max_tokens":9,"system":[{"type":"text","text":"x-anthropic-billing-header: 1"},{"type":"text","text":"S","cache_control":{}}],"metadata":{},
        "messages":[{"role":"user","content":"hi"},{"role":"assistant","content":[{"type":"thinking","thinking":"T","signature":""},{"type":"text","text":"A"},{"type":"tool_use","id":"t1","name":"f","input":{"z":1,"a":2}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"R"}]},{"type":"text","text":"go on"}]}],
        "tools":[{"name":"f","description":"D","input_schema":{"type":"object"}}],"tool_choice":{"type":"any","disable_parallel_tool_use":true},"thinking":{"type":"enabled","budget_tokens":50},"stop_sequences":["x"]}"#).unwrap();
    assert_eq!(v, serde_json::json!({"model": "m", "max_tokens": 9, "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "A", "reasoning_content": "T", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "f", "arguments": "{\"z\":1,\"a\":2}"}}]},
        {"role": "tool", "tool_call_id": "t1", "content": "R"}, {"role": "user", "content": "go on"}], "stop": ["x"], "tools": [{"type": "function", "function": {"name": "f", "description": "D", "parameters": {"type": "object"}}}],
        "tool_choice": "required", "parallel_tool_calls": false, "enable_thinking": true, "thinking_token_budget": 50}));
    assert!(crate::serve::params(true, v.to_string().as_bytes(), "m").is_ok());
    // pictures: "AAAA" is three zero bytes
    let v = chat(crate::messages::to_chat, r#"{"model":"m","max_tokens":9,"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}}]},
        {"role":"assistant","content":[{"type":"tool_use","id":"t","name":"f","input":{}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":[{"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"AAAA"}}]}]}]}"#).unwrap();
    let url = |kind: &str| serde_json::json!({"type": "image_url", "image_url": {"url": format!("data:image/{kind};base64,AAAA")}});
    assert_eq!((&v["messages"][0]["content"], &v["messages"][2]["content"]), (&serde_json::json!([{"type": "text", "text": "a\nb"}, url("png")]), &serde_json::json!([url("jpeg")])));
    let p = crate::serve::params(true, v.to_string().as_bytes(), "m").unwrap();
    assert_eq!(p.pictures, [[0; 3], [0; 3]]);
    let v = chat(crate::responses::to_chat, r#"{"model":"m","input":[{"role":"user","content":[{"type":"input_text","text":"a"},{"type":"input_image","detail":"auto","image_url":"data:image/png;base64,AAAA"}]}]}"#).unwrap();
    assert_eq!(crate::serve::params(true, v.to_string().as_bytes(), "m").unwrap().pictures.len(), 1);
    for (body, named) in [(r#"{"messages":[{"role":"user","content":[{"type":"image"}]}]}"#, "messages"), (r#"{"messages":[],"mcp_servers":[]}"#, "mcp_servers"), (r#"{}"#, "messages"), (r#"{"messages":[],"tools":[{"type":"web_search_20250305","name":"w"}]}"#, "tools")] {
        assert_eq!(chat(crate::messages::to_chat, body).unwrap_err().param.as_deref(), Some(named), "{body}");
    }
    let v = chat(crate::responses::to_chat, r#"{"model":"m","instructions":"S","max_output_tokens":9,"store":false,"reasoning":{"effort":"high"},"include":["reasoning.encrypted_content"],
        "input":[{"role":"user","content":[{"type":"input_text","text":"hi"}]},{"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"T"}]},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"A"}]},
        {"type":"function_call","call_id":"c1","name":"f","arguments":"{}"},{"type":"function_call","call_id":"c2","name":"f","arguments":"{}"},{"type":"function_call_output","call_id":"c1","output":"R"},{"role":"developer","content":"D"}],
        "tools":[{"type":"function","name":"f","parameters":{"type":"object"},"strict":true}],"tool_choice":{"type":"function","name":"f"},"text":{"format":{"type":"json_object"},"verbosity":"low"}}"#).unwrap();
    let call = |id: &str| serde_json::json!({"id": id, "type": "function", "function": {"name": "f", "arguments": "{}"}});
    assert_eq!(v, serde_json::json!({"model": "m", "max_tokens": 9, "messages": [{"role": "system", "content": "S\n\nD"}, {"role": "user", "content": "hi"},
        {"role": "assistant", "reasoning_content": "T", "content": "A", "tool_calls": [call("c1"), call("c2")]}, {"role": "tool", "tool_call_id": "c1", "content": "R"}],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}], "tool_choice": {"type": "function", "function": {"name": "f"}}, "reasoning_effort": "high", "response_format": {"type": "json_object"}}));
    for (body, named) in [(r#"{"input":"a","previous_response_id":"r"}"#, "previous_response_id"), (r#"{"input":"a","background":true}"#, "background"), (r#"{"input":[{"type":"computer_call"}]}"#, "input"), (r#"{}"#, "input"), (r#"{"input":"a","tools":[{"type":"web_search"}]}"#, "tools")] {
        assert_eq!(chat(crate::responses::to_chat, body).unwrap_err().param.as_deref(), Some(named), "{body}");
    }
}

/// The events of a stream: name and data.
fn events(text: &str) -> Vec<(String, serde_json::Value)> {
    text.split("\n\n").filter(|e| !e.is_empty()).map(|e| { let (n, d) = e.split_once('\n').unwrap(); (n.strip_prefix("event: ").unwrap().into(), serde_json::from_str(d.strip_prefix("data: ").unwrap()).unwrap()) }).collect()
}

#[test]
fn a_reply_comes_as_blocks_and_as_items() {
    use crate::{chat::Part, json::J, serve::{Ev, Head, Reply}, tools::Call};
    let head = |stream| Head { id: 7, created: 1, model: "m".into(), prompt: 3, stream, usage: false, logs: false, n: 1 };
    let news = || vec![Ev::Text(Part::Thinking, "hm".into()), Ev::Text(Part::Answer, "a".into()), Ev::Text(Part::Answer, "b".into()), Ev::Call(Call { name: "f".into(), args: J::parse(r#"{"x": 1}"#).unwrap() }),
        Ev::Done { finish: "tool_calls", cached: 1, completion: 9, thinking: 2, stop: None }];
    let play = |r: &mut dyn Reply| { let mut s = r.open(); for ev in news() { s += &r.take(0, ev); } s + &r.close() };
    let mut m = crate::messages::Message::new(head(true));
    let all = events(&play(&mut m));
    assert_eq!(all.iter().map(|e| e.0.as_str()).collect::<Vec<_>>(), ["message_start", "ping", "content_block_start", "content_block_delta", "content_block_delta", "content_block_stop", "content_block_start", "content_block_delta", "content_block_delta", "content_block_stop",
        "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop"]);
    assert!(all.iter().all(|e| e.1["type"] == e.0.as_str()));
    assert_eq!(all.iter().filter_map(|e| e.1["index"].as_u64()).collect::<Vec<_>>(), [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2]);
    assert_eq!(all[0].1["message"]["content"], serde_json::json!([]));
    assert_eq!((&all[13].1["delta"]["stop_reason"], &all[13].1["usage"]), (&serde_json::json!("tool_use"), &serde_json::json!({"input_tokens": 2, "cache_read_input_tokens": 1, "cache_creation_input_tokens": 0, "output_tokens": 9})));
    let whole = m.body();
    assert_eq!(whole["content"], serde_json::json!([{"type": "thinking", "thinking": "hm", "signature": ""}, {"type": "text", "text": "ab"}, {"type": "tool_use", "id": "toolu_7_2", "name": "f", "input": {"x": 1}}]));
    let mut r = crate::responses::Response::new(head(true), b"{}");
    let all = events(&play(&mut r));
    assert_eq!(all.iter().map(|e| e.0.strip_prefix("response.").unwrap()).collect::<Vec<_>>(), ["created", "in_progress", "output_item.added", "content_part.added", "reasoning_text.delta", "reasoning_text.done", "content_part.done", "output_item.done",
        "output_item.added", "content_part.added", "output_text.delta", "output_text.delta", "output_text.done", "content_part.done", "output_item.done", "output_item.added", "function_call_arguments.delta", "function_call_arguments.done", "output_item.done", "completed"]);
    assert_eq!(all.iter().map(|e| e.1["sequence_number"].as_u64().unwrap()).collect::<Vec<_>>(), (0..all.len() as u64).collect::<Vec<_>>());
    let last = &all[19].1["response"];
    assert_eq!((last["status"].as_str(), last["output"][1]["content"][0]["text"].as_str(), last["output"][1]["status"].as_str(), last["output"][2]["arguments"].as_str()), (Some("completed"), Some("ab"), Some("completed"), Some(r#"{"x": 1}"#)));
    assert_eq!(last["usage"], serde_json::json!({"input_tokens": 3, "input_tokens_details": {"cached_tokens": 1}, "output_tokens": 9, "output_tokens_details": {"reasoning_tokens": 2}, "total_tokens": 12}));
}

#[test]
fn two_engines_share_the_requests() {
    use crate::{model::multi::shares, serve::Places};
    // an RTX 3060 beside an RTX 3050
    let first = 360.0 / 584.0;
    assert_eq!([2, 4, 8, 9, 12, 16, 24, 32].map(|n| shares(n, first)), [[1, 1], [2, 2], [5, 3], [8, 1], [8, 4], [8, 8], [16, 8], [24, 8]]);
    let (p, prompt) = (Places::new([8, 4]), vec![7; 600]);
    // the one with the larger part of its slots free, or the first; one that is full takes nothing
    assert!(p.mine(0, [0, 0], &prompt) && !p.mine(1, [0, 0], &prompt));
    assert!(p.mine(1, [3, 1], &prompt) && !p.mine(0, [3, 1], &prompt));
    assert!(p.mine(1, [8, 3], &prompt));
    // the next turn of a chat goes where the chat is, unless that one is full
    p.took(1, &prompt);
    let next = [prompt.clone(), vec![8; 50]].concat();
    assert!(p.mine(1, [0, 3], &next) && !p.mine(0, [0, 3], &next) && p.mine(0, [0, 4], &next));
    assert!(Places::default().mine(0, [5, 0], &prompt));
}

#[test]
fn vram_parts_add_up_to_what_the_card_holds() {
    let mib = |n: usize| n << 20;
    let marks = [("context", mib(300)), ("weights", mib(1800)), ("scratch freed", mib(1750))];
    assert_eq!(crate::model::mem_parts(&marks, 1750), [("context", 300), ("weights", 1500), ("scratch freed", -50)]);
    assert_eq!(crate::model::mem_parts(&marks, 1760).last(), Some(&("other", 10)));
}

#[test]
fn a_server_that_keeps_dying_is_not_started_again() {
    use crate::serve::too_often;
    let (start, mut died) = (std::time::Instant::now(), Vec::new());
    let at = |s| start + std::time::Duration::from_secs(s);
    assert!(!too_often(&mut died, at(0)) && !too_often(&mut died, at(100)) && !too_often(&mut died, at(130)));
    assert!(too_often(&mut died, at(140)));
}

#[test]
fn a_request_log_reads_back_and_a_replay_is_compared() {
    use crate::serve::{read_log, replayed};
    let log = concat!(
        "{\"start\":1,\"api\":1,\"ctx\":4096,\"seed\":null,\"body\":\"{}\"}\n",
        "{\"end\":1,\"choice\":0,\"finish\":\"stop\",\"ids\":[5,6]}\n",
        "{\"start\":1,\"api\":0,\"ctx\":4096,\"seed\":7,\"body\":\"{}\"}\n");
    let all = read_log(log).unwrap();
    assert_eq!((all.len(), all[0].ends.clone(), all[1].ends.len()), (2, vec![(0, "stop".to_string(), vec![5, 6])], 0));
    assert!(read_log("{\"end\":3,\"choice\":0,\"ids\":[]}").is_err() && read_log("half a li").is_err());
    assert_eq!(replayed("stop", &[5, 6], &[5, 6]), Ok(()));
    assert_eq!(replayed("stop", &[5, 6], &[5, 6, 7]), Err(2));
    assert_eq!(replayed("length", &[5, 6], &[5, 9]), Err(1));
    assert_eq!(replayed("cancelled", &[5, 6], &[5, 6, 7]), Ok(()));
}

#[test]
fn a_reply_that_repeats_itself_is_seen() {
    use crate::sample::looped;
    let round = |period: u32, n: u32| (0..n).map(|i| i % period).collect::<Vec<_>>();
    assert!(looped(&round(1, 256)) && looped(&round(64, 256)) && !looped(&round(1, 255)) && !looped(&round(65, 600)));
    // text first, then the same seven tokens
    let mut out: Vec<u32> = (1000..1300).collect();
    out.extend(round(7, 255));
    assert!(!looped(&out));
    out.push(255 % 7);
    assert!(looped(&out));
}

#[test]
fn decision_questions_and_their_odds() {
    use crate::decide::{odds, questions};
    let (p, mass) = odds(&[1.0, 3.0, 2.0, 3.0], &[1, 3]).unwrap();
    assert!((p[0] - 0.5).abs() < 1e-15 && p[0] + p[1] == 1.0 && mass > 0.6 && mass < 1.0, "{p:?} {mass}");
    assert_eq!(odds(&[0.0, f32::NEG_INFINITY], &[0, 1]).unwrap().0, [1.0, 0.0]);
    // answers far below the top still keep their own shares
    assert_eq!(odds(&[900.0, 0.0, 0.0], &[1, 2]).unwrap().0, [0.5, 0.5]);
    assert!(odds(&[f32::NAN, 1.0], &[1]).is_err() && odds(&[1.0], &[5]).is_err());
    let ask = |q: &str| questions(format!(r#"{{"evidence":"e","questions":[{q}]}}"#).as_bytes());
    let all = ask(r#"{"type":"choice","question":"q","choices":["x","y","z"]},{"type":"predicate","question":"p"}"#).ok().unwrap();
    assert_eq!((all[0].labels.join(""), all[1].labels.join(",")), ("ABC".to_string(), "Yes,No".to_string()));
    assert!(all[0].chat["messages"][1]["content"].as_str().unwrap().contains("B) y\n"));
    for bad in [r#"{"type":"choice","question":"q","choices":["x"]}"#, r#"{"type":"score","question":"q"}"#, r#"{"type":"predicate"}"#] {
        assert!(ask(bad).is_err(), "{bad}");
    }
    assert!(questions(br#"{"evidence":"e","questions":[],"stream":true}"#).is_err());
}

#[test]
fn a_control_vector_is_read_as_llama_cpp_reads_it() {
    use crate::model::steer::{layer_of_direction as layer, spec};
    use crate::weights::Dtype;
    assert_eq!((spec("v.gguf"), spec("v.gguf:-0.5"), spec("C:x.gguf"), spec("v.gguf:nan")), (("v.gguf", 1.0), ("v.gguf", -0.5), ("C:x.gguf", 1.0), ("v.gguf:nan", 1.0)));
    assert_eq!((layer("direction.1", Dtype::F32, &[8], 4, 8), layer("direction.4", Dtype::F32, &[8], 4, 8)), (Ok(1), Ok(4)));
    for (name, dtype, shape) in [("direction.0", Dtype::F32, [8]), ("direction.5", Dtype::F32, [8]), ("blk.0.x", Dtype::F32, [8]), ("direction.1", Dtype::F16, [8]), ("direction.1", Dtype::F32, [9])] {
        assert!(layer(name, dtype, &shape, 4, 8).is_err(), "{name} {dtype:?} {shape:?}");
    }
}
