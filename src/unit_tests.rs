//! Unit tests. `cargo test --release` runs the table checks (no GPU needed). The `#[ignore]` tests launch kernels and need a
//! CUDA card: `cargo test --release -- --ignored --test-threads=1`.
use crate::batch::{parse, Input, Request};
use crate::chat::{message, Conversation, Model, Part, Template};
use crate::gpu::{DUAL_VARIANTS, GEMV_VARIANTS, SCAN_VARIANTS, TC_VARIANTS};
use crate::json::J;
use crate::model::{resume_point, save_over, save_points, SAVED_STATES, call_cap, check_weights, chunk_end, m_bucket, pick_ctx, plan_calls, tc_ref_index, CallRec, CHUNK_STEP, ATTN_STATIC_SMEM, DEC_SPLIT_KEYS, FA_SMEM, TMAX, TMAX_CAP, SCAN_BUCKETS, TUNE_BUCKETS};
use crate::weights::{f16_bits, f16_value};
use crate::model::mtp::{Guess, Hits};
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
    let off = Template { thinks_by_default: false };
    let one = [message("user", "  hi\n\n")];
    let asked = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n";
    assert_eq!(off.render(&one, &[], None).unwrap(), format!("{asked}<think>\n\n</think>\n\n"));
    assert_eq!(off.render(&one, &[], Some(true)).unwrap(), format!("{asked}<think>\n"));
    assert_eq!(Template { thinks_by_default: true }.render(&one, &[], None).unwrap(), format!("{asked}<think>\n"));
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
    let t = Template { thinks_by_default: false };
    let tools = msgs(r#"[{"type":"function","function":{"name":"f","parameters":{"z":1,"a":"é"}}}]"#);
    let h = msgs(r#"[{"role":"user","content":"go"},{"role":"assistant","content":"","reasoning_content":"r","tool_calls":[{"function":{"name":"f","arguments":{"z":1.0,"a":true,"l":[1,"x"]}}},{"name":"g","arguments":{}}]},{"role":"tool","content":"one"},{"role":"tool","content":"two"}]"#);
    let out = t.render(&h, &tools, None).unwrap();
    assert!(out.starts_with("<|im_start|>system\n# Tools\n\n"));
    assert!(out.contains("<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"f\", \"parameters\": {\"z\": 1, \"a\": \"é\"}}}\n</tools>"), "key order is the request's");
    assert!(out.ends_with("<|im_start|>user\ngo<|im_end|>\n<|im_start|>assistant\n<think>\nr\n</think>\n\n<tool_call>\n<function=f>\n<parameter=z>\n1.0\n</parameter>\n<parameter=a>\nTrue\n</parameter>\n<parameter=l>\n[1, \"x\"]\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=g>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\none\n</tool_response>\n<tool_response>\ntwo\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"), "{out}");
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
    let model = Model::new(Template { thinks_by_default: false }, |t| Some(match t { "<|im_end|>" => 500, "<think>" => 501, _ => 502 }), 499).unwrap();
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
    let half = Conversation::new(&Model::new(Template { thinks_by_default: true }, |_| Some(0), 1).unwrap(), None);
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

/// mtp-probe's counting: cell pos guesses the token at pos + 2 (g1, second choice) and, fed g1, the one at pos + 3 (g2).
#[test]
fn mtp_hits_score_the_tokens_two_and_three_ahead() {
    let ids = [10u32, 11, 12, 13, 14];
    let g = |pos, g1, second, g2| Guess { pos, g1, second, g2 };
    let mut h = Hits::default();
    // both right; g1 wrong but the second choice right (g2 right alone); the last cell has no token at pos + 3; no token at pos + 2
    h.count(&ids, &[g(0, 12, 0, 13), g(1, 0, 13, 14), g(2, 14, 0, 14), g(3, 14, 14, 14)]);
    assert_eq!(h, Hits { n1: 3, g1: 2, second: 1, n2: 2, g2: 2, both: 1 });
}

/// What a slot does with one prompt after another, positions only; returns where it resumed.
fn session(saved: &mut [usize; SAVED_STATES], common: usize, len: usize) -> usize {
    let pos = resume_point(saved, common, len);
    for s in saved.iter_mut() { if *s > pos { *s = 0; } }
    for at in save_points(pos, common, len) {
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
    assert_eq!(save_points(0, 0, 127), Vec::<usize>::new());
    assert_eq!(save_points(0, 0, 128), [64]);
    assert_eq!(save_points(0, 1000, 2000), [896, 1920]);
    assert_eq!(save_points(1920, 2000, 2000), Vec::<usize>::new());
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
