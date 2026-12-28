mod batch;
mod chat;
mod disk;
#[macro_use]
mod gpu;
mod gguf;
mod graph;
mod json;
mod metrics;
mod model;
mod sample;
mod sched;
mod selftest;
mod serve;
mod tok;
mod tools;
#[cfg(test)]
mod unit_tests;
mod weights;

use gpu::R;
use model::{mtp::{Guess, Hits}, Engine};
use sample::Sampling;
use serde_json::{json, Value};
use std::{io::{IsTerminal, Write}, path::{Path, PathBuf}, time::Instant};

fn opt<'a>(a: &'a [String], k: &str) -> Option<&'a str> {
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).map(String::as_str)
}
fn has(a: &[String], k: &str) -> bool { a.iter().any(|x| x == k) }
/// The comma list of numbers after flag `k`, `d` when the flag is absent. A missing or unreadable value is an error, never the default.
fn nums<T: std::str::FromStr + Clone>(a: &[String], k: &str, d: &[T]) -> R<Vec<T>> {
    let Some(i) = a.iter().position(|x| x == k) else { return Ok(d.to_vec()) };
    a.get(i + 1).map_or("", String::as_str).split(',').map(|s| s.parse().map_err(|_| format!("{k}: '{s}' is not a number").into())).collect()
}
fn num<T: std::str::FromStr + Copy>(a: &[String], k: &str, d: T) -> R<T> {
    match nums(a, k, &[d])?[..] { [x] => Ok(x), _ => Err(format!("{k} takes one number, not a list").into()) }
}
/// `--ctx N` allocates a context of N tokens; `auto` or no flag takes the model's full context, or what fits in this card's memory (#31).
fn ctx_pin(a: &[String]) -> R<Option<usize>> {
    match opt(a, "--ctx") {
        None | Some("auto") => Ok(None),
        Some(v) => Ok(Some(v.parse().map_err(|_| format!("--ctx {v}: expected a number or auto"))?)),
    }
}
/// `--chunk N` pins the prefill chunk (a multiple of 64, at most TMAX_CAP); `auto` or no flag times it at load (issue #81).
fn chunk_pin(a: &[String]) -> R<Option<usize>> {
    match opt(a, "--chunk") {
        None | Some("auto") => Ok(None),
        Some(v) => Ok(Some(v.parse().map_err(|_| format!("--chunk {v}: expected a number or auto"))?)),
    }
}

/// `--expert-ram N`: GiB of RAM for the experts of a model that has them; `auto` or no flag takes all that they need, or what is free. Those that do not fit are
/// read from the file.
fn expert_ram_pin(a: &[String]) -> R {
    if let Some(v) = opt(a, "--expert-ram").filter(|v| *v != "auto") {
        let gib: f64 = v.parse().ok().filter(|g| (0.1..1e6).contains(g)).ok_or_else(|| format!("--expert-ram {v}: expected GiB or auto"))?;
        model::moe::RAM.store((gib * 1024.0) as usize, std::sync::atomic::Ordering::Relaxed);
    }
    Ok(())
}

/// `--slots N`: how many requests decode in one step (`serve`, `batch`); no flag is one.
fn slots_pin(a: &[String]) -> R<usize> {
    if !has(a, "--slots") { return Ok(1); }
    opt(a, "--slots").and_then(|v| v.parse().ok()).filter(|&n| n > 0).ok_or_else(|| "--slots: expected a number from 1".into())
}

/// `--think` / `--no-think`; neither takes the template's own default.
fn think_flag(a: &[String]) -> R<Option<bool>> {
    match (has(a, "--think"), has(a, "--no-think")) {
        (true, true) => Err("--think and --no-think exclude each other".into()),
        (true, false) => Ok(Some(true)),
        (false, true) => Ok(Some(false)),
        (false, false) => Ok(None),
    }
}

/// The slot of the one conversation a command holds.
const SLOT: usize = 0;

type ProfMap = std::collections::BTreeMap<&'static str, gpu::Agg>;

struct Run {
    out: Vec<u32>,
    /// prompt tokens taken from the slot instead of read
    reused: usize,
    prefill_ms: f64,
    /// host time to enqueue the prefill (launch cost) and time then blocked waiting for the GPU
    prefill_enq_ms: f64,
    /// GPU time from the first kernel of the phase to its last (one event pair per forward; unprofiled)
    prefill_span_ms: f64,
    decode_ms: Vec<f64>,
    decode_enq_ms: Vec<f64>,
    decode_span_ms: Vec<f64>,
    prof_prefill: Option<ProfMap>,
    prof_decode: Option<ProfMap>,
    prefill_launches: u64,
    decode_launches: u64,
}

/// Whether decoding goes on after `tok`: the caller still wants tokens, `tok` is no stop id, and neither limit is reached.
fn more(wanted: bool, tok: u32, stops: &[u32], made: usize, n: usize, pos: usize, max_ctx: usize) -> bool {
    wanted && !stops.contains(&tok) && made < n && pos < max_ctx
}

/// Generation: prefill the prompt (chunked), then decode one token at a time. Wall-clock timed per phase. With `session` the prefill takes what it can
/// from the slot's earlier prompts (Engine::prefill_session); without it the whole prompt is read from a zero state.
/// Greedy without `sampling`; with it the sampled token replaces the greedy one.
/// Ends at a token in `stops`, after `n` tokens, at the end of the context, or when `on_tok` returns false.
fn run(e: &mut Engine, slot: usize, session: bool, prompt: &[u32], n: usize, stops: &[u32], sampling: Option<&Sampling>, mut on_tok: impl FnMut(u32) -> bool) -> R<Run> {
    if !session { e.reset(slot)?; }
    let l0 = e.launches();
    let t0 = Instant::now();
    let ev = |e: &Engine| e.core.gpu.stream.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT));
    let span0 = ev(e)?;
    let reused = if session { e.prefill_session(slot, prompt)? } else { e.prefill(slot, prompt, None)?; 0 };
    if let Some(s) = sampling { e.sample(s, 0)?; }
    let mut pos = prompt.len();
    let span1 = ev(e)?;
    let prefill_enq_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut tok = e.read_token()?; // blocks until the GPU finishes: time to first token
    let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
    let prefill_span_ms = span0.elapsed_ms(&span1)? as f64;
    let prof_prefill = if e.core.prof.on.get() { Some(e.take_prof()?) } else { None };
    let l1 = e.launches();
    let mut out = vec![tok];
    let mut wanted = on_tok(tok);
    let (mut decode_ms, mut decode_enq_ms, mut decode_span_ms) = (Vec::new(), Vec::new(), Vec::new());
    while more(wanted, tok, stops, out.len(), n, pos, e.core.max_ctx) {
        let t = Instant::now();
        let (s0, ) = (ev(e)?, );
        e.forward_decode(slot, tok, pos)?;
        if let Some(s) = sampling { e.sample(s, out.len() as u64)?; }
        let s1 = ev(e)?;
        decode_enq_ms.push(t.elapsed().as_secs_f64() * 1e3);
        pos += 1;
        tok = e.read_token()?;
        decode_ms.push(t.elapsed().as_secs_f64() * 1e3);
        decode_span_ms.push(s0.elapsed_ms(&s1)? as f64);
        out.push(tok);
        wanted = on_tok(tok);
    }
    let l2 = e.launches();
    let prof_decode = if e.core.prof.on.get() { Some(e.take_prof()?) } else { None };
    Ok(Run { out, reused, prefill_ms, prefill_enq_ms, prefill_span_ms, decode_ms, decode_enq_ms, decode_span_ms, prof_prefill, prof_decode, prefill_launches: l1 - l0, decode_launches: l2 - l1 })
}

fn read_f32(path: &str) -> R<Vec<f32>> {
    Ok(std::fs::read(path)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) { d += ((x - y) as f64).powi(2); n += (*y as f64).powi(2); }
    (d / n.max(1e-30)).sqrt()
}
fn max_abs(a: &[f32], b: &[f32]) -> f64 { a.iter().zip(b).map(|(x, y)| (x - y).abs() as f64).fold(0.0, f64::max) }
fn cos_sim(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) { d += (*x as f64) * (*y as f64); na += (*x as f64).powi(2); nb += (*y as f64).powi(2); }
    d / (na.sqrt() * nb.sqrt()).max(1e-30)
}
fn top1(a: &[f32]) -> usize { a.iter().enumerate().fold((0, f32::MIN), |m, (i, &v)| if v > m.1 { (i, v) } else { m }).0 }
fn topk(a: &[f32], k: usize) -> Vec<usize> {
    let mut i: Vec<usize> = (0..a.len()).collect();
    i.sort_by(|&x, &y| a[y].partial_cmp(&a[x]).unwrap().then(x.cmp(&y)));
    i.truncate(k);
    i
}

/// KL(p ‖ q) in nats between the next-token distributions of two logit rows, in fp64.
fn kl(p: &[f32], q: &[f32]) -> f64 {
    let log_softmax = |v: &[f32]| {
        let m = v.iter().fold(f32::MIN, |m, &x| m.max(x)) as f64;
        let z = v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
        v.iter().map(|&x| x as f64 - m - z).collect::<Vec<f64>>()
    };
    log_softmax(p).iter().zip(log_softmax(q)).map(|(a, b)| a.exp() * (a - b)).sum()
}

/// Teacher forcing: every token fed in is HF fp32's greedy token, so a near-tie cannot split the two sequences. Scores the next-token
/// distribution against HF fp32 at each position from the last prompt token on, and HF bf16's the same way as the floor.
/// `first` is the logits after the prefill of the `t` prompt tokens. None when the references have no `logits_forced.bin`.
fn forced_scores(e: &mut Engine, refd: &str, t: usize, g32: &[u32], first: &[f32]) -> R<Option<Value>> {
    let path = |d: &str| format!("{refd}/{d}/logits_forced.bin");
    if !std::path::Path::new(&path("fp32")).exists() { return Ok(None); }
    let (r32, rbf) = (read_f32(&path("fp32"))?, read_f32(&path("bf16"))?);
    let v = first.len();
    let n = r32.len() / v;
    if n == 0 || n > g32.len() + 1 || r32.len() != n * v || rbf.len() != r32.len() {
        return Err(format!("{refd}: logits_forced.bin does not hold 1 to {} rows of {v} logits for both dtypes", g32.len() + 1).into());
    }
    let (mut ours, mut floor) = (Vec::new(), Vec::new());
    for (j, (p, b)) in r32.chunks_exact(v).zip(rbf.chunks_exact(v)).enumerate() {
        let lg = if j == 0 { first.to_vec() } else {
            e.forward_decode(SLOT, g32[j - 1], t + j - 1)?;
            e.read_logits()?
        };
        ours.push((kl(p, &lg), top1(p) == top1(&lg)));
        floor.push((kl(p, b), top1(p) == top1(b)));
    }
    let sum = |x: &[(f64, bool)]| json!({"kl": x.iter().map(|s| s.0).sum::<f64>() / n as f64, "kl_max": x.iter().map(|s| s.0).fold(0.0, f64::max), "top1": x.iter().filter(|s| s.1).count()});
    Ok(Some(json!({"positions": n, "ours_vs_fp32": sum(&ours), "hfbf16_vs_fp32": sum(&floor)})))
}

/// verify <model> <ref_dir> [--slots N]: per-layer hidden state error and final logits vs HF (fp32 truth + bf16 baseline), those logits again with the last
/// token run by the decode kernels (which are others for a quantized model with more than one slot), teacher-forced KL, plus greedy tokens.
fn verify(a: &[String]) -> R {
    let (dir, refd) = (PathBuf::from(&a[1]), a[2].clone());
    let label = opt(a, "--label").unwrap_or("verify");
    let ids: Vec<u32> = serde_json::from_slice(&std::fs::read(format!("{refd}/ids.json"))?)?;
    let t = ids.len();
    let mut e = Engine::load_slots(&dir, Some(t + 64), chunk_pin(a)?, slots_pin(a)?)?;
    let hd = e.core.cfg.width();
    e.reset(SLOT)?;
    let mut cap = Vec::new();
    // references of long prompts have no hidden states
    if t <= e.core.tmax && Path::new(&format!("{refd}/fp32/hidden_1.bin")).exists() {
        e.forward(SLOT, &ids, 0, true, Some(&mut cap))?;
    } else {
        // as a prompt is read: chunk boundaries where it is longer than one chunk; no per-layer capture
        e.prefill(SLOT, &ids, None)?;
    }
    let mut layers = Vec::new();
    println!("{:<6} {:>14} {:>14} {:>14}", "layer", "ours_vs_fp32", "hfbf16_vs_fp32", "ours_vs_hfbf16");
    // reference hidden_i (i>=1) is the output of layer i-1; the last one (24) is post final norm, so skip it here
    for l in 0..cap.len().saturating_sub(1) {
        let ours: &[f32] = &cap[l];
        let r32 = read_f32(&format!("{refd}/fp32/hidden_{}.bin", l + 1))?;
        let rbf = read_f32(&format!("{refd}/bf16/hidden_{}.bin", l + 1))?;
        assert_eq!(ours.len(), t * hd);
        let (o32, b32, ob) = (rel_l2(&ours, &r32), rel_l2(&rbf, &r32), rel_l2(&ours, &rbf));
        println!("{l:<6} {o32:>14.5} {b32:>14.5} {ob:>14.5}");
        layers.push(json!({"layer": l, "ours_vs_fp32_rel_l2": o32, "hfbf16_vs_fp32_rel_l2": b32, "ours_vs_hfbf16_rel_l2": ob,
                           "ours_vs_fp32_max_abs": max_abs(&ours, &r32), "hfbf16_vs_fp32_max_abs": max_abs(&rbf, &r32)}));
    }
    let lg = e.read_logits()?;
    let (l32, lbf) = (read_f32(&format!("{refd}/fp32/logits_last.bin"))?, read_f32(&format!("{refd}/bf16/logits_last.bin"))?);
    let lj = json!({
        "ours_vs_fp32": {"rel_l2": rel_l2(&lg, &l32), "max_abs": max_abs(&lg, &l32), "cos": cos_sim(&lg, &l32), "top1_match": top1(&lg) == top1(&l32), "top5_ours": topk(&lg, 5), "top5_ref": topk(&l32, 5)},
        "ours_vs_hfbf16": {"rel_l2": rel_l2(&lg, &lbf), "max_abs": max_abs(&lg, &lbf), "cos": cos_sim(&lg, &lbf), "top1_match": top1(&lg) == top1(&lbf)},
        "hfbf16_vs_fp32": {"rel_l2": rel_l2(&lbf, &l32), "max_abs": max_abs(&lbf, &l32), "cos": cos_sim(&lbf, &l32), "top1_match": top1(&lbf) == top1(&l32)},
    });
    println!("logits: {lj}");
    let eos = e.core.cfg.eos.clone();
    let gref = |n: &str| -> R<Vec<u32>> { Ok(serde_json::from_slice(&std::fs::read(format!("{refd}/{n}/greedy.json"))?)?) };
    let (g32, gbf) = (gref("fp32")?, gref("bf16")?);
    // a line of its own: eval/suite.sh and the runner compare the `logits:` line between builds
    let forced = forced_scores(&mut e, &refd, t, &g32, &lg)?;
    if let Some(f) = &forced { println!("forced: {f}"); }
    e.reset(SLOT)?;
    e.prefill(SLOT, &ids[..t - 1], None)?;
    e.forward_decode(SLOT, ids[t - 1], t - 1)?;
    let decoded = rel_l2(&e.read_logits()?, &l32);
    println!("decoded: the last token by the decode kernels: rel_l2 to fp32 {decoded:.6}, by the prefill kernels {:.6}", rel_l2(&lg, &l32));
    let g = run(&mut e, SLOT, false, &ids, 32, &eos, None, |_| true)?;
    let common = |x: &[u32], y: &[u32]| x.iter().zip(y).take_while(|(p, q)| p == q).count();
    println!("greedy ours   : {:?}\ngreedy hf fp32: {g32:?}\ngreedy hf bf16: {gbf:?}", g.out);
    let mut row = metrics::header(label, "verify", &e.core.gpu.info, &e.core.gpu.module_kind);
    row["prompt_ids"] = json!(ids);
    row["layers"] = Value::Array(layers);
    row["logits"] = lj;
    if let Some(f) = forced { row["forced"] = f; }
    row["decoded_rel_l2"] = json!(decoded);
    row["greedy"] = json!({"ours": g.out, "hf_fp32": g32, "hf_bf16": gbf,
        "match_prefix_vs_fp32": common(&g.out, &g32), "match_prefix_vs_bf16": common(&g.out, &gbf), "compared": g.out.len().min(g32.len())});
    metrics::append("results/accuracy.jsonl", &row)?;
    Ok(())
}

/// The one-line speed summary of a run.
fn stats(prompt: usize, r: &Run, ctx: usize) -> String {
    let reused = if r.reused > 0 { format!(", {} reused", r.reused) } else { String::new() };
    format!("prompt {} tok{reused} | prefill {:.1} ms ({:.0} tok/s) | decode {} tok, {:.2} ms/tok ({:.1} tok/s) | context {} tok", prompt, r.prefill_ms, (prompt - r.reused) as f64 / r.prefill_ms * 1e3, r.decode_ms.len(), r.decode_ms.iter().sum::<f64>() / r.decode_ms.len().max(1) as f64, 1e3 * r.decode_ms.len() as f64 / r.decode_ms.iter().sum::<f64>().max(1e-9), ctx)
}

/// The settings of a sampled run on stderr, with the seed, so that it can be repeated.
fn announce(sampling: Option<&Sampling>) {
    if let Some(s) = sampling { eprintln!("ferrix: sampling temperature {} top-k {} top-p {} min-p {} seed {}", s.temperature, s.top_k, s.top_p, s.min_p, s.seed); }
}

fn generate(a: &[String]) -> R {
    let dir = PathBuf::from(&a[1]);
    // before the model loads: a setting that cannot be honoured stops the run at once
    let sampling = Sampling::parse(a)?;
    let tk = tok::Tok::load(&dir)?;
    // --prompt-file: Linux passes at most 128 KB in one argument (about 32K tokens), less than a full context
    let text = match opt(a, "--prompt-file") {
        Some(f) => std::fs::read_to_string(f)?,
        None => opt(a, "--prompt").ok_or("--prompt or --prompt-file required")?.to_string(),
    };
    if has(a, "--chat") {
        return generate_chat(a, &dir, &tk, &text, sampling.as_ref());
    }
    if ["--system", "--think", "--no-think"].iter().any(|f| has(a, f)) {
        return Err("--system, --think and --no-think need --chat".into());
    }
    let ids = tk.encode(&text)?;
    let n = num(a, "-n", 64usize)?;
    let mut e = Engine::load(&dir, ctx_pin(a)?, chunk_pin(a)?)?;
    if has(a, "--profile") { e.profile(true); }
    announce(sampling.as_ref());
    let mut all = ids.clone();
    let mut printed = String::new();
    let tk2 = &tk;
    let eos = e.core.cfg.eos.clone();
    let r = run(&mut e, SLOT, false, &ids, n, &eos, sampling.as_ref(), |t| {
        all.push(t);
        if let Ok(s) = tk2.decode(&all[ids.len()..]) {
            if !s.ends_with('\u{FFFD}') && s.len() >= printed.len() {
                print!("{}", &s[printed.len()..]);
                let _ = std::io::stdout().flush();
                printed = s;
            }
        }
        true
    })?;
    println!("\n---\n{}", stats(ids.len(), &r, e.core.max_ctx));
    profile_table(a, &mut e)
}

fn profile_table(a: &[String], e: &mut Engine) -> R {
    if has(a, "--profile") {
        let (tbl, total) = metrics::prof_table(&e.take_prof()?, &e.core.gpu.info);
        metrics::print_prof(&tbl);
        println!("sum of kernel gpu time: {total:.2} ms (profiling adds host overhead; wall numbers above are inflated)");
    }
    Ok(())
}

/// `generate --chat`: the prompt is one user message, the answer goes to stdout, thinking and speed to stderr.
fn generate_chat(a: &[String], dir: &std::path::Path, tk: &tok::Tok, text: &str, sampling: Option<&Sampling>) -> R {
    let template = chat::Template::load(dir)?;
    let think = think_flag(a)?;
    let n = num(a, "-n", 64usize)?;
    let mut e = Engine::load(dir, ctx_pin(a)?, chunk_pin(a)?)?;
    if has(a, "--profile") { e.profile(true); }
    let model = chat::Model::new(template, |t| tk.id(t), &e.core.cfg.eos)?;
    let mut conv = chat::Conversation::new(&model, think);
    conv.messages.extend(opt(a, "--system").map(|s| chat::message("system", s)));
    conv.messages.push(chat::message("user", text));
    let ids = tk.encode(&conv.prompt(&model)?)?;
    announce(sampling);
    let r = turn(&mut e, tk, &mut conv, false, &ids, n, sampling)?;
    eprintln!("{}", stats(ids.len(), &r, e.core.max_ctx));
    profile_table(a, &mut e)
}

/// `-n` for the chat commands: absent is None, anything but a positive number is refused.
fn count(a: &[String], k: &str) -> R<Option<usize>> {
    if !has(a, k) { return Ok(None); }
    let v = opt(a, k).unwrap_or("");
    Ok(Some(v.parse().ok().filter(|&n| n > 0).ok_or_else(|| format!("{k} {v}: expected a positive number"))?))
}

/// chat <model>: one conversation on a terminal or through a pipe, with the model loaded once. Answers go to stdout; the `> ` prompt,
/// thinking and speed go to stderr. `/clear` forgets the history; `/exit` or the end of input ends.
fn chat_cmd(a: &[String]) -> R {
    let dir = PathBuf::from(&a[1]);
    let tk = tok::Tok::load(&dir)?;
    let template = chat::Template::load(&dir)?;
    let think = think_flag(a)?;
    let n = count(a, "-n")?.unwrap_or(usize::MAX); // no -n: a reply ends by itself or with the context
    let sampling = Sampling::parse(a)?;
    announce(sampling.as_ref());
    let mut e = Engine::load(&dir, ctx_pin(a)?, chunk_pin(a)?)?;
    let model = chat::Model::new(template, |t| tk.id(t), &e.core.cfg.eos)?;
    let fresh = || {
        let mut c = chat::Conversation::new(&model, think);
        c.messages.extend(opt(a, "--system").map(|s| chat::message("system", s)));
        c
    };
    let mut conv = fresh();
    let terminal = std::io::stdin().is_terminal();
    let mut line = String::new();
    loop {
        if terminal { eprint!("> "); }
        line.clear();
        if std::io::stdin().read_line(&mut line)? == 0 { return Ok(()); }
        match line.trim_end_matches(['\r', '\n']) {
            "/exit" => return Ok(()),
            "/clear" => conv = fresh(),
            "" => {}
            text => {
                conv.messages.push(chat::message("user", text));
                let ids = match conv.prompt(&model) {
                    Ok(prompt) => tk.encode(&prompt)?,
                    Err(error) => {
                        conv.messages.pop();
                        eprintln!("{error}");
                        continue;
                    }
                };
                if ids.len() > e.core.max_ctx {
                    conv.messages.pop();
                    eprintln!("context full: {} tokens, room for {}; use /clear", ids.len(), e.core.max_ctx);
                    continue;
                }
                let r = turn(&mut e, &tk, &mut conv, true, &ids, n, sampling.as_ref())?;
                eprintln!("{}", stats(ids.len(), &r, e.core.max_ctx));
            }
        }
    }
}

/// One assistant turn on the terminal.
fn turn(e: &mut Engine, tk: &tok::Tok, conv: &mut chat::Conversation, session: bool, ids: &[u32], n: usize, sampling: Option<&Sampling>) -> R<Run> {
    let decode = |ids: &[u32]| tk.decode(ids).unwrap_or_default();
    conv.begin();
    let mut thinking = false; // an unfinished line of thinking is on stderr
    let mut show = |(part, s): (chat::Part, String)| match part {
        chat::Part::Thinking => {
            if !std::mem::replace(&mut thinking, true) { eprintln!("thinking:"); }
            eprint!("{s}");
        }
        chat::Part::Answer => {
            if std::mem::take(&mut thinking) { eprintln!(); }
            print!("{s}");
            let _ = std::io::stdout().flush();
        }
    };
    let stops = conv.stops.clone();
    let r = run(e, SLOT, session, ids, n, &stops, sampling, |t| {
        if let Some(piece) = conv.push(t, &decode) { show(piece); }
        true
    })?;
    conv.end(&decode).into_iter().for_each(&mut show);
    if thinking { eprintln!(); }
    println!();
    Ok(r)
}

/// render <model> <cases.jsonl>: the chat prompt and token ids of each `{"messages", "tools"?, "enable_thinking"?}` line, one JSON
/// line each, without a GPU. `eval/checks/chat.sh` compares them with Hugging Face `apply_chat_template`.
fn render(a: &[String]) -> R {
    let dir = PathBuf::from(&a[1]);
    let tk = tok::Tok::load(&dir)?;
    let template = chat::Template::load(&dir)?;
    for job in batch::parse(&std::fs::read(&a[2])?) {
        let batch::Input::Chat { messages, tools, think } = job.request?.input else { return Err("render takes messages".into()) };
        println!("{}", match template.render(&messages, &tools, think) {
            Ok(text) => json!({"ids": tk.encode(&text)?, "text": text}),
            Err(error) => json!({"error": error}),
        });
    }
    Ok(())
}

/// batch <model> --input F --output F [--slots N]: one request per JSONL line, one result per line in the same order, with the model loaded once.
/// A line that fails gives an error line and the job goes on. With --slots, N of them run at once; each gets what it gets alone.
fn batch_cmd(a: &[String]) -> R {
    let dir = PathBuf::from(&a[1]);
    let input = opt(a, "--input").ok_or("--input required")?;
    let output = opt(a, "--output").ok_or("--output required")?;
    let jobs = batch::parse(&std::fs::read(input)?);
    if std::fs::canonicalize(output).is_ok_and(|o| std::fs::canonicalize(input).is_ok_and(|i| i == o)) {
        return Err("--output would overwrite --input".into());
    }
    let n = count(a, "-n")?.unwrap_or(64);
    let think = think_flag(a)?;
    let sampling = Sampling::parse(a)?;
    announce(sampling.as_ref());
    let slots = slots_pin(a)?;
    let tk = tok::Tok::load(&dir)?;
    let template = chat::Template::load(&dir); // an unknown template fails only the lines that need it
    let mut e = Engine::load_slots(&dir, ctx_pin(a)?, chunk_pin(a)?, slots)?;
    let eos = e.core.cfg.eos.clone();
    let model = template.and_then(|t| chat::Model::new(t, |t| tk.id(t), &eos));
    let mut out = std::fs::File::create(output)?;
    // requests in, results out by position
    let total = jobs.len();
    let failed = |line: usize, error: String| {
        eprintln!("line {line}: {error}");
        json!({"error": error, "line": line})
    };
    if slots == 1 {
        for (i, job) in jobs.into_iter().enumerate() {
            let mut row = match job.request.and_then(|r| answer(&mut e, &tk, &model, r, n, think, sampling.as_ref()).map_err(|e| e.to_string())) {
                Ok(row) => row,
                Err(error) => {
                    e.forget(SLOT);
                    failed(job.line, error)
                }
            };
            row["custom_id"] = job.id;
            writeln!(out, "{row}")?;
            eprintln!("{}/{total} done", i + 1);
        }
        return Ok(());
    }
    // a row waits here until every one before it is written
    let mut rows: Vec<Option<Value>> = vec![None; total];
    let mut ids: Vec<Value> = jobs.iter().map(|j| j.id.clone()).collect();
    let lines: Vec<usize> = jobs.iter().map(|j| j.line).collect();
    let mut queue = jobs.into_iter().enumerate();
    let mut sched: sched::Sched<(usize, Line)> = sched::Sched::new(false);
    let mut written = 0;
    let mut on_tok = |job: &mut (usize, Line), t: u32| {
        job.1.push(&tk, t);
        true
    };
    while written < total {
        let mut ended = Vec::new();
        if sched.busy() < slots {
            if let Some((i, job)) = queue.next() {
                match job.request.and_then(|r| Line::new(&e, &tk, &model, r, n, think).map_err(|e| e.to_string())) {
                    Ok((line, prompt, n, stops)) => {
                        let slot = sched.free_slot(&e, slots, &prompt).expect("a slot is free");
                        sched.admit(slot, sched::Request { job: (i, line), prompt, n, stops, sampling });
                    }
                    Err(error) => rows[i] = Some(failed(job.line, error)),
                }
            }
        }
        ended.extend(sched.read(&mut e, &mut on_tok, None));
        ended.extend(sched.step(&mut e, &mut on_tok, None));
        for ((i, line), r) in ended {
            rows[i] = Some(match r.map_err(Into::into).and_then(|_| line.row(&tk)) {
                Ok(row) => row,
                Err(error) => failed(lines[i], error.to_string()),
            });
        }
        while let Some(mut row) = rows.get_mut(written).and_then(Option::take) {
            row["custom_id"] = std::mem::take(&mut ids[written]);
            writeln!(out, "{row}")?;
            written += 1;
            eprintln!("{written}/{total} done");
        }
    }
    Ok(())
}

/// One batch request while it runs.
struct Line {
    conv: Option<chat::Conversation>,
    stops: Vec<u32>,
    out: Vec<u32>,
    prompt_tokens: usize,
}

impl Line {
    /// The request's state, prompt ids, token limit and stop ids. `n` and `think` are the command line's, used where the line does not say.
    fn new(e: &Engine, tk: &tok::Tok, model: &Result<chat::Model, String>, request: batch::Request, n: usize, think: Option<bool>) -> R<(Self, Vec<u32>, usize, Vec<u32>)> {
        let n = request.max_tokens.unwrap_or(n);
        let (text, mut conv) = match request.input {
            batch::Input::Prompt(p) => (p, None),
            batch::Input::Chat { messages, tools, think: own } => {
                let model = model.as_ref().map_err(String::clone)?;
                let mut conv = chat::Conversation::new(model, own.or(think));
                (conv.messages, conv.tools) = (messages, tools);
                (conv.prompt(model)?, Some(conv))
            }
        };
        let ids = tk.encode(&text)?;
        if ids.is_empty() { return Err("empty prompt".into()); }
        if ids.len() > e.core.max_ctx { return Err(format!("prompt of {} tokens, context of {}", ids.len(), e.core.max_ctx).into()); }
        let stops = conv.as_ref().map_or_else(|| e.core.cfg.eos.clone(), |c| c.stops.clone());
        if let Some(c) = &mut conv { c.begin(); }
        Ok((Self { conv, stops: stops.clone(), out: Vec::new(), prompt_tokens: ids.len() }, ids, n, stops))
    }

    fn push(&mut self, tk: &tok::Tok, t: u32) {
        self.out.push(t);
        if let Some(c) = &mut self.conv { c.push(t, &|ids: &[u32]| tk.decode(ids).unwrap_or_default()); }
    }

    /// The result line.
    fn row(self, tk: &tok::Tok) -> R<Value> {
        let stopped = self.out.last().is_some_and(|t| self.stops.contains(t));
        let mut row = json!({"tokens": self.out, "prompt_tokens": self.prompt_tokens, "finish": if stopped { "stop" } else { "length" }});
        match self.conv {
            Some(mut c) => {
                c.end(&|ids: &[u32]| tk.decode(ids).unwrap_or_default());
                let (thinking, answer) = c.reply();
                (row["reasoning"], row["text"]) = (json!(thinking), json!(answer));
            }
            None => row["text"] = json!(tk.decode(&self.out[..self.out.len() - stopped as usize])?),
        }
        Ok(row)
    }
}

/// The result of one batch request, run alone.
fn answer(e: &mut Engine, tk: &tok::Tok, model: &Result<chat::Model, String>, request: batch::Request, n: usize, think: Option<bool>, sampling: Option<&Sampling>) -> R<Value> {
    let (mut line, ids, n, stops) = Line::new(e, tk, model, request, n, think)?;
    // requests that start alike share what was read for the one before: the bits are those of reading each in full
    let r = run(e, SLOT, true, &ids, n, &stops, sampling, |t| {
        line.push(tk, t);
        true
    })?;
    if r.reused > 0 { eprintln!("{} of {} prompt tokens reused", r.reused, ids.len()); }
    line.row(tk)
}

/// bench <model>: synthetic P-token prompt, N decoded tokens, R repetitions. One results/bench.jsonl row per prompt length:
/// `--prompt-tokens 64,1024` loads the model once and labels the rows `<label>-p<P>`.
fn bench(a: &[String]) -> R {
    let dir = PathBuf::from(&a[1]);
    let label = opt(a, "--label").ok_or("--label required (rows are keyed by label)")?;
    let (lens, n, reps) = (nums(a, "--prompt-tokens", &[128usize])?, num(a, "-n", 128usize)?, num(a, "--reps", 5usize)?);
    let ctx = lens.iter().max().unwrap() + n.max(8); // the warm-up decodes 8 tokens; `split` gives at least one length
    let tk = tok::Tok::load(&dir)?;
    let base = tk.encode(&"The quick brown fox jumps over the lazy dog while the engine measures throughput. ".repeat(64))?;
    let t_load = Instant::now();
    let mut e = Engine::load(&dir, Some(ctx), chunk_pin(a)?)?;
    let load_s = t_load.elapsed().as_secs_f64();
    let mut info = e.core.gpu.info.clone();
    // some cards read memory faster than their clock and bus width say (issue #92): what the tuner measured is the roof then
    info.peak_bw_gbs = info.peak_bw_gbs.max(e.core.read_gbs);
    info.name = e.cards();
    let vram_after_load = e.vram_used()? >> 20;
    for &p in &lens {
        let prompt: Vec<u32> = base.iter().cycle().take(p).copied().collect();
        let label = if lens.len() > 1 { format!("{label}-p{p}") } else { label.to_string() };
        bench_len(&mut e, &dir, &label, &prompt, (n, reps, ctx), &info, (vram_after_load, load_s))?;
    }
    Ok(())
}

/// One prompt length of `bench`: warm-up, the timed runs, the profiled pass, one row.
fn bench_len(e: &mut Engine, dir: &std::path::Path, label: &str, prompt: &[u32], (n, reps, ctx): (usize, usize, usize), info: &gpu::GpuInfo, (vram_after_load, load_s): (usize, f64)) -> R {
    let p = prompt.len();
    let warm = p.min(2 * e.core.tmax);
    run(e, SLOT, false, &prompt[..warm], 8, &[], None, |_| true)?; // warm-up: JIT, caches, clocks; a long prompt needs no full pass for that
    let (mut pre, mut pre_enq, mut pre_span, mut dec, mut dec_enq, mut dec_span, mut dl, mut pl) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0, 0);
    for _ in 0..reps {
        let r = run(e, SLOT, false, prompt, n, &[], None, |_| true)?;
        pre.push(r.prefill_ms);
        pre_enq.push(r.prefill_enq_ms);
        pre_span.push(r.prefill_span_ms);
        dec_span.extend(r.decode_span_ms.iter().copied());
        dec.extend(r.decode_ms.iter().copied());
        dec_enq.extend(r.decode_enq_ms.iter().copied());
        (pl, dl) = (r.prefill_launches, r.decode_launches / r.decode_ms.len().max(1) as u64);
    }
    // of the timed runs and the warm-up, prompts included
    let experts = e.core.experts().map(|m| m.counts());
    let vram_peak = e.vram_used()? >> 20;
    // separate profiled pass (event overhead would distort the timings above); prefill and decode kept apart
    e.profile(true);
    let pr = run(e, SLOT, false, prompt, n, &[], None, |_| true)?;
    e.profile(false);
    let (tbl_pre, gpu_pre) = metrics::prof_table(&pr.prof_prefill.unwrap_or_default(), info);
    let (tbl_dec, gpu_dec) = metrics::prof_table(&pr.prof_decode.unwrap_or_default(), info);
    let gpu_dec_per_tok = gpu_dec / pr.decode_ms.len().max(1) as f64; // event-inflated, see FINDINGS F6
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let dbytes = e.decode_bytes(p + n / 2);
    let dms = mean(&dec);
    let gbs = dbytes as f64 / (dms / 1e3) / 1e9;
    // the prefill calls of this prompt as runs of (calls, tokens)
    let mut chunks: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0;
    for end in e.prefill_ends(p, None) {
        match chunks.last_mut() { Some(c) if c.1 == end - pos => c.0 += 1, _ => chunks.push((1, end - pos)) }
        pos = end;
    }
    let mut row = metrics::header(label, "bench", info, &e.core.gpu.module_kind);
    row["config"] = json!({"model": dir.file_name().and_then(|s| s.to_str()), "prompt_tokens": p, "gen_tokens": n, "reps": reps, "ctx": ctx, "tmax": e.core.tmax, "chunk": chunks, "precision": e.core.cfg.precision, "gemm": e.core.gemm_name(), "deltanet": e.core.deltanet_name(), "attn": e.core.attn_name()});
    row["prefill"] = json!({"ms": metrics::dist(&pre), "tok_s": p as f64 / mean(&pre) * 1e3, "launches": pl,
        "host_enqueue_ms": metrics::dist(&pre_enq), "gpu_span_ms": metrics::dist(&pre_span),
        "wall_minus_gpu_span_ms": mean(&pre) - mean(&pre_span), "kernel_ms_sum_event_inflated": gpu_pre});
    row["decode"] = json!({"ms_per_tok": metrics::dist(&dec), "tok_s": 1e3 / dms, "launches_per_tok": dl,
        "host_enqueue_ms": metrics::dist(&dec_enq), "host_wait_ms_mean": dms - mean(&dec_enq),
        "gpu_span_ms": metrics::dist(&dec_span), "wall_minus_gpu_span_ms": dms - mean(&dec_span),
        "kernel_ms_sum_per_tok_event_inflated": gpu_dec_per_tok,
        "est_bytes_per_tok": dbytes, "weight_bytes": e.core.weight_bytes, "achieved_gb_s": gbs, "bw_pct_peak": 100.0 * gbs / info.peak_bw_gbs,
        "roofline_ms_per_tok": dbytes as f64 / (info.peak_bw_gbs * 1e9) * 1e3});
    if let Some([picks, misses, copies, _, reads]) = experts { row["experts"] = json!({"picks": picks, "misses": misses, "copies": copies, "reads": reads}); }
    row["gemm_tuning"] = tuning_json(e);
    row["memory"] = json!({"vram_after_load_mib": vram_after_load, "vram_after_run_mib": vram_peak, "load_s": load_s});
    row["profile_run"] = json!({"prefill": {"gpu_ms_sum": gpu_pre, "ops": tbl_pre}, "decode": {"gpu_ms_sum": gpu_dec, "ops": tbl_dec}});
    let warns = metrics::sanity(&row, info);
    row["sanity_warnings"] = json!(warns);
    metrics::append("results/bench.jsonl", &row)?;
    let cut: Vec<String> = chunks.iter().map(|(n, t)| format!("{n}x{t}")).collect();
    println!("[{label}] {} | {} | gemm {} | deltanet {} | attn {} | chunks {}", info.name, e.core.gpu.module_kind, e.core.gemm_name(), e.core.deltanet_name(), e.core.attn_name(), cut.join(" "));
    println!("prefill {p} tok: {:.2} ms mean (p50 {:.2}) = {:.0} tok/s | {pl} launches | host enqueue {:.2} ms | gpu span {:.2} ms | wall-span {:.2} ms", mean(&pre), row["prefill"]["ms"]["p50"].as_f64().unwrap_or(0.0), p as f64 / mean(&pre) * 1e3, mean(&pre_enq), mean(&pre_span), mean(&pre) - mean(&pre_span));
    println!("decode: {dms:.3} ms/tok (p50 {:.3}, p90 {:.3}) = {:.1} tok/s | {dl} launches/tok | host enqueue {:.3} ms | gpu span {:.3} ms | wall-span {:.3} ms", row["decode"]["ms_per_tok"]["p50"].as_f64().unwrap_or(0.0), row["decode"]["ms_per_tok"]["p90"].as_f64().unwrap_or(0.0), 1e3 / dms, mean(&dec_enq), mean(&dec_span), dms - mean(&dec_span));
    println!("decode bw: {gbs:.1} GB/s = {:.1}% of {:.0} GB/s peak | roofline {:.3} ms/tok", 100.0 * gbs / info.peak_bw_gbs, info.peak_bw_gbs, row["decode"]["roofline_ms_per_tok"].as_f64().unwrap());
    // shortcut: this prompt repeats one sentence, so it needs fewer different experts than real text does; expert-test decodes a real answer
    if let Some([picks, misses, copies, _, reads]) = experts { println!("experts: {:.1}% of {picks} picks on the card, {copies} copies, {reads} reads of the file", 100.0 - misses as f64 * 100.0 / picks.max(1) as f64); }
    println!("autotune {:.0} ms: {}", e.core.tune_ms, e.core.tune_log.iter().filter(|(k, _)| k.ends_with("M512")).map(|(k, v)| format!("{k} -> {}", v.split(' ').next().unwrap_or(""))).collect::<Vec<_>>().join(", "));
    println!("vram {vram_after_load} MiB after load, {vram_peak} MiB after run; load {load_s:.1}s");
    for w in &warns { println!("SANITY WARNING: {w}"); }
    println!("-- profiled pass: prefill ops --");
    metrics::print_prof(&tbl_pre);
    println!("-- profiled pass: decode ops (whole generation) --");
    metrics::print_prof(&tbl_dec);
    Ok(())
}

/// One prompt under the MTP probe: the tokens of prompt and generation, the guesses, and every position's hidden state (normed, raw).
struct Probed {
    ids: Vec<u32>,
    guesses: Vec<Guess>,
    hid: Vec<u16>,
    raw: Vec<f32>,
}

/// Times of the decode steps under the probe, in ms: one draft of the MTP layer (wall and GPU span), one token of the model.
#[derive(Default)]
struct ProbeMs {
    draft: Vec<f64>,
    draft_span: Vec<f64>,
    token: Vec<f64>,
}

/// Greedy generation of up to `n` tokens, as `run` does it, with the MTP layer run after every token. No guess is verified or used.
fn probe_prompt(e: &mut Engine, prompt: &[u32], n: usize, stop: &[u32], ms: &mut ProbeMs) -> R<Probed> {
    e.reset(SLOT)?;
    let (mut hid, mut raw, mut pos) = (Vec::new(), Vec::new(), 0);
    for end in e.prefill_ends(prompt.len(), None) {
        e.forward(SLOT, &prompt[pos..end], pos, end == prompt.len(), None)?;
        let (h, r) = e.mtp_rows(end - pos)?;
        hid.extend(h);
        raw.extend(r);
        pos = end;
    }
    let mut ids = prompt.to_vec();
    ids.push(e.read_token()?);
    let hd = e.core.cfg.hidden;
    // the layer's KV for the prompt: cell i pairs the hidden state at i with the token at i + 1
    for i in 0..prompt.len() - 1 {
        e.mtp_set_hidden(&hid[i * hd..(i + 1) * hd])?;
        e.mtp_draft(ids[i + 1], i, false)?;
    }
    e.mtp_set_hidden(&hid[(prompt.len() - 1) * hd..])?;
    let mut guesses = Vec::new();
    let stream = e.core.gpu.stream.clone();
    let ev = || stream.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT));
    loop {
        let pos = ids.len() - 2; // the position of the hidden state the layer reads now
        let tok = ids[pos + 1];
        if stop.contains(&tok) || ids.len() - prompt.len() >= n { break; }
        stream.synchronize()?;
        let (a, t) = (ev()?, Instant::now());
        e.mtp_draft(tok, pos, true)?;
        let b = ev()?;
        stream.synchronize()?;
        ms.draft.push(t.elapsed().as_secs_f64() * 1e3);
        ms.draft_span.push(a.elapsed_ms(&b)? as f64);
        let g1 = e.read_token()?;
        let logits = e.read_logits()?;
        let second = (0..logits.len() as u32).filter(|&i| i != g1).fold((0, f32::NEG_INFINITY), |m, i| if logits[i as usize] > m.1 { (i, logits[i as usize]) } else { m }).0;
        e.mtp_draft(g1, pos + 1, true)?; // into cell pos + 1, which the next round writes again
        guesses.push(Guess { pos, g1, second, g2: e.read_token()? });
        let t = Instant::now();
        e.forward_decode(SLOT, tok, pos + 1)?;
        ids.push(e.read_token()?);
        ms.token.push(t.elapsed().as_secs_f64() * 1e3);
        let (h, r) = e.mtp_rows(1)?;
        hid.extend(h);
        raw.extend(r);
    }
    Ok(Probed { ids, guesses, hid, raw })
}

/// mtp-probe <model> [--prompts FILE] [-n N] [--dump DIR]: how often the checkpoint's MTP layer guesses the next greedy tokens, and what a guess
/// costs (D06). The first prompt of each kind is also generated without the layer (same tokens or an error) and, with --dump, written out for
/// eval/mtp_reference.py.
fn mtp_probe(a: &[String]) -> R {
    let dir = PathBuf::from(&a[1]);
    let tk = tok::Tok::load(&dir)?;
    let list: Vec<Value> = serde_json::from_slice(&std::fs::read(opt(a, "--prompts").unwrap_or("eval/mtp_prompts.json"))?)?;
    let n = num(a, "-n", 256usize)?;
    // the Qwen3.5 chat template with thinking off, the small models' default
    let prompts = list.iter().map(|p| -> R<(&str, Vec<u32>)> {
        let (Some(kind), Some(user)) = (p["kind"].as_str(), p["user"].as_str()) else { return Err("prompts: every entry needs kind and user".into()) };
        Ok((kind, tk.encode(&format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"))?))
    }).collect::<R<Vec<_>>>()?;
    let ctx = prompts.iter().map(|p| p.1.len()).max().ok_or("no prompts")? + n + 2;
    let im_end = tk.encode("<|im_end|>")?[0];
    let mut e = Engine::load_mtp(&dir, Some(ctx), chunk_pin(a)?)?;
    let stop = [e.core.cfg.eos.as_slice(), &[im_end]].concat();
    let mut ms = ProbeMs::default();
    let mut kinds = std::collections::BTreeMap::<&str, Hits>::new();
    let mut total = Hits::default();
    let (mut th, mut gh) = (std::collections::hash_map::DefaultHasher::new(), std::collections::hash_map::DefaultHasher::new());
    for (i, (kind, prompt)) in prompts.iter().enumerate() {
        let p = probe_prompt(&mut e, prompt, n, &stop, &mut ms)?;
        let out = &p.ids[prompt.len()..];
        println!("out {kind}#{i} ({} tokens): {:?}", out.len(), tk.decode(out)?);
        if !kinds.contains_key(kind) {
            let plain = run(&mut e, SLOT, false, prompt, out.len(), &[], None, |_| true)?.out;
            if plain != out { return Err(format!("mtp-probe: {kind}#{i} differs from generation without the MTP layer").into()); }
            if let Some(d) = opt(a, "--dump") {
                let g: Vec<[u32; 4]> = p.guesses.iter().map(|g| [g.pos as u32, g.g1, g.g2, g.second]).collect();
                std::fs::write(format!("{d}/{kind}.json"), json!({"ids": p.ids, "guesses": g}).to_string())?;
                std::fs::write(format!("{d}/{kind}.hid"), p.hid.iter().flat_map(|&u| (weights::f16_value(u) as f32).to_le_bytes()).collect::<Vec<u8>>())?;
                std::fs::write(format!("{d}/{kind}.raw"), p.raw.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
            }
        }
        kinds.entry(*kind).or_default().count(&p.ids, &p.guesses);
        total.count(&p.ids, &p.guesses);
        for &t in &p.ids { std::hash::Hasher::write_u32(&mut th, t); }
        for g in &p.guesses { for x in [g.g1, g.second, g.g2] { std::hash::Hasher::write_u32(&mut gh, x); } }
    }
    let pct = |x: usize, n: usize| format!("{x}/{n} {:.1}%", 100.0 * x as f64 / n.max(1) as f64);
    for (kind, h) in kinds.iter().map(|(k, h)| (*k, h)).chain([("all", &total)]) {
        println!("FEATURE mtp hit kind={kind} guess1 {} | guess2 {} | both {} | second choice {} | first or second {}", pct(h.g1, h.n1), pct(h.g2, h.n2), pct(h.both, h.n2), pct(h.second, h.n1), pct(h.g1 + h.second, h.n1));
    }
    let (d, s, t) = (metrics::dist(&ms.draft), metrics::dist(&ms.draft_span), metrics::dist(&ms.token));
    let p50 = |v: &Value| v["p50"].as_f64().unwrap_or(0.0);
    println!("FEATURE mtp cost on {}: draft p50 {:.3} ms (gpu span {:.3} ms), decode p50 {:.3} ms/tok, draft / token {:.3} ({} drafts)", e.core.gpu.info.name, p50(&d), p50(&s), p50(&t), p50(&d) / p50(&t), ms.draft.len());
    println!("HASH mtp tokens {:016x} guesses {:016x}", std::hash::Hasher::finish(&th), std::hash::Hasher::finish(&gh));
    Ok(())
}

/// The autotune table as JSON: per (N, K, M bucket) every candidate's time in ms and the pick.
pub fn tuning_json(e: &Engine) -> Value {
    let mut dual: Vec<(usize, Option<usize>)> = e.core.dual_pick.iter().map(|(b, v)| (*b, *v)).collect();
    dual.sort();
    let dual_name = |v: &Option<usize>| v.map(|i| crate::gpu::DUAL_VARIANTS[i].name).unwrap_or("unfused");
    json!({"autotune_ms": e.core.tune_ms,
        "dual_choices": dual.iter().map(|(b, v)| json!({"m_bucket": b, "chosen": dual_name(v)})).collect::<Vec<_>>(),
        "choices": e.core.tune_detail.iter().map(|r| json!({"shape": format!("{}x{}@M{}", r.n, r.k, r.bucket), "launch": r.launch, "n": r.n, "k": r.k, "m_bucket": r.bucket,
            "chosen": r.chosen, "chosen_tflops": r.chosen_tflops, "fell_back_to_baseline": r.fell_back,
            "candidate_ms": r.cands.iter().map(|(n, t)| json!({"tile": n, "ms": t})).collect::<Vec<_>>()})).collect::<Vec<_>>(),
        "gemv_choices": e.core.gemv_detail.iter().map(|r| json!({"launch": r.launch, "n": r.n, "k": r.k, "instances_rotated": r.instances.min(8), "chosen": r.chosen, "gb_s": r.gb_s,
            "candidate_us": r.cands.iter().map(|(n, t)| json!({"kernel": n, "us": t})).collect::<Vec<_>>()})).collect::<Vec<_>>(),
        "prefill_calls": e.core.calls.iter().map(|c| json!({"tokens": c.tokens, "ms": c.ms, "ms_per_1024_depth": c.ms_per_ki})).collect::<Vec<_>>(),
        "scan_choices": e.core.scan_detail.iter().map(|r| json!({"t_bucket": r.bucket, "chosen": r.chosen, "fell_back_to_baseline": r.fell_back,
            "candidate_ms": r.cands.iter().map(|(n, t)| json!({"kernel": n, "ms": t})).collect::<Vec<_>>()})).collect::<Vec<_>>()})
}

/// autotune <model>: run the load-time GEMM tuner, print the whole table, and record it in results/autotune.jsonl.
fn autotune_cmd(a: &[String]) -> R {
    let dir = PathBuf::from(&a[1]);
    let e = Engine::load(&dir, Some(1024), None)?; // the autotune command always times the chunk
    let label = opt(a, "--label").map(String::from).unwrap_or_else(|| format!("{}-{}", e.core.gpu.info.name.replace(' ', "_"), dir.file_name().and_then(|s| s.to_str()).unwrap_or("model")));
    println!("{} | {} | autotune {:.0} ms", e.core.gpu.info.name, e.core.gpu.module_kind, e.core.tune_ms);
    println!("{:<14} {:>6} | {:<18} {:>8} | other candidates (ms)", "shape N x K", "M", "chosen", "TFLOP/s");
    for r in &e.core.tune_detail {
        let mut c = r.cands.clone();
        c.sort_by(|x, y| x.1.partial_cmp(&y.1).unwrap());
        println!("{:<14} {:>6} | {:<18} {:>8.1} | {}", r.launch.clone().unwrap_or_else(|| format!("{}x{}", r.n, r.k)), r.bucket, r.chosen.trim_start_matches("tc_"), r.chosen_tflops,
            c.iter().take(4).map(|(n, t)| format!("{} {:.3}", n.trim_start_matches("tc_"), t)).collect::<Vec<_>>().join(", "));
    }
    println!("decode GEMV per matrix (rotating {} weights; us per call):", 8);
    for r in &e.core.gemv_detail {
        let mut c = r.cands.clone();
        c.sort_by(|x, y| x.1.partial_cmp(&y.1).unwrap());
        println!("  {:<13} -> {:<14} {:>5.0} GB/s | {}", r.launch.clone().unwrap_or_else(|| format!("{:>6}x{}", r.n, r.k)), r.chosen, r.gb_s, c.iter().take(4).map(|(n, t)| format!("{n} {t:.1}")).collect::<Vec<_>>().join(", "));
    }
    println!("dn_scan slicing per prompt-length bucket (kernel: ms): ");
    for r in &e.core.scan_detail {
        println!("  T<={:<4} -> {:<11} | {}", r.bucket, r.chosen, r.cands.iter().map(|(n, t)| format!("{n} {t:.3}")).collect::<Vec<_>>().join(", "));
    }
    let mut row = metrics::header(&label, "autotune", &e.core.gpu.info, &e.core.gpu.module_kind);
    row["model"] = json!(dir.file_name().and_then(|s| s.to_str()));
    row["gemm_tuning"] = tuning_json(&e);
    metrics::append("results/autotune.jsonl", &row)?;
    println!("recorded in results/autotune.jsonl as '{label}'");
    Ok(())
}

/// census <model> --phase prefill|decode [--tokens P] [--decode N]: run one measured phase inside the CUDA profiler region so that
/// `ncu --profile-from-start off` captures exactly that phase (autotune, warm-up and the other phase run outside it).
fn census(a: &[String]) -> R {
    let dir = PathBuf::from(&a[1]);
    let phase = opt(a, "--phase").unwrap_or("prefill");
    let (p, nd) = (num(a, "--tokens", 512usize)?, num(a, "--decode", 16usize)?);
    let tk = tok::Tok::load(&dir)?;
    let base = tk.encode(&"The quick brown fox jumps over the lazy dog while the engine measures throughput. ".repeat(64))?;
    let prompt: Vec<u32> = base.iter().cycle().take(p).copied().collect();
    let mut e = Engine::load(&dir, Some(p + nd + 8), chunk_pin(a)?)?;
    run(&mut e, SLOT, false, &prompt, 4, &[], None, |_| true)?; // warm-up outside the profiled region
    e.reset(SLOT)?;
    if phase == "prefill" {
        e.core.gpu.stream.synchronize()?;
        cudarc::driver::profiler_start()?;
        let t = Instant::now();
        e.prefill(SLOT, &prompt, None)?;
        let tok = e.read_token()?;
        let ms = t.elapsed().as_secs_f64() * 1e3;
        cudarc::driver::profiler_stop()?;
        println!("census prefill: {p} tokens, {ms:.2} ms wall under the profiler, first token {tok}, {} launches", e.launches());
    } else {
        // the decode path users get: the CUDA graph (nsys: add --cuda-graph-trace=node). There is one graph per side of DEC_SPLIT_KEYS,
        // and the warm-up above has captured only the sides of its 3 decoded tokens.
        if p + 3 <= model::DEC_SPLIT_KEYS && p + nd > model::DEC_SPLIT_KEYS {
            println!("warning: {p} to {} keys crosses {}, so the second decode graph is captured inside the profiled region", p + nd, model::DEC_SPLIT_KEYS);
        }
        e.prefill(SLOT, &prompt, None)?;
        let mut tok = e.read_token()?;
        let mut pos = p;
        cudarc::driver::profiler_start()?;
        for _ in 0..nd {
            e.forward_decode(SLOT, tok, pos)?;
            pos += 1;
            tok = e.read_token()?;
        }
        cudarc::driver::profiler_stop()?;
        println!("census decode: {nd} tokens after a {p}-token prompt, last token {tok}");
    }
    Ok(())
}

/// `--shapes name:N:K,...` for gemm-tune; empty when absent.
fn shape_list(v: Option<&str>) -> Vec<(String, usize, usize)> {
    let Some(s) = v else { return Vec::new() };
    s.split(',').map(|x| match x.split(':').collect::<Vec<_>>().as_slice() {
        [name, n, k] => (name.to_string(), n.parse().expect("--shapes N"), k.parse().expect("--shapes K")),
        _ => panic!("--shapes expects name:N:K,..."),
    }).collect()
}

fn probe() -> R {
    let g = gpu::Gpu::select()?;
    println!("{}", serde_json::to_string_pretty(&g.info.json())?);
    println!("kernel module: {}", g.module_kind);
    Ok(())
}

fn main() -> R {
    let a: Vec<String> = std::env::args().skip(1).collect();
    expert_ram_pin(&a)?;
    match a.first().map(String::as_str) {
        Some("info") => {
            let st = weights::Weights::open(&PathBuf::from(&a[1]))?;
            let total: usize = st.tensors.values().map(|t| t.dtype.bytes(t.numel())).sum();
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
        Some("verify") => verify(&a),
        Some("autotune") => autotune_cmd(&a),
        Some("census") => census(&a),
        Some("generate") => generate(&a),
        Some("sample-test") => selftest::sample_test(&PathBuf::from(&a[1]), opt(&a, "--dump").map(PathBuf::from).as_deref()),
        Some("render") => render(&a),
        Some("chat") => chat_cmd(&a),
        Some("batch") => batch_cmd(&a),
        Some("batch-speed") => selftest::batch_speed_test(&PathBuf::from(&a[1]), a.get(2).map(|s| s.parse()).transpose()?),
        Some("batch-test") => selftest::batch_test(&PathBuf::from(&a[1]), a.get(2).filter(|s| !s.starts_with("--")).map(|s| s.parse()).transpose()?),
        Some("serve") => serve::serve(&a),
        Some("bench") => bench(&a),
        Some("deltanet-test") => selftest::deltanet_test(opt(&a, "--label").unwrap_or("deltanet-test")),
        Some("attn-test") => selftest::attn_test(opt(&a, "--label").unwrap_or("attn-test")),
        Some("gemm-tune") => selftest::gemm_tune(opt(&a, "--label").unwrap_or("gemm-tune"), &nums(&a, "--m", &[16usize, 32, 64, 96, 128, 256, 512])?, &shape_list(opt(&a, "--shapes"))),
        Some("gemv-var") => selftest::gemv_var_test(num(&a, "--reps", 20usize)?),
        Some("gemm-var") => selftest::gemm_var_test(),
        Some("argmax-test") => selftest::argmax_test(),
        Some("kernel-info") => selftest::kernel_info(opt(&a, "--label").unwrap_or("kernel-info")),
        Some("gemm-test") => selftest::gemm_test(opt(&a, "--label").unwrap_or("gemm-test")),
        Some("chunk-test") => selftest::chunk_test(&PathBuf::from(&a[1])),
        Some("mtp-probe") => mtp_probe(&a),
        Some("pair-test") => selftest::pair_test(&PathBuf::from(&a[1]), &a[2..]),
        Some("expert-test") => selftest::expert_test(&PathBuf::from(&a[1]), &PathBuf::from(a.get(2).ok_or("expert-test <model> <text file>")?)),
        Some("cache-test") => selftest::cache_test(&PathBuf::from(&a[1])),
        _ => probe(),
    }
}
