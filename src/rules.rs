//! What a request asks of the logits in front of each pick: single tokens made more or less likely (`logit_bias`, the two penalties), a reply that keeps to a
//! grammar, thinking that ends after so many tokens. And what it wants to know of them: the log probabilities. `Rules` belongs to one request and
//! lives on the CPU, `Editor` owns the kernels (`logit_*` in ferrix.cu). A request without any of it has no `Rules`, and nothing here runs.
//! A grammar becomes a bit for each token of the vocabulary, 1 for one that may come next (the crate llguidance).
use crate::gpu::{Gpu, Prof, R};
use crate::json::J;
use crate::tok::Tok;
use cudarc::driver::{CudaFunction, CudaSlice, PushKernelArg};
use llguidance::toktrie::{ApproximateTokEnv, SimpleVob, TokEnv, TokRxInfo, TokTrie};
use llguidance::{api::TopLevelGrammar, Matcher, ParserFactory};
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

/// Most tokens whose log probabilities a request may ask for at each position.
pub const TOP: usize = 20;
/// u32 words of what `logit_top` writes for a row (TOP_WORDS in ferrix.cu): the log of the sum of e^logit as f64, then pairs of token and logit.
const TOP_WORDS: usize = 2 + 2 * TOP;

/// What the model gave a token before any rule or temperature, and the tokens it found the most likely.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Known {
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

impl Known {
    /// With no more than `most` of the likely tokens.
    pub fn first(&self, most: usize) -> Known { Known { logprob: self.logprob, top: self.top.iter().take(most).copied().collect() } }
}

/// What becomes of one row of logits.
#[derive(Default)]
pub struct Edits {
    /// added to single tokens
    add: BTreeMap<u32, f32>,
    /// the others are out
    allow: Option<SimpleVob>,
    /// the token, whatever the logits say
    pub force: Option<u32>,
}

impl Edits {
    pub fn new(add: BTreeMap<u32, f32>, allow: Option<SimpleVob>) -> Self { Self { add, allow, force: None } }

    /// Whether `tok` can come next.
    pub fn allows(&self, tok: u32) -> bool {
        self.force.is_none_or(|t| t == tok) && self.allow.as_ref().is_none_or(|a| (tok as usize) < a.len() && a.is_allowed(tok))
    }

    /// What its logit gets on top.
    pub fn added(&self, tok: u32) -> f32 { self.add.get(&tok).copied().unwrap_or(0.0) }
}

/// How far the thinking has come.
#[derive(Clone, Copy)]
struct Thinking {
    open: bool,
    /// tokens it may still have
    left: usize,
    /// tokens of `close` that are written
    closing: usize,
}

#[derive(Clone)]
pub struct Rules {
    pub bias: Vec<(u32, f32)>,
    pub presence: f32,
    pub frequency: f32,
    /// how many log probabilities beside that of the token itself; None: not asked for
    pub top: Option<usize>,
    /// how often the reply has each token
    counts: BTreeMap<u32, u32>,
    /// holds for the answer, not for the thinking in front of it
    grammar: Option<Matcher>,
    thinking: Thinking,
    /// ends the thinking, and what is written to end it early, that token last
    end_think: Option<u32>,
    close: Vec<u32>,
    /// ids that end the reply
    ends: Vec<u32>,
    /// of the tokens taken, the first one first
    pub known: VecDeque<Known>,
    /// why the reply cannot go on
    pub failed: Option<String>,
}

impl Rules {
    pub fn new(ends: Vec<u32>) -> Self {
        Self { bias: Vec::new(), presence: 0.0, frequency: 0.0, top: None, counts: BTreeMap::new(), grammar: None, thinking: Thinking { open: false, left: usize::MAX, closing: 0 }, end_think: None, close: Vec::new(), ends, known: VecDeque::new(), failed: None }
    }

    pub fn keep_to(&mut self, grammar: Matcher) { self.grammar = Some(grammar); }

    /// The reply begins inside the thinking, which the last token of `close` ends. With `budget` it is ended after so many tokens.
    pub fn think(&mut self, close: Vec<u32>, budget: Option<usize>) {
        self.end_think = close.last().copied();
        self.close = close;
        self.thinking = Thinking { open: true, left: budget.unwrap_or(usize::MAX), closing: 0 };
    }

    /// Whether a request with these rules differs from one without.
    pub fn any(&self) -> bool {
        !self.bias.is_empty() || self.presence != 0.0 || self.frequency != 0.0 || self.top.is_some() || self.grammar.is_some() || self.thinking.open && self.thinking.left != usize::MAX
    }

    fn after(&self, mut t: Thinking, tok: u32) -> Thinking {
        if t.open {
            if Some(tok) == self.end_think { t.open = false; } else if t.left == 0 { t.closing += 1; } else { t.left -= 1; }
        }
        t
    }

    fn edits(&mut self, ahead: &[u32], t: Thinking) -> Result<Edits, String> {
        if t.open && t.left == 0 { return Ok(Edits { force: self.close.get(t.closing).copied(), ..Edits::default() }); }
        let mut add: BTreeMap<u32, f32> = self.bias.iter().copied().collect();
        if self.presence != 0.0 || self.frequency != 0.0 {
            let mut counts = self.counts.clone();
            for &t in ahead { *counts.entry(t).or_default() += 1; }
            for (t, n) in counts { *add.entry(t).or_default() -= self.presence + self.frequency * n as f32; }
        }
        let allow = match &mut self.grammar { Some(g) if !t.open => Some(g.compute_mask_or_eos().map_err(|e| e.to_string())?), _ => None };
        Ok(Edits { add, allow, force: None })
    }

    /// The edits of the next row, and of the rows behind it if the tokens `ahead` come first.
    pub fn rows(&mut self, ahead: &[u32]) -> Vec<Edits> {
        let mut out = Vec::with_capacity(ahead.len() + 1);
        if let Err(error) = self.look(ahead, &mut out) { self.failed = Some(error); }
        // nobody picks from the rows behind a token that cannot come
        out.resize_with(ahead.len() + 1, Edits::default);
        out
    }

    fn look(&mut self, ahead: &[u32], out: &mut Vec<Edits>) -> Result<(), String> {
        let (mut t, mut eaten) = (self.thinking, 0);
        for i in 0..=ahead.len() {
            let e = self.edits(&ahead[..i], t)?;
            let next = ahead.get(i).copied().filter(|&n| e.allows(n) && !self.ends.contains(&n));
            out.push(e);
            let Some(next) = next else { break };
            if let (Some(g), false) = (&mut self.grammar, t.open) { g.consume_token(next).map_err(|e| e.to_string())?; eaten += 1; }
            t = self.after(t, next);
        }
        if let Some(g) = &mut self.grammar { g.rollback(eaten).map_err(|e| e.to_string())?; }
        Ok(())
    }

    /// `tok` is the next token of the reply.
    pub fn took(&mut self, tok: u32, known: Option<Known>) {
        self.known.extend(known);
        if self.presence != 0.0 || self.frequency != 0.0 { *self.counts.entry(tok).or_default() += 1; }
        if self.ends.contains(&tok) { return; }
        if let (Some(g), false) = (&mut self.grammar, self.thinking.open) && let Err(e) = g.consume_token(tok) { self.failed = Some(e.to_string()); }
        self.thinking = self.after(self.thinking, tok);
    }
}

/// The log probabilities of one row, before the edits.
struct Top {
    /// log of the sum of e^logit
    sum: f64,
    top: Vec<(u32, f32)>,
}

pub struct Editor {
    top: CudaFunction,
    add: CudaFunction,
    mask: CudaFunction,
    vocab: usize,
    tops: CudaSlice<u32>,
    /// {row, token, amount} of each logit to change; then the rows with a mask, and the masks
    recs: CudaSlice<i32>,
}

impl Editor {
    /// Kernels and buffers for up to `rows` rows of `vocab` logits.
    pub fn new(gpu: &Gpu, vocab: usize, rows: usize) -> R<Self> {
        let s = &gpu.stream;
        Ok(Self { top: gpu.func("logit_top")?, add: gpu.func("logit_add")?, mask: gpu.func("logit_mask")?, vocab, tops: s.alloc_zeros(rows * TOP_WORDS)?, recs: s.alloc_zeros(rows * (vocab.div_ceil(32) + 1) + 3 * 1024)? })
    }

    /// Edit row i of `logits` as `edits[i]` says. `most`: how many of the highest logits somebody wants to know of the rows as they were.
    pub fn run(&mut self, gpu: &Gpu, prof: &Prof, logits: &mut CudaSlice<f32>, edits: &[Edits], most: Option<usize>) -> R<Tops> {
        let (n, v) = (edits.len(), self.vocab as i32);
        if logits.len() < n * self.vocab || self.tops.len() < n * TOP_WORDS { return Err(format!("rules: {n} rows do not fit the buffers").into()); }
        let mut tops = Vec::new();
        if let Some(most) = most {
            let k = most.clamp(1, TOP) as i32;
            prof.timed(gpu, "logit.top", (n * self.vocab * 4) as u64 * (k as u64 + 1), 0, || launch!(gpu, self.top, (n, 1), 1024, 0; &*logits, &v, &k, &mut self.tops))?;
            gpu.stream.synchronize()?;
            let all = gpu.read_verified("log probabilities", &self.tops)?;
            tops = all.chunks(TOP_WORDS).take(n).map(|w| Top {
                sum: f64::from_bits(w[0] as u64 | (w[1] as u64) << 32),
                top: w[2..2 + 2 * k as usize].chunks(2).filter(|p| (p[0] as usize) < self.vocab).map(|p| (p[0], f32::from_bits(p[1]))).collect(),
            }).collect();
        }
        let mut recs: Vec<i32> = edits.iter().enumerate().flat_map(|(row, e)| e.add.iter().filter(|a| (*a.0 as usize) < self.vocab).flat_map(move |(&t, &x)| [row as i32, t as i32, x.to_bits() as i32])).collect();
        let adds = recs.len() / 3;
        let masks: Vec<(usize, &SimpleVob)> = edits.iter().enumerate().filter_map(|(row, e)| Some((row, e.allow.as_ref()?))).collect();
        recs.extend(masks.iter().map(|m| m.0 as i32));
        let words = self.vocab.div_ceil(32);
        for (_, m) in &masks {
            let from = recs.len();
            recs.extend(m.as_slice().iter().take(words).map(|&w| w as i32));
            recs.resize(from + words, 0); // tokens that the tokenizer does not have
        }
        if recs.is_empty() { return Ok(Tops(tops)); }
        if recs.len() > self.recs.len() { self.recs = gpu.stream.alloc_zeros(recs.len().next_power_of_two())?; }
        gpu.ids_upload_verified(&recs, &mut self.recs)?;
        if adds > 0 {
            let count = adds as i32;
            prof.timed(gpu, "logit.add", (adds * 20) as u64, 0, || launch!(gpu, self.add, (adds.div_ceil(256), 1), 256, 0; &mut *logits, &v, &self.recs, &count))?;
        }
        if !masks.is_empty() {
            let (rows, bits) = (self.recs.slice(3 * adds..3 * adds + masks.len()), self.recs.slice(3 * adds + masks.len()..));
            prof.timed(gpu, "logit.mask", (masks.len() * self.vocab * 4) as u64, 0, || launch!(gpu, self.mask, (64, masks.len()), 256, 0; &mut *logits, &v, &rows, &bits))?;
        }
        Ok(Tops(tops))
    }
}

/// What `Editor::run` read of each row.
pub struct Tops(Vec<Top>);

impl Tops {
    /// The log probabilities of row `row`, where `tok` was picked; `logit` reads its edited logit, for a token that is not among the highest.
    pub fn known(&self, row: usize, tok: u32, most: usize, edits: &Edits, logit: impl FnOnce() -> R<f32>) -> R<Known> {
        let t = &self.0[row];
        let of = |x: f64| (x - t.sum) as f32;
        let own = match t.top.iter().find(|p| p.0 == tok) { Some(p) => p.1 as f64, None => logit()? as f64 - edits.added(tok) as f64 };
        Ok(Known { logprob: of(own), top: t.top.iter().take(most).map(|p| (p.0, of(p.1 as f64))).collect() })
    }
}

/// The grammars over one model's tokens. The table of tokens is made once, in part of a second, when the first request needs it.
pub struct Grammars(ParserFactory);

impl Grammars {
    /// `vocab`: how many logits a row has; some belong to no token.
    pub fn new(tk: &Tok, vocab: usize, ends: &[u32]) -> Result<Self, String> {
        // a special token begins with a byte that no text has
        let words: Vec<Vec<u8>> = (0..vocab as u32).map(|t| {
            let bytes = tk.bytes(t).unwrap_or_default();
            if tk.special(t) { [&[TokTrie::SPECIAL_TOKEN_MARKER][..], &bytes].concat() } else { bytes }
        }).collect();
        Self::of(words, ends)
    }

    /// The same from the bytes of each token.
    pub fn of(words: Vec<Vec<u8>>, ends: &[u32]) -> Result<Self, String> {
        let end = *ends.first().ok_or("this model has no token that ends a reply")?;
        let trie = TokTrie::from(&TokRxInfo::new(words.len() as u32, end), &words).with_eos_tokens(ends);
        let env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let mut factory = ParserFactory::new_simple(&env).map_err(|e| e.to_string())?;
        factory.quiet();
        factory.limits_mut().verbose_errors = false;
        Ok(Self(factory))
    }

    /// Ready to follow a reply. An error names what the grammar cannot do.
    pub fn start(&self, grammar: String) -> Result<Matcher, String> {
        let parser = self.0.create_parser(TopLevelGrammar::from_lark(grammar)).map_err(|e| e.to_string())?;
        let m = Matcher::new(Ok(parser));
        m.get_error().map_or(Ok(m), Err)
    }
}

/// What may stand between two parts of a JSON text. With blanks without end a small model at a high temperature can write nothing else until its tokens are used up.
const BLANKS: &str = r#"{"whitespace_pattern": " |\\n{1,2}[ \\t]{0,40}"}"#;

/// The grammar of a reply: JSON that fits the schema `json`, or calls of `tools`, or either. `many`: more than one call may follow the other. `lead`: what the
/// chat template has between the thinking and the answer.
pub fn grammar(lead: &str, json: Option<&J>, tools: &[&J], many: bool, between: &str) -> String {
    let quoted = |s: &str| { let mut out = String::new(); J::Str(s.into()).dump(&mut out); out };
    let written = |j: &J| {
        let (mut j, mut out) = (j.clone(), String::new());
        if let J::Obj(o) = &mut j { if o.iter().all(|x| x.0 != "x-guidance") { o.push(("x-guidance".into(), J::parse(BLANKS).unwrap())); } }
        j.dump(&mut out);
        out
    };
    let mut g = String::from("start: ");
    if !lead.is_empty() { g += &format!("({})? ", quoted(lead)); }
    let kinds: Vec<&str> = [json.map(|_| "json"), (!tools.is_empty()).then_some("calls")].into_iter().flatten().collect();
    g += &format!("({})\n", kinds.join(" | "));
    if let Some(schema) = json { g += &format!("json: %json {}\n", written(schema)); }
    if tools.is_empty() { return g; }
    let next = if between.is_empty() { "call".to_string() } else { format!("{} call", quoted(between)) };
    g += &if many { format!("calls: call ({next})*\n") } else { "calls: call\n".into() };
    g += &format!("call: \"<tool_call>\\n<function=\" ({}) \"</function>\\n</tool_call>\"\n", (0..tools.len()).map(|i| format!("f{i}")).collect::<Vec<_>>().join(" | "));
    for (i, tool) in tools.iter().enumerate() {
        let f = tool.get("function").unwrap_or(tool);
        let parameters = f.get("parameters");
        let required = |name: &str| matches!(parameters.and_then(|p| p.get("required")), Some(J::Arr(r)) if r.iter().any(|x| x.str() == Some(name)));
        let none = Vec::new();
        let properties = match parameters.and_then(|p| p.get("properties")) { Some(J::Obj(p)) => p, _ => &none };
        g += &format!("f{i}: {}", quoted(&format!("{}>\n", f.get("name").and_then(J::str).unwrap_or(""))));
        for (k, (name, _)) in properties.iter().enumerate() { g += &format!(" p{i}_{k}{}", if required(name) { "" } else { "?" }); }
        g.push('\n');
        for (k, (name, schema)) in properties.iter().enumerate() {
            g += &format!("p{i}_{k}: {} v{i}_{k}\n", quoted(&format!("<parameter={name}>\n")));
            let end = quoted("\n</parameter>\n");
            let words = match schema.get("enum") { Some(J::Arr(e)) => e.iter().map(J::str).collect::<Option<Vec<_>>>(), _ => None };
            g += &match words {
                Some(words) if !words.is_empty() => format!("v{i}_{k}: ({}) {end}\n", words.iter().map(|w| quoted(w)).collect::<Vec<_>>().join(" | ")),
                _ if crate::tools::as_text(schema) => format!("v{i}_{k}[suffix={end}]: /(?s:.*)/\n"),
                _ => {
                    // what the schema refers to stands beside the parameters
                    let mut own = schema.clone();
                    if let J::Obj(o) = &mut own {
                        for key in ["$defs", "definitions"] { if let Some(d) = parameters.and_then(|p| p.get(key)) { o.push((key.into(), d.clone())); } }
                    }
                    format!("v{i}_{k}: j{i}_{k} {end}\nj{i}_{k}: %json {}\n", written(&own))
                }
            };
        }
    }
    g
}
