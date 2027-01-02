//! One model on two cards, each of which is an `Engine` that loads, tunes and checks itself as a small model. Either each holds some of the layers, and the first
//! hands the residual rows to the next. Or each holds some of the rows of every matrix, and after each matrix they trade what they made of the activation. The sums
//! of a row stay on one card and residual rows cross as fp32, so the bits are those of one card.
use super::*;
use relay::Relay;
use crate::gpu::{HostMem, TradeDims};
use cudarc::driver::{CudaEvent, CudaStream};
use std::cell::Cell;
use std::ops::Range;
use std::sync::{mpsc, Arc};

/// The rows of every matrix that one of two cards holds. K stays whole, and so does the residual.
#[derive(Clone, Debug)]
pub struct Share {
    /// the model
    whole: Box<Cfg>,
    hidden: Range<usize>,
    inter: Range<usize>,
    /// DeltaNet key heads, with the value heads that belong to them
    keys: Range<usize>,
    /// KV heads, with their query heads
    kv: Range<usize>,
    pub(super) vocab: Range<usize>,
}

/// `n` slots for two cards, of which the first has the share `first` of the speed: whole steps of BATCH_MAX for it, where there are enough.
pub fn shares(n: usize, first: f64) -> [usize; 2] {
    // the time of the card that needs longer
    let time = |a: &usize| (*a as f64 / first).max((n - a) as f64 / (1.0 - first));
    let a = if n > BATCH_MAX { (1..=(n - 1) / BATCH_MAX).map(|k| k * BATCH_MAX).min_by(|a, b| time(a).total_cmp(&time(b))).unwrap() } else { ((n as f64 * first).round() as usize).clamp(1, n - 1) };
    [a, n - a]
}

/// An activation that two cards make together.
#[derive(Clone, Copy)]
pub(super) enum Part { Heads, Attn, Inter, Hidden }
const PARTS: [Part; 4] = [Part::Heads, Part::Attn, Part::Inter, Part::Hidden];

fn times(r: &Range<usize>, n: usize) -> Range<usize> { r.start * n..r.end * n }

/// The rows `rows` of `all`, each `per` values.
pub(super) fn pick<T: Clone>(all: &[T], per: usize, rows: &[Range<usize>]) -> Vec<T> { rows.iter().map(|r| &all[times(r, per)]).collect::<Vec<_>>().concat() }

impl Share {
    pub(super) fn rows(&self) -> [&Range<usize>; 5] { [&self.hidden, &self.inter, &self.keys, &self.kv, &self.vocab] }
    /// This card's columns of an activation, and all of them.
    fn span(&self, p: Part) -> (Range<usize>, usize) {
        let w = &self.whole;
        match p {
            Part::Heads => (times(&self.keys, w.lin_heads / w.lin_k_heads * LIN_DK), w.lin_heads * LIN_DK),
            Part::Attn => (times(&self.kv, w.heads / w.kv_heads * D_HEAD), w.heads * D_HEAD),
            Part::Inter => (self.inter.clone(), w.inter),
            Part::Hidden => (self.hidden.clone(), w.hidden),
        }
    }
    /// Columns of the widest activation.
    pub(super) fn widest(&self) -> usize { PARTS.iter().map(|&p| self.span(p).1).max().unwrap() }
}

impl Cfg {
    /// The model that this card holds a share of.
    pub fn whole(&self) -> &Cfg { self.share.as_ref().map_or(self, |s| &s.whole) }

    /// The first KV head on this card.
    pub(super) fn first_kv(&self) -> usize { self.share.as_ref().map_or(0, |s| s.kv.start) }

    /// The first DeltaNet value head on this card.
    pub(super) fn first_head(&self) -> usize { self.share.as_ref().map_or(0, |s| s.keys.start * (self.lin_heads / self.lin_k_heads)) }

    /// The model cut in two by rows, with about `r` of them on the first card. None: it has too few heads.
    pub fn split(&self, r: f64) -> Option<[Cfg; 2]> {
        let cut = |n: usize, unit: usize| (((n / unit) as f64 * r).round() as usize).clamp(1, (n / unit - 1).max(1)) * unit;
        if self.lin_k_heads < 2 || self.kv_heads < 2 { return None; }
        // few KV heads: the cut whose busier card is done first
        let busy = |a: usize| (a as f64 / r).max((self.kv_heads - a) as f64 / (1.0 - r));
        let kv = (1..self.kv_heads).min_by(|&a, &b| busy(a).total_cmp(&busy(b)))?;
        let (hidden, inter, keys, vocab) = (cut(self.hidden, 64), cut(self.inter, 64), cut(self.lin_k_heads, 1), cut(self.vocab, 64));
        let one = |hidden: Range<usize>, inter: Range<usize>, keys: Range<usize>, kv: Range<usize>, vocab: Range<usize>| Cfg {
            inter: inter.len(), kv_heads: kv.len(), heads: kv.len() * (self.heads / self.kv_heads), lin_k_heads: keys.len(),
            lin_heads: keys.len() * (self.lin_heads / self.lin_k_heads), vocab: vocab.len(),
            share: Some(Share { whole: Box::new(self.clone()), hidden, inter, keys, kv, vocab }), ..self.clone()
        };
        Some([one(0..hidden, 0..inter, 0..keys, 0..kv, 0..vocab), one(hidden..self.hidden, inter..self.inter, keys..self.lin_k_heads, kv..self.kv_heads, vocab..self.vocab)])
    }

    /// The rows of a tensor that this card holds. None: all of them.
    pub fn rows_of(&self, name: &str) -> Option<Vec<Range<usize>>> {
        let s = self.share.as_ref()?;
        let (keys, heads) = (s.whole.lin_k_heads, times(&s.keys, self.lin_heads / self.lin_k_heads));
        let from = |at: usize, r: &Range<usize>| times(&(at + r.start..at + r.end), LIN_DK);
        Some(match name.split('.').rev().find(|p| *p != "weight")? {
            // q, k, v
            "in_proj_qkv" | "conv1d" => vec![from(0, &s.keys), from(keys, &s.keys), from(2 * keys, &heads)],
            "in_proj_z" => vec![from(0, &heads)],
            "A_log" | "dt_bias" => vec![heads],
            "out_proj" | "o_proj" | "down_proj" => vec![s.hidden.clone()],
            "gate_proj" | "up_proj" => vec![s.inter.clone()],
            "q_proj" => vec![times(&s.kv, s.whole.heads / s.whole.kv_heads * D_HEAD * 2)],
            "k_proj" | "v_proj" => vec![times(&s.kv, D_HEAD)],
            _ => return None,
        })
    }
}

/// What the kernels `trade`, `best_own` and `best_of` need: both cards launch the same exchanges in the same order, and their kernels wait for each other.
pub(super) struct Trade {
    f: [CudaFunction; 3],
    /// TradeState in ferrix.cu: the number of the last exchange per block, whether this card gave up, and the exchange to disturb
    state: CudaSlice<u32>,
    /// the best token of each row: this card's, and both
    best: RefCell<[CudaSlice<u32>; 2]>,
    /// where this card writes and reads in the host's memory, and the words that a side of it holds. 0: no other card yet, its own words stand in
    out: u64,
    from: u64,
    cap: usize,
}
const TRADE_BLOCKS: usize = 16;
const TRADE_HEAD: usize = 128;
/// Words per block of an exchange, and the most blocks: more were no faster on the RTX 3050 and the RTX 3060.
const TRADE_WORDS: usize = 1500;

impl Trade {
    pub(super) fn new(gpu: &Gpu, rows: usize) -> R<Self> {
        let s = &gpu.stream;
        Ok(Self { f: [gpu.func("trade")?, gpu.func("best_own")?, gpu.func("best_of")?], state: s.alloc_zeros(TRADE_BLOCKS + 2)?, best: RefCell::new([s.alloc_zeros(rows * 2)?, s.alloc_zeros(rows * 4)?]), out: 0, from: 0, cap: 0 })
    }

    /// `own` is this card's part [rows][r] of an activation of `width` words a row; it and the other card's go to `whole`. `way` as in TradeDims.
    #[allow(clippy::too_many_arguments)]
    fn run(&self, gpu: &Gpu, prof: &Prof, own: u64, r: Range<usize>, width: usize, whole: u64, rows: usize, way: i32) -> R {
        let other = width - r.len();
        let d = TradeDims { own: r.len() as i32, own_at: r.start as i32, other: other as i32, other_at: if r.start == 0 { r.end as i32 } else { 0 }, width: width as i32, rows: rows as i32, cap: self.cap as i32, way };
        let words = r.len().max(other) * rows;
        if self.out != 0 && words > self.cap { return Err(format!("an exchange of {words} words does not fit").into()); }
        prof.timed(gpu, "trade", (width * rows * 4) as u64, 0, || launch!(gpu, self.f[0], (div_ceil(words, TRADE_WORDS).min(TRADE_BLOCKS / 2), 1), 256, 0; &own, &whole, &self.out, &self.from, &self.state, &d))
    }
}

impl Core {
    /// `t` rows of the activation `p`. On a card with some of the rows of the matrices, `own` has some of its columns; it is then put together in `all`.
    pub(super) fn whole<'a>(&self, p: Part, own: &'a CudaSlice<u16>, all: &'a mut CudaSlice<u16>, t: usize) -> R<&'a CudaSlice<u16>> {
        let (Some(tr), Some(s)) = (&self.trade, &self.cfg.share) else { return Ok(own) };
        let ((r, width), st) = (s.span(p), &self.gpu.stream);
        tr.run(&self.gpu, &self.prof, own.device_ptr(st).0, r.start / 2..r.end / 2, width / 2, all.device_ptr(st).0, t, 3)?;
        Ok(all)
    }

    /// With the logits on two cards: the better of the two tokens in `next`, for `n` rows.
    pub(super) fn best(&self, logits: &CudaSlice<f32>, next: &mut CudaSlice<i32>, n: usize) -> R {
        let (Some(tr), Some(s)) = (&self.trade, &self.cfg.share) else { return Ok(()) };
        let (st, nv, at) = (&self.gpu.stream, self.cfg.vocab as i32, s.vocab.start as i32);
        let [own, two] = &mut *tr.best.borrow_mut();
        launch!(self.gpu, tr.f[1], (n, 1), 32, 0; logits, &*next, &nv, &at, &mut *own)?;
        let first = usize::from(s.vocab.start > 0) * 2;
        tr.run(&self.gpu, &self.prof, own.device_ptr(st).0, first..first + 2, 4, two.device_ptr(st).0, n, 3)?;
        launch!(self.gpu, tr.f[2], (n, 1), 32, 0; &*two, next)
    }
}

/// The card with the layers behind those of an engine, or with the other rows of the same ones.
pub(super) struct Next {
    pub(super) e: Engine,
    /// None: it has the other rows, which cross in `host`, or the whole model
    pipe: Option<Pipe>,
    /// both have the whole model
    pub(super) relay: Option<Relay>,
    host: Option<HostMem>,
    /// what a prefill call costs when nothing overlaps
    calls: Vec<CallRec>,
    /// flipped bits that were found on the way between the cards
    pub(super) flips: Cell<u64>,
}

impl Drop for Next {
    // kernels may still read the host's memory
    fn drop(&mut self) { let _ = self.e.sync(); }
}

/// Two cards that share the rows decode for two that each have some of the layers, which read the prompts: long prompts are read the fastest the one way,
/// answers written the other way. Where both have room for all layers, each has them all (Relay). The matrices are in the memory once where that is possible.
pub(super) struct Decoder {
    pub(super) e: Engine,
    /// the last step was one of its
    pub(super) last: bool,
    /// the way from the first card to the second, and back
    ways: [Way; 2],
}

struct Way {
    host: HostMem,
    /// two on the card that it comes from, one on the other
    sums: [CudaSlice<u64>; 3],
    from: usize,
}
/// Bytes that a way carries at once.
const WAY: usize = 16 << 20;

/// `len` bytes from one device address to another.
#[derive(Clone, Copy)]
struct Piece { from: u64, to: u64, len: usize }

impl Way {
    /// Copy the pieces from card `a` to card `b`, or within one card without `host`; summed on both sides, and again if the sums differ. Returns the number of
    /// tries that failed.
    // shortcut: the host's memory is filled and then emptied, not both at once; use two halves in turn when handing over takes more than 1% of reading a prompt
    fn carry(&mut self, a: &Core, b: &Core, across: bool, pieces: &[Piece]) -> R<usize> {
        use cudarc::driver::result::{memcpy_dtod_async, memcpy_dtoh_async, memcpy_htod_async};
        let (sa, sb) = (&a.gpu.stream, &b.gpu.stream);
        let mut failed = 0;
        let mut left: Vec<Piece> = pieces.iter().rev().copied().filter(|p| p.len > 0).collect();
        while !left.is_empty() {
            let (mut now, mut full) = (Vec::new(), 0);
            while let Some(p) = left.pop() {
                let len = p.len.min(WAY - full);
                if len > 0 { now.push(Piece { len, ..p }); }
                full += len;
                if len < p.len { left.push(Piece { from: p.from + len as u64, to: p.to + len as u64, len: p.len - len }); break; }
            }
            let mut tries = 0;
            loop {
                let host = self.host.words(WAY / 4);
                let (mut want, mut got) = (Vec::new(), Vec::new());
                for (core, s, sum, at, seen) in [(a, sa, 0, 0, &mut want), (b, sb, if across { 2 } else { 1 }, 1, &mut got)] {
                    core.gpu.ctx.bind_to_thread()?;
                    s.memset_zeros(&mut self.sums[sum])?;
                    let mut i = 0;
                    for p in &now {
                        let (n, blocks) = ((p.len / 4) as i64, div_ceil(p.len / 4, 256).min(4096));
                        let what = if at == 0 { p.from } else { p.to };
                        let part = &mut host[i..i + p.len / 4];
                        i += p.len / 4;
                        // SAFETY: the pieces are in range of their buffers, and the streams are waited for before `host` is used again
                        unsafe {
                            match (at, across) {
                                (0, true) => memcpy_dtoh_async(part, p.from, s.cu_stream())?,
                                (1, true) => memcpy_htod_async(p.to, part, s.cu_stream())?,
                                (0, false) => memcpy_dtod_async(p.to, p.from, p.len, s.cu_stream())?,
                                _ => {}
                            }
                        }
                        launch!(core.gpu, core.k.word_sum, (blocks, 1), 256, 0; &what, &n, &mut self.sums[sum])?;
                    }
                    *seen = s.clone_dtoh(&self.sums[sum])?;
                    s.synchronize()?;
                }
                if want == got { break; }
                tries += 1;
                eprintln!("ferrix: states handed to the decoder arrived wrong (try {tries} of {UPLOAD_TRIES})");
                if tries == UPLOAD_TRIES { return Err(format!("states handed to the decoder arrived wrong {UPLOAD_TRIES} times").into()); }
            }
            failed += tries;
        }
        Ok(failed)
    }
}

struct Pipe {
    link: Link,
    /// While the card still works on one call of a prompt, the rows of the call after it arrive here; the two buffers then change places.
    spare: CudaSlice<f32>,
    /// `spare` is the buffer that the decode graphs know as `h`
    turned: bool,
    /// the end of the launches that read `h`, and `spare`
    done: [Option<CudaEvent>; 2],
    /// milliseconds that one row takes from card to card
    hop_ms: f64,
}

/// The way from one card to the other. GeForce cards cannot read each other's memory, so everything crosses the host's, which can flip a bit (issues #64, #88):
/// each copy is summed on both cards.
struct Link {
    host: HostMem,
    sums: [CudaSlice<u64>; 2],
    /// copies into the second card run beside its launches
    side: Arc<CudaStream>,
    /// for pair-test: flip a bit of the next copy while it is in the host
    flip: bool,
}

impl Link {
    fn new(a: &Gpu, b: &Gpu, words: usize) -> R<Self> {
        Ok(Self { host: HostMem::new(a, words * 4)?, sums: [a.stream.alloc_zeros(1)?, b.stream.alloc_zeros(1)?], side: b.ctx.new_stream()?, flip: false })
    }

    /// Copy the first `n` values of `from` on card `a` to `to` on card `b`, whose own launches do not use `to` now. Returns when they are there and checked, with
    /// the number of tries that failed.
    fn send(&mut self, a: &Core, from: &CudaSlice<f32>, b: &Core, to: &mut CudaSlice<f32>, n: usize) -> R<usize> {
        let [sa, sb] = &mut self.sums;
        for attempt in 1..=UPLOAD_TRIES {
            let (sent, host) = (&a.gpu.stream, self.host.words(n));
            word_sum(&a.k.word_sum, sent, &from.slice(..n), sa)?;
            sent.memcpy_dtoh(&from.slice(..n), host)?;
            let want = sent.clone_dtoh(sa)?;
            sent.synchronize()?;
            if std::mem::take(&mut self.flip) { host[n / 2] = f32::from_bits(host[n / 2].to_bits() ^ 1 << 10); }
            self.side.memcpy_htod(host, &mut to.slice_mut(..n))?;
            word_sum(&b.k.word_sum, &self.side, &to.slice(..n), sb)?;
            let got = self.side.clone_dtoh(sb)?;
            self.side.synchronize()?;
            if want == got { return Ok(attempt - 1); }
            eprintln!("ferrix: the copy from card to card arrived wrong (try {attempt} of {UPLOAD_TRIES})");
        }
        Err(format!("the copy from card to card arrived wrong {UPLOAD_TRIES} times").into())
    }
}

fn word_sum(f: &CudaFunction, s: &Arc<CudaStream>, x: &CudaView<f32>, sum: &mut CudaSlice<u64>) -> R {
    s.memset_zeros(sum)?;
    let n = x.len() as i64;
    let cfg = cudarc::driver::LaunchConfig { grid_dim: (div_ceil(x.len(), 256).min(4096) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    unsafe { s.launch_builder(f).arg(x).arg(&n).arg(sum).launch(cfg)?; }
    Ok(())
}

/// Ends of the prefill calls of a prompt of `len` tokens on two cards, where the first reads call i + 1 while the second does call i: the chunk with which the
/// second is done first, by the calls measured on each (`a`, `b`) and the `hop` milliseconds that a token takes from one to the other.
pub fn plan_pair(len: usize, a: &[CallRec], b: &[CallRec], hop: f64) -> Vec<usize> {
    let ms = |calls: &[CallRec], pos: usize, t: usize| { let c = &calls[(t.div_ceil(CHUNK_STEP) - 1).min(calls.len() - 1)]; c.ms + c.ms_per_ki * pos as f64 / 1024.0 };
    let done = |ends: &[usize]| {
        let (mut pos, mut ta, mut tb) = (0, 0.0, 0.0f64);
        for &end in ends {
            ta += ms(a, pos, end - pos) + hop * (end - pos) as f64;
            tb = tb.max(ta) + ms(b, pos, end - pos);
            pos = end;
        }
        tb
    };
    (1..=a.len().min(b.len())).map(|i| chunk_ends(len, i * CHUNK_STEP)).map(|ends| (done(&ends), ends)).min_by(|x, y| x.0.total_cmp(&y.0)).expect("a measured call").1
}

/// Engine::window on two cards with layers each: equal calls, where the second card does one while the first does the next. The shortest call if none fits.
pub fn overlapped(a: &[CallRec], b: &[CallRec], hop: f64, ms: f64, pos: usize) -> Option<(usize, usize, f64)> {
    let at = |c: &CallRec| c.ms + c.ms_per_ki * pos as f64 / 1024.0;
    let all = a.iter().zip(b).map(|(x, y)| {
        let (ta, tb) = (at(x) + hop * x.tokens as f64, at(y));
        let more = ((ms - ta - tb) / ta.max(tb)).max(0.0).floor();
        (1 + more as usize, x.tokens, ta + tb + more * ta.max(tb))
    });
    let first = all.clone().next()?;
    Some(all.filter(|w| w.2 <= ms).max_by_key(|w| w.0 * w.1).unwrap_or(first))
}

/// What the prefill buffers (Bufs) take per token of a call.
fn call_bytes(c: &Cfg) -> usize {
    let (lh, hv, kv) = (c.lin_heads, c.heads * D_HEAD, c.kv_heads * D_HEAD);
    let fp16 = 2 * c.hidden + 2 * c.conv_dim() + 3 * lh * LIN_DK + 4 * lh + 5 * hv + 2 * kv + 3 * c.inter + c.share.as_ref().map_or(0, |s| s.widest());
    let fp32 = 1 + c.hidden + 5 * lh * LIN_DK + 3 * lh + 64 * lh;
    2 * fp16 + 4 * fp32
}

/// How two cards run a model. In FERRIX_PAR: `one:<card>`, `pipe:<layers>`, `rows:<32nds>`, `both:<layers>:<32nds>`, `turns:<32nds>`, or a start of that for the best
/// of a kind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Layout {
    /// all of it on this card
    One(usize),
    /// this many layers on the first card, the others on the second
    Pipe(usize),
    /// about this many 32nds of the rows of every matrix on the first card
    Rows(usize),
    /// `Pipe` reads the prompts and `Rows` writes the answers
    Both(usize, usize),
    /// each card has the whole model and reads some of the calls of a prompt (Relay), and `Rows` writes the answers
    Turns(usize),
}

impl std::fmt::Display for Layout {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self { Layout::One(c) => write!(f, "one:{c}"), Layout::Pipe(k) => write!(f, "pipe:{k}"), Layout::Rows(n) => write!(f, "rows:{n}"), Layout::Both(k, n) => write!(f, "both:{k}:{n}"), Layout::Turns(n) => write!(f, "turns:{n}") }
    }
}

impl Layout {
    fn describe(&self, layers: usize, names: [&str; 2]) -> String {
        let [a, b] = names;
        let pipe = |k: usize| format!("layers 1 to {k} on the {a}, {} to {layers} on the {b}", k + 1);
        let rows = |n: usize| format!("{n} of 32 rows of every matrix on the {a}, the others on the {b}");
        match *self { Layout::One(c) => format!("the {} alone", names[c]), Layout::Pipe(k) => pipe(k), Layout::Rows(n) => rows(n), Layout::Both(k, n) => format!("prompts: {}; answers: {}", pipe(k), rows(n)), Layout::Turns(n) => format!("prompts: both read parts of the text in turns; answers: {}", rows(n)) }
    }
    fn is(&self, only: &str) -> bool { let s = self.to_string(); s == only || s.starts_with(&format!("{only}:")) }
}

/// A card as the choice of a layout sees it: free bytes, GB/s of its memory and fp32 TFLOP/s by its data sheet.
#[derive(Clone, Copy, Debug)]
pub struct Card { pub free: usize, pub gbs: f64, pub tflops: f64 }

/// Milliseconds that all exchanges between two cards with shared rows take for a decoded token, and for a token of a prompt.
#[derive(Clone, Copy, Debug)]
pub struct Trades { pub token: f64, pub prompt: f64 }

/// What a layout should do: tokens of context per slot, whether they are enough, and milliseconds for a prompt of ASK tokens with an answer of ANSWER.
#[derive(Clone, Copy, Debug)]
pub struct Plan { pub layout: Layout, pub ctx: usize, pub fits: bool, pub ms: f64 }
const ASK: usize = 1024;
const ANSWER: usize = 256;
/// How many times faster a single answer is with guesses. Measured with the 0.8B, the 2B and the 4B: 1.7 to 2.1.
const GUESSED: f64 = 1.7;
/// What the RTX 3050 and the RTX 3060 reach with the 0.8B and the 4B: share of the memory's GB/s in decode, prefill TFLOP/s per TFLOP/s of the data sheet, and
/// milliseconds of small launches per layer and decoded token.
const DECODE_GBS: f64 = 0.92;
const PREFILL_FLOPS: f64 = 1.8;
const LAYER_MS: f64 = 0.02;
/// Two cards must beat one by this much.
const TWO_CARDS: f64 = 1.05;
/// Up to this ratio of the estimates of one card and two, a timed run of both decides. On the test machine the estimates were at most 3% off.
const CLOSE: f64 = 1.2;

/// The plan that the best one has to be timed against: the best of one card if that takes two, or of two if it takes one, when the estimates are close.
pub fn rival(plans: &[Plan]) -> Option<Plan> {
    let one = |p: &Plan| matches!(p.layout, Layout::One(_));
    let best = plans.first()?;
    plans.iter().find(|p| p.fits && one(p) != one(best)).filter(|p| best.fits && p.ms <= best.ms * CLOSE).copied()
}

/// Every way to run a model on two cards, the best first. That is the fastest of those with `want` tokens of context in each of `slots`; without a wish, with as
/// much as the better card holds alone, so that a second card takes nothing away, or when neither holds the model, with the most there is. `only`: FERRIX_PAR.
/// `ahead`: what the layer that guesses takes on a card, if there is one. It makes a single answer faster, and those of several requests hardly.
#[allow(clippy::too_many_arguments)]
pub fn plans(tensors: &BTreeMap<String, crate::weights::TensorInfo>, cfg: &Cfg, cards: [Card; 2], trades: Trades, slots: usize, want: Option<usize>, only: Option<&str>, ahead: Option<usize>) -> Vec<Plan> {
    let q8 = q8_mixers(tensors);
    let auto = ((cards[0].gbs / (cards[0].gbs + cards[1].gbs) * 32.0).round() as usize).clamp(1, 31);
    // a share of 32nds is only tried when it was asked for
    let shares: Vec<usize> = if only.is_some_and(|o| o.contains(':')) { (1..32).collect() } else { vec![auto] };
    // without the layer that guesses, which is behind the others
    let named: Vec<(&str, &crate::weights::TensorInfo, usize)> = tensors.iter().filter(|(n, _)| layer_of(n).is_none_or(|i| i < cfg.layers)).filter_map(|(n, t)| Some((n.strip_prefix("model.language_model.")?, t, card_bytes(n, t.dtype, &t.shape, true, q8)))).collect();
    let (mut whole, mut flops, mut table) = (vec![0usize; cfg.layers], vec![0f64; cfg.layers], 0);
    for &(n, t, b) in &named { match layer_of(&format!(".{n}")) { Some(i) => { whole[i] += b; flops[i] += 2.0 * t.numel() as f64; } None => table += b } }
    let gbs = cards.map(|c| c.gbs * DECODE_GBS * 1e6); // bytes per ms
    let speed = cards.map(|c| c.tflops * PREFILL_FLOPS * 1e9 / ASK as f64);
    let lin = |r: &Range<usize>| cfg.linear[r.clone()].iter().filter(|l| **l).count();
    let state = |c: &Cfg, r: &Range<usize>, saved: usize| lin(r) * ((1 + saved) * (c.conv_dim() * 6 + c.lin_heads * LIN_DK * LIN_DK * 4) + c.lin_heads * DN_TAIL * 4);
    // context on a card: the layers `r` whole or all of them by `c`'s rows (`own` bytes) read prompts, and `d` decodes, with `more` bytes of its own
    let ctx = |card: usize, c: &Cfg, r: &Range<usize>, own: usize, d: Option<(&Cfg, usize)>| {
        let kv = kv_bytes(c, r.len() - lin(r)) + d.map_or(0, |(d, _)| kv_bytes(d, cfg.layers - lin(&(0..cfg.layers)) - (r.len() - lin(r))));
        let held = VRAM_RESERVE + table + own + slots * state(c, r, SAVED_STATES) + TMAX * call_bytes(c) + d.map_or(0, |(d, more)| more + slots * state(d, &(0..cfg.layers), 0) + CHUNK_STEP * call_bytes(d));
        (cards[card].free.saturating_sub(held) / (kv * slots)).min(cfg.max_pos)
    };
    let (all, layers_ms) = (0..cfg.layers, cfg.layers as f64 * LAYER_MS);
    let mut out = Vec::new();
    let sum = |v: &[usize]| v.iter().sum::<usize>();
    let total = |prompt: f64, token: f64| prompt + ANSWER as f64 * token;
    let guessed = if ahead.is_some() && slots == 1 { GUESSED } else { 1.0 };
    for c in 0..2 {
        let token = (sum(&whole) + table) as f64 / gbs[c] + layers_ms;
        let ms = total(flops.iter().sum::<f64>() / speed[c], token / guessed);
        out.push(Plan { layout: Layout::One(c), ctx: ctx(c, cfg, &all, sum(&whole) + ahead.unwrap_or(0), None), fits: false, ms });
    }
    // each card needs layers of both kinds, for its tuning
    let both_kinds = |r: Range<usize>| (1..r.len()).contains(&lin(&r));
    let cuts: Vec<usize> = (1..cfg.layers).filter(|&k| both_kinds(0..k) && both_kinds(k..cfg.layers)).collect();
    // four calls, of which the second card reads one while the first reads the next
    let read = |k: usize| { let (a, b) = (flops[..k].iter().sum::<f64>() / speed[0], flops[k..].iter().sum::<f64>() / speed[1]); (a + b + 3.0 * a.max(b)) / 4.0 };
    for &k in &cuts {
        let token = sum(&whole[..k]) as f64 / gbs[0] + (sum(&whole[k..]) + table) as f64 / gbs[1] + layers_ms;
        let room = ctx(0, cfg, &(0..k), sum(&whole[..k]), None).min(ctx(1, cfg, &(k..cfg.layers), sum(&whole[k..]), None));
        out.push(Plan { layout: Layout::Pipe(k), ctx: room, fits: false, ms: total(read(k), token) * TWO_CARDS });
    }
    for n in shares {
        let Some(split) = cfg.split(n as f64 / 32.0) else { continue };
        // per card: its rows of each layer, those that it cannot take from the whole matrices beside them, and its rows of the lm_head
        let part = |c: &Cfg| {
            let (mut rows, mut copied, mut head) = (vec![0usize; cfg.layers], vec![0usize; cfg.layers], (0, 0));
            for &(n, t, b) in &named {
                let kept = t.shape.len() == 2 && keeps_planes(n, t.dtype, t.shape[0], t.shape[1], true, q8);
                match (layer_of(&format!(".{n}")), c.rows_of(n)) {
                    (Some(i), Some(r)) => { let b = b / t.shape[0] * r.iter().map(|r| r.len()).sum::<usize>(); rows[i] += b; if kept || r.len() > 1 || t.shape.len() != 2 { copied[i] += b; } }
                    (Some(i), None) => { rows[i] += b; copied[i] += b; }
                    (None, _) if t.shape.len() == 2 => { let b = b / t.shape[0] * c.vocab; head = (b, if kept { b } else { 0 }); }
                    _ => {}
                }
            }
            (rows, copied, head)
        };
        let parts = [part(&split[0]), part(&split[1])];
        let token = (0..2).map(|c| (sum(&parts[c].0) + parts[c].2 .0) as f64 / gbs[c]).fold(0.0, f64::max) + layers_ms + trades.token;
        let token = token / guessed;
        let prompt = (0..2).map(|c| sum(&parts[c].0) as f64 / sum(&whole) as f64 * flops.iter().sum::<f64>() / speed[c]).fold(0.0, f64::max) + ASK as f64 * trades.prompt;
        let room = (0..2).map(|c| ctx(c, &split[c], &all, sum(&parts[c].0) + parts[c].2 .1 + ahead.unwrap_or(0), None)).min().unwrap();
        out.push(Plan { layout: Layout::Rows(n), ctx: room, fits: false, ms: total(prompt, token) * TWO_CARDS });
        let room = (0..2).map(|c| ctx(c, cfg, &all, sum(&whole), Some((&split[c], sum(&parts[c].1) + parts[c].2 .1 + ahead.unwrap_or(0))))).min().unwrap();
        let [a, b] = speed.map(|s| flops.iter().sum::<f64>() / s);
        out.push(Plan { layout: Layout::Turns(n), ctx: room, fits: false, ms: total(a * b / (a + b), token) * TWO_CARDS });
        for &k in &cuts {
            let room = [0..k, k..cfg.layers].into_iter().enumerate().map(|(c, r)| {
                let more = (0..cfg.layers).map(|i| if r.contains(&i) { parts[c].1[i] } else { parts[c].0[i] }).sum::<usize>() + parts[c].2 .1 + ahead.unwrap_or(0);
                ctx(c, cfg, &r, sum(&whole[r.clone()]), Some((&split[c], more)))
            }).min().unwrap();
            out.push(Plan { layout: Layout::Both(k, n), ctx: room, fits: false, ms: total(read(k), token) * TWO_CARDS });
        }
    }
    let most = |p: &[Plan]| p.iter().map(|p| p.ctx).max().unwrap_or(0);
    let need = want.unwrap_or(Some(most(&out[..2])).filter(|&c| c >= TMAX).unwrap_or(most(&out)));
    if let Some(o) = only { out.retain(|p| p.layout.is(o)); }
    let need = need.min(most(&out));
    for p in &mut out { p.fits = p.ctx >= need; }
    // those with room by time, then the others by room
    out.sort_by(|a, b| b.fits.cmp(&a.fits).then(if a.fits || b.fits { a.ms.total_cmp(&b.ms) } else { b.ctx.cmp(&a.ctx) }));
    out
}

/// Time the exchanges of a model's activations between two cards, before anything is loaded.
fn time_trades(gpus: &[Gpu; 2], split: &[Cfg; 2]) -> R<Trades> {
    const ROWS: usize = 64;
    let s = split[0].share.as_ref().ok_or("no rows to share")?;
    let cap = ROWS * s.widest() / 2;
    let side = (cap + TRADE_HEAD) as u64 * 4;
    let host = HostMem::new(&gpus[0], 4 * side as usize)?;
    let mut cards = Vec::new();
    for (i, (g, c)) in gpus.iter().zip(split).enumerate() {
        let mut t = Trade::new(g, 1)?;
        (t.out, t.from, t.cap) = (host.at() + 2 * side * i as u64, host.at() + 2 * side * (1 - i as u64), cap);
        cards.push((g, c.share.as_ref().ok_or("no rows to share")?, t, g.stream.alloc_zeros::<u16>(2 * cap)?, g.stream.alloc_zeros::<u16>(2 * cap)?));
    }
    let prof = Prof::default();
    let mut time = |rows: usize, layers: usize| -> R<f64> {
        let t = Instant::now();
        for _ in 0..layers {
            for p in [Part::Heads, Part::Hidden, Part::Inter, Part::Hidden] {
                for (g, s, t, own, all) in &mut cards {
                    let (r, w) = s.span(p);
                    t.run(g, &prof, own.device_ptr(&g.stream).0, r.start / 2..r.end / 2, w / 2, all.device_ptr(&g.stream).0, rows, 3)?;
                }
            }
        }
        for c in &cards { c.0.stream.synchronize()?; }
        Ok(t.elapsed().as_secs_f64() * 1e3 / (rows * layers) as f64 * s.whole.layers as f64)
    };
    let mut best = |rows: usize| -> R<f64> { let mut ms = f64::INFINITY; for _ in 0..4 { ms = ms.min(time(rows, 8)?); } Ok(ms) };
    Ok(Trades { token: best(1)?, prompt: best(ROWS)? })
}

/// The other card failed before the two agreed on a context; its own message says why.
const LEFT: &str = "the other card could not load its layers";

impl Engine {
    /// Load the model on the better of two cards, or on both. A layout that turns out not to fit makes way for the next.
    pub(super) fn load_pair(st: &Weights, cfg: &Cfg, gpus: [Gpu; 2], max_ctx: Option<usize>, chunk: Option<usize>, nslots: usize, only: Option<&str>) -> R<Self> {
        // without tensor cores a card runs other kernels, which round differently
        let only = if gpus.iter().all(Gpu::tc_capable) { only } else { Some("one") };
        let mut cards = [Card { free: 0, gbs: 0.0, tflops: 0.0 }; 2];
        for (c, g) in cards.iter_mut().zip(&gpus) { *c = Card { free: g.vram_free()?, gbs: g.info.peak_bw_gbs, tflops: g.info.peak_fp32_tflops }; }
        let trades = match cfg.split(cards[0].gbs / (cards[0].gbs + cards[1].gbs)) { Some(s) => time_trades(&gpus, &s)?, None => Trades { token: 0.0, prompt: 0.0 } };
        let ahead = draft::Names::of(st, cfg).map(|n| n.bytes(st, q8_mixers(&st.tensors)));
        let plans = plans(&st.tensors, cfg, cards, trades, nslots, max_ctx, only, ahead);
        if plans.is_empty() { return Err(format!("FERRIX_PAR={}: expected one, pipe, rows, both or turns, or one of them with numbers, as pipe:<layers of the first card>, rows:<32nds of the rows on the first card>, both:<layers>:<32nds>, turns:<32nds>", only.unwrap_or("")).into()); }
        let names = [gpus[0].info.name.as_str(), &gpus[1].info.name];
        let load = |p: &Plan| -> R<Self> {
            // what an engine before this one freed
            for g in &gpus { g.stream.synchronize()?; }
            eprintln!("ferrix: {} (an exchange between the cards takes {:.0} us; {} should hold {} tokens of context)", p.layout.describe(cfg.layers, names), trades.token * 1e3 / (4 * cfg.layers) as f64, p.layout, p.ctx);
            match p.layout {
                Layout::One(c) => Self::load_part(st, cfg.clone(), gpus[c].clone(), None, max_ctx, chunk, true, nslots, &|ctx| Ok(ctx)),
                l => Self::load_two(st, cfg, gpus.clone(), max_ctx, chunk, nslots, l),
            }
        };
        let mut order: Vec<Plan> = plans.iter().take(3).copied().collect();
        if let (None, Some(other)) = (only, rival(&plans)) {
            // the estimates are close: time both, once, and keep the choice next to the tuning tables
            let file = tune_cache_path(&gpus[0].info, cfg, nslots).map(|p| p.with_extension(format!("with-{}.json", names[1].replace(|c: char| !c.is_ascii_alphanumeric(), "_"))));
            // the numbers of a layout can move by one from launch to launch, with the measured exchange
            let kind = |p: &Plan| p.layout.to_string().split(':').next().unwrap_or("").to_string();
            let pair = format!("{} or {}, {max_ctx:?}{}", kind(&order[0]).min(kind(&other)), kind(&order[0]).max(kind(&other)), if ahead.is_some() { ", guesses on both" } else { "" });
            let kept = file.as_ref().and_then(|p| std::fs::read_to_string(p).ok()).and_then(|t| serde_json::from_str::<Value>(&t).ok()).filter(|v| v["between"] == pair.as_str());
            let better = match kept {
                Some(v) => v["best"] == kind(&other).as_str(),
                None => {
                    let theirs = load(&other).and_then(|mut e| e.trial());
                    match (load(&order[0]).and_then(|mut e| e.trial().map(|t| (e, t))), theirs) {
                        (Ok((e, ours)), Ok(theirs)) => {
                            eprintln!("ferrix: a prompt of {ASK} tokens with an answer of {ANSWER}: {:.0} ms with {}, {:.0} ms with {}", ours.0, order[0].layout, theirs.0, other.layout);
                            if ours.1 != theirs.1 { eprintln!("ferrix: one card and two gave other logits; one card is used"); }
                            let better = if ours.1 != theirs.1 { matches!(other.layout, Layout::One(_)) } else { theirs.0 < ours.0 };
                            if let Some(p) = file.as_ref().filter(|_| ours.0 > 0.0) {
                                if let Some(dir) = p.parent() { std::fs::create_dir_all(dir)?; }
                                let row = serde_json::json!({"between": pair, "best": kind(if better { &other } else { &order[0] }), "ms": [ours.0, theirs.0]});
                                std::fs::write(p, format!("{row}\n"))?;
                            }
                            if !better { return Ok(e); }
                            better
                        }
                        (Ok((e, _)), Err(why)) => { eprintln!("ferrix: {}: {why}", other.layout); return Ok(e); }
                        (Err(why), theirs) => { eprintln!("ferrix: {}: {why}", order[0].layout); theirs.is_ok() }
                    }
                }
            };
            if better { order.insert(0, other); }
        }
        let mut failed = None;
        for (i, p) in order.iter().enumerate() {
            match load(p) {
                Ok(e) => return Ok(e),
                Err(e) => { if i + 1 < order.len() { eprintln!("ferrix: {}: {e}; trying the next layout", p.layout); } failed.get_or_insert(e); }
            }
        }
        Err(failed.unwrap())
    }

    /// The engines of a server. A step takes BATCH_MAX requests at most, so with more slots than that two cards do more with a copy of the model on each, where
    /// both have room for it: the slots are shared out by the speed of their memory. Up to that number, and for models with experts, there is one engine as
    /// `load_slots` makes it: each copy would read all weights for fewer requests.
    pub fn load_copies(dir: &Path, max_ctx: Option<usize>, chunk: Option<usize>, nslots: usize) -> R<Vec<Self>> {
        read_ahead(dir);
        let (gpus, par) = (Gpu::select_all()?, std::env::var("FERRIX_PAR").ok()); // FERRIX_PAR=copies: with fewer slots too, for tests
        let copies = par.as_deref() == Some("copies");
        if gpus.len() == 2 && nslots > 1 && (copies || par.is_none() && nslots > BATCH_MAX) {
            let st = Weights::open_to_load(dir)?;
            let cfg = Cfg::load(dir, &st)?;
            if cfg.moe.is_none() {
                let slots = shares(nslots, gpus[0].info.peak_bw_gbs / (gpus[0].info.peak_bw_gbs + gpus[1].info.peak_bw_gbs));
                match Self::two_copies(&st, &cfg, &gpus, max_ctx, chunk, slots) {
                    Ok(both) => {
                        eprintln!("ferrix: a copy of the model on each card, with {} and {} slots", slots[0], slots[1]);
                        return Ok(both);
                    }
                    Err(e) => eprintln!("ferrix: no copy of the model on each card: {e}"),
                }
            }
            if copies { return Err("FERRIX_PAR=copies: not possible here".into()); }
        }
        Ok(vec![Self::load_on(dir, max_ctx, chunk, nslots, gpus, par.as_deref())?])
    }

    fn two_copies(st: &Weights, cfg: &Cfg, gpus: &[Gpu], max_ctx: Option<usize>, chunk: Option<usize>, slots: [usize; 2]) -> R<Vec<Self>> {
        let ((ta, ra), (tb, rb)) = (mpsc::channel(), mpsc::channel());
        let load = |i: usize, tell: mpsc::Sender<usize>, hear: mpsc::Receiver<usize>| {
            let gpu = gpus[i].clone();
            move || {
                // a request gets the same on both, so the smaller context counts
                let agree = |mine: usize| -> R<usize> { Ok(mine.min(tell.send(mine).ok().and_then(|_| hear.recv().ok()).ok_or(LEFT)?)) };
                Self::load_part(st, cfg.clone(), gpu, None, max_ctx, chunk, true, slots[i], &agree).and_then(|mut e| e.graph_identity().map(|_| e)).map_err(|e| e.to_string())
            }
        };
        let (first, second) = (load(0, ta, rb), load(1, tb, ra));
        let (a, b) = std::thread::scope(|s| {
            let b = s.spawn(second);
            (first(), b.join().unwrap_or_else(|_| Err("the second card's loader stopped".into())))
        });
        match (a, b) {
            (Ok(a), Ok(b)) => Ok(vec![a, b]),
            (Err(e), Err(other)) if e == LEFT => Err(other.into()),
            (Err(e), _) | (_, Err(e)) => Err(e.into()),
        }
    }

    /// Milliseconds for a prompt of ASK tokens with an answer of ANSWER, and a hash of the last logits.
    fn trial(&mut self) -> R<(f64, u64)> {
        use std::hash::Hasher;
        const STEPS: usize = 24;
        let toks: Vec<u32> = (0..(ASK + STEPS) as u32).map(|i| (i * 7919 + 1) % 4096).collect();
        if self.core.max_ctx < toks.len() { return Ok((0.0, 0)); } // too short to tell, and too short to matter
        self.guesses(false); // these tokens are noise
        let (mut prompt, mut steps) = (f64::INFINITY, Vec::new());
        for _ in 0..3 {
            self.reset(0)?;
            self.sync()?;
            let t = Instant::now();
            self.prefill(0, &toks[..ASK], None)?;
            self.read_token()?;
            prompt = prompt.min(t.elapsed().as_secs_f64() * 1e3);
        }
        for (i, &tok) in toks[ASK..].iter().enumerate() {
            let t = Instant::now();
            self.forward_decode(0, tok, ASK + i)?;
            self.read_token()?;
            steps.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for x in self.read_logits()? { h.write_u32(x.to_bits()); }
        self.reset(0)?;
        self.guesses(true);
        let faster = if self.can_guess() && self.slots.len() == 1 { GUESSED } else { 1.0 };
        // the first ones capture the graph and hand over the states
        Ok((prompt + ANSWER as f64 * median(&mut steps[8..]) / faster, h.finish()))
    }

    /// Load the model on two cards, which do so side by side. The first has the first layers, or the first rows of every matrix.
    fn load_two(st: &Weights, cfg: &Cfg, gpus: [Gpu; 2], max_ctx: Option<usize>, chunk: Option<usize>, nslots: usize, layout: Layout) -> R<Self> {
        let (layers, rows) = match layout { Layout::Pipe(k) => (Some(k), None), Layout::Rows(n) => (None, Some(n)), Layout::Both(k, n) => (Some(k), Some(n)), Layout::Turns(n) => (None, Some(n)), Layout::One(_) => return Err("one card only".into()) };
        let turns = matches!(layout, Layout::Turns(_));
        let by_layers = if turns { Some([cfg.clone(), cfg.clone()]) } else { layers.map(|n| [cfg.part(0..n), cfg.part(n..cfg.layers)]) };
        let by_rows = rows.map(|n| cfg.split(n as f64 / 32.0).ok_or("this model has too few heads for two cards")).transpose()?;
        // the engine that reads prompts, and with both layouts the one that decodes
        let (read, decode) = match (by_layers, by_rows) { (Some(l), r) => (l, r), (None, Some(r)) => (r, None), _ => return Err("no layout".into()) };
        // each tells the other what context it has room for: without a wish the smaller one counts, else both hold what was asked for
        let ((ta, ra), (tb, rb)) = (mpsc::channel(), mpsc::channel());
        let load = |cfg: Cfg, decode: Option<Cfg>, gpu: Gpu, tell: mpsc::Sender<usize>, hear: mpsc::Receiver<usize>| {
            move || {
                let agree = |mine: usize| -> R<usize> {
                    let other = tell.send(mine).ok().and_then(|_| hear.recv().ok()).ok_or(LEFT)?;
                    Ok(if max_ctx.is_some() { mine.max(other) } else { mine.min(other) })
                };
                let one = || -> R<(Engine, Option<Engine>)> {
                    let Some(rows) = decode else { return Ok((Self::load_part(st, cfg, gpu, None, max_ctx, chunk, layers.is_none(), nslots, &agree)?, None)) };
                    let mut e = Self::begin(st, cfg, gpu.clone(), chunk, false, nslots, Beside::Decoder)?;
                    let mut d = Self::begin(st, rows, gpu, None, true, nslots, Beside::Reader(&e))?;
                    let ctx = agree(e.room(max_ctx, Some(&d))?)?;
                    e.open(ctx, None)?;
                    d.open(ctx, Some(&e))?;
                    e.tune(chunk)?;
                    d.tune(None)?;
                    Ok((e, Some(d)))
                };
                one().map_err(|e| e.to_string())
            }
        };
        let [ga, gb] = gpus;
        let [ca, cb] = read;
        let [da, db] = decode.map_or([None, None], |d| d.map(Some));
        let (first, second) = (load(ca, da, ga, ta, rb), load(cb, db, gb, tb, ra));
        let (a, b) = std::thread::scope(|s| {
            let b = s.spawn(second);
            (first(), b.join().unwrap_or_else(|_| Err("the second card's loader stopped".into())))
        });
        match (a, b) {
            (Ok((a, None)), Ok((b, None))) if layers.is_none() => Self::join_rows(a, b),
            (Ok((a, da)), Ok((b, db))) => {
                let mut e = if turns { Self::in_turns(a, b)? } else { Self::chain(a, b)? };
                if let (Some(a), Some(b)) = (da, db) {
                    let (x, y) = (e.core.gpu.clone(), b.core.gpu.clone());
                    let way = |x: &Gpu, y: &Gpu, from: usize| -> R<Way> { Ok(Way { host: HostMem::new(x, WAY)?, sums: [x.stream.alloc_zeros(1)?, x.stream.alloc_zeros(1)?, y.stream.alloc_zeros(1)?], from }) };
                    e.decoder = Some(Box::new(Decoder { e: Self::join(a, b)?, last: false, ways: [way(&x, &y, 0)?, way(&y, &x, 1)?] }));
                }
                Ok(e)
            }
            (Err(e), Err(other)) if e == LEFT => Err(other.into()),
            (Err(e), _) | (_, Err(e)) => Err(e.into()),
        }
    }

    /// Prefill calls that both can take, and no graphs: those were captured as whole models, with an embedding and logits each.
    fn level(a: &mut Engine, b: &mut Engine) -> usize {
        let rows = a.core.tmax.min(b.core.tmax);
        for e in [a, b] {
            e.core.tmax = rows;
            for s in &mut e.slots { s.graphs = [None, None]; }
            if let Some(d) = &mut e.draft { d.graphs_gone(); }
            if let Some(bt) = &mut e.batch { bt.graphs = Default::default(); }
        }
        rows
    }

    /// Two engines with the rows of one model as one.
    fn join(mut a: Engine, mut b: Engine) -> R<Self> {
        let rows = Self::level(&mut a, &mut b);
        let s = a.core.cfg.share.as_ref().ok_or("no rows to share")?;
        let (most, inter) = (PARTS.iter().map(|&p| { let (r, w) = s.span(p); r.len().max(w - r.len()) / 2 }).max().unwrap(), s.span(Part::Inter).1);
        let step = |c: &Cfg, linear: bool| (if linear { s.span(Part::Heads).1 } else { s.span(Part::Attn).1 }) + 2 * c.hidden + inter;
        let traded: usize = s.whole.linear.iter().map(|&l| step(&s.whole, l)).sum(); // values per token in all layers
        let cap = (rows * most).max(a.step_rows() * s.whole.vocab);
        let side = cap + TRADE_HEAD;
        let host = HostMem::new(&a.core.gpu, 4 * side * 4)?;
        let at = [host.at(), host.at() + 2 * side as u64 * 4];
        for (e, [out, from]) in [(&mut a, at), (&mut b, [at[1], at[0]])] {
            let t = e.core.trade.as_mut().ok_or("no rows to share")?;
            (t.out, t.from, t.cap) = (out, from, cap);
        }
        a.next = Some(Box::new(Next { e: b, pipe: None, relay: None, host: Some(host), calls: Vec::new(), flips: Cell::new(0) }));
        // each card timed its calls alone, so the exchanges come on top
        let trade = |e: &mut Engine| -> R { let Engine { core: c, b, .. } = e; c.whole(Part::Inter, &b.ma, &mut b.all, rows)?; c.gpu.stream.synchronize()?; Ok(()) };
        let mut ms = f64::INFINITY;
        for _ in 0..3 {
            let t = Instant::now();
            a.both(trade, trade)?;
            ms = ms.min(t.elapsed().as_secs_f64() * 1e3 / (rows * inter) as f64 * traded as f64);
        }
        a.settle()?;
        let n = a.next.as_mut().unwrap();
        n.calls = a.core.calls.iter().zip(&n.e.core.calls).map(|(x, y)| CallRec { tokens: x.tokens, ms: x.ms.max(y.ms) + ms * x.tokens as f64, ms_per_ki: x.ms_per_ki.max(y.ms_per_ki) }).collect();
        Ok(a)
    }

    /// `join` for two that read prompts too. Only now can they tell whether the cut of a prompt leaves its bits alone.
    fn join_rows(a: Engine, b: Engine) -> R<Self> {
        const LEN: usize = 2 * CHUNK_REF;
        let mut a = Self::join(a, b)?;
        let n = a.next.as_ref().ok_or("one card only")?;
        if n.calls.len() * CHUNK_STEP < LEN || a.core.max_ctx < LEN || a.same_cuts(LEN, [0, CHUNK_STEP].into_iter())? { return Ok(a); }
        a.core.calls.clear();
        a.next.as_mut().ok_or("one card only")?.calls.clear();
        Ok(a)
    }

    /// This engine with another one that has the whole model too.
    pub(super) fn beside(mut self, e: Engine, relay: Relay) -> Self {
        let calls = self.core.calls.clone();
        self.next = Some(Box::new(Next { e, pipe: None, relay: Some(relay), host: None, calls, flips: Cell::new(0) }));
        self
    }

    /// Two engines with the layers of one model as one.
    fn chain(mut a: Engine, mut b: Engine) -> R<Self> {
        let rows = Self::level(&mut a, &mut b);
        a.core.weight_bytes -= a.core.embed.bytes() as u64; // read by the second card only
        b.fed = true;
        let link = Link::new(&a.core.gpu, &b.core.gpu, rows * a.core.cfg.hidden)?;
        let spare = b.core.gpu.stream.alloc_zeros::<f32>(b.b.h.len())?;
        a.next = Some(Box::new(Next { e: b, pipe: Some(Pipe { link, spare, turned: false, done: [None, None], hop_ms: 0.0 }), relay: None, host: None, calls: Vec::new(), flips: Cell::new(0) }));
        let mut ms = f64::INFINITY;
        for _ in 0..3 {
            let t = Instant::now();
            a.hop(rows, false)?;
            ms = ms.min(t.elapsed().as_secs_f64() * 1e3 / rows as f64);
        }
        let n = a.next.as_mut().unwrap();
        n.pipe.as_mut().unwrap().hop_ms = ms;
        n.calls = a.core.calls.iter().zip(&n.e.core.calls).map(|(x, y)| CallRec { tokens: x.tokens, ms: x.ms + y.ms + ms * x.tokens as f64, ms_per_ki: x.ms_per_ki + y.ms_per_ki }).collect();
        Ok(a)
    }

    /// Hand the first `rows` rows of `h` to the next card. `prompt`: that one may still work on the rows before.
    fn hop(&mut self, rows: usize, prompt: bool) -> R {
        let Some(Next { e, pipe: Some(p), flips, .. }) = self.next.as_deref_mut() else { return Ok(()) };
        if prompt || p.turned {
            std::mem::swap(&mut e.b.h, &mut p.spare);
            p.done.swap(0, 1);
            p.turned = !p.turned;
        }
        if let Some(e) = p.done[0].take() { e.synchronize()?; }
        let failed = p.link.send(&self.core, &self.b.h, &e.core, &mut e.b.h, rows * self.core.cfg.hidden)?;
        flips.set(flips.get() + failed as u64);
        Ok(())
    }

    /// On two cards: the `rows` rows that were just launched here go to the next one, which then launches its part with `f`.
    pub(super) fn pass_on(&mut self, rows: usize, prompt: bool, f: impl FnOnce(&mut Engine) -> R) -> R {
        self.hop(rows, prompt)?;
        let Some(Next { e, pipe: Some(p), .. }) = self.next.as_deref_mut() else { return Ok(()) };
        f(e)?;
        p.done[0] = Some(e.core.gpu.stream.record_event(None)?);
        Ok(())
    }

    /// The other card has the other rows of the same layers.
    pub(super) fn by_rows(&self) -> bool { self.next.as_ref().is_some_and(|n| n.pipe.is_none() && n.relay.is_none()) }

    /// Both cards have the whole model and read prompts in turns.
    pub(super) fn by_turns(&self) -> bool { self.next.as_ref().is_some_and(|n| n.relay.is_some()) }

    /// The token and the logits are on the other card.
    fn ends_there(&self) -> bool { self.next.as_ref().is_some_and(|n| n.pipe.is_some() || n.relay.as_ref().is_some_and(|r| r.end == 1)) }

    /// The engine with the tokens and the logits: the one with the last layer or the last call, or the first of two that share the rows.
    pub(super) fn end(&self) -> &Engine {
        if let Some(d) = self.decoder.as_ref().filter(|d| d.last) { return d.e.end(); }
        match &self.next { Some(n) if self.ends_there() => &n.e, _ => self }
    }
    pub(super) fn end_mut(&mut self) -> &mut Engine {
        if self.ends_there() { &mut self.next.as_mut().unwrap().e } else { self }
    }

    /// Run `a` on this card and `b` on the one with the other rows, from a thread each: their kernels wait for each other, and one card's launches may fill its
    /// queue before the other has any.
    pub(super) fn both(&mut self, a: impl FnOnce(&mut Engine) -> R, b: impl FnOnce(&mut Engine) -> R + Send) -> R {
        if self.lost() { self.meet()?; }
        let mut n = self.next.take().ok_or("one card only")?;
        let (ra, rb) = std::thread::scope(|s| {
            let t = s.spawn(|| b(&mut n.e).map_err(|e| e.to_string()));
            (a(self), t.join().unwrap_or_else(|_| Err("the second card's thread stopped".into())))
        });
        self.next = Some(n);
        if ra.is_err() || rb.is_err() { self.sync()?; } // a card that waits in vain gives up
        ra?;
        Ok(rb?)
    }

    /// Whether a card gave up waiting for the other.
    fn lost(&self) -> bool {
        self.next.as_ref().and_then(|n| n.host.as_ref()).is_some_and(|h| [0, h.words_len() / 2].iter().any(|at| h.word(at + 4 * TRADE_BLOCKS) != 0))
    }

    /// Start counting the exchanges anew, after a card gave up.
    fn meet(&mut self) -> R {
        self.sync()?;
        let Some(Next { e, host: Some(h), .. }) = self.next.as_deref_mut() else { return Ok(()) };
        for c in [&mut self.core, &mut e.core] { if let Some(t) = &mut c.trade { c.gpu.stream.memset_zeros(&mut t.state)?; c.gpu.stream.synchronize()?; } }
        let side = h.words_len() / 4;
        for s in 0..4 { h.words((s + 1) * side)[s * side..][..TRADE_HEAD].fill(0.0); }
        Ok(())
    }

    /// Wait for the tokens and logits of the last step here. On two cards that share the rows: an error if one of them gave up.
    pub(super) fn settle(&self) -> R {
        self.core.gpu.stream.synchronize()?;
        if let Some(m) = &self.core.moe && !m.whole()? { return Err("one card waited 5 seconds for the other's part of the experts".into()); }
        let Some(Next { host: Some(h), flips, .. }) = self.next.as_deref() else { return Ok(()) };
        if self.lost() { return Err("one card waited 5 seconds for the other's part of an activation".into()); }
        let seen = [0, h.words_len() / 2].iter().map(|at| h.word(at + 4 * TRADE_BLOCKS + 1) as u64).sum();
        if seen > flips.get() { eprintln!("ferrix: {} flipped bits between the cards were put right", seen - flips.get()); }
        flips.set(seen);
        Ok(())
    }

    /// Most rows of a decode step.
    fn step_rows(&self) -> usize { self.batch.as_ref().map_or(1, |b| b.next.len()) }

    /// On two cards that share the rows: `n` rows of logits of both, in `all_logits` of the first.
    pub(super) fn gather_logits(&mut self, n: usize) -> R {
        if self.all_logits.is_none() { self.all_logits = Some(self.core.gpu.stream.alloc_zeros(self.step_rows() * self.core.cfg.whole().vocab)?); }
        let f = |e: &mut Engine| -> R {
            let Engine { core: c, b, batch, all_logits, .. } = e;
            let own = match batch { Some(bt) if n > 1 => &bt.logits, _ => &b.logits };
            let (Some(tr), Some(s)) = (&c.trade, &c.cfg.share) else { return Ok(()) };
            let (st, to) = (&c.gpu.stream, all_logits.as_ref().map_or(0, |a| a.device_ptr(&c.gpu.stream).0));
            tr.run(&c.gpu, &c.prof, own.device_ptr(st).0, s.vocab.clone(), s.whole.vocab, to, n, if to == 0 { 1 } else { 2 })
        };
        self.both(f, f)
    }

    /// Give the decoder what slot `slot` holds of a text of `pos` tokens, as far as it does not have it: the DeltaNet and conv states, and the KV entries.
    pub(super) fn hand_over(&mut self, slot: usize, pos: usize) -> R<&mut Engine> {
        let mut d = self.decoder.take().ok_or("no decoder")?;
        let heads = |e: &Engine| { let c = &e.core.cfg; c.first_head()..c.first_head() + c.lin_heads };
        let due = d.e.next.as_ref().map(|n| (slot, [heads(&d.e), heads(&n.e)]));
        self.slots[slot].cut(pos);
        d.last = true;
        let done = self.bring(due).and_then(|_| {
            let tails = std::mem::replace(&mut self.slots[slot].ahead, true);
            if self.slots[slot].live { Ok(()) } else { self.give(&mut d, slot, pos, tails) }
        });
        let d = self.decoder.insert(d);
        done?;
        Ok(&mut d.e)
    }

    /// `tails`: the last call of the prompt was one token, whose updates are behind the states.
    fn give(&mut self, d: &mut Decoder, slot: usize, pos: usize, tails: bool) -> R {
        let keys = self.slots[slot].given..pos;
        // the hidden states of the prompt's end, for the layer that guesses. Behind the last picture only: the decoder has no place for the positions of one
        let tail = self.tail.take().filter(|t| t.0 == slot && t.1 == pos).and_then(|(_, _, all, toks)| {
            let (at, t) = (pos - toks.len(), toks.len());
            let (rows, turn) = self.turns(&[(slot, &toks, at, &[])], t);
            if rows.is_some() { return None; }
            Some((Seg { slot, row: 0, t, pos0: at, turn: turn[0], at: Vec::new() }, all - t, toks))
        });
        let read = [&*self, &self.next.as_ref().ok_or("one card only")?.e];
        let decode = [&d.e, &d.e.next.as_ref().ok_or("one card only")?.e];
        // [from card][to card]
        let mut pieces: [[Vec<Piece>; 2]; 2] = Default::default();
        for (x, from) in read.iter().enumerate() {
            for (li, st) in from.slots[slot].st.iter().enumerate() {
                for (y, to) in decode.iter().enumerate().filter(|(y, _)| !self.by_turns() || *y == x) {
                    let (s, c) = (&to.core.gpu.stream, &to.core.cfg);
                    let out = &mut pieces[x][y];
                    match (st, &to.slots[slot].st[from.core.cfg.from + li]) {
                        (LState::Lin { conv, s: st }, LState::Lin { conv: tc, s: ts }) => {
                            let fs = &from.core.gpu.stream;
                            let mut to_at = 0;
                            for r in c.rows_of("conv1d.weight").ok_or("no rows to share")? {
                                out.push(Piece { from: conv.device_ptr(fs).0 + (r.start * 6) as u64, to: tc.device_ptr(s).0 + to_at as u64, len: r.len() * 6 });
                                to_at += r.len() * 6;
                            }
                            // the state, then the updates that it still lacks when the prompt ended with a call of one token
                            let (all, own, head, tail) = (from.core.cfg.lin_heads, c.lin_heads, LIN_DK * LIN_DK * 4, DN_TAIL * 4);
                            let (a, b) = (st.device_ptr(fs).0, ts.device_ptr(s).0);
                            out.push(Piece { from: a + (c.first_head() * head) as u64, to: b, len: own * head });
                            // a state that takes guesses back keeps more updates of each head
                            let room = (ts.len() / own - LIN_DK * LIN_DK) * 4;
                            if !tails {
                                // the cards that read have no updates there, and a copy for each head would take longer than all states
                                to.core.gpu.ctx.bind_to_thread()?;
                                // SAFETY: what is behind the states in the buffer of the decoder
                                unsafe { cudarc::driver::result::memset_d8_async(b + (own * head) as u64, 0, own * room, s.cu_stream())?; }
                                continue;
                            }
                            out.extend((0..own).map(|h| Piece { from: a + (all * head + (c.first_head() + h) * tail) as u64, to: b + (own * head + h * room) as u64, len: tail }));
                        }
                        (LState::Attn { k, v }, LState::Attn { k: tk, v: tv }) if x != y => {
                            for (a, b) in [(k, tk), (v, tv)] {
                                let (a, b) = (a.device_ptr(&from.core.gpu.stream).0, b.device_ptr(s).0);
                                for h in 0..c.kv_heads {
                                    let row = |h: usize| ((h * to.core.max_ctx + keys.start) * D_HEAD * 2) as u64;
                                    out.push(Piece { from: a + row(c.first_kv() + h), to: b + row(h), len: keys.len() * D_HEAD * 2 });
                                }
                            }
                        }
                        (LState::Attn { .. }, LState::Attn { .. }) => {} // the same memory
                        _ => return Err("layer kind / state mismatch".into()),
                    }
                }
            }
        }
        let cores = [&read[0].core, &read[1].core];
        let [w0, w1] = &mut d.ways;
        let carry = |w: &mut Way, p: &[Vec<Piece>; 2]| -> Result<usize, String> {
            let x = w.from;
            let own = w.carry(cores[x], cores[x], false, &p[x]).map_err(|e| e.to_string())?;
            Ok(own + w.carry(cores[x], cores[1 - x], true, &p[1 - x]).map_err(|e| e.to_string())?)
        };
        let (a, b) = (carry(w0, &pieces[0])?, carry(w1, &pieces[1])?);
        let flips = &self.next.as_ref().unwrap().flips;
        flips.set(flips.get() + (a + b) as u64);
        if let Some(x) = &mut d.e.draft { x.forget(slot); }
        if let Some((g, first, toks)) = &tail {
            // as many rows at a time as the buffers of the decoder take. The last one of a part waits for the token behind it, and is the first one of the next
            let (x, row, mut at) = (usize::from(self.ends_there()), cores[0].cfg.hidden * 4, 0);
            loop {
                let t = (g.t - at).min(CHUNK_STEP);
                let from = read[x].b.h.device_ptr(&cores[x].gpu.stream).0 + ((first + at) * row) as u64;
                let to = [&d.e, &d.e.next.as_ref().ok_or("one card only")?.e].map(|e| vec![Piece { from, to: e.b.h.device_ptr(&e.core.gpu.stream).0, len: t * row }]);
                let failed = carry(&mut d.ways[x], &to)?;
                flips.set(flips.get() + failed as u64);
                let (part, toks) = (Seg { slot, row: 0, t, pos0: g.pos0 + at, turn: g.turn.plus(at), at: Vec::new() }, &toks[at..at + t]);
                d.e.both(|e| e.read_end(&part, toks, at), |e| e.read_end(&part, toks, at))?;
                at += t - 1;
                if at + 1 >= g.t { break; }
            }
        }
        (self.slots[slot].given, self.slots[slot].live) = (pos, true);
        Ok(())
    }

    /// Decode with plain launches from here on.
    pub(super) fn graphs_off(&mut self) {
        self.use_graph = false;
        if let Some(d) = &mut self.decoder { d.e.graphs_off(); }
        if let Some(n) = &mut self.next { n.e.graphs_off(); }
    }

    /// Wait for everything that was launched.
    pub fn sync(&self) -> R {
        self.core.gpu.stream.synchronize()?;
        self.next.as_ref().map_or(Ok(()), |n| n.e.sync())
    }

    /// Kernels launched so far.
    pub fn launches(&self) -> u64 { self.core.prof.launches.get() + self.next.as_ref().map_or(0, |n| n.e.launches()) + self.decoder.as_ref().map_or(0, |d| d.e.launches()) }

    /// Time every kernel from here on, or no longer.
    pub fn profile(&self, on: bool) {
        self.core.prof.on.set(on);
        if let Some(n) = &self.next { n.e.profile(on); }
        if let Some(d) = &self.decoder { d.e.profile(on); }
    }

    /// The kind of layout, as FERRIX_PAR names it.
    pub fn layout(&self) -> &'static str { if self.by_turns() { "turns" } else if self.decoder.is_some() { "both" } else if self.by_rows() { "rows" } else if self.next.is_some() { "pipe" } else { "one" } }

    /// The cards that the model runs on.
    pub fn cards(&self) -> String { self.next.as_ref().map_or_else(|| self.core.gpu.info.name.clone(), |n| format!("{} + {}", self.core.gpu.info.name, n.e.cards())) }

    pub fn vram_used(&self) -> R<usize> { Ok(self.core.gpu.vram_used()? + self.next.as_ref().map_or(Ok(0), |n| n.e.vram_used())?) }

    /// The measured prefill calls, each from its first launch to its last.
    pub(super) fn calls(&self) -> &[CallRec] { self.next.as_ref().map_or(&self.core.calls, |n| &n.calls) }

    /// Ends of the prefill calls for a prompt of `len` tokens (Core::prefill_ends, or plan_pair on two cards).
    pub fn prefill_ends(&self, len: usize, chunk: Option<usize>) -> Vec<usize> {
        match &self.next {
            Some(n) if chunk.or(self.core.pin).is_none() && !n.calls.is_empty() => match (&n.pipe, &n.relay) {
                (Some(p), _) => plan_pair(len, &self.core.calls, &n.e.core.calls, p.hop_ms),
                (_, Some(r)) if !n.e.core.calls.is_empty() => r.ends(len, [&self.core.calls, &n.e.core.calls], self.core.cfg.layers),
                _ => plan_calls(len, &n.calls),
            },
            n => {
                if let Some(r) = n.as_ref().and_then(|n| n.relay.as_ref()) { r.plain(); }
                self.core.prefill_ends(len, chunk)
            }
        }
    }

    /// The prefill calls at position `pos` that read the most in `ms` milliseconds: how many, the tokens of each, and the milliseconds of all. None: nothing was
    /// timed.
    pub(super) fn window(&self, ms: f64, pos: usize) -> Option<(usize, usize, f64)> {
        match self.next.as_deref() {
            Some(Next { e, pipe: Some(p), .. }) => overlapped(&self.core.calls, &e.core.calls, p.hop_ms, ms, pos),
            _ => call_within(self.calls(), ms, pos).map(|(n, t)| (1, n, t)),
        }
    }

    /// About how long it takes to read `n` tokens from position `pos` on in turns of `ms` milliseconds.
    pub fn read_ms(&self, pos: usize, n: usize, ms: f64) -> f64 {
        // calls that can stop are not cut shorter
        if self.cuts() { let c = self.calls(); return c.iter().rev().find(|c| c.tokens <= n).or(c.first()).map_or(f64::INFINITY, |c| c.ms * (n as f64 / c.tokens as f64).max(1.0)); }
        self.window(ms, pos).map_or(f64::INFINITY, |(k, c, t)| n as f64 * t / (k * c) as f64)
    }

    /// The tokens of a prefill call that takes `ms` milliseconds.
    pub fn within(&self, ms: f64) -> usize { self.window(ms, 0).map_or(usize::MAX, |w| w.1) }

    /// For pair-test: flip a bit of one of the next copies between the cards while it is in the host's memory, in each layout there is.
    pub fn flip_next(&mut self) -> R {
        self.sync()?;
        if let Some(d) = &mut self.decoder { d.e.flip_next()?; }
        if let Some(p) = self.next.as_mut().and_then(|n| n.pipe.as_mut()) { p.link.flip = true; }
        if let Some(r) = self.next.as_mut().and_then(|n| n.relay.as_mut()) { r.flip = true; }
        if let Some(t) = &mut self.core.trade {
            let mut st = self.core.gpu.stream.clone_dtoh(&t.state)?;
            st[TRADE_BLOCKS + 1] = st[0] + 7;
            self.core.gpu.stream.memcpy_htod(&st, &mut t.state)?;
            self.core.gpu.stream.synchronize()?;
        }
        Ok(())
    }

    /// Flipped bits found between the cards so far.
    pub fn flips(&self) -> u64 { self.next.as_ref().map_or(0, |n| n.flips.get()) + self.decoder.as_ref().map_or(0, |d| d.e.flips()) }

    /// For pair-test: a decode step that the second of two cards with shared rows never makes. True: it ended with an error.
    pub fn half_step(&mut self, slot: usize, tok: u32, pos: usize) -> R<bool> {
        if self.decoder.is_some() { return self.hand_over(slot, pos)?.half_step(slot, tok, pos); }
        self.both(|e| e.forward_decode(slot, tok, pos), |_| Ok(()))?;
        Ok(self.settle().is_err())
    }
}
