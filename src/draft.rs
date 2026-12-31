//! A model file can have one layer more, which guesses the token behind the next one (`mtp.*` in the files of Hugging Face, `nextn` in GGUF files). The guesses
//! are checked in the same step as the token in front of them: a step reads the weights once for all of its tokens. A guess that turns out right is a token
//! whose logits are there already. One that does not is taken back with the next step: its K and V are written over, and the recurrent states keep the last
//! updates apart (DN_GUESS in ferrix.cu). So answers have the bits that they have without guesses.
//!
//! The layer takes the hidden state of the model at position p and the token at p + 1. It has a KV cache of its own, whose cell for p that is. It holds the last
//! CELLS tokens of a text, so it takes little memory, and a prompt runs through the layer only at its end.
use super::*;

/// Most guesses for a token of a request (DN_GUESS in ferrix.cu).
pub const GUESSES: usize = 3;
/// Most tokens of a request in a step.
pub(super) const ROWS: usize = GUESSES + 1;
/// If the last tokens, this many or more, stand in the text already, what came after them is the guess: right nine times out of ten, and free.
const SAME: usize = 12;
/// Tokens that the K and V of the layer hold. A multiple of 256, and fewer than Qwen4 attends to without its index.
pub(super) const CELLS: usize = 2048;
/// Tokens of the prompt's end that the layer reads where other cards than its own read the prompt. With 64, 1% fewer guesses are right.
pub(super) const END: usize = 256;
/// The layer picks its guesses from the first tokens of the vocabulary, which are the frequent ones: to read all of the lm_head takes a small model a third of a
/// step. A text that has many others (more than RARE of its last 32) gets all.
const FIRST: usize = 32768;
const RARE: usize = 4;
/// Floats per value head behind the live DeltaNet state where steps have guesses.
pub(super) const TAIL: usize = DN_TAIL + GUESSES * 2 * LIN_DK;

/// When to guess. A guess is checked if it and those in front of it are right with `sure` or more, by what the layer gives them, and there is another one if they
/// are with `more`, up to `most`. `all`: the guess is always picked from all tokens.
#[derive(Clone, Copy)]
struct Policy { most: usize, sure: f32, more: f32, all: bool }
/// Measured on Qwen3.5-35B-A3B, where a row more takes a fifth of a step: with 0.2 to 0.35 and 0.6 to 0.8 the speed stays within 1%, with two guesses it is 2% lower, and with
/// all tokens 5%.
const EXPERTS: Policy = Policy { most: 3, sure: 0.35, more: 0.7, all: false };
/// Measured on Qwen4-35B-A3B, whose guesses are right less often: with those of EXPERTS it is 4% slower.
const QWEN4: Policy = Policy { most: 2, sure: 0.35, more: 0.8, all: true };
/// Measured on the 0.8B and the 4B: between 0.05 and 0.15, and between 0.4 and 0.6, the speed stays within 3%.
const DENSE: Policy = Policy { most: 3, sure: 0.1, more: 0.5, all: false };

/// The names of the layer's tensors in the file.
pub(super) struct Names {
    /// what those of its attention and its experts begin with
    pub layer: String,
    /// the matrix that takes [embedding | hidden state]
    pub both: String,
    /// norms of the embedding, of the hidden state and in front of the lm_head
    pub norms: [String; 3],
}

impl Names {
    /// None: the file has no such layer, or not one that this engine can run. FERRIX_DRAFT=0 is a dev override for A-B-A.
    pub(super) fn of(st: &Weights, cfg: &Cfg) -> Option<Self> {
        if std::env::var("FERRIX_DRAFT").is_ok_and(|v| v == "0") { return None; }
        let layer = format!("model.language_model.layers.{}.", cfg.layers);
        let own = |part: &str| format!("{layer}nextn.{part}.weight");
        let gguf = Self { both: own("eh_proj"), norms: ["enorm", "hnorm", if cfg.q4.is_some() { "hc_head_norm" } else { "shared_head_norm" }].map(own), layer: layer.clone() };
        let hf = Self { layer: "mtp.layers.0.".into(), both: "mtp.fc.weight".into(), norms: ["pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"].map(|n| format!("mtp.{n}.weight")) };
        if cfg.hidden % 256 != 0 || cfg.hidden > 4096 || cfg.whole().inter % 256 != 0 { return None; }
        [gguf, hf].into_iter().find(|n| n.norms.iter().chain([&n.both, &format!("{}self_attn.q_proj.weight", n.layer)]).all(|t| st.tensors.contains_key(t)))
    }

    /// What the tensors of the layer take on a card.
    pub(super) fn bytes(&self, st: &Weights, q8: bool) -> usize {
        let own = |n: &String| n.starts_with(&self.layer) || *n == self.both || self.norms.contains(n);
        st.tensors.iter().filter(|(n, _)| own(n)).map(|(n, t)| card_bytes(n, t.dtype, &t.shape, true, q8)).sum()
    }
}

/// The matrices of the layer beside those of `layer`.
pub(super) struct Parts {
    /// what the embedding and each stream of the hidden state give to a stream: the two halves of Names::both
    pub embed: W, pub hidden: W,
    pub embed_norm: CudaSlice<f32>, pub hidden_norm: CudaSlice<f32>,
    /// in front of the lm_head, with the hyper-connection of Qwen4
    pub top_norm: CudaSlice<f32>, pub top: Option<qwen4::Hc>,
}

/// The kernels of a step with guesses.
pub(super) struct Kernels {
    pub conv: CudaFunction, pub deltanet: CudaFunction,
    /// for the n-gram layer and the index of Qwen4
    pub q4: Option<[CudaFunction; 2]>,
    embed: CudaFunction, keep: CudaFunction, norm: CudaFunction, sum: CudaFunction, best: CudaFunction,
}

impl Kernels {
    pub(super) fn new(gpu: &Gpu, q4: bool) -> R<Self> {
        let f = |n: &str| gpu.func(n);
        Ok(Self {
            conv: f("conv_step_d")?, deltanet: f("deltanet_d")?, q4: if q4 { Some([f("ngram_step_d")?, f("qsa_pool_d")?]) } else { None },
            embed: f("draft_embed")?, keep: f("draft_keep")?, norm: f("draft_norm")?, sum: f("draft_sum")?, best: f("draft_best")?,
        })
    }
}

/// What is known of the text in a slot.
#[derive(Clone, Default)]
struct Text {
    /// the last token of the prompt or the tokens of the last step: the first from position `at` on, `used` of them asked for. Their hidden states are kept
    rows: Vec<u32>, at: usize, used: usize,
    /// the layer has K and V for the positions `from`..`to`, or for the last CELLS of them
    from: usize, to: usize,
}

/// A cell of the layer: the hidden state of the token in front of `tok`, which is at position `at`, and `tok`. `row`: which of those that are kept for the slot.
#[derive(Clone, Copy)]
struct Cell { slot: usize, tok: u32, at: usize, row: usize }

pub(super) struct Draft {
    pub layer: Layer,
    pub parts: Parts,
    /// its K and V in every slot
    pub st: Vec<LState>,
    /// hidden states by slot: those of the rows of its last step, then what the layer itself gave last. In Qwen4 four streams, else after the final norm
    kept: CudaSlice<f32>,
    /// for each number of cells, less 1: K and V alone, a guess from the first tokens, a guess from all
    graphs: [Option<DecodeGraph>; 3 * BATCH_MAX],
    texts: Vec<Text>,
    /// the prompts that the last call has read, and the buffers with their hidden states (Engine::set)
    ends: (Vec<Seg>, usize),
    /// the slot that was alone in the last step: its rows of logits are still there
    alone: Option<usize>,
    /// for each row, the guess, how likely it is, and its logit
    best: CudaSlice<i32>,
    /// guesses made, and those that were right
    made: u64, right: u64,
    on: bool,
    by: Policy,
}

/// Bytes that a slot takes for the layer.
pub(super) fn slot_bytes(cfg: &Cfg) -> usize { cfg.kv_heads * CELLS * D_HEAD * 4 + (ROWS + 1) * cfg.width() * 4 }

impl Draft {
    pub(super) fn new(gpu: &Gpu, layer: Layer, parts: Parts, width: usize, slots: usize) -> R<Self> {
        let (s, by) = (&gpu.stream, if parts.top.is_some() { QWEN4 } else if layer.route.is_some() { EXPERTS } else { DENSE });
        Ok(Self { by, layer, parts, st: Vec::new(), kept: s.alloc_zeros(slots * (ROWS + 1) * width)?, graphs: std::array::from_fn(|_| None), texts: vec![Text::default(); slots], ends: Default::default(), alone: None, best: s.alloc_zeros(3 * BATCH_MAX)?, made: 0, right: 0, on: true })
    }

    pub(super) fn open(&mut self, gpu: &Gpu, cfg: &Cfg, slots: usize) -> R {
        let n = cfg.kv_heads * CELLS * D_HEAD;
        for _ in 0..slots { self.st.push(LState::Attn { k: gpu.stream.alloc_zeros(n)?, v: gpu.stream.alloc_zeros(n)? }); }
        Ok(())
    }

    pub(super) fn kept(&self) -> &CudaSlice<f32> { &self.kept }

    /// The graphs are of a card alone: from now on it shares the rows with another one.
    pub(super) fn graphs_gone(&mut self) { self.graphs = std::array::from_fn(|_| None); }

    /// Nothing is known of the last token: after a reset or a restored state.
    pub(super) fn forget(&mut self, slot: usize) {
        self.texts[slot] = Text::default();
        self.ends.0.retain(|g| g.slot != slot);
    }

    /// A step of rows in `slots` begins, those of a slot one behind the other. What the kernels *_d in ferrix.cu want to know of each: for the first one of a
    /// slot how many it has, times 256, and how many guesses of the last step nobody asked for, which this one takes back; for the others 0.
    pub(super) fn begin(&mut self, slots: &[i32]) -> Vec<i32> {
        let run = |i: usize| {
            if i > 0 && slots[i - 1] == slots[i] { return 0; }
            let (t, rows) = (&self.texts[slots[i] as usize], slots[i..].iter().take_while(|&&s| s == slots[i]).count());
            (rows << 8 | (t.rows.len() - t.used)) as i32
        };
        let runs = (0..slots.len()).map(run).collect();
        for &s in slots { let t = &mut self.texts[s as usize]; t.used = 0; t.rows.clear(); }
        (self.alone, self.ends) = (None, Default::default());
        runs
    }

    /// The step had the tokens `rows` of slot `slot` from position `at` on, and the logits of `used` of them count.
    pub(super) fn checked(&mut self, slot: usize, rows: &[u32], at: usize, used: usize) {
        self.made += rows.len() as u64 - 1;
        self.right += used.saturating_sub(1) as u64;
        let t = &mut self.texts[slot];
        (t.rows, t.at, t.used) = (rows.to_vec(), at, used);
    }
}

/// Up to `most` tokens that came after the longest of the earlier places in `log` where its last tokens stand, and how many of those (at most LONG).
pub fn seen(log: &[u32], most: usize) -> (&[u32], usize) {
    const LONG: usize = 32;
    let (n, mut best) = (log.len(), (0, 0));
    for end in (1..n).rev() {
        if log[end - 1] != log[n - 1] { continue; }
        let same = (0..end.min(LONG)).take_while(|i| log[end - 1 - i] == log[n - 1 - i]).count();
        if same > best.0 { best = (same, end); }
        if same == LONG { break; }
    }
    (if best.0 == 0 { &[] } else { &log[best.1..n.min(best.1 + most)] }, best.0)
}

/// The guess and how likely it is by what two cards found in their parts of the vocabulary: (token, how likely in its part, its logit).
fn better(a: (i32, f32, f32), b: (i32, f32, f32)) -> (i32, f32) {
    if b.0 < 0 { return (a.0, a.1); }
    if a.0 < 0 { return (b.0, b.1); }
    let (best, other) = if a.2 >= b.2 { (a, b) } else { (b, a) };
    // 1 / how likely is the sum over a part, in units of its best token
    (best.0, 1.0 / (1.0 / best.1 + (other.2 - best.2).exp() / other.1))
}

impl Engine {
    /// The engine whose steps have the guesses.
    fn guesser(&self) -> &Engine { self.decoder.as_ref().map_or(self, |d| &d.e) }

    /// For tests: with or without guesses from now on. Gives the guesses checked since the last call, and how many of them were right.
    pub fn guesses(&mut self, on: bool) -> [u64; 2] {
        if let Some(d) = &mut self.decoder { return d.e.guesses(on); }
        let Some(d) = &mut self.draft else { return [0; 2] };
        d.on = on;
        [std::mem::take(&mut d.made), std::mem::take(&mut d.right)]
    }

    /// Guesses checked so far, and those that were right.
    pub fn guessed(&self) -> [u64; 2] { self.guesser().draft.as_ref().map_or([0; 2], |d| [d.made, d.right]) }

    pub fn can_guess(&self) -> bool { self.guesser().draft.is_some() }

    /// On two cards that share the rows the first one decides, and the second one knows the same of the texts.
    pub(super) fn tell(&mut self) {
        let (Some(d), Some(n)) = (&self.draft, &mut self.next) else { return };
        if let Some(theirs) = &mut n.e.draft { theirs.texts.clone_from(&d.texts); }
    }

    /// The guesses of the last `run_cells` for `n` cells.
    fn picked(&self, n: usize) -> R<Vec<(i32, f32)>> {
        let read = |e: &Engine| -> R<Vec<(i32, f32, f32)>> {
            let (s, d) = (&e.core.gpu.stream, e.draft.as_ref().ok_or("no layer that guesses")?);
            let best = s.clone_dtoh(&d.best)?;
            s.synchronize()?;
            let at = e.core.cfg.share.as_ref().map_or(0, |s| s.vocab.start as i32);
            Ok(best.chunks_exact(3).take(n).map(|b| (if b[0] < 0 { -1 } else { b[0] + at }, f32::from_bits(b[1] as u32), f32::from_bits(b[2] as u32))).collect())
        };
        let ours = read(self)?;
        let theirs = match &self.next { Some(n) => read(&n.e)?, None => vec![(-1, 0.0, 0.0); n] };
        Ok(ours.into_iter().zip(theirs).map(|(a, b)| better(a, b)).collect())
    }

    /// The first rows of the lm_head get the kernel that is the fastest for all of them.
    pub(super) fn tune_draft(&mut self) {
        let c = &mut self.core;
        let (n, k) = { let w = c.head_rows(); (w.n, w.k) };
        // the first ones of a card with some of the rows are as many or fewer: that is another entry
        let first = FIRST.saturating_sub(c.cfg.share.as_ref().map_or(0, |s| s.vocab.start)).min(n);
        if let Some(&vi) = c.gemv_pick.get(&(n, k)) { c.gemv_pick.insert((first, k), vi); }
    }

    /// `forward_decode` with guesses. If `tok` is the next guess of the last step, all is there.
    pub(super) fn decode_ahead(&mut self, slot: usize, tok: u32, pos: usize) -> R {
        let d = self.draft.as_mut().ok_or("no layer that guesses")?;
        let (t, alone) = (&mut d.texts[slot], d.alone == Some(slot));
        if alone && t.at + t.used == pos && t.rows.get(t.used) == Some(&tok) {
            t.used += 1;
            d.right += 1;
            let row = t.used - 1;
            return self.take_row(row);
        }
        let toks = self.ahead(&[(slot, tok, pos)])?.remove(0);
        let n = toks.len();
        let ids: Vec<i32> = toks.iter().map(|&t| t as i32).chain((pos..pos + n).map(|p| p as i32)).chain(std::iter::repeat_n(slot as i32, n)).collect();
        self.decode_rows(&ids, n, true)?;
        let d = self.draft.as_mut().unwrap();
        d.checked(slot, &toks, pos, 1);
        d.alone = Some(slot);
        if n > 1 { self.take_row(0)?; }
        Ok(())
    }

    /// The logits and the token of row `row` of the last step become those of the last call.
    fn take_row(&mut self, row: usize) -> R {
        if let Some(n) = &mut self.next { n.e.take_row(row)?; }
        let Engine { core: c, b, batch, .. } = self;
        let (bt, s, v) = (batch.as_ref().ok_or("no rows")?, &c.gpu.stream, c.cfg.vocab);
        s.memcpy_dtod(&bt.logits.slice(row * v..(row + 1) * v), &mut b.logits)?;
        Ok(s.memcpy_dtod(&bt.next.slice(row..row + 1), &mut b.next)?)
    }

    /// The tokens that the next step is to have for each of `lanes` (slot, token, position): the token, and the guesses behind it. The rows that the lanes leave
    /// free go to the guesses that are the most likely to be right.
    pub(super) fn ahead(&mut self, lanes: &[(usize, u32, usize)]) -> R<Vec<Vec<u32>>> {
        let mut all: Vec<Vec<u32>> = lanes.iter().map(|l| vec![l.1]).collect();
        let spare = self.batch.as_ref().map_or(0, |b| b.next.len()).saturating_sub(lanes.len());
        // the few guesses that fit beside many lanes do not pay for asking them all: with six the 0.8B is 10% slower
        let Some(by) = self.draft.as_ref().filter(|d| d.on && spare >= lanes.len()).map(|d| d.by) else { return Ok(all) };
        self.read_ends()?;
        self.take_set(1)?;
        let rooms: Vec<usize> = lanes.iter().map(|l| GUESSES.min(self.core.max_ctx - l.2 - 1)).collect();
        // the cells whose token is known now: those whose guess nobody needs, and the last one of each lane
        let (mut known, mut ask, mut rare) = (Vec::new(), Vec::new(), false);
        // lane, token, how likely it is, those in front of it included
        let mut found: Vec<(usize, u32, f32)> = Vec::new();
        for (i, (&(slot, tok, pos), &room)) in lanes.iter().zip(&rooms).enumerate() {
            let (t, log) = (&self.draft.as_ref().unwrap().texts[slot], &mut self.slots[slot].log);
            if t.used == 0 || t.at + t.used != pos || room == 0 { continue; }
            log.resize(pos, 0);
            log.push(tok);
            let (again, same) = seen(log, room);
            known.extend((1..=t.used).map(|j| Cell { slot, tok: if j < t.used { t.rows[j] } else { tok }, at: t.at + j - 1, row: j - 1 }));
            if same >= SAME { found.extend(again.iter().zip(1..).map(|(&t, n)| (i, t, 0.9f32.powi(n)))); continue; }
            ask.extend(known.pop().map(|c| (i, c, 1.0)));
            rare |= log.iter().rev().take(32).filter(|&&t| t as usize >= FIRST).count() > RARE;
        }
        for some in known.chunks(BATCH_MAX) { self.run_cells(some, None)?; }
        for n in 1.. {
            if ask.is_empty() || found.len() >= spare { break; }
            let cells: Vec<Cell> = ask.iter().map(|a| a.1).collect();
            self.run_cells(&cells, Some(rare || by.all))?;
            // a bit that flips on the way costs a guess, nothing else
            let best = self.picked(cells.len())?;
            let of = |(at, (i, c, sure)): (usize, (usize, Cell, f32))| {
                let (tok, sure) = (u32::try_from(best[at].0).ok()?, sure * best[at].1);
                if sure >= by.sure { found.push((i, tok, sure)); }
                // the hidden state of a guess is what the layer itself gives
                (sure >= by.more && n < by.most.min(rooms[i])).then_some((i, Cell { tok, at: c.at + 1, row: ROWS, ..c }, sure))
            };
            ask = ask.into_iter().enumerate().filter_map(of).collect();
        }
        // a guess is never more likely than the one in front of it, so those of a lane stay in their order
        found.sort_by(|a, b| b.2.total_cmp(&a.2));
        for (i, tok, _) in found.into_iter().take(spare) { all[i].push(tok); }
        Ok(all)
    }

    /// Run the layer for some cells: their K and V, and with `ask` a guess for each, from all tokens or from the first ones only.
    fn run_cells(&mut self, cells: &[Cell], ask: Option<bool>) -> R {
        if self.by_rows() {
            self.tell();
            return self.both(|e| e.run_cells(cells, ask), |e| e.run_cells(cells, ask));
        }
        let (n, d) = (cells.len(), self.draft.as_mut().unwrap());
        let mut place = [Vec::new(), Vec::new(), Vec::new()];
        for c in cells {
            let t = &mut d.texts[c.slot];
            // cells that were left out: begin anew behind them
            if c.at < t.from || c.at > t.to { t.from = c.at; }
            t.to = c.at + 1;
            // where its K and V go, up to which cell it attends, and its hidden state
            for (p, x) in place.iter_mut().zip([(c.at - t.from) % CELLS, (c.at - t.from).min(CELLS - 1), c.slot * (ROWS + 1) + c.row]) { p.push(x as i32); }
        }
        let toks: Vec<i32> = cells.iter().map(|c| c.tok as i32).collect();
        let mut ids: Vec<i32> = toks.iter().copied().chain(cells.iter().map(|c| c.at as i32)).chain(cells.iter().map(|c| c.slot as i32)).chain(place.into_iter().flatten()).collect();
        self.core.add_rows(&toks, &mut ids)?;
        self.core.gpu.ids_upload_verified(&ids, &mut self.b.tok)?;
        if let (Some(m), Some(_)) = (&self.core.moe, ask) { m.step_layer(self.core.cfg.layers)?; }
        if !self.use_graph || !self.core.graph_ok() { return self.cell_launches(n, ask); }
        let i = ask.map_or(0, |all| 1 + usize::from(all)) * BATCH_MAX + n - 1;
        if self.draft.as_ref().is_some_and(|d| d.graphs[i].is_none()) {
            let stream = self.core.gpu.stream.clone();
            let g = DecodeGraph::fixed(&stream, || {
                let before = self.core.prof.launches.get();
                self.cell_launches(n, ask)?;
                Ok(self.core.prof.launches.get() - before)
            })?;
            self.draft.as_mut().unwrap().graphs[i] = Some(g);
        }
        self.draft.as_mut().unwrap().graphs[i].as_mut().unwrap().replay()
    }

    fn cell_launches(&mut self, n: usize, ask: Option<bool>) -> R {
        let Engine { core: c, b, batch, draft, .. } = self;
        let (d, bt, hd) = (draft.as_mut().ok_or("no layer that guesses")?, batch.as_mut().ok_or("no rows")?, c.cfg.hidden);
        let (p, from, li) = (&d.parts, b.tok.slice(5 * n..6 * n), bt.tabs.len() - 1);
        let (k, eps, w) = (c.guessing()?, c.cfg.eps, hd as i32);
        c.prof.timed(&c.gpu, "draft.norm", 0, 0, || launch!(c.gpu, k.norm, (n, c.streams()), 256, 0; &d.kept, &from, &mut b.conv, &p.hidden_norm, &eps, &w))?;
        c.draft_input(b, Some(bt), &d.layer, p, n)?;
        let Some(all) = ask else { return c.keys_batch(&d.layer, li, bt, b, n) };
        c.layer_batch(&d.layer, li, bt, b, n)?;
        if let Some(top) = &p.top {
            c.hyper(b, true, None, 0, n, true, false)?;
            c.keep(&b.h, &d.kept, None, Some((&b.tok.slice(2 * n..3 * n), true)), n)?;
            c.hyper(b, false, Some((&p.top_norm, top)), 0, n, true, false)?;
        } else {
            let out = c.whole(Part::Hidden, &b.tmp, &mut b.all, n)?;
            c.add("add.mlp", &mut b.h, out, n * hd)?;
            c.keep(&b.h, &d.kept, Some(&p.top_norm), Some((&b.tok.slice(2 * n..3 * n), true)), n)?;
            c.rmsnorm_f("draft.top", &b.h.slice(0..n * hd), &mut bt.last_n, &p.top_norm, n, hd)?;
        }
        let [first, ld] = c.first_logits(bt, n, if p.top.is_some() { &b.xn } else { &bt.last_n }, all)?.map(|x| x as i32);
        c.prof.timed(&c.gpu, "draft.best", 0, 0, || launch!(c.gpu, k.best, (n, 1), 1024, 0; &bt.logits, &first, &ld, &mut d.best))
    }

    /// The prompts of this call end in it. The layer reads their ends before the next call or step needs the buffers with the hidden states: the first token of
    /// an answer does not wait for that.
    pub(super) fn ended(&mut self, call: &Call) {
        if let Some(d) = self.draft.as_mut().filter(|_| call.logits) { d.ends = (call.segs.clone(), self.set); }
    }

    /// The layer's K and V for the ends of the prompts of the last call.
    pub(super) fn read_ends(&mut self) -> R {
        if let Some(d) = self.next.as_mut().and_then(|n| n.e.draft.as_mut()) { d.ends = Default::default(); }
        let Some(d) = &mut self.draft else { return Ok(()) };
        let (ends, set) = std::mem::take(&mut d.ends);
        if ends.is_empty() || !d.on { return Ok(()); }
        let now = self.set;
        self.use_set(set);
        for g in ends {
            let toks = self.slots[g.slot].log[g.pos0..g.pos0 + g.t].to_vec();
            if self.by_rows() { self.both(|e| e.read_end(&g, &toks, 0), |e| e.read_end(&g, &toks, 0))?; } else { self.read_end(&g, &toks, 0)?; }
        }
        self.use_set(now);
        Ok(())
    }

    /// The same before a prompt call for `slots`. What they hold needs no answer any more, so nobody reads its end.
    pub(super) fn read_ends_before(&mut self, slots: impl Iterator<Item = usize>) -> R {
        if let Some(d) = &mut self.draft { slots.for_each(|s| d.forget(s)); }
        self.read_ends()
    }

    /// The same for one prompt, or for a part of its end with `cells` in front of it that the layer has read. This writes over the rows of the ones in front of it,
    /// and over its own.
    pub(super) fn read_end(&mut self, g: &Seg, toks: &[u32], cells: usize) -> R {
        let Engine { core: c, b, draft, .. } = self;
        let (d, w, hd) = (draft.as_mut().unwrap(), c.cfg.width(), c.cfg.hidden);
        // the cell of the last token waits for the token behind it
        let (last, n) = (g.row + g.t - 1, (g.t - 1).min(CELLS));
        // SAFETY: both are gone before what they are parts of
        let (h, kept) = unsafe { (Lent(lend(&b.h, last * w..(last + 1) * w)), Lent(lend(&d.kept, g.slot * (ROWS + 1) * w..d.kept.len()))) };
        c.keep(&h.0, &kept.0, c.kept_norm(), None, 1)?;
        let at = g.pos0 + g.t - 1;
        d.texts[g.slot] = Text { rows: vec![toks[g.t - 1]], at, used: 1, from: at - n - cells, to: at };
        if n == 0 { return Ok(()); }
        if c.cfg.q4.is_some() { c.hyper_norm(b, &d.parts.hidden_norm, last - n, n)?; }
        else {
            let (one, width, x) = (hd as i64, hd as i32, b.h.slice((last - n) * hd..last * hd));
            c.rmsnorm_f("draft.norm", &x, &mut b.xn, &c.final_norm, n, hd)?;
            c.prof.timed(&c.gpu, "draft.norm", 0, 0, || launch!(c.gpu, c.k.rmsnorm, (n, 1), 256, 0; &b.xn, &one, &mut b.conv, &one, &d.parts.hidden_norm, &width, &c.cfg.eps))?;
        }
        let ids: Vec<i32> = toks[g.t - n..].iter().map(|&t| t as i32).collect();
        if c.words.is_some() { c.send_rows(b, &ids)?; } else { c.gpu.ids_upload_verified(&ids, &mut b.tok)?; }
        c.draft_input(b, None, &d.layer, &d.parts, n)?;
        let of = Of { row: 0, t: n, pos0: cells, turn: g.turn.plus(at - n - g.pos0), st: &mut d.st[g.slot], at: Vec::new(), saved: &mut [] };
        c.layer(&d.layer, &mut [of], b, n, false, 0)
    }
}

impl Core {
    fn guessing(&self) -> R<&Kernels> { Ok(self.drafts.as_ref().ok_or("no kernels for guesses")?) }

    /// Rows of `hidden` values in a hidden state.
    fn streams(&self) -> usize { self.cfg.width() / self.cfg.hidden }

    /// The norm behind which the layer reads the hidden states of the model.
    pub(super) fn kept_norm(&self) -> Option<&CudaSlice<f32>> { if self.cfg.q4.is_some() { None } else { Some(&self.final_norm) } }

    /// Keep the hidden states of `n` rows of `h`: for the slot of each row, as one that the layer gave (true) or as those of a step, or without `slots` as the
    /// first ones of `kept`.
    pub(super) fn keep(&self, h: &CudaSlice<f32>, kept: &CudaSlice<f32>, norm: Option<&CudaSlice<f32>>, slots: Option<(&CudaView<i32>, bool)>, n: usize) -> R {
        let (k, s, d, eps) = (self.guessing()?, &self.gpu.stream, self.cfg.hidden as i32, self.cfg.eps);
        let (w, slot, own) = (norm.map_or(0, |w| w.device_ptr(s).0), slots.map_or(0, |x| x.0.device_ptr(s).0), i32::from(slots.is_some_and(|x| x.1)));
        self.prof.timed(&self.gpu, "draft.keep", 0, 0, || launch!(self.gpu, k.keep, (n, self.streams()), 256, 0; h, kept, &w, &slot, &own, &d, &eps))
    }

    /// The input of the layer's attention, `xn`, for `n` cells, whose hidden states are in `conv` with their norm. With `step` the tokens stand in `tok` as in
    /// Engine::run_cells. The first rows of `h` then have what goes into the layer.
    fn draft_input(&self, b: &mut Bufs, step: Option<&Batch>, l: &Layer, p: &Parts, n: usize) -> R {
        let (k, prof, eps, hd, streams) = (self.guessing()?, &self.prof, self.cfg.eps, self.cfg.hidden, self.streams());
        let d = hd as i32;
        if self.words.is_some() {
            let (rows, ty) = (self.sent_rows(b, step.map(|_| 6 * n)), self.rows_type());
            prof.timed(&self.gpu, "draft.embed", 0, 0, || launch!(self.gpu, k.embed, (n, 1), 256, 0; &rows, &mut b.xn, &p.embed_norm, &eps, &ty, &d))?;
        } else {
            self.embed_rows(b, n, None)?;
            self.rmsnorm_f("draft.embed", &b.h.slice(0..n * hd), &mut b.xn, &p.embed_norm, n, hd)?;
        }
        let rows = n * streams;
        match step {
            Some(_) if p.hidden.quantized() => {
                self.gemv_q("draft.in", false, &b.xn, &[&p.embed], &[&b.tmp], n)?;
                for at in (0..rows).step_by(BATCH_MAX) { self.gemv_rows("draft.in", &b.conv, &p.hidden, &b.qkv, at, BATCH_MAX.min(rows - at))?; }
            }
            Some(bt) => { self.gemv_batch("draft.in", bt, n, false, &b.xn, &p.embed, &b.tmp)?; self.gemv_batch("draft.in", bt, n, false, &b.conv, &p.hidden, &b.qkv)?; }
            None => { self.gemm("draft.in", &b.xn, &p.embed, &mut b.tmp, n)?; self.gemm("draft.in", &b.conv, &p.hidden, &mut b.qkv, rows)?; }
        }
        prof.timed(&self.gpu, "draft.sum", 0, 0, || launch!(self.gpu, k.sum, (n, streams), 256, 0; &mut b.h, &b.tmp, &b.qkv, &d))?;
        if let Some(hc) = &l.hc { return self.hyper(b, false, Some((&l.in_norm, &hc[0])), 0, n, step.is_some(), false); }
        self.rmsnorm_f("draft.norm", &b.h.slice(0..n * hd), &mut b.xn, &l.in_norm, n, hd)
    }

    /// Logits of `n` rows of `x` into Batch::logits: of `all` tokens, or of the first ones. Gives how many tokens those are, and how far apart the rows are.
    fn first_logits(&self, bt: &Batch, n: usize, x: &CudaSlice<u16>, all: bool) -> R<[usize; 2]> {
        let (w, at) = (self.head_rows(), self.cfg.share.as_ref().map_or(0, |s| s.vocab.start));
        let first = if all { w.n } else { FIRST.saturating_sub(at).min(w.n) };
        if first == 0 { return Ok([0, 1]); }
        if let Some(part) = w.rows(0..first) { return self.gemv_batch("draft.lm_head", bt, n, true, x, &part, &bt.logits).map(|_| [first, first]); }
        self.prof.timed(&self.gpu, "draft.lm_head", (w.bytes() / w.n * first) as u64, (2 * n * first * w.k) as u64, || self.launch_q(self.q_vi(&[w], false), false, x, &[w], &[&bt.logits], 0, n, first))?;
        Ok([first, w.n])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_cards_find_the_guess_of_one() {
        let z = [1.0f32, 3.5, -2.0, 0.5, 3.0, 3.25, -1.0, 2.0];
        let of = |r: std::ops::Range<usize>| {
            let i = r.clone().max_by(|&a, &b| z[a].total_cmp(&z[b])).unwrap();
            (i as i32, 1.0 / z[r].iter().map(|x| (x - z[i]).exp()).sum::<f32>(), z[i])
        };
        let (tok, sure, _) = of(0..8);
        for cut in 1..8 {
            let (t, s) = better(of(0..cut), of(cut..8));
            assert!(t == tok && (s - sure).abs() < 1e-6, "cut at {cut}: {t} {s}, not {tok} {sure}");
        }
        assert_eq!((better((5, 0.5, 1.0), (-1, 0.0, 0.0)), better((-1, 0.0, 0.0), (5, 0.5, 1.0))), ((5, 0.5), (5, 0.5)));
    }
}
