//! Qwen4 guesses its next tokens with a layer of its own (`nextn` in the GGUF file) and checks the guesses in the same step as the token in front of them: the
//! step reads the weights once for all of its tokens. A guess that turns out right is a token whose logits are there already (Engine::forward_decode). One that
//! does not is taken back with the next step: its K and V are written over, and the recurrent states keep the last updates apart (DN_GUESS in ferrix.cu). So
//! answers have the bits that they have without guesses.
//!
//! The layer takes the four streams of the last layer at position p and the token at p + 1. It has a KV cache of its own, whose cell p that is, so it also runs
//! over the prompt, up to its K and V.
use super::*;

/// Most guesses of a step (DN_GUESS in ferrix.cu).
pub const GUESSES: usize = 3;
/// Most tokens of a step.
pub(super) const ROWS: usize = GUESSES + 1;
/// Floats per value head behind the live DeltaNet state where steps have guesses.
pub(super) const TAIL: usize = DN_TAIL + GUESSES * 2 * LIN_DK;

/// The matrices of the layer beside those of `layer`.
pub(super) struct Parts {
    /// what the embedding and each stream of the hidden state give to a stream: the two halves of `eh_proj`
    pub embed: W, pub hidden: W,
    pub embed_norm: CudaSlice<f32>, pub hidden_norm: CudaSlice<f32>,
    /// the hyper-connection in front of the lm_head
    pub top: qwen4::Hc, pub top_norm: CudaSlice<f32>,
}

/// The kernels of a step with guesses.
pub(super) struct Kernels {
    pub conv: CudaFunction, pub deltanet: CudaFunction, pub ngram: CudaFunction, pub pool: CudaFunction,
    embed: CudaFunction, sum: CudaFunction, best: CudaFunction,
}

impl Kernels {
    pub(super) fn new(gpu: &Gpu) -> R<Self> {
        let f = |n: &str| gpu.func(n);
        Ok(Self { conv: f("conv_step_d")?, deltanet: f("deltanet_d")?, ngram: f("ngram_step_d")?, pool: f("qsa_pool_d")?, embed: f("draft_embed")?, sum: f("draft_sum")?, best: f("draft_best")? })
    }
}

pub(super) struct Draft {
    pub layer: Layer,
    pub parts: Parts,
    pub st: LState,
    /// for the cells whose guess nobody needs, by their number less 1, then for one cell, by its row in Bufs::h
    graphs: [Option<DecodeGraph>; 2 * ROWS],
    /// the last token of the prompt or the tokens of the last step: the first from position `at` on, `used` of them asked for. Their hidden states are in Bufs::h
    rows: Vec<u32>, at: usize, used: usize,
    /// the hidden state of the last token of a prompt, while the layer runs over the ones in front of it
    last: CudaSlice<f32>,
    /// the guess and how likely it is
    best: CudaSlice<i32>,
    /// the token behind the prompt call that comes, if it is known
    pub coming: Option<u32>,
    /// guesses made, and those that were right
    pub made: u64, pub right: u64,
    pub on: bool,
    pub most: usize, look: usize, sure: f32, pub log: Vec<String>, probs: Vec<f32>, t0: Option<std::time::Instant>,
}

impl Draft {
    pub(super) fn new(gpu: &Gpu, layer: Layer, parts: Parts, width: usize) -> R<Self> {
        let s = &gpu.stream;
        Ok(Self { layer, parts, st: LState::Attn { k: s.null()?, v: s.null()? }, graphs: Default::default(), rows: Vec::new(), at: 0, used: 0, last: s.alloc_zeros(width)?, best: s.alloc_zeros(2)?, coming: None, made: 0, right: 0, on: true, most: 1, look: 1000, sure: 0.0, log: Vec::new(), probs: Vec::new(), t0: None })
    }

    /// Guesses of the last step that no one asked for; the next step takes them back.
    pub(super) fn wrong(&self) -> i32 { (self.rows.len() - self.used) as i32 }

    /// Nothing is known of the last token: after a reset or a restored state.
    pub(super) fn forget(&mut self) { (self.used, self.coming) = (0, None); self.rows.clear(); }
}

/// Up to `most` tokens that came after the longest of the earlier places in `log` where its last tokens stand, and how many of those (at most LONG).
pub fn seen(log: &[u32], most: usize) -> (&[u32], usize) {
    const LONG: usize = 32;
    let (n, mut best) = (log.len(), (0, 0));
    for end in (1..n).rev() {
        let same = (0..end.min(LONG)).take_while(|i| log[end - 1 - i] == log[n - 1 - i]).count();
        if same > best.0 { best = (same, end); }
        if same == LONG { break; }
    }
    (if best.0 == 0 { &[] } else { &log[best.1..n.min(best.1 + most)] }, best.0)
}

impl Engine {
    /// For tests: with or without guesses from now on. Gives the guesses checked since the last call, and how many of them were right.
    pub fn guesses(&mut self, on: bool) -> [u64; 2] {
        let Some(d) = &mut self.draft else { return [0; 2] };
        d.on = on;
        if let Ok(m) = std::env::var("FERRIX_MOST") { d.most = m.parse().unwrap(); }
        if let Ok(m) = std::env::var("FERRIX_LOOK") { d.look = m.parse().unwrap(); }
        if let Ok(m) = std::env::var("FERRIX_SURE") { d.sure = m.parse().unwrap(); }
        if let Ok(f) = std::env::var("FERRIX_DLOG") { use std::io::Write; let mut f = std::fs::OpenOptions::new().append(true).create(true).open(f).unwrap(); for l in d.log.drain(..) { writeln!(f, "{l}").unwrap(); } writeln!(f, "END {:?}", self.slots[0].log).unwrap(); }
        d.t0 = None;
        [std::mem::take(&mut d.made), std::mem::take(&mut d.right)]
    }

    pub fn can_guess(&self) -> bool { self.draft.is_some() }

    /// `forward_decode` with guesses. If `tok` is the next guess of the last step, all is there.
    pub(super) fn decode_ahead(&mut self, slot: usize, tok: u32, pos: usize) -> R {
        let d = self.draft.as_mut().ok_or("no layer that guesses")?;
        if d.used > 0 && d.at + d.used == pos && d.rows.get(d.used) == Some(&tok) {
            d.used += 1;
            d.right += 1;
            let row = d.used - 1;
            return self.take_row(row);
        }
        if let Some(t) = d.t0.take() { d.log.push(format!("STEP {} {:.3}", d.rows.len(), t.elapsed().as_secs_f64() * 1e3)); }
        if d.used > 0 && d.at + d.used == pos {
            for (i, p) in d.probs.drain(..).enumerate().take(d.used) { d.log.push(format!("GUESS {i} {p:.3} {}", u8::from(i + 1 < d.used))); }
        }
        d.probs.clear();
        let t0 = std::time::Instant::now();
        let mut ids = vec![tok];
        if d.on && d.used > 0 && d.at + d.used == pos {
            let most = d.most.min(self.core.max_ctx - pos - 1);
            // the cells whose token is known now
            let known: Vec<u32> = d.rows[1..d.used].iter().copied().chain([tok]).collect();
            let (n, log) = (known.len(), &mut self.slots[slot].log);
            log.truncate(pos);
            log.push(tok);
            let (again, long) = seen(log, most);
            let again = again.to_vec();
            if long >= d.look {
                self.draft_step(slot, &known, pos - n, None)?;
                ids.extend(again);
            } else if most > 0 {
                if n > 1 { self.draft_step(slot, &known[..n - 1], pos - n, None)?; }
                // the hidden state of a guess is what the layer itself gives, in row 0
                let (mut next, mut row) = (tok, n - 1);
                while ids.len() <= most {
                    let t1 = std::time::Instant::now();
                    let Some((guess, p)) = self.guess(slot, next, pos + ids.len() - 2, row)? else { break };
                    let d = self.draft.as_mut().unwrap();
                    d.log.push(format!("DRAFT {n} {:.3}", t1.elapsed().as_secs_f64() * 1e3));
                    d.probs.push(p);
                    if p < d.sure { break; }
                    ids.push(guess);
                    (next, row) = (guess, 0);
                }
            }
        }
        self.draft.as_mut().unwrap().t0 = Some(t0);
        let n = ids.len();
        let all: Vec<i32> = ids.iter().map(|&t| t as i32).chain((pos..pos + n).map(|p| p as i32)).chain(std::iter::repeat_n(slot as i32, n)).collect();
        self.decode_rows(&all, n, true)?;
        let d = self.draft.as_mut().unwrap();
        d.made += n as u64 - 1;
        (d.rows, d.at, d.used) = (ids, pos, 1);
        if n > 1 { self.take_row(0)?; }
        Ok(())
    }

    /// The logits and the token of row `row` of the last step become those of the last call.
    fn take_row(&mut self, row: usize) -> R {
        let Engine { core: c, b, batch, .. } = self;
        let (bt, s, v) = (batch.as_ref().ok_or("no rows")?, &c.gpu.stream, c.cfg.vocab);
        s.memcpy_dtod(&bt.logits.slice(row * v..(row + 1) * v), &mut b.logits)?;
        Ok(s.memcpy_dtod(&bt.next.slice(row..row + 1), &mut b.next)?)
    }

    /// The layer's guess for the token behind `tok`, how likely it is, and None if it has none. `at`: its cell, whose hidden state is in row `row` of Bufs::h;
    /// row 0 then has the one of the layer.
    fn guess(&mut self, slot: usize, tok: u32, at: usize, row: usize) -> R<Option<(u32, f32)>> {
        self.draft_step(slot, &[tok], at, Some(row))?;
        let d = self.draft.as_ref().unwrap();
        // a bit that flips on the way costs a guess, nothing else
        let best = self.core.gpu.stream.clone_dtoh(&d.best)?;
        self.core.gpu.stream.synchronize()?;
        Ok((best[0] >= 0 && (best[0] as usize) < self.core.cfg.vocab).then_some((best[0] as u32, f32::from_bits(best[1] as u32))))
    }

    /// Run the layer for the cells from `at` on, whose tokens are `toks`. Without `row` their hidden states are the first rows of Bufs::h, and only their K and V
    /// are made.
    fn draft_step(&mut self, slot: usize, toks: &[u32], at: usize, row: Option<usize>) -> R {
        let n = toks.len();
        let ids: Vec<i32> = toks.iter().map(|&t| t as i32).chain((at..at + n).map(|p| p as i32)).chain(std::iter::repeat_n(slot as i32, n)).collect();
        self.core.gpu.ids_upload_verified(&ids, &mut self.b.tok)?;
        if let (Some(m), Some(_)) = (&self.core.moe, row) { m.step_layer(self.core.cfg.layers)?; }
        if !self.use_graph || !self.core.graph_ok() { return self.draft_launches(n, row); }
        let i = row.map_or(n - 1, |r| ROWS + r);
        if self.draft.as_ref().is_some_and(|d| d.graphs[i].is_none()) {
            let stream = self.core.gpu.stream.clone();
            let g = DecodeGraph::fixed(&stream, || {
                let before = self.core.prof.launches.get();
                self.draft_launches(n, row)?;
                Ok(self.core.prof.launches.get() - before)
            })?;
            self.draft.as_mut().unwrap().graphs[i] = Some(g);
        }
        self.draft.as_mut().unwrap().graphs[i].as_mut().unwrap().replay()
    }

    fn draft_launches(&mut self, n: usize, row: Option<usize>) -> R {
        let Engine { core: c, b, batch, draft, .. } = self;
        let (d, bt, li) = (draft.as_mut().ok_or("no layer that guesses")?, batch.as_mut().ok_or("no rows")?, c.cfg.layers + 1);
        c.draft_input(b, &d.layer, &d.parts, row.unwrap_or(0), n, true)?;
        if row.is_none() { return c.keys_batch(&d.layer, li, bt, b, n); }
        c.layer_batch(&d.layer, li, bt, b, n)?;
        c.hyper(b, true, None, 0, n, true, false)?;
        c.hyper(b, false, Some((&d.parts.top_norm, &d.parts.top)), 0, n, true, false)?;
        c.gemv_batch("draft.lm_head", bt, n, true, &b.xn, c.head_rows(), &b.logits)?;
        let (k, nv) = (&c.q4.as_ref().and_then(|q| q.drafts.as_ref()).ok_or("no kernels for guesses")?.best, c.cfg.vocab as i32);
        c.prof.timed(&c.gpu, "draft.best", 0, 0, || launch!(c.gpu, k, (1, 1), 1024, 0; &b.logits, &nv, &mut d.best))
    }

    /// The layer's K and V for a prompt call of the `toks` from `pos0` on, whose hidden states are in Bufs::h; the last one stays there, in the first row.
    pub(super) fn draft_prompt(&mut self, toks: &[u32], pos0: usize) -> R {
        let Engine { core: c, b, draft, .. } = self;
        let Some(d) = draft else { return Ok(()) };
        let (s, t, w) = (c.gpu.stream.clone(), toks.len(), c.cfg.width());
        let next = d.coming.take();
        s.memcpy_dtod(&b.h.slice((t - 1) * w..t * w), &mut d.last)?;
        // the cell of the last token waits for the token behind it
        let mut ids: Vec<i32> = toks[1..].iter().map(|&x| x as i32).collect();
        ids.extend(next.map(|x| x as i32));
        if ids.len() > 1 {
            let n = ids.len();
            c.gpu.ids_upload_verified(&ids, &mut b.tok)?;
            c.draft_input(b, &d.layer, &d.parts, 0, n, false)?;
            c.layer(&d.layer, &mut d.st, b, n, pos0, false, &mut Keep { at: Vec::new(), saved: &mut [], lin: 0 })?;
        }
        s.memcpy_dtod(&d.last, &mut b.h.slice_mut(..w))?;
        (d.rows, d.at, d.used) = (vec![toks[t - 1]], pos0 + t - 1, 1);
        Ok(())
    }
}

impl Core {
    /// The input of the layer's attention, `xn`, for `n` cells: tokens in `tok`, hidden states in `h` from row `at` on. The first rows then have the layer's
    /// streams.
    fn draft_input(&self, b: &mut Bufs, l: &Layer, p: &Parts, at: usize, n: usize, step: bool) -> R {
        let (k, prof, eps) = (self.q4.as_ref().and_then(|q| q.drafts.as_ref()).ok_or("no kernels for guesses")?, &self.prof, self.cfg.eps);
        self.hyper_norm(b, &p.hidden_norm, at, n)?;
        prof.timed(&self.gpu, "draft.embed", 0, 0, || launch!(self.gpu, k.embed, (n, 1), 256, 0; &self.embed.buf, &b.tok, &mut b.xn, &p.embed_norm, &eps))?;
        let rows = n * qwen4::STREAMS;
        if step {
            self.gemv_q("draft.in", false, &b.xn, &[&p.embed], &[&b.tmp], n)?;
            for at in (0..rows).step_by(BATCH_MAX) { self.gemv_rows("draft.in", &b.conv, &p.hidden, &b.qkv, at, BATCH_MAX.min(rows - at))?; }
        } else {
            self.gemm("draft.in", &b.xn, &p.embed, &mut b.tmp, n)?;
            self.gemm("draft.in", &b.conv, &p.hidden, &mut b.qkv, rows)?;
        }
        prof.timed(&self.gpu, "draft.sum", 0, 0, || launch!(self.gpu, k.sum, (n, qwen4::STREAMS), 256, 0; &mut b.h, &b.tmp, &b.qkv))?;
        self.hyper(b, false, Some((&l.in_norm, &l.hc.as_ref().ok_or("a layer without hyper-connections")?[0])), 0, n, step, false)
    }
}
