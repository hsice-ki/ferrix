//! Two cards that both have the whole model read a prompt in turns. While one is at layer 10 of its call, the other can be at layer 9 of the next: in front of each
//! layer it gets what the call before left there, the K and V of its tokens or the DeltaNet and conv states. So both work all the time, a short prompt is read by
//! one card alone, and in the end each card has everything. Copies run beside the launches, and the sums of both cards say whether one arrived (issues #64, #88).
use super::*;
use cudarc::driver::{result::{memcpy_dtoh_async, memcpy_htod_async}, CudaEvent, CudaStream};
use std::sync::Arc;

/// How many calls the cards keep sums of.
const CALLS: usize = 4096;

/// What a call left on its card, until the other one has it too.
struct Leg {
    card: usize,
    call: usize,
    slot: usize,
    pos0: usize,
    t: usize,
    /// the value heads whose states the other card needs, if not all of them
    heads: Option<std::ops::Range<usize>>,
    /// when each layer was in the host's memory. Empty: nothing was sent yet
    sent: Vec<CudaEvent>,
}

/// A saved state that a call wrote on its card. No call waits for it: it goes to the other card beside the answer.
struct Owed {
    card: usize,
    slot: usize,
    saved: usize,
    /// the number of its sums once it is on its way
    call: Option<usize>,
}

struct Side {
    out: HostMem,
    /// for what goes to the host and its sums, and for what comes from there: with one for both, what comes would wait for the layer in front of what goes
    s: [Arc<CudaStream>; 2],
    /// by call: the sum of what was sent, and of what arrived
    sums: [CudaSlice<u64>; 2],
}

pub(super) struct Relay {
    sides: [Side; 2],
    /// where in `out` each layer and each saved state is
    at: Vec<usize>,
    calls: usize,
    last: Option<Leg>,
    owed: Vec<Owed>,
    /// calls (number, card, slot) that the other card has gone on from, and whose sums nobody has compared yet
    open: Vec<(usize, usize, usize)>,
    /// the card that begins the next prompt, by `turns`
    first: Cell<usize>,
    /// the card with the token and the logits
    pub(super) end: usize,
    /// milliseconds for all that a call leaves
    hop: f64,
    /// and, on each card, for the end of a prompt (Engine::end_ms)
    tail: [f64; 2],
    /// and that a prompt of several calls takes longer than `turns` expects, measured with one at the start
    late: f64,
    /// for pair-test: flip a bit of the next copy while it is in the host's memory
    pub(super) flip: bool,
    /// the last prompt was read from something wrong, and how many in a row were
    wrong: bool,
    tries: usize,
}

fn states(e: &Engine, a: &CudaSlice<u16>, b: &CudaSlice<f32>) -> [(u64, usize); 2] {
    let s = &e.core.gpu.stream;
    [(a.device_ptr(s).0, a.len() * 2), (b.device_ptr(s).0, b.len() * 4)]
}

/// What `leg` left at layer `li` of its slot: address and bytes, in the same order on both cards.
fn parts(e: &Engine, leg: &Leg, li: usize) -> Vec<(u64, usize)> {
    let (c, s) = (&e.core, &e.core.gpu.stream);
    match &e.slots[leg.slot].st[li] {
        LState::Lin { conv, s: st } => {
            let mut p = states(e, conv, st);
            if let Some(h) = &leg.heads { p[1] = (p[1].0 + (h.start * LIN_DK * LIN_DK * 4) as u64, h.len() * LIN_DK * LIN_DK * 4); }
            p.to_vec()
        }
        LState::Attn { k, v } => [k, v].into_iter().flat_map(|x| (0..c.cfg.kv_heads).map(|h| (x.device_ptr(s).0 + ((h * c.max_ctx + leg.pos0) * D_HEAD * 2) as u64, leg.t * D_HEAD * 2))).collect(),
    }
}

impl Side {
    fn new(e: &Engine, bytes: usize) -> R<Self> {
        let g = &e.core.gpu;
        Ok(Self { out: HostMem::quick(g, bytes)?, s: [g.ctx.new_stream()?, g.ctx.new_stream()?], sums: [g.stream.alloc_zeros(CALLS)?, g.stream.alloc_zeros(CALLS)?] })
    }

    fn sum_at(&self, which: usize, call: usize) -> u64 { self.sums[which].device_ptr(&self.s[which]).0 + (call % CALLS * 8) as u64 }

    /// Begin the sum `which` of a call.
    fn clear(&mut self, which: usize, call: usize) -> R { let i = call % CALLS; Ok(self.s[which].memset_zeros(&mut self.sums[which].slice_mut(i..i + 1))?) }

    /// Add up `bytes` at `at` on this card, for the sum `which` of a call.
    fn add(&self, e: &Engine, (at, bytes): (u64, usize), which: usize, call: usize) -> R {
        let (words, sum) = ((bytes / 4) as i64, self.sum_at(which, call));
        let cfg = cudarc::driver::LaunchConfig { grid_dim: (div_ceil(bytes / 4, 256).clamp(1, 4096) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: the range is that of a buffer of this card
        unsafe { self.s[which].launch_builder(&e.core.k.word_sum).arg(&at).arg(&words).arg(&sum).launch(cfg)?; }
        Ok(())
    }
}

impl Drop for Relay {
    // a copy may still be on its way to the host's memory
    fn drop(&mut self) { for s in self.sides.iter().flat_map(|s| &s.s) { let _ = s.synchronize(); } }
}

impl Relay {
    /// Send `parts` of card `card`, whose engine is `e`, to the place `li` of its `out`, summed for `call`. The event: they are there.
    fn send(&self, e: &Engine, card: usize, call: usize, li: usize, parts: &[(u64, usize)]) -> R<CudaEvent> {
        let side = &self.sides[card];
        let s = &side.s[0];
        s.wait(&e.core.gpu.stream.record_event(None)?)?;
        e.core.gpu.ctx.bind_to_thread()?;
        let mut at = self.at[li];
        for &(from, bytes) in parts {
            side.add(e, (from, bytes), 0, call)?;
            // SAFETY: this layer's part of `out`; the other card has taken what was there, or nobody wants it
            unsafe { memcpy_dtoh_async(std::slice::from_raw_parts_mut((side.out.at() as *mut u8).add(at), bytes), from, s.cu_stream())?; }
            at += bytes;
        }
        Ok(s.record_event(None)?)
    }

    /// Take what card `card` sends to the place `li` as the `parts` of the other card, whose engine is `e`. The event: they have it.
    fn fetch(&mut self, e: &Engine, card: usize, call: usize, li: usize, parts: &[(u64, usize)], sent: &CudaEvent) -> R<CudaEvent> {
        let (from, side) = (self.sides[card].out.at() as *mut u8, &self.sides[1 - card]);
        let mut at = self.at[li];
        side.s[1].wait(sent)?;
        if std::mem::take(&mut self.flip) {
            sent.synchronize()?;
            // SAFETY: a word of this layer's part, which the card has written
            unsafe { let w = from.add(at) as *mut u32; w.write(w.read() ^ 1 << 10); }
        }
        e.core.gpu.ctx.bind_to_thread()?;
        for &(to, bytes) in parts {
            // SAFETY: that part stays as it is until the call after the next one, which waits for this one
            unsafe { memcpy_htod_async(to, std::slice::from_raw_parts(from.add(at), bytes), side.s[1].cu_stream())?; }
            side.add(e, (to, bytes), 1, call)?;
            at += bytes;
        }
        Ok(side.s[1].record_event(None)?)
    }

    /// Send layer `li` of `leg` from its card `e`.
    fn send_layer(&self, e: &Engine, leg: &mut Leg, li: usize) -> R {
        leg.sent.push(self.send(e, leg.card, leg.call, li, &parts(e, leg, li))?);
        Ok(())
    }

    /// Take it on the other card `e`, whose next launches wait for it.
    fn fetch_layer(&mut self, e: &Engine, leg: &Leg, li: usize) -> R {
        let there = self.fetch(e, leg.card, leg.call, li, &parts(e, leg, li), &leg.sent[li])?;
        Ok(e.core.gpu.stream.wait(&there)?)
    }

    /// Bring the saved states that calls left on one card to the other, beside whatever both do. `wait`: until they are there. Returns the number of tries that failed.
    fn share(&mut self, pair: [&Engine; 2], wait: bool) -> R<u64> {
        let mut tries = 0;
        loop {
            let moving: Vec<_> = self.owed.iter().filter_map(|o| Some((o.call?, o.card, o.slot))).collect();
            let all = moving.len() == self.owed.len();
            if moving.is_empty() && all || !wait && all { return Ok(tries); }
            if !moving.is_empty() {
                // the others need their places in `out`
                if self.arrived(pair, &moving)? { self.owed.retain(|o| o.call.is_none()); continue; }
                tries += 1;
                eprintln!("ferrix: a saved state arrived wrong on the other card (try {tries} of {UPLOAD_TRIES})");
                if tries == UPLOAD_TRIES as u64 { return Err(format!("a saved state arrived wrong on the other card {UPLOAD_TRIES} times").into()); }
                for o in &mut self.owed { o.call = None; }
            }
            let mut used = Vec::new();
            for n in 0..self.owed.len() {
                let Owed { card, slot, saved, .. } = self.owed[n];
                if used.contains(&(card, saved)) { continue; } // of two slots: the next round
                used.push((card, saved));
                let (call, li) = (self.calls, self.at.len() - SAVED_STATES + saved);
                self.calls += 1;
                self.sides[card].clear(0, call)?;
                self.sides[1 - card].clear(1, call)?;
                let [from, to] = [card, 1 - card].map(|x| pair[x].slots[slot].saved[saved].st.iter().flat_map(|(a, b)| states(pair[x], a, b)).collect::<Vec<_>>());
                let sent = self.send(pair[card], card, call, li, &from)?;
                self.fetch(pair[1 - card], card, call, li, &to, &sent)?;
                self.owed[n].call = Some(call);
            }
            if !wait { return Ok(tries); }
        }
    }

    /// Whether what `card` sent of each of these calls is what the other card got.
    fn arrived(&self, pair: [&Engine; 2], calls: &[(usize, usize, usize)]) -> R<bool> {
        if calls.is_empty() { return Ok(true); }
        for s in self.sides.iter().flat_map(|s| &s.s) { s.synchronize()?; }
        let read = |x: usize, which: usize| pair[x].core.gpu.read_verified("sums of a call", &self.sides[x].sums[which]);
        let sums = [[read(0, 0)?, read(0, 1)?], [read(1, 0)?, read(1, 1)?]];
        Ok(calls.iter().all(|&(call, card, _)| sums[card][0][call % CALLS] == sums[1 - card][1][call % CALLS]))
    }

    /// A prompt call, on the card whose turn it is.
    #[allow(clippy::too_many_arguments)]
    fn run(&mut self, pair: [&mut Engine; 2], slot: usize, toks: &[u32], pos0: usize, logits: bool, mut cap: Option<&mut Vec<Vec<f32>>>, snaps: &[(usize, usize)]) -> R {
        let mut before = self.last.take();
        let x = before.as_ref().map_or(self.first.get(), |l| 1 - l.card);
        let [a, b] = pair;
        let (me, other) = if x == 0 { (a, b) } else { (b, a) };
        let mut call = me.begin_call(&[(slot, toks, pos0, snaps)], logits)?;
        let mut leg = Leg { card: x, call: self.calls, slot, pos0, t: toks.len(), heads: None, sent: Vec::new() };
        self.owed.extend(call.segs[0].at.iter().map(|s| Owed { card: x, slot, saved: s.1, call: None }));
        self.calls += 1;
        self.sides[x].clear(0, leg.call)?;
        let layers = me.core.cfg.layers;
        if let Some(l) = &mut before {
            if l.sent.is_empty() { for li in 0..layers { self.send_layer(other, l, li)?; } }
            self.sides[x].clear(1, l.call)?;
        }
        for li in 0..layers {
            if let Some(l) = &before { self.fetch_layer(me, l, li)?; }
            call.stop = li + 1;
            me.forward_launches(&mut call, cap.as_deref_mut(), None)?;
            // the first token of the answer does not wait for copies
            if !logits { self.send_layer(me, &mut leg, li)?; }
        }
        if let Some(l) = &before { self.open.push((l.call, l.card, slot)); }
        self.last = Some(leg);
        if logits {
            self.end = x;
            let (own, rest) = std::mem::take(&mut self.open).into_iter().partition::<Vec<_>, _>(|c| c.2 == slot);
            self.open = rest;
            self.wrong = !self.arrived(if x == 0 { [&*me, &*other] } else { [&*other, &*me] }, &own)?;
        }
        Ok(())
    }

    /// The other card gets what the last call left on its own. Returns the number of tries that failed. `due` as in Engine::bring.
    fn level(&mut self, pair: [&mut Engine; 2], due: Option<(usize, [std::ops::Range<usize>; 2])>) -> R<u64> {
        let Some(mut leg) = self.last.take() else { return Ok(0) };
        let [a, b] = pair;
        let (me, other) = if leg.card == 0 { (&*a, &mut *b) } else { (&*b, &mut *a) };
        if let Some((_, heads)) = due.filter(|d| d.0 == leg.slot && leg.sent.is_empty() && !me.slots[leg.slot].ahead) { leg.heads = Some(heads[1 - leg.card].clone()); }
        for attempt in 0..UPLOAD_TRIES {
            let layers = me.core.cfg.layers;
            if leg.sent.is_empty() { for li in 0..layers { self.send_layer(me, &mut leg, li)?; } }
            self.sides[1 - leg.card].clear(1, leg.call)?;
            for li in 0..layers { self.fetch_layer(other, &leg, li)?; }
            other.slots[leg.slot].ahead = me.slots[leg.slot].ahead;
            let of = (leg.call, leg.card, leg.slot);
            if self.arrived(if leg.card == 0 { [me, &*other] } else { [&*other, me] }, &[of])? { return Ok(attempt as u64); }
            eprintln!("ferrix: what one card read arrived wrong on the other (try {} of {UPLOAD_TRIES})", attempt + 1);
            leg.sent.clear();
            self.sides[leg.card].clear(0, leg.call)?;
        }
        Err(format!("what one card read arrived wrong on the other {UPLOAD_TRIES} times").into())
    }
}

impl Engine {
    /// Two engines with the whole model as one that reads prompts with both.
    pub(super) fn in_turns(mut a: Engine, mut b: Engine) -> R<Self> {
        let tail = [a.end_ms()?, b.end_ms()?];
        let c = &a.core.cfg;
        let state = |lin: &mut dyn Iterator<Item = &LState>| lin.map(|l| match l { LState::Lin { conv, s } => conv.len() * 2 + s.len() * 4, LState::Attn { .. } => 0 }).sum::<usize>();
        let keys = 2 * c.kv_heads * a.core.tmax.max(b.core.tmax) * D_HEAD * 2;
        let (mut at, mut next) = (Vec::new(), 0);
        for l in &a.slots[0].st { at.push(next); next += state(&mut std::iter::once(l)).max(if matches!(l, LState::Attn { .. }) { keys } else { 0 }); }
        for _ in 0..SAVED_STATES { at.push(next); next += state(&mut a.slots[0].st.iter()); }
        let relay = Relay { sides: [Side::new(&a, next)?, Side::new(&b, next)?], at, calls: 0, last: None, owed: Vec::new(), open: Vec::new(), first: Cell::new(0), end: 0, hop: 0.0, tail, late: 0.0, flip: false, wrong: false, tries: 0 };
        let mut a = a.beside(b, relay);
        let t = a.core.tmax.min(a.core.max_ctx);
        let toks: Vec<u32> = (0..t as u32).collect();
        let mut hop = f64::INFINITY;
        for _ in 0..3 {
            a.reset(0)?;
            a.forward(0, &toks, 0, true, None)?;
            a.sync()?;
            let t = Instant::now();
            a.even()?;
            a.sync()?;
            hop = hop.min(t.elapsed().as_secs_f64() * 1e3);
        }
        a.relay().unwrap().hop = hop;
        let (len, layers) = (8 * CHUNK_STEP, a.core.cfg.layers);
        let calls = [&a.core.calls[..], &a.next.as_ref().ok_or("one card only")?.e.core.calls];
        if len <= t && calls.iter().all(|c| !c.is_empty()) {
            let (want, ends, _) = turns(len, calls, layers, hop, tail, 0.0);
            let mut ms = f64::INFINITY;
            for _ in 0..if ends.len() > 1 { 3 } else { 0 } {
                a.sync()?;
                let t = Instant::now();
                a.reset(0)?;
                a.prefill(0, &toks[..len], None)?;
                a.read_token()?;
                ms = ms.min(t.elapsed().as_secs_f64() * 1e3);
            }
            if ms.is_finite() { a.relay().unwrap().late = (ms - want).max(0.0); }
        }
        a.reset(0)?;
        Ok(a)
    }

    /// Milliseconds that a call takes longer if the prompt ends in it: the rest of the last layer, the logits and the token.
    fn end_ms(&mut self) -> R<f64> {
        let toks: Vec<u32> = (0..CHUNK_STEP as u32).collect();
        let mut best = [f64::INFINITY; 2];
        for ends in [false, true].into_iter().cycle().take(6) {
            self.reset(0)?;
            self.sync()?;
            let t = Instant::now();
            self.forward(0, &toks, 0, ends, None)?;
            self.sync()?;
            let b = &mut best[usize::from(ends)];
            *b = b.min(t.elapsed().as_secs_f64() * 1e3);
        }
        self.reset(0)?;
        Ok((best[1] - best[0]).max(0.0))
    }

    fn relay(&mut self) -> Option<&mut Relay> { self.next.as_mut()?.relay.as_mut() }

    /// A prompt call of two cards that read in turns.
    pub(super) fn leg(&mut self, slot: usize, toks: &[u32], pos0: usize, logits: bool, cap: Option<&mut Vec<Vec<f32>>>, snaps: &[(usize, usize)]) -> R {
        self.slots[slot].cut(pos0);
        let mut n = self.next.take().ok_or("one card only")?;
        let multi::Next { e, relay, flips, .. } = &mut *n;
        let r = relay.as_mut().ok_or("no turns")?;
        let done = if r.last.as_ref().is_some_and(|l| l.slot != slot) { r.level([self, e], None).map(|t| flips.set(flips.get() + t)) } else { Ok(()) };
        let done = done.and_then(|_| r.run([self, e], slot, toks, pos0, logits, cap, snaps));
        flips.set(flips.get() + u64::from(r.wrong));
        self.next = Some(n);
        done
    }

    /// On two cards that read in turns: from here on both have what the slots hold.
    pub fn even(&mut self) -> R { self.bring(None) }

    /// `even`. `due`: this slot now writes its answer, with these value heads on each card, so no card needs the others at the end of the prompt.
    pub(super) fn bring(&mut self, due: Option<(usize, [std::ops::Range<usize>; 2])>) -> R {
        let Some(mut n) = self.next.take() else { return Ok(()) };
        let multi::Next { e, relay, flips, .. } = &mut *n;
        let wait = due.is_none();
        let done = relay.as_mut().map_or(Ok(0), |r| { let t = r.level([self, e], due)?; Ok(t + r.share([&*self, &*e], wait)?) });
        if let Ok(tries) = done { flips.set(flips.get() + tries); }
        self.next = Some(n);
        done.map(|_| ())
    }

    /// Slot `slot` begins anew: nobody needs what its last call left.
    pub(super) fn drop_leg(&mut self, slot: usize) {
        let Some(r) = self.relay() else { return };
        r.last.take_if(|l| l.slot == slot);
        r.open.retain(|c| c.2 != slot);
        // one on its way must not land on what the next prompt saves
        if r.owed.iter().any(|o| o.slot == slot && o.call.is_some()) { for s in r.sides.iter().flat_map(|s| &s.s) { let _ = s.synchronize(); } }
        r.owed.retain(|o| o.slot != slot);
    }

    /// Whether the prompt that just ended was read from something that arrived wrong, and has to be read again.
    pub(super) fn again(&mut self) -> R<bool> {
        let Some(r) = self.relay() else { return Ok(false) };
        if !std::mem::take(&mut r.wrong) { r.tries = 0; return Ok(false); }
        r.tries += 1;
        if r.tries >= UPLOAD_TRIES { return Err(format!("what one card read arrived wrong on the other {UPLOAD_TRIES} times").into()); }
        eprintln!("ferrix: what one card read arrived wrong on the other; the prompt is read again (try {} of {UPLOAD_TRIES})", r.tries);
        Ok(true)
    }
}

impl Relay {
    /// Ends of the calls of a prompt of `len` tokens, by the calls measured on each card.
    pub(super) fn ends(&self, len: usize, calls: [&[CallRec]; 2], layers: usize) -> Vec<usize> {
        let (_, ends, first) = turns(len, calls, layers, self.hop, self.tail, self.late);
        self.first.set(first);
        ends
    }

    /// The first card begins the next prompt.
    pub(super) fn plain(&self) { self.first.set(0); }
}

/// How two cards read a prompt of `len` tokens in turns the fastest: the milliseconds, the ends of the calls, and the card that begins. A call can begin when the one before it is a
/// layer ahead, and `hop` milliseconds are what the copies of all layers take. `tail`: what the end of the prompt takes on each card. `late`: what a prompt of
/// several calls takes more.
pub fn turns(len: usize, calls: [&[CallRec]; 2], layers: usize, hop: f64, tail: [f64; 2], late: f64) -> (f64, Vec<usize>, usize) {
    #[derive(Clone, Copy)]
    struct At { card: usize, pos: usize, free: [f64; 2], begin: f64, layer: f64, end: f64 }
    let ms = |card: usize, pos: usize, t: usize| { let c = &calls[card][(t.div_ceil(CHUNK_STEP) - 1).min(calls[card].len() - 1)]; c.ms + c.ms_per_ki * pos as f64 / 1024.0 };
    let step = |a: At, t: usize| {
        let (ms, lag) = (ms(a.card, a.pos, t), if a.pos == 0 { 0.0 } else { hop / layers as f64 });
        let begin = a.free[a.card].max(a.begin + a.layer + lag);
        let end = (begin + ms).max(if a.pos == 0 { 0.0 } else { a.end + ms / layers as f64 + lag });
        let mut free = a.free;
        free[a.card] = end;
        At { card: 1 - a.card, pos: a.pos + t, free, begin, layer: ms / layers as f64, end }
    };
    let done = |a: At, n: usize| a.end + tail[1 - a.card] + if n > 1 { late } else { 0.0 };
    let most = [calls[0].len() * CHUNK_STEP, calls[1].len() * CHUNK_STEP];
    let mut best = (f64::INFINITY, Vec::new(), 0);
    for first in 0..2 {
        let start = At { card: first, pos: 0, free: [0.0; 2], begin: 0.0, layer: 0.0, end: 0.0 };
        // long prompts repeat a pair of calls that take equally long; the rest is read in one or two calls
        for i in (1..=calls[first].len()).filter(|i| len <= 4096 || i * CHUNK_STEP * 4 > most[first]) {
            let (x, want) = (i * CHUNK_STEP, ms(first, 0, i * CHUNK_STEP));
            let y = (1..=calls[1 - first].len()).map(|j| j * CHUNK_STEP).min_by(|&p, &q| (ms(1 - first, 0, p) - want).abs().total_cmp(&(ms(1 - first, 0, q) - want).abs())).unwrap_or(CHUNK_STEP);
            let (mut at, mut ends) = (start, Vec::new());
            loop {
                let left = len - at.pos;
                // a prompt does not end in a short call, unless it is one
                if left < CHUNK_STEP && at.pos > 0 { break; }
                if left <= most[first] {
                    let one = done(step(at, left), ends.len() + 1);
                    if one < best.0 { best = (one, [&ends[..], &[len]].concat(), first); }
                }
                if left <= most[0] + most[1] {
                    for a in (1..=calls[first].len()).map(|j| j * CHUNK_STEP).filter(|&a| a + CHUNK_STEP <= left && left - a <= most[1 - first]) {
                        let two = done(step(step(at, a), left - a), 2);
                        if two < best.0 { best = (two, [&ends[..], &[at.pos + a, len]].concat(), first); }
                    }
                }
                if left <= x + y { break; }
                at = step(step(at, x), y);
                ends.extend([at.pos - y, at.pos]);
            }
        }
    }
    best
}
