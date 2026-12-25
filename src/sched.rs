//! The scheduler of `--slots`: a waiting request is admitted into a free slot, its prompt is read one prefill call at a time, every running one takes one
//! decode token per step, and it leaves at its stop id, its token limit, the end of the context or when its caller wants no more. The caller runs one
//! `read` and one `step` in turn, so a long prompt holds up nobody for longer than one call, and prompts that are read at the same time take turns.
//! No preemption: a request that found no slot waits. What a request gets is what it gets alone (Engine::step); the prefill and the rules of when it
//! ends are those of `run`.
use crate::gpu::R;
use crate::model::{Engine, Lane, Reading};
use crate::sample::Sampling;
use std::collections::VecDeque;

/// One request to run: `job` is the caller's, the rest is what `run` takes.
pub struct Request<J> {
    pub job: J,
    pub prompt: Vec<u32>,
    pub n: usize,
    pub stops: Vec<u32>,
    pub sampling: Option<Sampling>,
}

/// `logits` in `read`: takes the logits of a request's first token.
pub type FirstLogits<'a, J> = Option<&'a mut dyn FnMut(&J, Vec<f32>)>;

struct Running<J> {
    job: J,
    lane: Lane,
    made: usize,
    n: usize,
    stops: Vec<u32>,
}

/// A request that has left its slot: its job, and the error if it failed.
pub type Ended<J> = (J, Result<(), String>);

pub struct Sched<J> {
    /// requests whose prompt is not read to its end, the next to read first
    reading: VecDeque<(usize, Request<J>, Reading)>,
    running: Vec<Running<J>>,
}

impl<J> Sched<J> {
    pub fn new() -> Self { Self { reading: VecDeque::new(), running: Vec::new() } }

    pub fn running(&self) -> usize { self.running.len() }

    pub fn reading(&self) -> usize { self.reading.len() }

    /// Slots that are taken.
    pub fn busy(&self) -> usize { self.reading.len() + self.running.len() }

    /// The free slot for `prompt`: the one that holds the longest start of it, else the one with the least to lose. None: all `slots` are taken.
    pub fn free_slot(&self, e: &Engine, slots: usize, prompt: &[u32]) -> Option<usize> {
        let taken = |s: usize| self.running.iter().any(|r| r.lane.slot == s) || self.reading.iter().any(|r| r.0 == s);
        (0..slots).filter(|&s| !taken(s)).max_by_key(|&s| {
            let (common, held) = e.held(s, prompt);
            (common, std::cmp::Reverse((held, s)))
        })
    }

    /// Give a request the free slot `slot`; `read` reads its prompt. A request that fails here is returned.
    pub fn admit(&mut self, e: &mut Engine, slot: usize, r: Request<J>) -> Option<Ended<J>> {
        match e.read_begin(slot, &r.prompt) {
            Ok(reading) => {
                self.reading.push_back((slot, r, reading));
                None
            }
            Err(error) => {
                e.forget(slot);
                Some((r.job, Err(error.to_string())))
            }
        }
    }

    /// Requests whose prompt is still being read and that `gone` names leave their slot. What was read of them stays there for a later prompt.
    pub fn drop_reading(&mut self, gone: impl Fn(&J) -> bool) -> Vec<J> {
        let (left, stay): (VecDeque<_>, _) = std::mem::take(&mut self.reading).into_iter().partition(|(_, r, _)| gone(&r.job));
        self.reading = stay;
        left.into_iter().map(|(_, r, _)| r.job).collect()
    }

    /// One prefill call for the request whose turn it is. After its last one the first token goes to `on_tok`, which returns false to end the reply. A
    /// request that ends here is returned.
    pub fn read(&mut self, e: &mut Engine, on_tok: &mut impl FnMut(&mut J, u32) -> bool, logits: FirstLogits<J>) -> Option<Ended<J>> {
        let (slot, r, mut reading) = self.reading.pop_front()?;
        let first = (|| -> R<Option<u32>> {
            if !e.read_call(slot, &r.prompt, &mut reading)? { return Ok(None); }
            if let Some(s) = &r.sampling { e.sample(s, 0)?; }
            let tok = e.read_token()?;
            if let Some(f) = logits { f(&r.job, e.read_logits()?); }
            Ok(Some(tok))
        })();
        let tok = match first {
            Ok(Some(t)) => t,
            Ok(None) => {
                self.reading.push_back((slot, r, reading));
                return None;
            }
            Err(error) => {
                e.forget(slot);
                return Some((r.job, Err(error.to_string())));
            }
        };
        let Request { mut job, prompt, n, stops, sampling } = r;
        let wanted = on_tok(&mut job, tok);
        let pos = prompt.len();
        if !crate::more(wanted, tok, &stops, 1, n, pos, e.core.max_ctx) { return Some((job, Ok(()))); }
        self.running.push(Running { job, lane: Lane { slot, tok, pos, sampling: sampling.map(|s| (s, 1)) }, made: 1, n, stops });
        None
    }

    /// One decode token for every running request. Returns those that ended. `logits` takes one row per request that ran, with its job.
    pub fn step(&mut self, e: &mut Engine, on_tok: &mut impl FnMut(&mut J, u32) -> bool, mut logits: Option<&mut dyn FnMut(&J, Vec<f32>)>) -> Vec<Ended<J>> {
        let mut ended = Vec::new();
        if self.running.is_empty() { return ended; }
        let lanes: Vec<Lane> = self.running.iter().map(|r| r.lane).collect();
        let mut rows = Vec::new();
        let next = match e.step(&lanes, logits.is_some().then_some(&mut rows)) {
            Ok(next) => next,
            Err(error) => {
                // a failed step is every request's: none of the slots can be trusted
                for r in self.running.drain(..) {
                    e.forget(r.lane.slot);
                    ended.push((r.job, Err(error.to_string())));
                }
                return ended;
            }
        };
        if let Some(f) = logits.as_deref_mut() {
            for (r, row) in self.running.iter().zip(rows) { f(&r.job, row); }
        }
        let mut kept = Vec::with_capacity(self.running.len());
        for (mut r, tok) in self.running.drain(..).zip(next) {
            let Some(tok) = tok else {
                e.forget(r.lane.slot);
                ended.push((r.job, Err("no next token: a logit is NaN or +infinity, or all are -infinity (most likely an activation is larger than fp16 can hold, 65504)".into())));
                continue;
            };
            r.lane.tok = tok;
            r.lane.pos += 1;
            r.made += 1;
            if let Some((_, at)) = &mut r.lane.sampling { *at = r.made as u64; }
            let wanted = on_tok(&mut r.job, tok);
            if crate::more(wanted, tok, &r.stops, r.made, r.n, r.lane.pos, e.core.max_ctx) { kept.push(r); } else { ended.push((r.job, Ok(()))); }
        }
        self.running = kept;
        ended
    }
}
