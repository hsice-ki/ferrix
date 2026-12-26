//! The scheduler of `--slots`: a waiting request is admitted into a free slot, its prompt is read one prefill call at a time, every running one takes one
//! decode token per step, and it leaves at its stop id, its token limit, the end of the context or when its caller wants no more. The caller runs one
//! `read` and one `step` in turn, and `read` leaves the answers their share of the time (ANSWER_SHARE), so a long prompt slows them down only a little.
//! A prompt that starts like one another slot holds copies that start (Engine::read_begin), and one that starts like a prompt being read waits for it.
//! No preemption: a request that found no slot waits. What a request gets is what it gets alone (Engine::step); the prefill and the rules of when it
//! ends are those of `run`.
use crate::gpu::R;
use crate::model::{Engine, Lane, Reading, CHUNK_STEP};
use crate::sample::Sampling;
use std::collections::VecDeque;
use std::time::Instant;

/// While answers run, a prefill call holds them up for at most about this long, in milliseconds.
const CALL_MS: f64 = 50.0;
/// A prompt with no more than this left to read, in milliseconds, is read at once: its answer starts without delay, and the others hardly notice.
const SHORT_MS: f64 = 150.0;
/// The share of the time that the answers keep while a longer prompt is read. The rest is the prompt's: it takes 1 / (1 - share) as long as alone.
const ANSWER_SHARE: f64 = 0.7;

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
    reused: usize,
}

/// A request that has left its slot: its job, and the prompt tokens it did not have to read, or the error if it failed.
pub type Ended<J> = (J, Result<usize, String>);

pub struct Sched<J> {
    /// Someone waits for the answers as they come: they keep their share of the time. Else prompts are read as fast as they can be.
    pub live: bool,
    /// requests whose prompt is not read to its end, the next to read first; None: not begun
    reading: VecDeque<(usize, Request<J>, Option<Reading>)>,
    running: Vec<Running<J>>,
    /// milliseconds of decode steps that the answers have to come before a long prompt is read on
    owed: f64,
}

/// Length of the common start.
fn common(a: &[u32], b: &[u32]) -> usize { a.iter().zip(b).take_while(|(a, b)| a == b).count() }

impl<J> Sched<J> {
    pub fn new(live: bool) -> Self { Self { live, reading: VecDeque::new(), running: Vec::new(), owed: 0.0 } }

    pub fn running(&self) -> usize { self.running.len() }

    pub fn reading(&self) -> usize { self.reading.len() }

    /// Slots that are taken.
    pub fn busy(&self) -> usize { self.reading.len() + self.running.len() }

    /// The free slot for `prompt`: the one that loses the fewest tokens it holds, since a start that any slot holds can be copied; of those the one with the
    /// longest start of the prompt. None: all `slots` are taken.
    pub fn free_slot(&self, e: &Engine, slots: usize, prompt: &[u32]) -> Option<usize> {
        let taken = |s: usize| self.running.iter().any(|r| r.lane.slot == s) || self.reading.iter().any(|r| r.0 == s);
        (0..slots).filter(|&s| !taken(s)).min_by_key(|&s| {
            let (common, held) = e.held(s, prompt);
            (held - common, std::cmp::Reverse(common), s)
        })
    }

    /// Give a request the free slot `slot`; `read` reads its prompt.
    pub fn admit(&mut self, slot: usize, r: Request<J>) { self.reading.push_back((slot, r, None)); }

    /// A prompt that is not begun waits while one that is being read will come past a longer common start than any slot has yet.
    fn waits(&self, e: &Engine, i: usize) -> bool {
        let (_, r, None) = &self.reading[i] else { return false };
        let known = e.known(&r.prompt);
        self.reading.iter().filter_map(|(_, o, at)| Some((common(&o.prompt, &r.prompt), at.as_ref()?)))
            .any(|(same, at)| at.saves().any(|p| p > known && p <= same && p + CHUNK_STEP <= r.prompt.len()))
    }

    /// Whose prompt gets the next prefill call, as a position in `reading`, and whether the answers get their share for it. None: nobody's yet.
    fn turn(&self, e: &Engine) -> Option<(usize, bool)> {
        // one that waits does so for one that was begun, so somebody is always ready
        let mut ready = (0..self.reading.len()).filter(|&i| !self.waits(e, i)).peekable();
        let first = *ready.peek()?;
        if !self.live || self.running.is_empty() { return Some((first, false)); }
        let left = |i: usize| {
            let (_, r, at) = &self.reading[i];
            let from = at.as_ref().map_or_else(|| e.known(&r.prompt), Reading::at);
            e.core.read_ms(from, r.prompt.len() - from, CALL_MS)
        };
        let short = ready.map(|i| (left(i), i)).filter(|x| x.0 <= SHORT_MS).min_by(|a, b| a.0.total_cmp(&b.0));
        match short {
            // however many short ones come, a long one is read on after some time
            Some((_, i)) if self.owed > -10.0 * CALL_MS => Some((i, false)),
            _ => (self.owed <= 0.0).then_some((first, true)),
        }
    }

    /// Requests whose prompt is still being read and that `gone` names leave their slot. What was read of them stays there for a later prompt.
    pub fn drop_reading(&mut self, gone: impl Fn(&J) -> bool) -> Vec<J> {
        let (left, stay): (VecDeque<_>, _) = std::mem::take(&mut self.reading).into_iter().partition(|(_, r, _)| gone(&r.job));
        self.reading = stay;
        left.into_iter().map(|(_, r, _)| r.job).collect()
    }

    /// One prefill call for the request whose turn it is, or none if it is the turn of the answers. After its last one the first token goes to `on_tok`,
    /// which returns false to end the reply. A request that ends here is returned.
    pub fn read(&mut self, e: &mut Engine, on_tok: &mut impl FnMut(&mut J, u32) -> bool, logits: FirstLogits<J>) -> Option<Ended<J>> {
        let (i, shares) = self.turn(e)?;
        let (slot, r, reading) = self.reading.remove(i)?;
        let started = Instant::now();
        let mut reading = match reading.map_or_else(|| {
            // the first message of a chat, often the system prompt of many, and what the prompts that wait here have in common with this one
            let first = r.prompt.iter().position(|t| r.stops.contains(t)).map_or(0, |i| i + 1);
            let queued = self.reading.iter().map(|o| common(&o.1.prompt, &r.prompt)).max().unwrap_or(0);
            e.read_begin(slot, &r.prompt, &[first, queued])
        }, Ok) {
            Ok(reading) => reading,
            Err(error) => {
                e.forget(slot);
                return Some((r.job, Err(error.to_string())));
            }
        };
        let within = (self.live && !self.running.is_empty()).then_some(CALL_MS);
        let first = (|| -> R<Option<u32>> {
            if !e.read_call(slot, &r.prompt, &mut reading, within)? {
                if shares {
                    e.core.gpu.stream.synchronize()?;
                    self.owed = started.elapsed().as_secs_f64() * 1e3 * ANSWER_SHARE / (1.0 - ANSWER_SHARE);
                }
                return Ok(None);
            }
            if let Some(s) = &r.sampling { e.sample(s, 0)?; }
            let tok = e.read_token()?;
            if let Some(f) = logits { f(&r.job, e.read_logits()?); }
            Ok(Some(tok))
        })();
        let tok = match first {
            Ok(Some(t)) => t,
            Ok(None) => {
                self.reading.push_back((slot, r, Some(reading)));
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
        let reused = reading.reused;
        if !crate::more(wanted, tok, &stops, 1, n, pos, e.core.max_ctx) { return Some((job, Ok(reused))); }
        self.running.push(Running { job, lane: Lane { slot, tok, pos, sampling: sampling.map(|s| (s, 1)) }, made: 1, n, stops, reused });
        None
    }

    /// One decode token for every running request. Returns those that ended. `logits` takes one row per request that ran, with its job.
    pub fn step(&mut self, e: &mut Engine, on_tok: &mut impl FnMut(&mut J, u32) -> bool, mut logits: Option<&mut dyn FnMut(&J, Vec<f32>)>) -> Vec<Ended<J>> {
        let mut ended = Vec::new();
        if self.running.is_empty() { return ended; }
        let started = Instant::now();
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
            if crate::more(wanted, tok, &r.stops, r.made, r.n, r.lane.pos, e.core.max_ctx) { kept.push(r); } else { ended.push((r.job, Ok(r.reused))); }
        }
        self.running = kept;
        self.owed -= started.elapsed().as_secs_f64() * 1e3;
        ended
    }
}
