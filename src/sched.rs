//! The scheduler of `--slots`: a waiting request is admitted into a free slot, its prompt is read one prefill call at a time, every running one takes
//! part in every decode step, which gives it a token, or more where guesses were right, and it leaves at its stop id, its token limit, the end of the
//! context or when its caller wants no more. The caller runs one `read` and one `step` in turn, and `read` leaves the answers their share of
//! the time (ANSWER_SHARE), so a long prompt slows them down only a little.
//! A prompt that starts like one another slot holds copies that start (Engine::read_begin), and one that starts like a prompt being read waits for it.
//! Short prompts share a call. With experts, whose calls take long, a call stops between two layers: the answers take steps there, and a short prompt is read
//! beside a long one (Engine::read_call).
//! No preemption: a request that found no slot waits. What a request gets is what it gets alone (Engine::step); the prefill and the rules of when it
//! ends are those of `run`.
use crate::gpu::R;
use crate::model::{Engine, Lane, Prompt, Reading, BATCH_MAX, CHUNK_STEP};
use crate::rules::{Known, Rules};
use crate::sample::Sampling;
use std::collections::VecDeque;
use std::time::Instant;

/// While answers run, a prefill call holds them up for at most about this long, in milliseconds.
const CALL_MS: f64 = 50.0;
/// A prompt with no more than this left to read, in milliseconds, is read at once: its answer starts without delay, and the others hardly notice.
const SHORT_MS: f64 = 150.0;
/// The same with experts, where the answers take a step after every CALL_MS of it.
const SHORT_CUT_MS: f64 = 500.0;
/// Most tokens of a call for several prompts without experts. Above, a prompt more takes as long as a call of its own, and the first ones would only wait.
const TOGETHER: usize = 512;
/// The share of the time that the answers keep while a longer prompt is read. The rest is the prompt's: it takes 1 / (1 - share) as long as alone.
const ANSWER_SHARE: f64 = 0.7;

/// One request to run: `job` is the caller's, the rest is what `run` takes.
pub struct Request<J> {
    pub job: J,
    pub prompt: Vec<u32>,
    pub n: usize,
    pub stops: Vec<u32>,
    pub sampling: Option<Sampling>,
    pub rules: Option<Box<Rules>>,
}

/// `logits` in `read`: takes the logits of a request's first token.
pub type FirstLogits<'a, J> = Option<&'a mut dyn FnMut(&J, Vec<f32>)>;

struct Running<J> {
    job: J,
    lane: Lane,
    made: usize,
    n: usize,
    stops: Vec<u32>,
    rules: Option<Box<Rules>>,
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
    /// the last call that stopped was one of short prompts: a long one is next
    short: bool,
}

/// Length of the common start.
fn common(a: &[u32], b: &[u32]) -> usize { a.iter().zip(b).take_while(|(a, b)| a == b).count() }

impl<J> Sched<J> {
    pub fn new(live: bool) -> Self { Self { live, reading: VecDeque::new(), running: Vec::new(), owed: 0.0, short: false } }

    pub fn running(&self) -> usize { self.running.len() }

    pub fn reading(&self) -> usize { self.reading.len() }

    /// Whether a prompt that is still being read is one that `f` picks.
    pub fn reads(&self, f: impl Fn(&J) -> bool) -> bool { self.reading.iter().any(|r| f(&r.1.job)) }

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

    /// Tokens of the `i`-th prompt that are still to be read.
    fn left(&self, e: &Engine, i: usize) -> usize {
        let (_, r, at) = &self.reading[i];
        r.prompt.len() - at.as_ref().map_or_else(|| e.known(&r.prompt), Reading::at)
    }

    /// The `i`-th prompt, and those of `ready` that can end in the same call with it, if that takes at most `most` tokens.
    fn with(&self, e: &Engine, i: usize, ready: &[usize], most: usize) -> Vec<usize> {
        let (mut all, own) = (vec![i], self.left(e, i));
        // a single token runs other kernels
        let Some(mut room) = most.min(e.together()).checked_sub(own).filter(|_| own > 1) else { return all };
        for &j in ready {
            let left = self.left(e, j);
            if all.contains(&j) || left < 2 || left > room || all.len() == BATCH_MAX { continue; }
            // one that can copy a start from another when that is read does not read it too
            let (r, known) = (&self.reading[j].1, self.reading[j].1.prompt.len() - left);
            if all.iter().any(|&k| common(&self.reading[k].1.prompt, &r.prompt).saturating_sub(CHUNK_STEP) / CHUNK_STEP * CHUNK_STEP > known) { continue; }
            room -= left;
            all.push(j);
        }
        all
    }

    /// Whose prompts get the next prefill call, as positions in `reading`, and whether the answers get their share for it. None: nobody's yet.
    fn turn(&self, e: &Engine) -> Option<(Vec<usize>, bool)> {
        // one that waits does so for one that was begun, so somebody is always ready
        let mut ready: Vec<usize> = (0..self.reading.len()).filter(|&i| !self.waits(e, i)).collect();
        if e.cuts() && self.live { return self.turn_cut(e, ready); }
        let &first = ready.first()?;
        let most = if e.cuts() { usize::MAX } else { TOGETHER };
        if !self.live || self.running.is_empty() { return Some((self.with(e, first, &ready, most), false)); }
        let ms = |i: usize| { let n = self.left(e, i); e.read_ms(self.reading[i].1.prompt.len() - n, n, CALL_MS) };
        let short = ready.iter().map(|&i| (ms(i), i)).filter(|x| x.0 <= SHORT_MS).min_by(|a, b| a.0.total_cmp(&b.0));
        let most = most.min(e.within(CALL_MS));
        match short {
            // however many short ones come, a long one is read on after some time
            Some((_, i)) if self.owed > -10.0 * CALL_MS => { ready.retain(|&i| ms(i) <= SHORT_MS); Some((self.with(e, i, &ready, most), false)) }
            _ => (self.owed <= 0.0).then(|| (self.with(e, first, &ready, most), true)),
        }
    }

    /// `turn` where calls can stop: one of short prompts and one of a long prompt are on their way at the same time, and take turns.
    fn turn_cut(&self, e: &Engine, ready: Vec<usize>) -> Option<(Vec<usize>, bool)> {
        let stopped: Vec<Vec<usize>> = e.stopped().map(|slots| slots.iter().filter_map(|s| self.reading.iter().position(|r| r.0 == *s)).collect()).collect();
        let size = |who: &[usize]| who.iter().map(|&i| self.left(e, i)).sum::<usize>();
        let fresh: Vec<usize> = ready.into_iter().filter(|i| !stopped.iter().flatten().any(|s| s == i)).collect();
        let mut short = stopped.iter().find(|w| size(w) <= e.short()).cloned();
        let mut long = stopped.iter().find(|w| size(w) > e.short()).cloned();
        if short.is_none() && let Some(&i) = fresh.iter().filter(|&&i| self.left(e, i) <= e.short()).min_by_key(|&&i| self.left(e, i)) {
            // in the larger buffers too, while no long prompt has them
            short = [e.together(), e.short()].into_iter().filter(|&n| long.is_none() || n <= e.short()).map(|n| self.with(e, i, &fresh, n)).find(|w| e.takes(size(w)));
        }
        if long.is_none() { long = fresh.iter().find(|&&i| self.left(e, i) > e.short() && e.takes(self.left(e, i))).map(|&i| self.with(e, i, &fresh, usize::MAX)); }
        if let Some(who) = &short && !self.running.is_empty() && self.owed > -10.0 * CALL_MS && e.read_ms(0, size(who), CALL_MS) <= SHORT_CUT_MS { return Some((who.clone(), false)); }
        if !self.running.is_empty() && self.owed > 0.0 { return None; }
        let who = if self.short { long.or(short) } else { short.or(long) }?;
        Some((who, !self.running.is_empty()))
    }

    /// Requests whose prompt is still being read and that `gone` names leave their slot. What was read of them stays there for a later prompt.
    pub fn drop_reading(&mut self, e: &mut Engine, gone: impl Fn(&J) -> bool) -> Vec<J> {
        // one that shares a call that has stopped stays until that is over
        let shared: Vec<usize> = e.stopped().filter(|s| s.len() > 1).flatten().collect();
        let (left, stay): (VecDeque<_>, _) = std::mem::take(&mut self.reading).into_iter().partition(|(slot, r, _)| gone(&r.job) && !shared.contains(slot));
        self.reading = stay;
        left.into_iter().map(|(slot, r, _)| { e.give_up(slot); e.rest(slot); r.job }).collect()
    }

    /// One prefill call, or a part of one, for the requests whose turn it is, or none if it is the turn of the answers. When a prompt is read, the first token
    /// goes to `on_tok`, which returns false to end the reply. The requests that end here are returned.
    pub fn read(&mut self, e: &mut Engine, on_tok: &mut impl FnMut(&mut J, u32, Option<Known>) -> bool, mut logits: FirstLogits<J>) -> Vec<Ended<J>> {
        let mut ended = Vec::new();
        let Some((who, shares)) = self.turn(e) else { return ended };
        let started = Instant::now();
        let mut all: Vec<_> = self.reading.drain(..).map(Some).collect();
        let mut taken: Vec<_> = who.iter().filter_map(|&i| all[i].take()).collect();
        self.reading = all.into_iter().flatten().collect();
        let mut calls: Vec<(usize, Request<J>, Reading)> = Vec::new();
        while !taken.is_empty() {
            // to begin takes 10 to 200 ms with experts, and the answers wait: the others in the next call
            if self.live && !self.running.is_empty() && !calls.is_empty() && taken[0].2.is_none() && started.elapsed().as_secs_f64() * 1e3 > SHORT_MS {
                while let Some(waits) = taken.pop() { self.reading.push_front(waits); }
                break;
            }
            let (slot, r, reading) = taken.remove(0);
            let reading = match reading.map_or_else(|| {
                // the first message of a chat, often the system prompt of many, and what the prompts that wait here have in common with this one
                let first = r.prompt.iter().position(|t| r.stops.contains(t)).map_or(0, |i| i + 1);
                let others = self.reading.iter().chain(&taken).map(|o| &o.1).chain(calls.iter().map(|o| &o.1));
                let queued = others.map(|o| common(&o.prompt, &r.prompt)).max().unwrap_or(0);
                e.read_begin(slot, &r.prompt, &[first, queued])
            }, Ok) {
                Ok(reading) => reading,
                Err(error) => {
                    e.forget(slot);
                    ended.push((r.job, Err(error.to_string())));
                    continue;
                }
            };
            // several only if each can end in this call, which is known now; those of a call that has stopped stay together
            let going = e.stopped().any(|s| s.contains(&slot));
            let ends = |r: &Request<J>, at: &Reading| at.saves().count() < 3 && r.prompt.len() - at.at() > 1;
            let size = calls.iter().map(|c| c.1.prompt.len() - c.2.at()).sum::<usize>() + r.prompt.len() - reading.at();
            if going || calls.is_empty() || ends(&calls[0].1, &calls[0].2) && ends(&r, &reading) && size <= e.together() && (!e.cuts() || size <= e.short() || e.takes(size)) { calls.push((slot, r, reading)); }
            else { self.reading.push_front((slot, r, Some(reading))); }
        }
        if calls.is_empty() { return ended; }
        let within = (self.live && (e.cuts() || !self.running.is_empty())).then_some(CALL_MS);
        self.short = calls.iter().map(|c| c.1.prompt.len() - c.2.at()).sum::<usize>() <= e.short();
        let over = {
            let mut parts: Vec<Prompt> = calls.iter_mut().map(|(slot, r, reading)| Prompt { slot: *slot, toks: &r.prompt, r: reading }).collect();
            e.read_call(&mut parts, within)
        };
        let over = over.and_then(|over| {
            if shares && !(over && calls.iter().any(|c| c.2.done())) {
                e.sync()?;
                self.owed = started.elapsed().as_secs_f64() * 1e3 * ANSWER_SHARE / (1.0 - ANSWER_SHARE);
            }
            Ok(over)
        });
        let over = match over {
            Ok(over) => over,
            Err(error) => {
                for (slot, r, _) in calls {
                    e.give_up(slot);
                    e.forget(slot);
                    ended.push((r.job, Err(error.to_string())));
                }
                return ended;
            }
        };
        for (i, (slot, mut r, reading)) in calls.into_iter().enumerate() {
            if !over || !reading.done() { self.reading.push_back((slot, r, Some(reading))); continue; }
            let first = (|| -> R<u32> {
                e.last_of(i)?;
                let tok = e.pick(r.sampling.map(|s| (s, 0)), r.rules.as_deref_mut())?;
                if let Some(error) = r.rules.as_mut().and_then(|r| r.failed.take()) { return Err(error.into()); }
                if let Some(f) = &mut logits { f(&r.job, e.read_logits()?); }
                Ok(tok)
            })();
            let tok = match first {
                Ok(tok) => tok,
                Err(error) => {
                    e.forget(slot);
                    ended.push((r.job, Err(error.to_string())));
                    continue;
                }
            };
            let Request { mut job, prompt, n, stops, sampling, mut rules } = r;
            let wanted = on_tok(&mut job, tok, rules.as_mut().and_then(|r| r.known.pop_front()));
            let (pos, reused) = (prompt.len(), reading.reused);
            if !crate::more(wanted, tok, &stops, 1, n, pos, e.core.max_ctx) { e.rest(slot); ended.push((job, Ok(reused))); continue; }
            self.running.push(Running { job, lane: Lane { slot, tok, pos, sampling: sampling.map(|s| (s, 1)) }, made: 1, n, stops, rules, reused });
        }
        ended
    }

    /// One decode step for every running request. Returns those that ended. `logits` takes one row per token, with its job.
    pub fn step(&mut self, e: &mut Engine, on_tok: &mut impl FnMut(&mut J, u32, Option<Known>) -> bool, mut logits: Option<&mut dyn FnMut(&J, Vec<f32>)>) -> Vec<Ended<J>> {
        let mut ended = Vec::new();
        if self.running.is_empty() { return ended; }
        let started = Instant::now();
        let lanes: Vec<Lane> = self.running.iter().map(|r| r.lane).collect();
        let mut rows = Vec::new();
        let mut rules: Vec<Option<&mut Rules>> = self.running.iter_mut().map(|r| r.rules.as_deref_mut()).collect();
        let next = match e.step(&lanes, &mut rules, logits.is_some().then_some(&mut rows)) {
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
        let (mut kept, mut rows) = (Vec::with_capacity(self.running.len()), rows.into_iter());
        for (mut r, toks) in self.running.drain(..).zip(next) {
            let mut rows = rows.by_ref().take(toks.as_ref().map_or(1, Vec::len)).collect::<Vec<_>>().into_iter();
            let Some(toks) = toks else {
                e.forget(r.lane.slot);
                ended.push((r.job, Err("no next token: a logit is NaN or +infinity, or all are -infinity (most likely an activation is larger than fp16 can hold, 65504)".into())));
                continue;
            };
            if let Some(error) = r.rules.as_mut().and_then(|r| r.failed.take()) {
                e.rest(r.lane.slot);
                ended.push((r.job, Err(error)));
                continue;
            }
            // what was guessed behind the last token of a reply is not part of it
            let goes_on = toks.into_iter().all(|tok| {
                r.lane.tok = tok;
                r.lane.pos += 1;
                r.made += 1;
                if let Some((_, at)) = &mut r.lane.sampling { *at = r.made as u64; }
                if let (Some(f), Some(row)) = (logits.as_deref_mut(), rows.next()) { f(&r.job, row); }
                let wanted = on_tok(&mut r.job, tok, r.rules.as_mut().and_then(|r| r.known.pop_front()));
                crate::more(wanted, tok, &r.stops, r.made, r.n, r.lane.pos, e.core.max_ctx)
            });
            if goes_on { kept.push(r); } else { e.rest(r.lane.slot); ended.push((r.job, Ok(r.reused))); }
        }
        self.running = kept;
        self.owed -= started.elapsed().as_secs_f64() * 1e3;
        ended
    }
}
