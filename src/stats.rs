//! What the server tells of itself: `/health` for whoever watches over it, `/metrics` in the text format of Prometheus. Counters only: writing one costs
//! nothing next to a token, and reading them never waits for the engine.
use std::fmt::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

/// The engine has a request and did not come round for so long: something hangs.
const STUCK_S: u64 = 60;
/// So many requests in a row ended in an error of the engine.
const FAILING: u64 = 3;
/// Why requests ended, as `/metrics` names it.
pub const ENDS: [&str; 5] = ["stop", "length", "tool_calls", "cancelled", "error"];

const WAIT_S: [f64; 12] = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0];
const TOKEN_S: [f64; 12] = [0.001, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.25, 1.0];

/// How many times were up to each of twelve limits, and their sum.
pub struct Times { limits: &'static [f64; 12], counts: [AtomicU64; 13], micros: AtomicU64 }

impl Times {
    fn new(limits: &'static [f64; 12]) -> Self { Self { limits, counts: Default::default(), micros: AtomicU64::new(0) } }

    pub fn add(&self, seconds: f64) {
        self.counts[self.limits.iter().position(|&l| seconds <= l).unwrap_or(12)].fetch_add(1, Relaxed);
        self.micros.fetch_add((seconds * 1e6) as u64, Relaxed);
    }

    fn write(&self, out: &mut String, name: &str, what: &str) {
        let _ = writeln!(out, "# HELP {name} {what}\n# TYPE {name} histogram");
        let mut sum = 0;
        for (i, c) in self.counts.iter().enumerate() {
            sum += c.load(Relaxed);
            let _ = writeln!(out, "{name}_bucket{{le=\"{}\"}} {sum}", self.limits.get(i).map_or("+Inf".into(), f64::to_string));
        }
        let _ = writeln!(out, "{name}_sum {}\n{name}_count {sum}", self.micros.load(Relaxed) as f64 / 1e6);
    }
}

/// One of the engines (Engine::load_copies).
#[derive(Default)]
pub struct Work {
    /// slots that are taken
    pub busy: AtomicUsize,
    /// when it last came round, in seconds from `began`
    beat: AtomicU64,
    /// guessed tokens that were checked, and those that were right
    pub guesses: [AtomicU64; 2],
}

pub struct Stats {
    began: Instant,
    pub engines: [Work; 2],
    /// the model is loaded
    pub ready: AtomicBool,
    /// errors of the engines since the last request that ended well
    errors: AtomicU64,
    pub prompt: AtomicU64,
    pub reused: AtomicU64,
    pub generated: AtomicU64,
    ends: [AtomicU64; 5],
    pub waited: Times,
    pub first: Times,
    pub token: Times,
}

impl Stats {
    pub fn new() -> Self {
        Self { began: Instant::now(), engines: Default::default(), ready: false.into(), errors: 0.into(), prompt: 0.into(), reused: 0.into(), generated: 0.into(), ends: Default::default(),
            waited: Times::new(&WAIT_S), first: Times::new(&WAIT_S), token: Times::new(&TOKEN_S) }
    }

    /// Engine `i` comes round with `busy` slots taken.
    pub fn beat(&self, i: usize, busy: usize) {
        self.engines[i].busy.store(busy, Relaxed);
        self.engines[i].beat.store(self.began.elapsed().as_secs(), Relaxed);
    }

    /// A request ended; `why` is one of ENDS.
    pub fn end(&self, why: &str) {
        if let Some(i) = ENDS.iter().position(|e| *e == why) { self.ends[i].fetch_add(1, Relaxed); }
        if why == "error" { self.errors.fetch_add(1, Relaxed); } else { self.errors.store(0, Relaxed); }
    }

    /// Whether a new request would be served, and the word for the state.
    pub fn health(&self) -> (bool, &'static str) {
        let now = self.began.elapsed().as_secs();
        if !self.ready.load(Relaxed) { (false, "loading") }
        else if self.engines.iter().any(|e| e.busy.load(Relaxed) > 0 && now.saturating_sub(e.beat.load(Relaxed)) > STUCK_S) { (false, "stuck") }
        else if self.errors.load(Relaxed) >= FAILING { (false, "failing") }
        else { (true, "ok") }
    }

    /// The text of `/metrics`; `waiting` requests are in the queue, `slots` can run at once.
    pub fn text(&self, waiting: usize, slots: usize) -> String {
        let mut out = String::new();
        let sum = |of: fn(&Work) -> u64| self.engines.iter().map(of).sum::<u64>();
        let mut one = |name: &str, kind: &str, what: &str, n: u64| { let _ = writeln!(out, "# HELP {name} {what}\n# TYPE {name} {kind}\n{name} {n}"); };
        one("ferrix_requests_running", "gauge", "Requests that have a slot.", sum(|e| e.busy.load(Relaxed) as u64));
        one("ferrix_requests_waiting", "gauge", "Requests that wait for a slot.", waiting as u64);
        one("ferrix_slots", "gauge", "Requests that can run at once.", slots as u64);
        one("ferrix_prompt_tokens_total", "counter", "Tokens of the prompts.", self.prompt.load(Relaxed));
        one("ferrix_prompt_tokens_reused_total", "counter", "Tokens of the prompts that did not have to be read again.", self.reused.load(Relaxed));
        one("ferrix_generated_tokens_total", "counter", "Tokens of the replies.", self.generated.load(Relaxed));
        one("ferrix_guesses_total", "counter", "Guessed tokens that were checked.", sum(|e| e.guesses[0].load(Relaxed)));
        one("ferrix_guesses_right_total", "counter", "Guessed tokens that were right.", sum(|e| e.guesses[1].load(Relaxed)));
        let _ = writeln!(out, "# HELP ferrix_requests_total Requests that ended.\n# TYPE ferrix_requests_total counter");
        for (end, n) in ENDS.iter().zip(&self.ends) { let _ = writeln!(out, "ferrix_requests_total{{end=\"{end}\"}} {}", n.load(Relaxed)); }
        self.waited.write(&mut out, "ferrix_queue_seconds", "Time from the request to its slot.");
        self.first.write(&mut out, "ferrix_first_token_seconds", "Time from the request to its first token.");
        self.token.write(&mut out, "ferrix_token_seconds", "Time per token of a reply behind the first one, one value per request.");
        out
    }
}
