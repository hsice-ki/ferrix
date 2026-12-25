//! `serve <model> [--port N] [--slots N]`: an OpenAI-style HTTP API on 127.0.0.1, standard library only. One thread per connection reads a request and
//! writes its answer; the main thread owns the GPU and takes requests from a queue, in order: one at a time, or with `--slots` as many as there are
//! slots, one decode token each per step (sched.rs). Everything of one conversation is in its `Job`, and the engine thread never waits for a client.
//! One request per connection.
use crate::chat::{self, Conversation, Part};
use crate::gpu::R;
use crate::json::J;
use crate::model::Engine;
use crate::sample::{self, Sampling};
use crate::sched::{Request, Sched};
use crate::tok::Tok;
use crate::tools::{Call, Hold};
use serde_json::{json, Map, Value};
use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, sync_channel, Receiver, RecvTimeoutError, Sender, SyncSender, TrySendError};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const PORT: u16 = 8000;
/// Requests that may wait for the GPU; one more is answered 503.
pub const QUEUE: usize = 32;
/// Open connections; one more is answered 503.
const CONNECTIONS: usize = 128;
const MAX_HEAD: usize = 16 * 1024;
pub const MAX_BODY: usize = 4 << 20;
const MAX_STOPS: usize = 16;
const MAX_STOP_BYTES: usize = 1024;
/// The whole request must have arrived this long after the connection opened; a write that blocks this long gives the client up.
const IO_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug)]
pub struct Http {
    pub method: String,
    pub path: String,
    pub body: Vec<u8>,
}

/// Why a request is not served: the HTTP status, the message, and the field it is about.
#[derive(Debug)]
pub struct Refusal {
    pub status: u16,
    pub message: String,
    pub param: Option<String>,
}

fn refusal(status: u16, message: impl Into<String>) -> Refusal { Refusal { status, message: message.into(), param: None } }
/// A 400 that names the field.
fn field(name: &str, message: impl std::fmt::Display) -> Refusal { Refusal { status: 400, message: format!("{name}: {message}"), param: Some(name.into()) } }

/// `host[:port]` names this machine. A browser names the site the page came from, so a web page cannot pass this through DNS rebinding.
fn loopback(authority: &str) -> bool {
    let host = match authority.rsplit_once(':') { Some((h, port)) if port.bytes().all(|b| b.is_ascii_digit()) => h, _ => authority };
    host == "127.0.0.1" || host == "[::1]" || host.eq_ignore_ascii_case("localhost")
}

/// Reads one request. The input is hostile: every size is bounded, the whole request has a deadline, and a length that cannot be trusted is
/// refused. `go_on` runs before the body of a client that asked for `100-continue`. None: the client left without asking anything.
pub fn read_request(r: &mut impl Read, deadline: Instant, mut go_on: impl FnMut()) -> Result<Option<Http>, Refusal> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut more = |buf: &mut Vec<u8>, max: usize| -> Result<usize, Refusal> {
        if Instant::now() > deadline { return Err(refusal(408, "the request took too long to arrive")); }
        let want = max.min(chunk.len());
        loop {
            match r.read(&mut chunk[..want]) {
                Ok(n) => { buf.extend_from_slice(&chunk[..n]); return Ok(n); }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => return Err(refusal(408, "the request took too long to arrive")),
                Err(e) => return Err(refusal(400, format!("reading the request failed: {e}"))),
            }
        }
    };
    let end = loop {
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") { break i; }
        if buf.len() >= MAX_HEAD { return Err(refusal(431, format!("request line and headers are over {MAX_HEAD} bytes"))); }
        let room = MAX_HEAD - buf.len();
        if more(&mut buf, room)? == 0 {
            return if buf.is_empty() { Ok(None) } else { Err(refusal(400, "the request ended inside its headers")) };
        }
    };
    let head = std::str::from_utf8(&buf[..end]).map_err(|_| refusal(400, "headers are not UTF-8"))?;
    let mut lines = head.split("\r\n");
    let first: Vec<&str> = lines.next().unwrap_or("").split(' ').collect();
    let [method, path, version] = first[..] else { return Err(refusal(400, "bad request line")) };
    if method.is_empty() || !path.starts_with('/') || !version.starts_with("HTTP/1.") { return Err(refusal(400, "bad request line")); }
    let (mut length, mut wants_continue) = (None, false);
    for line in lines {
        let (name, value) = line.split_once(':').filter(|(n, _)| !n.is_empty() && !n.contains([' ', '\t'])).ok_or_else(|| refusal(400, "bad header line"))?;
        let value = value.trim();
        if name.eq_ignore_ascii_case("content-length") {
            let n = Some(value).filter(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit())).ok_or_else(|| refusal(400, "bad Content-Length"))?;
            let n: u64 = n.parse().map_err(|_| refusal(413, "the body is too large"))?;
            if length.is_some_and(|l| l != n) { return Err(refusal(400, "two different Content-Length headers")); }
            length = Some(n);
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            return Err(refusal(411, "Transfer-Encoding (chunked bodies) is not supported: send Content-Length"));
        } else if name.eq_ignore_ascii_case("expect") {
            wants_continue = value.eq_ignore_ascii_case("100-continue");
        } else if name.eq_ignore_ascii_case("host") && !loopback(value) {
            return Err(refusal(403, "Host must be 127.0.0.1 or localhost"));
        } else if name.eq_ignore_ascii_case("origin") && !value.split_once("://").is_some_and(|(_, a)| loopback(a)) {
            return Err(refusal(403, "requests from the pages of other sites are refused (Origin)"));
        }
    }
    let length = match length {
        Some(n) if n > MAX_BODY as u64 => return Err(refusal(413, format!("the body is over {MAX_BODY} bytes"))),
        Some(n) => n as usize,
        None if method == "POST" => return Err(refusal(411, "POST needs Content-Length")),
        None => 0,
    };
    let (method, path) = (method.to_string(), path.to_string());
    let mut body = buf.split_off(end + 4);
    if wants_continue && body.len() < length { go_on(); }
    while body.len() < length {
        let missing = length - body.len();
        if more(&mut body, missing)? == 0 { return Err(refusal(400, "the body is shorter than Content-Length")); }
    }
    body.truncate(length);
    Ok(Some(Http { method, path, body }))
}

/// Stop strings. Text that could still become one is held back until it cannot, so no part of a stop string is ever sent.
pub struct Stops {
    stops: Vec<String>,
    held: String,
}

impl Stops {
    pub fn new(stops: Vec<String>) -> Self { Self { stops, held: String::new() } }

    /// The text that may go out after `piece`, and whether a stop string is complete (the text ends in front of it).
    pub fn push(&mut self, piece: &str) -> (String, bool) {
        self.held += piece;
        if let Some(at) = self.stops.iter().filter_map(|s| self.held.find(s.as_str())).min() {
            self.held.truncate(at);
            return (std::mem::take(&mut self.held), true);
        }
        let keep = self.held.char_indices().map(|(i, _)| i).find(|&i| self.stops.iter().any(|s| s.starts_with(&self.held[i..]))).unwrap_or(self.held.len());
        let rest = self.held.split_off(keep);
        (std::mem::replace(&mut self.held, rest), false)
    }

    /// What is still held, when the reply ends without a stop string.
    pub fn flush(&mut self) -> String { std::mem::take(&mut self.held) }
}

#[derive(Debug)]
pub enum Input {
    Prompt(String),
    /// `tools` is empty when the request has none, or has `tool_choice` "none"
    Chat { messages: Vec<J>, think: Option<bool>, tools: Vec<J> },
}

/// What a POST body asks for.
#[derive(Debug)]
pub struct Params {
    pub input: Input,
    pub max_tokens: Option<usize>,
    pub sampling: Option<Sampling>,
    pub stop: Vec<String>,
    pub stream: bool,
    pub usage: bool,
}

/// One of an assistant message's `tool_calls`, as the chat template takes it: the arguments as an object, not the API's string.
fn tool_call(c: &Value) -> Result<J, Refusal> {
    let only = |v: &Value, keys: &[&str]| v.as_object().is_some_and(|o| o.keys().all(|k| keys.contains(&k.as_str())));
    let f = &c["function"];
    let ok = only(c, &["id", "type", "function", "index"]) && (c["type"].is_null() || c["type"] == "function") && only(f, &["name", "arguments"]);
    let name = f["name"].as_str().filter(|n| ok && !n.is_empty());
    let args = f["arguments"].as_str().and_then(|a| if a.is_empty() { Some(J::Obj(Vec::new())) } else { J::parse(a).ok().filter(|a| matches!(a, J::Obj(_))) });
    let (Some(name), Some(args)) = (name, args) else {
        return Err(field("messages", "a tool call must be {\"id\", \"type\": \"function\", \"function\": {\"name\", \"arguments\": a JSON object written as a string}}"));
    };
    Ok(J::Obj(vec![("function".into(), J::Obj(vec![("name".into(), J::Str(name.into())), ("arguments".into(), args)]))]))
}

/// One message of `messages`, as the chat template takes it.
fn message(m: &Value) -> Result<J, Refusal> {
    let m = m.as_object().ok_or_else(|| field("messages", "every message must be an object"))?;
    let role = m.get("role").and_then(Value::as_str);
    let mut out = Vec::new();
    for (k, v) in m {
        let text = |v: &Value| v.as_str().map(|s| J::Str(s.into()));
        let value = match (k.as_str(), v) {
            (_, Value::Null) => continue,
            ("role" | "reasoning_content", v) => text(v),
            ("content", Value::Array(parts)) => {
                let mut list = Vec::new();
                for p in parts {
                    let ok = p.as_object().is_some_and(|p| p.len() == 2 && p.get("type").and_then(Value::as_str) == Some("text") && p.get("text").is_some_and(Value::is_string));
                    if !ok { return Err(field("messages", "content parts must be {\"type\": \"text\", \"text\": ...}: images, audio and video are not supported")); }
                    list.push(J::Obj(vec![("type".into(), J::Str("text".into())), ("text".into(), J::Str(p["text"].as_str().unwrap_or("").into()))]));
                }
                Some(J::Arr(list))
            }
            ("content", v) => text(v),
            ("tool_calls", Value::Array(calls)) if role == Some("assistant") => Some(J::Arr(calls.iter().map(tool_call).collect::<Result<_, _>>()?)),
            // the template does not write which call a result answers: their order says it
            ("tool_call_id" | "name", Value::String(_)) if role == Some("tool") => continue,
            _ => return Err(field("messages", format!("the message field {k} is not supported"))),
        };
        out.push((k.clone(), value.ok_or_else(|| field("messages", format!("{k} must be text")))?));
    }
    Ok(J::Obj(out))
}

/// The body of `/v1/completions` (or, with `chat`, `/v1/chat/completions`). Every field is honoured or refused; a null field is absent.
pub fn params(chat: bool, body: &[u8], model: &str) -> Result<Params, Refusal> {
    let text = std::str::from_utf8(body).map_err(|_| refusal(400, "the body is not UTF-8"))?;
    let v: Value = serde_json::from_str(text).map_err(|e| refusal(400, format!("the body is not JSON: {e}")))?;
    let mut fields: Map<String, Value> = match v { Value::Object(o) => o, _ => return Err(refusal(400, "the body must be a JSON object")) };
    fields.retain(|_, v| !v.is_null());
    fn take<T>(f: &mut Map<String, Value>, name: &str, what: &str, read: impl Fn(&Value) -> Option<T>) -> Result<Option<T>, Refusal> {
        f.remove(name).map(|v| read(&v).ok_or_else(|| field(name, format!("expected {what}")))).transpose()
    }
    let f = &mut fields;
    take(f, "model", &format!("\"{model}\", the model this server has"), |v| v.as_str().filter(|m| *m == model).map(|_| ()))?;
    let input = if chat {
        let messages = take(f, "messages", "a list", |v| v.as_array().cloned())?.ok_or_else(|| field("messages", "required"))?;
        let think = take(f, "enable_thinking", "true or false", Value::as_bool)?;
        let listed = take(f, "tools", "a list of at least one {\"type\": \"function\", \"function\": {\"name\": ...}}", |v| {
            v.as_array().filter(|a| !a.is_empty() && a.iter().all(|t| t["type"] == "function" && t["function"]["name"].as_str().is_some_and(|n| !n.is_empty()))).map(|_| ())
        })?;
        let choice = take(f, "tool_choice", "\"auto\" or \"none\": this server cannot force a call (\"required\" or a named function)", |v| v.as_str().filter(|c| matches!(*c, "auto" | "none")).map(String::from))?;
        let mut tools = Vec::new();
        // the prompt writes the definitions with their keys in the order sent, which `Value` does not keep
        if listed.is_some() && choice.as_deref() != Some("none") {
            if let Some(J::Arr(a)) = J::parse(text).map_err(|e| field("tools", e))?.get("tools") { tools = a.clone(); }
        }
        Input::Chat { messages: messages.iter().map(message).collect::<Result<_, _>>()?, think, tools }
    } else {
        Input::Prompt(take(f, "prompt", "one string", |v| v.as_str().map(String::from))?.ok_or_else(|| field("prompt", "required"))?)
    };
    let count = |v: &Value| v.as_u64().filter(|&n| n > 0).map(|n| n as usize);
    let mut max_tokens = take(f, "max_tokens", "a whole number from 1", count)?;
    if chat {
        match (max_tokens, take(f, "max_completion_tokens", "a whole number from 1", count)?) {
            (Some(a), Some(b)) if a != b => return Err(field("max_completion_tokens", "differs from max_tokens")),
            (a, b) => max_tokens = a.or(b),
        }
    }
    // absent means what the OpenAI API says: temperature 1, no filter
    let temperature = take(f, "temperature", "a number from 0", |v| v.as_f64().filter(|&t| sample::temperature_ok(t)))?.unwrap_or(1.0);
    let top_p = take(f, "top_p", sample::TOP_P, |v| v.as_f64().filter(|&p| sample::top_p_ok(p)))?.unwrap_or(1.0);
    let min_p = take(f, "min_p", "a number from 0 to 1 (0 = off)", |v| v.as_f64().filter(|&p| sample::min_p_ok(p)))?.unwrap_or(0.0);
    let top_k = take(f, "top_k", "a whole number from 0 (0 = off)", |v| v.as_u64().and_then(|k| u32::try_from(k).ok()))?.unwrap_or(0);
    let seed = take(f, "seed", "a whole number from 0 to 2^64 - 1", Value::as_u64)?;
    // temperature 0 takes the most likely token, which every filter keeps and no seed changes: they are honoured as they are
    let sampling = (temperature > 0.0).then(|| Sampling { temperature, top_k, top_p, min_p, seed: seed.unwrap_or_else(sample::fresh_seed) });
    let stop = take(f, "stop", &format!("a string or up to {MAX_STOPS} strings of 1 to {MAX_STOP_BYTES} bytes"), |v| {
        let list = match v { Value::String(s) => vec![s.clone()], Value::Array(a) => a.iter().map(|s| s.as_str().map(String::from)).collect::<Option<_>>()?, _ => return None };
        Some(list).filter(|l| l.len() <= MAX_STOPS && l.iter().all(|s| !s.is_empty() && s.len() <= MAX_STOP_BYTES))
    })?.unwrap_or_default();
    let stream = take(f, "stream", "true or false", Value::as_bool)?.unwrap_or(false);
    let usage = take(f, "stream_options", "{\"include_usage\": true or false}", |v| {
        let o = v.as_object()?;
        if o.keys().any(|k| k != "include_usage") { return None; }
        o.get("include_usage").map_or(Some(false), Value::as_bool)
    })?;
    if usage.is_some() && !stream { return Err(field("stream_options", "only with stream")); }
    // fields that are accepted only at the value that changes nothing
    for (name, unused) in [("n", json!(1)), ("presence_penalty", json!(0)), ("frequency_penalty", json!(0)), ("logprobs", json!(false))] {
        take(f, name, &format!("{unused}: nothing else is supported"), |v| (v.as_f64() == unused.as_f64() && v.as_bool() == unused.as_bool()).then_some(()))?;
    }
    if let Some(k) = fields.keys().next() { return Err(field(k, "not supported by this server")); }
    Ok(Params { input, max_tokens, sampling, stop, stream, usage: usage.unwrap_or(false) })
}

/// One server-sent event.
pub fn event(data: &Value) -> String { format!("data: {data}\n\n") }

/// What the engine tells the connection of one request.
enum Ev {
    Text(Part, String),
    Call(Call),
    Done { finish: &'static str, completion: usize },
    Failed(String),
}

enum Decoder {
    Raw(chat::Stream),
    Chat(Box<Conversation>),
}

/// One request: everything that belongs to one conversation and nothing that belongs to the model.
struct Job {
    id: u64,
    ids: Vec<u32>,
    n: usize,
    sampling: Option<Sampling>,
    /// ids that end the reply
    ends: Vec<u32>,
    decoder: Decoder,
    stops: Stops,
    /// with tools: the answer is read for calls
    hold: Option<Hold>,
    out: Sender<Ev>,
    /// set by the connection when its client has left
    left: Arc<AtomicBool>,
    /// a stop string was hit, or the connection is gone
    stopped: bool,
    completion: usize,
    last: Option<u32>,
    /// when the engine took the request
    started: Instant,
    prompt_tokens: usize,
}

impl Job {
    /// Sends answer text through the stop strings; false when the reply is over.
    fn send(&mut self, part: Part, piece: String) -> bool {
        let (mut piece, hit) = if part == Part::Answer { self.stops.push(&piece) } else { (piece, false) };
        if let (Part::Answer, Some(h)) = (part, &mut self.hold) { piece = h.push(&piece); }
        if !piece.is_empty() && self.out.send(Ev::Text(part, piece)).is_err() { return false; }
        !hit
    }
}

impl Job {
    /// Before the first token.
    fn begin(&mut self) {
        if let Decoder::Chat(c) = &mut self.decoder { c.begin(); }
        (self.started, self.prompt_tokens) = (Instant::now(), self.ids.len());
    }

    /// Takes one generated token; false when the reply is over.
    fn push(&mut self, tk: &Tok, t: u32) -> bool {
        (self.completion, self.last) = (self.completion + 1, Some(t));
        if self.left.load(Ordering::Relaxed) { return false; }
        if self.ends.contains(&t) { return true; }
        let decode = |ids: &[u32]| tk.decode(ids).unwrap_or_default();
        let piece = match &mut self.decoder {
            Decoder::Raw(s) => s.push(t, &decode).map(|p| (Part::Answer, p)),
            Decoder::Chat(c) => c.push(t, &decode),
        };
        if let Some((part, p)) = piece { self.stopped = !self.send(part, p); }
        !self.stopped
    }

    /// Sends what is still held back and returns why the reply ended.
    fn finish(&mut self, tk: &Tok) -> &'static str {
        let decode = |ids: &[u32]| tk.decode(ids).unwrap_or_default();
        if !self.stopped {
            let rest = match &mut self.decoder {
                Decoder::Raw(s) => s.piece(&decode, true).map(|p| (Part::Answer, p)).into_iter().collect(),
                Decoder::Chat(c) => c.end(&decode),
            };
            for (part, p) in rest {
                if !self.stopped { self.stopped = !self.send(part, p); }
            }
            if !self.stopped {
                let mut held = self.stops.flush();
                if let Some(h) = &mut self.hold { held = h.push(&held); }
                if !held.is_empty() { let _ = self.out.send(Ev::Text(Part::Answer, held)); }
            }
        }
        if let Some(h) = self.hold.take() {
            let (rest, calls) = h.end();
            let called = !calls.is_empty();
            if !rest.is_empty() { let _ = self.out.send(Ev::Text(Part::Answer, rest)); }
            for c in calls { let _ = self.out.send(Ev::Call(c)); }
            if called { return "tool_calls"; }
        }
        if self.stopped || self.last.is_some_and(|t| self.ends.contains(&t)) { "stop" } else { "length" }
    }

    /// Logs the request and tells its connection how it ended.
    fn done(mut self, tk: &Tok, result: Result<(), String>) {
        let seed = self.sampling.map_or(String::new(), |s| format!(", seed {}", s.seed));
        match result {
            Ok(()) => {
                let finish = self.finish(tk);
                let finish_note = if self.left.load(Ordering::Relaxed) { "client left" } else { finish };
                eprintln!("ferrix: request {}: {} prompt tokens, {} generated, {finish_note}, {:.0} ms{seed}", self.id, self.prompt_tokens, self.completion, self.started.elapsed().as_secs_f64() * 1e3);
                let _ = self.out.send(Ev::Done { finish, completion: self.completion });
            }
            Err(error) => {
                eprintln!("ferrix: request {} failed: {error}{seed}", self.id);
                let _ = self.out.send(Ev::Failed(error));
            }
        }
    }
}

/// Runs one job on the GPU, alone.
fn generate(e: &mut Engine, tk: &Tok, mut job: Job) {
    job.begin();
    let (ids, ends, sampling) = (std::mem::take(&mut job.ids), job.ends.clone(), job.sampling);
    let r = crate::run(e, crate::SLOT, true, &ids, job.n, &ends, sampling.as_ref(), |t| job.push(tk, t));
    if r.is_err() { e.forget(crate::SLOT); }
    job.done(tk, r.map(|_| ()).map_err(|e| e.to_string()));
}

/// The next job that has not been given up while it waited. None: nothing waits now, or with `block` the server has stopped.
fn waiting(jobs: &Receiver<Job>, block: bool) -> Option<Job> {
    loop {
        let job = if block { jobs.recv().ok()? } else { jobs.try_recv().ok()? };
        if !job.left.load(Ordering::Relaxed) { return Some(job); }
        eprintln!("ferrix: request {}: the client left while it waited", job.id);
    }
}

/// The engine thread with `--slots`: at most one prefill between two decode steps.
fn serve_slots(e: &mut Engine, tk: &Tok, jobs: &Receiver<Job>) {
    let mut sched: Sched<Job> = Sched::new();
    let slots = e.slots();
    let mut on_tok = |job: &mut Job, t: u32| job.push(tk, t);
    loop {
        if sched.running() < slots {
            let idle = sched.running() == 0;
            match waiting(jobs, idle) {
                Some(mut job) => {
                    job.begin();
                    let prompt = std::mem::take(&mut job.ids);
                    let (n, stops, sampling) = (job.n, job.ends.clone(), job.sampling);
                    let slot = sched.free_slot(e, slots, &prompt).expect("a slot is free");
                    if let Some((job, r)) = sched.admit(e, slot, Request { job, prompt, n, stops, sampling }, &mut on_tok, None) { job.done(tk, r); }
                }
                None if idle => return,
                None => {}
            }
        }
        for (job, r) in sched.step(e, &mut on_tok, None) { job.done(tk, r); }
    }
}

struct Shared {
    tk: Tok,
    chat: Result<chat::Model, String>,
    name: String,
    max_ctx: usize,
    eos: Vec<u32>,
    queue: SyncSender<Job>,
    requests: AtomicU64,
    open: AtomicUsize,
}

fn status_line(status: u16) -> &'static str {
    match status {
        200 => "200 OK", 400 => "400 Bad Request", 403 => "403 Forbidden", 404 => "404 Not Found", 405 => "405 Method Not Allowed", 408 => "408 Request Timeout",
        411 => "411 Length Required", 413 => "413 Content Too Large", 431 => "431 Request Header Fields Too Large", 503 => "503 Service Unavailable",
        _ => "500 Internal Server Error",
    }
}

fn respond(s: &mut TcpStream, status: u16, body: &Value) -> std::io::Result<()> {
    let body = body.to_string();
    s.write_all(format!("HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", status_line(status), body.len()).as_bytes())
}

fn error_body(r: &Refusal) -> Value {
    let kind = if r.status >= 500 { "server_error" } else { "invalid_request_error" };
    json!({"error": {"message": r.message, "type": kind, "param": r.param, "code": null}})
}

/// Answers with an error, then reads what the client is still sending for a moment: closing on unread input would reset the connection and the
/// client would not see the answer.
fn refuse(s: &mut TcpStream, r: &Refusal) {
    if respond(s, r.status, &error_body(r)).is_err() { return; }
    let _ = s.shutdown(Shutdown::Write);
    let _ = s.set_read_timeout(Some(Duration::from_millis(200)));
    let (mut sink, until) = ([0u8; 4096], Instant::now() + Duration::from_secs(1));
    while Instant::now() < until && matches!(s.read(&mut sink), Ok(n) if n > 0) {}
}

/// Whether the client has closed its end.
fn gone(s: &TcpStream) -> bool {
    if s.set_nonblocking(true).is_err() { return true; }
    let seen = s.peek(&mut [0u8; 1]);
    if s.set_nonblocking(false).is_err() { return true; }
    match seen { Ok(n) => n == 0, Err(e) => e.kind() != ErrorKind::WouldBlock }
}

fn connection(mut s: TcpStream, sh: &Shared) {
    if s.set_read_timeout(Some(IO_TIMEOUT)).is_err() || s.set_write_timeout(Some(IO_TIMEOUT)).is_err() { return; }
    let _ = s.set_nodelay(true);
    let deadline = Instant::now() + IO_TIMEOUT;
    let writer = s.try_clone();
    let request = read_request(&mut s, deadline, || {
        if let Ok(w) = &writer { let _ = (&*w).write_all(b"HTTP/1.1 100 Continue\r\n\r\n"); }
    });
    let request = match request {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err(r) => return refuse(&mut s, &r),
    };
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/v1/models") => drop(respond(&mut s, 200, &json!({"object": "list", "data": [{"id": sh.name, "object": "model", "owned_by": "ferrix"}]}))),
        ("POST", "/v1/completions") => complete(s, sh, false, &request.body),
        ("POST", "/v1/chat/completions") => complete(s, sh, true, &request.body),
        (_, "/v1/models" | "/v1/completions" | "/v1/chat/completions") => refuse(&mut s, &refusal(405, format!("{} is not allowed here", request.method))),
        (_, path) => refuse(&mut s, &refusal(404, format!("no such path: {path}"))),
    }
}

/// Turns a request body into a job: tokenizes, checks the lengths.
fn job(sh: &Shared, chat: bool, body: &[u8], out: Sender<Ev>, left: Arc<AtomicBool>) -> Result<(Job, Params), Refusal> {
    let mut p = params(chat, body, &sh.name)?;
    let mut hold = None;
    let (text, decoder, ends) = match std::mem::replace(&mut p.input, Input::Prompt(String::new())) {
        Input::Prompt(t) => (t, Decoder::Raw(chat::Stream::raw()), sh.eos.clone()),
        Input::Chat { messages, think, tools } => {
            let model = sh.chat.as_ref().map_err(|e| refusal(400, e.clone()))?;
            let mut c = Conversation::new(model, think);
            c.messages = messages;
            c.tools = tools;
            if !c.tools.is_empty() { hold = Some(Hold::new(c.tools.clone())); }
            let text = c.prompt(model).map_err(|e| field("messages", e))?;
            let ends = c.stops.clone();
            (text, Decoder::Chat(Box::new(c)), ends)
        }
    };
    let name = if chat { "messages" } else { "prompt" };
    let ids = sh.tk.encode(&text).map_err(|e| field(name, e))?;
    if ids.is_empty() { return Err(field(name, "empty")); }
    if ids.len() >= sh.max_ctx { return Err(field(name, format!("{} tokens; the context holds {}", ids.len(), sh.max_ctx))); }
    if p.max_tokens.is_some_and(|n| n > sh.max_ctx - ids.len()) {
        return Err(field("max_tokens", format!("{} prompt tokens leave room for {}", ids.len(), sh.max_ctx - ids.len())));
    }
    let id = sh.requests.fetch_add(1, Ordering::Relaxed) + 1;
    let stops = Stops::new(std::mem::take(&mut p.stop));
    let job = Job { id, ids, n: p.max_tokens.unwrap_or(usize::MAX), sampling: p.sampling, ends, decoder, stops, hold, out, left, stopped: false, completion: 0, last: None, started: Instant::now(), prompt_tokens: 0 };
    Ok((job, p))
}

fn complete(mut s: TcpStream, sh: &Shared, chat: bool, body: &[u8]) {
    let (tx, rx) = channel();
    let left = Arc::new(AtomicBool::new(false));
    let (job, p) = match job(sh, chat, body, tx, left.clone()) {
        Ok(j) => j,
        Err(r) => return refuse(&mut s, &r),
    };
    let (id, prompt) = (job.id, job.ids.len());
    match sh.queue.try_send(job) {
        Ok(()) => {}
        Err(TrySendError::Full(_)) => return refuse(&mut s, &refusal(503, format!("{QUEUE} requests are already waiting for the GPU: try again later"))),
        Err(TrySendError::Disconnected(_)) => return refuse(&mut s, &refusal(503, "the engine has stopped")),
    }
    if answer(&mut s, sh, chat, &p, id, prompt, &rx).is_err() { left.store(true, Ordering::Relaxed); }
}

/// Writes the reply of one queued request. An error means the client has left.
fn answer(s: &mut TcpStream, sh: &Shared, chat: bool, p: &Params, id: u64, prompt: usize, rx: &Receiver<Ev>) -> std::io::Result<()> {
    let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let (id, object) = if chat { (format!("chatcmpl-{id}"), "chat.completion") } else { (format!("cmpl-{id}"), "text_completion") };
    let usage = |completion: usize| json!({"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion});
    let chunk = |choices: Value, used: Option<Value>| {
        let object = if chat { "chat.completion.chunk" } else { object };
        let mut v = json!({"id": id, "object": object, "created": created, "model": sh.name, "choices": choices});
        if p.usage { v["usage"] = used.unwrap_or(Value::Null); }
        event(&v)
    };
    let delta = |d: Value, finish: Value| json!([{"index": 0, "delta": d, "finish_reason": finish}]);
    let piece = |text: &str, finish: Value| json!([{"index": 0, "text": text, "logprobs": null, "finish_reason": finish}]);
    if p.stream {
        s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
        if chat { s.write_all(chunk(delta(json!({"role": "assistant"}), Value::Null), None).as_bytes())?; }
    }
    let (mut content, mut reasoning) = (String::new(), String::new());
    let mut calls: Vec<Value> = Vec::new();
    let mut looked = Instant::now();
    loop {
        // a client that has left is noticed while its request waits, prefills or runs without streaming
        if looked.elapsed() > Duration::from_millis(20) {
            if gone(s) { return Err(ErrorKind::ConnectionAborted.into()); }
            looked = Instant::now();
        }
        let ev = match rx.recv_timeout(Duration::from_millis(20)) {
            Ok(ev) => ev,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => Ev::Failed("the engine has stopped".into()),
        };
        match ev {
            Ev::Text(part, text) if p.stream => {
                let choices = match (chat, part) {
                    (true, Part::Thinking) => delta(json!({"reasoning_content": text}), Value::Null),
                    (true, Part::Answer) => delta(json!({"content": text}), Value::Null),
                    (false, _) => piece(&text, Value::Null),
                };
                s.write_all(chunk(choices, None).as_bytes())?;
            }
            Ev::Text(Part::Thinking, text) => reasoning += &text,
            Ev::Text(Part::Answer, text) => content += &text,
            Ev::Call(c) => {
                let mut arguments = String::new();
                c.args.dump(&mut arguments);
                let mut call = json!({"id": format!("call_{id}_{}", calls.len()), "type": "function", "function": {"name": c.name, "arguments": arguments}});
                if p.stream {
                    call["index"] = json!(calls.len());
                    s.write_all(chunk(delta(json!({"tool_calls": [call]}), Value::Null), None).as_bytes())?;
                }
                calls.push(call);
            }
            Ev::Done { finish, completion } if p.stream => {
                let last = if chat { delta(json!({}), json!(finish)) } else { piece("", json!(finish)) };
                s.write_all(chunk(last, None).as_bytes())?;
                if p.usage { s.write_all(chunk(json!([]), Some(usage(completion))).as_bytes())?; }
                return s.write_all(b"data: [DONE]\n\n");
            }
            Ev::Done { finish, completion } => {
                let choice = if chat {
                    let mut message = json!({"role": "assistant", "content": content});
                    if !reasoning.is_empty() { message["reasoning_content"] = json!(reasoning); }
                    if !calls.is_empty() {
                        if content.is_empty() { message["content"] = Value::Null; }
                        message["tool_calls"] = json!(calls);
                    }
                    json!({"index": 0, "message": message, "finish_reason": finish})
                } else {
                    json!({"index": 0, "text": content, "logprobs": null, "finish_reason": finish})
                };
                return respond(s, 200, &json!({"id": id, "object": object, "created": created, "model": sh.name, "choices": [choice], "usage": usage(completion)}));
            }
            Ev::Failed(message) => {
                let body = error_body(&refusal(500, message));
                return if p.stream { s.write_all(event(&body).as_bytes()) } else { respond(s, 500, &body) };
            }
        }
    }
}

pub fn serve(a: &[String]) -> R {
    let dir = PathBuf::from(a.get(1).ok_or("serve <model> [--port N] [--slots N]")?);
    let (mut port, mut ctx, mut chunk) = (PORT, None, None);
    let slots = crate::slots_pin(a)?;
    for pair in a[2..].chunks(2) {
        let [flag, value] = pair else { return Err(format!("serve: {} needs a value", pair[0]).into()) };
        match flag.as_str() {
            "--port" => port = value.parse().map_err(|_| format!("--port {value}: expected a port number"))?,
            "--ctx" => ctx = crate::ctx_pin(a)?,
            "--chunk" => chunk = crate::chunk_pin(a)?,
            "--slots" => {}
            _ => return Err(format!("serve takes --port, --ctx, --chunk and --slots, not {flag} (sampling settings come with each request)").into()),
        }
    }
    let tk = Tok::load(&dir)?;
    let template = chat::Template::load(&dir); // an unknown template refuses only chat requests
    let listener = TcpListener::bind(("127.0.0.1", port))?;
    let mut e = Engine::load_slots(&dir, ctx, chunk, slots)?;
    let (queue, jobs) = sync_channel::<Job>(QUEUE);
    let chat_model = template.and_then(|t| chat::Model::new(t, |t| tk.id(t), &e.core.cfg.eos));
    let name = std::fs::canonicalize(&dir)?.file_name().and_then(|n| n.to_str()).unwrap_or("model").to_string();
    let sh = Arc::new(Shared { tk, chat: chat_model, name, max_ctx: e.core.max_ctx, eos: e.core.cfg.eos.clone(), queue, requests: AtomicU64::new(0), open: AtomicUsize::new(0) });
    let each = if slots > 1 { format!(" for each of {slots} slots") } else { String::new() };
    eprintln!("ferrix: serving {} on http://{} ({} tokens of context{each})", sh.name, listener.local_addr()?, sh.max_ctx);
    let accept = sh.clone();
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            let mut conn = match conn {
                Ok(c) => c,
                // out of file handles and the like: wait, then go on listening
                Err(e) => { eprintln!("ferrix: accept: {e}"); std::thread::sleep(Duration::from_millis(100)); continue; }
            };
            if accept.open.fetch_add(1, Ordering::SeqCst) >= CONNECTIONS {
                accept.open.fetch_sub(1, Ordering::SeqCst);
                let _ = conn.set_write_timeout(Some(Duration::from_secs(1)));
                let r = refusal(503, format!("{CONNECTIONS} connections are already open: try again later"));
                let _ = respond(&mut conn, r.status, &error_body(&r));
                continue;
            }
            let sh = accept.clone();
            let spawned = std::thread::Builder::new().spawn(move || {
                // the count goes down however the thread ends
                struct Open<'a>(&'a AtomicUsize);
                impl Drop for Open<'_> { fn drop(&mut self) { self.0.fetch_sub(1, Ordering::SeqCst); } }
                let _open = Open(&sh.open);
                connection(conn, &sh);
            });
            if let Err(e) = spawned { accept.open.fetch_sub(1, Ordering::SeqCst); eprintln!("ferrix: no thread for a connection: {e}"); }
        }
    });
    if slots > 1 {
        serve_slots(&mut e, &sh.tk, &jobs);
    } else {
        while let Some(job) = waiting(&jobs, true) { generate(&mut e, &sh.tk, job); }
    }
    Ok(())
}
