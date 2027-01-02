//! `serve <model> [--host ADDR] [--port N] [--slots N]`: an HTTP API on 127.0.0.1 (or `--host`, with a key), standard library only: the two of OpenAI for texts and chats here, its Responses API in
//! responses.rs, the Messages API of Anthropic in messages.rs. One thread per connection reads a request and writes its answer; the main thread owns the GPU and
//! takes requests from a queue, by priority and then in order, as many at once as there are `--slots` (default 1): one decode token each per step, and new
//! prompts are read between the steps (sched.rs). Everything of one reply is in its `Job`, and the engine thread never waits for a client. One request per connection.
use crate::chat::{self, Conversation, Part};
use crate::gpu::R;
use crate::json::J;
use crate::model::Engine;
use crate::picture::{self, Picture};
use crate::rules::{self, Grammars, Known, Rules};
use crate::sample::{self, Sampling};
use crate::sched::{Request, Sched};
use crate::stats::Stats;
use crate::tok::Tok;
use crate::tools::{Call, Hold};
use crate::{decide, messages, responses};
use serde_json::{json, Map, Value};
use std::borrow::Cow;
use std::collections::VecDeque;
use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const PORT: u16 = 8000;
/// The keys that a request must bring one of, with commas between them. Not a flag: other users of the computer see those.
const KEYS: &str = "FERRIX_API_KEY";
/// Replies that may wait for a slot without `--queue`; a request for one more is answered 503.
pub const QUEUE: usize = 32;
/// Most replies to one request (`n`).
const CHOICES: u64 = 32;
/// Open connections; one more is answered 503.
const CONNECTIONS: usize = 128;
const MAX_HEAD: usize = 16 * 1024;
/// Pictures come in the body, as text.
pub const MAX_BODY: usize = 32 << 20;
const MAX_STOPS: usize = 16;
/// Taken and left aside: they change nothing about the text of a reply. The server keeps none, whatever `store` says.
pub const ASIDE: [&str; 8] = ["metadata", "store", "user", "safety_identifier", "prompt_cache_key", "prompt_cache_retention", "service_tier", "client_metadata"];
const MAX_STOP_BYTES: usize = 1024;
/// The whole request must have arrived this long after the connection opened; a write that blocks this long gives the client up.
const IO_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug)]
pub struct Http {
    pub method: String,
    pub path: String,
    /// from `Authorization: Bearer` or `x-api-key`
    pub key: Option<String>,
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
pub fn field(name: &str, message: impl std::fmt::Display) -> Refusal { Refusal { status: 400, message: format!("{name}: {message}"), param: Some(name.into()) } }

/// `host[:port]` names this machine. A browser names the site the page came from, so a web page cannot pass this through DNS rebinding.
fn loopback(authority: &str) -> bool {
    let host = match authority.rsplit_once(':') { Some((h, port)) if port.bytes().all(|b| b.is_ascii_digit()) => h, _ => authority };
    host == "127.0.0.1" || host == "[::1]" || host.eq_ignore_ascii_case("localhost")
}

/// Reads one request. The input is hostile: every size is bounded, the whole request has a deadline, and a length that cannot be trusted is
/// refused. `go_on` runs before the body of a client that asked for `100-continue`. None: the client left without asking anything.
/// `open`: other machines may connect (`--host`), which needs a key. Then any `Host` may name this server, and an `Origin` must match it.
pub fn read_request(r: &mut impl Read, deadline: Instant, open: bool, mut go_on: impl FnMut()) -> Result<Option<Http>, Refusal> {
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
    let (mut length, mut wants_continue, mut key) = (None, false, None);
    let (mut host, mut origin) = (None, None);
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
        } else if name.eq_ignore_ascii_case("x-api-key") {
            key = Some(value.to_string());
        } else if name.eq_ignore_ascii_case("authorization") {
            key = value.split_once(' ').filter(|(kind, _)| kind.eq_ignore_ascii_case("bearer")).map(|(_, k)| k.trim().to_string());
        } else if name.eq_ignore_ascii_case("host") {
            if !open && !loopback(value) { return Err(refusal(403, "Host must be 127.0.0.1 or localhost")); }
            host = Some(value);
        } else if name.eq_ignore_ascii_case("origin") {
            origin = Some(value);
        }
    }
    let ours = |a: &str| loopback(a) || open && host.is_some_and(|h: &str| h.eq_ignore_ascii_case(a));
    if origin.is_some_and(|o: &str| !o.split_once("://").is_some_and(|(_, a)| ours(a))) {
        return Err(refusal(403, "requests from the pages of other sites are refused (Origin)"));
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
    Ok(Some(Http { method, path, key, body }))
}

/// Stop strings. Text that could still become one is held back until it cannot, so no part of a stop string is ever sent.
pub struct Stops {
    stops: Vec<String>,
    held: String,
    /// the one that ended the text
    pub hit: Option<String>,
}

impl Stops {
    pub fn new(stops: Vec<String>) -> Self { Self { stops, held: String::new(), hit: None } }

    /// The text that may go out after `piece`, and whether a stop string is complete (the text ends in front of it).
    pub fn push(&mut self, piece: &str) -> (String, bool) {
        self.held += piece;
        if let Some((at, i)) = self.stops.iter().enumerate().filter_map(|(i, s)| Some((self.held.find(s.as_str())?, i))).min() {
            self.hit = Some(self.stops[i].clone());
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
    /// `tools` is empty when the request has none, or has `tool_choice` "none"; `most_calls` is 1 with `parallel_tool_calls` false
    Chat { messages: Vec<J>, think: Option<bool>, tools: Vec<J>, most_calls: usize },
}

/// What a POST body asks for.
#[derive(Debug)]
pub struct Params {
    pub input: Input,
    /// the files of the pictures in the messages, in order
    pub pictures: Vec<Vec<u8>>,
    pub max_tokens: Option<usize>,
    pub sampling: Option<Sampling>,
    pub stop: Vec<String>,
    pub stream: bool,
    pub usage: bool,
    /// replies to write
    pub n: usize,
    /// the lowest goes first
    pub priority: i64,
    pub asks: Asks,
}

/// What a request asks of its logits (rules.rs).
#[derive(Debug, Default)]
pub struct Asks {
    pub bias: Vec<(u32, f32)>,
    pub presence: f32,
    pub frequency: f32,
    /// log probabilities, and those of so many likely tokens
    pub top: Option<usize>,
    /// the answer is JSON that fits this schema
    pub json: Option<J>,
    /// the answer is a call: of any function, or of this one
    pub call: Option<Option<String>>,
    /// most tokens of thinking
    pub budget: Option<usize>,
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

/// One message of `messages`, as the chat template takes it. The files of its pictures go to `pictures`.
fn message(m: &Value, pictures: &mut Vec<Vec<u8>>) -> Result<J, Refusal> {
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
                    if p["type"] == "image_url" && matches!(role, Some("user" | "tool")) {
                        let url = p["image_url"]["url"].as_str().ok_or_else(|| field("messages", "a picture must be {\"type\": \"image_url\", \"image_url\": {\"url\": ...}}"))?;
                        if !matches!(p["image_url"]["detail"].as_str(), None | Some("auto" | "high")) { return Err(field("messages", "detail must be auto or high")); }
                        pictures.push(picture::from_url(url).map_err(|e| field("messages", e))?);
                        list.push(J::Obj(vec![("type".into(), J::Str("image_url".into()))]));
                        continue;
                    }
                    let ok = p.as_object().is_some_and(|p| p.len() == 2 && p.get("type").and_then(Value::as_str) == Some("text") && p.get("text").is_some_and(Value::is_string));
                    if !ok { return Err(field("messages", "content parts must be {\"type\": \"text\", \"text\": ...}, or {\"type\": \"image_url\", ...} from the user or a tool: audio and video are not supported")); }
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
    fields.retain(|k, v| !v.is_null() && !ASIDE.contains(&k.as_str()));
    fn take<T>(f: &mut Map<String, Value>, name: &str, what: &str, read: impl Fn(&Value) -> Option<T>) -> Result<Option<T>, Refusal> {
        f.remove(name).map(|v| read(&v).ok_or_else(|| field(name, format!("expected {what}")))).transpose()
    }
    let f = &mut fields;
    let (mut asks, mut pictures) = (Asks::default(), Vec::new());
    // the parts of a request whose keys stay in the order sent
    let ordered = |name: &str| J::parse(text).map_err(|e| field(name, e)).map(|b| b.get(name).cloned());
    take(f, "model", &format!("\"{model}\", the model this server has"), |v| v.as_str().filter(|m| *m == model).map(|_| ()))?;
    let input = if chat {
        let messages = take(f, "messages", "a list", |v| v.as_array().cloned())?.ok_or_else(|| field("messages", "required"))?;
        let mut think = take(f, "enable_thinking", "true or false", Value::as_bool)?;
        // the two other ways to say it. The templates keep the thinking of earlier turns wherever they can, so preserve_thinking may only ask for that
        let inner = take(f, "chat_template_kwargs", "an object with enable_thinking (true or false) and preserve_thinking (true) at most", |v| {
            let known = |(k, v): (&String, &Value)| match k.as_str() { "enable_thinking" => v.is_boolean(), "preserve_thinking" => v == true, _ => false };
            v.as_object().filter(|o| o.iter().all(known)).map(|o| o.get("enable_thinking").and_then(Value::as_bool))
        })?.flatten();
        let effort = take(f, "reasoning_effort", "a word", |v| v.as_str().map(|e| !matches!(e, "none" | "minimal")))?;
        for (name, said) in [("chat_template_kwargs", inner), ("reasoning_effort", effort)] {
            if think.is_some() && said.is_some() && said != think { return Err(field(name, "says the opposite of another field about thinking")); }
            think = think.or(said);
        }
        let listed = take(f, "tools", "a list of at least one {\"type\": \"function\", \"function\": {\"name\": ...}}", |v| {
            v.as_array().filter(|a| !a.is_empty() && a.iter().all(|t| t["type"] == "function" && t["function"]["name"].as_str().is_some_and(|n| !n.is_empty()))).map(|_| ())
        })?;
        // None: a call may come; Some(None): it must; Some(Some(name)): it must be one of this function
        let choice = take(f, "tool_choice", "\"auto\", \"none\", \"required\" or {\"type\": \"function\", \"function\": {\"name\": ...}}", |v| match v.as_str() {
            Some("required") => Some((true, Some(None))),
            Some(c) => matches!(c, "auto" | "none").then_some((c == "auto", None)),
            None => Some((true, Some(Some(v["function"]["name"].as_str().filter(|_| v["type"] == "function")?.to_string())))),
        })?;
        let parallel = take(f, "parallel_tool_calls", "true or false", Value::as_bool)?.unwrap_or(true);
        let mut tools = Vec::new();
        let (may, must) = choice.unwrap_or((true, None));
        if listed.is_some() && may { if let Some(J::Arr(a)) = ordered("tools")? { tools = a; } }
        if must.is_some() && tools.is_empty() { return Err(field("tool_choice", "wants a call, but the request has no tools")); }
        asks.call = must;
        asks.budget = take(f, "thinking_token_budget", "a whole number from 0", |v| v.as_u64().map(|n| n as usize))?;
        let format = take(f, "response_format", "{\"type\": \"text\"}, {\"type\": \"json_object\"} or {\"type\": \"json_schema\", \"json_schema\": {\"schema\": an object}}", |v| match v["type"].as_str()? {
            "text" => Some(0),
            "json_object" => Some(1),
            "json_schema" => v["json_schema"]["schema"].is_object().then_some(2),
            _ => None,
        })?;
        asks.json = match format {
            Some(1) => Some(J::Obj(vec![("type".into(), J::Str("object".into()))])),
            Some(2) => ordered("response_format")?.and_then(|r| r.get("json_schema")?.get("schema").cloned()),
            _ => None,
        };
        Input::Chat { messages: messages.iter().map(|m| message(m, &mut pictures)).collect::<Result<_, _>>()?, think, tools, most_calls: if parallel { usize::MAX } else { 1 } }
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
    let n = take(f, "n", &format!("a whole number from 1 to {CHOICES}"), |v| v.as_u64().filter(|n| (1..=CHOICES).contains(n)))?.unwrap_or(1) as usize;
    let priority = take(f, "priority", "a whole number; the lowest goes first", Value::as_i64)?.unwrap_or(0);
    let from_two = |v: &Value| v.as_f64().filter(|p| (-2.0..=2.0).contains(p)).map(|p| p as f32);
    asks.presence = take(f, "presence_penalty", "a number from -2 to 2", from_two)?.unwrap_or(0.0);
    asks.frequency = take(f, "frequency_penalty", "a number from -2 to 2", from_two)?.unwrap_or(0.0);
    asks.bias = take(f, "logit_bias", "an object of token ids with numbers from -100 to 100", |v| {
        v.as_object()?.iter().map(|(t, b)| Some((t.parse().ok()?, b.as_f64().filter(|b| (-100.0..=100.0).contains(b))? as f32))).collect()
    })?.unwrap_or_default();
    let few = |most: usize| move |v: &Value| v.as_u64().map(|n| n as usize).filter(|&n| n <= most);
    asks.top = if chat {
        let (on, top) = (take(f, "logprobs", "true or false", Value::as_bool)?.unwrap_or(false), take(f, "top_logprobs", &format!("a whole number from 0 to {}", rules::TOP), few(rules::TOP))?);
        if top.is_some_and(|n| n > 0) && !on { return Err(field("top_logprobs", "only with logprobs")); }
        on.then(|| top.unwrap_or(0))
    } else {
        // false: what clients send who take the field for that of a chat
        take(f, "logprobs", "a whole number from 0 to 5", |v| if v == false { Some(None) } else { few(5)(v).map(Some) })?.flatten()
    };
    if let Some(k) = fields.keys().next() { return Err(field(k, "not supported by this server")); }
    Ok(Params { input, pictures, max_tokens, sampling, stop, stream, usage: usage.unwrap_or(false), n, priority, asks })
}

/// One server-sent event.
pub fn event(data: &Value) -> String { format!("data: {data}\n\n") }

/// The log probability of one token of an answer, and those of the most likely ones.
pub struct Log { pub token: Vec<u8>, pub logprob: f32, pub top: Vec<(Vec<u8>, f32)> }

/// What the engine tells the connection of one reply.
pub enum Ev {
    Text(Part, String),
    /// comes before the text it belongs to
    Log(Log),
    Call(Call),
    /// `cached`: how many tokens of the prompt did not have to be read; `thinking`: how many of the generated ones were thinking; `stop`: the stop string that ended it
    Done { finish: &'static str, cached: usize, completion: usize, thinking: usize, stop: Option<String> },
    Failed(String),
    /// the logits behind the prompt, for `/v1/decisions`
    Row(Vec<f32>),
}

enum Decoder {
    Raw(chat::Stream),
    Chat(Box<Conversation>),
}

/// One reply to write: everything that belongs to one conversation and nothing that belongs to the model.
struct Job {
    id: u64,
    /// which of the replies to its request it is
    choice: usize,
    /// the lowest goes first
    priority: i64,
    ids: Vec<u32>,
    /// those in `ids`, until the prompt is read
    pictures: Vec<Arc<Picture>>,
    n: usize,
    sampling: Option<Sampling>,
    rules: Option<Box<Rules>>,
    /// ids that end the reply
    ends: Vec<u32>,
    decoder: Decoder,
    stops: Stops,
    /// with tools: the answer is read for calls
    hold: Option<Hold>,
    out: Sender<(usize, Ev)>,
    /// set by the connection when its client has left
    left: Arc<AtomicBool>,
    /// a stop string was hit, or the connection is gone
    stopped: bool,
    completion: usize,
    thinking: usize,
    last: Option<u32>,
    /// when the request came, and when the engine took it
    came: Instant,
    started: Instant,
    /// when the reply had its first token
    first: Option<Instant>,
    prompt_tokens: usize,
    /// every token of the reply and why it ended, for `--request-log`
    said: Vec<u32>,
    ended: &'static str,
    stop_loops: bool,
    /// a question of `/v1/decisions`: the logits behind its prompt go back to its connection
    odds: bool,
    /// its start is in the request log
    logged: bool,
}

/// `--request-log`: a line when a request comes and one when each of its replies ends, so a crash leaves a start without an end.
static REQUEST_LOG: OnceLock<Mutex<std::fs::File>> = OnceLock::new();

fn record(line: impl FnOnce() -> Value) {
    let Some(file) = REQUEST_LOG.get() else { return };
    // one write for the whole line, so that lines never mix
    let line = format!("{}\n", line());
    if let Err(e) = file.lock().unwrap_or_else(|e| e.into_inner()).write_all(line.as_bytes()) { eprintln!("ferrix: request log: {e}"); }
}

/// Whatever ends a reply, also a client that left while it waited, its line is written as it goes.
impl Drop for Job {
    fn drop(&mut self) { if self.logged { record(|| json!({"end": self.id, "choice": self.choice, "finish": self.ended, "ids": self.said})); } }
}

impl Job {
    fn tell(&self, ev: Ev) -> bool { self.out.send((self.choice, ev)).is_ok() }

    /// Sends answer text through the stop strings; false when the reply is over.
    fn send(&mut self, part: Part, piece: String) -> bool {
        let (mut piece, hit) = if part == Part::Answer { self.stops.push(&piece) } else { (piece, false) };
        if let (Part::Answer, Some(h)) = (part, &mut self.hold) { piece = h.push(&piece); }
        if !piece.is_empty() && !self.tell(Ev::Text(part, piece)) { return false; }
        !hit
    }

    /// Before the first token.
    fn begin(&mut self, stats: &Stats) {
        if let Decoder::Chat(c) = &mut self.decoder { c.begin(); }
        (self.started, self.prompt_tokens) = (Instant::now(), self.ids.len());
        stats.waited.add(self.came.elapsed().as_secs_f64());
    }

    /// Takes one generated token; false when the reply is over.
    fn push(&mut self, tk: &Tok, stats: &Stats, t: u32, known: Option<Known>) -> bool {
        (self.completion, self.last) = (self.completion + 1, Some(t));
        self.said.push(t);
        stats.generated.fetch_add(1, Ordering::Relaxed);
        if self.first.is_none() {
            self.first = Some(Instant::now());
            self.pictures.clear();
            stats.first.add(self.came.elapsed().as_secs_f64());
        }
        if self.left.load(Ordering::Relaxed) { return false; }
        if self.ends.contains(&t) { return true; }
        let inside = matches!(&self.decoder, Decoder::Chat(c) if c.thinks());
        self.thinking += usize::from(inside);
        if let Some(k) = known.filter(|_| !inside) {
            let bytes = |t| tk.bytes(t).unwrap_or_default();
            self.tell(Ev::Log(Log { token: bytes(t), logprob: k.logprob, top: k.top.iter().map(|&(t, p)| (bytes(t), p)).collect() }));
        }
        let decode = |ids: &[u32]| tk.decode(ids).unwrap_or_default();
        let piece = match &mut self.decoder {
            Decoder::Raw(s) => s.push(t, &decode).map(|p| (Part::Answer, p)),
            Decoder::Chat(c) => c.push(t, &decode),
        };
        if let Some((part, p)) = piece { self.stopped = !self.send(part, p); }
        if self.stop_loops && sample::looped(&self.said) {
            eprintln!("ferrix: request {}: stopped, the reply repeats itself", self.id);
            return false;
        }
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
                if !held.is_empty() { self.tell(Ev::Text(Part::Answer, held)); }
            }
        }
        if let Some(h) = self.hold.take() {
            let (rest, calls) = h.end();
            let called = !calls.is_empty();
            if !rest.is_empty() { self.tell(Ev::Text(Part::Answer, rest)); }
            for c in calls { self.tell(Ev::Call(c)); }
            if called { return "tool_calls"; }
        }
        if self.stopped || self.last.is_some_and(|t| self.ends.contains(&t)) { "stop" } else { "length" }
    }

    /// Logs the reply and tells its connection how it ended.
    fn done(mut self, tk: &Tok, stats: &Stats, result: Result<usize, String>) {
        let seed = self.sampling.map_or(String::new(), |s| format!(", seed {}", s.seed));
        match result {
            Ok(reused) => {
                let finish = self.finish(tk);
                let left = self.left.load(Ordering::Relaxed);
                let note = if left { "client left" } else { finish };
                self.ended = if left { "cancelled" } else if self.stop_loops && sample::looped(&self.said) { "looped" } else { finish };
                eprintln!("ferrix: request {}: {} prompt tokens, {reused} reused, {} generated, {note}, {:.0} ms{seed}", self.id, self.prompt_tokens, self.completion, self.started.elapsed().as_secs_f64() * 1e3);
                stats.end(if left { "cancelled" } else { finish });
                stats.prompt.fetch_add(self.prompt_tokens as u64, Ordering::Relaxed);
                stats.reused.fetch_add(reused as u64, Ordering::Relaxed);
                if let Some(first) = self.first.filter(|_| self.completion > 1) { stats.token.add(first.elapsed().as_secs_f64() / (self.completion - 1) as f64); }
                let stop = self.stops.hit.take();
                self.tell(Ev::Done { finish, cached: reused, completion: self.completion, thinking: self.thinking, stop });
            }
            Err(error) => {
                self.ended = "error";
                eprintln!("ferrix: request {} failed: {error}{seed}", self.id);
                stats.end("error");
                self.tell(Ev::Failed(error));
            }
        }
    }
}

/// Replies that wait for a slot.
struct Queue { waiting: Mutex<Vec<Job>>, came: Condvar, most: usize, places: Places, unload: AtomicBool }

/// With a copy of the model on each card (Engine::load_copies): which of them a reply goes to.
#[derive(Default)]
pub struct Places {
    /// slots of each engine; nothing with one engine
    slots: OnceLock<[usize; 2]>,
    /// the prompts that each has read last, in twice as many places as it has slots
    read: Mutex<[VecDeque<Vec<u32>>; 2]>,
}

/// Tokens of a common start that are worth a wait for the engine that has them.
const HOME: usize = 256;

impl Places {
    /// Whether engine `me` is to take a reply to `prompt` when each engine has `busy` slots taken. An engine that has read the start of the prompt gets it as long as
    /// it has a free slot; else it goes to the one with the larger part of its slots free, or to the first one.
    pub fn mine(&self, me: usize, busy: [usize; 2], prompt: &[u32]) -> bool {
        let Some(slots) = self.slots.get() else { return true };
        let other = 1 - me;
        if busy[other] >= slots[other] { return true; }
        let read = self.read.lock().unwrap_or_else(|e| e.into_inner());
        let had = |i: usize| read[i].iter().map(|r| r.iter().zip(prompt).take_while(|(a, b)| a == b).count()).max().unwrap_or(0);
        let (own, theirs) = (had(me), had(other));
        if own.abs_diff(theirs) >= HOME { return own > theirs; }
        let (a, b) = (busy[me] * slots[other], busy[other] * slots[me]);
        a < b || a == b && me == 0
    }

    pub fn took(&self, me: usize, prompt: &[u32]) {
        let Some(slots) = self.slots.get() else { return };
        let mut read = self.read.lock().unwrap_or_else(|e| e.into_inner());
        read[me].push_back(prompt.to_vec());
        if read[me].len() > 2 * slots[me] { read[me].pop_front(); }
    }

    pub fn new(slots: [usize; 2]) -> Self { Self { slots: slots.into(), read: Default::default() } }
}

/// Where the next one stands: the lowest priority, and of those the first that came.
pub fn next_of(priorities: impl Iterator<Item = i64>) -> Option<usize> { priorities.enumerate().min_by_key(|&(i, p)| (p, i)).map(|(i, _)| i) }

impl Queue {
    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<Job>> { self.waiting.lock().unwrap_or_else(|e| e.into_inner()) }

    /// All of `jobs` or none of them. Those whose client has left make room.
    fn put(&self, jobs: Vec<Job>, stats: &Stats) -> Result<(), Refusal> {
        let mut waiting = self.lock();
        waiting.retain(|j| {
            let left = j.left.load(Ordering::Relaxed);
            if left { stats.end("cancelled"); }
            !left
        });
        if waiting.len() + jobs.len() > self.most { return Err(refusal(503, format!("{} requests are already waiting, {} may: try again later", waiting.len(), self.most))); }
        waiting.extend(jobs);
        self.came.notify_all();
        Ok(())
    }

    /// Blocks until something waits. For a server whose model is unloaded.
    fn wait(&self) {
        let waiting = self.lock();
        drop(self.came.wait_while(waiting, |w| w.is_empty()).unwrap_or_else(|e| e.into_inner()));
    }

    /// The next one for engine `me` that has not been given up while it waited. None: nothing waits for it now, nor came in the time `wait`.
    fn take(&self, stats: &Stats, me: usize, wait: Duration) -> Option<Job> {
        let (mut waiting, since) = (self.lock(), Instant::now());
        loop {
            while let Some(i) = next_of(waiting.iter().map(|j| j.priority)) {
                let busy = [0, 1].map(|i| stats.engines[i].busy.load(Ordering::Relaxed));
                let left = waiting[i].left.load(Ordering::Relaxed);
                if !left && !self.places.mine(me, busy, &waiting[i].ids) { break; }
                let job = waiting.remove(i);
                if !left {
                    self.places.took(me, &job.ids);
                    return Some(job);
                }
                eprintln!("ferrix: request {}: the client left while it waited", job.id);
                stats.end("cancelled");
            }
            let left = wait.saturating_sub(since.elapsed());
            if left.is_zero() || waiting.is_empty() && self.unload.load(Ordering::Relaxed) { return None; }
            // the other engine is to take what waits; if its last slot goes to something else, this one does
            let soon = left.min(if waiting.is_empty() { Duration::from_secs(3600) } else { Duration::from_millis(5) });
            waiting = self.came.wait_timeout(waiting, soon).unwrap_or_else(|e| e.into_inner()).0;
        }
    }
}

/// How long the server has nothing to do before it writes chats to files.
const QUIET: Duration = Duration::from_secs(2);

/// The thread of engine `me`: whatever waits takes the free slots, then one prefill call and one decode step in turn.
/// Returns when the model is to leave the card: nothing ran for `idle`, or `/unload` asked for it.
/// `restart`: after a failed request, a card that no longer computes what it did ends the process.
fn work(e: &mut Engine, me: usize, tk: &Tok, queue: &Queue, stats: &Stats, idle: Option<Duration>, restart: bool) {
    let mut sched: Sched<Job> = Sched::new(true);
    let slots = e.slots();
    let mut on_tok = |job: &mut Job, t: u32, known: Option<Known>| job.push(tk, stats, t, known);
    let mut ran = Instant::now();
    let (sound, mut doubt) = (restart.then(|| e.fingerprint().ok()).flatten(), false);
    loop {
        while sched.busy() < slots {
            // without a request there is time to write chats to files, once nobody has gone on with them for a moment
            let wait = if sched.busy() > 0 { Duration::ZERO } else if e.to_shelve() { QUIET } else { idle.map_or(Duration::MAX, |i| i.saturating_sub(ran.elapsed())) };
            stats.beat(me, sched.busy());
            let Some(mut job) = queue.take(stats, me, wait) else { break };
            job.begin(stats);
            let prompt = std::mem::take(&mut job.ids);
            let (n, stops, sampling, rules) = (job.n, job.ends.clone(), job.sampling, job.rules.take());
            let slot = sched.free_slot(e, slots, &prompt).expect("a slot is free");
            sched.admit(slot, Request { job, prompt, n, stops, sampling, rules });
        }
        if sched.busy() == 0 {
            if queue.unload.swap(false, Ordering::Relaxed) || !e.to_shelve() && idle.is_some_and(|i| ran.elapsed() >= i) { return; }
            if let Err(m) = e.shelve() { eprintln!("ferrix: a chat could not be kept: {m}"); }
            if !e.to_shelve() && std::mem::take(&mut doubt) && sound.is_some_and(|want| !e.fingerprint().is_ok_and(|got| got == want)) {
                eprintln!("ferrix: after a failed request the card no longer computes what it did: exiting, to start again");
                std::process::exit(3);
            }
            continue;
        }
        stats.beat(me, sched.busy());
        for job in sched.drop_reading(e, |j| j.left.load(Ordering::Relaxed)) { job.done(tk, stats, Ok(0)); }
        let mut row = |job: &Job, row: Vec<f32>| if job.odds { job.tell(Ev::Row(row)); };
        // the logits are fetched only while a question of /v1/decisions is being read
        let rows = sched.reads(|j| j.odds).then_some(&mut row as &mut dyn FnMut(&Job, Vec<f32>));
        for (job, r) in sched.read(e, &mut on_tok, rows) { doubt |= r.is_err(); job.done(tk, stats, r); }
        for (job, r) in sched.step(e, &mut on_tok, None) { doubt |= r.is_err(); job.done(tk, stats, r); }
        for (all, n) in stats.engines[me].guesses.iter().zip(e.guessed()) { all.store(n, Ordering::Relaxed); }
        ran = Instant::now();
    }
}

/// What is known once the model is loaded.
struct Loaded { chat: Result<chat::Model, String>, pictures: Option<usize>, max_ctx: usize, vocab: usize, eos: Vec<u32>, slots: usize }

struct Shared {
    tk: Tok,
    name: String,
    /// whoever asks must know one of them, if there are any
    keys: Vec<String>,
    loaded: OnceLock<Loaded>,
    /// made for the first request that needs it: takes part of a second
    grammars: OnceLock<Result<Grammars, String>>,
    queue: Queue,
    stats: Stats,
    requests: AtomicU64,
    open: AtomicUsize,
    /// listening beyond this machine: a key is set, and `Host` is not held to loopback
    open_to_others: bool,
    stop_loops: bool,
}

impl Shared {
    fn new(tk: Tok, name: String, keys: Vec<String>, most: usize, open_to_others: bool, stop_loops: bool) -> Self {
        let queue = Queue { waiting: Mutex::default(), came: Condvar::new(), most, places: Places::default(), unload: AtomicBool::new(false) };
        Self { tk, name, keys, loaded: OnceLock::new(), grammars: OnceLock::new(), queue, stats: Stats::new(), requests: AtomicU64::new(0), open: AtomicUsize::new(0), open_to_others, stop_loops }
    }

    /// What requests are checked and turned into tokens with.
    fn knows(&self, e: &Engine, template: Result<chat::Template, String>, slots: usize) {
        let cfg = &e.core.cfg;
        let chat = template.and_then(|t| chat::Model::new(t, |t| self.tk.id(t), &cfg.eos));
        let _ = self.loaded.set(Loaded { chat, pictures: e.pictures(), max_ctx: e.core.max_ctx, vocab: cfg.whole().vocab, eos: cfg.eos.clone(), slots });
    }
}

pub fn status_line(status: u16) -> &'static str {
    match status {
        200 => "200 OK", 400 => "400 Bad Request", 401 => "401 Unauthorized", 403 => "403 Forbidden", 404 => "404 Not Found", 405 => "405 Method Not Allowed", 408 => "408 Request Timeout",
        411 => "411 Length Required", 413 => "413 Content Too Large", 431 => "431 Request Header Fields Too Large", 503 => "503 Service Unavailable",
        _ => "500 Internal Server Error",
    }
}

fn send(s: &mut TcpStream, status: u16, kind: &str, body: &str) -> std::io::Result<()> {
    // the clients of these APIs wait and ask again by themselves
    let more = match status { 401 => "WWW-Authenticate: Bearer\r\n", 503 => "Retry-After: 1\r\n", _ => "" };
    s.write_all(format!("HTTP/1.1 {}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\n{more}Connection: close\r\n\r\n{body}", status_line(status), body.len()).as_bytes())
}

fn respond(s: &mut TcpStream, status: u16, body: &Value) -> std::io::Result<()> { send(s, status, "application/json", &body.to_string()) }

pub fn error_body(r: &Refusal) -> Value {
    let kind = match r.status { 401 => "authentication_error", 500.. => "server_error", _ => "invalid_request_error" };
    json!({"error": {"message": r.message, "type": kind, "param": r.param, "code": null}})
}

/// Answers with an error, then reads what the client is still sending for a moment: closing on unread input would reset the connection and the
/// client would not see the answer.
fn refuse(s: &mut TcpStream, r: &Refusal, body: &Value) {
    if respond(s, r.status, body).is_err() { return; }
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

/// Whether `given` is one of `keys`, or there are none. Every byte of every key is looked at, so the time an answer takes tells nothing about them.
pub fn key_ok(keys: &[String], given: Option<&str>) -> bool {
    let given = given.unwrap_or("").as_bytes();
    let byte = |b: &[u8], i: usize| b.get(i).copied().unwrap_or(0);
    let same = |k: &[u8]| (0..k.len().max(given.len())).fold(k.len() ^ given.len(), |d, i| std::hint::black_box(d | (byte(k, i) ^ byte(given, i)) as usize)) == 0;
    keys.iter().fold(keys.is_empty(), |ok, k| ok | same(k.as_bytes()))
}

/// The API that a path speaks.
#[derive(Clone, Copy, PartialEq)]
enum Api { Completions, Chat, Messages, Responses }

fn connection(mut s: TcpStream, sh: &Shared) {
    if s.set_read_timeout(Some(IO_TIMEOUT)).is_err() || s.set_write_timeout(Some(IO_TIMEOUT)).is_err() { return; }
    let _ = s.set_nodelay(true);
    let deadline = Instant::now() + IO_TIMEOUT;
    let writer = s.try_clone();
    let request = read_request(&mut s, deadline, sh.open_to_others, || {
        if let Ok(w) = &writer { let _ = (&*w).write_all(b"HTTP/1.1 100 Continue\r\n\r\n"); }
    });
    let request = match request {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err(r) => return refuse(&mut s, &r, &error_body(&r)),
    };
    // clients of the Messages API add ?beta=true
    let path = request.path.split('?').next().unwrap_or("");
    let api = match path {
        "/v1/completions" => Some(Api::Completions),
        "/v1/chat/completions" => Some(Api::Chat),
        "/v1/messages" | "/v1/messages/count_tokens" => Some(Api::Messages),
        "/v1/responses" => Some(Api::Responses),
        _ => None,
    };
    let result = match (request.method.as_str(), path) {
        ("GET", "/health") => {
            let (ok, state) = sh.stats.health();
            return drop(respond(&mut s, if ok { 200 } else { 503 }, &json!({"status": state})));
        }
        // the page itself holds nothing: it asks for the key and sends it with its requests
        ("GET", "/") => return drop(send(&mut s, 200, "text/html; charset=utf-8", include_str!("chat.html"))),
        _ if !key_ok(&sh.keys, request.key.as_deref()) => Err(refusal(401, "this server wants a key: Authorization: Bearer <key>, or x-api-key: <key>")),
        ("GET", "/metrics") => {
            let text = sh.stats.text(sh.queue.lock().len(), sh.loaded.get().map_or(0, |l| l.slots));
            return drop(send(&mut s, 200, "text/plain; version=0.0.4", &text));
        }
        ("GET", "/v1/models") => return drop(respond(&mut s, 200, &json!({"object": "list", "data": [{"id": sh.name, "object": "model", "owned_by": "ferrix"}]}))),
        ("POST", "/unload") => {
            let waiting = sh.queue.lock();
            if sh.queue.places.slots.get().is_some() {
                Err(refusal(400, "with a copy of the model on each card, it stays loaded"))
            } else if !sh.stats.ready.load(Ordering::Relaxed) || !waiting.is_empty() || sh.stats.engines[0].busy.load(Ordering::Relaxed) > 0 {
                Err(refusal(503, "requests are running, or the model is loading: it stays"))
            } else {
                sh.queue.unload.store(true, Ordering::Relaxed);
                sh.queue.came.notify_all();
                drop(waiting);
                return drop(respond(&mut s, 200, &json!({"status": "unloading"})));
            }
        }
        ("POST", "/v1/decisions") => decide_all(&mut s, sh, &request.body),
        ("POST", "/v1/messages/count_tokens") => match jobs(sh, Api::Messages, &request.body, channel().0, Default::default()) {
            Ok((jobs, _)) => return drop(respond(&mut s, 200, &json!({"input_tokens": jobs[0].ids.len()}))),
            Err(r) => Err(r),
        },
        ("POST", _) if api.is_some() => complete(&mut s, sh, api.unwrap_or(Api::Chat), &request.body),
        (m, "/" | "/health" | "/metrics" | "/v1/models" | "/unload" | "/v1/decisions") => Err(refusal(405, format!("{m} is not allowed here"))),
        (m, _) if api.is_some() => Err(refusal(405, format!("{m} is not allowed here"))),
        _ => Err(refusal(404, format!("no such path: {path}"))),
    };
    if let Err(r) = result { refuse(&mut s, &r, &if api == Some(Api::Messages) { messages::error_body(&r) } else { error_body(&r) }); }
}

/// The body of a request in one of the two other APIs as one of `/v1/chat/completions`.
fn as_chat(api: Api, body: &[u8]) -> Result<Cow<'_, [u8]>, Refusal> {
    let convert = match api { Api::Messages => messages::to_chat, Api::Responses => responses::to_chat, _ => return Ok(body.into()) };
    let v = serde_json::from_slice(body).map_err(|e| refusal(400, format!("the body is not JSON: {e}")))?;
    let Value::Object(v) = v else { return Err(refusal(400, "the body must be a JSON object")) };
    Ok(convert(v)?.to_string().into_bytes().into())
}

/// Turns a request body into the replies to write: tokenizes, and prepares the rules.
fn jobs(sh: &Shared, api: Api, body: &[u8], out: Sender<(usize, Ev)>, left: Arc<AtomicBool>) -> Result<(Vec<Job>, Params), Refusal> {
    let l = sh.loaded.get().ok_or_else(|| refusal(503, "the model is still loading"))?;
    let mut p = params(api != Api::Completions, &as_chat(api, body)?, &sh.name)?;
    if let Some((t, _)) = p.asks.bias.iter().find(|b| b.0 as usize >= l.vocab) { return Err(field("logit_bias", format!("there is no token {t}"))); }
    let encode = |name: &str, text: &str| sh.tk.encode(text).map_err(|e| field(name, e));
    let (mut rules, mut hold) = (Rules::new(l.eos.clone()), None);
    let (text, chat, ends) = match std::mem::replace(&mut p.input, Input::Prompt(String::new())) {
        Input::Prompt(t) => (t, None, l.eos.clone()),
        Input::Chat { messages, think, tools, most_calls } => {
            let model = l.chat.as_ref().map_err(|e| refusal(400, e.clone()))?;
            let mut c = Conversation::new(model, think);
            (c.messages, c.tools) = (messages, tools);
            let text = c.prompt(model).map_err(|e| field("messages", e))?;
            let ends = c.stops.clone();
            rules = Rules::new(ends.clone());
            let shape = model.template.shape();
            if c.thinking { rules.think(encode("messages", shape.close)?, p.asks.budget); }
            else if p.asks.budget.is_some() { return Err(field("thinking_token_budget", "only with thinking")); }
            // a call that must come leaves no room for JSON; one that may come stands beside it
            let named = p.asks.call.as_ref().and_then(Option::as_deref);
            let may: Vec<&J> = c.tools.iter().filter(|t| named.is_none_or(|n| t.get("function").and_then(|f| f.get("name")).and_then(J::str) == Some(n))).collect();
            if p.asks.call.is_some() && may.is_empty() { return Err(field("tool_choice", "names no function of tools")); }
            let json = p.asks.json.as_ref().filter(|_| p.asks.call.is_none());
            if json.is_some() || p.asks.call.is_some() {
                let g = sh.grammars.get_or_init(|| Grammars::new(&sh.tk, l.vocab, &ends)).as_ref().map_err(|e| refusal(500, e.clone()))?;
                let text = rules::grammar(if c.thinking { shape.lead } else { "" }, json, &may, most_calls > 1, shape.between);
                rules.keep_to(g.start(text).map_err(|e| field(if json.is_some() { "response_format" } else { "tools" }, e))?);
            }
            if !c.tools.is_empty() { hold = Some((std::mem::take(&mut c.tools), most_calls)); }
            (text, Some((model, c.thinking)), ends)
        }
    };
    let name = if chat.is_some() { "messages" } else { "prompt" };
    let mut ids = encode(name, &text)?;
    let mut pictures = Vec::new();
    if !p.pictures.is_empty() {
        let most = l.pictures.ok_or_else(|| field(name, "this model reads no pictures here: a GGUF model needs its mmproj file next to it, and the card memory for them"))?;
        for f in std::mem::take(&mut p.pictures) { pictures.push(Picture::read(&f, most).map_err(|e| field(name, e))?); }
        let pad = sh.tk.id("<|image_pad|>").ok_or_else(|| refusal(500, "the tokenizer has no <|image_pad|>"))?;
        ids = picture::put_in(&ids, pad, &pictures).map_err(|e| field(name, e))?;
    }
    if ids.is_empty() { return Err(field(name, "empty")); }
    (rules.bias, rules.presence, rules.frequency, rules.top) = (std::mem::take(&mut p.asks.bias), p.asks.presence, p.asks.frequency, p.asks.top);
    let rules = rules.any().then_some(rules);
    let (id, now) = (sh.requests.fetch_add(1, Ordering::Relaxed) + 1, Instant::now());
    let jobs = (0..p.n).map(|choice| Job {
        id, choice, priority: p.priority, ids: ids.clone(), pictures: pictures.clone(), n: p.max_tokens.unwrap_or(usize::MAX), rules: rules.clone().map(Box::new), ends: ends.clone(),
        sampling: p.sampling.map(|s| Sampling { seed: s.seed.wrapping_add(choice as u64), ..s }),
        decoder: match &chat { None => Decoder::Raw(chat::Stream::raw()), Some((model, think)) => Decoder::Chat(Box::new(Conversation::new(model, Some(*think)))) },
        stops: Stops::new(p.stop.clone()), hold: hold.clone().map(|(tools, most)| Hold::new(tools, most)), out: out.clone(), left: left.clone(),
        stopped: false, completion: 0, thinking: 0, last: None, came: now, started: now, first: None, prompt_tokens: 0, said: Vec::new(), ended: "cancelled", stop_loops: sh.stop_loops, odds: false, logged: false,
    }).collect();
    Ok((jobs, p))
}

/// What the writer of a reply knows before its first token.
pub struct Head { pub id: u64, pub created: u64, pub model: String, pub prompt: usize, pub stream: bool, pub usage: bool, pub logs: bool, pub n: usize }

/// How an API writes what the engine tells.
pub trait Reply {
    /// The first events of a stream.
    fn open(&mut self) -> String { String::new() }
    /// Takes news of choice `i`; gives the events of a stream for it.
    fn take(&mut self, i: usize, ev: Ev) -> String;
    /// The last events, when all choices are done.
    fn close(&mut self) -> String { String::new() }
    /// The whole reply of a request without a stream, when all choices are done.
    fn body(&mut self) -> Value;
    /// An error, as the body of an answer and as an event.
    fn error(&self, r: &Refusal) -> Value { error_body(r) }
    fn failed(&mut self, r: &Refusal) -> String { event(&self.error(r)) }
}

fn complete(s: &mut TcpStream, sh: &Shared, api: Api, body: &[u8]) -> Result<(), Refusal> {
    let (tx, rx) = channel();
    let left = Arc::new(AtomicBool::new(false));
    let (jobs, p) = jobs(sh, api, body, tx, left.clone())?;
    let (prompt, room) = (jobs[0].ids.len(), sh.loaded.get().map_or(0, |l| l.max_ctx));
    if prompt >= room { return Err(field(if api == Api::Completions { "prompt" } else { "messages" }, format!("{prompt} tokens; the context holds {room}"))); }
    match p.max_tokens {
        Some(n) if n > room - prompt => return Err(field("max_tokens", format!("{prompt} prompt tokens leave room for {}", room - prompt))),
        None if api == Api::Messages => return Err(field("max_tokens", "required")),
        _ => {}
    }
    if p.n > sh.queue.most { return Err(field("n", format!("the queue of this server holds {} replies", sh.queue.most))); }
    let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let head = Head { id: jobs[0].id, created, model: sh.name.clone(), prompt, stream: p.stream, usage: p.usage, logs: p.asks.top.is_some(), n: p.n };
    let mut reply: Box<dyn Reply> = match api {
        Api::Messages => Box::new(messages::Message::new(head)),
        Api::Responses => Box::new(responses::Response::new(head, body)),
        _ => Box::new(OpenAi::new(head, api == Api::Chat)),
    };
    // the body as text: the order of the keys of a schema or a tool is part of the request
    let mut jobs = jobs;
    jobs.iter_mut().for_each(|j| j.logged = true);
    record(|| json!({"start": jobs[0].id, "unix": created, "api": api as u8, "ctx": room, "seed": jobs[0].sampling.map(|s| s.seed), "body": String::from_utf8_lossy(body)}));
    sh.queue.put(jobs, &sh.stats)?;
    let _ = answer(s, reply.as_mut(), p.stream, p.n, &rx);
    // whatever still runs for this client has nobody to read it
    left.store(true, Ordering::Relaxed);
    Ok(())
}

/// `/v1/decisions`: every question is a request of one token; what counts is the row of logits behind its prompt.
fn decide_all(s: &mut TcpStream, sh: &Shared, body: &[u8]) -> Result<(), Refusal> {
    let questions = decide::questions(body).map_err(|(f, m)| field(&f, m))?;
    if questions.len() > sh.queue.most { return Err(field("questions", format!("the queue of this server holds {}", sh.queue.most))); }
    let ((tx, rx), left) = (channel(), Arc::new(AtomicBool::new(false)));
    let room = sh.loaded.get().map_or(0, |l| l.max_ctx);
    let (mut all, mut ids, mut prompt) = (Vec::new(), Vec::new(), 0);
    for (i, q) in questions.iter().enumerate() {
        let (jobs, _) = jobs(sh, Api::Chat, q.chat.to_string().as_bytes(), tx.clone(), left.clone())?;
        let mut job = jobs.into_iter().next().ok_or_else(|| refusal(500, "no request came of a question"))?;
        if job.ids.len() >= room { return Err(field("evidence", format!("{} tokens with a question; the context holds {room}", job.ids.len()))); }
        let label = |l: &String| match sh.tk.encode(l) {
            Ok(t) if t.len() == 1 => Ok(t[0]),
            _ => Err(field("questions", format!("{l:?} is not one token of this model"))),
        };
        ids.push(q.labels.iter().map(label).collect::<Result<Vec<_>, _>>()?);
        prompt += job.ids.len();
        (job.choice, job.odds) = (i, true);
        all.push(job);
    }
    drop(tx);
    sh.queue.put(all, &sh.stats)?;
    let mut answers = vec![Value::Null; questions.len()];
    let mut open = questions.len();
    while open > 0 {
        if gone(s) { break; }
        let (i, ev) = match rx.recv_timeout(Duration::from_millis(20)) {
            Ok(ev) => ev,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => { left.store(true, Ordering::Relaxed); return Err(refusal(500, "the engine has stopped")); }
        };
        match ev {
            Ev::Row(row) => {
                let (shares, mass) = decide::odds(&row, &ids[i]).map_err(|e| refusal(500, e))?;
                answers[i] = if questions[i].labels[0] == "Yes" {
                    json!({"type": "predicate", "yes": shares[0], "label_mass": mass})
                } else {
                    let best = (0..shares.len()).fold(0, |b, k| if shares[k] > shares[b] { k } else { b });
                    json!({"type": "choice", "probabilities": shares, "best": best, "label_mass": mass})
                };
            }
            Ev::Done { .. } => open -= 1,
            Ev::Failed(message) => { left.store(true, Ordering::Relaxed); return Err(refusal(500, message)); }
            _ => {}
        }
    }
    left.store(true, Ordering::Relaxed);
    if open == 0 { let _ = respond(s, 200, &json!({"object": "decisions", "model": sh.name, "answers": answers, "usage": {"prompt_tokens": prompt}})); }
    Ok(())
}

/// Writes `n` replies as they come. An error means the client has left.
fn answer(s: &mut TcpStream, reply: &mut dyn Reply, stream: bool, n: usize, rx: &Receiver<(usize, Ev)>) -> std::io::Result<()> {
    if stream {
        s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
        s.write_all(reply.open().as_bytes())?;
    }
    let (mut looked, mut open) = (Instant::now(), n);
    while open > 0 {
        // a client that has left is noticed while its request waits, prefills or runs without streaming
        if looked.elapsed() > Duration::from_millis(20) {
            if gone(s) { return Err(ErrorKind::ConnectionAborted.into()); }
            looked = Instant::now();
        }
        let (i, ev) = match rx.recv_timeout(Duration::from_millis(20)) {
            Ok(ev) => ev,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => (0, Ev::Failed("the engine has stopped".into())),
        };
        if let Ev::Failed(message) = ev {
            let r = refusal(500, message);
            return if stream { s.write_all(reply.failed(&r).as_bytes()) } else { respond(s, 500, &reply.error(&r)) };
        }
        open -= usize::from(matches!(ev, Ev::Done { .. }));
        let text = reply.take(i, ev);
        if stream && !text.is_empty() { s.write_all(text.as_bytes())?; }
    }
    if stream { s.write_all(reply.close().as_bytes()) } else { respond(s, 200, &reply.body()) }
}

/// The replies of `/v1/completions` and `/v1/chat/completions`.
struct OpenAi { h: Head, chat: bool, choices: Vec<Choice>, cached: usize, completion: usize }

#[derive(Default)]
struct Choice {
    content: String,
    reasoning: String,
    calls: Vec<Value>,
    /// log probabilities that no chunk has brought yet; without a stream all of them
    logs: Vec<Log>,
    /// characters of the tokens that `logs` had so far
    offset: usize,
    finish: &'static str,
}

/// The log probabilities of a chat answer: `content` of `logprobs`, or `logprobs` of a text in the Responses API.
pub fn listed(logs: &[Log]) -> Vec<Value> {
    let one = |b: &[u8], p: f32| json!({"token": String::from_utf8_lossy(b), "logprob": p, "bytes": b});
    logs.iter().map(|l| {
        let mut v = one(&l.token, l.logprob);
        v["top_logprobs"] = l.top.iter().map(|(b, p)| one(b, *p)).collect();
        v
    }).collect()
}

impl OpenAi {
    fn new(h: Head, chat: bool) -> Self { Self { chat, choices: (0..h.n).map(|_| Choice::default()).collect(), cached: h.prompt, completion: 0, h } }

    fn whole(&self, object: &str, choices: Value) -> Value {
        json!({"id": format!("{}-{}", if self.chat { "chatcmpl" } else { "cmpl" }, self.h.id), "object": object, "created": self.h.created, "model": self.h.model, "choices": choices})
    }

    fn usage(&self) -> Value {
        json!({"prompt_tokens": self.h.prompt, "completion_tokens": self.completion, "total_tokens": self.h.prompt + self.completion, "prompt_tokens_details": {"cached_tokens": self.cached}})
    }

    fn chunk(&self, choices: Value, usage: Value) -> String {
        let mut v = self.whole(if self.chat { "chat.completion.chunk" } else { "text_completion" }, choices);
        if self.h.usage { v["usage"] = usage; }
        event(&v)
    }

    /// The log probabilities that wait at choice `i`, in the shape of this API.
    fn logs(&mut self, i: usize) -> Value {
        let c = &mut self.choices[i];
        if c.logs.is_empty() { return Value::Null; }
        let logs = std::mem::take(&mut c.logs);
        if self.chat { return json!({"content": listed(&logs), "refusal": null}); }
        let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
        let offsets: Vec<usize> = logs.iter().map(|l| { let at = c.offset; c.offset += text(&l.token).chars().count(); at }).collect();
        let tops: Vec<Value> = logs.iter().map(|l| Value::Object(l.top.iter().map(|(b, p)| (text(b), json!(p))).collect())).collect();
        json!({"tokens": logs.iter().map(|l| text(&l.token)).collect::<Vec<_>>(), "token_logprobs": logs.iter().map(|l| l.logprob).collect::<Vec<_>>(), "top_logprobs": tops, "text_offset": offsets})
    }

    /// A chunk for choice `i`: its delta in a chat, else its text.
    fn piece(&mut self, i: usize, delta: Value, text: &str, finish: Value) -> String {
        let logs = self.logs(i);
        let mut c = if self.chat { json!({"index": i, "delta": delta, "finish_reason": finish}) } else { json!({"index": i, "text": text, "logprobs": logs, "finish_reason": finish}) };
        if self.chat && self.h.logs { c["logprobs"] = logs; }
        self.chunk(json!([c]), Value::Null)
    }
}

impl Reply for OpenAi {
    fn open(&mut self) -> String {
        if !self.chat { return String::new(); }
        (0..self.h.n).map(|i| self.piece(i, json!({"role": "assistant"}), "", Value::Null)).collect()
    }

    fn take(&mut self, i: usize, ev: Ev) -> String {
        let c = &mut self.choices[i];
        match ev {
            Ev::Log(l) => c.logs.push(l),
            Ev::Text(part, text) if self.h.stream => {
                let delta = if part == Part::Thinking { json!({"reasoning_content": text}) } else { json!({"content": text}) };
                return self.piece(i, delta, &text, Value::Null);
            }
            Ev::Text(Part::Thinking, text) => c.reasoning += &text,
            Ev::Text(Part::Answer, text) => c.content += &text,
            Ev::Call(call) => {
                let k = c.calls.len();
                let id = if self.h.n > 1 { format!("call_{}_{i}_{k}", self.h.id) } else { format!("call_{}_{k}", self.h.id) };
                let mut call = json!({"id": id, "type": "function", "function": {"name": call.name, "arguments": written(&call.args)}});
                c.calls.push(call.clone());
                if self.h.stream {
                    call["index"] = json!(k);
                    return self.piece(i, json!({"tool_calls": [call]}), "", Value::Null);
                }
            }
            Ev::Done { finish, cached, completion, .. } => {
                c.finish = finish;
                // one of several replies read the prompt, and the others copied it from there
                self.cached = self.cached.min(cached);
                self.completion += completion;
                if self.h.stream { return self.piece(i, json!({}), "", json!(finish)); }
            }
            Ev::Failed(_) | Ev::Row(_) => {}
        }
        String::new()
    }

    fn close(&mut self) -> String {
        let usage = if self.h.usage { self.chunk(json!([]), self.usage()) } else { String::new() };
        usage + "data: [DONE]\n\n"
    }

    fn body(&mut self) -> Value {
        let choices: Vec<Value> = (0..self.h.n).map(|i| {
            let logs = self.logs(i);
            let c = &self.choices[i];
            if !self.chat { return json!({"index": i, "text": c.content, "logprobs": logs, "finish_reason": c.finish}); }
            let mut message = json!({"role": "assistant", "content": c.content});
            if !c.reasoning.is_empty() { message["reasoning_content"] = json!(c.reasoning); }
            if !c.calls.is_empty() {
                if c.content.is_empty() { message["content"] = Value::Null; }
                message["tool_calls"] = json!(c.calls);
            }
            let mut choice = json!({"index": i, "message": message, "finish_reason": c.finish});
            if self.h.logs { choice["logprobs"] = logs; }
            choice
        }).collect();
        let mut v = self.whole(if self.chat { "chat.completion" } else { "text_completion" }, json!(choices));
        v["usage"] = self.usage();
        v
    }
}

/// A value as JSON text, as the APIs want the arguments of a call.
pub fn written(v: &J) -> String {
    let mut s = String::new();
    v.dump(&mut s);
    s
}

/// The address to type on another machine. For "every address" it is the one the default route leaves from (connecting UDP sends nothing).
fn reached_at(at: SocketAddr) -> SocketAddr {
    if !at.ip().is_unspecified() { return at; }
    let away = if at.is_ipv4() { ("0.0.0.0:0", "192.0.2.1:9") } else { ("[::]:0", "[2001:db8::1]:9") };
    let ip = UdpSocket::bind(away.0).and_then(|s| { s.connect(away.1)?; s.local_addr() });
    ip.map_or(at, |a| SocketAddr::new(a.ip(), at.port()))
}

/// Set in the server that `--restart` runs as a child.
const CHILD: &str = "FERRIX_SERVE_CHILD";

/// Notes a death of the server at `now`; true: it is the third within a minute, so starting it again is no use.
pub fn too_often(died: &mut Vec<Instant>, now: Instant) -> bool {
    died.retain(|&t| now.duration_since(t) < Duration::from_secs(60));
    died.push(now);
    died.len() >= 3
}

/// `--restart`: the server runs as a child of this process, which holds nothing of the card, and is started again when it dies.
fn keep_up(a: &[String]) -> R {
    let mut died = Vec::new();
    loop {
        let mut child = Command::new(std::env::current_exe()?).args(a).env(CHILD, "1").stdin(Stdio::piped()).spawn()?;
        // held until the child is gone (`wait` would close it): the pipe closes with this process however it ends, and the child then stops
        let _pipe = child.stdin.take();
        let status = child.wait()?;
        if status.success() { return Ok(()); }
        if too_often(&mut died, Instant::now()) { return Err(format!("serve: the server died 3 times within a minute, the last time with {status}: not started again").into()); }
        eprintln!("ferrix: the server died ({status}): starting it again in 1 s");
        std::thread::sleep(Duration::from_secs(1));
    }
}

/// A request of a log: what came, and per reply how it ended.
pub struct Logged { pub id: u64, api: u8, ctx: usize, seed: Option<u64>, body: String, pub ends: Vec<(usize, String, Vec<u32>)> }

/// The requests of a `--request-log` file, in order. Ids start again with every server, so an end belongs to the last start of its id.
pub fn read_log(text: &str) -> Result<Vec<Logged>, String> {
    let mut all: Vec<Logged> = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let bad = |what: &str| format!("line {}: {what}", n + 1);
        let v: Value = serde_json::from_str(line).map_err(|e| bad(&e.to_string()))?;
        let number = |key: &str| v[key].as_u64().ok_or_else(|| bad(&format!("no number {key}")));
        if let Some(id) = v["start"].as_u64() {
            let body = v["body"].as_str().ok_or_else(|| bad("no body"))?.to_string();
            all.push(Logged { id, api: number("api")? as u8, ctx: number("ctx")? as usize, seed: v["seed"].as_u64(), body, ends: Vec::new() });
        } else {
            let id = number("end")?;
            let ids = v["ids"].as_array().ok_or_else(|| bad("no ids"))?.iter().filter_map(|t| t.as_u64().map(|t| t as u32)).collect();
            let r = all.iter_mut().rev().find(|r| r.id == id).ok_or_else(|| bad("an end without a start"))?;
            r.ends.push((number("choice")? as usize, v["finish"].as_str().unwrap_or("").to_string(), ids));
        }
    }
    Ok(all)
}

/// Whether the tokens of a replay are those of the log. A reply that was cut short must start the same.
pub fn replayed(finish: &str, was: &[u32], now: &[u32]) -> Result<(), usize> {
    let whole = matches!(finish, "stop" | "length" | "tool_calls");
    let same = was.iter().zip(now).take_while(|(a, b)| a == b).count();
    if same == was.len() && (!whole || same == now.len()) { Ok(()) } else { Err(same) }
}

/// `replay <model> <log> [--id N]`: runs the requests of a `--request-log` file again, one at a time, and compares the tokens.
pub fn replay(a: &[String]) -> R {
    const USE: &str = "replay <model> <log> [--id N]";
    let (dir, log) = (PathBuf::from(a.get(1).ok_or(USE)?), a.get(2).ok_or(USE)?);
    let only: Option<u64> = match &a[3..] {
        [] => None,
        [flag, n] if flag == "--id" => Some(n.parse().map_err(|_| USE)?),
        _ => return Err(USE.into()),
    };
    let mut requests = read_log(&std::fs::read_to_string(log)?)?;
    requests.retain(|r| only.is_none_or(|id| r.id == id));
    let ctx = requests.iter().map(|r| r.ctx).max().ok_or("replay: no such request in the log")?;
    let sh = Shared::new(Tok::load(&dir)?, String::new(), Vec::new(), usize::MAX, false, false);
    let mut e = Engine::load_slots(&dir, Some(ctx), None, 1)?;
    sh.knows(&e, chat::Template::load(&dir), 1);
    let mut differed = 0;
    for r in &requests {
        let api = [Api::Completions, Api::Chat, Api::Messages, Api::Responses].into_iter().find(|&a| a as u8 == r.api).ok_or("replay: unknown api in the log")?;
        let (tx, _rx) = channel();
        // the model name is not kept, so the request's own is taken
        let (jobs, _) = jobs(&sh, api, r.body.as_bytes(), tx, Default::default()).map_err(|m| format!("request {}: {}", r.id, m.message))?;
        for mut job in jobs {
            if let (Some(s), Some(seed)) = (&mut job.sampling, r.seed) { s.seed = seed.wrapping_add(job.choice as u64); }
            let (choice, now) = (job.choice, run_alone(&mut e, &sh, job)?);
            match r.ends.iter().find(|end| end.0 == choice) {
                None => println!("request {} reply {choice}: no recorded end (the server died); {} tokens now", r.id, now.len()),
                Some((_, finish, was)) => match replayed(finish, was, &now) {
                    Ok(()) => println!("request {} reply {choice}: the same {} tokens ({finish})", r.id, was.len()),
                    Err(at) => { differed += 1; println!("request {} reply {choice}: DIFFERS from token {at}: {} recorded ({finish}), {} now", r.id, was.len(), now.len()); }
                },
            }
        }
    }
    if differed > 0 { return Err(format!("replay: {differed} replies differ").into()); }
    Ok(())
}

/// One reply with the engine to itself: its tokens.
fn run_alone(e: &mut Engine, sh: &Shared, mut job: Job) -> R<Vec<u32>> {
    job.begin(&sh.stats);
    let prompt = std::mem::take(&mut job.ids);
    let (n, stops, sampling, rules) = (job.n.min(e.core.max_ctx.saturating_sub(prompt.len())), job.ends.clone(), job.sampling, job.rules.take());
    let mut sched: Sched<Job> = Sched::new(false);
    let slot = sched.free_slot(e, 1, &prompt).ok_or("no slot")?;
    sched.admit(slot, Request { job, prompt, n, stops, sampling, rules });
    let mut on_tok = |job: &mut Job, t: u32, known: Option<Known>| job.push(&sh.tk, &sh.stats, t, known);
    while sched.busy() > 0 {
        let mut done = sched.read(e, &mut on_tok, None);
        if done.is_empty() { done = sched.step(e, &mut on_tok, None); }
        if let Some((mut job, r)) = done.pop() {
            r?;
            return Ok(std::mem::take(&mut job.said));
        }
    }
    Err("replay: the request ended without an answer".into())
}

pub fn serve(a: &[String]) -> R {
    let dir = PathBuf::from(a.get(1).ok_or("serve <model> [--host ADDR] [--port N] [--slots N]")?);
    let (mut port, mut ctx, mut chunk, mut most, mut chats) = (PORT, None, None, QUEUE, None);
    let (mut host, mut idle) = ("127.0.0.1", None);
    let slots = crate::slots_pin(a)?;
    let (restart, stop_loops) = (a.iter().any(|x| x == "--restart"), a.iter().any(|x| x == "--stop-loops"));
    let pairs: Vec<&String> = a[2..].iter().filter(|x| *x != "--restart" && *x != "--stop-loops").collect();
    for pair in pairs.chunks(2) {
        let [flag, value] = pair else { return Err(format!("serve: {} needs a value", pair[0]).into()) };
        match flag.as_str() {
            "--host" => host = value,
            "--idle-unload" => idle = Some(Duration::from_secs(value.parse().ok().filter(|&n| n > 0).ok_or_else(|| format!("--idle-unload {value}: expected a whole number of seconds from 1"))?)),
            "--port" => port = value.parse().map_err(|_| format!("--port {value}: expected a port number"))?,
            "--queue" => most = value.parse().ok().filter(|&n| n > 0).ok_or_else(|| format!("--queue {value}: expected a whole number from 1"))?,
            "--ctx" => ctx = crate::ctx_pin(a)?,
            "--chunk" => chunk = crate::chunk_pin(a)?,
            "--chats" => chats = Some(PathBuf::from(value)),
            "--request-log" => {
                let file = std::fs::File::options().create(true).append(true).open(value).map_err(|e| format!("--request-log {value}: {e}"))?;
                let _ = REQUEST_LOG.set(Mutex::new(file));
            }
            "--slots" | "--expert-ram" | "--quantize" => {}
            _ => return Err(format!("serve takes --host, --restart, --stop-loops, --idle-unload, --request-log, --port, --queue, --chats, --ctx, --chunk, --slots, --expert-ram and --quantize, not {flag} (sampling settings come with each request)").into()),
        }
    }
    if restart {
        if std::env::var_os(CHILD).is_none() { return keep_up(a); }
        std::thread::spawn(|| { let _ = std::io::copy(&mut std::io::stdin().lock(), &mut std::io::sink()); std::process::exit(0); });
    }
    let keys: Vec<String> = std::env::var(KEYS).unwrap_or_default().split(',').map(|k| k.trim().to_string()).filter(|k| !k.is_empty()).collect();
    let tk = Tok::load(&dir)?;
    let template = chat::Template::load(&dir); // an unknown template refuses only chat requests
    let listener = TcpListener::bind((host, port)).map_err(|e| format!("--host {host} --port {port}: {e}"))?;
    let at = listener.local_addr()?;
    let open_to_others = !at.ip().is_loopback();
    if open_to_others && keys.is_empty() { return Err(format!("--host {host} lets other machines connect: set {KEYS} to a key that they must send").into()); }
    let name = std::fs::canonicalize(&dir)?.file_name().and_then(|n| n.to_str()).unwrap_or("model").to_string();
    let sh = Arc::new(Shared::new(tk, name, keys, most, open_to_others, stop_loops));
    // whoever asks while the model loads learns that it does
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
    let mut engines = Engine::load_copies(&dir, ctx, chunk, slots)?;
    if let Some(to) = &chats { for e in &mut engines { e.keep_chats(to, &dir)?; } }
    // shortcut: two copies stay loaded; unloading them needs both engine threads to agree
    if idle.is_some() && engines.len() > 1 { return Err("--idle-unload: not with a copy of the model on each card".into()); }
    if let [a, b] = &engines[..] { let _ = sh.queue.places.slots.set([a.slots(), b.slots()]); }
    let (second, mut e) = (engines.split_off(1).pop(), engines.remove(0));
    sh.knows(&e, template, slots);
    sh.stats.ready.store(true, Ordering::Relaxed);
    let each = if slots > 1 { format!(" for each of {slots} slots") } else { String::new() };
    let key = if sh.keys.is_empty() { "" } else { "; requests need a key" };
    eprintln!("ferrix: serving {} on http://{} ({} tokens of context{each}{key})", sh.name, reached_at(at), e.core.max_ctx);
    if open_to_others { eprintln!("ferrix: other machines can connect. This is plain HTTP, so the key and the text travel unencrypted: use a network you trust"); }
    if let Some(mut e) = second {
        let sh = sh.clone();
        std::thread::spawn(move || {
            // as with one engine, the server does not live on without it
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(&mut e, 1, &sh.tk, &sh.queue, &sh.stats, None, restart)));
            std::process::exit(101);
        });
    }
    let max_ctx = e.core.max_ctx;
    loop {
        work(&mut e, 0, &sh.tk, &sh.queue, &sh.stats, idle, restart);
        while e.to_shelve() { if let Err(m) = e.shelve() { eprintln!("ferrix: a chat could not be kept: {m}"); break; } }
        drop(e);
        eprintln!("ferrix: model unloaded: the next request loads it again");
        e = loop {
            sh.queue.wait();
            let at = Instant::now();
            // the same context as before, which `Loaded` and the checks of requests count on
            let loaded = Engine::load_copies(&dir, Some(max_ctx), chunk, slots).and_then(|mut all| {
                let mut e = all.remove(0);
                if let Some(to) = &chats { e.keep_chats(to, &dir)?; }
                Ok(e)
            });
            match loaded {
                Ok(e) => { eprintln!("ferrix: model loaded again in {:.1} s", at.elapsed().as_secs_f64()); break e; }
                Err(m) => {
                    let waiting = std::mem::take(&mut *sh.queue.lock());
                    for job in waiting { job.done(&sh.tk, &sh.stats, Err(format!("the model could not be loaded again: {m}"))); }
                }
            }
        };
        sh.queue.unload.store(false, Ordering::Relaxed);
    }
}
