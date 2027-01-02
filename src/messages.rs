//! The Messages API of Anthropic: a request becomes one of `/v1/chat/completions`, so that both have the same rules, and the reply is written as content blocks.
//! What changes nothing about the text of a reply (`metadata`, `cache_control`, ...) is taken and left aside, as its clients send it with every request.
use crate::chat::Part;
use crate::serve::{field, Ev, Head, Refusal, Reply};
use serde_json::{json, Map, Value};

/// Taken and left aside.
const ASIDE: [&str; 4] = ["metadata", "service_tier", "context_management", "cache_control"];

pub fn error_body(r: &Refusal) -> Value {
    let kind = match r.status { 401 => "authentication_error", 403 => "permission_error", 404 => "not_found_error", 413 => "request_too_large", 503 => "overloaded_error", 500.. => "api_error", _ => "invalid_request_error" };
    json!({"type": "error", "error": {"type": kind, "message": r.message}})
}

/// Text, or a list of text blocks, as one text.
fn text(name: &str, v: &Value) -> Result<String, Refusal> {
    match v {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(blocks) => {
            let list = blocks.iter().map(|b| b["text"].as_str().filter(|_| b["type"] == "text").ok_or_else(|| field(name, "only text blocks are supported here"))).collect::<Result<Vec<_>, _>>()?;
            // a line that some clients put in front, other for each request: with it no prompt would start like the one before
            Ok(list.into_iter().filter(|t| !t.starts_with("x-anthropic-billing-header")).collect::<Vec<_>>().join("\n"))
        }
        _ => Err(field(name, "expected text or a list of text blocks")),
    }
}

/// Texts and pictures as the content of a chat message: text alone is one text, with `between` between two blocks.
pub fn content(parts: Vec<Value>, between: &str) -> Value {
    let mut all: Vec<Value> = Vec::new();
    for p in parts {
        match (all.last_mut(), &p) {
            (Some(Value::String(had)), Value::String(t)) => *had = format!("{had}{between}{t}"),
            _ => all.push(p),
        }
    }
    match &all[..] {
        [] => json!(""),
        [Value::String(_)] => all.remove(0),
        _ => all.into_iter().map(|p| if p.is_string() { json!({"type": "text", "text": p}) } else { p }).collect(),
    }
}

fn picture(b: &Value) -> Result<Value, Refusal> {
    let (kind, data) = (b["source"]["media_type"].as_str(), b["source"]["data"].as_str());
    let (Some(kind), Some(data)) = (kind, data) else { return Err(field("messages", "the source of a picture must be {\"type\": \"base64\", \"media_type\", \"data\"}")) };
    Ok(json!({"type": "image_url", "image_url": {"url": format!("data:{kind};base64,{data}")}}))
}
/// What a tool gave back.
fn result(v: &Value) -> Result<Value, Refusal> {
    match v {
        Value::Array(blocks) if blocks.iter().any(|b| b["type"] == "image") => {
            Ok(content(blocks.iter().map(|b| if b["type"] == "image" { picture(b) } else { Ok(json!(text("messages", &json!([b]))?)) }).collect::<Result<_, _>>()?, "\n"))
        }
        v => Ok(json!(text("messages", v)?)),
    }
}

/// One message, as those of a chat request that say the same.
fn message(m: &Value, out: &mut Vec<Value>) -> Result<(), Refusal> {
    let bad = |what: String| field("messages", what);
    let role = m["role"].as_str().filter(|r| matches!(*r, "user" | "assistant" | "system")).ok_or_else(|| bad("role must be user, assistant or system".into()))?;
    let blocks = match &m["content"] {
        Value::Array(b) => b.as_slice(),
        Value::String(s) => { out.push(json!({"role": role, "content": s})); return Ok(()); }
        _ => return Err(bad("content must be text or a list of blocks".into())),
    };
    let (mut parts, mut thinking, mut calls) = (Vec::new(), Vec::new(), Vec::new());
    for b in blocks {
        match (b["type"].as_str().unwrap_or(""), role) {
            ("text", _) => parts.push(json!(b["text"].as_str().ok_or_else(|| bad("a text block needs text".into()))?)),
            ("image", "user") => parts.push(picture(b)?),
            ("thinking", "assistant") => thinking.push(b["thinking"].as_str().unwrap_or("")),
            ("redacted_thinking", "assistant") => {}
            ("tool_use", "assistant") => calls.push(json!({"id": b["id"], "type": "function", "function": {"name": b["name"], "arguments": b["input"].to_string()}})),
            ("tool_result", "user") => out.push(json!({"role": "tool", "tool_call_id": b["tool_use_id"], "content": result(&b["content"])?})),
            (kind, _) => return Err(bad(format!("a block of type {kind:?} is not supported in a message of role {role}"))),
        }
    }
    // the results of tools alone are no message of the user
    if parts.is_empty() && role == "user" { return Ok(()); }
    let mut one = json!({"role": role, "content": content(parts, "\n")});
    if !thinking.is_empty() { one["reasoning_content"] = json!(thinking.join("\n")); }
    if !calls.is_empty() { one["tool_calls"] = json!(calls); }
    out.push(one);
    Ok(())
}

/// The same request for `/v1/chat/completions`.
pub fn to_chat(mut f: Map<String, Value>) -> Result<Value, Refusal> {
    f.retain(|_, v| !v.is_null());
    for name in ASIDE { f.remove(name); }
    let mut out = Map::new();
    for name in ["model", "stream", "temperature", "top_p", "top_k", "max_tokens"] { if let Some(v) = f.remove(name) { out.insert(name.into(), v); } }
    let mut messages = Vec::new();
    if let Some(s) = f.remove("system") {
        let s = text("system", &s)?;
        if !s.is_empty() { messages.push(json!({"role": "system", "content": s})); }
    }
    let Some(Value::Array(list)) = f.remove("messages") else { return Err(field("messages", "a list is required")) };
    for m in &list { message(m, &mut messages)?; }
    out.insert("messages".into(), json!(messages));
    if let Some(s) = f.remove("stop_sequences") { out.insert("stop".into(), s); }
    if let Some(t) = f.remove("tools").filter(|t| t.as_array().is_none_or(|a| !a.is_empty())) {
        let list = t.as_array().ok_or_else(|| field("tools", "expected a list"))?;
        let one = |t: &Value| -> Result<Value, Refusal> {
            if t.get("type").is_some_and(|k| k != "custom") { return Err(field("tools", format!("{}: only tools with an input_schema that the client runs", t["type"]))); }
            let mut g = json!({"name": t["name"], "parameters": t["input_schema"]});
            if let Some(d) = t.get("description") { g["description"] = d.clone(); }
            Ok(json!({"type": "function", "function": g}))
        };
        out.insert("tools".into(), Value::Array(list.iter().map(one).collect::<Result<_, _>>()?));
    }
    if let Some(c) = f.remove("tool_choice") {
        let choice = match c["type"].as_str() {
            Some("auto") => json!("auto"),
            Some("none") => json!("none"),
            Some("any") => json!("required"),
            Some("tool") => json!({"type": "function", "function": {"name": c["name"]}}),
            _ => return Err(field("tool_choice", "type must be auto, any, tool or none")),
        };
        out.insert("tool_choice".into(), choice);
        if c["disable_parallel_tool_use"] == true { out.insert("parallel_tool_calls".into(), json!(false)); }
    }
    let thinking = f.remove("thinking").unwrap_or(json!({"type": "disabled"}));
    let think = match thinking["type"].as_str() {
        Some("enabled" | "adaptive") => true,
        Some("disabled") => false,
        _ => return Err(field("thinking", "type must be enabled, adaptive or disabled")),
    };
    out.insert("enable_thinking".into(), json!(think));
    if let Some(n) = thinking.get("budget_tokens").filter(|_| think) { out.insert("thinking_token_budget".into(), n.clone()); }
    if let Some(Value::Object(mut o)) = f.remove("output_config") {
        o.remove("effort"); // how hard to think has no counterpart here
        match o.remove("format") {
            None | Some(Value::Null) => {}
            Some(x) if x["type"] == "json_schema" => { out.insert("response_format".into(), json!({"type": "json_schema", "json_schema": {"name": "answer", "schema": x["schema"]}})); }
            Some(_) => return Err(field("output_config", "format must be of type json_schema")),
        }
        if let Some(k) = o.keys().next() { return Err(field("output_config", format!("{k} is not supported"))); }
    }
    if let Some(k) = f.keys().next() { return Err(field(k, "not supported by this server")); }
    Ok(Value::Object(out))
}

/// An event with its name.
pub fn named(name: &str, mut data: Value) -> String {
    data["type"] = json!(name);
    format!("event: {name}\n{}", crate::serve::event(&data))
}

/// A reply as content blocks: thinking, text and calls, each closed before the next one begins.
pub struct Message { h: Head, blocks: Vec<Value>, open: bool, stop: (&'static str, Option<String>), cached: usize, output: usize }

impl Message {
    pub fn new(h: Head) -> Self { Self { h, blocks: Vec::new(), open: false, stop: ("end_turn", None), cached: 0, output: 0 } }

    /// Here the tokens of a prompt that were read before are counted by themselves.
    fn usage(&self) -> Value {
        json!({"input_tokens": self.h.prompt - self.cached, "cache_read_input_tokens": self.cached, "cache_creation_input_tokens": 0, "output_tokens": self.output})
    }

    fn whole(&self) -> Value {
        json!({"id": format!("msg_{}", self.h.id), "type": "message", "role": "assistant", "model": self.h.model, "content": self.blocks, "stop_reason": null, "stop_sequence": null, "usage": self.usage()})
    }

    fn end_block(&mut self) -> String {
        if !std::mem::take(&mut self.open) { return String::new(); }
        let i = self.blocks.len() - 1;
        let signed = if self.blocks[i]["type"] == "thinking" { named("content_block_delta", json!({"index": i, "delta": {"type": "signature_delta", "signature": ""}})) } else { String::new() };
        signed + &named("content_block_stop", json!({"index": i}))
    }

    /// Adds `text` under `key` to a block of type `kind`, the open one or a new one.
    fn grow(&mut self, kind: &str, key: &str, delta: &str, text: &str) -> String {
        let mut out = String::new();
        if !self.open || self.blocks.last().is_none_or(|b| b["type"] != kind) {
            out += &self.end_block();
            let mut b = json!({"type": kind, key: ""});
            if kind == "thinking" { b["signature"] = json!(""); }
            out += &named("content_block_start", json!({"index": self.blocks.len(), "content_block": b}));
            self.blocks.push(b);
            self.open = true;
        }
        let i = self.blocks.len() - 1;
        if let Some(Value::String(s)) = self.blocks[i].get_mut(key) { s.push_str(text); }
        out + &named("content_block_delta", json!({"index": i, "delta": {"type": delta, key: text}}))
    }
}

impl Reply for Message {
    fn open(&mut self) -> String { named("message_start", json!({"message": self.whole()})) + &named("ping", json!({})) }

    fn take(&mut self, _: usize, ev: Ev) -> String {
        match ev {
            Ev::Text(Part::Thinking, t) => self.grow("thinking", "thinking", "thinking_delta", &t),
            Ev::Text(Part::Answer, t) => self.grow("text", "text", "text_delta", &t),
            Ev::Call(c) => {
                let (i, args) = (self.blocks.len(), crate::serve::written(&c.args));
                let mut out = self.end_block();
                let mut b = json!({"type": "tool_use", "id": format!("toolu_{}_{i}", self.h.id), "name": c.name, "input": {}});
                out += &named("content_block_start", json!({"index": i, "content_block": b}));
                out += &named("content_block_delta", json!({"index": i, "delta": {"type": "input_json_delta", "partial_json": args}}));
                b["input"] = serde_json::from_str(&args).unwrap_or(json!({}));
                self.blocks.push(b);
                self.open = true;
                out + &self.end_block()
            }
            Ev::Done { finish, cached, completion, stop, .. } => {
                (self.cached, self.output) = (cached, completion);
                self.stop = match (finish, stop) { ("tool_calls", _) => ("tool_use", None), ("length", _) => ("max_tokens", None), (_, Some(s)) => ("stop_sequence", Some(s)), _ => ("end_turn", None) };
                self.end_block()
            }
            Ev::Log(_) | Ev::Failed(_) | Ev::Row(_) => String::new(),
        }
    }

    fn close(&mut self) -> String {
        named("message_delta", json!({"delta": {"stop_reason": self.stop.0, "stop_sequence": self.stop.1}, "usage": self.usage()})) + &named("message_stop", json!({}))
    }

    fn body(&mut self) -> Value {
        let mut v = self.whole();
        (v["stop_reason"], v["stop_sequence"]) = (json!(self.stop.0), json!(self.stop.1));
        v
    }

    fn error(&self, r: &Refusal) -> Value { error_body(r) }
    fn failed(&mut self, r: &Refusal) -> String { named("error", error_body(r)) }
}
