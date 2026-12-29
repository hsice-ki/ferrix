//! The Responses API of OpenAI: a request becomes one of `/v1/chat/completions`, so that both have the same rules, and the reply is written as output items. The
//! server keeps nothing: a client sends the items so far with every request, as it does with `store` false.
use crate::chat::Part;
use crate::messages::{content, named};
use crate::serve::{field, listed, Ev, Head, Log, Refusal, Reply};
use serde_json::{json, Map, Value};

/// Taken and left aside: they change nothing about the text of a reply.
const ASIDE: [&str; 8] = ["metadata", "store", "user", "safety_identifier", "prompt_cache_key", "prompt_cache_retention", "service_tier", "client_metadata"];

/// The text of an item's `content` or `output`: text, or a list of parts with text.
fn text(v: &Value) -> Result<String, Refusal> {
    match v {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => parts.iter().map(|p| p["text"].as_str().ok_or_else(|| field("input", format!("a part of type {} is not supported, only text", p["type"])))).collect(),
        _ => Err(field("input", "expected text or a list of parts")),
    }
}

/// The same with pictures.
fn parts(v: &Value) -> Result<Value, Refusal> {
    let Value::Array(all) = v else { return Ok(json!(text(v)?)) };
    let one = |p: &Value| match (p["type"].as_str(), p["image_url"].as_str()) {
        (Some("input_image"), Some(url)) => Ok(json!({"type": "image_url", "image_url": {"url": url, "detail": p["detail"]}})),
        (Some("input_image"), None) => Err(field("input", "a picture must have its data in image_url")),
        _ => Ok(json!(text(&json!([p]))?)),
    };
    Ok(content(all.iter().map(one).collect::<Result<_, _>>()?, ""))
}

/// The items of `input` as messages. What the assistant did in one turn, thinking, text and calls, is one message.
fn messages(items: &[Value], out: &mut Vec<Value>) -> Result<(), Refusal> {
    /// The assistant's turn that is still open for `key`, or a new one.
    fn turn<'a>(out: &'a mut Vec<Value>, key: &str) -> &'a mut Value {
        let open = out.last().is_some_and(|m| m["role"] == "assistant" && (key == "tool_calls" || m.get(key).is_none() && m.get("tool_calls").is_none()));
        if !open { out.push(json!({"role": "assistant"})); }
        let at = out.len() - 1;
        &mut out[at]
    }
    for item in items {
        match (item["type"].as_str().unwrap_or("message"), item["role"].as_str()) {
            ("message", Some("assistant")) => turn(out, "content")["content"] = json!(text(&item["content"])?),
            // the template has one place for what the developer says: in front
            ("message", Some("system" | "developer")) => match out.first_mut().filter(|m| m["role"] == "system") {
                Some(first) => { let all = format!("{}\n\n{}", first["content"].as_str().unwrap_or(""), text(&item["content"])?); first["content"] = json!(all); }
                None => out.insert(0, json!({"role": "system", "content": text(&item["content"])?})),
            },
            ("message", Some("user")) => out.push(json!({"role": "user", "content": parts(&item["content"])?})),
            ("reasoning", _) => {
                let said = [text(&item["content"])?, text(&item["summary"])?].into_iter().find(|t| !t.is_empty()).unwrap_or_default();
                if !said.is_empty() { turn(out, "reasoning_content")["reasoning_content"] = json!(said); }
            }
            ("function_call", _) => {
                let call = json!({"id": item["call_id"], "type": "function", "function": {"name": item["name"], "arguments": item["arguments"]}});
                match &mut turn(out, "tool_calls")["tool_calls"] { Value::Array(a) => a.push(call), none => *none = json!([call]) }
            }
            ("function_call_output", _) => out.push(json!({"role": "tool", "tool_call_id": item["call_id"], "content": parts(&item["output"])?})),
            (kind, role) => return Err(field("input", format!("an item of type {kind:?} and role {role:?} is not supported"))),
        }
    }
    Ok(())
}

/// The same request for `/v1/chat/completions`.
pub fn to_chat(mut f: Map<String, Value>) -> Result<Value, Refusal> {
    f.retain(|_, v| !v.is_null());
    for name in ASIDE { f.remove(name); }
    // only the values that this server has
    for (name, only) in [("background", json!(false)), ("truncation", json!("disabled"))] {
        if f.remove(name).is_some_and(|v| v != only) { return Err(field(name, format!("only {only} is supported"))); }
    }
    let mut out = Map::new();
    for name in ["model", "stream", "temperature", "top_p", "parallel_tool_calls", "priority"] { if let Some(v) = f.remove(name) { out.insert(name.into(), v); } }
    if let Some(n) = f.remove("max_output_tokens") { out.insert("max_tokens".into(), n); }
    let mut list = Vec::new();
    if let Some(s) = f.remove("instructions") { list.push(json!({"role": "system", "content": s})); }
    match f.remove("input") {
        Some(Value::String(s)) => list.push(json!({"role": "user", "content": s})),
        Some(Value::Array(items)) => messages(&items, &mut list)?,
        _ => return Err(field("input", "text or a list of items is required")),
    }
    out.insert("messages".into(), json!(list));
    if let Some(t) = f.remove("tools").filter(|t| t.as_array().is_none_or(|a| !a.is_empty())) {
        let one = |t: &Value| -> Result<Value, Refusal> {
            if t["type"] != "function" { return Err(field("tools", format!("{}: only functions that the client runs", t["type"]))); }
            let mut g = json!({"name": t["name"], "parameters": t.get("parameters").unwrap_or(&json!({}))});
            if let Some(d) = t.get("description").filter(|d| !d.is_null()) { g["description"] = d.clone(); }
            Ok(json!({"type": "function", "function": g}))
        };
        out.insert("tools".into(), Value::Array(t.as_array().ok_or_else(|| field("tools", "expected a list"))?.iter().map(one).collect::<Result<_, _>>()?));
    }
    if let Some(c) = f.remove("tool_choice") {
        out.insert("tool_choice".into(), if c["type"] == "function" { json!({"type": "function", "function": {"name": c["name"]}}) } else { c });
    }
    if let Some(r) = f.remove("reasoning") && let Some(effort) = r["effort"].as_str() { out.insert("enable_thinking".into(), json!(!matches!(effort, "none" | "minimal"))); }
    if let Some(Value::Object(mut t)) = f.remove("text") {
        t.remove("verbosity");
        if let Some(x) = t.remove("format") {
            out.insert("response_format".into(), if x["type"] == "json_schema" { json!({"type": "json_schema", "json_schema": {"name": x["name"], "schema": x["schema"]}}) } else { x });
        }
        if let Some(k) = t.keys().next() { return Err(field("text", format!("{k} is not supported"))); }
    }
    let wanted = f.remove("include").and_then(|v| v.as_array().cloned()).unwrap_or_default();
    let top = f.remove("top_logprobs");
    if top.is_some() || wanted.iter().any(|w| w == "message.output_text.logprobs") {
        out.insert("logprobs".into(), json!(true));
        out.insert("top_logprobs".into(), top.unwrap_or(json!(0)));
    }
    if f.contains_key("previous_response_id") || f.contains_key("conversation") {
        return Err(field(if f.contains_key("conversation") { "conversation" } else { "previous_response_id" }, "this server keeps no responses: send the items so far in input"));
    }
    if let Some(k) = f.keys().next() { return Err(field(k, "not supported by this server")); }
    Ok(Value::Object(out))
}

/// A reply as output items: reasoning, a message, calls, each done before the next one begins.
pub struct Response { h: Head, asked: Value, items: Vec<Value>, open: bool, logs: Vec<Log>, status: &'static str, output: usize, thinking: usize, sent: usize }

impl Response {
    pub fn new(h: Head, body: &[u8]) -> Self {
        Self { h, asked: serde_json::from_slice(body).unwrap_or(Value::Null), items: Vec::new(), open: false, logs: Vec::new(), status: "in_progress", output: 0, thinking: 0, sent: 0 }
    }

    fn whole(&self) -> Value {
        let asked = |name: &str, or: Value| self.asked.get(name).filter(|v| !v.is_null()).cloned().unwrap_or(or);
        let over = self.status != "in_progress";
        json!({
            "id": format!("resp_{}", self.h.id), "object": "response", "created_at": self.h.created, "status": self.status, "model": self.h.model, "output": self.items,
            "error": null, "incomplete_details": if self.status == "incomplete" { json!({"reason": "max_output_tokens"}) } else { Value::Null },
            "instructions": asked("instructions", Value::Null), "max_output_tokens": asked("max_output_tokens", Value::Null), "metadata": asked("metadata", json!({})),
            "parallel_tool_calls": asked("parallel_tool_calls", json!(true)), "previous_response_id": null, "reasoning": asked("reasoning", json!({"effort": null, "summary": null})), "store": false,
            "temperature": asked("temperature", json!(1.0)), "top_p": asked("top_p", json!(1.0)), "text": asked("text", json!({"format": {"type": "text"}})),
            "tool_choice": asked("tool_choice", json!("auto")), "tools": asked("tools", json!([])), "truncation": "disabled",
            "usage": if over { json!({"input_tokens": self.h.prompt, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": self.output, "output_tokens_details": {"reasoning_tokens": self.thinking}, "total_tokens": self.h.prompt + self.output}) } else { Value::Null },
        })
    }

    fn event(&mut self, name: &str, mut data: Value) -> String {
        data["sequence_number"] = json!(self.sent);
        self.sent += 1;
        named(name, data)
    }

    /// About the last item, and with `part` about its content.
    fn about(&self, part: bool, more: Value) -> Value {
        let at = self.items.len() - 1;
        let mut v = json!({"output_index": at, "item_id": self.items[at]["id"]});
        if part { v["content_index"] = json!(0); }
        if let (Value::Object(v), Value::Object(more)) = (&mut v, more) { v.extend(more); }
        v
    }

    fn begin(&mut self, item: Value) -> String {
        let done = self.end_item();
        self.items.push(item.clone());
        self.open = true;
        done + &self.event("response.output_item.added", json!({"output_index": self.items.len() - 1, "item": item}))
    }

    /// The names of the events about the text of the last item, and the text.
    fn said(&self) -> (&'static str, String) {
        let item = &self.items[self.items.len() - 1];
        (if item["type"] == "reasoning" { "response.reasoning_text" } else { "response.output_text" }, item["content"][0]["text"].as_str().unwrap_or("").to_string())
    }

    fn end_item(&mut self) -> String {
        if !std::mem::take(&mut self.open) { return String::new(); }
        let (at, mut out) = (self.items.len() - 1, String::new());
        if self.items[at]["type"] != "function_call" {
            if self.items[at]["type"] == "message" {
                let logs = listed(&std::mem::take(&mut self.logs));
                if let Value::Array(all) = &mut self.items[at]["content"][0]["logprobs"] { all.extend(logs); }
            }
            let (kind, text) = self.said();
            let part = self.items[at]["content"][0].clone();
            let done = self.about(true, if kind == "response.output_text" { json!({"text": text, "logprobs": part["logprobs"]}) } else { json!({"text": text}) });
            out += &self.event(&format!("{kind}.done"), done);
            let done = self.about(true, json!({"part": part}));
            out += &self.event("response.content_part.done", done);
        }
        if self.items[at].get("status").is_some() { self.items[at]["status"] = json!("completed"); }
        let item = self.items[at].clone();
        out + &self.event("response.output_item.done", json!({"output_index": at, "item": item}))
    }

    fn grow(&mut self, part: Part, text: &str) -> String {
        let (kind, id) = if part == Part::Thinking { ("reasoning", "rs") } else { ("message", "msg") };
        let mut out = String::new();
        if !self.open || self.items.last().is_none_or(|i| i["type"] != kind) {
            let id = format!("{id}_{}_{}", self.h.id, self.items.len());
            let (item, empty) = if part == Part::Thinking { (json!({"id": id, "type": kind, "summary": [], "content": []}), json!({"type": "reasoning_text", "text": ""})) }
                else { (json!({"id": id, "type": kind, "status": "in_progress", "role": "assistant", "content": []}), json!({"type": "output_text", "text": "", "annotations": [], "logprobs": []})) };
            out += &self.begin(item);
            let added = self.about(true, json!({"part": empty}));
            out += &self.event("response.content_part.added", added);
            let at = self.items.len() - 1;
            self.items[at]["content"] = json!([empty]);
        }
        let at = self.items.len() - 1;
        let logs = if part == Part::Answer { listed(&std::mem::take(&mut self.logs)) } else { Vec::new() };
        let inner = &mut self.items[at]["content"][0];
        if let Value::Array(all) = &mut inner["logprobs"] { all.extend(logs.iter().cloned()); }
        if let Value::String(s) = &mut inner["text"] { s.push_str(text); }
        let (name, _) = self.said();
        let delta = self.about(true, if part == Part::Answer { json!({"delta": text, "logprobs": logs}) } else { json!({"delta": text}) });
        out + &self.event(&format!("{name}.delta"), delta)
    }
}

impl Reply for Response {
    fn open(&mut self) -> String {
        let r = self.whole();
        self.event("response.created", json!({"response": r})) + &self.event("response.in_progress", json!({"response": r}))
    }

    fn take(&mut self, _: usize, ev: Ev) -> String {
        match ev {
            Ev::Log(l) => { self.logs.push(l); String::new() }
            Ev::Text(part, text) => self.grow(part, &text),
            Ev::Call(c) => {
                let (at, args) = (self.items.len(), crate::serve::written(&c.args));
                let mut out = self.begin(json!({"id": format!("fc_{}_{at}", self.h.id), "type": "function_call", "status": "in_progress", "call_id": format!("call_{}_{at}", self.h.id), "name": c.name, "arguments": ""}));
                let at = self.items.len() - 1;
                self.items[at]["arguments"] = json!(args);
                let (delta, done) = (self.about(false, json!({"delta": args})), self.about(false, json!({"arguments": args})));
                out += &self.event("response.function_call_arguments.delta", delta);
                out += &self.event("response.function_call_arguments.done", done);
                out + &self.end_item()
            }
            Ev::Done { finish, completion, thinking, .. } => {
                (self.output, self.thinking) = (completion, thinking);
                let out = self.end_item();
                self.status = if finish == "length" { "incomplete" } else { "completed" };
                if let Some(i) = self.items.last_mut().filter(|i| finish == "length" && i.get("status").is_some()) { i["status"] = json!("incomplete"); }
                out
            }
            Ev::Failed(_) => String::new(),
        }
    }

    fn close(&mut self) -> String {
        let r = self.whole();
        self.event(if self.status == "incomplete" { "response.incomplete" } else { "response.completed" }, json!({"response": r}))
    }

    fn body(&mut self) -> Value { self.whole() }

    fn failed(&mut self, r: &Refusal) -> String {
        self.status = "failed";
        let mut v = self.whole();
        v["error"] = json!({"code": "server_error", "message": r.message});
        self.event("response.failed", json!({"response": v}))
    }
}
