//! Chat: the chat templates of Qwen3.5 and Qwen4, and what one conversation holds. Nothing here prints or reads a command line.
//!
//! The template is ported by hand from the model's `chat_template.jinja` (for a GGUF file, `tokenizer.chat_template` of its metadata). A model whose template text differs is refused, so an edit
//! upstream cannot silently change the prompt. As with Hugging Face `apply_chat_template`, message text is tokenized as it is: a marker
//! such as `<|im_end|>` typed inside a message becomes that special token.
use crate::{json::J, weights::Weights};
use std::path::Path;

/// FNV-1a 64 of each ported template, whether it thinks when the request does not say (0.8B and 2B: no; 4B and 35B-A3B: yes), and whether it leaves out arguments
/// that are not an object (the templates in the GGUF files of the 2B and the 35B-A3B ask `is mapping`; the others fail on them).
const PORTED: [(u64, bool, bool); 4] =
    [(0x407bbcdeb62737b7, false, false), (0xf07c510f47fbaca0, true, false), (0xec78de75eacfb478, false, true), (0x6092d7fdd32bf5d5, true, true)];
/// The same hash of the template of Qwen4 35B-A3B, which thinks when the request does not say. `render4` writes it.
const PORTED4: u64 = 0xae90f9368635a80a;

const TOOLS_HEAD: &str = "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>";
const TOOLS_TAIL: &str = "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

/// Python `str.strip()`: it also counts the four separator controls as blank.
fn strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c))
}

pub fn message(role: &str, content: &str) -> J {
    J::Obj(vec![("role".into(), J::Str(role.into())), ("content".into(), J::Str(content.into()))])
}

/// A message of the user with `pictures` pictures in front of its text.
pub fn message_with(pictures: usize, text: &str) -> J {
    let part = |kind: &str, more: Option<(String, J)>| J::Obj([("type".into(), J::Str(kind.into()))].into_iter().chain(more).collect());
    let parts = (0..pictures).map(|_| part("image_url", None)).chain([part("text", Some(("text".into(), J::Str(text.into()))))]).collect();
    J::Obj(vec![("role".into(), J::Str("user".into())), ("content".into(), J::Arr(parts))])
}

/// What the templates write for a picture; `picture::put_in` puts its tokens in the place of the middle one.
const PICTURE: &str = "<|vision_start|><|image_pad|><|vision_end|>";
/// Whether a part of a message is a picture.
fn is_picture(p: &J) -> bool { matches!(p.get("type").and_then(J::str), Some("image" | "image_url")) || p.get("image").is_some() || p.get("image_url").is_some() }

pub fn has_picture(m: &J) -> bool { matches!(m.get("content"), Some(J::Arr(parts)) if parts.iter().any(is_picture)) }

/// The text of a message's `content`: a string, a list of texts and pictures, or nothing.
fn text_of(m: &J) -> Result<String, String> {
    match m.get("content") {
        None | Some(J::Null) => Ok(String::new()),
        Some(J::Str(s)) => Ok(s.clone()),
        Some(J::Arr(parts)) => {
            let mut s = String::new();
            for p in parts {
                if p.get("video").is_some() || p.get("type").and_then(J::str) == Some("video") { return Err("video is not supported".into()); }
                if is_picture(p) {
                    if m.get("role").and_then(J::str) == Some("system") { return Err("System message cannot contain images.".into()); }
                    s += PICTURE;
                    continue;
                }
                s += p.get("text").and_then(J::str).ok_or("Unexpected item type in content.")?;
            }
            Ok(s)
        }
        Some(_) => Err("Unexpected content type.".into()),
    }
}

/// How the turns of the assistant look that a model has learned from: what ends the thinking, what follows it in front of the answer, and what is between two calls.
pub struct Shape { pub close: &'static str, pub lead: &'static str, pub between: &'static str }

#[derive(Debug)]
pub struct Template {
    pub thinks_by_default: bool,
    /// tool call arguments that are not an object are left out, not refused
    pub skips_other_arguments: bool,
    pub qwen4: bool,
}

impl Template {
    /// The template Hugging Face would use (`chat_template.jinja`, else `tokenizer_config.json`; a GGUF file holds its own), if it is one of the ported ones.
    pub fn load(dir: &Path) -> Result<Self, String> {
        if dir.is_file() {
            let meta = Weights::open(dir).map_err(|e| e.to_string())?.meta;
            let text = meta.as_ref().and_then(|m| m.get("tokenizer.chat_template")).and_then(|t| t.as_str()).ok_or("this model has no chat template")?;
            return Self::ported(text);
        }
        let file = dir.join("chat_template.jinja");
        let text = match std::fs::read_to_string(&file) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let cfg = std::fs::read_to_string(dir.join("tokenizer_config.json")).map_err(|e| format!("tokenizer_config.json: {e}"))?;
                J::parse(&cfg)?.get("chat_template").and_then(J::str).ok_or("this model has no chat template")?.to_string()
            }
            Err(e) => return Err(format!("chat_template.jinja: {e}")),
        };
        Self::ported(&text)
    }

    /// What stands between the parts of a reply.
    pub fn shape(&self) -> Shape {
        if self.qwen4 { Shape { close: "</think>", lead: "", between: "" } } else { Shape { close: "\n</think>", lead: "\n\n", between: "\n" } }
    }

    fn ported(text: &str) -> Result<Self, String> {
        let hash = fnv1a(text.as_bytes());
        if hash == PORTED4 { return Ok(Self { thinks_by_default: true, skips_other_arguments: false, qwen4: true }); }
        let ported = PORTED.iter().find(|p| p.0 == hash).ok_or_else(|| format!("this model's chat template (hash {hash:016x}) differs from the ones Ferrix has ported (Qwen3.5 0.8B, 2B, 4B, 35B-A3B and Qwen4 35B-A3B), so chat is refused; `generate --prompt` still takes raw text"))?;
        Ok(Self { thinks_by_default: ported.1, skips_other_arguments: ported.2, qwen4: false })
    }

    /// The prompt for the assistant's next turn (`add_generation_prompt`). `think`: None takes the model's default.
    pub fn render(&self, messages: &[J], tools: &[J], think: Option<bool>) -> Result<String, String> {
        let role = |m: &J| m.get("role").and_then(J::str).unwrap_or("").to_string();
        let first = messages.first().ok_or("No messages provided.")?;
        if self.qwen4 { return render4(messages, tools, think.unwrap_or(self.thinks_by_default)); }
        let mut s = String::new();
        if !tools.is_empty() {
            s += TOOLS_HEAD;
            for t in tools {
                s.push('\n');
                t.dump(&mut s);
            }
            s += TOOLS_TAIL;
            if role(first) == "system" {
                let c = text_of(first)?;
                if !strip(&c).is_empty() { s = s + "\n\n" + strip(&c); }
            }
            s += "<|im_end|>\n";
        } else if role(first) == "system" {
            s = s + "<|im_start|>system\n" + strip(&text_of(first)?) + "<|im_end|>\n";
        }
        // the last user turn that is not a tool response: assistant turns after it keep their thinking
        let mut last_query = None;
        for (i, m) in messages.iter().enumerate().rev() {
            if role(m) != "user" { continue; }
            let c = text_of(m)?;
            let c = strip(&c);
            if !(c.starts_with("<tool_response>") && c.ends_with("</tool_response>")) {
                last_query = Some(i);
                break;
            }
        }
        let last_query = last_query.ok_or("No user query found in messages.")?;
        for (i, m) in messages.iter().enumerate() {
            let text = text_of(m)?;
            let mut content = strip(&text);
            match role(m).as_str() {
                "system" if i > 0 => return Err("System message must be at the beginning.".into()),
                "system" => {}
                "user" => s = s + "<|im_start|>user\n" + content + "<|im_end|>\n",
                "assistant" => {
                    let reasoning = match m.get("reasoning_content") {
                        Some(J::Str(r)) => r.as_str(),
                        _ => match content.split_once("</think>") {
                            Some((head, _)) => {
                                let head = head.trim_end_matches('\n');
                                content = content.rsplit("</think>").next().unwrap_or("").trim_start_matches('\n');
                                head.rsplit("<think>").next().unwrap_or("").trim_start_matches('\n')
                            }
                            None => "",
                        },
                    };
                    s += "<|im_start|>assistant\n";
                    if i > last_query { s = s + "<think>\n" + strip(reasoning) + "\n</think>\n\n"; }
                    s += content;
                    tool_calls(m, !strip(content).is_empty(), self.skips_other_arguments, &mut s)?;
                    s += "<|im_end|>\n";
                }
                "tool" => {
                    if i > 0 && role(&messages[i - 1]) != "tool" { s += "<|im_start|>user"; }
                    s = s + "\n<tool_response>\n" + content + "\n</tool_response>";
                    if messages.get(i + 1).is_none_or(|n| role(n) != "tool") { s += "<|im_end|>\n"; }
                }
                _ => return Err("Unexpected message role.".into()),
            }
        }
        s += "<|im_start|>assistant\n";
        s += if think.unwrap_or(self.thinks_by_default) { "<think>\n" } else { "<think>\n\n</think>\n\n" };
        Ok(s)
    }
}

fn tool_calls(m: &J, after_text: bool, skips_other_arguments: bool, s: &mut String) -> Result<(), String> {
    for (i, call) in calls_of(m)?.iter().enumerate() {
        let (name, args) = call_parts(call)?;
        if i > 0 { s.push('\n'); } else if after_text { s.push_str("\n\n"); }
        *s = std::mem::take(s) + "<tool_call>\n<function=" + name + ">\n";
        match args {
            None => {}
            Some(J::Obj(args)) => {
                for (k, v) in args {
                    *s = std::mem::take(s) + "<parameter=" + k + ">\n" + &v.to_text() + "\n</parameter>\n";
                }
            }
            Some(_) if skips_other_arguments => {}
            Some(_) => return Err(NOT_AN_OBJECT.into()),
        }
        *s += "</function>\n</tool_call>";
    }
    Ok(())
}

const TOOLS4_HEAD: &str = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOLS4_TAIL: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

fn json(v: &J) -> String {
    let mut s = String::new();
    v.dump(&mut s);
    s
}

/// `render_content` and `render_reasoning` of the Qwen4 template: text, a list of texts, or any other value as JSON.
fn text4(v: Option<&J>) -> Result<String, String> {
    Ok(match v {
        None | Some(J::Null) => String::new(),
        Some(J::Str(s)) => s.clone(),
        Some(J::Arr(parts)) => {
            let mut s = String::new();
            for p in parts {
                match (p, p.get("type").and_then(J::str)) {
                    (J::Str(t), _) => s += t,
                    (_, Some("text")) => s += p.get("text").and_then(J::str).unwrap_or(""),
                    (_, Some("image" | "image_url")) => s += PICTURE,
                    (_, kind) => return Err(format!("a message part of type {} is not supported, only text and image_url", kind.unwrap_or("none"))),
                }
            }
            s
        }
        Some(v) => json(v),
    })
}

/// The messages with every run of tool results in the order of the calls, where all of them name a call of the last assistant turn.
fn in_call_order(messages: &[J]) -> Vec<&J> {
    let id = |v: Option<&J>| v.filter(|v| !matches!(v, J::Null)).map(|v| v.to_text());
    let (mut out, mut ids, mut run): (Vec<&J>, Vec<String>, Vec<(Option<usize>, &J)>) = Default::default();
    for m in messages.iter().map(Some).chain([None]) {
        let role = m.and_then(|m| m.get("role")).and_then(J::str);
        if let (Some(m), Some("tool")) = (m, role) {
            // a run with a picture stays in the order it has
            let text = match m.get("content") { None | Some(J::Null | J::Str(_)) => true, Some(J::Arr(_)) => !has_picture(m), _ => false };
            let at = id(m.get("tool_call_id")).and_then(|id| ids.iter().position(|i| *i == id));
            run.push((at.filter(|_| text), m));
            continue;
        }
        if run.iter().all(|r| r.0.is_some()) { run.sort_by_key(|r| r.0); }
        out.extend(run.drain(..).map(|r| r.1));
        let Some(m) = m else { break };
        if let (Some("assistant"), calls) = (role, m.get("tool_calls")) { ids = match calls { Some(J::Arr(c)) => c.iter().filter_map(|c| id(c.get("id"))).collect(), _ => Vec::new() }; }
        out.push(m);
    }
    out
}

/// The Qwen4 template. It names a reasoning effort, high or off here, in a system message of its own in front.
fn render4(messages: &[J], tools: &[J], think: bool) -> Result<String, String> {
    let mut s = format!("<|im_start|>system\nReasoning effort is set to {}.", if think { "high" } else { "off" });
    if !tools.is_empty() {
        s += TOOLS4_HEAD;
        for t in tools {
            let whole = t.get("type").and_then(J::str) == Some("function") && t.get("function").is_some();
            s += &if whole { json(t) } else { json(&J::Obj(vec![("type".into(), J::Str("function".into())), ("function".into(), t.get("function").unwrap_or(t).clone())])) };
            s.push('\n');
        }
        s += TOOLS4_TAIL;
    }
    s += "<|im_end|>\n";
    for m in in_call_order(messages) {
        let content = text4(m.get("content"))?;
        match m.get("role").and_then(J::str).unwrap_or("") {
            "system" | "developer" => s = s + "<|im_start|>system\n" + &content + "<|im_end|>\n",
            "user" => s = s + "<|im_start|>user\n" + &content + "<|im_end|>\n",
            "tool" => s = s + "<|im_start|>tool\n" + &content + "\n<|im_end|>\n",
            "assistant" => {
                let reasoning = text4(m.get("reasoning_content").or_else(|| m.get("reasoning")))?;
                s = s + "<|im_start|>assistant\n<think>" + strip(&reasoning) + "</think>" + strip(&content);
                for call in calls_of(m)? {
                    let (name, args) = call_parts(call)?;
                    s = s + "<tool_call>\n<function=" + name + ">\n";
                    match args {
                        None | Some(J::Null) => {}
                        Some(J::Str(a)) if strip(a).is_empty() => {}
                        Some(J::Obj(args)) => for (k, v) in args { s = s + "<parameter=" + k + ">\n" + &if let J::Str(v) = v { v.clone() } else { json(v) } + "\n</parameter>\n"; },
                        Some(_) => return Err(NOT_AN_OBJECT.into()),
                    }
                    s += "</function>\n</tool_call>";
                }
                s += "<|im_end|>\n";
            }
            _ => return Err("Unexpected message role.".into()),
        }
    }
    Ok(s + "<|im_start|>assistant\n<think>" + if think { "" } else { "</think>" })
}

const NOT_AN_OBJECT: &str = "tool call arguments must be a JSON object, not a string";

fn calls_of(m: &J) -> Result<&[J], String> {
    match m.get("tool_calls") {
        None | Some(J::Null) => Ok(&[]),
        Some(J::Arr(a)) => Ok(a),
        Some(_) => Err("tool_calls must be a list".into()),
    }
}

/// Name and arguments of a call.
fn call_parts(call: &J) -> Result<(&str, Option<&J>), String> {
    let call = call.get("function").unwrap_or(call);
    Ok((call.get("name").and_then(J::str).ok_or("a tool call needs a name")?, call.get("arguments")))
}

/// What one loaded model knows about chat: its template, the two thinking tags and the ids that end a turn.
pub struct Model {
    pub template: Template,
    think: u32,
    end_think: u32,
    stops: Vec<u32>,
}

impl Model {
    /// `id` looks a marker up in the tokenizer; `eos` are the model's own end ids (config or GGUF file), which also end a turn.
    pub fn new(template: Template, id: impl Fn(&str) -> Option<u32>, eos: &[u32]) -> Result<Self, String> {
        let id = |t: &str| id(t).ok_or_else(|| format!("the tokenizer has no {t}"));
        Ok(Self { think: id("<think>")?, end_think: id("</think>")?, stops: [eos, &[id("<|im_end|>")?]].concat(), template })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Part {
    Thinking,
    Answer,
}

/// Incremental decoder of one part of a reply. Newlines that frame a part are not text: leading ones are dropped, and trailing
/// ones are held until more text follows, so the pieces handed out add up to `text`. A `raw` stream (a completion) keeps them all.
#[derive(Default)]
pub struct Stream {
    raw: bool,
    ids: Vec<u32>,
    /// `ids[prefix..read]` is the context the next piece is decoded after; `ids[..read]` has been handed out
    prefix: usize,
    read: usize,
    held: String,
    text: String,
}

impl Stream {
    pub fn raw() -> Self { Self { raw: true, ..Self::default() } }

    /// Takes one id and returns the text it completes, if any.
    pub fn push(&mut self, id: u32, decode: &impl Fn(&[u32]) -> String) -> Option<String> {
        self.ids.push(id);
        self.piece(decode, false)
    }

    /// `last` also hands out an unfinished character, at the end of the part.
    pub fn piece(&mut self, decode: &impl Fn(&[u32]) -> String, last: bool) -> Option<String> {
        if self.read == self.ids.len() { return None; }
        let seen = decode(&self.ids[self.prefix..self.read]);
        let now = decode(&self.ids[self.prefix..]);
        if !last && (now.len() <= seen.len() || now.ends_with('\u{FFFD}')) { return None; }
        let new = now.get(seen.len()..).unwrap_or("");
        (self.prefix, self.read) = (self.read, self.ids.len());
        let new = if self.text.is_empty() && !self.raw { new.trim_start_matches('\n') } else { new };
        let body = if self.raw { new } else { new.trim_end_matches('\n') };
        if body.is_empty() {
            self.held += new;
            return None;
        }
        let out = std::mem::replace(&mut self.held, new[body.len()..].to_string()) + body;
        self.text += &out;
        Some(out)
    }
}

/// One conversation: everything that belongs to it and nothing that belongs to the model, so many can exist at once.
/// A turn is `prompt`, `begin`, one `push` per generated id, `end`.
pub struct Conversation {
    pub messages: Vec<J>,
    pub tools: Vec<J>,
    pub thinking: bool,
    /// ids that end a turn
    pub stops: Vec<u32>,
    think: u32,
    end_think: u32,
    /// the reply in progress is inside its thinking
    open: bool,
    thought: Stream,
    answer: Stream,
}

impl Conversation {
    /// `think`: None takes the template's default.
    pub fn new(model: &Model, think: Option<bool>) -> Self {
        let thinking = think.unwrap_or(model.template.thinks_by_default);
        Self { messages: Vec::new(), tools: Vec::new(), thinking, stops: model.stops.clone(), think: model.think, end_think: model.end_think, open: false, thought: Stream::default(), answer: Stream::default() }
    }

    /// The text to tokenize for the next assistant turn.
    pub fn prompt(&self, model: &Model) -> Result<String, String> {
        model.template.render(&self.messages, &self.tools, Some(self.thinking))
    }

    pub fn begin(&mut self) {
        // with thinking on, the prompt ends inside the think block
        (self.open, self.thought, self.answer) = (self.thinking, Stream::default(), Stream::default());
    }

    /// Whether the reply in progress is inside its thinking.
    pub fn thinks(&self) -> bool { self.open }

    /// Takes one generated id and returns the text it completes, if any.
    pub fn push(&mut self, id: u32, decode: &impl Fn(&[u32]) -> String) -> Option<(Part, String)> {
        if self.stops.contains(&id) { return None; }
        if id == self.think && self.thought.ids.is_empty() && self.answer.ids.is_empty() {
            self.open = true;
            return None;
        }
        if self.open && id == self.end_think {
            self.open = false;
            return self.thought.piece(decode, true).map(|s| (Part::Thinking, s));
        }
        let (part, stream) = if self.open { (Part::Thinking, &mut self.thought) } else { (Part::Answer, &mut self.answer) };
        stream.push(id, decode).map(|s| (part, s))
    }

    /// Ends the reply: returns what was still held back, and adds the assistant message to the history.
    pub fn end(&mut self, decode: &impl Fn(&[u32]) -> String) -> Vec<(Part, String)> {
        let rest = [(Part::Thinking, self.thought.piece(decode, true)), (Part::Answer, self.answer.piece(decode, true))];
        let mut reply = message("assistant", &self.answer.text);
        if let J::Obj(o) = &mut reply { o.push(("reasoning_content".into(), J::Str(self.thought.text.clone()))); }
        self.messages.push(reply);
        rest.into_iter().filter_map(|(p, s)| s.map(|s| (p, s))).collect()
    }

    /// Thinking and answer of the last reply.
    pub fn reply(&self) -> (&str, &str) {
        (&self.thought.text, &self.answer.text)
    }
}
