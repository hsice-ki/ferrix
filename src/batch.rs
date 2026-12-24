//! Batch files: one JSON request per line. A line that cannot be read keeps its place and carries its error. Reading only; the
//! requests are run by the caller.
use crate::json::J;
use serde_json::Value;

const FIELDS: [&str; 6] = ["custom_id", "prompt", "messages", "tools", "enable_thinking", "max_tokens"];

pub enum Input {
    /// raw text, as `generate --prompt` takes it
    Prompt(String),
    /// a conversation that goes through the chat template
    Chat { messages: Vec<J>, tools: Vec<J>, think: Option<bool> },
}

pub struct Request {
    pub input: Input,
    pub max_tokens: Option<usize>,
}

pub struct Job {
    /// line number in the file, from 1
    pub line: usize,
    /// the caller's `custom_id`, or null
    pub id: Value,
    pub request: Result<Request, String>,
}

/// One job per line that is not blank, in file order.
pub fn parse(file: &[u8]) -> Vec<Job> {
    let mut seen = std::collections::HashSet::new();
    let lines = file.split(|&b| b == b'\n').enumerate().filter(|(_, l)| !l.trim_ascii().is_empty());
    lines.map(|(i, line)| {
        let mut id = Value::Null;
        let mut request = read(line, &mut id);
        if !id.is_null() && !seen.insert(id.to_string()) {
            request = Err(format!("duplicate custom_id {id}"));
        }
        Job { line: i + 1, id, request }
    }).collect()
}

fn read(line: &[u8], id: &mut Value) -> Result<Request, String> {
    let text = std::str::from_utf8(line).map_err(|e| e.to_string())?;
    let v: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let fields = v.as_object().ok_or("a line must be a JSON object")?;
    *id = v["custom_id"].clone();
    // a setting that would be ignored is refused
    if let Some(k) = fields.keys().find(|k| !FIELDS.contains(&k.as_str())) {
        return Err(format!("unknown field {k}"));
    }
    let max_tokens = match fields.get("max_tokens") {
        None => None,
        Some(m) => Some(m.as_u64().filter(|&m| m > 0).ok_or("max_tokens must be a positive number")? as usize),
    };
    let think = match fields.get("enable_thinking") {
        None => None,
        Some(b) => Some(b.as_bool().ok_or("enable_thinking must be true or false")?),
    };
    let ordered = J::parse(text)?;
    let list = |k: &str| match ordered.get(k) {
        None => Ok(None),
        Some(J::Arr(a)) => Ok(Some(a.clone())),
        Some(_) => Err(format!("{k} must be a list")),
    };
    let input = match (fields.get("prompt"), list("messages")?) {
        (Some(p), None) => {
            if fields.contains_key("tools") || think.is_some() {
                return Err("tools and enable_thinking go with messages, not with prompt".into());
            }
            Input::Prompt(p.as_str().ok_or("prompt must be a string")?.into())
        }
        (None, Some(messages)) => Input::Chat { messages, tools: list("tools")?.unwrap_or_default(), think },
        _ => return Err("a line needs either prompt or messages".into()),
    };
    Ok(Request { input, max_tokens })
}
