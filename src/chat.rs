//! Chat: the Qwen3.5 chat template and what one conversation holds. Nothing here prints or reads a command line.
//!
//! The template is ported by hand from the model's `chat_template.jinja`. A model whose template text differs is refused, so an edit
//! upstream cannot silently change the prompt. As with Hugging Face `apply_chat_template`, message text is tokenized as it is: a marker
//! such as `<|im_end|>` typed inside a message becomes that special token.
use crate::json::J;
use std::path::Path;

/// FNV-1a 64 of each ported template file, and whether it thinks when the request does not say (0.8B and 2B: no; 4B: yes).
const PORTED: [(u64, bool); 2] = [(0x407bbcdeb62737b7, false), (0xf07c510f47fbaca0, true)];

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

/// The text of a message's `content`: a string, a list of text parts, or nothing.
fn text_of(m: &J) -> Result<String, String> {
    match m.get("content") {
        None | Some(J::Null) => Ok(String::new()),
        Some(J::Str(s)) => Ok(s.clone()),
        Some(J::Arr(parts)) => {
            let mut s = String::new();
            for p in parts {
                let kind = p.get("type").and_then(J::str);
                if ["image", "image_url", "video"].iter().any(|k| p.get(k).is_some() || kind == Some(*k)) {
                    return Err("images and video are not supported".into());
                }
                s += p.get("text").and_then(J::str).ok_or("Unexpected item type in content.")?;
            }
            Ok(s)
        }
        Some(_) => Err("Unexpected content type.".into()),
    }
}

#[derive(Debug)]
pub struct Template {
    pub thinks_by_default: bool,
}

impl Template {
    /// The template Hugging Face would use (`chat_template.jinja`, else `tokenizer_config.json`), if it is one of the ported ones.
    pub fn load(dir: &Path) -> Result<Self, String> {
        let file = dir.join("chat_template.jinja");
        let text = match std::fs::read_to_string(&file) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let cfg = std::fs::read_to_string(dir.join("tokenizer_config.json")).map_err(|e| format!("tokenizer_config.json: {e}"))?;
                J::parse(&cfg)?.get("chat_template").and_then(J::str).ok_or("this model has no chat template")?.to_string()
            }
            Err(e) => return Err(format!("chat_template.jinja: {e}")),
        };
        let hash = fnv1a(text.as_bytes());
        let ported = PORTED.iter().find(|p| p.0 == hash).ok_or_else(|| format!("this model's chat template (hash {hash:016x}) differs from the ones Ferrix has ported (Qwen3.5 0.8B, 2B, 4B), so chat is refused; `generate --prompt` still takes raw text"))?;
        Ok(Self { thinks_by_default: ported.1 })
    }

    /// The prompt for the assistant's next turn (`add_generation_prompt`). `think`: None takes the model's default.
    pub fn render(&self, messages: &[J], tools: &[J], think: Option<bool>) -> Result<String, String> {
        let role = |m: &J| m.get("role").and_then(J::str).unwrap_or("").to_string();
        let first = messages.first().ok_or("No messages provided.")?;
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
                    tool_calls(m, !strip(content).is_empty(), &mut s)?;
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

fn tool_calls(m: &J, after_text: bool, s: &mut String) -> Result<(), String> {
    let calls = match m.get("tool_calls") {
        None | Some(J::Null) => return Ok(()),
        Some(J::Arr(a)) => a,
        Some(_) => return Err("tool_calls must be a list".into()),
    };
    for (i, call) in calls.iter().enumerate() {
        let call = call.get("function").unwrap_or(call);
        let name = call.get("name").and_then(J::str).ok_or("a tool call needs a name")?;
        if i > 0 { s.push('\n'); } else if after_text { s.push_str("\n\n"); }
        *s = std::mem::take(s) + "<tool_call>\n<function=" + name + ">\n";
        match call.get("arguments") {
            None => {}
            Some(J::Obj(args)) => {
                for (k, v) in args {
                    *s = std::mem::take(s) + "<parameter=" + k + ">\n" + &v.to_text() + "\n</parameter>\n";
                }
            }
            Some(_) => return Err("tool call arguments must be a JSON object, not a string".into()),
        }
        *s += "</function>\n</tool_call>";
    }
    Ok(())
}
