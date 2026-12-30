//! Tool calls in a reply. The model writes them in the shape the chat template asks for (`<tool_call>`, `<function=NAME>`,
//! `<parameter=NAME>`); a reply is read as calls only when well-formed calls run to its end, else all of it stays text.
use crate::json::J;

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

#[derive(Debug, PartialEq)]
pub struct Call {
    pub name: String,
    /// an object, in the order the arguments were written
    pub args: J,
}

/// The reply's text and its calls. With calls, the text is what stands in front of the first one; without, it is the reply as it is.
pub fn parse<'a>(text: &'a str, tools: &[J]) -> (&'a str, Vec<Call>) {
    // calls end the reply, so a reply that loops on an unclosed marker is not scanned from every one of them
    if text.trim_end().ends_with(CLOSE) {
        for (at, _) in text.match_indices(OPEN) {
            if let Some(found) = calls(&text[at..], tools) { return (text[..at].trim_end(), found); }
        }
    }
    (text, Vec::new())
}

/// `s` as nothing but calls.
fn calls(mut s: &str, tools: &[J]) -> Option<Vec<Call>> {
    let mut out = Vec::new();
    loop {
        let (name, rest) = tag(s.strip_prefix(OPEN)?.trim_start().strip_prefix("<function=")?)?;
        s = rest.trim_start();
        let declared = tools.iter().filter_map(|t| t.get("function")).find(|f| f.get("name").and_then(J::str) == Some(name));
        let properties = declared.and_then(|f| f.get("parameters")?.get("properties"));
        let mut args: Vec<(String, J)> = Vec::new();
        while let Some(rest) = s.strip_prefix("<parameter=") {
            let (key, rest) = tag(rest)?;
            let (raw, rest) = value(rest)?;
            // a line that opens another declared parameter: the closing tag in front of it was left out
            let unclosed = raw.split('\n').filter_map(|l| l.strip_prefix("<parameter=")?.strip_suffix('>')).any(|k| properties.and_then(|p| p.get(k)).is_some());
            if unclosed { return None; }
            let v = typed(raw, properties.and_then(|p| p.get(key)));
            match args.iter_mut().find(|a| a.0 == key) {
                Some(a) => a.1 = v,
                None => args.push((key.into(), v)),
            }
            s = rest;
        }
        s = s.strip_prefix("</function>")?.trim_start().strip_prefix(CLOSE)?.trim_start();
        out.push(Call { name: name.into(), args: J::Obj(args) });
        if s.is_empty() { return Some(out); }
    }
}

/// `NAME>` and what follows it.
fn tag(s: &str) -> Option<(&str, &str)> {
    s.split_once('>').filter(|(name, _)| !name.is_empty() && !name.contains(['<', '\n']))
}

/// A parameter's value and what follows its closing tag. A `</parameter>` that no tag follows is part of the value.
fn value(s: &str) -> Option<(&str, &str)> {
    for (at, close) in s.match_indices("</parameter>") {
        let rest = s[at + close.len()..].trim_start();
        if rest.starts_with("<parameter=") || rest.starts_with("</function>") {
            // the one newline on each side belongs to the format
            let v = s[..at].strip_prefix('\n').unwrap_or(&s[..at]);
            return Some((v.strip_suffix('\n').unwrap_or(v), rest));
        }
    }
    None
}

/// The type names a schema allows: `type`, or the types of `anyOf`/`oneOf`. A `$ref` is not followed, so its value stays text.
fn kinds<'a>(schema: &'a J, out: &mut Vec<&'a str>) {
    match schema.get("type") {
        Some(J::Str(t)) => out.push(t),
        Some(J::Arr(list)) => out.extend(list.iter().filter_map(J::str)),
        _ => {}
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(J::Arr(list)) = schema.get(key) { list.iter().for_each(|s| kinds(s, out)); }
    }
}

/// Whether a value of this schema is written as it is, not as JSON.
pub fn as_text(schema: &J) -> bool {
    let mut types = Vec::new();
    kinds(schema, &mut types);
    types.is_empty() || types.contains(&"string")
}

/// The text of a value as the JSON value its schema declares; text that is not one stays text.
fn typed(raw: &str, schema: Option<&J>) -> J {
    let mut types = Vec::new();
    if let Some(s) = schema { kinds(s, &mut types); }
    let has = |t: &str| types.contains(&t);
    let text = || J::Str(raw.into());
    if types.is_empty() { return text(); }
    let t = raw.trim();
    // the template writes values as Python prints them: None, True, False
    if matches!(t, "null" | "None") && (has("null") || !has("string")) { return J::Null; }
    if has("string") { return text(); }
    if has("boolean") && matches!(t, "True" | "False") { return J::Bool(t == "True"); }
    match J::parse(t) {
        Ok(J::Num(n)) if has("number") || (has("integer") && !n.contains(['.', 'e', 'E'])) => J::Num(n),
        Ok(v @ J::Bool(_)) if has("boolean") => v,
        Ok(v @ J::Obj(_)) if has("object") => v,
        Ok(v @ J::Arr(_)) if has("array") => v,
        _ => text(),
    }
}

/// The answer of a request with tools, while it is written: text that could belong to a call is held until the reply ends.
pub struct Hold {
    tools: Vec<J>,
    /// most calls a reply may bring (`parallel_tool_calls` false: one)
    most: usize,
    text: String,
    sent: usize,
}

impl Hold {
    pub fn new(tools: Vec<J>, most: usize) -> Self { Self { tools, most, text: String::new(), sent: 0 } }

    /// The text that may go out after `piece`. Blank space in front of a call is not part of the text, so it waits too.
    pub fn push(&mut self, piece: &str) -> String {
        self.text += piece;
        let rest = &self.text[self.sent..];
        let stop = rest.find(OPEN).unwrap_or_else(|| rest.len() - (1..OPEN.len()).rev().find(|&n| rest.ends_with(&OPEN[..n])).unwrap_or(0));
        let end = self.text[..self.sent + stop].trim_end().len().max(self.sent);
        let out = self.text[self.sent..end].to_string();
        self.sent = end;
        out
    }

    /// The reply has ended: the text not sent yet, and the calls.
    pub fn end(self) -> (String, Vec<Call>) {
        let (text, mut calls) = parse(&self.text, &self.tools);
        calls.truncate(self.most);
        (text.get(self.sent..).unwrap_or("").to_string(), calls)
    }
}
