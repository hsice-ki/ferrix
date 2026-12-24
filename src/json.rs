//! JSON that keeps object keys in the order they were written, printed the way Python's `json.dumps` does it. The chat template writes
//! tool definitions and call arguments into the prompt, so both decide token ids; serde_json's maps sort their keys.

#[derive(Clone, Debug, PartialEq)]
pub enum J {
    Null,
    Bool(bool),
    /// the number as written
    Num(String),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

impl J {
    pub fn parse(text: &str) -> Result<J, String> {
        serde_json::from_str::<serde_json::Value>(text).map_err(|e| e.to_string())?; // validates; the walk below relies on it
        Ok(value(text, &mut 0))
    }

    pub fn get(&self, key: &str) -> Option<&J> {
        match self {
            J::Obj(o) => o.iter().find(|e| e.0 == key).map(|e| &e.1),
            _ => None,
        }
    }

    pub fn str(&self) -> Option<&str> {
        match self {
            J::Str(s) => Some(s),
            _ => None,
        }
    }

    /// Python `str(value)` for the scalars; containers print as JSON.
    pub fn to_text(&self) -> String {
        match self {
            J::Str(s) => s.clone(),
            J::Null => "None".into(),
            J::Bool(b) => if *b { "True" } else { "False" }.into(),
            J::Num(n) => python_number(n),
            _ => {
                let mut s = String::new();
                self.dump(&mut s);
                s
            }
        }
    }

    /// `json.dumps(value, ensure_ascii=False)`: `, ` and `: ` between items.
    pub fn dump(&self, out: &mut String) {
        let quote = |s: &str| serde_json::Value::from(s).to_string();
        match self {
            J::Null => out.push_str("null"),
            J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            J::Num(n) => out.push_str(&python_number(n)),
            J::Str(s) => out.push_str(&quote(s)),
            J::Arr(a) => {
                out.push('[');
                for (i, v) in a.iter().enumerate() {
                    if i > 0 { out.push_str(", "); }
                    v.dump(out);
                }
                out.push(']');
            }
            J::Obj(o) => {
                out.push('{');
                for (i, (k, v)) in o.iter().enumerate() {
                    if i > 0 { out.push_str(", "); }
                    out.push_str(&quote(k));
                    out.push_str(": ");
                    v.dump(out);
                }
                out.push('}');
            }
        }
    }
}

/// How Python prints a number it has read from JSON: integers as written, floats as `repr` does.
fn python_number(raw: &str) -> String {
    if !raw.contains(['.', 'e', 'E']) {
        return if raw == "-0" { "0".into() } else { raw.into() };
    }
    let x: f64 = raw.parse().expect("validated number");
    let sci = format!("{x:e}");
    let (mantissa, exp) = sci.split_once('e').expect("{:e} has an exponent");
    let exp: i32 = exp.parse().expect("exponent");
    if !(-4..16).contains(&exp) {
        return format!("{mantissa}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs());
    }
    let s = x.to_string();
    if s.contains('.') { s } else { s + ".0" }
}

/// Skips blanks and the `,` and `:` separators, whose places are already validated.
fn skip(b: &[u8], i: &mut usize) {
    while matches!(b.get(*i), Some(b' ' | b'\t' | b'\n' | b'\r' | b',' | b':')) { *i += 1; }
}

fn string(s: &str, i: &mut usize) -> String {
    let (b, start) = (s.as_bytes(), *i);
    *i += 1;
    while b[*i] != b'"' {
        *i += if b[*i] == b'\\' { 2 } else { 1 };
    }
    *i += 1;
    serde_json::from_str(&s[start..*i]).expect("validated string")
}

fn value(s: &str, i: &mut usize) -> J {
    let b = s.as_bytes();
    skip(b, i);
    match b[*i] {
        b'"' => J::Str(string(s, i)),
        b'{' => {
            *i += 1;
            let mut o: Vec<(String, J)> = Vec::new();
            loop {
                skip(b, i);
                if b[*i] == b'}' { break; }
                let k = string(s, i);
                let v = value(s, i);
                // a repeated key keeps its first place and its last value, as in Python
                match o.iter_mut().find(|e| e.0 == k) {
                    Some(e) => e.1 = v,
                    None => o.push((k, v)),
                }
            }
            *i += 1;
            J::Obj(o)
        }
        b'[' => {
            *i += 1;
            let mut a = Vec::new();
            loop {
                skip(b, i);
                if b[*i] == b']' { break; }
                a.push(value(s, i));
            }
            *i += 1;
            J::Arr(a)
        }
        b't' => { *i += 4; J::Bool(true) }
        b'f' => { *i += 5; J::Bool(false) }
        b'n' => { *i += 4; J::Null }
        _ => {
            let start = *i;
            while matches!(b.get(*i), Some(b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')) { *i += 1; }
            J::Num(s[start..*i].into())
        }
    }
}
