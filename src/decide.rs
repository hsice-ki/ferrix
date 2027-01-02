//! `/v1/decisions`: questions about one text, each with fixed answers. The reply is how likely the model finds each answer, read from the
//! logits of the first token behind the question; nothing is generated. The evidence is the system message, so that it is read once.
use serde_json::{json, Value};

const LETTERS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";

pub struct Question {
    /// the body of the chat request that ends where the answer starts
    pub chat: Value,
    /// the token texts that stand for the answers, in the order of the answers
    pub labels: Vec<String>,
}

/// The questions of a request body. Err names the field and what is wrong with it.
pub fn questions(body: &[u8]) -> Result<Vec<Question>, (String, String)> {
    let bad = |field: &str, what: &str| (field.to_string(), what.to_string());
    let v: Value = serde_json::from_slice(body).map_err(|e| bad("body", &format!("not JSON: {e}")))?;
    let object = v.as_object().ok_or_else(|| bad("body", "must be a JSON object"))?;
    if let Some(k) = object.keys().find(|k| !matches!(k.as_str(), "model" | "evidence" | "questions")) { return Err(bad(k, "not supported by this server")); }
    let evidence = v["evidence"].as_str().filter(|e| !e.is_empty()).ok_or_else(|| bad("evidence", "a text is required"))?;
    let all = v["questions"].as_array().filter(|q| !q.is_empty()).ok_or_else(|| bad("questions", "a list of at least one question is required"))?;
    all.iter().enumerate().map(|(i, q)| {
        let at = format!("questions[{i}]");
        let text = q["question"].as_str().filter(|t| !t.is_empty()).ok_or_else(|| bad(&at, "question: a text is required"))?;
        let (asked, labels) = match q["type"].as_str() {
            Some("predicate") => (format!("{text}\nAnswer with Yes or No only."), vec!["Yes".to_string(), "No".to_string()]),
            Some("choice") => {
                let choices = q["choices"].as_array().filter(|c| (2..=LETTERS.len()).contains(&c.len())).ok_or_else(|| bad(&at, "choices: a list of 2 to 26 texts"))?;
                let mut asked = format!("{text}\n");
                for (letter, choice) in LETTERS.chars().zip(choices) {
                    asked += &format!("{letter}) {}\n", choice.as_str().ok_or_else(|| bad(&at, "choices: a list of 2 to 26 texts"))?);
                }
                (asked + "Answer with the letter of one option only.", LETTERS.chars().take(choices.len()).map(String::from).collect())
            }
            _ => return Err(bad(&at, "type: \"choice\" or \"predicate\"")),
        };
        let chat = json!({"messages": [{"role": "system", "content": format!("Answer the question about this text.\n\n{evidence}")}, {"role": "user", "content": asked}],
            "max_tokens": 1, "temperature": 0, "enable_thinking": false});
        Ok(Question { chat, labels })
    }).collect()
}

/// The shares of `ids` among themselves in the row of logits, and the share all of them have of every token: how much of what the
/// model would say is one of the answers. Fixed order in f64, so that the same row gives the same numbers.
pub fn odds(row: &[f32], ids: &[u32]) -> Result<(Vec<f64>, f64), String> {
    let of = |i: u32| row.get(i as usize).copied().ok_or_else(|| format!("no token {i}"));
    let chosen = ids.iter().map(|&i| of(i)).collect::<Result<Vec<_>, _>>()?;
    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    if !top.is_finite() || row.iter().any(|x| x.is_nan()) { return Err("the logits are broken".into()); }
    let all: f64 = row.iter().map(|&x| (x as f64 - top).exp()).sum();
    // against the largest of the answers, which does not round to nothing however unlikely they all are
    let best = chosen.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let weights: Vec<f64> = chosen.iter().map(|&x| (x as f64 - best).exp()).collect();
    let sum: f64 = weights.iter().sum();
    Ok((weights.iter().map(|w| w / sum).collect(), sum * (best - top).exp() / all))
}
