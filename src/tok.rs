//! Tokenizer: wraps the HF `tokenizers` Rust crate (pure Rust + onig, no Python).
//! A Hugging Face folder brings its tokenizer.json; for a GGUF file the same description is built from the vocabulary and merges in its metadata.
//! Reason: Qwen pre-tokenizer regex needs lookahead and byte-level BPE exactness; a hand port is a bug risk with no speed gain (tokenizing is not on the GPU hot path).
use crate::{gguf::Meta, weights::Weights};
use serde_json::{json, Map, Value};
use std::path::Path;
use tokenizers::Tokenizer;

/// How Qwen3.5 splits text before the merges (tokenizer.json, pre_tokenizer); a GGUF file only names it (`tokenizer.ggml.pre` = qwen35).
const QWEN35_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The byte that a vocabulary of the GPT-2 kind writes as `c`: printable ones as they are, the others from U+0100 on.
fn byte_of(c: char) -> Option<u8> {
    let printable = |b: &u8| matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    match c as u32 {
        n @ 0..0x100 => Some(n as u8).filter(printable),
        n => (0..=255u8).filter(|b| !printable(b)).nth(n as usize - 0x100),
    }
}

pub struct Tok(Tokenizer);

impl Tok {
    pub fn load(model_dir: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        if model_dir.is_file() { return Self::from_gguf(Weights::open(model_dir)?.meta.as_ref().ok_or("GGUF: no metadata")?); }
        Ok(Self(Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(|e| e.to_string())?))
    }
    /// The tokenizer.json of Qwen3.5 or Qwen4, with the vocabulary, merges and added tokens of a GGUF file.
    pub fn from_gguf(m: &Meta) -> Result<Self, Box<dyn std::error::Error>> {
        let get = |k: &str| m.get(&format!("tokenizer.ggml.{k}")).ok_or_else(|| format!("GGUF: missing tokenizer.ggml.{k}"));
        // Qwen4 takes a word that is in the vocabulary as it is, and the text without normalizing it (NFC); the split and the merges are those of Qwen3.5
        let whole = get("pre")? == "qwen4";
        if get("model")? != "gpt2" || !(whole || get("pre")? == "qwen35") {
            return Err(format!("GGUF: tokenizer {} / {} is not supported, only gpt2 / qwen35 and gpt2 / qwen4", get("model")?, get("pre")?).into());
        }
        let list = |k: &str| -> Result<&Vec<Value>, Box<dyn std::error::Error>> { Ok(get(k)?.as_array().ok_or_else(|| format!("GGUF: tokenizer.ggml.{k} is not a list"))?) };
        let (mut vocab, mut added) = (Map::new(), Vec::new());
        for (id, (text, kind)) in list("tokens")?.iter().zip(list("token_type")?).enumerate() {
            let text = text.as_str().ok_or("GGUF: a token is not text")?;
            match kind.as_u64() {
                Some(1) => { vocab.insert(text.into(), id.into()); }
                // control (3) and user-defined (4) tokens are found in the text before the merges run
                Some(t @ (3 | 4)) => added.push(json!({"id": id, "content": text, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": t == 3})),
                _ => {} // padding of the vocabulary
            }
        }
        let bytes = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false});
        let j = json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": added, "normalizer": if whole { Value::Null } else { json!({"type": "NFC"}) },
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": QWEN35_SPLIT}, "behavior": "Isolated", "invert": false}, bytes]},
            "post_processor": bytes, "decoder": bytes,
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "", "end_of_word_suffix": "", "fuse_unk": false,
                "byte_fallback": false, "ignore_merges": whole, "vocab": vocab, "merges": get("merges")?}});
        let t = Tokenizer::from_bytes(serde_json::to_vec(&j)?).map_err(|e| e.to_string())?;
        for a in &added {
            let text = a["content"].as_str().unwrap_or("");
            if t.token_to_id(text).map(u64::from) != a["id"].as_u64() { return Err(format!("GGUF: token {text} did not keep its id {}", a["id"]).into()); }
        }
        Ok(Self(t))
    }
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
        Ok(self.0.encode(text, false).map_err(|e| e.to_string())?.get_ids().to_vec())
    }
    pub fn decode(&self, ids: &[u32]) -> Result<String, Box<dyn std::error::Error>> {
        Ok(self.0.decode(ids, false).map_err(|e| e.to_string())?)
    }
    /// The bytes that token `id` writes. None: there is no such token.
    pub fn bytes(&self, id: u32) -> Option<Vec<u8>> {
        if let Some(a) = self.0.get_added_vocabulary().get_added_tokens_decoder().get(&id) { return Some(a.content.clone().into_bytes()); }
        self.0.id_to_token(id)?.chars().map(byte_of).collect()
    }
    /// Whether `id` is a marker that no text contains, such as `<|im_end|>`.
    pub fn special(&self, id: u32) -> bool { self.0.get_added_vocabulary().get_added_tokens_decoder().get(&id).is_some_and(|a| a.special) }
    /// The id of a token written as text, e.g. a marker such as `<|im_end|>`.
    pub fn id(&self, token: &str) -> Option<u32> {
        self.0.token_to_id(token)
    }
}
