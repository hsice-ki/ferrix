//! Tokenizer: wraps the HF `tokenizers` Rust crate (pure Rust + onig, no Python).
//! Reason: Qwen pre-tokenizer regex needs lookahead and byte-level BPE exactness; a hand port is a bug risk with no speed gain (tokenizing is not on the GPU hot path).
use std::path::Path;
use tokenizers::Tokenizer;

pub struct Tok(Tokenizer);

impl Tok {
    pub fn load(model_dir: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Self(Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(|e| e.to_string())?))
    }
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
        Ok(self.0.encode(text, false).map_err(|e| e.to_string())?.get_ids().to_vec())
    }
    pub fn decode(&self, ids: &[u32]) -> Result<String, Box<dyn std::error::Error>> {
        Ok(self.0.decode(ids, false).map_err(|e| e.to_string())?)
    }
    /// The id of a token written as text, e.g. a marker such as `<|im_end|>`.
    pub fn id(&self, token: &str) -> Option<u32> {
        self.0.token_to_id(token)
    }
}
