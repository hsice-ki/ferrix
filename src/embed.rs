//! The embedding table of a model with experts stays in RAM. The CPU looks up the rows of the tokens at hand and sends them along with the ids, so on the card
//! there is room for 4 to 7 more experts per layer.
use super::*;

pub struct Embed { bytes: Vec<u8>, dtype: Dtype, k: usize }

impl Embed {
    /// Whether embed_value (ferrix.cu) reads the type. shortcut: the others stay on the card; add them when a file with experts has one.
    pub fn takes(dtype: Dtype) -> bool { matches!(dtype, Dtype::Q8_0 | Dtype::Iq4Nl) }

    /// A table with rows of `k` values.
    pub fn new(bytes: Vec<u8>, dtype: Dtype, k: usize) -> Self { Self { bytes, dtype, k } }

    /// The rows of the tokens as the file has them: a fourth to a seventh of the bytes of fp32, which matters in a call of 4,096 tokens.
    pub fn rows(&self, toks: &[i32]) -> R<Vec<u8>> {
        let len = self.dtype.bytes(self.k);
        let mut to = Vec::with_capacity(toks.len() * len);
        for &t in toks {
            to.extend_from_slice(usize::try_from(t).ok().and_then(|t| self.bytes.get(t * len..(t + 1) * len)).ok_or_else(|| format!("token {t} is not in the embedding table"))?);
        }
        Ok(to)
    }
}

impl Core {
    /// Send the rows of the tokens of a prompt call to the card, if the table is in RAM: into `dq`, a buffer of the DeltaNet, which is free until the first layer.
    pub(super) fn send_rows(&self, b: &mut Bufs, toks: &[i32]) -> R {
        let Some(e) = &self.words else { return Ok(()) };
        let rows = e.rows(toks)?;
        if rows.len() > b.dq.len() * 4 { return Err("no room for the embeddings of a prompt call".into()); }
        // SAFETY: inside `dq`, which outlives it
        let mut to = Lent(unsafe { self.gpu.stream.upgrade_device_ptr::<u8>(b.dq.device_ptr(&self.gpu.stream).0, rows.len()) });
        self.gpu.put_verified("embeddings", &rows, &mut to.0)
    }

    /// The rows of the tokens of a step go to the card behind its `ids`.
    pub(super) fn add_rows(&self, toks: &[i32], ids: &mut Vec<i32>) -> R {
        let Some(e) = &self.words else { return Ok(()) };
        ids.extend(e.rows(toks)?.chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])));
        Ok(())
    }

    /// Type of those rows for embed_value (ferrix.cu).
    pub(super) fn rows_type(&self) -> i32 { self.words.as_ref().map_or(0, |e| e.dtype.ggml()) }

    /// Where those rows are in `tok`, in a step with one token of each of `n` requests (Engine::decode_rows).
    pub(super) fn rows_at(&self, n: usize) -> usize { 3 * n + self.q4.as_ref().map_or(0, |q| usize::from(q.drafts.is_some()) + n * qwen4::WORDS) }

    /// Address of the rows: of a step, from value `at` of `tok` on, or of a prompt call.
    pub(super) fn sent_rows(&self, b: &Bufs, at: Option<usize>) -> u64 {
        let s = &self.gpu.stream;
        at.map_or_else(|| b.dq.device_ptr(s).0, |at| b.tok.device_ptr(s).0 + at as u64 * 4)
    }
}
