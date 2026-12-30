//! The embedding table of a model with experts stays in RAM. The CPU looks up the rows of the tokens at hand and sends them along with the ids, so on the card
//! there is room for 4 to 7 more experts per layer.
use super::*;
use crate::watch::InRam;

pub struct Embed { pub ram: std::sync::Arc<InRam>, dtype: Dtype, k: usize }

impl Embed {
    /// Whether embed_value (ferrix.cu) reads the type. shortcut: the others stay on the card; add them when a file with experts has one.
    pub fn takes(dtype: Dtype) -> bool { matches!(dtype, Dtype::Q8_0 | Dtype::Iq4Nl) }

    /// A table with rows of `k` values.
    pub fn new(ram: InRam, dtype: Dtype, k: usize) -> Self { Self { ram: ram.into(), dtype, k } }

    /// The rows of the tokens as the file has them: a fourth to a seventh of the bytes of fp32, which matters in a call of 4,096 tokens.
    pub fn rows(&self, toks: &[i32]) -> R<Vec<i32>> {
        let len = self.dtype.bytes(self.k);
        let mut to = Vec::with_capacity(toks.len() * len / 4);
        for &t in toks {
            let at = usize::try_from(t).ok().map(|t| t * len).filter(|at| at + len <= self.ram.len()).ok_or_else(|| format!("token {t} is not in the embedding table"))?;
            to.extend(self.ram.from(at, len / 4).map(|x| x as i32));
        }
        Ok(to)
    }
}

impl Core {
    /// Send the rows of the tokens of a prompt call to the card, if the table is in RAM: into `dq`, a buffer of the DeltaNet, which is free until the first layer.
    pub(super) fn send_rows(&self, b: &mut Bufs, toks: &[i32]) -> R {
        let Some(e) = &self.words else { return Ok(()) };
        let rows = e.rows(toks)?;
        if rows.len() > b.dq.len() { return Err("no room for the embeddings of a prompt call".into()); }
        // SAFETY: inside `dq`, which outlives it
        let mut to = Lent(unsafe { self.gpu.stream.upgrade_device_ptr::<i32>(b.dq.device_ptr(&self.gpu.stream).0, rows.len()) });
        self.gpu.put_verified("embeddings", &rows, &mut to.0)
    }

    /// The rows of the tokens of a step go to the card behind its `ids`.
    pub(super) fn add_rows(&self, toks: &[i32], ids: &mut Vec<i32>) -> R {
        let Some(e) = &self.words else { return Ok(()) };
        ids.extend(e.rows(toks)?);
        Ok(())
    }

    /// Type of those rows for embed_value (ferrix.cu).
    pub(super) fn rows_type(&self) -> i32 { self.words.as_ref().map_or(0, |e| e.dtype.ggml()) }

    /// Where those rows are in `tok`, in a step of `n` rows (Engine::decode_rows).
    pub(super) fn rows_at(&self, n: usize) -> usize { self.words_at(n) + if self.q4.is_some() { n * qwen4::WORDS } else { 0 } }

    /// Where what belongs to the rows of a step ends in `tok`: tokens, positions, slots, and with guesses Draft::begin.
    pub(super) fn words_at(&self, n: usize) -> usize { n * if self.drafts.is_some() { 4 } else { 3 } }

    /// Address of the rows: of a step, from value `at` of `tok` on, or of a prompt call.
    pub(super) fn sent_rows(&self, b: &Bufs, at: Option<usize>) -> u64 {
        let s = &self.gpu.stream;
        at.map_or_else(|| b.dq.device_ptr(s).0, |at| b.tok.device_ptr(s).0 + at as u64 * 4)
    }
}
