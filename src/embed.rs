//! The embedding table of a model with experts stays in RAM. The CPU looks up the rows of the tokens at hand and sends them along with the ids, so on the card
//! there is room for 4 to 7 more experts per layer.
use super::*;

pub struct Embed { bytes: Vec<u8>, dtype: Dtype, k: usize }

/// The values of IQ4_NL (NL_VALUES in ferrix.cu).
const NL: [f32; 16] = [-127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.];

impl Embed {
    /// Whether this file covers the type. shortcut: the others stay on the card; add them when a file with experts has one.
    pub fn takes(dtype: Dtype) -> bool { matches!(dtype, Dtype::Q8_0 | Dtype::Iq4Nl) }

    /// A table with rows of `k` values.
    pub fn new(bytes: Vec<u8>, dtype: Dtype, k: usize) -> Self { Self { bytes, dtype, k } }

    /// Put the row of each token behind `to`, in fp32. Scale times integer is exact there, so the values are those that a card computes.
    pub fn rows(&self, toks: &[i32], to: &mut Vec<f32>) -> R {
        let len = self.dtype.bytes(self.k);
        for &t in toks {
            let row = usize::try_from(t).ok().and_then(|t| self.bytes.get(t * len..(t + 1) * len)).ok_or_else(|| format!("token {t} is not in the embedding table"))?;
            for b in row.chunks_exact(self.dtype.bytes(32)) {
                let (d, q) = (crate::weights::f16_value(u16::from_le_bytes([b[0], b[1]])) as f32, &b[2..]);
                if self.dtype == Dtype::Q8_0 { to.extend(q.iter().map(|&q| d * f32::from(q as i8))); }
                else { for high in [0, 4] { to.extend(q.iter().map(|&q| d * NL[usize::from(q >> high & 15)])); } }
            }
        }
        Ok(())
    }
}

impl Core {
    /// Send the rows of the tokens of a prompt call to the card, if the table is in RAM: into `dq`, a buffer of the DeltaNet, which is free until the first layer.
    pub(super) fn send_rows(&self, b: &mut Bufs, toks: &[i32]) -> R {
        let Some(e) = &self.words else { return Ok(()) };
        let mut rows = Vec::with_capacity(toks.len() * e.k);
        e.rows(toks, &mut rows)?;
        self.gpu.put_verified("embeddings", &rows, &mut b.dq)
    }

    /// The rows of the tokens of a step go to the card behind its `ids`.
    pub(super) fn add_rows(&self, toks: &[i32], ids: &mut Vec<i32>) -> R {
        let Some(e) = &self.words else { return Ok(()) };
        let mut rows = Vec::with_capacity(toks.len() * e.k);
        e.rows(toks, &mut rows)?;
        ids.extend(rows.iter().map(|x| x.to_bits() as i32));
        Ok(())
    }

    /// Where those rows are in `tok`, in a step with one token of each of `n` requests (Engine::decode_rows).
    pub(super) fn rows_at(&self, n: usize) -> usize { 3 * n + self.q4.as_ref().map_or(0, |q| usize::from(q.drafts.is_some()) + n * qwen4::WORDS) }

    /// Address of the rows: of a step, from value `at` of `tok` on, or of a prompt call.
    pub(super) fn sent_rows(&self, b: &Bufs, at: Option<usize>) -> u64 {
        let s = &self.gpu.stream;
        at.map_or_else(|| b.dq.device_ptr(s).0, |at| b.tok.device_ptr(s).0 + at as u64 * 4)
    }
}
