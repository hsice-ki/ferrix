//! The checkpoint's MTP layer (`mtp.*`): one attention layer that takes the model's final-normed hidden state at position P and the token at P+1 and
//! guesses the token at P+2. For `mtp-probe` only: nothing here changes what the model generates.
use super::*;

pub(super) struct Mtp {
    pub(super) layer: Layer,
    /// the layer's own KV cache: cell P pairs the hidden state at P with the token at P+1
    pub(super) st: LState,
    /// [hidden, 2 * hidden], reads [norm(embedding) | norm(hidden state)]
    pub(super) fc: W,
    pub(super) norm: CudaSlice<f32>,
    pub(super) pre_emb: CudaSlice<f32>,
    pub(super) pre_hid: CudaSlice<f32>,
}

impl Engine {
    /// Hidden states of the `t` rows of the last forward call: final-normed (fp16, what a draft reads) and before the final norm (fp32).
    pub fn mtp_rows(&mut self, t: usize) -> R<(Vec<u16>, Vec<f32>)> {
        let Engine { core: c, b, .. } = self;
        let n = t * c.cfg.hidden;
        c.rmsnorm_f("mtp.rows", &b.h.slice(0..n), &mut b.xn, &c.final_norm, t, c.cfg.hidden)?;
        let s = &c.gpu.stream;
        let rows = (s.clone_dtoh(&b.xn.slice(0..n))?, s.clone_dtoh(&b.h.slice(0..n))?);
        s.synchronize()?;
        Ok(rows)
    }

    /// Set the hidden state that the next draft reads; a forward call with logits leaves its own there.
    pub fn mtp_set_hidden(&mut self, row: &[u16]) -> R {
        let s = self.core.gpu.stream.clone();
        s.memcpy_htod(row, &mut self.b.last_n.slice_mut(0..row.len()))?;
        Ok(s.synchronize()?)
    }

    /// One draft step at KV cell `pos`, from the hidden state of position `pos` (see mtp_set_hidden) and the token `tok` of position pos + 1. Leaves
    /// the layer's own normed hidden state in its place, the input of a further step. With `guess`, also the logits of position pos + 2 and their
    /// argmax (read_token, read_logits). Uses the decode kernels, one row.
    pub fn mtp_draft(&mut self, tok: u32, pos: usize, guess: bool) -> R {
        let Engine { core: c, b, mtp, .. } = self;
        let m = mtp.as_mut().ok_or("the MTP layer is not loaded")?;
        if pos >= c.max_ctx { return Err(format!("mtp: cell {pos} is past the context of {} tokens", c.max_ctx).into()); }
        let hd = c.cfg.hidden;
        let (d, eps, zero) = (hd as i32, c.cfg.eps, 0i64);
        c.gpu.ids_upload_verified(&[tok as i32], &mut b.tok)?;
        launch!(c.gpu, c.k.embed, (1, 1), 256, 0; &c.embed.buf, &b.tok, &mut b.h, &d)?;
        // fc reads [embedding | hidden state], each normed on its own
        c.rmsnorm_f("mtp.norm_emb", &b.h.slice(0..hd), &mut b.xn, &m.pre_emb, 1, hd)?;
        let mut second = b.xn.slice_mut(hd..2 * hd);
        launch!(c.gpu, c.k.rmsnorm, (1, 1), 256, 0; &b.last_n, &zero, &mut second, &zero, &m.pre_hid, &d, &eps)?;
        c.gemm("mtp.fc", &b.xn, &m.fc, &mut b.tmp, 1)?;
        c.gpu.stream.memset_zeros(&mut b.h.slice_mut(0..hd))?;
        c.add_rms("mtp.in", &mut b.h, &b.tmp, &mut b.xn, &m.layer.in_norm, 1, hd)?;
        c.layer(&m.layer, &mut [Of { row: 0, t: 1, pos0: pos, st: &mut m.st, at: Vec::new(), saved: &mut [] }], b, 1, true, 0)?;
        c.add("mtp.add", &mut b.h, &b.tmp, hd)?;
        c.rmsnorm_f("mtp.norm", &b.h.slice(0..hd), &mut b.last_n, &m.norm, 1, hd)?;
        if guess { c.lm_head(b)?; }
        Ok(())
    }
}

/// What the layer guessed from cell `pos`: `g1` and its second choice for the token at pos + 2, `g2` (fed its own g1) for the token at pos + 3.
#[derive(Debug, Clone, Copy)]
pub struct Guess {
    pub pos: usize,
    pub g1: u32,
    pub second: u32,
    pub g2: u32,
}

/// Counts over the guesses whose target token exists. `n1` targets at pos + 2: `g1` right, `second` = right one is the second choice. `n2` targets at
/// pos + 3: `g2` right, `both` = g1 and g2 right.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Hits {
    pub n1: usize,
    pub g1: usize,
    pub second: usize,
    pub n2: usize,
    pub g2: usize,
    pub both: usize,
}

impl Hits {
    /// Score the guesses against `ids`, the tokens of prompt and generation.
    pub fn count(&mut self, ids: &[u32], guesses: &[Guess]) {
        for g in guesses {
            let Some(&next) = ids.get(g.pos + 2) else { continue };
            self.n1 += 1;
            self.g1 += usize::from(g.g1 == next);
            self.second += usize::from(g.second == next);
            let Some(&after) = ids.get(g.pos + 3) else { continue };
            self.n2 += 1;
            self.g2 += usize::from(g.g2 == after);
            self.both += usize::from(g.g1 == next && g.g2 == after);
        }
    }
}
