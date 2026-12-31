//! Qwen4 (GGUF architecture `qwen4exp`): the DeltaNet, the attention and the experts of the Qwen3.5 MoE, and three parts of its own.
//!
//! The residual is four streams. In front of every block a hyper-connection makes one input from them and decides how much of the block's output each takes.
//! In front of one layer every stream takes in what a table has for the last two and three tokens (n-grams). With 160 million rows it stays in RAM, or in the
//! file where RAM has no room for it: the CPU looks the rows of a call up before it launches anything, so the card never waits for them.
//! From ALL_KEYS tokens on, a token attends to the groups of four tokens that an index with a small key per group picks for it.
use super::*;
use crate::gguf::Meta;
use memmap2::Mmap;
use crate::watch::InRam;
use std::sync::Arc;

/// What the kernels cover: streams of the residual, and values of each; rows of `down` that go into the mix (HC_RANK in ferrix.cu).
pub(super) const STREAMS: usize = 4;
const WIDE: usize = 2048;
const RANK: usize = 256;
/// Rows of a `down` matrix on the card: those, one per stream for the injection, and zeros up to a number that the quantized kernels take.
pub(super) const LOW: usize = 272;
/// Parts of a product with `down` in a decode step, and values of a row that a block of hc_up_mix makes (both in ferrix.cu).
const HC_PARTS: usize = 4;
const HC_V: usize = 32;
/// Rows that the n-gram table has for a token, and values of a row.
const HEADS: usize = 16;
const VALUES: usize = 128;
pub(super) const TABLE: &str = "model.language_model.ngram_embedding.weight";
/// The 32-bit words of a token's rows in a table of this type.
pub(super) fn words(table: Dtype) -> usize { HEADS * table.bytes(VALUES) / 4 }
/// Rows in front of a token that the convolution of the n-gram layer reads (NG_PAST in ferrix.cu).
pub(super) const PAST: usize = 9;
/// Most tokens in front of and with one that it attends to without the index: 512 groups and up to three behind them (QSA_KEEP in ferrix.cu).
pub(super) const ALL_KEYS: usize = 2051;
/// Values of a group's key, and small query heads of a token.
const INDEX: usize = 128;
const INDEX_HEADS: usize = 4;
/// Groups that a block of qsa_score takes.
const PART: usize = 1024;

#[derive(Clone, Debug, PartialEq, Hash)]
pub struct Cfg {
    /// the layer that the n-grams come in front of
    pub(super) layer: usize,
    /// of the hash: a factor per token, and for each of the 16 rows a size and an offset in the table
    factors: [u64; 3],
    sizes: Vec<u64>,
    offsets: Vec<u64>,
    /// ends a text: n-grams do not reach over it
    end: u32,
}

impl Cfg {
    pub(super) fn read(m: &Meta) -> R<Self> {
        let get = |k: &str| m.get(&format!("qwen4exp.{k}")).ok_or_else(|| format!("GGUF: missing qwen4exp.{k}"));
        let list = |k: &str| -> R<Vec<u64>> { Ok(get(k)?.as_array().and_then(|a| a.iter().map(Value::as_u64).collect()).ok_or_else(|| format!("GGUF: {k} is not a list of counts"))?) };
        let fixed = [("embedding_length", WIDE), ("hyper_connection.count", STREAMS), ("hyper_connection.low_rank", RANK), ("attention.indexer.head_count", INDEX_HEADS), ("attention.indexer.key_length", INDEX),
            ("attention.indexer.top_k", 2048), ("ple.ngram_size", 3), ("ple.heads_per_ngram", HEADS / 2), ("ple.conv_kernel", 4), ("embedding_length_per_layer_input", VALUES)];
        for (k, want) in fixed {
            if get(k)?.as_u64() != Some(want as u64) { return Err(format!("GGUF: {k} is {}, the kernels for Qwen4 take {want} only", get(k)?).into()); }
        }
        if list("attention.compress_ratios")?.iter().any(|r| ![0, 4].contains(r)) { return Err("GGUF: the kernels for Qwen4 compress four tokens into a key, no other number".into()); }
        let (layers, factors) = (list("ple.layers")?, list("ple.layer_multipliers")?);
        let (&[layer], Ok(factors)) = (&layers[..], factors.try_into()) else { return Err(format!("GGUF: n-grams in front of layers {layers:?}: supported is one layer, with three factors").into()) };
        let (sizes, offsets) = (list("ple.head_vocab_sizes")?, list("ple.head_offsets")?);
        if sizes.len() != HEADS || offsets.len() != HEADS || sizes.contains(&0) { return Err("GGUF: the n-gram table needs 16 sizes and offsets".into()); }
        Ok(Self { layer: layer as usize, factors, sizes, offsets, end: get("ple.eos_token_id")?.as_u64().ok_or("GGUF: ple.eos_token_id")? as u32 })
    }

    /// Row `i` of the 16 that the table has for token `p` of `log`: the first 8 are for it and the token before, the others for one more. In front of the
    /// text, and in front of an end of text, all tokens count as ends of text.
    fn row(&self, log: &[u32], p: usize, i: usize) -> usize {
        let one = if p > 0 { log[p - 1] } else { self.end };
        let two = if p > 1 && one != self.end { log[p - 2] } else { self.end };
        let part = |t: u32, i: usize| u64::from(t).wrapping_mul(self.factors[i]);
        let x = part(log[p], 0) ^ part(one, 1) ^ if i < HEADS / 2 { 0 } else { part(two, 2) };
        (x % self.sizes[i] + self.offsets[i]) as usize
    }
}

/// The n-gram table, as it is in the file.
pub(super) struct Table { dtype: Dtype, rows: Rows }
enum Rows { Ram(Arc<InRam>), File(Mmap, usize) }

/// Threads that read rows of a table that is not in RAM.
const READERS: usize = 32;

impl Table {
    /// Into RAM, if it has room for all of it and more, `aside` for one thing. The experts have theirs by now: a token reads far more of those.
    fn load(st: &Weights, c: &Cfg, aside: usize) -> R<Self> {
        let name = TABLE;
        let t = st.tensors.get(name).ok_or("GGUF: no per_layer_token_embd.weight; it is in the second file of the model")?;
        let rows = (0..HEADS).map(|i| c.sizes[i] + c.offsets[i]).max().unwrap_or(0) as usize;
        if !super::embed::Embed::takes(t.dtype) || t.shape.len() != 2 || t.shape[1] != VALUES || t.shape[0] < rows { return Err(format!("{name}: expected IQ4_NL or Q8_0 [{rows} or more, {}], got {:?} {:?}", VALUES, t.dtype, t.shape).into()); }
        let (t0, from) = (Instant::now(), st.bytes(name).unwrap());
        let tight = moe::ram_tight(from.len());
        let ram = moe::ram_free().is_none_or(|free| free >= from.len() + aside + moe::RAM_LEFT);
        let (path, at) = st.place(name).unwrap();
        let all = if ram { Rows::Ram(Arc::new(InRam::of(from, (path, at), |part| if tight { st.let_go(part) })?)) } else { Rows::map(path, at as usize)? };
        eprintln!("ferrix: n-gram table of {} MiB {}", from.len() >> 20, if ram { format!("in RAM, read in {:.1} s", t0.elapsed().as_secs_f64()) } else { "read from the file when it is needed: RAM has no room for it".into() });
        Ok(Self { dtype: t.dtype, rows: all })
    }

    /// Of a token.
    pub(super) fn words(&self) -> usize { words(self.dtype) }

    /// Put `words` for each token of `log` from `from` on behind `to`.
    fn look_up(&self, c: &Cfg, log: &[u32], from: usize, to: &mut Vec<i32>) {
        let start = to.len();
        to.resize(start + (log.len() - from) * self.words(), 0);
        let (to, per) = (&mut to[start..], self.words() / HEADS);
        let row = |i: usize| c.row(log, from + i / HEADS, i % HEADS) * per * 4;
        let fill = |table: &[u8], first: usize, to: &mut [i32]| for (i, to) in to.chunks_exact_mut(per).enumerate() {
            let at = row(first + i);
            for (to, b) in to.iter_mut().zip(table[at..at + per * 4].chunks_exact(4)) { *to = i32::from_le_bytes([b[0], b[1], b[2], b[3]]); }
        };
        match &self.rows {
            Rows::Ram(all) => for (i, to) in to.chunks_exact_mut(per).enumerate() { for (to, x) in to.iter_mut().zip(all.from(row(i), per)) { *to = x as i32; } },
            // each row is a read of its own, so as many as the disk takes at a time
            Rows::File(map, at) => {
                let some = (to.len() / per).div_ceil(READERS);
                std::thread::scope(|s| for (i, to) in to.chunks_mut(some * per).enumerate() { let fill = &fill; s.spawn(move || fill(&map[*at..], i * some, to)); });
            }
        }
    }
}

impl Rows {
    fn map(path: &Path, at: usize) -> R<Self> {
        // SAFETY: as for the other weights, the file must not change while the model runs
        let map = unsafe { Mmap::map(&std::fs::File::open(path)?)? };
        #[cfg(unix)]
        map.advise(memmap2::Advice::Random)?;
        Ok(Self::File(map, at))
    }
}

/// The matrices of a hyper-connection. The weight of its norm is where other models have that of the block's norm.
pub(super) struct Hc { down: W, up: W }

impl Hc {
    pub(super) fn new(down: W, up: W) -> R<Self> {
        if down.dtype != Dtype::Q8_0 || !matches!(up.dtype, Dtype::Q8_0 | Dtype::Q4K) { return Err(format!("the kernels for the hyper-connections of Qwen4 take `down` in Q8_0 and `up` in Q8_0 or Q4_K, on a card with tensor cores; got {:?} and {:?}", down.dtype, up.dtype).into()); }
        Ok(Self { down, up })
    }
    pub(super) fn bytes(&self) -> usize { self.down.bytes() + self.up.bytes() }
    pub(super) fn both(&self) -> [&W; 2] { [&self.down, &self.up] }
}

/// The index of a full-attention layer.
pub(super) struct Index { pub q: W, pub k: W, pub q_norm: CudaSlice<f32>, pub k_norm: CudaSlice<f32> }

pub(super) struct Ngram { pub key: W, pub value: W, pub norm_key: CudaSlice<f32>, pub norm_query: CudaSlice<f32>, pub norm_out: CudaSlice<f32>, pub conv: CudaSlice<f32> }

struct Kernels {
    norm: CudaFunction, low: CudaFunction, mix: CudaFunction, down: CudaFunction, up_mix: [CudaFunction; 2],
    rows: CudaFunction, gate: CudaFunction, conv: CudaFunction, past: CudaFunction, conv_step: CudaFunction,
    query: CudaFunction, pool: CudaFunction, pool_s: CudaFunction, score: CudaFunction, score_s: CudaFunction, mask: CudaFunction, list: CudaFunction,
    attn: CudaFunction, dec_part: CudaFunction, dec_merge: CudaFunction,
}

/// What a Qwen4 model has beside its layers.
pub(super) struct Parts {
    k: Kernels,
    /// the hyper-connection in front of the lm_head
    top: Hc,
    ngram: Ngram,
    pub(super) table: Table,
}

impl Parts {
    pub(super) fn new(gpu: &Gpu, st: &Weights, c: &Cfg, (top, ngram): (Hc, Ngram), aside: usize) -> R<Self> {
        let f = |n: &str| gpu.func(n);
        let k = Kernels {
            norm: f("hc_norm")?, low: f("hc_low")?, mix: f("hc_mix")?, down: f("hc_down")?, up_mix: [f("hc_up_mix")?, f("hc_up_mix_q4")?],
            rows: f("ngram_rows")?, gate: f("ngram_gate")?, conv: f("ngram_conv")?, past: f("ngram_past")?, conv_step: f("ngram_step")?,
            query: f("qsa_query")?, pool: f("qsa_pool")?, pool_s: f("qsa_pool_s")?, score: f("qsa_score")?, score_s: f("qsa_score_s")?, mask: f("qsa_mask")?, list: f("qsa_list")?,
            attn: f("attn_fa_picks")?, dec_part: f("qsa_dec_part_s")?, dec_merge: f("qsa_dec_merge_s")?,
        };
        k.attn.set_attribute(cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, FA_SMEM as i32)?;
        Ok(Self { k, top, ngram, table: Table::load(st, c, aside)? })
    }
}

/// Where the key of the group of token `pos` is behind the K.
pub(super) fn group_at(pos: usize) -> usize { pos / 4 * INDEX }
/// Values behind the K of `ctx` tokens: the keys of their groups, and the raw keys of the last two groups.
pub(super) fn index_len(ctx: usize) -> usize { (ctx / 4 + 8) * INDEX }

/// Where the rows in front of a call are that the convolution of the n-gram layer needs.
pub(super) enum Past<'a, 'b> {
    /// a prompt call: those of its slots, with the states to save on the way
    Call(&'a mut [Of<'b>]),
    /// a token of each request: the address of every slot's
    Step(&'a CudaSlice<u64>),
}

impl Engine {
    /// The tokens `toks` stand from position `pos` of slot `slot` on. Qwen4: put the table's rows for them behind `ids`, with which they go to the card.
    pub(super) fn look_up(&mut self, slot: usize, toks: &[u32], pos: usize, ids: &mut Vec<i32>) {
        let (q4, log) = (self.core.q4.as_ref().zip(self.core.cfg.q4.as_ref()), &mut self.slots[slot].log);
        if q4.is_none() && self.draft.is_none() { return; }
        log.resize(pos, q4.map_or(0, |(_, c)| c.end));
        log.extend_from_slice(toks);
        if let Some((q, c)) = q4 { q.table.look_up(c, log, pos, ids); }
    }
}

impl Parts {
    /// The n-gram table, if it is in RAM.
    pub(super) fn in_ram(&self) -> Option<Arc<InRam>> { if let Rows::Ram(all) = &self.table.rows { Some(all.clone()) } else { None } }

    /// The two fp16 matrices that a decode step runs in one launch.
    pub(super) fn pair(&self) -> Vec<&W> { vec![&self.ngram.key, &self.ngram.value] }
}

impl Core {
    fn q4(&self) -> R<&Parts> { Ok(self.q4.as_ref().ok_or("not a Qwen4 model")?) }

    /// Add the output of a block (`tmp`, if `add`) to the streams and make the input of the next one from them: `xn`, or `last_n` for the lm_head. `to` is the
    /// hyper-connection for that and the weight of its norm. For `n` tokens, those of a prompt call from row `at` on, or with `step` one of each request.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn hyper(&self, b: &mut Bufs, add: bool, to: Option<(&CudaSlice<f32>, &Hc)>, at: usize, n: usize, step: bool, last: bool) -> R {
        if !add && to.is_none() { return Ok(()); }
        let (k, s, prof, none) = (&self.q4()?.k, &self.gpu.stream, &self.prof, 0u64);
        let Bufs { h, tmp, lo, conv: xw, qkv: gate, mg, xn, last_n, .. } = b;
        let h = h.device_ptr(s).0 + (at * STREAMS * WIDE * 4) as u64;
        let x = if add { tmp.device_ptr(s).0 } else { none };
        let (y, w) = to.map_or((none, none), |t| (xw.device_ptr(s).0, t.0.device_ptr(s).0));
        let (ld, eps, rows) = (LOW as i32, self.cfg.eps, n as i32);
        prof.timed(&self.gpu, "hc.add+norm", (n * STREAMS * WIDE * 10) as u64, 0, || launch!(self.gpu, k.norm, (n, STREAMS), 256, 0; &h, &x, &*lo, &y, &w, &ld, &eps))?;
        let Some((_, hc)) = to else { return Ok(()) };
        let xn = if last { last_n } else { xn };
        if step {
            // `gate` holds the parts of the sums of `down`
            prof.timed(&self.gpu, "hc.down", hc.down.bytes() as u64, (2 * n * hc.down.n * hc.down.k) as u64, || launch!(self.gpu, k.down, (HC_PARTS, LOW / 16), 128, 0; &*xw, &hc.down.buf, &mut *gate, &ld, &rows))?;
            return prof.timed(&self.gpu, "hc.up+mix", hc.up.bytes() as u64, (2 * n * hc.up.n * hc.up.k) as u64, || launch!(self.gpu, k.up_mix[usize::from(hc.up.dtype == Dtype::Q4K)], (WIDE / HC_V, 1), 128, 0; &*gate, &mut *lo, &hc.up.buf, &*xw, &mut *xn, &ld, &rows));
        }
        self.gemm("hc.down", xw, &hc.down, lo, n)?;
        prof.timed(&self.gpu, "hc.low", (n * RANK * 4) as u64, 0, || launch!(self.gpu, k.low, (n, 1), 256, 0; &*lo, &mut *mg, &ld))?;
        self.gemm("hc.up", mg, &hc.up, gate, n)?;
        prof.timed(&self.gpu, "hc.mix", (n * STREAMS * WIDE * 4) as u64, 0, || launch!(self.gpu, k.mix, (n, 1), 256, 0; &*xw, &*gate, &mut *xn))
    }

    /// `conv` = the RMSNorm of every stream of `n` rows of `h` from row `at` on, with the weights `w`.
    pub(super) fn hyper_norm(&self, b: &mut Bufs, w: &CudaSlice<f32>, at: usize, n: usize) -> R {
        let (k, none, ld, eps) = (&self.q4()?.k, 0u64, LOW as i32, self.cfg.eps);
        let h = b.h.device_ptr(&self.gpu.stream).0 + (at * STREAMS * WIDE * 4) as u64;
        self.prof.timed(&self.gpu, "hc.add+norm", (n * STREAMS * WIDE * 6) as u64, 0, || launch!(self.gpu, k.norm, (n, STREAMS), 256, 0; &h, &none, &b.lo, &mut b.conv, w, &ld, &eps))
    }

    /// Between the mixer and the experts of a layer.
    pub(super) fn hyper_mid(&self, b: &mut Bufs, l: &Layer, n: usize, step: bool) -> R {
        let hc = l.hc.as_ref().ok_or("a layer without hyper-connections")?;
        self.hyper(b, true, Some((&l.post_norm, &hc[1])), 0, n, step, false)
    }

    /// The output of the last block goes into the streams.
    pub(super) fn hyper_add(&self, b: &mut Bufs, n: usize) -> R { self.hyper(b, true, None, 0, n, false, false) }

    /// The input of the lm_head: `last_n` from row `at` of a prompt call, or `xn` for a token of each request.
    pub(super) fn hyper_top(&self, b: &mut Bufs, at: Option<usize>, n: usize) -> R {
        self.hyper(b, false, Some((&self.final_norm, &self.q4()?.top)), at.unwrap_or(0), n, true, at.is_some())
    }

    /// From layer `li` - 1, whose output is still to be added with `add`, to the input of layer `li`.
    pub(super) fn enter(&self, b: &mut Bufs, li: usize, add: bool, n: usize, past: Past) -> R {
        let (l, step) = (&self.layers[li], !matches!(past, Past::Call(..)));
        let first = Some((&l.in_norm, &l.hc.as_ref().ok_or("a layer without hyper-connections")?[0]));
        if self.cfg.q4.as_ref().is_none_or(|c| c.layer != li) { return self.hyper(b, add, first, 0, n, step, false); }
        self.hyper(b, add, None, 0, n, step, false)?;
        self.ngram(b, n, past)?;
        self.hyper(b, false, first, 0, n, step, false)
    }

    /// The n-gram layer. The table's rows are behind the ids in `tok`.
    fn ngram(&self, b: &mut Bufs, n: usize, past: Past) -> R {
        let (q, s, prof, eps) = (self.q4()?, &self.gpu.stream, &self.prof, self.cfg.eps);
        let (k, g, step, wide) = (&q.k, &q.ngram, !matches!(past, Past::Call(..)), STREAMS * WIDE);
        let (rows, kind) = (b.tok.device_ptr(s).0 + (if step { self.words_at(n) } else { n } * 4) as u64, q.table.dtype.ggml());
        prof.timed(&self.gpu, "ngram.rows", (n * q.table.words() * 4) as u64, 0, || launch!(self.gpu, k.rows, (n, 1), 256, 0; &rows, &mut b.tmp, &kind))?;
        if step { self.gemv_q("ngram.key+value", false, &b.tmp, &[&g.key, &g.value], &[&b.qkv, &b.xn], n)?; }
        else { self.gemm("ngram.key", &b.tmp, &g.key, &mut b.qkv, n)?; self.gemm("ngram.value", &b.tmp, &g.value, &mut b.xn, n)?; }
        prof.timed(&self.gpu, "ngram.gate", (n * wide * 12) as u64, 0, || launch!(self.gpu, k.gate, (n, STREAMS), 256, 0; &mut b.h, &b.qkv, &b.xn, &mut b.conv, &g.norm_key, &g.norm_query, &g.norm_out, &eps))?;
        match past {
            Past::Call(of) => {
                for o in of.iter_mut() {
                    let LState::Lin { conv: past, .. } = &mut *o.st else { return Err("no state for the n-gram layer".into()) };
                    // the rows of its prompt. SAFETY: both are gone before `b`
                    let (n, mut h, y) = unsafe { (o.t, Lent(lend(&b.h, o.row * wide..(o.row + o.t) * wide)), Lent(lend(&b.conv, o.row * wide..(o.row + o.t) * wide))) };
                    let ti = n as i32;
                    prof.timed(&self.gpu, "ngram.conv", (n * wide * 10) as u64, 0, || launch!(self.gpu, k.conv, (div_ceil(n * wide, 256).min(4096), 1), 256, 0; &mut h.0, &y.0, &*past, &g.conv, &ti))?;
                    let roll = |to: &mut CudaSlice<u16>, t: usize| { let t = t as i32; prof.timed(&self.gpu, "ngram.past", (PAST * wide * 4) as u64, 0, || launch!(self.gpu, k.past, (wide / 256, 1), 256, 0; &y.0, to, &t)) };
                    roll(past, n)?;
                    let last = self.cfg.states() - 1;
                    for (j, &(at, i)) in o.at.iter().enumerate() {
                        let mut to = self.save_to(&o.saved[i], last, j)?;
                        roll(&mut to.0.0, at)?;
                        self.gpu.stream.memset_zeros(&mut to.1.0)?;
                        self.stow(&mut o.saved[i], last, j)?;
                    }
                }
                Ok(())
            }
            Past::Step(past) => {
                let (slot, run) = (b.tok.slice(2 * n..3 * n), b.tok.slice(if self.drafts.is_some() { 3 * n..4 * n } else { 0..n }));
                prof.timed(&self.gpu, "ngram.conv", (n * wide * PAST * 4) as u64, 0, || match self.drafts.as_ref().and_then(|d| d.q4.as_ref()) {
                    Some([f, _]) => launch!(self.gpu, f, (wide / 256, n), 256, 0; &mut b.h, &b.conv, past, &g.conv, &slot, &run),
                    None => launch!(self.gpu, k.conv_step, (wide / 256, n), 256, 0; &mut b.h, &b.conv, past, &g.conv, &slot),
                })
            }
        }
    }

    /// The products of the index with the `t` rows of a prompt call: raw keys in `dn` and, with `ask`, raw queries in `z`.
    pub(super) fn index_in(&self, ix: &Index, b: &mut Bufs, t: usize, ask: bool) -> R {
        if self.max_ctx <= ALL_KEYS { return Ok(()); }
        self.gemm("index.k_proj", &b.xn, &ix.k, &mut b.dn, t)?;
        if ask { self.gemm("index.q_proj", &b.xn, &ix.q, &mut b.z, t)?; }
        Ok(())
    }

    /// Behind `index_in`, for the `t` tokens of a prompt in the rows from `row` on: store the keys of their groups behind the K in `kc`. True: some of them do not attend to all in front of them, and `dk` has a bit
    /// for every group that they do attend to. Without `full` nothing attends to anything.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn index_rows(&self, ix: &Index, b: &mut Bufs, kc: &CudaSlice<u16>, row: usize, t: usize, pos0: usize, full: bool) -> R<bool> {
        if self.max_ctx <= ALL_KEYS { return Ok(false); }
        if pos0 % 4 != 0 { return Err(format!("a prompt call from position {pos0} on: it must be a multiple of 4").into()); }
        let (k, s, prof, eps, ctx) = (&self.q4()?.k, &self.gpu.stream, &self.prof, self.cfg.eps, pos0 + t);
        let (mc, kvh, p0, ti, rot, none) = (self.max_ctx as i32, self.cfg.kv_heads as i32, pos0 as i32, t as i32, self.cfg.rot_dim as i32, 0u64);
        let (raw, asked) = (b.dn.device_ptr(s).0 + (row * INDEX * 2) as u64, b.z.device_ptr(s).0 + (row * INDEX_HEADS * INDEX * 2) as u64);
        prof.timed(&self.gpu, "index.pool", (t * INDEX * 3) as u64, 0, || launch!(self.gpu, k.pool, (t / 4 + 1, 1), INDEX, 0; &raw, kc, &mc, &kvh, &ix.k_norm, &p0, &ti, &self.inv_freq, &rot, &eps))?;
        if !full || ctx <= ALL_KEYS { return Ok(false); }
        prof.timed(&self.gpu, "index.query", (t * INDEX_HEADS * INDEX * 4) as u64, 0, || launch!(self.gpu, k.query, (t * INDEX_HEADS, 1), INDEX, 0; &asked, &ix.q_norm, &none, &p0, &self.inv_freq, &rot, &eps))?;
        // the DeltaNet's buffers are free here: scores in `dq`, for as many tokens at a time as it holds
        let (groups, stride) = (ctx / 4, mask_bytes(ctx));
        let (some, ld, st) = ((b.dq.len() / groups).min(t), groups as i32, stride as i32);
        for at in (0..t).step_by(some) {
            let (n, p) = (some.min(t - at), (pos0 + at) as i32);
            let (q, mask) = (asked + (at * INDEX_HEADS * INDEX * 2) as u64, b.dk.device_ptr(s).0 + (at * stride) as u64);
            prof.timed(&self.gpu, "index.score", (groups * INDEX * 2 + n * groups * 4) as u64, (2 * n * groups * INDEX_HEADS * INDEX) as u64, || launch!(self.gpu, k.score, (div_ceil(groups, PART), n), 256, 0; &q, kc, &mut b.dq, &mc, &kvh, &p, &ld))?;
            prof.timed(&self.gpu, "index.pick", (n * groups * 20) as u64, 0, || launch!(self.gpu, k.mask, (n, 1), 256, 0; &b.dq, &mask, &p, &ld, &st))?;
        }
        Ok(true)
    }

    /// attn_flash for the groups that `index_rows` picked.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attn_picks(&self, q: &CudaSlice<u16>, picks: &CudaSlice<f32>, kc: &CudaSlice<u16>, vc: &CudaSlice<u16>, out: &mut CudaSlice<u16>, pos0: usize, t: usize) -> R {
        let (p0, mc, ti, nhi, st, (groups, per)) = (pos0 as i32, self.max_ctx as i32, t as i32, self.cfg.heads as i32, mask_bytes(pos0 + t) as i32, self.cfg.head_groups());
        launch!(self.gpu, self.q4()?.k.attn, (div_ceil(t, FA_ROWS), groups as usize), 256, FA_SMEM; q, kc, vc, &mut *out, &p0, &mc, &ti, &nhi, &ATTN_SCALE, &per, picks, &st)
    }

    /// For a token of each request: the query of the index (`z`), and its key into the group of the slot's cache that it belongs to.
    pub(super) fn index_keys(&self, ix: &Index, bt: &Batch, b: &Bufs, li: usize, n: usize) -> R {
        if self.max_ctx <= ALL_KEYS { return Ok(()); }
        let (k, prof, eps) = (&self.q4()?.k, &self.prof, self.cfg.eps);
        let (mc, kvh, rot) = (self.max_ctx as i32, self.cfg.kv_heads as i32, self.cfg.rot_dim as i32);
        let (pos, slot, kc) = (b.tok.slice(n..2 * n), b.tok.slice(2 * n..3 * n), &bt.tabs[li].0);
        let run = b.tok.slice(if self.drafts.is_some() { 3 * n..4 * n } else { 0..n });
        self.gemv_q("index.qk_proj", false, &b.xn, &[&ix.q, &ix.k], &[&b.z, &b.dn], n)?;
        prof.timed(&self.gpu, "index.pool", (n * INDEX * 3) as u64, 0, || match self.drafts.as_ref().and_then(|d| d.q4.as_ref()) {
            Some([_, f]) => launch!(self.gpu, f, (n, 1), INDEX, 0; &b.dn, kc, &mc, &kvh, &ix.k_norm, &pos, &slot, &run, &self.inv_freq, &rot, &eps),
            None => launch!(self.gpu, k.pool_s, (n, 1), INDEX, 0; &b.dn, kc, &mc, &kvh, &ix.k_norm, &pos, &slot, &self.inv_freq, &rot, &eps),
        })
    }

    /// The attention of a token of each request after `index_keys` (the buffers that this writes are nobody else's; a launch takes their address): whoever has more than ALL_KEYS tokens attends to the groups that the index picks. False: this context has none.
    pub(super) fn index_step(&self, ix: &Index, bt: &mut Batch, b: &Bufs, li: usize, n: usize) -> R<bool> {
        if self.max_ctx <= ALL_KEYS { return Ok(false); }
        let (k, prof, eps, groups) = (&self.q4()?.k, &self.prof, self.cfg.eps, self.max_ctx / 4);
        let (mc, kvh, rot, ld, zero) = (self.max_ctx as i32, self.cfg.kv_heads as i32, self.cfg.rot_dim as i32, groups as i32, 0i32);
        let (pos, slot) = (b.tok.slice(n..2 * n), b.tok.slice(2 * n..3 * n));
        let (kc, vc) = (&bt.tabs[li].0, &bt.tabs[li].1);
        prof.timed(&self.gpu, "index.query", (n * INDEX_HEADS * INDEX * 4) as u64, 0, || launch!(self.gpu, k.query, (n * INDEX_HEADS, 1), INDEX, 0; &b.z, &ix.q_norm, &pos, &zero, &self.inv_freq, &rot, &eps))?;
        prof.timed(&self.gpu, "index.score", 0, 0, || launch!(self.gpu, k.score_s, (div_ceil(groups, PART), n), 256, 0; &b.z, kc, &b.dq, &mc, &kvh, &pos, &slot, &ld))?;
        prof.timed(&self.gpu, "index.pick", 0, 0, || launch!(self.gpu, k.list, (n, 1), 256, 0; &b.dq, &b.dk, &pos, &ld))?;
        let (nhi, len, (heads, per)) = (self.cfg.heads as i32, dec_part_len(self.cfg.heads) as i32, self.cfg.head_groups());
        prof.timed(&self.gpu, "attn.dec_part", 0, 0, || launch!(self.gpu, k.dec_part, (div_ceil(ALL_KEYS, DEC_SPLIT_KEYS), n * heads as usize), 256, 0; &b.q, kc, vc, &mut bt.part, &pos, &slot, &mc, &heads, &len, &ATTN_SCALE, &per, &b.dk))?;
        prof.timed(&self.gpu, "attn.dec_merge", 0, 0, || launch!(self.gpu, k.dec_merge, (self.cfg.heads, n), 256, 0; &bt.part, &b.att, &pos, &nhi, &len))?;
        Ok(true)
    }
}

/// Bytes of the picks of a token in a call that ends at `ctx`: one for the 8 groups of a key tile of the attention kernel, in whole words.
fn mask_bytes(ctx: usize) -> usize { ctx.div_ceil(128) * 4 }
/// Longest context for which `dk` holds the picks of a prompt call, by the DeltaNet value heads.
/// shortcut: a quarter of what the model was trained for; no card that this engine runs on has the memory for the KV cache of more
pub(super) fn most_ctx(lin_heads: usize) -> usize { lin_heads * LIN_DK * 2 * 32 }

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Cfg { Cfg { layer: 1, factors: [23703573157769, 20109073645365, 8052911324071], sizes: vec![101; HEADS], offsets: (0..HEADS as u64).map(|i| i * 101).collect(), end: 9 } }

    #[test]
    fn n_grams_stop_at_an_end_of_text() {
        let (c, log) = (cfg(), [5, 9, 7, 8, 6]);
        let x = |t: [u64; 3], i: usize| ((t[0] * c.factors[0]) ^ (t[1] * c.factors[1]) ^ if i < 8 { 0 } else { t[2] * c.factors[2] }) % 101 + i as u64 * 101;
        // the third token has the end of text in front of it, which hides the first; the end itself sees that one
        for (p, t) in [(0, [5, 9, 9]), (1, [9, 5, 9]), (2, [7, 9, 9]), (3, [8, 7, 9]), (4, [6, 8, 7])] { for i in 0..HEADS { assert_eq!(c.row(&log, p, i) as u64, x(t, i), "token {p} row {i}"); } }
    }

    #[test]
    fn rows_from_ram_and_from_the_file() {
        for (dtype, len) in [(Dtype::Iq4Nl, 72), (Dtype::Q8_0, 136)] {
            let (c, skip) = (cfg(), 100);
            let data: Vec<u8> = (0..skip + HEADS * 101 * len).map(|i| (i * 31 + i / 251) as u8).collect();
            let path = std::env::temp_dir().join(format!("ferrix-table-{len}-{}", std::process::id()));
            std::fs::write(&path, &data).unwrap();
            let log: Vec<u32> = (0..70).map(|i| i * i % 23).collect();
            let (mut a, mut b) = (vec![1, 2], vec![3]);
            Table { dtype, rows: Rows::Ram(Arc::new(InRam::of(&data[skip..], (&path, skip as u64), |_| {}).unwrap())) }.look_up(&c, &log, 3, &mut a);
            let file = Table { dtype, rows: Rows::map(&path, skip).unwrap() };
            file.look_up(&c, &log, 3, &mut b);
            assert_eq!((a.len(), &a[..2], &b[..1]), (2 + 67 * 4 * len, &[1, 2][..], &[3][..]));
            assert_eq!(a[2..], b[1..]);
            let at = skip + c.row(&log, 3, 1) * len;
            assert_eq!(a[2 + len / 4].to_le_bytes(), data[at..at + 4]);
            drop(file);
            std::fs::remove_file(path).unwrap();
        }
    }
}
