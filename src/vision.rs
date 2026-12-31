//! The picture part of Qwen3.5 and Qwen4: a vision transformer that makes of each 2 x 2 patches of a picture (picture.rs) one row that the model reads in the place
//! of a token's embedding. A Hugging Face folder has it beside the other weights, a GGUF model in a file of its own next to it, `mmproj*.gguf`.
//!
//! It runs in front of the prompt call that needs its rows, some blocks at a time, so that the answers of others go on. Its buffers are on the card while it runs;
//! with experts they get the memory of some, and else what the KV cache has left. Its matrices stay on the card where there is room for them. If not, every
//! picture brings them anew, a block at a time: the first one from the file, the next ones from page-locked memory, where RAM has room for them.
use super::*;
use cudarc::driver::CudaEvent;
use std::sync::Arc;
use crate::picture::{find, of_token, Picture, MOST, PATCH};

const P: &str = "model.visual.";
/// Rows of a GEMM call.
const SLICE: usize = 4096;
/// Bytes of a matrix that go to the card at once.
const RAW: usize = 8 << 20;
/// What stays free of the card's memory beside the buffers: the sampler and the like come later.
const SPARE: usize = 128 << 20;
/// Tokens of a picture for which the KV cache leaves room.
pub(super) const ROOM: usize = 1024;

struct Kernels { put: CudaFunction, start: CudaFunction, norm: CudaFunction, qkv: CudaFunction, attn: CudaFunction, add: CudaFunction, gelu: CudaFunction }

/// What stays on the card from the first picture on: norms, biases and the table of positions, by name, and the matrix that reads the pixels.
struct Small { all: CudaSlice<f32>, at: HashMap<String, std::ops::Range<usize>>, patch: W }

pub struct Tower {
    st: Arc<Weights>,
    k: Kernels,
    width: usize, heads: usize, inter: usize, blocks: usize, hidden: usize, side: usize,
    /// the token of the vocabulary that stands where a picture is
    pub(super) pad: u32,
    small: Option<Small>,
    /// all matrices, and how many blocks of them are there
    kept: Option<(CudaSlice<u8>, usize)>,
    /// with experts: where the buffers are
    space: Option<Space>,
    run: Option<Run>,
    /// tokens of the largest picture that fits
    pub most: usize,
    /// two parts of RAW bytes on their way to the card
    ram: Option<HostMem>,
    copy: Option<Stored>,
    /// the thread that makes that copy beside the first picture
    coming: Option<std::thread::JoinHandle<Result<(HostMem, Vec<u64>), String>>>,
}
impl Drop for Tower {
    fn drop(&mut self) { if let Some(t) = self.coming.take() { let _ = t.join(); } }
}

/// For a card that does not keep the matrices: all of them as it needs them, block after block in page-locked memory, and the `word_sum` of each block. `gpu`: with
/// a stream for copies beside other work.
struct Stored { ram: HostMem, sums: Vec<u64>, gpu: Gpu }

/// Make that from the file: fp16, with zeros up to `padded` rows and columns, as vis_put in ferrix.cu does.
fn store(st: &Weights, gpu: &Gpu, blocks: &[Vec<(String, usize, usize)>], bytes: usize) -> R<(HostMem, Vec<u64>)> {
    let (mut ram, mut at, mut sums) = (HostMem::quick(gpu, bytes)?, 0, Vec::new());
    for block in blocks {
        let from = at;
        for m in block {
            let ((dtype, file), row) = (matrix(st, m)?, 2 * padded(m.2));
            for (x, to) in file.chunks_exact(dtype.bytes(m.2)).zip(ram.bytes()[at..].chunks_exact_mut(row)) {
                let to = to.chunks_exact_mut(2);
                match dtype {
                    Dtype::F32 => for (x, to) in x.chunks_exact(4).zip(to) { to.copy_from_slice(&f16_bits(f32::from_le_bytes([x[0], x[1], x[2], x[3]])).to_le_bytes()); },
                    Dtype::Bf16 => for (x, to) in x.chunks_exact(2).zip(to) { to.copy_from_slice(&f16_bits(f32::from_le_bytes([0, 0, x[0], x[1]])).to_le_bytes()); },
                    _ => for (x, to) in x.chunks_exact(2).zip(to) { to.copy_from_slice(x); },
                }
            }
            at += padded(m.1) * row;
        }
        sums.push(moe::word_sum(&ram.bytes()[from..at], 0));
    }
    Ok((ram, sums))
}

/// Type and bytes of a matrix in the file.
fn matrix<'a>(st: &'a Weights, (name, n, k): &(String, usize, usize)) -> R<(Dtype, &'a [u8])> {
    let t = st.tensors.get(name).filter(|t| t.shape == [*n, *k] && [Dtype::Bf16, Dtype::F16, Dtype::F32].contains(&t.dtype)).ok_or_else(|| format!("{name}: missing, or not [{n}, {k}] in bf16, fp16 or fp32"))?;
    Ok((t.dtype, st.bytes(name).ok_or("a part of the file is gone")?))
}

/// A block on its way from there to the card.
struct Ahead { block: usize, end: CudaEvent }
impl Drop for Ahead {
    // the memory that it goes to can have another use as soon as this is gone
    fn drop(&mut self) { let _ = self.end.synchronize(); }
}

/// Copy `from` to the start of `to` with some threads. The `word_sum` of what is there then.
fn copy(from: &[u8], to: &mut [u8]) -> u64 {
    let per = from.len().div_ceil(8).next_multiple_of(4);
    std::thread::scope(|t| {
        let parts: Vec<_> = from.chunks(per).zip(to.chunks_mut(per)).enumerate().map(|(i, (from, to))| t.spawn(move || {
            let to = &mut to[..from.len()];
            to.copy_from_slice(from);
            moe::word_sum(to, i * per / 4)
        })).collect();
        parts.into_iter().fold(0u64, |s, p| s.wrapping_add(p.join().unwrap()))
    })
}

/// `copy` beside other work.
fn fetch<'s, 'e: 's>(t: &'s std::thread::Scope<'s, 'e>, from: &'e [u8], to: &'e mut [u8]) -> std::thread::ScopedJoinHandle<'s, (&'e mut [u8], u64)> {
    t.spawn(move || { let sum = copy(from, to); (to, sum) })
}

/// A picture on its way through the blocks.
struct Run {
    picture: Arc<Picture>,
    /// the block behind the one that runs
    ahead: Option<Ahead>,
    /// 0: the pixels are next; then the blocks, and the merger
    step: usize,
    /// the residual stream [patches][width]
    h: Lent<f32>,
    x: Lent<u16>, y: Lent<u16>,
    /// SLICE rows of the widest product
    wide: Lent<u16>,
    /// Q, K and V
    qkv: [Lent<u16>; 3],
    /// the matrices of a block, if they do not stay
    area: Lent<u8>,
    raw: Lent<u8>,
    /// for each of the two blocks that `area` can hold
    sum: Lent<u64>,
    /// their memory, without experts
    _own: Option<CudaSlice<u8>>,
}

/// The tiles take K in steps of 32.
fn padded(n: usize) -> usize { n.next_multiple_of(32) }

impl Tower {
    /// The picture part of the model `st`; None: it has none.
    pub(super) fn open(gpu: &Gpu, model: &Weights, hidden: usize) -> R<Option<Self>> {
        let Some(st) = model.pictures()? else { return Ok(None) };
        let shape = |n: &str| st.tensors.get(&format!("{P}{n}")).map(|t| t.shape.clone()).ok_or_else(|| format!("no tensor {P}{n}"));
        let (&[places, width], &[inter, _], &[out, _]) = (&shape("pos_embed.weight")?[..], &shape("blocks.0.mlp.linear_fc1.weight")?[..], &shape("merger.linear_fc2.weight")?[..]) else { return Err("unknown shapes".into()) };
        let blocks = (0..).take_while(|i| st.tensors.contains_key(&format!("{P}blocks.{i}.attn.qkv.weight"))).count();
        let (heads, pad) = st.pictures;
        let side = places.isqrt();
        let hd = width / heads.max(1);
        if out != hidden { return Err(format!("it is for a model of width {out}, this one has {hidden}").into()); }
        if side * side != places || ![64, 72].contains(&hd) || hd * heads != width || width % 32 != 0 { return Err(format!("{places} positions, width {width}, {heads} heads: not a Qwen3.5 picture part").into()); }
        if !gpu.tc_capable() { return Err("pictures need a card with tensor cores (RTX 30 or later)".into()); }
        let f = |n: &str| gpu.func(n);
        let k = Kernels { put: f("vis_put")?, start: f("vis_start")?, norm: f("vis_norm")?, qkv: f("vis_qkv")?, attn: f(if hd == 64 { "vis_attn_64" } else { "vis_attn_72" })?, add: f("vis_add")?, gelu: f("vis_gelu")? };
        Ok(Some(Self { st: Arc::new(st), k, width, heads, inter, blocks, hidden, side, pad, small: None, kept: None, space: None, run: None, most: 0, ram: None, copy: None, coming: None }))
    }

    fn head(&self) -> (usize, usize) { let hd = self.width / self.heads; (hd, hd.next_multiple_of(16)) }

    /// (name, rows, columns) of the matrices of block `i`, and of the merger behind the last one.
    fn matrices(&self, i: usize) -> Vec<(String, usize, usize)> {
        let (d, it) = (self.width, self.inter);
        if i == self.blocks { return vec![(format!("{P}merger.linear_fc1.weight"), 4 * d, 4 * d), (format!("{P}merger.linear_fc2.weight"), self.hidden, 4 * d)]; }
        [("attn.qkv", 3 * d, d), ("attn.proj", d, d), ("mlp.linear_fc1", it, d), ("mlp.linear_fc2", d, it)].map(|(n, r, k)| (format!("{P}blocks.{i}.{n}.weight"), r, k)).to_vec()
    }
    fn block_bytes(&self, i: usize) -> usize { self.matrices(i).iter().map(|m| padded(m.1) * padded(m.2) * 2).sum() }
    fn all_bytes(&self) -> usize { (0..=self.blocks).map(|i| self.block_bytes(i)).sum() }

    /// Bytes of the buffers of a Run for `n` patches, in the order of its fields.
    fn sizes(&self, n: usize, area: bool) -> [usize; 10] {
        let (d, q) = (self.width, n * self.heads * self.head().1 * 2);
        [n * d * 4, n * d * 2, n * d.max(self.hidden.div_ceil(4)) * 2, n.min(SLICE) * padded(self.inter).max(4 * d) * 2, q, q, q, if area { self.block_bytes(0).max(self.block_bytes(self.blocks)) } else { 0 }, RAW, 16].map(|b| b.next_multiple_of(4096))
    }
    /// Bytes on the card while a picture of `tokens` runs.
    pub(super) fn bytes(&self, tokens: usize) -> usize { self.sizes(tokens * 4, true).iter().sum() }

    fn values(&self, name: &str) -> R<Vec<f32>> {
        let b = self.st.bytes(name).ok_or_else(|| format!("missing tensor {name}"))?;
        Ok(match self.st.tensors[name].dtype {
            Dtype::Bf16 => bf16_to_f32(b),
            Dtype::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            Dtype::F16 => b.chunks_exact(2).map(|c| crate::weights::f16_value(u16::from_le_bytes([c[0], c[1]])) as f32).collect(),
            d => return Err(format!("{name}: {d:?} not supported").into()),
        })
    }

    fn small(&self, gpu: &Gpu) -> R<Small> {
        let mut names = vec!["pos_embed.weight".to_string(), "patch_embed.proj.bias".into(), "merger.norm.weight".into(), "merger.norm.bias".into(), "merger.linear_fc1.bias".into(), "merger.linear_fc2.bias".into()];
        for i in 0..self.blocks {
            names.extend(["norm1.weight", "norm1.bias", "attn.qkv.bias", "attn.proj.bias", "norm2.weight", "norm2.bias", "mlp.linear_fc1.bias", "mlp.linear_fc2.bias"].map(|n| format!("blocks.{i}.{n}")));
        }
        let (mut all, mut at) = (Vec::new(), HashMap::new());
        for n in names {
            let from = all.len();
            all.extend(self.values(&format!("{P}{n}"))?);
            at.insert(n, from..all.len());
        }
        // a still picture is two equal frames, so the weights of both are added up: [width][3 colours][patch][patch]
        let (one, per) = (format!("{P}patch_embed.proj.weight"), 3 * PATCH * PATCH);
        let first = self.values(&one)?;
        let both: Vec<f32> = match self.st.tensors.get(&format!("{one}.1")) {
            Some(_) => first.iter().zip(self.values(&format!("{one}.1"))?).map(|(a, b)| a + b).collect(),
            None => first.chunks_exact(2 * PATCH * PATCH).flat_map(|c| { let (a, b) = c.split_at(PATCH * PATCH); a.iter().zip(b).map(|(a, b)| a + b).collect::<Vec<_>>() }).collect(),
        };
        if both.len() != self.width * per { return Err(format!("{one}: {} values, expected {}", both.len(), self.width * per).into()); }
        let bits: Vec<u8> = both.iter().flat_map(|&v| f16_bits(v).to_le_bytes()).collect();
        Ok(Small { all: gpu.upload_verified("picture part", &all)?, at, patch: W { buf: gpu.upload_verified("picture part", &bits)?, n: self.width, k: per, dtype: Dtype::F16, half: None, lent: false } })
    }

    /// Buffers for `picture`, whose rows are wanted next.
    fn begin(&mut self, c: &Core, picture: Arc<Picture>) -> R<Run> {
        let (gpu, s) = (&c.gpu, c.gpu.stream.clone());
        if picture.len() > self.most { return Err(format!("a picture of {} tokens: the card has memory for {}", picture.len(), self.most).into()); }
        if self.small.is_none() {
            self.small = Some(self.small(gpu)?);
            if c.moe.is_none() && gpu.vram_free()? >= self.bytes(self.most) + self.all_bytes() + SPARE { self.kept = Some((s.alloc_zeros::<u8>(self.all_bytes())?, 0)); }
            let bytes = self.all_bytes();
            if self.kept.is_none() && moe::ram_free().is_none_or(|free| free >= bytes + moe::RAM_LEFT) {
                let (st, gpu, blocks) = (self.st.clone(), gpu.clone(), (0..=self.blocks).map(|i| self.matrices(i)).collect::<Vec<_>>());
                self.coming = Some(std::thread::spawn(move || store(&st, &gpu, &blocks, bytes).map_err(|e| e.to_string())));
            }
        }
        if self.coming.as_ref().is_some_and(|t| t.is_finished()) && let Some(Ok(done)) = self.coming.take().map(|t| t.join()) {
            match done {
                Ok((ram, sums)) => self.copy = Some(Stored { ram, sums, gpu: Gpu { stream: gpu.ctx.new_stream()?, ..gpu.clone() } }),
                Err(e) => eprintln!("ferrix: every picture reads the picture part from the file: {e}"),
            }
        }
        let sizes = self.sizes(picture.len() * 4, self.kept.is_none());
        let all = sizes.iter().sum();
        let (at, own) = match &c.moe {
            Some(m) => {
                if self.space.is_none() { self.space = Some(Space::new(gpu, self.bytes(MOST))?); }
                let space = self.space.as_mut().unwrap();
                m.back(space, std::slice::from_ref(&(0..all)))?;
                (space.at(), None)
            }
            None => {
                let own = s.alloc_zeros::<u8>(all).map_err(|e| format!("no memory on the card for a picture ({} MiB): {e}", all >> 20))?;
                let at = own.device_ptr(&s).0;
                (at, Some(own))
            }
        };
        let mut next = at;
        let mut part = sizes.iter().map(|b| { let here = next; next += *b as u64; (here, *b) });
        let mut take = || part.next().unwrap();
        // SAFETY: parts of the memory above, side by side; they go before it does (the order of the fields, and Engine::see for the Space)
        let (h, sum);
        let mut half = Vec::new();
        unsafe {
            let (a, b) = take();
            h = Lent(s.upgrade_device_ptr::<f32>(a, b / 4));
            for _ in 0..6 { let (a, b) = take(); half.push(Lent(s.upgrade_device_ptr::<u16>(a, b / 2))); }
            let mut bytes = || { let (a, b) = take(); Lent(s.upgrade_device_ptr::<u8>(a, b)) };
            let (area, raw) = (bytes(), bytes());
            let (a, _) = take();
            sum = Lent(s.upgrade_device_ptr::<u64>(a, 2));
            let mut half = half.into_iter();
            let mut one = || half.next().unwrap();
            Ok(Run { picture, ahead: None, step: 0, h, x: one(), y: one(), wide: one(), qkv: [one(), one(), one()], area, raw, sum, _own: own })
        }
    }

    /// The matrices of block `i`, on the card.
    fn block(&mut self, c: &Core, r: &mut Run, i: usize) -> R<Vec<W>> {
        let (mut at, there) = match &self.kept { Some((_, n)) => ((0..i).map(|j| self.block_bytes(j)).sum(), i < *n), None => (self.spot(r, i), false) };
        let (mut all, names) = (Vec::new(), self.matrices(i));
        for &(_, n, k) in &names {
            let (pn, pk) = (padded(n), padded(k));
            let from = self.kept.as_ref().map_or(&r.area.0, |k| &k.0);
            // SAFETY: inside the buffer, which lives longer than the step that uses it
            all.push(W { buf: unsafe { lend(from, at..at + pn * pk * 2) }, n: pn, k: pk, dtype: Dtype::F16, half: None, lent: true });
            at += pn * pk * 2;
        }
        if !there && !self.recall(c, r, i)? {
            let mut ram = match self.ram.take() { Some(m) => m, None => HostMem::quick(&c.gpu, 2 * RAW)? };
            let done = self.bring(c, &mut ram, r, &names, &mut all);
            self.ram = Some(ram);
            done?;
        }
        if let Some((_, n)) = &mut self.kept { *n = (*n).max(i + 1); }
        if i + 1 < self.blocks && self.spot(r, i + 1) != self.spot(r, i) { r.ahead = self.send(r, c, i + 1)?; }
        Ok(all)
    }

    /// Where the matrices of block `i` are in Run::area, which has room for two blocks if the merger is as large as that.
    fn spot(&self, r: &Run, i: usize) -> usize { let one = self.block_bytes(0); if i < self.blocks && i % 2 == 1 && r.area.0.len() >= 2 * one { one } else { 0 } }

    /// Begin to copy block `i` from page-locked memory to the card. None: it is not there.
    fn send(&self, r: &Run, c: &Core, i: usize) -> R<Option<Ahead>> {
        let Some(st) = &self.copy else { return Ok(None) };
        let (at, bytes, s) = ((0..i).map(|j| self.block_bytes(j)).sum::<usize>(), self.block_bytes(i), &st.gpu.stream);
        let (to, words) = (r.area.0.device_ptr(s).0 + self.spot(r, i) as u64, (bytes / 4) as i64);
        // SAFETY: both are as long as that, and stay until the copy is over (Ahead)
        unsafe { result::memcpy_htod_async(to, std::slice::from_raw_parts((st.ram.at() as *const u8).add(at), bytes), s.cu_stream())?; }
        // SAFETY: inside the buffer, and gone before it
        let mut sum = unsafe { Lent(lend(&r.sum.0, i % 2..i % 2 + 1)) };
        s.memset_zeros(&mut sum.0)?;
        launch!(st.gpu, c.k.word_sum, (div_ceil(bytes / 4, 256).min(4096), 1), 256, 0; &to, &words, &sum.0)?;
        Ok(Some(Ahead { block: i, end: s.record_event(None)? }))
    }

    /// The matrices of block `i` from there; false: they are not there, or RAM has changed them, and the file has them.
    fn recall(&self, c: &Core, r: &mut Run, i: usize) -> R<bool> {
        let Some(want) = self.copy.as_ref().map(|st| st.sums[i]) else { return Ok(false) };
        let mut ahead = r.ahead.take().filter(|a| a.block == i);
        for _ in 0..2 {
            if ahead.is_none() { ahead = self.send(r, c, i)?; }
            drop(ahead.take()); // waits for it
            if c.gpu.read_verified("the sum of a block", &r.sum.0)?[i % 2] == want { return Ok(true); }
            eprintln!("ferrix: block {i} of the picture part arrived wrong");
        }
        Ok(false)
    }

    /// Send the matrices `names` of a block to `all`. While one part of them is on its way, threads put the next one into `ram`. The card adds up what arrived
    /// (word_sum), and what differs is sent again.
    fn bring(&self, c: &Core, ram: &mut HostMem, r: &mut Run, names: &[(String, usize, usize)], all: &mut [W]) -> R {
        let (s, raw, sum) = (c.gpu.stream.clone(), &mut r.raw.0, &mut r.sum.0);
        // matrix, first row, rows, type and bytes
        let mut parts = Vec::new();
        for (m, names) in names.iter().enumerate() {
            let (dtype, bytes) = matrix(&self.st, names)?;
            let row = dtype.bytes(names.2);
            parts.extend(bytes.chunks(RAW / row * row).enumerate().map(|(j, b)| (m, j * (RAW / row), b.len() / row, dtype.ggml(), b)));
        }
        let (one, two) = ram.bytes().split_at_mut(RAW);
        std::thread::scope(|t| {
            let (mut next, mut free) = (parts.first().map(|p| fetch(t, p.4, one)), Some(two));
            for (i, &(m, first, have, ty, from)) in parts.iter().enumerate() {
                let (now, mut want) = next.take().ok_or("no part")?.join().map_err(|_| "the thread that reads a picture part stopped")?;
                next = parts.get(i + 1).zip(free.take()).map(|(p, to)| fetch(t, p.4, to));
                let ((name, n, k), w, words) = (&names[m], &mut all[m], (from.len() / 4) as i64);
                let mut tries = 0;
                loop {
                    s.memcpy_htod(&now[..from.len()], &mut raw.slice_mut(..from.len()))?;
                    s.memset_zeros(sum)?;
                    launch!(c.gpu, c.k.word_sum, (div_ceil(from.len() / 4, 256).min(4096), 1), 256, 0; &*raw, &words, &*sum)?;
                    if c.gpu.read_verified("the sum of a matrix", sum)?[0] == want { break; }
                    tries += 1;
                    eprintln!("ferrix: {name} arrived wrong (try {tries} of {UPLOAD_TRIES})");
                    if tries == UPLOAD_TRIES { return Err(format!("{name}: arrived wrong {UPLOAD_TRIES} times").into()); }
                    want = copy(from, now);
                }
                // the last part writes the empty rows too
                let out = if first + have == *n { w.n - first } else { have };
                let [r0, ri, k0, n0, ki] = [first, out, *k, *n, w.k].map(|x| x as i32);
                launch!(c.gpu, self.k.put, (div_ceil(out * w.k, 256).min(4096), 1), 256, 0; &*raw, &mut w.buf, &r0, &ri, &k0, &n0, &ki, &ty)?;
                free = Some(now);
            }
            Ok(())
        })
    }

    /// The next step of `r`. With the last one the rows of the picture are there.
    fn step(&mut self, c: &Core, r: &mut Run) -> R<Option<Vec<f32>>> {
        let (n, d, tokens, i) = (r.picture.len() * 4, self.width, r.picture.len(), r.step);
        r.step += 1;
        let w = if i > 0 { self.block(c, r, i - 1)? } else { r.ahead = self.send(r, c, 0)?; Vec::new() };
        let (g, k, small, prof) = (&c.gpu, &self.k, self.small.as_ref().ok_or("no picture part")?, &c.prof);
        let v = |name: &str| small.all.slice(small.at[name].clone());
        let [rows, cols, di, side, ni] = [r.picture.rows * 2, r.picture.cols * 2, d, self.side, n].map(|x| x as i32);
        let blocks = |values: usize| div_ceil(values, 256).min(16384);
        // SAFETY: rows of a buffer of the run, gone before it
        let part = |of: &Lent<u16>, row: std::ops::Range<usize>, wide: usize| unsafe { Lent(lend(&of.0, row.start * wide..row.end * wide)) };
        let slices = |n: usize| (0..n).step_by(SLICE).map(move |a| a..(a + SLICE).min(n));
        let norm = |h: &CudaSlice<f32>, y: &mut CudaSlice<u16>, name: &str| {
            let (w, bias) = (v(&format!("{name}.weight")), v(&format!("{name}.bias")));
            prof.timed(g, "see.norm", 0, 0, || launch!(g, k.norm, (n, 1), 256, 0; h, &w, &bias, &mut *y, &di))
        };
        let add = |h: &mut CudaSlice<f32>, x: &CudaSlice<u16>, name: &str, rows: usize, wide: usize| {
            let (all, wi, bias) = ((rows * wide) as i64, wide as i32, v(name));
            prof.timed(g, "see.add", 0, 0, || launch!(g, k.add, (blocks(rows * wide), 1), 256, 0; &mut *h, x, &bias, &all, &wi))
        };
        let gelu = |x: &mut CudaSlice<u16>, name: &str, rows: usize, (real, wide): (usize, usize), exact: i32| {
            let (all, ri, wi, bias) = ((rows * wide) as i64, real as i32, wide as i32, v(name));
            prof.timed(g, "see.gelu", 0, 0, || launch!(g, k.gelu, (blocks(rows * wide), 1), 256, 0; &mut *x, &bias, &all, &ri, &wi, &exact))
        };
        if i == 0 {
            let (pixels, per) = (r.picture.patches(), 3 * PATCH * PATCH);
            for a in slices(n) {
                g.put_verified("pixels", &pixels[a.start * per..a.end * per], &mut r.wide.0)?;
                c.gemm("see.patch", &r.wide.0, &small.patch, &mut part(&r.x, a.clone(), d).0, a.len())?;
            }
            let (bias, places) = (v("patch_embed.proj.bias"), v("pos_embed.weight"));
            launch!(g, k.start, (n, 1), 256, 0; &r.x.0, &bias, &places, &mut r.h.0, &rows, &cols, &di, &side)?;
            return Ok(None);
        }
        if i <= self.blocks {
            let (at, (hd, pad)) = (format!("blocks.{}", i - 1), self.head());
            let name = |n: &str| format!("{at}.{n}");
            let [qkv, proj, up, down] = &w[..] else { return Err("a block has four matrices".into()) };
            norm(&r.h.0, &mut r.x.0, &name("norm1"))?;
            let ([hi, hdi, pi], bias) = ([self.heads, hd, pad].map(|x| x as i32), v(&name("attn.qkv.bias")));
            for a in slices(n) {
                c.gemm("see.qkv", &part(&r.x, a.clone(), d).0, qkv, &mut r.wide.0, a.len())?;
                let r0 = a.start as i32;
                let [q, key, val] = &mut r.qkv;
                prof.timed(g, "see.rope", 0, 0, || launch!(g, k.qkv, (a.len(), self.heads), 64, 0; &r.wide.0, &bias, &mut q.0, &mut key.0, &mut val.0, &r0, &ni, &cols, &hi, &hdi, &pi))?;
            }
            let [q, key, val] = &r.qkv;
            prof.timed(g, "see.attn", 0, (4 * n * n * d) as u64, || launch!(g, k.attn, (div_ceil(n, 128), self.heads), 256, 3 * 2 * 32 * (pad + 8) * 2; &q.0, &key.0, &val.0, &mut r.y.0, &ni, &hi))?;
            for a in slices(n) { c.gemm("see.proj", &part(&r.y, a.clone(), d).0, proj, &mut part(&r.x, a.clone(), d).0, a.len())?; }
            add(&mut r.h.0, &r.x.0, &name("attn.proj.bias"), n, d)?;
            norm(&r.h.0, &mut r.x.0, &name("norm2"))?;
            for a in slices(n) {
                c.gemm("see.up", &part(&r.x, a.clone(), d).0, up, &mut r.wide.0, a.len())?;
                gelu(&mut r.wide.0, &name("mlp.linear_fc1.bias"), a.len(), (self.inter, up.n), 0)?;
                c.gemm("see.down", &r.wide.0, down, &mut part(&r.y, a.clone(), d).0, a.len())?;
            }
            add(&mut r.h.0, &r.y.0, &name("mlp.linear_fc2.bias"), n, d)?;
            return Ok(None);
        }
        let [up, down] = &w[..] else { return Err("the merger has two matrices".into()) };
        norm(&r.h.0, &mut r.x.0, "merger.norm")?;
        for a in slices(tokens) {
            c.gemm("see.up", &part(&r.x, a.clone(), 4 * d).0, up, &mut r.wide.0, a.len())?;
            gelu(&mut r.wide.0, "merger.linear_fc1.bias", a.len(), (4 * d, up.n), 1)?;
            c.gemm("see.down", &r.wide.0, down, &mut part(&r.y, a.clone(), self.hidden).0, a.len())?;
        }
        let all = tokens * self.hidden;
        g.stream.memset_zeros(&mut r.h.0.slice_mut(..all))?;
        add(&mut r.h.0, &r.y.0, "merger.linear_fc2.bias", tokens, self.hidden)?;
        // SAFETY: gone before `h`
        let out = g.read_verified("the rows of a picture", &unsafe { Lent(lend(&r.h.0, 0..all)) }.0)?;
        if out.iter().any(|x| !x.is_finite()) { return Err("the picture part gave values that are not numbers".into()); }
        Ok(Some(out))
    }
}

/// A picture in a text: the place of its first token, and its rows and columns of tokens.
#[derive(Clone, PartialEq, Debug)]
pub(super) struct Placed { at: usize, rows: usize, cols: usize }

/// The pictures of a text, whose tokens it names.
fn placed(toks: &[u32]) -> R<Vec<Placed>> {
    toks.iter().enumerate().filter_map(|(at, &t)| of_token(t).filter(|x| x.1 == 0).map(|x| (at, x.0)))
        .map(|(at, id)| { let p = find(id).ok_or("a picture of the prompt is gone")?; Ok(Placed { at, rows: p.rows, cols: p.cols }) }).collect()
}

/// The position of token `p` in time, row and column. A picture has one place in time, and what comes after it goes on behind its longer side.
fn turn(pics: &[Placed], p: usize) -> [i32; 3] {
    let mut shift = 0;
    for s in pics.iter().take_while(|s| s.at <= p) {
        let (n, i, from) = (s.rows * s.cols, p - s.at, s.at as i32 + shift);
        if i < n { return [from, from + (i / s.cols) as i32, from + (i % s.cols) as i32]; }
        shift += s.rows.max(s.cols) as i32 - n as i32;
    }
    [p as i32 + shift; 3]
}

/// How many pairs of the `rot` values that turn do so with the row of a token and how many with its column, where it has them (`mrope_section`: 11, 11 and 10 of 32
/// pairs for time, row and column).
pub(super) fn thirds(rot: i32) -> [i32; 2] { [(rot / 2 + 1) / 3, rot / 2 / 3] }

/// Where the positions of the tokens of a part of a prompt call are.
#[derive(Clone, Copy)]
pub(super) enum Turn {
    /// one behind the other from this one on
    From(i32),
    /// in the rows of Bufs::turn from this one on
    Rows(usize),
}
impl Turn {
    /// `n` tokens further.
    pub(super) fn plus(self, n: usize) -> Self { match self { Turn::From(p) => Turn::From(p + n as i32), Turn::Rows(r) => Turn::Rows(r + n) } }
}

/// The rows of a call that show a picture: the first of them, the picture, and which of its tokens they are.
pub(super) type Shown = (usize, Arc<Picture>, std::ops::Range<usize>);

/// The pictures in the part `toks` of a prompt, whose rows begin at `row` of the call.
fn shown(toks: &[u32], row: usize) -> R<Vec<Shown>> {
    let mut all: Vec<Shown> = Vec::new();
    for (j, (id, i)) in toks.iter().enumerate().filter_map(|(j, &t)| Some((j, of_token(t)?))) {
        match all.last_mut() {
            Some((_, _, r)) if i > 0 && r.end == i && j > 0 && of_token(toks[j - 1]) == Some((id, i - 1)) => r.end += 1,
            _ => all.push((row + j, find(id).ok_or("a picture of the prompt is gone")?, i..i + 1)),
        }
    }
    Ok(all)
}

impl Engine {
    /// `toks` with the token of the vocabulary that stands for pictures.
    pub(super) fn plain<'a>(&self, toks: &'a [u32]) -> Cow<'a, [u32]> {
        match &self.tower { Some(t) if toks.iter().any(|&x| of_token(x).is_some()) => toks.iter().map(|&x| if of_token(x).is_some() { t.pad } else { x }).collect::<Vec<_>>().into(), _ => toks.into() }
    }

    /// The text of slot `slot` is to have the pictures of `toks`.
    pub(super) fn place(&mut self, slot: usize, toks: &[u32]) -> R { let pics = placed(toks)?; let shift = turn(&pics, toks.len())[0] - toks.len() as i32; self.put_places(slot, &pics, shift) }
    fn put_places(&mut self, slot: usize, pics: &[Placed], shift: i32) -> R {
        let had = std::mem::replace(&mut self.slots[slot].shift, shift);
        self.slots[slot].pics = pics.to_vec();
        if let Some(bt) = self.batch.as_mut().filter(|_| had != shift) {
            let all: Vec<i32> = self.slots.iter().map(|s| s.shift).collect();
            self.core.gpu.put_verified("the positions of texts", &all, &mut bt.shift)?;
        }
        if let Some(n) = &mut self.next { n.e.put_places(slot, pics, shift)?; }
        if let Some(d) = &mut self.decoder { d.e.put_places(slot, pics, shift)?; }
        Ok(())
    }

    /// For a prompt call of `t` tokens: the positions of all, if one of its parts needs them one by one, and for each part (slot, tokens, place) what it takes.
    pub(super) fn turns(&self, parts: &[(usize, &[u32], usize, &[(usize, usize)])], t: usize) -> (Option<Arc<Vec<i32>>>, Vec<Turn>) {
        let (mut all, mut row, mut of) = (Vec::new(), 0, Vec::new());
        for &(slot, toks, pos0, _) in parts {
            let (pics, end) = (&self.slots[slot].pics, pos0 + toks.len());
            of.push(if pics.iter().all(|s| s.at + s.rows * s.cols <= pos0 || s.at >= end) { Turn::From(turn(pics, pos0)[0]) } else {
                all.resize(3 * t, 0);
                for (to, p) in all[3 * row..].chunks_exact_mut(3).zip(pos0..end) { to.copy_from_slice(&turn(pics, p)); }
                Turn::Rows(row)
            });
            row += toks.len();
        }
        ((!all.is_empty()).then(|| Arc::new(all)), of)
    }

    /// The pictures of a prompt call's parts. The picture part has seen all of them (`see`).
    pub(super) fn shows(parts: &[(usize, &[u32], usize, &[(usize, usize)])]) -> R<Vec<Shown>> {
        let (mut all, mut row) = (Vec::new(), 0);
        for p in parts { all.extend(shown(p.1, row)?); row += p.1.len(); }
        Ok(all)
    }

    /// Run the picture part for the pictures of `toks`. False: the time is over, and it goes on with the next call.
    pub(super) fn see_all(&mut self, toks: &[u32], within: Option<f64>) -> R<bool> {
        let start = Instant::now();
        for (_, p, _) in shown(toks, 0)? {
            let left = within.map(|ms| (ms - start.elapsed().as_secs_f64() * 1e3).max(0.0));
            if !self.see(&p, left)? { return Ok(false); }
        }
        Ok(true)
    }

    /// Tokens of the largest picture that this engine can read; None: the model has no picture part, or the card no room for it.
    pub fn pictures(&self) -> Option<usize> { self.tower.as_ref().map(|t| t.most).filter(|&n| n > 0) }

    /// After loading: how large a picture can be.
    pub(super) fn size_tower(&mut self) -> R {
        let Some(t) = &mut self.tower else { return Ok(()) };
        let room = match &self.core.moe { Some(m) => m.memory() / 2, None => self.core.gpu.vram_free()?.saturating_sub(SPARE) };
        t.most = (1..=MOST / ROOM).rev().map(|i| i * ROOM).find(|&n| t.bytes(n) <= room).unwrap_or(0);
        if t.most > 0 { eprintln!("ferrix: this model reads pictures, of up to {} tokens each", t.most); }
        Ok(())
    }

    /// Run the picture part for `p`, for about `within` milliseconds. True: the rows of `p` are there.
    pub fn see(&mut self, p: &Arc<Picture>, within: Option<f64>) -> R<bool> {
        let start = Instant::now();
        while p.seen.get().is_none() {
            let (c, t) = (&self.core, self.tower.as_mut().ok_or("this model has no picture part")?);
            // one that nobody waits for any more goes
            let mut run = match t.run.take().filter(|r| Arc::strong_count(&r.picture) > 1) { Some(r) => r, None => t.begin(c, p.clone())? };
            match t.step(c, &mut run)? {
                Some(rows) => { let _ = run.picture.seen.set(rows); drop(run); self.unsee()?; }
                None => { c.gpu.stream.synchronize()?; t.run = Some(run); }
            }
            if within.is_some_and(|ms| start.elapsed().as_secs_f64() * 1e3 > ms) { break; }
        }
        Ok(p.seen.get().is_some())
    }

    /// The experts can have the memory of the buffers again.
    pub(super) fn unsee(&mut self) -> R {
        let Some(t) = self.tower.as_mut().filter(|t| t.run.as_ref().is_none_or(|r| Arc::strong_count(&r.picture) == 1)) else { return Ok(()) };
        t.run = None;
        if let (Some(m), Some(space)) = (&self.core.moe, t.space.as_mut().filter(|s| s.has() > 0)) {
            m.keep(space, &[])?;
            (self.loose, self.calm) = (true, 0);
        }
        Ok(())
    }
}

impl Core {
    /// The rows of a picture in the place of the embeddings of its tokens.
    pub(super) fn show(&self, b: &mut Bufs, (row, p, r): &Shown) -> R {
        let (hd, w, all) = (self.cfg.hidden, self.cfg.width(), p.seen.get().ok_or("nothing has seen the picture")?);
        let part = &all[r.start * hd..r.end * hd];
        // each stream of Qwen4 begins with the embedding
        let rows: Cow<[f32]> = if w == hd { part.into() } else { part.chunks_exact(hd).flat_map(|x| x.repeat(w / hd)).collect::<Vec<_>>().into() };
        // SAFETY: gone before `b`
        self.gpu.put_verified("the rows of a picture", &rows, &mut unsafe { Lent(lend(&b.h, row * w..(row + r.len()) * w)) }.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_are_those_of_hugging_face() {
        // get_rope_index: 3 tokens of text, a picture of 2 x 3, 2 of text, one of 1 x 4, 1 of text
        let pics = [Placed { at: 3, rows: 2, cols: 3 }, Placed { at: 11, rows: 1, cols: 4 }];
        let want = [[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3], [3, 3, 4], [3, 3, 5], [3, 4, 3], [3, 4, 4], [3, 4, 5], [6, 6, 6], [7, 7, 7], [8, 8, 8], [8, 8, 9], [8, 8, 10], [8, 8, 11], [12, 12, 12]];
        assert_eq!((0..want.len()).map(|p| turn(&pics, p)).collect::<Vec<_>>(), want);
        assert_eq!(turn(&[], 7), [7; 3]);
    }
}
