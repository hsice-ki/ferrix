//! One model on two cards. Each card holds some of the layers and is an `Engine` of its own, which loads, tunes and checks itself as a small model; the first
//! one then hands the residual rows to the next. The rows are fp32 on both sides, so the bits are those of one card.
use super::*;
use crate::gpu::HostMem;
use cudarc::driver::{CudaEvent, CudaStream};
use std::sync::{mpsc, Arc};

/// The card with the layers behind those of an engine.
pub(super) struct Next {
    pub(super) e: Engine,
    link: Link,
    /// While the card still works on one call of a prompt, the rows of the call after it arrive here; the two buffers then change places.
    spare: CudaSlice<f32>,
    /// `spare` is the buffer that the decode graphs know as `h`
    turned: bool,
    /// the end of the launches that read `h`, and `spare`
    done: [Option<CudaEvent>; 2],
    /// milliseconds that one row takes from card to card
    hop_ms: f64,
    /// what a prefill call costs when nothing overlaps: the first card, the way to the second, and the second
    calls: Vec<CallRec>,
}

/// The way from one card to the other. GeForce cards cannot read each other's memory, so everything crosses the host's, which can flip a bit (issues #64, #88):
/// each copy is summed on both cards.
struct Link {
    host: HostMem,
    sums: [CudaSlice<u64>; 2],
    /// copies into the second card run beside its launches
    side: Arc<CudaStream>,
    /// for pair-test: flip a bit of the next copy while it is in the host
    flip: bool,
}

impl Link {
    fn new(a: &Gpu, b: &Gpu, words: usize) -> R<Self> {
        Ok(Self { host: HostMem::new(a, words * 4)?, sums: [a.stream.alloc_zeros(1)?, b.stream.alloc_zeros(1)?], side: b.ctx.new_stream()?, flip: false })
    }

    /// Copy the first `n` values of `from` on card `a` to `to` on card `b`, whose own launches do not use `to` now. Returns when they are there and checked.
    fn send(&mut self, a: &Core, from: &CudaSlice<f32>, b: &Core, to: &mut CudaSlice<f32>, n: usize) -> R {
        let [sa, sb] = &mut self.sums;
        for attempt in 1..=UPLOAD_TRIES {
            let (sent, host) = (&a.gpu.stream, self.host.words(n));
            word_sum(&a.k.word_sum, sent, &from.slice(..n), sa)?;
            sent.memcpy_dtoh(&from.slice(..n), host)?;
            let want = sent.clone_dtoh(sa)?;
            sent.synchronize()?;
            if std::mem::take(&mut self.flip) { host[n / 2] = f32::from_bits(host[n / 2].to_bits() ^ 1 << 10); }
            self.side.memcpy_htod(host, &mut to.slice_mut(..n))?;
            word_sum(&b.k.word_sum, &self.side, &to.slice(..n), sb)?;
            let got = self.side.clone_dtoh(sb)?;
            self.side.synchronize()?;
            if want == got { return Ok(()); }
            eprintln!("ferrix: the copy from card to card arrived wrong (try {attempt} of {UPLOAD_TRIES})");
        }
        Err(format!("the copy from card to card arrived wrong {UPLOAD_TRIES} times").into())
    }
}

fn word_sum(f: &CudaFunction, s: &Arc<CudaStream>, x: &CudaView<f32>, sum: &mut CudaSlice<u64>) -> R {
    s.memset_zeros(sum)?;
    let n = x.len() as i64;
    let cfg = cudarc::driver::LaunchConfig { grid_dim: (div_ceil(x.len(), 256).min(4096) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    unsafe { s.launch_builder(f).arg(x).arg(&n).arg(sum).launch(cfg)?; }
    Ok(())
}

/// Ends of the prefill calls of a prompt of `len` tokens on two cards, where the first reads call i + 1 while the second does call i: the chunk with which the
/// second is done first, by the calls measured on each (`a`, `b`) and the `hop` milliseconds that a token takes from one to the other.
pub fn plan_pair(len: usize, a: &[CallRec], b: &[CallRec], hop: f64) -> Vec<usize> {
    let ms = |calls: &[CallRec], pos: usize, t: usize| { let c = &calls[(t.div_ceil(CHUNK_STEP) - 1).min(calls.len() - 1)]; c.ms + c.ms_per_ki * pos as f64 / 1024.0 };
    let done = |ends: &[usize]| {
        let (mut pos, mut ta, mut tb) = (0, 0.0, 0.0f64);
        for &end in ends {
            ta += ms(a, pos, end - pos) + hop * (end - pos) as f64;
            tb = tb.max(ta) + ms(b, pos, end - pos);
            pos = end;
        }
        tb
    };
    (1..=a.len().min(b.len())).map(|i| chunk_ends(len, i * CHUNK_STEP)).map(|ends| (done(&ends), ends)).min_by(|x, y| x.0.total_cmp(&y.0)).expect("a measured call").1
}

/// How many layers the first of two cards takes. `linear`: the kind of each layer, `work`: what it costs, `speed`: of each card, `ctx`: the context that a cut leaves
/// room for. Of the cuts with the `want` tokens of context, or the most that any has, the one whose busier card is done first. Each card gets layers of both
/// kinds, which its tuning needs. None: the model has too few layers.
pub fn pick_cut(linear: &[bool], work: &[f64], speed: [f64; 2], ctx: impl Fn(usize) -> usize, want: usize) -> Option<usize> {
    let both = |l: &[bool]| l.contains(&true) && l.contains(&false);
    let cuts: Vec<usize> = (1..linear.len()).filter(|&k| both(&linear[..k]) && both(&linear[k..])).collect();
    let most = cuts.iter().map(|&k| ctx(k)).max()?.min(want);
    let ms = |k: usize| (work[..k].iter().sum::<f64>() / speed[0]).max(work[k..].iter().sum::<f64>() / speed[1]);
    cuts.into_iter().filter(|&k| ctx(k) >= most).min_by(|&i, &j| ms(i).total_cmp(&ms(j)))
}

/// What the prefill buffers (Bufs) take per token of a call.
fn call_bytes(c: &Cfg) -> usize {
    let (lh, hv, kv) = (c.lin_heads, c.heads * D_HEAD, c.kv_heads * D_HEAD);
    let fp16 = 2 * c.hidden + 2 * c.conv_dim() + 3 * lh * LIN_DK + 4 * lh + 5 * hv + 2 * kv + 3 * c.inter;
    let fp32 = 1 + c.hidden + 5 * lh * LIN_DK + 3 * lh + 64 * lh;
    2 * fp16 + 4 * fp32
}

/// The other card failed before the two agreed on a context; its own message says why.
const LEFT: &str = "the other card could not load its layers";

impl Engine {
    /// Load the model on two cards, which do so side by side. The first has the first layers.
    pub(super) fn load_pair(st: &Weights, cfg: &Cfg, gpus: [Gpu; 2], max_ctx: Option<usize>, chunk: Option<usize>, nslots: usize, par: Option<&str>) -> R<Self> {
        let cut = match par {
            Some(v) => v.strip_prefix("pipe:").and_then(|k| k.parse().ok()).filter(|k| (1..cfg.layers).contains(k)).ok_or_else(|| format!("FERRIX_PAR={v}: expected pipe:<layers of the first card>"))?,
            None => cut_for(st, cfg, &gpus, max_ctx, nslots)?,
        };
        eprintln!("ferrix: layers 1 to {cut} on the {}, {} to {} on the {}", gpus[0].info.name, cut + 1, cfg.layers, gpus[1].info.name);
        // each tells the other what context it has room for: without a wish the smaller one counts, else both hold what was asked for
        let ((ta, ra), (tb, rb)) = (mpsc::channel(), mpsc::channel());
        let load = |cfg: Cfg, gpu: Gpu, tell: mpsc::Sender<usize>, hear: mpsc::Receiver<usize>| {
            move || {
                let agree = |mine: usize| -> R<usize> {
                    let other = tell.send(mine).ok().and_then(|_| hear.recv().ok()).ok_or(LEFT)?;
                    Ok(if max_ctx.is_some() { mine.max(other) } else { mine.min(other) })
                };
                Self::load_part(st, cfg, gpu, max_ctx, chunk, false, nslots, &agree).map_err(|e| e.to_string())
            }
        };
        let [ga, gb] = gpus;
        let (first, second) = (load(cfg.part(0..cut), ga, ta, rb), load(cfg.part(cut..cfg.layers), gb, tb, ra));
        let (a, b) = std::thread::scope(|s| {
            let b = s.spawn(second);
            (first(), b.join().unwrap_or_else(|_| Err("the second card's loader stopped".into())))
        });
        match (a, b) {
            (Ok(a), Ok(b)) => Self::chain(a, b),
            (Err(e), Err(other)) if e == LEFT => Err(other.into()),
            (Err(e), _) | (_, Err(e)) => Err(e.into()),
        }
    }

    /// Two engines with the layers of one model as one.
    fn chain(mut a: Engine, mut b: Engine) -> R<Self> {
        let rows = a.core.tmax.min(b.core.tmax);
        for e in [&mut a, &mut b] {
            e.core.tmax = rows;
            // captured as whole models, with an embedding and logits each
            for s in &mut e.slots { s.graphs = [None, None]; }
            if let Some(bt) = &mut e.batch { bt.graphs = Default::default(); }
        }
        a.core.weight_bytes -= a.core.embed.bytes() as u64; // read by the second card only
        b.fed = true;
        let link = Link::new(&a.core.gpu, &b.core.gpu, rows * a.core.cfg.hidden)?;
        let spare = b.core.gpu.stream.alloc_zeros::<f32>(b.b.h.len())?;
        a.next = Some(Box::new(Next { e: b, link, spare, turned: false, done: [None, None], hop_ms: 0.0, calls: Vec::new() }));
        let mut ms = f64::INFINITY;
        for _ in 0..3 {
            let t = Instant::now();
            a.hop(rows, false)?;
            ms = ms.min(t.elapsed().as_secs_f64() * 1e3 / rows as f64);
        }
        let n = a.next.as_mut().unwrap();
        n.hop_ms = ms;
        n.calls = a.core.calls.iter().zip(&n.e.core.calls).map(|(x, y)| CallRec { tokens: x.tokens, ms: x.ms + y.ms + ms * x.tokens as f64, ms_per_ki: x.ms_per_ki + y.ms_per_ki }).collect();
        Ok(a)
    }

    /// Hand the first `rows` rows of `h` to the next card. `prompt`: that one may still work on the rows before.
    fn hop(&mut self, rows: usize, prompt: bool) -> R {
        let Some(n) = &mut self.next else { return Ok(()) };
        if prompt || n.turned {
            std::mem::swap(&mut n.e.b.h, &mut n.spare);
            n.done.swap(0, 1);
            n.turned = !n.turned;
        }
        if let Some(e) = n.done[0].take() { e.synchronize()?; }
        n.link.send(&self.core, &self.b.h, &n.e.core, &mut n.e.b.h, rows * self.core.cfg.hidden)
    }

    /// On two cards: the `rows` rows that were just launched here go to the next one, which then launches its part with `f`.
    pub(super) fn pass_on(&mut self, rows: usize, prompt: bool, f: impl FnOnce(&mut Engine) -> R) -> R {
        if self.next.is_none() { return Ok(()); }
        self.hop(rows, prompt)?;
        let n = self.next.as_mut().unwrap();
        f(&mut n.e)?;
        n.done[0] = Some(n.e.core.gpu.stream.record_event(None)?);
        Ok(())
    }

    /// The engine with the last layer, which has the logits.
    pub(super) fn end_mut(&mut self) -> &mut Engine {
        if self.next.is_some() { &mut self.next.as_mut().unwrap().e } else { self }
    }

    /// Wait for everything that was launched.
    pub fn sync(&self) -> R {
        self.core.gpu.stream.synchronize()?;
        self.next.as_ref().map_or(Ok(()), |n| n.e.sync())
    }

    /// Kernels launched so far.
    pub fn launches(&self) -> u64 { self.core.prof.launches.get() + self.next.as_ref().map_or(0, |n| n.e.launches()) }

    /// Time every kernel from here on, or no longer.
    pub fn profile(&self, on: bool) {
        self.core.prof.on.set(on);
        if let Some(n) = &self.next { n.e.profile(on); }
    }

    /// The cards that the model runs on.
    pub fn cards(&self) -> String { self.next.as_ref().map_or_else(|| self.core.gpu.info.name.clone(), |n| format!("{} + {}", self.core.gpu.info.name, n.e.cards())) }

    pub fn vram_used(&self) -> R<usize> { Ok(self.core.gpu.vram_used()? + self.next.as_ref().map_or(Ok(0), |n| n.e.vram_used())?) }

    /// The measured prefill calls, each from its first launch to its last.
    pub(super) fn calls(&self) -> &[CallRec] { self.next.as_ref().map_or(&self.core.calls, |n| &n.calls) }

    /// Ends of the prefill calls for a prompt of `len` tokens (Core::prefill_ends, or plan_pair on two cards).
    pub fn prefill_ends(&self, len: usize, chunk: Option<usize>) -> Vec<usize> {
        match &self.next {
            Some(n) if chunk.or(self.core.pin).is_none() && !n.calls.is_empty() => plan_pair(len, &self.core.calls, &n.e.core.calls, n.hop_ms),
            _ => self.core.prefill_ends(len, chunk),
        }
    }

    /// About how long it takes to read `n` tokens from position `pos` on in calls of `ms` milliseconds.
    pub fn read_ms(&self, pos: usize, n: usize, ms: f64) -> f64 { call_within(self.calls(), ms, pos).map_or(f64::INFINITY, |(c, t)| n as f64 * t / c as f64) }

    /// For pair-test: flip a bit of the next copy between the cards while it is in the host's memory.
    pub fn flip_next(&mut self) { if let Some(n) = &mut self.next { n.link.flip = true; } }
}

/// The cut of a model for two cards by what their free memory holds and how fast each multiplies.
fn cut_for(st: &Weights, cfg: &Cfg, gpus: &[Gpu; 2], max_ctx: Option<usize>, nslots: usize) -> R<usize> {
    let tc = gpus.iter().all(Gpu::tc_capable);
    let (mut layers, mut both) = (vec![0usize; cfg.layers], 0);
    for (name, t) in st.tensors.iter().filter(|(n, _)| n.starts_with("model.language_model.")) {
        let bytes = card_bytes(name, t.dtype, &t.shape, tc, tc && cfg.precision == "Q8_0");
        match layer_of(name) { Some(i) => layers[i] += bytes, None => both += bytes }
    }
    let state = (cfg.conv_dim() * 3 * 2 + cfg.lin_heads * LIN_DK * LIN_DK * 4) * (1 + SAVED_STATES) * nslots;
    let mut room = [0usize; 2];
    for (r, g) in room.iter_mut().zip(gpus) { *r = g.vram_free()?.saturating_sub(VRAM_RESERVE + both + TMAX * call_bytes(cfg)); }
    let ctx = |k: usize| {
        [(0..k, room[0]), (k..cfg.layers, room[1])].into_iter().map(|(r, room)| {
            let attn = cfg.linear[r.clone()].iter().filter(|x| !**x).count();
            let held = layers[r.clone()].iter().sum::<usize>() + (r.len() - attn) * state;
            room.saturating_sub(held) / (attn * 4 * cfg.kv_heads * D_HEAD * nslots).max(1)
        }).min().unwrap()
    };
    let work: Vec<f64> = (0..cfg.layers).map(|i| st.tensors.iter().filter(|(n, _)| layer_of(n) == Some(i)).map(|(_, t)| t.numel() as f64).sum()).collect();
    let speed = [gpus[0].info.peak_fp32_tflops, gpus[1].info.peak_fp32_tflops];
    Ok(pick_cut(&cfg.linear, &work, speed, ctx, max_ctx.unwrap_or(cfg.max_pos)).ok_or("this model has too few layers for two cards")?)
}
