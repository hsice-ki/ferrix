//! Sampling. The settings belong to the request; `Sampler` owns the kernels and scratch buffers and takes one record per logits row, so that
//! several requests can share a step. The filters and the draw are in kernels/ferrix.cu (`smp_*`).
use crate::gpu::{Gpu, Prof, R};
use cudarc::driver::{CudaFunction, CudaSlice, PushKernelArg};

/// Tokens per block of smp_chunk and smp_pick (SMP_CHUNK in ferrix.cu).
const CHUNK: usize = 4096;
/// Blocks per row of the kernels that pass over all logits.
const BLOCKS: usize = 64;
/// u64 words of one SmpState and i32 words of one SmpRow.
pub const STATE_WORDS: usize = 9;
const REC_WORDS: usize = 10;

/// `--stop-loops`: the last 256 tokens are one run of at most 64 tokens, over and over.
/// shortcut: a loop whose rounds differ, as a list that counts up does, is not seen.
pub fn looped(out: &[u32]) -> bool {
    let Some(last) = out.len().checked_sub(256).map(|from| &out[from..]) else { return false };
    (1..=64).any(|period| last[period..] == last[..256 - period])
}

/// Sampling settings of one request, applied in the Hugging Face order: temperature, top-k, top-p, min-p.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// above 0; greedy requests have no `Sampling`
    pub temperature: f64,
    /// 0 = off
    pub top_k: u32,
    /// 1 = off
    pub top_p: f64,
    /// 0 = off
    pub min_p: f64,
    pub seed: u64,
}

/// The ranges the sampler honours, for the command line and the server alike. top_p closer to 1 than the kernels' weights resolve
/// (ferrix.cu, smp_weight) is refused, not rounded.
pub fn temperature_ok(t: f64) -> bool { t.is_finite() && t >= 0.0 }
pub fn top_p_ok(p: f64) -> bool { (0.0..=0.999_999_9).contains(&p) || p == 1.0 }
pub fn min_p_ok(p: f64) -> bool { (0.0..=1.0).contains(&p) }
pub const TOP_P: &str = "a number from 0 to 0.9999999, or 1 (off)";

/// A seed for a run that was not given one: the clock, mixed so that runs started close together do not share draws.
pub fn fresh_seed() -> u64 {
    draw(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64), 0)
}

impl Sampling {
    /// The settings in a command line. None is greedy (temperature 0, the default). A value that cannot be honoured is an error.
    pub fn parse(a: &[String]) -> Result<Option<Self>, String> {
        fn get<T: std::str::FromStr>(a: &[String], k: &str, what: &str, ok: impl Fn(&T) -> bool) -> Result<Option<T>, String> {
            let Some(i) = a.iter().position(|x| x == k) else { return Ok(None) };
            let v = a.get(i + 1).map(String::as_str).unwrap_or("");
            v.parse().ok().filter(|x| ok(x)).map(Some).ok_or_else(|| format!("{k} {v:?}: expected {what}"))
        }
        let temperature = get::<f64>(a, "--temperature", "a number from 0", |t| temperature_ok(*t))?.unwrap_or(0.0);
        let top_k = get::<u32>(a, "--top-k", "a whole number from 0 (0 = off)", |_| true)?;
        let top_p = get::<f64>(a, "--top-p", TOP_P, |p| top_p_ok(*p))?;
        let min_p = get::<f64>(a, "--min-p", "a number from 0 to 1 (0 = off)", |p| min_p_ok(*p))?;
        let seed = get::<u64>(a, "--seed", "a whole number from 0 to 2^64 - 1", |_| true)?;
        if temperature == 0.0 {
            let given = [("--top-k", top_k.is_some()), ("--top-p", top_p.is_some()), ("--min-p", min_p.is_some()), ("--seed", seed.is_some())];
            return match given.iter().find(|g| g.1) {
                Some((k, _)) => Err(format!("{k} needs --temperature above 0: at temperature 0 the most likely token is taken")),
                None => Ok(None),
            };
        }
        let seed = seed.unwrap_or_else(fresh_seed);
        Ok(Some(Self { temperature, top_k: top_k.unwrap_or(0), top_p: top_p.unwrap_or(1.0), min_p: min_p.unwrap_or(0.0), seed }))
    }

    /// The SmpRow of the token at `pos` in the answer.
    fn record(&self, pos: u64) -> [i32; REC_WORDS] {
        let w = [self.temperature.to_bits(), self.top_p.to_bits(), self.min_p.to_bits(), draw(self.seed, pos), self.top_k as u64];
        std::array::from_fn(|i| (w[i / 2] >> (32 * (i % 2))) as i32)
    }
}

/// The uniform draw (all 64 bits) of the token at `pos` in the answer: splitmix64 at step pos + 1 from `seed`. It depends on nothing else.
pub fn draw(seed: u64, pos: u64) -> u64 {
    let mut z = seed.wrapping_add(pos.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub struct Sampler {
    max: CudaFunction,
    weights: CudaFunction,
    hist: CudaFunction,
    step: CudaFunction,
    chunk: CudaFunction,
    total: CudaFunction,
    pick: CudaFunction,
    vocab: usize,
    rows: usize,
    recs: CudaSlice<i32>,
    state: CudaSlice<u64>,
    bins: CudaSlice<u64>,
    q: CudaSlice<u64>,
    part: CudaSlice<u64>,
}

impl Sampler {
    /// Kernels and scratch for up to `rows` rows of `vocab` logits (8 bytes per logit).
    pub fn new(gpu: &Gpu, vocab: usize, rows: usize) -> R<Self> {
        let s = &gpu.stream;
        Ok(Self {
            max: gpu.func("smp_max")?, weights: gpu.func("smp_weights")?, hist: gpu.func("smp_hist")?, step: gpu.func("smp_step")?,
            chunk: gpu.func("smp_chunk")?, total: gpu.func("smp_total")?, pick: gpu.func("smp_pick")?, vocab, rows,
            recs: s.alloc_zeros::<i32>(rows * REC_WORDS)?, state: s.alloc_zeros::<u64>(rows * STATE_WORDS)?, bins: s.alloc_zeros::<u64>(rows * 512)?,
            q: s.alloc_zeros::<u64>(rows * vocab)?, part: s.alloc_zeros::<u64>(rows * vocab.div_ceil(CHUNK) * 2)?,
        })
    }

    /// Draw one token for each request: row i of `logits` with the settings and answer position `reqs[i]` into `out[i]`.
    pub fn run(&mut self, gpu: &Gpu, prof: &Prof, logits: &CudaSlice<f32>, reqs: &[(Sampling, u64)], out: &mut CudaSlice<i32>) -> R {
        let rows = reqs.len();
        if rows == 0 || rows > self.rows || logits.len() < rows * self.vocab || out.len() < rows {
            return Err(format!("sample: {rows} rows do not fit the buffers").into());
        }
        let recs: Vec<i32> = reqs.iter().flat_map(|(s, pos)| s.record(*pos)).collect();
        gpu.ids_upload_verified(&recs, &mut self.recs)?;
        gpu.stream.memset_zeros(&mut self.state)?;
        let (v, chunks) = (self.vocab as i32, self.vocab.div_ceil(CHUNK));
        let nc = chunks as i32;
        let row_bytes = (rows * self.vocab * 4) as u64;
        prof.timed(gpu, "smp.max", row_bytes, 0, || launch!(gpu, self.max, (BLOCKS, rows), 256, 0; logits, &v, &mut self.state))?;
        prof.timed(gpu, "smp.weights", row_bytes * 3, 0, || launch!(gpu, self.weights, (BLOCKS, rows), 256, 0; logits, &v, &self.recs, &self.state, &mut self.q))?;
        // a filter that no row uses costs no pass
        let top_k = reqs.iter().any(|(s, _)| s.top_k > 0 && (s.top_k as usize) < self.vocab);
        let top_p = reqs.iter().any(|(s, _)| s.top_p < 1.0);
        for (phase, on) in [(0i32, top_k), (1, top_p)] {
            if !on { continue; }
            for shift in [24i32, 16, 8, 0] {
                prof.timed(gpu, "smp.hist", row_bytes, 0, || launch!(gpu, self.hist, (BLOCKS, rows), 256, 0; logits, &v, &self.q, &self.state, &mut self.bins, &shift, &phase))?;
                prof.timed(gpu, "smp.step", (rows * 4096) as u64, 0, || launch!(gpu, self.step, (1, rows), 256, 0; &self.recs, &mut self.state, &mut self.bins, &shift, &phase))?;
            }
        }
        prof.timed(gpu, "smp.chunk", row_bytes * 3, 0, || launch!(gpu, self.chunk, (chunks, rows), 256, 0; logits, &v, &self.q, &self.state, &mut self.part))?;
        prof.timed(gpu, "smp.total", (rows * chunks * 16) as u64, 0, || launch!(gpu, self.total, (1, rows), 256, chunks * 16; &nc, &self.recs, &mut self.state, &self.part))?;
        prof.timed(gpu, "smp.pick", (rows * CHUNK * 12) as u64, 0, || launch!(gpu, self.pick, (1, rows), 256, 0; logits, &v, &self.q, &self.state, &mut *out))?;
        Ok(())
    }

    /// For sample-test: the SmpState words of every row and the weights of every logit, as the last `run` left them.
    pub fn internals(&self, gpu: &Gpu) -> R<(Vec<u64>, Vec<u64>)> {
        gpu.stream.synchronize()?;
        Ok((gpu.read_verified("sampler state", &self.state)?, gpu.read_verified("sampler weights", &self.q)?))
    }
}
