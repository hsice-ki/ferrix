//! Mixture of experts (Qwen3.5 MoE from a GGUF file). The experts lie in RAM, or as many as fit, and the others are read from the file when a token wants them
//! (disk.rs); those that the running texts use most have a copy on the card. The router and the
//! shared expert run on the card. It posts a token's choice to page-locked memory, with the hidden row where chosen experts are not on the card: a team of CPU
//! threads runs those while the card runs its own, and a kernel that waits for the answer adds everything up. Nothing on the host launches between layers, so
//! one CUDA graph holds the whole token (graph.rs). Meanwhile the team's leader counts the picks and swaps experts of the card for ones in more use.
//!
//! The bits do not depend on where an expert runs: the CPU adds in the order of the kernels, 32 lanes and then the tree of `warp_sum`, with the same fused
//! multiply-adds, and takes silu from a table that the card computed.
use super::BATCH_MAX;
use crate::disk::{Direct, Frames, Pages};
use crate::graph::DecodeGraph;
use crate::gpu::{Gpu, HostMem, Prof, HUGE, R};
use crate::weights::{f16_bits, f16_value, Dtype, Weights};
use cudarc::driver::{result, CudaEvent, CudaFunction, CudaSlice, DevicePtr, PushKernelArg};
use std::cell::{Cell, RefCell, UnsafeCell};
use std::ops::RangeBounds;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release, SeqCst}};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Most experts of a token that the kernels take.
pub const USED_MAX: usize = 8;
/// Columns of gate and up, and of down: what the expert kernels cover.
const WIDE: usize = 2048;
const NARROW: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Hash)]
pub struct Cfg {
    pub experts: usize,
    /// experts that each token goes to
    pub used: usize,
    /// intermediate size of an expert
    pub inter: usize,
}

/// A Q4_K, Q5_K or Q6_K matrix [n, k] of an expert, in planes with the bytes of the file. A row is summed in 32 lanes of two halves; each half lies in one
/// row of 32 values of a block, so it has one scale and one min.
///   low 4 bits  as in the file, which gives a lane k / 64 bytes in one piece: low nibbles the first half, high nibbles the second
///   high bits   one per value for Q5_K, two for Q6_K, those of a lane side by side in the order of its values
///   headers     Q4_K, Q5_K: fp16 d, fp16 dmin, 6-bit scales and mins [12]; Q6_K: int8 scale[16], and the fp16 d of all blocks behind them
#[derive(Clone, Copy, Debug)]
pub struct Planes { pub ty: Dtype, pub n: usize, pub k: usize }

/// What a lane multiplies its two sums with: scale and min of each half, and d and dmin of its block.
struct Scale { sc: [f32; 2], mn: [f32; 2], d: f32, dm: f32 }

impl Planes {
    fn new(ty: Dtype, n: usize, k: usize) -> Result<Self, String> {
        let ok = match k { WIDE => matches!(ty, Dtype::Q4K | Dtype::Q5K), NARROW => matches!(ty, Dtype::Q4K | Dtype::Q5K | Dtype::Q6K), _ => false };
        if ok { Ok(Self { ty, n, k }) } else { Err(format!("experts with {ty:?} matrices of {k} columns are not supported")) }
    }
    pub fn bytes(&self) -> usize { self.ty.bytes(self.n * self.k) }
    /// bits of a value above the low 4
    fn high(&self) -> usize { match self.ty { Dtype::Q5K => 1, Dtype::Q6K => 2, _ => 0 } }
    fn high_at(&self) -> usize { self.n * self.k / 2 }
    fn head_at(&self) -> usize { self.high_at() + self.n * self.k / 8 * self.high() }
    /// Q6_K only
    fn d_at(&self) -> usize { self.head_at() + self.n * self.k / 16 }

    /// The column of value `i` (of k / 32) of lane `lane`.
    fn col(&self, lane: usize, i: usize) -> usize {
        if self.k == WIDE { return lane * 64 + i; }
        let (half, j, c, q) = (i / 8, i % 8, lane / 4 % 4, lane % 4);
        let row = if self.ty == Dtype::Q6K { c / 2 * 128 + c % 2 * 32 + half * 64 } else { c * 64 + half * 32 };
        lane / 16 * 256 + row + q * 8 + j
    }

    /// Where the planes have `n` blocks from block `first` on: offset and length of their low bits, high bits, headers, and d of Q6_K.
    fn spots(&self, first: usize, n: usize) -> [(usize, usize); 4] {
        let (high, d) = (32 * self.high(), if self.ty == Dtype::Q6K { 2 } else { 0 });
        [(first * 128, n * 128), (self.high_at() + first * high, n * high), (self.head_at() + first * 16, n * 16), (self.head_at() + self.n * self.k / 16 + first * d, n * d)]
    }

    /// From the order of the file, in pieces as `Experts::write` does.
    #[cfg(test)]
    pub fn pack(&self, src: &[u8], dst: &mut [u8]) {
        let n = self.n * self.k / 256 / PIECES;
        for (i, piece) in src.chunks_exact(n * self.ty.block().1).enumerate() {
            let spots = self.spots(i * n, n);
            let mut to = spots.map(|s| vec![0; s.1]);
            self.pack_blocks(piece, to.each_mut().map(|t| &mut t[..]));
            for (s, t) in spots.iter().zip(&to) { dst[s.0..][..s.1].copy_from_slice(t); }
        }
    }

    /// Blocks in the order of the file, to their `spots`.
    fn pack_blocks(&self, src: &[u8], [lows, highs, heads, ds]: [&mut [u8]; 4]) {
        let size = self.ty.block().1;
        assert!(src.len() % size == 0 && lows.len() == src.len() / size * 128);
        for (i, b) in src.chunks_exact(size).enumerate() {
            let low = match self.ty { Dtype::Q6K => &b[..128], _ => &b[size - 128..] };
            lows[i * 128..][..128].copy_from_slice(low);
            if self.ty == Dtype::Q6K {
                heads[i * 16..][..16].copy_from_slice(&b[192..208]);
                ds[i * 2..][..2].copy_from_slice(&b[208..]);
                let to = &mut highs[i * 64..][..64];
                to.fill(0);
                for (lane, v) in (0..16).flat_map(|l| (0..16).map(move |v| (l, v))) {
                    let c = self.col(lane, v);
                    to[lane * 4 + v / 4] |= (b[128 + c / 128 * 32 + c % 32] >> (c / 32 % 4 * 2) & 3) << (v % 4 * 2);
                }
                continue;
            }
            heads[i * 16..][..16].copy_from_slice(&b[..16]);
            if self.ty == Dtype::Q5K {
                for q in 0..4 {
                    let bits = u64::from_le_bytes(b[16 + q * 8..][..8].try_into().unwrap());
                    for row in 0..8 {
                        // bit `row` of eight bytes, side by side
                        let byte = ((bits >> row & 0x0101_0101_0101_0101).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8;
                        let at = if self.k == WIDE { row * 4 + q } else { row / 2 * 8 + q * 2 + row % 2 };
                        highs[i * 32 + at] = byte;
                    }
                }
            }
        }
    }

    /// Bits of value `i` of lane `lane` in row `r`.
    fn bits(&self, m: &[u8], r: usize, lane: usize, i: usize) -> u8 {
        let (k, half) = (self.k, self.k / 64);
        let low = m[r * k / 2 + lane * half + i % half] >> (i / half * 4) & 15;
        let high = match self.high() {
            0 => 0,
            1 => m[self.high_at() + r * k / 8 + lane * k / 256 + i / 8] >> (i % 8) & 1,
            _ => m[self.high_at() + r * k / 4 + lane * k / 128 + i / 4] >> (i % 4 * 2) & 3,
        };
        low | high << 4
    }

    fn scale(&self, m: &[u8], r: usize, lane: usize) -> Scale {
        let per = if self.k == WIDE { 4 } else { 16 };
        let (block, c) = (r * self.k / 256 + lane / per, lane % per * 4 / per);
        let half = |at: usize| f16_value(u16::from_le_bytes([m[at], m[at + 1]])) as f32;
        let h = &m[self.head_at() + block * 16..][..16];
        if self.ty == Dtype::Q6K {
            // d * sc * (q - 32): a min of 32 scales
            let sc = [0, 4].map(|half| f32::from(h[c / 2 * 8 + c % 2 * 2 + lane % 4 / 2 + half] as i8));
            let d = half(self.d_at() + block * 2);
            return Scale { sc, mn: sc.map(|s| s * 32.0), d, dm: d };
        }
        // the scales are in bytes 4 to 7 and the mins in 8 to 11; their upper two bits belong to the last four rows, whose low bits follow
        let six = |row: usize, at: usize, sh: usize| f32::from(if row < 4 { h[at + row] & 63 } else { (h[8 + row] >> sh & 15) | (h[at + row - 4] >> 2 & 48) });
        let (rows, at) = ([2 * c, 2 * c + 1], self.head_at() + block * 16);
        Scale { sc: rows.map(|r| six(r, 4, 0)), mn: rows.map(|r| six(r, 8, 4)), d: half(at), dm: half(at + 2) }
    }

    /// Row `r` times x, in the order of the kernels.
    pub fn row(&self, m: &[u8], r: usize, x: &Lanes) -> f32 {
        let half = self.k / 64;
        let mut v: [f32; 32] = std::array::from_fn(|l| {
            // the weight as `Lanes` wants it: at the place that it has in its 32-bit word
            let sum = |h: usize| (0..half).fold(0f32, |s, j| ((u32::from(self.bits(m, r, l, h * half + j)) << (j % 4 * 8)) as f32).mul_add(x.v[h * half + j][l], s));
            let (s0, s1, w) = (sum(0), sum(1), self.scale(m, r, l));
            let (p, z) = (w.sc[1].mul_add(s1, w.sc[0] * s0), w.mn[1].mul_add(x.sum[1][l], w.mn[0] * x.sum[0][l]));
            (-w.dm).mul_add(z, w.d * p)
        });
        for o in [16, 8, 4, 2, 1] { for l in 0..o { v[l] += v[l + o]; } }
        v[0]
    }
}

/// x in the order in which the lanes take it: value i of every lane side by side, and the sum of each lane's halves. The weights of value i lie in byte i % 4
/// of a 32-bit word, and stay there when they become floats: v has x / 256^(i % 4). Both are exact, so each product is the one of weight and x.
#[repr(C, align(64))]
pub struct Lanes { v: [[f32; 32]; 64], sum: [[f32; 32]; 2] }

impl Lanes {
    pub fn new() -> Box<Self> { Box::new(Self { v: [[0.0; 32]; 64], sum: [[0.0; 32]; 2] }) }
    pub fn set(&mut self, p: &Planes, x: &[f32]) {
        let half = p.k / 64;
        assert!(x.len() == p.k);
        for l in 0..32 {
            for h in 0..2 {
                self.sum[h][l] = 0.0;
                for i in h * half..(h + 1) * half {
                    let v = x[p.col(l, i)];
                    self.sum[h][l] += v;
                    self.v[i][l] = v * [1.0, 1.0 / 256.0, 1.0 / 65_536.0, 1.0 / 16_777_216.0][i % 4];
                }
            }
        }
    }
}

/// `Planes::row` with AVX2: the same operations on 8 lanes at a time, so the same bits.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Dtype, Lanes, Planes};
    use std::arch::x86_64::*;

    pub fn here() -> bool { is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") }

    /// The tree of warp_sum over 32 lanes.
    #[target_feature(enable = "avx2,fma,f16c")]
    fn tree(v: [__m256; 4]) -> f32 {
        let s = _mm256_add_ps(_mm256_add_ps(v[0], v[2]), _mm256_add_ps(v[1], v[3]));
        let q = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
        let q = _mm_add_ps(q, _mm_movehl_ps(q, q));
        _mm_cvtss_f32(_mm_add_ss(q, _mm_movehdup_ps(q)))
    }

    /// 8 lanes: dm and d of each, and the bytes scale 0, scale 1, min 0, min 1.
    #[target_feature(enable = "avx2,fma,f16c")]
    fn lanes(s: [__m256; 2], x: [__m256; 2], w: __m256i, d: __m256, dm: __m256) -> __m256 {
        let byte = |v: __m256i| _mm256_cvtepi32_ps(_mm256_and_si256(v, _mm256_set1_epi32(255)));
        let p = _mm256_fmadd_ps(byte(_mm256_srli_epi32::<8>(w)), s[1], _mm256_mul_ps(byte(w), s[0]));
        let z = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32::<24>(w)), x[1], _mm256_mul_ps(byte(_mm256_srli_epi32::<16>(w)), x[0]));
        _mm256_fnmadd_ps(dm, z, _mm256_mul_ps(d, p))
    }

    /// The bytes that `lanes` wants for the four lanes of a wide block, from its header. Two headers at once.
    #[target_feature(enable = "avx2,fma,f16c")]
    fn head(h: __m256i) -> __m256i {
        let (a, m, u) = (_mm256_shuffle_epi32::<0x55>(h), _mm256_shuffle_epi32::<0xAA>(h), _mm256_shuffle_epi32::<0xFF>(h));
        let (lo6, lo4, hi2) = (_mm256_set1_epi8(63), _mm256_set1_epi8(15), _mm256_set1_epi8(48));
        let top = |v: __m256i| _mm256_and_si256(_mm256_srli_epi32::<2>(v), hi2);
        let sc = _mm256_or_si256(_mm256_and_si256(u, lo4), top(a));
        let mn = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32::<4>(u), lo4), top(m));
        _mm256_unpacklo_epi64(_mm256_unpacklo_epi16(_mm256_and_si256(a, lo6), _mm256_and_si256(m, lo6)), _mm256_unpacklo_epi16(sc, mn))
    }

    /// 8 lanes of two 32-bit words each: the first words, the second words.
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn pairs(p: *const u8) -> [__m256i; 2] {
        // SAFETY: the caller has 64 bytes at `p`
        let (a, b) = unsafe { (_mm256_castsi256_ps(_mm256_loadu_si256(p.cast())), _mm256_castsi256_ps(_mm256_loadu_si256(p.add(32).cast()))) };
        [_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(_mm256_shuffle_ps::<0x88>(a, b))), _mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(a, b)))]
    }

    /// 8 lanes of eight 32-bit words each: word i of every lane.
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn words(p: *const u8) -> [__m256i; 8] {
        // SAFETY: the caller has 256 bytes at `p`
        let r: [__m256i; 8] = std::array::from_fn(|i| unsafe { _mm256_loadu_si256(p.add(i * 32).cast()) });
        let mut t = r;
        for i in 0..4 { t[i * 2] = _mm256_unpacklo_epi32(r[i * 2], r[i * 2 + 1]); t[i * 2 + 1] = _mm256_unpackhi_epi32(r[i * 2], r[i * 2 + 1]); }
        let mut q = t;
        for i in [0, 4] {
            q[i] = _mm256_unpacklo_epi64(t[i], t[i + 2]);
            q[i + 1] = _mm256_unpackhi_epi64(t[i], t[i + 2]);
            q[i + 2] = _mm256_unpacklo_epi64(t[i + 1], t[i + 3]);
            q[i + 3] = _mm256_unpackhi_epi64(t[i + 1], t[i + 3]);
        }
        let mut o = q;
        for i in 0..4 { o[i] = _mm256_permute2x128_si256::<0x20>(q[i], q[i + 4]); o[i + 4] = _mm256_permute2x128_si256::<0x31>(q[i], q[i + 4]); }
        o
    }

    /// For four values of each lane, a byte each: bit `bit` where the high bits in `h` have one. `byte` of the 32 bits of a lane in `h` holds them, value i at the
    /// bit that is set in byte i of `at`.
    #[target_feature(enable = "avx2,fma,f16c")]
    fn high(h: __m256i, byte: usize, at: i32, bit: i8) -> __m256i {
        let one = _mm256_set1_epi32(byte as i32 * 0x0101_0101);
        let all = _mm256_shuffle_epi8(h, _mm256_add_epi8(one, _mm256_set_epi32(0x0c0c_0c0c, 0x0808_0808, 0x0404_0404, 0, 0x0c0c_0c0c, 0x0808_0808, 0x0404_0404, 0)));
        let at = _mm256_set1_epi32(at);
        _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(all, at), at), _mm256_set1_epi8(bit))
    }

    /// The two sums of all 32 lanes. `w`: for each word of a half, for each half, the weights of 4 x 8 lanes, a byte each. All eight chains of additions run
    /// side by side: one alone would wait for itself most of the time.
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn sums<const WORDS: usize>(w: &[[[__m256i; 4]; 2]; WORDS], x: &Lanes) -> [[__m256; 4]; 2] {
        let z = _mm256_setzero_ps();
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h) = (z, z, z, z, z, z, z, z);
        for (i, w) in w.iter().enumerate() {
            for k in 0..4 {
                let mask = _mm256_set1_epi32(255 << (8 * k));
                let (u, v) = (&x.v[i * 4 + k], &x.v[(WORDS + i) * 4 + k]);
                // SAFETY: a value has 32 lanes, and Lanes is aligned
                macro_rules! add { ($s:ident, $q:expr, $x:ident, $at:expr) => { $s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256($q, mask)), unsafe { _mm256_load_ps($x.as_ptr().add($at)) }, $s) } }
                add!(a, w[0][0], u, 0); add!(b, w[0][1], u, 8); add!(c, w[0][2], u, 16); add!(d, w[0][3], u, 24);
                add!(e, w[1][0], v, 0); add!(f, w[1][1], v, 8); add!(g, w[1][2], v, 16); add!(h, w[1][3], v, 24);
            }
        }
        [[a, b, c, d], [e, f, g, h]]
    }

    /// Row `r` of 2048 columns, Q4_K (H = 0) or Q5_K (H = 1).
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn wide<const H: usize>(p: &Planes, m: *const u8, r: usize, x: &Lanes) -> f32 {
        // SAFETY: `m` is a whole matrix of `p` and r < p.n (row)
        unsafe {
            let (low, bits, heads) = (m.add(r * 1024), m.add(p.high_at() + r * 256), m.add(p.head_at() + r * 128));
            let nib = _mm256_set1_epi8(15);
            let mut w = [[[_mm256_setzero_si256(); 4]; 2]; 8];
            for g in 0..4 {
                for line in 0..4 { _mm_prefetch::<_MM_HINT_T0>(low.add(g * 256 + 1536 + line * 64).cast()); }
                let q = words(low.add(g * 256));
                for i in 0..8 { (w[i][0][g], w[i][1][g]) = (_mm256_and_si256(q[i], nib), _mm256_and_si256(_mm256_srli_epi32::<4>(q[i]), nib)); }
                if H > 0 {
                    let h = pairs(bits.add(g * 64));
                    for i in 0..8 { for part in 0..2 { w[i][part][g] = _mm256_or_si256(w[i][part][g], high(h[part], i / 2, [0x0804_0201, 0x8040_2010u32 as i32][i % 2], 16)); } }
                }
            }
            let s = sums::<8>(&w, x);
            tree(std::array::from_fn(|g| {
                let hd = _mm256_loadu_si256(heads.add(g * 32).cast());
                // d and dmin of both blocks
                let d = _mm256_castps128_ps256(_mm_cvtph_ps(_mm_unpacklo_epi32(_mm256_castsi256_si128(hd), _mm256_extracti128_si256::<1>(hd))));
                let pick = |a: i32| _mm256_permutevar8x32_ps(d, _mm256_setr_epi32(a, a, a, a, a + 2, a + 2, a + 2, a + 2));
                lanes([s[0][g], s[1][g]], [0, 1].map(|i| _mm256_load_ps(x.sum[i].as_ptr().add(g * 8))), head(hd), pick(0), pick(1))
            }))
        }
    }

    /// Row `r` of 512 columns, Q4_K (H = 0), Q5_K (H = 1) or Q6_K (H = 2).
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn narrow<const H: usize>(p: &Planes, m: *const u8, r: usize, x: &Lanes) -> f32 {
        // SAFETY: as in `wide`
        unsafe {
            let (low, bits) = (m.add(r * 256), m.add(p.high_at() + r * 64 * H));
            let nib = _mm256_set1_epi8(15);
            let mut w = [[[_mm256_setzero_si256(); 4]; 2]; 2];
            for g in 0..4 {
                _mm_prefetch::<_MM_HINT_T0>(low.add(g * 64 + 768).cast());
                let q = pairs(low.add(g * 64));
                // the high bits of a lane: a byte per half for Q5_K, two for Q6_K
                let h = if H == 2 { _mm256_loadu_si256(bits.add(g * 32).cast()) } else if H == 1 { _mm256_cvtepu16_epi32(_mm_loadu_si128(bits.add(g * 16).cast())) } else { nib };
                for i in 0..2 {
                    for part in 0..2 {
                        let b = _mm256_and_si256(if part == 0 { q[i] } else { _mm256_srli_epi32::<4>(q[i]) }, nib);
                        w[i][part][g] = match H {
                            0 => b,
                            1 => _mm256_or_si256(b, high(h, part, [0x0804_0201, 0x8040_2010u32 as i32][i], 16)),
                            _ => _mm256_or_si256(b, _mm256_or_si256(high(h, part * 2 + i, 0x4010_0401, 16), high(h, part * 2 + i, 0x8020_0802u32 as i32, 32))),
                        };
                    }
                }
            }
            let s = sums::<2>(&w, x);
            tree(std::array::from_fn(|g| {
                let (block, s, xs) = (r * 2 + g / 2, [s[0][g], s[1][g]], [0, 1].map(|i| _mm256_load_ps(x.sum[i].as_ptr().add(g * 8))));
                let hd = m.add(p.head_at() + block * 16);
                if H == 2 {
                    let sc = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(hd.add(g % 2 * 8).cast())));
                    let (a, b) = (_mm256_permutevar8x32_ps(sc, _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3)), _mm256_permutevar8x32_ps(sc, _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7)));
                    let d = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(m.add(p.d_at() + block * 2).cast::<u16>().read_unaligned().into())));
                    let k = _mm256_set1_ps(32.0);
                    let (p, z) = (_mm256_fmadd_ps(b, s[1], _mm256_mul_ps(a, s[0])), _mm256_fmadd_ps(_mm256_mul_ps(b, k), xs[1], _mm256_mul_ps(_mm256_mul_ps(a, k), xs[0])));
                    return _mm256_fnmadd_ps(d, z, _mm256_mul_ps(d, p));
                }
                let hd = _mm_loadu_si128(hd.cast());
                let (w, at, d) = (head(_mm256_castsi128_si256(hd)), (g % 2 * 2) as i32, _mm_cvtph_ps(hd));
                let w = _mm256_permutevar8x32_epi32(w, _mm256_setr_epi32(at, at, at, at, at + 1, at + 1, at + 1, at + 1));
                lanes(s, xs, w, _mm256_broadcastss_ps(d), _mm256_broadcastss_ps(_mm_movehdup_ps(d)))
            }))
        }
    }

    /// # Safety
    /// The CPU has the features (`here`).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn row(p: &Planes, m: &[u8], r: usize, x: &Lanes) -> f32 {
        assert!(m.len() == p.bytes() && r < p.n);
        // SAFETY: just checked
        unsafe {
            match (p.k == super::WIDE, p.ty) {
                (true, Dtype::Q5K) => wide::<1>(p, m.as_ptr(), r, x),
                (true, _) => wide::<0>(p, m.as_ptr(), r, x),
                (_, Dtype::Q6K) => narrow::<2>(p, m.as_ptr(), r, x),
                (_, Dtype::Q5K) => narrow::<1>(p, m.as_ptr(), r, x),
                _ => narrow::<0>(p, m.as_ptr(), r, x),
            }
        }
    }

    /// x as fp32.
    ///
    /// # Safety
    /// The CPU has the features (`here`).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn widen(x: &[u16], to: &mut [f32]) {
        assert!(x.len() == to.len() && x.len() % 8 == 0);
        // SAFETY: just checked
        for i in (0..x.len()).step_by(8) { unsafe { _mm256_storeu_ps(to.as_mut_ptr().add(i), _mm256_cvtph_ps(_mm_loadu_si128(x.as_ptr().add(i).cast()))); } }
    }

    /// fp16 bits of `x`, rounded to nearest even.
    ///
    /// # Safety
    /// The CPU has the features (`here`).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn half(x: f32) -> u16 { _mm_extract_epi16::<0>(_mm_cvtps_ph::<0>(_mm_set_ss(x))) as u16 }
}

/// The arithmetic of this CPU, all with the same bits.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Math { Plain, #[cfg(target_arch = "x86_64")] Avx2 }

impl Math {
    pub fn best() -> Self {
        #[cfg(target_arch = "x86_64")]
        if avx2::here() { return Math::Avx2; }
        Math::Plain
    }
    pub fn row(self, p: &Planes, m: &[u8], r: usize, x: &Lanes) -> f32 {
        match self {
            Math::Plain => p.row(m, r, x),
            // SAFETY: `best` found the features
            #[cfg(target_arch = "x86_64")]
            Math::Avx2 => unsafe { avx2::row(p, m, r, x) },
        }
    }
    fn half(self, x: f32) -> u16 {
        match self {
            Math::Plain => f16_bits(x),
            // SAFETY: as above
            #[cfg(target_arch = "x86_64")]
            Math::Avx2 => unsafe { avx2::half(x) },
        }
    }
    fn widen(self, x: &[u16], to: &mut [f32]) {
        match self {
            Math::Plain => for (a, b) in x.iter().zip(to) { *b = f16_value(*a) as f32; },
            // SAFETY: as above
            #[cfg(target_arch = "x86_64")]
            Math::Avx2 => unsafe { avx2::widen(x, to) },
        }
    }
}

/// Where the matrices of one layer's experts are: bytes in the experts' memory. An expert takes `each` bytes there, from its frame on.
struct LayerAt { gate: Planes, up: Planes, down: Planes, at: usize, each: usize }
impl LayerAt { fn parts(&self) -> [&Planes; 3] { [&self.gate, &self.up, &self.down] } }

/// MiB of RAM for the experts (`--expert-ram`); 0: what is free.
pub static RAM: AtomicUsize = AtomicUsize::new(0);
/// Frames that a layer needs at least: a prompt holds two loads of GUESTS experts at a time, copies to the cards a quarter of all.
const FRAMES_MIN: usize = 48;
/// Threads that read experts from the file, and the pieces that they cut one of its matrices into. An SSD is fastest with many reads at once: it needs 0.7 ms for
/// an expert in 3 pieces and 0.45 ms in 9. Each thread sorts the bytes of its piece, on a core that has just woken up and is slow.
const READERS: usize = 12;
const PIECES: usize = 4;

/// The experts of the model in RAM that the cards can copy from, and the `word_sum` of each.
struct Experts {
    mem: HostMem,
    layers: Vec<LayerAt>,
    /// [layers][experts]; 0: not known before the first read
    sums: Vec<AtomicU64>,
    /// [layers][experts] the frame of each. One that is not in RAM has none, and nobody asks for it.
    home: Vec<AtomicUsize>,
    /// None: all of them are there
    disk: Option<Disk>,
}
// SAFETY: all experts are written before `load` returns, or each by the readers before Frames::has tells of it, and not again while someone holds it
unsafe impl Sync for Experts {}

/// The file with the experts that RAM has no room for.
struct Disk {
    files: Vec<Direct>,
    /// by layer: file and offset of gate, up and down
    at: Vec<[(usize, u64); 3]>,
    /// by layer
    frames: Mutex<Vec<Frames>>,
    /// an expert came, or a frame got free
    there: Condvar,
    todo: Mutex<std::collections::VecDeque<Read>>,
    more: Condvar,
    stop: AtomicBool,
    reads: AtomicU64,
    /// nanoseconds of the readers: in the file, and at the bytes
    ns: [AtomicU64; 2],
}
/// Piece `piece` of matrix `part` of an expert, for a frame.
#[derive(Clone, Copy)]
struct Read { layer: usize, id: usize, frame: usize, part: usize, piece: usize }

impl Experts {
    fn load(gpu: &Gpu, st: &Weights, c: &Cfg, layers: std::ops::Range<usize>, cpus: &[usize]) -> R<Self> {
        let mut found = Vec::new();
        let mut names = Vec::new();
        for l in layers {
            let part = |name: &str, n: usize, k: usize| -> R<(Planes, String)> {
                let name = format!("model.language_model.layers.{l}.mlp.experts.{name}_proj.weight");
                let t = st.tensors.get(&name).ok_or_else(|| format!("missing tensor {name}"))?;
                if t.shape != [c.experts, n, k] { return Err(format!("{name}: expected [{},{n},{k}], got {:?}", c.experts, t.shape).into()); }
                Ok((Planes::new(t.dtype, n, k)?, name))
            };
            let [gate, up, down] = [part("gate", c.inter, WIDE)?, part("up", c.inter, WIDE)?, part("down", WIDE, c.inter)?];
            // one launch runs both
            if gate.0.ty != up.0.ty { return Err(format!("experts of layer {l}: gate is {:?} and up is {:?}, expected one type", gate.0.ty, up.0.ty).into()); }
            let each = (gate.0.bytes() + up.0.bytes() + down.0.bytes()).next_multiple_of(128);
            names.push([gate.1, up.1, down.1]);
            found.push(LayerAt { gate: gate.0, up: up.0, down: down.0, at: 0, each });
        }
        let one: usize = found.iter().map(|l| l.each).sum();
        let frames = frames_for(one, c.experts, RAM.load(Relaxed) << 20, ram_free())?;
        let mut at = 0;
        for l in &mut found { l.at = at; at += l.each * frames; }
        // on the memory of the CPUs that read it
        let mem = HostMem::huge(gpu, at, |to| std::thread::scope(|s| for (i, &cpu) in cpus.iter().enumerate() {
            s.spawn(move || {
                pin(&[cpu]);
                // SAFETY: in the new allocation, and every page is one thread's
                for page in (i * HUGE..at).step_by(cpus.len() * HUGE) { unsafe { (to as *mut u8).add(page).write_volatile(0); } }
            });
        }))?;
        let all = found.len() * c.experts;
        let mut e = Self { mem, layers: found, sums: (0..all).map(|_| AtomicU64::new(0)).collect(), home: (0..all).map(|i| AtomicUsize::new(i % c.experts)).collect(), disk: None };
        if frames < c.experts {
            let (mut paths, mut places) = (Vec::new(), Vec::new());
            for name in names.iter().flatten() {
                let (path, at) = st.place(name).unwrap();
                let file = paths.iter().position(|p| *p == path).unwrap_or_else(|| { paths.push(path); paths.len() - 1 });
                places.push((file, at));
            }
            e.disk = Some(Disk {
                files: paths.iter().map(|p| Direct::open(p)).collect::<Result<_, _>>()?, at: places.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect(),
                frames: Mutex::new((0..names.len()).map(|_| Frames::new(c.experts, frames)).collect()), there: Condvar::new(), todo: Default::default(), more: Condvar::new(),
                stop: AtomicBool::new(false), reads: AtomicU64::new(0), ns: Default::default(),
            });
            return Ok(e);
        }
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| for &cpu in cpus {
            let (e, next, names) = (&e, &next, &names);
            s.spawn(move || {
                pin(&[cpu]);
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= all { return; }
                    let (l, x) = (i / c.experts, i % c.experts);
                    // SAFETY: each expert's bytes are written by the one thread that drew its number, and nobody reads them before all are done
                    let sum = (0..3).fold(0u64, |s, part| { let n = e.layers[l].parts()[part].bytes(); s.wrapping_add(unsafe { e.write(l, x, part, 0, &st.bytes(&names[l][part]).unwrap()[x * n..][..n]) }) });
                    e.sums[i].store(sum, Relaxed);
                }
            });
        });
        Ok(e)
    }

    /// Put blocks of matrix `part` of an expert, from block `first` on and in the order of the file, into frame `frame`. Their part of the `word_sum` of the expert.
    ///
    /// # Safety
    /// Nobody else uses these blocks of the frame.
    unsafe fn write(&self, layer: usize, frame: usize, part: usize, first: usize, from: &[u8]) -> u64 {
        let l = &self.layers[layer];
        let (p, skip) = (l.parts()[part], l.parts()[..part].iter().map(|p| p.bytes()).sum::<usize>());
        let n = from.len() / p.ty.block().1;
        assert!(l.at + (frame + 1) * l.each <= self.mem.len() && (first + n) * p.ty.block().1 <= p.bytes());
        // SAFETY: in range; the caller's for the rest
        let slice = |(at, bytes): (usize, usize)| unsafe { std::slice::from_raw_parts_mut((self.mem.at() as *mut u8).add(l.at + frame * l.each + skip + at), bytes) };
        let spots = p.spots(first, n);
        p.pack_blocks(from, spots.map(slice));
        // the bytes behind the last matrix, which the sums cover
        if part == 2 && first == 0 { slice((p.bytes(), l.each - skip - p.bytes())).fill(0); }
        spots.into_iter().fold(0, |s, at| s.wrapping_add(word_sum(slice(at), (skip + at.0) / 4)))
    }

    /// An expert that is in RAM: all are, or someone holds it.
    fn bytes(&self, layer: usize, id: usize) -> &[u8] {
        let (l, frame) = (&self.layers[layer], self.home[layer * (self.home.len() / self.layers.len()) + id].load(Acquire));
        assert!((frame + 1) * l.each + l.at <= self.mem.len());
        // SAFETY: in range, and written before `load` returned or the expert could be held
        unsafe { std::slice::from_raw_parts((self.mem.at() as *const u8).add(l.at + frame * l.each), l.each) }
    }

    /// gate, up and down of an expert.
    fn mats(&self, layer: usize, id: usize) -> [&[u8]; 3] {
        let l = &self.layers[layer];
        let (gate, rest) = self.bytes(layer, id).split_at(l.gate.bytes());
        let (up, down) = rest.split_at(l.up.bytes());
        [gate, up, &down[..l.down.bytes()]]
    }

    fn has(&self, layer: usize, id: usize) -> bool { self.disk.as_ref().is_none_or(|d| d.frames.lock().unwrap()[layer].has(id)) }
    /// Keep an expert in RAM until `release`; false: it is not there.
    fn hold(&self, layer: usize, id: usize) -> bool { self.disk.as_ref().is_none_or(|d| d.frames.lock().unwrap()[layer].hold(id)) }
    /// How many experts a prompt call may hold for the CPU team, next to two loads of guests and the copies to the cards.
    fn spare(&self) -> usize { self.disk.as_ref().map_or(usize::MAX, |d| { let n = d.frames.lock().unwrap()[0].len(); n - n / 4 - 2 * GUESTS }) }
    /// `hold` for a copy that may take a while; false: it is not there, or too many are kept.
    fn hold_long(&self, layer: usize, id: usize) -> bool { self.disk.as_ref().is_none_or(|d| d.frames.lock().unwrap()[layer].hold_long(id)) }
    fn release(&self, layer: usize, ids: impl Iterator<Item = usize>) {
        let Some(d) = &self.disk else { return };
        let f = &mut d.frames.lock().unwrap()[layer];
        for id in ids { f.release(id); }
        d.there.notify_all();
    }

    /// Have the experts `ids` that are not in RAM read, in this order, as far as others there are worth less.
    fn ask(&self, d: &Disk, f: &mut Frames, layer: usize, ids: impl Iterator<Item = usize>, worth: &[f64]) {
        for id in ids {
            let Some(frame) = f.give(id, 3 * PIECES, worth) else { continue };
            d.reads.fetch_add(1, Relaxed);
            d.todo.lock().unwrap().extend((0..3 * PIECES).map(|i| Read { layer, id, frame, part: i / PIECES, piece: i % PIECES }));
            d.more.notify_all();
        }
    }

    /// A thread that reads what `ask` wants.
    fn read(&self) -> R {
        let Some(d) = &self.disk else { return Ok(()) };
        let mut buf = Pages::new(self.layers.iter().flat_map(LayerAt::parts).map(Planes::bytes).max().unwrap_or(0));
        let mut wrong = 0;
        loop {
            let r = {
                let mut todo = d.todo.lock().unwrap();
                loop {
                    if d.stop.load(Relaxed) { return Ok(()); }
                    if let Some(r) = todo.pop_front() { break r; }
                    todo = d.more.wait(todo).unwrap();
                }
            };
            let ((file, at), p) = (d.at[r.layer][r.part], self.layers[r.layer].parts()[r.part]);
            let (bytes, blocks) = (p.bytes() / PIECES, p.n * p.k / 256 / PIECES);
            let t0 = Instant::now();
            let from = d.files[file].read(at + ((r.id * PIECES + r.piece) * bytes) as u64, bytes, &mut buf)?;
            let t1 = Instant::now();
            // SAFETY: the frame belongs to this read and the expert's others until all are done, and each has its own blocks of it
            let sum = unsafe { self.write(r.layer, r.frame, r.part, r.piece * blocks, from) };
            for (n, t) in d.ns.iter().zip([t1 - t0, t1.elapsed()]) { n.fetch_add(t.as_nanos() as u64, Relaxed); }
            if self.came(d, r.layer, r.id, r.frame, sum) { continue; }
            wrong += 1;
            eprintln!("ferrix: expert {} of layer {} has other bytes than at its first read", r.id, r.layer);
            if wrong > crate::gpu::UPLOAD_TRIES { return Err("experts read from the file keep changing".into()); }
        }
    }

    /// A part of an expert with this sum is in its frame. False: it was the last one, and the expert is not what it was before; whoever waits for it asks again.
    fn came(&self, d: &Disk, layer: usize, id: usize, frame: usize, sum: u64) -> bool {
        let f = &mut d.frames.lock().unwrap()[layer];
        let Some(sum) = f.part(frame, sum) else { return true };
        let i = layer * (self.sums.len() / self.layers.len()) + id;
        let good = self.sums[i].compare_exchange(0, sum, Relaxed, Relaxed).map_or_else(|want| want == sum, |_| true);
        if good { self.home[i].store(frame, Release); } else { f.drop(frame); }
        d.there.notify_all();
        good
    }
}

/// How many experts of each layer get a place in RAM, when one of every layer takes `one` bytes. `asked`: bytes that the user allows, 0 for what is free.
pub fn frames_for(one: usize, experts: usize, asked: usize, free: Option<usize>) -> Result<usize, String> {
    let room = match (asked, free) {
        (0, None) => usize::MAX,
        (0, Some(free)) if free >= one * experts => free,
        (0, Some(free)) => free.saturating_sub(RAM_LEFT),
        _ => asked,
    };
    let frames = (room / one).min(experts);
    if frames >= FRAMES_MIN.min(experts) { return Ok(frames); }
    Err(format!("the experts of this model need at least {} MiB of RAM, and {} MiB are there for them", (one * FRAMES_MIN) >> 20, room >> 20))
}

/// The sum of the kernel of this name in ferrix.cu, for bytes that begin with word `first`.
fn word_sum(b: &[u8], first: usize) -> u64 {
    b.chunks_exact(4).enumerate().fold(0u64, |s, (i, w)| s.wrapping_add(u64::from(u32::from_le_bytes([w[0], w[1], w[2], w[3]])).wrapping_mul(2 * (first + i) as u64 + 1)))
}

/// RAM that experts leave free when not all of them fit.
const RAM_LEFT: usize = 2 << 30;
/// Bytes of RAM that can be taken; None: this system does not tell.
fn ram_free() -> Option<usize> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib: usize = text.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?.trim().trim_end_matches(" kB").parse().ok()?;
    Some(kib * 1024)
}

#[cfg(target_os = "linux")]
mod sched {
    unsafe extern "C" {
        pub fn sched_setaffinity(pid: i32, bytes: usize, mask: *const u64) -> i32;
        pub fn sched_getaffinity(pid: i32, bytes: usize, mask: *mut u64) -> i32;
    }
}

/// Keep this thread on `cpus`. Where that fails the system places it: slower, not wrong.
fn pin(cpus: &[usize]) {
    #[cfg(target_os = "linux")]
    {
        let mut mask = [0u64; 16];
        for &c in cpus { mask[c / 64] |= 1 << (c % 64); }
        // SAFETY: the mask has the size it is said to have
        unsafe { sched::sched_setaffinity(0, 128, mask.as_ptr()); }
    }
    let _ = cpus;
}

/// A logical CPU for each thread of the team: one per core, of the socket where this process may use the most. The second thread of a core adds nothing to
/// arithmetic that waits for memory, and memory of another socket is slower.
pub fn team_cpus() -> Vec<usize> {
    #[cfg(target_os = "linux")]
    {
        let mut mask = [0u64; 16];
        // SAFETY: the mask has the size it is said to have
        let ok = unsafe { sched::sched_getaffinity(0, 128, mask.as_mut_ptr()) } == 0;
        let id = |cpu: usize, what: &str| std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/{what}")).ok()?.trim().parse::<usize>().ok();
        let mut sockets: std::collections::BTreeMap<usize, std::collections::BTreeMap<usize, usize>> = Default::default();
        for cpu in (0..1024).filter(|c| ok && mask[c / 64] >> (c % 64) & 1 == 1) {
            if let (Some(s), Some(core)) = (id(cpu, "physical_package_id"), id(cpu, "core_id")) { sockets.entry(s).or_default().entry(core).or_insert(cpu); }
        }
        if let Some(cores) = sockets.into_values().rev().max_by_key(|c| c.len()) { return cores.into_values().collect(); }
    }
    // shortcut: elsewhere half of the logical CPUs, placed by the system; ask it for the cores when someone runs experts there
    (0..std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).max(1))).collect()
}

/// Page-locked memory that the cards and the team share, in 32-bit words (`moe_post` and `moe_merge` in ferrix.cu): number of the last post; at DONE the last
/// post that the team has answered, on a cache line of its own; at LOST not 0 once a card waited in vain for the other; from POSTS on the last POSTS_KEPT posts of POST words each; from ROWS on the hidden rows of BATCH_MAX requests in
/// fp16, and from OUTS on one fp32 row for each expert that they can choose.
const DONE: usize = 32;
const LOST: usize = 48;
const POSTS: usize = 64;
const POSTS_KEPT: u32 = 64;
const POST: usize = 68;
const ROWS: usize = POSTS + POSTS_KEPT as usize * POST;
const OUTS: usize = ROWS + BATCH_MAX * WIDE / 2;
/// Experts that the requests of a decode step can choose in a layer: rank r of request i is i * USED_MAX + r.
const CHOICES: usize = BATCH_MAX * USED_MAX;
/// Size of MoePick in ferrix.cu.
const PICK_WORDS: usize = 3 * CHOICES + BATCH_MAX + 4;
/// Words of Rows::host in front of the sums: 256 counts and their total, up to an even number.
const ROWS_SUMS: usize = 258;

/// How the card's experts are chosen. The use of an expert counts one per token that picks it, and halves every HALF tokens. One that a token misses takes the
/// place of the least used one if its count is MARGIN times higher and a bit more. By a trace of 8 texts these numbers put 88% of the picks on the card with
/// 118 places for 256 experts, at 6 copies per token; a half-life of 32 gives 89% at 16 copies.
const HALF: f64 = 128.0;
const MARGIN: f64 = 1.5;
const MORE: f64 = 0.25;
/// The places of the second card in the map that the kernels read (MOE_FAR in ferrix.cu).
const FAR: i32 = 0x8000;
/// Swaps under way at a time. A copy takes 0.2 ms.
const MOVES: usize = 64;

/// The experts of one layer that are on the card.
struct Seats {
    /// use of each expert, in units of `unit`, which grows instead of the counts getting smaller
    used: Vec<f64>,
    unit: f64,
    /// who has each place; None: empty
    held: Vec<Option<usize>>,
    /// a copy into this place is under way
    busy: Vec<bool>,
}

impl Seats {
    pub fn new(experts: usize, places: usize) -> Self { Self { used: vec![0.0; experts], unit: 1.0, held: vec![None; places], busy: vec![false; places] } }

    /// A token picked these.
    fn count(&mut self, ids: impl Iterator<Item = usize>) {
        self.unit *= 2f64.powf(1.0 / HALF);
        for id in ids { self.used[id] += self.unit; }
        if self.unit > 1e100 { for u in &mut self.used { *u /= self.unit; } self.unit = 1.0; }
    }

    /// The one of `places` that expert `id`, not on a card, should have, and who loses it.
    fn place_for(&mut self, id: usize, places: impl RangeBounds<usize>) -> Option<(usize, Option<usize>)> {
        if self.held.contains(&Some(id)) { return None; } // there or on its way
        let use_of = |p: usize| self.held[p].map_or(-1.0, |h| self.used[h]);
        let p = (0..self.held.len()).filter(|p| places.contains(p) && !self.busy[*p]).min_by(|&a, &b| use_of(a).total_cmp(&use_of(b)))?;
        let loser = self.held[p];
        if loser.is_some() && self.used[id] <= use_of(p) * MARGIN + MORE * self.unit { return None; }
        (self.held[p], self.busy[p]) = (Some(id), true);
        Some((p, loser))
    }

    /// The copy into place `p` is over.
    fn settle(&mut self, p: usize, good: bool) { self.busy[p] = false; if !good { self.held[p] = None; } }

    /// `t` tokens of a prompt picked each expert `n` times. As if they had picked it evenly.
    fn count_rows(&mut self, n: &[i32], t: usize) {
        let grow = 2f64.powf(1.0 / HALF);
        let all = self.unit * grow * (grow.powi(t as i32) - 1.0) / (grow - 1.0) / t as f64;
        for (u, &n) in self.used.iter_mut().zip(n) { *u += all * f64::from(n); }
        self.unit *= grow.powi(t as i32);
        if self.unit > 1e100 { for u in &mut self.used { *u /= self.unit; } self.unit = 1.0; }
    }
}

/// Rows of the hidden state that a kernel of a prompt call takes at a time, and tokens of an expert (MOE_C in ferrix.cu).
const TILE: usize = 8;
/// Experts that a prompt copies at a time. There are places for twice as many guests: one half arrives while the card runs the other.
const GUESTS: usize = 16;
/// Most rows of a prompt call and layer that the CPU team takes.
const CPU_ROWS: usize = 256;
/// The slot of a guest (MoeJob in ferrix.cu).
const GUEST: u16 = 1 << 15;

/// The experts of a launch of a prompt call (MoeJobs in ferrix.cu): number, slot, token tiles in front of its first one.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct OneJob { id: u16, slot: u16, first: i32 }
#[repr(C)]
#[derive(Clone, Copy)]
struct Jobs { n: i32, tiles: i32, job: [OneJob; 256] }
// SAFETY: plain numbers in the layout of the kernels' struct
unsafe impl cudarc::driver::DeviceRepr for Jobs {}
/// Buffers of the engine that a prompt call uses between two mixers (MoeRows in ferrix.cu): fp16 rows of the experts' hidden layer, and fp32 output rows, two
/// ranks of every token in each buffer.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RowsOut { pub of: [u64; USED_MAX / 2] }
// SAFETY: as above
unsafe impl cudarc::driver::DeviceRepr for RowsOut {}

/// Copy expert `id` of layer `layer` into place `place`, once the card has posted number `after`. `loser` had it.
struct Move { layer: usize, id: usize, place: usize, after: u32, loser: Option<usize> }

/// A thread of the team that finds nothing to do for this long sleeps: between the tokens of an answer it must not, a core takes 50 ms and more to reach
/// its clock again.
const IDLE: Duration = Duration::from_millis(100);
/// Rows of gate and up, and of down, that a thread takes at a time.
const GATE_ROWS: usize = 8;
const DOWN_ROWS: usize = 32;

/// On cache lines of its own (two: the CPU fetches them in pairs).
#[repr(align(128))]
#[derive(Default)]
struct Line<T>(T);

/// An expert for one hidden row `x`.
#[derive(Clone, Copy)]
struct Task { id: usize, x: *const u16, out: *mut f32 }

struct Job { layer: usize, tasks: Vec<Task> }

/// What the threads of the team share. The leader writes `job` while the others wait for `epoch`; `mid` is written in the parts that the counters hand out.
struct Shared {
    experts: Experts,
    math: Math,
    /// silu of every fp16 value, from the card
    silu: Vec<f32>,
    job: UnsafeCell<Job>,
    mid: UnsafeCell<Vec<f32>>,
    epoch: Line<AtomicU32>,
    gate_next: Line<AtomicUsize>,
    down_next: Line<AtomicUsize>,
    down_done: Line<AtomicUsize>,
    /// chunks of `mid` that are there, per task
    ready: [Line<AtomicUsize>; CHOICES],
    idle: Line<AtomicUsize>,
    asleep: Line<AtomicUsize>,
    awake: AtomicBool,
    stop: AtomicBool,
    /// where each expert is on the card, [layers][experts], -1: not there; the kernels read it
    places: HostMem,
    /// by layer. A place whose expert `places` names is written only after two more posts, or by a prompt behind the launches that read it.
    held: Mutex<Vec<Seats>>,
    /// places per layer; a change with `renew` empties all of them (Moe::seat)
    seats: AtomicUsize,
    /// how many of them are on the first card
    near: AtomicUsize,
    /// copies to the second card that a prompt asks for
    wishes: Mutex<Vec<Move>>,
    renew: AtomicBool,
    picks: AtomicU64,
    misses: AtomicU64,
    copies: AtomicU64,
    /// nanoseconds from seeing a post to answering it
    work: AtomicU64,
    /// tasks of a prompt call and their layer: the engine puts them here and counts `rows_put` up, the leader `rows_done` when their rows are there
    rows: Mutex<(usize, Vec<Task>)>,
    rows_put: AtomicU32,
    rows_done: AtomicU32,
    /// nanoseconds that the team takes for a task, a running mean; 0: not known yet
    task_ns: AtomicU64,
}
// SAFETY: see above; the pointers of a job stay valid until the leader has counted all its chunks
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

/// What a thread of the team works with.
struct Desk { x: Box<Lanes>, mid: Box<Lanes>, wide: Vec<f32> }
impl Desk { fn new() -> Self { Self { x: Lanes::new(), mid: Lanes::new(), wide: vec![0.0; WIDE] } } }

/// A thread of the team that dies would leave the card waiting for ever, and with it every program on it.
struct Alive;
impl Drop for Alive {
    fn drop(&mut self) {
        if std::thread::panicking() { eprintln!("ferrix: a CPU thread for the experts failed"); std::process::abort(); }
    }
}

impl Shared {
    fn place(&self, layer: usize, id: usize, c: &Cfg) -> &AtomicI32 {
        let i = layer * c.experts + id;
        assert!(id < c.experts && i * 4 < self.places.len());
        // SAFETY: in range and aligned; the host only touches it this way
        unsafe { AtomicI32::from_ptr((self.places.at() as *mut i32).add(i)) }
    }

    /// Place `p` of a layer in the map of the kernels: the first ones are on the first card.
    fn number(&self, p: usize) -> i32 { let near = self.near.load(Relaxed); if p < near { p as i32 } else { FAR + (p - near) as i32 } }

    /// This thread's share of the job.
    fn share(&self, d: &mut Desk) {
        // SAFETY: the leader does not touch the job while its chunks are not all counted
        let job = unsafe { &*self.job.get() };
        let l = &self.experts.layers[job.layer];
        let inter = l.gate.n;
        let mut row = std::ptr::null();
        let (gates, downs) = (inter / GATE_ROWS, l.down.n / DOWN_ROWS);
        let mid = |t: usize| unsafe { (*self.mid.get()).as_mut_ptr().add(t * inter) };
        loop {
            let i = self.gate_next.0.fetch_add(1, Relaxed);
            if i >= gates * job.tasks.len() { break; }
            let (t, from) = (i / gates, i % gates * GATE_ROWS);
            if job.tasks[t].x != row {
                row = job.tasks[t].x;
                // SAFETY: a row has WIDE values
                self.math.widen(unsafe { std::slice::from_raw_parts(row, WIDE) }, &mut d.wide);
                d.x.set(&l.gate, &d.wide);
            }
            let [gate, up, _] = self.experts.mats(job.layer, job.tasks[t].id);
            for r in from..from + GATE_ROWS {
                let (g, u) = (self.math.row(&l.gate, gate, r, &d.x), self.math.row(&l.up, up, r, &d.x));
                // rounded to fp16 where the kernels do
                let m = self.silu[self.math.half(g) as usize] * f16_value(self.math.half(u)) as f32;
                // SAFETY: this chunk is this thread's
                unsafe { *mid(t).add(r) = f16_value(self.math.half(m)) as f32; }
            }
            self.ready[t].0.fetch_add(1, Release);
        }
        let mut have = None;
        loop {
            let i = self.down_next.0.fetch_add(1, Relaxed);
            if i >= downs * job.tasks.len() { break; }
            let (t, from) = (i / downs, i % downs * DOWN_ROWS);
            if have != Some(t) {
                while self.ready[t].0.load(Acquire) < gates { std::hint::spin_loop(); }
                // SAFETY: all of it is there
                d.mid.set(&l.down, unsafe { std::slice::from_raw_parts(mid(t), inter) });
                have = Some(t);
            }
            let [_, _, down] = self.experts.mats(job.layer, job.tasks[t].id);
            for r in from..from + DOWN_ROWS {
                // SAFETY: this chunk is this thread's
                unsafe { *job.tasks[t].out.add(r) = self.math.row(&l.down, down, r, &d.mid); }
            }
            self.down_done.0.fetch_add(1, Release);
        }
    }

    fn work(&self) {
        let _alive = Alive;
        let mut desk = Desk::new();
        let mut seen = 0;
        loop {
            let (mut spins, since) = (0u32, Instant::now());
            while self.epoch.0.load(Acquire) == seen {
                if self.stop.load(Relaxed) { return; }
                std::hint::spin_loop();
                spins += 1;
                if spins % 4096 == 0 && since.elapsed() > IDLE {
                    self.asleep.0.fetch_add(1, SeqCst);
                    while self.epoch.0.load(SeqCst) == seen && !self.stop.load(SeqCst) { std::thread::park(); }
                    self.asleep.0.fetch_sub(1, SeqCst);
                }
            }
            seen = seen.wrapping_add(1);
            self.share(&mut desk);
            self.idle.0.fetch_add(1, Release);
        }
    }

    /// Run up to CHOICES tasks with the whole team, which is idle before and after. `done`: all rows are there.
    fn run(&self, desk: &mut Desk, team: &[std::thread::Thread], layer: usize, tasks: impl Iterator<Item = Task>, done: impl FnOnce()) {
        let t0 = Instant::now();
        // SAFETY: the others are idle
        let job = unsafe { &mut *self.job.get() };
        job.layer = layer;
        job.tasks.clear();
        job.tasks.extend(tasks);
        let n = job.tasks.len();
        assert!(n <= CHOICES);
        for r in &self.ready { r.0.store(0, Relaxed); }
        for n in [&self.gate_next, &self.down_next, &self.down_done, &self.idle] { n.0.store(0, Relaxed); }
        self.epoch.0.fetch_add(1, SeqCst);
        if self.asleep.0.load(SeqCst) > 0 { for t in team { t.unpark(); } }
        self.share(desk);
        while self.down_done.0.load(Acquire) < n * (WIDE / DOWN_ROWS) { std::hint::spin_loop(); }
        done();
        if n > 0 {
            let (ns, mean) = (t0.elapsed().as_nanos() as u64 / n as u64, self.task_ns.load(Relaxed));
            self.task_ns.store(if mean == 0 { ns } else { (mean * 15 + ns) / 16 }, Relaxed);
        }
        while self.idle.0.load(Acquire) < team.len() { std::hint::spin_loop(); }
    }

    /// Answer the posts at `mail` until `stop`, and keep the experts in most use on the card. `team`: the other threads. `movers`: takes the copies, and gives
    /// each back with whether it is good.
    fn lead(&self, mail: *mut u32, c: &Cfg, team: &[std::thread::Thread], movers: &(mpsc::Sender<Move>, mpsc::Receiver<(Move, bool)>)) {
        let _alive = Alive;
        let mut desk = Desk::new();
        // SAFETY: the mail outlives the team, and the card writes the number of a post after everything else of it
        let word = |i: usize| unsafe { AtomicU32::from_ptr(mail.add(i)) };
        // SAFETY: as above
        let (x, rows) = unsafe { (mail.add(ROWS) as *const u16, mail.add(OUTS) as *mut f32) };
        let (mut seen, mut spins, mut last) = (0u32, 0u32, Instant::now());
        let empty = || self.experts.layers.iter().map(|_| Seats::new(c.experts, self.seats.load(Relaxed))).collect::<Vec<_>>();
        let (mut waiting, mut under_way) = (std::collections::VecDeque::<Move>::new(), 0);
        let mut tasks = Vec::<Task>::with_capacity(CHOICES);
        loop {
            let post = word(0).load(Acquire);
            // copies that are there, and those that may begin: nothing on the card uses the place any more
            while let Ok((m, good)) = movers.1.try_recv() {
                under_way -= 1;
                self.held.lock().unwrap()[m.layer].settle(m.place, good);
                if good { self.place(m.layer, m.id, c).store(self.number(m.place), SeqCst); self.copies.fetch_add(1, Relaxed); }
            }
            while waiting.front().is_some_and(|m| post.wrapping_sub(m.after) as i32 >= 0) { let _ = movers.0.send(waiting.pop_front().unwrap()); }
            if post == seen {
                if self.stop.load(Relaxed) { return; }
                if self.renew.load(Acquire) {
                    // the card is idle (Moe::seat)
                    under_way -= waiting.len();
                    for m in waiting.drain(..).chain(self.wishes.lock().unwrap().drain(..)) { self.experts.release(m.layer, std::iter::once(m.id)); }
                    while under_way > 0 { if movers.1.recv().is_err() { return; } under_way -= 1; }
                    for l in 0..self.experts.layers.len() { for id in 0..c.experts { self.place(l, id, c).store(-1, SeqCst); } }
                    *self.held.lock().unwrap() = empty();
                    self.renew.store(false, Release);
                }
                for m in self.wishes.lock().unwrap().drain(..) { under_way += 1; waiting.push_back(m); }
                let put = self.rows_put.load(Acquire);
                if put != self.rows_done.load(Relaxed) {
                    let (layer, tasks) = &*self.rows.lock().unwrap();
                    for t in tasks.chunks(CHOICES) { self.run(&mut desk, team, *layer, t.iter().copied(), || ()); }
                    self.rows_done.store(put, Release);
                    last = Instant::now();
                }
                std::hint::spin_loop();
                spins += 1;
                if spins % 4096 == 0 {
                    if self.awake.swap(false, Relaxed) { last = Instant::now(); }
                    // a post may come late, so this sleep always ends
                    else if last.elapsed() > IDLE { std::thread::park_timeout(Duration::from_millis(1)); }
                }
                continue;
            }
            // posts without work for the team do not wait for it: some may be gone, which only the counts miss
            if post.wrapping_sub(seen) > POSTS_KEPT / 2 { seen = post.wrapping_sub(POSTS_KEPT / 2); }
            seen = seen.wrapping_add(1);
            let at = POSTS + (seen.wrapping_sub(1) % POSTS_KEPT) as usize * POST;
            let [layer, n, low, high] = std::array::from_fn(|i| word(at + i).load(Relaxed));
            let (layer, n, miss) = (layer as usize, n as usize, u64::from(low) | u64::from(high) << 32);
            let ids: [usize; CHOICES] = std::array::from_fn(|k| (word(at + 4 + k).load(Relaxed) & 0xffff) as usize);
            if layer >= self.experts.layers.len() || n > BATCH_MAX { continue; } // overwritten while it was read
            if miss != 0 {
                let t0 = Instant::now();
                tasks.clear();
                tasks.extend(ids.iter().enumerate().filter(|(k, _)| miss >> k & 1 == 1).filter_map(|(k, &id)| {
                    // SAFETY: the mail has a hidden row for every request and a row for every choice
                    let (x, out) = unsafe { (x.add(k / USED_MAX * WIDE), rows.add(k * WIDE)) };
                    if id < c.experts { return Some(Task { id, x, out }); }
                    // the router gave a NaN: so does the token
                    unsafe { std::slice::from_raw_parts_mut(out, WIDE) }.fill(f32::NAN);
                    None
                }));
                loop {
                    let n = self.first(layer, &mut tasks, c);
                    let last = n == tasks.len();
                    self.run(&mut desk, team, layer, tasks[..n].iter().copied(), || if last { word(DONE).store(seen, Release) });
                    self.experts.release(layer, tasks.drain(..n).map(|t| t.id));
                    if last { break; }
                }
                self.work.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
            }
            // while the card goes on
            let seats = &mut self.held.lock().unwrap()[layer];
            for ids in ids.chunks(USED_MAX).take(n) { seats.count(ids[..c.used].iter().copied().filter(|&id| id < c.experts)); }
            self.picks.fetch_add((n * c.used) as u64, Relaxed);
            self.misses.fetch_add(u64::from(miss.count_ones()), Relaxed);
            for id in (0..n * USED_MAX).filter(|&k| miss >> k & 1 == 1 && ids[k] < c.experts).map(|k| ids[k]) {
                if under_way >= MOVES { break; }
                if !self.experts.hold_long(layer, id) { continue; }
                let Some((place, loser)) = seats.place_for(id, ..) else { self.experts.release(layer, std::iter::once(id)); continue };
                let mut after = post;
                if let Some(loser) = loser {
                    self.place(layer, loser, c).store(-1, SeqCst);
                    // a post that read the place before this is the last one that came, or the one after it: when a second one follows, its launches are over
                    after = word(0).load(SeqCst).wrapping_add(2);
                }
                under_way += 1;
                waiting.push_back(Move { layer, id, place, after, loser });
            }
            last = Instant::now();
        }
    }

    /// What the experts of a layer are worth in RAM: `ids` most, the first ones above the others, then by use, and last those that a card has.
    fn worth(&self, layer: usize, c: &Cfg, ids: impl ExactSizeIterator<Item = usize>) -> Vec<f64> {
        let mut worth: Vec<f64> = self.held.lock().unwrap()[layer].used.iter().enumerate().map(|(id, u)| if self.place(layer, id, c).load(Relaxed) < 0 { *u } else { u * 1e-9 }).collect();
        let n = ids.len();
        for (i, id) in ids.enumerate() { worth[id] = 1e200 * (n - i) as f64; }
        worth
    }

    /// Bring those of `tasks` that are in RAM to the front and hold them, and have the others read. How many: 0 only if there are none.
    fn first(&self, layer: usize, tasks: &mut [Task], c: &Cfg) -> usize {
        let Some(d) = &self.experts.disk else { return tasks.len() };
        let hold = |f: &mut Frames, tasks: &mut [Task]| { let mut n = 0; for i in 0..tasks.len() { if f.hold(tasks[i].id) { tasks.swap(i, n); n += 1; } } n };
        {
            let f = &mut d.frames.lock().unwrap()[layer];
            if tasks.iter().all(|t| f.has(t.id)) { return hold(f, tasks); }
        }
        let worth = self.worth(layer, c, tasks.iter().map(|t| t.id));
        let mut f = d.frames.lock().unwrap();
        loop {
            // under the lock that `wait` gives back: one that came before it wakes nobody
            let n = hold(&mut f[layer], tasks);
            self.experts.ask(d, &mut f[layer], layer, tasks[n..].iter().map(|t| t.id), &worth);
            if n > 0 { return n; }
            f = d.there.wait(f).unwrap();
        }
    }

    /// Hold the first `now` of `ids` in RAM, and have the others read as far as there are frames for them. False: some of the first ones are not there yet, and
    /// none is held; with `wait` that does not happen.
    fn fetch(&self, layer: usize, c: &Cfg, ids: &[usize], now: usize, wait: bool) -> bool {
        let Some(d) = &self.experts.disk else { return true };
        let worth = self.worth(layer, c, ids.iter().copied());
        let (mut f, mut have) = (d.frames.lock().unwrap(), 0);
        loop {
            self.experts.ask(d, &mut f[layer], layer, ids.iter().copied(), &worth);
            if !wait && !ids[..now].iter().all(|&id| f[layer].has(id)) { return false; }
            while have < now && f[layer].hold(ids[have]) { have += 1; }
            if have == now { return true; }
            f = d.there.wait(f).unwrap();
        }
    }

    /// Do the copies to the card that the leader asks for, on a stream of their own. Each is checked there: this path can flip a bit (issue #64).
    fn carry(&self, c: &Cfg, ends: &mut [End], moves: mpsc::Receiver<Move>, back: mpsc::Sender<(Move, bool)>) -> R {
        let near = self.near.load(Relaxed);
        for m in moves {
            let (card, place) = if m.place < near { (0, m.place) } else { (1, m.place - near) };
            let End { gpu, sum, pool, got } = &mut ends[card];
            gpu.ctx.bind_to_thread()?;
            let (bytes, want) = (self.experts.bytes(m.layer, m.id), self.experts.sums[m.layer * (self.experts.sums.len() / self.experts.layers.len()) + m.id].load(Relaxed));
            let (to, words) = (pool[m.layer] + (place * bytes.len()) as u64, (bytes.len() / 4) as i64);
            if let Some(id) = m.loser { self.rescue(c, gpu, to, m.layer, id)?; }
            let mut good = false;
            for attempt in 1..=crate::gpu::UPLOAD_TRIES {
                // SAFETY: the place is this copy's alone (Seats::busy), and the source lives as long as `self`
                unsafe { cudarc::driver::result::memcpy_htod_async(to, bytes, gpu.stream.cu_stream())?; }
                gpu.stream.memset_zeros(got)?;
                launch!(gpu, sum, (32, 1), 256, 0; &to, &words, &mut *got)?;
                gpu.stream.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC))?.synchronize()?;
                good = gpu.stream.clone_dtoh(got)?[0] == want;
                if good { break; }
                eprintln!("ferrix: expert {} of layer {} arrived wrong on the card (try {attempt} of {})", m.id, m.layer, crate::gpu::UPLOAD_TRIES);
            }
            self.experts.release(m.layer, std::iter::once(m.id));
            if back.send((m, good)).is_err() { break; }
        }
        Ok(())
    }
}

impl Shared {
    /// Expert `id` is about to lose its place `from` on a card. If RAM does not have it and has others that are worth less, copy it back: the card is faster
    /// than the file.
    fn rescue(&self, c: &Cfg, gpu: &Gpu, from: u64, layer: usize, id: usize) -> R {
        let Some(d) = &self.experts.disk else { return Ok(()) };
        let worth = self.worth(layer, c, std::iter::empty());
        let Some(frame) = d.frames.lock().unwrap()[layer].lend(id, &worth) else { return Ok(()) };
        let l = &self.experts.layers[layer];
        // SAFETY: the frame is in range, and this copy's alone until `keep`
        let to = unsafe { std::slice::from_raw_parts_mut((self.experts.mem.at() as *mut u8).add(l.at + frame * l.each), l.each) };
        // SAFETY: the place holds the expert until the copy that follows
        unsafe { result::memcpy_dtoh_async(to, from, gpu.stream.cu_stream())?; }
        gpu.stream.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC))?.synchronize()?;
        let at = layer * c.experts + id;
        let good = word_sum(to, 0) == self.experts.sums[at].load(Relaxed);
        if !good { eprintln!("ferrix: expert {id} of layer {layer} arrived wrong in RAM"); } // the file has the right bytes
        let f = &mut d.frames.lock().unwrap()[layer];
        if f.keep(frame, id, good) { self.experts.home[at].store(frame, Release); }
        d.there.notify_all();
        Ok(())
    }
}

/// Where copies of experts go: a card with a stream for them, `word_sum`, its places by layer, and a number for the sum.
struct End { gpu: Gpu, sum: CudaFunction, pool: Vec<u64>, got: CudaSlice<u64> }
impl End {
    fn new(gpu: &Gpu, pool: &[u64]) -> R<Self> {
        let gpu = Gpu { stream: gpu.ctx.new_stream()?, ..gpu.clone() };
        Ok(Self { sum: gpu.func("word_sum")?, pool: pool.to_vec(), got: gpu.stream.alloc_zeros(1)?, gpu })
    }
}

/// The kernels that run the experts of a decode step on a card, and their memory there. `each` layer has the same number of places.
struct Places {
    /// owns the places
    _mem: CudaSlice<u8>,
    /// how many a layer has
    n: usize,
    /// address of every layer's first place
    at: Vec<u64>,
    /// gate and up of the experts on the card, and their output rows by request and rank
    mid: CudaSlice<u16>,
    out: CudaSlice<f32>,
    /// moe_gate_up_q4 and q5, moe_down_q4, q5 and q6
    gate_up: [CudaFunction; 2],
    down: [CudaFunction; 3],
}
impl Places {
    /// With all the memory of the card but `reserve` bytes.
    fn new(gpu: &Gpu, layers: &[LayerAt], c: &Cfg, reserve: usize) -> R<Self> {
        let s = &gpu.stream;
        let (mid, out) = (s.alloc_zeros(CHOICES * c.inter)?, s.alloc_zeros(CHOICES * WIDE)?);
        let n = (gpu.vram_free()?.saturating_sub(reserve) / layers.iter().map(|l| l.each).sum::<usize>()).min(c.experts);
        let mem = s.alloc_zeros::<u8>(layers.iter().map(|l| l.each * n).sum::<usize>().max(1))?;
        let at = layers.iter().scan(mem.device_ptr(s).0, |next, l| { let at = *next; *next += (l.each * n) as u64; Some(at) }).collect();
        Ok(Self { _mem: mem, n, at, mid, out, gate_up: [gpu.func("moe_gate_up_q4")?, gpu.func("moe_gate_up_q5")?], down: [gpu.func("moe_down_q4")?, gpu.func("moe_down_q5")?, gpu.func("moe_down_q6")?] })
    }

    /// Run those of layer `li` that `pick` names for the rows `x` of `n` requests, or of any number of them (0).
    fn run(&self, gpu: &Gpu, prof: &Prof, c: &Cfg, layers: &[LayerAt], li: usize, x: &CudaSlice<u16>, pick: &CudaSlice<u32>, n: usize) -> R {
        let l = &layers[li];
        let (pool, each, down_at) = (self.at[li], l.each as i64, (l.gate.bytes() + l.up.bytes()) as i64);
        // shortcut: one shape of launch for every card, the best of a probe on the RTX 3060; tune it when #115 is worked on
        let blocks = gpu.info.sms * 2;
        // all of them, as if they were on the card
        let (bytes, flops) = (|b: usize| (b * c.used * n) as u64, |p: &Planes| (2 * p.n * p.k * c.used * n) as u64);
        // rows of gate and up that a warp takes at a time: with several requests, each needs another hidden row
        let run = if n == 1 { 1i32 } else { 8 };
        prof.timed(gpu, "moe.gate_up", bytes(l.gate.bytes() + l.up.bytes()), 2 * flops(&l.gate), || launch!(gpu, self.gate_up[l.gate.high()], (blocks, 1), 256, 0; x, &pool, &each, &self.mid, pick, &run))?;
        prof.timed(gpu, "moe.down", bytes(l.down.bytes()), flops(&l.down), || launch!(gpu, self.down[l.down.high()], (blocks, 1), 256, 0; &self.mid, &pool, &each, &down_at, &self.out, pick))
    }
}

/// A second card that only holds experts and runs them in decode steps. It reads the posts of the first card and writes the rows to the page-locked memory, as the
/// CPU team does; its launches for the layers of a step wait there for the posts.
struct Far {
    gpu: Gpu,
    places: Places,
    /// the hidden rows, what the post chose here (MoePick in ferrix.cu), and the number of the last post read
    x: CudaSlice<u16>,
    pick: CudaSlice<u32>,
    seq: CudaSlice<u32>,
    take: CudaFunction,
    send: CudaFunction,
    /// the launches of a whole step
    step: RefCell<Option<DecodeGraph>>,
}
impl Far {
    /// `layers`: those of the next posts.
    fn launch(&self, c: &Cfg, of: &[LayerAt], layers: std::ops::Range<usize>, mail: u64) -> R<u64> {
        let (g, d, prof) = (&self.gpu, WIDE as i32, Prof::default());
        for li in layers.clone() {
            let layer = li as i32;
            launch!(g, self.take, (1, 1), 256, 0; &mail, &self.seq, &self.pick, &self.x, &d, &layer)?;
            self.places.run(g, &prof, c, of, li, &self.x, &self.pick, 0)?;
            launch!(g, self.send, (1, 1), 256, 0; &mail, &self.seq, &self.pick, &self.places.out, &d)?;
        }
        Ok(4 * layers.len() as u64)
    }
}

/// The router of layer `layer` (counted on this card): fp32 rows [experts, hidden], then the row of the shared expert's gate.
pub struct Route { pub layer: i32, pub w: CudaSlice<f32> }

/// What the calls of a prompt need. A call groups its tokens by expert, and the engine's thread launches the experts: those that are on the card, and others as
/// their copies arrive. The CPU team runs those with the fewest tokens meanwhile, as many as it can while the copies take.
struct Rows {
    /// router logits [tokens][experts + 1], the choice per token (moe_pick_rows), tokens per expert, and the tokens by expert (moe_group, moe_list)
    z: CudaSlice<f32>,
    id: CudaSlice<i32>,
    p: CudaSlice<f32>,
    cnt: CudaSlice<i32>,
    off: CudaSlice<i32>,
    next: CudaSlice<i32>,
    list: CudaSlice<u32>,
    /// tokens per expert and their total; behind them two times GUESTS sums of copies
    host: HostMem,
    /// owns the guests' places, `each` bytes apart
    _mem: CudaSlice<u8>,
    guests: u64,
    each: usize,
    /// a stream for the copies, and their sums on the card
    copy: Gpu,
    _sums: CudaSlice<u64>,
    sums: u64,
    /// the last launch that read each half of the guests
    read: RefCell<[Option<CudaEvent>; 2]>,
    /// the end of the copies under way, by half of the sums
    sent: RefCell<[Option<CudaEvent>; 2]>,
    /// for the CPU team: CPU_ROWS hidden rows in fp16, then as many output rows in fp32
    cpu: HostMem,
    /// nanoseconds that the copy of an expert takes
    copy_ns: u64,
    route: CudaFunction,
    get: CudaFunction,
    put: CudaFunction,
    pick: CudaFunction,
    group: CudaFunction,
    fill: CudaFunction,
    sum: CudaFunction,
    merge: CudaFunction,
    gate_up: [CudaFunction; 2],
    down: [CudaFunction; 3],
}

/// An expert to copy to the card for a prompt: number, slot, address there.
type Load = (usize, u16, u64);

/// The experts of the layers of one card.
pub struct Moe {
    gpu: Gpu,
    pub cfg: Cfg,
    hidden: i32,
    route: CudaFunction,
    route_rows: CudaFunction,
    post: CudaFunction,
    merge: CudaFunction,
    /// router logits, the shared expert's gate behind them
    z: CudaSlice<f32>,
    /// what the router chose (MoePick in ferrix.cu)
    pick: CudaSlice<u32>,
    /// number of the last post
    seq: CudaSlice<u32>,
    shared: Arc<Shared>,
    leader: Option<std::thread::JoinHandle<()>>,
    mover: Option<std::thread::JoinHandle<()>>,
    readers: Vec<std::thread::JoinHandle<()>>,
    pool: Option<Places>,
    /// a card that `open` is to put experts on too
    pub second: Option<Gpu>,
    far: Option<Far>,
    /// for expert-test: the second card gets no part of a step
    pub absent: Cell<bool>,
    rows: Option<Rows>,
    cpus: Vec<usize>,
    /// behind the threads that use it
    mail: HostMem,
}

impl Moe {
    /// Read the experts of `layers` into RAM.
    pub fn load(gpu: &Gpu, st: &Weights, cfg: Cfg, hidden: usize, layers: std::ops::Range<usize>) -> R<Self> {
        if hidden != WIDE || cfg.inter != NARROW || cfg.used == 0 || cfg.used > USED_MAX || cfg.experts > 256 { return Err(format!("unsupported experts for the current kernels: {cfg:?}").into()); }
        let (t0, s, cpus, math) = (Instant::now(), &gpu.stream, team_cpus(), Math::best());
        let mut table = s.alloc_zeros::<u32>(1 << 16)?; // as bits: some of them are NaN, which no read-back check finds equal
        let f = gpu.func("moe_silu")?;
        launch!(gpu, f, (256, 1), 256, 0; &mut table)?;
        let silu = gpu.read_verified("silu table", &table)?.into_iter().map(f32::from_bits).collect();
        let experts = Experts::load(gpu, st, &cfg, layers, &cpus)?;
        let frames = experts.mem.len() / experts.layers.iter().map(|l| l.each).sum::<usize>();
        eprintln!("ferrix: {} of the {} experts of each of {} layers in {} MiB of RAM, {}; {} CPU threads run those that are not on the card ({math:?})", frames, cfg.experts, experts.layers.len(), experts.mem.len() >> 20,
            if frames < cfg.experts { "the others are read from the file when they are needed".into() } else { format!("read in {:.1} s", t0.elapsed().as_secs_f64()) }, cpus.len());
        let mut places = HostMem::raw(gpu, experts.layers.len() * cfg.experts * 4)?;
        places.words(experts.layers.len() * cfg.experts).fill(f32::from_bits(u32::MAX)); // -1: none is on the card
        let shared = Arc::new(Shared {
            experts, math, silu, job: UnsafeCell::new(Job { layer: 0, tasks: Vec::with_capacity(CHOICES) }), mid: UnsafeCell::new(vec![0.0; CHOICES * cfg.inter]),
            epoch: Line::default(), gate_next: Line::default(), down_next: Line::default(), down_done: Line::default(), ready: std::array::from_fn(|_| Line::default()), idle: Line::default(), asleep: Line::default(),
            awake: AtomicBool::new(false), stop: AtomicBool::new(false), places, held: Mutex::new(Vec::new()), seats: AtomicUsize::new(0), near: AtomicUsize::new(0), wishes: Mutex::new(Vec::new()), renew: AtomicBool::new(false),
            picks: AtomicU64::new(0), misses: AtomicU64::new(0), copies: AtomicU64::new(0), work: AtomicU64::new(0),
            rows: Mutex::new((0, Vec::new())), rows_put: AtomicU32::new(0), rows_done: AtomicU32::new(0), task_ns: AtomicU64::new(0),
        });
        let mail = HostMem::new(gpu, (OUTS + CHOICES * WIDE) * 4)?;
        Ok(Self { gpu: gpu.clone(), cfg, hidden: hidden as i32, route: gpu.func("gemv_f32")?, route_rows: gpu.func("gemm_f32")?, post: gpu.func("moe_post")?, merge: gpu.func("moe_merge")?,
            z: s.alloc_zeros(BATCH_MAX * (cfg.experts + 1))?, pick: s.alloc_zeros(PICK_WORDS)?, seq: s.alloc_zeros(1)?, shared, leader: None, mover: None, readers: Vec::new(), pool: None, second: None, far: None, absent: Cell::new(false), rows: None, cpus, mail })
    }

    /// Take what prompt calls of up to `tmax` tokens need, and the rest of the card but `reserve` bytes for experts, and start the team. Once, before the first launch.
    pub fn open(&mut self, tmax: usize, reserve: usize) -> R {
        let (gpu, s, layers) = (&self.gpu, &self.gpu.stream, &self.shared.experts.layers);
        {
            let (each, picks) = (layers.iter().map(|l| l.each).max().unwrap_or(0), tmax * USED_MAX);
            let (mem, sums) = (s.alloc_zeros::<u8>(2 * GUESTS * each)?, s.alloc_zeros::<u64>(2 * GUESTS)?);
            let (guests, sums_at) = (mem.device_ptr(s).0, sums.device_ptr(s).0);
            self.rows = Some(Rows {
                z: s.alloc_zeros(tmax * (self.cfg.experts + 1))?, id: s.alloc_zeros(picks)?, p: s.alloc_zeros(tmax * (USED_MAX + 1))?, cnt: s.alloc_zeros(256)?, off: s.alloc_zeros(257)?, next: s.alloc_zeros(256)?,
                list: s.alloc_zeros(picks)?, host: HostMem::new(gpu, ROWS_SUMS * 4 + 2 * GUESTS * 8)?, guests, _mem: mem, each, copy: Gpu { stream: gpu.ctx.new_stream()?, ..gpu.clone() },
                sums: sums_at, _sums: sums, read: RefCell::new([None, None]), sent: RefCell::new([None, None]), cpu: HostMem::new(gpu, CPU_ROWS * WIDE * 6)?, copy_ns: 0, get: gpu.func("moe_get_rows")?, put: gpu.func("moe_put_rows")?, route: gpu.func("gemm_f32")?, pick: gpu.func("moe_pick_rows")?, group: gpu.func("moe_group")?, fill: gpu.func("moe_list")?,
                sum: gpu.func("word_sum")?, merge: gpu.func("moe_merge_rows")?, gate_up: [gpu.func("moe_rows_gate_up_q4")?, gpu.func("moe_rows_gate_up_q5")?],
                down: [gpu.func("moe_rows_down_q4")?, gpu.func("moe_rows_down_q5")?, gpu.func("moe_rows_down_q6")?],
            });
            s.synchronize()?;
        }
        let c = &self.cfg;
        let pool = Places::new(gpu, layers, c, reserve)?;
        let far = match &self.second {
            Some(g) => {
                g.ctx.bind_to_thread()?;
                let s = &g.stream;
                let (x, pick, seq) = (s.alloc_zeros(BATCH_MAX * WIDE)?, s.alloc_zeros(PICK_WORDS)?, s.alloc_zeros(1)?);
                let mut places = Places::new(g, layers, c, reserve)?;
                places.n = places.n.min(c.experts - pool.n);
                Some(Far { places, x, pick, seq, take: g.func("moe_take")?, send: g.func("moe_send")?, step: RefCell::new(None), gpu: g.clone() })
            }
            None => None,
        };
        self.shared.near.store(pool.n, Relaxed);
        *self.shared.held.lock().unwrap() = layers.iter().map(|_| Seats::new(c.experts, pool.n + far.as_ref().map_or(0, |f| f.places.n))).collect();
        self.shared.seats.store(pool.n + far.as_ref().map_or(0, |f| f.places.n), Relaxed);
        eprintln!("ferrix: places for {} of the {} experts of each layer on the {}{}", pool.n, c.experts, gpu.info.name, far.as_ref().map_or(String::new(), |f| format!(" and {} on the {}", f.places.n, f.gpu.info.name)));
        // SAFETY of Send: the threads are joined before the mail and the places go (Drop)
        let (moves, todo) = mpsc::channel();
        let (back, done) = mpsc::channel();
        let mut ends = vec![End::new(gpu, &pool.at)?];
        if let Some(f) = &far { ends.push(End::new(&f.gpu, &f.places.at)?); }
        gpu.ctx.bind_to_thread()?;
        for _ in 0..if self.shared.experts.disk.is_some() { READERS } else { 0 } {
            let sh = self.shared.clone();
            self.readers.push(std::thread::Builder::new().name("expert reads".into()).spawn(move || {
                let _alive = Alive;
                if let Err(e) = sh.experts.read() { panic!("an expert could not be read: {e}"); }
            })?);
        }
        let (sh, cfg) = (self.shared.clone(), self.cfg);
        self.mover = Some(std::thread::Builder::new().name("expert copies".into()).spawn(move || {
            let _alive = Alive;
            if let Err(e) = sh.carry(&cfg, &mut ends, todo, back) { panic!("a copy to the card failed: {e}"); }
        })?);
        let (sh, mail, cpus, cfg) = (self.shared.clone(), self.mail.at(), self.cpus.clone(), self.cfg);
        self.leader = Some(std::thread::Builder::new().name("experts".into()).spawn(move || {
            let team: Vec<_> = cpus[1..].iter().map(|&cpu| { let sh = sh.clone(); std::thread::spawn(move || { pin(&[cpu]); sh.work(); }) }).collect();
            pin(&cpus[..1]);
            sh.lead(mail as *mut u32, &cfg, &team.iter().map(|t| t.thread().clone()).collect::<Vec<_>>(), &(moves, done));
            for t in team { t.thread().unpark(); let _ = t.join(); }
        })?);
        (self.pool, self.far) = (Some(pool), far);
        // twice: the first time wakes the link up
        for _ in 0..2 {
            let w = self.rows.as_ref().unwrap();
            let loads: Vec<Load> = (0..GUESTS.min(self.cfg.experts)).map(|i| (i, GUEST | i as u16, w.guests + (i * w.each) as u64)).collect();
            let ids: Vec<usize> = loads.iter().map(|l| l.0).collect();
            self.shared.fetch(0, &self.cfg, &ids, ids.len(), true);
            let t0 = Instant::now();
            self.send(w, 0, (&loads, true), 0)?;
            self.arrive(w, 0, (&loads, true), 0)?;
            self.shared.experts.release(0, ids.into_iter());
            self.rows.as_mut().unwrap().copy_ns = t0.elapsed().as_nanos() as u64 / loads.len() as u64;
        }
        Ok(())
    }

    /// Use at most `places` of the places of each layer, all of them empty now. For tests: the card must be idle. Returns the number before.
    pub fn seat(&self, places: usize) -> R<usize> {
        self.gpu.stream.synchronize()?;
        let before = self.shared.seats.swap(places, Relaxed);
        self.shared.renew.store(true, Release);
        while self.shared.renew.load(Acquire) { self.wake(); std::thread::yield_now(); }
        Ok(before)
    }

    /// The file types of the experts of a layer.
    pub fn kind(&self, r: &Route) -> (usize, usize) { let l = &self.shared.experts.layers[r.layer as usize]; (l.gate.high(), l.down.high()) }

    /// Values of 75 random rows for which a prompt call and decode steps have other bits.
    pub fn check_rows(&self, r: &Route) -> R<usize> {
        const T: usize = 75;
        let (s, prof) = (&self.gpu.stream, Prof::default());
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut noise = |n: usize| -> Vec<u16> { (0..n).map(|_| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; f16_bits((seed >> 40) as f32 / (1 << 23) as f32 - 1.0) }).collect() };
        let (x, y) = (noise(T * WIDE), noise(T * WIDE));
        let (mid, out) = (s.alloc_zeros::<u16>(T * USED_MAX * NARROW)?, s.alloc_zeros::<f32>(T * USED_MAX * WIDE)?);
        let (xn, mut to) = (s.clone_htod(&x)?, s.clone_htod(&y)?);
        let grouped = self.post_rows(&prof, r, &xn, T)?;
        let of = std::array::from_fn(|i| out.device_ptr(s).0 + (i * 2 * T * WIDE * 4) as u64);
        self.merge_rows(&prof, r.layer, &xn, &mut to, T, grouped, mid.device_ptr(s).0, RowsOut { of })?;
        let rows = self.gpu.read_verified("rows", &to)?;
        let mut differ = 0;
        // each row alone, then in steps of 1 to BATCH_MAX requests
        let steps = (0..T).map(|t| (t, 1)).chain((0..).scan(0, |at, i| { let n = (i * 3 % BATCH_MAX + 1).min(T - *at); *at += n; Some((*at - n, n)) }).take_while(|s| s.1 > 0));
        for (t, n) in steps {
            let at = t * WIDE..(t + n) * WIDE;
            let (xn, mut to) = (s.clone_htod(&x[at.clone()])?, s.clone_htod(&y[at.clone()])?);
            self.step_layer(r.layer as usize)?;
            self.post(&prof, r, &xn, n)?;
            self.merge(&prof, &mut to, n)?;
            differ += self.gpu.read_verified("row", &to)?.iter().zip(&rows[at]).filter(|(a, b)| a != b).count();
        }
        Ok(differ)
    }

    /// Since the last call: experts that tokens picked, how many of them were not on the card, copies made, nanoseconds of the CPU team, and experts read from
    /// the file.
    pub fn counts(&self) -> [u64; 5] {
        let (sh, none) = (&self.shared, AtomicU64::new(0));
        [&sh.picks, &sh.misses, &sh.copies, &sh.work, sh.experts.disk.as_ref().map_or(&none, |d| &d.reads)].map(|n| n.swap(0, Relaxed))
    }

    /// Since the last call: nanoseconds of the threads that read experts, in the file and at the bytes.
    pub fn read_ns(&self) -> [u64; 2] { self.shared.experts.disk.as_ref().map_or([0; 2], |d| [&d.ns[0], &d.ns[1]].map(|n| n.swap(0, Relaxed))) }

    /// Launches with work for the team are about to come: it should be spinning when the first post does.
    pub fn wake(&self) {
        self.shared.awake.store(true, Relaxed);
        if let Some(l) = &self.leader { l.thread().unpark(); }
    }

    /// `wake` before the launches of a whole decode step, which the second card gets its part of here.
    pub fn step(&self) -> R {
        self.wake();
        let Some(f) = self.far.as_ref().filter(|_| !self.absent.get()) else { return Ok(()) };
        f.gpu.ctx.bind_to_thread()?;
        let mut step = f.step.borrow_mut();
        if step.is_none() {
            let layers = &self.shared.experts.layers;
            *step = Some(DecodeGraph::fixed(&f.gpu.stream, || f.launch(&self.cfg, layers, 0..layers.len(), self.mail.at()))?);
        }
        step.as_mut().unwrap().replay()?;
        Ok(self.gpu.ctx.bind_to_thread()?)
    }

    /// `step` for one layer alone.
    fn step_layer(&self, li: usize) -> R {
        self.wake();
        let Some(f) = &self.far else { return Ok(()) };
        f.gpu.ctx.bind_to_thread()?;
        f.launch(&self.cfg, &self.shared.experts.layers, li..li + 1, self.mail.at())?;
        Ok(self.gpu.ctx.bind_to_thread()?)
    }

    /// Whether there is a second card.
    pub fn two(&self) -> bool { self.far.is_some() }

    /// Whether every wait of the cards since the last call found what it waited for: if not, the tokens since then are wrong. The second card then goes on with
    /// the next post. The first card must be idle.
    pub fn whole(&self) -> R<bool> {
        let Some(f) = self.far.as_ref().filter(|_| self.mail.word(LOST) != 0) else { return Ok(true) };
        f.gpu.ctx.bind_to_thread()?;
        f.gpu.stream.synchronize()?; // it waits for nobody while LOST is set
        let last = [self.mail.word(0)];
        // SAFETY: the card is idle, and `last` lives until the copy is over
        unsafe { result::memcpy_htod_async(f.seq.device_ptr(&f.gpu.stream).0, &last, f.gpu.stream.cu_stream())?; }
        f.gpu.stream.synchronize()?;
        // SAFETY: both cards are idle, and the team does not use this word
        unsafe { AtomicU32::from_ptr((self.mail.at() as *mut u32).add(LOST)) }.store(0, SeqCst);
        self.gpu.ctx.bind_to_thread()?;
        Ok(false)
    }

    /// Choose the experts of a layer for the `n` normed rows `xn`, one of each request, post them to the team, and run those that are on the card.
    pub fn post(&self, prof: &Prof, r: &Route, xn: &CudaSlice<u16>, n: usize) -> R {
        let (rows, hd, li, mail) = (self.cfg.experts as i32 + 1, self.hidden, r.layer, self.mail.at());
        let (experts, used, places) = (self.cfg.experts as i32, self.cfg.used as i32, self.shared.places.at() + (r.layer as usize * self.cfg.experts * 4) as u64);
        let ti = n as i32;
        prof.timed(&self.gpu, "moe.route", (rows * hd * 4) as u64, (rows * hd * 2 * ti) as u64, || {
            if n == 1 { return launch!(self.gpu, self.route, ((rows + 3) / 4, 1), 128, 0; xn, &r.w, &self.z, &rows, &hd); }
            launch!(self.gpu, self.route_rows, (n.div_ceil(TILE), (rows + 31) / 32), 256, 0; xn, &r.w, &self.z, &ti, &rows)
        })?;
        prof.timed(&self.gpu, "moe.post", (hd * 2 * ti) as u64, 0, || launch!(self.gpu, self.post, (n, 1), 256, 0; xn, &self.z, &hd, &experts, &used, &li, &self.seq, &self.pick, &mail, &places))?;
        let Some(p) = &self.pool else { return Err("the experts are not open".into()) };
        p.run(&self.gpu, prof, &self.cfg, &self.shared.experts.layers, r.layer as usize, xn, &self.pick, n)
    }

    /// `post` for the `t` rows of a prompt call: choose the experts of every token and group the tokens by expert. Give the event to `merge_rows`.
    pub fn post_rows(&self, prof: &Prof, r: &Route, xn: &CudaSlice<u16>, t: usize) -> R<CudaEvent> {
        let Some(w) = &self.rows else { return Err("the experts are not open for prompts".into()) };
        let (g, rows, ti, picks) = (&self.gpu, self.cfg.experts as i32 + 1, t as i32, (t * USED_MAX) as i32);
        let (experts, used, host) = (self.cfg.experts as i32, self.cfg.used as i32, w.host.at());
        prof.timed(g, "moe.route", (rows * self.hidden * 4) as u64 * t.div_ceil(TILE) as u64, (rows * self.hidden * 2) as u64 * t as u64, || launch!(g, w.route, (t.div_ceil(TILE), 1), 256, 0; xn, &r.w, &w.z, &ti, &rows))?;
        prof.timed(g, "moe.group", 0, 0, || {
            launch!(g, w.pick, (t, 1), 256, 0; &w.z, &experts, &used, &w.id, &w.p, &w.cnt)?;
            launch!(g, w.group, (1, 1), 256, 0; &w.cnt, &w.off, &w.next, &host)?;
            launch!(g, w.fill, ((picks as usize).div_ceil(256), 1), 256, 0; &w.id, &picks, &w.next, &w.list)
        })?;
        Ok(g.stream.record_event(None)?)
    }

    /// Run the experts of `layer` for the rows that `post_rows` grouped, and add them to `y`, the output of the shared expert, as `merge` does. `mid` (fp16,
    /// NARROW values for every rank of every token) and `out` are free memory of the card.
    pub fn merge_rows(&self, prof: &Prof, layer: i32, xn: &CudaSlice<u16>, y: &mut CudaSlice<u16>, t: usize, grouped: CudaEvent, mid: u64, out: RowsOut) -> R {
        let (Some(w), Some(pool)) = (&self.rows, &self.pool) else { return Err("the experts are not open for prompts".into()) };
        let (g, layer, c) = (&self.gpu, layer as usize, &self.cfg);
        let (ex, at) = (&self.shared.experts, pool.at[layer]);
        let l = &ex.layers[layer];
        grouped.synchronize()?;
        let mut n: Vec<i32> = (0..257).map(|i| w.host.word(i) as i32).collect();
        if n[..256].iter().map(|&x| i64::from(x)).sum::<i64>() != i64::from(n[256]) || n.iter().any(|&x| x < 0) {
            // a bit flipped on the way: the card still has them
            let off = g.read_verified("tokens per expert", &w.off)?;
            n = off.windows(2).map(|p| p[1] - p[0]).collect();
        }
        n.truncate(c.experts);
        let (mut here, mut guests, mut stay): (Vec<(usize, u16)>, Vec<Load>, Vec<Load>) = Default::default();
        {
            let seats = &mut self.shared.held.lock().unwrap()[layer];
            seats.count_rows(&n, t);
            let mut away = Vec::new();
            for id in (0..c.experts).filter(|&id| n[id] > 0) {
                let p = self.shared.place(layer, id, c).load(SeqCst);
                if (0..FAR).contains(&p) { here.push((id, p as u16)); } else { away.push(id); }
            }
            // shortcut: a prompt runs the experts of the second card as guests of the first one; when prompts on two cards matter, let that card run them
            let near = self.shared.near.load(Relaxed).min(seats.held.len());
            // by use: none of them takes the place of one that got it here
            away.sort_by(|&a, &b| seats.used[b].total_cmp(&seats.used[a]));
            for id in away {
                match seats.place_for(id, ..near) {
                    Some((p, loser)) => {
                        if let Some(loser) = loser { self.shared.place(layer, loser, c).store(-1, SeqCst); }
                        stay.push((id, p as u16, at + (p * l.each) as u64));
                    }
                    None => {
                        guests.push((id, 0, 0));
                        if self.far.is_none() || !ex.hold_long(layer, id) { continue; }
                        // no decode step is under way, so no launch reads the places of the second card
                        let Some((place, loser)) = seats.place_for(id, near..) else { ex.release(layer, std::iter::once(id)); continue };
                        if let Some(loser) = loser { self.shared.place(layer, loser, c).store(-1, SeqCst); }
                        self.shared.wishes.lock().unwrap().push(Move { layer, id, place, after: self.mail.word(0), loser });
                    }
                }
            }
        }
        // first those that are in RAM: the others are read meanwhile, and the CPU does not wait for them
        let (mut guests, late): (Vec<Load>, Vec<Load>) = guests.into_iter().partition(|g| ex.has(layer, g.0));
        stay.sort_by_key(|s| !ex.has(layer, s.0));
        // from the back: the guests are sorted by use, but the CPU wants those with the fewest tokens
        guests.sort_by_key(|g| std::cmp::Reverse(n[g.0]));
        let spare = ex.spare();
        let (mut left, mut busy, mut cpu) = ((guests.len() + late.len() + stay.len()) as u64 * w.copy_ns, 0, Jobs { n: 0, tiles: 0, job: [OneJob::default(); 256] });
        while let Some(&(id, ..)) = guests.last() {
            busy += n[id] as u64 * self.shared.task_ns.load(Relaxed).max(1);
            left -= w.copy_ns;
            if busy > left || cpu.tiles + n[id] > CPU_ROWS as i32 || cpu.n as usize >= spare || !ex.hold(layer, id) { break; }
            cpu.job[cpu.n as usize] = OneJob { id: id as u16, slot: 0, first: cpu.tiles };
            (cpu.n, cpu.tiles) = (cpu.n + 1, cpu.tiles + n[id]);
            guests.pop();
        }
        guests.extend(late);
        for (i, g) in guests.iter_mut().enumerate() { let i = i % (2 * GUESTS); (g.1, g.2) = (GUEST | i as u16, w.guests + (i * w.each) as u64); }
        let (get, put) = (w.cpu.at(), w.cpu.at() + (CPU_ROWS * WIDE * 2) as u64);
        let rows = if cpu.n == 0 { None } else {
            launch!(w.copy, w.get, (cpu.tiles, 1), 256, 0; xn, &w.list, &w.off, &get, &cpu)?;
            Some(w.copy.stream.record_event(None)?)
        };
        let run = |jobs: &[(usize, u16)]| -> R {
            if jobs.is_empty() { return Ok(()); }
            let mut j = Jobs { n: jobs.len() as i32, tiles: 0, job: [OneJob::default(); 256] };
            for (to, &(id, slot)) in j.job.iter_mut().zip(jobs) {
                *to = OneJob { id: id as u16, slot, first: j.tiles };
                j.tiles += (n[id] as usize).div_ceil(TILE) as i32;
            }
            let (each, guest, down_at) = (l.each as i64, w.each as i64, (l.gate.bytes() + l.up.bytes()) as i64);
            let (picks, bytes) = (jobs.iter().map(|j| n[j.0] as u64).sum::<u64>(), |b: usize| b as u64 * j.tiles as u64);
            prof.timed(g, "moe.rows_gate_up", bytes(l.gate.bytes() + l.up.bytes()), picks * (4 * NARROW * WIDE) as u64, || launch!(g, w.gate_up[l.gate.high()], (j.tiles as usize * 4, 1), 256, 0; xn, &at, &each, &w.guests, &guest, &mid, &w.list, &w.off, &j))?;
            prof.timed(g, "moe.rows_down", bytes(l.down.bytes()), picks * (2 * NARROW * WIDE) as u64, || launch!(g, w.down[l.down.high()], (j.tiles as usize * 8, 1), 256, 0; &mid, &at, &each, &w.guests, &guest, &down_at, &out, &w.list, &w.off, &j))
        };
        // The guests, with an equal part of the experts that are on the card behind each load of them: so the card has work while the next load comes, and the
        // places of the last one are soon free again. Then those that take a place, whose expert was needed until then.
        let loads: Vec<(&[Load], bool)> = guests.chunks(GUESTS).map(|c| (c, true)).chain(stay.chunks(GUESTS).map(|c| (c, false))).collect();
        let parts = guests.len().div_ceil(GUESTS).max(1);
        let each = here.iter().map(|h| n[h.0] as usize).sum::<usize>().div_ceil(parts).max(1);
        let mut part = vec![Vec::new(); parts];
        let mut sum = 0;
        for &h in &here { part[sum / each].push(h); sum += n[h.0] as usize; }
        // from load `i` on; those that are not in RAM are read in this order
        let ids: Vec<usize> = loads.iter().flat_map(|l| l.0).map(|l| l.0).collect();
        let fetch = |i: usize, wait: bool| self.shared.fetch(layer, c, &ids[loads[..i].iter().map(|l| l.0.len()).sum()..], loads[i].0.len(), wait);
        let sent = !guests.is_empty() && fetch(0, false);
        if sent { self.send(w, layer, loads[0], 0)?; }
        run(&part[0])?;
        if let Some(e) = &rows {
            e.synchronize()?;
            let tasks = cpu.job[..cpu.n as usize].iter().flat_map(|j| (0..n[j.id as usize]).map(move |i| (j.id as usize, (j.first + i) as usize)))
                // SAFETY of the pointers: inside w.cpu, which lives until the team has answered (below)
                .map(|(id, i)| Task { id, x: (get as usize + i * WIDE * 2) as *const u16, out: (put as usize + i * WIDE * 4) as *mut f32 }).collect();
            *self.shared.rows.lock().unwrap() = (layer, tasks);
            self.shared.rows_put.fetch_add(1, Release);
            self.wake();
        }
        if !sent && !loads.is_empty() { fetch(0, true); self.send(w, layer, loads[0], 0)?; }
        for i in 0..loads.len() {
            let next = loads.get(i + 1).copied();
            let sent = next.is_some() && fetch(i + 1, false);
            if let (Some(next), true) = (next, sent) { self.send(w, layer, next, (i + 1) % 2)?; }
            self.arrive(w, layer, loads[i], i % 2)?;
            ex.release(layer, loads[i].0.iter().map(|l| l.0));
            run(&loads[i].0.iter().map(|l| (l.0, l.1)).collect::<Vec<_>>())?;
            if loads[i].1 { w.read.borrow_mut()[usize::from((loads[i].0[0].1 & !GUEST) as usize >= GUESTS)] = Some(g.stream.record_event(None)?); }
            if let Some(p) = part.get(i + 1) { run(p)?; }
            if let (Some(next), false) = (next, sent) { fetch(i + 1, true); self.send(w, layer, next, (i + 1) % 2)?; }
        }
        self.shared.copies.fetch_add((guests.len() + stay.len()) as u64, Relaxed);
        if rows.is_some() {
            while self.shared.rows_done.load(Acquire) != self.shared.rows_put.load(Relaxed) { std::hint::spin_loop(); }
            ex.release(layer, cpu.job[..cpu.n as usize].iter().map(|j| j.id as usize));
            prof.timed(g, "moe.put_rows", (cpu.tiles as usize * WIDE * 4) as u64, 0, || launch!(g, w.put, (cpu.tiles, 1), 256, 0; &put, &out, &w.list, &w.off, &cpu))?;
        }
        let (hd, used) = (self.hidden, c.used as i32);
        prof.timed(g, "moe.merge_rows", (self.hidden * used * 4) as u64 * t as u64, 0, || launch!(g, w.merge, (t, 1), 256, 0; y, &hd, &used, &w.p, &out))
    }

    /// Begin the copies of `loads` on their own stream, once nothing on the card reads what they overwrite, and sum up each on the card. `half`: of the sums.
    fn send(&self, w: &Rows, layer: usize, (loads, guests): (&[Load], bool), half: usize) -> R {
        let s = &w.copy.stream;
        if guests {
            if let Some(e) = &w.read.borrow()[usize::from((loads[0].1 & !GUEST) as usize >= GUESTS)] { s.wait(e)?; }
        } else {
            s.wait(&self.gpu.stream.record_event(None)?)?;
        }
        let (sums, words) = (w.sums + (half * GUESTS * 8) as u64, (self.shared.experts.layers[layer].each / 4) as i64);
        // SAFETY: the kernels that read these places are over (above), others are launched after `arrive`; the source is never written; `sums` and its copy on
        // the host have 2 * GUESTS numbers, and the host reads its half in `arrive` only
        unsafe {
            for l in loads { result::memcpy_htod_async(l.2, self.shared.experts.bytes(layer, l.0), s.cu_stream())?; }
            result::memset_d8_async(sums, 0, loads.len() * 8, s.cu_stream())?;
            for (i, l) in loads.iter().enumerate() {
                let to = sums + i as u64 * 8;
                launch!(w.copy, w.sum, (32, 1), 256, 0; &l.2, &words, &to)?;
            }
            let to = std::slice::from_raw_parts_mut((w.host.at() as *mut u64).add(ROWS_SUMS / 2 + half * GUESTS), loads.len());
            result::memcpy_dtoh_async(to, sums, s.cu_stream())?;
        }
        w.sent.borrow_mut()[half] = Some(s.record_event(None)?);
        Ok(())
    }

    /// Wait for the copies that `send` began and check them: this path can flip a bit (issue #64). Those that keep their place are on the card from now on.
    fn arrive(&self, w: &Rows, layer: usize, (loads, guests): (&[Load], bool), half: usize) -> R {
        for attempt in 1.. {
            if let Some(e) = w.sent.borrow_mut()[half].take() { e.synchronize()?; }
            let sum = |i: usize| { let at = ROWS_SUMS + (half * GUESTS + i) * 2; u64::from(w.host.word(at)) | u64::from(w.host.word(at + 1)) << 32 };
            let bad: Vec<usize> = (0..loads.len()).filter(|&i| sum(i) != self.shared.experts.sums[layer * self.cfg.experts + loads[i].0].load(Relaxed)).map(|i| loads[i].0).collect();
            if bad.is_empty() { break; }
            eprintln!("ferrix: experts {bad:?} of layer {layer} arrived wrong on the card (try {attempt} of {})", crate::gpu::UPLOAD_TRIES);
            if attempt == crate::gpu::UPLOAD_TRIES { return Err(format!("experts of layer {layer} arrive wrong on the card").into()); }
            self.send(w, layer, (loads, guests), half)?;
        }
        if !guests {
            let seats = &mut self.shared.held.lock().unwrap()[layer];
            for l in loads { seats.settle(l.1 as usize, true); self.shared.place(layer, l.0, &self.cfg).store(i32::from(l.1), SeqCst); }
        }
        Ok(())
    }

    /// `y`, the output of the shared expert, becomes the output of the layer: waits for the team.
    pub fn merge(&self, prof: &Prof, y: &mut CudaSlice<u16>, n: usize) -> R {
        let (hd, used, mail) = (self.hidden, self.cfg.used as i32, self.mail.at());
        let Some(p) = &self.pool else { return Err("the experts are not open".into()) };
        prof.timed(&self.gpu, "moe.merge", (hd * used * 4) as u64 * n as u64, 0, || launch!(self.gpu, self.merge, (4, n), 128, 0; y, &hd, &used, &self.seq, &self.pick, &mail, &p.out))
    }
}

impl Drop for Moe {
    fn drop(&mut self) {
        // launches that still wait for the team, and those of the second card
        let _ = self.gpu.stream.synchronize();
        if let Some(f) = &self.far { let _ = f.gpu.stream.synchronize(); }
        self.shared.stop.store(true, SeqCst);
        if let Some(l) = self.leader.take() { l.thread().unpark(); let _ = l.join(); }
        // the leader's end of the channel is gone: the last copy ends it
        if let Some(m) = self.mover.take() { let _ = m.join(); }
        if let Some(d) = &self.shared.experts.disk {
            // under the lock: a reader that is about to wait would miss it
            { let _todo = d.todo.lock().unwrap(); d.stop.store(true, Relaxed); }
            d.more.notify_all();
        }
        for r in self.readers.drain(..) { let _ = r.join(); }
    }
}
