//! Mixture of experts (Qwen3.5 MoE and Qwen4 from a GGUF file). The experts lie in RAM, or as many as fit, and the others are read from the file when a token wants them
//! (disk.rs); those that the running texts use most have a copy on the card. The router and the
//! shared expert run on the card. It posts a token's choice to page-locked memory, with the hidden row where chosen experts are not on the card: a team of CPU
//! threads runs those while the card runs its own, and a kernel that waits for the answer adds everything up. Nothing on the host launches between layers, so
//! one CUDA graph holds the whole token (graph.rs). Meanwhile the team's leader counts the picks and swaps experts of the card for ones in more use.
//!
//! The bits do not depend on where an expert runs: most of a product is exact integer arithmetic (moe_ints in ferrix.cu), the CPU does the rest in the order of
//! the kernels with the same fused multiply-adds, and it takes silu from a table that the card computed.
use super::{BATCH_MAX, HEAD, W};
use crate::disk::{Direct, Frames, Pages};
use crate::graph::DecodeGraph;
use crate::gpu::{qt_smem, Gpu, HostMem, Prof, QDims, HUGE, Q8_KERNELS, QT_KERNELS, R};
use crate::pages::{Pieces, Space, PIECE};
use crate::weights::{f16_bits, f16_value, Dtype, Weights};
use cudarc::driver::{result, CudaEvent, CudaFunction, CudaSlice, DevicePtr, PushKernelArg};
use std::cell::{Cell, RefCell, UnsafeCell};
use std::ops::RangeBounds;
use std::path::{Path, PathBuf};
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

/// A matrix [n, k] of an expert, in planes: each holds the same part of all blocks of 256 columns, one block after the other. A block is in 8 halves of 32
/// columns.
///
/// Q4_K, Q5_K and Q6_K, with the bytes of the file: half h is the low (h even) or the high nibbles of bytes h / 2 * 32 on, and has one scale and one min (Q6_K:
/// two scales).
///   low 4 bits  as in the file
///   high bits   one per value for Q5_K, two for Q6_K (`high_bits`)
///   headers     Q4_K, Q5_K: fp16 d, fp16 dmin, 6-bit scales and mins [12]; Q6_K: int8 scale[16], and the fp16 d of all blocks behind them
/// The others have no min:
///   Q8_0        the bytes of half h from h * 32 on; headers: the fp16 d of the 8 halves
///   IQ2_XXS     for every quarter of 64 columns four times (columns 8 t on of both halves) two indices into the codebook and two bytes with the signs; headers:
///               fp16 d, 0, 4-bit scales of the halves [4]
///   IQ2_XS, _S  the same; high bits: a u16 per quarter with bits 8 and 9 of its indices; headers: fp16 d, where the codebook of the type begins, 4-bit scales of
///               16 columns each [8], 0 [4]
///   IQ3_XXS     nibbles in the places of those of Q4_K, a number of 3 bits (`iq3_value`) and the sign above it; headers as IQ2_XXS
#[derive(Clone, Copy, Debug)]
pub struct Planes { pub ty: Dtype, pub n: usize, pub k: usize }

/// The types of an expert's matrix as the kernels number and name them: H and the end of the name (moe_low in ferrix.cu). Bytes of a block in each plane.
const KINDS: [(&str, [usize; 4]); 7] = [("q4", [128, 0, 16, 0]), ("q5", [128, 32, 16, 0]), ("q6", [128, 64, 16, 2]), ("q8", [256, 0, 16, 0]), ("iq2_xxs", [64, 0, 8, 0]), ("iq2", [64, 8, 16, 0]), ("iq3_xxs", [128, 0, 8, 0])];

/// The numbers of a file with a codebook.
const fn numbers<const N: usize>(text: &str) -> [u16; N] {
    let (t, mut to, mut n, mut i) = (text.as_bytes(), [0; N], 0, 0);
    while i < t.len() {
        if t[i] == b'/' { while t[i] != b'\n' { i += 1; } }
        else if t[i] == b',' { n += 1; }
        else if t[i].is_ascii_digit() { to[n] = to[n] * 10 + (t[i] - b'0') as u16; }
        i += 1;
    }
    assert!(n == N);
    to
}
static IQ3: [u16; 256] = numbers(include_str!("../kernels/iq3.inc"));
/// The codebooks of IQ2_XXS, IQ2_XS (from 256 on) and IQ2_S (from 768 on): 8 values of a byte each.
static IQ2: [u64; 1792] = {
    let (from, mut to, mut i) = (numbers::<1792>(include_str!("../kernels/iq2.inc")), [0; 1792], 0);
    while i < 1792 * 8 {
        let m = (from[i / 8] >> (i % 8 * 2) & 3) as u64;
        to[i / 8] |= (8 + 17 * m + (m >> 1)) << (i % 8 * 8);
        i += 1;
    }
    to
};
/// The value of a nibble of IQ3_XXS.
const fn iq3_value(nibble: u8) -> i8 { let m = (nibble & 7) as i8; let v = 4 + 8 * m + m / 7 * 2; if nibble > 7 { -v } else { v } }

impl Planes {
    fn new(ty: Dtype, n: usize, k: usize) -> Result<Self, String> {
        let wide = matches!(ty, Dtype::Q4K | Dtype::Q5K | Dtype::Q8_0 | Dtype::Iq2Xxs | Dtype::Iq2Xs | Dtype::Iq2S);
        let ok = match k { WIDE => wide, NARROW => wide || matches!(ty, Dtype::Q6K | Dtype::Iq3Xxs), _ => false };
        if ok { Ok(Self { ty, n, k }) } else { Err(format!("experts with {ty:?} matrices of {k} columns are not supported")) }
    }
    /// place in KINDS
    #[inline]
    fn kind(&self) -> usize {
        match self.ty { Dtype::Q4K => 0, Dtype::Q5K => 1, Dtype::Q6K => 2, Dtype::Q8_0 => 3, Dtype::Iq2Xxs => 4, Dtype::Iq2Xs | Dtype::Iq2S => 5, Dtype::Iq3Xxs => 6, _ => unreachable!("no expert has this type") }
    }
    /// Bytes of a block of 256 columns in the planes: low bits, high bits, headers, and d of Q6_K.
    #[inline]
    fn sizes(&self) -> [usize; 4] { KINDS[self.kind()].1 }
    fn blocks(&self) -> usize { self.n * self.k / 256 }
    /// where plane `i` begins
    #[inline]
    fn at(&self, i: usize) -> usize { self.blocks() * self.sizes()[..i].iter().sum::<usize>() }
    pub fn bytes(&self) -> usize { self.at(4) }
    /// what the matrix takes in the file
    fn file_bytes(&self) -> usize { self.ty.bytes(self.n * self.k) }
    /// bits of a value above the low 4
    fn high(&self) -> usize { match self.ty { Dtype::Q5K => 1, Dtype::Q6K => 2, _ => 0 } }
    /// where the codebook of the type begins
    fn book(&self) -> usize { match self.ty { Dtype::Iq2Xs => 256, Dtype::Iq2S => 768, _ => 0 } }

    /// The column of a block where half `h` begins.
    fn col(&self, h: usize) -> usize { if self.ty == Dtype::Q6K { h / 4 * 128 + h / 2 % 2 * 32 + h % 2 * 64 } else { h * 32 } }

    /// The high bits of value `i` of half `h`: byte of the block's, and bit.
    fn high_bits(&self, h: usize, i: usize) -> (usize, usize) {
        let (c, s, t, j) = (h / 2, h % 2, i / 8, i % 8);
        match (self.ty, self.k) {
            (Dtype::Q6K, _) => (c * 16 + t * 4 + s * 2 + j / 4, j % 4 * 2),
            (_, WIDE) => (c * 8 + s * 4 + t, j),
            _ => (c * 8 + t * 2 + s, j),
        }
    }

    /// Where the planes have `n` blocks from block `first` on: offset and length of their low bits, high bits, headers, and d of Q6_K.
    fn spots(&self, first: usize, n: usize) -> [(usize, usize); 4] {
        let size = self.sizes();
        std::array::from_fn(|i| (self.at(i) + first * size[i], n * size[i]))
    }

    /// From the order of the file, in pieces as `Experts::write` does.
    #[cfg(test)]
    pub fn pack(&self, src: &[u8], dst: &mut [u8]) {
        let n = self.blocks() / PIECES;
        for (i, piece) in src.chunks_exact(self.ty.bytes(n * 256)).enumerate() {
            let spots = self.spots(i * n, n);
            let mut to = spots.map(|s| vec![0; s.1]);
            self.pack_blocks(piece, to.each_mut().map(|t| &mut t[..]));
            for (s, t) in spots.iter().zip(&to) { dst[s.0..][..s.1].copy_from_slice(t); }
        }
    }

    /// Blocks in the order of the file, to their `spots`.
    fn pack_blocks(&self, src: &[u8], [lows, highs, heads, ds]: [&mut [u8]; 4]) {
        let (size, [low, high, head, _]) = (self.ty.bytes(256), self.sizes());
        assert!(src.len() % size == 0 && lows.len() == src.len() / size * low);
        if self.kind() > 2 {
            for (i, b) in src.chunks_exact(size).enumerate() { self.pack_codes(b, &mut lows[i * low..][..low], &mut highs[i * high..][..high], &mut heads[i * head..][..head]); }
            return;
        }
        for (i, b) in src.chunks_exact(size).enumerate() {
            let low = match self.ty { Dtype::Q6K => &b[..128], _ => &b[size - 128..] };
            lows[i * 128..][..128].copy_from_slice(low);
            if self.ty == Dtype::Q6K {
                heads[i * 16..][..16].copy_from_slice(&b[192..208]);
                ds[i * 2..][..2].copy_from_slice(&b[208..]);
                let to = &mut highs[i * 64..][..64];
                to.fill(0);
                for (h, v) in (0..8).flat_map(|h| (0..32).map(move |v| (h, v))) {
                    let (c, (byte, bit)) = (self.col(h) + v, self.high_bits(h, v));
                    to[byte] |= (b[128 + c / 128 * 32 + c % 32] >> (c / 32 % 4 * 2) & 3) << bit;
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

    /// `pack_blocks` for one block of a type without a min.
    fn pack_codes(&self, b: &[u8], low: &mut [u8], high: &mut [u8], head: &mut [u8]) {
        if self.ty == Dtype::Q8_0 {
            for (h, b) in b.chunks_exact(34).enumerate() { head[h * 2..][..2].copy_from_slice(&b[..2]); low[h * 32..][..32].copy_from_slice(&b[2..]); }
            return;
        }
        let word = |at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
        // the file leaves out one sign of eight: the number of minuses is even
        let signs = |bits: u32| { let s = bits & 127; (s | s.count_ones() % 2 << 7) as u8 };
        head.fill(0);
        head[..2].copy_from_slice(&b[..2]);
        // the word of a half with four times 7 signs, and above them its scale
        let last = |h: usize| word(if self.ty == Dtype::Iq2Xxs { 6 + h * 8 } else { 66 + h * 4 });
        if self.kind() == 5 {
            head[2..4].copy_from_slice(&(self.book() as u16).to_le_bytes());
            head[4..12].copy_from_slice(&b[b.len() - 8..]);
        } else {
            head[4..8].copy_from_slice(&(0..8).fold(0, |all, h| all | last(h) >> 28 << (4 * h)).to_le_bytes());
        }
        if self.ty == Dtype::Iq3Xxs {
            low.fill(0);
            for h in 0..8 {
                let s = std::array::from_fn::<u8, 4, _>(|t| signs(last(h) >> (7 * t)));
                for i in 0..32 {
                    let v = (IQ3[b[2 + h * 8 + i / 4] as usize] >> (i % 4 * 3) & 7) as u8 | (s[i / 8] >> (i % 8) & 1) << 3;
                    low[h / 2 * 32 + i] |= v << (h % 2 * 4);
                }
            }
            return;
        }
        let mut more = 0u64;
        for (h, t) in (0..8).flat_map(|h| (0..4).map(move |t| (h, t))) {
            let i = h * 4 + t;
            let (at, s) = match self.ty {
                Dtype::Iq2Xxs => (b[2 + h * 8 + t].into(), signs(last(h) >> (7 * t))),
                Dtype::Iq2Xs => { let v = u16::from_le_bytes([b[2 + i * 2], b[3 + i * 2]]); (v & 511, signs(u32::from(v >> 9))) }
                _ => (u16::from(b[2 + i]) | u16::from(b[66 + h] >> (2 * t) & 3) << 8, b[34 + i]),
            };
            let to = h / 2 * 16 + t * 4 + h % 2;
            (low[to], low[to + 2]) = (at as u8, s);
            more |= u64::from(at >> 8) << (to + h % 2);
        }
        if !high.is_empty() { high.copy_from_slice(&more.to_le_bytes()); }
    }

    /// `eight` for the types without a min: 4-bit scales are (2 q + 1) d / 8, or d / 4 for IQ3_XXS.
    fn eight_codes(&self, m: &[u8], first: usize, x: &Ints) -> [f32; 8] {
        let size = self.sizes();
        std::array::from_fn(|b| {
            let [low, high, head]: [&[u8]; 3] = std::array::from_fn(|i| &m[self.at(i) + (first + b) * size[i]..][..size[i]]);
            let half = |at: usize| f16_value(u16::from_le_bytes([head[at], head[at + 1]])) as f32;
            let value = |h: usize, i: usize| i32::from(match self.ty {
                Dtype::Q8_0 => low[h * 32 + i] as i8,
                Dtype::Iq3Xxs => iq3_value(low[h / 2 * 32 + i] >> (h % 2 * 4) & 15),
                _ => {
                    let at = h / 2 * 16 + i / 8 * 4 + h % 2;
                    let bits = at + h % 2;
                    let more = if high.is_empty() { 0 } else { usize::from(high[bits / 8] >> (bits % 8) & 3) << 8 };
                    let v = IQ2[self.book() + (usize::from(low[at]) | more)].to_le_bytes()[i % 8] as i8;
                    if low[at + 2] >> (i % 8) & 1 == 1 { -v } else { v }
                }
            });
            let scale = |i: usize| half(0) * f32::from((head[4 + i / 2] >> (i % 2 * 4) & 15) * 2 + 1) * if self.ty == Dtype::Iq3Xxs { 0.25 } else { 0.125 };
            let mut acc = 0f32;
            for h in 0..8 {
                let sum = |i: std::ops::Range<usize>| i.map(|i| value(h, i) * i32::from(x.v[b][h][i % 2 * 16 + i / 2])).sum::<i32>() as f32 * x.p[h][b];
                match self.kind() {
                    3 => acc = half(h * 2).mul_add(sum(0..32), acc),
                    5 => for e in 0..2 { acc = scale(h * 2 + e).mul_add(sum(e * 16..e * 16 + 16), acc); },
                    _ => acc = scale(h).mul_add(sum(0..32), acc),
                }
            }
            acc
        })
    }

    /// Sums of blocks `first` to `first` + 7 times x, each as in moe_panels of ferrix.cu.
    fn eight(&self, m: &[u8], first: usize, x: &Ints) -> [f32; 8] {
        if self.kind() > 2 { return self.eight_codes(m, first, x); }
        let half = |at: usize| f16_value(u16::from_le_bytes([m[at], m[at + 1]])) as f32;
        std::array::from_fn(|b| {
            let (block, mut acc) = (first + b, 0f32);
            let (low, high, hd) = (&m[block * 128..][..128], &m[self.at(1) + block * 32 * self.high()..], &m[self.at(2) + block * 16..][..16]);
            for h in 0..8 {
                let (c, s) = (h / 2, h % 2);
                // q X of value i, with q - 32 for Q6_K
                let term = |i: usize| {
                    let (byte, bit) = self.high_bits(h, i);
                    let top = match self.high() { 0 => 0, n => high[byte] >> bit & ((1 << n) - 1) };
                    (i32::from((low[c * 32 + i] >> (4 * s) & 15) | top << 4) - if self.ty == Dtype::Q6K { 32 } else { 0 }) * i32::from(x.v[b][h][i % 2 * 16 + i / 2])
                };
                let (p, sum) = (x.p[h][b], |i: std::ops::Range<usize>| i.map(term).sum::<i32>() as f32);
                if self.ty == Dtype::Q6K {
                    let d = half(self.at(3) + block * 2);
                    for e in 0..2 { acc = (d * f32::from(hd[c / 2 * 8 + c % 2 * 2 + s * 4 + e] as i8)).mul_add(sum(e * 16..e * 16 + 16) * p, acc); }
                    continue;
                }
                // the scales are in bytes 4 to 7 and the mins in 8 to 11; their upper two bits belong to the last four halves, whose low bits follow
                let six = |at: usize, sh: usize| f32::from(if h < 4 { hd[at + h] & 63 } else { (hd[8 + h] >> sh & 15) | (hd[at + h - 4] >> 2 & 48) });
                let at = self.at(2) + block * 16;
                acc = (half(at) * six(4, 0)).mul_add(sum(0..32) * p, acc);
                acc = (-half(at + 2) * six(8, 4)).mul_add(x.z[h][b], acc);
            }
            acc
        })
    }
}

/// x as integers, for 8 blocks of a matrix side by side: a row of 2048 columns, or four rows of 512.
#[repr(C, align(32))]
#[derive(Default)]
pub struct Ints {
    /// by block and half: the even columns, then the odd ones
    v: [[[i16; 32]; 8]; 8],
    /// by half and block: x = v p, and p times the sum of v
    p: [[f32; 8]; 8],
    z: [[f32; 8]; 8],
}

impl Ints {
    /// `x`: a row in fp16
    pub fn set(&mut self, math: Math, p: &Planes, x: &[u16]) {
        assert!(x.len() == p.k);
        let per = p.k / 256;
        for b in 0..8 {
            if b >= per {
                self.v[b] = self.v[b % per];
                for h in 0..8 { (self.p[h][b], self.z[h][b]) = (self.p[h][b % per], self.z[h][b % per]); }
                continue;
            }
            for h in 0..8 {
                let x: &[u16; 32] = x[b * 256 + p.col(h)..][..32].try_into().unwrap();
                // the largest exponent; 31 is that of infinity and NaN
                let e = x.iter().map(|x| x & 0x7fff).max().unwrap().max(1 << 10) >> 10;
                math.ints(x, f32::from_bits((156 - u32::from(e)) << 23), &mut self.v[b][h]);
                self.p[h][b] = if e == 31 { f32::NAN } else { f32::from_bits((98 + u32::from(e)) << 23) };
                self.z[h][b] = self.v[b][h].iter().map(|&v| i32::from(v)).sum::<i32>() as f32 * self.p[h][b];
            }
        }
    }
}

/// `Planes::eight` and the integers of x with AVX2: the same bits.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{iq3_value, Dtype, Ints, Planes, IQ2, WIDE};
    use std::arch::x86_64::*;

    pub fn here() -> bool { is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") }

    /// Words 0 to 3 of 8 headers of 16 bytes: each word of all of them side by side.
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn heads(at: *const u8) -> [__m256i; 4] {
        // SAFETY: the caller has 128 bytes at `at`
        let r: [__m256i; 4] = std::array::from_fn(|i| unsafe { _mm256_loadu2_m128i(at.add(i * 16 + 64).cast(), at.add(i * 16).cast()) });
        let (a, b, c, d) = (_mm256_unpacklo_epi32(r[0], r[1]), _mm256_unpackhi_epi32(r[0], r[1]), _mm256_unpacklo_epi32(r[2], r[3]), _mm256_unpackhi_epi32(r[2], r[3]));
        [_mm256_unpacklo_epi64(a, c), _mm256_unpackhi_epi64(a, c), _mm256_unpacklo_epi64(b, d), _mm256_unpackhi_epi64(b, d)]
    }

    /// Byte `i` of every word, as fp32.
    #[target_feature(enable = "avx2,fma,f16c")]
    fn byte(v: __m256i, i: usize) -> __m256 { _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srl_epi32(v, _mm_cvtsi32_si128(i as i32 * 8)), _mm256_set1_epi32(255))) }
    /// The same for signed bytes.
    #[target_feature(enable = "avx2,fma,f16c")]
    fn signed(v: __m256i, i: usize) -> __m256 { _mm256_cvtepi32_ps(_mm256_srai_epi32::<24>(_mm256_sll_epi32(v, _mm_cvtsi32_si128(24 - i as i32 * 8)))) }

    /// The sum of each of 8 vectors, for its first and its last four numbers.
    #[target_feature(enable = "avx2,fma,f16c")]
    fn sums(v: &[__m256i; 8]) -> [__m256i; 2] {
        let four = |v: &[__m256i]| _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
        let (a, b) = (four(&v[..4]), four(&v[4..]));
        [_mm256_permute2x128_si256::<0x20>(a, b), _mm256_permute2x128_si256::<0x31>(a, b)]
    }

    /// `bit` in every byte that has a bit in common with the same byte of `at`.
    #[target_feature(enable = "avx2,fma,f16c")]
    fn mark(v: __m256i, at: i64, bit: i8) -> __m256i {
        let at = _mm256_set1_epi64x(at);
        _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(v, at), at), _mm256_set1_epi8(bit))
    }

    /// # Safety
    /// The CPU has the features (`here`), and `m` is a whole matrix of `p` with blocks `first` to `first` + 7.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn eight(p: &Planes, m: *const u8, first: usize, x: &Ints) -> [f32; 8] {
        // SAFETY: the caller's
        unsafe {
            match p.ty {
                Dtype::Q6K => blocks::<2>(p, m, first, x),
                Dtype::Q5K => blocks::<1>(p, m, first, x),
                Dtype::Q4K => blocks::<0>(p, m, first, x),
                Dtype::Q8_0 => codes::<3>(p, m, first, x),
                Dtype::Iq2Xxs => codes::<4>(p, m, first, x),
                Dtype::Iq3Xxs => codes::<6>(p, m, first, x),
                _ => codes::<5>(p, m, first, x),
            }
        }
    }

    /// `eight` for the types without a min, by their place in KINDS.
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn codes<const H: usize>(p: &Planes, m: *const u8, first: usize, x: &Ints) -> [f32; 8] {
        // SAFETY: as for `eight`; Ints is aligned, and an index into the codebook has at most the bits of its type
        unsafe {
            let size = p.sizes();
            let [low, high, head]: [*const u8; 3] = std::array::from_fn(|i| m.add(p.at(i) + first * size[i]));
            // the words of the 8 headers, each word of all of them side by side
            let words = if matches!(H, 4 | 6) {
                let [a, b] = [0, 32].map(|i| _mm256_loadu_ps(head.add(i).cast()));
                let side = |v| _mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(v));
                [side(_mm256_shuffle_ps::<0x88>(a, b)), side(_mm256_shuffle_ps::<0xDD>(a, b)), _mm256_setzero_si256(), _mm256_setzero_si256()]
            } else { heads(head) };
            // fp16 in the lower half of every word
            let half = |v: __m256i| _mm256_cvtph_ps(_mm256_castsi256_si128(_mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(_mm256_and_si256(v, _mm256_set1_epi32(0xffff)), v))));
            let d = _mm256_mul_ps(half(words[0]), _mm256_set1_ps(if H == 6 { 0.25 } else { 0.125 }));
            let scale = |i: usize| {
                let q = _mm256_and_si256(_mm256_srl_epi32(words[1 + i / 8], _mm_cvtsi32_si128(i as i32 % 8 * 4)), _mm256_set1_epi32(15));
                _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_slli_epi32::<1>(q), _mm256_set1_epi32(1))))
            };
            let three = _mm256_broadcastsi128_si256(_mm_loadu_si128(const { let (mut v, mut i) = ([0i8; 16], 0); while i < 16 { v[i] = iq3_value(i as u8); i += 1; } v }.as_ptr().cast()));
            let (book, one) = (IQ2.as_ptr().add(p.book()), _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64));
            let mut acc = _mm256_setzero_ps();
            for h in 0..8 {
                let (c, s) = (h / 2, h % 2);
                let mut v = [_mm256_setzero_si256(); 8];
                for (b, v) in v.iter_mut().enumerate() {
                    if (b * size[0] + h * size[0] / 8) % 64 == 0 { _mm_prefetch::<_MM_HINT_T0>(low.add(1536 + b * size[0] + h * size[0] / 8).cast()); }
                    let q = match H {
                        3 => _mm256_loadu_si256(low.add(b * 256 + h * 32).cast()),
                        6 => {
                            let w = _mm256_loadu_si256(low.add(b * 128 + c * 32).cast());
                            _mm256_shuffle_epi8(three, _mm256_and_si256(if s == 0 { w } else { _mm256_srli_epi16::<4>(w) }, _mm256_set1_epi8(15)))
                        }
                        _ => {
                            let at = low.add(b * 64 + c * 16);
                            let more = if H == 5 { usize::from(high.add(b * 8 + c * 2).cast::<u16>().read_unaligned()) >> (2 * s) } else { 0 };
                            let eight = |t: usize| *book.add(usize::from(*at.add(t * 4 + s)) | (more >> (4 * t) & 3) << 8) as i64;
                            let v = _mm256_set_epi64x(eight(3), eight(2), eight(1), eight(0));
                            // the byte with the signs of eight columns, in each of their bytes
                            let from = _mm256_add_epi8(_mm256_setr_epi64x(0x0202_0202_0202_0202, 0x0606_0606_0606_0606, 0x0A0A_0A0A_0A0A_0A0A, 0x0E0E_0E0E_0E0E_0E0E), _mm256_set1_epi8(s as i8));
                            let minus = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(at.cast())), from), one);
                            let minus = _mm256_cmpeq_epi8(minus, one);
                            _mm256_sub_epi8(_mm256_xor_si256(v, minus), minus)
                        }
                    };
                    let (even, odd, x) = (_mm256_srai_epi16::<8>(_mm256_slli_epi16::<8>(q)), _mm256_srai_epi16::<8>(q), x.v[b][h].as_ptr());
                    *v = _mm256_add_epi32(_mm256_madd_epi16(even, _mm256_load_si256(x.cast())), _mm256_madd_epi16(odd, _mm256_load_si256(x.add(16).cast())));
                }
                let ([a, b], pow) = (sums(&v), _mm256_load_ps(x.p[h].as_ptr()));
                let times = |s: __m256i| _mm256_mul_ps(_mm256_cvtepi32_ps(s), pow);
                if H == 5 {
                    for (e, sum) in [a, b].into_iter().enumerate() { acc = _mm256_fmadd_ps(scale(h * 2 + e), times(sum), acc); }
                } else {
                    let a_h = if H == 3 { half(if s == 0 { words[c] } else { _mm256_srli_epi32::<16>(words[c]) }) } else { scale(h) };
                    acc = _mm256_fmadd_ps(a_h, times(_mm256_add_epi32(a, b)), acc);
                }
            }
            let mut to = [0f32; 8];
            _mm256_storeu_ps(to.as_mut_ptr(), acc);
            to
        }
    }

    /// `eight` for a type with H high bits.
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn blocks<const H: usize>(p: &Planes, m: *const u8, first: usize, x: &Ints) -> [f32; 8] {
        // SAFETY: as for `eight`; Ints is aligned
        unsafe {
            let (low, high, h) = (m.add(first * 128), m.add(p.at(1) + first * 32 * H), heads(m.add(p.at(2) + first * 16)));
            let (nib, six, two) = (_mm256_set1_epi8(15), _mm256_set1_epi8(63), _mm256_set1_epi8(48));
            // d, -dmin; scales and mins of the first four halves, then of the last
            let (d, dm, sc, mn);
            if H == 2 {
                d = _mm256_cvtph_ps(_mm_loadu_si128(m.add(p.at(3) + first * 2).cast()));
                (dm, sc, mn) = (d, [h[0]; 2], [h[0]; 2]);
            } else {
                let both = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(_mm256_and_si256(h[0], _mm256_set1_epi32(0xffff)), _mm256_srli_epi32::<16>(h[0])));
                d = _mm256_cvtph_ps(_mm256_castsi256_si128(both));
                dm = _mm256_xor_ps(_mm256_cvtph_ps(_mm256_extracti128_si256::<1>(both)), _mm256_set1_ps(-0.0));
                let last = |low: __m256i, high: __m256i| _mm256_or_si256(_mm256_and_si256(low, nib), _mm256_and_si256(_mm256_srli_epi32::<2>(high), two));
                sc = [_mm256_and_si256(h[1], six), last(h[3], h[1])];
                mn = [_mm256_and_si256(h[2], six), last(_mm256_srli_epi32::<4>(h[3]), h[2])];
            }
            // which byte of a block's high bits (8 bytes for a pair of halves of Q5_K, 16 for Q6_K) has the bits of a column, for the low nibbles
            let from = match (H, p.k) {
                (2, _) => _mm256_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 4, 4, 4, 4, 5, 5, 5, 5, 8, 8, 8, 8, 9, 9, 9, 9, 12, 12, 12, 12, 13, 13, 13, 13),
                (_, WIDE) => _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3),
                _ => _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6),
            };
            let step = if H == 2 { 2 } else if p.k == WIDE { 4 } else { 1 };
            let mut acc = _mm256_setzero_ps();
            for c in 0..4 {
                let mut v = [[_mm256_setzero_si256(); 8]; 2];
                for b in 0..8 {
                    let w = _mm256_loadu_si256(low.add(b * 128 + c * 32).cast());
                    if c % 2 == 0 { _mm_prefetch::<_MM_HINT_T0>(low.add(1536 + b * 128 + c * 32).cast()); }
                    for s in 0..2 {
                        let mut q = _mm256_and_si256(if s == 0 { w } else { _mm256_srli_epi16::<4>(w) }, nib);
                        if H > 0 {
                            let at = high.add(b * 32 * H + c * 8 * H);
                            let bits = if H == 2 { _mm256_broadcastsi128_si256(_mm_loadu_si128(at.cast())) } else { _mm256_set1_epi64x(at.cast::<i64>().read_unaligned()) };
                            let bits = _mm256_shuffle_epi8(bits, _mm256_add_epi8(from, _mm256_set1_epi8((s * step) as i8)));
                            q = _mm256_or_si256(q, if H == 1 { mark(bits, 0x8040_2010_0804_0201u64 as i64, 16) } else { _mm256_or_si256(mark(bits, 0x4010_0401_4010_0401, 16), mark(bits, 0x8020_0802_8020_0802u64 as i64, 32)) });
                        }
                        let (mut even, mut odd) = (_mm256_and_si256(q, _mm256_set1_epi16(255)), _mm256_srli_epi16::<8>(q));
                        if H == 2 { (even, odd) = (_mm256_sub_epi16(even, _mm256_set1_epi16(32)), _mm256_sub_epi16(odd, _mm256_set1_epi16(32))); }
                        let x = x.v[b][2 * c + s].as_ptr();
                        v[s][b] = _mm256_add_epi32(_mm256_madd_epi16(even, _mm256_load_si256(x.cast())), _mm256_madd_epi16(odd, _mm256_load_si256(x.add(16).cast())));
                    }
                }
                for s in 0..2 {
                    let (i, [a, b]) = (2 * c + s, sums(&v[s]));
                    let (pow, z) = (_mm256_load_ps(x.p[i].as_ptr()), _mm256_load_ps(x.z[i].as_ptr()));
                    let times = |s: __m256i| _mm256_mul_ps(_mm256_cvtepi32_ps(s), pow);
                    if H == 2 {
                        for (e, sum) in [a, b].into_iter().enumerate() { acc = _mm256_fmadd_ps(_mm256_mul_ps(d, signed(h[c / 2 * 2 + s], c % 2 * 2 + e)), times(sum), acc); }
                    } else {
                        acc = _mm256_fmadd_ps(_mm256_mul_ps(d, byte(sc[i / 4], i % 4)), times(_mm256_add_epi32(a, b)), acc);
                        acc = _mm256_fmadd_ps(_mm256_mul_ps(dm, byte(mn[i / 4], i % 4)), z, acc);
                    }
                }
            }
            let mut to = [0f32; 8];
            _mm256_storeu_ps(to.as_mut_ptr(), acc);
            to
        }
    }

    /// `Math::ints`.
    ///
    /// # Safety
    /// The CPU has the features (`here`).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn ints(x: &[u16; 32], up: f32, to: &mut [i16; 32]) {
        let up = _mm256_set1_ps(up);
        // SAFETY: 8 of 32 values from i * 8 on
        let v: [__m256i; 4] = std::array::from_fn(|i| _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_cvtph_ps(unsafe { _mm_loadu_si128(x.as_ptr().add(i * 8).cast()) }), up)));
        // the columns in order, then in every 8 the even ones first
        let mix = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15));
        let two = |a, b| _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(_mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(a, b)), mix));
        let (a, b) = (two(v[0], v[1]), two(v[2], v[3]));
        // SAFETY: both halves of `to`
        unsafe {
            _mm256_storeu_si256(to.as_mut_ptr().cast(), _mm256_permute2x128_si256::<0x20>(a, b));
            _mm256_storeu_si256(to.as_mut_ptr().add(16).cast(), _mm256_permute2x128_si256::<0x31>(a, b));
        }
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
    /// The products of the rows of `m` from `first` on with `x`, for as many as `to` holds: 8 blocks at a time, one row of gate or up, four of down.
    pub fn rows(self, p: &Planes, m: &[u8], first: usize, x: &Ints, to: &mut [f32]) {
        let per = p.k / 256;
        assert!(m.len() == p.bytes() && first + to.len() <= p.n && to.len() * per % 8 == 0);
        for (i, to) in to.chunks_exact_mut(8 / per).enumerate() {
            let at = first * per + i * 8;
            let v = match self {
                Math::Plain => p.eight(m, at, x),
                // SAFETY: `best` found the features, and the blocks are in the matrix (above)
                #[cfg(target_arch = "x86_64")]
                Math::Avx2 => unsafe { avx2::eight(p, m.as_ptr(), at, x) },
            };
            for (to, v) in to.iter_mut().zip(v.chunks_exact(per)) { *to = v[1..].iter().fold(v[0], |s, v| s + v); }
        }
    }
    /// The integers of a half: x times `up`, in the order of `Ints`.
    fn ints(self, x: &[u16; 32], up: f32, to: &mut [i16; 32]) {
        match self {
            Math::Plain => for (i, x) in x.iter().enumerate() { to[i % 2 * 16 + i / 2] = (f16_value(*x) as f32 * up).round_ties_even() as i16; },
            // SAFETY: `best` found the features
            #[cfg(target_arch = "x86_64")]
            Math::Avx2 => unsafe { avx2::ints(x, up, to) },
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
}

/// Where the matrices of one layer's experts are: bytes in the experts' memory. An expert takes `each` bytes there, from its frame on.
struct LayerAt { gate: Planes, up: Planes, down: Planes, at: usize, each: usize }
impl LayerAt {
    fn parts(&self) -> [&Planes; 3] { [&self.gate, &self.up, &self.down] }

    /// Experts::write for the expert at `to`.
    ///
    /// # Safety
    /// `to` has `each` bytes, and nobody else uses these blocks of them.
    unsafe fn write(&self, to: *mut u8, part: usize, first: usize, from: &[u8]) -> u64 {
        let (p, skip) = (self.parts()[part], self.parts()[..part].iter().map(|p| p.bytes()).sum::<usize>());
        let n = from.len() / p.ty.bytes(256);
        assert!(first + n <= p.blocks());
        // SAFETY: in range; the caller's for the rest
        let slice = |(at, bytes): (usize, usize)| unsafe { std::slice::from_raw_parts_mut(to.add(skip + at), bytes) };
        let spots = p.spots(first, n);
        p.pack_blocks(from, spots.map(slice));
        // the bytes behind the last matrix, which the sums cover
        if part == 2 && first == 0 { slice((p.bytes(), self.each - skip - p.bytes())).fill(0); }
        spots.into_iter().fold(0, |s, at| s.wrapping_add(word_sum(slice(at), (skip + at.0) / 4)))
    }
}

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
    /// where they are in the files of the model
    files: Vec<Direct>,
    /// by layer: file and offset of gate, up and down
    at: Vec<[(usize, u64); 3]>,
    /// None: all of them are in RAM
    disk: Option<Disk>,
}
// SAFETY: all experts are written before `load` returns, or each by the readers before Frames::has tells of it, and not again while someone holds it, but for words
// that RAM changed (`repair`)
unsafe impl Sync for Experts {}

/// The experts that RAM has no room for are read when somebody wants them.
struct Disk {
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
    fn load(gpu: &Gpu, st: &Weights, c: &Cfg, layers: std::ops::Range<usize>, cpus: &[usize], aside: usize) -> R<Self> {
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
        let frames = frames_for(one, c.experts, RAM.load(Relaxed) << 20, ram_free().map(|free| free.saturating_sub(aside)))?;
        let mut at = 0;
        for l in &mut found { l.at = at; at += l.each * frames; }
        let tight = ram_tight(at);
        // on the memory of the CPUs that read it
        let mem = HostMem::huge(gpu, at, |to| {
            keep_near(to, at, cpus[0]);
            std::thread::scope(|s| for (i, &cpu) in cpus.iter().enumerate() {
                s.spawn(move || {
                    pin(&[cpu]);
                    // SAFETY: in the new allocation, and every page is one thread's
                    for page in (i * HUGE..at).step_by(cpus.len() * HUGE) { unsafe { (to as *mut u8).add(page).write_volatile(0); } }
                });
            });
        })?;
        let all = found.len() * c.experts;
        let (mut paths, mut places) = (Vec::new(), Vec::new());
        for name in names.iter().flatten() {
            let (path, at) = st.place(name).unwrap();
            let file = paths.iter().position(|p| *p == path).unwrap_or_else(|| { paths.push(path); paths.len() - 1 });
            places.push((file, at));
        }
        let mut e = Self { files: paths.iter().map(|p| Direct::open(p)).collect::<Result<_, _>>()?, at: places.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect(), mem, layers: found, sums: (0..all).map(|_| AtomicU64::new(0)).collect(), home: (0..all).map(|i| AtomicUsize::new(i % c.experts)).collect(), disk: None };
        if frames < c.experts {
            e.disk = Some(Disk {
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
                    let sum = (0..3).fold(0u64, |s, part| {
                        let n = e.layers[l].parts()[part].file_bytes();
                        let from = &st.bytes(&names[l][part]).unwrap()[x * n..][..n];
                        let sum = unsafe { e.write(l, x, part, 0, from) };
                        if tight { st.let_go(from); }
                        s.wrapping_add(sum)
                    });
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
        assert!(l.at + (frame + 1) * l.each <= self.mem.len());
        // SAFETY: in range; the caller's for the rest
        unsafe { l.write((self.mem.at() as *mut u8).add(l.at + frame * l.each), part, first, from) }
    }

    /// If RAM has changed bytes of an expert since it was read, read it again and put the right ones there. Somebody holds it. True: it had.
    fn repair(&self, layer: usize, id: usize) -> R<bool> {
        let (l, want) = (&self.layers[layer], self.sums[layer * (self.sums.len() / self.layers.len()) + id].load(Relaxed));
        if word_sum(self.bytes(layer, id), 0) == want { return Ok(false); }
        let (mut right, mut sum) = (vec![0u32; l.each / 4], 0u64);
        for (part, (&(file, at), p)) in self.at[layer].iter().zip(l.parts()).enumerate() {
            let mut buf = Pages::new(p.file_bytes());
            let from = self.files[file].read(at + (id * p.file_bytes()) as u64, p.file_bytes(), &mut buf)?;
            // SAFETY: `right` has the bytes of an expert, and nobody else knows it
            sum = sum.wrapping_add(unsafe { l.write(right.as_mut_ptr() as *mut u8, part, 0, from) });
        }
        if sum != want { return Err(format!("RAM changed bytes of expert {id} of layer {layer}, and the file has others than at its first read").into()); }
        let to = self.bytes(layer, id).as_ptr() as *mut u32;
        for (i, &x) in right.iter().enumerate() {
            // SAFETY: a word of the expert. Who reads it now gets the wrong or the right one
            let w = unsafe { AtomicU32::from_ptr(to.add(i)) };
            if w.load(Relaxed) != x { w.store(x, Relaxed); }
        }
        eprintln!("ferrix: RAM had changed bytes of expert {id} of layer {layer}; they are read from the file again");
        Ok(true)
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
        let mut buf = Pages::new(self.layers.iter().flat_map(LayerAt::parts).map(Planes::file_bytes).max().unwrap_or(0));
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
            let ((file, at), p) = (self.at[r.layer][r.part], self.layers[r.layer].parts()[r.part]);
            let (bytes, blocks) = (p.file_bytes() / PIECES, p.blocks() / PIECES);
            let t0 = Instant::now();
            let from = self.files[file].read(at + ((r.id * PIECES + r.piece) * bytes) as u64, bytes, &mut buf)?;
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
pub(super) fn word_sum(b: &[u8], first: usize) -> u64 {
    b.chunks_exact(4).enumerate().fold(0u64, |s, (i, w)| s.wrapping_add(u64::from(u32::from_le_bytes([w[0], w[1], w[2], w[3]])).wrapping_mul(2 * (first + i) as u64 + 1)))
}

/// RAM that experts leave free when not all of them fit.
pub(super) const RAM_LEFT: usize = 2 << 30;
/// Bytes of RAM that can be taken; None: this system does not tell.
pub(super) fn ram_free() -> Option<usize> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib: usize = text.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?.trim().trim_end_matches(" kB").parse().ok()?;
    Some(kib * 1024)
}

/// RAM has room for a copy of `bytes` of a file, but not for the file's pages too (Weights::let_go).
pub(super) fn ram_tight(bytes: usize) -> bool { ram_free().is_some_and(|free| free < 2 * bytes + RAM_LEFT) }

#[cfg(target_os = "linux")]
mod sched {
    unsafe extern "C" {
        pub fn sched_setaffinity(pid: i32, bytes: usize, mask: *const u64) -> i32;
        pub fn sched_getaffinity(pid: i32, bytes: usize, mask: *mut u64) -> i32;
    }
}

/// With two sockets: `bytes` of new memory at `to` come from the RAM of the socket of `cpu`, if that can hold them. Without this they come from the other one as
/// soon as the pages of files fill the near RAM, and a CPU reads that at less than half the speed.
fn keep_near(to: u64, bytes: usize, cpu: usize) {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        unsafe extern "C" { fn syscall(number: i64, ...) -> i64; }
        const MBIND: i64 = 237;
        const ONLY_THERE: i32 = 2;
        let nodes = "/sys/devices/system/node/node";
        if !std::path::Path::new(&format!("{nodes}1")).exists() { return; }
        let Some(node) = (0..64).find(|n| std::path::Path::new(&format!("{nodes}{n}/cpu{cpu}")).exists()) else { return };
        let Some(room) = std::fs::read_to_string(format!("{nodes}{node}/meminfo")).ok().and_then(|t| node_room(&t)) else { return };
        let mask = 1u64 << node;
        // SAFETY: a range of our own that nobody has touched yet; where the call fails the system places it as before
        if room >= bytes + RAM_LEFT { unsafe { syscall(MBIND, to, bytes, ONLY_THERE, &mask, 65usize, 0u32); } }
    }
    let _ = (to, bytes, cpu);
}

/// Bytes that a node can give, by its `meminfo`: free ones, and pages of files.
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
pub fn node_room(meminfo: &str) -> Option<usize> {
    ["MemFree:", "Active(file):", "Inactive(file):"].iter().map(|k| {
        let line = meminfo.lines().find(|l| l.split_whitespace().nth(2) == Some(k))?;
        line.split_whitespace().nth(3)?.parse::<usize>().ok()
    }).sum::<Option<usize>>().map(|kib| kib * 1024)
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
/// The same for a place that an expert takes in a prompt, whose tokens wait for the copy: with 0.25, prompts of 64 tokens are 4 to 5% slower, and the answers
/// behind them no faster.
const PROMPT_MORE: f64 = 1.0;
/// The use of the experts over many texts halves every LONG tokens, is kept in a file every NOTE, and counts like RECALL tokens of the first text after a start:
/// with 512, prompts of 64 and 512 tokens are 6 to 7% faster, because they replace fewer experts, and the answers after them 12% slower.
const LONG: f64 = 65536.0;
const NOTE: Duration = Duration::from_secs(60);
const RECALL: usize = 64;
/// The places of the second card in the map that the kernels read (MOE_FAR in ferrix.cu).
const FAR: i32 = 0x8000;
/// Swaps under way at a time. A copy takes 0.2 ms.
const MOVES: usize = 64;

/// The experts of one layer that are on the card.
pub(crate) struct Seats {
    /// use of each expert, in units of `unit`, which grows instead of the counts getting smaller
    used: Vec<f64>,
    unit: f64,
    /// who has each place; None: empty
    held: Vec<Option<usize>>,
    /// a copy into this place is under way
    busy: Vec<bool>,
    /// picks of each expert since the last Shared::note
    new: Vec<u64>,
}

impl Seats {
    pub fn new(experts: usize, places: usize) -> Self { Self { used: vec![0.0; experts], unit: 1.0, held: vec![None; places], busy: vec![false; places], new: vec![0; experts] } }

    /// A token picked these.
    fn count(&mut self, ids: impl Iterator<Item = usize>) {
        self.unit *= 2f64.powf(1.0 / HALF);
        for id in ids { self.used[id] += self.unit; self.new[id] += 1; }
        if self.unit > 1e100 { for u in &mut self.used { *u /= self.unit; } self.unit = 1.0; }
    }

    /// The one of `places` that expert `id`, not on a card, should have, and who loses it.
    pub fn place_for(&mut self, id: usize, places: impl RangeBounds<usize>) -> Option<(usize, Option<usize>)> { self.place_with(id, places, MORE) }

    fn place_with(&mut self, id: usize, places: impl RangeBounds<usize>, more: f64) -> Option<(usize, Option<usize>)> {
        if self.held.contains(&Some(id)) { return None; } // there or on its way
        let use_of = |p: usize| self.held[p].map_or(-1.0, |h| self.used[h]);
        let p = (0..self.held.len()).filter(|p| places.contains(p) && !self.busy[*p]).min_by(|&a, &b| use_of(a).total_cmp(&use_of(b)))?;
        let loser = self.held[p];
        if loser.is_some() && self.used[id] <= use_of(p) * MARGIN + more * self.unit { return None; }
        (self.held[p], self.busy[p]) = (Some(id), true);
        Some((p, loser))
    }

    /// `place_for` among the first `near` places, those of the first card, which alone runs prompts: an expert leaves the second card for one if it is worth it.
    pub fn place_near(&mut self, id: usize, near: usize) -> Option<(usize, Option<usize>)> {
        let far = (near..self.held.len()).find(|&p| self.held[p] == Some(id) && !self.busy[p]);
        if let Some(p) = far { self.held[p] = None; }
        let got = self.place_with(id, ..near, PROMPT_MORE);
        if let (Some(p), None) = (far, got) { self.held[p] = Some(id); }
        got
    }

    /// Experts that EARLY of `t` tokens or more will probably pick, from the most used one, without those that have one of `places` or would get one.
    pub fn likely(&self, t: usize, places: std::ops::Range<usize>) -> Vec<usize> {
        let held = &self.held[places];
        let least = held.iter().map(|h| h.map_or(-1.0, |h| self.used[h])).fold(f64::MAX, f64::min);
        // `used` is the share of the tokens that pick an expert times the sum of what they add
        let few = EARLY * self.unit / (1.0 - 2f64.powf(-1.0 / HALF)) / t as f64;
        let mut ids: Vec<usize> = (0..self.used.len()).filter(|&id| self.used[id] >= few && least >= 0.0 && self.used[id] <= least * MARGIN + PROMPT_MORE * self.unit && !held.contains(&Some(id))).collect();
        ids.sort_by(|&a, &b| self.used[b].total_cmp(&self.used[a]));
        ids
    }

    /// Take `long`, the use over many texts, for that of the last RECALL tokens, `per` picks each.
    fn recall(&mut self, long: &[f64], per: usize) {
        let all = self.unit * (RECALL * per) as f64 / long.iter().sum::<f64>().max(1.0);
        for (u, l) in self.used.iter_mut().zip(long) { *u = l * all; }
    }

    /// The copy into place `p` is over.
    pub fn settle(&mut self, p: usize, good: bool) { self.busy[p] = false; if !good { self.held[p] = None; } }

    /// `t` tokens of a prompt picked each expert `n` times. As if they had picked it evenly.
    pub fn count_rows(&mut self, n: &[i32], t: usize) {
        let grow = 2f64.powf(1.0 / HALF);
        let all = self.unit * grow * (grow.powi(t as i32) - 1.0) / (grow - 1.0) / t as f64;
        for (id, &n) in n.iter().enumerate() { self.used[id] += all * f64::from(n); self.new[id] += n as u64; }
        self.unit *= grow.powi(t as i32);
        if self.unit > 1e100 { for u in &mut self.used { *u /= self.unit; } self.unit = 1.0; }
    }
}

/// Rows of the hidden state that a kernel of a prompt call takes at a time, and tokens of an expert that gate and up take (MOE_C in ferrix.cu); down: twice as many.
const TILE: usize = 8;
/// Experts that a prompt copies at a time, a load. There are places for LOADS loads of guests: one arrives while the card runs another, and those for the
/// next layer while it runs the kernels between the experts of the two (`early`).
const GUESTS: usize = 16;
const LOADS: usize = 6;
/// Tokens that make a copy worth its time before it is known who picks the expert: the CPU team runs about two while a copy takes.
const EARLY: f64 = 4.0;
/// Most rows of a prompt call and layer that the CPU team takes, on a card whose copies are slow (SLOW_LINK) and on any other. A slow one waits for copies with
/// the lower number (#167); a fast one loses with the higher: the team reads the same RAM as the copies.
/// With experts on the SSD the lower number holds on any link: the higher one cost 0.5 to 1% of a first prompt.
/// shortcut: two numbers for the two links tested, PCIe 3.0 with 8 and with 16 lanes; time them at load when a third kind is slow
const CPU_ROWS: usize = 768;
const CPU_ROWS_FAST: usize = 256;
/// Bytes per ns of the copies timed at load, below which a link is slow.
const SLOW_LINK: f64 = 7.0;
/// How far the share of the CPU team in a prompt moves after each layer (Rows::share).
const STEER: f64 = 1.04;
/// Most rows of a prompt call and layer that the second card takes, and the fewest that it is held to when the first card waits for it.
const FAR_ROWS: usize = 2048;
/// From this many tokens on the first card runs a prompt call alone, and the second one keeps the experts it has: copies are on their way while the first has
/// other work, and rows that go to the second card and back take longer than the first needs for them.
const FAR_CALL: usize = 4096;
const FAR_LEAST: f64 = 64.0;
/// The slot of a guest (MoeJob in ferrix.cu).
const GUEST: u16 = 1 << 15;

/// The experts of a launch of a prompt call (MoeJobs in ferrix.cu): number, slot, token tiles in front of its first one.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct OneJob { id: u16, slot: u16, first: i32 }
#[repr(C)]
#[derive(Clone, Copy)]
struct Jobs { n: i32, tiles: i32, job: [OneJob; 256] }
impl Jobs {
    /// The experts `jobs` (number, slot), of which expert i has n[i] rows, in tiles of `tile` rows.
    fn new(jobs: &[(usize, u16)], n: &[i32], tile: usize) -> Self {
        let mut j = Self { n: jobs.len() as i32, tiles: 0, job: [OneJob::default(); 256] };
        for (to, &(id, slot)) in j.job.iter_mut().zip(jobs) {
            *to = OneJob { id: id as u16, slot, first: j.tiles };
            j.tiles += (n[id] as usize).div_ceil(tile) as i32;
        }
        j
    }
}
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
    mid: UnsafeCell<Vec<u16>>,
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
    /// how many of the places of a layer are on the first card. Only the engine's thread changes it, while no copy is under way (Moe::quiet)
    near: AtomicUsize,
    /// layers of the model; one that guesses may be behind them
    steps: usize,
    /// the use of each expert over many texts, [layers][experts], and the file for it
    long: Mutex<Vec<f64>>,
    kept: Mutex<Option<PathBuf>>,
    /// copies to the second card that a prompt asks for
    wishes: Mutex<Vec<Move>>,
    /// the engine waits until no copy is under way (Moe::quiet)
    hush: AtomicBool,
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
#[derive(Default)]
struct Desk { x: Ints, mid: Ints }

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

    /// The places of layer `li` that are on the first card.
    fn near(&self, li: usize) -> usize { places_of(li, self.steps, self.near.load(Relaxed)) }

    /// Place `p` of layer `li` in the map of the kernels: the first ones are on the first card.
    fn number(&self, li: usize, p: usize) -> i32 { let near = self.near(li); if p < near { p as i32 } else { FAR + (p - near) as i32 } }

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
                d.x.set(self.math, &l.gate, unsafe { std::slice::from_raw_parts(row, WIDE) });
            }
            let [gate, up, _] = self.experts.mats(job.layer, job.tasks[t].id);
            let (mut g, mut u) = ([0f32; GATE_ROWS], [0f32; GATE_ROWS]);
            self.math.rows(&l.gate, gate, from, &d.x, &mut g);
            self.math.rows(&l.up, up, from, &d.x, &mut u);
            for r in 0..GATE_ROWS {
                // rounded to fp16 where the kernels do
                let m = self.math.half(self.silu[self.math.half(g[r]) as usize] * u[r]);
                // SAFETY: this chunk is this thread's
                unsafe { *mid(t).add(from + r) = m; }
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
                d.mid.set(self.math, &l.down, unsafe { std::slice::from_raw_parts(mid(t), inter) });
                have = Some(t);
            }
            let [_, _, down] = self.experts.mats(job.layer, job.tasks[t].id);
            // SAFETY: this chunk is this thread's
            self.math.rows(&l.down, down, from, &d.mid, unsafe { std::slice::from_raw_parts_mut(job.tasks[t].out.add(from), DOWN_ROWS) });
            self.down_done.0.fetch_add(1, Release);
        }
    }

    fn work(&self) {
        let _alive = Alive;
        let mut desk = Desk::default();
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
        let mut desk = Desk::default();
        // SAFETY: the mail outlives the team, and the card writes the number of a post after everything else of it
        let word = |i: usize| unsafe { AtomicU32::from_ptr(mail.add(i)) };
        // SAFETY: as above
        let (x, rows) = unsafe { (mail.add(ROWS) as *const u16, mail.add(OUTS) as *mut f32) };
        let (mut seen, mut spins, mut last) = (0u32, 0u32, Instant::now());
        let (mut waiting, mut under_way) = (std::collections::VecDeque::<Move>::new(), 0);
        let mut tasks = Vec::<Task>::with_capacity(CHOICES);
        let there = |m: Move, good: bool| {
            self.held.lock().unwrap()[m.layer].settle(m.place, good);
            if good { self.place(m.layer, m.id, c).store(self.number(m.layer, m.place), SeqCst); self.copies.fetch_add(1, Relaxed); }
        };
        loop {
            let post = word(0).load(Acquire);
            // copies that are there, and those that may begin: nothing on the card uses the place any more
            while let Ok((m, good)) = movers.1.try_recv() { under_way -= 1; there(m, good); }
            while waiting.front().is_some_and(|m| post.wrapping_sub(m.after) as i32 >= 0) { let _ = movers.0.send(waiting.pop_front().unwrap()); }
            if post == seen {
                if self.stop.load(Relaxed) { return; }
                if self.hush.load(Acquire) {
                    // the card is idle; those that have not begun are given up
                    under_way -= waiting.len();
                    for m in waiting.drain(..).chain(self.wishes.lock().unwrap().drain(..)) {
                        self.held.lock().unwrap()[m.layer].settle(m.place, false);
                        self.experts.release(m.layer, std::iter::once(m.id));
                    }
                    while under_way > 0 { let Ok((m, good)) = movers.1.recv() else { return }; under_way -= 1; there(m, good); }
                    self.hush.store(false, Release);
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
                // requests that share an expert one behind the other: the next ones find it in the cache of the CPU
                if n > 1 { tasks.sort_unstable_by_key(|t| t.id); }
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
        let mut noted = Instant::now();
        loop {
            if noted.elapsed() > NOTE { self.keep_use(c); noted = Instant::now(); }
            let m = match moves.recv_timeout(NOTE / 10) {
                Ok(m) => m,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            };
            let near = self.near(m.layer);
            let (card, place) = if m.place < near { (0, m.place) } else { (1, m.place - near) };
            let End { gpu, sum, pool, got } = &mut ends[card];
            gpu.ctx.bind_to_thread()?;
            let (bytes, want) = (self.experts.bytes(m.layer, m.id), self.experts.sums[m.layer * (self.experts.sums.len() / self.experts.layers.len()) + m.id].load(Relaxed));
            let (to, words) = (pool[m.layer].0 + (place * pool[m.layer].1) as u64, (bytes.len() / 4) as i64);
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
                self.experts.repair(m.layer, m.id)?;
            }
            self.experts.release(m.layer, std::iter::once(m.id));
            if back.send((m, good)).is_err() { break; }
        }
        self.keep_use(c);
        Ok(())
    }

    /// Add what was picked since the last time to the use over many texts. False: nothing was.
    fn note(&self, c: &Cfg) -> bool {
        let (mut held, mut long, mut any) = (self.held.lock().unwrap(), self.long.lock().unwrap(), false);
        for (s, long) in held.iter_mut().zip(long.chunks_mut(c.experts)) {
            let n: u64 = s.new.iter().sum();
            any |= n > 0;
            let old = 0.5f64.powf(n as f64 / (LONG * c.used as f64));
            for (l, n) in long.iter_mut().zip(&mut s.new) { *l = *l * old + std::mem::take(n) as f64; }
        }
        any
    }

    /// `note`, and write it to the file, which only makes the next start faster.
    fn keep_use(&self, c: &Cfg) {
        let kept = self.kept.lock().unwrap();
        let Some(path) = kept.as_ref().filter(|_| self.note(c)) else { return };
        let text = serde_json::to_string(&self.long.lock().unwrap().chunks(c.experts).map(|l| l.iter().map(|x| x.round()).collect()).collect::<Vec<Vec<f64>>>()).unwrap_or_default();
        // another name first: nobody reads half a file
        let tmp = path.with_extension(format!("tmp{}", std::process::id()));
        let done = path.parent().map_or(Ok(()), std::fs::create_dir_all).and_then(|()| std::fs::write(&tmp, text)).and_then(|()| std::fs::rename(&tmp, path));
        if let Err(e) = done { eprintln!("ferrix: the use of the experts is not kept for the next start: {e}"); let _ = std::fs::remove_file(&tmp); }
    }
}

impl crate::watch::Kept for Shared {
    fn parts(&self) -> usize { self.experts.sums.len() }

    fn check(&self, i: usize) -> R<bool> {
        let (layer, id) = (i / (self.experts.sums.len() / self.experts.layers.len()), i % (self.experts.sums.len() / self.experts.layers.len()));
        if self.experts.sums[i].load(Relaxed) == 0 || !self.experts.hold_long(layer, id) { return Ok(false); }
        let wrong = self.experts.repair(layer, id);
        self.experts.release(layer, std::iter::once(id));
        wrong
    }
}

/// What `Shared::keep_use` wrote, for `layers` layers of `experts` experts.
pub fn read_use(path: &Path, layers: usize, experts: usize) -> Option<Vec<f64>> {
    let all: Vec<Vec<f64>> = serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()?;
    (all.len() == layers && all.iter().all(|l| l.len() == experts && l.iter().all(|x| x.is_finite() && *x >= 0.0))).then(|| all.concat())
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

/// Where copies of experts go: a card with a stream for them, `word_sum`, its places by layer and the bytes from one to the next, and a number for the sum.
struct End {
    gpu: Gpu,
    sum: CudaFunction,
    /// by layer: its first place, and the bytes to the next one
    pool: Vec<(u64, usize)>,
    got: CudaSlice<u64>,
}
impl End {
    fn new(gpu: &Gpu, p: &Places) -> R<Self> {
        let gpu = Gpu { stream: gpu.ctx.new_stream()?, ..gpu.clone() };
        Ok(Self { sum: gpu.func("word_sum")?, pool: p.at.iter().enumerate().map(|(li, &at)| (at, p.step(li))).collect(), got: gpu.stream.alloc_zeros(1)?, gpu })
    }
}

/// The layer that guesses gets one place for so many of any other layer. With 2 it guesses as fast as with 1 and leaves a place per layer to the experts of the
/// model; with 8 answers with guesses are 4 to 7% slower.
const DRAFT_SHARE: usize = 2;
/// Places of layer `li` on a card where each of the model's `steps` layers has `n`.
fn places_of(li: usize, steps: usize, n: usize) -> usize { if li < steps { n } else { n.div_ceil(DRAFT_SHARE) } }

/// The kernels that run the experts of a decode step on a card, and their memory there. Each layer has the same number of places: the i-th ones of all layers lie
/// behind each other, so the last ones can go and come back. Those of the layer that guesses are fewer and have a part of the memory of their own.
struct Places {
    /// owns the places
    mem: RefCell<Space>,
    /// memory that neither they nor the engine have (Moe::back)
    free: RefCell<Pieces>,
    /// how many a layer has
    n: Cell<usize>,
    /// address of every layer's first place, and the bytes from one place of a layer to its next
    at: Vec<u64>,
    each: usize,
    /// the layer that guesses, if there is one: its number, where its memory begins, and the bytes of an expert
    draft: Option<(usize, usize, usize)>,
    /// gate and up of the experts on the card, and their output rows by request and rank
    mid: CudaSlice<u16>,
    out: CudaSlice<f32>,
    run: ByKind,
}
/// The kernels for gate and up, and those for down, in the order of KINDS: None where no matrix of that shape can have the type.
struct ByKind([[Option<CudaFunction>; KINDS.len()]; 2]);
impl ByKind {
    fn new(gpu: &Gpu, name: &str) -> Self { Self(["gate_up", "down"].map(|part| KINDS.map(|(kind, _)| gpu.func(&format!("{name}_{part}_{kind}")).ok()))) }
    fn gate_up(&self, l: &LayerAt) -> R<&CudaFunction> { Ok(self.0[0][l.gate.kind()].as_ref().ok_or("no kernel for the gates of these experts")?) }
    fn down(&self, l: &LayerAt) -> R<&CudaFunction> { Ok(self.0[1][l.down.kind()].as_ref().ok_or("no kernel for `down` of these experts")?) }
}
impl Places {
    /// With all the memory of the card but `reserve` bytes. `steps`: how many of `layers` a decode step has; one that guesses may be behind them.
    fn new(gpu: &Gpu, layers: &[LayerAt], steps: usize, c: &Cfg, reserve: usize) -> R<Self> {
        let s = &gpu.stream;
        let (mid, out) = (s.alloc_zeros(CHOICES * c.inter)?, s.alloc_zeros(CHOICES * WIDE)?);
        s.synchronize()?;
        let each = layers[..steps].iter().map(|l| l.each).sum::<usize>();
        let own = (each * c.experts).next_multiple_of(PIECE);
        let draft = layers.get(steps).map(|l| (steps, own, l.each));
        let (free, mem) = (Pieces::new(gpu, gpu.vram_free()?.saturating_sub(reserve))?, Space::new(gpu, own + draft.map_or(0, |d| d.2 * c.experts))?);
        let mut at: Vec<u64> = layers[..steps].iter().scan(mem.at(), |next, l| { let at = *next; *next += l.each as u64; Some(at) }).collect();
        at.extend(draft.map(|d| mem.at() + d.1 as u64));
        let p = Self { n: Cell::new(0), each, at, draft, mid, out, run: ByKind::new(gpu, "moe"), mem: RefCell::new(mem), free: RefCell::new(free) };
        p.n.set(p.fit(p.free.borrow().free()).min(c.experts));
        p.mem.borrow_mut().back(&mut p.free.borrow_mut(), p.parts(p.n.get()))?;
        Ok(p)
    }

    /// Places of layer `li` when a layer of the model has `n`.
    fn of(&self, li: usize, n: usize) -> usize { places_of(li, self.draft.map_or(usize::MAX, |d| d.0), n) }
    /// Bytes from one place of layer `li` to its next.
    fn step(&self, li: usize) -> usize { self.draft.filter(|d| d.0 == li).map_or(self.each, |d| d.2) }
    /// The parts of the memory for `n` places.
    fn parts(&self, n: usize) -> impl Iterator<Item = std::ops::Range<usize>> + Clone + use<> { std::iter::once(0..n * self.each).chain(self.draft.map(|(li, at, each)| at..at + self.of(li, n) * each)) }
    /// The places that so many pieces of memory hold.
    fn fit(&self, pieces: usize) -> usize {
        let take = |n: usize| self.parts(n).map(|p| p.len().div_ceil(PIECE)).sum::<usize>();
        (0..=pieces * PIECE / self.each).rev().find(|&n| take(n) <= pieces).unwrap_or(0)
    }

    /// Run those of layer `li` that `pick` names for the rows `x` of `n` requests, or of any number of them (0).
    fn run(&self, gpu: &Gpu, prof: &Prof, c: &Cfg, layers: &[LayerAt], li: usize, x: &CudaSlice<u16>, pick: &CudaSlice<u32>, n: usize) -> R {
        let l = &layers[li];
        let (pool, each, down_at) = (self.at[li], self.step(li) as i64, (l.gate.bytes() + l.up.bytes()) as i64);
        // shortcut: one shape of launch for every card, the best of a probe on the RTX 3060 and the RTX 3050; time others at load when a card is slow
        let blocks = (c.used * 16, gpu.info.sms * 2);
        // all of them, as if they were on the card
        let (bytes, flops) = (|b: usize| (b * c.used * n) as u64, |p: &Planes| (2 * p.n * p.k * c.used * n) as u64);
        prof.timed(gpu, "moe.gate_up", bytes(l.gate.bytes() + l.up.bytes()), 2 * flops(&l.gate), || launch!(gpu, *self.run.gate_up(l)?, (blocks.0, 1), 256, 0; x, &pool, &each, &self.mid, pick))?;
        prof.timed(gpu, "moe.down", bytes(l.down.bytes()), flops(&l.down), || launch!(gpu, *self.run.down(l)?, (blocks.1, 1), 256, 0; &self.mid, &pool, &each, &down_at, &self.out, pick))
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
    /// the launches of a whole step, by the rows of logits that it has a part in
    step: RefCell<[Option<DecodeGraph>; BATCH_MAX + 1]>,
    rows: FarRows,
}
impl Far {
    /// `layers`: those of the next posts.
    fn launch(&self, c: &Cfg, of: &[LayerAt], layers: std::ops::Range<usize>, mail: u64) -> R<u64> {
        let (g, d, prof) = (&self.gpu, WIDE as i32, Prof::default());
        for li in layers.clone() {
            let layer = li as i32;
            launch!(g, self.take, (1, 1), 256, 0; &mail, &self.seq, &self.pick, &self.x, &d, &layer)?;
            if li == self.places.at.len() { continue; } // the layer that guesses has nothing here, but its posts have numbers
            self.places.run(g, &prof, c, of, li, &self.x, &self.pick, 0)?;
            launch!(g, self.send, (1, 1), 256, 0; &mail, &self.seq, &self.pick, &self.places.out, &d)?;
        }
        Ok(4 * layers.len() as u64)
    }
}

/// The logits of a decode step on two cards: the second one has the last rows of the lm_head, and gets the hidden rows and gives its logits through page-locked
/// memory (HEAD_ROW and HEAD_OUT in ferrix.cu).
struct Head {
    w: W,
    /// the rows of the matrix, and how many of them the first card multiplies
    all: usize,
    first: usize,
    host: HostMem,
    /// on the first card: the number of the last post
    posts: CudaSlice<u32>,
    post: CudaFunction,
    merge: CudaFunction,
    /// on the second card, as in Far
    x: CudaSlice<u16>,
    y: CudaSlice<f32>,
    seq: CudaSlice<u32>,
    take: CudaFunction,
    gemv: CudaFunction,
    /// threads and shared memory of its blocks
    block: (usize, usize),
    send: CudaFunction,
}
impl Head {
    /// The second card's launches for `n` rows.
    fn launch(&self, g: &Gpu, mail: u64, n: usize) -> R<u64> {
        let (blocks, rows, hd, count, host) = (g.info.sms as usize, n as i32, WIDE as i32, (n * self.w.n) as i32, self.host.at());
        let d = QDims { ty: [self.w.dtype.ggml(); 3], n: [self.w.n as i32; 3], end: [blocks as i32; 3], f32: 1, first: 0 };
        let (w, y) = (&self.w.buf, &self.y);
        launch!(g, self.take, (1, 1), 256, 0; &mail, &self.seq, &host, &self.x, &rows, &hd)?;
        launch!(g, self.gemv, (blocks, 1), self.block.0, self.block.1; &self.x, w, w, w, y, y, y, &d, &rows)?;
        launch!(g, self.send, (1, 1), 256, 0; y, &count, &self.seq, &host)?;
        Ok(3)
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
    /// tokens per expert and their total; behind them `loads` times GUESTS sums of copies
    host: HostMem,
    /// owns the guests' places, `each` bytes apart
    _mem: CudaSlice<u8>,
    guests: u64,
    each: usize,
    loads: usize,
    /// a stream for the copies; one for their sums on the card, whose kernels wait for room beside the others and must not hold up the next copies; and one for the
    /// rows that the CPU team waits for
    copy: Gpu,
    check: Gpu,
    aside: Gpu,
    _sums: CudaSlice<u64>,
    sums: u64,
    /// the last launch that read each load of the guests
    read: RefCell<Vec<Option<CudaEvent>>>,
    /// the end of the copies under way, by load of the sums
    sent: RefCell<Vec<Option<CudaEvent>>>,
    /// whose turn it is among the loads, and the guests of the next layer that take theirs from there on
    turn: Cell<usize>,
    /// how many loads the kernels between two layers' experts left time for (`early`)
    fit: Cell<usize>,
    early: RefCell<Option<(usize, Vec<Load>)>>,
    /// for the CPU team: CPU_ROWS hidden rows in fp16, then as many output rows in fp32
    cpu: HostMem,
    /// nanoseconds that the copy of an expert takes
    copy_ns: u64,
    /// most rows of a layer for the CPU team (CPU_ROWS)
    cpu_rows: usize,
    /// what the card's side of a layer takes for each copy, in units of that, by the power of two of the call's tokens: its kernels count too, and overlap with
    /// the copies more or less. Learned from who waits for whom, the card or the CPU team
    share: [Cell<f64>; 16],
    route: CudaFunction,
    get: CudaFunction,
    put: CudaFunction,
    pick: CudaFunction,
    group: CudaFunction,
    fill: CudaFunction,
    sum: CudaFunction,
    merge: CudaFunction,
    of: ByKind,
}

/// What the second card needs to run its experts for rows of a prompt call. They reach it through the host's memory, as those of the CPU team do.
struct FarRows {
    /// FAR_ROWS hidden rows, then as many output rows in fp32, then where the rows of each expert begin
    host: HostMem,
    x: CudaSlice<u16>,
    mid: CudaSlice<u16>,
    out: CudaSlice<f32>,
    off: CudaSlice<i32>,
    /// the lists of moe_rows_gate_up and of moe_rows_down that take the i-th row from and to the i-th place
    list: [CudaSlice<u32>; 2],
    of: ByKind,
    /// how many rows it takes, by the size of the call: more while it is done before the first card, and fewer when that waits (STEER)
    most: [Cell<f64>; 16],
}
impl FarRows {
    fn new(g: &Gpu) -> R<Self> {
        let s = &g.stream;
        let up = |of: fn(u32) -> u32| -> R<CudaSlice<u32>> { Ok(s.clone_htod(&(0..FAR_ROWS as u32).map(of).collect::<Vec<_>>())?) };
        Ok(Self {
            host: HostMem::new(g, FAR_ROWS * WIDE * 6 + 257 * 4)?, x: s.alloc_zeros(FAR_ROWS * WIDE)?, mid: s.alloc_zeros(FAR_ROWS * NARROW)?, out: s.alloc_zeros(FAR_ROWS * WIDE)?, off: s.alloc_zeros(257)?,
            list: [up(|i| i << 3)?, up(|i| i >> 1 << 3 | i & 1)?], of: ByKind::new(g, "moe_rows"),
            most: [const { Cell::new(FAR_ROWS as f64 / 2.0) }; 16],
        })
    }

    /// Run `jobs`, experts of a layer whose first place is at `pool`, for the rows that lie in `host`; the event is their end. The rows of the experts lie one behind
    /// the other by the number of the expert, n[i] of expert i.
    fn run(&self, g: &Gpu, l: &LayerAt, (pool, each): (u64, usize), jobs: &[(usize, u16)], n: &[i32]) -> R<CudaEvent> {
        let (s, rows) = (&g.stream, jobs.iter().map(|j| n[j.0] as usize).sum::<usize>());
        // SAFETY: the card does not read this before the copy below, and nothing else uses it
        let off = unsafe { std::slice::from_raw_parts_mut((self.host.at() as *mut u8).add(FAR_ROWS * WIDE * 6) as *mut i32, 257) };
        let mut at = 0;
        for id in 0..256 {
            off[id] = at;
            if jobs.iter().any(|j| j.0 == id) { at += n[id]; }
        }
        off[256] = at;
        let (j, d) = (Jobs::new(jobs, n, TILE), Jobs::new(jobs, n, 2 * TILE));
        let (each, none, down_at, y) = (each as i64, 0i64, (l.gate.bytes() + l.up.bytes()) as i64, RowsOut { of: [self.out.device_ptr(s).0; USED_MAX / 2] });
        // SAFETY: the rows are there, and nobody writes to them or reads the output rows before the event
        unsafe {
            result::memcpy_htod_async(self.off.device_ptr(s).0, off, s.cu_stream())?;
            result::memcpy_htod_async(self.x.device_ptr(s).0, std::slice::from_raw_parts(self.host.at() as *const u16, rows * WIDE), s.cu_stream())?;
        }
        launch!(g, *self.of.gate_up(l)?, (j.tiles as usize * 4, 1), 256, 0; &self.x, &pool, &each, &none, &none, &self.mid, &self.list[0], &self.off, &j)?;
        launch!(g, *self.of.down(l)?, (d.tiles as usize * 4, 1), 256, 0; &self.mid, &pool, &each, &none, &none, &down_at, &y, &self.list[1], &self.off, &d)?;
        // SAFETY: as above
        unsafe { result::memcpy_dtoh_async(std::slice::from_raw_parts_mut(self.back() as *mut f32, rows * WIDE), self.out.device_ptr(s).0, s.cu_stream())?; }
        Ok(s.record_event(None)?)
    }

    /// Where the output rows are.
    fn back(&self) -> u64 { self.host.at() + (FAR_ROWS * WIDE * 2) as u64 }
}

impl Rows {
    /// The place among the loads of the `i`-th one from now on.
    fn load(&self, i: usize) -> usize { (self.turn.get() + i) % self.loads }
    /// Slot and address of the `i`-th guest from now on.
    fn guest(&self, i: usize) -> (u16, u64) { let p = self.load(i / GUESTS) * GUESTS + i % GUESTS; (GUEST | p as u16, self.guests + (p * self.each) as u64) }
}

/// An expert to copy to the card for a prompt: number, slot, address there.
type Load = (usize, u16, u64);

/// The experts of the layers of one card.
pub struct Moe {
    gpu: Gpu,
    pub cfg: Cfg,
    /// layers of a decode step; one more may be there, which drafts
    steps: usize,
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
    head: Option<Head>,
    far: Option<Far>,
    /// for expert-test: the second card gets no part of a step
    pub absent: Cell<bool>,
    /// for expert-test: most places of a layer that may be used (`seat`)
    limit: Cell<usize>,
    rows: Option<Rows>,
    cpus: Vec<usize>,
    /// behind the threads that use it
    mail: HostMem,
}

impl Moe {
    /// Read the experts of `layers` into RAM, which has to have `aside` bytes left for others. `kept`: the file with the use of the experts in the runs before this one, and in this one.
    pub fn load(gpu: &Gpu, st: &Weights, cfg: Cfg, hidden: usize, layers: std::ops::Range<usize>, drafts: bool, kept: Option<PathBuf>, aside: usize) -> R<Self> {
        if hidden != WIDE || cfg.inter != NARROW || cfg.used == 0 || cfg.used > USED_MAX || cfg.experts > 256 { return Err(format!("unsupported experts for the current kernels: {cfg:?}").into()); }
        let (t0, s, cpus, math) = (Instant::now(), &gpu.stream, team_cpus(), Math::best());
        let mut table = s.alloc_zeros::<u32>(1 << 16)?; // as bits: some of them are NaN, which no read-back check finds equal
        let f = gpu.func("moe_silu")?;
        launch!(gpu, f, (256, 1), 256, 0; &mut table)?;
        let silu = gpu.read_verified("silu table", &table)?.into_iter().map(f32::from_bits).collect();
        let steps = layers.len();
        let experts = Experts::load(gpu, st, &cfg, layers.start..layers.end + usize::from(drafts), &cpus, aside)?;
        let frames = experts.mem.len() / experts.layers.iter().map(|l| l.each).sum::<usize>();
        eprintln!("ferrix: {} of the {} experts of each of {} layers in {} MiB of RAM, {}; {} CPU threads run those that are not on the card ({math:?})", frames, cfg.experts, experts.layers.len(), experts.mem.len() >> 20,
            if frames < cfg.experts { "the others are read from the file when they are needed".into() } else { format!("read in {:.1} s", t0.elapsed().as_secs_f64()) }, cpus.len());
        let mut places = HostMem::raw(gpu, experts.layers.len() * cfg.experts * 4)?;
        places.words(experts.layers.len() * cfg.experts).fill(f32::from_bits(u32::MAX)); // -1: none is on the card
        let n = experts.layers.len();
        let long = kept.as_ref().and_then(|p| read_use(p, n, cfg.experts)).unwrap_or_else(|| vec![0.0; n * cfg.experts]);
        let shared = Arc::new(Shared {
            long: Mutex::new(long), kept: Mutex::new(kept), experts, math, silu, job: UnsafeCell::new(Job { layer: 0, tasks: Vec::with_capacity(CHOICES) }), mid: UnsafeCell::new(vec![0; CHOICES * cfg.inter]),
            epoch: Line::default(), gate_next: Line::default(), down_next: Line::default(), down_done: Line::default(), ready: std::array::from_fn(|_| Line::default()), idle: Line::default(), asleep: Line::default(),
            awake: AtomicBool::new(false), stop: AtomicBool::new(false), places, held: Mutex::new(Vec::new()), near: AtomicUsize::new(0), steps, wishes: Mutex::new(Vec::new()), hush: AtomicBool::new(false),
            picks: AtomicU64::new(0), misses: AtomicU64::new(0), copies: AtomicU64::new(0), work: AtomicU64::new(0),
            rows: Mutex::new((0, Vec::new())), rows_put: AtomicU32::new(0), rows_done: AtomicU32::new(0), task_ns: AtomicU64::new(0),
        });
        let mail = HostMem::new(gpu, (OUTS + CHOICES * WIDE) * 4)?;
        Ok(Self { gpu: gpu.clone(), cfg, steps, hidden: hidden as i32, route: gpu.func("gemv_f32")?, route_rows: gpu.func("gemm_f32")?, post: gpu.func("moe_post")?, merge: gpu.func("moe_merge")?,
            z: s.alloc_zeros(BATCH_MAX * (cfg.experts + 1))?, pick: s.alloc_zeros(PICK_WORDS)?, seq: s.alloc_zeros(1)?, shared, leader: None, mover: None, readers: Vec::new(), pool: None, second: None, head: None, far: None, absent: Cell::new(false), limit: Cell::new(usize::MAX), rows: None, cpus, mail })
    }

    /// The second card `g` is to multiply the last rows of the lm_head in decode steps. `w`: the matrix on this one, which keeps it for prompts.
    pub(super) fn share_head(&mut self, st: &Weights, w: &W, g: &Gpu) -> R {
        // shortcut: shares by the nominal speeds of the memories, and an eighth less there for the way through the host; time both at load if two cards differ
        // in something else
        let (here, there) = (self.gpu.info.peak_bw_gbs, g.info.peak_bw_gbs * 0.875);
        let (first, rows) = ((w.n as f64 * here / (here + there)) as usize / 16 * 16, w.k / 256);
        let (gemv, block) = match w.dtype {
            Dtype::Q8_0 => { let v = Q8_KERNELS.iter().find(|v| v.0 == rows).ok_or("no kernel for the lm_head")?; (g.func(&format!("q8_gemv_k{rows}"))?, (32 * v.1, 0)) }
            _ => { let v = QT_KERNELS.iter().find(|v| v.0 == rows).ok_or("no kernel for the lm_head")?; let smem = qt_smem(v.0, v.1, false); (g.func_smem(&format!("qt_gemv_k{rows}"), smem)?, (32 * v.1, smem)) }
        };
        let (s, own, row) = (&g.stream, &self.gpu, w.dtype.bytes(w.k));
        self.head = Some(Head {
            host: HostMem::new(own, (32 + BATCH_MAX * WIDE / 2 + BATCH_MAX * (w.n - first)) * 4)?, posts: own.stream.alloc_zeros(1)?, post: own.func("head_post")?, merge: own.func("head_merge")?,
            w: { g.ctx.bind_to_thread()?; W::load(g, HEAD, w.dtype, &st.bytes(HEAD).ok_or("the file has no lm_head")?[first * row..], (w.n - first, w.k), true, false)? }, all: w.n, first,
            x: s.alloc_zeros(BATCH_MAX * WIDE)?, y: s.alloc_zeros(BATCH_MAX * (w.n - first))?, seq: s.alloc_zeros(1)?, take: g.func("head_take")?, gemv, block, send: g.func("head_send")?,
        });
        s.synchronize()?;
        Ok(self.gpu.ctx.bind_to_thread()?)
    }

    /// The rows of the lm_head that this card multiplies in a decode step, if the second one has the others.
    pub fn first_rows(&self) -> Option<usize> { self.head.as_ref().map(|h| h.first) }

    /// For expert-test: the second card's launches for `n` rows, without a step.
    pub fn far_head(&self, n: usize) -> R {
        let (Some(f), Some(h)) = (&self.far, &self.head) else { return Err("the lm_head is on one card".into()) };
        f.gpu.ctx.bind_to_thread()?;
        h.launch(&f.gpu, self.mail.at(), n)?;
        Ok(self.gpu.ctx.bind_to_thread()?)
    }

    /// Give the second card the `n` normed rows `x` of a step for its part of the logits.
    pub fn post_head(&self, prof: &Prof, x: &CudaSlice<u16>, n: usize) -> R {
        let h = self.head.as_ref().ok_or("the lm_head is on one card")?;
        let (rows, host) = (n as i32, h.host.at());
        prof.timed(&self.gpu, "head.post", (n * WIDE * 2) as u64, 0, || launch!(self.gpu, h.post, (1, 1), 256, 0; x, &rows, &self.hidden, &h.posts, &host))
    }

    /// Wait for that part and put it into y[n][vocab].
    pub fn merge_head(&self, prof: &Prof, y: &CudaSlice<f32>, n: usize) -> R {
        let h = self.head.as_ref().ok_or("the lm_head is on one card")?;
        let (rows, first, all, host, mail) = (n as i32, h.first as i32, h.all as i32, h.host.at(), self.mail.at());
        prof.timed(&self.gpu, "head.merge", (n * h.w.n * 4) as u64, 0, || launch!(self.gpu, h.merge, (self.gpu.info.sms, 1), 256, 0; &mail, &h.posts, &host, y, &rows, &first, &all))
    }

    /// Take what prompt calls of up to `tmax` tokens need, and the rest of the card but `reserve` bytes for experts, and start the team. Once, before the first launch.
    /// `kv_token`: bytes of the KV cache for a token.
    pub fn open(&mut self, tmax: usize, reserve: usize, kv_token: usize) -> R {
        let (gpu, s, layers) = (&self.gpu, &self.gpu.stream, &self.shared.experts.layers);
        {
            let (each, picks) = (layers.iter().map(|l| l.each).max().unwrap_or(0), tmax * USED_MAX);
            // shortcut: experts that are read from the file do not come early; when such prompts matter, let `early` hold their frames
            let loads = if self.shared.experts.disk.is_some() { 2 } else { LOADS };
            let (mem, sums) = (s.alloc_zeros::<u8>(loads * GUESTS * each)?, s.alloc_zeros::<u64>(loads * GUESTS)?);
            let (guests, sums_at) = (mem.device_ptr(s).0, sums.device_ptr(s).0);
            self.rows = Some(Rows {
                z: s.alloc_zeros(tmax * (self.cfg.experts + 1))?, id: s.alloc_zeros(picks)?, p: s.alloc_zeros(tmax * (USED_MAX + 1))?, cnt: s.alloc_zeros(256)?, off: s.alloc_zeros(257)?, next: s.alloc_zeros(256)?,
                list: s.alloc_zeros(picks)?, host: HostMem::new(gpu, ROWS_SUMS * 4 + loads * GUESTS * 8)?, guests, _mem: mem, each, loads, copy: Gpu { stream: gpu.ctx.new_stream()?, ..gpu.clone() }, check: Gpu { stream: gpu.ctx.new_stream()?, ..gpu.clone() }, aside: Gpu { stream: gpu.ctx.new_stream()?, ..gpu.clone() },
                sums: sums_at, _sums: sums, read: RefCell::new((0..loads).map(|_| None).collect()), sent: RefCell::new((0..loads).map(|_| None).collect()), turn: Cell::new(0), fit: Cell::new(1), early: RefCell::new(None), cpu: HostMem::new(gpu, CPU_ROWS * WIDE * 6)?, copy_ns: 0, cpu_rows: CPU_ROWS_FAST, share: std::array::from_fn(|_| Cell::new(1.0)), get: gpu.func("moe_get_rows")?, put: gpu.func("moe_put_rows")?, route: gpu.func("gemm_f32")?, pick: gpu.func("moe_pick_rows")?, group: gpu.func("moe_group")?, fill: gpu.func("moe_list")?,
                sum: gpu.func("word_sum")?, merge: gpu.func("moe_merge_rows")?, of: ByKind::new(gpu, "moe_rows"),
            });
            s.synchronize()?;
        }
        let c = &self.cfg;
        let pool = Places::new(gpu, layers, self.steps, c, reserve)?;
        let far = match &self.second {
            Some(g) => {
                g.ctx.bind_to_thread()?;
                let s = &g.stream;
                let (x, pick, seq) = (s.alloc_zeros(BATCH_MAX * WIDE)?, s.alloc_zeros(PICK_WORDS)?, s.alloc_zeros(1)?);
                let rows = FarRows::new(g)?;
                let places = Places::new(g, layers, self.steps, c, reserve)?;
                places.n.set(places.n.get().min(c.experts - pool.n.get()));
                Some(Far { places, x, pick, seq, take: g.func("moe_take")?, send: g.func("moe_send")?, step: Default::default(), rows, gpu: g.clone() })
            }
            None => None,
        };
        let there = far.as_ref().map_or(0, |f| f.places.n.get());
        self.shared.near.store(pool.n.get(), Relaxed);
        *self.shared.held.lock().unwrap() = (0..layers.len()).map(|li| Seats::new(c.experts, pool.of(li, pool.n.get()) + pool.of(li, there))).collect();
        eprintln!("ferrix: places for {} of the {} experts of each layer on the {}{}; a long text takes {} MiB of them for every 1,024 tokens", pool.n.get(), c.experts, gpu.info.name, far.as_ref().map_or(String::new(), |f| format!(" and {there} on the {}", f.gpu.info.name)), (kv_token << 10) >> 20);
        // SAFETY of Send: the threads are joined before the mail and the places go (Drop)
        let (moves, todo) = mpsc::channel();
        let (back, done) = mpsc::channel();
        let mut ends = vec![End::new(gpu, &pool)?];
        if let Some(f) = &far { ends.push(End::new(&f.gpu, &f.places)?); }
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
            self.send(w, 0, (&loads, true), 0, true)?;
            self.arrive(w, 0, (&loads, true), 0)?;
            self.shared.experts.release(0, ids.into_iter());
            let (ns, bytes) = (t0.elapsed().as_nanos() as u64 / loads.len() as u64, self.shared.experts.layers[0].each);
            let w = self.rows.as_mut().unwrap();
            (w.copy_ns, w.cpu_rows) = (ns, if (bytes as f64) < SLOW_LINK * ns as f64 && self.shared.experts.disk.is_none() { CPU_ROWS } else { CPU_ROWS_FAST });
        }
        Ok(())
    }

    /// Wait until nothing runs on the card and no copy to one is under way. None begins before the next launch.
    fn quiet(&self) -> R {
        self.gpu.stream.synchronize()?;
        if let Some(w) = &self.rows { w.copy.stream.synchronize()?; w.check.stream.synchronize()?; }
        self.shared.hush.store(true, Release);
        while self.shared.hush.load(Acquire) { self.wake(); std::thread::yield_now(); }
        Ok(())
    }

    /// Use at most `places` of the places of each layer, all of them empty now. For tests. Returns the number that there are.
    pub fn seat(&self, places: usize) -> R<usize> {
        self.quiet()?;
        self.limit.set(places);
        self.empty();
        Ok(self.all_places())
    }

    /// Places of a layer on both cards.
    fn all_places(&self) -> usize { self.pool.as_ref().map_or(0, |p| p.n.get()) + self.far.as_ref().map_or(0, |f| f.places.n.get()) }

    fn empty(&self) {
        let c = &self.cfg;
        for l in 0..self.shared.experts.layers.len() { for id in 0..c.experts { self.shared.place(l, id, c).store(-1, SeqCst); } }
        for (li, s) in self.shared.held.lock().unwrap().iter_mut().enumerate() {
            let all = [self.pool.as_ref(), self.far.as_ref().map(|f| &f.places)].into_iter().flatten().map(|p| p.of(li, p.n.get())).sum::<usize>();
            *s = Seats::new(c.experts, all.min(self.limit.get()));
        }
    }

    /// Put the experts on the cards, and into RAM if not all are there, that the texts before this run and the tokens since the load (Engine::warm) used most.
    pub fn recall(&self) -> R {
        let (c, sh, p, w) = (&self.cfg, &self.shared, self.pool()?, self.rows.as_ref().ok_or("the experts are not open for prompts")?);
        let mut long = sh.long.lock().unwrap().clone();
        for (s, long) in sh.held.lock().unwrap().iter_mut().zip(long.chunks_mut(c.experts)) { for (l, n) in long.iter_mut().zip(&mut s.new) { *l += std::mem::take(n) as f64; } }
        self.quiet()?;
        self.empty();
        for (li, long) in long.chunks(c.experts).enumerate() {
            let mut order: Vec<usize> = (0..c.experts).collect();
            order.sort_by(|&a, &b| long[b].total_cmp(&long[a]));
            let (near, all) = {
                let s = &mut sh.held.lock().unwrap()[li];
                s.recall(long, c.used);
                for (i, &id) in order.iter().take(s.held.len()).enumerate() { (s.held[i], s.busy[i]) = (Some(id), true); }
                (sh.near(li).min(s.held.len()), s.held.len())
            };
            for (i, ids) in order[..near].chunks(GUESTS).enumerate() {
                sh.fetch(li, c, &order[i * GUESTS..], ids.len(), true);
                let loads: Vec<Load> = ids.iter().enumerate().map(|(j, &id)| (id, (i * GUESTS + j) as u16, p.at[li] + ((i * GUESTS + j) * p.step(li)) as u64)).collect();
                self.send(w, li, (&loads, false), 0, true)?;
                self.arrive(w, li, (&loads, false), 0)?;
                sh.experts.release(li, ids.iter().copied());
            }
            for (place, &id) in order.iter().enumerate().take(all).skip(near) {
                sh.fetch(li, c, &order[place..], 1, true);
                sh.wishes.lock().unwrap().push(Move { layer: li, id, place, after: self.mail.word(0), loser: None });
                self.wake();
            }
            // the next ones in RAM
            if let Some(d) = &sh.experts.disk {
                let n = d.frames.lock().unwrap()[li].len().min(c.experts - all);
                sh.fetch(li, c, &order[all..], n, true);
                sh.experts.release(li, order[all..all + n].iter().copied());
            }
        }
        while sh.held.lock().unwrap().iter().any(|s| s.busy.contains(&true)) { self.wake(); std::thread::sleep(Duration::from_millis(1)); }
        Ok(())
    }

    /// For expert-test: the texts from here on are all that `recall` knows of, and the file stays as it is.
    pub fn forget_use(&self) {
        *self.shared.kept.lock().unwrap() = None;
        self.shared.note(&self.cfg);
        self.shared.long.lock().unwrap().fill(0.0);
    }

    /// What a watch looks after (watch.rs).
    pub fn kept(&self) -> Arc<dyn crate::watch::Kept> { self.shared.clone() }

    /// For expert-test: change a bit of the expert that layer `layer` uses most of those in RAM. Its number.
    pub fn flip(&self, layer: usize) -> usize {
        let used = self.shared.held.lock().unwrap()[layer].used.clone();
        let mut order: Vec<usize> = (0..self.cfg.experts).collect();
        order.sort_by(|&a, &b| used[b].total_cmp(&used[a]));
        let ex = &self.shared.experts;
        let Some(id) = order.into_iter().find(|&id| ex.hold(layer, id)) else { return 0 };
        // SAFETY: a word of the expert, which is in RAM: nothing else runs in the test
        unsafe { AtomicU32::from_ptr((ex.bytes(layer, id).as_ptr() as *mut u32).add(id)) }.fetch_xor(1 << 17, Relaxed);
        ex.release(layer, std::iter::once(id));
        id
    }

    /// For expert-test: count the texts up to here among those that `recall` knows of.
    pub fn note(&self) { self.shared.note(&self.cfg); }

    fn pool(&self) -> R<&Places> { Ok(self.pool.as_ref().ok_or("the experts are not open")?) }

    /// Bytes that the first card has for experts and for what `back` gives away.
    pub fn memory(&self) -> usize { self.pool.as_ref().map_or(0, |p| p.free.borrow().all() * PIECE) }

    /// Have memory for `parts` of `to`: free memory, or that of the places of experts in the least use.
    pub fn back(&self, to: &mut Space, parts: &[std::ops::Range<usize>]) -> R {
        let (p, lacks) = (self.pool()?, to.lacks(parts.iter().cloned()));
        let free = p.free.borrow().free();
        if lacks > free {
            let has = p.mem.borrow().has() + free;
            if lacks > has { return Err("the memory of the card is full".into()); }
            self.resize(p.fit(has - lacks))?;
        }
        to.back(&mut p.free.borrow_mut(), parts.iter().cloned())
    }

    /// Take back what `of` has beside `parts`. `fill` gives it to the experts.
    pub fn keep(&self, of: &mut Space, parts: &[std::ops::Range<usize>]) -> R {
        self.gpu.stream.synchronize()?;
        of.keep(&mut self.pool()?.free.borrow_mut(), parts.iter().cloned())
    }

    /// The experts get the memory that nobody has.
    pub fn fill(&self) -> R {
        let p = self.pool()?;
        let n = p.fit(p.mem.borrow().has() + p.free.borrow().free());
        if n > p.n.get() { self.resize(n)?; }
        Ok(())
    }

    /// `n` places for each layer on the first card. When there are fewer than before, the experts in the least use lose theirs.
    fn resize(&self, n: usize) -> R {
        let (p, c, sh) = (self.pool()?, &self.cfg, &self.shared);
        let (n, had, there) = (n.min(c.experts - self.far.as_ref().map_or(0, |f| f.places.n.get())), p.n.get(), sh.near.load(Relaxed));
        if n == had { return Ok(()); }
        self.quiet()?;
        if n > had { p.mem.borrow_mut().back(&mut p.free.borrow_mut(), p.parts(n))?; }
        if self.limit.get() < self.all_places() {
            p.n.set(n);
            sh.near.store(n, Relaxed);
            self.empty();
        } else {
            let mut held = sh.held.lock().unwrap();
            if n < had { self.close_ranks(p, &mut held, n, there)?; }
            for (li, s) in held.iter_mut().enumerate() {
                let [n, had] = [n, had].map(|n| p.of(li, n));
                s.held.splice(n.min(had)..had, std::iter::repeat_n(None, n.saturating_sub(had)));
                s.busy.splice(n.min(had)..had, std::iter::repeat_n(false, n.saturating_sub(had)));
            }
            p.n.set(n);
            sh.near.store(n, Relaxed);
        }
        if n < had { p.mem.borrow_mut().keep(&mut p.free.borrow_mut(), p.parts(n))?; }
        Ok(())
    }

    /// Empty the places from `n` on of the first `had` of each layer: the experts in the least use lose theirs, and others move into those.
    fn close_ranks(&self, p: &Places, held: &mut [Seats], n: usize, had: usize) -> R {
        let (g, c, sh, w) = (&self.gpu, &self.cfg, &self.shared, self.rows.as_ref().ok_or("the experts are not open for prompts")?);
        let mut moved = Vec::new();
        for (li, s) in held.iter_mut().enumerate() {
            let [n, had] = [n, had].map(|n| p.of(li, n));
            let mut order: Vec<usize> = (0..had).collect();
            order.sort_by(|&a, &b| s.held[a].map_or(-1.0, |h| s.used[h]).total_cmp(&s.held[b].map_or(-1.0, |h| s.used[h])));
            let lose = &order[..had - n];
            for &l in lose { if let Some(id) = s.held[l].take() { sh.place(li, id, c).store(-1, SeqCst); } }
            let mut to = lose.iter().copied().filter(|&l| l < n);
            for from in n..had {
                let Some(id) = s.held[from].take() else { continue };
                moved.push((li, id, from, to.next().ok_or("no place to move an expert to")?));
            }
        }
        let sums = g.stream.alloc_zeros::<u64>(moved.len().max(1))?;
        for (i, &(li, id, from, to)) in moved.iter().enumerate() {
            sh.place(li, id, c).store(-1, SeqCst);
            let (at, bytes, sum) = (p.at[li], sh.experts.layers[li].each, sums.device_ptr(&g.stream).0 + i as u64 * 8);
            let (to, words) = (at + (to * p.step(li)) as u64, (bytes / 4) as i64);
            // SAFETY: two places of the layer that no launch and no copy uses (`quiet`)
            unsafe { result::memcpy_dtod_async(to, at + (from * p.step(li)) as u64, bytes, g.stream.cu_stream())?; }
            launch!(g, w.sum, (32, 1), 256, 0; &to, &words, &sum)?;
        }
        // a copy on the card can flip a bit too: that expert comes from RAM again when somebody wants it
        for (&(li, id, _, to), sum) in moved.iter().zip(g.read_verified("moved experts", &sums)?) {
            if sum != sh.experts.sums[li * c.experts + id].load(Relaxed) { continue; }
            held[li].held[to] = Some(id);
            sh.place(li, id, c).store(to as i32, SeqCst);
        }
        Ok(())
    }

    /// The file types of the experts of a layer.
    pub fn kind(&self, r: &Route) -> [i32; 3] { let l = &self.shared.experts.layers[r.layer as usize]; [&l.gate, &l.up, &l.down].map(|p| p.ty.ggml()) }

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

    /// `wake` before the launches of a whole decode step with `rows` rows of logits, which the second card gets its part of here.
    pub fn step(&self, rows: usize) -> R {
        self.wake();
        let Some(f) = self.far.as_ref().filter(|_| !self.absent.get()) else { return Ok(()) };
        f.gpu.ctx.bind_to_thread()?;
        let head = self.head.as_ref().filter(|_| rows > 0);
        let step = &mut f.step.borrow_mut()[if head.is_some() { rows } else { 0 }];
        if step.is_none() {
            let (layers, mail) = (&self.shared.experts.layers, self.mail.at());
            *step = Some(DecodeGraph::fixed(&f.gpu.stream, || Ok(f.launch(&self.cfg, layers, 0..self.steps, mail)? + head.map_or(Ok(0), |h| h.launch(&f.gpu, mail, rows))?))?);
        }
        step.as_mut().unwrap().replay()?;
        Ok(self.gpu.ctx.bind_to_thread()?)
    }

    /// `step` for one layer alone.
    pub fn step_layer(&self, li: usize) -> R {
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
        let last = [self.mail.word(0), self.head.as_ref().map_or(0, |h| h.host.word(0))];
        for (seq, last) in [Some(&f.seq), self.head.as_ref().map(|h| &h.seq)].into_iter().zip(&last) {
            // SAFETY: the card is idle, and `last` lives until the copy is over
            if let Some(seq) = seq { unsafe { result::memcpy_htod_async(seq.device_ptr(&f.gpu.stream).0, std::slice::from_ref(last), f.gpu.stream.cu_stream())?; } }
        }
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
        let early = w.early.take().filter(|e| e.0 == layer).map_or(Vec::new(), |e| e.1);
        let came = early.len().div_ceil(GUESTS);
        let there = (0..came).take_while(|&i| w.sent.borrow()[w.load(i)].as_ref().is_none_or(|e| e.is_complete())).count();
        // one more next time if all of them are there
        if came > 0 { w.fit.set((there + usize::from(there == came)).clamp(1, w.loads - 1)); }
        let share = &w.share[t.ilog2().min(15) as usize];
        let learn = |more: bool| share.set((share.get() * if more { STEER } else { 1.0 / STEER }).clamp(0.125, 8.0));
        // the share alone keeps the CPU from taking more
        let mut held_back = false;
        let (mut here, mut guests, mut stay): (Vec<(usize, u16)>, Vec<Load>, Vec<Load>) = Default::default();
        let mut cpu = Jobs { n: 0, tiles: 0, job: [OneJob::default(); 256] };
        // number and place of the experts that the second card runs, and whether only its limit keeps it from more
        let mut apart: Vec<(usize, u16)> = Vec::new();
        let mut far_full = false;
        // whether an expert that loses its place here to one of `stay` has tokens in this call: then its copy waits for the kernels
        let mut read_here = false;
        let far = self.far.as_ref().filter(|_| t < FAR_CALL);
        {
            let seats = &mut self.shared.held.lock().unwrap()[layer];
            seats.count_rows(&n, t);
            let mut away = Vec::new();
            for id in (0..c.experts).filter(|&id| n[id] > 0) {
                let p = self.shared.place(layer, id, c).load(SeqCst);
                if (0..FAR).contains(&p) { here.push((id, p as u16)); } else if !early.iter().any(|e| e.0 == id) { away.push(id); }
            }
            let near = self.shared.near(layer).min(seats.held.len());
            // by use: none of them takes the place of one that got it here
            let by_use = |ids: &mut Vec<usize>, used: &[f64]| ids.sort_by(|&a, &b| used[b].total_cmp(&used[a]));
            by_use(&mut away, &seats.used);
            // The second card runs what it has, those with the fewest tokens first: for them a copy to this card takes the longest. The others come here if they
            // are in more use than one that is here, or as guests.
            if let Some(f) = far {
                let mut left = f.rows.most[t.ilog2().min(15) as usize].get() as i32;
                let mut theirs: Vec<(usize, i32)> = away.iter().map(|&id| (id, self.shared.place(layer, id, c).load(SeqCst))).filter(|t| t.1 >= FAR).collect();
                theirs.sort_by_key(|t| n[t.0]);
                for (id, p) in theirs {
                    left -= n[id];
                    far_full = left < 0;
                    if far_full { break; }
                    // no copy takes this place meanwhile
                    seats.busy[near + (p - FAR) as usize] = true;
                    apart.push((id, (p - FAR) as u16));
                }
                apart.sort_unstable();
                away.retain(|&id| !apart.iter().any(|a| a.0 == id));
            }
            // Free places are filled. Of the others the CPU takes those with the fewest tokens, as many as it can while the rest are copied: a copy takes as long
            // as about two tokens there, whether the expert then keeps a place or not. Those that are not in RAM yet are read meanwhile.
            let free = seats.held[..near].iter().filter(|h| h.is_none()).count();
            let (mut rest, late): (Vec<usize>, Vec<usize>) = away.split_off(free.min(away.len())).into_iter().partition(|&id| ex.has(layer, id));
            rest.sort_by_key(|&id| std::cmp::Reverse(n[id]));
            let one = (w.copy_ns as f64 * share.get()) as u64;
            let (spare, mut left, mut busy) = (ex.spare(), ((came - there) * GUESTS + away.len() + rest.len() + late.len()) as u64 * one, 0);
            while let Some(&id) = rest.last() {
                busy += n[id] as u64 * self.shared.task_ns.load(Relaxed).max(1);
                left -= one;
                held_back = busy > left;
                if held_back || cpu.tiles + n[id] > w.cpu_rows as i32 || cpu.n as usize >= spare || !ex.hold(layer, id) { break; }
                cpu.job[cpu.n as usize] = OneJob { id: id as u16, slot: 0, first: cpu.tiles };
                (cpu.n, cpu.tiles) = (cpu.n + 1, cpu.tiles + n[id]);
                rest.pop();
            }
            away.extend(rest.into_iter().chain(late));
            by_use(&mut away, &seats.used);
            // where the second card helps, those that came early keep a place there too
            let came_early = early.iter().map(|e| e.0).filter(|&id| far.is_some() && n[id] > 0 && self.shared.place(layer, id, c).load(SeqCst) < 0);
            for (id, runs) in cpu.job[..cpu.n as usize].iter().map(|j| j.id as usize).chain(came_early).map(|id| (id, true)).chain(away.into_iter().map(|id| (id, false))) {
                if !runs {
                    if let Some((p, loser)) = seats.place_near(id, near) {
                        read_here |= loser.is_some_and(|l| n[l] > 0);
                        for id in loser.into_iter().chain([id]) { self.shared.place(layer, id, c).store(-1, SeqCst); }
                        stay.push((id, p as u16, at + (p * pool.step(layer)) as u64));
                        continue;
                    }
                    guests.push((id, 0, 0));
                }
                if self.far.is_none() || !ex.hold_long(layer, id) { continue; }
                // no decode step is under way, so no launch reads the places of the second card
                let Some((place, loser)) = seats.place_for(id, near..) else { ex.release(layer, std::iter::once(id)); continue };
                if let Some(loser) = loser { self.shared.place(layer, loser, c).store(-1, SeqCst); }
                self.shared.wishes.lock().unwrap().push(Move { layer, id, place, after: self.mail.word(0), loser });
            }
        }
        // first those that are in RAM
        guests.sort_by_cached_key(|g| (!ex.has(layer, g.0), std::cmp::Reverse(n[g.0])));
        stay.sort_by_cached_key(|s| !ex.has(layer, s.0));
        for (i, g) in guests.iter_mut().enumerate() { (g.1, g.2) = w.guest(came * GUESTS + i); }
        let (get, put) = (w.cpu.at(), w.cpu.at() + (CPU_ROWS * WIDE * 2) as u64);
        let rows = if cpu.n == 0 { None } else {
            launch!(w.aside, w.get, (cpu.tiles, 1), 256, 0; xn, &w.list, &w.off, &get, &cpu)?;
            Some(w.aside.stream.record_event(None)?)
        };
        let theirs = match far {
            Some(f) if !apart.is_empty() => {
                let (j, to) = (Jobs::new(&apart, &n, 1), f.rows.host.at());
                launch!(w.aside, w.get, (j.tiles, 1), 256, 0; xn, &w.list, &w.off, &to, &j)?;
                Some((f, j, w.aside.stream.record_event(None)?))
            }
            _ => None,
        };
        let run = |jobs: &[(usize, u16)]| -> R {
            if jobs.is_empty() { return Ok(()); }
            let (j, d) = (Jobs::new(jobs, &n, TILE), Jobs::new(jobs, &n, 2 * TILE));
            let (each, guest, down_at) = (pool.step(layer) as i64, w.each as i64, (l.gate.bytes() + l.up.bytes()) as i64);
            let (picks, bytes) = (jobs.iter().map(|j| n[j.0] as u64).sum::<u64>(), |b: usize, j: &Jobs| b as u64 * j.tiles as u64);
            prof.timed(g, "moe.rows_gate_up", bytes(l.gate.bytes() + l.up.bytes(), &j), picks * (4 * NARROW * WIDE) as u64, || launch!(g, *w.of.gate_up(l)?, (j.tiles as usize * 4, 1), 256, 0; xn, &at, &each, &w.guests, &guest, &mid, &w.list, &w.off, &j))?;
            prof.timed(g, "moe.rows_down", bytes(l.down.bytes(), &d), picks * (2 * NARROW * WIDE) as u64, || launch!(g, *w.of.down(l)?, (d.tiles as usize * 4, 1), 256, 0; &mid, &at, &each, &w.guests, &guest, &down_at, &out, &w.list, &w.off, &d))
        };
        // The guests, with an equal part of the experts that are on the card behind each load of them: so the card has work while the next load comes, and the
        // places of the last one are soon free again. Then those that take a place, whose expert was needed until then.
        let loads: Vec<(&[Load], bool)> = early.chunks(GUESTS).chain(guests.chunks(GUESTS)).map(|c| (c, true)).chain(stay.chunks(GUESTS).map(|c| (c, false))).collect();
        let parts = (came + guests.len().div_ceil(GUESTS)).max(1);
        let each = here.iter().map(|h| n[h.0] as usize).sum::<usize>().div_ceil(parts).max(1);
        let mut part = vec![Vec::new(); parts];
        let mut sum = 0;
        for &h in &here { part[sum / each].push(h); sum += n[h.0] as usize; }
        // begin the copies of load `i`; those that are not in RAM are read in this order, and without `wait` it may be too soon
        let ids: Vec<usize> = loads.iter().flat_map(|l| l.0).map(|l| l.0).collect();
        let send = |i: usize, wait: bool| -> R<bool> {
            let there = self.shared.fetch(layer, c, &ids[loads[..i].iter().map(|l| l.0.len()).sum()..], loads[i].0.len(), wait);
            if there { self.send(w, layer, loads[i], w.load(i), read_here)?; }
            Ok(there)
        };
        let mut sent = came;
        if !guests.is_empty() && send(sent, false)? { sent += 1; }
        run(&part[0])?;
        let theirs = match theirs {
            Some((f, j, there)) => {
                there.synchronize()?;
                f.gpu.ctx.bind_to_thread()?;
                let end = f.rows.run(&f.gpu, l, (f.places.at[layer], f.places.each), &apart, &n);
                g.ctx.bind_to_thread()?;
                Some((f, j, end?))
            }
            None => None,
        };
        if let Some(e) = &rows {
            e.synchronize()?;
            let tasks = cpu.job[..cpu.n as usize].iter().flat_map(|j| (0..n[j.id as usize]).map(move |i| (j.id as usize, (j.first + i) as usize)))
                // SAFETY of the pointers: inside w.cpu, which lives until the team has answered (below)
                .map(|(id, i)| Task { id, x: (get as usize + i * WIDE * 2) as *const u16, out: (put as usize + i * WIDE * 4) as *mut f32 }).collect();
            *self.shared.rows.lock().unwrap() = (layer, tasks);
            self.shared.rows_put.fetch_add(1, Release);
            self.wake();
        }
        if sent == 0 && !loads.is_empty() { send(0, true)?; sent = 1; }
        for i in 0..loads.len() {
            if sent == i + 1 && sent < loads.len() && send(sent, false)? { sent += 1; }
            self.arrive(w, layer, loads[i], w.load(i))?;
            ex.release(layer, loads[i].0.iter().map(|l| l.0));
            // one that came early may have no token, or have got a place meanwhile
            run(&loads[i].0.iter().filter(|l| n[l.0] > 0 && !here.iter().any(|h| h.0 == l.0)).map(|l| (l.0, l.1)).collect::<Vec<_>>())?;
            if loads[i].1 { w.read.borrow_mut()[w.load(i)] = Some(g.stream.record_event(None)?); }
            if let Some(p) = part.get(i + 1) { run(p)?; }
            if sent == i + 1 && sent < loads.len() { send(sent, true)?; sent += 1; }
        }
        w.turn.set(w.load(loads.len()));
        self.shared.copies.fetch_add(ids.len() as u64, Relaxed);
        if rows.is_none() && held_back { learn(true); }
        if rows.is_some() {
            let end = g.stream.record_event(None)?;
            while self.shared.rows_done.load(Acquire) != self.shared.rows_put.load(Relaxed) { std::hint::spin_loop(); }
            if end.is_complete() { learn(false); } else if held_back { learn(true); }
            ex.release(layer, cpu.job[..cpu.n as usize].iter().map(|j| j.id as usize));
            prof.timed(g, "moe.put_rows", (cpu.tiles as usize * WIDE * 4) as u64, 0, || launch!(g, w.put, (cpu.tiles, 1), 256, 0; &put, &out, &w.list, &w.off, &cpu))?;
        }
        if let Some((f, j, end)) = theirs {
            let (own, early) = (g.stream.record_event(None)?, end.is_complete());
            end.synchronize()?;
            let most = &f.rows.most[t.ilog2().min(15) as usize];
            let steer = match own.is_complete() { true if !early => 1.0 / STEER, false if early && far_full => STEER, _ => 1.0 };
            most.set((most.get() * steer).clamp(FAR_LEAST, FAR_ROWS as f64));
            g.ctx.bind_to_thread()?;
            let (near, from) = (self.shared.near(layer), f.rows.back());
            let seats = &mut self.shared.held.lock().unwrap()[layer];
            for a in &apart { seats.busy[near + a.1 as usize] = false; }
            prof.timed(g, "moe.put_rows", (j.tiles as usize * WIDE * 4) as u64, 0, || launch!(g, w.put, (j.tiles, 1), 256, 0; &from, &out, &w.list, &w.off, &j))?;
        }
        let (hd, used) = (self.hidden, c.used as i32);
        prof.timed(g, "moe.merge_rows", (self.hidden * used * 4) as u64 * t as u64, 0, || launch!(g, w.merge, (t, 1), 256, 0; y, &hd, &used, &w.p, &out))?;
        self.early(w, layer + 1, t, early.len() + guests.len())
    }

    /// Begin the copies of experts that the call's `t` tokens will probably pick in `layer`, while the card runs the kernels in front of them. `most`: as many as
    /// the layer before had to copy.
    fn early(&self, w: &Rows, layer: usize, t: usize, most: usize) -> R {
        if w.loads == 2 || layer >= self.steps { return Ok(()); }
        let mut ids = self.shared.held.lock().unwrap()[layer].likely(t, 0..self.shared.near.load(Relaxed).min(self.limit.get()));
        ids.retain(|&id| self.shared.place(layer, id, &self.cfg).load(SeqCst) < 0);
        ids.truncate(most.min(w.fit.get() * GUESTS));
        let loads: Vec<Load> = ids.into_iter().enumerate().map(|(i, id)| { let (slot, at) = w.guest(i); (id, slot, at) }).collect();
        for (i, l) in loads.chunks(GUESTS).enumerate() { self.send(w, layer, (l, true), w.load(i), true)?; }
        *w.early.borrow_mut() = Some((layer, loads));
        Ok(())
    }

    /// Begin the copies of `loads` on their own stream, once nothing on the card reads what they overwrite, and then sum up each on the card. `turn`: their load.
    /// `read`: for those that are not guests, whether a kernel that is launched may read their places: guests come behind them on the stream and would wait too.
    fn send(&self, w: &Rows, layer: usize, (loads, guests): (&[Load], bool), turn: usize, read: bool) -> R {
        let s = &w.copy.stream;
        if guests {
            if let Some(e) = &w.read.borrow()[turn] { s.wait(e)?; }
        } else if read {
            s.wait(&self.gpu.stream.record_event(None)?)?;
        }
        let (sums, words) = (w.sums + (turn * GUESTS * 8) as u64, (self.shared.experts.layers[layer].each / 4) as i64);
        // SAFETY: the kernels that read these places are over (above), others are launched after `arrive`; the source is never written; `sums` and its copy on
        // the host have a number for each guest, and the host reads those of a load in `arrive` only
        unsafe {
            for l in loads { result::memcpy_htod_async(l.2, self.shared.experts.bytes(layer, l.0), s.cu_stream())?; }
            let c = &w.check.stream;
            c.wait(&s.record_event(None)?)?;
            result::memset_d8_async(sums, 0, loads.len() * 8, c.cu_stream())?;
            for (i, l) in loads.iter().enumerate() {
                let to = sums + i as u64 * 8;
                launch!(w.check, w.sum, (32, 1), 256, 0; &l.2, &words, &to)?;
            }
            let to = std::slice::from_raw_parts_mut((w.host.at() as *mut u64).add(ROWS_SUMS / 2 + turn * GUESTS), loads.len());
            result::memcpy_dtoh_async(to, sums, c.cu_stream())?;
        }
        w.sent.borrow_mut()[turn] = Some(w.check.stream.record_event(None)?);
        Ok(())
    }

    /// Wait for the copies that `send` began and check them: this path can flip a bit (issue #64). Those that keep their place are on the card from now on.
    fn arrive(&self, w: &Rows, layer: usize, (loads, guests): (&[Load], bool), turn: usize) -> R {
        for attempt in 1.. {
            if let Some(e) = w.sent.borrow_mut()[turn].take() { e.synchronize()?; }
            let sum = |i: usize| { let at = ROWS_SUMS + (turn * GUESTS + i) * 2; u64::from(w.host.word(at)) | u64::from(w.host.word(at + 1)) << 32 };
            let bad: Vec<usize> = (0..loads.len()).filter(|&i| sum(i) != self.shared.experts.sums[layer * self.cfg.experts + loads[i].0].load(Relaxed)).map(|i| loads[i].0).collect();
            if bad.is_empty() { break; }
            eprintln!("ferrix: experts {bad:?} of layer {layer} arrived wrong on the card (try {attempt} of {})", crate::gpu::UPLOAD_TRIES);
            if attempt == crate::gpu::UPLOAD_TRIES { return Err(format!("experts of layer {layer} arrive wrong on the card").into()); }
            for &id in &bad { self.shared.experts.repair(layer, id)?; }
            self.send(w, layer, (loads, guests), turn, true)?;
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
