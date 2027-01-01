// Ferrix CUDA kernels. How they work together: docs/ARCHITECTURE.md.
// Activations are fp16 [T, dim] row-major. All math is fp32 (tensor cores: fp16 products, fp32 totals); results are rounded to fp16
// at the same points the HF reference rounds (so errors stay comparable).
// Compiled by build.rs to a cubin per native arch plus compute_60 PTX (JIT fallback). No fast-math.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

typedef __half half;
#define FD __device__ __forceinline__

FD float h2f(half x) { return __half2float(x); }
FD half f2h(float x) { return __float2half_rn(x); }  // round to nearest even
FD float rh(float x) { return h2f(f2h(x)); }         // as if stored and read again
FD float silu(float x) { return x / (1.f + expf(-x)); }
// Weight matrices and activations are fp16 in memory: the tensor cores of GeForce cards multiply fp16 at twice the bf16 rate, and fp16 keeps 11
// significant bits where bf16 keeps 8. A bf16 weight converts exactly from 2^-17 up; the few smaller ones (0.06%) become the nearest multiple of 2^-24.
// The KV cache stores V as V / KV_V so that sums of P V stay in range. V is clamped to KV_VMAX, the largest value whose 16 products with P * 16 (at
// most 16 each) cannot pass 65504, the fp16 maximum.
#define KV_V 16.f
#define KV_VMAX 4094.f

FD float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
FD float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// sh must hold 32 floats
FD float block_sum(float v, float* sh) {
    v = warp_sum(v);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    return warp_sum(l < nw ? sh[l] : 0.f);
}
FD float block_max(float v, float* sh) {
    v = warp_max(v);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    return warp_max(l < nw ? sh[l] : -INFINITY);
}

extern "C" {

// RMSNorm, zero-centered weight: y = x * rsqrt(mean(x^2)+eps) * (1+w). One block per row.
__global__ void rmsnorm(const half* x, long xs, half* y, long ys, const float* w, int D, float eps) {
    __shared__ float sh[32];
    const half* xr = x + (size_t)blockIdx.x * xs;
    half* yr = y + (size_t)blockIdx.x * ys;
    float s = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { float v = h2f(xr[i]); s += v * v; }
    s = block_sum(s, sh);
    float inv = 1.f / sqrtf(s / (float)D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) yr[i] = f2h(h2f(xr[i]) * inv * (1.f + w[i]));
}

FD void rope_pair(half* p, int i, int pos, const float* inv_freq, int rot) {
    float ang = (float)pos * inv_freq[i];
    float c = cosf(ang), s = sinf(ang);
    float a = h2f(p[i]), bb = h2f(p[i + rot / 2]);
    p[i] = f2h(a * c - bb * s);
    p[i + rot / 2] = f2h(bb * c + a * s);
}

// Partial RoPE in place on x [T, heads, 256]; rotates the first `rot` dims as (i, i+rot/2) pairs.
__global__ void rope(half* x, int heads, int pos0, const float* inv_freq, int rot) {
    int r = blockIdx.x, t = r / heads, i = threadIdx.x;
    if (i >= rot / 2) return;
    rope_pair(x + (size_t)r * 256, i, pos0 + t, inv_freq, rot);
}

// `rope` where a token has three positions, `at` [T][3]: in time, row and column. Pair i turns with the one that its place in a group of three says; the pairs behind
// the last whole groups turn with time. Three equal positions give the bits of `rope`.
__global__ void rope_at(half* x, int heads, const int* at, const float* inv_freq, int rot, int rows, int cols) {
    int r = blockIdx.x, t = r / heads, i = threadIdx.x;
    if (i >= rot / 2) return;
    rope_pair(x + (size_t)r * 256, i, at[t * 3 + (i % 3 == 1 && i < 3 * rows ? 1 : i % 3 == 2 && i < 3 * cols ? 2 : 0)], inv_freq, rot);
}

FD void kv_put(const half* k, const half* v, half* kc, half* vc, int t, int h, int pos, int maxlen, int kvheads) {
    for (int d = threadIdx.x; d < 256; d += blockDim.x) {
        size_t dst = ((size_t)h * maxlen + pos) * 256 + d;
        size_t src = ((size_t)t * kvheads + h) * 256 + d;
        kc[dst] = __float2half_rn(h2f(k[src]));
        vc[dst] = __float2half_rn(fminf(fmaxf(h2f(v[src]), -KV_VMAX), KV_VMAX) * (1.f / KV_V));
    }
}

// Append K,V [T, kvheads, 256] to the fp16 cache [kvheads, maxlen, 256]. grid (T, kvheads)
__global__ void kv_store(const half* k, const half* v, half* kc, half* vc, int pos0, int maxlen, int kvheads) {
    int t = blockIdx.x, h = blockIdx.y;
    kv_put(k, v, kc, vc, t, h, pos0 + t, maxlen, kvheads);
}

// Causal attention, one block (256 threads) per (token, head). Scores live in dynamic smem [pos0+T] floats.
// The scores in smem cap the context it can serve; past DEC_SPLIT_KEYS (model.rs) attn_fa and the split-KV pair take over on sm_80+.
// Row `t` of q and out, head `h`, over the first `L` keys of kc and vc.
FD void attn_row(const half* q, const half* kc, const half* vc, half* out, int t, int h, int L, int maxlen, int heads, int kvheads, float scale, float* sm) {
    __shared__ float red[32];
    __shared__ float qs[256];
    int kvh = h / (heads / kvheads);
    qs[threadIdx.x] = h2f(q[((size_t)t * heads + h) * 256 + threadIdx.x]);
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const half* K = kc + (size_t)kvh * maxlen * 256;
    const half* V = vc + (size_t)kvh * maxlen * 256;
    for (int j = warp; j < L; j += 8) {
        uint4 u = ((const uint4*)(K + (size_t)j * 256))[lane];
        const half* e = (const half*)&u;
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) s += qs[lane * 8 + i] * h2f(e[i]);
        s = warp_sum(s);
        if (lane == 0) sm[j] = s * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int j = threadIdx.x; j < L; j += 256) m = fmaxf(m, sm[j]);
    m = block_max(m, red);
    float sum = 0.f;
    for (int j = threadIdx.x; j < L; j += 256) { float e = expf(sm[j] - m); sm[j] = e; sum += e; }
    sum = block_sum(sum, red);
    __syncthreads();
    float acc = 0.f;
    for (int j = 0; j < L; j++) acc += sm[j] * h2f(V[(size_t)j * 256 + threadIdx.x]);
    out[((size_t)t * heads + h) * 256 + threadIdx.x] = f2h(acc / sum * KV_V);
}
__global__ void attn(const half* q, const half* kc, const half* vc, half* out, int pos0, int maxlen,
                     int heads, int kvheads, float scale) {
    extern __shared__ float sm[];
    int t = blockIdx.x, h = blockIdx.y;
    attn_row(q, kc, vc, out, t, h, pos0 + t + 1, maxlen, heads, kvheads, scale, sm);
}

// Split-KV decode attention for one query token (#31). Grid (splits, groups of 4 query heads), block 256 = 8 warps. The 4 query heads of
// a group share each K/V row load, and `per` groups in a row share a KV head; each warp keeps an online softmax (m, l, acc) per head for its keys
// (lane = 8 dims). The block merges its 8 warps in fixed order; attn_dec_merge combines the splits in fixed order. Partials are fp32:
// part[(group * splits + split) * 4 + head_in_group] = { m, l, acc[256] } with stride DEC_PART.
#define DEC_PART 258
#define QSA_KEEP 512  // groups of four tokens that a token of Qwen4 attends to, next to the last tokens that are no whole group yet
FD void dec_key(uint4 ku, uint4 vu, const float (&qf)[4][8], float (&m)[4], float (&l)[4], float (&acc)[4][8], float scale) {
    const half* ke = (const half*)&ku;
    const half* ve = (const half*)&vu;
    float kf[8], vf[8];
#pragma unroll
    for (int i = 0; i < 8; i++) { kf[i] = h2f(ke[i]); vf[i] = h2f(ve[i]); }
#pragma unroll
    for (int hh = 0; hh < 4; hh++) {
        float d = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) d += qf[hh][i] * kf[i];
        float sc = warp_sum(d) * scale;
        float mn = fmaxf(m[hh], sc);
        float alpha = expf(m[hh] - mn);  // 0 on the first key
        float p = expf(sc - mn);
        l[hh] = l[hh] * alpha + p;
#pragma unroll
        for (int i = 0; i < 8; i++) acc[hh][i] = acc[hh][i] * alpha + p * vf[i];
        m[hh] = mn;
    }
}
// Split `s` of `splits` for query head group `g`: q and part are those of one query token. PICK: the L keys are the groups of four in `list` and then the
// tokens from `whole` on (Qwen4), or without a list the first L.
extern "C++" template <bool PICK> FD void dec_split(const half* q, const half* kc, const half* vc, float* part, int s, int g, int L, int maxlen, int splits, float scale, int per,
                                                    const int* list = nullptr, int whole = 0) {
    __shared__ float sm_m[8][4], sm_l[8][4];
    __shared__ __align__(16) float sm_acc[8][4][256];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int chunk = (L + splits - 1) / splits;
    int j0 = s * chunk, j1 = min(L, j0 + chunk);
    const half* K = kc + (size_t)(g / per) * maxlen * 256;
    const half* V = vc + (size_t)(g / per) * maxlen * 256;
    auto at = [&](int j) -> size_t {
        if constexpr (PICK) if (list) j = j < 4 * QSA_KEEP ? list[j >> 2] * 4 + (j & 3) : j - 4 * QSA_KEEP + whole;
        return (size_t)j * 256;
    };
    float qf[4][8], m[4], l[4], acc[4][8];
#pragma unroll
    for (int hh = 0; hh < 4; hh++) {
        uint4 qu = ((const uint4*)(q + (size_t)(g * 4 + hh) * 256))[lane];
        const half* qe = (const half*)&qu;
#pragma unroll
        for (int i = 0; i < 8; i++) qf[hh][i] = h2f(qe[i]);
        m[hh] = -INFINITY; l[hh] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) acc[hh][i] = 0.f;
    }
    int j = j0 + warp;
    for (; j + 24 < j1; j += 32) {  // four keys in flight per warp
        uint4 ku[4], vu[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const size_t a = at(j + 8 * u);
            ku[u] = ((const uint4*)(K + a))[lane];
            vu[u] = ((const uint4*)(V + a))[lane];
        }
#pragma unroll
        for (int u = 0; u < 4; u++) dec_key(ku[u], vu[u], qf, m, l, acc, scale);
    }
    for (; j < j1; j += 8) { const size_t a = at(j); dec_key(((const uint4*)(K + a))[lane], ((const uint4*)(V + a))[lane], qf, m, l, acc, scale); }
    if (lane == 0) {
#pragma unroll
        for (int hh = 0; hh < 4; hh++) { sm_m[warp][hh] = m[hh]; sm_l[warp][hh] = l[hh]; }
    }
#pragma unroll
    for (int hh = 0; hh < 4; hh++)
#pragma unroll
        for (int i = 0; i < 8; i++) sm_acc[warp][hh][lane * 8 + i] = acc[hh][i];
    __syncthreads();
    int d = tid;
#pragma unroll
    for (int hh = 0; hh < 4; hh++) {
        float* p = part + ((size_t)(g * splits + s) * 4 + hh) * DEC_PART;
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < 8; w++) M = fmaxf(M, sm_m[w][hh]);
        if (M == -INFINITY) {  // empty split: no keys in any warp
            if (d == 0) { p[0] = -INFINITY; p[1] = 0.f; }
            p[2 + d] = 0.f;
            continue;
        }
        float Lsum = 0.f, O = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) {
            float e = expf(sm_m[w][hh] - M);
            Lsum += sm_l[w][hh] * e;
            O += sm_acc[w][hh][d] * e;
        }
        if (d == 0) { p[0] = M; p[1] = Lsum; }
        p[2 + d] = O;
    }
}
__global__ void __launch_bounds__(256) attn_dec_part(const half* q, const half* kc, const half* vc, float* part, int L, int maxlen,
                                                    int splits, float scale, int per) {
    dec_split<false>(q, kc, vc, part, blockIdx.x, blockIdx.y, L, maxlen, splits, scale, per);
}
// out[head][d] = KV_V * sum_s acc_s e^(m_s - M) / sum_s l_s e^(m_s - M). Grid (heads), block 256 (one thread per dim).
FD void dec_merge_head(const float* part, half* out, int h, int splits) {
    int g = h / 4, hh = h % 4, d = threadIdx.x;
    float M = -INFINITY;
    for (int s = 0; s < splits; s++) M = fmaxf(M, part[((size_t)(g * splits + s) * 4 + hh) * DEC_PART]);
    float Lsum = 0.f, O = 0.f;
    for (int s = 0; s < splits; s++) {
        const float* p = part + ((size_t)(g * splits + s) * 4 + hh) * DEC_PART;
        float e = expf(p[0] - M);  // exp(-inf) = 0 for empty splits
        Lsum += p[1] * e;
        O += p[2 + d] * e;
    }
    out[(size_t)h * 256 + d] = f2h(O / Lsum * KV_V);
}
__global__ void __launch_bounds__(256) attn_dec_merge(const float* part, half* out, int splits) {
    dec_merge_head(part, out, blockIdx.x, splits);
}

// out = a * sigmoid(gate) in fp16, the input of o_proj; gate is the 2nd 256 of each 512 chunk of the q_proj output [T, heads, 512].
__global__ void sigmoid_gate(const half* a, const half* qg, half* out, int heads) {
    size_t t = blockIdx.x;
    for (int i = threadIdx.x; i < heads * 256; i += blockDim.x) {
        int h = i >> 8, d = i & 255;
        float g = h2f(qg[(t * heads + h) * 512 + 256 + d]);
        out[t * heads * 256 + i] = f2h(h2f(a[t * heads * 256 + i]) / (1.f + expf(-g)));
    }
}

// act = silu(gate) * up in fp16, the input of down_proj
__global__ void swiglu(const half* g, const half* u, half* o, long n) {
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) o[i] = f2h(silu(h2f(g[i])) * h2f(u[i]));
}

// Weights arrive in bf16 and are converted to fp16 once, in place, when the model loads.
__global__ void to_half(__nv_bfloat16* w, long n) {
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) ((half*)w)[i] = f2h(__bfloat162float(w[i]));
}

// Bits of value j of a 256-value ggml block; `type` is ggml's number (Dtype::ggml, weights.rs).
//   Q6_K (14): low 4 bits [128], high 2 bits [64], int8 scale[16], fp16 d
//   Q4_K (12), Q5_K (13), 8 rows of 32: fp16 d, fp16 dmin, 6-bit scale and min of each row [12], Q5_K only: bit 4 [32], low 4 bits [128]
FD int ggml_bits(const uint8_t* b, int j, int type) {
    const int row = j / 32, col = j % 32;
    if (type == 14) return ((b[j / 128 * 64 + j % 64] >> (row & 2 ? 4 : 0)) & 15) | ((b[128 + j / 128 * 32 + col] >> (2 * (row & 3))) & 3) << 4;
    const int q = (b[(type == 13 ? 48 : 16) + row / 2 * 32 + col] >> (row & 1 ? 4 : 0)) & 15;
    return type == 13 ? q | ((b[16 + col] >> row) & 1) << 4 : q;
}
// Value i of a tensor in a ggml block format. Every block has an even size, so its fp16 fields are aligned. The scales of Q4_K and Q5_K are exact in
// fp32, so q * d - m rounds once.
FD float ggml_value(const uint8_t* src, long i, int type) {
    if (type == 8) {  // Q8_0, 32 values: fp16 d, int8 q[32]
        const uint8_t* b = src + i / 32 * 34;
        return h2f(*(const half*)b) * (int8_t)b[2 + i % 32];
    }
    const uint8_t* b = src + i / 256 * (type == 14 ? 210 : type == 13 ? 176 : 144);
    const int j = (int)(i & 255), row = j / 32, r = row & 3, q = ggml_bits(b, j, type);
    if (type == 14) return h2f(*(const half*)(b + 208)) * (int8_t)b[192 + j / 16] * (q - 32);
    const uint8_t* s = b + 4;
    const int sc = row < 4 ? s[r] & 63 : (s[8 + r] & 15) | ((s[r] >> 2) & 48);
    const int mn = row < 4 ? s[4 + r] & 63 : (s[8 + r] >> 4) | ((s[4 + r] >> 2) & 48);
    return h2f(*(const half*)b) * sc * q - h2f(*(const half*)(b + 2)) * mn;
}
// Quantized weights to fp16, once, when a GGUF model loads.
__global__ void unpack(const uint8_t* src, half* dst, long n, int type) {
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) dst[i] = f2h(ggml_value(src, i, type));
}
// A Q8_0 matrix [N, K] (N a multiple of 16, K of 256) is stored in the order in which the tensor cores take it, with the bytes of the file:
//   q [N / 16][K / 64][2][32][16]  lane l has row l / 4 (+ 8 in the second half) of 16 rows, and of 64 columns 8 c to 8 c + 7 and 32 + 8 c to 39 + 8 c, c = l % 4
//   d [N / 16][K / 128][8][2][4]   the fp16 scales of four blocks of 32 columns, of row r and then of row r + 8
// A byte is the weight + 128. Taken as an fp16 it is the subnormal byte * 2^-24, exact, so tensor cores can multiply it.
// Where a row's weights 8 i to 8 i + 7 are, in units of 8 bytes, and the scale of its columns 32 b to 32 b + 31, in fp16 values after the N * K weights:
FD size_t q8_at(size_t row, int K, int i) { return (((row / 16 * (K / 64) + i / 8) * 2 + row % 16 / 8) * 32 + row % 8 * 4 + i % 4) * 2 + i / 4 % 2; }
FD size_t q8_scale_at(size_t row, int K, int b) { return ((row / 16 * (K / 128) + b / 4) * 8 + row % 8) * 8 + row % 16 / 8 * 4 + b % 4; }
// Lanes of unit u of a row of S blocks: 32, or fewer in the last one when S is no multiple of 8. Its two halves are that far apart in the plane `nib` of QMat.
FD int q_lanes(int S, int u) { return S % 8 == 0 ? 32 : min(32, (S - u * 8) * 4); }
// A quantized matrix of N rows and S * 256 columns from the order of the file to the one that the decode kernels read: Q8_0 as above, Q4_K, Q5_K and Q6_K
// in planes (see QMat). Once, at load.
__global__ void to_planes(const uint8_t* src, char* dst, int N, int S, int type) {
    if (type == 8) {
        const int K = S * 256, per = K / 32;
        const size_t n = (size_t)N * per;
        for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
            const uint8_t* b = src + i * 34;
            ((uint16_t*)(dst + (size_t)N * K))[q8_scale_at(i / per, K, i % per)] = *(const uint16_t*)b;
            for (int c = 0; c < 4; c++) {
                uint2 v;
                for (int e = 0; e < 8; e++) ((uint8_t*)&v)[e] = b[2 + c * 8 + e] ^ 0x80;
                ((uint2*)dst)[q8_at(i / per, K, (int)(i % per) * 4 + c)] = v;
            }
        }
        return;
    }
    const size_t blocks = (size_t)N * S;
    char* hi = dst + blocks * 128;
    char* hdr = hi + blocks * (type == 13 ? 32 : type == 14 ? 64 : 0);
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < blocks; i += (size_t)gridDim.x * blockDim.x) {
        const uint8_t* b = src + i * (type == 14 ? 210 : type == 13 ? 176 : 144);
        for (int r = 0; r < 4; r++) {  // the four lanes that share this block
            const size_t at = i / S * S * 4 + i % S / 8 * 32 + i % S % 8 * 4 + r;
            uint nib[2][4] = {}, h[4] = {};
            for (int j = 0; j < 64; j++) {
                const int q = ggml_bits(b, r * 64 + j, type), g = j / 16, e = j % 16;
                nib[g & 1][e / 4] |= (uint)(q & 15) << (8 * (e % 4) + (g & 2) * 2);
                if (type == 13) h[g & 1] |= (uint)(q >> 4) << (8 * (e % 4) + (g & 2) * 2 + e / 4);
                if (type == 14) h[(g & 1) * 2 + g / 2] |= (uint)(q >> 4) << (8 * (e % 4) + 2 * (e / 4));
            }
            const size_t n = i / S * S * 8 + i % S / 8 * 64 + i % S % 8 * 4 + r;
            for (int k = 0; k < 2; k++) ((uint4*)dst)[n + k * q_lanes(S, (int)(i % S / 8))] = make_uint4(nib[k][0], nib[k][1], nib[k][2], nib[k][3]);
            if (type == 13) ((uint2*)hi)[at] = make_uint2(h[0], h[1]);
            if (type == 14) {
                ((uint4*)hi)[at] = make_uint4(h[0], h[1], h[2], h[3]);
                for (int k = 0; k < 4; k++) hdr[at * 4 + k] = b[192 + r * 4 + k];
            }
        }
        if (type == 14) ((uint16_t*)(hdr + blocks * 16))[i] = *(const uint16_t*)(b + 208);
        else for (int k = 0; k < 16; k++) hdr[i * 16 + k] = b[k];
    }
}

// dst[t][j] = src[t * ld + off + j], j < cols: splits the merged in_a | in_b output into its two matrices (exact copy)
extern "C" __global__ void split_cols(const half* src, half* dst, int T, int ld, int off, int cols) {
    long n = (long)T * cols;
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        long t = i / cols;
        int j = (int)(i - t * cols);
        dst[i] = src[t * ld + off + j];
    }
}

// Y[M,N] = X[M,K] * W[N,K]^T. 64x64 tile, BK=16, 256 threads, 4x4 outputs per thread. K % 16 == 0.
#define BM 64
#define BN 64
#define BK 16
__global__ void gemm(const half* X, const half* W, half* Y, int M, int N, int K) {
    __shared__ float As[BK][BM + 4];
    __shared__ float Bs[BK][BN + 4];
    int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    int lr = threadIdx.x >> 2, lk = (threadIdx.x & 3) * 4;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
    for (int k0 = 0; k0 < K; k0 += BK) {
        int m = m0 + lr, n = n0 + lr;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            As[lk + i][lr] = (m < M) ? h2f(X[(size_t)m * K + k0 + lk + i]) : 0.f;
            Bs[lk + i][lr] = (n < N) ? h2f(W[(size_t)n * K + k0 + lk + i]) : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk++) {
            float a[4], bv[4];
#pragma unroll
            for (int i = 0; i < 4; i++) { a[i] = As[kk][ty + 16 * i]; bv[i] = Bs[kk][tx + 16 * i]; }
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += a[i] * bv[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int m = m0 + ty + 16 * i, n = n0 + tx + 16 * j;
            if (m < M && n < N) Y[(size_t)m * N + n] = f2h(acc[i][j]);
        }
}

// Tensor-core helpers, sm_80+. Kernels that use them have an empty body on older archs (and in the compute_60 PTX): the host dispatches to `gemm`
// and `attn` there.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
FD uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
FD void cp_async16(uint32_t dst, const void* src, bool pred) {
    int sz = pred ? 16 : 0;  // src-size 0 => zero fill
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
// L2 evict_first policy for weights: each weight byte is read once per GEMM, so it should not push the activations out of L2.
FD uint64_t ef_policy() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
    return p;
}
FD void cp_async16_ef(uint32_t dst, const void* src, bool pred, uint64_t pol) {
    int sz = pred ? 16 : 0;  // src-size 0 => zero fill
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(dst), "l"(src), "r"(sz), "l"(pol));
}
FD void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
FD void cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }
extern "C++" template <int N> FD void cp_wait_n() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }  // NST-2 groups may stay in flight (issue #55)
FD void ldmatrix_x4_t(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
FD void ldmatrix_x4(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
// fp16 in, fp16 out, nothing accumulated: c = the sums of 16 products
FD void mma16816h(uint32_t* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};\n"
                 : "=r"(c[0]), "=r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0), "r"(0));
}
// c += the sums of 16 products
FD void mma16816h_add(uint32_t* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// c = d + the sums of 16 products, in fp32
FD void mma16816s(float* c, const uint32_t* a, const uint2 b, const float* d) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y),
                   "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}
FD void add_half4(float* s, const uint32_t* c) {
    __half2 u = *(const __half2*)&c[0], v = *(const __half2*)&c[1];
    s[0] += __low2float(u); s[1] += __high2float(u); s[2] += __low2float(v); s[3] += __high2float(v);
}
#define LOG2E 1.44269504088896341f
FD float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
#endif

// Flash-style causal attention for prefill, sm_80+ (empty stub elsewhere: dispatch on tc_capable). head_dim 256, 4 query heads per KV head.
// Block = 32 positions of 4 query heads of one KV head: 8 warps, each 16 positions of one head with Q in registers, so 4 heads share every
// K and V load. Grid (ceil(T / 32), groups of 4 query heads); `per` groups in a row have the same KV head. Keys come in tiles of 32 at absolute positions, in order.
// S = Q K^T and O += P V run on tensor cores in fp16, twice their bf16 rate on GeForce cards. Each mma sums 16 products from zero and that sum is
// added to an fp32 total, so fp16 never holds a longer sum; S, the softmax statistics and O are fp32. The factors are powers of two (exact) and keep
// every sum in range: Q * scale (1/16, the score scale), V / KV_V (as cached), P * 16.
// Shared memory: 3 pairs of a K and a V tile, filled by cp.async, one barrier per tile. Dynamic smem: 3 * 2 * 32 * 264 * 2 = 101376 bytes
// (FA_SMEM, model.rs; needs the opt-in attribute set by the host).
#define FA_ROWS 32
#define FA_BK 32
#define FA_LD 264
// PICK: row t attends to the groups of four keys whose bits are set in `picks` [T][stride], a byte per key tile (qsa_mask). A tile that no row of the block picked
// adds nothing to a sum, so it is not read. A bit for each picked tile stands in the columns behind the 256 that a row of a tile has.
// HD: values per head. ALL: every row attends to all T keys, and a block has 128 rows of one head, which has a K and a V of its own; the first OD values of a
// head go to `out` (vis_attn).
extern "C++" template <bool PICK, int HD = 256, bool ALL = false, int OD = HD> FD void attn_fa_t(const half* q, const half* kc, const half* vc, half* out, int pos0,
                                                    int maxlen, int T, int heads, float scale, int per, const uint8_t* picks = nullptr, int stride = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char smraw[];
    half* sm = (half*)smraw;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    constexpr int LD = HD + 8, TILE = FA_BK * LD;
    int kvh = ALL ? blockIdx.y : blockIdx.y / per, h = ALL ? blockIdx.y : blockIdx.y * 4 + (warp & 3);
    int q0 = blockIdx.x * (ALL ? 128 : FA_ROWS), t0 = q0 + (ALL ? warp : warp >> 2) * 16;
    int L = pos0 + T;
    int nkt = (ALL ? L - 1 : pos0 + min(q0 + FA_ROWS, T) - 1) / FA_BK + 1;  // key tiles the block's last row sees
    auto load_pair = [&](int jt, int i) {  // i: how many tiles came before it
        half* dst = sm + 2 * (i % 3) * TILE;
        for (int c = tid; c < FA_BK * (HD / 8); c += 256) {
            int r = c / (HD / 8), ch = c % (HD / 8), j = jt * FA_BK + r;
            bool ok = j < L;
            size_t src = ((size_t)kvh * maxlen + (ok ? j : 0)) * HD + ch * 8;
            cp_async16(smem_u32(&dst[r * LD + ch * 8]), kc + src, ok);
            cp_async16(smem_u32(&dst[TILE + r * LD + ch * 8]), vc + src, ok);
        }
    };
    auto used = [&](int w) -> uint32_t& { return *(uint32_t*)(sm + (w >> 2) * FA_LD + 256 + (w & 3) * 2); };
    if constexpr (PICK) {
        // All threads look, each at some rows for four tiles: a few that read row after row would keep the others waiting. Of 4,096 keys nearly every tile has
        // one that somebody picked, so nobody looks there.
        const bool look = nkt > 4096 / FA_BK;
        for (int w = tid; w * 32 < nkt; w += 256) used(w) = look ? 0u : ~0u;
        __syncthreads();
        for (int i = tid; look && i < FA_ROWS * ((nkt + 3) / 4); i += 256) {
            const int row = q0 + i % FA_ROWS, jt = i / FA_ROWS * 4;
            if (row >= T) continue;
            const uint32_t p = *(const uint32_t*)(picks + (size_t)row * stride + jt);
            uint32_t u = 0;
#pragma unroll
            for (int k = 0; k < 4; k++) if (p >> (k * 8) & 255u) u |= 1u << ((jt + k) & 31);
            if (u & ~*(volatile uint32_t*)&used(jt >> 5)) atomicOr(&used(jt >> 5), u);
        }
        __syncthreads();
    }
    auto next = [&](int jt) {  // the first tile from jt on that has a picked key
        if constexpr (PICK)
            for (; jt < nkt; jt = (jt | 31) + 1) if (const uint32_t u = used(jt >> 5) >> (jt & 31)) return jt + __ffs(u) - 1;
        return jt;
    };
    int jt = next(0);
    load_pair(jt, 0);
    cp_commit();
    // the warp's 16 query rows as mma A fragments (rows g and g + 8); rows past T are zero
    uint32_t qa[HD / 16][4];
#pragma unroll
    for (int r = 0; r < 2; r++) {
        int row = t0 + g + r * 8;
        const __half2* qr = (const __half2*)(q + ((size_t)(row < T ? row : 0) * heads + h) * HD) + tq;
        float m = row < T ? scale : 0.f;
#pragma unroll
        for (int i = 0; i < HD / 8; i++) {
            __half2 e = qr[i * 4];
            __half2 u = __floats2half2_rn(__low2float(e) * m, __high2float(e) * m);
            qa[i >> 1][(i & 1) * 2 + r] = *(uint32_t*)&u;
        }
    }
    float o[HD / 8][4];
#pragma unroll
    for (int i = 0; i < HD / 8; i++) { o[i][0] = 0.f; o[i][1] = 0.f; o[i][2] = 0.f; o[i][3] = 0.f; }
    float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
    int prow[2] = {ALL ? L - 1 : pos0 + t0 + g, ALL ? L - 1 : pos0 + t0 + g + 8};  // the last key each row sees
    uint32_t kaddr = (((lane >> 4) & 1) * 8 + (lane & 7)) * LD + ((lane >> 3) & 1) * 8;
    uint32_t vaddr = TILE + (((lane >> 3) & 1) * 8 + (lane & 7)) * LD + (lane >> 4) * 8;
    uint32_t pa[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    auto add_pv = [&](int i) {  // O += P V for the i-th key tile
        uint32_t V = smem_u32(sm + 2 * (i % 3) * TILE) + 2 * vaddr;
#pragma unroll
        for (int dp = 0; dp < HD / 16; dp++)
#pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                uint32_t r[4], c0[2], c1[2];
                ldmatrix_x4_t(r, V + 2 * (kk * 16 * LD + dp * 16));
                mma16816h(c0, pa[kk], r);
                mma16816h(c1, pa[kk], r + 2);
                add_half4(o[dp * 2], c0);
                add_half4(o[dp * 2 + 1], c1);
            }
    };
    // Warps 4 to 7 add P V one tile later than warps 0 to 3. Each SM sub-core runs one warp of either kind, so while one keeps the tensor core
    // busy the other can do its softmax.
    const bool late = warp >= 4;
    int i = 0;
    for (int after; jt < nkt; jt = after, i++) {
        cp_wait0();
        __syncthreads();  // pair i has landed, and nobody reads pair i - 2 any more
        after = next(jt + 1);
        if (after < nkt) load_pair(after, i + 1);
        cp_commit();
        if (late && i > 0) add_pv(i - 1);
        uint32_t K = smem_u32(sm + 2 * (i % 3) * TILE) + 2 * kaddr;
        float s[4][4];
#pragma unroll
        for (int i = 0; i < 4; i++) { s[i][0] = 0.f; s[i][1] = 0.f; s[i][2] = 0.f; s[i][3] = 0.f; }
#pragma unroll
        for (int ks = 0; ks < HD / 16; ks++)
#pragma unroll
            for (int np = 0; np < 2; np++) {
                uint32_t r[4], c0[2], c1[2];
                ldmatrix_x4(r, K + 2 * (np * 16 * LD + ks * 16));
                mma16816h(c0, qa[ks], r);
                mma16816h(c1, qa[ks], r + 2);
                add_half4(s[np * 2], c0);
                add_half4(s[np * 2 + 1], c1);
            }
        float mx[2] = {-INFINITY, -INFINITY};
        uint pick[2];
        if constexpr (PICK)
#pragma unroll
            for (int r = 0; r < 2; r++) { const int row = t0 + g + r * 8; pick[r] = row < T ? picks[(size_t)row * stride + jt] >> (tq >> 1) : 255u; }
        auto row_max = [&](bool mask) {
#pragma unroll
            for (int nj = 0; nj < 4; nj++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    int key = jt * FA_BK + nj * 8 + tq * 2 + (e & 1);
                    if (mask && key > prow[e >> 1]) s[nj][e] = -INFINITY;
                    if constexpr (PICK) if (!(pick[e >> 1] >> (nj * 2) & 1)) s[nj][e] = -INFINITY;
                    mx[e >> 1] = fmaxf(mx[e >> 1], s[nj][e]);
                }
        };
        // a tile that ends at or before the warp's first row is visible to all of its rows: no causal mask
        if (jt * FA_BK + FA_BK - 1 <= (ALL ? L - 1 : pos0 + t0)) row_max(false); else row_max(true);
        float alpha[2], rs[2] = {0.f, 0.f}, off[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
            float m = fmaxf(mrow[r], mx[r]);  // key 0 is always visible, so m is finite from the first tile on
            alpha[r] = ex2((mrow[r] - m) * LOG2E);
            off[r] = fmaf(-m, LOG2E, 4.f);
            if constexpr (PICK) if (m == -INFINITY) { alpha[r] = 1.f; off[r] = 4.f; }  // no key picked so far
            mrow[r] = m;
        }
#pragma unroll
        for (int nj = 0; nj < 4; nj++)
#pragma unroll
            for (int e = 0; e < 4; e++) { s[nj][e] = ex2(fmaf(s[nj][e], LOG2E, off[e >> 1])); rs[e >> 1] += s[nj][e]; }  // 16 e^(s - m)
#pragma unroll
        for (int r = 0; r < 2; r++) {
            rs[r] += __shfl_xor_sync(0xffffffffu, rs[r], 1);
            rs[r] += __shfl_xor_sync(0xffffffffu, rs[r], 2);
            lrow[r] = lrow[r] * alpha[r] + rs[r];
        }
        if (alpha[0] != 1.f || alpha[1] != 1.f) {  // a new maximum rescales the totals; x * 1 is exact, so skipping it keeps the bits
#pragma unroll
            for (int nd = 0; nd < HD / 8; nd++) { o[nd][0] *= alpha[0]; o[nd][1] *= alpha[0]; o[nd][2] *= alpha[1]; o[nd][3] *= alpha[1]; }
        }
#pragma unroll
        for (int i = 0; i < 8; i++) {
            __half2 u = __floats2half2_rn(s[i >> 1][(i & 1) * 2], s[i >> 1][(i & 1) * 2 + 1]);
            pa[i >> 2][i & 3] = *(uint32_t*)&u;
        }
        if (!late) add_pv(i);
    }
    if (late) add_pv(i - 1);
#pragma unroll
    for (int r = 0; r < 2; r++) {
        int row = t0 + g + r * 8;
        if (row < T) {
            float inv = KV_V / lrow[r];
#pragma unroll
            for (int nd = 0; nd < OD / 8; nd++)
                *(__half2*)(out + ((size_t)row * heads + h) * OD + nd * 8 + tq * 2) = __floats2half2_rn(o[nd][r * 2] * inv, o[nd][r * 2 + 1] * inv);
        }
    }
#endif
}
__global__ void __launch_bounds__(256) attn_fa(const half* q, const half* kc, const half* vc, half* out, int pos0, int maxlen, int T, int heads, float scale, int per) {
    attn_fa_t<false>(q, kc, vc, out, pos0, maxlen, T, heads, scale, per);
}
__global__ void __launch_bounds__(256) attn_fa_picks(const half* q, const half* kc, const half* vc, half* out, int pos0, int maxlen, int T, int heads, float scale, int per,
                                                     const uint8_t* picks, int stride) {
    attn_fa_t<true>(q, kc, vc, out, pos0, maxlen, T, heads, scale, per, picks, stride);
}

// y[N] = W[N,K] * x[K] for a single token (decode). One warp per output row, 16-byte loads. K % 8 == 0.
// Dynamic smem: K floats.
__global__ void gemv(const half* x, const half* W, half* y, int N, int K) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = h2f(x[i]);
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    const uint4* wr = (const uint4*)(W + (size_t)n * K);
    float acc = 0.f;
#pragma unroll 4
    for (int i = lane; i < K / 8; i += 32) {
        uint4 u = wr[i];
        const half* e = (const half*)&u;
        const float* xp = xs + i * 8;
#pragma unroll
        for (int j = 0; j < 8; j++) acc += h2f(e[j]) * xp[j];
    }
    acc = warp_sum(acc);
    if (lane == 0) y[n] = f2h(acc);
}

// Depthwise causal conv (kernel 4) + SiLU over [T, C]. st = previous 3 inputs per channel [C,3].
__global__ void conv_silu(const half* x, const half* st, const float* w, half* out, int T, int C) {
    size_t n = (size_t)T * C;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        int t = (int)(i / C), c = (int)(i % C);
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int s = t - 3 + j;
            float xv = s >= 0 ? h2f(x[(size_t)s * C + c]) : h2f(st[c * 3 + 3 + s]);
            acc += w[c * 4 + j] * xv;
        }
        out[i] = f2h(silu(acc));
    }
}
// Roll the conv state: keep the last 3 inputs. Run after conv_silu.
__global__ void conv_state(const half* x, half* st, int T, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    half nw[3];
    for (int i = 0; i < 3; i++) {
        int s = T - 3 + i;
        nw[i] = s >= 0 ? x[(size_t)s * C + c] : st[c * 3 + 3 + s];
    }
    for (int i = 0; i < 3; i++) st[c * 3 + i] = nw[i];
}

// Saved states (C03): add to *diff the number of 32-bit words in which a and b differ, so a device copy is checked without a byte leaving the card.
extern "C" __global__ void count_diff(const unsigned* __restrict__ a, const unsigned* __restrict__ b, long n, int* diff) {
    int d = 0;
    for (long i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) d += a[i] != b[i];
    if (d) atomicAdd(diff, d);
}

// Adds to *sum the n words of `a`, each times its place (an odd number, so that no flipped bit cancels out): what two cards compare after a copy through the host.
// Blocks of 256 threads. One of each adds to *sum: if all did, one after another on the same word, that would take longer than the copy.
extern "C" __global__ void word_sum(const unsigned* __restrict__ a, long n, unsigned long long* sum) {
    __shared__ unsigned long long warps[8];
    unsigned long long s = 0;
    for (long i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) s += a[i] * (2ull * i + 1);
#pragma unroll
    for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
    if ((threadIdx.x & 31) == 0) warps[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x) return;
#pragma unroll
    for (int w = 1; w < 8; w++) s += warps[w];
    atomicAdd(sum, s);
}

// ---- Two cards that share the rows of every matrix (src/multi.rs) ----
// Neither can read the other's memory, and the host memory between them can flip a bit. A card's part is [rows][n] words of the whole [rows][width]. `trade` copies
// it into the whole and to the host, then takes the other card's part from there. Block b of both cards moves the b-th piece of each part. Beside a piece go the
// number of the exchange and two check words: the xor of its words, and the xor of the places (from 1) of its words with an odd number of bits. A flipped bit
// shows as one bit of the first and as its word's place in the second, so it is put right.
#define TRADE_BLOCKS 16
#define TRADE_HEAD 128  // words in front of the data: per block {number, xor, places, gave up}; then, in the first side, {late, put right} for the host
#define TRADE_WAIT 8000000000ll  // clocks (4 to 6 s) until a card stops waiting for the other, which may first have to end a call of a prompt
struct TradeState { unsigned seq[TRADE_BLOCKS], late, flip; };  // `flip`: for tests, the exchange in which a bit flips on the way
struct TradeDims { int own, own_at, other, other_at, width, rows, cap, way; };           // `way`: 1 sends the own part, 2 takes the other one, 3 does both

FD void trade_check(unsigned v, int i, unsigned& x, unsigned& p) { x ^= v; if (__popc(v) & 1) p ^= i + 1; }
FD void trade_fold(unsigned* sx, unsigned* sp, unsigned x, unsigned p) {
    const int tid = threadIdx.x;
    sx[tid] = x; sp[tid] = p;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) { sx[tid] ^= sx[tid + s]; sp[tid] ^= sp[tid + s]; } __syncthreads(); }
}

// Two host buffers take turns, so that a card may begin the next exchange while the other still reads this one. Without them (one card alone: its tuning) the
// card's own words fill the rest.
extern "C" __global__ void __launch_bounds__(256) trade(const unsigned* own, unsigned* whole, unsigned* out, const unsigned* in, TradeState* st, TradeDims d) {
    __shared__ unsigned sx[256], sp[256]; __shared__ int got;
    const int tid = threadIdx.x, b = blockIdx.x, blocks = gridDim.x;
    const unsigned seq = st->seq[b] + 1;
    const long side = (seq & 1) * (long)(d.cap + TRADE_HEAD);
    const bool late = st->late, send = out && d.way & 1, take = in && d.way & 2;
    auto place = [&](int i, int n, int at) { return (long)(i / n) * d.width + at + i % n; };
    auto piece = [&](int n, int k) { return (int)((long)n * d.rows * k / blocks); };
    unsigned x = 0, p = 0;
    for (int i = piece(d.own, b) + tid; i < piece(d.own, b + 1); i += 256) {
        const unsigned v = own[i];
        if (whole) whole[place(i, d.own, d.own_at)] = v;
        if (send) out[side + TRADE_HEAD + i] = v;
        trade_check(v, i, x, p);
    }
    if (whole && !in) for (int i = piece(d.other, b) + tid; i < piece(d.other, b + 1); i += 256) whole[place(i, d.other, d.other_at)] = own[i % (d.own * d.rows)];
    if (send) {
        __threadfence_system();
        trade_fold(sx, sp, x, p);
        if (tid == 0) {
            volatile unsigned* h = out + side + 4 * b;
            if (seq == st->flip && b == 0) out[side + TRADE_HEAD] = own[0] ^ 1u << 10;
            h[1] = sx[0]; h[2] = sp[0]; h[3] = late;
            __threadfence_system();
            h[0] = seq;
            __threadfence_system();
        }
    }
    if (take && !late) {
        const volatile unsigned* h = in + side + 4 * b;
        const long long t0 = clock64();
        for (int tries = 0; ; tries++) {
            if (tid == 0) { got = 1; while (h[0] != seq) if (clock64() - t0 > TRADE_WAIT) { got = 0; break; } if (got && h[3]) got = 0; }
            __syncthreads();
            if (!got) break;
            x = p = 0;
            for (int i = piece(d.other, b) + tid; i < piece(d.other, b + 1); i += 256) {
                const unsigned v = ((const volatile unsigned*)in)[side + TRADE_HEAD + i];
                whole[place(i, d.other, d.other_at)] = v;
                trade_check(v, i, x, p);
            }
            trade_fold(sx, sp, x, p);
            if (tid == 0) {
                x = sx[0] ^ h[1]; p = sp[0] ^ h[2];
                // one of the two alone: the flip hit a check word
                if (x && p) {
                    const int i = (int)p - 1;
                    if (!(x & (x - 1)) && i >= piece(d.other, b) && i < piece(d.other, b + 1)) { whole[place(i, d.other, d.other_at)] ^= x; out[65] = out[65] + 1; }
                    else got = tries < 8 ? 2 : 0;
                }
            }
            __syncthreads();
            if (got != 2) break;
        }
        if (tid == 0 && !got) { st->late = 1; out[64] = 1; __threadfence_system(); }
    }
    // every block's number moves on, whatever the size of the exchange
    if (tid == 0) for (int i = b; i < (b + 1 < blocks ? b + 1 : TRADE_BLOCKS); i++) st->seq[i] = seq;
}

// The greedy token of rows whose logits are on two cards. `best_own`: each card's own pick (argmax_f32) as {logit, index in the whole vocabulary}, or -1 or
// 0x7fffffff for none. `best_of`: the better of the two after their exchange; at a tie the lower index, which is the first card's.
extern "C" __global__ void best_own(const float* x, const int* next, int n, int at, unsigned* best) {  // grid x: rows
    if (threadIdx.x) return;
    const int r = blockIdx.x, i = next[r];
    const bool some = i >= 0 && i < n;
    best[2 * r] = some ? __float_as_uint(x[(size_t)r * n + i]) : 0;
    best[2 * r + 1] = some ? i + at : i;
}
extern "C" __global__ void best_of(const unsigned* two, int* next) {  // grid x: rows
    if (threadIdx.x) return;
    const unsigned* t = two + 4 * blockIdx.x;
    const int a = t[1], b = t[3];
    next[blockIdx.x] = a == -1 || b == -1 ? -1 : b == 0x7fffffff || (a != 0x7fffffff && __uint_as_float(t[0]) >= __uint_as_float(t[2])) ? a : b;
}

// Decode (T = 1): conv_silu and conv_state in one launch. Each thread owns one channel: it reads that channel's state, writes its
// output and then the rolled state, with the same arithmetic order as the two kernels, so the result is bit-identical.
FD void conv_one(const half* x, half* st, const float* w, half* out, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    half s0 = st[c * 3], s1 = st[c * 3 + 1], s2 = st[c * 3 + 2], xv = x[c];
    float acc = 0.f;
    acc += w[c * 4] * h2f(s0);
    acc += w[c * 4 + 1] * h2f(s1);
    acc += w[c * 4 + 2] * h2f(s2);
    acc += w[c * 4 + 3] * h2f(xv);
    out[c] = f2h(silu(acc));
    st[c * 3] = s1; st[c * 3 + 1] = s2; st[c * 3 + 2] = xv;
}
__global__ void conv_step(const half* x, half* st, const float* w, half* out, int C) { conv_one(x, st, w, out, C); }

// Gated delta rule, recurrent form, sequential over T. grid (H, 128/VB), block VB=32 (one warp).
// Each thread owns one value column of the 128x128 fp32 state in registers. S layout [H][k][v].
// qkv row layout [q: Hk x 128][k: Hk x 128][v: H x 128]. Value head h reads key head h / (H / Hk), as HF repeat_interleave does
// (Qwen3.5 4B: H = 32 value heads over Hk = 16 key heads). With Hk == H this is the plain layout.
// shortcut: sequential in T (no chunked algorithm) and only H*4 warps => low occupancy on prefill.
#define DK 128
#define VB 32
FD void delta_cols(const half* qkv, const half* a, const half* bt, const float* A_log, const float* dt_bias, float* S, half* out, int T, int H, int Hk,
                   int h, int cols) {
    int lane = threadIdx.x, vc = cols * VB + lane;
    int kh = h / (H / Hk);
    __shared__ float qs[DK], ks[DK];
    float s[DK];
    float* Sg = S + (size_t)h * DK * DK;
#pragma unroll
    for (int i = 0; i < DK; i++) s[i] = Sg[(size_t)i * DK + vc];
    float Aexp = expf(A_log[h]), dtb = dt_bias[h];
    size_t row = (size_t)(2 * Hk + H) * DK;
    for (int t = 0; t < T; t++) {
        const half* r = qkv + (size_t)t * row;
        float qv[4], kv[4], qq = 0.f, kk = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int d = lane + 32 * i;
            qv[i] = h2f(r[kh * DK + d]);
            kv[i] = h2f(r[Hk * DK + kh * DK + d]);
            qq += qv[i] * qv[i];
            kk += kv[i] * kv[i];
        }
        qq = warp_sum(qq);
        kk = warp_sum(kk);
        float qi = (1.f / sqrtf(qq + 1e-6f)) * 0.08838834764831845f;  // l2norm, then / sqrt(128)
        float ki = 1.f / sqrtf(kk + 1e-6f);
#pragma unroll
        for (int i = 0; i < 4; i++) { qs[lane + 32 * i] = qv[i] * qi; ks[lane + 32 * i] = kv[i] * ki; }
        __syncwarp();
        float x = h2f(a[(size_t)t * H + h]) + dtb;
        float sp = x > 20.f ? x : log1pf(expf(x));
        float decay = expf(-Aexp * sp);
        float beta = 1.f / (1.f + expf(-h2f(bt[(size_t)t * H + h])));
        float vv = h2f(r[2 * Hk * DK + h * DK + vc]);
        float kvm = 0.f;
#pragma unroll
        for (int i = 0; i < DK; i++) { s[i] *= decay; kvm += s[i] * ks[i]; }
        float delta = (vv - kvm) * beta, o = 0.f;
#pragma unroll
        for (int i = 0; i < DK; i++) { s[i] += ks[i] * delta; o += s[i] * qs[i]; }
        out[(size_t)t * H * DK + h * DK + vc] = f2h(o);
        __syncwarp();
    }
#pragma unroll
    for (int i = 0; i < DK; i++) Sg[(size_t)i * DK + vc] = s[i];
}
__global__ void deltanet(const half* qkv, const half* a, const half* bt, const float* A_log,
                         const float* dt_bias, float* S, half* out, int T, int H, int Hk) {
    delta_cols(qkv, a, bt, A_log, dt_bias, S, out, T, H, Hk, blockIdx.x, blockIdx.y);
}

// One decode token of value head h, a block of 4 warps: thread d has column d. Reading the state [128][128] and writing it back take equally long, so it is
// written every DN_HOLD + 1 tokens only: the tokens between put their update into a tail behind the states, and the next ones apply it after reading. Each
// element goes through the operations of delta_cols in their order, so the bits are the same.
// Tail per head: 32 floats {updates held (int), the decay of each}, then per update k [128] and delta [128]. With updates held only this kernel can read the
// state (Slot::ahead in src/model.rs).
#define DN_HOLD 3
#define DN_TAIL (32 + DN_HOLD * 2 * DK)
// DRAFTS: rows r, a and bt are B tokens in a row of the request, and all but the first are guesses. A guess leaves its update in the tail, which has room for
// DN_GUESS more here, and never writes the states. So `drop` guesses that were wrong are taken back by leaving out the last updates of the tail.
// ROOMY: the tail has that room. A token without guesses takes the short way with it (DRAFTS = false), unless more updates wait than that has room for: false.
#define DN_GUESS 3
}  // extern "C"
// In a step with guesses (kernels *_d) the rows of a request stand together, its token and then the guesses behind it, and the block of the first row does the
// work for all. run[b] >> 8: how many there are if row b is the first, else 0. run[b] & 255: how many guesses of the last step were wrong (Draft::begin).
template <bool DRAFTS, bool ROOMY = DRAFTS> FD bool delta_token(const half* r, const half* a, const half* bt, const float* A_log, const float* dt_bias, float* S, half* out, int H, int Hk, int h,
                                           int B = 1, int drop = 0, int ld = 0) {
    constexpr int ROOM = DN_HOLD + (DRAFTS ? DN_GUESS : 0), TAIL = DN_TAIL + (ROOMY ? DN_GUESS : 0) * 2 * DK;
    const int d = threadIdx.x, lane = d & 31, warp = d >> 5, kh = h / (H / Hk);
    __shared__ float qs[DK], ks[DK], old[ROOM][DK];
    float s[DK], delta_old[ROOM];
    float* Sg = S + (size_t)h * DK * DK;
    float* tail = S + (size_t)H * DK * DK + (size_t)h * TAIL;
    // each request has its own state and reads it once per token: the cs hint keeps it from pushing other data out of L2
#pragma unroll
    for (int i = 0; i < DK; i++) s[i] = __ldcs(&Sg[(size_t)i * DK + d]);
    const float head = __ldcs(&tail[lane]);
    int held = __shfl_sync(0xffffffffu, __float_as_int(head), 0) - drop;
    if (ROOMY && !DRAFTS && held > ROOM) return false;
#pragma unroll
    for (int e = 0; e < ROOM; e++) if (e < held) {
        const float* u = tail + 32 + e * 2 * DK;
        old[e][d] = __ldcs(&u[d]);
        delta_old[e] = __ldcs(&u[DK + d]);
    }
#pragma unroll 1
    for (int b = 0; b < (DRAFTS ? B : 1); b++, r += (2 * Hk + H) * DK, a += ld, bt += ld, out += H * DK) {
    float qv = 0.f, kv = 0.f, qq = 0.f, kk = 0.f;  // every warp sums all 128 values, in the order of delta_cols
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float q = h2f(r[kh * DK + lane + 32 * i]), k = h2f(r[Hk * DK + kh * DK + lane + 32 * i]);
        qq += q * q;
        kk += k * k;
        if (i == warp) { qv = q; kv = k; }
    }
    qq = warp_sum(qq);
    kk = warp_sum(kk);
    const float kd = kv * (1.f / sqrtf(kk + 1e-6f));
    qs[d] = qv * ((1.f / sqrtf(qq + 1e-6f)) * 0.08838834764831845f);
    ks[d] = kd;
    __syncthreads();
#pragma unroll
    for (int e = 0; e < ROOM; e++) if (e < held && b == 0) {
        const float decay = __shfl_sync(0xffffffffu, head, 1 + e), delta = delta_old[e];
#pragma unroll
        for (int i = 0; i < DK; i++) s[i] = fmaf(old[e][i], delta, s[i] * decay);
    }
    const float x = h2f(a[h]) + dt_bias[h];
    const float sp = x > 20.f ? x : log1pf(expf(x));
    const float decay = expf(-expf(A_log[h]) * sp), beta = 1.f / (1.f + expf(-h2f(bt[h])));
    float kvm = 0.f, o = 0.f;
#pragma unroll
    for (int i = 0; i < DK; i++) { s[i] *= decay; kvm += s[i] * ks[i]; }
    const float delta = (h2f(r[2 * Hk * DK + h * DK + d]) - kvm) * beta;
#pragma unroll
    for (int i = 0; i < DK; i++) { s[i] = fmaf(ks[i], delta, s[i]); o += s[i] * qs[i]; }
    out[h * DK + d] = f2h(o);
    if (held < DN_HOLD || b > 0) {
        float* u = tail + 32 + held * 2 * DK;
        u[d] = kd;
        u[DK + d] = delta;
        if (d == 1 + held) tail[d] = decay;
        held++;
    } else {
#pragma unroll
        for (int i = 0; i < DK; i++) __stcs(&Sg[(size_t)i * DK + d], s[i]);
        held = 0;
    }
    if (DRAFTS) __syncthreads();  // qs and ks are free for the next row
    }
    if (d == 0) tail[0] = __int_as_float(held);
    return true;
}
extern "C" {
// grid (H, 1)
__global__ void __launch_bounds__(128) deltanet_1(const half* qkv, const half* a, const half* bt, const float* A_log, const float* dt_bias, float* S,
                                                             half* out, int H, int Hk) {
    delta_token<false>(qkv, a, bt, A_log, dt_bias, S, out, H, Hk, blockIdx.x);
}

// ---- Chunked gated delta rule for prefill (chunk = 64 tokens), same math as HF torch_chunk_gated_delta_rule ----
// Three kernels. State layout [H][k][v] is shared with the kernels above.
// 1) dn_prep_qkv: l2norm q (scaled 1/sqrt(128)) and k, gates g (log decay) and beta; writes fp32 [H][T][128] / [H][T].
// 2) dn_chunk (grid H x chunks, independent): Gram matrices, then the unit-lower-triangular solve (I+L) X = B for
//    u = T^-1 (beta v) and w = T^-1 (beta k e^cum); also the intra-chunk attention Aq. Padded rows are zero.
// 3) dn_scan (grid H x 4 value slices of 32 columns, sequential over chunks): S columns are independent, so each block
//    owns a 128x32 state slice in smem and does v_new = u - wS, o = (q e^cum) S + Aq v_new, S = e^cum_last S + kdec^T v_new.
__global__ void dn_prep_qkv(const half* qkv, const half* a, const half* bt, const float* A_log, const float* dt_bias,
                            float* qn, float* kn, float* vf, float* g, float* beta, int T, int H, int Hk) {
    int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;  // 128 threads
    __shared__ float sh[32];
    int kh = h / (H / Hk);
    const half* r = qkv + (size_t)t * (2 * Hk + H) * DK;
    float qv = h2f(r[kh * DK + d]), kv = h2f(r[Hk * DK + kh * DK + d]), vv = h2f(r[2 * Hk * DK + h * DK + d]);
    float qq = block_sum(qv * qv, sh);
    float kk = block_sum(kv * kv, sh);
    size_t o = ((size_t)h * T + t) * DK + d;
    float qi = (1.f / sqrtf(qq + 1e-6f)) * 0.08838834764831845f;
    float ki = 1.f / sqrtf(kk + 1e-6f);
    qn[o] = qv * qi;
    kn[o] = kv * ki;
    vf[o] = vv;
    if (d == 0) {
        float x = h2f(a[(size_t)t * H + h]) + dt_bias[h];
        float sp = x > 20.f ? x : log1pf(expf(x));
        g[(size_t)h * T + t] = -expf(A_log[h]) * sp;
        beta[(size_t)h * T + t] = 1.f / (1.f + expf(-h2f(bt[(size_t)t * H + h])));
    }
}

// dn_conv_prep: causal depthwise conv (kernel 4) + SiLU fused into dn_prep_qkv for the chunked path. Same arithmetic and
// rounding as conv_silu followed by dn_prep_qkv (conv output rounded to fp16 first), so results are bit-identical.
// x = raw in_proj_qkv output [T, (2*Hk+H)*128]; st = conv state [(2*Hk+H)*128, 3] (rolled afterwards by conv_state); w = [(2*Hk+H)*128, 4].
// Value head h takes the q and k channels of key head h / (H / Hk) (see deltanet).
__global__ void dn_conv_prep(const half* x, const half* st, const float* w, const half* a, const half* bt,
                             const float* A_log, const float* dt_bias, float* qn, float* kn, float* vf, float* g,
                             float* beta, int T, int H, int Hk) {
    int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;  // 128 threads
    __shared__ float sh[32];
    int C = (2 * Hk + H) * DK;
    int kh = h / (H / Hk);
    float val[3];
#pragma unroll
    for (int part = 0; part < 3; part++) {
        int c = part == 2 ? 2 * Hk * DK + h * DK + d : part * Hk * DK + kh * DK + d;
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int s = t - 3 + j;
            float xv = s >= 0 ? h2f(x[(size_t)s * C + c]) : h2f(st[c * 3 + 3 + s]);
            acc += w[c * 4 + j] * xv;
        }
        val[part] = rh(silu(acc));
    }
    float qq = block_sum(val[0] * val[0], sh);
    float kk = block_sum(val[1] * val[1], sh);
    size_t o = ((size_t)h * T + t) * DK + d;
    float qi = (1.f / sqrtf(qq + 1e-6f)) * 0.08838834764831845f;
    float ki = 1.f / sqrtf(kk + 1e-6f);
    qn[o] = val[0] * qi;
    kn[o] = val[1] * ki;
    vf[o] = val[2];
    if (d == 0) {
        float xx = h2f(a[(size_t)t * H + h]) + dt_bias[h];
        float sp = xx > 20.f ? xx : log1pf(expf(xx));
        g[(size_t)h * T + t] = -expf(A_log[h]) * sp;
        beta[(size_t)h * T + t] = 1.f / (1.f + expf(-h2f(bt[(size_t)t * H + h])));
    }
}

// dn_chunk v2: Gram matrices with transposed smem tiles and 4x8 register blocking (vector LDS), then the unit-lower-
// triangular solve in blocks of 8 rows so every thread keeps 16 independent FMA chains in flight.
__global__ void __launch_bounds__(128, 3) dn_chunk(const float* __restrict__ qn, const float* __restrict__ kn,
                                                const float* __restrict__ vf, const float* __restrict__ g,
                                                const float* __restrict__ beta, float* __restrict__ u,
                                                float* __restrict__ w, float* __restrict__ Aq,
                                                float* __restrict__ cumo, float* __restrict__ clast, int T, int H) {
    int h = blockIdx.x, ch = blockIdx.y, tid = threadIdx.x;
    int nch = (T + 63) / 64, t0 = ch * 64, n = min(64, T - t0);
    __shared__ __align__(16) float Kt[16][68], Qt[16][68];
    __shared__ float L[64][64];
    __shared__ float gs[64], cum[64], ecum[64], bet[64];
    if (tid < 64) {
        gs[tid] = tid < n ? g[(size_t)h * T + t0 + tid] : 0.f;
        bet[tid] = tid < n ? beta[(size_t)h * T + t0 + tid] : 0.f;
    }
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < 64; i++) { s += gs[i]; cum[i] = s; ecum[i] = expf(s); }
    }
    // Gram: thread tile = rows i0..i0+3, columns {tj*4..+3} and {32+tj*4..+3}
    int ti = tid >> 3, tj = tid & 7, i0 = ti * 4, jA = tj * 4, jB = 32 + tj * 4;
    float kk[4][8], qk[4][8];
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int c = 0; c < 8; c++) { kk[r][c] = 0.f; qk[r][c] = 0.f; }
    for (int dt = 0; dt < 8; dt++) {
        __syncthreads();
        for (int e = tid; e < 256; e += 128) {
            int r = e >> 2, c4 = e & 3;
            float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), qv = kv;
            if (r < n) {
                size_t o = ((size_t)h * T + t0 + r) * DK + dt * 16 + c4 * 4;
                kv = *(const float4*)&kn[o];
                qv = *(const float4*)&qn[o];
            }
            Kt[c4 * 4 + 0][r] = kv.x; Kt[c4 * 4 + 1][r] = kv.y; Kt[c4 * 4 + 2][r] = kv.z; Kt[c4 * 4 + 3][r] = kv.w;
            Qt[c4 * 4 + 0][r] = qv.x; Qt[c4 * 4 + 1][r] = qv.y; Qt[c4 * 4 + 2][r] = qv.z; Qt[c4 * 4 + 3][r] = qv.w;
        }
        __syncthreads();
#pragma unroll 4
        for (int dd = 0; dd < 16; dd++) {
            float4 ki = *(const float4*)&Kt[dd][i0];
            float4 qi = *(const float4*)&Qt[dd][i0];
            float4 ja = *(const float4*)&Kt[dd][jA];
            float4 jb = *(const float4*)&Kt[dd][jB];
            float kia[4] = {ki.x, ki.y, ki.z, ki.w}, qia[4] = {qi.x, qi.y, qi.z, qi.w};
            float jv[8] = {ja.x, ja.y, ja.z, ja.w, jb.x, jb.y, jb.z, jb.w};
#pragma unroll
            for (int r = 0; r < 4; r++)
#pragma unroll
                for (int c = 0; c < 8; c++) { kk[r][c] += kia[r] * jv[c]; qk[r][c] += qia[r] * jv[c]; }
        }
    }
    __syncthreads();  // cum / ecum visible
#pragma unroll
    for (int r = 0; r < 4; r++) {
        int i = i0 + r;
        float av[8];
#pragma unroll
        for (int c = 0; c < 8; c++) {
            int j = c < 4 ? jA + c : jB + c - 4;
            float dec = j <= i ? expf(cum[i] - cum[j]) : 0.f;  // only j <= i is used; larger gaps would overflow
            L[i][j] = j < i ? bet[i] * kk[r][c] * dec : 0.f;
            av[c] = j <= i ? qk[r][c] * dec : 0.f;
        }
        float* ap = &Aq[(((size_t)h * nch + ch) * 64 + i) * 64];
        *(float4*)&ap[jA] = make_float4(av[0], av[1], av[2], av[3]);
        *(float4*)&ap[jB] = make_float4(av[4], av[5], av[6], av[7]);
    }
    if (tid < n) cumo[(size_t)h * T + t0 + tid] = cum[tid];
    if (tid == 0) clast[(size_t)h * nch + ch] = cum[63];  // padded g are 0, so this is the last real token's cum
    __syncthreads();
    // forward substitution X = B - L X in blocks of 8 rows, one column per thread
    float xu[64], xw[64];
    int c = tid;
#pragma unroll
    for (int b = 0; b < 8; b++) {
        float au[8], aw[8];
#pragma unroll
        for (int r = 0; r < 8; r++) {
            int ii = b * 8 + r;
            au[r] = 0.f; aw[r] = 0.f;
            if (ii < n) {
                size_t o = ((size_t)h * T + t0 + ii) * DK + c;
                au[r] = bet[ii] * vf[o];
                aw[r] = bet[ii] * kn[o] * ecum[ii];
            }
        }
#pragma unroll
        for (int j = 0; j < b * 8; j++)
#pragma unroll
            for (int r = 0; r < 8; r++) {
                float l = L[b * 8 + r][j];
                au[r] -= l * xu[j];
                aw[r] -= l * xw[j];
            }
#pragma unroll
        for (int r = 0; r < 8; r++) {
#pragma unroll
            for (int jj = 0; jj < r; jj++) {
                float l = L[b * 8 + r][b * 8 + jj];
                au[r] -= l * xu[b * 8 + jj];
                aw[r] -= l * xw[b * 8 + jj];
            }
            xu[b * 8 + r] = au[r];
            xw[b * 8 + r] = aw[r];
            if (b * 8 + r < n) {
                size_t o = ((size_t)h * T + t0 + b * 8 + r) * DK + c;
                u[o] = au[r];
                w[o] = aw[r];
            }
        }
    }
}

// Where head h of H is in the order of a GGUF file, [H / keys][keys]; ours is [keys][H / keys].
FD int file_head(int h, int H, int keys) { return h % (H / keys) * keys + h / (H / keys); }
// out = rmsnorm(x) * w * silu(z), or sigmoid(z) in Qwen4, in fp16, the input of out_proj; rows of 128, one warp per row, H of them for a token. keys: with this many
// key heads out has a token's rows in the order of the file; 0: in ours.
extern "C++" template <bool SIGMOID> FD void gated_rmsnorm_t(const half* x, const half* z, const float* w, half* out, long rows, float eps, int H, int keys) {
    long r = blockIdx.x * (long)(blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const long to = keys ? r / H * H + file_head((int)(r % H), H, keys) : r;
    int lane = threadIdx.x & 31;
    float v[4], s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) { v[i] = h2f(x[r * 128 + lane + 32 * i]); s += v[i] * v[i]; }
    s = warp_sum(s);
    float inv = 1.f / sqrtf(s / 128.f + eps);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int d = lane + 32 * i;
        const float g = h2f(z[r * 128 + d]);
        out[to * 128 + d] = f2h(v[i] * inv * w[d] * (SIGMOID ? 1.f / (1.f + expf(-g)) : silu(g)));
    }
}
__global__ void gated_rmsnorm(const half* x, const half* z, const float* w, half* out, long rows, float eps, int H, int keys) { gated_rmsnorm_t<false>(x, z, w, out, rows, eps, H, keys); }
__global__ void gated_rmsnorm_sigmoid(const half* x, const half* z, const float* w, half* out, long rows, float eps, int H, int keys) { gated_rmsnorm_t<true>(x, z, w, out, rows, eps, H, keys); }
// The heads of each token in the order of the file, in place, where two cards made them. x [T][H][128], H <= 64. grid (T)
__global__ void heads_to_file(half* x, int H, int keys) {
    __shared__ uint4 s[64][16];
    uint4* p = (uint4*)(x + (size_t)blockIdx.x * H * 128);
    for (int i = threadIdx.x; i < H * 16; i += blockDim.x) s[i / 16][i % 16] = p[i];
    __syncthreads();
    for (int i = threadIdx.x; i < H * 16; i += blockDim.x) p[file_head(i / 16, H, keys) * 16 + i % 16] = s[i / 16][i % 16];
}

// Final logits in fp32: y[N] = W[N,K] * x[K], same loop as `gemv` but the result is not rounded to fp16, so two close
// logits are not forced into an exact tie. One warp per row. Dynamic smem: K floats. K % 8 == 0.
__global__ void lm_head_f32(const half* x, const half* W, float* y, int N, int K) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = h2f(x[i]);
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    const uint4* wr = (const uint4*)(W + (size_t)n * K);
    float acc = 0.f;
#pragma unroll 4
    for (int i = lane; i < K / 8; i += 32) {
        uint4 u = wr[i];
        const half* e = (const half*)&u;
        const float* xp = xs + i * 8;
#pragma unroll
        for (int j = 0; j < 8; j++) acc += h2f(e[j]) * xp[j];
    }
    acc = warp_sum(acc);
    if (lane == 0) y[n] = acc;
}

// Greedy token on fp32 logits = lowest index of the max. Single block of 1024 threads.
// A NaN or +inf logit gives -1: it enters as (+inf, -1), which wins the reduction and which nothing replaces. -inf is a masked token.
__global__ void argmax_f32(const float* x, int n, int* out) {  // grid x: rows of n logits, one token each
    __shared__ float sv[1024];
    __shared__ int si[1024];
    int tid = threadIdx.x;
    x += (size_t)blockIdx.x * n;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = tid; i < n; i += 1024) {
        float v = x[i];
        if (!(v < INFINITY)) { bv = INFINITY; bi = -1; }
        else if (v > bv) { bv = v; bi = i; }
    }
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int s = 512; s > 0; s >>= 1) {
        if (tid < s) {
            float ov = sv[tid + s]; int oi = si[tid + s];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) { sv[tid] = ov; si[tid] = oi; }
        }
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = si[0];
}

// ---- Sampling (src/sample.rs). One row of V fp32 logits per request; every kernel takes grid y = rows ----
// Hugging Face order: temperature, top-k, top-p, min-p, then one draw. A token weighs exp((x - max) / T) in fixed point (2^-44 of the best
// token's weight), so every sum is an exact integer: the kept set and the drawn token do not depend on sum order, block count or card. A weight is
// cut off below 2^-44, at most V * 2^-44 = 1.4e-8 of all mass, which is why src/sample.rs refuses a top-p that close to 1.
// top-k and top-p find their cut among all V logits by radix select: 4 passes of 8 key bits (smp_hist, then smp_step).
#define SMP_CHUNK 4096            // tokens per block in the last two passes: 256 threads x 16
#define SMP_UNDER_MINP (1ull << 63)  // weight flag: counts for top-p (which runs first) but is never drawn

struct SmpRow { double temperature, top_p, min_p; unsigned long long r; unsigned int top_k, pad; };
// kkey: smallest key top-k keeps. vkey: key at which top-p cuts, of whose tokens the keep_ties lowest ids stay (0: no cut).
struct SmpState { unsigned int top, kkey, prefix, vkey; unsigned long long above, need, keep_ties, tie_w, total, target; unsigned int chunk, tie_before; };
static_assert(sizeof(SmpRow) == 40 && sizeof(SmpState) == 72, "layout shared with src/sample.rs");

// top of a row with a NaN or +inf logit (a broken forward pass): smp_pick writes -1 for it, never a token. -inf is a masked token.
#define SMP_BROKEN 0xffffffffu
// Order-preserving key of a logit; 0 for NaN and infinities, which are never kept.
FD unsigned int smp_key(float x) {
    if (!(fabsf(x) <= 3.4028234e38f)) return 0;
    unsigned int u = __float_as_uint(x + 0.f);  // -0 and +0 tie
    return (u >> 31) ? ~u : u | 0x80000000u;
}
FD float smp_value(unsigned int key) { return __uint_as_float((key >> 31) ? key & 0x7fffffffu : ~key); }
FD unsigned long long smp_weight(float x, float best, const SmpRow& p) {
    double d = (double)x - (double)best;
    double z = d == 0.0 ? 0.0 : d * (1.0 / p.temperature);  // a multiply per token, not an fp64 divide; 1/T is infinite for the tiniest T
    // below 2^-44 the weight is 0 whatever exp says, so most of the vocabulary needs no fp64 exp (a min-p that small still has to compare)
    if (z < -30.5 && (p.min_p == 0.0 || p.min_p >= 1e-13)) return p.min_p > 0.0 ? SMP_UNDER_MINP : 0ull;
    double w = exp(z);
    return (unsigned long long)(w * 17592186044416.0) | (w < p.min_p ? SMP_UNDER_MINP : 0ull);  // 2^44
}
// Draw weight of a token: 0 unless every filter keeps it. `rank` counts the tokens of the top-p cut key in id order.
FD unsigned long long smp_draw(unsigned int key, unsigned long long q, const SmpState& s, unsigned long long& rank) {
    if (!key || key < s.kkey || key < s.vkey) return 0;
    if (key == s.vkey && rank++ >= s.keep_ties) return 0;
    return (q & SMP_UNDER_MINP) ? 0 : q;
}
FD unsigned long long smp_block_sum(unsigned long long v, unsigned long long* sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    v = l < (int)(blockDim.x >> 5) ? sh[l] : 0ull;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// What a request asks of its logits (src/rules.rs). For each row the logarithm of the sum of e^x as a double, then the N highest logits as {token, logit}, the
// lowest token first at a tie; a token past the vocabulary where fewer are above -inf.
#define TOP_WORDS 42
__global__ void logit_top(const float* x, int V, int N, unsigned* out) {  // grid x: rows, block 1024
    __shared__ float sv[1024];
    __shared__ int si[1024];
    __shared__ double part[32];
    const int tid = threadIdx.x;
    x += (size_t)blockIdx.x * V;
    out += blockIdx.x * TOP_WORDS;
    float last = INFINITY, top = 0.f;
    int at = -1;
    for (int k = 0; k < N; k++) {
        // the best one behind the last one
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int i = tid; i < V; i += 1024) {
            const float v = x[i];
            if (v > bv && (v < last || (v == last && i > at))) { bv = v; bi = i; }
        }
        sv[tid] = bv; si[tid] = bi;
        __syncthreads();
        for (int s = 512; s > 0; s >>= 1) {
            if (tid < s && (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid]))) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
            __syncthreads();
        }
        last = sv[0]; at = si[0];
        if (!k) top = last;
        __syncthreads();
        if (!tid) { out[2 + 2 * k] = at; out[3 + 2 * k] = __float_as_uint(last); }
    }
    float sum = 0.f;
    for (int i = tid; i < V; i += 1024) sum += expf(x[i] - top);
    double all = sum;
    for (int o = 16; o > 0; o >>= 1) all += __shfl_down_sync(0xffffffffu, all, o);
    if (!(tid & 31)) part[tid >> 5] = all;
    __syncthreads();
    if (tid) return;
    all = 0;
    for (int i = 0; i < 32; i++) all += part[i];
    *(double*)out = top + log(all);
}
__global__ void logit_add(float* x, int V, const int* recs, int n) {  // recs: {row, token, amount}, each token of a row once
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[(size_t)recs[3 * i] * V + recs[3 * i + 1]] += __int_as_float(recs[3 * i + 2]);
}
__global__ void logit_mask(float* x, int V, const int* rows, const unsigned* allow) {  // grid y: masks of a bit per token, and the row of each
    x += (size_t)rows[blockIdx.y] * V;
    allow += (size_t)blockIdx.y * ((V + 31) / 32);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x)
        if (!(allow[i >> 5] >> (i & 31) & 1)) x[i] = -INFINITY;
}

__global__ void smp_max(const float* x, int V, SmpState* st) {
    int row = blockIdx.y;
    unsigned int m = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x) {
        float v = x[(size_t)row * V + i];
        m = max(m, !(v < INFINITY) ? SMP_BROKEN : smp_key(v));
    }
    for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) atomicMax(&st[row].top, m);
}

__global__ void smp_weights(const float* x, int V, const SmpRow* rows, const SmpState* st, unsigned long long* q) {
    int row = blockIdx.y;
    SmpRow p = rows[row];
    float best = smp_value(st[row].top);
    size_t base = (size_t)row * V;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x)
        q[base + i] = st[row].top != SMP_BROKEN && smp_key(x[base + i]) ? smp_weight(x[base + i], best, p) : 0ull;
}

// Per key byte at `shift`, among the kept keys under the prefix found so far: token count, and with `mass` the sum of weights. 256 threads.
__global__ void smp_hist(const float* x, int V, const unsigned long long* q, const SmpState* st, unsigned long long* hist, int shift, int mass) {
    __shared__ unsigned long long sc[256], sm[256];
    int row = blockIdx.y, tid = threadIdx.x;
    sc[tid] = 0; sm[tid] = 0;
    unsigned int kkey = st[row].kkey, prefix = st[row].prefix;
    size_t base = (size_t)row * V;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + tid; i < V; i += gridDim.x * blockDim.x) {
        unsigned int key = smp_key(x[base + i]);
        if (!key || key < kkey || (shift < 24 && (key >> (shift + 8)) != prefix)) continue;
        unsigned int b = (key >> shift) & 255;
        atomicAdd(&sc[b], 1ull);
        if (mass) atomicAdd(&sm[b], q[base + i] & ~SMP_UNDER_MINP);
    }
    __syncthreads();
    unsigned long long* h = hist + (size_t)row * 512;
    if (sc[tid]) { atomicAdd(&h[tid], sc[tid]); atomicAdd(&h[256 + tid], sm[tid]); }
}

// Take the next key byte of the cut from the histogram (highest byte first) and clear it. 256 threads.
__global__ void smp_step(const SmpRow* rows, SmpState* st, unsigned long long* hist, int shift, int topp) {
    __shared__ unsigned long long sh[512];
    int row = blockIdx.y, tid = threadIdx.x;
    unsigned long long* h = hist + (size_t)row * 512;
    for (int i = tid; i < 512; i += 256) { sh[i] = h[i]; h[i] = 0; }
    __syncthreads();
    if (tid) return;
    const unsigned long long *cnt = sh, *mass = sh + 256;
    SmpRow p = rows[row];
    SmpState s = st[row];
    if (!topp) {
        if (shift == 24) {
            unsigned long long n = 0;
            for (int b = 0; b < 256; b++) n += cnt[b];
            if (p.top_k == 0 || p.top_k >= n) { st[row].kkey = 1; return; }  // top-k keeps every finite logit
        }
        if (s.kkey) return;
        int b = 255;
        for (; b > 0 && s.above + cnt[b] < p.top_k; b--) s.above += cnt[b];
        s.prefix = s.prefix << 8 | b;
        if (shift == 0) { s.kkey = s.prefix; s.prefix = 0; s.above = 0; }  // ties with the k-th logit all stay, as in Hugging Face
    } else {
        if (p.top_p >= 1.0) return;
        if (shift == 24) {
            unsigned long long total = 0;
            for (int b = 0; b < 256; b++) total += mass[b];
            if (!total) return;  // no finite logit: s.need stays 0
            unsigned long long need = (unsigned long long)ceil(p.top_p * (double)total);
            s.need = need < 1 ? 1 : need > total ? total : need;  // at least one token stays
        }
        if (!s.need) return;
        int b = 255;
        for (; b > 0 && s.above + mass[b] < s.need; b--) s.above += mass[b];
        s.prefix = s.prefix << 8 | b;
        if (shift == 0) {  // one key: all its tokens weigh the same, and a token stays while the mass before it is below `need`
            s.vkey = s.prefix;
            unsigned long long w = mass[b] / cnt[b];
            s.keep_ties = (s.need - s.above + w - 1) / w;
        }
    }
    st[row] = s;
}

// Per chunk: how many tokens have the cut key, and the draw mass of the kept tokens above it. 256 threads.
__global__ void smp_chunk(const float* x, int V, const unsigned long long* q, const SmpState* st, unsigned long long* part) {
    __shared__ unsigned long long sh[8];
    int row = blockIdx.y;
    SmpState s = st[row];
    size_t base = (size_t)row * V;
    unsigned long long ties = 0, m = 0;
    for (int i = blockIdx.x * SMP_CHUNK + threadIdx.x * 16, end = min(V, i + 16); i < end; i++) {
        unsigned int key = smp_key(x[base + i]);
        if (key && key >= s.kkey && key == s.vkey) ties++;
        else if (key > s.vkey) { unsigned long long r = 0; m += smp_draw(key, q[base + i], s, r); }
    }
    ties = smp_block_sum(ties, sh);
    m = smp_block_sum(m, sh);
    if (threadIdx.x == 0) {
        unsigned long long* o = part + ((size_t)row * gridDim.x + blockIdx.x) * 2;
        o[0] = ties; o[1] = m;
    }
}

// Total draw mass, the drawn point in it, and the chunk that holds that point. 256 threads, dynamic smem: 16 bytes per chunk.
__global__ void smp_total(int chunks, const SmpRow* rows, SmpState* st, const unsigned long long* part) {
    extern __shared__ unsigned long long sh[];
    int row = blockIdx.y;
    for (int i = threadIdx.x; i < 2 * chunks; i += blockDim.x) sh[i] = part[(size_t)row * chunks * 2 + i];
    __syncthreads();
    if (threadIdx.x) return;
    SmpRow p = rows[row];
    SmpState s = st[row];
    s.tie_w = 0;
    if (s.vkey) { unsigned long long w = smp_weight(smp_value(s.vkey), smp_value(s.top), p); s.tie_w = (w & SMP_UNDER_MINP) ? 0 : w; }
    // pass 0 sums the mass, pass 1 finds the chunk
    for (int pass = 0; pass < 2; pass++) {
        unsigned long long cum = 0, before = 0;
        for (int c = 0; c < chunks; c++) {
            unsigned long long ties = sh[2 * c], left = s.keep_ties > before ? s.keep_ties - before : 0;
            unsigned long long m = sh[2 * c + 1] + (ties < left ? ties : left) * s.tie_w;
            if (pass && cum + m > s.target) { s.chunk = c; s.target -= cum; s.tie_before = (unsigned int)before; break; }
            cum += m; before += ties;
        }
        if (!pass) { s.total = cum; s.target = __umul64hi(p.r, cum); }  // floor(r / 2^64 * total)
    }
    st[row] = s;
}

// The drawn token: the first in id order whose running draw mass passes the target. 256 threads, 16 tokens each.
__global__ void smp_pick(const float* x, int V, const unsigned long long* q, const SmpState* st, int* out) {
    __shared__ unsigned long long sh[256];
    __shared__ int found;
    __shared__ unsigned long long rest;
    int row = blockIdx.y, tid = threadIdx.x;
    SmpState s = st[row];
    if (s.top == SMP_BROKEN) { if (!tid) out[row] = -1; return; }
    if (!s.total) { if (!tid) out[row] = 0x7fffffff; return; }  // only -inf logits, as argmax_f32 reports it
    size_t base = (size_t)row * V;
    int lo = s.chunk * SMP_CHUNK + tid * 16, end = min(V, lo + 16);
    unsigned long long ties = 0;
    for (int i = lo; i < end; i++) ties += s.vkey && smp_key(x[base + i]) == s.vkey;
    sh[tid] = ties;
    __syncthreads();
    if (!tid) { unsigned long long n = s.tie_before; for (int t = 0; t < 256; t++) { unsigned long long c = sh[t]; sh[t] = n; n += c; } }
    __syncthreads();
    const unsigned long long rank0 = sh[tid];
    unsigned long long rank = rank0, m = 0;
    for (int i = lo; i < end; i++) m += smp_draw(smp_key(x[base + i]), q[base + i], s, rank);
    __syncthreads();
    sh[tid] = m;
    __syncthreads();
    if (!tid) {
        unsigned long long cum = 0;
        found = -1;
        for (int t = 0; t < 256; t++) { if (cum + sh[t] > s.target) { found = t; rest = s.target - cum; break; } cum += sh[t]; }
    }
    __syncthreads();
    if (tid != found) return;
    rank = rank0;
    unsigned long long cum = 0;
    for (int i = lo; i < end; i++) {
        cum += smp_draw(smp_key(x[base + i]), q[base + i], s, rank);
        if (cum > rest) { out[row] = i; return; }
    }
}

}  // extern "C"

// ---- Tensor-core GEMM tile family (tuning). Y[M,N] = X[M,K] * W[N,K]^T, fp16 in and out, fp32 totals, sm_80+ ----
// 64 products are summed in fp16 from zero, and that sum is added to an fp32 total. The groups of 64 start at the same K in every plain tile, so all
// plain tiles give the same bits.
// Block tile TM x TN x TK, NST cp.async stages, WM x WN warps; each warp owns a (TM/WM) x (TN/WN) output tile.
// Dynamic smem = NST * (TM + TN) * (TK + 8) * 2 bytes. Requires K % TK == 0, N even.
// PART = split-K: gridDim.z splits the K tiles (tile i of z splits goes to split i*z/KT); each split writes its fp32
// partial sums to ws[z][M][N] and `splitk_reduce` adds them in fixed z order (deterministic) and rounds to fp16.
// All variants share one signature (X, W, Y, ws, M, N, K); non-split variants ignore ws.
template <int TM, int TN, int TK, int NST, int WM, int WN, bool PART, bool HINT = false>
__device__ __forceinline__ void gemm_tc_t(const half* X, const half* W, half* Y, float* ws, int M, int N, int K, int bx = blockIdx.x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NT = 32 * WM * WN, LD = TK + 8, MI = TM / WM / 16, NJ = TN / WN / 8, CH = TK / 8;
    static_assert(NJ % 2 == 0 && MI >= 1, "warp tile must be a multiple of 16x16");
    extern __shared__ __align__(16) unsigned char smraw[];
    half* As = (half*)smraw;
    half* Bs = As + NST * TM * LD;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int wm = warp % WM, wn = warp / WM;
    int m0 = blockIdx.y * TM, n0 = bx * TN;
    float acc[MI][NJ][4];
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
    uint32_t part[MI][NJ][2];  // the open fp16 sums
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++) part[i][j][0] = part[i][j][1] = 0;
    auto close = [&]() {
#pragma unroll
        for (int i = 0; i < MI; i++)
#pragma unroll
            for (int j = 0; j < NJ; j++) { add_half4(acc[i][j], part[i][j]); part[i][j][0] = part[i][j][1] = 0; }
    };
    int KT = K / TK, kt0 = 0;
    uint64_t pol = 0;
    if (HINT) pol = ef_policy();
    if (PART) {
        int z = blockIdx.z, nz = gridDim.z;
        kt0 = (int)((long long)KT * z / nz);
        KT = (int)((long long)KT * (z + 1) / nz) - kt0;
    }
    // Where this thread's rows of X and W begin, once per block and not for every tile (FINDINGS F93). 32 bits, which leaves the registers as they were.
    constexpr int XC = (TM * CH + NT - 1) / NT, WC = (TN * CH + NT - 1) / NT;
    int xs[XC], wr[WC];
#pragma unroll
    for (int i = 0; i < XC; i++) { const int c = tid + i * NT, gm = m0 + c / CH; xs[i] = (gm < M ? gm : 0) * K + c % CH * 8; }
#pragma unroll
    for (int i = 0; i < WC; i++) { const int c = tid + i * NT, gn = n0 + c / CH; wr[i] = (gn < N ? gn : 0) * K + c % CH * 8; }
    auto load = [&](int stage, int kt) {
        int k0 = (kt0 + kt) * TK;
        half* a = As + stage * TM * LD;
        half* b = Bs + stage * TN * LD;
#pragma unroll
        for (int i = 0; i < XC; i++) {
            const int c = tid + i * NT;
            if (TM * CH % NT == 0 || c < TM * CH) cp_async16(smem_u32(&a[c / CH * LD + c % CH * 8]), X + xs[i] + k0, m0 + c / CH < M);
        }
#pragma unroll
        for (int i = 0; i < WC; i++) {
            const int c = tid + i * NT;
            if (TN * CH % NT == 0 || c < TN * CH) {
                if (HINT) cp_async16_ef(smem_u32(&b[c / CH * LD + c % CH * 8]), W + wr[i] + k0, n0 + c / CH < N, pol);
                else cp_async16(smem_u32(&b[c / CH * LD + c % CH * 8]), W + wr[i] + k0, n0 + c / CH < N);
            }
        }
    };
#pragma unroll
    for (int s = 0; s < NST - 1; s++) { if (s < KT) load(s, s); cp_commit(); }
    for (int kt = 0; kt < KT; kt++) {
        // wait until tile kt has landed: at most NST-2 newer groups may be pending
        cp_wait_n<NST - 2>();   // was wait_group 2 for every NST >= 4, which capped the pipeline at 3 tiles
        __syncthreads();
        if (kt + NST - 1 < KT) load((kt + NST - 1) % NST, kt + NST - 1);
        cp_commit();
        const half* a = As + (kt % NST) * TM * LD;
        const half* b = Bs + (kt % NST) * TN * LD;
#pragma unroll
        for (int ks = 0; ks < TK; ks += 16) {
            uint32_t af[MI][4], bfr[NJ][2];
#pragma unroll
            for (int mi = 0; mi < MI; mi++) {
                int row = wm * (TM / WM) + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                ldmatrix_x4(af[mi], smem_u32(&a[row * LD + ks + (lane >> 4) * 8]));
            }
#pragma unroll
            for (int nj = 0; nj < NJ / 2; nj++) {
                int n = wn * (TN / WN) + nj * 16 + ((lane >> 4) & 1) * 8 + (lane & 7);
                uint32_t r[4];
                ldmatrix_x4(r, smem_u32(&b[n * LD + ks + ((lane >> 3) & 1) * 8]));
                bfr[nj * 2][0] = r[0]; bfr[nj * 2][1] = r[1]; bfr[nj * 2 + 1][0] = r[2]; bfr[nj * 2 + 1][1] = r[3];
            }
#pragma unroll
            for (int mi = 0; mi < MI; mi++)
#pragma unroll
                for (int nj = 0; nj < NJ; nj++) mma16816h_add(part[mi][nj], af[mi], bfr[nj]);
            if ((((kt0 + kt) * TK + ks) & 63) == 48) close();
        }
    }
    if (((kt0 + KT) * TK) & 63) close();  // only a K range that ends inside a group of 64
#pragma unroll
    for (int mi = 0; mi < MI; mi++)
#pragma unroll
        for (int nj = 0; nj < NJ; nj++) {
            int row = m0 + wm * (TM / WM) + mi * 16 + (lane >> 2);
            int col = n0 + wn * (TN / WN) + nj * 8 + (lane & 3) * 2;
            if (col < N) {
                if (PART) {
                    float* wp = ws + (size_t)blockIdx.z * M * N;
                    if (row < M) *(float2*)(wp + (size_t)row * N + col) = make_float2(acc[mi][nj][0], acc[mi][nj][1]);
                    if (row + 8 < M) *(float2*)(wp + (size_t)(row + 8) * N + col) = make_float2(acc[mi][nj][2], acc[mi][nj][3]);
                } else {
                    if (row < M) *(__half2*)(Y + (size_t)row * N + col) = __floats2half2_rn(acc[mi][nj][0], acc[mi][nj][1]);
                    if (row + 8 < M) *(__half2*)(Y + (size_t)(row + 8) * N + col) = __floats2half2_rn(acc[mi][nj][2], acc[mi][nj][3]);
                }
            }
        }
#endif
}

#define TC_VARIANT(NAME, TM, TN, TK, NST, WM, WN, PART)                                                         \
    extern "C" __global__ void __launch_bounds__(32 * WM * WN) NAME(const half* X, const half* W, half* Y,      \
                                                                    float* ws, int M, int N, int K) {            \
        gemm_tc_t<TM, TN, TK, NST, WM, WN, PART>(X, W, Y, ws, M, N, K);                                          \
    }
TC_VARIANT(tc_64x64x32_s3, 64, 64, 32, 3, 2, 2, false)
TC_VARIANT(tc_64x64x32_s4, 64, 64, 32, 4, 2, 2, false)
TC_VARIANT(tc_64x64x64_s3, 64, 64, 64, 3, 2, 2, false)
TC_VARIANT(tc_128x64x32_s3, 128, 64, 32, 3, 2, 2, false)
TC_VARIANT(tc_64x128x32_s3, 64, 128, 32, 3, 2, 2, false)
TC_VARIANT(tc_128x64x64_s3, 128, 64, 64, 3, 2, 2, false)
TC_VARIANT(tc_128x128x32_s3, 128, 128, 32, 3, 2, 4, false)
TC_VARIANT(tc_128x128x32_s4, 128, 128, 32, 4, 2, 4, false)
TC_VARIANT(tc_128x128x64_s2, 128, 128, 64, 2, 2, 4, false)
TC_VARIANT(tc_128x256x32_s3, 128, 256, 32, 3, 2, 4, false)
TC_VARIANT(tc_256x128x32_s3, 256, 128, 32, 3, 4, 2, false)
TC_VARIANT(tc_32x128x32_s4, 32, 128, 32, 4, 1, 4, false)
// split-K members (grid z = number of splits; names end in _k<splits>; the host launches splitk_reduce afterwards)
TC_VARIANT(tc_64x64x32_s3_k2, 64, 64, 32, 3, 2, 2, true)
TC_VARIANT(tc_64x64x32_s3_k3, 64, 64, 32, 3, 2, 2, true)
TC_VARIANT(tc_64x64x32_s3_k4, 64, 64, 32, 3, 2, 2, true)
TC_VARIANT(tc_64x64x32_s4_k2, 64, 64, 32, 4, 2, 2, true)
TC_VARIANT(tc_64x64x32_s4_k3, 64, 64, 32, 4, 2, 2, true)
TC_VARIANT(tc_128x64x32_s3_k2, 128, 64, 32, 3, 2, 2, true)
TC_VARIANT(tc_128x64x32_s3_k3, 128, 64, 32, 3, 2, 2, true)
TC_VARIANT(tc_64x128x32_s3_k2, 64, 128, 32, 3, 2, 2, true)
// Small-M plain tiles (issue #55): 16/32-row M tiles and narrow N for prefill with M < 128. No split-K, so the
// k16 accumulation order (and therefore the bits) match the other plain tiles.
TC_VARIANT(tc_16x64x64_s4, 16, 64, 64, 4, 1, 2, false)
TC_VARIANT(tc_32x32x32_s6, 32, 32, 32, 6, 1, 1, false)
TC_VARIANT(tc_32x32x64_s4, 32, 32, 64, 4, 1, 1, false)
TC_VARIANT(tc_32x64x64_s4, 32, 64, 64, 4, 1, 2, false)
TC_VARIANT(tc_16x64x64_s6, 16, 64, 64, 6, 1, 2, false)
TC_VARIANT(tc_16x64x32_s8, 16, 64, 32, 8, 1, 2, false)
TC_VARIANT(tc_16x32x64_s8, 16, 32, 64, 8, 1, 1, false)
TC_VARIANT(tc_16x128x64_s4, 16, 128, 64, 4, 1, 4, false)
// Stage count and warp layout (gemm-tune pg1: the 3 blocks/SM of 2 stages and 4-warp 64x64 warp tiles are untested on the 2B/4B shapes)
TC_VARIANT(tc_128x64x32_s2, 128, 64, 32, 2, 2, 2, false)
TC_VARIANT(tc_64x128x32_s2, 64, 128, 32, 2, 2, 2, false)
TC_VARIANT(tc_64x64x32_s2, 64, 64, 32, 2, 2, 2, false)
TC_VARIANT(tc_128x128x32_s2, 128, 128, 32, 2, 2, 4, false)
TC_VARIANT(tc_128x128x32_s2w4, 128, 128, 32, 2, 2, 2, false)
TC_VARIANT(tc_128x128x32_s3w4, 128, 128, 32, 3, 2, 2, false)
TC_VARIANT(tc_128x64x32_s2w4m, 128, 64, 32, 2, 4, 1, false)
TC_VARIANT(tc_64x128x32_s2w4n, 64, 128, 32, 2, 1, 4, false)
// M=64 weight-stream tiles: BN=128 keeps more weight bytes in flight per KB of smem; deeper stages cover DRAM latency (plain K order).
TC_VARIANT(tc_64x32x32_s6, 64, 32, 32, 6, 2, 2, false)
TC_VARIANT(tc_64x128x32_s5, 64, 128, 32, 5, 2, 2, false)
TC_VARIANT(tc_64x128x32_s6, 64, 128, 32, 6, 2, 2, false)
TC_VARIANT(tc_64x128x32_s6w8, 64, 128, 32, 6, 2, 4, false)
TC_VARIANT(tc_64x128x64_s3, 64, 128, 64, 3, 2, 2, false)
// Same tiles with evict_first weight loads (bits unchanged; only the L2 policy differs).
#define TC_VARIANT_H(NAME, TM, TN, TK, NST, WM, WN)                                                             \
    extern "C" __global__ void __launch_bounds__(32 * WM * WN) NAME(const half* X, const half* W, half* Y,      \
                                                                    float* ws, int M, int N, int K) {            \
        gemm_tc_t<TM, TN, TK, NST, WM, WN, false, true>(X, W, Y, ws, M, N, K);                                   \
    }
TC_VARIANT_H(tc_64x64x32_s4_h, 64, 64, 32, 4, 2, 2)
TC_VARIANT_H(tc_64x128x32_s6_h, 64, 128, 32, 6, 2, 2)
// Deep BN=64 stages for N=2048 shapes (only 32 CTAs: each needs more weight bytes in flight), TK=64 with 8 warps.
TC_VARIANT(tc_64x64x32_s6, 64, 64, 32, 6, 2, 2, false)
TC_VARIANT(tc_64x64x32_s8, 64, 64, 32, 8, 2, 2, false)
TC_VARIANT(tc_64x64x64_s4, 64, 64, 64, 4, 2, 2, false)
TC_VARIANT(tc_64x128x64_s3w8, 64, 128, 64, 3, 2, 4, false)
TC_VARIANT_H(tc_64x64x32_s6_h, 64, 64, 32, 6, 2, 2)
TC_VARIANT_H(tc_64x128x64_s3_h, 64, 128, 64, 3, 2, 2)
// Round 3: more warps per SM at TK=64 (the 8-warp layout won), wider N tile, and narrow N tile for the N=2048 shapes.
TC_VARIANT(tc_64x128x64_s3w16, 64, 128, 64, 3, 4, 4, false)
TC_VARIANT(tc_64x256x64_s2w8, 64, 256, 64, 2, 2, 4, false)
TC_VARIANT(tc_64x32x64_s4, 64, 32, 64, 4, 2, 2, false)
TC_VARIANT(tc_64x64x64_s3w8, 64, 64, 64, 3, 2, 4, false)
TC_VARIANT(tc_128x192x64_s2w16, 128, 192, 64, 2, 4, 4, false)
// Tested and dropped: 128x128 / 128x256 / 256x128 tiles with split-K 2-4 reach 15.7 TFLOP/s on
// the narrow GEMMs, below the 17.9 of plain 64x64x32_s4 (the 8-warp kernels run one block per SM). See docs/FINDINGS.md F26.

// ---- Fused gate+up GEMM with SwiGLU epilogue (prefill MLP): Y[M,N] = silu(X Wg^T) * (X Wu^T), fp16 in and out, sm_80+ ----
// Both products sum like gemm_tc_t. The epilogue rounds gate and up to fp16 as the unfused path does (gemm stores them), so both paths give
// the same bits and the tuner may pick either. A stage loads the gate and up tiles of the same N range together.
// Block tile TM x TN of the N = intermediate outputs. Dynamic smem = NST * (TM + 2 * TN) * (TK + 8) * 2 bytes.
// Requires K % TK == 0, N even.
template <int TM, int TN, int TK, int NST, int WM, int WN>
__device__ __forceinline__ void gemm_dual_t(const half* X, const half* Wg, const half* Wu, half* Y, int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NT = 32 * WM * WN, LD = TK + 8, MI = TM / WM / 16, NJ = TN / WN / 8, CH = TK / 8;
    static_assert(NJ % 2 == 0 && MI >= 1, "warp tile must be a multiple of 16x16");
    extern __shared__ __align__(16) unsigned char smraw[];
    half* As = (half*)smraw;
    half* Bg = As + NST * TM * LD;
    half* Bu = Bg + NST * TN * LD;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int wm = warp % WM, wn = warp / WM;
    int m0 = blockIdx.y * TM, n0 = blockIdx.x * TN;
    float accg[MI][NJ][4], accu[MI][NJ][4];
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) accg[i][j][e] = accu[i][j][e] = 0.f;
    uint32_t pg[MI][NJ][2], pu[MI][NJ][2];  // the open fp16 sums
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++) pg[i][j][0] = pg[i][j][1] = pu[i][j][0] = pu[i][j][1] = 0;
    auto close = [&]() {
#pragma unroll
        for (int i = 0; i < MI; i++)
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                add_half4(accg[i][j], pg[i][j]); add_half4(accu[i][j], pu[i][j]);
                pg[i][j][0] = pg[i][j][1] = pu[i][j][0] = pu[i][j][1] = 0;
            }
    };
    int KT = K / TK;
    constexpr int XC = (TM * CH + NT - 1) / NT, WC = (TN * CH + NT - 1) / NT;
    // The widest tile keeps offsets for its rows of X: with pointers it has 8 registers more and the 2B lost 0.3% at 512 tokens (#168). Narrow ones spill with offsets.
    constexpr bool OFF = TM == 256;
    const half* xs[OFF ? 1 : XC];
    int xo[OFF ? XC : 1];
    size_t wo[WC];  // gate and up share a row's offset
#pragma unroll
    for (int i = 0; i < XC; i++) { const int c = tid + i * NT, gm = m0 + c / CH; const int at = (gm < M ? gm : 0) * K + c % CH * 8; if constexpr (OFF) xo[i] = at; else xs[i] = X + at; }
#pragma unroll
    for (int i = 0; i < WC; i++) { const int c = tid + i * NT, gn = n0 + c / CH; wo[i] = (size_t)(gn < N ? gn : 0) * K + c % CH * 8; }
    auto load = [&](int stage, int kt) {
        int k0 = kt * TK;
        half* a = As + stage * TM * LD;
        half* bg = Bg + stage * TN * LD;
        half* bu = Bu + stage * TN * LD;
#pragma unroll
        for (int i = 0; i < XC; i++) {
            const int c = tid + i * NT;
            if (TM * CH % NT == 0 || c < TM * CH) {
                const half* from; if constexpr (OFF) from = X + xo[i] + k0; else from = xs[i] + k0;
                cp_async16(smem_u32(&a[c / CH * LD + c % CH * 8]), from, m0 + c / CH < M);
            }
        }
#pragma unroll
        for (int i = 0; i < WC; i++) {
            const int c = tid + i * NT;
            if (TN * CH % NT == 0 || c < TN * CH) {
                const bool ok = n0 + c / CH < N;
                const size_t off = wo[i] + k0;
                cp_async16(smem_u32(&bg[c / CH * LD + c % CH * 8]), Wg + off, ok);
                cp_async16(smem_u32(&bu[c / CH * LD + c % CH * 8]), Wu + off, ok);
            }
        }
    };
#pragma unroll
    for (int s = 0; s < NST - 1; s++) { if (s < KT) load(s, s); cp_commit(); }
    for (int kt = 0; kt < KT; kt++) {
        cp_wait_n<NST - 2>();
        __syncthreads();
        if (kt + NST - 1 < KT) load((kt + NST - 1) % NST, kt + NST - 1);
        cp_commit();
        const half* a = As + (kt % NST) * TM * LD;
        const half* bg = Bg + (kt % NST) * TN * LD;
        const half* bu = Bu + (kt % NST) * TN * LD;
#pragma unroll
        for (int ks = 0; ks < TK; ks += 16) {
            uint32_t af[MI][4], gf[NJ][2], uf[NJ][2];
#pragma unroll
            for (int mi = 0; mi < MI; mi++) {
                int row = wm * (TM / WM) + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                ldmatrix_x4(af[mi], smem_u32(&a[row * LD + ks + (lane >> 4) * 8]));
            }
#pragma unroll
            for (int nj = 0; nj < NJ / 2; nj++) {
                int n = wn * (TN / WN) + nj * 16 + ((lane >> 4) & 1) * 8 + (lane & 7);
                uint32_t r[4];
                ldmatrix_x4(r, smem_u32(&bg[n * LD + ks + ((lane >> 3) & 1) * 8]));
                gf[nj * 2][0] = r[0]; gf[nj * 2][1] = r[1]; gf[nj * 2 + 1][0] = r[2]; gf[nj * 2 + 1][1] = r[3];
                ldmatrix_x4(r, smem_u32(&bu[n * LD + ks + ((lane >> 3) & 1) * 8]));
                uf[nj * 2][0] = r[0]; uf[nj * 2][1] = r[1]; uf[nj * 2 + 1][0] = r[2]; uf[nj * 2 + 1][1] = r[3];
            }
#pragma unroll
            for (int mi = 0; mi < MI; mi++)
#pragma unroll
                for (int nj = 0; nj < NJ; nj++) { mma16816h_add(pg[mi][nj], af[mi], gf[nj]); mma16816h_add(pu[mi][nj], af[mi], uf[nj]); }
            if (((kt * TK + ks) & 63) == 48) close();
        }
    }
    if ((KT * TK) & 63) close();
    auto act = [&](const float* g, const float* u) { return __floats2half2_rn(silu(rh(g[0])) * rh(u[0]), silu(rh(g[1])) * rh(u[1])); };
#pragma unroll
    for (int mi = 0; mi < MI; mi++)
#pragma unroll
        for (int nj = 0; nj < NJ; nj++) {
            int row = m0 + wm * (TM / WM) + mi * 16 + (lane >> 2);
            int col = n0 + wn * (TN / WN) + nj * 8 + (lane & 3) * 2;
            if (col < N) {
                if (row < M) *(__half2*)(Y + (size_t)row * N + col) = act(accg[mi][nj], accu[mi][nj]);
                if (row + 8 < M) *(__half2*)(Y + (size_t)(row + 8) * N + col) = act(accg[mi][nj] + 2, accu[mi][nj] + 2);
            }
        }
#endif
}
#define DUAL_VARIANT(NAME, TM, TN, TK, NST, WM, WN)                                                                    \
    extern "C" __global__ void __launch_bounds__(32 * WM * WN) NAME(const half* X, const half* Wg, const half* Wu, half* Y, \
                                                                     int M, int N, int K) {                            \
        gemm_dual_t<TM, TN, TK, NST, WM, WN>(X, Wg, Wu, Y, M, N, K);                                                    \
    }
DUAL_VARIANT(dual_128x64x32_s2, 128, 64, 32, 2, 2, 2)
DUAL_VARIANT(dual_64x64x32_s2, 64, 64, 32, 2, 2, 2)
DUAL_VARIANT(dual_128x32x32_s2, 128, 32, 32, 2, 2, 1)
DUAL_VARIANT(dual_128x64x32_s3, 128, 64, 32, 3, 2, 2)
// 64-row fused tiles with deeper stages (two weight streams per stage: gate and up).
DUAL_VARIANT(dual_64x64x32_s4, 64, 64, 32, 4, 2, 2)
DUAL_VARIANT(dual_64x64x32_s6, 64, 64, 32, 6, 2, 2)
DUAL_VARIANT(dual_64x128x32_s3, 64, 128, 32, 3, 2, 4)
DUAL_VARIANT(dual_64x64x32_s3, 64, 64, 32, 3, 2, 2)
DUAL_VARIANT(dual_64x64x64_s3, 64, 64, 64, 3, 2, 2)
DUAL_VARIANT(dual_64x128x64_s2, 64, 128, 64, 2, 2, 4)
DUAL_VARIANT(dual_64x128x64_s2w16, 64, 128, 64, 2, 4, 4)
DUAL_VARIANT(dual_128x96x64_s2w12, 128, 96, 64, 2, 4, 3)
DUAL_VARIANT(dual_128x64x64_s2w8, 128, 64, 64, 2, 2, 4)
DUAL_VARIANT(dual_256x64x32_s2w8, 256, 64, 32, 2, 4, 2)

// y[i] = sum_z ws[z][i] with the splits added in z order, two elements per thread (M*N is even).
extern "C" __global__ void splitk_reduce(const float* __restrict__ ws, half* __restrict__ y, int M, int N, int splits) {
    size_t n2 = (size_t)M * N / 2;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n2; i += (size_t)gridDim.x * blockDim.x) {
        float2 acc = ((const float2*)ws)[i];
        for (int z = 1; z < splits; z++) {
            float2 v = ((const float2*)ws)[(size_t)z * n2 + i];
            acc.x += v.x;
            acc.y += v.y;
        }
        ((__half2*)y)[i] = __floats2half2_rn(acc.x, acc.y);
    }
}

// ---- dn_scan family: NS column slices per head (grid 16 x NS), widths chosen so the block count fits the SMs ----
// v3 used 4 slices of 32 columns: 64 blocks, 3 resident per SM, so 8 SMs held 3 blocks and 20 held 2 and the busiest SM
// ran 21% longer than the average (Nsight, docs/FINDINGS.md F23). NS = 5 (28,28,24,24,24) gives 80 blocks, NS = 7
// (20 x4, 16 x3) gives 112 = 4 per SM on a 28-SM GPU. Columns of S are independent, so every NS gives bit-identical output.
// Threads = 64/RT row groups x (width/4) column groups, sized for the widest slice; narrower slices idle the extra threads.
// NS = 3 and 6 and the RT = 2 kernel (2 rows per thread instead of 4) are for cards with an SM for every block. There a chunk takes as long as one
// block needs for it, so the count of blocks has to stay under the SM count: 48 and 96 blocks for 16 heads, 96 and 192 for 32 (FINDINGS F43).
// Shared memory is Ss[128][MW] + Vn[64][MW] + 8 KB A tile + 256 B; the A tile is register-prefetched one step ahead.
#define SC_NT 14  // tiles per chunk: 4 (w) + 4 (q) + 2 (Aq) + 4 (k, 16 tokens each)
constexpr __host__ __device__ int scan_mw(int ns) { return ns == 3 ? 44 : ns == 4 ? 32 : ns == 5 ? 28 : ns == 6 ? 24 : ns == 7 ? 20 : 16; }
constexpr __host__ __device__ int scan_w(int ns, int s) {
    return ns == 3 ? (s < 2 ? 44 : 40) : ns == 4 ? 32 : ns == 5 ? (s < 2 ? 28 : 24) : ns == 6 ? (s < 2 ? 24 : 20) : ns == 7 ? (s < 4 ? 20 : 16) : 16;
}

template <int NS, int RT>
__device__ __forceinline__ void dn_scan_body(const float* __restrict__ qn, const float* __restrict__ kn,
                                             const float* __restrict__ u, const float* __restrict__ w,
                                             const float* __restrict__ Aq, const float* __restrict__ cumo,
                                             const float* __restrict__ clast, float* __restrict__ S,
                                             half* __restrict__ out, int T, int H,
                                             float* k0 = nullptr, int c0 = -1, float* k1 = nullptr, int c1 = -1) {
    constexpr int MW = scan_mw(NS), RG = 64 / RT, NT = RG * MW / 4, NJ = (512 + NT - 1) / NT;
    int h = blockIdx.x, sl = blockIdx.y, tid = threadIdx.x;
    int W = scan_w(NS, sl), col0 = 0;
    for (int j = 0; j < sl; j++) col0 += scan_w(NS, j);
    int NCG = W >> 2;
    bool act = tid < RG * NCG;
    int cg = act ? tid % NCG : 0, rg = act ? tid / NCG : 0;  // column group (4 cols), row group (rows rg + RG r)
    int nch = (T + 63) / 64;
    __shared__ __align__(16) float Ss[128][MW];
    __shared__ __align__(16) float Vn[64][MW];
    __shared__ __align__(16) float Tl[2048];
    __shared__ float cs[64];
    float* Sg = S + (size_t)h * DK * DK;
    for (int e = tid; e < 128 * W; e += NT) Ss[e / W][e % W] = Sg[(size_t)(e / W) * DK + col0 + (e % W)];
    int total = nch * SC_NT;
    float4 stage[NJ];
    auto gload = [&](int tg) {
        int ch = tg / SC_NT, m = tg % SC_NT, t0 = ch * 64, n = min(64, T - t0);
#pragma unroll
        for (int j = 0; j < NJ; j++) {
            int e = tid + j * NT;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (e < 512) {
                if (m < 8) {
                    int r = e >> 3, c4 = e & 7;
                    if (r < n) v = *(const float4*)&(m < 4 ? w : qn)[((size_t)h * T + t0 + r) * DK + (m & 3) * 32 + c4 * 4];
                } else if (m < 10) {
                    int r = e >> 3, c4 = e & 7;
                    v = *(const float4*)&Aq[(((size_t)h * nch + ch) * 64 + r) * 64 + (m - 8) * 32 + c4 * 4];
                } else {
                    int r = e >> 5, c4 = e & 31, tt = (m - 10) * 16 + r;
                    if (tt < n) v = *(const float4*)&kn[((size_t)h * T + t0 + tt) * DK + c4 * 4];
                }
            }
            stage[j] = v;
        }
    };
    auto gstore = [&](int tg) {
        int m = tg % SC_NT;
#pragma unroll
        for (int j = 0; j < NJ; j++) {
            int e = tid + j * NT;
            if (e < 512) {
                if (m < 10) {
                    int r = e >> 3, c4 = e & 7;
                    *(float4*)&Tl[r * 32 + ((c4 ^ (r & 7)) << 2)] = stage[j];
                } else {
                    *(float4*)&Tl[e << 2] = stage[j];  // row-major 16 x 128
                }
            }
        }
    };
    gload(0);
    gstore(0);
    __syncthreads();
    float acc[RT][4], o[RT][4], sa[2 * RT][4];
    for (int tg = 0; tg < total; tg++) {
        int ch = tg / SC_NT, m = tg % SC_NT, t0 = ch * 64, n = min(64, T - t0);
        if (tg + 1 < total) gload(tg + 1);
        if (m == 0) {
            if (tid < 64) cs[tid] = tid < n ? cumo[(size_t)h * T + t0 + tid] : 0.f;
#pragma unroll
            for (int r = 0; r < RT; r++)
#pragma unroll
                for (int c = 0; c < 4; c++) { acc[r][c] = 0.f; o[r][c] = 0.f; }
        }
        if (act) {
            if (m < 8) {  // P1 (w S -> acc) for m < 4, P2 (q S -> o) for 4 <= m < 8
                int kb = (m & 3) * 32;
                auto mm = [&](float (&cc)[RT][4]) {
#pragma unroll
                    for (int k4 = 0; k4 < 8; k4++) {
                        float4 av[RT];
#pragma unroll
                        for (int r = 0; r < RT; r++) av[r] = *(const float4*)&Tl[(rg + RG * r) * 32 + ((k4 ^ (rg & 7)) << 2)];
#pragma unroll
                        for (int q = 0; q < 4; q++) {
                            float4 bq = *(const float4*)&Ss[kb + k4 * 4 + q][cg * 4];
#pragma unroll
                            for (int r = 0; r < RT; r++) {
                                float a = q == 0 ? av[r].x : q == 1 ? av[r].y : q == 2 ? av[r].z : av[r].w;
                                cc[r][0] += a * bq.x; cc[r][1] += a * bq.y; cc[r][2] += a * bq.z; cc[r][3] += a * bq.w;
                            }
                        }
                    }
                };
                if (m < 4) mm(acc); else mm(o);
                if (m == 3) {  // v_new = u - w S
#pragma unroll
                    for (int r = 0; r < RT; r++) {
                        int row = rg + RG * r;
                        float4 uu = make_float4(0.f, 0.f, 0.f, 0.f);
                        if (row < n) uu = *(const float4*)&u[((size_t)h * T + t0 + row) * DK + col0 + cg * 4];
                        *(float4*)&Vn[row][cg * 4] = make_float4(uu.x - acc[r][0], uu.y - acc[r][1], uu.z - acc[r][2], uu.w - acc[r][3]);
                    }
                }
                if (m == 7) {  // rows of q carry e^cum: scale the product
#pragma unroll
                    for (int r = 0; r < RT; r++) {
                        int row = rg + RG * r;
                        float sc = row < n ? expf(cs[row]) : 0.f;
                        o[r][0] *= sc; o[r][1] *= sc; o[r][2] *= sc; o[r][3] *= sc;
                    }
                }
            } else if (m < 10) {  // P3: o += Aq v_new
                int jb = (m - 8) * 32;
#pragma unroll
                for (int k4 = 0; k4 < 8; k4++) {
                    float4 av[RT];
#pragma unroll
                    for (int r = 0; r < RT; r++) av[r] = *(const float4*)&Tl[(rg + RG * r) * 32 + ((k4 ^ (rg & 7)) << 2)];
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        float4 bq = *(const float4*)&Vn[jb + k4 * 4 + q][cg * 4];
#pragma unroll
                        for (int r = 0; r < RT; r++) {
                            float a = q == 0 ? av[r].x : q == 1 ? av[r].y : q == 2 ? av[r].z : av[r].w;
                            o[r][0] += a * bq.x; o[r][1] += a * bq.y; o[r][2] += a * bq.z; o[r][3] += a * bq.w;
                        }
                    }
                }
                if (m == 9) {
#pragma unroll
                    for (int r = 0; r < RT; r++) {
                        int row = rg + RG * r;
                        if (row < n) {
                            half* dst = out + (size_t)(t0 + row) * H * DK + h * DK + col0 + cg * 4;
                            dst[0] = f2h(o[r][0]); dst[1] = f2h(o[r][1]); dst[2] = f2h(o[r][2]); dst[3] = f2h(o[r][3]);
                        }
                    }
                }
            } else {  // P4: S = e^cum_last S + kdec^T v_new, thread tile 2 RT rows (k) x 4 cols, 16 tokens per tile
                float cl = clast[(size_t)h * nch + ch];
                if (m == 10) {
                    float ecl = expf(cl);
#pragma unroll
                    for (int r = 0; r < 2 * RT; r++) {
                        float4 sv = *(const float4*)&Ss[rg * 2 * RT + r][cg * 4];
                        sa[r][0] = sv.x * ecl; sa[r][1] = sv.y * ecl; sa[r][2] = sv.z * ecl; sa[r][3] = sv.w * ecl;
                    }
                }
                int tb = (m - 10) * 16;
#pragma unroll 4
                for (int ii = 0; ii < 16; ii++) {
                    float sc = expf(cl - cs[tb + ii]);  // kdec rows carry e^(cum_last - cum): fold into v_new (rows >= n have k = 0)
                    float4 bq = *(const float4*)&Vn[tb + ii][cg * 4];
                    bq.x *= sc; bq.y *= sc; bq.z *= sc; bq.w *= sc;
                    float4 a0 = *(const float4*)&Tl[ii * 128 + rg * 2 * RT];
                    float4 a1 = RT == 4 ? *(const float4*)&Tl[ii * 128 + rg * 2 * RT + 4] : a0;
                    float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
                    for (int r = 0; r < 2 * RT; r++) {
                        sa[r][0] += av[r] * bq.x; sa[r][1] += av[r] * bq.y; sa[r][2] += av[r] * bq.z; sa[r][3] += av[r] * bq.w;
                    }
                }
                if (m == SC_NT - 1) {
#pragma unroll
                    for (int r = 0; r < 2 * RT; r++) *(float4*)&Ss[rg * 2 * RT + r][cg * 4] = make_float4(sa[r][0], sa[r][1], sa[r][2], sa[r][3]);
                    // dn_scan_keep: the state after chunk c0 or c1 also goes to k0 or k1
                    float* keep = ch == c0 ? k0 : ch == c1 ? k1 : nullptr;
                    if (keep) {
#pragma unroll
                        for (int r = 0; r < 2 * RT; r++)
                            *(float4*)&keep[((size_t)h * DK + rg * 2 * RT + r) * DK + col0 + cg * 4] = make_float4(sa[r][0], sa[r][1], sa[r][2], sa[r][3]);
                    }
                }
            }
        }
        __syncthreads();  // everyone is done with Tl
        if (tg + 1 < total) gstore(tg + 1);
        __syncthreads();  // next tile (and any Ss / Vn / cs writes above) visible
    }
    for (int e = tid; e < 128 * W; e += NT) Sg[(size_t)(e / W) * DK + col0 + (e % W)] = Ss[e / W][e % W];
}

#define SCAN_VARIANT(NAME, NS, RT)                                                                                   \
    extern "C" __global__ void __launch_bounds__(64 / RT * scan_mw(NS) / 4) NAME(                                     \
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ u,                    \
        const float* __restrict__ w, const float* __restrict__ Aq, const float* __restrict__ cumo,                  \
        const float* __restrict__ clast, float* __restrict__ S, half* __restrict__ out, int T, int H) {            \
        dn_scan_body<NS, RT>(qn, kn, u, w, Aq, cumo, clast, S, out, T, H);                                           \
    }
SCAN_VARIANT(dn_scan, 4, 4)
SCAN_VARIANT(dn_scan_s5, 5, 4)
SCAN_VARIANT(dn_scan_s7, 7, 4)
SCAN_VARIANT(dn_scan_s8, 8, 4)
SCAN_VARIANT(dn_scan_s3, 3, 4)
SCAN_VARIANT(dn_scan_s6, 6, 4)
SCAN_VARIANT(dn_scan_s8r2, 8, 2)

// dn_scan that also keeps the state after up to two chunks (saved states, C03). The call is not cut and nothing is copied; its output and state are those of
// every SCAN_VARIANT, bit for bit (cache-test).
extern "C" __global__ void __launch_bounds__(64 / 4 * scan_mw(4) / 4) dn_scan_keep(
    const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ u,
    const float* __restrict__ w, const float* __restrict__ Aq, const float* __restrict__ cumo,
    const float* __restrict__ clast, float* __restrict__ S, half* __restrict__ out, int T, int H,
    float* k0, int c0, float* k1, int c1) {
    dn_scan_body<4, 4>(qn, kn, u, w, Aq, cumo, clast, S, out, T, H, k0, c0, k1, c1);
}

// ---- GEMV family for decode (t = 1): y[N] = W[N,K] x[K], fp16 in, fp32 accumulate ----
// The v0 kernel (`gemv`) stages x in shared memory and syncs before streaming W, and each launch pays about 6.5 us of ramp,
// prologue and drain on top of the DRAM time (nsys + Nsight, docs/FINDINGS.md F28). These variants keep x in registers as raw
// fp16 chunks, issue ALL weight loads of a row group first, then convert and accumulate. One warp handles RPW rows;
// lane l owns the 8-element chunks (j * 32 + l) * 8 for j < KC (K = KC * 256). The element-to-lane mapping and the
// per-lane accumulation order are identical to `gemv`, so every variant is bit-identical to it.
template <int WARPS, int RPW, int KC, bool F32 = false>
__device__ __forceinline__ void gemv_t(const half* __restrict__ x, const half* __restrict__ W, void* __restrict__ y, int N) {
    constexpr int K = KC * 256;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * WARPS + warp) * RPW;
    if (row0 >= N) return;
    uint4 wv[RPW][KC];
#pragma unroll
    for (int r = 0; r < RPW; r++)
#pragma unroll
        for (int j = 0; j < KC; j++) {
            int n = min(row0 + r, N - 1);
            wv[r][j] = __ldcs((const uint4*)(W + (size_t)n * K) + j * 32 + lane);  // streaming load: weights are read once
        }
    uint4 xv[KC];
#pragma unroll
    for (int j = 0; j < KC; j++) xv[j] = ((const uint4*)x)[j * 32 + lane];
    float acc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; r++) acc[r] = 0.f;
#pragma unroll
    for (int j = 0; j < KC; j++) {
        const half* xe = (const half*)&xv[j];
        float xf[8];
#pragma unroll
        for (int e = 0; e < 8; e++) xf[e] = h2f(xe[e]);
#pragma unroll
        for (int r = 0; r < RPW; r++) {
            const half* we = (const half*)&wv[r][j];
#pragma unroll
            for (int e = 0; e < 8; e++) acc[r] += h2f(we[e]) * xf[e];
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; r++) {
        float a = warp_sum(acc[r]);
        if (lane == 0 && row0 + r < N) {
            if constexpr (F32) ((float*)y)[row0 + r] = a; else ((half*)y)[row0 + r] = f2h(a);
        }
    }
}
#define GEMV_VARIANT(NAME, WARPS, RPW, KC)                                                                            \
    extern "C" __global__ void __launch_bounds__(32 * WARPS) NAME(const half* __restrict__ x, const half* __restrict__ W, \
                                                                 half* __restrict__ y, int N, int K) {               \
        gemv_t<WARPS, RPW, KC>(x, W, y, N);                                                                          \
    }
GEMV_VARIANT(gv_w8_r1_k4, 8, 1, 4)
GEMV_VARIANT(gv_w8_r2_k4, 8, 2, 4)
GEMV_VARIANT(gv_w4_r1_k4, 4, 1, 4)
GEMV_VARIANT(gv_w16_r1_k4, 16, 1, 4)
GEMV_VARIANT(gv_w8_r1_k8, 8, 1, 8)
GEMV_VARIANT(gv_w8_r2_k8, 8, 2, 8)
GEMV_VARIANT(gv_w4_r1_k8, 4, 1, 8)
GEMV_VARIANT(gv_w8_r1_k14, 8, 1, 14)
GEMV_VARIANT(gv_w4_r1_k14, 4, 1, 14)
// Fixed-K variants (kc = K / 256 in GEMV_VARIANTS): x preloaded in registers, the fastest on the K values they cover. The generic
// gemv_g variants above handle every other K, and autotune picks the faster one per shape.
GEMV_VARIANT(gv_w8_r1_k10, 8, 1, 10)
GEMV_VARIANT(gv_w4_r1_k10, 4, 1, 10)
GEMV_VARIANT(gv_w8_r1_k16, 8, 1, 16)
GEMV_VARIANT(gv_w4_r1_k16, 4, 1, 16)

// Decode MLP: gate and up GEMVs and SwiGLU in one launch. One warp computes row n of both matrices with the accumulation order
// of gemv_t above, rounds each to fp16 as the separate GEMV outputs were, then applies the same SwiGLU as `swiglu`: bit-identical
// to gemv(gate), gemv(up), swiglu.
template <int WARPS, int KC>
__device__ __forceinline__ void gemv_swiglu_t(const half* __restrict__ x, const half* __restrict__ Wg, const half* __restrict__ Wu, half* __restrict__ y, int N) {
    constexpr int K = KC * 256;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS + warp;
    if (row >= N) return;
    uint4 wg[KC], wu[KC];
#pragma unroll
    for (int j = 0; j < KC; j++) {
        wg[j] = __ldcs((const uint4*)(Wg + (size_t)row * K) + j * 32 + lane);
        wu[j] = __ldcs((const uint4*)(Wu + (size_t)row * K) + j * 32 + lane);
    }
    uint4 xv[KC];
#pragma unroll
    for (int j = 0; j < KC; j++) xv[j] = ((const uint4*)x)[j * 32 + lane];
    float ag = 0.f, au = 0.f;
#pragma unroll
    for (int j = 0; j < KC; j++) {
        const half* xe = (const half*)&xv[j];
        float xf[8];
#pragma unroll
        for (int e = 0; e < 8; e++) xf[e] = h2f(xe[e]);
        const half* ge = (const half*)&wg[j];
        const half* ue = (const half*)&wu[j];
#pragma unroll
        for (int e = 0; e < 8; e++) ag += h2f(ge[e]) * xf[e];
#pragma unroll
        for (int e = 0; e < 8; e++) au += h2f(ue[e]) * xf[e];
    }
    ag = warp_sum(ag);
    au = warp_sum(au);
    if (lane == 0) y[row] = f2h(silu(rh(ag)) * rh(au));
}
#define GEMV_SWIGLU(NAME, WARPS, KC)                                                                                  \
    extern "C" __global__ void __launch_bounds__(32 * WARPS) NAME(const half* __restrict__ x, const half* __restrict__ Wg, \
                                                                 const half* __restrict__ Wu, half* __restrict__ y, int N) { \
        gemv_swiglu_t<WARPS, KC>(x, Wg, Wu, y, N);                                                                   \
    }
GEMV_SWIGLU(gvs_w8_k4, 8, 4)
GEMV_SWIGLU(gvs_w8_k8, 8, 8)
GEMV_SWIGLU(gvs_w8_k10, 8, 10)

// fp32-output twins (name + "_f"): same loop and order, the final logits are not rounded.
#define GEMV_VARIANT_F(NAME, WARPS, RPW, KC)                                                                          \
    extern "C" __global__ void __launch_bounds__(32 * WARPS) NAME##_f(const half* __restrict__ x, const half* __restrict__ W, \
                                                                     float* __restrict__ y, int N, int K) {          \
        gemv_t<WARPS, RPW, KC, true>(x, W, y, N);                                                                    \
    }
GEMV_VARIANT_F(gv_w8_r1_k4, 8, 1, 4)
GEMV_VARIANT_F(gv_w8_r2_k4, 8, 2, 4)
GEMV_VARIANT_F(gv_w4_r1_k4, 4, 1, 4)
GEMV_VARIANT_F(gv_w16_r1_k4, 16, 1, 4)
GEMV_VARIANT_F(gv_w8_r1_k8, 8, 1, 8)
GEMV_VARIANT_F(gv_w8_r2_k8, 8, 2, 8)
GEMV_VARIANT_F(gv_w4_r1_k8, 4, 1, 8)
GEMV_VARIANT_F(gv_w8_r1_k14, 8, 1, 14)
GEMV_VARIANT_F(gv_w4_r1_k14, 4, 1, 14)
GEMV_VARIANT_F(gv_w8_r1_k10, 8, 1, 10)
GEMV_VARIANT_F(gv_w4_r1_k10, 4, 1, 10)
GEMV_VARIANT_F(gv_w8_r1_k16, 8, 1, 16)
GEMV_VARIANT_F(gv_w4_r1_k16, 4, 1, 16)
// ---- Several requests in one decode step (--slots) ----
// Row b of every buffer belongs to the request in slot `slot[b]`, whose position is `pos[b]`. Each row runs the arithmetic of the one-request kernels
// (the same bodies, or the same element-to-lane mapping and sum order as gemv_t), so its bits do not depend on the rows next to it.

// y[b][N] = W[N,K] x[b][K] for B rows: a weight is loaded once, and each row of x keeps its own sum. MATS = 2: gate and up with SwiGLU.
template <int B, int WARPS, int G, int MATS, bool F32>
__device__ __forceinline__ void gemv_b(const half* __restrict__ x, const half* __restrict__ W, const half* __restrict__ W2, void* __restrict__ y, int N, int K) {
    const int KC = K >> 8;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS + warp;
    if (row >= N) return;
    float acc[MATS][B];
#pragma unroll
    for (int r = 0; r < MATS; r++)
#pragma unroll
        for (int b = 0; b < B; b++) acc[r][b] = 0.f;
#pragma unroll 1
    for (int g0 = 0; g0 < KC; g0 += G) {
        uint4 wv[MATS][G];
#pragma unroll
        for (int r = 0; r < MATS; r++)
#pragma unroll
            for (int j = 0; j < G; j++)
                if (g0 + j < KC) wv[r][j] = __ldcs((const uint4*)((r ? W2 : W) + (size_t)row * K) + (g0 + j) * 32 + lane);
#pragma unroll
        for (int j = 0; j < G; j++) {
            if (g0 + j >= KC) break;
            float wf[MATS][8];
#pragma unroll
            for (int r = 0; r < MATS; r++) {
                const half* we = (const half*)&wv[r][j];
#pragma unroll
                for (int e = 0; e < 8; e++) wf[r][e] = h2f(we[e]);
            }
#pragma unroll
            for (int b = 0; b < B; b++) {
                uint4 xc = ((const uint4*)(x + (size_t)b * K))[(g0 + j) * 32 + lane];
                const half* xe = (const half*)&xc;
                float xf[8];
#pragma unroll
                for (int e = 0; e < 8; e++) xf[e] = h2f(xe[e]);
#pragma unroll
                for (int r = 0; r < MATS; r++)
#pragma unroll
                    for (int e = 0; e < 8; e++) acc[r][b] += wf[r][e] * xf[e];
            }
        }
    }
#pragma unroll
    for (int b = 0; b < B; b++) {
        float a = warp_sum(acc[0][b]);
        if constexpr (MATS == 2) {
            float u = warp_sum(acc[1][b]);
            if (lane == 0) ((half*)y)[(size_t)b * N + row] = f2h(silu(rh(a)) * rh(u));
        } else if (lane == 0) {
            if constexpr (F32) ((float*)y)[(size_t)b * N + row] = a; else ((half*)y)[(size_t)b * N + row] = f2h(a);
        }
    }
}
// shortcut: one tile per B (4 warps, 4 chunks of weights at a time; gate and up: 8 warps, 2 chunks), within 3% of the best on each 0.8B shape of the RTX
// 3050 and 3060 (S01 probe); time them at load when another card or model is slow
#define GEMV_BATCH(B)                                                                                                                                        \
    extern "C" __global__ void __launch_bounds__(128) gvb##B(const half* __restrict__ x, const half* __restrict__ W, half* __restrict__ y, int N, int K) {    \
        gemv_b<B, 4, 4, 1, false>(x, W, W, y, N, K);                                                                                                         \
    }                                                                                                                                                        \
    extern "C" __global__ void __launch_bounds__(128) gvb##B##_f(const half* __restrict__ x, const half* __restrict__ W, float* __restrict__ y, int N, int K) { \
        gemv_b<B, 4, 4, 1, true>(x, W, W, y, N, K);                                                                                                          \
    }                                                                                                                                                        \
    extern "C" __global__ void __launch_bounds__(256) gvbs##B(const half* __restrict__ x, const half* __restrict__ Wg, const half* __restrict__ Wu,          \
                                                             half* __restrict__ y, int N, int K) {                                                          \
        gemv_b<B, 8, 2, 2, false>(x, Wg, Wu, y, N, K);                                                                                                       \
    }
GEMV_BATCH(2)
GEMV_BATCH(3)
GEMV_BATCH(4)
GEMV_BATCH(5)
GEMV_BATCH(6)
GEMV_BATCH(7)
GEMV_BATCH(8)

// rope on [B, heads, 256]. grid (B * heads)
// `shift`: by slot, what the position of a token has beside its place in the text (pictures take fewer positions than tokens)
extern "C" __global__ void rope_s(half* x, int heads, const int* pos, const int* slot, const int* shift, const float* inv_freq, int rot) {
    int r = blockIdx.x, i = threadIdx.x;
    if (i >= rot / 2) return;
    rope_pair(x + (size_t)r * 256, i, pos[r / heads] + shift[slot[r / heads]], inv_freq, rot);
}

// grid (B, kvheads); kc[s], vc[s]: this layer's cache of slot s
extern "C" __global__ void kv_store_s(const half* k, const half* v, half* const* kc, half* const* vc, const int* pos, const int* slot, int maxlen, int kvheads) {
    int b = blockIdx.x, h = blockIdx.y, s = slot[b];
    kv_put(k, v, kc[s], vc[s], b, h, pos[b], maxlen, kvheads);
}

// Rows of up to 256 keys (the plain attention). grid (B, heads); dynamic smem: 256 floats.
extern "C" __global__ void attn_s(const half* q, half* const* kc, half* const* vc, half* out, const int* pos, const int* slot, int maxlen, int heads,
                                  int kvheads, float scale) {
    extern __shared__ float sm[];
    int b = blockIdx.x, h = blockIdx.y, L = pos[b] + 1, s = slot[b];
    if (L > 256) return;
    attn_row(q, kc[s], vc[s], out, b, h, L, maxlen, heads, kvheads, scale, sm);
}

// Rows of more than 256 keys (the split-KV pair): each row takes its own split count, as alone. grid (most splits of any row, B * groups of 4 query heads);
// `len`: the floats of `part` that belong to one row
extern "C" __global__ void __launch_bounds__(256) attn_dec_part_s(const half* q, half* const* kc, half* const* vc, float* part, const int* pos,
                                                                  const int* slot, int maxlen, int groups, int len, float scale, int per) {
    int b = blockIdx.y / groups, g = blockIdx.y % groups, L = pos[b] + 1, sl = slot[b];
    int splits = min((L + 255) / 256, 64);  // dec_splits in src/model.rs
    if (L <= 256 || (int)blockIdx.x >= splits) return;
    dec_split<false>(q + (size_t)b * groups * 4 * 256, kc[sl], vc[sl], part + (size_t)b * len, blockIdx.x, g, L, maxlen, splits, scale, per);
}
// grid (heads, B)
extern "C" __global__ void __launch_bounds__(256) attn_dec_merge_s(const float* part, half* out, const int* pos, int heads, int len) {
    int h = blockIdx.x, b = blockIdx.y, L = pos[b] + 1;
    if (L <= 256) return;
    dec_merge_head(part + (size_t)b * len, out + (size_t)b * heads * 256, h, min((L + 255) / 256, 64));
}

// conv_step per row; st[s]: this layer's conv state of slot s. grid (C / 256, B)
extern "C" __global__ void conv_step_s(const half* x, half* const* st, const float* w, half* out, const int* slot, int C) {
    int b = blockIdx.y;
    conv_one(x + (size_t)b * C, st[slot[b]], w, out + (size_t)b * C, C);
}

// conv_one for the rows of a step with guesses. Behind the state are the values in front of it, the newest first, one for each guess of the last step: `drop`
// guesses that were wrong are taken back with them. grid (C / 256, rows)
extern "C" __global__ void conv_step_d(const half* x, half* const* states, const float* w, half* out, const int* slot, const int* run, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, first = blockIdx.y, word = run[first], s = slot[first], B = word >> 8, drop = word & 255;
    if (c >= C || !B) return;
    x += (size_t)first * C;
    out += (size_t)first * C;
    half* st = states[s];
    half* lost = st + (size_t)C * 3 + c;
    // no array: with an index that changes it would lie in slow memory. `o`: what the tokens push out
    half s0 = st[c * 3], s1 = st[c * 3 + 1], s2 = st[c * 3 + 2], o0 = s0, o1 = s0, o2 = s0;
    for (int i = 0; i < drop; i++) { s2 = s1; s1 = s0; s0 = lost[(size_t)i * C]; }
    for (int b = 0; b < B; b++) {
        const half xv = x[(size_t)b * C + c];
        float acc = 0.f;
        acc += w[c * 4] * h2f(s0);
        acc += w[c * 4 + 1] * h2f(s1);
        acc += w[c * 4 + 2] * h2f(s2);
        acc += w[c * 4 + 3] * h2f(xv);
        out[(size_t)b * C + c] = f2h(silu(acc));
        o2 = o1; o1 = o0; o0 = s0; s0 = s1; s1 = s2; s2 = xv;
    }
    st[c * 3] = s0; st[c * 3 + 1] = s1; st[c * 3 + 2] = s2;
    if (B > 1) lost[0] = o0;
    if (B > 2) lost[C] = o1;
    if (B > 3) lost[(size_t)2 * C] = o2;
}

// deltanet_1 per row; ab: rows of `ld` values, a in the first half of a row and b in the second; S[s]: this layer's state of slot s. grid (H, B)
extern "C" __global__ void __launch_bounds__(128) deltanet_s(const half* qkv, const half* ab, const float* A_log, const float* dt_bias, float* const* S,
                                                             half* out, const int* slot, int H, int Hk, int ld) {
    int b = blockIdx.y;
    delta_token<false>(qkv + (size_t)b * (2 * Hk + H) * DK, ab + (size_t)b * ld, ab + (size_t)b * ld + ld / 2, A_log, dt_bias, S[slot[b]],
                       out + (size_t)b * H * DK, H, Hk, blockIdx.x);
}
// For the rows of a step with guesses. grid (H, rows)
extern "C" __global__ void __launch_bounds__(128) deltanet_d(const half* qkv, const half* ab, const float* A_log, const float* dt_bias, float* const* S, half* out,
                                                             const int* slot, const int* run, int H, int Hk, int ld) {
    const int b = blockIdx.y, word = run[b], s = slot[b], B = word >> 8, drop = word & 255;
    if (!B) return;
    float* st = S[s];
    qkv += (size_t)b * (2 * Hk + H) * DK;
    ab += (size_t)b * ld;
    out += (size_t)b * H * DK;
    if (B == 1 && delta_token<false, true>(qkv, ab, ab + ld / 2, A_log, dt_bias, st, out, H, Hk, blockIdx.x, 1, drop)) return;
    delta_token<true>(qkv, ab, ab + ld / 2, A_log, dt_bias, st, out, H, Hk, blockIdx.x, B, drop, ld);
}

// Any K % 256 == 0, read at runtime (KC = K / 256). Same element-to-lane mapping and the same per-lane accumulation order as `gemv`
// (chunks j ascending, elements e ascending), so the output is bit-identical. Weights are loaded and consumed in groups of G chunks
// and x is read per chunk, so KC uint4 chunks never have to be live at once; the last group may be partial (KC % G chunks).
template <int WARPS, int RPW, int G, bool F32 = false>
__device__ __forceinline__ void gemv_g(const half* __restrict__ x, const half* __restrict__ W, void* __restrict__ y, int N, int K) {
    const int KC = K >> 8;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * WARPS + warp) * RPW;
    if (row0 >= N) return;
    float acc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; r++) acc[r] = 0.f;
#pragma unroll
    for (int g0 = 0; g0 < KC; g0 += G) {
        uint4 wv[RPW][G];
#pragma unroll
        for (int r = 0; r < RPW; r++)
#pragma unroll
            for (int j = 0; j < G; j++) {
                int n = min(row0 + r, N - 1);
                if (g0 + j < KC) wv[r][j] = __ldcs((const uint4*)(W + (size_t)n * K) + (g0 + j) * 32 + lane);
            }
#pragma unroll
        for (int j = 0; j < G; j++) {
            if (g0 + j >= KC) break;
            uint4 xc = ((const uint4*)x)[(g0 + j) * 32 + lane];
            const half* xe = (const half*)&xc;
            float xf[8];
#pragma unroll
            for (int e = 0; e < 8; e++) xf[e] = h2f(xe[e]);
#pragma unroll
            for (int r = 0; r < RPW; r++) {
                const half* we = (const half*)&wv[r][j];
#pragma unroll
                for (int e = 0; e < 8; e++) acc[r] += h2f(we[e]) * xf[e];
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; r++) {
        float a = warp_sum(acc[r]);
        if (lane == 0 && row0 + r < N) {
            if constexpr (F32) ((float*)y)[row0 + r] = a; else ((half*)y)[row0 + r] = f2h(a);
        }
    }
}
// Instances over (WARPS, RPW, G) only; the fp32-output twin (name + "_f") keeps the same loop and order and does not round.
#define GEMV_VARIANT_G(NAME, WARPS, RPW, G)                                                                           \
    extern "C" __global__ void __launch_bounds__(32 * WARPS) NAME(const half* __restrict__ x, const half* __restrict__ W, \
                                                                 half* __restrict__ y, int N, int K) {               \
        gemv_g<WARPS, RPW, G>(x, W, y, N, K);                                                                        \
    }                                                                                                                 \
    extern "C" __global__ void __launch_bounds__(32 * WARPS) NAME##_f(const half* __restrict__ x, const half* __restrict__ W, \
                                                                     float* __restrict__ y, int N, int K) {          \
        gemv_g<WARPS, RPW, G, true>(x, W, y, N, K);                                                                  \
    }
GEMV_VARIANT_G(gvk_w8_r1_g8, 8, 1, 8)
GEMV_VARIANT_G(gvk_w8_r1_g12, 8, 1, 12)
GEMV_VARIANT_G(gvk_w8_r2_g8, 8, 2, 8)
GEMV_VARIANT_G(gvk_w8_r2_g12, 8, 2, 12)
GEMV_VARIANT_G(gvk_w4_r1_g8, 4, 1, 8)
GEMV_VARIANT_G(gvk_w4_r1_g12, 4, 1, 12)
GEMV_VARIANT_G(gvk_w4_r2_g8, 4, 2, 8)
GEMV_VARIANT_G(gvk_w16_r1_g8, 16, 1, 8)

// ---- Decode with the quantized weights of a GGUF file ----
// A Q4_K, Q5_K or Q6_K matrix [N, K] (K a multiple of 256) is stored in planes by `to_planes`, with the bytes of the file and S = K / 256 blocks per row:
//   nib [N][S][128]       bits 0 to 3 of the weights
//   hi  [N][S][32 or 64]  Q5_K: bit 4; Q6_K: bits 4 and 5
//   hdr [N][S][16]        Q4_K, Q5_K: d, dmin and the 6-bit scales and mins, as in the file; Q6_K: the 16 int8 scales
//   d   [N][S]            Q6_K: fp16 d
// So a warp reads 2048 weights of a row (a unit; the last one of a row can have fewer) with a few wide loads: lane l gets weights 64 l to 64 l + 63 as four groups g of 16, from block l / 4.
struct QMat { const uint4* nib; const char* hi; const char* hdr; const half* d; };
template <int T> FD QMat q_mat(const char* w, size_t blocks) {
    if constexpr (T == 8) return {(const uint4*)w, nullptr, w + blocks * 256, nullptr};  // hdr: the scales
    constexpr size_t H = T == 13 ? 160 : T == 14 ? 192 : 128;  // bytes per block before hdr
    return {(const uint4*)w, w + blocks * 128, w + blocks * H, (const half*)(w + blocks * (H + 16))};
}
template <int T> struct QLane { uint4 n0, n1, hi, hdr; };
template <int T> FD void q_load(QLane<T>& q, const QMat& m, size_t row, int S, int u, int lane) {
    const uint4* n = m.nib + row * S * 8 + u * 64 + lane;
    const size_t at = row * S * 4 + u * 32 + lane, block = row * S + u * 8 + lane / 4;
    q.n0 = __ldcs(n); q.n1 = __ldcs(n + q_lanes(S, u));
    if constexpr (T == 13) { const uint2 h = __ldcs((const uint2*)m.hi + at); q.hi.x = h.x; q.hi.y = h.y; }
    if constexpr (T == 14) {
        q.hi = __ldcs((const uint4*)m.hi + at);
        q.hdr.x = __ldcs((const uint*)m.hdr + at);
        q.hdr.y = __ldcs((const unsigned short*)m.d + block);
    } else q.hdr = __ldcs((const uint4*)m.hdr + block);
}
// Weights 4 i to 4 i + 3 of the lane's group G, one per byte. G is a template argument so that the lane's words stay in registers.
template <int T, int G> FD uint q_four(const QLane<T>& q, int i) {
    const uint4& n = G & 1 ? q.n1 : q.n0;
    uint v = ((&n.x)[i] >> (G & 2 ? 4 : 0)) & 0x0f0f0f0fu;
    if constexpr (T == 13) v |= (((G & 1 ? q.hi.y : q.hi.x) >> ((G & 2) * 2 + i)) & 0x01010101u) << 4;
    if constexpr (T == 14) v |= (((G == 0 ? q.hi.x : G == 2 ? q.hi.y : G == 1 ? q.hi.z : q.hi.w) >> (2 * i)) & 0x03030303u) << 4;
    return v;
}
// Scales and mins, one per byte: a weight is d * scale * q - dmin * min, or d * scale * (q - 32) in Q6_K. In Q4_K and Q5_K groups 0, 1 use byte 0 and
// groups 2, 3 byte 1.
FD void q_scales(const uint4& hdr, int lane, uint& sc, uint& mn) {
    const int sh = 16 * (lane & 1);
    const uint a = hdr.y >> sh, b = hdr.z >> sh, c = hdr.w >> sh;
    sc = lane & 2 ? (c & 0x0f0fu) | ((a >> 2) & 0x3030u) : a & 0x3f3fu;
    mn = lane & 2 ? ((c >> 4) & 0x0f0fu) | ((b >> 2) & 0x3030u) : b & 0x3f3fu;
}
FD float q_half(uint bits) { half d; *(unsigned short*)&d = (unsigned short)bits; return h2f(d); }
// the lane's 64 weights, with the rounding of ggml_value
template <int T, int G> FD void q_values16(const QLane<T>& q, int lane, float* v) {
    uint sc, mn;
    if constexpr (T != 14) q_scales(q.hdr, lane, sc, mn);
#pragma unroll
    for (int j = 0; j < 16; j++) {
        const float w = (float)(unsigned char)(q_four<T, G>(q, j / 4) >> (8 * (j % 4)));
        if constexpr (T == 14) v[G * 16 + j] = q_half(q.hdr.y) * (float)(signed char)(q.hdr.x >> (8 * G)) * (w - 32.f);
        else v[G * 16 + j] = q_half(q.hdr.x) * (float)(unsigned char)(sc >> (G / 2 * 8)) * w - q_half(q.hdr.x >> 16) * (float)(unsigned char)(mn >> (G / 2 * 8));
    }
}
template <int T> FD void q_values(const QLane<T>& q, int lane, float* v) {
    q_values16<T, 0>(q, lane, v); q_values16<T, 1>(q, lane, v); q_values16<T, 2>(q, lane, v); q_values16<T, 3>(q, lane, v);
}
template <int T, int G> FD float q_sum(const QLane<T>& q, const float* x) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint v = q_four<T, G>(q, i);
#pragma unroll
        for (int b = 0; b < 4; b++) s += (float)(unsigned char)(v >> (8 * b)) * x[G * 16 + i * 4 + b];
    }
    return s;
}
// The scales applied to the sum of the lane's weights times x in each group (s), and to the sum of x in it (xs): not to single weights.
template <int T> FD float q_scaled(const QLane<T>& q, int lane, const float* s, const float* xs) {
    if constexpr (T == 14) {
        float a = 0.f;
#pragma unroll
        for (int g = 0; g < 4; g++) a += (float)(signed char)(q.hdr.x >> (8 * g)) * (s[g] - 32.f * xs[g]);
        return q_half(q.hdr.y) * a;
    } else {
        uint sc, mn; q_scales(q.hdr, lane, sc, mn);
        const float p = (float)(sc & 255u) * (s[0] + s[1]) + (float)(sc >> 8) * (s[2] + s[3]);
        const float z = (float)(mn & 255u) * (xs[0] + xs[1]) + (float)(mn >> 8) * (xs[2] + xs[3]);
        return q_half(q.hdr.x) * p - q_half(q.hdr.x >> 16) * z;
    }
}
// Dot product of the lane's weights and x
template <int T> FD float q_dot(const QLane<T>& q, int lane, const float* x, const float* xs) {
    const float s[4] = {q_sum<T, 0>(q, x), q_sum<T, 1>(q, x), q_sum<T, 2>(q, x), q_sum<T, 3>(q, x)};
    return q_scaled<T>(q, lane, s, xs);
}
FD void q_x(const half* x, int u, int lane, float* xf, float* xs) {
#pragma unroll
    for (int c = 0; c < 8; c++) {
        const uint4 v = ((const uint4*)(x + u * 2048 + lane * 64))[c];
#pragma unroll
        for (int e = 0; e < 8; e++) xf[c * 8 + e] = h2f(((const half*)&v)[e]);
    }
#pragma unroll
    for (int g = 0; g < 4; g++) {
        xs[g] = 0.f;
#pragma unroll
        for (int e = 0; e < 16; e++) xs[g] += xf[g * 16 + e];
    }
}
FD void q_put(void* y, int f32, int row, float v) { if (f32) ((float*)y)[row] = v; else ((half*)y)[row] = f2h(v); }
template <int T, int R> FD void q_group(QLane<T>* q, const QMat& m, int row, int hi, int S, int u, int lane) {
#pragma unroll
    for (int r = 0; r < R; r++) q_load<T>(q[r], m, min(row + r, hi - 1), S, u, lane);
}
// Rows [lo, hi) of a matrix of N rows and U units. The block's warps take groups of R rows in turn, and a warp loads its next group before it computes the
// current one. With U > 1 each warp keeps one unit of x and does that part of its rows; the parts of a row are added in unit order.
template <int T, int W, int U, int R> FD void q_rows(const half* x, const char* w, void* y, int f32, int N, int lo, int hi) {
    const int lane = threadIdx.x & 31, v = (threadIdx.x >> 5) / U, u = (threadIdx.x >> 5) % U;
    const QMat m = q_mat<T>(w, (size_t)N * U * 8);
    extern __shared__ float part[];
    QLane<T> q[R], ahead[R];
    int row = lo + v * R;
    if (row < hi) {
        q_group<T, R>(q, m, row, hi, U * 8, u, lane);
        float xf[64], xs[4]; q_x(x, u, lane, xf, xs);
#pragma unroll 1
        for (;;) {
            const int next = row + W / U * R;
            if (next < hi) q_group<T, R>(ahead, m, next, hi, U * 8, u, lane);
#pragma unroll
            for (int r = 0; r < R; r++) {
                const float a = warp_sum(q_dot<T>(q[r], lane, xf, xs));
                if (lane == 0 && row + r < hi) { if constexpr (U > 1) part[(row - lo + r) * U + u] = a; else q_put(y, f32, row + r, a); }
            }
            if (next >= hi) break;
#pragma unroll
            for (int r = 0; r < R; r++) q[r] = ahead[r];
            row = next;
        }
    }
    if constexpr (U > 1) {
        __syncthreads();
        for (int i = threadIdx.x; i < hi - lo; i += W * 32) {
            float a = part[i * U];
#pragma unroll
            for (int k = 1; k < U; k++) a += part[i * U + k];
            q_put(y, f32, lo + i, a);
        }
    }
}
// The same for an fp16 matrix (in_a | in_b, 32 rows) and B <= 8 rows of x: one warp per row of W. y[b * N + row].
template <int W, int K> FD void q_rows_fp16(const half* x, const half* w, void* y, int f32, int N, int lo, int hi, int B) {
    const int lane = threadIdx.x & 31;
    for (int row = lo + (threadIdx.x >> 5); row < hi; row += W) {
        float a[8] = {};
        for (int j = lane; j < K / 8; j += 32) {
            const uint4 p = __ldcs((const uint4*)w + (size_t)row * (K / 8) + j);
#pragma unroll
            for (int b = 0; b < 8; b++) {
                if (b >= B) break;
                const uint4 q = ((const uint4*)x)[(size_t)b * (K / 8) + j];
#pragma unroll
                for (int e = 0; e < 8; e++) a[b] += h2f(((const half*)&p)[e]) * h2f(((const half*)&q)[e]);
            }
        }
#pragma unroll
        for (int b = 0; b < 8; b++) {
            if (b >= B) break;
            const float v = warp_sum(a[b]);
            if (lane == 0) q_put(y, f32, b * N + row, v);
        }
    }
}
// Up to three matrices that read the same x in one launch: blocks [end[i - 1], end[i]) do matrix i, with its rows split evenly over them. type: 1 = fp16.
struct QDims { int type[3], n[3], end[3], f32, first; };  // first: only that many rows of each, 0 for all
// What this block does: rows [lo, hi) of matrix w, whole groups of `step` rows.
struct QPart { const char* w; void* y; int N, type, lo, hi; };
FD QPart q_part(const char* w0, const char* w1, const char* w2, void* y0, void* y1, void* y2, const QDims& d, int step) {
    const int b = blockIdx.x, i = b < d.end[0] ? 0 : b < d.end[1] ? 1 : 2;
    // no index into d: that would copy it to the stack
    const int N = i == 0 ? d.n[0] : i == 1 ? d.n[1] : d.n[2], type = i == 0 ? d.type[0] : i == 1 ? d.type[1] : d.type[2];
    const int first = i == 0 ? 0 : i == 1 ? d.end[0] : d.end[1], blocks = (i == 0 ? d.end[0] : i == 1 ? d.end[1] : d.end[2]) - first;
    const int groups = (d.first ? d.first : N) / step;
    const int lo = (int)((long)groups * (b - first) / blocks) * step, hi = (int)((long)groups * (b - first + 1) / blocks) * step;
    return {i == 0 ? w0 : i == 1 ? w1 : w2, i == 0 ? y0 : i == 1 ? y1 : y2, N, type, lo, hi};
}
template <int W, int U, int R> FD void q_gemv(const half* x, const char* w0, const char* w1, const char* w2, void* y0, void* y1, void* y2, const QDims& d) {
    const QPart p = q_part(w0, w1, w2, y0, y1, y2, d, 1);
    if (p.type == 12) q_rows<12, W, U, R>(x, p.w, p.y, d.f32, p.N, p.lo, p.hi);
    else if (p.type == 13) q_rows<13, W, U, R>(x, p.w, p.y, d.f32, p.N, p.lo, p.hi);
    else if (p.type == 14) q_rows<14, W, U, R>(x, p.w, p.y, d.f32, p.N, p.lo, p.hi);
    else q_rows_fp16<W, U * 2048>(x, (const half*)p.w, p.y, d.f32, p.N, p.lo, p.hi, 1);
}
// Gate and up (Q4_K, K = 2048) and SwiGLU in one launch, with the rounding of the separate kernels
template <int W, int R> FD void q_swiglu(const half* x, const char* wg, const char* wu, half* y, int N) {
    const int lane = threadIdx.x & 31, hi = (int)((long)N * (blockIdx.x + 1) / gridDim.x);
    const QMat mg = q_mat<12>(wg, (size_t)N * 8), mu = q_mat<12>(wu, (size_t)N * 8);
    QLane<12> g[R], u[R], g2[R], u2[R];
    int row = (int)((long)N * blockIdx.x / gridDim.x) + (threadIdx.x >> 5) * R;
    if (row >= hi) return;
    q_group<12, R>(g, mg, row, hi, 8, 0, lane); q_group<12, R>(u, mu, row, hi, 8, 0, lane);
    float xf[64], xs[4]; q_x(x, 0, lane, xf, xs);
#pragma unroll 1
    for (;;) {
        const int next = row + W * R;
        if (next < hi) { q_group<12, R>(g2, mg, next, hi, 8, 0, lane); q_group<12, R>(u2, mu, next, hi, 8, 0, lane); }
#pragma unroll
        for (int r = 0; r < R; r++) {
            const float a = warp_sum(q_dot<12>(g[r], lane, xf, xs)), b = warp_sum(q_dot<12>(u[r], lane, xf, xs));
            if (lane == 0 && row + r < hi) y[row + r] = f2h(silu(rh(a)) * rh(b));
        }
        if (next >= hi) return;
#pragma unroll
        for (int r = 0; r < R; r++) { g[r] = g2[r]; u[r] = u2[r]; }
        row = next;
    }
}
// Kernel names: warps per block (K = 2048) and rows per group. All of them give the same bits.
#define Q_ARGS const half* x, const char* w0, const char* w1, const char* w2, void* y0, void* y1, void* y2, QDims d
#define Q_VARIANT(NAME, W, R)                                                                                                       \
    extern "C" __global__ void __launch_bounds__(32 * W) q_gemv_##NAME(Q_ARGS) { q_gemv<W, 1, R>(x, w0, w1, w2, y0, y1, y2, d); }   \
    extern "C" __global__ void __launch_bounds__(48 * W) q_gemv3_##NAME(Q_ARGS) { q_gemv<W * 3 / 2, 3, R>(x, w0, w1, w2, y0, y1, y2, d); } \
    extern "C" __global__ void __launch_bounds__(32 * W) q_swiglu_##NAME(Q_ARGS) { q_swiglu<W, R>(x, w0, w1, (half*)y0, d.n[0]); }
Q_VARIANT(w8_r1, 8, 1)
Q_VARIANT(w4_r2, 4, 2)
// h = the embedding rows of the tokens, unpacked to fp32: one warp per token.
template <int T> FD void q_embed(const char* table, int tok, float* out, int N, int D) {
    const int lane = threadIdx.x, S = D / 256;
    const QMat m = q_mat<T>(table, (size_t)N * S);
    for (int u = 0; u * 32 + lane < S * 4; u++) {
        QLane<T> q; q_load<T>(q, m, tok, S, u, lane);
        float v[64]; q_values<T>(q, lane, v);
        for (int j = 0; j < 64; j++) out[u * 2048 + lane * 64 + j] = v[j];
    }
}
FD void q8_embed(const char* table, int tok, float* out, int N, int D) {
    for (int i = threadIdx.x; i < D / 8; i += 32) {
        const uint2 v = ((const uint2*)table)[q8_at(tok, D, i)];
        const float d = h2f(((const half*)(table + (size_t)N * D))[q8_scale_at(tok, D, i / 4)]);
        for (int e = 0; e < 8; e++) out[i * 8 + e] = d * (float)(((const uint8_t*)&v)[e] - 128);
    }
}
extern "C" __global__ void __launch_bounds__(32) embed_q(const char* table, const int* tok, float* out, int N, int D, int type) {
    out += (size_t)blockIdx.x * D;
    if (type == 8) q8_embed(table, tok[blockIdx.x], out, N, D);
    else if (type == 12) q_embed<12>(table, tok[blockIdx.x], out, N, D);
    else if (type == 13) q_embed<13>(table, tok[blockIdx.x], out, N, D);
    else q_embed<14>(table, tok[blockIdx.x], out, N, D);
}

// ---- Decode with quantized weights on tensor cores (sm_80+), for B = 1 to 8 requests in one launch (--slots above 1) ----
// Row b of x belongs to request b. One mma multiplies 16 rows of W x 16 columns with eight rows of x, so eight requests cost little more than one: the time
// goes into reading W. Rows of x that are not there repeat row 0 and are not written. Every B runs the same instructions, so a request gets the same bits
// whatever runs beside it. They are not the bits of q_gemv, which sums in another order and is 4% faster for one request in a whole token (less of W is on
// its way at a time here, which the write-back of the DeltaNet states slows down): an engine with one slot runs that one.
// The weights go into the mma as integers: the bits of q, taken as an fp16, are the subnormal q * 2^-24, exact, and the products with x are summed in fp32.
// A high nibble stays where it is and counts 16 times. The scales are applied to the sums, as in q_scaled.
struct QPanel { uint4 nib[4], hi[2], hdr[2]; uint d[2]; };  // a lane's part of 16 rows x 256 columns
// lane l holds the headers of rows l / 4 and l / 4 + 8, which are the rows of its mma results
template <int T> FD void qt_load(QPanel& q, const QMat& m, size_t row, int S, int blk, int lane) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int c = i * 32 + lane;  // row, half of a lane of 64 columns, lane of columns
        q.nib[i] = __ldcs(m.nib + (row + (c >> 3)) * S * 8 + blk / 8 * 64 + ((c >> 2) & 1) * q_lanes(S, blk / 8) + blk % 8 * 4 + (c & 3));
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const size_t block = (row + (lane >> 2) + 8 * j) * S + blk;
        q.hdr[j] = __ldcs((const uint4*)m.hdr + block);
        if constexpr (T == 14) q.d[j] = __ldcs((const unsigned short*)m.d + block);
        const int c = j * 32 + lane;
        const size_t at = ((row + (c >> 2)) * S + blk) * 4 + (c & 3);
        if constexpr (T == 13) { const uint2 h = __ldcs((const uint2*)m.hi + at); q.hi[j].x = h.x; q.hi[j].y = h.y; }
        if constexpr (T == 14) q.hi[j] = __ldcs((const uint4*)m.hi + at);
    }
}
constexpr __host__ __device__ int QT_HI(int T) { return T == 13 ? 8 : T == 14 ? 16 : 0; }  // bytes of `hi` for 64 columns of a row
constexpr __host__ __device__ int QT_PANEL(int T) { return 16 * 4 * (32 + QT_HI(T)); }
// the panel's bytes in shared memory: nib [64 columns][half][row][16], then hi [64 columns][row]
template <int T> FD void qt_store(const QPanel& q, unsigned char* s, int lane) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int c = i * 32 + lane;
        ((uint4*)s)[((c & 3) * 2 + ((c >> 2) & 1)) * 16 + (c >> 3)] = q.nib[i];
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int c = j * 32 + lane, at = (c & 3) * 16 + (c >> 2);
        if constexpr (T == 13) ((uint2*)(s + 2048))[at] = make_uint2(q.hi[j].x, q.hi[j].y);
        if constexpr (T == 14) ((uint4*)(s + 2048))[at] = q.hi[j];
    }
}
// Two of the mma's A registers from bytes 4 c to 4 c + 3 of a row's 16: columns 4 c, 4 c + 1 in the first and 4 c + 2, 4 c + 3 in the second. x is read in
// the same order. `h`: the bits above the nibble of the same columns, those of side 0 lowest (Q6_K: of this side).
template <int T, int SIDE> FD void qt_frag(uint32_t& lo, uint32_t& hi, uint v, uint h) {
    lo = __byte_perm(v, 0, 0x4140) & (SIDE ? 0x00f000f0u : 0x000f000fu);
    hi = __byte_perm(v, 0, 0x4342) & (SIDE ? 0x00f000f0u : 0x000f000fu);
    if constexpr (T != 12) {
        const int up = T == 13 || !SIDE ? 4 : 8;
        const uint mask = T == 13 ? (SIDE ? 0x01000100u : 0x00100010u) : (SIDE ? 0x03000300u : 0x00300030u);
        lo |= (__byte_perm(h, 0, 0x4140) << up) & mask;
        hi |= (__byte_perm(h, 0, 0x4342) << up) & mask;
    }
}
// Rows [lo, hi) of MATS matrices (2: gate and up with SwiGLU) of N rows and W x KB x 256 columns; lo and hi are multiples of 16. The block takes 16 rows at a
// time. Each warp does KB blocks of the columns, so it reads its part of x once and keeps XR blocks of it in registers: with more than there are, ptxas puts other
// values into slow local memory. It reads the others anew for every 16 rows. The parts of a row are added in column order.
// y[b * N + row] for the requests b < B.
constexpr __host__ __device__ int QT_CELLS(int T) { return T == 14 ? 16 : 8; }  // sums of x for 256 columns: per 64 columns and side, for Q6_K per half too
constexpr __host__ __device__ int QT_SMEM(int T, int W, int KB, int MATS) { return W * (MATS * QT_PANEL(T) + MATS * 1024 + KB * QT_CELLS(T) * 32); }
template <int T, int W, int KB, int MATS, int XR> FD void qt_rows(const half* x, const char* w0, const char* w1, void* y, int f32, int N, int lo, int hi, int B, unsigned char* smraw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c4 = lane & 3, n = lane >> 2, S = W * KB, first = warp * KB;
    unsigned char* sp = smraw + warp * MATS * QT_PANEL(T);
    float* part = (float*)(smraw + W * MATS * QT_PANEL(T));  // [2][matrix][warp][lane][4]
    float* xs = part + W * MATS * 256 + warp * KB * QT_CELLS(T) * 8;  // [block][64 columns][side][half, Q6_K only][request]
    const QMat mat[2] = {q_mat<T>(w0, (size_t)N * S), q_mat<T>(w1, (size_t)N * S)};
    QPanel ahead[MATS];
    if (lo >= hi) return;
#pragma unroll
    for (int m = 0; m < MATS; m++) qt_load<T>(ahead[m], mat[m], lo, S, first, lane);
    const half* own = x + (size_t)(n < B ? n : 0) * S * 256 + first * 256 + 4 * c4;
    uint2 fx[XR][4][4];  // [block][64 columns][side, half]: columns 4 c4 to 4 c4 + 3 of 16, of request n
#pragma unroll
    for (int j = 0; j < KB; j++)
#pragma unroll
        for (int k = 0; k < 4; k++) {
            float s[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint2 v = *(const uint2*)(own + j * 256 + k * 64 + i * 16);
                if (j < XR) fx[j][k][i] = v;
                const half* e = (const half*)&v;
                s[i] = (h2f(e[0]) + h2f(e[1])) + (h2f(e[2]) + h2f(e[3]));
            }
            if constexpr (T != 14) { s[0] += s[1]; s[1] = s[2] + s[3]; }
#pragma unroll
            for (int i = 0; i < QT_CELLS(T) / 4; i++) {
                s[i] += __shfl_xor_sync(0xffffffffu, s[i], 1); s[i] += __shfl_xor_sync(0xffffffffu, s[i], 2);
                if (c4 == 0) xs[((j * 4 + k) * (QT_CELLS(T) / 4) + i) * 8 + n] = s[i];
            }
        }
    for (int row = lo; row < hi; row += 16) {
        float acc[MATS][4];
#pragma unroll
        for (int m = 0; m < MATS; m++) acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.f;
#pragma unroll
        for (int j = 0; j < KB; j++) {
            uint4 hdr[MATS][2]; uint dd[MATS][2];
#pragma unroll
            for (int m = 0; m < MATS; m++) {
                qt_store<T>(ahead[m], sp + m * QT_PANEL(T), lane);
                hdr[m][0] = ahead[m].hdr[0]; hdr[m][1] = ahead[m].hdr[1]; dd[m][0] = ahead[m].d[0]; dd[m][1] = ahead[m].d[1];
            }
            __syncwarp();
            const int nr = j + 1 < KB ? row : row + 16;
            if (nr < hi)
#pragma unroll
                for (int m = 0; m < MATS; m++) qt_load<T>(ahead[m], mat[m], nr, S, first + (j + 1 < KB ? j + 1 : 0), lane);
            float p[MATS][4], z[MATS][4];
#pragma unroll
            for (int m = 0; m < MATS; m++)
#pragma unroll
                for (int e = 0; e < 4; e++) p[m][e] = z[m][e] = 0.f;
#pragma unroll
            for (int k = 0; k < 4; k++)
#pragma unroll
                for (int m = 0; m < MATS; m++) {
                    const unsigned char* s = sp + m * QT_PANEL(T);
                    uint32_t v[4];
                    ldmatrix_x4(v, smem_u32(s + ((k * 2 + (lane >> 4)) * 16 + (lane & 15)) * 16));
                    uint h[2][4];  // [row][half, and side for Q6_K]
                    uint sc[2], mn[2];
#pragma unroll
                    for (int r = 0; r < 2; r++) {
                        const int at = k * 16 + n + 8 * r;
                        if constexpr (T == 13) { const uint2 u = ((const uint2*)(s + 2048))[at]; h[r][0] = u.x >> c4; h[r][1] = u.y >> c4; }
                        if constexpr (T == 14) {
                            const uint4 u = ((const uint4*)(s + 2048))[at];
                            h[r][0] = u.x >> (2 * c4); h[r][1] = u.y >> (2 * c4); h[r][2] = u.z >> (2 * c4); h[r][3] = u.w >> (2 * c4);
                            sc[r] = (&hdr[m][r].x)[k];
                        } else q_scales(hdr[m][r], k, sc[r], mn[r]);
                    }
#pragma unroll
                    for (int side = 0; side < 2; side++) {
                        const float one = side ? 0.0625f : 1.f;
                        float r[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                        for (int hf = 0; hf < 2; hf++) {
                            uint32_t a[4];
                            const int at = T == 14 ? hf * 2 + side : hf;
                            if (side) { qt_frag<T, 1>(a[0], a[2], v[hf * 2], h[0][at]); qt_frag<T, 1>(a[1], a[3], v[hf * 2 + 1], h[1][at]); }
                            else { qt_frag<T, 0>(a[0], a[2], v[hf * 2], h[0][at]); qt_frag<T, 0>(a[1], a[3], v[hf * 2 + 1], h[1][at]); }
                            if constexpr (T == 14) r[0] = r[1] = r[2] = r[3] = 0.f;
                            mma16816s(r, a, j < XR ? fx[j][k][side * 2 + hf] : *(const uint2*)(own + j * 256 + k * 64 + (side * 2 + hf) * 16), r);
                            if constexpr (T == 14) {
                                const float2 t = *(const float2*)&xs[((j * 4 + k) * 4 + side * 2 + hf) * 8 + c4 * 2];
#pragma unroll
                                for (int e = 0; e < 4; e++) {
                                    const float g = (float)(signed char)(sc[e >> 1] >> (8 * (hf + 2 * side)));
                                    p[m][e] += g * one * r[e]; z[m][e] += g * (e & 1 ? t.y : t.x);
                                }
                            }
                        }
                        if constexpr (T != 14) {
                            const float2 t = *(const float2*)&xs[((j * 4 + k) * 2 + side) * 8 + c4 * 2];
#pragma unroll
                            for (int e = 0; e < 4; e++) {
                                p[m][e] += (float)(unsigned char)(sc[e >> 1] >> (8 * side)) * one * r[e];
                                z[m][e] += (float)(unsigned char)(mn[e >> 1] >> (8 * side)) * (e & 1 ? t.y : t.x);
                            }
                        }
                    }
                }
#pragma unroll
            for (int m = 0; m < MATS; m++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const float d = q_half(T == 14 ? dd[m][e >> 1] : hdr[m][e >> 1].x), o = T == 14 ? 32.f * d : q_half(hdr[m][e >> 1].x >> 16);
                    acc[m][e] += d * 16777216.f * p[m][e] - o * z[m][e];
                }
        }
        // two sets of parts in turn: the one of the rows before may still be read
        float* now = part + (row - lo) / 16 % 2 * MATS * W * 128;
#pragma unroll
        for (int m = 0; m < MATS; m++) *(float4*)&now[((m * W + warp) * 32 + lane) * 4] = make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
        __syncthreads();
        const int e = warp & 3, b = c4 * 2 + (e & 1), at = row + n + 8 * (e >> 1);
        if (warp < 4 && b < B) {
            float v[MATS];
#pragma unroll
            for (int m = 0; m < MATS; m++) {
                v[m] = now[(m * W * 32 + lane) * 4 + e];
#pragma unroll
                for (int u = 1; u < W; u++) v[m] += now[((m * W + u) * 32 + lane) * 4 + e];
            }
            if constexpr (MATS == 2) ((half*)y)[(size_t)b * N + at] = f2h(silu(rh(v[0])) * rh(v[1]));
            else q_put(y, f32, b * N + at, v[0]);
        }
    }
#endif
}
template <int W, int KB, int XR> FD void qt_gemv_t(const half* x, const char* w0, const char* w1, const char* w2, void* y0, void* y1, void* y2, const QDims& d, int B, unsigned char* sm) {
    const QPart p = q_part(w0, w1, w2, y0, y1, y2, d, 16);
    if (p.type == 12) qt_rows<12, W, KB, 1, XR>(x, p.w, p.w, p.y, d.f32, p.N, p.lo, p.hi, B, sm);
    else if (p.type == 13) qt_rows<13, W, KB, 1, XR>(x, p.w, p.w, p.y, d.f32, p.N, p.lo, p.hi, B, sm);
    else if (p.type == 14) qt_rows<14, W, KB, 1, XR>(x, p.w, p.w, p.y, d.f32, p.N, p.lo, p.hi, B, sm);
    else q_rows_fp16<W, W * KB * 256>(x, (const half*)p.w, p.y, d.f32, p.N, p.lo, p.hi, B);
}
// The rows of every matrix are a multiple of 16 (keeps_planes in src/model.rs).
// Name: K / 256. W warps with KB x 256 columns each. The shared memory comes with the launch (qt_smem in src/gpu.rs): the widest needs more than a kernel can
// have of its own.
#define QT_GEMV(KC, W, KB, XR)                                                                 \
    extern "C" __global__ void __launch_bounds__(32 * W) qt_gemv_k##KC(Q_ARGS, int B) {        \
        static_assert(W * KB == KC, "K");                                                      \
        extern __shared__ __align__(16) unsigned char smraw[];                                 \
        qt_gemv_t<W, KB, XR>(x, w0, w1, w2, y0, y1, y2, d, B, smraw);                          \
    }
#define QT_SWIGLU(KC, W, KB)  /* gate and up, Q4_K */                                          \
    extern "C" __global__ void __launch_bounds__(32 * W) qt_swiglu_k##KC(Q_ARGS, int B) {      \
        static_assert(W * KB == KC, "K");                                                      \
        extern __shared__ __align__(16) unsigned char smraw[];                                 \
        const int N = d.n[0], P = N / 16;                                                      \
        const int lo = (int)((long)P * blockIdx.x / gridDim.x) * 16, hi = (int)((long)P * (blockIdx.x + 1) / gridDim.x) * 16; \
        qt_rows<12, W, KB, 2, KB>(x, w0, w1, y0, 0, N, lo, hi, B, smraw);                      \
    }
QT_GEMV(4, 4, 1, 1)
QT_GEMV(8, 8, 1, 1)
QT_GEMV(10, 10, 1, 1)
QT_GEMV(14, 7, 2, 2)
QT_GEMV(16, 8, 2, 2)
QT_GEMV(24, 8, 3, 3)
QT_GEMV(36, 12, 3, 1)
QT_SWIGLU(4, 4, 1)
QT_SWIGLU(8, 4, 2)
QT_SWIGLU(10, 10, 1)

// ---- Decode with Q8_0 weights on tensor cores (sm_80+), for B = 1 to 8 requests in one launch ----
// As qt_rows, for the layout of q8_at: nothing is taken apart, so the weights go from the load to the mma and shared memory holds only sums. 128 times the
// sum of x is taken off again, because a byte is the weight + 128. One kernel for any B, so a request gets the same bits in an engine with one slot.
struct Q8Mat { const uint4* q; const uint4* d; };
FD Q8Mat q8_mat(const char* w, size_t n) { return {(const uint4*)w, (const uint4*)(w + n)}; }
struct Q8Part { uint4 w[2][2]; uint4 d; };  // a lane's share of 16 rows x 128 columns: [64 columns][row half]
FD void q8_load(Q8Part& p, const Q8Mat& m, size_t at, int lane) {
#pragma unroll
    for (int i = 0; i < 4; i++) p.w[i >> 1][i & 1] = __ldcs(m.q + at * 128 + i * 32 + lane);
    p.d = __ldcs(m.d + at * 8 + (lane >> 2));
}
// Rows [lo, hi) of MATS matrices (2: gate and up with SwiGLU) of N rows and W x KB x 256 columns; lo and hi are multiples of 16. The block takes 16 rows at a
// time, each warp KB x 256 columns of them, 128 at a time, with the next 128 on their way. Its part of x stays in registers. y[b * N + row] for b < B.
// PARTS: the matrix is that many times as wide, and the block takes columns part x W x KB x 256 on; y[b * PARTS * N + row] is then the sum of a part.
constexpr __host__ __device__ int Q8_SMEM(int W, int KB, int MATS) { return W * (MATS * 1024 + KB * 256); }
template <int W, int KB, int MATS, int PARTS = 1> FD void q8_rows(const half* x, const char* w0, const char* w1, void* y, int f32, int N, int lo, int hi, int B, unsigned char* smraw, int part_at = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int K = PARTS * W * KB * 256, STEPS = KB * 2 * MATS;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 3, n = lane >> 2, first = (part_at * W + warp) * KB * 256;
    float* part = (float*)smraw;  // [2][matrix][warp][lane][4]
    float* xs = part + W * MATS * 256 + warp * KB * 64;  // [32 columns][request]: 128 times the sum of x
    const Q8Mat mat[2] = {q8_mat(w0, (size_t)N * K), q8_mat(w1, (size_t)N * K)};
    if (lo >= hi) return;
    auto load = [&](Q8Part& p, int row, int step) { q8_load(p, mat[step % MATS], (size_t)(row / 16) * (K / 128) + first / 128 + step / MATS, lane); };
    Q8Part q[2];
    load(q[0], lo, 0); load(q[1], lo, 1);
    uint2 fx[KB * 8][2];  // [32 columns][half]: columns 8 c + 4 half on, four of them, of request n
#pragma unroll
    for (int b = 0; b < KB * 8; b++) {
        const uint4 v = *(const uint4*)(x + (size_t)(n < B ? n : 0) * K + first + b * 32 + 8 * c);
        fx[b][0] = make_uint2(v.x, v.y); fx[b][1] = make_uint2(v.z, v.w);
        const half* e = (const half*)&v;
        float s = ((h2f(e[0]) + h2f(e[1])) + (h2f(e[2]) + h2f(e[3]))) + ((h2f(e[4]) + h2f(e[5])) + (h2f(e[6]) + h2f(e[7])));
        s += __shfl_xor_sync(0xffffffffu, s, 1); s += __shfl_xor_sync(0xffffffffu, s, 2);
        if (c == 0) xs[b * 8 + n] = 128.f * s;
    }
    __syncwarp();
    for (int row = lo; row < hi; row += 16) {
        float acc[MATS][4];
#pragma unroll
        for (int m = 0; m < MATS; m++) acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.f;
#pragma unroll
        for (int step = 0; step < STEPS; step++) {
            const Q8Part& p = q[step & 1];
            const int m = step % MATS, j = step / MATS;
#pragma unroll
            for (int b = 0; b < 4; b++) {
                const uint4 &t0 = p.w[b >> 1][0], &t1 = p.w[b >> 1][1];
                float r[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    const uint v0 = (&t0.x)[(b & 1) * 2 + i], v1 = (&t1.x)[(b & 1) * 2 + i];
                    const uint32_t a[4] = {__byte_perm(v0, 0, 0x4140), __byte_perm(v1, 0, 0x4140), __byte_perm(v0, 0, 0x4342), __byte_perm(v1, 0, 0x4342)};
                    mma16816s(r, a, fx[j * 4 + b][i], r);
                }
                const float2 t = *(const float2*)&xs[(j * 4 + b) * 8 + c * 2];
                const float d0 = q_half((&p.d.x)[b >> 1] >> ((b & 1) * 16)), d1 = q_half((&p.d.x)[2 + (b >> 1)] >> ((b & 1) * 16));
#pragma unroll
                for (int e = 0; e < 4; e++) acc[m][e] += (e >> 1 ? d1 : d0) * (r[e] * 16777216.f - (e & 1 ? t.y : t.x));
            }
            const int next = step + 2 < STEPS ? row : row + 16;
            if (next < hi) load(q[step & 1], next, (step + 2) % STEPS);
        }
        // two sets of parts in turn: the one of the rows before may still be read
        float* now = part + (row - lo) / 16 % 2 * MATS * W * 128;
#pragma unroll
        for (int m = 0; m < MATS; m++) *(float4*)&now[((m * W + warp) * 32 + lane) * 4] = make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
        __syncthreads();
        const int e = warp & 3, b = c * 2 + (e & 1), at = row + n + 8 * (e >> 1);
        if (warp < 4 && b < B) {
            float v[MATS];
#pragma unroll
            for (int m = 0; m < MATS; m++) {
                v[m] = now[(m * W * 32 + lane) * 4 + e];
#pragma unroll
                for (int u = 1; u < W; u++) v[m] += now[((m * W + u) * 32 + lane) * 4 + e];
            }
            if constexpr (MATS == 2) ((half*)y)[(size_t)b * N + at] = f2h(silu(rh(v[0])) * rh(v[1]));
            else q_put(y, f32, b * PARTS * N + at, v[0]);
        }
    }
#endif
}
template <int W, int KB> FD void q8_gemv_t(const half* x, const char* w0, const char* w1, const char* w2, void* y0, void* y1, void* y2, const QDims& d, int B, unsigned char* sm) {
    const QPart p = q_part(w0, w1, w2, y0, y1, y2, d, 16);
    if (p.type == 8) q8_rows<W, KB, 1>(x, p.w, p.w, p.y, d.f32, p.N, p.lo, p.hi, B, sm);
    else q_rows_fp16<W, W * KB * 256>(x, (const half*)p.w, p.y, d.f32, p.N, p.lo, p.hi, B);
}
// Name: K / 256. W warps with KB x 256 columns each: the fastest of the splits tried on the RTX 3050 and the RTX 3060.
#define Q8_GEMV(KC, W, KB)                                                                     \
    extern "C" __global__ void __launch_bounds__(32 * W) q8_gemv_k##KC(Q_ARGS, int B) {        \
        static_assert(W * KB == KC, "K");                                                      \
        __shared__ __align__(16) unsigned char sm[Q8_SMEM(W, KB, 1)];                          \
        q8_gemv_t<W, KB>(x, w0, w1, w2, y0, y1, y2, d, B, sm);                                 \
    }
#define Q8_SWIGLU(KC, W, KB)  /* gate and up */                                                \
    extern "C" __global__ void __launch_bounds__(32 * W) q8_swiglu_k##KC(Q_ARGS, int B) {      \
        static_assert(W * KB == KC, "K");                                                      \
        __shared__ __align__(16) unsigned char sm[Q8_SMEM(W, KB, 2)];                          \
        const QPart p = q_part(w0, w0, w0, y0, y0, y0, d, 16);                                 \
        q8_rows<W, KB, 2>(x, w0, w1, y0, 0, p.N, p.lo, p.hi, B, sm);                           \
    }
Q8_GEMV(4, 4, 1)
Q8_GEMV(8, 4, 2)
Q8_GEMV(10, 10, 1)
Q8_GEMV(14, 7, 2)
Q8_GEMV(16, 8, 2)
Q8_GEMV(24, 8, 3)
Q8_GEMV(36, 12, 3)
Q8_GEMV(32, 16, 2)
Q8_SWIGLU(4, 4, 1)
Q8_SWIGLU(8, 4, 2)
Q8_SWIGLU(10, 10, 1)

// ---- Prefill with the quantized weights of a GGUF file (sm_80+) ----
// The tiles of gemm_tc_t and gemm_dual_t with W read from the planes above. The unit of work of a thread is a chunk: 32 weights of one row, from the 16
// nibble bytes h (0 or 1) of a lane of 64 columns. Their words wait in registers for AHEAD lanes, and are unpacked into shared memory one tile before use,
// as the fp16 values that `unpack` gives. The products are summed as in gemm_tc_t, so the bits are those of the fp16 tiles on unpacked weights.
struct QChunk { uint4 n; uint h0, h1; uint4 hdr; };  // Q8_0: the weights in n and hdr, the scales of both sides in h0
// `half`: where the words of h begin behind those of 0.
template <int T> FD void q_chunk_load(QChunk& q, const QMat& m, size_t row, int S, int k64, int h, int half) {
    if constexpr (T == 8) {
        const uint4* p = m.nib + q8_at(row, S * 256, k64 * 8 + h * 2) / 2;
        q.n = p[0]; q.hdr = p[1]; q.h0 = ((const uint*)m.hdr)[q8_scale_at(row, S * 256, k64 * 2) / 2];
        return;
    }
    const size_t at = row * S * 4 + k64, block = row * S + k64 / 4;
    q.n = m.nib[row * S * 8 + k64 / 32 * 64 + half + k64 % 32];
    if constexpr (T == 13) q.h0 = ((const uint*)m.hi)[at * 2 + h];
    if constexpr (T == 14) {
        const uint2 v = ((const uint2*)m.hi)[at * 2 + h];
        q.h0 = v.x; q.h1 = v.y;
        q.hdr.x = ((const uint*)m.hdr)[at];
        q.hdr.y = ((const unsigned short*)m.d)[block];
    } else q.hdr = ((const uint4*)m.hdr)[block];
}
// The planes from this row on, so that a thread that stays with its rows computes their addresses once.
template <int T> FD QMat q_from_row(const QMat& m, size_t row, int S) {
    if constexpr (T == 13) return {m.nib + row * S * 8, m.hi + row * S * 32, m.hdr + row * S * 16, nullptr};
    if constexpr (T == 14) return {m.nib + row * S * 8, m.hi + row * S * 64, m.hdr + row * S * 16, m.d + row * S};
    return {m.nib + row * S * 8, nullptr, m.hdr + row * S * 16, nullptr};
}
// The scales of the chunk, once for all of its weights and in the place of the header: a weight q of side s is hdr[2 s] * (1/2 + q / 2^(BITS + 1)) - hdr[2 s + 1].
template <int T> FD void q_chunk_scales(QChunk& q, int k64, int h) {
    if constexpr (T == 8) return;
    constexpr float UP = T == 12 ? 16.f : T == 13 ? 32.f : 64.f;
    float a[2], c[2];  // weight = a * q - c
    if constexpr (T == 14) {
#pragma unroll
        for (int s = 0; s < 2; s++) { a[s] = q_half(q.hdr.y) * (float)(signed char)(q.hdr.x >> (8 * (h + 2 * s))); c[s] = 32.f * a[s]; }
    } else {
        uint sc, mn; q_scales(q.hdr, k64, sc, mn);
        const float d = q_half(q.hdr.x), dmin = q_half(q.hdr.x >> 16);
        a[0] = d * (float)(sc & 255u); a[1] = d * (float)(sc >> 8);
        c[0] = dmin * (float)(mn & 255u); c[1] = dmin * (float)(mn >> 8);
    }
    q.hdr = make_uint4(__float_as_uint(a[0] * (2.f * UP)), __float_as_uint(a[0] * UP + c[0]), __float_as_uint(a[1] * (2.f * UP)), __float_as_uint(a[1] * UP + c[1]));
}
FD uint q_shift(uint v, int up) { return up >= 0 ? v << up : v >> -up; }
// Eight of the chunk's weights to fp16: part p (0, 1) of side 0 (columns 16 h on; the low nibbles) or side 1 (columns 32 + 16 h on; the high ones). A byte with
// the bits of q below its top one becomes the third byte of the float 1/2 + q / 2^(BITS + 1): one instruction, where an integer conversion is a slow one.
template <int T> FD void q_chunk_unpack(const QChunk& q, int side, int p, half* out) {
    half2 r[4];
    if constexpr (T == 8) {
        // Two weights per instruction. A byte b (weight + 128) in the low bits of the fp16 number 1024 makes 1024 + b, so less 1152 it is the weight, exact.
        // The one rounding is that of the product, as in `unpack`.
        const uint4& t = p ? q.hdr : q.n;
        const uint scale = (side ? q.h0 >> 16 : q.h0 & 0xffffu) * 0x10001u, off = 0x64806480u;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const uint v = side ? (i ? t.w : t.z) : (i ? t.y : t.x), lo = __byte_perm(v, 0x64, 0x4140), hi = __byte_perm(v, 0x64, 0x4342);
            r[i * 2] = __hmul2(__hsub2(*(const half2*)&lo, *(const half2*)&off), *(const half2*)&scale);
            r[i * 2 + 1] = __hmul2(__hsub2(*(const half2*)&hi, *(const half2*)&off), *(const half2*)&scale);
        }
        ((uint4*)out)[p] = *(uint4*)r;
        return;
    }
    constexpr int BITS = T == 12 ? 4 : T == 13 ? 5 : 6;
    const uint w[4] = {q.n.x, q.n.y, q.n.z, q.n.w};
    const float a = __uint_as_float(side ? q.hdr.z : q.hdr.x), c = __uint_as_float(side ? q.hdr.w : q.hdr.y);
#pragma unroll
    for (int i = 0; i < 2; i++) {
        uint v = q_shift(w[2 * p + i], 7 - BITS - 4 * side) & (0x0f0f0f0fu << (7 - BITS));
        if constexpr (T == 13) v |= q_shift(q.h0, 6 - (4 * side + 2 * p + i)) & 0x40404040u;
        if constexpr (T == 14) v |= q_shift(side ? q.h1 : q.h0, 5 - 2 * (2 * p + i)) & 0x60606060u;
        float f[4];
#pragma unroll
        for (int b = 0; b < 4; b++) f[b] = __uint_as_float(__byte_perm(v, 0x3f000000u, 0x7044 | b << 8)) * a - c;
        r[i * 2] = __floats2half2_rn(f[0], f[1]);
        r[i * 2 + 1] = __floats2half2_rn(f[2], f[3]);
    }
    ((uint4*)out)[p] = *(uint4*)r;
}
// Block tile TM x TN x TK (32 or 64) with NST cp.async stages of X and two of W. DUAL: W is gate and Wu is up, and Y = silu(gate) * up as in gemm_dual_t.
// MIX unpacks the next tile between the multiplies of the current one, so that both units of the SM work; short tiles are faster without it.
// Dynamic smem = (NST * TM + 2 * TN * (DUAL ? 2 : 1)) * (TK + 8) * 2 bytes. K is a multiple of 256, and without ODD
// of 2048: a load that has to ask how many lanes its unit has (q_lanes) makes these kernels 6% slower at M = 64, so other widths have their own.
template <int T, int TM, int TN, int TK, int NST, int WM, int WN, int AHEAD, bool MIX, bool DUAL, bool ODD>
__device__ __forceinline__ void gemm_q_t(const half* X, const char* W, const char* Wu, half* Y, int M, int N, int K, int bx = blockIdx.x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NT = 32 * WM * WN, LD = TK + 8, CH = TK / 8, PER = 64 / TK, MI = TM / WM / 16, NJ = TN / WN / 8, NW = DUAL ? 2 : 1, ALL = TN * 2, CHUNKS = (ALL * NW + NT - 1) / NT;
    static_assert(NJ % 2 == 0 && MI >= 1, "warp tile must be a multiple of 16x16");
    static_assert(!DUAL || ALL % NT == 0 || NT == ALL * 2, "gate and up do not share the threads evenly");
    extern __shared__ __align__(16) unsigned char smraw[];
    half* As = (half*)smraw;
    half* Bs = As + NST * TM * LD;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp % WM, wn = warp / WM;
    const int m0 = blockIdx.y * TM, n0 = bx * TN, S = K / 256, KT = K / TK;
    float acc[NW][MI][NJ][4];
    uint32_t part[NW][MI][NJ][2];  // the open fp16 sums
#pragma unroll
    for (int w = 0; w < NW; w++)
#pragma unroll
        for (int i = 0; i < MI; i++)
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                acc[w][i][j][0] = acc[w][i][j][1] = acc[w][i][j][2] = acc[w][i][j][3] = 0.f;
                part[w][i][j][0] = part[w][i][j][1] = 0;
            }
    constexpr int XC = (TM * CH + NT - 1) / NT;
    const half* xs[XC];
#pragma unroll
    for (int i = 0; i < XC; i++) { const int c = tid + i * NT, gm = m0 + c / CH; xs[i] = X + (size_t)(gm < M ? gm : 0) * K + c % CH * 8; }
    auto load_x = [&](int kt) {
        half* a = As + kt % NST * TM * LD;
#pragma unroll
        for (int i = 0; i < XC; i++) {
            const int c = tid + i * NT;
            if (TM * CH % NT == 0 || c < TM * CH) cp_async16(smem_u32(&a[c / CH * LD + c % CH * 8]), xs[i] + kt * TK, m0 + c / CH < M);
        }
    };
    // A thread's chunk i is number c of the ALL of matrix w. With more threads than one matrix has chunks, each half of them unpacks one of the two.
    constexpr bool HALVES = DUAL && NT == ALL * 2;
    auto chunk_w = [&](int i) { return HALVES ? tid / ALL : i * NT / ALL; };
    auto chunk_c = [&](int i) { return HALVES ? tid % ALL : tid + i * NT % ALL; };
    QMat rows[CHUNKS];
#pragma unroll
    for (int i = 0; i < CHUNKS; i++) {
        const QMat m = q_mat<T>((HALVES ? tid >= ALL : i * NT >= ALL) ? Wu : W, (size_t)N * S);
        rows[i] = T == 8 ? m : q_from_row<T>(m, min(n0 + chunk_c(i) / 2, N - 1), S);
    }
    QChunk q[AHEAD][CHUNKS];
    auto load_w = [&](int k64, int slot) {
        const int half = ODD ? (tid & 1) * (k64 < S / 8 * 32 ? 32 : S % 8 * 4) : 0;  // tid & 1 is c & 1 below
#pragma unroll
        for (int i = 0; i < CHUNKS; i++) {
            const int c = chunk_c(i);
            if (HALVES || ALL % NT == 0 || c < ALL) q_chunk_load<T>(q[slot][i], rows[i], T == 8 ? min(n0 + c / 2, N - 1) : 0, S, k64, c & 1, ODD ? half : (c & 1) * 32);
        }
    };
    // columns ks / 16 * 16 on, 16 of them, of tile kt
    auto unpack_w = [&](int kt, int slot, int half_lane, int ks) {
#pragma unroll
        for (int i = 0; i < CHUNKS; i++) {
            const int c = chunk_c(i), side = TK == 64 ? ks / 32 : half_lane;
            if (HALVES || ALL % NT == 0 || c < ALL) {
                half* row = Bs + ((kt & 1) * NW + chunk_w(i)) * TN * LD + c / 2 * LD + (c & 1) * 16 + (TK == 64 ? side * 32 : 0);
                if (ks == 0 && half_lane == 0) q_chunk_scales<T>(q[slot][i], kt / PER, c & 1);  // the first use of these words
                q_chunk_unpack<T>(q[slot][i], side, ks / 16 & 1, row);
            }
        }
    };
#pragma unroll
    for (int g = 0; g < AHEAD; g++) load_w(g, g);
#pragma unroll
    for (int s = 0; s < NST - 1; s++) { load_x(s); cp_commit(); }
#pragma unroll
    for (int ks = 0; ks < TK; ks += 16) unpack_w(0, 0, 0, ks);
    if constexpr (PER == 1) load_w(AHEAD, 0);
#pragma unroll 1
    for (int k0 = 0; k0 < KT; k0 += AHEAD * PER)
#pragma unroll
    for (int st = 0; st < AHEAD * PER; st++) {
        const int kt = k0 + st, slot = (st + 1) / PER % AHEAD, half_lane = (st + 1) % PER;  // the next tile's words
        cp_wait_n<NST - 2>();
        __syncthreads();  // tile kt of X has landed and tile kt of W is unpacked
        if (kt + NST - 1 < KT) load_x(kt + NST - 1);
        cp_commit();
        const half* a = As + (kt % NST) * TM * LD;
#pragma unroll
        for (int ks = 0; ks < TK; ks += 16) {
            uint32_t af[MI][4], bf[NW][NJ][2];
#pragma unroll
            for (int mi = 0; mi < MI; mi++) {
                const int row = wm * (TM / WM) + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                ldmatrix_x4(af[mi], smem_u32(&a[row * LD + ks + (lane >> 4) * 8]));
            }
#pragma unroll
            for (int w = 0; w < NW; w++) {
                const half* b = Bs + ((kt & 1) * NW + w) * TN * LD;
#pragma unroll
                for (int nj = 0; nj < NJ / 2; nj++) {
                    const int n = wn * (TN / WN) + nj * 16 + ((lane >> 4) & 1) * 8 + (lane & 7);
                    uint32_t r[4];
                    ldmatrix_x4(r, smem_u32(&b[n * LD + ks + ((lane >> 3) & 1) * 8]));
                    bf[w][nj * 2][0] = r[0]; bf[w][nj * 2][1] = r[1]; bf[w][nj * 2 + 1][0] = r[2]; bf[w][nj * 2 + 1][1] = r[3];
                }
            }
#pragma unroll
            for (int w = 0; w < NW; w++)
#pragma unroll
                for (int mi = 0; mi < MI; mi++)
#pragma unroll
                    for (int nj = 0; nj < NJ; nj++) mma16816h_add(part[w][mi][nj], af[mi], bf[w][nj]);
            if (MIX && kt + 1 < KT) unpack_w(kt + 1, slot, half_lane, ks);
        }
        if (!MIX && kt + 1 < KT)
#pragma unroll
            for (int ks = 0; ks < TK; ks += 16) unpack_w(kt + 1, slot, half_lane, ks);
        if (half_lane == PER - 1 && (kt + 1) / PER + AHEAD < K / 64) load_w((kt + 1) / PER + AHEAD, slot);  // that was the last use of the slot
        if (half_lane == 0)  // 64 columns are summed
#pragma unroll
            for (int w = 0; w < NW; w++)
#pragma unroll
                for (int mi = 0; mi < MI; mi++)
#pragma unroll
                    for (int nj = 0; nj < NJ; nj++) { add_half4(acc[w][mi][nj], part[w][mi][nj]); part[w][mi][nj][0] = part[w][mi][nj][1] = 0; }
    }
    auto out = [&](const float* g, const float* u) {
        return DUAL ? __floats2half2_rn(silu(rh(g[0])) * rh(u[0]), silu(rh(g[1])) * rh(u[1])) : __floats2half2_rn(g[0], g[1]);
    };
#pragma unroll
    for (int mi = 0; mi < MI; mi++)
#pragma unroll
        for (int nj = 0; nj < NJ; nj++) {
            const int row = m0 + wm * (TM / WM) + mi * 16 + (lane >> 2), col = n0 + wn * (TN / WN) + nj * 8 + (lane & 3) * 2;
            const float *g = acc[0][mi][nj], *u = acc[NW - 1][mi][nj];
            if (col < N) {
                if (row < M) *(__half2*)(Y + (size_t)row * N + col) = out(g, u);
                if (row + 8 < M) *(__half2*)(Y + (size_t)(row + 8) * N + col) = out(g + 2, u + 2);
            }
        }
#endif
}
// Up to three matrices that read the same X in one launch, as in q_gemv, so that the small ones fill SMs that the large one leaves idle: blocks end[i - 1] to
// end[i] - 1 of a row of blocks do matrix i. With two stages the fp16 tile needs the same shared memory.
template <int TM, int TN, int TK, int WM, int WN, int AHEAD, bool MIX, bool ODD>
__device__ __forceinline__ void gemm_q3_t(const half* X, const char* w0, const char* w1, const char* w2, half* y0, half* y1, half* y2, int M, int K, const QDims& d) {
    const int b = blockIdx.x, i = b < d.end[0] ? 0 : b < d.end[1] ? 1 : 2, bx = b - (i == 0 ? 0 : i == 1 ? d.end[0] : d.end[1]);
    const int N = i == 0 ? d.n[0] : i == 1 ? d.n[1] : d.n[2], type = i == 0 ? d.type[0] : i == 1 ? d.type[1] : d.type[2];
    const char* w = i == 0 ? w0 : i == 1 ? w1 : w2;
    half* y = i == 0 ? y0 : i == 1 ? y1 : y2;
    if (type == 12) gemm_q_t<12, TM, TN, TK, 2, WM, WN, AHEAD, MIX, false, ODD>(X, w, w, y, M, N, K, bx);
    else if (type == 13) gemm_q_t<13, TM, TN, TK, 2, WM, WN, AHEAD, MIX, false, ODD>(X, w, w, y, M, N, K, bx);
    else if (type == 14) gemm_q_t<14, TM, TN, TK, 2, WM, WN, AHEAD, MIX, false, ODD>(X, w, w, y, M, N, K, bx);
    else if (!ODD && type == 8) gemm_q_t<8, TM, TN, TK, 2, WM, WN, AHEAD, MIX, false, false>(X, w, w, y, M, N, K, bx);
    else gemm_tc_t<TM, TN, TK, 2, WM, WN, false>(X, (const half*)w, y, nullptr, M, N, K, bx);
}
#define Q_TILE_T(NAME, T, TM, TN, TK, NST, WM, WN, AHEAD, MIX, DUAL, ODD)                                                                         \
    extern "C" __global__ void __launch_bounds__(32 * WM * WN) NAME(const half* X, const char* W, const char* Wu, half* Y, int M, int N, int K) { \
        gemm_q_t<T, TM, TN, TK, NST, WM, WN, AHEAD, MIX, DUAL, ODD>(X, W, Wu, Y, M, N, K);                                                        \
    }
#define Q_TILE(NAME, TM, TN, TK, NST, WM, WN, AHEAD, MIX)                              \
    Q_TILE_T(NAME##_q8, 8, TM, TN, TK, NST, WM, WN, AHEAD, MIX, false, false)          \
    Q_TILE_T(NAME##_q4, 12, TM, TN, TK, NST, WM, WN, AHEAD, MIX, false, false)         \
    Q_TILE_T(NAME##_q5, 13, TM, TN, TK, NST, WM, WN, AHEAD, MIX, false, false)         \
    Q_TILE_T(NAME##_q6, 14, TM, TN, TK, NST, WM, WN, AHEAD, MIX, false, false)         \
    Q_TILE_T(NAME##_q4_odd, 12, TM, TN, TK, NST, WM, WN, AHEAD, MIX, false, true)      \
    Q_TILE_T(NAME##_q5_odd, 13, TM, TN, TK, NST, WM, WN, AHEAD, MIX, false, true)      \
    Q_TILE_T(NAME##_q6_odd, 14, TM, TN, TK, NST, WM, WN, AHEAD, MIX, false, true)
#define Q_DUAL_TILE(NAME, TM, TN, TK, NST, WM, WN, AHEAD, MIX)                         \
    Q_TILE_T(NAME##_q8, 8, TM, TN, TK, NST, WM, WN, AHEAD, MIX, true, false)           \
    Q_TILE_T(NAME##_q4, 12, TM, TN, TK, NST, WM, WN, AHEAD, MIX, true, false)          \
    Q_TILE_T(NAME##_q4_odd, 12, TM, TN, TK, NST, WM, WN, AHEAD, MIX, true, true)
#define Q_TRIPLE_TILE_T(NAME, TM, TN, TK, NST, WM, WN, AHEAD, MIX, ODD)                                                                           \
    extern "C" __global__ void __launch_bounds__(32 * WM * WN) NAME(const half* X, const char* w0, const char* w1, const char* w2, half* y0,      \
                                                                    half* y1, half* y2, int M, int K, QDims d) {                                   \
        gemm_q3_t<TM, TN, TK, WM, WN, AHEAD, MIX, ODD>(X, w0, w1, w2, y0, y1, y2, M, K, d);                                                       \
    }
#define Q_TRIPLE_TILE(NAME, TM, TN, TK, NST, WM, WN, AHEAD, MIX)                       \
    Q_TRIPLE_TILE_T(NAME, TM, TN, TK, NST, WM, WN, AHEAD, MIX, false)                  \
    Q_TRIPLE_TILE_T(NAME##_odd, TM, TN, TK, NST, WM, WN, AHEAD, MIX, true)
Q_TILE(tq_64x128x64_s2w8, 64, 128, 64, 2, 2, 4, 2, false)
Q_TILE(tq_64x96x64_s2w12, 64, 96, 64, 2, 4, 3, 2, false)
Q_TILE(tq_64x64x64_s2w4, 64, 64, 64, 2, 2, 2, 2, false)
Q_TILE(tq_64x128x32_s2w8, 64, 128, 32, 2, 2, 4, 2, true)
Q_TILE(tq_64x64x32_s3w4, 64, 64, 32, 3, 2, 2, 2, true)
Q_TILE(tq_128x64x32_s2w4, 128, 64, 32, 2, 2, 2, 2, true)
Q_TILE(tq_128x128x64_s2w8, 128, 128, 64, 2, 2, 4, 2, true)
Q_TILE(tq_128x128x32_s2w8, 128, 128, 32, 2, 2, 4, 2, true)
Q_TILE(tq_192x128x64_s2w8, 192, 128, 64, 2, 4, 2, 1, true)
Q_TILE(tq_192x128x32_s2w8, 192, 128, 32, 2, 4, 2, 1, true)
Q_TILE(tq_128x192x64_s2w16, 128, 192, 64, 2, 4, 4, 1, true)
Q_DUAL_TILE(dq_64x64x32_s2w4, 64, 64, 32, 2, 2, 2, 2, false)
Q_DUAL_TILE(dq_64x48x32_s2w6, 64, 48, 32, 2, 2, 3, 2, false)
Q_DUAL_TILE(dq_64x64x64_s2w8, 64, 64, 64, 2, 2, 4, 4, false)
Q_DUAL_TILE(dq_128x64x32_s2w8, 128, 64, 32, 2, 2, 4, 2, true)
Q_DUAL_TILE(dq_128x96x64_s2w12, 128, 96, 64, 2, 4, 3, 1, true)
Q_DUAL_TILE(dq_192x64x64_s2w8, 192, 64, 64, 2, 4, 2, 1, true)
Q_DUAL_TILE(dq_192x64x32_s2w8, 192, 64, 32, 2, 4, 2, 1, true)
Q_TRIPLE_TILE(iq_64x128x64_s2w8, 64, 128, 64, 2, 2, 4, 2, false)
Q_TRIPLE_TILE(iq_64x64x64_s2w4, 64, 64, 64, 2, 2, 2, 2, false)
Q_TRIPLE_TILE(iq_128x64x32_s2w4, 128, 64, 32, 2, 2, 2, 2, true)
Q_TRIPLE_TILE(iq_128x128x64_s2w8, 128, 128, 64, 2, 2, 4, 2, true)
Q_TRIPLE_TILE(iq_128x128x32_s2w8, 128, 128, 32, 2, 2, 4, 2, true)
Q_TRIPLE_TILE(iq_192x128x64_s2w8, 192, 128, 64, 2, 4, 2, 1, true)
Q_TRIPLE_TILE(iq_192x128x32_s2w8, 192, 128, 32, 2, 4, 2, 1, true)
Q_TRIPLE_TILE(iq_128x192x64_s2w16, 128, 192, 64, 2, 4, 4, 1, true)

// ---- fp32 residual stream: h is kept in fp32 across layers; layer outputs (x) and the normalised rows (y) are fp16 ----
extern "C" __global__ void embed_f32(const half* table, const int* tok, float* out, int D) {
    const half* src = table + (size_t)tok[blockIdx.x] * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) out[(size_t)blockIdx.x * D + i] = h2f(src[i]);
}

// RMSNorm of fp32 rows -> fp16 (same math as `rmsnorm`, input not rounded).
extern "C" __global__ void rmsnorm_fin(const float* x, half* y, const float* w, int D, float eps) {
    __shared__ float sh[32];
    const float* xr = x + (size_t)blockIdx.x * D;
    half* yr = y + (size_t)blockIdx.x * D;
    float s = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { float v = xr[i]; s += v * v; }
    s = block_sum(s, sh);
    float inv = 1.f / sqrtf(s / (float)D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) yr[i] = f2h(xr[i] * inv * (1.f + w[i]));
}

extern "C" __global__ void add_f32(float* h, const half* x, long n) {
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x)
        h[i] = h[i] + h2f(x[i]);
}

// The loop of add_rmsnorm_f32 for D = 256 J with every load before the first store: a load that follows a store waits for it, eight times per row.
template <int J> FD void add_rmsnorm_t(float* h, const half* x, half* y, const float* w, float eps, float* sh) {
    const size_t at = (size_t)blockIdx.x * J * 256 + threadIdx.x;
    float v[J], g[J], s = 0.f;
    half a[J];
#pragma unroll
    for (int j = 0; j < J; j++) { v[j] = h[at + j * 256]; a[j] = x[at + j * 256]; g[j] = w[threadIdx.x + j * 256]; }
#pragma unroll
    for (int j = 0; j < J; j++) { v[j] += h2f(a[j]); s += v[j] * v[j]; h[at + j * 256] = v[j]; }
    s = block_sum(s, sh);
    const float inv = 1.f / sqrtf(s / (float)(J * 256) + eps);
#pragma unroll
    for (int j = 0; j < J; j++) y[at + j * 256] = f2h(v[j] * inv * (1.f + g[j]));
}
extern "C" __global__ void __launch_bounds__(256) add_rmsnorm_f32(float* h, const half* x, half* y, const float* w, int D, float eps) {
    __shared__ float sh[32];
    if (D == 1024) return add_rmsnorm_t<4>(h, x, y, w, eps, sh);
    if (D == 2048) return add_rmsnorm_t<8>(h, x, y, w, eps, sh);
    if (D == 2560) return add_rmsnorm_t<10>(h, x, y, w, eps, sh);
    size_t base = (size_t)blockIdx.x * D;
    float s = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = h[base + i] + h2f(x[base + i]);
        h[base + i] = v;
        s += v * v;
    }
    s = block_sum(s, sh);
    float inv = 1.f / sqrtf(s / (float)D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) y[base + i] = f2h(h[base + i] * inv * (1.f + w[i]));
}

// ---- Mixture of experts (src/moe.rs) ----
// What the router chose for the token of each request (row), by row * 8 + rank: weights and places (-1: the CPU team runs it; from MOE_FAR on: a place on the
// second card), and by row the weight of the shared expert. Then the `n` numbers row * 8 + rank whose experts are on the card. done: rows that are there. cpu,
// far: choices that the team and the second card run.
struct MoePick { float p[64]; int at[64]; float gate[8]; int n, done, cpu, far; int rank[64]; };
#define MOE_FAR 0x8000
// The page-locked memory that the cards and the CPU team share, in 32-bit words: 0 number of the last post, 32 the last post that the team has answered, 40 the
// last one that the second card has answered, 48 not 0: a card waited in vain, nobody waits any more; from 64 on the last MOE_POSTS posts of MOE_POST words each
// (layer, rows, two words with a bit for each row * 8 + rank that the team runs, then for each of them its expert in the low 16 bits, -1: a logit was NaN, and in
// the high ones its place on the second card, 0: not there, else counted from 1), then 8 hidden rows in fp16 and an fp32 row for each row * 8 + rank. A hidden
// row is only there if the team or the second card has work with it.
#define MOE_POSTS 64
#define MOE_POST 68
#define MOE_ROW (64 + MOE_POSTS * MOE_POST)
#define MOE_OUT (MOE_ROW + 8 * 1024)

// y[N] = W x in fp32, one warp per row (grid: N / 4 blocks): the router, whose weights are fp32 in the file.
extern "C" __global__ void __launch_bounds__(128) gemv_f32(const half* __restrict__ x, const float* __restrict__ W, float* __restrict__ y, int N, int K) {
    const int lane = threadIdx.x & 31, n = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (n >= N) return;
    float acc = 0.f;
    for (int k = lane * 4; k < K; k += 128) {
        const float4 w = *(const float4*)(W + (size_t)n * K + k);
        acc = fmaf(w.x, h2f(x[k]), acc);
        acc = fmaf(w.y, h2f(x[k + 1]), acc);
        acc = fmaf(w.z, h2f(x[k + 2]), acc);
        acc = fmaf(w.w, h2f(x[k + 3]), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[n] = acc;
}

// Choose the `used` most likely of E experts (z[row][E]: the shared expert's gate) for each row (block) and post them with the rows x[row][D] to the CPU team. Of
// equal logits the lower index wins. The weights are the softmax over the chosen ones: that over all, divided by the sum of the chosen, is the same. `places`:
// where each expert of the layer is on the card, page-locked memory that the team writes while no launch of this layer is on its way.
extern "C" __global__ void __launch_bounds__(256) moe_post(const half* x, const float* z, int D, int E, int used, int layer, unsigned* seq, MoePick* pick, unsigned* mail,
                                                           const volatile int* places) {
    __shared__ float sz[256];
    __shared__ int id[8], at[64], last;
    const int t = threadIdx.x, row = blockIdx.x, n = gridDim.x;
    unsigned* post = mail + 64 + *seq % MOE_POSTS * MOE_POST;
    x += (size_t)row * D; z += (size_t)row * (E + 1);
    if (t < E) sz[t] = z[t];
    if (t < 8) { id[t] = -1; at[t] = -1; }
    __syncthreads();
    if (t < E && sz[t] == sz[t]) {
        int rank = 0;
        for (int j = 0; j < E; j++) rank += sz[j] > sz[t] || (sz[j] == sz[t] && j < t);
        if (rank < used) { id[rank] = t; at[rank] = places[t]; }
    }
    __syncthreads();
    bool away = false;
    for (int k = 0; k < used; k++) away |= (unsigned)at[k] >= MOE_FAR;
    if (t == 0) {
        float p[8], sum = 0.f;
        for (int k = 0; k < used; k++) {
            p[k] = id[k] < 0 || id[0] < 0 ? NAN : expf(sz[id[k]] - sz[id[0]]);
            sum += p[k];
        }
        for (int k = 0; k < used; k++) { pick->p[row * 8 + k] = p[k] / sum; pick->at[row * 8 + k] = at[k]; }
        for (int k = 0; k < 8; k++) post[4 + row * 8 + k] = (id[k] & 0xffff) | (at[k] >= MOE_FAR ? at[k] - MOE_FAR + 1 : 0) << 16;
        pick->gate[row] = 1.f / (1.f + expf(-z[E]));
    }
    if (away) for (int i = t * 8; i < D; i += 256 * 8) *(uint4*)((half*)(mail + MOE_ROW) + (size_t)row * D + i) = *(const uint4*)(x + i);
    __threadfence_system();
    __syncthreads();
    if (n > 1) { // the block whose row is the last to be there posts all of them
        if (t == 0) last = atomicAdd(&pick->done, 1) == n - 1;
        __syncthreads();
        if (!last) return;
        __threadfence();
        if (t < n * 8 && t % 8 < used) at[t] = pick->at[t];
        __syncthreads();
    }
    if (t < n * 8 && t % 8 < used && (unsigned)at[t] < MOE_FAR) {
        int before = 0;
        for (int j = 0; j < t; j++) before += j % 8 < used && (unsigned)at[j] < MOE_FAR;
        pick->rank[before] = t;
    }
    if (t == 0) {
        int here = 0, cpu = 0;
        unsigned gone[2] = {0, 0};
        for (int j = 0; j < n * 8; j++) if (j % 8 < used) { if (at[j] < 0) { cpu++; gone[j / 32] |= 1u << j % 32; } else here += at[j] < MOE_FAR; }
        pick->n = here; pick->done = 0; pick->cpu = cpu; pick->far = n * used - here - cpu;
        post[0] = layer; post[1] = n; post[2] = gone[0]; post[3] = gone[1];
    }
    __threadfence_system();
    __syncthreads();
    if (t == 0) {
        const unsigned number = *seq + 1;
        *seq = number;
        *(volatile unsigned*)mail = number;
        __threadfence_system();
    }
}

// Experts on the card. Place i of a layer is `each` bytes at pool + i * each: gate, up and down, each in the planes of moe.rs (Planes). H: the kind of a matrix,
// see moe_low.
// The arithmetic is exact on tensor cores and on a CPU, and fp32 only where an order is given, so the bits depend neither on where an expert runs nor on what runs
// with it. 32 columns (a half: the low or the high nibbles of 32 bytes) have a scale and a min in common. x of a half becomes 16-bit integers X times one power of
// two p, and S = sum of q X is exact. A block of 256 columns adds d * scale * S p - dmin * min * p * sum of X of its 8 halves, and a row its blocks, in fp32.
#define MOE_C 8  // tokens that a tensor core instruction takes
#define MOE_MAGIC 0x4b400000u  // the bits of 1.5 * 2^23: an integer below 2^22 in size that is added to the bits is added to the value
#define MOE_MAGICF 12582912.f
// The sums q X over a half for rows lane / 4 and lane / 4 + 8 of 16 and tokens 2 (lane % 4) and the next of 8: S[2 row + token]. a: q of columns 8 (lane % 4) on for
// both rows, first 4 columns of each, then the next 4. x: the integers of the half (moe_ints), those of token c at 4 c. T: tokens that there are.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define MOE_MMA(name, at, bt) FD void name(float* d, const uint* a, uint b0, uint b1) { \
    uint r[4]; \
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32." at "." bt ".s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n" \
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(MOE_MAGIC)); \
    d[0] = __uint_as_float(r[0]); d[1] = __uint_as_float(r[1]); d[2] = __uint_as_float(r[2]); d[3] = __uint_as_float(r[3]); }
MOE_MMA(mma_u8u8, "u8", "u8")
MOE_MMA(mma_u8s8, "u8", "s8")
MOE_MMA(mma_s8u8, "s8", "u8")
MOE_MMA(mma_s8s8, "s8", "s8")
template <bool SIGNED, int T> FD void moe_products(float* S, const uint* a, const uint4* x, int lane) {
    const uint4 v = x[lane];
    float lo[4], up[4];
    if (SIGNED) { mma_s8u8(lo, a, v.x, v.y); mma_s8s8(up, a, v.z, v.w); } else { mma_u8u8(lo, a, v.x, v.y); mma_u8s8(up, a, v.z, v.w); }
#pragma unroll
    for (int k = 0; k < 4; k++) S[k] = fmaf(256.f, up[k] - MOE_MAGICF, lo[k] - MOE_MAGICF);
}
#else
template <bool SIGNED, int T> FD void moe_products(float* S, const uint* a, const uint4* x, int lane) {
    int s[2][8] = {};
#pragma unroll
    for (int c = 0; c < T && c < 8; c++) {
        const uint4 v = x[c * 4 + (lane & 3)];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const int X = (short)((&v.x)[i / 2] >> 16 * (i & 1));
#pragma unroll
            for (int r = 0; r < 2; r++) { const uint q = a[i / 4 * 2 + r] >> 8 * (i & 3); s[r][c] += (SIGNED ? (int)(signed char)q : (int)(q & 255)) * X; }
        }
    }
    // four lanes have the columns; each gets the sums of two tokens
#pragma unroll
    for (int r = 0; r < 2; r++) {
#pragma unroll
        for (int n = 4; n > 1; n /= 2) {
            const bool up = lane & n / 2;
#pragma unroll
            for (int c = 0; c < n; c++) { const int p = s[r][c], q = s[r][c + n]; s[r][c] = (up ? q : p) + __shfl_xor_sync(~0u, up ? p : q, n / 2); }
        }
        S[2 * r] = (float)s[r][0]; S[2 * r + 1] = (float)s[r][1];
    }
}
#endif

// The scales (low half) and mins (high half) of halves 2 c and 2 c + 1 of a block, a byte each, for c = 0 to 3.
FD void moe_six(uint4 h, uint* u) {
    const uint a = __byte_perm(h.y, h.z, 0x5410), b = __byte_perm(h.y, h.z, 0x7632), w = h.w >> 4;
    u[0] = a & 0x3f3f3f3f; u[1] = b & 0x3f3f3f3f;
    u[2] = (__byte_perm(h.w, w, 0x5410) & 0x0f0f0f0f) | (a >> 2 & 0x30303030);
    u[3] = (__byte_perm(h.w, w, 0x7632) & 0x0f0f0f0f) | (b >> 2 & 0x30303030);
}
// d times byte B of u, exact: d (2^23 + u) - d 2^23. dn = -d 2^23
template <int B> FD float moe_scaled(float d, float dn, uint u) { return fmaf(d, __uint_as_float(__byte_perm(u, 0x4b000000u, 0x7650 + B)), dn); }

struct MoeTile { const char* m; uint from, n; };  // an expert and some of its tokens
// 8 values of a half for this lane: their X as moe_products wants them, for tensor cores the low bytes and then the high ones. p and z = p * sum of X are of the
// half, which 4 lanes hold.
FD uint4 moe_ints(uint4 v, float& p, float& z) {
    uint e = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) { const uint w = (&v.x)[i]; e = max(e, max(w & 0x7fff, w >> 16 & 0x7fff)); }
    e = max(e, __shfl_xor_sync(~0u, e, 1));
    e = max(e, __shfl_xor_sync(~0u, e, 2));
    const uint he = max(e >> 10, 1u);
    const float up = __uint_as_float((156 - he) << 23);  // 2^(29 - he): the largest |x| comes to lie in [2^14, 2^15)
    p = he == 31 ? __uint_as_float(0x7fc00000) : __uint_as_float((98 + he) << 23);
    uint u[8], s = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const float2 f = __half22float2(*(const half2*)&(&v.x)[i]);
        u[2 * i] = __float_as_uint(fmaf(f.x, up, MOE_MAGICF)); u[2 * i + 1] = __float_as_uint(fmaf(f.y, up, MOE_MAGICF));
        s += u[2 * i] + u[2 * i + 1];
    }
    s += __shfl_xor_sync(~0u, s, 1);
    s += __shfl_xor_sync(~0u, s, 2);
    z = (float)(int)(s - 32u * MOE_MAGIC) * p;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint a = __byte_perm(u[0], u[1], 0x5140), b = __byte_perm(u[2], u[3], 0x5140), c = __byte_perm(u[4], u[5], 0x5140), d = __byte_perm(u[6], u[7], 0x5140);
    return make_uint4(__byte_perm(a, b, 0x5410), __byte_perm(c, d, 0x5410), __byte_perm(a, b, 0x7632), __byte_perm(c, d, 0x7632));
#else
    return make_uint4(__byte_perm(u[0], u[1], 0x5410), __byte_perm(u[2], u[3], 0x5410), __byte_perm(u[4], u[5], 0x5410), __byte_perm(u[6], u[7], 0x5410));
#endif
}
// The column where half h (0 to 7) of a block of 256 begins.
template <int H> FD int moe_col(int h) { return H == 2 ? h / 4 * 128 + h / 2 % 2 * 32 + h % 2 * 64 : h * 32; }

// Bytes of a block of 256 columns in each plane of a matrix, by kind H (Planes in moe.rs): 0 to 2 Q4_K, Q5_K and Q6_K, 3 Q8_0, and with a codebook 4 IQ2_XXS,
// 5 IQ2_XS and IQ2_S, 6 IQ3_XXS.
constexpr __host__ __device__ int moe_low(int H) { return H == 3 ? 256 : H == 4 || H == 5 ? 64 : 128; }
constexpr __host__ __device__ int moe_high(int H) { return H < 3 ? 32 * H : H == 5 ? 8 : 0; }
constexpr __host__ __device__ int moe_head(int H) { return H == 4 || H == 6 ? 8 : 16; }
static __device__ const unsigned short MOE_IQ2[1792] = {
#include "iq2.inc"
};
// v, and -v in the bytes where `neg` is 1. No byte of v is 0.
FD uint moe_signed(uint v, uint neg) { return (v ^ neg * 255u) + neg; }
// What a lane has of a block of 256 columns of 16 rows of P matrices [N, K]: the scales and mins, and its values of the four quarters of the block.
template <int P> struct MoeBlock { uint4 hd[P][2]; half d[P][2]; uint2 w[4][P][2], hi[4][P][2]; };
// Read block b of rows r0 to r0 + 15 of the matrices, the first at m.
template <int H, int K, int P> FD void moe_read(MoeBlock<P>& to, const char* m, int N, int r0, int b, int lane) {
    const int LOW = moe_low(H), HEAD = moe_head(H), SL = K / 256, t = lane & 3;
    const size_t rest = (size_t)N * SL * LOW, heads = rest + (size_t)N * SL * moe_high(H), next = heads + (size_t)N * SL * HEAD;
#pragma unroll
    for (int j = 0; j < P * 2; j++) {
        const size_t r = r0 + (lane >> 2) + j % 2 * 8;
        const char* at = m + j / 2 * next;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            uint2& hi = to.hi[c][j / 2][j % 2];
            const char* low = at + (r * SL + b) * LOW + c * (LOW / 4);
            if (H == 4 || H == 5) to.w[c][j / 2][j % 2].x = *(const uint*)(low + t * 4);
            else to.w[c][j / 2][j % 2] = *(const uint2*)(low + t * 8);
            if (H == 3) hi = *(const uint2*)(low + 32 + t * 8);
            else if (H == 5) hi.x = *(const uint16_t*)(at + rest + (r * SL + b) * 8 + c * 2);
            else if (H == 1 && K == 2048) hi = *(const uint2*)(at + rest + r * 256 + b * 32 + c * 8);
            else if (H == 1) hi.x = *(const uint16_t*)(at + rest + r * 64 + (b * 16 + c * 4 + t) * 2);
            else if (H == 2) hi.x = *(const uint*)(at + rest + r * 128 + (b * 16 + c * 4 + t) * 4);
        }
        if (HEAD == 8) { const uint2 v = *(const uint2*)(at + heads + (r * SL + b) * 8); to.hd[j / 2][j % 2] = make_uint4(v.x, v.y, 0, 0); }
        else to.hd[j / 2][j % 2] = *(const uint4*)(at + heads + (r * SL + b) * 16);
        if (H == 2) to.d[j / 2][j % 2] = ((const half*)(at + heads + (size_t)N * (K / 16)))[r * (K / 256) + b];
    }
}
// Such a block times T tokens. acc[i][4 n + 2 a + j] is for matrix i, row r0 + lane / 4 + 8 a and token 8 n + lane % 4 * 2 + j. x: the integers of token lane / 4
// by half; pz: p and z by half and token.
template <int H, int K, int T, int P> FD void moe_panels(const MoeBlock<P>& of, int lane, const uint4* x, const float2* pz, float (*acc)[(T + 7) / 8 * 4]) {
    const int G = (T + 7) / 8, t = lane & 3;
    float d[P][2], dm[P][2], dn[P][2], dmn[P][2];
    uint six[P][2][4];
#pragma unroll
    for (int j = 0; j < P; j++) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            if (H == 2) d[j][i] = h2f(of.d[j][i]);
            else if (H > 2) d[j][i] = h2f(*(const half*)&of.hd[j][i].x) * (H == 6 ? .25f : .125f);
            else { const float2 f = __half22float2(*(const half2*)&of.hd[j][i].x); d[j][i] = f.x; dm[j][i] = -f.y; moe_six(of.hd[j][i], six[j][i]); }
            dn[j][i] = d[j][i] * -8388608.f; dmn[j][i] = dm[j][i] * -8388608.f;
        }
#pragma unroll
        for (int i = 0; i < 4 * G; i++) acc[j][i] = 0.f;
    }
#pragma unroll
    for (int c = 0; c < 4; c++) {
        const uint2 (&w)[P][2] = of.w[c];
        uint hi[P][2][2];
        float a[P][2][2][2], mn[P][2][2];  // [panel][row][half][16 columns where those have a scale of their own]
#pragma unroll
        for (int j = 0; j < P; j++)
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const uint2 u = of.hi[c][j][i];
                if (H == 1 && K == 2048) { hi[j][i][0] = u.x >> (8 * t); hi[j][i][1] = u.y >> (8 * t); }
                else if (H == 1) { hi[j][i][0] = u.x; hi[j][i][1] = u.x >> 8; }
                else if (H == 2) { hi[j][i][0] = u.x; hi[j][i][1] = u.x >> 16; }
                if (H == 2) {
                    const signed char* sc = (const signed char*)&of.hd[j][i] + c / 2 * 8 + c % 2 * 2;
#pragma unroll
                    for (int s = 0; s < 2; s++) { a[j][i][s][0] = d[j][i] * (float)sc[4 * s]; a[j][i][s][1] = d[j][i] * (float)sc[4 * s + 1]; }
                } else if (H == 3) {
#pragma unroll
                    for (int s = 0; s < 2; s++) a[j][i][s][0] = q_half((&of.hd[j][i].x)[c] >> (16 * s));
                } else if (H > 3) {
#pragma unroll
                    for (int s = 0; s < 2; s++)
#pragma unroll
                        for (int e = 0; e < (H == 5 ? 2 : 1); e++) {
                            const int n = H == 5 ? c * 4 + s * 2 + e : c * 2 + s;  // the scale is 2 q + 1, q of 4 bits
                            a[j][i][s][e] = fmaf(d[j][i], __uint_as_float(0x4b000001u | ((&of.hd[j][i].y)[n / 8] >> (n % 8 * 4) & 15) << 1), dn[j][i]);
                        }
                } else {
                    // the upper 4 bits of a byte stay where they are: 16 times the value, so a 16th of the scale
                    const uint u = six[j][i][c];
                    const float k = H == 0 ? 1.f / 16.f : 1.f;
                    a[j][i][0][0] = moe_scaled<0>(d[j][i], dn[j][i], u); a[j][i][1][0] = moe_scaled<1>(d[j][i] * k, dn[j][i] * k, u);
                    mn[j][i][0] = moe_scaled<2>(dm[j][i], dmn[j][i], u); mn[j][i][1] = moe_scaled<3>(dm[j][i], dmn[j][i], u);
                }
            }
#pragma unroll
        for (int s = 0; s < 2; s++) {
            const int h = 2 * c + s;
            uint q[P][4];  // rows g and g + 8 of columns 0-3, then of 4-7 (columns 16 on for the instruction)
            uint codes[P][2], signs[P][2];
            if (H == 4 || H == 5) {
#pragma unroll
                for (int j = 0; j < P * 2; j++) {
                    const uint u = w[j / 2][j % 2].x >> (8 * s);
                    codes[j / 2][j % 2] = MOE_IQ2[H == 4 ? u & 255 : (of.hd[j / 2][j % 2].x >> 16) + (u & 255 | (of.hi[c][j / 2][j % 2].x >> (4 * t + 2 * s) & 3) << 8)];
                    signs[j / 2][j % 2] = u >> 16;
                }
            }
#pragma unroll
            for (int j = 0; j < P; j++)
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    if (H == 3) { q[j][k] = (&(s ? of.hi : of.w)[c][j][k & 1].x)[k >> 1]; continue; }
                    if (H == 4 || H == 5) {
                        const uint m = ((codes[j][k & 1] >> (8 * (k >> 1)) & 255) * 0x1001u & 0xf000fu) * 0x41u & 0x03030303u;
                        q[j][k] = moe_signed(m * 17 + 0x08080808u + (m >> 1 & 0x01010101u), (signs[j][k & 1] >> (4 * (k >> 1)) & 15) * 0x204081u & 0x01010101u);
                        continue;
                    }
                    const uint u = (&w[j][k & 1].x)[k >> 1], v = u >> (4 * s) & 0x0f0f0f0f;
                    if (H == 6) { const uint m = v & 0x07070707u; q[j][k] = moe_signed(m * 8 + 0x04040404u + (m + 0x01010101u >> 2 & 0x02020202u), v >> 3 & 0x01010101u); }
                    else if (H == 0) q[j][k] = s ? u & 0xf0f0f0f0 : v;
                    else if (H == 1) q[j][k] = v | ((hi[j][k & 1][s] >> (4 * (k >> 1)) & 15) * 0x02040810u & 0x10101010u);
                    else {
                        const uint f = v | (((hi[j][k & 1][s] >> (8 * (k >> 1)) & 255) * 0x1001u & 0xf000fu) * 0x410u & 0x30303030u);
                        q[j][k] = (f & 0x1f1f1f1fu) | (~f & 0x20202020u) * 7;  // f - 32
                    }
                }
#pragma unroll
            for (int n = 0; n < G; n++) {
                const float4 v = *(const float4*)&pz[(n * 8 + h) * MOE_C + 2 * t];
#pragma unroll
                for (int j = 0; j < P; j++)
#pragma unroll
                    for (int e = 0; e < (H == 2 || H == 5 ? 2 : 1); e++) {
                        uint f[4];
#pragma unroll
                        for (int k = 0; k < 4; k++) f[k] = H != 2 && H != 5 || t / 2 == e ? q[j][k] : 0;
                        float S[4];
                        moe_products<H >= 2, T>(S, f, x + (n * 8 + h) * 32, lane);
#pragma unroll
                        for (int k = 0; k < 4; k++) {
                            float& to = acc[j][4 * n + k];
                            to = fmaf(a[j][k >> 1][s][e], S[k] * (k & 1 ? v.z : v.x), to);
                            if (H < 2) to = fmaf(mn[j][k >> 1][s], k & 1 ? v.w : v.y, to);
                        }
                    }
            }
        }
    }
}
// The integers of the tokens of a tile, for all warps of a block: sx by block of 256 columns, token group, half and lane, and spz their p and z. row(i): the row of
// x for entry i. A barrier is needed before they are read.
template <int H, int SL, int G, class Row> FD void moe_tokens(uint4 (*sx)[G * 8 * 32], float2 (*spz)[G * 8 * MOE_C], const MoeTile& q, Row row) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    uint4 v[SL * G];  // one half of every block of columns, all on their way before the first is used
#pragma unroll
    for (int i = 0; i < SL * G; i++) {
        const int c = i / SL * 8 + g;
        v[i] = c < (int)q.n ? *(const uint4*)(row(q.from + c) + i % SL * 256 + moe_col<H>(warp) + t * 8) : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < SL * G; i++) {
        const int at = i / SL * 8 + warp;
        float p, z;
        sx[i % SL][at * 32 + lane] = moe_ints(v[i], p, z);
        if (t == 0) spz[i % SL][at * MOE_C + g] = make_float2(p, z);
    }
}
// The result from the products with one row of gate and up, where that of gate is rounded to fp16, because the CPU has silu only for those values (moe_silu), or
// with one of down.
FD void moe_put(half& to, float gate, float up) { to = f2h(silu(rh(gate)) * up); }
FD void moe_put(float& to, float down, float) { to = down; }
// The rows of MATS matrices [N, K] times the tokens of each of `tiles` tiles, up to T of them (1, 8 or 16). A block takes B rows for a tile, a warp 16 of them at a
// time. tile(i): the tile. row(i), out(i): the row of x and of the result for entry i.
template <int H, int K, int MATS, int T, int B, class Tile, class Row, class Out> FD void moe_tiles(int tiles, int N, Tile tile, Row row, Out out) {
    const int SL = K / 256, G = (T + 7) / 8;
    __shared__ uint4 sx[SL][G * 8 * 32];
    __shared__ float2 spz[SL][G * 8 * MOE_C];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    for (int u = blockIdx.x; u < tiles * (N / B); u += gridDim.x) {
        const MoeTile q = tile(u / (N / B));
        moe_tokens<H, SL, G>(sx, spz, q, row);
        __syncthreads();
        decltype(out(0u)) to[2 * G];
#pragma unroll
        for (int i = 0; i < 2 * G; i++) { const int c = i / 2 * 8 + 2 * t + i % 2; to[i] = c < (int)q.n ? out(q.from + c) : 0; }
        for (int r = u % (N / B) * B + warp * 16, end = (u % (N / B) + 1) * B; r < end; r += 128) {
            float sum[MATS][4 * G];
#pragma unroll
            for (int k = 0; k < MATS * 4 * G; k++) sum[k / (4 * G)][k % (4 * G)] = 0.f;
#pragma unroll (SL == 2 ? 2 : 1)
            for (int b = 0; b < SL; b++) {
                MoeBlock<MATS> of;
                float acc[MATS][4 * G];
                moe_read<H, K>(of, q.m, N, r, b, lane);
                moe_panels<H, K, T, MATS>(of, lane, sx[b], spz[b], acc);
#pragma unroll
                for (int k = 0; k < MATS * 4 * G; k++) sum[k / (4 * G)][k % (4 * G)] += acc[k / (4 * G)][k % (4 * G)];
            }
#pragma unroll
            for (int k = 0; k < 4 * G; k++) if (const auto p = to[(k >> 2) * 2 + (k & 1)]) moe_put(p[r + g + 8 * (k >> 1 & 1)], sum[0][k], sum[MATS - 1][k]);
        }
    }
}
// mid[e][512] = silu(gate x) * (up x), gate and up [512][2048], for the e-th choice that is on the card. The 8 warps of a block take the 8 blocks of 256 columns of
// 16 rows side by side: the memory is up to a quarter faster when neighbours are read at the same time. Then a lane adds what they found for its row, in the order
// of the columns. The next 16 rows are read before the products of these, which only pays with one block on an SM. The tokens of a prompt share weights, and are
// as fast or faster with `moe_tiles`.
template <int H> FD void moe_gate_up(const half* x, const char* pool, long each, half* mid, const MoePick* pick) {
    const int N = 512, K = 2048, SL = K / 256, B = 32;
    __shared__ uint4 sx[SL][8 * 32];
    __shared__ float2 spz[SL][8 * MOE_C];
    __shared__ float part[B / 16][SL][2][16];
    const int lane = threadIdx.x & 31, b = threadIdx.x >> 5, r = threadIdx.x;
    for (int u = blockIdx.x; u < pick->n * (N / B); u += gridDim.x) {
        const int e = u / (N / B), rank = pick->rank[e], r0 = u % (N / B) * B;
        const char* m = pool + (size_t)pick->at[rank] * each;
        MoeBlock<2> of[B / 16];
        moe_read<H, K>(of[0], m, N, r0, b, lane);
        moe_tokens<H, SL, 1>(sx, spz, MoeTile{m, (uint)e, 1}, [=](uint) { return x + (rank >> 3) * 2048; });
        __syncthreads();
#pragma unroll
        for (int i = 0; i < B / 16; i++) {
            if (i + 1 < B / 16) moe_read<H, K>(of[i + 1], m, N, r0 + (i + 1) * 16, b, lane);
            float acc[2][4];
            moe_panels<H, K, 1, 2>(of[i], lane, sx[b], spz[b], acc);
#pragma unroll
            for (int k = 0; k < 4; k++) if (lane % 4 == 0) part[i][b][k / 2][lane / 4 + k % 2 * 8] = acc[k / 2][k % 2 * 2];
            __syncthreads();
            if (r >= 16) continue;
            float y[2] = {0.f, 0.f};
#pragma unroll
            for (int k = 0; k < 2 * SL; k++) y[k % 2] += part[i][k / 2][k % 2][r];
            moe_put(mid[e * 512 + r0 + i * 16 + r], y[0], y[1]);
        }
    }
}
// y[row * 8 + rank][2048] = down mid, for the same choices. `down`: where that matrix is in a place.
template <int H> FD void moe_down(const half* mid, const char* pool, long each, long down, float* y, const MoePick* pick) {
    moe_tiles<H, 512, 1, 1, 128>(pick->n, 2048, [=](int e) { return MoeTile{pool + (size_t)pick->at[pick->rank[e]] * each + down, (uint)e, 1}; },
        [=](uint e) { return mid + e * 512; }, [=](uint e) { return y + (size_t)pick->rank[e] * 2048; });
}
extern "C" __global__ void __launch_bounds__(256) moe_gate_up_q4(const half* x, const char* pool, long each, half* mid, const MoePick* pick) { moe_gate_up<0>(x, pool, each, mid, pick); }
extern "C" __global__ void __launch_bounds__(256) moe_gate_up_q5(const half* x, const char* pool, long each, half* mid, const MoePick* pick) { moe_gate_up<1>(x, pool, each, mid, pick); }
extern "C" __global__ void __launch_bounds__(256) moe_gate_up_q8(const half* x, const char* pool, long each, half* mid, const MoePick* pick) { moe_gate_up<3>(x, pool, each, mid, pick); }
extern "C" __global__ void __launch_bounds__(256) moe_gate_up_iq2_xxs(const half* x, const char* pool, long each, half* mid, const MoePick* pick) { moe_gate_up<4>(x, pool, each, mid, pick); }
extern "C" __global__ void __launch_bounds__(256) moe_gate_up_iq2(const half* x, const char* pool, long each, half* mid, const MoePick* pick) { moe_gate_up<5>(x, pool, each, mid, pick); }
// down has room for two blocks on an SM, which is 5 to 9% faster; gate and up are faster with one block and more registers
extern "C" __global__ void __launch_bounds__(256, 2) moe_down_q4(const half* mid, const char* pool, long each, long down, float* y, const MoePick* pick) { moe_down<0>(mid, pool, each, down, y, pick); }
extern "C" __global__ void __launch_bounds__(256, 2) moe_down_q5(const half* mid, const char* pool, long each, long down, float* y, const MoePick* pick) { moe_down<1>(mid, pool, each, down, y, pick); }
extern "C" __global__ void __launch_bounds__(256, 2) moe_down_q6(const half* mid, const char* pool, long each, long down, float* y, const MoePick* pick) { moe_down<2>(mid, pool, each, down, y, pick); }
extern "C" __global__ void __launch_bounds__(256, 2) moe_down_q8(const half* mid, const char* pool, long each, long down, float* y, const MoePick* pick) { moe_down<3>(mid, pool, each, down, y, pick); }
extern "C" __global__ void __launch_bounds__(256, 2) moe_down_iq2_xxs(const half* mid, const char* pool, long each, long down, float* y, const MoePick* pick) { moe_down<4>(mid, pool, each, down, y, pick); }
extern "C" __global__ void __launch_bounds__(256, 2) moe_down_iq2(const half* mid, const char* pool, long each, long down, float* y, const MoePick* pick) { moe_down<5>(mid, pool, each, down, y, pick); }
extern "C" __global__ void __launch_bounds__(256, 2) moe_down_iq3_xxs(const half* mid, const char* pool, long each, long down, float* y, const MoePick* pick) { moe_down<6>(mid, pool, each, down, y, pick); }

// On the second card, for each layer of a decode step: wait for the next post, and take the experts in it that are here, with the rows x[row][D] that they need.
// Its launches are those of the first card's layers, in the same order; a post of another layer than `layer` means that they are not. One block.
FD bool moe_wait(const unsigned* mail, const unsigned* word, unsigned want) {  // false: in vain
    const long long t0 = clock64();
    while ((int)(*(const volatile unsigned*)word - want) < 0) if (*(const volatile unsigned*)(mail + 48) || clock64() - t0 > TRADE_WAIT) return false;
    return true;
}
extern "C" __global__ void __launch_bounds__(256) moe_take(unsigned* mail, unsigned* seq, MoePick* pick, half* x, int D, int layer) {
    __shared__ int at[64];
    __shared__ bool rows[8], good;
    const int t = threadIdx.x;
    const unsigned number = *seq + 1;
    const unsigned* post = mail + 64 + (number - 1) % MOE_POSTS * MOE_POST;
    if (t == 0) { good = moe_wait(mail, mail, number); __threadfence_system(); good = good && *(const volatile int*)post == layer; }
    __syncthreads();
    if (!good) {
        if (t == 0) { pick->n = 0; *(volatile unsigned*)(mail + 48) = 1; }
        return;
    }
    __threadfence_system();
    const int n = post[1];
    if (t < 8) rows[t] = false;
    if (t < 64) at[t] = t < n * 8 ? (int)(post[4 + t] >> 16) - 1 : -1;
    __syncthreads();
    if (t < 64 && at[t] >= 0) {
        int before = 0;
        for (int j = 0; j < t; j++) before += at[j] >= 0;
        pick->rank[before] = t; pick->at[t] = at[t];
        rows[t / 8] = true;
    }
    __syncthreads();
    if (t == 0) {
        int here = 0;
        for (int j = 0; j < 64; j++) here += at[j] >= 0;
        pick->n = here; *seq = number;
    }
    for (int r = 0; r < n; r++) if (rows[r]) for (int i = t * 8; i < D; i += 256 * 8) *(uint4*)(x + (size_t)r * D + i) = *(const uint4*)((const half*)(mail + MOE_ROW) + (size_t)r * D + i);
}
// Then the rows of these experts, by row * 8 + rank, back to the first card. One block.
extern "C" __global__ void __launch_bounds__(256) moe_send(unsigned* mail, const unsigned* seq, const MoePick* pick, const float* y, int D) {
    const int n = pick->n;
    if (n == 0) return;
    for (int e = 0; e < n; e++) {
        const size_t row = (size_t)pick->rank[e] * D;
        for (int i = threadIdx.x * 4; i < D; i += 256 * 4) *(float4*)((float*)(mail + MOE_OUT) + row + i) = *(const float4*)(y + row + i);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*)(mail + 40) = *seq;
}

// Wait for the answers to the last post of those that have a part in it, the team and the second card, then for each row (blockIdx.y) y[D] (the shared expert's
// output) = the sum of p_k times expert k's row, in the order of the ranks, plus gate * y. `card`: the rows of the experts on the card, by row * 8 + rank.
extern "C" __global__ void __launch_bounds__(128) moe_merge(half* y, int D, int used, const unsigned* seq, const MoePick* pick, unsigned* mail, const float* card) {
    const int row = blockIdx.y;
    __shared__ bool good;
    if (threadIdx.x == 0) {
        // the team never stays away: a thread of it that dies ends the program
        if (pick->cpu) while ((int)(*(const volatile unsigned*)(mail + 32) - *seq) < 0) { }
        good = !pick->far || moe_wait(mail, mail + 40, *seq);
        if (!good) *(volatile unsigned*)(mail + 48) = 1;
    }
    __syncthreads();
    __threadfence_system();
    if (!good) return; // the host finds the word
    const float4* rows[2] = {(const float4*)(mail + MOE_OUT), (const float4*)card};
    y += (size_t)row * D;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < D / 4; i += gridDim.x * blockDim.x) {
        float a[4] = {0.f, 0.f, 0.f, 0.f};
        for (int k = 0; k < used; k++) {
            const float4 v = rows[(unsigned)pick->at[row * 8 + k] < MOE_FAR][(size_t)(row * 8 + k) * (D / 4) + i];
            const float p = pick->p[row * 8 + k];
            a[0] = fmaf(p, v.x, a[0]); a[1] = fmaf(p, v.y, a[1]); a[2] = fmaf(p, v.z, a[2]); a[3] = fmaf(p, v.w, a[3]);
        }
        for (int c = 0; c < 4; c++) y[i * 4 + c] = f2h(fmaf(pick->gate[row], h2f(y[i * 4 + c]), a[c]));
    }
}

// ---- The logits of a decode step on two cards ----
// The second card has the last rows of the lm_head, and multiplies them while the first card does the others. host: the number of the last post, that of the last
// answer (word 16), the normed rows [n][D] of the post, and the logits of the second card [n][N].
#define HEAD_ROW 32
#define HEAD_OUT (HEAD_ROW + 8 * 1024)
extern "C" __global__ void __launch_bounds__(256) head_post(const half* x, int n, int D, unsigned* seq, unsigned* host) {
    for (int i = threadIdx.x * 8; i < n * D; i += 256 * 8) *(uint4*)((half*)(host + HEAD_ROW) + i) = *(const uint4*)(x + i);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*)host = ++*seq;
}
// `mail`: that of the experts, for the word that says that a wait was in vain.
extern "C" __global__ void __launch_bounds__(256) head_take(unsigned* mail, unsigned* seq, const unsigned* host, half* x, int n, int D) {
    __shared__ bool good;
    if (threadIdx.x == 0) {
        good = moe_wait(mail, host, *seq + 1);
        if (good) ++*seq; else *(volatile unsigned*)(mail + 48) = 1;
    }
    __syncthreads();
    __threadfence_system();
    if (good) for (int i = threadIdx.x * 8; i < n * D; i += 256 * 8) *(uint4*)(x + i) = *(const uint4*)((const half*)(host + HEAD_ROW) + i);
}
extern "C" __global__ void __launch_bounds__(256) head_send(const float* y, int count, const unsigned* seq, unsigned* host) {
    for (int i = threadIdx.x * 4; i < count; i += 256 * 4) *(float4*)((float*)(host + HEAD_OUT) + i) = *(const float4*)(y + i);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*)(host + 16) = *seq;
}
// y[n][V]: the tokens from `from` on.
extern "C" __global__ void __launch_bounds__(256) head_merge(unsigned* mail, const unsigned* seq, const unsigned* host, float* y, int n, int from, int V) {
    __shared__ bool good;
    if (threadIdx.x == 0) {
        good = moe_wait(mail, host + 16, *seq);
        if (!good) *(volatile unsigned*)(mail + 48) = 1;
    }
    __syncthreads();
    __threadfence_system();
    if (!good) return;
    const int N = V - from;
    for (int i = (blockIdx.x * 256 + threadIdx.x) * 4; i < n * N; i += gridDim.x * 256 * 4) *(float4*)(y + (size_t)(i / N) * V + from + i % N) = *(const float4*)((const float*)(host + HEAD_OUT) + i);
}

// ---- Experts for the rows of a prompt call ----
// The tokens of a call are grouped by expert, and an expert runs once for all of its tokens, a tile of them at a time.
// The experts of a launch: number, slot (a place of the layer, or with bit 15 a place for guests) and the number of token tiles in front of its first one.
struct MoeJob { uint16_t id, slot; int first; };
struct MoeJobs { int n, tiles; MoeJob job[256]; };
struct MoeRows { float* of[4]; };  // output rows by token and rank: ranks 2 i and 2 i + 1 of token t are rows 2 t and 2 t + 1 of of[i]

FD int rev5(int l) { return (l & 1) << 4 | (l & 2) << 2 | (l & 4) | (l & 8) >> 2 | (l & 16) >> 4; }
// 32 values per lane: lane l gets warp_sum of value rev5(l), with the same additions.
template <int S> FD void sums_step(float* v) {
    const bool up = threadIdx.x & S;
#pragma unroll
    for (int j = 0; j < S; j++) { const float a = v[2 * j], b = v[2 * j + 1]; v[j] = (up ? b : a) + __shfl_xor_sync(~0u, up ? a : b, S); }
}
FD float warp_sums(float* v) { sums_step<16>(v); sums_step<8>(v); sums_step<4>(v); sums_step<2>(v); sums_step<1>(v); return v[0]; }
FD float2 h2f2(uint w) { return __half22float2(*(const half2*)&w); }

// z[T][N] = X W^T in fp32 (K = 2048), summed as gemv_f32 does. A block takes MOE_C rows of x, a warp 4 rows of W at a time; the gridDim.y blocks with the same
// rows of x share the rows of W.
extern "C" __global__ void __launch_bounds__(256) gemm_f32(const half* __restrict__ x, const float* __restrict__ W, float* __restrict__ z, int T, int N) {
    __shared__ uint2 sx[MOE_C * 512];
    const int K = 2048, lane = threadIdx.x & 31, t0 = blockIdx.x * MOE_C, idx = rev5(lane), row = idx & 3, c0 = idx >> 2;
    for (int i = threadIdx.x; i < MOE_C * 512; i += 256) sx[i] = t0 + (i >> 9) < T ? ((const uint2*)(x + (size_t)(t0 + (i >> 9)) * K))[i & 511] : make_uint2(0, 0);
    __syncthreads();
    for (int n0 = (blockIdx.y * 8 + (threadIdx.x >> 5)) * 4; n0 < N; n0 += 32 * gridDim.y) {
        float s[32];
#pragma unroll
        for (int i = 0; i < 32; i++) s[i] = 0.f;
        for (int j = 0; j < 16; j++) {
            float4 w[4];
#pragma unroll
            for (int r = 0; r < 4; r++) w[r] = *(const float4*)(W + (size_t)min(n0 + r, N - 1) * K + j * 128 + lane * 4);
#pragma unroll
            for (int c = 0; c < MOE_C; c++) {
                const uint2 p = sx[c * 512 + j * 32 + lane];
                const float2 a = h2f2(p.x), b = h2f2(p.y);
#pragma unroll
                for (int r = 0; r < 4; r++) s[c * 4 + r] = fmaf(w[r].w, b.y, fmaf(w[r].z, b.x, fmaf(w[r].y, a.y, fmaf(w[r].x, a.x, s[c * 4 + r]))));
            }
        }
        const float v = warp_sums(s);
        if (t0 + c0 < T && n0 + row < N) z[(size_t)(t0 + c0) * N + n0 + row] = v;
    }
}

// The choice of moe_post for every row of z[T][E + 1]: id[t][8] (-1: a logit was NaN), p[t][8] and the shared expert's weight behind them; cnt: tokens per expert.
extern "C" __global__ void __launch_bounds__(256) moe_pick_rows(const float* z, int E, int used, int* id, float* p, int* cnt) {
    __shared__ float sz[256];
    __shared__ int sid[8];
    const int t = blockIdx.x, l = threadIdx.x;
    z += (size_t)t * (E + 1); id += t * 8; p += t * 9;
    if (l < E) sz[l] = z[l];
    if (l < 8) sid[l] = -1;
    __syncthreads();
    if (l < E && sz[l] == sz[l]) {
        int rank = 0;
        for (int j = 0; j < E; j++) rank += sz[j] > sz[l] || (sz[j] == sz[l] && j < l);
        if (rank < used) { sid[rank] = l; atomicAdd(cnt + l, 1); }
    }
    __syncthreads();
    if (l == 0) {
        float q[8], sum = 0.f;
        for (int k = 0; k < used; k++) {
            q[k] = sid[k] < 0 || sid[0] < 0 ? NAN : expf(sz[sid[k]] - sz[sid[0]]);
            sum += q[k];
        }
        for (int k = 0; k < 8; k++) { id[k] = k < used ? sid[k] : -1; p[k] = k < used ? q[k] / sum : 0.f; }
        p[8] = 1.f / (1.f + expf(-z[E]));
    }
}

// off[e]: the number of tokens with an expert before e, up to off[256]; next: a copy; cnt back to 0. host: the counts and their total, for the engine. One block.
extern "C" __global__ void __launch_bounds__(256) moe_group(int* cnt, int* off, int* next, int* host) {
    __shared__ int s[256];
    const int l = threadIdx.x;
    s[l] = cnt[l];
    __syncthreads();
    int before = 0;
    for (int j = 0; j < l; j++) before += s[j];
    off[l] = next[l] = before;
    host[l] = s[l];
    cnt[l] = 0;
    if (l == 255) off[256] = host[256] = before + s[l];
}
// list[off[e]..off[e + 1]]: the tokens of expert e, as token * 8 + rank, in no order.
extern "C" __global__ void __launch_bounds__(256) moe_list(const int* id, int n, int* next, uint* list) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n && id[i] >= 0) list[atomicAdd(next + id[i], 1)] = i;
}

FD MoeJob moe_job(const MoeJobs& J, int q) {  // the job with number q of the tiles
    int lo = 0, hi = J.n - 1;
    while (lo < hi) { const int c = (lo + hi + 1) / 2; if (J.job[c].first <= q) lo = c; else hi = c - 1; }
    return J.job[lo];
}
// Tile q of the experts in J, whose tiles have T tokens. `skip`: bytes in front of the matrix.
template <int T> FD MoeTile moe_tile(const MoeJobs& J, int q, const char* pool, long each, const char* guests, long guest, long skip, const uint* off) {
    const MoeJob j = moe_job(J, q);
    const uint from = off[j.id] + (q - j.first) * T;
    return {(j.slot >> 15 ? guests + (size_t)(j.slot & 0x7fff) * guest : pool + (size_t)j.slot * each) + skip, from, min((uint)T, off[j.id + 1] - from)};
}
// mid[i][512] for entry i of the list.
template <int H> FD void moe_rows_gate_up(const half* x, const char* pool, long each, const char* guests, long guest, half* mid, const uint* list, const uint* off, const MoeJobs& J) {
    moe_tiles<H, 2048, 2, 8, 128>(J.tiles, 512, [&](int q) { return moe_tile<8>(J, q, pool, each, guests, guest, 0, off); },
        [=](uint i) { return x + (size_t)(list[i] >> 3) * 2048; }, [=](uint i) { return mid + (size_t)i * 512; });
}
// The output row of every entry of the list, in the place of its token and rank. `down`: as in moe_down.
template <int H> FD void moe_rows_down(const half* mid, const char* pool, long each, const char* guests, long guest, long down, const MoeRows& y, const uint* list, const uint* off, const MoeJobs& J) {
    moe_tiles<H, 512, 1, 16, 512>(J.tiles, 2048, [&](int q) { return moe_tile<16>(J, q, pool, each, guests, guest, down, off); }, [=](uint i) { return mid + (size_t)i * 512; },
        [=](uint i) { const uint to = list[i]; return y.of[to >> 1 & 3] + ((size_t)(to >> 3) * 2 + (to & 1)) * 2048; });
}
#define MOE_ROWS_GATE_UP(name, H) extern "C" __global__ void __launch_bounds__(256) name(const half* x, const char* pool, long each, const char* guests, long guest, half* mid, const uint* list, const uint* off, const MoeJobs J) { moe_rows_gate_up<H>(x, pool, each, guests, guest, mid, list, off, J); }
#define MOE_ROWS_DOWN(name, H) extern "C" __global__ void __launch_bounds__(256, 2) name(const half* mid, const char* pool, long each, const char* guests, long guest, long down, const MoeRows y, const uint* list, const uint* off, const MoeJobs J) { moe_rows_down<H>(mid, pool, each, guests, guest, down, y, list, off, J); }
MOE_ROWS_GATE_UP(moe_rows_gate_up_q4, 0)
MOE_ROWS_GATE_UP(moe_rows_gate_up_q5, 1)
MOE_ROWS_GATE_UP(moe_rows_gate_up_q8, 3)
MOE_ROWS_GATE_UP(moe_rows_gate_up_iq2_xxs, 4)
MOE_ROWS_GATE_UP(moe_rows_gate_up_iq2, 5)
MOE_ROWS_DOWN(moe_rows_down_q4, 0)
MOE_ROWS_DOWN(moe_rows_down_q5, 1)
MOE_ROWS_DOWN(moe_rows_down_q6, 2)
MOE_ROWS_DOWN(moe_rows_down_q8, 3)
MOE_ROWS_DOWN(moe_rows_down_iq2_xxs, 4)
MOE_ROWS_DOWN(moe_rows_down_iq2, 5)
MOE_ROWS_DOWN(moe_rows_down_iq3_xxs, 6)

// For the experts of a prompt call that the CPU team runs: their hidden rows to page-locked memory, and their output rows from there. One block per entry of the
// list; here the jobs count entries, not tiles.
extern "C" __global__ void __launch_bounds__(256) moe_get_rows(const half* x, const uint* list, const uint* off, half* host, const MoeJobs J) {
    const MoeJob j = moe_job(J, blockIdx.x);
    const uint t = list[off[j.id] + blockIdx.x - j.first] >> 3;
    ((uint4*)(host + (size_t)blockIdx.x * 2048))[threadIdx.x] = ((const uint4*)(x + (size_t)t * 2048))[threadIdx.x];
}
extern "C" __global__ void __launch_bounds__(256) moe_put_rows(const float* host, const MoeRows y, const uint* list, const uint* off, const MoeJobs J) {
    const MoeJob j = moe_job(J, blockIdx.x);
    const uint to = list[off[j.id] + blockIdx.x - j.first];
    float4* out = (float4*)(y.of[to >> 1 & 3] + ((size_t)(to >> 3) * 2 + (to & 1)) * 2048);
    const float4* in = (const float4*)(host + (size_t)blockIdx.x * 2048);
    for (int i = threadIdx.x; i < 512; i += 256) out[i] = in[i];
}

// moe_merge for every token of a call.
extern "C" __global__ void __launch_bounds__(256) moe_merge_rows(half* y, int D, int used, const float* p, const MoeRows rows) {
    const int t = blockIdx.x;
    y += (size_t)t * D; p += t * 9;
    for (int i = threadIdx.x; i < D / 4; i += 256) {
        float a[4] = {0.f, 0.f, 0.f, 0.f};
        for (int k = 0; k < used; k++) {
            const float4 v = ((const float4*)(rows.of[k / 2] + ((size_t)t * 2 + k % 2) * D))[i];
            a[0] = fmaf(p[k], v.x, a[0]); a[1] = fmaf(p[k], v.y, a[1]); a[2] = fmaf(p[k], v.z, a[2]); a[3] = fmaf(p[k], v.w, a[3]);
        }
        for (int c = 0; c < 4; c++) y[i * 4 + c] = f2h(fmaf(p[8], h2f(y[i * 4 + c]), a[c]));
    }
}

// silu of every fp16 value, for the CPU team.
extern "C" __global__ void moe_silu(float* t) {
    const uint16_t i = (uint16_t)(blockIdx.x * blockDim.x + threadIdx.x);
    t[i] = silu(h2f(*(const half*)&i));
}

// ---- Qwen4 (src/qwen4.rs) ----
// The residual is four streams of HC_D values side by side, h [rows][4][HC_D] in fp32, and a hyper-connection makes the one input of a block from them.
#define HC_D 2048
#define HC_RANK 256
// Value j of a row of the n-gram table: IQ4_NL blocks of 32 values, an fp16 scale and 4-bit places in this list, values 0 to 15 in the low halves
__constant__ float NL_VALUES[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
FD float nl_value(const uint8_t* row, int j) {
    const uint8_t* b = row + j / 32 * 18;
    return h2f(*(const half*)b) * NL_VALUES[(b[2 + j % 16] >> (j % 32 / 16 * 4)) & 15];
}
// Value j of row t of the rows of D values that the CPU looked up in a table (src/embed.rs, src/qwen4.rs): IQ4_NL (type 20) or Q8_0 (8), blocks of 32 values with an
// fp16 scale
FD float embed_value(const uint8_t* rows, int type, size_t t, int D, int j) {
    if (type == 20) return nl_value(rows + t * (D / 32 * 18), j);
    const uint8_t* b = rows + (t * (D / 32) + j / 32) * 34;
    return h2f(*(const half*)b) * (float)(int8_t)b[2 + j % 32];
}
// h [T][streams][D] = the embeddings, in each stream. grid (T, streams)
extern "C" __global__ void embed_rows(const uint8_t* rows, float* h, int D, int type) {
    for (int j = threadIdx.x; j < D; j += blockDim.x) h[((size_t)blockIdx.x * gridDim.y + blockIdx.y) * D + j] = embed_value(rows, type, blockIdx.x, D, j);
}
// The 16 rows of 128 values that the n-gram table has for each token, side by side. grid (T)
extern "C" __global__ void ngram_rows(const uint8_t* rows, half* out, int type) {
    for (int j = threadIdx.x; j < HC_D; j += blockDim.x) out[(size_t)blockIdx.x * HC_D + j] = f2h(embed_value(rows, type, blockIdx.x, HC_D, j));
}

// The end of a block and the start of the next one: h += x * 2 sigmoid(inject / 4), with a value of `inject` per stream behind the HC_RANK of a row of `lo`,
// then y = the RMSNorm of every stream. Without x or without y only the other part. grid (rows, 4)
extern "C" __global__ void __launch_bounds__(256) hc_norm(float* h, const half* x, const half* lo, half* y, const float* w, int ld, float eps) {
    __shared__ float sh[32];
    const int row = blockIdx.x, st = blockIdx.y, tid = threadIdx.x;
    const size_t at = ((size_t)row * 4 + st) * HC_D + tid;
    float v[HC_D / 256], g[HC_D / 256], s = 0.f;
#pragma unroll
    for (int j = 0; j < HC_D / 256; j++) v[j] = h[at + j * 256];
    if (x) {
        const float in = 2.f / (1.f + expf(-.25f * h2f(lo[(size_t)row * ld + HC_RANK + st])));
#pragma unroll
        for (int j = 0; j < HC_D / 256; j++) g[j] = h2f(x[(size_t)row * HC_D + tid + j * 256]);
#pragma unroll
        for (int j = 0; j < HC_D / 256; j++) { v[j] += g[j] * in; h[at + j * 256] = v[j]; }
    }
    if (!y) return;
#pragma unroll
    for (int j = 0; j < HC_D / 256; j++) { g[j] = w[st * HC_D + tid + j * 256]; s += v[j] * v[j]; }
    s = block_sum(s, sh);
    const float inv = 1.f / sqrtf(s / (float)HC_D + eps);
#pragma unroll
    for (int j = 0; j < HC_D / 256; j++) y[at + j * 256] = f2h(v[j] * inv * (1.f + g[j]));
}
// out = silu(lo / 4), the input of the `up` matrix. grid (T)
extern "C" __global__ void hc_low(const half* lo, half* out, int ld) {
    for (int i = threadIdx.x; i < HC_RANK; i += blockDim.x) out[(size_t)blockIdx.x * HC_RANK + i] = f2h(silu(.25f * h2f(lo[(size_t)blockIdx.x * ld + i])));
}
// xn = the mean over the streams of xw * sigmoid(gate). grid (T)
extern "C" __global__ void hc_mix(const half* xw, const half* gate, half* xn) {
    for (int d = threadIdx.x; d < HC_D; d += blockDim.x) {
        float v = 0.f;
#pragma unroll
        for (int s = 0; s < 4; s++) {
            const size_t at = ((size_t)blockIdx.x * 4 + s) * HC_D + d;
            v += h2f(xw[at]) / (1.f + expf(-h2f(gate[at])));
        }
        xn[(size_t)blockIdx.x * HC_D + d] = f2h(.25f * v);
    }
}
// The product with `down` (Q8_0, N rows, 4 * HC_D columns) for the tokens of B requests, in HC_PARTS sums that hc_up_mix adds up: the few rows alone would
// keep only some of the SMs busy. parts [B][HC_PARTS][N]. grid (HC_PARTS, N / 16)
#define HC_PARTS 4
extern "C" __global__ void __launch_bounds__(128) hc_down(const half* x, const char* down, float* parts, int N, int B) {
    __shared__ __align__(16) unsigned char sm[Q8_SMEM(4, 2, 1)];
    q8_rows<4, 2, 1, HC_PARTS>(x, down, down, parts + blockIdx.x * N, 1, N, blockIdx.y * 16, blockIdx.y * 16 + 16, B, sm, blockIdx.x);
}
// hc_low, the product with `up` ([4 * HC_D][HC_RANK], T 8: Q8_0, see q8_at; 12: Q4_K, see QMat) and hc_mix in one launch, for the tokens of B requests. A block
// makes HC_V values of each row of xn, a warp for each stream, 16 at a time. The first one also leaves the values for the streams (hc_norm) in `lo`.
// grid (HC_D / HC_V)
#define HC_V 32
template <int T> FD void hc_up(const float* parts, half* lo, const char* up, const half* xw, half* xn, int ld, int B) {
    __shared__ float x[8][HC_RANK], part[8][4][HC_V];
    const int tid = threadIdx.x, st = tid >> 5, lane = tid & 31, c = lane & 3;
    const Q8Mat m = q8_mat(up, (size_t)4 * HC_D * HC_RANK);
    const QMat m4 = q_mat<12>(up, (size_t)4 * HC_D);
    auto low = [&](int b, int i) {
        const float* p = parts + (size_t)b * HC_PARTS * ld + i;
        float s = p[0];
#pragma unroll
        for (int j = 1; j < HC_PARTS; j++) s += p[j * ld];
        return s;
    };
    for (int b = 0; b < B; b++)
        for (int i = tid; i < HC_RANK; i += 128) x[b][i] = silu(.25f * low(b, i));
    if (blockIdx.x == 0 && tid < 4 * B) lo[(size_t)(tid >> 2) * ld + HC_RANK + (tid & 3)] = f2h(low(tid >> 2, HC_RANK + (tid & 3)));
    __syncthreads();
#pragma unroll 1
    for (int g = 0; g < HC_V / 16; g++) {
        const int d0 = blockIdx.x * HC_V + g * 16;
        Q8Part p[2];
        QLane<12> v[2];
#pragma unroll
        for (int j = 0; j < 2; j++) if (T == 8) q8_load(p[j], m, (st * HC_D + d0) / 16 * 2 + j, lane); else q_load(v[j], m4, (size_t)st * HC_D + d0 + (lane >> 2) + j * 8, 1, 0, c);
        for (int b = 0; b < B; b++) {
            float a[2] = {0.f, 0.f};  // rows lane / 4 and lane / 4 + 8
            if (T == 12) {
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    uint sc, mn;
                    q_scales(v[r].hdr, c, sc, mn);
#pragma unroll
                    for (int h = 0; h < 2; h++) {  // 32 columns
                        float s = 0.f, z = 0.f;
#pragma unroll
                        for (int e = 0; e < 32; e++) {
                            const uint q = (&(e & 16 ? v[r].n1 : v[r].n0).x)[e / 4 % 4] >> (8 * (e & 3) + 4 * h) & 15;
                            const float xe = x[b][c * 64 + h * 32 + e];
                            s = fmaf(xe, (float)q, s); z += xe;
                        }
                        a[r] += q_half(v[r].hdr.x) * (float)(sc >> (8 * h) & 255) * s - q_half(v[r].hdr.x >> 16) * (float)(mn >> (8 * h) & 255) * z;
                    }
                }
            } else
#pragma unroll
            for (int k = 0; k < 8; k++) {  // 32 columns
                const Q8Part& q = p[k >> 2];
                const float* xs = &x[b][k * 32 + c * 8];
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    const uint4& t = q.w[k >> 1 & 1][r];
                    float s = 0.f;
#pragma unroll
                    for (int e = 0; e < 8; e++) s += xs[e] * (float)((int)((&t.x)[(k & 1) * 2 + (e >> 2)] >> (8 * (e & 3)) & 255u) - 128);
                    a[r] += q_half((&q.d.x)[r * 2 + (k >> 1 & 1)] >> ((k & 1) * 16)) * s;
                }
            }
#pragma unroll
            for (int r = 0; r < 2; r++) { a[r] += __shfl_xor_sync(0xffffffffu, a[r], 1); a[r] += __shfl_xor_sync(0xffffffffu, a[r], 2); }
            if (c < 2) {
                const int i = (lane >> 2) + 8 * c;
                part[b][st][g * 16 + i] = h2f(xw[((size_t)b * 4 + st) * HC_D + d0 + i]) / (1.f + expf(-(c ? a[1] : a[0])));
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < HC_V * B; i += 128) {
        const float (&v)[4][HC_V] = part[i / HC_V];
        const int j = i % HC_V;
        xn[(size_t)(i / HC_V) * HC_D + blockIdx.x * HC_V + j] = f2h(.25f * (((v[0][j] + v[1][j]) + v[2][j]) + v[3][j]));
    }
}
extern "C" __global__ void __launch_bounds__(128) hc_up_mix(const float* parts, half* lo, const char* up, const half* xw, half* xn, int ld, int B) { hc_up<8>(parts, lo, up, xw, xn, ld, B); }
extern "C" __global__ void __launch_bounds__(128) hc_up_mix_q4(const float* parts, half* lo, const char* up, const half* xw, half* xn, int ld, int B) { hc_up<12>(parts, lo, up, xw, xn, ld, B); }

// The n-gram layer: every stream takes `value` as far as its normed state agrees with its part of `key`. h += that, and y = its RMSNorm for the convolution.
// wk, wq, wy: the weights of the norms of key, h and y. grid (rows, 4)
extern "C" __global__ void __launch_bounds__(256) ngram_gate(float* h, const half* key, const half* value, half* y, const float* wk, const float* wq, const float* wy, float eps) {
    __shared__ float sh[32];
    const int row = blockIdx.x, st = blockIdx.y, tid = threadIdx.x;
    const size_t at = ((size_t)row * 4 + st) * HC_D + tid;
    float a[HC_D / 256], v[HC_D / 256], sa = 0.f, sv = 0.f, dot = 0.f;
#pragma unroll
    for (int j = 0; j < HC_D / 256; j++) { a[j] = h2f(key[at + j * 256]); v[j] = h[at + j * 256]; sa += a[j] * a[j]; sv += v[j] * v[j]; }
    sa = 1.f / sqrtf(block_sum(sa, sh) / (float)HC_D + eps);
    sv = 1.f / sqrtf(block_sum(sv, sh) / (float)HC_D + eps);
#pragma unroll
    for (int j = 0; j < HC_D / 256; j++) {
        const int d = st * HC_D + tid + j * 256;
        dot += (a[j] * sa * (1.f + wk[d])) * (v[j] * sv * (1.f + wq[d]));
    }
    dot = block_sum(dot, sh) / sqrtf((float)HC_D);
    const float gate = 1.f / (1.f + expf(-copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot)));
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < HC_D / 256; j++) { a[j] = gate * h2f(value[(size_t)row * HC_D + tid + j * 256]); s += a[j] * a[j]; }
    s = 1.f / sqrtf(block_sum(s, sh) / (float)HC_D + eps);
#pragma unroll
    for (int j = 0; j < HC_D / 256; j++) {
        h[at + j * 256] = v[j] + a[j];
        y[at + j * 256] = f2h(a[j] * s * (1.f + wy[st * HC_D + tid + j * 256]));
    }
}
// h += silu of a convolution over y [T][C] by channel: four rows with two between each. The rows in front of the call are the NG_PAST of `past`.
#define NG_C (4 * HC_D)
#define NG_PAST 9
FD float ngram_sum(const float* w, float a, float b, float c, float d) { return silu(w[0] * a + w[1] * b + w[2] * c + w[3] * d); }
extern "C" __global__ void ngram_conv(float* h, const half* y, const half* past, const float* w, int T) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < (size_t)T * NG_C; i += (size_t)gridDim.x * blockDim.x) {
        const int t = (int)(i / NG_C), c = (int)(i % NG_C);
        auto row = [&](int r) { return h2f(r >= 0 ? y[(size_t)r * NG_C + c] : past[(size_t)(r + NG_PAST) * NG_C + c]); };
        h[i] += ngram_sum(w + c * 4, row(t - 9), row(t - 6), row(t - 3), row(t));
    }
}
// `past` = the last rows of it and y. grid (NG_C / blockDim)
extern "C" __global__ void ngram_past(const half* y, half* past, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    for (int r = 0; r < NG_PAST; r++) past[(size_t)r * NG_C + c] = r + T < NG_PAST ? past[(size_t)(r + T) * NG_C + c] : y[(size_t)(r + T - NG_PAST) * NG_C + c];
}
// Both for a token of each request, whose slot has past[slot[b]]. grid (NG_C / blockDim, B)
extern "C" __global__ void ngram_step(float* h, const half* y, half* const* past, const float* w, const int* slot) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    half* p = past[slot[b]] + c;
    half v[NG_PAST + 1];
#pragma unroll
    for (int r = 0; r < NG_PAST; r++) v[r] = p[(size_t)r * NG_C];
    v[NG_PAST] = y[(size_t)b * NG_C + c];
    h[(size_t)b * NG_C + c] += ngram_sum(w + c * 4, h2f(v[0]), h2f(v[3]), h2f(v[6]), h2f(v[9]));
#pragma unroll
    for (int r = 0; r < NG_PAST; r++) p[(size_t)r * NG_C] = v[r + 1];
}

// The same for the rows of a step with guesses (see conv_step_d). grid (NG_C / blockDim, rows)
extern "C" __global__ void ngram_step_d(float* h, const half* y, half* const* states, const float* w, const int* slot, const int* run) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, first = blockIdx.y, B = run[first] >> 8, drop = run[first] & 255;
    if (!B) return;
    h += (size_t)first * NG_C;
    y += (size_t)first * NG_C;
    half* past = states[slot[first]];
    half v[2 * DN_GUESS + NG_PAST + 1];
#pragma unroll
    for (int i = 0; i < NG_PAST; i++) v[DN_GUESS + i] = past[(size_t)i * NG_C + c];
    for (int i = 0; i < drop; i++) v[DN_GUESS - 1 - i] = past[(size_t)(NG_PAST + i) * NG_C + c];
    int n = DN_GUESS + NG_PAST - drop;
    for (int b = 0; b < B; b++) {
        v[n++] = y[(size_t)b * NG_C + c];
        h[(size_t)b * NG_C + c] += ngram_sum(w + c * 4, h2f(v[n - 10]), h2f(v[n - 7]), h2f(v[n - 4]), h2f(v[n - 1]));
    }
#pragma unroll
    for (int i = 0; i < NG_PAST; i++) past[(size_t)i * NG_C + c] = v[n - NG_PAST + i];
    for (int i = 0; i < B - 1; i++) past[(size_t)(NG_PAST + i) * NG_C + c] = v[n - NG_PAST - 1 - i];
}

// Sparse attention. Four small query heads per token score one key for every whole group of four tokens; the token attends to the QSA_KEEP groups with the
// highest scores and to the tokens behind the last whole group. Behind the keys in kc [kvheads][maxlen][256] lie the group keys [maxlen / 4][QSA_D], and then
// the raw keys of the last two groups, [8][QSA_D] by position % 8: guesses may begin the next group, and be wrong.
#define QSA_D 128
#define QSA_H 4
#define QSA_PART 1024  // groups that a block scores
FD half* qsa_keys(half* kc, int maxlen, int kvheads) { return kc + (size_t)kvheads * maxlen * 256; }
// out = v (shared, a value per thread) after RMSNorm and rope
FD void qsa_finish(float* v, half* out, const float* w, int pos, const float* inv_freq, int rot, float eps) {
    __shared__ float sh[32];
    const int i = threadIdx.x;
    const float x = v[i], s = block_sum(x * x, sh);
    v[i] = x * (1.f / sqrtf(s / (float)QSA_D + eps)) * (1.f + w[i]);
    __syncthreads();
    float y = v[i];
    if (i < rot) {
        const int j = i % (rot / 2);
        const float ang = (float)pos * inv_freq[j], c = cosf(ang), sn = sinf(ang), a = v[j], b = v[j + rot / 2];
        y = i < rot / 2 ? a * c - b * sn : b * c + a * sn;
    }
    out[i] = f2h(y);
}
// q [rows][QSA_H][QSA_D] in place; the token of row t is at at[t], or at pos0 + t without `at`. grid (rows * QSA_H)
extern "C" __global__ void __launch_bounds__(QSA_D) qsa_query(half* q, const float* w, const int* at, int pos0, const float* inv_freq, int rot, float eps) {
    __shared__ float v[QSA_D];
    const int t = blockIdx.x / QSA_H;
    q += (size_t)blockIdx.x * QSA_D;
    v[threadIdx.x] = h2f(q[threadIdx.x]);
    qsa_finish(v, q, w, at ? at[t] : pos0 + t, inv_freq, rot, eps);
}
// Keys of the whole groups among T tokens from pos0, a multiple of four, on, and the raw ones of the rest. grid (T / 4 + 1)
extern "C" __global__ void __launch_bounds__(QSA_D) qsa_pool(const half* raw, half* kc, int maxlen, int kvheads, const float* w, int pos0, int T, const float* inv_freq, int rot, float eps) {
    __shared__ float v[QSA_D];
    const int g = blockIdx.x, i = threadIdx.x;
    half* keys = qsa_keys(kc, maxlen, kvheads);
    const half* r = raw + (size_t)g * 4 * QSA_D + i;
    if (g == T / 4) {
        for (int j = 0; j < T % 4; j++) keys[((size_t)(maxlen / 4) + (pos0 + T / 4 * 4) % 8 + j) * QSA_D + i] = r[j * QSA_D];
        return;
    }
    v[i] = (((h2f(r[0]) + h2f(r[QSA_D])) + h2f(r[2 * QSA_D])) + h2f(r[3 * QSA_D])) * .25f;
    qsa_finish(v, keys + (size_t)(pos0 / 4 + g) * QSA_D, w, pos0 + g * 4, inv_freq, rot, eps);
}
// The same for a token of each request. grid (B)
extern "C" __global__ void __launch_bounds__(QSA_D) qsa_pool_s(const half* raw, half* const* kc, int maxlen, int kvheads, const float* w, const int* pos, const int* slot,
                                                               const float* inv_freq, int rot, float eps) {
    __shared__ float v[QSA_D];
    const int b = blockIdx.x, i = threadIdx.x, p = pos[b];
    half* keys = qsa_keys(kc[slot[b]], maxlen, kvheads);
    half* r = keys + ((size_t)(maxlen / 4) + p / 4 % 2 * 4) * QSA_D + i;
    const half x = raw[(size_t)b * QSA_D + i];
    if (p % 4 < 3) { r[p % 4 * QSA_D] = x; return; }
    v[i] = (((h2f(r[0]) + h2f(r[QSA_D])) + h2f(r[2 * QSA_D])) + h2f(x)) * .25f;
    qsa_finish(v, keys + (size_t)(p / 4) * QSA_D, w, p - 3, inv_freq, rot, eps);
}
// The same for the rows of a step with guesses. grid (rows)
extern "C" __global__ void __launch_bounds__(QSA_D) qsa_pool_d(const half* raw, half* const* kc, int maxlen, int kvheads, const float* w, const int* pos, const int* slot,
                                                               const int* run, const float* inv_freq, int rot, float eps) {
    __shared__ float v[QSA_D];
    const int i = threadIdx.x, first = blockIdx.x, B = run[first] >> 8;
    half* keys = qsa_keys(kc[slot[first]], maxlen, kvheads);
    for (int b = first; b < first + B; b++) {
        const int p = pos[b];
        half* r = keys + ((size_t)(maxlen / 4) + p / 4 % 2 * 4) * QSA_D + i;
        const half x = raw[(size_t)b * QSA_D + i];
        if (p % 4 < 3) { r[p % 4 * QSA_D] = x; continue; }
        v[i] = (((h2f(r[0]) + h2f(r[QSA_D])) + h2f(r[2 * QSA_D])) + h2f(x)) * .25f;
        qsa_finish(v, keys + (size_t)(p / 4) * QSA_D, w, p - 3, inv_freq, rot, eps);
        __syncthreads();
    }
}
// s[g] = the score of group g for the token with queries q, for the block's part of the first G groups. The reference divides by sqrt(QSA_D), which changes no order.
FD void qsa_scores(const half* q, const half* keys, float* s, int G) {
    __shared__ float qs[QSA_H * QSA_D];
    const int tid = threadIdx.x, lane = tid & 31, lo = blockIdx.x * QSA_PART, hi = min(G, lo + QSA_PART);
    if (G <= QSA_KEEP || lo >= hi) return;
    qs[tid] = h2f(q[tid]); qs[tid + 256] = h2f(q[tid + 256]);
    __syncthreads();
    for (int g = lo + (tid >> 5); g < hi; g += 8) {
        const uint2 u = ((const uint2*)(keys + (size_t)g * QSA_D))[lane];
        float sum = 0.f;
#pragma unroll
        for (int h = 0; h < QSA_H; h++) {
            float d = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) d += qs[h * QSA_D + lane * 4 + i] * h2f(((const half*)&u)[i]);
            sum += fmaxf(warp_sum(d), 0.f);
        }
        if (lane == 0) s[g] = sum;
    }
}
// Tokens from position pos0 on, scores in s [rows][ld]. grid (parts, rows)
extern "C" __global__ void __launch_bounds__(256) qsa_score(const half* q, half* kc, float* s, int maxlen, int kvheads, int pos0, int ld) {
    const int t = blockIdx.y;
    qsa_scores(q + (size_t)t * QSA_H * QSA_D, qsa_keys(kc, maxlen, kvheads), s + (size_t)t * ld, (pos0 + t + 1) / 4);
}
// A token of each request. grid (parts, B)
extern "C" __global__ void __launch_bounds__(256) qsa_score_s(const half* q, half* const* kc, float* s, int maxlen, int kvheads, const int* pos, const int* slot, int ld) {
    const int b = blockIdx.y;
    qsa_scores(q + (size_t)b * QSA_H * QSA_D, qsa_keys(kc[slot[b]], maxlen, kvheads), s + (size_t)b * ld, (pos[b] + 1) / 4);
}
// The QSA_KEEP of G > QSA_KEEP groups with the highest scores, of equal ones the earlier. LIST: their numbers, ascending. Else a bit for each, a byte for the
// 8 groups of a key tile, in `tiles` bytes; what is behind the groups counts as picked.
template <bool LIST> FD void qsa_pick(const float* s, int G, uint8_t* mask, int tiles, int* list) {
    __shared__ int bin[256], scan[256], found[2];
    const int tid = threadIdx.x;
    const uint* v = (const uint*)s;  // no score is negative, so their bits have their order
    auto from_here = [&](int n) {    // the sum of n over this thread and all behind it
        for (int o = 1; o < 256; o *= 2) {
            scan[tid] = n;
            __syncthreads();
            if (tid + o < 256) n += scan[tid + o];
            __syncthreads();
        }
        return n;
    };
    // a digit of the lowest picked score at a time: `need` of the scores that begin with the digits in `top` are picked
    uint top = 0;
    int need = QSA_KEEP;
    for (int sh = 24; sh >= 0; sh -= 8) {
        bin[tid] = 0;
        __syncthreads();
        for (int i = tid; i < G; i += 256) if (sh == 24 || v[i] >> (sh + 8) == top) atomicAdd(&bin[v[i] >> sh & 255u], 1);
        __syncthreads();
        const int own = bin[tid], all = from_here(own);
        if (all >= need && all - own < need) { found[0] = tid; found[1] = need - (all - own); }
        __syncthreads();
        top = top << 8 | found[0];
        need = found[1];
        __syncthreads();
    }
    // thread 255 has the first part of the groups, so that those behind a thread come before its own
    const int n = LIST ? (G + 7) / 8 : tiles, per = (n + 255) / 256, t0 = min((255 - tid) * per, n), t1 = min(t0 + per, n), end = min(t1 * 8, G);
    int same = 0;
    for (int i = t0 * 8; i < end; i++) same += v[i] == top;
    const int left = need - (from_here(same) - same);
    int take = left;
    if constexpr (LIST) {
        int own = 0;
        for (int i = t0 * 8; i < end; i++) if (v[i] > top || (v[i] == top && take-- > 0)) own++;
        int at = from_here(own) - own;
        take = left;
        for (int i = t0 * 8; i < end; i++) if (v[i] > top || (v[i] == top && take-- > 0)) list[at++] = i;
    } else {
        for (int t = t0; t < t1; t++) {
            uint bits = 0;
            for (int i = t * 8; i < t * 8 + 8; i++) if (i >= G || v[i] > top || (v[i] == top && take-- > 0)) bits |= 1u << (i & 7);
            mask[t] = (uint8_t)bits;
        }
    }
}
// grid (rows)
extern "C" __global__ void __launch_bounds__(256) qsa_mask(const float* s, uint8_t* mask, int pos0, int ld, int stride) {
    const int t = blockIdx.x, G = (pos0 + t + 1) / 4;
    mask += (size_t)t * stride;
    if (G > QSA_KEEP) return qsa_pick<false>(s + (size_t)t * ld, G, mask, stride, nullptr);
    for (int i = threadIdx.x; i < stride; i += 256) mask[i] = 255;
}
// grid (B)
extern "C" __global__ void __launch_bounds__(256) qsa_list(const float* s, int* list, const int* pos, int ld) {
    const int b = blockIdx.x, G = (pos[b] + 1) / 4;
    if (G > QSA_KEEP) qsa_pick<true>(s + (size_t)b * ld, G, nullptr, 0, list + (size_t)b * QSA_KEEP);
}
// attn_dec_part_s and attn_dec_merge_s over the picked keys. grids (9, B * groups of 4 query heads) and (heads, B)
FD int qsa_len(int L) { return L / 4 > QSA_KEEP ? QSA_KEEP * 4 + L % 4 : L; }
extern "C" __global__ void __launch_bounds__(256) qsa_dec_part_s(const half* q, half* const* kc, half* const* vc, float* part, const int* pos, const int* slot, int maxlen,
                                                                 int groups, int len, float scale, int per, const int* list) {
    const int b = blockIdx.y / groups, g = blockIdx.y % groups, L = pos[b] + 1, sl = slot[b], n = qsa_len(L), splits = (n + 255) / 256;
    if (L <= 256 || (int)blockIdx.x >= splits) return;
    dec_split<true>(q + (size_t)b * groups * 4 * 256, kc[sl], vc[sl], part + (size_t)b * len, blockIdx.x, g, n, maxlen, splits, scale, per,
                    n < L ? list + (size_t)b * QSA_KEEP : nullptr, L / 4 * 4);
}
extern "C" __global__ void __launch_bounds__(256) qsa_dec_merge_s(const float* part, half* out, const int* pos, int heads, int len) {
    const int h = blockIdx.x, b = blockIdx.y, L = pos[b] + 1;
    if (L > 256) dec_merge_head(part + (size_t)b * len, out + (size_t)b * heads * 256, h, (qsa_len(L) + 255) / 256);
}

// ---- The layer that guesses the next token (src/draft.rs) ----
// A hidden state is a row of S streams of D values, a multiple of 256: four in Qwen4, else one.
// y = v * (1 + w) / its RMS, for one stream
template <class V, class Y> FD void draft_rms(V value, Y* y, const float* w, int D, float eps) {
    __shared__ float sh[32];
    float v[16], s = 0.f;  // D is 4,096 at most
    for (int j = 0; j < D / 256; j++) { v[j] = value(threadIdx.x + j * 256); s += v[j] * v[j]; }
    s = 1.f / sqrtf(block_sum(s, sh) / (float)D + eps);
    for (int j = 0; j < D / 256; j++) {
        const int i = threadIdx.x + j * 256;
        const float x = v[j] * s * (1.f + w[i]);
        if constexpr (sizeof(Y) == 2) y[i] = f2h(x); else y[i] = x;
    }
}
// y = the RMSNorm of the tokens' embeddings, from rows of the table. grid (T)
extern "C" __global__ void __launch_bounds__(256) draft_embed(const uint8_t* rows, half* y, const float* w, float eps, int type, int D) {
    const int t = blockIdx.x;
    draft_rms([&](int i) { return embed_value(rows, type, t, D, i); }, y + (size_t)t * D, w, D, eps);
}
// Keep the hidden states h of the rows of a step: row r of a request in to[slot][r], and what the layer itself gives (`own`) behind those of a step. With w
// their RMSNorm, which is what the layer reads. Without `slot` row b goes to to[b]. grid (rows, S)
extern "C" __global__ void __launch_bounds__(256) draft_keep(const float* h, float* to, const float* w, const int* slot, int own, int D, float eps) {
    const int b = blockIdx.x, S = gridDim.y;
    int at = b;
    if (slot) {
        at = own ? DN_GUESS + 1 : 0;
        for (int r = b; !own && r > 0 && slot[r - 1] == slot[b]; r--) at++;
        at += slot[b] * (DN_GUESS + 2);
    }
    h += ((size_t)b * S + blockIdx.y) * D;
    to += ((size_t)at * S + blockIdx.y) * D;
    if (w) return draft_rms([&](int i) { return h[i]; }, to, w, D, eps);
    for (int i = threadIdx.x; i < D; i += 256) to[i] = h[i];
}
// y = the RMSNorm of the kept states from[t]. grid (T, S)
extern "C" __global__ void __launch_bounds__(256) draft_norm(const float* kept, const int* from, half* y, const float* w, float eps, int D) {
    const int t = blockIdx.x, st = blockIdx.y, S = gridDim.y;
    const float* x = kept + ((size_t)from[t] * S + st) * D;
    draft_rms([&](int i) { return x[i]; }, y + ((size_t)t * S + st) * D, w + (size_t)st * D, D, eps);
}
// The input of the layer: h [T][S][D] = a [T][D] for each stream + b [T][S][D]. grid (T, S)
extern "C" __global__ void draft_sum(float* h, const half* a, const half* b, int D) {
    const size_t t = blockIdx.x, at = (t * gridDim.y + blockIdx.y) * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) h[at + i] = h2f(a[t * D + i]) + h2f(b[at + i]);
}
// For each row of logits, `ld` apart: the most likely of the first n tokens (-1 if there is none), how likely it is among them, and its logit (their bits). grid (rows)
extern "C" __global__ void __launch_bounds__(1024) draft_best(const float* z, int n, int ld, int* out) {
    __shared__ float sh[32], top[32];
    __shared__ int at[32];
    z += (size_t)blockIdx.x * ld;
    out += blockIdx.x * 3;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float m = -INFINITY, s = 0.f;
    int mi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += 1024) if (z[i] > m) { m = z[i]; mi = i; }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float a = __shfl_xor_sync(~0u, m, o);
        const int ai = __shfl_xor_sync(~0u, mi, o);
        if (a > m || (a == m && ai < mi)) { m = a; mi = ai; }
    }
    if (lane == 0) { top[warp] = m; at[warp] = mi; }
    __syncthreads();
    m = top[0]; mi = at[0];
    for (int w = 1; w < 32; w++) if (top[w] > m || (top[w] == m && at[w] < mi)) { m = top[w]; mi = at[w]; }
    for (int i = threadIdx.x; i < n; i += 1024) s += expf(z[i] - m);
    s = block_sum(s, sh);
    if (threadIdx.x == 0) { out[0] = mi == 0x7fffffff ? -1 : mi; out[1] = __float_as_int(1.f / s); out[2] = __float_as_int(m); }
}

// ---- The picture part of Qwen3.5 and Qwen4 (vision.rs): a vision transformer. h: fp32 [N patches][D], everything else fp16.
// Rows r0.. of a matrix [n][k] in fp16 from raw rows of k0 values of ggml type `type` (fp32, fp16 or bf16). What the raw one lacks is 0: the GEMM tiles take K in
// steps of 32.
extern "C" __global__ void vis_put(const void* raw, half* w, int r0, int rows, int k0, int n0, int k, int type) {
    const long all = (long)rows * k;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < all; i += (long)gridDim.x * blockDim.x) {
        const long r = i / k; const int c = (int)(i % k);
        half v = __float2half_rn(0.f);
        if (c < k0 && r0 + r < n0) {
            const long at = r * k0 + c;
            if (type == 0) v = f2h(((const float*)raw)[at]);
            else { const ushort u = ((const ushort*)raw)[at]; v = type == 30 ? f2h(__uint_as_float((uint)u << 16)) : *(const half*)&u; }
        }
        w[(size_t)(r0 + r) * k + c] = v;
    }
}
// Where patch t is: the four patches of a token stand together, the tokens row by row.
FD int2 vis_at(int t, int cols) {  // x: row, y: column
    const int token = t >> 2;
    return make_int2(token / (cols >> 1) * 2 + (t >> 1 & 1), token % (cols >> 1) * 2 + (t & 1));
}
// h = x + bias + the table of positions [side][side][D] at the patch's place in it (bilinear, corner on corner). grid (N)
extern "C" __global__ void __launch_bounds__(256) vis_start(const half* x, const float* bias, const float* table, float* h, int rows, int cols, int D, int side) {
    const int t = blockIdx.x; const int2 p = vis_at(t, cols);
    const float y = (float)p.x * (side - 1) / max(rows - 1, 1), z = (float)p.y * (side - 1) / max(cols - 1, 1);
    const int y0 = (int)y, z0 = (int)z, y1 = min(y0 + 1, side - 1), z1 = min(z0 + 1, side - 1);
    const float a = y - y0, b = z - z0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        auto at = [&](int r, int c) { return table[((size_t)r * side + c) * D + d]; };
        const float pos = at(y0, z0) * ((1.f - a) * (1.f - b)) + at(y0, z1) * ((1.f - a) * b) + at(y1, z0) * (a * (1.f - b)) + at(y1, z1) * (a * b);
        const size_t i = (size_t)t * D + d;
        h[i] = h2f(x[i]) + bias[d] + pos;
    }
}
// LayerNorm: y = (h - mean) / sqrt(variance + 1e-6) * w + b. grid (N)
extern "C" __global__ void __launch_bounds__(256) vis_norm(const float* h, const float* w, const float* b, half* y, int D) {
    __shared__ float sh[32];
    h += (size_t)blockIdx.x * D; y += (size_t)blockIdx.x * D;
    float s = 0.f, v = 0.f;
    for (int d = threadIdx.x; d < D; d += 256) s += h[d];
    const float mean = block_sum(s, sh) / D;
    __syncthreads();
    for (int d = threadIdx.x; d < D; d += 256) { const float x = h[d] - mean; v += x * x; }
    const float inv = 1.f / sqrtf(block_sum(v, sh) / D + 1e-6f);
    for (int d = threadIdx.x; d < D; d += 256) y[d] = f2h((h[d] - mean) * inv * w[d] + b[d]);
}
// Q, K and V + bias of patches r0.. (x [rows][3][heads][hd]) as attn_fa_t takes them: q [N][heads][pad], k and v [heads][N][pad]. Q and K turn with the patch's row
// in one half of the pairs (i, i + hd / 2) and with its column in the other; Q has the scale 1 / sqrt(hd) in it. grid (rows, heads), hd / 2 threads or more
extern "C" __global__ void vis_qkv(const half* x, const float* bias, half* q, half* k, half* v, int r0, int N, int cols, int heads, int hd, int pad) {
    const int t = r0 + blockIdx.x, h = blockIdx.y, half_ = hd / 2, i = threadIdx.x;
    if (i >= pad / 2) return;
    half *qt = q + ((size_t)t * heads + h) * pad, *kt = k + ((size_t)h * N + t) * pad, *vt = v + ((size_t)h * N + t) * pad;
    if (i >= half_) {  // the values behind the head's own
        const half zero = __float2half_rn(0.f); const int d = hd + (i - half_) * 2;
        for (int j = d; j < d + 2; j++) { qt[j] = zero; kt[j] = zero; vt[j] = zero; }
        return;
    }
    const int D = heads * hd, quarter = hd / 4; const int2 p = vis_at(t, cols);
    const float ang = (float)(i < quarter ? p.x : p.y) * (1.f / powf(10000.f, (float)(2 * (i % quarter)) / (float)half_)), c = cosf(ang), s = sinf(ang);
    auto in = [&](int m, int d) { const int at = m * D + h * hd + d; return h2f(x[(size_t)blockIdx.x * 3 * D + at]) + bias[at]; };
    const float qa = in(0, i), qb = in(0, i + half_), ka = in(1, i), kb = in(1, i + half_), m = 1.f / sqrtf((float)hd);
    qt[i] = f2h((qa * c - qb * s) * m); qt[i + half_] = f2h((qb * c + qa * s) * m);
    kt[i] = f2h(ka * c - kb * s); kt[i + half_] = f2h(kb * c + ka * s);
    vt[i] = f2h(in(2, i) * (1.f / KV_V)); vt[i + half_] = f2h(in(2, i + half_) * (1.f / KV_V));
}
// Attention of all patches to all: out [N][D]. grid (ceil(N / 128), heads), dynamic shared memory 3 * 2 * 32 * (pad + 8) * 2
extern "C" __global__ void __launch_bounds__(256) vis_attn_64(const half* q, const half* k, const half* v, half* out, int N, int heads) {
    attn_fa_t<false, 64, true>(q, k, v, out, 0, N, N, heads, 1.f, 1);
}
extern "C" __global__ void __launch_bounds__(256) vis_attn_72(const half* q, const half* k, const half* v, half* out, int N, int heads) {
    attn_fa_t<false, 80, true, 72>(q, k, v, out, 0, N, N, heads, 1.f, 1);
}
// h += x + bias, n values in rows of D
extern "C" __global__ void vis_add(float* h, const half* x, const float* bias, long n, int D) {
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) h[i] += h2f(x[i]) + bias[i % D];
}
// x = gelu(x + bias) for the first D of the ld values of a row; `exact`: with the error function, else as PyTorch's "tanh"
extern "C" __global__ void vis_gelu(half* x, const float* bias, long n, int D, int ld, int exact) {
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        const int d = (int)(i % ld);
        if (d >= D) continue;
        const float v = h2f(x[i]) + bias[d];
        x[i] = f2h(exact ? v * normcdff(v) : 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v))));
    }
}
