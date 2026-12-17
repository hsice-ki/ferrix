// Ferrix CUDA kernels, baseline (no fused / flash kernels yet; see GitHub issues).
// Activations are bf16 [T, dim] row-major. All math is fp32; results are rounded to bf16
// at the same points the HF reference rounds (so errors stay comparable).
// Compiled by build.rs to a cubin per native arch plus compute_60 PTX (JIT fallback). No fast-math.
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

typedef __nv_bfloat16 bf16;
#define FD __device__ __forceinline__

FD float f(bf16 x) { return __bfloat162float(x); }
FD bf16 b(float x) { return __float2bfloat16(x); }               // round to nearest even
FD float rb(float x) { return __bfloat162float(__float2bfloat16(x)); }  // round trip through bf16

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

// out[t] = table[tok[t]]
__global__ void embed(const bf16* table, const int* tok, bf16* out, int D) {
    const bf16* src = table + (size_t)tok[blockIdx.x] * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) out[(size_t)blockIdx.x * D + i] = src[i];
}

// RMSNorm, zero-centered weight: y = x * rsqrt(mean(x^2)+eps) * (1+w). One block per row.
__global__ void rmsnorm(const bf16* x, long xs, bf16* y, long ys, const float* w, int D, float eps) {
    __shared__ float sh[32];
    const bf16* xr = x + (size_t)blockIdx.x * xs;
    bf16* yr = y + (size_t)blockIdx.x * ys;
    float s = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { float v = f(xr[i]); s += v * v; }
    s = block_sum(s, sh);
    float inv = 1.f / sqrtf(s / (float)D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) yr[i] = b(f(xr[i]) * inv * (1.f + w[i]));
}

// Partial RoPE in place on x [T, heads, 256]; rotates the first `rot` dims as (i, i+rot/2) pairs.
// cos/sin are rounded to bf16 and every product rounded like torch bf16 ops.
__global__ void rope(bf16* x, int heads, int pos0, const float* inv_freq, int rot) {
    int r = blockIdx.x, t = r / heads, i = threadIdx.x;
    if (i >= rot / 2) return;
    float ang = (float)(pos0 + t) * inv_freq[i];
    float c = rb(cosf(ang)), s = rb(sinf(ang));
    bf16* p = x + (size_t)r * 256;
    float a = f(p[i]), bb = f(p[i + rot / 2]);
    p[i] = b(rb(a * c) + rb(-bb * s));
    p[i + rot / 2] = b(rb(bb * c) + rb(a * s));
}

// Append K,V [T, kvheads, 256] to the cache [kvheads, maxlen, 256]. grid (T, kvheads)
__global__ void kv_store(const bf16* k, const bf16* v, bf16* kc, bf16* vc, int pos0, int maxlen, int kvheads) {
    int t = blockIdx.x, h = blockIdx.y;
    for (int d = threadIdx.x; d < 256; d += blockDim.x) {
        size_t dst = ((size_t)h * maxlen + pos0 + t) * 256 + d;
        size_t src = ((size_t)t * kvheads + h) * 256 + d;
        kc[dst] = k[src];
        vc[dst] = v[src];
    }
}

// Causal attention, one block (256 threads) per (token, head). Scores live in dynamic smem [pos0+T] floats.
// shortcut: smem scores cap the context (48 KB default => ~12k tokens), upgrade with a tiled/online-softmax kernel.
__global__ void attn(const bf16* q, const bf16* kc, const bf16* vc, bf16* out, int pos0, int maxlen,
                     int heads, int kvheads, float scale) {
    extern __shared__ float sm[];
    __shared__ float red[32];
    __shared__ float qs[256];
    int t = blockIdx.x, h = blockIdx.y, kvh = h / (heads / kvheads);
    int L = pos0 + t + 1;
    qs[threadIdx.x] = f(q[((size_t)t * heads + h) * 256 + threadIdx.x]);
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bf16* K = kc + (size_t)kvh * maxlen * 256;
    const bf16* V = vc + (size_t)kvh * maxlen * 256;
    for (int j = warp; j < L; j += 8) {
        uint4 u = ((const uint4*)(K + (size_t)j * 256))[lane];
        const bf16* e = (const bf16*)&u;
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) s += qs[lane * 8 + i] * f(e[i]);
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
    for (int j = 0; j < L; j++) acc += sm[j] * f(V[(size_t)j * 256 + threadIdx.x]);
    out[((size_t)t * heads + h) * 256 + threadIdx.x] = b(acc / sum);
}

// out = a * sigmoid(gate); gate is the 2nd 256 of each 512 chunk of the q_proj output [T, heads, 512].
__global__ void sigmoid_gate(const bf16* a, const bf16* qg, bf16* out, int heads) {
    size_t t = blockIdx.x;
    for (int i = threadIdx.x; i < heads * 256; i += blockDim.x) {
        int h = i >> 8, d = i & 255;
        float g = f(qg[(t * heads + h) * 512 + 256 + d]);
        float sg = rb(1.f / (1.f + expf(-g)));
        out[t * heads * 256 + i] = b(f(a[t * heads * 256 + i]) * sg);
    }
}

// act = silu(gate) * up
__global__ void swiglu(const bf16* g, const bf16* u, bf16* o, long n) {
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        float gv = f(g[i]);
        o[i] = b(rb(gv / (1.f + expf(-gv))) * f(u[i]));
    }
}

// h += x
__global__ void add(bf16* h, const bf16* x, long n) {
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x)
        h[i] = b(f(h[i]) + f(x[i]));
}

// Y[M,N] = X[M,K] * W[N,K]^T. 64x64 tile, BK=16, 256 threads, 4x4 outputs per thread. K % 16 == 0.
#define BM 64
#define BN 64
#define BK 16
__global__ void gemm(const bf16* X, const bf16* W, bf16* Y, int M, int N, int K) {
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
            As[lk + i][lr] = (m < M) ? f(X[(size_t)m * K + k0 + lk + i]) : 0.f;
            Bs[lk + i][lr] = (n < N) ? f(W[(size_t)n * K + k0 + lk + i]) : 0.f;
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
            if (m < M && n < N) Y[(size_t)m * N + n] = b(acc[i][j]);
        }
}

// y[N] = W[N,K] * x[K] for a single token (decode). One warp per output row, 16-byte loads. K % 8 == 0.
// Dynamic smem: K floats.
__global__ void gemv(const bf16* x, const bf16* W, bf16* y, int N, int K) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = f(x[i]);
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    const uint4* wr = (const uint4*)(W + (size_t)n * K);
    float acc = 0.f;
#pragma unroll 4
    for (int i = lane; i < K / 8; i += 32) {
        uint4 u = wr[i];
        const bf16* e = (const bf16*)&u;
        const float* xp = xs + i * 8;
#pragma unroll
        for (int j = 0; j < 8; j++) acc += f(e[j]) * xp[j];
    }
    acc = warp_sum(acc);
    if (lane == 0) y[n] = b(acc);
}

// Depthwise causal conv (kernel 4) + SiLU over [T, C]. st = previous 3 inputs per channel [C,3].
__global__ void conv_silu(const bf16* x, const bf16* st, const float* w, bf16* out, int T, int C) {
    size_t n = (size_t)T * C;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        int t = (int)(i / C), c = (int)(i % C);
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int s = t - 3 + j;
            float xv = s >= 0 ? f(x[(size_t)s * C + c]) : f(st[c * 3 + 3 + s]);
            acc += w[c * 4 + j] * xv;
        }
        float o = rb(acc);
        out[i] = b(o / (1.f + expf(-o)));
    }
}
// Roll the conv state: keep the last 3 inputs. Run after conv_silu.
__global__ void conv_state(const bf16* x, bf16* st, int T, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    bf16 nw[3];
    for (int i = 0; i < 3; i++) {
        int s = T - 3 + i;
        nw[i] = s >= 0 ? x[(size_t)s * C + c] : st[c * 3 + 3 + s];
    }
    for (int i = 0; i < 3; i++) st[c * 3 + i] = nw[i];
}

// Gated delta rule, recurrent form, sequential over T. grid (H, 128/VB), block VB=32 (one warp).
// Each thread owns one value column of the 128x128 fp32 state in registers. S layout [H][k][v].
// shortcut: sequential in T (no chunked algorithm) and only H*4 warps => low occupancy on prefill.
#define DK 128
#define VB 32
__global__ void deltanet(const bf16* qkv, const bf16* a, const bf16* bt, const float* A_log,
                         const float* dt_bias, float* S, bf16* out, int T, int H) {
    int h = blockIdx.x, lane = threadIdx.x, vc = blockIdx.y * VB + lane;
    __shared__ float qs[DK], ks[DK];
    float s[DK];
    float* Sg = S + (size_t)h * DK * DK;
#pragma unroll
    for (int i = 0; i < DK; i++) s[i] = Sg[(size_t)i * DK + vc];
    float Aexp = expf(A_log[h]), dtb = dt_bias[h];
    size_t row = (size_t)3 * H * DK;
    for (int t = 0; t < T; t++) {
        const bf16* r = qkv + (size_t)t * row;
        float qv[4], kv[4], qq = 0.f, kk = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int d = lane + 32 * i;
            qv[i] = f(r[h * DK + d]);
            kv[i] = f(r[H * DK + h * DK + d]);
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
        float x = f(a[(size_t)t * H + h]) + dtb;
        float sp = x > 20.f ? x : log1pf(expf(x));
        float decay = expf(-Aexp * sp);
        float beta = rb(1.f / (1.f + expf(-f(bt[(size_t)t * H + h]))));
        float vv = f(r[2 * H * DK + h * DK + vc]);
        float kvm = 0.f;
#pragma unroll
        for (int i = 0; i < DK; i++) { s[i] *= decay; kvm += s[i] * ks[i]; }
        float delta = (vv - kvm) * beta, o = 0.f;
#pragma unroll
        for (int i = 0; i < DK; i++) { s[i] += ks[i] * delta; o += s[i] * qs[i]; }
        out[(size_t)t * H * DK + h * DK + vc] = b(o);
        __syncwarp();
    }
#pragma unroll
    for (int i = 0; i < DK; i++) Sg[(size_t)i * DK + vc] = s[i];
}

// out = rmsnorm(x) * w * silu(z), rows of 128, one warp per row.
__global__ void gated_rmsnorm(const bf16* x, const bf16* z, const float* w, bf16* out, long rows, float eps) {
    long r = blockIdx.x * (long)(blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    int lane = threadIdx.x & 31;
    float v[4], s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) { v[i] = f(x[r * 128 + lane + 32 * i]); s += v[i] * v[i]; }
    s = warp_sum(s);
    float inv = 1.f / sqrtf(s / 128.f + eps);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int d = lane + 32 * i;
        float n = rb(v[i] * inv);
        float wn = rb(w[d] * n);
        float g = f(z[r * 128 + d]);
        out[r * 128 + d] = b(wn * (g / (1.f + expf(-g))));
    }
}

// Greedy token = lowest index of the max. Single block of 1024 threads.
__global__ void argmax_bf16(const bf16* x, int n, int* out) {
    __shared__ float sv[1024];
    __shared__ int si[1024];
    int tid = threadIdx.x;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = tid; i < n; i += 1024) { float v = f(x[i]); if (v > bv) { bv = v; bi = i; } }
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int s = 512; s > 0; s >>= 1) {
        if (tid < s) {
            float ov = sv[tid + s]; int oi = si[tid + s];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) { sv[tid] = ov; si[tid] = oi; }
        }
        __syncthreads();
    }
    if (tid == 0) *out = si[0];
}

}  // extern "C"
