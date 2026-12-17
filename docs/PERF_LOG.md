# Perf log

One entry per measured change. Raw rows are in `results/*.jsonl`; fields are defined in `MEASUREMENTS.md`.
Host gpu-server, RTX 3060 12 GB (GPU-bc9dfa30), peak 360 GB/s, Qwen3.5-0.8B bf16. Protocol: 1 warm-up + 5 measured runs, no 30 s pauses, no A-B-A (baseline entry), warm.

## 2026-12-17 v0 baseline (git 3a339fa)

First working forward pass. Plain kernels, no fusion, no tensor cores, one stream, no CUDA graphs.

| | Ferrix v0 | llama.cpp (bf16 GGUF) | ratio |
|---|---|---|---|
| prefill 128 tok | 1748 tok/s | 8844 tok/s (median) | 0.20x |
| prefill 512 tok | 2235 tok/s | 11154 tok/s (median) | 0.20x |
| decode ms/token (p50) | 5.92 (p128) / 6.10 (p512) | 6.61 (151.3 tok/s) | 1.12x faster |
| decode tok/s | 168.8 / 164.1 | 151.3 | 1.12x / 1.08x |

llama.cpp here is the scratch build `~/tensorsplit-scratch/build` (commit unknown, CUDA 13 runtime, flash-attn default), on a GGUF converted from the same HF weights. It is not stock llama.cpp, and its first-sample prefill was slower (7072 tok/s), so medians are quoted. Ferrix decode timing includes a host token readback every step; whether llama-bench tg does the same was not checked.

Decode: 424 launches/token, 72% of peak bandwidth (260 GB/s), roofline 4.29 ms/token, so 1.63 ms/token (28%) is above the bandwidth floor.
Per-op view (profiled pass, prefill and decode combined):

- `lm_head` (gemv over the 508 MB embedding): 94% of peak bandwidth, 20% of GPU time. Near the floor.
- MLP and linear-attention projections run as gemv at 60-75% of peak bandwidth. Small matrices (`lin.in_a/in_b`, `attn.k/v_proj`) are launch-latency bound.
- About 20 small ops per layer (norms, adds, conv, rope, gates) take 3-6 us each. v0 guessed that launch overhead explains much of the gap; the v1 measurement does not support that (host enqueue is 1.1 ms per token against a 5.9 ms GPU span, FINDINGS F6). The gap is GPU-side.
- The DeltaNet state read+write (37.7 MB/token) is small next to weights.

Prefill: the 64x64 fp32 tiled GEMM reaches about 500 GFLOP/s (4% of the 12.7 TFLOP/s fp32 peak); llama.cpp uses tensor cores. DeltaNet runs sequentially over tokens with only 64 warps.

Accuracy (`results/accuracy.jsonl`, rel L2 of last-token logits vs HF fp32; HF bf16 vs fp32 shown as the noise floor):

| prompt | Ferrix | HF bf16 | top-1 | leading greedy tokens equal to HF bf16 |
|---|---|---|---|---|
| 5 tok | 0.0067 | 0.0062 | match | 32 / 32 |
| 308 tok | 0.0137 | 0.0128 | match | 17 |
| 1060 tok (3 chunks of 512) | 0.0171 | 0.0103 | match | 17 |

Per-layer hidden-state error stays at the HF bf16 level on the 5 and 308 token prompts. On the 1060-token prompt Ferrix is 1.7x above the bf16 noise floor in the logits; cause not found yet (candidates: bf16 rounding points differ from HF in attention or DeltaNet over long contexts). Tracked as an issue. Free-running greedy diverges from HF fp32 after about 5 tokens on the long prompt for HF bf16 too, so token-sequence equality is not a usable metric on its own; teacher-forced per-position agreement is the next metric to add.

Not measured yet: batch > 1, context > 1100 tokens, power and clocks during runs, nsys traces, a stock llama.cpp build, published benchmark scores.

## 2026-12-17 v1 tensor-core GEMM for prefill (git c9d886c)

Change: `gemm_tc` (mma.sync m16n8k16 bf16, fp32 accumulate, 64x64x32 tile, 3-stage cp.async) used when t > 1 on sm_80+ cubins. Decode (t = 1) still uses the gemv kernel. Protocol: final (1 warm-up + 5 runs, 30 s pauses, A-B-A, warm, GPU locked, clean tree, 0 sanity warnings). Rows: `v1-A1-fp32-*`, `v1-B-tc-*`, `v1-A2-fp32-*`.

| | A1 fp32 | B tensor-core | A2 fp32 | B vs A | llama.cpp | B vs llama.cpp |
|---|---|---|---|---|---|---|
| prefill 128 tok, ms p50 | 73.19 | 17.31 | 73.20 | 4.23x | 14.5 | 0.84x |
| prefill 128 tok, tok/s | 1751 | 7402 | 1750 | | 8844 | |
| prefill 512 tok, ms p50 | 228.49 | 59.55 | 228.98 | 3.84x | 45.9 | 0.77x |
| prefill 512 tok, tok/s | 2241 | 8600 | 2236 | | 11154 | |
| decode ms/tok p50 (p128 / p512) | 5.925 / 6.099 | 5.924 / 6.098 | 5.923 / 6.099 | unchanged | 6.60 | 1.11x faster |

Scheduling and latency (tensor-core rows): prefill wall 17.31 ms = GPU span 17.29 ms (wall minus span 0.01 ms); host enqueue 1.13 ms. Decode wall 5.924 ms = GPU span 5.910 ms; host enqueue 1.12 ms per token (424 launches, about 2.6 us each). So both phases are GPU-bound; the host is not the bottleneck. Decode is 1.64 ms above the 4.29 ms bandwidth roofline.

Kernel level (`results/kernels.jsonl`, random data): tensor-core GEMM 5-8x faster than fp32 on the model's shapes, 12-20 TFLOP/s, relative error vs f64 identical to the fp32 kernel (0.0016, the bf16 output rounding limit).

Accuracy (`results/accuracy.jsonl`, 9 prompts of 5-1060 tokens, logit relative L2 vs HF fp32, as a ratio to HF bf16's own error):

| GEMM | mean | median | min | max |
|---|---|---|---|---|
| fp32 (FERRIX_GEMM=fp32) | 1.14 | 1.08 | 0.80 | 1.75 |
| tensor-core | 1.11 | 1.08 | 0.81 | 1.45 |

No accuracy regression. Individual prompts moved by up to 2x in either direction from accumulation-order changes alone (FINDINGS F7), so the earlier 1.75x on the 1060-token prompt (issue #21) is within normal spread.

Where prefill time goes now (p512, profiled pass, event-inflated, use for ranking): `lin.deltanet` 27%, `lin.in_qkv` 14%, `attn.core` 10%, MLP GEMMs 27% together. GEMMs run 14-19 TFLOP/s. Next target is the sequential DeltaNet kernel (issue #19), then the naive attention kernel.

Not measured: sm_60/70/75 (no such GPU on this host), context above 1100 tokens, batch above 1, the tile-shape space (one tile config only).
