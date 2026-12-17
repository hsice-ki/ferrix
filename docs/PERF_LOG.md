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
- About 20 small ops per layer (norms, adds, conv, rope, gates) take 3-6 us each; at 424 launches that is a large share of the gap. CUDA graphs and fusion target this.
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
