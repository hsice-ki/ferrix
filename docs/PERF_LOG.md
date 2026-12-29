# Perf log

One entry per measured change. Raw rows are in `results/*.jsonl`; fields are defined in `MEASUREMENTS.md`.
Test machine: RTX 3060 12 GB, peak 360 GB/s, Qwen3.5-0.8B bf16. Protocol: 1 warm-up + 5 measured runs, no 30 s pauses, no A-B-A (baseline entry), warm.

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

## 2026-12-17 v2 chunked DeltaNet prefill (git 6edfdba) and v3 flash attention (git 4a280d6)

Both entries: final protocol (1 warm-up + 5 runs, 30 s pauses, A-B-A, warm, GPU locked, clean tree, 0 sanity warnings). A = old kernel via dev override, B = new kernel.

**v2 chunked DeltaNet** (`dn_prep_qkv`, `dn_chunk`, `dn_scan`; recurrent kernel kept for decode). A = `FERRIX_DELTANET=seq`.

| prefill, ms p50 | A1 | B chunked | A2 | gain |
|---|---|---|---|---|
| 128 tok | 17.29 | 16.21 | 17.27 | 1.07x |
| 512 tok | 59.58 | 53.88 | 59.61 | 1.11x |

The first version (before the cp.async rewrite of the scan) was no faster than the recurrent kernel: 0.89 vs 0.97 ms per layer at T=512 (FINDINGS F11). Now 0.625 ms per layer: `dn_prep` 63 us, `dn_chunk` 219 us, `dn_scan` 297 us per call (profiled, event-inflated).
Kernel accuracy (`deltanet-test`): output error vs f64 identical to the recurrent kernel (0.00166), state error 1e-7 to 2.5e-6. Model accuracy over 9 prompts: mean error ratio 1.01 (median 0.90, max 1.69) vs 1.11 (1.08, 1.45) for the recurrent kernel.

**v3 flash attention** (`attn_fa`: mma.sync bf16, 64 query rows per block, 32-key tiles, online softmax in fp32, P rounded to bf16 for PV; used for t >= 16 on sm_80+). A = `FERRIX_ATTN=simple`.

| prefill, ms p50 | A1 | B flash | A2 | gain | tok/s (B) | llama.cpp tok/s | B vs llama.cpp |
|---|---|---|---|---|---|---|---|
| 128 tok | 16.22 | 15.93 | 16.25 | 1.02x | 8034 | 8844 | 0.91x |
| 512 tok | 53.87 | 48.66 | 53.97 | 1.11x | 10526 | 11154 | 0.94x |
| 1024 tok | 119.26 | 96.81 | 119.35 | 1.23x | 10585 | 11381 | 0.93x |

Decode unchanged in all A-B-A rows (5.92 / 6.09 / 6.33 ms/tok at p128 / p512 / p1024; llama.cpp 6.60-6.61). Decode ms/tok grows with context (68% of peak bandwidth at p1024) because the simple attention kernel still serves t = 1.
Kernel accuracy (`attn-test`, vs f64 on sampled rows): flash 0.0013-0.0022, simple kernel 0.0011-0.0017; flash at T=512 takes 0.121 ms vs 1.08 ms (8.9x, 8.9 TFLOP/s). Model accuracy over 9 prompts: mean ratio 0.97 (median 0.97, max 1.18) vs 1.01 (0.90, 1.69) for the simple kernel.

**Cumulative prefill since v0** (tok/s): 128 tokens 1748 to 8034 (4.6x), 512 tokens 2235 to 10526 (4.7x).

Where p512 prefill time goes now (profiled, event-inflated, sum 49.5 ms): GEMMs 68% (`lin.in_qkv` 17%, MLP gate/up/down 32%, `lin.out_proj` 5%, `lin.in_z` 4%, `attn.q_proj` 3%) at 14-19 TFLOP/s; DeltaNet 21% (`dn_scan` 11%, `dn_chunk` 8%, `dn_prep` 2%); `lin.conv` 3%; `lm_head` 3%; attention 1.3%. The largest single op is the `lin.in_qkv` GEMM (13.9 TFLOP/s, below the 17-19 of the MLP GEMMs).

Why attention was chosen over the larger `in_qkv` GEMM: it had the most recoverable time (988 us/call at 2.2 TFLOP/s against an achievable ~100 us) and grows as O(T^2), so it dominates longer prompts. The GEMMs are at 55-75% of the tensor-core peak and need a tile/arch tuning study (issue #27).

Not measured: context beyond 1160 tokens, decode at long context against llama.cpp, batch above 1, other GPUs.

## 2026-12-17 v4 GEMM tile tuning (git 767e9f0)

Change: the tensor-core GEMM is now a family of 12 tile shapes; at load Ferrix times each on the real prefill shapes and picks the fastest per (N, K, M bucket), cross-checked against the 64x64x32 tile. Final protocol (1 warm-up + 5 runs, 30 s pauses, A-B-A, warm, locked GPU, clean tree, 0 sanity warnings). A = `FERRIX_GEMM=tc64` (pinned 64x64x32_s3), B = autotuned.

| prefill, ms p50 | A1 | B tuned | A2 | gain | B tok/s | llama.cpp tok/s | B vs llama.cpp |
|---|---|---|---|---|---|---|---|
| 128 tok | 16.17 | 14.15 | 16.16 | 1.14x | 9043 | 8844 | 1.02x |
| 512 tok | 49.10 | 42.31 | 49.07 | 1.16x | 12109 | 11154 | 1.09x |
| 1024 tok | 97.62 | 84.23 | 97.71 | 1.16x | 12141 | 11381 | 1.07x |

Decode unchanged (5.92 / 6.09 / 6.32 ms/tok; llama.cpp 6.60-6.61). Autotune costs 225 ms at load (model load was 0.5 s).

Kernel level (`gemm-tune`, GFLOP/s at M = 512, baseline 64x64x32_s3 to best tile):

| GEMM (N x K) | baseline | best | best tile |
|---|---|---|---|
| `in_qkv` 6144x1024 | 13853 | 22439 (+62%) | 128x64x32_s3 |
| MLP gate/up 3584x1024 | 16594 | 22330 (+35%) | 128x64x32_s3 |
| `q_proj` 4096x1024 | 15503 | 21173 (+37%) | 128x64x32_s3 |
| MLP down 1024x3584 | 16889 | 18345 (+9%) | 64x64x32_s4 |
| `out_proj` 1024x2048 | 16746 | 18129 (+8%) | 64x64x32_s4 |
| `in_z` 2048x1024 | 19532 | 19532 (0%) | 64x64x32_s3 |

Accuracy: unchanged. All tiles produce bit-identical outputs; model error over the 9 prompts identical to v3 (mean ratio 0.97, median 0.97, max 1.18).

Where p512 prefill time goes now (profiled, event-inflated, sum 43.1 ms, was 49.5): `dn_scan` 12.4%, `in_qkv` 12.1% (8.36 to 5.24 ms), MLP down 11.7%, MLP gate+up 19.0% (10.8 to 8.2 ms), `dn_chunk` 9.2%, `out_proj` 5.1%, `in_z` 4.8%, `lm_head` 3.5%, `lin.conv` 3.4%. The narrow GEMMs (MLP down, `out_proj`, `in_z`, N = 1024-2048) sit at 17.5-18.8 TFLOP/s and DeltaNet (21%) is now the largest group.

Not measured: GPUs other than the RTX 3060 (the autotuner exists for them but has only run here), M below 128 (uses the M = 128 choice), K-split variants.

## 2026-12-17 v5 DeltaNet kernel tuning (git 70b7ba2)

Changes: `dn_chunk` rewritten (transposed shared tiles with 4x8 register blocking for the Gram matrices, blocked 8-row triangular solve, 3 blocks/SM), `dn_conv_prep` fuses the causal conv into the prep kernel (bit-identical to conv + prep), `dn_scan` cut from 43.5 KB to 33 KB of shared memory so all 64 blocks are resident (3 per SM) and its A tiles are read as float4. Final protocol (1 warm-up + 5 runs, 30 s pauses, A-B-A, warm, locked GPU, clean tree, 0 sanity warnings). A = the previous commit's binary (2b31ece, built in a separate worktree), B = this commit.

| prefill, ms p50 | A1 | B tuned | A2 | gain | B tok/s | llama.cpp tok/s | B vs llama.cpp |
|---|---|---|---|---|---|---|---|
| 128 tok | 14.11 | 13.11 | 14.16 | 1.08x | 9754 | 8844 | 1.10x |
| 512 tok | 42.26 | 38.49 | 42.26 | 1.10x | 13289 | 11154 | 1.19x |
| 1024 tok | 84.27 | 76.92 | 84.27 | 1.10x | 13229 | 11381 | 1.16x |

Decode unchanged (5.92 / 6.10 / 6.33 ms/tok; llama.cpp 6.60-6.61).

Kernel level at 512 tokens (`deltanet-test`, one layer, event timing of the whole launch): `dn_chunk` 223 to 111 us, `dn_scan` 327 to 255 us, conv + prep (82 + 63 us) to `dn_conv_prep` 95 us (profiled). Whole chunked path 0.625 to about 0.45 ms. Profiled per layer (event-inflated, p512): conv + prep + chunk + scan 662 us to 451 us (-32%); DeltaNet share of prefill 27.6% to 20.6%.
Accuracy: kernel errors vs f64 unchanged (output 0.00166, state 1e-7 to 2.5e-6); fused conv+prep max |diff| = 0; model error over the 9 prompts mean ratio 0.98 (median 0.97, max 1.18) vs 0.97 before, 8 of 9 prompts identical to the digit (the blocked solve sums in a different order).

Where p512 prefill time goes now (profiled, event-inflated, sum 39.45 ms, was 43.1): `lin.in_qkv` 13.3%, MLP down 12.8%, `dn_scan` 10.8%, MLP gate+up 20.8%, `out_proj` 5.6%, `dn_chunk` 5.4%, `in_z` 5.2%, `dn_conv_prep` 4.3%, `lm_head` 3.8%. The GEMMs together are 70%.

Cumulative prefill since v0 (tok/s): 128 tokens 1748 to 9754 (5.6x), 512 tokens 2235 to 13289 (5.9x).

Not measured: stall reasons for the scan (Nsight Compute needs counter permission, FINDINGS F22), other GPUs, context above 1160 tokens.

## 2026-12-17 v6 dn_scan slicing variants and split-K GEMM (git 695462b): no end-to-end gain

Tried to fix the two costs the Nsight profile found in `dn_scan` (load imbalance, barriers) and the narrow-GEMM issue #35. Final protocol, A = previous commit's binary (791cdf1), B = 695462b, clean tree, 0 sanity warnings.

| prefill, ms p50 | A1 | B | A2 | gain |
|---|---|---|---|---|
| 128 tok | 13.12 | 12.98 | 13.16 | 1.01x |
| 512 tok | 38.60 | 38.60 | 38.65 | 1.00x |

Decode unchanged. This is a negative result, kept because the machinery is what lets the engine adapt to other GPUs:
- `dn_scan` with 4 / 5 / 7 / 8 column slices per head (64 / 80 / 112 / 128 blocks) fixes the load imbalance but is slower on the RTX 3060 (T=333: 0.194 / 0.205 / 0.229 / 0.291 ms); the autotuner picks 4 slices everywhere (FINDINGS F24). Barriers were not reduced: the shared-memory budget (3 blocks per SM) does not allow a bigger or double-buffered A tile.
- 8 split-K GEMM variants (2-4 splits, fixed-order reduction). Narrow GEMMs are L2-bandwidth bound (Nsight: L2 81%); bigger tiles with split-K reach 15.7 TFLOP/s against 17.9 for the plain 64x64 tile and were removed (FINDINGS F25, F26). Split-K wins only at M = 128 (+9% on 1024x3584).
- Costs: autotune grew from 0.34 s to 0.45 s; split-K results are not bit-identical to the plain tiles (accuracy over 9 prompts: mean ratio 1.00 vs 0.98 before, max 1.29 vs 1.18, inside the known spread, FINDINGS F7).

Where p512 prefill time goes: unchanged from v5 (GEMMs 70%, DeltaNet 21%). The GEMMs are at 88% (wide) and 70% (narrow) of the 3060's bf16 tensor peak (about 25 TFLOP/s), so the remaining prefill headroom is small: roughly 5% on the narrow GEMMs and 1.3-1.5x on `dn_scan` (about 1.5 ms of 39).

## 2026-12-17 v7 decode: register-resident GEMV (git 107cfd9)

Change: decode (t = 1) GEMV variants that keep x in registers, issue all weight loads first and stream with `__ldcs`; autotuned per matrix shape on rotated real weights; bit-identical to the old kernel (FINDINGS F28). Final protocol (1 warm-up + 5 runs, 30 s pauses, A-B-A, warm, locked GPU, clean tree, 0 sanity warnings). A = previous commit's binary (0ea4da9), B = this commit.

| decode, ms/token p50 | A1 | B | A2 | gain | B tok/s | llama.cpp tok/s | B vs llama.cpp |
|---|---|---|---|---|---|---|---|
| context 128 (p128 run) | 5.919 | 5.585 | 5.924 | 1.06x | 179.0 | 151.3 | 1.18x |
| context 512 (p512 run) | 6.099 | 5.765 | 6.101 | 1.06x | 173.4 | 151.3 | 1.15x |

Prefill unchanged (12.97 / 38.66 ms). Decode bandwidth 72.4% to 76.8% of peak at the 128-token context (estimated bytes / time); the GEMVs themselves run at an average 325 GB/s (90%). Accuracy: kernels are bit-identical, model error over the 9 prompts mean ratio 0.97 (median 0.97, max 1.29; the max is the split-K-affected 1060-token prompt from v6).

Where a decode step goes now (nsys, 5.70 ms span): GEMV 4.74 ms (83%; `lm_head` 1.49 ms at 341 GB/s is already at 95% of peak), small kernels 0.66 ms, idle between kernels 0.30 ms. Roofline for the bytes moved is 4.29 ms, so the remaining recoverable time is about 0.5-0.7 ms (10%): kernel fusion about 0.3 ms, merged projections about 0.3 ms, CUDA graphs at most 0.15 ms.

Census of a 512-token prefill (`docs/COMPUTE.md`): tensor pipe 25% busy, FP32 FMA 11%, ALU 15%; 519 GFLOP tensor (13.5 TFLOP/s averaged) and 31 GFLOP fp32 (0.8 TFLOP/s).

## 2026-12-18 loop iter 1: residual add fused into the next RMSNorm (git 8711939)

Change: `add_rmsnorm` kernel (h += x, then rmsnorm(h), same rounding and summation order as the two kernels). Removes about 48 launches per token. Bit-identical: with the same tuning table, the pre-fusion and fused binaries give the same logits on p2 (0.0164588) and identical greedy output. A-B-A (A = 705de3d, B = 8711939, clean tree, 5 runs, 30 s pauses, sanity 0 warn):

| | A1 | B | A2 | gain |
|---|---|---|---|---|
| decode p128 (ms/tok p50) | 5.579 | 5.522 | 5.583 | 1.0% |
| decode p512 | 5.766 | 5.714 | 5.779 | 1.0% |
| prefill p128 (ms) | 12.98 | 12.86 | 13.00 | 0.9% |
| prefill p512 (ms) | 38.69 | 38.56 | 38.68 | 0.3% |

Small gain, kept. Not a prefill win.
Note: the v7 vs v8 9-prompt comparison differs on 5 prompts, but that is from live autotune choosing different tiles per load; with the table replayed the two binaries agree (FINDINGS F31, F32).

## 2026-12-19 weight read-back on upload (#51, #64)

**What changed.** `Gpu::upload_verified` reads each uploaded weight (and `inv_freq`) back and compares the bytes; a mismatch uploads it again, up to 3 tries, then the load fails. Kernels and forward math are unchanged.

**Determinism, p3 (148 tokens), pinned table.** 100 fresh processes of the committed build: 100 identical logits (`444f70149a02`). Main, same table, no check: 23 of 100 odd, and 4 of 9 prompts disagree among five runs. Before the check, the same tree gave odd logits in 9 of 60 and 7 of 60 processes (readback debug build; 320 tensors digested per process: 9 of the 10 processes with a mismatched tensor had odd logits, and none of the 50 without one did).

**Load cost.** About 0.8 s more per verify run (1.8 s vs 1.0 s wall, 200 runs each, different builds). 44 of 200 processes re-uploaded at least once (62 re-uploads in all).

**Gates, A vs main (2026-12-19).** `regress.py --acc`: 9 of 9 prompts identical to main's five-run modal output. `regress.py` speed: prefill 0.996 to 1.004 and decode 1.000 of main at every size from 64 to 8192 (16384 has no base).

**Not run.** The device-to-device copy of the last hidden state (2 KB per prefill) and the token-id upload are not read back.

## 2026-12-18 split-KV decode attention (#31)

Decode attention ran one block per query head (8 blocks, 28 SMs) with one fp32 score per key in dynamic smem. The serial loops made each token cost about 0.44 ms more per 1000 keys (6 full-attention layers).

Change: `attn_dec_part` (grid splits x KV heads, 256 keys per split) and `attn_dec_merge` (fixed-order log-sum-exp over splits). The 4 query heads of a KV group share each K/V load, each warp keeps an fp32 online softmax, and there are no atomics, so results are deterministic. Used for decode with context > 256 (`ctxlen > DEC_SPLIT_KEYS`). At 64 and 128 keys it was +0.5% slower in the first sweep (2 blocks, extra merge launch), so those keep `attn`. Prefill is unchanged.

Decode ms/token, bench 128 generated tokens, 5 reps, A-B-A (base, split-KV, base):

| ctx | base (mean of two runs) | split-KV | delta |
|---|---|---|---|
| 64 | 5.505 | 5.501 | -0.1% |
| 128 | 5.537 | 5.529 | -0.2% |
| 300 | 5.615 | 5.552 | -1.1% |
| 512 | 5.710 | 5.564 | -2.5% |
| 700 | 5.793 | 5.579 | -3.7% |
| 1024 | 5.938 | 5.577 | -6.1% |
| 1500 | 6.157 | 5.596 | -9.1% |
| 2048 | 6.401 | 5.599 | -12.5% |
| 3000 | 6.822 | 5.618 | -17.6% |
| 4096 | 7.307 | 5.679 | -22.3% |
| 8192 | 9.116 | 5.894 | -35.3% |
| 16384 | 12.751 | 6.209 | -51.3% |

Slope from 1024 to 16384 keys: 0.444 ms per 1000 keys before, 0.041 after.

Prefill (same sweep, mean ms): 64 10.8 to 10.9, 1024 74.4 to 74.5, 4096 312 to 314, 16384 1531 to 1541 (+0.7%). The prefill path did not change; the two builds load different tune tables (168 picks differ), so +/-1% is table and run noise.

**Accuracy.** Both builds replayed one tune table (`FERRIX_TUNE_FILE`), six verify runs each, 9 prompts.
- Kernel level: decode relL2 vs f64 equals the `attn` kernel at every context from 1 to 16385 (attn-test PASS). Repeats are bit-identical (20 per context).
- End to end: mean ratio (our logits error / HF bf16 error) new 1.030 (0.979 to 1.161), base 1.023 (0.970 to 1.062). Greedy prefix vs HF bf16, summed over 9 prompts (of 288): new 219, 219, 242, 242, 242, 233; base 262, 252, 242, 242, 223, 214.
- Logits are read after prefill. Both builds scatter across runs the same way (issue #51), so the per-prompt differences are prefill noise.
- p1 (22 prompt tokens, decode stays under 256 keys, so it never reaches the new kernel) diverges from base at generated token 9 in 2 of 6 runs. Those two runs also had off-mode prefill logits. Not explained beyond that; more runs needed to call it.

**Verdict.** Decode is 6 to 51% faster from 1024 to 16384 keys and unchanged at 64 to 128. Accuracy is within the existing run-to-run spread. Merged as #66.

**Not run:** prefill attention (`attn_fa`) per-1000-key slope, unchanged and unmeasured here; more than six repeats per build; 2B and 4B models; concurrency; an A-E-A sanity-clean run (needs a commit).
Rows: server `results/bench.jsonl`, labels `decE-A3-p*`, `decS-B2-p*`, `decE-A4-p*` (about 230 KB per row, mostly the embedded tune table, so not copied into this repo). Verify logs: server scratch `dbg/same-S1..6` and `dbg/same-E1..6`.

### Gate results (2026-12-19)

Branch `decode-split-kv` against `upload-readback` (its parent). Same tune table on both (main's), so only the decode kernels differ. Speed: `eval/regress.py`, one check per context size, tolerance 3%, two rounds of bench with 5 reps of 128 tokens. Accuracy: `eval/regress.py --acc`, 9 prompts, each row the modal output of 5 fresh processes.

| context | 64 | 128 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|---|
| decode ms/tok, upload-readback | 5.51 | 5.54 | 5.72 | 5.96 | 6.42 | 7.34 | 9.16 | no base (fails) |
| decode ms/tok, this branch | 5.51 | 5.55 | 5.57 | 5.59 | 5.61 | 5.69 | 5.90 | 6.22 |
| decode ratio, mean of 2 rounds | 1.00 | 1.00 | 0.97 | 0.94 | 0.87 | 0.78 | 0.65 | n/a |

- Prefill: ratio 0.998 to 1.003 at all 12 sizes, so no change.
- Decode: 16384 has no base: upload-readback fails there with `CUDA_ERROR_INVALID_VALUE` (the simple kernel's shared memory cap, issue #31).
- Accuracy: 9 of 9 prompts identical to upload-readback in logits, greedy tokens and error.
- Tests: attn-test (including the decode section), deltanet-test, gemm-test and gemv-var: PASS.
- compute-sanitizer: memcheck and synccheck on attn-test, 0 errors. racecheck on the decode section, from a scratch build that skips the prefill cases (racecheck aborts the full attn-test at prefill case 7): 0 hazards.
- Reference, llama.cpp scratch build (not stock, commit unknown; `LD_LIBRARY_PATH` needed): tg128 at depth 128 / 1024 / 4096 / 8192 / 16384 = 6.59 / 6.65 / 6.75 / 6.91 / 7.24 ms/tok.
- Not run: CI (the repo has none).

**Caveats (review, 2026-12-19).**
- Dispatch: split-KV runs for t = 1 with more than 256 keys, when `FERRIX_ATTN` is not `simple` (`use_fa`). Tokens t = 2 to 15 still run the simple kernel (scores in shared memory), so the "t < 16" part of #31 is not covered.
- Prefill: a prompt whose last chunk has one token (a length of 1 mod 512, since TMAX is 512) runs that token through split-KV too, so that prefill is not bit-identical to the simple kernel. None of the nine gate prompts has such a length.
- Load: the shared-memory opt-in is sized by max_ctx (4 bytes per key plus ATTN_STATIC_SMEM) and covers the simple kernel, which runs for t < 16 and with `FERRIX_ATTN=simple`. On a card whose opt-in limit is 48 KB, max_ctx above about 12000 now fails at load.
- The 16384 base in the 2026-12-18 section (12.751 ms) came from a dirty tree with an unnamed base build. The 2026-12-19 gate could not run 16384 on the base, so no clean comparison exists at that size.
- llama.cpp: the scratch build is not stock (commit unknown). Its depth decode and ferrix's bench timing (which includes a per-step host readback) are not a like-for-like comparison.
## 2026-12-18 small-M prefill tiles and buckets (#55)
*Superseded 2026-12-19: this entry measured the split-K rule, which the K-order fix removed (see the 2026-12-19 K-order entry).*

**What changed.** Autotune buckets 16, 32 and 64 now sit beside 128, 256 and 512, and `Core::gemm` maps t <= 16, <= 32, <= 64 to them. Before, every t <= 128 used the M = 128 pick, which at M = 32 ran in_qkv at 5.1 TFLOP/s against 7.3 for `64x64x32_s4`. Below M = 128 only plain tiles are candidates (no split-K, issue #61). Eight new plain tiles: `16x64x64_s4`, `16x64x64_s6`, `16x64x32_s8`, `16x32x64_s8`, `16x128x64_s4`, `32x32x32_s6`, `32x32x64_s4`, `32x64x64_s4`. The cp.async wait is now `wait_group NST-2` for every stage count; it was `wait_group 2` for all NST >= 4, which kept about 3 tiles in flight. NST 2 to 4 are unchanged. On the NST >= 5 variants the fix gives 0 to 6% (gemm-tune, before and after the fix; in_qkv M=16 `16x64x64_s6` 3825 to 4000 GF). They still trail the NST 4 tiles on the large-N shapes. `ferrix gemm-tune --m 16,32,64,128` takes the M list and prints GB/s and % of 360.

**Prefill and decode, A-B-A.** A = b147789 (a separate checkout), B = working tree. Each run is bench with 1 warm-up and 5 reps, 30 s pauses, under the GPU lock.

| prompt tok | A1 ms | B ms | A2 ms | B vs A mean | prefill tok/s A1 / B / A2 | decode ms/tok A1 / B / A2 |
|---|---|---|---|---|---|---|
| 32 | 9.80 | 9.31 | 9.81 | -5.0% | 3264 / 3436 / 3261 | 5.49 / 5.49 / 5.49 |
| 64 | 10.36 | 10.16 | 10.36 | -1.9% | 6176 / 6300 / 6177 | 5.51 / 5.51 / 5.51 |
| 128 | 12.89 | 12.83 | 12.89 | -0.5% | 9932 / 9975 / 9927 | 5.54 / 5.54 / 5.54 |
| 512 | 38.50 | 38.58 | 38.53 | +0.2% (noise) | 13299 / 13271 / 13288 | 5.71 / 5.71 / 5.72 |

Target in #55 was -25 to -33% at 32 tokens. Not met. Every B row carries the harness's "dirty tree: not comparable" flag until the change is committed.

**Where the 32-token gain came from** (profiled pass, average GPU time per call, A -> B, us): in_qkv 80.7 -> 57.4; attn.o_proj 37.4 -> 27.8; lin.out_proj 37.2 -> 28.1; mlp.gate 39.4 -> 36.1; mlp.up 39.2 -> 35.6; in_z 24.4 -> 23.4. Two losses: mlp.down 34.7 -> 46.5 (A ran a split-K tile there, B cannot), and attn.k_proj 12.5 -> 16.0 / v_proj 11.9 -> 15.5 (not explained. The M = 32 pick for 512x1024 is `16x64x64_s6`, 14 us in autotune's synthetic timing but 16 us in the pipeline, against 12.5 us for main's pick, so the synthetic timing does not carry over for this shape).

**Accuracy, 9 prompts** (same procedure for both builds, each with its own replayed tile table; ratio = our error vs fp32 divided by HF bf16 error): A mean 1.19, median 1.00, max 2.57 (p2). B mean 1.01, median 0.97, max 1.32 (p2). Greedy prefix over 32 tokens, A -> B: p1 vs bf16 28 -> 32, vs fp32 24 -> 24; p3 vs bf16 32 -> 22, vs fp32 22 -> 32; every other prompt unchanged. Net prefix against bf16 is 215 -> 209 and against fp32 is 170 -> 180. The flips are near-tie argmax changes in both directions. Bits changed wherever a below-128 pick changed (mlp.down split-K -> plain).

**Bit identity and kernel check.** `gemm-tune` at M = 16, 32, 64, 128 over six prefill shapes (24 cases): every plain variant, including the new tiles and the NST >= 5 variants, matches `tc_64x64x32_s3` with max_abs_vs_first = 0. Only split-K variants differ. `gemm-test`: PASS.

**Verdict (superseded 2026-12-19).** Upgrade at 32 and 64 tokens (-5%, -2%), neutral at 128 and above. Issue #55 stays open. The GEMMs at 32 tokens reach 48 to 66% of the memory roof (docs/COMPUTE.md); the cause is not isolated. Candidates, untested: (1) the 16-row tiles run only 2 warps per block; (2) the N = 1024 shapes give few blocks (mlp.down: 32 blocks on 28 SMs). `16x64x64_s4` already uses BK = 64 and is not faster, so the per-k-tile sync is not shown to be the limit. Next step: an ncu run on mlp.down at M = 32 before any kernel change. Option left open: allowing split-K below M = 128 under the existing 5% rule would bring mlp.down back to main's 34.7 us per call (about 0.28 ms per prefill at 32 tokens). That waits on #61.

**Not run:** the sanity-clean A-B-A (needs a commit); p1024 A-B-A (bucket 512 path unchanged); deltanet-test; the M = 96 sweep point from #55; the merged-projection measurement from #38.

## 2026-12-18 realistic prompt sizes: chunk 1024, 20 buckets, decode cap (#55)
*Superseded 2026-12-19: TMAX 1024 and the 768 and 1024 buckets are reverted, because #55 says nothing changes at 512 and up. Some rows here were refused by the sanity check or taken on a dirty tree (MEASUREMENTS.md: sanity warnings must be empty before a row is quoted), so nothing below is a current measurement.*

**What changed.** E is this working tree. A is main b147789 (a separate checkout).
- `TMAX` 512 to 1024: prefill runs in 1024-token chunks. VRAM after a run 1949 to 2013 MiB.
- `TUNE_BUCKETS`: 20 buckets (16, 32, 48, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480, 512, 768, 1024). It was 6.
- Split-K rule by bucket range. Bucket 128 had taken split-K for M 65 to 128 (`tc_64x64x32_s3_k3` at 512x1024), which changes bits for those prompt lengths. Now every bucket whose range holds an M below 128 is plain-only.
- The tune-cache file name hashes the bucket lists and `SPLITK_MIN_M`. A bucket change now re-tunes. Before, a new bucket with no cached entry silently used variant 0.
- Decode attention opt-in. The `attn` kernel uses 4 bytes per key of dynamic shared memory plus 1152 bytes static. The 48 KB default stopped decode at 12000 keys with `CUDA_ERROR_INVALID_VALUE`. On A, a 11993-token prompt passes and 11994 fails (n = 8). `Engine::load` now opts in to `4 * max_ctx` bytes and refuses a context the card cannot hold, with an error at load.
- `bench --prompt-tokens` takes a comma list: one model load, one row per size, labelled `<label>-p<P>`.
- Tests at 1024: gemm-test shapes M = 1024 and 1000; deltanet-test T = 1024 and 1000 (split at 500); attn-test (1024, 0) and (700, 300). All PASS on E.

**Sweep.** Command: `ferrix bench <model> --label L --prompt-tokens 64,128,300,512,700,1024,1500,2048,3000,4096,8192,16384 -n 128 --reps 5`. Protocol: A-E-A, one process per round (A1, E, A2). Each size gets 1 warm-up and 5 timed reps. 30 s pause before each round. Every run under the GPU lock.

| prompt tok | A1 ms | E ms | A2 ms | E vs A mean | prefill tok/s (A1 / E) | decode ms/tok (A / E) |
|---|---|---|---|---|---|---|
| 64 | 11.64 | 10.75 | 11.78 | -8.2% | 5499 / 5952 | 5.50 / 5.50 |
| 128 | 13.63 | 13.64 | 13.60 | +0.2% (tie) | 9394 / 9383 | 5.53 / 5.53 |
| 300 | 27.77 | 27.15 | 27.71 | -2.1% | 10802 / 11050 | 5.62 / 5.62 |
| 512 | 39.43 | 39.33 | 39.60 | -0.5% | 12986 / 13017 | 5.71 / 5.72 |
| 700 | 56.92 | 54.03 | 57.46 | -5.5% | 12297 / 12956 | 5.79 / 5.80 |
| 1024 | 78.05 | 74.53 | 79.21 | -5.2% | 13120 / 13740 | 5.93 / 5.94 |
| 1500 | 116.94 | 114.02 | 118.32 | -3.1% | 12827 / 13156 | 6.15 / 6.16 |
| 2048 | 158.08 | 151.34 | 160.40 | -5.0% | 12956 / 13533 | 6.39 / 6.41 |
| 3000 | 237.54 | 227.84 | 240.92 | -4.8% | 12629 / 13167 | 6.82 / 6.83 |
| 4096 | 329.98 | 313.42 | 334.22 | -5.6% | 12413 / 13069 | 7.31 / 7.31 |
| 8192 | 713.58 | 673.17 | 721.71 | -6.2% | 11480 / 12169 | 9.14 / 9.13 |
| 16384 | fails in decode | 1533.49 | fails in decode | n/a | - / 10684 | - / 12.75 |

**Reading the sweep.**
- E is below both A runs at every size except 128, which ties. The gains at 300 tokens and up are 0.5 to 6%.
- 64 tokens: -8.2% here. The earlier branch-only sweep (same protocol, `ctx-*` rows, before the split-K rule fix) gave -2.1%. Main itself measured 10.95 ms there and 11.71 ms here, so treat the 64-token gain as 2 to 8%.
- Earlier branch-only sweep (`ctx-B-*` rows): against main it was -2.1% at 64, -0.8% at 128, and within +/-0.3% from 300 to 8192. The small-M buckets only help prompts under about 128 tokens, and the tile tail case that E fixes at 300 and 700 comes from the 1024-row chunk and the 20 buckets.
- Per-op GPU time at 1024 tokens (profiled pass, A to E): out_proj -11.6%, in_z -9.3%, dn_chunk -6.1%, mlp.down -5.8%, mlp gate/up -2.5%, in_qkv -1.1%. At 8192 tokens attn.fa drops 13.9% (likely because there are half as many query chunks, so KV is read half as often; not isolated), mlp.down -5.3%, out_proj -10.5%.
- Decode does not change with chunk size: 5.50 ms/token at 64 tokens and 9.13 at 8192, A and E alike. It grows about 0.45 ms per 1000 keys of context, which is the serial decode attention kernel (issue #31). E decodes at 16384 keys (12.75 ms/token); main cannot.
- Prefill throughput on E: about 13.0k tok/s at 512, peak 13.7k at 1024, 12.2k at 8192, 10.7k at 16384 (attention share grows with context).

**Accuracy, 9 prompts** (default caches; `verify` then `compare.py agg`; ratio = our error vs fp32 divided by HF bf16 error). Main's mean is not a fixed number: 1.19 in the small-M section (its tune table replayed) and 1.02 here (default cache). Tile picks at load change the bits, so compare builds under the same table.

| build | mean ratio | median | max | greedy prefix vs HF bf16, sum over 9 prompts (of 288) |
|---|---|---|---|---|
| A | 1.02 | 1.00 | 1.29 (long) | 248 |
| E | 1.01 | 1.00 | 1.32 (fr) | 242 |

Per prompt, greedy prefix A to E: p1 28 to 32, p3 22 to 32, p5 32 to 12, others equal. E diverges at token 12 of p5, and its logit ratio on p5 is better (0.86 to 0.76). The changes are tile order and chunk boundaries on the same bf16 operands, not a precision change. The logit error does not get worse, but greedy flips are real and not explained at the logit level here.

**GEMM grid** (`gemm-tune --m` over 22 M values from 16 to 1024, 6 prefill GEMMs, row `ctxgrid-B`).
- Every plain tile matches variant 0 bit for bit at every M (0 mismatches). Only split-K differs.
- Best tile per M, cost per token over the 6 GEMMs: 2.19 us at 512, 2.10 at 1024, 2.08 at 768. Larger chunks are about 4 to 5% cheaper per token on the GEMMs.
- mlp.down with tile 64x128 reaches 23.6 TFLOP/s (84% of the 28.27 mma peak) at M = 448 (56 blocks) and 16.0 at M = 512 (64 blocks). The best M = 512 pick is split-K at 17.6 (best plain 17.5, 62%). If two blocks fit per SM, 56 blocks fill one wave and 64 spill into a second; not profiled. An L2-bound reading predicts similar rates at 448 and 512, so it does not explain the drop. This is issue #35.
- Per-M oracle over the current bucket policy (plain-only rule): 6.6% at M = 48, 4 to 5% at 160 to 192, 3 to 6% at 288 to 448, 0% at 512. The 20-bucket list covers these points.

**Verdict (withdrawn 2026-12-19).** Adopt E was based on TMAX 1024 and on rows that failed the sanity check; it is not a current result. The gain is positive at every size from 300 tokens up (0.5 to 6%, below both main runs in every case), the error metric is unchanged, and decode now works to 16384 keys. Working tree only: not committed or merged. The 20-bucket list and the decode opt-in are the only changes that touch every size; the chunk size is one constant (`TMAX`). VRAM grows about 64 MiB.

**Not run:** the sanity-clean A-E-A (needs a commit; rows are flagged dirty-tree); 2B and 4B models (sweep on 0.8B only); concurrency (the engine runs one sequence, multi-prompt prefill is issue #56); contexts above 16384 (the new cap is about 24.5k); another GPU; decode kernel speed (issue #31); ncu on mlp.down at M = 512 (issue #35); 9-prompt accuracy beyond the 9 prompts.

### Gate results (2026-12-19): FAILED, not mergeable
*Superseded 2026-12-19: this gate ran the split-K rule. The plain-only rule replaced it; see the 2026-12-19 K-order entry.*

Branch `small-m-prefill` against `upload-readback` (its parent). This branch uses its own tune table (140 choices: 7 shapes x 20 buckets). The base uses main's table (21 choices). Protocol as for #31.

- Accuracy (`eval/regress.py --acc`): FAIL. `fr` WORSE (relL2 x1.21, greedy prefix equal). `p3` WORSE (relL2 x1.30, greedy prefix 32 vs 22). `p1` CHANGED (greedy 32 vs 28). `p2` CHANGED (greedy 32 vs 5). `long` relL2 x0.81 with greedy equal. `p4`, `med`, `p5` and `p6` identical. The small-M tiles group the K reduction differently, so bits change below M 128 and in the 160 bucket that `p3` now uses.
- Speed (`eval/regress.py`, tolerance 3%): prefill ratio 0.93 to 1.02, 4 to 7% faster from 700 tokens up, +1.6% at 128, within 3% elsewhere. Decode 0.996 to 0.999. At 700, 3000, 4096 and 8192 the harness refused rows in at least one round: "prefill op embed claims 107 to 111% of peak bandwidth". 16384 has no base (see #31).
- Tests: attn-test, deltanet-test, gemm-test and gemv-var: PASS. compute-sanitizer memcheck and synccheck on gemm-test: 0 errors.
- Not run: racecheck (it aborts in the GEMM path), CI (the repo has none), review of the accuracy changes at `fr`, `p1`, `p2` and `p3`.

## 2026-12-19 K order fixed: tuned prefill tiles are plain at every M (#55, #61)

**What changed.** Autotune takes plain tiles only (`kpart_allowed`), so every bucket sums K in one order; the split-K pick and its 5% rule are gone. Small-M plain tiles (16 and 32-row M tiles, 4 to 8 stages) are candidates for M below 128. `cp_wait_n<NST - 2>()` replaces the wait chain. Tune buckets run from 16 to 512 (TMAX stays 512). `KPART_POLICY` is 3.

**Why.** Before, bucket 128 could pick split-K (1024x2048, 1024x3584 and 512x1024 on this card) while buckets above it took plain tiles. The same row then summed K in two orders depending on its chunk size (#61).

**Acceptance (#55).** A-B-A, 1 warm-up and 5 reps per run: base, candidate, base; the base column is the mean of the two base runs. Sanity warnings are empty in every row. Head ac4b913 against 96a301a:

| tokens | prefill base ms | prefill cand ms | prefill ratio | decode ratio |
|---|---|---|---|---|
| 32 | 10.655 | 9.383 | 0.881 | 1.002 |
| 64 | 11.071 | 10.175 | 0.919 | 1.001 |
| 128 | 12.998 | 13.060 | 1.005 | 1.001 |
| 512 | 38.451 | 38.472 | 1.001 | 1.002 |

**Suite (same head).** Build and self-tests PASS (attn, deltanet, gemm, gemv-var, gemm-var). Tune table: no shape with more than one split-K partition across buckets. Determinism: 10 of 10 fresh processes, one logits hash (`444f70149a02`). Outputs on the nine prompts: five identical to 96a301a, four changed (fr, p1, p2, long); the candidate is unanimous (3 of 3 runs per prompt) and the base 5 of 5. Speed with `--speed` (64, 1024, 4096 tokens): prefill x0.920, x1.000, x1.001; decode x1.001, x1.002, x1.001.

**Accuracy.** Greedy tokens against HF bf16, nine prompts of 32 tokens: 232 of 288 agree (base 201). Mean relL2 against fp32: 0.01275 (base 0.01328). p2 now matches HF bf16 on all 32 tokens (base 5) and HF fp32 on 5 (base 22).

**Host.** The suite ran on a host that logged 510 machine-check events during the run (see the handoff note). Outputs were stable across the candidate's runs in this run.

**Not run.** Chunk size 1024 (its own measurement). Readback and upload verification of logits and tokens (#74, #75). The 12-size sweep (the acceptance sizes were 32, 64, 128 and 512). A second GPU.

## 2026-12-19 readback verification: logits and next token read twice (#74, #78)

**What changed.** `read_logits` and `read_token` read twice and accept the value when the two reads agree; a third read decides when they differ.

**Measured.** Decode A-B-A at 512 tokens, 5 reps, base is the mean of two runs: 5.554 ms base, 5.559 ms candidate, ratio 1.001; prefill ratio 1.000; sanity warnings empty. Outputs: the nine prompts give identical logits and greedy hashes. Injected first-read faults (one bit flipped in the first read of every readback): all nine prompts identical, 33 corrections per prompt.

**Not run.** Other context sizes (the logits read does not depend on the context size).

## 2026-12-19 copy verification: token ids and last hidden state (#75, #79)

**What changed.** The token-id upload (once per forward call) and the device copy of the last hidden state (once per call that returns logits) are read back and copied again on a mismatch, up to 3 tries.

**Measured.** Decode A-B-A at 512 tokens: 5.564 ms base, 5.598 ms candidate, ratio 1.006; prefill ratio 1.004; sanity warnings empty. Full suite on the merged main against 96a301a, speed stage at 64, 1024 and 4096 tokens: decode ratio 1.007, 1.006 and 1.008; prefill ratio 0.962, 0.999 and 1.000; sanity warnings empty. Injected first-read faults in both helpers: all nine prompts identical, 66 to 70 retries per prompt, no errors.

**Cost.** About 0.6% decode for one synchronise per forward call. A deferred check at the readback point would cost less, but it needs the LM head recomputed on a mismatch.

## 2026-12-19 prefill chunk 1024 (TMAX), measured only (#81)
*Superseded by the chunk autotune entry below: chunk 1024 is now chosen by the load-time probe, and the bench rows of that entry are clean.*

**Measured.** A-B-A, base TMAX 512, candidate TMAX 1024, same code and tune table, probe binaries built from the small-M head before the review fixes: prefill ratio 0.999 at 512 tokens, 0.949 at 1024, 0.947 at 2048 and 0.944 at 4096. The 2048 and 4096 candidate rows carry the sanity warning "prefill op embed claims 106 to 108% of peak bandwidth", so they are not quotable. Decode ratio 1.000 at every size.

**Accuracy.** The nine prompts and the 1060-token prompt give identical logits and greedy output at TMAX 512 and 1024 (pinned table).

**Status.** Not merged. #55 keeps 512 tokens and up unchanged. Open in #81.

## 2026-12-19 prefill chunk chosen at load: 1024 on the RTX 3060 (#81)

**What changed.** The prefill chunk (tokens per forward call) is chosen when the model loads, from `CHUNK_CANDIDATES` = 256, 512, 768, 1024. `TMAX` is 1024 (buffer capacity). A 2048-token probe is prefilled at every candidate (one warm-up, fastest of 3 runs, CUDA events). A candidate is eligible only if its final logits match chunk 512 bit for bit. `--chunk N` pins the chunk (multiple of 64) and `--chunk auto` (the default) times it; `generate`, `verify`, `bench` and the profiler take the flag. The choice is stored in the tune table (`gemm_tuning.prefill_chunk`), so a replayed table keeps it. `TUNE_BUCKETS` gained 640, 768, 896 and 1024, and `SCAN_BUCKETS` gained 1024, so every chunk length has tuned tiles and scan picks.

**Load on the RTX 3060, first run.** GEMM tuning 8.9 s with the 22 buckets. Chunk probe about 2.5 s (4 candidates x 4 runs). Probe times, 2048 tokens: 256 170.43 ms, 512 157.08 ms, 768 150.69 ms, 1024 148.63 ms. All four were bit-identical to 512, so 1024 was chosen.

**Sweep (A-B-A).** Command per row: `ferrix bench <model> --label chunk-<A1|B|A2>-p<P> --prompt-tokens <P> -n 128 --reps 5 --chunk 512|auto`. One process per size and round, under the GPU lock, 30 s pause before each round. A1 and A2 pin chunk 512; B is auto, which chose 1024. Prefill is the median of 5 timed runs. Ratio is B over the mean of A1 and A2. Rows are in `results/bench.jsonl` as `chunk-{A1,B,A2}-p{1024,2048,4096,8192}`. No row has a sanity warning.

| prompt tok | A1 ms | B (auto) ms | A2 ms | B / A | prefill tok/s A1 / B / A2 | decode ms/tok A1 / B / A2 |
|---|---|---|---|---|---|---|
| 1024 | 76.69 | 73.09 | 77.51 | x0.948 | 13355 / 13981 / 13212 | 5.604 / 5.606 / 5.614 |
| 2048 | 156.23 | 148.53 | 157.59 | x0.947 | 13135 / 13797 / 13000 | 5.628 / 5.635 / 5.636 |
| 4096 | 324.78 | 307.97 | 325.28 | x0.948 | 12608 / 13300 / 12563 | 5.706 / 5.715 / 5.705 |
| 8192 | 704.87 | 656.04 | 703.57 | x0.932 | 11623 / 12456 / 11644 | 5.927 / 5.917 / 5.919 |

VRAM after the run is 1853 MiB at 1024 to 4096 tokens and 1917 MiB at 8192, the same for chunk 512 and 1024 (the 1024-row buffers are allocated either way).

**Accuracy and invariance.** `ferrix chunk-test` (new): every candidate's final logits match chunk 512 bit for bit on a 2048-token, a 1000-token and an 8192-token prompt. `eval/suite.sh --table own --speed` (candidate 2014888 against origin/main 088f5b8): PASS on every stage. Self-tests PASS (attn, deltanet, gemm, gemv, gemm-var, chunk-test). K order: 7 shapes, none mixed. Determinism: 10 fresh processes, one hash. Output identical on 9 of 9 prompts (base 5 processes, candidate 3 each). Greedy tokens against HF bf16 232 of 288 for both, against fp32 180 for both, relL2 0.01275 for both.

**Long context against main.** `generate` on a 9001-token prompt (one sentence repeated), 32 greedy tokens: the generated text is identical for main (chunk 512, `~/gate/suite-chunk/ferrix-base`) and this branch (auto, chunk 1024). Prefill 790.6 ms against 742.8 ms in that single run (not a speed claim; the sweep above is the speed measurement).

**Suite speed (base to candidate, tolerance 3%).** Prefill x1.004 at 64 tokens (noise, one chunk), x0.944 at 1024 and x0.941 at 4096. Decode x1.000, x0.999, x1.000.

**Verdict.** Keep. On this card the probe picks 1024, which is 5 to 7% faster prefill than 512 from 1024 to 8192 tokens, with identical bits and unchanged decode. Another card or model can pick another candidate; the choice is per card and per model (the table key includes the model through the fingerprint guard).

**Notes.**
- Machine checks (`journalctl -b 0`, `mce:`) on the host went from 34697 to 34820 during the first sweep and from 35043 to 35243 during the second. The host was logging machine-check errors, so absolute numbers carry some noise. Paired A-B-A rounds were used to limit drift.
- The first attempt at this sweep passed a comma list, which `bench` does not take, so it ran 128 tokens. Those three rows (labels `chunk-A1`, `chunk-B`, `chunk-A2`) are not used here.
- `eval/suite.sh --table base` (the default) gives the candidate the base's table, which has no chunk, so the candidate then runs chunk 512. This run used `--table own`. `chunk-test` covers every chunk regardless of table.

**HF references at 4096 and 8192 tokens (#87).** `eval/dump_reference.py` takes token ids (`--ids-file`) and computes the last-position logits only, so an 8192-token reference fits next to the fp32 model. Environment: torch 2.11.0+cu128, transformers 5.27.1, RTX 3060. Prompts: the first 4096 and first 8192 tokens of the repo's docs text. Each length was dumped twice. The 8192 pair is identical. The 4096 pair differs in one hidden-state word (layer 10, bit 10), and that file is the only one that differs; the logits and greedy tokens are identical in both runs.

Verify (rows `long4096-{base,cand}-{1,2}` and `long8192-{base,cand}-{1,2}` in `results/accuracy.jsonl`), each build run twice:

| tokens | build | logits rel-L2 vs fp32 | vs HF bf16 | HF bf16 vs fp32 | top-1 = fp32 | greedy prefix vs fp32 | vs bf16 |
|---|---|---|---|---|---|---|---|
| 4096 | main (chunk 512) | 0.009506 | 0.010972 | 0.006830 | yes | 32 | 32 |
| 4096 | candidate (auto, 1024) | 0.009506 | 0.010972 | 0.006830 | yes | 32 | 32 |
| 8192 | main (chunk 512) | 0.010133 | 0.010010 | 0.010188 | yes | 5 | 32 |
| 8192 | candidate (auto, 1024) | 0.010133 | 0.010010 | 0.010188 | yes | 5 | 32 |

Main and the candidate give identical logits and greedy tokens, and each build repeats identically. At 8192 the candidate matches HF bf16 on all 32 tokens. Its first split from HF fp32 (token 5) is the split HF bf16 also makes, so it is a bf16 near-tie, not a regression.

The stored 9-prompt references came from an older software stack. This environment does not reproduce their p3 hidden states bit for bit (fp32 relL2 1.4e-3 at layer 12, 2.2e-3 at the logits). The two reference sets are therefore not comparable with each other.

The HF dumps were pinned to NUMA node 0 (the GPU's node). The one flipped word is the bit-10 fault class of #64. The host diagnosis is in #64 and #87; it does not change the verify rows above, which repeat exactly.

**Not run:** other GPUs and models (the probe ran only on the RTX 3060 and Qwen3.5-0.8B). The default `--table base` of the suite (`chunk-test` covers every chunk regardless of the table). The 9001-token check compares generated text, not logits.

## 2026-12-22 full context, and prefill at depth (#100; issues #31, #33, #39, #57)

**Change.** Five steps on top of the decode work:

1. The KV cache is sized at load for the model's full context (262,144 tokens) or for what fits in free VRAM. Before, one attention kernel limited every context to 25,056 tokens.
2. The prefill attention kernel keeps Q in registers. Same output bits, half the shared memory (F37). The prefill chunk is chosen for each depth at the first launch on a card (`AUTOTUNE.md`).
3. Prefill attention multiplies in fp16 with fp32 totals, and the KV cache is stored in fp16 (F38). This changes output bits.
4. A prompt longer than the context is refused before the prefill starts.
5. A prompt never ends in a chunk of under 64 tokens (F39), so the tuned chunk cannot change output any more.

**Protocol.** Ferrix and llama.cpp (b13562, unmodified, flash attention on) on the same card with the same bf16 weights, one prompt at a time. Prefill: 5 timed runs up to 512 tokens, 3 up to 16,384 and 1 above, after a warm-up; every grid ran twice and the tables hold the means. llama.cpp gets its best ubatch of 512 (up to 512 tokens) or 1024, 2048 and 4096. Decode: 128 tokens after the prompt. In brackets: difference to llama.cpp. "Before" is main with PR #98, which refused prompts over 25,056 tokens. The fan of the RTX 3060 did not turn in these runs. Every Ferrix row from 32,768 tokens on started with that card below 50 C and ended below 85 C; llama.cpp's rows at those lengths were measured with the card hot, and its two repeats differ by up to 7%.

### 0.8B, RTX 3060

| prompt tokens | llama.cpp | before | this change |
|---|---|---|---|
| 64 | 5903 | 6852 (+16.1%) | 6916 (+17.2%) |
| 128 | 8570 | - | 10292 (+20.1%) |
| 256 | 7423 | - | 12526 (+68.7%) |
| 512 | 8864 | 13849 (+56.2%) | 13897 (+56.8%) |
| 1024 | 10324 | - | 14798 (+43.3%) |
| 2048 | 10353 | 14624 (+41.3%) | 15164 (+46.5%) |
| 4096 | 10909 | 14072 (+29.0%) | 15006 (+37.5%) |
| 8192 | 10985 | 13021 (+18.5%) | 14510 (+32.1%) |
| 16384 | 10296 | 11316 (+9.9%) | 13404 (+30.2%) |
| 32768 | 8825 | - | 11599 (+31.4%) |
| 65536 | 6876 | - | 9128 (+32.7%) |
| 131072 | 4791 | - | 6382 (+33.2%) |
| 262016 | 2885 | - | 3939 (+36.5%) |

| decode at depth | llama.cpp | before | this change |
|---|---|---|---|
| 0 | 149.5 | 191.5 (+28.1%) | 191.1 (+27.8%) |
| 512 | 148.9 | - | 189.2 (+27.1%) |
| 4096 | 145.1 | - | 184.0 (+26.8%) |
| 16384 | 135.8 | - | 168.1 (+23.8%) |
| 65536 | 108.9 | - | 128.0 (+17.5%) |
| 262016 | 58.7 | - | 64.8 (+10.5%) |

### 0.8B, RTX 3050

| prompt tokens | llama.cpp | before | this change |
|---|---|---|---|
| 64 | 3781 | 5223 (+38.1%) | 5218 (+38.0%) |
| 128 | 6293 | - | 7574 (+20.4%) |
| 256 | 5521 | - | 9124 (+65.2%) |
| 512 | 6606 | 9985 (+51.2%) | 10104 (+53.0%) |
| 1024 | 7686 | - | 10626 (+38.2%) |
| 2048 | 7890 | 10638 (+34.8%) | 10940 (+38.7%) |
| 4096 | 8123 | 10288 (+26.7%) | 10900 (+34.2%) |
| 8192 | 8015 | 9560 (+19.3%) | 10498 (+31.0%) |
| 16384 | 7548 | 8328 (+10.3%) | 9722 (+28.8%) |
| 32768 | 6602 | - | 8478 (+28.4%) |
| 65536 | 5229 | - | 6748 (+29.1%) |
| 131072 | 3667 | - | 4728 (+28.9%) |
| 262016 | 2291 | - | 2982 (+30.1%) |

| decode at depth | llama.cpp | before | this change |
|---|---|---|---|
| 0 | 107.0 | 125.4 (+17.2%) | 125.4 (+17.2%) |
| 512 | 106.8 | 124.8 (+16.8%) | 124.7 (+16.7%) |
| 4096 | 104.3 | 122.1 (+17.1%) | 121.7 (+16.7%) |
| 16384 | 96.6 | 111.2 (+15.1%) | 110.7 (+14.6%) |
| 65536 | 75.0 | - | 82.9 (+10.5%) |
| 262016 | 39.4 | - | 41.7 (+5.7%) |

### 2B, RTX 3060

| prompt tokens | llama.cpp | before | this change |
|---|---|---|---|
| 64 | 3288 | 3496 (+6.3%) | 3495 (+6.3%) |
| 128 | 3317 | - | 4947 (+49.1%) |
| 256 | 4183 | - | 5552 (+32.7%) |
| 512 | 5009 | 6478 (+29.3%) | 6472 (+29.2%) |
| 1024 | 5712 | - | 6820 (+19.4%) |
| 2048 | 5834 | 6684 (+14.6%) | 6924 (+18.7%) |
| 4096 | 6034 | 6545 (+8.5%) | 6988 (+15.8%) |
| 8192 | 6025 | 6271 (+4.1%) | 6838 (+13.5%) |
| 16384 | 5825 | 5793 (-0.5%) | 6545 (+12.4%) |
| 32768 | 5288 | - | 6306 (+19.2%) |
| 65536 | 4505 | - | 5473 (+21.5%) |
| 131072 | 3426 | - | 4350 (+27.0%) |
| 262016 | 2226 | - | 3065 (+37.7%) |

| decode at depth | llama.cpp | before | this change |
|---|---|---|---|
| 0 | 82.2 | 83.4 (+1.5%) | 83.4 (+1.5%) |
| 512 | 82.3 | 83.1 (+1.0%) | 83.0 (+0.9%) |
| 4096 | 81.0 | 82.1 (+1.4%) | 81.8 (+1.0%) |
| 16384 | 77.9 | 78.6 (+0.9%) | 78.7 (+1.0%) |
| 65536 | 67.8 | - | 68.6 (+1.2%) |
| 262016 | 44.2 | - | 45.2 (+2.1%) |

### 2B, RTX 3050

| prompt tokens | llama.cpp | before | this change |
|---|---|---|---|
| 64 | 2278 | 2655 (+16.6%) | 2665 (+17.0%) |
| 128 | 2829 | - | 3768 (+33.2%) |
| 256 | 3103 | - | 4426 (+42.7%) |
| 512 | 3605 | 4818 (+33.7%) | 4804 (+33.3%) |
| 1024 | 4177 | - | 5142 (+23.1%) |
| 2048 | 4255 | 5128 (+20.5%) | 5258 (+23.6%) |
| 4096 | 4327 | 5051 (+16.7%) | 5316 (+22.9%) |
| 8192 | 4309 | 4863 (+12.8%) | 5220 (+21.1%) |
| 16384 | 4171 | 4513 (+8.2%) | 5033 (+20.7%) |
| 32768 | 3884 | - | 4682 (+20.5%) |
| 65536 | 3356 | - | 4108 (+22.4%) |
| 131072 | 2631 | - | 3254 (+23.7%) |
| 262016 | does not fit | - | 2326 |

| decode at depth | llama.cpp | before | this change |
|---|---|---|---|
| 0 | 52.7 | 53.5 (+1.5%) | 53.5 (+1.6%) |
| 512 | 52.6 | 53.4 (+1.5%) | 53.3 (+1.4%) |
| 4096 | 52.0 | 52.9 (+1.8%) | 52.8 (+1.6%) |
| 16384 | 50.0 | 50.7 (+1.4%) | 50.6 (+1.2%) |
| 65536 | 43.5 | - | 43.8 (+0.9%) |
| 262016 | does not fit | - | 28.8 |

**Accuracy.** Relative L2 error of the last token's logits against Hugging Face fp32 on the same prompt (0.8B):

| prompt tokens | without fp16 (step 2) | this change | HF bf16 |
|---|---|---|---|
| 64 | 0.0055 | 0.0054 | 0.0107 |
| 128 | 0.0059 | 0.0063 | 0.0089 |
| 256 | 0.0053 | 0.0079 | 0.0095 |
| 512 | 0.0057 | 0.0060 | 0.0075 |
| 1024 | 0.0064 | 0.0055 | 0.0082 |
| 2048 | 0.0065 | 0.0058 | 0.0082 |
| 4096 | 0.0044 | 0.0047 | 0.0068 |
| 8192 | 0.0064 | 0.0075 | 0.0102 |
| 32773 | - | 0.0073 | 0.0107 |
| 49157 | - | 0.0056 | 0.0070 |
| mean of 8 | 0.0058 | 0.0061 | 0.0087 |

Over 37 prompts (the eight lengths up to 8,192 tokens, the 2B at 4,096 and 8,192 tokens, and the nine suite prompts on the 0.8B, 2B and 4B) the mean is 0.0080 with fp16 attention and 0.0082 without (paired difference -0.0002 +- 0.0003). Hugging Face's bf16 model has 0.0117. On the nine suite prompts greedy output agrees with fp32 on 225 of 288 tokens for the 0.8B (240 before), 232 for the 2B (255 before) and all 288 for the 4B (258 before): together 745 of 864, and 753 before. The two prompts that lost tokens split where the fp32 model's two best logits are 0.07 and 0.09 apart.

**Long-prompt check.** A fact planted near the start of prompts of 30,053, 120,054 and 240,053 tokens is answered correctly by all three models wherever the prompt fits, and by llama.cpp (checked with the 0.8B). The 4B's context on the RTX 3060 is 103,606 tokens: it was asked at 30,053 tokens, and the two longer prompts were refused.

**First launch.** Timing the kernels takes 31 s for the 0.8B and 57 s for the 2B on the RTX 3050, and 23 s, 42 s and 100 s (4B) on the RTX 3060; later launches replay the table.

**Verdict.** Keep. Prefill beats llama.cpp at every length on both cards: by 17 to 65% on the RTX 3050 and by 6 to 69% on the RTX 3060. Decode leads by 1 to 17% and by 1 to 28%. The error against the fp32 model is unchanged within the noise and a third below Hugging Face's bf16 model. Output bits change.

**Not run.** 4B on the RTX 3050 (its weights do not fit). 4B speed against llama.cpp. HF fp32 references past 49,157 tokens (they do not fit 12 GB), so accuracy deeper than that rests on the planted fact. Interleaved A-B-A runs: Ferrix and llama.cpp grids ran one after the other, each twice. Other GPUs.

## 2026-12-23 fp16 matrix multiplies and activations (#39)

**Change.** Two steps on top of the full-context work:

1. The prefill GEMMs multiply fp16 by fp16 and sum 64 products in fp16 before each addition to an fp32 total (F40). Weights are converted from bf16 to fp16 when the model loads. Four tiles were added for the new rate; in a 2B prefill the GEMMs run at 22 to 24 TFLOP/s on the RTX 3050 (17.5 to 18.6 before) and 31 to 34 on the RTX 3060 (23 to 24 before).
2. Every activation is stored in fp16 instead of bf16, and the roundings that only copied torch bf16 are gone (F41). Memory use does not change.

Both change output bits.

**Protocol.** As in the entry above: every grid ran twice, the tables hold the means, llama.cpp is b13562. "Before" is main with full context. Each cell: before to after (change), and after against llama.cpp.

| Prefill, prompt tokens | 0.8B, RTX 3060 | 0.8B, RTX 3050 | 2B, RTX 3060 | 2B, RTX 3050 | 4B, RTX 3060 |
|---|---|---|---|---|---|
| 64 | 6,916 to 7,502 (+8%), +27% | 5,218 to 5,490 (+5%), +45% | 3,495 to 3,874 (+11%), +18% | 2,665 to 2,761 (+4%), +21% | 1,638 to 1,862 (+14%), +15% |
| 128 | 10,292 to 11,151 (+8%), +30% | 7,574 to 8,664 (+14%), +38% | 4,947 to 5,733 (+16%), +73% | 3,768 to 4,490 (+19%), +59% | 2,202 to 2,745 (+25%), +36% |
| 256 | 12,526 to 14,021 (+12%), +89% | 9,124 to 10,497 (+15%), +90% | 5,552 to 7,420 (+34%), +77% | 4,426 to 5,538 (+25%), +79% | 2,498 to 3,296 (+32%), +43% |
| 512 | 13,897 to 16,504 (+19%), +86% | 10,104 to 12,080 (+20%), +83% | 6,472 to 8,029 (+24%), +60% | 4,804 to 6,090 (+27%), +69% | 2,635 to 3,456 (+31%), +41% |
| 1,024 | 14,798 to 17,293 (+17%), +68% | 10,626 to 12,759 (+20%), +66% | 6,820 to 8,576 (+26%), +50% | 5,142 to 6,282 (+22%), +50% | 2,840 to 3,584 (+26%), +35% |
| 2,048 | 15,164 to 17,698 (+17%), +71% | 10,940 to 12,749 (+17%), +62% | 6,924 to 8,920 (+29%), +53% | 5,258 to 6,455 (+23%), +52% | 2,832 to 3,570 (+26%), +34% |
| 4,096 | 15,006 to 17,534 (+17%), +61% | 10,900 to 12,460 (+14%), +53% | 6,988 to 8,896 (+27%), +47% | 5,316 to 6,444 (+21%), +49% | 2,795 to 3,500 (+25%), +33% |
| 8,192 | 14,510 to 16,760 (+16%), +53% | 10,498 to 11,779 (+12%), +47% | 6,838 to 8,754 (+28%), +45% | 5,220 to 6,276 (+20%), +46% | 2,728 to 3,392 (+24%), +31% |
| 16,384 | 13,404 to 15,256 (+14%), +48% | 9,722 to 10,879 (+12%), +44% | 6,545 to 8,375 (+28%), +44% | 5,033 to 6,011 (+19%), +44% | 2,600 to 3,194 (+23%), +29% |
| 32,768 | 11,599 to 13,008 (+12%), +47% | 8,478 to 9,360 (+10%), +42% | 6,306 to 7,615 (+21%), +44% | 4,682 to 5,454 (+16%), +40% | 2,404 to 2,898 (+21%), +28% |
| 65,536 | 9,128 to 9,912 (+9%), +44% | 6,748 to 7,254 (+7%), +39% | 5,473 to 6,440 (+18%), +43% | 4,108 to 4,674 (+14%), +39% | 2,059 to 2,408 (+17%), +27% |
| 131,072 | 6,382 to 6,746 (+6%), +41% | 4,728 to 4,982 (+5%), +36% | 4,350 to 4,921 (+13%), +44% | 3,254 to 3,614 (+11%), +37% | does not fit |
| 262,016 | 3,939 to 4,082 (+4%), +41% | 2,982 to 3,049 (+2%), +33% | 3,065 to 3,332 (+9%), +50% | 2,326 to 2,482 (+7%), llama.cpp does not fit | does not fit |

| Decode, tokens in front | 0.8B, RTX 3060 | 0.8B, RTX 3050 | 2B, RTX 3060 | 2B, RTX 3050 | 4B, RTX 3060 |
|---|---|---|---|---|---|
| 0 | 191.1 to 192.1 (+0.5%), +28.4% | 125.4 to 125.7 (+0.2%), +17.5% | 83.4 to 83.5 (+0.1%), +1.5% | 53.5 to 53.4 (-0.3%), +1.3% | 38.3 to 38.2 (-0.1%), -0.4% |
| 512 | 189.2 to 190.2 (+0.5%), +27.7% | 124.7 to 125.0 (+0.3%), +17.0% | 83.0 to 83.2 (+0.2%), +1.2% | 53.3 to 53.3 (-0.1%), +1.3% | 38.2 to 38.1 (-0.3%), -0.6% |
| 4,096 | 184.0 to 185.6 (+0.8%), +27.9% | 121.7 to 122.0 (+0.3%), +17.0% | 81.8 to 82.5 (+0.8%), +1.8% | 52.8 to 52.7 (-0.3%), +1.3% | 37.5 to 37.6 (+0.1%), -0.5% |
| 16,384 | 168.1 to 169.8 (+1.0%), +25.1% | 110.7 to 111.1 (+0.4%), +15.0% | 78.7 to 78.7 (+0.1%), +1.0% | 50.6 to 50.5 (-0.3%), +0.9% | 35.7 to 35.9 (+0.6%), -0.7% |
| 65,536 | 128.0 to 128.8 (+0.6%), +18.2% | 82.9 to 83.5 (+0.7%), +11.3% | 68.6 to 68.7 (+0.1%), +1.3% | 43.8 to 44.1 (+0.6%), +1.5% | 30.2 to 30.7 (+1.7%), -0.2% |
| 262,016 | 64.8 to 65.1 (+0.4%), +11.0% | 41.7 to 41.8 (+0.1%), +5.9% | 45.2 to 45.2 (+0.2%), +2.4% | 28.8 to 28.9 (+0.2%), llama.cpp does not fit | does not fit |

**Accuracy.** Mean relative L2 error of the last token's logits against Hugging Face fp32:

| prompts | bf16 multiplies (before) | fp16 multiplies, bf16 activations | all fp16 (this change) | HF bf16 |
|---|---|---|---|---|
| 0.8B, 64 to 2,048 tokens | 0.0061 | 0.0046 | 0.0011 | 0.0088 |
| 0.8B, 4,096 tokens | 0.0047 | - | 0.0008 | 0.0068 |
| 0.8B, 8,192 tokens | 0.0075 | - | 0.0016 | 0.0102 |
| 0.8B, 32,773 and 49,157 tokens | 0.0065 | - | 0.0011 | 0.0088 |
| 0.8B, nine suite prompts | 0.0089 | - | 0.0023 | 0.0137 |
| 2B, nine suite prompts | 0.0100 | 0.0069 | 0.0016 | 0.0130 |
| 2B, 4,096 and 8,192 tokens | 0.0081 | - | 0.0010 | 0.0092 |
| 4B, nine suite prompts | 0.0069 | - | 0.0011 | 0.0115 |

Greedy tokens equal to the fp32 model: 225 to 278 of 288 on the nine suite prompts with the 0.8B, 232 to 288 with the 2B, and all 288 before and after with the 4B.

**Range.** The largest value any multiply read or wrote on real prompts was 198 (an input of the 4B's MLP down projection; 121 for the 2B and 77.5 for the 0.8B). fp16 holds up to 65,504.

**Long-prompt check.** The fact planted near the start of prompts of 30,053, 120,054 and 240,053 tokens is still answered correctly by the 0.8B and the 2B on both cards, and by the 4B at 30,053 tokens (its context on the RTX 3060 is about 103,000 tokens, so the longer prompts are refused). Both cards give the same output.

**First launch.** 31 s for the 0.8B and 51 s for the 2B on the RTX 3050 (31 s and 57 s before), and 23 s, 38 s and 88 s (4B) on the RTX 3060 (23 s, 42 s and 100 s before).

**4B decode against llama.cpp.** Decode is 0.2 to 0.7% slower than llama.cpp on the 4B (0.3 to 1.9% before this change). Kernel traces of both engines (nsys, RTX 3060, short context, two runs each, GPU time per token) show where the time goes. The matrix-vector products are faster here, 25.09 ms against 25.28 ms. All other kernels together take 1.11 ms against 0.80 ms. Most of that is `add_rmsnorm_f32`, which adds a layer's output to the residual stream and normalises it: 6.2 us per call against 2.9 us in llama.cpp, 64 times per token. It is one block of 256 threads that each loop over the row; llama.cpp uses 1,024 threads. The DeltaNet step (14.2 against 12.0 us) and attention (16.9 against 12.1 us) add the rest. A wider `add_rmsnorm_f32` is the next thing to try; it also runs on the 0.8B and 2B.

**Verdict.** Keep. Prefill is faster than before at every length on both cards: by 2 to 20% on the 0.8B and 4 to 27% on the 2B on the RTX 3050, and by 4 to 19%, 9 to 34% and 14 to 32% (4B) on the RTX 3060. It leads llama.cpp at every length, by 15 to 90%. Decode does not change; it leads llama.cpp on the 0.8B and 2B and is just behind it on the 4B. The error against the fp32 model falls to between a quarter and an eighth.

**Not run.** 4B on the RTX 3050 (its weights do not fit) and past 65,536 tokens on the RTX 3060 (its context there is about 103,000 tokens). Interleaved A-B-A runs: the grids of both builds ran one after the other, each twice, and the repeats agree within 1.3%. Other GPUs.

## 2026-12-23 timed prefill calls, longer calls, and larger cards (#81, #92, #101)

**Change.**

1. The tuner timed whole prompts at six chunk sizes and chose one size per depth. It now times single prefill calls of every multiple of 64 tokens, and each prompt gets the fastest cut from those times (F42). The sizes that attention likes best are timed back to back on real keys and values, because a long prompt runs the card at its power limit (F44).
2. `lin.in_ab`, the 32- or 64-wide multiply that computes the DeltaNet's a and b, ran on the reference tile. It is tuned like the others now; the best tile takes 24 to 45% less time for it.
3. A call may take up to 2,048 tokens on cards with up to 28 SMs and 4,096 on larger ones (1,024 on every card before). The limit is halved where the bigger buffers would leave no room for the model's full context, so the 4B on the RTX 3060 stays at 1,024.
4. The DeltaNet scan has three more layouts for cards with an SM for every block (F43), and `bench` takes the measured read speed as the bandwidth roof when it beats the computed peak.
5. To pay for the longer calls, the tuner stops timing a tile that is more than 25% behind after two rounds.

Output bits do not change.

**Protocol.** Every grid ran twice and the tables hold the means: 5 timed runs up to 512 tokens, 3 up to 16,384 and 1 above, after a warm-up. "Before" is main with PR #102. Each cell: before to after (change).

| Prefill, prompt tokens | 0.8B, RTX 3060 | 0.8B, RTX 3050 | 2B, RTX 3060 | 2B, RTX 3050 | 4B, RTX 3060 |
|---|---|---|---|---|---|
| 64 | 7,502 to 7,625 (+1.6%) | 5,491 to 5,526 (+0.6%) | 3,874 to 3,920 (+1.2%) | 2,761 to 2,791 (+1.1%) | 1,863 to 1,882 (+1.0%) |
| 128 | 11,151 to 11,294 (+1.3%) | 8,664 to 8,710 (+0.5%) | 5,733 to 5,796 (+1.1%) | 4,490 to 4,522 (+0.7%) | 2,745 to 2,776 (+1.1%) |
| 256 | 14,021 to 14,176 (+1.1%) | 10,497 to 10,531 (+0.3%) | 7,420 to 7,468 (+0.6%) | 5,539 to 5,567 (+0.5%) | 3,297 to 3,324 (+0.8%) |
| 512 | 16,505 to 16,611 (+0.6%) | 12,080 to 12,041 (-0.3%) | 8,029 to 8,078 (+0.6%) | 6,091 to 6,102 (+0.2%) | 3,457 to 3,462 (+0.1%) |
| 1,024 | 17,293 to 17,724 (+2.5%) | 12,759 to 12,682 (-0.6%) | 8,576 to 8,797 (+2.6%) | 6,282 to 6,384 (+1.6%) | 3,584 to 3,582 (-0.0%) |
| 2,048 | 17,698 to 18,335 (+3.6%) | 12,749 to 13,109 (+2.8%) | 8,921 to 9,141 (+2.5%) | 6,455 to 6,556 (+1.6%) | 3,570 to 3,578 (+0.2%) |
| 4,096 | 17,534 to 18,227 (+4.0%) | 12,460 to 12,951 (+3.9%) | 8,896 to 9,078 (+2.0%) | 6,444 to 6,596 (+2.4%) | 3,500 to 3,499 (-0.0%) |
| 8,192 | 16,760 to 17,250 (+2.9%) | 11,779 to 12,410 (+5.4%) | 8,755 to 8,850 (+1.1%) | 6,277 to 6,446 (+2.7%) | 3,392 to 3,397 (+0.1%) |
| 16,384 | 15,256 to 15,665 (+2.7%) | 10,879 to 11,309 (+4.0%) | 8,375 to 8,432 (+0.7%) | 6,011 to 6,151 (+2.3%) | 3,195 to 3,200 (+0.2%) |
| 32,768 | 13,008 to 13,231 (+1.7%) | 9,360 to 9,563 (+2.2%) | 7,615 to 7,668 (+0.7%) | 5,454 to 5,584 (+2.4%) | 2,898 to 2,914 (+0.6%) |
| 65,536 | 9,912 to 10,040 (+1.3%) | 7,254 to 7,334 (+1.1%) | 6,440 to 6,488 (+0.7%) | 4,674 to 4,754 (+1.7%) | 2,409 to 2,415 (+0.3%) |
| 131,072 | 6,746 to 6,765 (+0.3%) | 4,982 to 4,999 (+0.3%) | 4,921 to 4,941 (+0.4%) | 3,615 to 3,642 (+0.8%) | does not fit |
| 262,016 | 4,082 to 4,089 (+0.2%) | 3,049 to 3,051 (+0.1%) | 3,332 to 3,337 (+0.2%) | 2,483 to 2,491 (+0.3%) | does not fit |

**Where the gain comes from.** From about 1,024 tokens on, longer calls and better cuts. Below that the only change is the narrow multiply, which is 1 to 2% of a 64-token call and 0.1 to 0.3% of a 1,024-token call. The 4B keeps calls of 1,024 tokens, so the narrow multiply is all it gains. Deep in a prompt attention takes over (77% of the time at 262,016 tokens on the 0.8B). Its kernel did not change and the card runs at its power limit there, so the gain fades with length.

**Four cells that are not faster in the table.** The rows of the two builds were measured half a day apart, and the temperature of the card moves a row by up to 1%. So the two builds also ran directly after each other. 0.8B on the RTX 3050 (12 runs of 40 prompts per build): 12,010 to 12,046 at 512 tokens (+0.3%), 12,682 to 12,688 at 1,024 (+0.05%). 4B on the RTX 3060 (6 runs of 20 prompts per build): 3,570 to 3,577 at 1,024 tokens (+0.2%), 3,479 to 3,483 at 4,096 (+0.1%). At 262,016 tokens on the 0.8B and the RTX 3050 main reached 3,054 and 3,058 on the same afternoon, against 3,051 twice for this build. Read 1,024 and 262,016 tokens on the 0.8B and the RTX 3050 as a tie.

**Two mistakes on the way.** The first version lost 9,216 tokens of context on the 4B: buffers that were freed at load stayed in CUDA's memory pool until the next synchronize. It also cut 262,016-token prompts 0.5% slower than before, because the tuner timed attention on zeros and never met the power limit (F44).

**Repeats.** The two runs of a cell differ by at most 0.8%.

**First launch.** Tuning takes 45 s for the 0.8B and 74 s for the 2B on the RTX 3050 (31 and 51 s before), and 34 s, 55 s and, for the 4B, 54 s on the RTX 3060 (23, 38 and 88 s before). The 0.8B and 2B pay for the calls of up to 2,048 tokens. The 4B gets faster because slow tiles are dropped early.

**Same output.** Logits and greedy tokens equal main's on both cards: the 0.8B at 64 to 8,192 tokens, the nine prompts of the 2B and 4B sets, the 2B at 4,096 and 8,192 tokens, and planted-fact prompts of 30,000 to 240,000 tokens. The mean logit error against the fp32 model stays at 0.00228 (0.8B). `chunk-test` passes with calls of up to 4,096 tokens.

**Larger cards.** A build that treats an RTX card as a large one (calls of up to 4,096 tokens, the kernels compiled for sm_80) gave the same logits and output on the RTX 3050.

**Verdict.** Keep. Prefill is faster than before by up to 5.4%, and nowhere slower beyond the noise. Decode does not change.

**Not run.** Any card with more than 28 SMs. The 4B on the RTX 3050 (its weights do not fit) and past 65,536 tokens on the RTX 3060 (its context there is 103,134 tokens). New llama.cpp runs: the README ratios use the stored rows of its last run.

## 2026-12-24 Qwen3.5 2B Q4_K_M: kernels that read the quantized weights

The file is Unsloth's `Qwen3.5-2B-Q4_K_M.gguf`. "Unpacked to fp16" is the first version of the GGUF loader, which made fp16 weights at load (prefill measured again with the new `add_rmsnorm_f32`). The last column of each card reads the Q4_K, Q5_K and Q6_K weights in the kernels; its difference to llama.cpp is in brackets. Ferrix's numbers are the mean of four runs. llama.cpp runs the same file with flash attention, and its numbers are the best of 24 processes per card at ubatch 512 and 2,048. At 64 tokens that is the median of 40 samples, because the first sample is slow and pulls down the mean of five.

| tok/s | llama.cpp, RTX 3060 | unpacked to fp16 | quantized kernels | llama.cpp, RTX 3050 | unpacked to fp16 | quantized kernels |
|---|---|---|---|---|---|---|
| Prefill, 64 tokens | 4,650 | 4,429 | 4,936 (+6%) | 3,741 | 3,203 | 3,797 (+1%) |
| Prefill, 512 tokens | 7,742 | 8,283 | 7,679 (level) | 5,588 | 6,309 | 5,609 (level) |
| Prefill, 4,096 tokens | 7,970 | 8,997 | 8,400 (+5%) | 5,799 | 6,551 | 6,338 (+9%) |
| Decode | 193.9 | 83.0 | 210.5 (+9%) | 133.5 | 53.0 | 141.8 (+6%) |

**llama.cpp has two states at 512 tokens.** In 22 of 24 processes per card a prompt takes 78 to 80 ms (RTX 3060) or 103 to 105 ms (RTX 3050). In the others it takes 66 and 91.6 ms, and one process changed state in the middle of its samples. The gap is 12 to 13 ms on both cards, and also at 4,096 tokens on the RTX 3060, so it is host time and not GPU time. Both fast processes with stored samples ran within seconds of a memory test starting on the same CPU, whose clocks are low when idle; that this wakes the CPU is a guess. Ferrix takes 66.6 and 91.2 ms in every run. Compare with the fast state: the table does.

**Memory.** 1,758 MiB on the RTX 3050 and 1,780 on the RTX 3060 in the 64- and 512-token rows, against 4,126 and 4,148 for the bf16 model. The full context of 262,144 tokens still works on both cards: a planted fact is found in prompts of 30,000, 120,000 and 240,000 tokens.

**Decode.** A matrix is stored in planes (nibbles, high bits, scales), so that a warp reads 2,048 weights of a row with a few wide loads. The rows of a matrix are split evenly over the blocks, matrices with the same input share a launch, and the output layer runs at 337 of 342 GB/s (RTX 3060). `add_rmsnorm_f32` loads everything first (F46), which is worth 3 to 4% here, and 1.4% (RTX 3060) and 0.6% (RTX 3050) for the bf16 2B.

**Prefill.** The tiles unpack the next weight tile while they multiply the current one (F47). qkv, z and ab share a launch, and so do q, k and v. That saves 0.7 ms of a 64-token call (4 to 5%), 0.4 to 0.8 ms at 512 tokens and about 1 ms at 4,096 (0.2%). Against the fp16 weights a 64-token call is 11% (RTX 3060) and 19% (RTX 3050) faster, because it waits for memory. Prompts of 512 tokens are 7% and 11% slower and those of 4,096 are 7% and 3% slower: there the unpacking costs more than the smaller reads save. That is the price of not keeping 2.6 GiB of fp16 weights.

**Same output.** Quantized prefill gives the logits and tokens of the fp16 path bit for bit: on random weights for every tile, and on the nine prompts of the real file. The mean logit error against the exact result of the file is 0.00166 (llama.cpp: 0.025), and the first token is right on nine of nine prompts (llama.cpp: eight). The bf16 models keep their output: the hashes of the 2B and 4B prompt sets and of the 0.8B suite did not change.

**The bf16 models against main.** Measured main, branch, main up to 16,384 tokens and main, branch above, every run twice. Decode is faster in all 63 cells, by 0.2 to 1.9%:

| Decode, prompt tokens | 0.8B, RTX 3060 | 0.8B, RTX 3050 | 2B, RTX 3060 | 2B, RTX 3050 | 4B, RTX 3060 |
|---|---|---|---|---|---|
| 64 | 191.9 to 194.2 (+1.2%) | 125.5 to 126.1 (+0.5%) | 83.2 to 84.6 (+1.7%) | 53.5 to 54.0 (+1.0%) | 38.2 to 38.6 (+1.2%) |
| 4,096 | 185.8 to 188.2 (+1.3%) | 122.1 to 123.2 (+0.9%) | 82.4 to 83.6 (+1.5%) | 52.9 to 53.4 (+1.0%) | 37.5 to 38.0 (+1.1%) |
| 16,384 | 169.3 to 171.5 (+1.3%) | 111.0 to 112.1 (+1.0%) | 78.9 to 80.2 (+1.6%) | 50.7 to 51.0 (+0.7%) | 35.8 to 36.2 (+1.1%) |
| 65,536 | 128.7 to 129.9 (+1.0%) | 83.3 to 83.7 (+0.4%) | 68.7 to 69.5 (+1.2%) | 44.0 to 44.4 (+0.8%) | 30.7 to 30.9 (+0.7%) |
| 262,016 | 65.0 to 65.2 (+0.3%) | 41.8 to 42.0 (+0.5%) | 45.2 to 45.6 (+0.9%) | 28.9 to 29.0 (+0.3%) | does not fit |

Prefill is level: -0.6 to +0.8% over 63 cells. Of the 148 kernels of main, 145 have the same machine code here; the others are `add_rmsnorm_f32` and two tiles. Three cells are 0.5% or more slower, and in all three the tuner made another choice between candidates that are almost equal in its short timing:

- 2B, 128 tokens, RTX 3060 (-0.6%): another tile for `mlp.down`, 5% slower in the real call.
- 0.8B, 131,072 tokens, RTX 3060 (-0.5%): another cut of the prompt, with more calls of 1,792 tokens, on which attention is 1 to 2% slower at that depth.
- 0.8B, 64 tokens, RTX 3050 (-0.6%): another tile for `lin.in_qkv`; the next launch, `lin.in_z`, takes longer. With two fresh tunings of each build main gives 5,500 to 5,523 tok/s and this branch 5,515 to 5,526.

**Without tensor cores.** With the CUDA-core kernels forced on both cards (`FERRIX_GEMM=fp32`) the Q4 file gives the same greedy matches on the nine prompts and the same generated text, with a mean logit error of 0.0012. The context is limited to 25,056 tokens there, as before.

**Context.** The added kernels take 2 MiB, so the 4B's largest context on 12 GB goes from 103,134 to 103,006 tokens.

**First launch.** Tuning takes 38 s on the RTX 3060 and 51 s on the RTX 3050; later launches load in 2 s.

**Verdict.** Keep.

## 2026-12-24 prefill skips the unread output of the last layer

**Change.** Every prefill call but the last of a prompt ran the whole last layer, and nothing read the result: the next call starts again from the embedding. Such a call now stops the last layer (full attention) after it has stored its K and V. The query, attention, output projection, MLP and final add are skipped. The tuner times this shorter call and counts one attention layer less in what depth costs a call. Saved tune tables are timed again.

Output bits do not change.

**Protocol.** As in the entry above: every grid ran twice and the tables hold the means. "Before" is main with PR #103. The two builds ran on the same card, one after the other; only the long grids on the RTX 3050 had about 25 minutes and other tests between them.

| Prefill, prompt tokens | 0.8B, RTX 3060 | 0.8B, RTX 3050 |
|---|---|---|
| 64 | 7,604 to 7,600 (-0.1%) | 5,528 to 5,540 (+0.2%) |
| 128 | 11,263 to 11,241 (-0.2%) | 8,722 to 8,696 (-0.3%) |
| 256 | 14,154 to 14,098 (-0.4%) | 10,541 to 10,508 (-0.3%) |
| 512 | 16,584 to 16,581 (-0.0%) | 12,047 to 12,067 (+0.2%) |
| 1,024 | 17,650 to 17,676 (+0.1%) | 12,700 to 12,701 (+0.0%) |
| 2,048 | 18,334 to 18,329 (-0.0%) | 13,128 to 13,154 (+0.2%) |
| 4,096 | 18,203 to 18,485 (+1.5%) | 12,966 to 13,160 (+1.5%) |
| 8,192 | 17,220 to 17,776 (+3.2%) | 12,423 to 12,905 (+3.9%) |
| 16,384 | 15,636 to 16,366 (+4.7%) | 11,289 to 11,843 (+4.9%) |
| 32,768 | 13,250 to 14,165 (+6.9%) | 9,611 to 10,264 (+6.8%) |
| 65,536 | 10,018 to 11,056 (+10.4%) | 7,353 to 8,083 (+9.9%) |
| 131,072 | 6,776 to 7,644 (+12.8%) | 4,997 to 5,650 (+13.1%) |
| 262,016 | 4,079 to 4,727 (+15.9%) | 3,049 to 3,520 (+15.4%) |

Up to 2,048 tokens a prompt is one call, which is also its last, so it cannot gain.

**Where the gain comes from.** At 8,192 tokens four of five calls skip. The kernel time of the profiled prefill falls by 3.6% on the RTX 3050 and 3.1% on the RTX 3060, of which the last layer's attention is 1.5 and 1.6 points and its matrix multiplies and element-wise kernels are the rest. The attention share of a prompt grows with length (main, RTX 3060: 11.8% at 8,192 tokens, 32.4% at 32,768, 78.3% at 262,016), and one of the six attention layers no longer scores in all calls but one. On the RTX 3050 at 262,016 tokens the attention kernel time falls from 66.4 to 55.4 s, 12.8% of the prefill.

**Same output.** `chunk-test` now also compares the last layer's K and V after four calls with and without the skip: 0 differing values on both cards. The full-context check (planted facts at 30,000 to 240,000 tokens, logits at 32,773 and 49,157 tokens) has the same output hash as main's code on both cards.

**Verdict.** Keep. Prefill is faster from the second call on, up to 15.9%, and ties within 0.4% where a prompt is one call. Decode code does not change.

**Not run.** The 2B and the 4B.

## 2026-12-25 server, chat, saved states and sampling together with the Q4 kernels

**Change.** The seven features of this branch merged with the quantized-weight kernels. Two repairs came with the merge: the does-not-fit refusal counts a quantized matrix as its own bytes, and `serve` answers only requests whose `Host` and `Origin` are this machine.

**Speed** against the Q4 branch without these features (`dcf3ae9`), A-B-A on each card, prefill tok/s, RTX 3050 / RTX 3060. At 64 to 512 tokens every row is within -0.4% and +1.2%, at 2,048 within -0.1% and +2.1%, and decode within -0.4% and +0.6% at every length.

| model | 4,096 | 8,192 | 16,384 |
|---|---|---|---|
| 0.8B | +1.4% / +1.8% | +3.5% / +2.8% | +4.4% / +4.5% |
| 2B | +2.8% / +1.6% | +3.2% / +3.7% | +3.9% / +4.4% |
| 4B | - / +2.3% | - / +2.8% | - / +3.5% |
| 2B Q4_K_M | +1.3% / +2.2% | - | - |

**Same output.** The nine suite prompts are identical to the base on both cards (greedy 278, mean logit error 0.00228, both unchanged). The 2B, 4B and Q4 2B verify sets and the generate texts have the hashes of the runs without these features.

**Context.** The 4B's largest context on a 12 GB card falls from 103,006 to 95,838 tokens: the saved states and the new buffers come out of it. The 0.8B and the 2B keep theirs.

**4B at 4,096 and 8,192 tokens** (`verify-long-4b`, RTX 3060): greedy 32 of 32 against Hugging Face fp32 at both, logit error 0.0010 at both, against 0.010 and 0.018 for Hugging Face's own bf16. The 8,192-token half never ran before: the reference script kept 1.4 GB of hidden states on the card while it generated, and now frees them.

**Not run.** The 4B on the RTX 3050 (its weights do not fit).

## 2026-12-25 several requests in one decode step (--slots), and prompts read one call at a time

**Change.** With `--slots N` a decode step runs the next token of every request at once: a weight is loaded once and used for all rows. A prompt is read one prefill call at a time, between the decode steps. The server runs one loop for every number of slots.

**Decode** (`batch-test`, total tok/s by requests, 128 / 1,024 tokens of context, commit 160bc86, the 0.8B on the RTX 3050 at 51f4eb8, same engine code):

| model, card | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| 0.8B, RTX 3060 | 194.3 / 192.7 | 374.3 / 371.9 | 687.0 / 669.4 | 1,177.7 / 1,130.8 |
| 0.8B, RTX 3050 | 126.6 / 125.3 | 244.8 / 242.5 | 458.3 / 447.3 | 786.5 / 752.4 |
| 2B, RTX 3060 | 84.3 / 83.9 | 165.6 / 165.3 | 315.5 / 312.1 | 569.9 / 559.1 |
| 2B, RTX 3050 | 53.9 / 53.9 | 106.1 / 105.7 | 205.7 / 203.4 | 379.2 / 371.1 |
| 4B, RTX 3060 | 38.6 / 38.5 | 75.6 / 75.0 | 145.2 / 143.4 | not measured |

**Same output.** Ten requests, one of 7,000 tokens, that join and end at different steps: 0 differing fp32 logit words against each request alone at 2, 4, 8 and 9 slots (the 4B: 2 and 4) on every card and model above.

**One request** (one slot) is as fast as before. Against `199ea66`, the code without slots: on the 0.8B every length from 64 to 262,016 tokens is within -0.5% and +1.3% in prefill on both cards. The 2B, run back to back on the RTX 3060, is within 0.4% in prefill from 64 to 16,384 tokens and equal in decode. The 2B on the RTX 3050 (but for the length below) and the 4B on the RTX 3060, compared with runs of another hour, are within -0.7% and +0.4%. Through the server the 0.8B decodes 193.1 and 126.3 tok/s, against 193.6 and 126.5 in `bench`.

**Found on the way, not changed.** On the RTX 3050 the 2B read 2,048 tokens 1.8% slower than in the run before, because the new tune table cuts them into one call and the old one into 1,408 and 640. By the table the two cuts tie within 0.2%. The tuner times calls without the output of the last layer, but the last call of a prompt does compute it, so a short last call is better than the tuner knows. Counting that would settle such ties.

## 2026-12-25 the Q4_K_M file with --slots

**Problem.** A quantized file has to gain as much from several requests as the bf16 file does. The first kernels for it did not: eight requests on the 2B's Q4_K_M reached 563 tok/s on the RTX 3060, 33% of eight times one request, where the bf16 2B reaches 84%. Those kernels unpacked a weight once and then multiplied it with every row on the CUDA cores, so beyond 4 requests the arithmetic was the limit and not the memory.

**Change.** `qt_gemv` (K = 2,048), `qt_gemv3` (K = 6,144, up to three matrices) and `qt_swiglu` (gate and up) multiply on the tensor cores. One `mma` takes 16 rows of W, 16 columns and eight requests, so eight cost little more than one. The integer weights go in as they are: their bits, read as an fp16, are the subnormal number q x 2^-24, which is exact, and the sums are fp32. The scales are applied to the sums. The first kernels are deleted.

**Decode** (`batch-test`, total tok/s of the 2B Q4_K_M by requests, in brackets the share of as many times one request, commit 160bc86, the RTX 3060 at 51f4eb8, same engine code):

| card, tokens of context | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| RTX 3060, 128 | 200.3 | 391.9 (98%) | 728.9 (91%) | 1,255.5 (78%) |
| RTX 3060, 1,024 | 198.6 | 388.6 (98%) | 711.1 (90%) | 1,208.8 (76%) |
| RTX 3050, 128 | 137.1 | 265.0 (97%) | 495.1 (90%) | 870.3 (79%) |
| RTX 3050, 1,024 | 135.6 | 262.0 (97%) | 484.3 (89%) | 832.3 (77%) |

`batch-test` now fails when the most requests reach less than 70%.

**One request.** With `--slots 1` the file is decoded by the kernels from before, at the speed from before (210 and 142 tok/s). With more slots every step runs the new ones, also when only one request is there, so that a request gets the same bits whatever runs beside it. One request alone is then 4 to 5% slower (200 against 210 tok/s on the RTX 3060, 137 against 142 on the RTX 3050). In a probe with one kernel the new ones are as fast; in a whole token they are not, because the DeltaNet leaves about 1 MB a layer in the L2 cache that still has to be written back, and the new kernels, which have less of W on its way at a time, wait for it longer. Launching `down` alone took 34.0 us, and 38.8 us behind the DeltaNet.

With one slot nothing changed: every `verify`, `generate` and full-context set has the output hash from before the new kernels (commit c1b5fad), and prefill and decode from 64 to 262,016 tokens are within 1% of it on both cards, for the 0.8B, the 2B and the 4B (RTX 3060). One row is 1.1% lower, the 0.8B at 64 tokens on the RTX 3050 (5,485 against 5,546 tok/s). The changed kernel file made the tuner run again, and in four launches of that size it picked another tile among some that tie; earlier builds gave 5,491 to 5,570 there.

**Accuracy.** Against Hugging Face fp32 on the same weights the last token's logits differ by 0.00132 with the new kernels, by 0.00125 with the old ones and by 0.00166 when the prefill kernels compute them (mean of nine prompts, `verify --slots 2` and `verify`).

**Same output.** `batch-test` at 2, 4, 8 and 9 slots: 0 differing fp32 logit words against each request alone, on both cards.

## 2026-12-25 a long prompt beside running answers, and starts that slots share

**Problem.** Answers fell to 5 to 13 tok/s each while a long prompt was read, because prefill calls of up to 2,048 tokens and decode steps took turns one for one. And each slot read a common system prompt for itself.

**Change, time.** `serve` gives the answers 70% of the time while a long prompt is read (`ANSWER_SHARE` in `src/sched.rs`). A call beside running answers is cut to about 50 ms (`CALL_MS`), by the call times measured at load, and the next one waits until the answers had their share. A prompt with no more than 150 ms left (`SHORT_MS`) is read at once. `batch` reads at full speed.

**Change, sharing.** A slot whose prompt starts like what another slot holds copies the KV entries and the saved recurrent state from there, on the card, and compares them afterwards. A prompt that starts like one being read waits until that one has passed the common start. The state is saved at the end of the first message, so many requests with one system prompt share it even when they arrive together.

**Measured** (`storm`, a server with 8 slots; a prompt of 30,000 tokens beside three answers; then 8 clients at once with the same system prompt, 7,464 prompt tokens each, of which seven clients copy 7,360; the 2B on the RTX 3050 has room for a prompt of 14,000 and 3,491 tokens a client, 3,392 of them copied):

| model, card | speed the answers keep | longest pause | long prompt read in (alone) | first token of a short request beside it | first tokens of the 8 clients |
|---|---|---|---|---|---|
| 0.8B, RTX 3060 | 69% (116 tok/s each) | 55 ms | 7.6 s (2.1 s) | 27 ms | 439 to 613 ms |
| 0.8B, RTX 3050 | 70% (77 tok/s each) | 59 ms | 10.9 s (2.9 s) | 31 ms | 604 to 834 ms |
| 2B, RTX 3060 | 70% (55 tok/s each) | 63 ms | 14.7 s (3.7 s) | 46 ms | 855 to 1,151 ms |
| 2B, RTX 3050 | 71% (36 tok/s each) | 67 ms | 8.3 s (2.2 s) | 27 ms | 571 to 932 ms |
| 2B Q4_K_M, RTX 3060 | 69% (122 tok/s each) | 56 ms | 16.1 s (4.0 s) | 16 ms | 917 to 1,160 ms |
| 2B Q4_K_M, RTX 3050 | 70% (84 tok/s each) | 59 ms | 21.2 s (5.2 s) | 20 ms | 1,182 to 1,487 ms |

The long prompt takes 3.5 to 4.1 times as long as on an idle server: that is the price of the share.

**Same output.** All 76 replies of `storm` equal the ones the same requests get alone. `batch-test` also runs 12 prompts with the same first 3,000 tokens at 2, 4 and 8 slots: 28,800 to 31,680 tokens are copied and not read, 0 differing fp32 logit words.

## 2026-12-26 the DeltaNet state is written on every 4th token (#108, #110)

**Problem.** A decode step reads the weights once for all requests, but each request has a recurrent state of its own: 1 MiB of fp32 per DeltaNet layer (2 MiB on the 4B), read and written back for every token. The first Q8_0 kernels met that limit: eight requests on the 0.8B reached 69% of eight times one request on the RTX 3050 at 1,024 tokens, below the 70% that `batch-test` asks for. `lin.deltanet` made up 1.41 of the 1.81 ms by which a step of eight took longer than a step of one.

**Change.** `deltanet_1` and `deltanet_s` write the state on every 4th token. The three tokens between leave their update (`k`, `delta` and the decay, 1 KiB a head) behind the state, and the next ones apply it after reading (FINDINGS F48). A state with updates held is not whole, so a prompt cannot be read behind decoded tokens without a reset or a restored state. No path does that, and `forward` refuses it. The live state of a slot grows by 5%.

**Same output.** Every element goes through the same operations in the same order. A unit test compares both kernels with `deltanet` over 12 tokens, outputs and state. The nine-prompt accuracy sets give the output hashes from before the change: the bf16 2B (RTX 3050) and 4B (RTX 3060), the 2B Q4_K_M with one slot and with more (RTX 3060), and the Q8_0 files (0.8B and 4B on both cards, 2B on the RTX 3050). So do the 21 hashes of the bf16 0.8B's feature checks on both cards.

**Decode** (`batch-test`, total tok/s by requests, in brackets the share of as many times one request; every model gains, not only Q8_0):

| model, card, tokens of context | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| 0.8B, RTX 3060, 128 | 195.4 | 378.2 (97%) | 704.2 (90%) | 1,236.6 (79%) |
| 0.8B, RTX 3060, 1,024 | 194.5 | 377.1 (97%) | 688.1 (88%) | 1,185.2 (76%) |
| 0.8B, RTX 3050, 128 | 127.8 | 248.9 (97%) | 472.1 (92%) | 832.1 (81%) |
| 0.8B, RTX 3050, 1,024 | 127.5 | 247.1 (97%) | 461.6 (91%) | 795.9 (78%) |
| 0.8B Q8_0, RTX 3060, 128 | 321.5 | 618.1 (96%) | 1,134.8 (88%) | 1,977.6 (77%) |
| 0.8B Q8_0, RTX 3060, 1,024 | 318.2 | 614.6 (97%) | 1,093.6 (86%) | 1,857.1 (73%) |
| 0.8B Q8_0, RTX 3050, 128 | 220.0 | 423.1 (96%) | 788.6 (90%) | 1,379.7 (78%) |
| 0.8B Q8_0, RTX 3050, 1,024 | 218.0 | 417.9 (96%) | 759.4 (87%) | 1,284.3 (74%) |
| 2B, RTX 3060, 128 | 84.9 | 166.9 (98%) | 320.1 (94%) | 583.8 (86%) |
| 2B, RTX 3060, 1,024 | 84.6 | 166.6 (98%) | 316.8 (94%) | 572.2 (85%) |
| 2B, RTX 3050, 128 | 54.2 | 106.8 (99%) | 208.1 (96%) | 388.8 (90%) |
| 2B, RTX 3050, 1,024 | 54.1 | 106.5 (98%) | 206.3 (95%) | 381.0 (88%) |
| 2B Q8_0, RTX 3060, 128 | 149.4 | 291.9 (98%) | 554.3 (93%) | 1,022.8 (86%) |
| 2B Q8_0, RTX 3060, 1,024 | 148.7 | 291.2 (98%) | 544.6 (92%) | 989.0 (83%) |
| 2B Q8_0, RTX 3050, 128 | 97.6 | 191.4 (98%) | 369.3 (95%) | 687.2 (88%) |
| 2B Q8_0, RTX 3050, 1,024 | 97.2 | 190.3 (98%) | 362.7 (93%) | 662.4 (85%) |
| 2B Q4_K_M, RTX 3060, 128 | 205.6 | 399.2 (97%) | 753.5 (92%) | 1,330.5 (81%) |
| 2B Q4_K_M, RTX 3060, 1,024 | 203.5 | 397.0 (98%) | 734.1 (90%) | 1,274.4 (78%) |
| 2B Q4_K_M, RTX 3050, 128 | 138.7 | 269.1 (97%) | 512.1 (92%) | 927.1 (84%) |
| 2B Q4_K_M, RTX 3050, 1,024 | 137.9 | 266.6 (97%) | 498.9 (90%) | 881.5 (80%) |
| 4B, RTX 3060, 128 | 38.8 | 76.2 (98%) | 147.7 (95%) | not measured |
| 4B, RTX 3060, 1,024 | 38.7 | 75.6 (98%) | 145.8 (94%) | not measured |
| 4B Q8_0, RTX 3060, 128 | 68.8 | 133.8 (97%) | 255.0 (93%) | 463.5 (84%) |
| 4B Q8_0, RTX 3060, 1,024 | 68.5 | 132.2 (96%) | 249.2 (91%) | 445.1 (81%) |
| 4B Q8_0, RTX 3050, 128 | 44.6 | 87.1 (98%) | 166.5 (93%) | does not fit |
| 4B Q8_0, RTX 3050, 1,024 | 44.3 | 86.1 (97%) | 162.7 (92%) | does not fit |

Before, the shares were 73% and 69% for the 0.8B Q8_0 on the RTX 3050, 78% and 75% (RTX 3050) and 76% and 73% (RTX 3060) for the bf16 0.8B, 88% and 86% (RTX 3050) and 85% and 83% (RTX 3060) for the bf16 2B, 94% and 93% for the 4B with four requests, 79% and 77% (RTX 3050) and 78% and 76% (RTX 3060) for the Q4_K_M file, and 85% and 83% for the 2B Q8_0 on the RTX 3050. One request on a Q8_0 file decodes 1 to 3% faster. With one slot the bf16 models decode 0.1 to 1.6% faster at every length from 64 to 262,016 tokens on both cards, and prefill is within 1%, but for one row that is 2.1% faster.

**Verdict.** Keep.

## 2026-12-26 Q8_0 GGUF files: 0.8B, 2B and 4B (#108)

The files are Unsloth's. The 4B's was made here from the Hugging Face weights instead of downloaded, and has the SHA-256 of the published file. llama.cpp runs the same files with flash attention. Its numbers are the best of eight processes per card at ubatch 512 and 2,048, by the mean of a process or, at 64 and 512 tokens, the median of 40 samples if that is higher. Ferrix's are the mean of two runs.

| | 0.8B, RTX 3060 | 0.8B, RTX 3050 | 2B, RTX 3060 | 2B, RTX 3050 | 4B, RTX 3060 | 4B, RTX 3050 |
|---|---|---|---|---|---|---|
| Prefill, 64 tokens | 9,530 (+24%) | 7,088 (+23%) | 5,458 (+21%) | 4,037 (+21%) | 2,658 (+22%) | 1,950 (+29%) |
| Prefill, 512 tokens | 17,465 (+27%) | 12,673 (+46%) | 8,663 (+5%) | 6,506 (+10%) | 3,656 (+1%) | 2,717 (+6%) |
| Prefill, 4,096 tokens | 18,629 (+33%) | 13,752 (+33%) | 9,482 (+14%) | 7,003 (+14%) | 3,674 (+2%) | 2,786 (+4%) |
| Decode | 322.7 (+22%) | 219.9 (+15%) | 149.4 (+7%) | 97.6 (+6%) | 69.0 (+5%) | 44.6 (+4%) |

At 512 tokens llama.cpp has a fast state that one process in eight met on the RTX 3060 (0.8B: 13,751 tok/s, the others 10,537 to 11,225; 4B: 3,629, the others 3,023 to 3,396). The table compares with the fast one.

**Decode.** `to_planes` stores the bytes in the order in which the tensor cores take them, as weight + 128. Read as an fp16 such a byte is a subnormal number, exact, so it goes from the load into the `mma` with nothing taken apart. The scales are applied to the fp32 sums of 32 columns, and 128 times the sum of x is taken off again. One `mma` takes eight requests, so the same kernel runs for one to eight and a request has the same bits with any `--slots`. In a probe it reads at 95 to 100% of the speed of a plain read.

**Prefill.** The quantized tiles have a Q8_0 form. The weights are unpacked two at a time inside fp16 (FINDINGS F49): the first form, through fp32, was about 5% slower per tile and left the 4B at 3,512 and 3,546 tok/s on the RTX 3060, behind llama.cpp. The bits are those of the fp16 tiles on the unpacked weights.

**The 4B.** The GGUF converter stores its 32 DeltaNet value heads in another order than Hugging Face. The loader puts them back (`head_order`). A type whose blocks span two heads is refused by name.

**Accuracy.** Mean logit error of the last token against the exact fp32 result of the same file, nine prompts:

| | prefill kernels | decode kernels | llama.cpp |
|---|---|---|---|
| 0.8B | 0.00212 | 0.00152 | 0.0277 |
| 2B | 0.00163 | 0.00159 | 0.0266 |
| 4B | 0.00120 | 0.00093 | 0.0187 |

The first token is right on nine of nine prompts for each. The 0.8B is above the 0.0017 that #108 names, which is the 2B's error in Q4_K_M: the bf16 0.8B has 0.0023 against its own exact result, so the model and not the format sets it.

**Memory at a short context.** 0.8B 1.3 GiB, 2B 2.5 GiB, 4B 5.2 GiB. The 4B runs on the 8 GB RTX 3050, with room for five slots of 8,192 tokens.

**First launch.** Tuning takes 17, 31 and 30 s on the RTX 3060 and 23, 42 and 40 s on the RTX 3050 (0.8B, 2B, 4B); later launches load in 1 to 5 s.

**Same output for each request.** `batch-test` at 2, 4, 8 and 9 slots (the 4B on the RTX 3050: 2, 4 and 5): 0 differing fp32 logit words. The chat cache, server and tool checks pass on all three files, and `storm` on the 0.8B and the 2B: 76 of 76 replies are those the same requests get alone.

**Verdict.** Keep.

## 2026-12-26 Two cards run one model (#5, #6, #53)

One process uses the RTX 3060 and the RTX 3050 together. The cards have no peer access, so everything crosses the memory of the host.

**Prompts by layers.** The first layers are on one card and the rest on the other. The residual crosses as fp32 after the first part. The first card reads call i + 1 while the second reads call i, and `plan_pair` cuts the prompt so that the second card is done first.

**Answers by rows.** Each card has a share of the rows of every matrix, by the speed of its memory, with K whole, so every sum is made on one card in the same order as before. After a matrix both cards launch `trade`: the kernel writes its part to host memory, spins on the other card's part and checks it (FINDINGS F50). There are four exchanges per layer, 12 us each for the 0.8B and 14 us for the 4B.

**Both.** One pair of engines reads the prompts by layers and another writes the answers by rows (FINDINGS F51). A card's own layers are in its memory once; the decode engine borrows them. The states and the new KV entries are handed over between the last prompt call and the second token, with a sum on both sides.

**The choice at load.** `plans` estimates the context and the time of a 1,024-token prompt with a 256-token answer for every cut. It takes the fastest layout that holds at least the context of the better card alone, or `--ctx`. If one card and two are estimated within 20%, `trial` times both once and keeps the result beside the tuning tables: here the 0.8B, its Q8_0 file and the 2B's Q4_K_M file. The Q8_0 file of the 0.8B then stays on one card.

| RTX 3060 alone / with the RTX 3050 | 0.8B | 2B | 4B |
|---|---|---|---|
| First token, 64 tokens | 8.4 / 10.5 ms | 16.3 / 20.4 ms | 34.0 / 41.4 ms |
| First token, 512 tokens | 31.1 / 32.5 ms | 64.2 / 61.4 ms | 149.2 / 139.8 ms |
| First token, 2,048 tokens | 111.1 / 94.5 ms | 226.3 / 176.0 ms | 573.1 / 439.8 ms |
| First token, 4,096 tokens | 221.5 / 171.7 ms | 450.7 / 325.2 ms | 1,153.8 / 853.6 ms |
| First token, 16,384 tokens | 992.2 / 679.8 ms | 1,880.7 / 1,249.9 ms | 4,929.3 / 3,437.6 ms |
| Decode at 512 tokens | 196.0 / 220.3 tok/s | 84.9 / 113.5 tok/s | 38.8 / 55.1 tok/s |
| Decode at 16,384 tokens | 174.4 / 197.9 tok/s | 80.6 / 107.6 tok/s | 36.5 / 51.5 tok/s |
| 2 requests at once | 378 / 421 tok/s | 167 / 219 tok/s | 76 / 107 tok/s |
| 4 requests at once | 703 / 782 tok/s | 320 / 419 tok/s | 148 / 203 tok/s |
| 8 requests at once | 1,235 / 1,332 tok/s | 582 / 749 tok/s | does not fit |

| RTX 3060 alone / with the RTX 3050 | 2B Q4_K_M | 4B Q8_0 |
|---|---|---|
| First token, 64 tokens | 13.3 / 15.5 ms | 24.7 / 28.6 ms |
| First token, 512 tokens | 68.1 / 58.4 ms | 141.8 / 121.0 ms |
| First token, 2,048 tokens | 247.1 / 187.0 ms | 551.6 / 426.8 ms |
| First token, 4,096 tokens | 483.9 / 351.2 ms | 1,112.0 / 824.8 ms |
| First token, 16,384 tokens | 2,020.1 / 1,406.7 ms | 4,791.1 / 3,349.1 ms |
| Decode at 512 tokens | 206.3 / 216.7 tok/s | 68.8 / 89.0 tok/s |
| Decode at 16,384 tokens | 182.2 / 195.8 tok/s | 61.9 / 80.2 tok/s |
| 2 requests at once | 399 / 413 tok/s | 134 / 170 tok/s |
| 4 requests at once | 751 / 744 tok/s | 254 / 313 tok/s |
| 8 requests at once | 1,327 / 1,254 tok/s | 461 / 544 tok/s |

**Slower on two cards.** A prompt of 64 tokens starts 2 ms (0.8B) to 7 ms (4B) later, because the states must cross before the answer goes on, and a prompt of 512 tokens of the 0.8B 1.4 ms later. Eight requests at once on the Q4_K_M file write 5.5% fewer tokens per second in total: a step of eight reads the same weights once but trades eight times as much. After a prompt of 30,053 tokens of the 4B the first 23 tokens take 28 ms each on average instead of about 20, because its KV entries cross before the second one.

**Same output.** `pair-test` compares every fp32 logit word of 348 decoded steps with the first card alone, one by one and in slots, with prompts of 1 to 2,049 tokens: 0 differ for every model above, and for the 0.8B also with the RTX 3050 as the first card. A bit flipped on the way is found and put right. When one card stays away the request ends with an error, and the next one runs.

**Context.** The 4B gets 97,246 tokens by default (95,838 on the RTX 3060 alone), and with `--ctx` its full 262,144. A fact planted in a prompt of 240,053 tokens is found; that prompt takes 122 s. With that context the model is cut by layers only, and answers come more slowly: 16.5 tok/s at that depth.

**Serving, 0.8B.** Eight requests at once reach 76% of eight times one (79% on the RTX 3060 alone, whose single request is slower). All 76 replies of `storm` are those the same requests get alone. A prompt of 30,000 tokens beside three answers takes 8.24 s, against 7.55 s on the RTX 3060 alone, while the answers get 123 instead of 118 tokens per second each: in the 50 ms turns that such a prompt gets, the second card waits for the first one's call each time.

**One card.** The logit errors of the 0.8B (six lengths), 2B, 4B and 2B Q4_K_M are those of `main` to the last digit, on both cards (the 4B on the RTX 3060, the only one that holds it). Back to back with `main` on the RTX 3060 (`bench` at 128, 512, 1,024 and 4,096 tokens, two runs each), prefill and decode are within 0.5% either way.

**Verdict.** Keep.

## 2026-12-26 Qwen3.5-35B-A3B, a model with experts that does not fit the card (#109, first step)

The UD-Q4_K_XL GGUF file, 20.7 GiB: 40 layers with 256 experts each, 8 per token. The experts (Q4_K, Q5_K and one layer of Q6_K, 18.2 GiB) stay in RAM. The router, the shared expert and the mixers (Q8_0) run on the card.

**One token.** The router's kernel posts its choice and the hidden row to page-locked memory. A team of one thread per core of one socket runs the 8 experts and writes 8 rows back, and a kernel that spins on the answer adds them up. Nothing on the host launches between layers, so the whole token is one CUDA graph, as for the other models. Without experts to run, the hand-over takes 8 us per layer.

**The same bits on the CPU.** A row is summed in 32 lanes and then in the tree of `warp_sum`, with the same fused multiply-adds; silu comes from a table that the card computed. `expert_rows` compares AVX2 with plain code bit for bit, and a probe found 0 different values in 409,600 between CPU and card.

**Accuracy**, nine suite prompts against the exact result of the file (Hugging Face fp32, unpacked weights):

| | mean logit error | mean KL, 288 positions | same top token |
|---|---|---|---|
| Ferrix | 0.034 | 0.0027 | 287 of 288 |
| Hugging Face bf16 | 0.060 | 0.0060 | 285 of 288 |
| llama.cpp (experts on the CPU) | 0.068 | not measured | not measured |

Near ties between the 8th and the 9th expert make this error, not the arithmetic (FINDINGS F52): with Ferrix's choice of experts, Hugging Face's fp32 model is 0.0010 and 0.0006 away on two prompts.

**Speed**, 12 cores of a Xeon E5-2650 v4:

| | RTX 3060 | RTX 3050 |
|---|---|---|
| Decode, all experts on the CPU | 23.5 tok/s | 20.2 tok/s |
| llama.cpp, its best placement (corrected on 2026-12-27, see below) | 42.9 tok/s | 31.6 tok/s |

Prompts go through token by token for now, at about the speed of decode; llama.cpp reads 139, 550 and 1,256 tokens per second at 64, 512 and 4,096 tokens on the RTX 3060. The next steps of #109 bring experts to the card and prompts in calls.

**Other models.** The attention kernels take 4 or 8 query heads per KV head now. The bits of the other models are unchanged.

**Verdict.** Keep.

## 2026-12-26 The busiest experts on the card (#109, second step)

The memory that the model leaves free holds copies of experts: 115 of the 256 of each layer on the RTX 3060 and 59 on the RTX 3050, next to 32,768 tokens of context. The router's kernel looks up which of its 8 experts are there. Those run on the card while the CPU team runs the others.

**Swapping.** The use of an expert counts one per token that picks it, and halves every 128 tokens. An expert that a token misses takes the place of the least used one if its count is 1.5 times higher and a bit more. On a trace of 8 texts of 1,024 tokens, recorded from this model, a fixed set of 118 places holds 67% of the picks and this rule 88%. A shorter memory of 32 tokens gives 89%, with 16 copies per token instead of 6.

**No waiting for a copy.** The token that misses an expert gets it from the CPU, and the copy goes on beside it on a stream of its own. A place is overwritten only when the card has posted two more layers, so no kernel can still read it. Each copy is summed up on the card and compared with the sum of its source.

**Speed**, one answer of 160 tokens from empty places (`expert-test`), 12 cores of a Xeon E5-2650 v4:

| | RTX 3060 | RTX 3050 |
|---|---|---|
| No expert on the card | 22.3 tok/s | 23.3 tok/s |
| 37 places per layer | 43.1 tok/s | 38.9 tok/s |
| All that fit | 68.5 tok/s | 45.0 tok/s |
| Picks on the card, all that fit | 87.7% | 71.2% |
| Copies per token, all that fit | 20.8 | 12.4 |

llama.cpp, whose placement is fixed, gives 42.9 on the RTX 3060 and 31.6 on the RTX 3050. The CPU part moves by up to 20% from one launch to the next: 97 to 116 us per expert, by where the system puts the 18 GiB in RAM.

**Accuracy.** 0 of 160 tokens have other logits with 0, 37 and all places, on both cards. So the errors are those of the first step.

**Verdict.** Keep. Prompts are still read token by token; that is the next step.

## 2026-12-26 Prompts in calls with experts (#109, third step)

A call of up to 2,048 tokens (1,024 on the RTX 3050, whose memory is smaller) groups its tokens by expert, and each expert runs once for all of its tokens.

**Who runs an expert.** Those on the card run there. Of the others, the most used ones move into places of the card and stay. The rest are guests: they are copied to one of 32 places kept for them, run, and are overwritten. Copies go on while the card runs other experts. The CPU team takes the guests with the fewest tokens, as long as its part is over before the copies are: at load a copy is timed, and the team's time per row is a running mean.

**The same bits.** A row of a prompt call has the bits that a decode step gives it: 0 of 75 random rows differ, for both layers tested, and four cuts of a prompt of 600 tokens give the same logits, with no expert on the card and with all that fit, on both cards.

**Accuracy.** The mean logit error on the nine prompts is 0.0348 with prompt calls; token by token it was 0.0337. Hugging Face's fp32 model is 0.0315 to 0.0383 away from itself when its embeddings get a noise of 0.001, by the noise, so the difference is luck in near ties between experts (FINDINGS F52). Four prompts got better and five worse; one of them went from 0.045 to 0.072 and makes the whole difference. A small part is real: the prompt kernels round a little more than those for one token, 0.00052 to 0.00058 after the first layer instead of 0.00044 to 0.00047, as with the other models. With the choice of experts held equal, prompt calls are 0.0009, 0.0009, 0.0009 and 0.0010 away from the exact result on the four prompts tested, and single tokens 0.0010 and 0.0006 on two of them.

**The kernels.** One tile is an expert and up to 8 of its tokens, so 8 tokens share a read of the weights. Unrolled they were too long for the instruction caches (FINDINGS F55).

**After a load** the engine reads the first 1,024 tokens of the vocabulary, which are short pieces that every text has. So the first prompt already finds experts on the card.

**Speed**, tokens per second for a prompt of a text that goes on (`expert-test`, this file as the text), 12 cores of a Xeon E5-2650 v4:

| | 64 tokens | 512 | 4,096 |
|---|---|---|---|
| RTX 3060, first prompt after a load | 249 | 757 | 1,301 |
| RTX 3060, the text goes on | 339 to 472 | 897 to 930 | 1,331 to 1,349 |
| RTX 3060, no expert on the card | 83 | 466 | 1,119 |
| llama.cpp on the RTX 3060, its best placement (corrected on 2026-12-27, see below) | 139 | 550 | 1,256 |
| RTX 3050, first prompt after a load | 159 | 388 | 550 |
| RTX 3050, the text goes on | 187 to 273 | 413 to 434 | 567 to 569 |
| RTX 3050, no expert on the card | 75 | 282 | 511 |
| llama.cpp on the RTX 3050, its best placement | 65 | 257 | 622 |

**Verdict.** Keep.

## 2026-12-27 Several requests at once with experts (#109, fourth step)

A decode step posts the choices of up to 8 requests in one post: 64 experts and 8 hidden rows. The CPU team runs those that are not on the card, each for its request, and the card runs the others. With more than 8 slots the requests run in groups of 8, as with the other models.

**The same bits.** 320 steps of fp32 logits each with 2, 4, 8 and 9 slots, some of them beside a prompt that is still being read: 0 words differ from those of a request that runs alone. The same for 12 prompts with the same first 3,000 tokens, on both cards.

**Speed**, decode tokens per second of all requests together (`batch-test`, 9 slots of 8,192 tokens, 56 places per layer on the RTX 3060 and 3 on the RTX 3050):

| requests | 1 | 2 | 4 | 8 | share of 8 times one |
|---|---|---|---|---|---|
| RTX 3060, 128 tokens of context | 46.0 | 65.9 | 78.7 | 90.2 | 24% |
| RTX 3060, 1,024 tokens | 49.0 | 63.7 | 69.4 | 74.0 | 19% |
| RTX 3050, 128 tokens | 25.6 | 30.9 | 34.1 | 36.1 | 18% |
| RTX 3050, 1,024 tokens | 25.7 | 30.4 | 32.6 | 34.1 | 17% |

**Why it scales so little.** Requests with different texts pick different experts: 64 picks are 53 different ones per layer. An expert on the CPU costs a read of 1.8 MB from RAM for one hidden row, so eight requests need nearly eight times the RAM traffic, and the RAM of the test machine gives 34 GB/s. On the card the same holds for the video memory. With other models a step reads the weights once for all requests. The goal of 70% does not hold for this model; issue #113 collects what can be done.

**A long prompt beside answers** (`storm`). Between two steps of the answers a prompt gets a call of at most 50 ms. With experts on the CPU no call is that short, so it gets the shortest, 64 tokens. That call costs much of what a long one does (0.77 s with no expert on the card, where 512 tokens take 1.1 s), so a prompt beside answers is read slowly. Tried: the longest call that takes at most twice as long as the shortest. Both ways on the same test, 8 slots of 8,192 tokens:

| | RTX 3060, shortest call | up to twice as long | RTX 3050, shortest call | up to twice as long |
|---|---|---|---|---|
| 32 clients, 3 requests each: replies equal to those alone | 76 of 76 (20 left early) | the same | the same | the same |
| time for all of them | 110 s | 112 s | 224 s | 208 s |
| 7,000 tokens beside three answers | 65 s | 42 s | 172 s | 79 s |
| the same prompt alone | 5.1 s | 5.2 s | 11.5 s | 11.5 s |
| speed that the answers keep at least | 62% | 56% | 65% | 62% |
| longest pause of an answer | 0.27 s | 0.62 s | 0.59 s | 1.04 s |

The shortest call stays: a long prompt must not hold up the answers. The other way is in issue #113. The best would be to run steps of the answers between the layers of a long call.

**Verdict.** Keep, with these numbers in the README.

## 2026-12-27 Experts on a second card (#109, fifth step)

The second card holds experts only, those that the first card has no room for: 101 of each layer on the RTX 3050 next to 109 on the RTX 3060. Attention, router and the rest stay on the first card. For each layer a kernel on the second card waits for the post of the first one, runs the chosen experts that it has, and writes their rows to page-locked memory, as the CPU team does. The first card adds everything in the usual order. The launches of a whole step are one CUDA graph on each card.

**The same bits.** 0 of 160 tokens, 0 of 75 rows and 0 logits of four cuts of a prompt differ, with 0, 37 and 210 places. The logits of the nine accuracy prompts are those of one card.

**Speed**, RTX 3060 alone and with the RTX 3050 beside it, 12 cores of a Xeon E5-2650 v4:

| | RTX 3060 | both cards |
|---|---|---|
| Places for the 256 experts of a layer | 109 | 210 |
| Picks that a card runs | 87.6% | 93.5% |
| Decode, one answer of 160 tokens | 70.5 tok/s | 77.4 tok/s |
| Prompt of 64, 512 and 4,096 tokens, first after a load | 262, 748 and 1,308 tok/s | 274, 773 and 1,313 tok/s |
| 1, 2, 4, 8 requests together, 9 slots, 128 tokens of context | 46.2, 65.9, 78.9, 90.4 tok/s | 75.0, 123.9, 177.2, 228.6 tok/s |
| the same at 1,024 tokens | 49.1, 63.8, 69.5, 74.1 tok/s | 78.3, 121.7, 169.3, 215.5 tok/s |

Eight requests gain most, because the picks that no card has are what holds them up: with 9 slots 56 places are left on the RTX 3060, and the RTX 3050 adds 101.

**A card that stops** does not block the other one: each wait ends after some seconds, the request ends with an error, and the next one is right again. `expert-test` leaves the second card out of a step to check it.

**Verdict.** Keep. Prompts do not use the second card yet; they copy its experts to the first one as they need them.

## 2026-12-27 Correction: llama.cpp is faster on the 35B than we wrote (#109)

The logs of 2026-12-26, the README and the pull requests #122, #123 and #125 gave llama.cpp 23.0 tokens per second for decode and 80, 344 and 894 for prompts. These numbers are too low. llama.cpp maps the model file and reads it from the page cache. With nothing changed but the file's pages dropped from the cache before the run, the same placement decodes at 42.6 instead of 23.0. The most likely reason: the test machine has two CPUs, each with its own RAM, and an earlier program had left the pages on the side of the other CPU, so each expert came over the link between them. We did not look at where the pages were. Ferrix copies the experts into memory of its own and is not affected.

Measured again: the file's pages leave the cache before each run, and llama.cpp also runs with `-lm none`, which reads the file into its own memory. Both cards, `-ncmoe` from 22 to 25 and from 29 to 34, `-ub` 512 and 2,048, flash attention, 12 threads. The best of all of them for each column:

| tokens per second | decode | prompt of 64 tokens | 512 | 4,096 |
|---|---|---|---|---|
| RTX 3060, llama.cpp | 42.9 | 139 | 550 | 1,256 |
| RTX 3060, Ferrix | 70.5 | 262 | 748 | 1,308 |
| RTX 3050, llama.cpp | 31.6 | 65 | 257 | 622 |
| RTX 3050, Ferrix | 46.5 | 163 | 392 | 546 |

Ferrix's prompts are the first ones after a load. No single placement of llama.cpp gives its whole row: 4,096 tokens need `-ub 2048`, which leaves room for fewer layers on the card.

**Where Ferrix is behind.** At 4,096 tokens on the RTX 3050, by 12%. The goal of #109, to be at least as fast at every length, holds for the RTX 3060 only. The work goes on in #129.

**Several requests**, llama.cpp's `llama-batched-bench` on the RTX 3060, prompts and answers of 128 tokens, `-ncmoe 23 -lm none`: 35.0, 49.8, 63.7 and 70.4 tokens per second for 1, 2, 4 and 8 requests in total. That is 25% of eight times one, as in Ferrix (46.2, 65.9, 78.9 and 90.4, or 24%).

Runner v87 drops the pages before each run of this benchmark. FINDINGS F56.

## 2026-12-27 Experts on the SSD (#119)

`--expert-ram N` gives the experts N GiB of RAM; without it they take all that they need, or what is free less 2 GiB. Every layer gets the same number of frames for its experts. One that is wanted and not there is read from the model file, past the page cache, which would keep a second copy in the RAM that is short.

**Which expert leaves RAM.** One that has a place on a card first, then the least used one. An expert that loses its place on a card is copied back to RAM. On the trace of 8 texts, with 109 places on the card and 8 GiB of RAM, a token needs 29 reads if use alone decides, 5.5 if experts on the card go first, and 2.6 with the copy back.

**Reads.** 12 threads read a quarter of a matrix each and sort its bytes. The SSD needs 0.68 ms for an expert in 3 pieces and 0.45 ms in 9.

**Nobody waits for the card.** The card waits for the CPU team, so the team must never wait for a copy from the card: the first version did, and stopped for ever with 4 GiB. An expert that is on its way back from the card is read from the file instead if a token wants it.

**Speed** on the RTX 3060 (`expert-test`), 12 cores of a Xeon E5-2650 v4, Samsung 970 EVO:

| RAM for experts | all | 12 GiB | 8 GiB | 4 GiB |
|---|---|---|---|---|
| Decode, 160 tokens from empty places | 70.5 | 50.6 | 31.5 | 27.5 |
| Decode, the next 160 tokens | 75.1 | 73.3 | 69.1 | 52.2 |
| Reads per token in these | 0 | 0.3 | 1.1 | 6.0 |
| Prompt of 64 tokens, the text goes on | 480 | 270 | 224 | 168 |
| 512 tokens | 928 | 833 | 676 | 286 |
| 4,096 tokens | 1,332 | 1,329 | 1,286 | 783 |

On the RTX 3050 with 8 GiB: 25.5 tokens per second from empty places and 40.0 in the next 160 tokens, with 5.3 reads per token (46.5 from empty places with all experts in RAM). With both cards and 8 GiB the next 160 tokens run at 83.7, without a read.

llama.cpp with the file mapped, 23 layers of experts on the CPU, and 10 GiB for the whole process: 40.9 tokens per second for decode, and 34, 175 and 245 for prompts of 64, 512 and 4,096 tokens (without a limit 42.6, 89, 382 and 371 with the same placement and a mapped file). So while the card is still empty llama.cpp is faster than Ferrix with 8 GiB, and once it has filled Ferrix is.

**The same bits** with every budget, and the logits of the nine accuracy prompts with 8 GiB are those with all experts in RAM.

**Guessing experts (#118), tried and left out.** The router of the layer two ahead, applied to the current hidden state, names 41% of the missing experts on a trace, with 2.6 wrong ones per right one. Its best 8 went to the CPU with each choice, and those that were neither on a card nor in RAM were read when nothing else was. Same bits, but it pays only while the card fills up:

| tokens per second, off and on | from empty places | the next 160 tokens |
|---|---|---|
| RTX 3060, 4 GiB | 27.7, 29.3 | 52.0, 49.5 |
| RTX 3060, 8 GiB | 31.2, 32.6 | 68.9, 65.6 |
| RTX 3050, 8 GiB | 25.4, 26.8 | 40.0, 38.4 |

Later few experts are missing, and the wrong guesses (16 instead of 6 reads per token with 4 GiB) take cores and RAM bandwidth from the CPU team.

**Several requests** with 8 GiB (`storm`, 8 slots, 32 clients): all 76 replies equal to those alone, in 152 s (110 s with all experts in RAM). A prompt of 7,000 tokens beside three answers takes 122 s (65 s), and the answers keep 62% of their speed.

**Verdict.** Keep. Without `--expert-ram` nothing changes on a machine that has the RAM.

## 2026-12-27 The experts of a prompt on tensor cores (#109, #129)

A flame graph of a prompt of 4,096 tokens on the RTX 3060 showed the experts at 2,109 of 3,153 ms. They ran on the fp32 cores, at 4.4 TFLOP/s for gate and up and 2.9 for down, and the tensor cores had nothing to do in that time.

**Why not in fp16.** A row of an expert must have the same bits in a prompt call, in a decode step and on the CPU, because the place of an expert changes from token to token. How tensor cores add fp16 products is not specified (the PTX manual leaves order and rounding of `mma` with f16 open), so no other kernel and no CPU can repeat it. Their 8-bit integer products are exact (FINDINGS F57).

**The arithmetic.** A matrix has a scale and a min for each 32 columns. The 32 values of x there become 16-bit integers X times one power of two. Then the sum of q X over the 32 columns is an exact integer. The tensor cores compute it in two parts, from the low and the high byte of X; the CPU does it with 16-bit integers. Only what is left, 16 products per 256 columns and the sum of the blocks, is fp32 in a fixed order. The same arithmetic now runs in prompts, in decode steps and on the CPU, so nothing had to be given up: 0 of 75 random rows differ between the three, for both layers tested, four cuts of a prompt of 600 tokens give the same logits, and 160 tokens have the same logits with 0, 37 and all places, on both cards.

**The kernels**, 16,384 rows of 24 experts in 2,170 tiles, against the old ones, each with the bits of a plain C++ version of the arithmetic:

| | gate and up, Q4_K | down, Q5_K |
|---|---|---|
| RTX 3060, before and after | 16.7 and 4.1 ms (4.1x) | 11.7 to 13.0 and 1.9 ms (6x) |
| RTX 3050 | 22.8 and 6.8 ms (3.4x) | 17.6 and 2.9 ms (6x) |

Leaving out one part of the work at a time (the fp32 rest, the reads of x, the reads of the weights, unpacking them) saves at most 40%, so no single part holds them up any more. Down has tiles of 16 tokens instead of 8. In a decode step a tile has one token, and 7 of the 8 columns of an instruction are empty, but down still takes half the time (43 to 22 us for 8 experts on the RTX 3060) and gate and up the same.

**Speed**, tokens per second (`expert-test`), 12 cores of a Xeon E5-2650 v4:

| before and after | 64 tokens | 512 | 4,096 |
|---|---|---|---|
| RTX 3060, first prompt after a load | 264, 283 | 762, 906 | 1,306, 1,989 |
| RTX 3060, the text goes on | 342 to 480, 387 to 588 | 900 to 933, 1,143 to 1,180 | 1,332 to 1,342, 2,087 to 2,119 |
| RTX 3060, no expert on the card | 83, 83 | 467, 465 | 1,118, 1,487 |
| RTX 3050, first prompt after a load | 163, 198 | 392, 408 | 546, 579 |
| RTX 3050, the text goes on | 193 to 288, 233 to 340 | 423 to 446, 452 to 475 | 561 to 564, 595 to 603 |
| RTX 3050, no expert on the card | 75, 74 | 281, 284 | 507, 534 |

| decode, before and after | RTX 3060 | RTX 3050 |
|---|---|---|
| 160 tokens from empty places | 70.5, 78.3 | 46.5, 52.0 |
| No expert on the card | 28.2, 36.3 | 25.8, 32.1 |
| Both cards, 210 places | 77.3, 84.2 | |
| CPU team, us per expert | 94, 65 | 88, 62 |

The rows with no expert on the card are a test, where every expert is copied. At 64 and 512 tokens the copies set the pace there, so they stay level (repeats of one build differ by as much).

**The CPU team** gained as much as the card. Its time per expert was thought to be the speed of the RAM. It was not: counters of the memory controllers showed 18 to 21 GB/s while it worked, and the machine's RAM gives 38 (two channels of DDR4-2400, FINDINGS F58). About a third of the time was arithmetic, 32 chains of fp32 additions that wait for each other. With every expert on the CPU, one takes 60 us now and took 85 before; for its 1.9 MB that is 32 GB/s instead of 22.

**Accuracy.** The mean logit error on the nine prompts is 0.0300 by the prompt kernels and 0.0335 by the decode kernels; it was 0.0348 and 0.0354. Most of the difference is luck, because near ties between experts make this number (FINDINGS F52). What is not luck: the error after the first layer is the same or lower on each of the nine prompts. Rounding x to 16 bits for 32 columns adds a little (the hidden row of an expert is off by 3.46e-4 instead of 3.38e-4), and one rounding fewer takes more away: `up x` now stays in fp32 until it is multiplied, which gives 2.81e-4. In a build without that last step the exact model got Ferrix's picks: the hidden states of the median token were within 7% of those of the old kernels on three of four prompts, some above and some below, and equal or lower on the fourth (layers 1, 2, 4, 8, 16, 24, 32 and 39); the logits of the last token were off by 0.0010 on average, before by 0.0009.

**With less RAM** (RTX 3060; before and after):

| RAM for experts | 12 GiB | 8 GiB | 4 GiB |
|---|---|---|---|
| Decode, 160 tokens from empty places | 50.6, 53.2 | 31.5, 32.3 | 27.5, 28.9 |
| Decode, the next 160 tokens (all in RAM: 75.1, 82.9) | 73.3, 80.5 | 69.1, 75.4 | 52.2, 54.5 |
| Prompt of 64 tokens, the text goes on | 270, 276 | 224, 226 | 168, 166 |
| 512 tokens | 833, 928 | 676, 713 | 286, 291 |
| 4,096 tokens | 1,329, 1,974 | 1,286, 1,566 | 783, 793 |

With 4 GiB the SSD sets the pace, and prompts stay level. On the RTX 3050 with 8 GiB: 26.5 from empty places (25.5) and 42.2 in the next 160 tokens (40.0).

**Several requests**, decode tokens per second of all together (`batch-test`, 9 slots, 128 tokens of context), 0 differing words of fp32 logits against each request alone:

| requests, before and after | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| RTX 3060 | 46.0, 59.7 | 65.9, 89.6 | 78.7, 113.6 | 90.2, 135.5 |
| RTX 3050 | 25.6, 34.6 | 30.9, 44.5 | 34.1, 51.9 | 36.1, 58.3 |
| both cards | 74.2, 80.5 | 123.6, 132.7 | 176.5, 187.8 | 227.7, 240.9 |

`storm` with 8 slots: all 76 replies equal to those alone, in 83 s on the RTX 3060 (110) and 159 s on the RTX 3050 (224). A prompt of 7,000 tokens beside three answers takes 60 s (65) and 133 s (172), alone 3.3 s (5.1) and 11.0 s (11.5); the answers keep 61% (62) and 62% (65) of a speed that is now higher, and pause for 0.28 s (0.27) and 0.49 s (0.59) at most.

**What sets the pace now.** On the RTX 3060 the kernels of a prompt of 4,096 tokens take 1,229 instead of 2,884 ms, and the prompt 1,950: the rest is waiting for copies of experts. On the RTX 3050 the copies take most of the time (32 GB at 5 GB/s, four calls of 1,024 tokens that each bring nearly the same experts), so halving the kernels' time (4,210 to 2,070 ms) gains only 6%, and llama.cpp stays ahead at that length (622). #129 goes on with the copies.

**Cards without the instruction** (older than Ampere, or run from PTX) compute the same integers on the normal cores. Run that way on the RTX 3060, prompts take the time they took before, and the experts of a decode step 15 to 20% longer. No such card was tested.

**Verdict.** Keep.

## 2026-12-27 Qwen4-35B-A3B with its n-gram table (#120, first batch)

The UD-Q4_K_XL GGUF, two files of 34 GiB together: the experts (20 GiB) and the n-gram table (10.7 GiB) stay in RAM, about 2.1 GiB run on the card. The DeltaNet, the attention, the experts, the slots and the second card are those of Qwen3.5-35B-A3B. New are:

- **Four streams.** The residual is four rows per token. In front of every block a hyper-connection mixes them into the block's input and says how much of its output each stream takes.
- **The n-gram layer.** 16 rows of a table with 160 million rows, picked by a hash of the last two and three tokens, go into the streams in front of layer 1. The CPU looks them up before it launches a call, and they go to the card behind the token ids, so the card never waits for them.
- **Sparse attention.** From 2,052 tokens on, a small key per group of four tokens picks the 512 groups that a token attends to.
- The IQ4_NL type for looked-up rows, the sigmoid gate of the DeltaNet, the tokenizer and the chat template.

**Accuracy** against the exact result of the file (Hugging Face fp32, unpacked weights), nine suite prompts and one of 4,096 tokens:

| | mean logit error, nine prompts | at 4,096 tokens | mean KL, 288 positions | same top token |
|---|---|---|---|---|
| Ferrix | 0.074 | 0.052 | 0.0037 | 285 of 288 |
| Hugging Face bf16 | 0.119 | 0.090 | 0.0118 | 283 of 288 |
| llama.cpp (experts on the CPU) | 0.119 | not measured | not measured | not measured |

The reference is new, so there is no earlier number to compare with. The bits are the same on both cards.

The error is higher than that of Qwen3.5-35B-A3B (0.030), and nearly all of it is picks of experts that tip over (FINDINGS F52). Hugging Face's fp32 model with the picks that Ferrix made is 0.0011 and 0.0014 away from Ferrix on two prompts (22 and 148 tokens), and 0.0005 to 0.0013 after every layer on the first. On these two prompts 26 and 19% of the picks differ from those of the free fp32 model: the 8th and the 9th expert are closer here (median gap 0.02 to 0.03), and four streams carry a difference on.

**The sparse attention** needed the same method. On the prompt of 4,096 tokens the plain logit error is 0.052, and 0.073 if every token attends to every key, with the same 32 answer tokens: that check can hardly fail. With the picks held equal it can: Ferrix is 0.0023 away from the exact result, and 0.0183 with every key.

**Speed**, 12 cores of a Xeon E5-2650 v4, tokens per second. llama.cpp keeps the table in RAM too, and its rows are the best number of layers with experts on the CPU:

| | 64 tokens | 512 | 4,096 | decode |
|---|---|---|---|---|
| RTX 3060: Ferrix | 204 | 783 | 1,669 | 60.5 |
| RTX 3060: llama.cpp | 91 | 404 | 938 | 36.4 |
| RTX 3050: Ferrix | 145 | 352 | 765 | 40.4 |
| RTX 3050: llama.cpp | 52 | 250 | 591 | 27.2 |

Prompts are the first ones after a load, decode is 160 tokens from empty places (`expert-test`). llama.cpp has 25 layers of experts on the CPU on the RTX 3060 and 32 on the RTX 3050, and 28 and 36 for 4,096 tokens, where a ubatch of 2,048 is faster.

Three things were wrong on the way to these numbers:

| RTX 3060 | first version | experts near their CPUs | calls of 2,048 tokens |
|---|---|---|---|
| CPU team, us per expert | 164 | 66 | 66 |
| Decode | 51.6 | 60.7 | 60.5 |
| Prompt of 64 tokens | 118 | 202 | 204 |
| 512 tokens | 413 | 791 | 783 |
| 4,096 tokens | 838 | 1,305 | 1,669 |

- Linux kept the pages of the model file and moved up to 6 GiB of the experts to the swap space.
- 9 of 20 GiB of the experts came from the RAM of the other socket (FINDINGS F60).
- Calls had 1,024 tokens, because longer ones were allowed only if the model's full context fits next to their buffers, which half a million tokens never do. Now the default context counts.

**Two cards**, the RTX 3050 beside the RTX 3060: 182 of 256 experts per layer are on a card instead of 90, and 95% of the picks (89% alone). Decode runs at 63.6 tokens per second (60.5 alone). Prompts run on the first card alone, as with Qwen3.5-35B-A3B.

**Several requests**, decode tokens per second of all together at 128 tokens of context (`batch-test`):

| requests at once | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| RTX 3060, 9 slots, 45 places per layer | 55.9 | 88.6 (79%) | 121.5 (54%) | 153.8 (34%) |
| RTX 3050, 8 slots, no places | 26.2 | 34.7 (66%) | 42.3 (40%) | 49.0 (23%) |

In brackets the share of as many times one request. On the RTX 3050 the memory of 8 slots leaves no room for experts (#137), so the CPU runs all of them. `serve --slots 8` on that card: 77 replies of 32 clients are those of the same requests alone, and a prompt of 7,000 tokens beside three answers takes 142 s (9.5 s alone) while the answers keep 68% of their speed.

**Where the time goes** on the card: in prompts of 64, 512 and 4,096 tokens the experts take about 61, 52 and 45%, and the hyper-connections 13 to 16%, and in answers 2.5 of 16.5 ms per token on the RTX 3060.

**Same bits.** 160 tokens with 0 to all places for experts on the card, every cut of prompts of 600 and 2,600 tokens, 2, 4 and 8 requests at once and requests with a shared start of 3,000 tokens: 0 differing words of fp32 logits.

**The table from the file**, when RAM has no room for it: on the RTX 3060, answers run at 58.2 tokens per second instead of 60.5 (4% less), and the first prompts of 64, 512 and 4,096 tokens after a load at 202, 779 and 1,649 (204, 783 and 1,669 from RAM). The file's pages left the page cache before the run. All bits are the same.

**Verdict.** Keep.

## 2026-12-28 Models with experts: long calls, copies ahead of time, guesses (#120, second batch; #124, #129)

Qwen3.5-35B-A3B and Qwen4-35B-A3B, UD-Q4_K_XL, 12 cores of a Xeon E5-2650 v4, tokens per second (`expert-test`). Prompts are the first ones after a load, decode is 160 tokens from empty places without guesses:

| | places per layer | 64 tokens | 512 | 4,096 | decode |
|---|---|---|---|---|---|
| 35B, RTX 3060: before | 109 | 282 | 904 | 1,985 | 78.4 |
| 35B, RTX 3060: now | 113 | 311 | 954 | 2,729 | 78.8 |
| 35B, RTX 3050: before | 56 | 198 | 409 | 579 | 52.1 |
| 35B, RTX 3050: now | 58 | 202 | 413 | 1,376 | 52.3 |
| Qwen4, RTX 3060: before | 90 | 204 | 783 | 1,669 | 60.5 |
| Qwen4, RTX 3060: now | 94 | 221 | 811 | 2,096 | 69.1 |
| Qwen4, RTX 3050: before | 40 | 145 | 352 | 765 | 40.4 |
| Qwen4, RTX 3050: now | 44 | 148 | 360 | 1,148 | 46.5 |

On the RTX 3050 the 35B now reads 4,096 tokens at twice the speed of llama.cpp (622), which was ahead before (#129).

**Guesses (Qwen4).** The file has one more layer that guesses the next token from the hidden state of the last one. A step then has the known token and one or two guesses, and reads the weights once for all of them. If the last 12 tokens or more stand in the text already, the up to three tokens that followed them there are the guesses, and the layer does not run. A second guess is made if the first is 80% sure, and a guess is checked if it and those in front of it are 35% sure together. The two numbers come from the measured time of a row (a fifth of a step) and of a guess (an eighth), and the best ones are the same on both cards. Answers of 200 tokens, each run between two without guesses:

| | story | explanation | code | JSON | a given file with one change |
|---|---|---|---|---|---|
| RTX 3060, without | 69.9 | 69.7 | 67.4 | 68.6 | 67.0 |
| RTX 3060, with guesses | 90.7 | 97.5 | 98.3 | 107.8 | 119.5 |
| RTX 3050, without | 46.9 | 45.6 | 44.0 | 44.5 | 43.5 |
| RTX 3050, with guesses | 60.0 | 60.4 | 61.4 | 65.3 | 70.5 |
| guesses that were right | 91 of 129 | 111 of 144 | 112 of 133 | 123 of 144 | 132 of 145 |

A wrong guess is taken back: K and V are written over, and the DeltaNet and conv states keep the last updates apart. The logits have the bits of a run without guesses, for greedy answers and for 100 tokens drawn with a temperature of 0.8. It works with one slot.

**What made the rest faster**

- **Calls of 4,096 tokens** for models with experts (2,048 before, and 1,024 for the 35B on the RTX 3050). A call copies each expert that is not on the card once, whatever its length. The DeltaNet still takes 1,024 tokens at a time, so its buffers did not grow.
- **Copies ahead of time.** While the card runs the kernels between the experts of two layers, the experts that the next layer will probably need (at least 4 tokens, by their use so far) are on their way. How many adapts to how many arrived in time. The rows for the CPU team have a stream of their own (FINDINGS F62).
- **The embedding table in RAM.** Only the rows of the tokens at hand go to the card. With attention buffers that share memory with those of the DeltaNet this makes room for 5 to 9 more experts per layer. The buffers of the longer calls take some of it back: 2 to 4 more are left.
- **Experts with few tokens stay on the CPU** also if they could take a place (FINDINGS F63): 9 to 11% faster at 64 tokens on the RTX 3060.
- **The output matrix of Qwen4** is read in Q6_K, as the file has it, instead of fp16: 1.3 instead of 3.0 ms per token on the RTX 3060. Its hyper-connections run on more SMs: 23.5 instead of 26.5 us each. The rest of #135 is open.

**Several requests**, decode tokens per second of all together at 128 tokens of context, 9 slots (`batch-test`; before in brackets, Qwen4 on the RTX 3050 with 8 slots, because 9 did not fit). Guesses are off here:

| requests at once | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Qwen4, RTX 3060, 48 places (45) | 64.5 (55.9) | 101.4 (88.6) | 137.3 (121.5) | 171.4 (153.8) |
| Qwen4, RTX 3050, 3 places (0) | 32.6 (26.2) | 43.3 (34.7) | 52.3 (42.3) | 60.0 (49.0) |
| 35B, RTX 3060, 60 places | 60.8 | 92.8 | 118.2 | 142.0 (135) |
| 35B, RTX 3050, 9 places | 37.5 (34.6) | 50.0 (44.5) | 58.8 (51.9) | 66.6 (58.3) |
| 35B, both cards | 79.5 (80.5) | 131.4 (132.7) | 187.0 (187.8) | 239.7 (240.9) |

On both cards together the speed is level: 0.4 to 1.2% lower here, and 0.6% lower to 1.5% higher at 1,024 tokens of context, one run each. `serve --slots 8` with 4,096 tokens of context per slot has 17 places on the RTX 3050 (8 before).

**With less RAM** (35B, RTX 3060, `--expert-ram`), a prompt of 4,096 tokens in a text that goes on: 2,648 tokens per second with 12 GiB (1,974 before), 2,538 with 8 (1,566) and 1,413 with 4 (793).

**Two cards**, the RTX 3050 beside the RTX 3060: Qwen4 decodes at 72.5 tokens per second instead of 63.6, and at 103 with guesses. The 35B stays at 84. Prompts of 4,096 tokens run at 2,084 and 2,737 tokens per second (1,636 and 1,971 before).

**Accuracy.** Qwen3.5-35B-A3B keeps its bits. The last digits of Qwen4's logits change, because another kernel reads its output matrix now. Its mean error against the exact result of the file (Hugging Face fp32, nine suite prompts and one of 4,096 tokens) does not: 0.0716 after the prompt and 0.0722 with the last token by the decode kernels (0.0716 and 0.0723 before), and a mean KL of 0.0036 over 32 positions each (0.0038). The greedy answers are the same.

**Tuning (#124).** The tune table is now kept if only kernels change that the tuner does not time. All models time their kernels once more after this update, because the name of the table changed.

**Verdict.** Keep.

## 2026-12-28 Models with experts: many requests, long texts, little RAM (#120, third batch; #56, #113, #116, #117, #133, #134, #137)

Qwen3.5-35B-A3B and Qwen4-35B-A3B, UD-Q4_K_XL, 12 cores of a Xeon E5-2650 v4.

**Memory when it is used (#116).** The KV cache of a model with experts was allocated for the whole context at load. Now it is a range of addresses that gets memory in pieces of 2 MiB while a text grows, and the experts in the least use give up their places for it (FINDINGS F64). The saved states of the slots went to RAM, with checksums. So `--slots` and `--ctx` cost nothing until they are used, and the default context is what the memory of the card can hold, up to 262,144 tokens (32,768 before). Experts per layer on the card, before and now:

| | RTX 3060 | RTX 3050 |
|---|---|---|
| 35B, one slot | 113, 115 | 58, 59 |
| 35B, 9 slots of 8,192 tokens | 60, 116 | 9, 60 |
| Qwen4, one slot | 94, 96 | 44, 46 |
| Qwen4, 9 slots of 8,192 tokens | 48, 101 | 3, 50 |

The default context is now 262,144 tokens on 12 GB, and on 8 GB 225,280 for the 35B and 172,032 for Qwen4. Decode of the 35B in an engine with that context, 240 tokens behind real text of each length, one slot, tokens per second (experts per layer that then fit on the card), and the prompt:

| tokens in front | 128 | 4,096 | 32,768 | 131,072 | 261,800 (RTX 3050: 224,980) |
|---|---|---|---|---|---|
| RTX 3060, decode | 79 (115) | 76 (114) | 60 (107) | 32 (80) | 20 (46) |
| RTX 3060, prompt | | | 2,254 | 1,521 | 826 |
| RTX 3050, decode | 51 (60) | 49 (59) | 39 (51) | 20 (25) | 13.5 (1) |
| RTX 3050, prompt | | | 1,185 | 858 | 650 |
| both, decode | 89 (216) | 85 (215) | 64 (208) | 36 (181) | 22 (147) |
| both, prompt | | | 2,251 | 1,502 | 813 |

Both models name a fact that is planted in a text of 30,000, 120,000 and 240,000 tokens (`ctx-35b-q4`, `ctx-qwen4-q4`, RTX 3060). Qwen4 decodes at 53, 47 and 35 tokens per second there: from 2,048 tokens on, a token of its answers looks at 2,048 earlier ones only. On the RTX 3050 it finds the fact in 30,000 and 120,000 tokens, with prompts at 1,049 and 666 tokens per second and answers at 34 and 30.

**A long prompt beside answers (#133).** A prompt call stops between two layers, the answers take a step, and the call goes on (FINDINGS F65). A prompt of about 7,000 tokens beside three answers (`storm`, 8 slots):

| before, now | alone | beside three answers | speed the answers keep | longest pause | a short request's first token |
|---|---|---|---|---|---|
| 35B, RTX 3060 | 2.52 s, 2.55 s | 55.9 s, 9.3 s | 62%, 71% | 217 ms, 99 ms | 228 ms, 116 ms |
| 35B, RTX 3050 | 9.36 s, 4.47 s | 132.1 s, 15.4 s | 62%, 67% | 580 ms, 152 ms | 503 ms, 209 ms |
| Qwen4, RTX 3060 | 3.0 s, 3.2 s | 48.4 s, 11.3 s | 77%, 83% | 244 ms, 134 ms | 269 ms, 168 ms |
| Qwen4, RTX 3050 | 7.38 s, 4.74 s | 127.6 s, 17.3 s | 70%, 87% | 516 ms, 195 ms | 593 ms, 281 ms |

On both cards together (35B) the prompt takes 8.8 s beside three answers and 2.5 alone, the answers keep 72%, the longest pause is 95 ms and the short request has its first token after 104.

Eight chats that begin at the same moment with the same system prompt of 1,664 tokens have their first tokens after 0.8 to 2.1 s (35B, RTX 3060; before 0.9 to 2.8 s) and 2.0 to 4.9 s (Qwen4, RTX 3050; before 2.9 to 7.4 s).

**Several requests**, decode tokens per second of all together, 9 slots (`batch-test`), before and now. "Before" is `main` with the same test on the same day:

| requests at once | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| 35B, RTX 3060, 128 tokens of context | 55 / 56 | 92 / 105 | 118 / 165 | 142 / 209 |
| the same 200 steps later | 63 / 64 | 91 / 113 | 120 / 169 | 134 / 200 |
| 1,024 tokens | 64 / 69 | 76 / 90 | 93 / 129 | 108 / 139 |
| 35B, RTX 3050, 128 tokens | 34 / 49 | 50 / 76 | 59 / 99 | 67 / 115 |
| the same 200 steps later | 37 / 51 | 48 / 75 | 57 / 101 | 63 / 111 |
| 1,024 tokens | 37 / 48 | 45 / 64 | 52 / 80 | 59 / 91 |
| Qwen4, RTX 3060, 128 tokens | 59 / 70 | 102 / 116 | 137 / 170 | 171 / 217 |
| the same 200 steps later | 67 / 73 | 104 / 117 | 144 / 170 | 181 / 219 |
| 1,024 tokens | 68 / 69 | 81 / 106 | 112 / 158 | 142 / 204 |
| Qwen4, RTX 3050, 128 tokens | 30 / 48 | 44 / 78 | 52 / 108 | 60 / 128 |
| the same 200 steps later | 33 / 51 | 44 / 79 | 53 / 111 | 61 / 136 |
| 1,024 tokens | 34 / 48 | 39 / 67 | 47 / 93 | 55 / 113 |
| 35B, both cards, 128 tokens | 80 / 88 | 131 / 145 | 187 / 215 | 240 / 282 |

(Both cards before: the numbers of the second batch.) The one request of this test comes right after tests with other texts, whose experts are on the card. In an engine that has just started (35B, RTX 3060), one request in 9 slots gets 70 tokens per second in the first 72 tokens and 76 to 80 later, and with one slot 71 and 78 to 80.

**Several prompts in one call (#56).** Milliseconds until four prompts have their first token, one after the other and in one call:

| | 32 tokens each | 128 tokens each |
|---|---|---|
| 35B, RTX 3060 | 321, 175 | 1,275, 558 |
| 35B, RTX 3050 | 601, 370 | 1,780, 1,125 |
| Qwen4, RTX 3060 | 353, 195 | 779, 439 |
| Qwen4, RTX 3050 | 650, 377 | 1,518, 898 |
| 0.8B, RTX 3050 | 44, 27 | 59, 52 |
| 2B Q4, RTX 3050 | 65, 38 | 108, 100 |

**The first answer after a start (#134).** Ferrix counts which experts the texts use, keeps the counts in its cache folder, and puts those in most use on the card at the next start, together with those that the first tokens of the vocabulary pick, which was all it had before. Tokens per second of the first prompt after a load (mean of five texts, two rounds) and of the first answer, `main` and now, on the same day:

| | 64 tokens | 512 | 4,096 (one text) | first answer |
|---|---|---|---|---|
| 35B, RTX 3060 | 297 / 297 | 916 / 914 | 2,691 / 2,716 | 74.7 / 77.4 |
| 35B, RTX 3050 | 198 / 192 | 401 / 402 | 1,359 / 1,376 | 46.7 / 50.5 |
| Qwen4, RTX 3060 | 217 / 229 | 718 / 746 | 1,968 / 2,136 | 88.0 / 91.5 |
| Qwen4, RTX 3050 | 151 / 154 | 353 / 358 | 1,128 / 1,167 | 53.7 / 57.5 |

The rounds differ by 1 to 7%. The first 64 tokens of the 35B on the RTX 3050 take 10 ms longer (3%), most of it from two of the five texts: the experts of earlier texts take some of the 59 places that the vocabulary had. The counts of earlier texts alone make the first answer as fast as this, but the first prompts of 64 and 512 tokens 2 to 9% slower, so the vocabulary stays.

The next three prompts, one card, mean tokens per second (`expert-test`), before and now:

| | 64 tokens | 512 | 4,096 |
|---|---|---|---|
| 35B, RTX 3060 | 495 / 465 | 1,305 / 1,325 | 2,832 / 2,924 |
| 35B, RTX 3050 | 279 / 286 | 509 / 522 | 1,397 / 1,417 |
| Qwen4, RTX 3060 | 375 / 359 | 1,115 / 1,125 | 2,361 / 2,301 |
| Qwen4, RTX 3050 | 205 / 216 | 467 / 490 | 1,223 / 1,258 |

On the RTX 3060 the prompts of 64 tokens behind the first one take 4 to 14 ms longer: they bring more experts of their text to the card, which makes the answers behind them faster (`RECALL` in `src/moe.rs`). Qwen4 at 4,096 tokens is level in a run right behind one of `main` (2,358 / 2,351).

**Prompts on two cards.** They run on the first card, but an expert that had a place on the second one never moved over, so the new start, which fills both cards, first made the prompts behind the first one 7 to 17% slower (FINDINGS F66). Now a prompt brings them over. Tokens per second of the first prompt after a start and the mean of the next three, RTX 3060 with the RTX 3050 beside it (35B now: mean of three runs, which differ by up to 13% at 512 tokens):

| before, now | 64 tokens | the next | 512 | the next | 4,096 | the next |
|---|---|---|---|---|---|---|
| 35B | 305, 311 | 415, 454 | 953, 886 | 1,109, 1,214 | 2,737, 2,778 | 2,873, 2,879 |
| Qwen4 | 211, 220 | 311, 337 | 776, 752 | 974, 1,078 | 2,081, 2,196 | 2,358, 2,342 |

The first 512 tokens after a start take 20 to 40 ms longer than before, because more experts change their place for the texts behind them. The first answer runs at 90 (35B) and 110 (Qwen4, with guesses) tokens per second.

With 8 GiB of RAM for the experts (35B, RTX 3060) the rest of that RAM is filled too, with those next in use. First prompts of 64, 512 and 4,096 tokens: 166, 646 and 2,359 tokens per second (`main` 78, 293, 1,392). First answer: 56 tokens per second (`main` 44, llama.cpp with 10 GiB for the whole process 41), 79 the second time. The 704 experts that it reads from the file make the difference: no earlier text had used them.

**Chats in RAM.** A chat that loses its slot goes to RAM and comes back from there, with every model on one card. Who takes the slot waits for the copy, about 0.1 s for 30,000 tokens of the 0.8B, which spares 2.9 s of reading; eight clients that arrive together and push out two such chats have their last first token after 1.13 s instead of 0.83 (RTX 3050). With experts, the KV cache of a chat that rests for 10 seconds does too, so its memory goes to the experts of the others. `batch-test` runs five chats of two turns in two slots: the second turns read only their new text, with the bits of reading everything.

**Checksums (#117).** A thread checks every expert, the embedding table and the n-gram table in RAM, one part after the other, all of them in about 4 minutes. A part with a wrong sum is read from the file again. A copy to the card that arrives wrong twice does the same. `expert-test` flips a bit both ways: 0 logits differ afterwards. Decode speed with and without the thread: 83.4 and 83.3 tokens per second.

**One request** (`expert-test`), decode over 160 tokens from empty places: 78.8 (35B, RTX 3060), 52.4 (RTX 3050), 69.1 (Qwen4, RTX 3060) and 46.8 (RTX 3050) tokens per second; `main` 78.8, 52.3, 69.1 and 46.5.

**Accuracy.** `verify` on all prompts, both models, both cards: every number is that of `main` (35B 0.0300, Qwen4 0.0716 against Hugging Face fp32), and so are the greedy answers.

**Verdict.** Keep.
