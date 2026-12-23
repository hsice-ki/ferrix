# Compute census: how much of the GPU a phase actually uses

Until now Ferrix logged per-op GFLOP/s from its own shape formulas (bf16 GEMM TFLOP/s, and fp32 % of the CUDA-core peak). That says how fast each kernel ran, not how busy the hardware pipes were. The census closes that gap with Nsight Compute counters over one whole phase.

Run: `ncu --profile-from-start off --metrics <list> ferrix census <model> --phase prefill|decode ...` (the command brackets only the measured phase with `cudaProfilerStart/Stop`; autotune, warm-up and the other phase run outside), then `eval/census.py <report> <label> <phase> <tokens> <unprofiled_wall_ms>`. Rows go to `results/census.jsonl`. Set `FERRIX_TUNE_FILE=results/autotune.jsonl` so the profiled run replays the tile choices of a normal run (under the profiler the load-time autotune picks different tiles, FINDINGS F31). Pipe percentages are of the peak at the profiler's locked clock; FLOP counts are exact instruction counts (one HMMA m16n8k16 = 4096 FLOP, FFMA = 2).

## 512-token prefill, 38.5 ms (commit 107cfd9 tuning replayed, RTX 3060)

| pipe / resource | time-weighted utilization | work done |
|---|---|---|
| tensor (HMMA) | 25.1% (GEMM kernels 28-40%, attention 20%, everything else 0%) | 518.6 GFLOP = 13.5 TFLOP/s averaged over the whole prefill |
| FP32 FMA | 10.8% (DeltaNet kernels 31-32%, GEMMs 4-5%) | 31.1 GFLOP = 0.81 TFLOP/s (6% of the 12.7 TFLOP/s CUDA-core peak) |
| integer / ALU | 15.4% | |
| load/store (LSU) | 25.1% (`dn_conv_prep` 89%) | |
| special function (exp) | 2.0% | |
| DRAM / L2 traffic | | 7.6 GB / 24.9 GB (weights are 1.5 GB: the rest is activations, scratch and re-reads) |

Kernel groups by share of GPU time: GEMM tiles 68%, DeltaNet 21% (`dn_scan` 11.4%, `dn_chunk` 4.8%, `dn_conv_prep` 4.4%), the rest 11%.

## 3 decode steps after a 256-token prompt (pre-GEMV-change binary)

Tensor pipe 0%, FMA 4.5%, ALU 10.3%, LSU 16.3%; DRAM 1.67 GB per token against 1.54 GB of weights and state. The GEMV kernel is 83% of GPU time at an average 272 GB/s at the profiler clock. Decode is bandwidth work: no compute pipe is anywhere near busy.

## What this says about unused throughput

- **Tensor cores are the busy resource in prefill, but not saturated.** The best GEMM tiles run the HMMA pipe about 40% active while delivering 22 TFLOP/s, 88% of the roughly 25 TFLOP/s that spec sheets give for bf16 with fp32 accumulation on this card. The pipe metric is therefore normalized to about twice that rate, which matches the GeForce rule that fp16-accumulate tensor math runs at 2x the fp32-accumulate rate. The extra 2x is real hardware headroom, but only for fp16 inputs with fp16 accumulation (bf16 `mma` has no fp16-accumulate form), which would lose accuracy over K = 1024-3584 if whole sums were kept in fp16. The prefill attention and the GEMMs use it with fp32 totals (see "fp16 GEMMs" and "fp16 attention" below).
- **The FP32 CUDA-core pipes are 90% idle during prefill** except inside the DeltaNet kernels, and the GEMM kernels leave them idle too. The two kinds of kernels run one after the other. Running them concurrently on two streams (for example `lin.in_z` next to `dn_chunk`/`dn_scan`) could hide up to about 2 ms of 38.5, but the DeltaNet kernels use almost all shared memory per SM (99 KB of 100 KB for `dn_scan`), so a GEMM block cannot co-reside. Filed.
- **TF32 / 3xTF32 for the fp32 DeltaNet math does not pay**: TF32 runs at half the bf16 tensor rate and 3xTF32 needs three products for fp32 accuracy, which is about the same throughput as plain FMA at the efficiency we already reach.
- **INT8 tensor math** is 2x the bf16 rate on this GPU but needs quantized weights and activations (v2: quantization issue).
- **Non-tensor time is about 32% of prefill** (DeltaNet 21%, elementwise and norms about 8%, `lm_head` 3%): fusion and overlap are the remaining prefill levers, not the tensor cores.

## Measured peaks and the prefill roofline (2026-12-18, RTX 3060, sm_86)

Probes: `peak.cu` (peaks, DRAM, numerics) and `flush.cu` (fp16 accumulation error). Both are scratch tools kept outside the repo. Run them with the GPU idle.

| quantity | measured | note |
|---|---|---|
| fp32 FMA, CUDA cores | 12.88 TFLOP/s | spec 12.74 at 1777 MHz |
| mma.sync m16n8k16, bf16 in, f32 acc | 28.27 TFLOP/s | the production GEMM path |
| mma.sync m16n8k16, fp16 in, f32 acc | 28.27 TFLOP/s | same rate as bf16 |
| mma.sync m16n8k16, fp16 in, fp16 acc | 56.35 TFLOP/s | 2x (issue #39) |
| DRAM read, 1 GiB stream | 342 GB/s | spec 360 (95%) |
| DRAM copy, 1 GiB read + write | 332 GB/s | |

Ridge point for bf16 weights: memory time equals compute time at M = 28.27e12 / 342e9, about 83 tokens. Below about 83 tokens a prefill GEMM is memory bound; from about 83 up it is compute bound at 28.3 TFLOP/s (f32 accumulate). Roofline = max(flops / 28.27e12, bytes / 342e9), bytes = (N K + M K + M N) x 2.

Achieved against roof (B build, profiled pass, per call):

| GEMM (N x K) | M | roof us (bound) | achieved us | % of roof |
|---|---|---|---|---|
| mlp.gate / up (3584 x 1024) | 32 | 22.3 (memory) | 35.6 to 36.1 | 62 to 63% |
| mlp.down (1024 x 3584) | 32 | 22.3 (memory) | 46.5 | 48% |
| lin.in_qkv (6144 x 1024) | 32 | 38.1 (memory) | 57.4 | 66% |
| mlp.gate / up | 512 | 132.9 (compute) | 171 | 78% |
| mlp.down | 512 | 132.9 (compute) | 211 | 63% |
| lin.in_qkv | 512 | 227.9 (compute) | 293 | 78% |

So the large-M GEMMs still have 20 to 37% headroom below the f32-accumulate roof, and the small-M GEMMs sit under the memory roof at 48 to 66%. The cause of that gap is not isolated yet (PERF_LOG, 2026-12-18). Doubling the tensor rate with fp16 accumulation helps none of the M < 83 cases.

**fp16 accumulation (issue #39), accuracy only.** 16 tokens x 512 weight rows x K, synthetic activations N(0, 1), weights N(0, 0.02). Operands are bf16 values, as in the model, so the fp16 conversion is exact. Error is relative L2 against a double-precision reference on the same operands.

| accumulation path | K = 1024 | K = 3584 |
|---|---|---|
| bf16 in, f32 acc (production) | 1.1e-6 | 4.5e-6 |
| fp16 in, f32 acc, fp16 partial per k16 step | 2.6e-4 | 2.6e-4 |
| fp16 acc, flushed to f32 every 4 k16 steps | 4.4e-4 | 4.4e-4 |
| fp16 acc, flushed every 16 steps | 8.6e-4 | 8.4e-4 |
| fp16 acc, never flushed | 1.6e-3 | 3.1e-3 |

Verdict on 2026-12-18: not enabled, because the variant flushed every 4 steps has about 100x the error of the fp32 sums. That compared the sums alone and left out that every operand and every result was rounded to bf16, which costs 1.7e-3 each time. Since 2026-12-22 the GEMMs use the variant flushed every 4 steps (next paragraph, FINDINGS F40).

**fp16 GEMMs (issue #39).** `gemm_tc_t` and `gemm_dual_t` multiply fp16 by fp16 and sum 64 products in fp16 before the sum is added to an fp32 total. The groups of 64 start at the same K in every plain tile, so all plain tiles still give the same bits. Weights are converted from bf16 to fp16 once, when the model loads: exact from 2^-17 up, the 0.06% smaller ones become the nearest multiple of 2^-24. Activations are stored in fp16, which rounds 8 times finer than bf16 at the same size. The largest value a multiply read or wrote on real prompts was 198 (4B; 2B 121, 0.8B 77.5); fp16 holds up to 65504. A value past that would end in logits that are not numbers, which `read_token` reports as an error instead of a token.

**fp16 attention (issues #39, #31).** `attn_fa` runs its two products, S = Q K^T and O = P V, on the tensor cores in fp16. Every `mma` starts from zero and sums 16 products in fp16; the result is added to an fp32 total. Scores, softmax statistics and output totals are fp32, and the output is rounded to fp16. The KV cache holds K unchanged and V divided by 16, which is exact from 2^-10 up; smaller V are rounded to a multiple of 2^-20. Q is multiplied by the score scale (1/16) and P by 16, both exact. V is limited to +-4094, which bounds every 16-product sum by 65504, the largest fp16 value. The weights of the 0.8B, 2B and 4B models cannot produce a |V| above 168 or a score sum above 274, so neither limit is ever reached. (The input of `v_proj` is RMS-normalised, so before the norm factors 1 + w its length is at most the square root of the hidden size. Times the length of a `v_proj` row with those factors multiplied in, that bounds V. On nine real 2B prompts the largest V was 52.) Error against an f64 reference on the same inputs, and speed, are in FINDINGS F38.
