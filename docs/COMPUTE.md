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

- **Tensor cores are the busy resource in prefill, but not saturated.** The best GEMM tiles run the HMMA pipe about 40% active while delivering 22 TFLOP/s, 88% of the roughly 25 TFLOP/s that spec sheets give for bf16 with fp32 accumulation on this card. The pipe metric is therefore normalized to about twice that rate, which matches the GeForce rule that fp16-accumulate tensor math runs at 2x the fp32-accumulate rate. The extra 2x is real hardware headroom, but only for fp16 inputs with fp16 accumulation (bf16 `mma` has no fp16-accumulate form), which risks overflow in the residual stream and loses accuracy over K = 1024-3584. Not used; filed as a research item with an accuracy gate.
- **The FP32 CUDA-core pipes are 90% idle during prefill** except inside the DeltaNet kernels, and the GEMM kernels leave them idle too. The two kinds of kernels run one after the other. Running them concurrently on two streams (for example `lin.in_z` next to `dn_chunk`/`dn_scan`) could hide up to about 2 ms of 38.5, but the DeltaNet kernels use almost all shared memory per SM (99 KB of 100 KB for `dn_scan`), so a GEMM block cannot co-reside. Filed.
- **TF32 / 3xTF32 for the fp32 DeltaNet math does not pay**: TF32 runs at half the bf16 tensor rate and 3xTF32 needs three products for fp32 accuracy, which is about the same throughput as plain FMA at the efficiency we already reach.
- **INT8 tensor math** is 2x the bf16 rate on this GPU but needs quantized weights and activations (v2: quantization issue).
- **Non-tensor time is about 32% of prefill** (DeltaNet 21%, elementwise and norms about 8%, `lm_head` 3%): fusion and overlap are the remaining prefill levers, not the tensor cores.
