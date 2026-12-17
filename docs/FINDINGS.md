# Findings: mistakes, surprises, and what worked

Read this before benchmarking or changing a kernel. Each entry says what went wrong or right, how it was caught, and the check that now prevents it. IDs are stable; add new ones at the bottom.

## Checklist before quoting any number

1. Commit first. Rows with `dirty: true` are not comparable (`sanity_warnings` says so).
2. `sanity_warnings` is empty. A warning means the number is probably wrong; fix the cause, do not silence the check.
3. Speed: GPU idle and locked, warm-up done, A-B-A against the previous kernel, medians, 30 s pauses for final protocol.
4. Accuracy: more than one prompt (F7). Report mean, median, max of the error ratio vs the HF bf16 noise floor, never one prompt.
5. Name the protocol and warm/cold state next to every claim.

## Mistakes and surprises

**F1. Bytes double-counted, decode bandwidth looked like 96% of peak (bug, fixed).**
The embedding table was added to `weight_bytes` twice (once by the loader helper, once by an explicit line for the tied lm_head). Naive kernels cannot reach 96% of peak, which is what gave it away; the true figure is 72%.
Check now: `metrics::sanity` warns when whole-token decode bandwidth is above 97% of peak or any op claims over 105% of peak. Rule: when a number looks too good, derive the physical limit first.

**F2. llama-bench's first sample is cold.** pp128 samples were 7072, 8824, 8844, 8852, 8874 tok/s. Quote medians, or discard the first sample. The same applies to our own `bench` (it does 1 warm-up run).

**F3. Truncated tool output corrupted a JSON parse.** Piping `llama-bench -o json` through `tail -60` cut off the start. Write tool output to a file, parse the whole file.

**F4. Toolchain traps.** nvcc 12.9 rejects the system gcc 15 ("unsupported GNU version"): `build.rs` now picks `g++-14/13/12` for `-ccbin`. The llama.cpp reference binary on this host links the CUDA 13 runtime (`libcudart.so.13`), found in a Python venv; it is used only as a test reference and never for Ferrix, which stays on CUDA 12.x because 13 drops Pascal.

**F5. Tiny GEMMs are latency bound, and my first explanation was wrong.** The (5,16,1024) fp32 GEMM takes 114 us. I first blamed GPU clock ramp-up; a longer warm-up did not change it. The cause is a single thread block walking 64 K-tiles serially with a load-compute-sync loop. The tensor-core version takes 18 us because its cp.async pipeline overlaps loads. Lesson: test a hypothesis (longer warm-up) before writing it down as the cause.

**F6. Per-kernel event timing inflates short kernels, so "launch gap = wall - kernel sum" is invalid.** Decode kernel-time sum from the profiled pass was 6.8 ms against 5.9 ms wall, giving a negative gap. Each event pair adds about 2 us per kernel (424 kernels per token). Use `gpu_span_ms` (one event pair around the whole forward, no per-kernel events) and `host_enqueue_ms` instead. Measured: host enqueue is 1.05 ms per decoded token while the GPU span is about 5.9 ms, so decode is limited on the GPU side, not by host launch cost. The v0 note that launch overhead is a large share of the decode gap was not supported by measurement; real GPU idle bubbles between kernels need nsys/CUPTI (issue filed).

**F7. A single prompt cannot show an accuracy regression or improvement.** Swapping only the GEMM accumulation order moved the 1060-token logit error from 0.0171 to 0.0086 and the 5-token error the other way (0.0067 to 0.0090), while the kernel self-test showed identical error for both GEMMs. Error ratio vs the HF bf16 noise floor over 9 prompts: fp32 GEMM mean 1.14 (range 0.80-1.75), tensor-core GEMM mean 1.11 (range 0.81-1.45). The 1.75x that prompted issue #21 is inside this spread. Rounding differences are amplified through the recurrent layers, so per-prompt error is partly luck. Always aggregate over a prompt set.

**F8. The tensor-core kernel is an empty stub outside sm_80+ cubins.** The compute_60 PTX that the driver JIT-compiles for unlisted GPUs has the mma body compiled out. If it were launched on an sm_86 GPU through the PTX path it would silently write nothing. Dispatch therefore requires `tc_capable()` (cc >= 8.0 and a native cubin loaded); otherwise the fp32 kernel runs. `FERRIX_GEMM=fp32` forces the fallback for A-B-A runs (dev override, not a user setting).

**F9. `attn.core` bandwidth claimed 127-150% of peak (estimate bug, fixed).** The byte estimate counted K/V re-reads by each of the 4 query heads and each query token, which are served from L2. Fixed to unique bytes. Found by the new sanity check on its first run.

**F10. Free-running greedy token equality is not an accuracy metric.** Even HF bf16 and HF fp32 diverge after about 5 tokens on near-ties. Use logit error ratios over many prompts; teacher-forced per-position agreement is a planned addition.

**F11. My FLOP-count estimate for the chunked DeltaNet scan was 7x too optimistic.** I estimated about 9 us per chunk from FMA throughput; the first version took 69 us per chunk and was no faster than the sequential kernel overall (0.89 vs 0.97 ms at T=512). The kernel was latency bound: 12 tiles per chunk, each global load, sync, 512 FMAs, sync in series, with only about 9 warps per SM. Prefetching the state-independent operand tiles with cp.async (double buffer) and moving row scalings onto the accumulators halved it (550 to 296 us per call). Lesson: a throughput bound is not a prediction; profile the first version before claiming a target, and look for work that does not depend on the sequential state (here: every A operand).

**F12. Speedup from a prefill kernel depends strongly on prompt length.** Flash attention changed prefill by -1.8% at 128 tokens, -9.7% at 512 and -18.9% at 1024 (A-B-A), because the old kernel is O(T^2) at 2 TFLOP/s. Chunked DeltaNet gave -6.2% at 128 and -9.6% at 512 (2 chunks vs 8 give very different parallelism). Always benchmark at least 128, 512 and 1024 before ranking an optimisation.

**F13. Prefilling with the same chunked algorithm as the reference lowered the error.** HF runs prefill through its chunked gated delta rule. Our chunked kernels gave a mean error ratio of 1.01 (median 0.90) over 9 prompts against 1.11 for the recurrent kernel on the same prompts, with unchanged per-kernel accuracy vs f64. The recurrent kernel remains the decode path (t = 1), as in HF.

**F14. One prompt moved from 0.99 to 1.69 and back to 1.13 across three correct kernel variants (p6, 735 tokens).** Another instance of F7: max-over-prompts is the noisiest statistic; compare means and medians over 9+ prompts and treat a single outlier as a reason to add prompts, not as a bug report.

**F15. The best GEMM tile depends on the matrix shape, and bigger is not better.** Swept 12 tile shapes on the six prefill GEMMs at M = 128, 256, 512. The 128x64x32 tile (4 warps, 3 stages) won every large-N GEMM (`in_qkv` +62%, MLP gate/up +35%, `q_proj` +37% at M = 512). The 128x128 and 128x256 tiles with 8 warps were slower than 64x64 on the narrow GEMMs (N = 1024, e.g. MLP down at M = 128: 5.6 vs 14.2 TFLOP/s) because there are too few blocks to fill 28 SMs and the extra shared memory limits residency. The narrow GEMMs (MLP down, out_proj, in_z) gained only 0-9%. I expected the larger tiles to win everywhere; the data said otherwise.

**F16. Tile choice does not change numerics.** All 12 variants gave bit-identical outputs (max difference 0.0) and the same error vs f64 (0.00155-0.00178), because each output element accumulates its K products in the same order. The 9-prompt accuracy run after switching to autotuned tiles was identical to the run before, number for number. The autotuner still cross-checks its pick against the baseline tile, since this equivalence holds for these kernels, not in general.

**F17. A config label said one thing while the code did another.** The first tuned bench rows reported `gemm mma_bf16_64x64x32_s3` although the autotuned tiles were running (the label function did not know about the tuner). Caught by reading the row, fixed (`mma_bf16_autotuned`) and the runs were repeated. Any field that names a variant must be derived from what actually ran, and `gemm_tuning.choices` in the row lists the pick per shape.

**F18. Block residency decided the DeltaNet scan's speed.** `dn_scan` launches 64 blocks (16 heads x 4 slices) and used 43.5 KB of shared memory, so only 2 blocks fit per SM (56 slots on 28 SMs). The last 8 blocks ran alone in a second wave. Timing the same kernel with 16 / 32 / 48 / 64 blocks gave 130 / 185 / 185 / 311 us: 311 is 185 + 130, a full block-latency added for 8 blocks. Cutting shared memory to 33 KB (one register-prefetched A tile instead of a cp.async double buffer, cum values instead of scale arrays) gave 3 blocks per SM, all 64 resident, and 311 to 255 us. `dn_chunk` had the same limit (189 registers, 34.8 KB: 2 blocks, 128 blocks, 3 waves); 16-wide Gram tiles and `__launch_bounds__(128, 3)` gave 3 per SM. `ferrix kernel-info` now reports registers, spills and resident blocks per SM; run it before tuning any kernel with a small grid, and compare grid size with `SMs x blocks/SM`.

**F19. The triangular solve was limited by dependent chains and code size, not by FMA count.** Splitting `dn_chunk` by ablation (skip the solve: 137 us; skip the Gram phase: 136 us; both: 223 us) showed the solve ran at about 18 cycles per FMA: each thread did 64 steps, each a serial chain of up to 63 dependent FMAs with 2 chains in flight. Blocking the solve into 8-row groups (16 independent chains per thread, `__restrict__` so global loads hoist) and giving the Gram phase transposed shared tiles with 4x8 register blocking took `dn_chunk` from 223 to 118 us with identical outputs.

**F20. Vectorizing the scan's shared-memory reads helped only 5%.** Reading the A tile as float4 over 4 k-steps cut shared loads from 0.31 to 0.125 per FMA but moved the scan from 327 to 311 us. The real limit was residency (F18). Test the cheapest hypothesis for the dominant cost (here: a block-count sweep) before polishing the inner loop.

**F21. A second byte-estimate error caught by the sanity check.** `dn_conv_prep` claimed 110% of peak bandwidth because I counted the 4-tap window re-reads (served from L2) as DRAM traffic, the same mistake as F9. The estimate now counts unique bytes (read x once, write q/k/v once). Rule for any new kernel: write its byte estimate as unique bytes, then read the sanity warnings on the first bench.

**F22. Nsight Compute was blocked by GPU counter permissions and is now enabled.** On gpu-server `ncu` first failed with `ERR_NVGPUCTRPERM`; the owner set `NVreg_RestrictProfilingToAdminUsers=0` and rebooted, and profiles now work (`docs/PROFILES.md`). Before that, `kernel-info`, block-count sweeps, phase ablation and per-kernel timing were the substitutes and gave the right diagnosis for F18. ncu pins the SM clock near 1.3 GHz, so profiled durations are about 35% longer than normal runs; use its ratios, not its microseconds.

**F23. The profile of `dn_scan` showed a cause the block-count sweep could not: 17-20% load imbalance.** After all 64 blocks became resident (3 per SM) the busiest SM was still active 21% longer than the average (448K vs 370K cycles), because 64 blocks do not divide over 28 SMs (8 SMs hold 3 blocks, 20 hold 2). Together with shared-memory load latency (24% of issue cycles) and barriers (8%), the FMA pipe sits at 40%. Memory is not the limit (DRAM 36%, L2 30%) and there are no bank conflicts. Full table in `PROFILES.md`.

**F24. Balancing the dn_scan grid by slicing columns finer made it slower.** Nsight showed 17-20% load imbalance (64 blocks on 28 SMs). I made the slice count a template (4, 5, 7, 8 slices of 32 / 28-24 / 20-16 / 16 columns: 64 / 80 / 112 / 128 blocks, 3-4 resident per SM, all bit-identical to the 4-slice kernel). Measured at T=333: 0.194 / 0.205 / 0.229 / 0.291 ms, and at T=512 in the autotuner 0.237 / 0.249 / 0.276 / 0.350 ms. Every block still stages the full A tiles and pays the same per-step barriers and address work for fewer columns, so narrower blocks cost more than the balance returns. The autotuner picks 4 slices at every length; the variants stay because the best slicing depends on the SM count (an 82-SM GPU leaves 64 blocks mostly idle). The barrier cost (8%) was not reduced: fewer steps need a bigger A tile (16 KB) or a second buffer, and either one drops residency from 3 blocks per SM to 2, which brings the second wave back (F18).

**F25. The narrow GEMMs are L2-bandwidth bound, not wave bound.** Nsight on the best narrow kernel (64x64x32_s4, MLP down, M = 512): L2 throughput 81% of peak, DRAM 40%, tensor pipe 37% active, stalls led by math pipe throttle (2.9) and wait (2.5), 128 blocks over 56 resident slots (2.29 waves). A 64x64 tile moves 0.031 bytes per FLOP through L2, 128x64 0.023, 128x128 0.016, which is why the wide GEMMs (N >= 3584) reach 22 TFLOP/s with 128x64 tiles and the N = 1024 ones sit at 18. The RTX 3060 peaks near 25 TFLOP/s for bf16 with fp32 accumulate, so the wide GEMMs are at about 88% and the narrow ones at 70%.

**F26. Split-K did not help the narrow GEMMs end to end, and bigger tiles did not rescue it.** Split-K (partials in an fp32 workspace, added in fixed split order, then rounded) lifts the 128x128 tile from 11.2 to 15.7 TFLOP/s but the plain 64x64x32_s4 tile still wins at 17.9; the 8-warp kernels fit one block per SM. The best split-K variants only match the best plain tile at M = 512 (MLP down 17.89 vs 17.89) and win by 9% at M = 128 (1024x3584: 0.061 vs 0.067 ms), and the extra partial-sum traffic and reduce kernel eat the rest. A-B-A of the whole change (split-K variants + scan variants) against the previous commit: prefill 13.14 to 12.98 ms at 128 tokens (+1%) and 38.62 to 38.60 ms at 512 tokens (0%). The 7 large-tile split-K variants were removed (`gemm-tune-v3` keeps the numbers). Two consequences: (1) split-K breaks the "autotune cannot change numerics" property of F16 (different summation order), so the tuner takes it only when it is at least 5% faster than the best plain tile; variants with the same split count are bit-identical to each other. (2) The remaining idea that could still pay is a fused reduction (the last block to finish a tile sums the partials, no second kernel), worth about 5% on 3 GEMMs, so about 0.5 ms of 39.

**F27. A reboot wipes `/tmp` on gpu-server, including my A-B-A helper scripts.** After the profiling-permission reboot the helper scripts were gone and the first A-B-A call failed with exit 127. Keep helper scripts where they are version-controlled or at least regenerable (issue #34 replaces them with a bench subcommand), and never rely on `/tmp` surviving between sessions.

**F28. Each decode GEMV paid about 6.5 us of fixed cost, 1.2 ms per token.** Comparing every call's time with its data volume at 340 GB/s (Nsight, per matrix shape) left a constant of 4.7-8 us per call: the 16x1024 projections took 4.8 us for 40 KB, `k`/`v` 8.1 us for 1.2 MB. The v0 kernel loaded x into shared memory and synchronized before the first weight load. New variants keep x in registers (raw bf16 chunks), issue every weight load of a row group first and use streaming loads (`__ldcs`): MLP gate/up 30.9 to 23.7 us, MLP down 28.7 to 23.7 us, `out_proj` 17.5 to 14.4 us, tiny ones 4.8 to 2.3 us (weights rotated so L2 cannot help). They map elements to lanes exactly as v0 does, so every variant is bit-identical to it, which the autotuner verifies on the real weights. Whole-token effect: GEMV time 5.05 to 4.74 ms (average 325 GB/s, 90% of peak), decode 5.92 to 5.59 ms/token (1.06x). Which of the variants wins differs by under 1% per shape; the structure was the gain.

**F29. CUDA graphs would save at most about 5% of decode.** nsys timeline of 19 decode steps (424 kernels each): the GPU is idle between consecutive kernels for only 282 us per step (4.7% of the 6.06 ms span), median gap 0.64 us, p99 1.0 us; no gap above 5 us; the host-side idle between steps is 20 us. The earlier worry that launch overhead dominated (F6) is closed with data: decode is limited by the kernels themselves. Rows: `results/timeline.jsonl` (`eval/timeline.py`).

**F30. The tensor pipe metric is normalized to the fp16-accumulate rate.** Nsight reports the HMMA pipe about 40% active on the GEMM tiles that reach 88% of the spec-sheet bf16/fp32-accumulate peak. Reading: the pipe's nominal peak is twice the fp32-accumulate rate. Do not read "40% tensor" as 60% headroom for bf16; the headroom needs fp16 accumulation (docs/COMPUTE.md).

**F31. The load-time autotune picks different kernels under Nsight, so profiles must replay the table.** The first census showed tiles the model never picks in a normal run (for example 128x128x64_s2 for the MLP gate/up) because injection changes the timings the tuner sees. `FERRIX_TUNE_FILE=results/autotune.jsonl` loads the recorded table (no timing) and the census then matches a normal run (same tiles, 38.4 ms). It is also the first step of persisting the table (#36).

## What worked

**G1. Tensor-core bf16 GEMM (mma.sync m16n8k16, 64x64x32 tile, 3-stage cp.async, ldmatrix).** Kernel level 5-8x over the fp32 tiled kernel at 12-20 TFLOP/s on the model's shapes, same error vs an f64 reference (0.0016, limited by bf16 output rounding). End to end prefill 3.8-4.2x (see `PERF_LOG.md`). Tile shape was not tuned; a per-shape/per-arch tile choice belongs to the dynamic-tuning issue.

**G2. Self-test before the model.** `gemm-test` compares each kernel with an f64 host reference on sampled outputs over awkward shapes (M not a tile multiple, N = 16). It separates "kernel is wrong" from "model error moved".

**G3. Per-layer error against both fp32 and bf16 HF references** locates the first layer that deviates, and the bf16-vs-fp32 column gives the noise floor to judge against.

**G4. Row upsert keyed by (label, kind)** keeps `results/*.jsonl` free of duplicates and stale dirty rows.

**G5. A kernel self-test per new kernel (`deltanet-test`, `attn-test`).** Each compares the new kernel with the old one and an f64 host reference on random data with awkward shapes (partial chunks, state carried across two calls, nonzero pos0). Both caught nothing wrong on the first run, and made the model-level accuracy runs a confirmation instead of a search.

**G6. cp.async prefetch of state-independent operands** (DeltaNet scan: 550 to 296 us per call) and **a tensor-core flash attention** (8.9x at T=512, 8.9 TFLOP/s, error 0.0013-0.0022 vs f64, bf16 P as in flash/sdpa).

**G7. Load-time autotune of the GEMM tile (225 ms at load).** For each distinct (N, K) and M bucket (128, 256, 512) it times every tile variant that fits the GPU's shared memory on the real weights, takes the fastest of 3 runs, and verifies the winner against the baseline tile before using it. Nothing is hard-coded for the 3060: another GPU gets its own table. Prefill gain over the pinned 64x64x32 tile: 1.14x / 1.16x / 1.16x at 128 / 512 / 1024 tokens.

**G8. Ablation timing** (return early or skip a phase, time the rest, ignore the wrong output): the cheapest way to split a kernel's time without a profiler.

**G9. Fusing the causal conv into the DeltaNet prep kernel** (`dn_conv_prep`): bit-identical output (checked by `deltanet-test`), 82 + 63 us down to 95 us per layer at 512 tokens, and one fewer round trip through memory.

