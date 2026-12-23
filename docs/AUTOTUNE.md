# GEMM autotune

Ferrix picks the tensor-core GEMM tile shape for each prefill matrix multiplication by timing the candidates on the GPU it is running on. This is a known, visible part of every run, not a hidden setting.

## What it does

When a model loads for the first time on a card (about 31 s for the 0.8B model and 57 s for 2B on the RTX 3050; 23 s, 42 s and, for 4B, 100 s on the RTX 3060; later loads replay the result from the cache) Ferrix finds every distinct weight shape used by the prefill GEMMs (N x K, N >= 256) and, for each, 23 prompt-size buckets (`TUNE_BUCKETS` in `src/model.rs`: M = 16 to 512 in steps of 16 or 32, then 640, 768, 896, 960 and 1024; a call with t rows uses the smallest bucket >= t). Prefill runs in chunks of the prefill chunk, chosen at load (see "Prefill chunk" below); a 2048-token prompt at chunk 1024 is two 1024-row calls. For every bucket it times each tile variant that fits the GPU's shared memory, using the real weights and random activations:

1. one warm-up launch each, then 7 rounds that time every candidate once (CUDA events); the medians are compared, and another tile must beat the reference tile by 2%;
2. only plain tiles are candidates (`kpart_allowed`), at every M. A split-K tile sums K in another order, so it would change the bits of every prompt that picked it, and the K order would depend on the chunk size (#61).
3. the fastest candidate runs once more and its full output must match the reference tile (64x64x32, 3 stages) bit for bit. If it does not, the reference is used and `fell_back_to_baseline` is set in the record. Every plain tile matches: `gemm-var` checks each one at each bucket (see FINDINGS F16).

The tuner also picks the DeltaNet scan's column-slice count per prompt length (4, 5, 7 or 8 slices per head: 64 / 80 / 112 / 128 blocks, bit-identical results, winner cross-checked bit-for-bit). It picks 4 slices at every length on the RTX 3060 (FINDINGS F24); more SMs may prefer more slices.

The decode GEMV is tuned the same way (14 variants: the shared-memory reference kernel and register-resident ones with 4-16 warps and 1-2 rows per warp, instanced for K = 1024, 2048, 2560, 3584 and 4096, per matrix shape, over the model's real weights rotated so the L2 cache cannot serve them). Every variant must be bit-identical to the reference kernel on the real weights or the reference is used. See FINDINGS F28.

Shapes the tuner does not cover (N < 256, e.g. the 16- and 512-wide projections) use the baseline tile; so do GPUs where no variant fits. The decode path (one token) uses a separate GEMV kernel and is not tuned.

## The candidates

54 variants defined by one template in `kernels/ferrix.cu` (`gemm_tc_t`) and listed in `TC_VARIANTS` in `src/gpu.rs`: block tile BM x BN x BK, number of cp.async stages, warp layout, and a split-K factor (46 plain tiles and 8 split-K variants with 2-4 splits; split-K writes fp32 partials to a workspace and `splitk_reduce` adds them in fixed order). A variant is skipped on a GPU whose opt-in shared memory is smaller than `stages * (BM + BN) * (BK + 8) * 2` bytes. To add a variant: add a `TC_VARIANT(...)` line in the .cu file and a matching entry in `TC_VARIANTS`; the tuner and `gemm-tune` pick it up.

## Prefill chunk (issues #81, #31)

The prefill chunk is the number of tokens per prefill forward call. Candidates are 512, 640, 768, 896, 960 and 1024 (`CHUNK_CANDIDATES`); `TMAX` = 1024 is the buffer capacity. The best chunk depends on the depth: far into a long prompt attention takes most of the time, and its kernel is fastest when the blocks fill whole waves (896 tokens on the 28 SMs of the RTX 3060, 640 or 960 on the 20 SMs of the RTX 3050). So the tuner chooses a schedule, not one number, when the model loads, after the GEMM, scan and GEMV tuning:

1. a probe prompt of 2048 tokens is prefilled at every candidate: one warm-up, then the median of 7 timed rounds (CUDA events, candidates interleaved);
2. a candidate is eligible only if its final logits match the logits of chunk 512 (`CHUNK_REF`) bit for bit. Any other candidate is reported as `bits differ, excluded`;
3. the attention kernel is timed alone at every candidate, with no context and with 8192 tokens of it (`CHUNK_DEEP`). Attention time grows linearly with depth, so the two times give the cost of depth: the microseconds a token gains for every 1024 tokens in front of it;
4. `chunk_schedule` adds both up for every 1024 positions of the model's context and keeps the cheapest eligible candidate, where the chunk in use stays until another one is 2% cheaper. The result is a list of (first position, chunk). It is stored in the tune table as `gemm_tuning.prefill_chunk.schedule`, so a replayed table keeps it. A cached table without a chunk choice is treated as stale; a table with one number (`chosen`, written before 2026-12-22) is still read.

Why the choice cannot change the output: every tile is plain (K order fixed, #77), so a row's bits do not depend on the call's M; chunk sizes are multiples of 64, so the DeltaNet blocks start at the same absolute positions for every chunk; and a prompt never ends in a chunk of under 64 tokens (`chunk_end` moves the last boundary), because calls of under 16 tokens run other kernels (F39). `ferrix chunk-test <model>` checks every candidate, and a schedule that changes the chunk in the middle of a prompt, on prompts of 1000, 2048, 2049, 2057, 8192 and 32,773 tokens, and `eval/suite.sh` runs it.

| control | effect |
|---|---|
| (nothing) or `--chunk auto` | autotune at load (or replay the cached choice) |
| `--chunk N` | pins the chunk (multiple of 64, at most 1024) for `generate`, `verify`, `bench`, the profiler; no timing, no cache write |
| `FERRIX_TUNE_FILE=<table>` | replays the chunk stored in the table (chunk 512 if the table has none) |

Chosen on 2026-12-22 for the 0.8B and 2B models, at every depth: 640 tokens on the RTX 3050 and 896 on the RTX 3060. The 4B model on the RTX 3060 gets 1024, and 896 from token 99,328 on. The estimate behind the schedule holds up: for 2B on the RTX 3050 it is within 3% of the measured prefill speed from 32,768 to 262,016 tokens. The bench rows are in `docs/PERF_LOG.md`.

## Where to see it

| where | what |
|---|---|
| stderr when the kernels are timed (first launch on a card) | `ferrix: prefill chunk 896 (probe 2048 tokens; 512: 149.83 ms, +2.43 us/token per 1024 of depth; 640: 144.83 ms, +1.95 us/token per 1024 of depth; ...)` and `ferrix: GEMM autotune picked 161 tile choices for 7 shapes in 22828 ms` |
| `ferrix autotune <model>` | prints the whole table (shape, M bucket, chosen tile, TFLOP/s, the four fastest candidates) and records it in `results/autotune.jsonl`, keyed by `<GPU>-<model>` |
| every `results/bench.jsonl` row | `gemm_tuning`: autotune time and, per shape and bucket, the chosen tile and the time of every candidate; `config.gemm` is `mma_fp16_autotuned` |
| `scan_choices` in the same rows / `autotune` output | the dn_scan slicing per prompt-length bucket with every candidate's time |
| `ferrix gemm-tune --m 64,128,300,512,1024` | offline sweep of all variants on the model's shapes at the M values given, with accuracy vs an f64 reference (`results/kernels.jsonl`) |
| `ferrix bench <model> --prompt-tokens P --chunk N\|auto` | one model load and one row per run (`--label`), with 1 warm-up and `--reps` timed runs; run once per prompt length |
| `ferrix kernel-info` | registers, spills, shared memory and resident blocks per SM for every tuned kernel |

Dev overrides for A-B-A and profiling runs (not user settings): `FERRIX_GEMM=tc64` pins the baseline tile and skips tuning, `FERRIX_GEMM=fp32` uses the CUDA-core kernel, `FERRIX_TUNE_FILE=results/autotune.jsonl` replays the last recorded table for this GPU instead of timing (use it under Nsight, which changes what the tuner would pick, FINDINGS F31).

## Choices for the 0.8B at M = 1024 (fp16 GEMMs)

| GEMM | N x K | RTX 3050 | TFLOP/s | RTX 3060 | TFLOP/s |
|---|---|---|---|---|---|
| `lin.out_proj` / `attn.o_proj` | 1024 x 2048 | 128x128x32_s2w4 | 21.6 | 128x192x64_s2w16 | 25.1 |
| MLP down | 1024 x 3584 | 128x128x32_s2w4 | 22.2 | 128x192x64_s2w16 | 26.3 |
| `lin.in_z` | 2048 x 1024 | 128x128x32_s2w4 | 20.6 | 128x128x32_s2w4 | 28.5 |
| MLP gate / up, unfused | 3584 x 1024 | 128x128x32_s2w4 | 21.5 | 128x128x32_s2w4 | 33.2 |
| `attn.q_proj` | 4096 x 1024 | 128x128x32_s2w4 | 21.0 | 128x128x32_s2w4 | 30.5 |
| `lin.in_qkv` | 6144 x 1024 | 128x128x32_s2w4 | 20.8 | 128x192x64_s2w16 | 28.7 |
| MLP gate + up, fused | 3584 x 1024, twice | 128x96x64_s2w12 | - | 128x96x64_s2w12 | - |

The tune table of a card (`~/.cache/ferrix/tune`) holds the choice and every time for all buckets.

## Limits and open questions

- The table is saved per GPU, per model shape and per kernel build, and replayed when its fingerprint still matches (issues #36 and #24). The file name carries the model shape (hidden, FFN, layers, heads, linear heads), so a 0.8B table is never replayed for 2B or 4B and each model keeps its own file. The cache file name also hashes `TUNE_BUCKETS`, `SCAN_BUCKETS`, `KPART_POLICY` and the chunk constants, so a change re-tunes instead of replaying a table with missing entries. M < 128 buckets are covered (issue #55). Split-K tiles are not candidates: plain tiles only, at every M, so the K order does not depend on the picks (issue #61, closed by #77).
- The chunk probe runs on the model's own weights, and its cost is part of the autotune time printed at the first load. Later loads replay the table.
- Context length: the KV cache is sized at load for the model's full context (262,144 tokens for Qwen3.5), or for as much of it as the free VRAM holds; `--ctx N` allocates less. Prefill runs the flash attention kernel and decode the split-KV pair, and neither has a length limit. The simple kernel keeps one fp32 score per key in shared memory, so next to the flash kernel it only runs for prompts of 2 to 15 tokens and for decode up to 256 keys (issue #31). Without the flash kernel (before Ampere, or `FERRIX_ATTN=simple`) the shared memory of the card is still the limit, and a longer context is refused at load.
- Near-ties can flip between runs, although the medians of 7 rounds are compared; the choice is recorded in each row so a speed difference between two rows can be traced to a different pick.
- Only GEMM tile shapes are tuned. The DeltaNet and attention kernels have fixed configurations; their block residency is reported by `kernel-info` (FINDINGS F18).
- Block rasterization and a fused (single-kernel) split-K reduction are not candidates yet (issue #35).
- The autotuner has run on the RTX 3060 and the RTX 3050. On another GPU the first run produces that GPU's table; commit the `results/autotune.jsonl` row to share it.
