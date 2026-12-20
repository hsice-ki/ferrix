# GEMM autotune

Ferrix picks the tensor-core GEMM tile shape for each prefill matrix multiplication by timing the candidates on the GPU it is running on. This is a known, visible part of every run, not a hidden setting.

## What it does

When a model loads (once per process; about 11 s the first time on the RTX 3060 with the prefill chunk probe, then replayed from the cache) Ferrix finds every distinct weight shape used by the prefill GEMMs (N x K, N >= 256) and, for each, 22 prompt-size buckets (`TUNE_BUCKETS` in `src/model.rs`: M = 16 to 512 in steps of 16 or 32, then 640, 768, 896 and 1024; a call with t rows uses the smallest bucket >= t). Prefill runs in chunks of the prefill chunk, chosen at load (see "Prefill chunk" below); a 2048-token prompt at chunk 1024 is two 1024-row calls. For every bucket it times each tile variant that fits the GPU's shared memory, using the real weights and random activations:

1. one warm-up launch, then the fastest of 3 timed launches (CUDA events);
2. only plain tiles are candidates (`kpart_allowed`), at every M. A split-K tile sums K in another order, so it would change the bits of every prompt that picked it, and the K order would depend on the chunk size (#61).
3. the fastest candidate runs once more and its full output must match the reference tile (64x64x32, 3 stages) bit for bit. If it does not, the reference is used and `fell_back_to_baseline` is set in the record. Every plain tile matches: `gemm-var` checks each one at each bucket (see FINDINGS F16).

The tuner also picks the DeltaNet scan's column-slice count per prompt length (4, 5, 7 or 8 slices per head: 64 / 80 / 112 / 128 blocks, bit-identical results, winner cross-checked bit-for-bit). It picks 4 slices at every length on the RTX 3060 (FINDINGS F24); more SMs may prefer more slices.

The decode GEMV is tuned the same way (14 variants: the shared-memory reference kernel and register-resident ones with 4-16 warps and 1-2 rows per warp, instanced for K = 1024, 2048, 2560, 3584 and 4096, per matrix shape, over the model's real weights rotated so the L2 cache cannot serve them). Every variant must be bit-identical to the reference kernel on the real weights or the reference is used. See FINDINGS F28.

Shapes the tuner does not cover (N < 256, e.g. the 16- and 512-wide projections) use the baseline tile; so do GPUs where no variant fits. The decode path (one token) uses a separate GEMV kernel and is not tuned.

## The candidates

20 variants defined by one template in `kernels/ferrix.cu` (`gemm_tc_t`) and listed in `TC_VARIANTS` in `src/gpu.rs`: block tile BM x BN x BK, number of cp.async stages, warp layout, and a split-K factor (12 plain tiles and 8 split-K variants with 2-4 splits; split-K writes fp32 partials to a workspace and `splitk_reduce` adds them in fixed order). A variant is skipped on a GPU whose opt-in shared memory is smaller than `stages * (BM + BN) * (BK + 8) * 2` bytes. To add a variant: add a `TC_VARIANT(...)` line in the .cu file and a matching entry in `TC_VARIANTS`; the tuner and `gemm-tune` pick it up.

## Prefill chunk (issue #81)

The prefill chunk is the number of tokens per prefill forward call. Candidates are 256, 512, 768 and 1024 (`CHUNK_CANDIDATES`); `TMAX` = 1024 is the buffer capacity. The chunk is chosen when the model loads, after the GEMM, scan and GEMV tuning, the same way as the tiles:

1. a probe prompt of 2048 tokens is prefilled at every candidate: one warm-up, then the fastest of 3 timed runs (CUDA events);
2. a candidate is eligible only if its final logits match the logits of chunk 512 (`CHUNK_REF`) bit for bit. Any other candidate is reported as `bits differ, excluded`;
3. the fastest eligible candidate is the chunk. It is stored in the tune table as `gemm_tuning.prefill_chunk`, so a replayed table keeps it. A cached table without a chunk choice is treated as stale.

Why the choice cannot change the output: every tile is plain (K order fixed, #77), so a row's bits do not depend on the call's M; chunk sizes are multiples of 64, so the DeltaNet blocks start at the same absolute positions for every chunk. `ferrix chunk-test <model>` checks every candidate on a 2048-token, a 1000-token and an 8192-token prompt, and `eval/suite.sh` runs it.

| control | effect |
|---|---|
| (nothing) or `--chunk auto` | autotune at load (or replay the cached choice) |
| `--chunk N` | pins the chunk (multiple of 64, at most 1024) for `generate`, `verify`, `bench`, the profiler; no timing, no cache write |
| `FERRIX_TUNE_FILE=<table>` | replays the chunk stored in the table (chunk 512 if the table has none) |

Measured on the RTX 3060 for the 2048-token probe (2026-12-19): chunk 256 170.4 ms, 512 157.1 ms, 768 150.7 ms, 1024 148.6 ms. Chunk 1024 is chosen on this card. The decision and the bench rows are in `docs/PERF_LOG.md`.

## Where to see it

| where | what |
|---|---|
| stderr on every load | `ferrix: prefill chunk 1024 (probe 2048 tokens; 256: 170.43 ms, 512: 157.08 ms, 768: 150.69 ms, 1024: 148.63 ms)` and `ferrix: GEMM autotune picked 154 tile choices for 7 shapes in 8871 ms` |
| `ferrix autotune <model>` | prints the whole table (shape, M bucket, chosen tile, TFLOP/s, the four fastest candidates) and records it in `results/autotune.jsonl`, keyed by `<GPU>-<model>` |
| every `results/bench.jsonl` row | `gemm_tuning`: autotune time and, per shape and bucket, the chosen tile and the time of every candidate; `config.gemm` is `mma_bf16_autotuned` |
| `scan_choices` in the same rows / `autotune` output | the dn_scan slicing per prompt-length bucket with every candidate's time |
| `ferrix gemm-tune --m 64,128,300,512,1024` | offline sweep of all variants on the model's shapes at the M values given, with accuracy vs an f64 reference (`results/kernels.jsonl`) |
| `ferrix bench <model> --prompt-tokens P --chunk N\|auto` | one model load and one row per run (`--label`), with 1 warm-up and `--reps` timed runs; run once per prompt length |
| `ferrix kernel-info` | registers, spills, shared memory and resident blocks per SM for every tuned kernel |

Dev overrides for A-B-A and profiling runs (not user settings): `FERRIX_GEMM=tc64` pins the baseline tile and skips tuning, `FERRIX_GEMM=fp32` uses the CUDA-core kernel, `FERRIX_TUNE_FILE=results/autotune.jsonl` replays the last recorded table for this GPU instead of timing (use it under Nsight, which changes what the tuner would pick, FINDINGS F31).

## Choices on the RTX 3060 (M = 512; `results/autotune.jsonl` has the rest)

| GEMM | N x K | tile | TFLOP/s |
|---|---|---|---|
| `lin.in_qkv` | 6144 x 1024 | 128x64x32_s3 | 22.1 |
| MLP gate / up | 3584 x 1024 | 128x64x32_s3 | 22.4 |
| `attn.q_proj` | 4096 x 1024 | 128x64x32_s3 | 20.9 |
| `lin.in_z` | 2048 x 1024 | 64x64x32_s3 | 18.9 |
| MLP down | 1024 x 3584 | 64x64x32_s4 | 18.1 |
| `lin.out_proj` / `attn.o_proj` | 1024 x 2048 | 64x64x32_s4 | 17.8 |

At M = 128 the MLP-down shape picks a 3-way split-K variant (9% faster than the best plain tile there). The narrow GEMMs are L2-bandwidth bound (FINDINGS F25, `PROFILES.md`).

## Limits and open questions

- The table is saved per GPU, per model shape and per kernel build, and replayed when its fingerprint still matches (issues #36 and #24). The file name carries the model shape (hidden, FFN, layers, heads, linear heads), so a 0.8B table is never replayed for 2B or 4B and each model keeps its own file. The cache file name also hashes `TUNE_BUCKETS`, `SCAN_BUCKETS`, `KPART_POLICY` and the chunk constants, so a change re-tunes instead of replaying a table with missing entries. M < 128 buckets are covered (issue #55). Split-K tiles are not candidates: plain tiles only, at every M, so the K order does not depend on the picks (issue #61, closed by #77).
- The chunk probe runs on the model's own weights and takes about 2.5 s; the first load on a card therefore costs about 11 s. Only the RTX 3060 has been measured.
- Decode attention (one token) holds one fp32 score per key in dynamic shared memory, plus 1152 bytes static. The default 48 KB limit held it to 12000 keys; from 2026-12-18 `Engine::load` opts in to `4 * max_ctx` bytes and refuses a context the card cannot hold (about 24.5k keys on the RTX 3060, 99 KB opt-in). The kernel is still serial and gets slower with context (issue #31).
- Near-ties (within about 3%) can flip between runs because only the fastest of 3 launches is compared; the choice is recorded in each row so a speed difference between two rows can be traced to a different pick.
- Only GEMM tile shapes are tuned. The DeltaNet and attention kernels have fixed configurations; their block residency is reported by `kernel-info` (FINDINGS F18).
- Block rasterization and a fused (single-kernel) split-K reduction are not candidates yet (issue #35).
- The autotuner has only run on the RTX 3060. On another GPU the first run produces that GPU's table; commit the `results/autotune.jsonl` row to share it.
