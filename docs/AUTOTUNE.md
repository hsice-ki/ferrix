# GEMM autotune

Ferrix picks the tensor-core GEMM tile shape for each prefill matrix multiplication by timing the candidates on the GPU it is running on. This is a known, visible part of every run, not a hidden setting.

## What it does

When a model loads (once per process; about 4.5 s the first time on the RTX 3060, then replayed from the cache) Ferrix finds every distinct weight shape used by the prefill GEMMs (N x K, N >= 256) and, for each, twenty prompt-size buckets (`TUNE_BUCKETS` in `src/model.rs`: M = 16 to 512 in steps of 16 or 32, then 768 and 1024; a call with t tokens uses the smallest bucket >= t). Prefill runs in chunks of up to `TMAX` = 1024 tokens, so a 2048-token prompt is two 1024-row calls. For every bucket it times each tile variant that fits the GPU's shared memory, using the real weights and random activations:

1. one warm-up launch, then the fastest of 3 timed launches (CUDA events);
2. a split-K variant is accepted only if it is at least 5% faster than the best plain tile (it sums in a different order than the plain tiles, which are bit-identical to each other, so near-ties must not flip between runs). A bucket whose range (previous bucket, bucket] holds any M below 128 never takes split-K, because it would change the bits of short prompts and of the tails of longer ones (`SPLITK_MIN_M`, issue #61). Bucket 128 covers M 97 to 128, so it is plain-only too; before 2026-12-18 it took split-K for M 65 to 128 (PERF_LOG 2026-12-18);
3. the fastest variant is run once more and its full output is compared with the baseline tile (64x64x32, 3 stages). If the relative L2 difference is above 3e-3 the baseline is used instead and `fell_back_to_baseline` is set in the record. (All current variants are bit-identical to the baseline, see FINDINGS F16.)

The tuner also picks the DeltaNet scan's column-slice count per prompt length (4, 5, 7 or 8 slices per head: 64 / 80 / 112 / 128 blocks, bit-identical results, winner cross-checked bit-for-bit). It picks 4 slices at every length on the RTX 3060 (FINDINGS F24); more SMs may prefer more slices.

The decode GEMV is tuned the same way (10 variants: the shared-memory reference kernel and register-resident ones with 4-16 warps and 1-2 rows per warp, per matrix shape, over the model's real weights rotated so the L2 cache cannot serve them). Every variant must be bit-identical to the reference kernel on the real weights or the reference is used. See FINDINGS F28.

Shapes the tuner does not cover (N < 256, e.g. the 16- and 512-wide projections) use the baseline tile; so do GPUs where no variant fits. The decode path (one token) uses a separate GEMV kernel and is not tuned.

## The candidates

20 variants defined by one template in `kernels/ferrix.cu` (`gemm_tc_t`) and listed in `TC_VARIANTS` in `src/gpu.rs`: block tile BM x BN x BK, number of cp.async stages, warp layout, and a split-K factor (12 plain tiles and 8 split-K variants with 2-4 splits; split-K writes fp32 partials to a workspace and `splitk_reduce` adds them in fixed order). A variant is skipped on a GPU whose opt-in shared memory is smaller than `stages * (BM + BN) * (BK + 8) * 2` bytes. To add a variant: add a `TC_VARIANT(...)` line in the .cu file and a matching entry in `TC_VARIANTS`; the tuner and `gemm-tune` pick it up.

## Where to see it

| where | what |
|---|---|
| stderr on every load | `ferrix: GEMM autotune picked 21 tile choices for 7 shapes in 342 ms` |
| `ferrix autotune <model>` | prints the whole table (shape, M bucket, chosen tile, TFLOP/s, the four fastest candidates) and records it in `results/autotune.jsonl`, keyed by `<GPU>-<model>` |
| every `results/bench.jsonl` row | `gemm_tuning`: autotune time and, per shape and bucket, the chosen tile and the time of every candidate; `config.gemm` is `mma_bf16_autotuned` |
| `scan_choices` in the same rows / `autotune` output | the dn_scan slicing per prompt-length bucket with every candidate's time |
| `ferrix gemm-tune --m 64,128,300,512,1024` | offline sweep of all variants on the model's shapes at the M values given, with accuracy vs an f64 reference (`results/kernels.jsonl`) |
| `ferrix bench <model> --prompt-tokens 64,300,1024,4096,16384` | one model load, one row per prompt length (`<label>-p<P>`), each with 1 warm-up and `--reps` timed runs |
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

- The table is saved per GPU and kernel build and replayed when its fingerprint still matches (issue #36). The cache file name also hashes `TUNE_BUCKETS`, `SCAN_BUCKETS` and `SPLITK_MIN_M`, so a bucket change re-tunes instead of replaying a table with missing entries. M < 128 buckets are covered since 2026-12-18 (issue #55), but split-K is still allowed at M >= 128 only; removing it there is issue #61.
- Decode attention (one token) holds one fp32 score per key in dynamic shared memory, plus 1152 bytes static. The default 48 KB limit held it to 12000 keys; from 2026-12-18 `Engine::load` opts in to `4 * max_ctx` bytes and refuses a context the card cannot hold (about 24.5k keys on the RTX 3060, 99 KB opt-in). The kernel is still serial and gets slower with context (issue #31).
- Near-ties (within about 3%) can flip between runs because only the fastest of 3 launches is compared; the choice is recorded in each row so a speed difference between two rows can be traced to a different pick.
- Only GEMM tile shapes are tuned. The DeltaNet and attention kernels have fixed configurations; their block residency is reported by `kernel-info` (FINDINGS F18).
- Block rasterization and a fused (single-kernel) split-K reduction are not candidates yet (issue #35).
- The autotuner has only run on the RTX 3060. On another GPU the first run produces that GPU's table; commit the `results/autotune.jsonl` row to share it.
