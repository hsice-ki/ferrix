# GEMM autotune

Ferrix picks the tensor-core GEMM tile shape for each prefill matrix multiplication by timing the candidates on the GPU it is running on. This is a known, visible part of every run, not a hidden setting.

## What it does

When a model loads (once per process, 0.2-0.35 s on the RTX 3060) Ferrix finds every distinct weight shape used by the prefill GEMMs (N x K, N >= 256) and, for each, three prompt-size buckets (M = 128, 256, 512 tokens; a call with t tokens uses the smallest bucket >= t, anything below 128 uses 128). For every bucket it times each tile variant that fits the GPU's shared memory, using the real weights and random activations:

1. one warm-up launch, then the fastest of 3 timed launches (CUDA events);
2. the fastest variant is run once more and its full output is compared with the baseline tile (64x64x32, 3 stages). If the relative L2 difference is above 3e-3 the baseline is used instead and `fell_back_to_baseline` is set in the record. (All current variants are bit-identical to the baseline, see FINDINGS F16.)

Shapes the tuner does not cover (N < 256, e.g. the 16- and 512-wide projections) use the baseline tile; so do GPUs where no variant fits. The decode path (one token) uses a separate GEMV kernel and is not tuned.

## The candidates

12 tile shapes defined by one template in `kernels/ferrix.cu` (`gemm_tc_t`) and listed in `TC_VARIANTS` in `src/gpu.rs`: block tile BM x BN x BK, number of cp.async stages, and warp layout. A variant is skipped on a GPU whose opt-in shared memory is smaller than `stages * (BM + BN) * (BK + 8) * 2` bytes. To add a variant: add a `TC_VARIANT(...)` line in the .cu file and a matching entry in `TC_VARIANTS`; the tuner and `gemm-tune` pick it up.

## Where to see it

| where | what |
|---|---|
| stderr on every load | `ferrix: GEMM autotune picked 21 tile choices for 7 shapes in 342 ms` |
| `ferrix autotune <model>` | prints the whole table (shape, M bucket, chosen tile, TFLOP/s, the four fastest candidates) and records it in `results/autotune.jsonl`, keyed by `<GPU>-<model>` |
| every `results/bench.jsonl` row | `gemm_tuning`: autotune time and, per shape and bucket, the chosen tile and the time of every candidate; `config.gemm` is `mma_bf16_autotuned` |
| `ferrix gemm-tune` | offline sweep of all variants on the model's shapes with accuracy vs an f64 reference (`results/kernels.jsonl`) |
| `ferrix kernel-info` | registers, spills, shared memory and resident blocks per SM for every tuned kernel |

Dev overrides for A-B-A runs (not user settings): `FERRIX_GEMM=tc64` pins the baseline tile and skips tuning, `FERRIX_GEMM=fp32` uses the CUDA-core kernel.

## Choices on the RTX 3060 (M = 512; `results/autotune.jsonl` has the rest)

| GEMM | N x K | tile | TFLOP/s |
|---|---|---|---|
| `lin.in_qkv` | 6144 x 1024 | 128x64x32_s3 | 22.3 |
| MLP gate / up | 3584 x 1024 | 128x64x32_s3 | 22.5 |
| `attn.q_proj` | 4096 x 1024 | 128x64x32_s3 | 21.2 |
| `lin.in_z` | 2048 x 1024 | 64x64x32_s3 | 19.5 |
| MLP down | 1024 x 3584 | 64x64x32_s4 | 18.1 |
| `lin.out_proj` / `attn.o_proj` | 1024 x 2048 | 64x64x32_s4 | 18.0 |

## Limits and open questions

- The table is recomputed at every load and not saved (issue #36: persist per GPU/driver/kernel hash, tune lazily, cover M < 128).
- Near-ties (within about 3%) can flip between runs because only the fastest of 3 launches is compared; the choice is recorded in each row so a speed difference between two rows can be traced to a different pick.
- Only GEMM tile shapes are tuned. The DeltaNet and attention kernels have fixed configurations; their block residency is reported by `kernel-info` (FINDINGS F18).
- Split-K and block rasterization are not candidates yet (issue #35).
- The autotuner has only run on the RTX 3060. On another GPU the first run produces that GPU's table; commit the `results/autotune.jsonl` row to share it.
