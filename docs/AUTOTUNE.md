# Autotune

Ferrix picks its kernels by timing the candidates on the GPU it is running on: the tile shape of every prefill matrix multiplication, the slicing of the DeltaNet scan, the decode matrix-vector kernels, and how a prompt is cut into prefill calls. This is a known, visible part of every run, not a hidden setting.

## What it does

When a model loads for the first time on a card (45 s for the 0.8B model and 74 s for 2B on the RTX 3050; 34 s, 55 s and, for 4B, 54 s on the RTX 3060; later loads replay the result from the cache) Ferrix finds every distinct weight shape used by the prefill GEMMs (N x K) and, for each, 27 prompt-size buckets (`TUNE_BUCKETS` in `src/model.rs`: M = 16 to 512 in steps of 16 or 32, then 640, 768, 896, 960, 1024, 1280, 1536, 1792 and 2048, and four more up to 4096 on cards that run such calls; a call with t rows uses the smallest bucket >= t). A prompt runs as one or more prefill calls (see "Prefill calls" below); two calls of 1024 tokens have 1024 rows each. For every bucket it times each tile variant that fits the GPU's shared memory, using the real weights and random activations:

1. one warm-up launch each, then 7 rounds that time every candidate once (CUDA events; a tile that is more than 25% behind the fastest one in the first two rounds is not timed again); the medians are compared, and another tile must beat the reference tile by 2%;
2. only plain tiles are candidates (`kpart_allowed`), at every M. A split-K tile sums K in another order, so it would change the bits of every prompt that picked it, and the K order would depend on the chunk size (#61).
3. the fastest candidate runs once more and its full output must match the reference tile (64x64x32, 3 stages) bit for bit. If it does not, the reference is used and `fell_back_to_baseline` is set in the record. Every plain tile matches: `gemm-var` checks each one at each bucket up to 2048 and at 4096 (see FINDINGS F16).

The tuner also picks the layout of the DeltaNet scan per call length: 3 to 8 column slices per head, and for 8 slices also a kernel with 2 rows per thread instead of 4 (7 kernels, 48 to 128 blocks for 16 heads, bit-identical results, winner cross-checked bit-for-bit). It picks 4 slices at every length on the RTX 3050 and RTX 3060 (FINDINGS F24); the others are for cards with more SMs (F43).

The decode GEMV is tuned the same way (22 kernels: the shared-memory reference kernel, 8 register-resident ones for any K, and 13 built for one K of 1024, 2048, 2560, 3584 or 4096, with 4-16 warps and 1-2 rows per warp; 11 to 13 of them fit a given matrix. They are timed per matrix shape, over the model's real weights rotated so the L2 cache cannot serve them). Every variant must be bit-identical to the reference kernel on the real weights or the reference is used. See FINDINGS F28.

The quantized matrices of a GGUF file have candidates of their own. Prefill has the 25 tiles of `Q_TILES` in `src/gpu.rs` (11 for one matrix, 7 for gate and up with SwiGLU, 7 for three matrices with the same input), timed per launch, weight type and prompt-size bucket. Decode of a Q4_K_M file with one slot has two kernels with 1, 2, 3 or 128 blocks per SM (`Q_VARIANTS`). With more slots it runs `qt_gemv`, `qt_gemv3` and `qt_swiglu`, which have one tile each and are not tuned. Decode of a Q8_0 file has one kernel per K for any number of slots (`Q8_KERNELS`), timed with 1, 2 and 3 blocks per SM. The table names such a launch by its matrices, for example `Q5K:6144+Q4K:2048+F16:32x2048`. The rule is the same: the winner must give the bits of the first candidate.

Every prefill GEMM is covered, down to the 32- and 64-wide multiply that computes the DeltaNet's a and b together (`lin.in_ab`). A GPU where no variant fits uses the baseline tile. A GPU without tensor cores (before Ampere) tunes nothing: it runs the CUDA-core kernels. A model with experts tunes its tiles, scan and decode kernels like the others, but not the lengths of its prefill calls: their times depend on the experts that are on the card. It reads the longest calls that it can, because one copy of an expert then serves the most tokens.

## The candidates

54 variants defined by one template in `kernels/ferrix.cu` (`gemm_tc_t`) and listed in `TC_VARIANTS` in `src/gpu.rs`: block tile BM x BN x BK, number of cp.async stages, warp layout, and a split-K factor (46 plain tiles and 8 split-K variants with 2-4 splits; split-K writes fp32 partials to a workspace and `splitk_reduce` adds them in fixed order). A variant is skipped on a GPU whose opt-in shared memory is smaller than `stages * (BM + BN) * (BK + 8) * 2` bytes. To add a variant: add a `TC_VARIANT(...)` line in the .cu file and a matching entry in `TC_VARIANTS`; the tuner and `gemm-tune` pick it up.

## Prefill calls (issues #81, #31, #101)

A prefill call takes at most 2,048 tokens on a card with up to 28 SMs and 4,096 on a larger one (`call_cap`; less where memory is short, see "Cards with more SMs"), so a longer prompt is cut into several. How long a call takes does not grow evenly with its tokens: the blocks of the kernels fill the card's SMs in waves, and a size that leaves the last wave half empty wastes time. Which sizes are good depends on the card. Attention also gets slower the deeper a call starts in the prompt, more so for some sizes than for others. So the tuner measures the calls, and the engine then finds the fastest cut for each prompt:

1. `autotune_calls` times a prefill call of every multiple of 64 tokens (`CHUNK_STEP`) up to that limit on the model's own weights: one warm-up, then the median of 7 rounds (3 above 1,024 tokens), with the sizes interleaved;
2. the attention kernel is timed alone at every size, with no context and with 8,192 tokens of it (`CHUNK_DEEP`), on copies of the probe's own keys and values. Attention time grows linearly with depth, so the two times give what every 1,024 tokens in front of a call add to it. The sizes whose time grows least with depth (within 5% of the best) are timed again back to back, 0.2 s each, twice in opposite order: a long prompt runs the card at its power limit, and there the sizes that keep it busiest lose the most clock (F44);
3. calls of every size must give the logits of 512-token calls (`CHUNK_REF`) bit for bit. If one does not, no times are kept and prompts are cut into 512-token calls;
4. for each prompt, `plan_calls` adds these times up and picks the cheapest list of calls that covers it (dynamic programming over steps of 64 tokens, 0.2 ms for a 262,144-token prompt). A prompt never ends in a call of under 64 tokens.

The times are stored in the tune table as `gemm_tuning.prefill_calls`, so a replayed table gives the same cuts.

Until 2026-12-23 the tuner chose one chunk size per depth, by the time of a 2,048-token prompt. 640 and 960 do not divide 2,048, so their prompts ended in a 128-token call and looked about 3% slower than they are. The RTX 3050 therefore ran at 1,024 or 896 tokens where 640 is up to 2.6% faster (FINDINGS F42). Calls were also limited to 1,024 tokens on every card.

Why the cut cannot change the output: every tile is plain (K order fixed, #77), so a row's bits do not depend on the call's M; calls are multiples of 64, so the DeltaNet blocks start at the same absolute positions in every cut; and no prompt ends in a call of under 64 tokens, because calls of under 16 tokens run other kernels (F39). `ferrix chunk-test <model>` checks every multiple of 64 up to 1,024, eight longer calls up to 4,096 and a cut that uses all sizes in turn, on prompts of 1000, 2048, 2049, 2057, 8192, 8201 and 32,773 tokens, and `eval/suite.sh` runs it.

| control | effect |
|---|---|
| (nothing) or `--chunk auto` | time the calls at load (or replay the stored times) and cut every prompt the fastest way |
| `--chunk N` | calls of N tokens (a multiple of 64, at most 4096; the buffers grow with it, and calls above the card's own limit run the kernels picked for that limit) for `generate`, `verify`, `bench`, the profiler; no timing, no cache write |
| `FERRIX_TUNE_FILE=<table>` | replays the times stored in the table (512-token calls if the table has none) |

Calls that the tuner picked on the two development cards (2026-12-23):

| prompt tokens | 0.8B, RTX 3050 | 0.8B, RTX 3060 | 2B, RTX 3050 | 2B, RTX 3060 | 4B, RTX 3060 |
|---|---|---|---|---|---|
| 1,024 | 1024 | 1024 | 1024 | 640 + 384 | 1024 |
| 2,048 | 128 + 1920 | 384 + 1664 | 1152 + 896 | 384 + 1664 | 2 x 1024 |
| 8,192 | 1792 + 2 x 1920 + 2 x 1280 | 1536 + 4 x 1664 | 1152 + 3 x 1920 + 1280 | 2 x 1664 + 1280 + 2 x 1792 | 8 x 1024 |
| 65,536 | 3 x 1792 + 4 x 1920 + 41 x 1280 | 6 x 1664 + 17 x 1792 + 28 x 896 | 1536 + 6 x 1920 + 11 x 1280 + 60 x 640 | 2 x 1664 + 1280 + 19 x 1792 + 30 x 896 | 64 x 1024 |

## Two cards (issue #53)

Each of two cards tunes itself for its own part of the model and keeps its own table. The layout is chosen before that, at every load, by `plans` in `src/multi.rs`: from the free memory and data-sheet speed of both cards and from the measured time of an exchange between them, it estimates the context and the time of a 1,024-token prompt with a 256-token answer for one card, for every cut by layers, by rows, and for prompts by layers with answers by rows. On the two development cards the estimates were at most 3% off. If the best layouts with one card and with two are within 20% of each other, both are loaded and timed once. The result is kept beside the tuning table of the first card, in a file whose name ends in `with-<second card>.json`; delete it to time again.

## Cards with more SMs (issue #92)

The engine is developed on cards with 20 and 28 SMs. Nothing in it is chosen from a list of cards. This is what follows the card it runs on:

| part | how it follows the card |
|---|---|
| longest prefill call | 2,048 tokens up to 28 SMs, 4,096 above (an A100 has 108). The kernels split a call into blocks by tokens: 1,024 tokens give the attention kernel 64 blocks on the 0.8B and 2B, too few for 108 SMs. The limit is halved, down to 1,024, while the buffers would leave no room for the model's full context (the 4B on 12 GB) |
| how a prompt is cut | measured: every call size up to the limit is timed, so a size that fills the waves of 110 or 122 SMs wins by itself |
| tiles, fused gate + up, decode kernels, scan slices | measured on the card, for calls up to the same limit |
| tune table | the file name holds the card's name, SM count and compute capability, so two cards of one name with different SM counts keep separate tables |
| roofline in `bench` | the peak computed from clock and bus width, or the speed at which the tuner's decode kernel read the lm_head when that is higher. Some cards read faster than their clock says |

**Checked without such a card (2026-12-23).** A unit test walks 1 to 300 SMs and checks the call limit, the buckets and the cuts. A build that treats an RTX card as a large one (calls of up to 4,096 tokens, the kernels compiled for sm_80) ran on the RTX 3050: self-tests, the 0.8B accuracy sweep, the 2B accuracy set and 0.8B prompts of 30,000 to 240,000 tokens. Logits and output were the same as with the normal build. Speed on cards with more than 28 SMs has not been measured.

**The next limit on such cards is the DeltaNet scan.** It walks the prompt in steps of 64 tokens, one after another, so more SMs do not shorten it. With one block per SM, 1,024 tokens take 220 to 285 us per layer at the clock of the RTX 3060, depending on the layout (F43). Scaled from the profile of the RTX 3060, it would be about half of the 0.8B's prefill time on an A100 (an estimate, not a measurement). Issue #60 is about running the steps in parallel.

## Where to see it

| where | what |
|---|---|
| stderr when the kernels are timed (first launch on a card) | `ferrix: prefill chunk times (64: 9.19 ms, +0.617 ms per 1024 of depth; 128: 12.35 ms, +0.621 ms per 1024 of depth; ...)` and `ferrix: GEMM autotune picked 216 tile choices for 8 shapes in 44719 ms` |
| `ferrix autotune <model>` | prints the whole table (shape, M bucket, chosen tile, TFLOP/s, the four fastest candidates) and records it in `results/autotune.jsonl`, keyed by `<GPU>-<model>` |
| every `results/bench.jsonl` row | `gemm_tuning`: autotune time and, per shape and bucket, the chosen tile and the time of every candidate; `config.gemm` is `mma_fp16_autotuned` |
| `scan_choices` in the same rows / `autotune` output | the dn_scan slicing per prompt-length bucket with every candidate's time |
| `ferrix gemm-tune --m 64,128,300,512,1024` | offline sweep of all variants on the model's shapes at the M values given, with accuracy vs an f64 reference (`results/kernels.jsonl`) |
| `ferrix bench <model> --prompt-tokens P --chunk N\|auto` | one model load and one row per run (`--label`), with 1 warm-up and `--reps` timed runs; `--prompt-tokens` takes a comma list (one load, one row per length, labelled `<label>-p<P>`). It prints the calls of the prompt (`chunks 3x640 1x128`) and stores them in `config.chunk` |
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

- The table is saved per GPU, per model shape and per code of the kernels that the tuner times (`tuned_code` in `src/model.rs` reads it from the compiled file; another kernel may change without a new table, issue #124), and replayed when its fingerprint still matches (issues #36 and #24). The file name carries the model shape (hidden, FFN, layers, heads, linear heads), so a 0.8B table is never replayed for 2B or 4B and each model keeps its own file. The cache file name also hashes `TUNE_BUCKETS`, `SCAN_BUCKETS`, the longest call and `TUNE_RULES` (a number that goes up when the tuner's rules change), so a change re-tunes instead of replaying a table with missing entries. M < 128 buckets are covered (issue #55). Split-K tiles are not candidates: plain tiles only, at every M, so the K order does not depend on the picks (issue #61, closed by #77).
- The prefill calls are timed on the model's own weights, and that takes about a third of the autotune time printed at the first load. Later loads replay the table.
- Context length: the KV cache is sized at load for the model's full context (262,144 tokens for Qwen3.5), or for as much of it as the free VRAM holds; `--ctx N` allocates less. Prefill runs the flash attention kernel and decode the split-KV pair, and neither has a length limit. The simple kernel keeps one fp32 score per key in shared memory, so next to the flash kernel it only runs for prompts of 2 to 15 tokens and for decode up to 256 keys (issue #31). Without the flash kernel (before Ampere, or `FERRIX_ATTN=simple`) the shared memory of the card is still the limit, and a longer context is refused at load.
- Near-ties can flip between runs, although the medians of 7 rounds are compared; the choice is recorded in each row so a speed difference between two rows can be traced to a different pick.
- The fused gate + up multiply and the dn_scan slices are tuned; `dn_chunk`, the convolution and the attention kernels have one fixed layout. Their block residency is reported by `kernel-info` (FINDINGS F18). The tuner prints no times for the fused multiply's candidates, only the choice.
- Block rasterization and a fused (single-kernel) split-K reduction are not candidates yet (issue #35).
- The autotuner has run on the RTX 3060 and the RTX 3050. On another GPU the first run produces that GPU's table; commit the `results/autotune.jsonl` row to share it.
