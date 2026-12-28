# Measurements

Every run writes one JSON row so any change can be compared with any earlier one. Rows are keyed by `(label, kind)`: running again with the same label replaces the row, a new label adds one. Rows carry the git commit, a `dirty` flag (uncommitted changes in `src/`, `kernels/`, `build.rs`, `Cargo.toml`), the GPU, and which kernel module ran (`cubin sm_86` or `ptx compute_60 (JIT)`). Compare rows only when `dirty` is false.

Files (committed, see `docs/PERF_LOG.md` for the readable history):

- `results/bench.jsonl` speed rows (`kind: bench`) and llama.cpp reference rows (`kind: reference`)
- `results/accuracy.jsonl` accuracy rows (`kind: verify`)
- `results/kernels.jsonl` kernel self-test rows (`gemm-test`, `gemm-tune`, `deltanet-test`, `attn-test`, `kernel-info`)
- `results/census.jsonl` hardware pipe utilization per phase (`kind: census`, see `COMPUTE.md`)
- `results/timeline.jsonl` nsys decode timelines: GPU idle between kernels, gap distribution (`kind: timeline`)
- `results/autotune.jsonl` load-time autotune tables (GEMM tiles, DeltaNet scan slicing, decode GEMV) (`kind: autotune`), see `AUTOTUNE.md`

Read `FINDINGS.md` first: it lists the checks every number must pass and the mistakes already made.

## Commands (via `scripts/run.sh`, which is `cargo run --release --`)

```
bench    <model_dir> --label L [--prompt-tokens P[,P...]] [-n N] [--reps R]   # a list: one load, one row per length, labelled L-p<P>
gemm-test | deltanet-test | attn-test [--label L]   kernel accuracy (vs f64 host) + timing, random data
gemm-tune [--label L]                      all GEMM tile variants on the prefill shapes: GFLOP/s and accuracy
kernel-info [--label L]                    registers, spills, smem, resident blocks per SM for every tuned kernel
autotune <model_dir> [--label L]           run the load-time tuner, print and record the table
census <model_dir> --phase prefill|decode  run one phase inside the profiler region (for ncu / nsys capture; see COMPUTE.md). Decode runs the CUDA graph: nsys needs --cuda-graph-trace=node
pair-test <model> [layout ...]             two cards against the first of them: every token and fp32 logit bit for bit, one by one, in slots, with a flipped bit and with a card that stays away; then the speed of both
expert-test <model> <text file>            a model with experts: the logits of 160 tokens, bit for bit, with no expert on the card, with 37 places per layer and with all that fit; hit rate, copies and speed of each. Then rows of a prompt call against decode steps, a prompt of 600 tokens with four cuts and one of 2,600 with two, and the speed of prompts from the text file (16,384 tokens or more), with the first one after a load, for which nine other prompts stand in for earlier runs. A changed bit in RAM must be found and repaired. A model that guesses its next tokens (Qwen4) does the 160 tokens with guesses too, and answers five kinds of questions with and without them
#   layouts, also for FERRIX_PAR (tests only, the engine picks its own): one:<card>, pipe:<layers of the first card>, rows:<32nds of the rows on the first card>, both:<layers>:<32nds>, or only the first word
# dev overrides for A-B-A runs only (not user settings): FERRIX_GEMM=fp32 (CUDA-core kernel) or =tc64 (pin the 64x64x32 tile, no autotune), FERRIX_DELTANET=seq, FERRIX_ATTN=simple, FERRIX_DRAFT=0 (no guesses, and their layer is not loaded)
verify   <model_dir> <ref_dir> [--label L] [--slots N]   # N > 1: the kernels that a server with slots decodes a Q4_K_M file with
generate <model_dir> --prompt "..." | --prompt-file F [-n N] [--ctx N|auto] [--profile]   # auto: the full model context, or what fits
```

Speed protocol (from the `gpu-bench` rules): take the per-GPU lock (`flock /tmp/gpu-<uuid>.lock`), pin `CUDA_VISIBLE_DEVICES=<uuid>`, check the GPU is idle, wrap in `timeout`. `bench` does 1 warm-up run, then R timed runs (screening R=2, final R=5, A-B-A against the baseline), then one extra profiled run that is not part of the timings.

References: `eval/dump_reference.py` dumps HF activations (fp32 and bf16) into `eval/ref/<name>/`. These files are regenerated, not committed. llama.cpp is run with `llama-bench` on a bf16 GGUF converted from the same HF weights.

## Speed row (`bench`)

| field | meaning |
|---|---|
| `config` | model, prompt tokens P, generated tokens N, reps, ctx, `tmax` (largest prefill chunk), `chunk` (the prefill calls of the prompt in order, a list of [number of calls, tokens per call]; older rows hold the chunk schedule, a list of [first position, chunk] that starts at position 0), precision, `gemm` (`mma_fp16_autotuned`, `mma_fp16_64x64x32_s3` when pinned; `mma_bf16_*` in rows before 2026-12-23, or `fp32_tiled_64x64x16`), `deltanet` (`chunked64_fp32` or `recurrent_seq`), `attn` (`flash_mma_fp16_q32k32` or `simple_fp32`) |
| `prefill.ms`, `prefill.tok_s` | wall time from first token in to first generated token out, over R runs (n, mean, min, p50, p90, p99, max). Includes the first argmax and its host sync, i.e. time to first token |
| `prefill.launches` | kernel launches for the whole prefill |
| `prefill.host_enqueue_ms`, `decode.host_enqueue_ms` | host time to enqueue the forward pass (launch/scheduling cost on the CPU side), before blocking on the result |
| `prefill.gpu_span_ms`, `decode.gpu_span_ms` | GPU time from the first to the last kernel of a forward, from one event pair (no per-kernel events, so not inflated) |
| `*.wall_minus_gpu_span_ms` | wall time not covered by the GPU span: host sync, readback, work waiting to start |
| `decode.host_wait_ms_mean` | mean time blocked on the GPU after enqueue |
| `*.kernel_ms_sum_event_inflated` | sum of per-kernel event times from the profiled pass. Inflated by about 2 us per kernel (FINDINGS F6): use for ranking ops, never for gaps |
| `sanity_warnings` | automatic checks (impossible bandwidth, dirty tree, too few samples). Must be empty before a row is quoted |
| `decode.ms_per_tok` | wall time per decoded token (one forward plus argmax plus host read), distribution over all decoded tokens in all runs |
| `decode.tok_s` | 1000 / mean ms_per_tok |
| `decode.launches_per_tok` | kernel launches per decoded token (launch overhead indicator) |
| `decode.est_bytes_per_tok` | bytes that must move per token: all weight matrices once, the tied lm_head once, recurrent state read+write, KV read at mid context. An estimate from shapes, not a hardware counter |
| `decode.achieved_gb_s`, `bw_pct_peak` | est_bytes / ms_per_tok, and as a share of the card's peak memory bandwidth |
| `decode.roofline_ms_per_tok` | est_bytes / peak bandwidth: the fastest a purely bandwidth-bound decode could go |
| `gemm_tuning` | autotune time in ms and, for every (N x K @ M bucket), the chosen tile and every candidate's time in ms. Compare these between rows: different picks explain different speeds |
| `memory` | VRAM used after load and after the run (whole GPU, MiB), model load seconds |
| `experts` | only for a model with experts: experts that tokens picked, how many of them were not on the card (`misses`), and copies to the card, over all runs |
| `profile_run.{prefill,decode}.ops[]` | per op, from CUDA events in a separate profiled pass, prefill and decode kept apart: `calls`, `gpu_ms`, `share_pct`, `avg_us`, `bytes`, `gb_s`, `bw_pct_peak`, `gflop_s`, `fp32_pct_peak` |
| `gpu` | name, sm, SM count, clocks, bus width, smem, L2, VRAM, `peak_bw_gbs` (2 x mem clock x bus bytes; in bench rows the speed at which the tuner's decode kernel read the lm_head, when that is higher), `peak_fp32_tflops` (SMs x cores/SM x 2 x clock; cuda cores only, tensor cores not counted) |

Per-op `bytes` and `flops` are estimates from tensor shapes. Treat `bw_pct_peak` on tiny ops as meaningless (they are launch-latency bound). The 3060's real sustained bandwidth is below the spec peak, so 100% is not reachable.

## Accuracy row (`verify`)

For one prompt, Ferrix is compared with HF run in fp32 (truth) and HF run in bf16 (the precision of the weights).

| field | meaning |
|---|---|
| `layers[].ours_vs_fp32_rel_l2` | relative L2 error of the hidden state after each layer, Ferrix vs HF fp32. `verify` copies the state as fp32, unrounded (before 2026-12-24 it rounded to bf16, which alone costs 0.0017: layer values in older rows are not comparable) |
| `layers[].hfbf16_vs_fp32_rel_l2` | the same for HF bf16 vs HF fp32. This is the noise floor of bf16 itself; Ferrix rounds activations to fp16 and stays well below it |
| `layers[].ours_vs_hfbf16_rel_l2` | Ferrix vs HF bf16 directly |
| `*_max_abs` | max absolute difference |
| `logits.*` | last-token logits: rel L2, max abs, cosine, top-1 match, top-5 sets |
| `forced` | teacher forcing: HF fp32's greedy tokens are fed in, and the next-token distribution is compared at up to 32 `positions`, from the last prompt token on. `ours_vs_fp32` and `hfbf16_vs_fp32` (the floor) hold mean `kl` (KL(fp32 ‖ other) in nats), `kl_max` and `top1` (positions with fp32's top token). Present only when the references have `logits_forced.bin`; `verify` prints it as its own `forced:` line. `eval/suite.sh` fails when the mean KL grows over 3% or `top1` drops against a base that also prints it |
| `greedy` | 32 greedy tokens from Ferrix, HF fp32, HF bf16, and how many leading tokens agree. Free-running greedy diverges on near-ties even between HF bf16 and HF fp32, so a divergence is only a bug if the per-layer error is above the noise floor. A model with experts diverges sooner: near ties between experts set its logit error (FINDINGS F52) |

Layer capture runs only when the prompt fits one prefill call (`tmax` tokens). Longer prompts (the 1060-token `long` set) check the boundaries between calls through logits and greedy only.

Precision and what counts as accurate. Weights are read as bf16 and multiplied in fp16, and activations are stored in fp16. The residual stream, the final logits and every total are fp32; nothing is rounded to bf16. Accuracy is judged against HF fp32: mean logit error (`rel_l2`) over the nine suite prompts and greedy tokens that match fp32. HF bf16 is a rounded copy of the same math and can disagree with itself (4B prompt p2: its incremental decode and its full forward pick different tokens at an exact logit tie), so agreement with it is reported but does not gate. `eval/suite.sh` fails when greedy agreement with fp32 falls or the mean logit error rises more than 3% against the base build. Mean logit error against fp32, engine against HF bf16: 0.8B 0.0023 against 0.0137, 2B 0.0016 against 0.0130, 4B 0.0011 against 0.0115.

## Kernel rows (`gemm-test`, `deltanet-test`, `attn-test`)

Per shape (M,N,K): relative L2 error of the fp32 and tensor-core GEMM vs an f64 host reference on sampled outputs, the max difference between the two kernels in units of output RMS, time in ms, GFLOP/s, and `pass` (tensor-core error <= 0.0007). Rounding the output to fp16 costs about 0.0002, summing 64 products in fp16 about 0.0005. `deltanet-test` compares the chunked kernels with the recurrent kernel and the f64 reference on outputs and on the final state, including a state carried across two calls; `attn-test` compares the flash kernel with the simple kernel and the f64 reference on sampled rows, including nonzero `pos0`, short tails up to 65,000 keys deep, and one dominant key in front of 65,000 faint ones with small V (the row marked `p`). Its error limit is 0.0009; the fp16 sums cost up to 0.0007 and rounding the output 0.0002.

## Reading a change

1. Same label family, run `bench` before and after on the same commit base. Compare `decode.ms_per_tok.p50`, `prefill.ms.p50`, and the per-op rows in `profile_run`.
2. If decode got slower, `profile_run.ops` shows which op's `avg_us` or `bw_pct_peak` moved. If the ops did not move but wall did, look at `launches_per_tok` and `gpu_ms_sum` vs wall (launch gaps).
3. Run `gemm-test` for the kernel, then `verify` on at least the 9 reference prompts (`eval/compare.py agg`) after any kernel change; one prompt is not enough (FINDINGS F7).
4. Run `verify` after any kernel change. A layer whose `ours_vs_fp32` rises above `hfbf16_vs_fp32` points at the first broken kernel.

## Regression gate (`eval/regress.py`, issue #29)
`python eval/regress.py <candidate_label> <baseline_label> [--tol 0.03]` compares prefill p50 ms and decode ms/token p50 of two bench rows. It exits 1 if the candidate is more than `tol` slower, and refuses rows from a dirty tree or with sanity warnings. Accuracy mode: `python eval/regress.py --acc <tag> <base_tag> [--acc-tol 0.10]` checks the 9 prompt rows; WORSE if rel L2 grows past tol or greedy prefix shrinks; CHANGED if the greedy prefix moves either way (review, #50). Tested on real rows: scan-b build 2839989 vs a81c411 flags p6 CHANGED (32 vs 6).
Tests: same row vs itself passes; `--tol -0.5` fails (exit 1); unknown label fails; dirty row refused (`v8-B-new-p128`).

## Baselines per model and card (2026-12-20)

Measured on commit `1dbc73f` (weights bf16; residual stream, final logits and accumulators fp32) with `bench <model> --prompt-tokens P -n 128 --reps 3` (one warm-up per bench call). Each cell is the median of three bench calls. Cards: GeForce RTX 3050 8 GB (224 GB/s peak) and RTX 3060 12 GB (360 GB/s peak), both compute capability 8.6, driver 580.196.07, CUDA 12.9.

Prefill is prompt tokens per second. Decode is generated tokens per second, measured after a prompt of the stated length.

| Model | Card | Prefill 64 | Prefill 512 | Prefill 2048 | Prefill 8192 | Decode 64 | Decode 512 | Decode 2048 | Decode 8192 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5 0.8B | RTX 3050 | 4885 | 9434 | 9950 | 8955 | 120.9 | 120.4 | 119.4 | 113.9 |
| Qwen3.5 0.8B | RTX 3060 | 6213 | 13104 | 13692 | 12333 | 181.2 | 179.4 | 178.4 | 169.6 |
| Qwen3.5 2B | RTX 3050 | 2434 | 4478 | 4802 | 4600 | 51.2 | 51.1 | 50.9 | 49.9 |
| Qwen3.5 2B | RTX 3060 | 3081 | 6039 | 6412 | 6054 | 79.1 | 78.7 | 78.5 | 76.7 |
| Qwen3.5 4B | RTX 3050 | — | — | — | — | — | — | — | — |
| Qwen3.5 4B | RTX 3060 | 1398 | 2453 | 2503 | 2341 | 35.2 | 35.0 | 34.9 | 34.1 |

The 4B does not fit on the RTX 3050: its bf16 weights are 9.3 GB and the card has 8 GB.

Latency, derived from the table:

| Model | Card | Decode time per token (64-token prompt) | Time to first token, 2048-token prompt | Time to first token, 8192-token prompt |
|---|---|---|---|---|
| Qwen3.5 0.8B | RTX 3050 | 8.3 ms | 0.21 s | 0.91 s |
| Qwen3.5 0.8B | RTX 3060 | 5.5 ms | 0.15 s | 0.66 s |
| Qwen3.5 2B | RTX 3050 | 19.5 ms | 0.43 s | 1.78 s |
| Qwen3.5 2B | RTX 3060 | 12.6 ms | 0.32 s | 1.35 s |
| Qwen3.5 4B | RTX 3060 | 28.4 ms | 0.82 s | 3.50 s |

Decode limit. Decode reads every weight once per token, so its ceiling is card bandwidth divided by bytes read per token (`decode.est_bytes_per_tok`, from the shapes):

| Model | Bytes per token | Limit on RTX 3050 | Limit on RTX 3060 | Measured at 64 (3050 / 3060) | Share of limit (3050 / 3060) |
|---|---|---|---|---|---|
| Qwen3.5 0.8B | 1.54 GB | 145 tok/s | 233 tok/s | 120.9 / 181.2 | 83% / 78% |
| Qwen3.5 2B | 3.87 GB | 58 tok/s | 93 tok/s | 51.2 / 79.1 | 88% / 85% |
| Qwen3.5 4B | 8.63 GB | — | 42 tok/s | — / 35.2 | — / 84% |

Prefill FLOP rate. Achieved TFLOP/s at a 512-token prompt is prefill tok/s times layer FLOPs per token (0.8B 1.035 GFLOP, 2B 2.85, 4B 7.36). This leaves out attention scores and the lm_head:

| Model | RTX 3050 | RTX 3060 |
|---|---|---|
| Qwen3.5 0.8B | 9.8 TFLOP/s | 13.6 TFLOP/s |
| Qwen3.5 2B | 12.8 TFLOP/s | 17.2 TFLOP/s |
| Qwen3.5 4B | — | 18.1 TFLOP/s |

Earlier `gemm-test` ceilings (not re-measured in this pass): 12.6 TFLOP/s on the RTX 3050 and 19.5 on the RTX 3060. The 2B on the RTX 3050 reaches 12.8, above its ceiling, so that ceiling is not a hard limit for these shapes. Re-measure it before quoting a percentage of peak for prefill.

Caveats:

- The decode limits use peak bandwidth, so 100% is not reachable. Shares of limit are estimates.
- 0.8B against the earlier bf16-residual baseline (commit `df8c091`, same protocol): prefill is 0.7 to 1.3% lower at every length (largest gap RTX 3050 at 2048 and 8192 tokens, 9950 against 10080 and 8955 against 9073) except the RTX 3060 at 64 tokens (+0.7%). Decode is within 0.4% on both cards. That is the whole cost of the fp32 residual stream and fp32 logits.
- Run one card at a time for prefill numbers. Running both cards together lowered the RTX 3060 0.8B prefill by up to 2.4% at 8192 tokens.
- 2B and 4B were measured at 64 to 8192 prompt tokens. Their output checks cover only the nine suite prompts (up to 1060 tokens).
