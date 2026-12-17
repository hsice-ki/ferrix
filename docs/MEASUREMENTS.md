# Measurements

Every run writes one JSON row so any change can be compared with any earlier one. Rows are keyed by `(label, kind)`: running again with the same label replaces the row, a new label adds one. Rows carry the git commit, a `dirty` flag (uncommitted changes in `src/`, `kernels/`, `build.rs`, `Cargo.toml`), the GPU, and which kernel module ran (`cubin sm_86` or `ptx compute_60 (JIT)`). Compare rows only when `dirty` is false.

Files (committed, see `docs/PERF_LOG.md` for the readable history):

- `results/bench.jsonl` speed rows (`kind: bench`) and llama.cpp reference rows (`kind: reference`)
- `results/accuracy.jsonl` accuracy rows (`kind: verify`)

## Commands (on gpu-server, via `scripts/run.sh`)

```
bench    <model_dir> --label L [--prompt-tokens P] [-n N] [--reps R]
verify   <model_dir> <ref_dir> [--label L]
generate <model_dir> --prompt "..." [-n N] [--ctx N] [--profile]
```

Speed protocol (from the `gpu-bench` rules): take the per-GPU lock (`flock /tmp/gpu-<uuid>.lock`), pin `CUDA_VISIBLE_DEVICES=<uuid>`, check the GPU is idle, wrap in `timeout`. `bench` does 1 warm-up run, then R timed runs (screening R=2, final R=5, A-B-A against the baseline), then one extra profiled run that is not part of the timings.

References: `eval/dump_reference.py` dumps HF activations (fp32 and bf16) into `eval/ref/<name>/`. These files are regenerated, not committed. llama.cpp is run with `llama-bench` on a bf16 GGUF converted from the same HF weights.

## Speed row (`bench`)

| field | meaning |
|---|---|
| `config` | model, prompt tokens P, generated tokens N, reps, ctx, `tmax` (prefill chunk), precision |
| `prefill.ms`, `prefill.tok_s` | wall time from first token in to first generated token out, over R runs (n, mean, min, p50, p90, p99, max). Includes the first argmax and its host sync, i.e. time to first token |
| `prefill.launches` | kernel launches for the whole prefill |
| `decode.ms_per_tok` | wall time per decoded token (one forward plus argmax plus host read), distribution over all decoded tokens in all runs |
| `decode.tok_s` | 1000 / mean ms_per_tok |
| `decode.launches_per_tok` | kernel launches per decoded token (launch overhead indicator) |
| `decode.est_bytes_per_tok` | bytes that must move per token: all weight matrices once, the tied lm_head once, recurrent state read+write, KV read at mid context. An estimate from shapes, not a hardware counter |
| `decode.achieved_gb_s`, `bw_pct_peak` | est_bytes / ms_per_tok, and as a share of the card's peak memory bandwidth |
| `decode.roofline_ms_per_tok` | est_bytes / peak bandwidth: the fastest a purely bandwidth-bound decode could go |
| `memory` | VRAM used after load and after the run (whole GPU, MiB), model load seconds |
| `profile_run.ops[]` | per op, from CUDA events in a separate profiled pass (prefill and decode combined): `calls`, `gpu_ms`, `share_pct`, `avg_us`, `bytes`, `gb_s`, `bw_pct_peak`, `gflop_s`, `fp32_pct_peak` |
| `profile_run.gpu_ms_sum` | sum of kernel GPU time. Wall time minus this is launch gaps and host sync |
| `gpu` | name, sm, SM count, clocks, bus width, smem, L2, VRAM, `peak_bw_gbs` (2 x mem clock x bus bytes), `peak_fp32_tflops` (SMs x cores/SM x 2 x clock; cuda cores only, tensor cores not counted) |

Per-op `bytes` and `flops` are estimates from tensor shapes. Treat `bw_pct_peak` on tiny ops as meaningless (they are launch-latency bound). The 3060's real sustained bandwidth is below the spec peak, so 100% is not reachable.

## Accuracy row (`verify`)

For one prompt, Ferrix is compared with HF run in fp32 (truth) and HF run in bf16 (the precision Ferrix runs at).

| field | meaning |
|---|---|
| `layers[].ours_vs_fp32_rel_l2` | relative L2 error of the hidden state after each layer, Ferrix vs HF fp32 |
| `layers[].hfbf16_vs_fp32_rel_l2` | the same for HF bf16 vs HF fp32. This is the noise floor of bf16 itself. Ferrix is good when its error is about this size |
| `layers[].ours_vs_hfbf16_rel_l2` | Ferrix vs HF bf16 directly |
| `*_max_abs` | max absolute difference |
| `logits.*` | last-token logits: rel L2, max abs, cosine, top-1 match, top-5 sets |
| `greedy` | 32 greedy tokens from Ferrix, HF fp32, HF bf16, and how many leading tokens agree. Free-running greedy diverges on near-ties even between HF bf16 and HF fp32, so a divergence is only a bug if the per-layer error is above the noise floor |

Layer capture runs only when the prompt fits one chunk (512 tokens). Longer prompts (the 1060-token `long` set) check chunk boundaries through logits and greedy only.

## Reading a change

1. Same label family, run `bench` before and after on the same commit base. Compare `decode.ms_per_tok.p50`, `prefill.ms.p50`, and the per-op rows in `profile_run`.
2. If decode got slower, `profile_run.ops` shows which op's `avg_us` or `bw_pct_peak` moved. If the ops did not move but wall did, look at `launches_per_tok` and `gpu_ms_sum` vs wall (launch gaps).
3. Run `verify` after any kernel change. A layer whose `ours_vs_fp32` rises above `hfbf16_vs_fp32` points at the first broken kernel.
