# Ferrix

An LLM inference engine written in Rust and CUDA, with no Python in the engine. NVIDIA GPUs only, CUDA 12.x.
Ferrix measures your GPU when a model loads and picks its kernel variants (GEMM tiles, DeltaNet scan slicing, decode GEMV) from those measurements instead of from hard-coded values for one card.

Status: early. Qwen3.5 0.8B, 2B and 4B (bf16, safetensors) run end to end. Weights are bf16; the residual stream and the final logits run in fp32. On the nine suite prompts, the mean logit error against Hugging Face's fp32 model is 0.0089 for the 0.8B, 0.0100 for the 2B and 0.0069 for the 4B. Hugging Face's own bf16 model has 0.0137, 0.0130 and 0.0115.

## Speed

Tokens per second at batch 1 with bf16 weights, and in brackets the difference to llama.cpp b13562 (unmodified, the same weights as a bf16 GGUF, flash attention on, its best ubatch) on the same card. Measured with the code of [#100](https://github.com/hsice-ki/ferrix/pull/100); method and history are in [docs/PERF_LOG.md](docs/PERF_LOG.md).

| Prefill, prompt tokens | 0.8B, RTX 3060 | 0.8B, RTX 3050 | 2B, RTX 3060 | 2B, RTX 3050 |
|---|---|---|---|---|
| 64 | 6,916 (+17%) | 5,218 (+38%) | 3,495 (+6%) | 2,665 (+17%) |
| 512 | 13,897 (+57%) | 10,104 (+53%) | 6,472 (+29%) | 4,804 (+33%) |
| 4,096 | 15,006 (+38%) | 10,900 (+34%) | 6,988 (+16%) | 5,316 (+23%) |
| 16,384 | 13,404 (+30%) | 9,722 (+29%) | 6,545 (+12%) | 5,033 (+21%) |
| 32,768 | 11,599 (+31%) | 8,478 (+28%) | 6,306 (+19%) | 4,682 (+21%) |
| 65,536 | 9,128 (+33%) | 6,748 (+29%) | 5,473 (+21%) | 4,108 (+22%) |
| 131,072 | 6,382 (+33%) | 4,728 (+29%) | 4,350 (+27%) | 3,254 (+24%) |
| 262,016 | 3,939 (+37%) | 2,982 (+30%) | 3,065 (+38%) | 2,326 (llama.cpp does not fit) |

| Decode, tokens in front | 0.8B, RTX 3060 | 0.8B, RTX 3050 | 2B, RTX 3060 | 2B, RTX 3050 |
|---|---|---|---|---|
| 0 | 191.1 (+28%) | 125.4 (+17%) | 83.4 (+1%) | 53.5 (+2%) |
| 4,096 | 184.0 (+27%) | 121.7 (+17%) | 81.8 (+1%) | 52.8 (+2%) |
| 65,536 | 128.0 (+17%) | 82.9 (+11%) | 68.6 (+1%) | 43.8 (+1%) |
| 262,016 | 64.8 (+11%) | 41.7 (+6%) | 45.2 (+2%) | 28.8 (llama.cpp does not fit) |

The first launch of a model on a card times the kernels (31 s for the 0.8B and 57 s for the 2B on the RTX 3050; 23 s, 42 s and, for the 4B, 100 s on the RTX 3060); later launches replay the result.

## Requirements

- Linux x86_64 and an NVIDIA GPU with a recent driver.
- CUDA toolkit 12.x (tested with 12.9). CUDA 13 is not supported because it drops Pascal.
- A host compiler that nvcc accepts: `g++-12`, `g++-13` or `g++-14`.
- Rust (edition 2024) and cargo.
- A Hugging Face model folder in safetensors format (`config.json`, `tokenizer.json`, `model*.safetensors`).

## How to run

```
cargo build --release
cargo run --release -- generate /path/to/Qwen3.5-0.8B --prompt "The capital of France is" -n 32
```

The context is the model's full length (262,144 tokens) when it fits in the card's free memory, and the longest that fits otherwise; `--ctx N` allocates less. `--prompt-file F` reads the prompt from a file, for prompts too long for a command line.

`scripts/run.sh` does the same `cargo run --release --` call and puts cargo and CUDA on PATH for that call. `FERRIX_GPU=<index or UUID>` picks the GPU on a multi-GPU machine.

Other commands: `info`, `tokenize`, `bench`, `verify`, `autotune`, and the kernel self-tests `gemm-test`, `gemm-tune`, `deltanet-test`, `attn-test`, `kernel-info`. Every command and every measured field is described in [docs/MEASUREMENTS.md](docs/MEASUREMENTS.md).

## Which GPUs work

- Tested: RTX 3060 and RTX 3050 (sm_86).
- The tensor-core prefill path needs sm_80 or newer. Older GPUs fall back to a slower CUDA-core path.
- Volta, Turing, Pascal and consumer Blackwell are open work: issues [#67](https://github.com/hsice-ki/ferrix/issues/67), [#68](https://github.com/hsice-ki/ferrix/issues/68), [#70](https://github.com/hsice-ki/ferrix/issues/70), [#71](https://github.com/hsice-ki/ferrix/issues/71), [#72](https://github.com/hsice-ki/ferrix/issues/72), tracked in [#69](https://github.com/hsice-ki/ferrix/issues/69). If you have one of these cards, a run of the hardware probe or the benchmarks is useful.
- One GPU per process. Multi-GPU parallelism is planned, not built.

## Tests

Needs a CUDA GPU, cargo, git and python3, a Hugging Face model folder, and a folder with one reference sub-folder per prompt (`fr p1 p2 p3 p4 med p5 p6 long`; made with `eval/dump_reference.py`):

```
eval/suite.sh --model <HF model dir> --ref <reference dir> --speed
```

It builds the tree, runs the GPU self-tests, checks that 10 fresh processes give one logits hash, and compares logits and greedy output with `origin/main` on nine prompts. With `--speed` it also times 64, 1024 and 4096 tokens against the base. Results go to `target/suite-out/summary.txt`; the exit status is 0 only when every stage passes. Options are listed in the header of `eval/suite.sh`.

The Python in `eval/` is test and reference tooling. It is not part of the engine or its build.

## Documentation

| | |
|---|---|
| [SPEC.md](SPEC.md) | goals, scope and definition of done |
| [docs/MEASUREMENTS.md](docs/MEASUREMENTS.md) | commands, result rows, how to read a change |
| [docs/PERF_LOG.md](docs/PERF_LOG.md) | speed history, one entry per change |
| [docs/FINDINGS.md](docs/FINDINGS.md) | mistakes made and lessons learned |
| [docs/AUTOTUNE.md](docs/AUTOTUNE.md) | what the load-time tuner measures and picks |
| [docs/PROFILES.md](docs/PROFILES.md), [docs/COMPUTE.md](docs/COMPUTE.md), [docs/SCAN.md](docs/SCAN.md) | Nsight profiles, pipe utilization, DeltaNet scan analysis |

Measured results are committed in `results/*.jsonl`, one JSON row per run.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).
