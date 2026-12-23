# Ferrix

An LLM inference engine written in Rust and CUDA, with no Python in the engine. NVIDIA GPUs only, CUDA 12.x.
Ferrix measures your GPU when a model loads and picks its kernel variants (GEMM tiles, DeltaNet scan slicing, decode GEMV) from those measurements instead of from hard-coded values for one card.

Status: early. Qwen3.5 0.8B, 2B and 4B (bf16, safetensors) run end to end. Weights are read as bf16 and multiplied in fp16; the residual stream, every total and the final logits are fp32. On the nine suite prompts, the mean logit error against Hugging Face's fp32 model is 0.0023 for the 0.8B, 0.0016 for the 2B and 0.0011 for the 4B. Hugging Face's own bf16 model has 0.0137, 0.0130 and 0.0115.

## Speed

Tokens per second at batch 1 with bf16 weights, and in brackets the difference to llama.cpp b13562 (unmodified, the same weights as a bf16 GGUF, flash attention on, its best ubatch) on the same card. Measured with the code of [#102](https://github.com/hsice-ki/ferrix/pull/102); method and history are in [docs/PERF_LOG.md](docs/PERF_LOG.md).

| Prefill, prompt tokens | 0.8B, RTX 3060 | 0.8B, RTX 3050 | 2B, RTX 3060 | 2B, RTX 3050 | 4B, RTX 3060 |
|---|---|---|---|---|---|
| 64 | 7,502 (+27%) | 5,490 (+45%) | 3,874 (+18%) | 2,761 (+21%) | 1,862 (+15%) |
| 512 | 16,504 (+86%) | 12,080 (+83%) | 8,029 (+60%) | 6,090 (+69%) | 3,456 (+41%) |
| 4,096 | 17,534 (+61%) | 12,460 (+53%) | 8,896 (+47%) | 6,444 (+49%) | 3,500 (+33%) |
| 16,384 | 15,256 (+48%) | 10,879 (+44%) | 8,375 (+44%) | 6,011 (+44%) | 3,194 (+29%) |
| 32,768 | 13,008 (+47%) | 9,360 (+42%) | 7,615 (+44%) | 5,454 (+40%) | 2,898 (+28%) |
| 65,536 | 9,912 (+44%) | 7,254 (+39%) | 6,440 (+43%) | 4,674 (+39%) | 2,408 (+27%) |
| 131,072 | 6,746 (+41%) | 4,982 (+36%) | 4,921 (+44%) | 3,614 (+37%) | does not fit |
| 262,016 | 4,082 (+41%) | 3,049 (+33%) | 3,332 (+50%) | 2,482 (llama.cpp does not fit) | does not fit |

| Decode, tokens in front | 0.8B, RTX 3060 | 0.8B, RTX 3050 | 2B, RTX 3060 | 2B, RTX 3050 | 4B, RTX 3060 |
|---|---|---|---|---|---|
| 0 | 192.1 (+28.4%) | 125.7 (+17.5%) | 83.5 (+1.5%) | 53.4 (+1.3%) | 38.2 (-0.4%) |
| 4,096 | 185.6 (+27.9%) | 122.0 (+17.0%) | 82.5 (+1.8%) | 52.7 (+1.3%) | 37.6 (-0.5%) |
| 65,536 | 128.8 (+18.2%) | 83.5 (+11.3%) | 68.7 (+1.3%) | 44.1 (+1.5%) | 30.7 (-0.2%) |
| 262,016 | 65.1 (+11.0%) | 41.8 (+5.9%) | 45.2 (+2.4%) | 28.9 (llama.cpp does not fit) | does not fit |

The first launch of a model on a card times the kernels (31 s for the 0.8B and 51 s for the 2B on the RTX 3050; 23 s, 38 s and, for the 4B, 88 s on the RTX 3060); later launches replay the result.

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
