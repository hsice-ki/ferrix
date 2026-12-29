# What Ferrix is meant to be

## Goal

A program that runs language models on NVIDIA cards as fast as the hardware allows, with answers as exact as the weights allow, on whatever card and with whatever memory a person has at home. Written in Rust and CUDA.

## Principles

1. **As fast as the card allows, on every card.** Kernels are chosen by measuring on the card at hand. The aim is to be at least as fast as llama.cpp in every case, and to say where that is not reached.
2. **Exact and repeatable.** The measure is Hugging Face's fp32 model. The output does not depend on how the work is divided.
3. **Nothing to set.** What the program can find out has no option.
4. **Honest limits.** What cannot be done is refused with a reason.
5. **No Python in the engine.** Not in the program, not in its build. Tests in `eval/` may use it.
6. **Local.** No accounts, no services, no data that leaves the machine.

## Scope

| In | Out |
|---|---|
| NVIDIA cards from Pascal (sm_60) on; consumer cards first | AMD, Apple, Intel, processors alone |
| Linux x86_64 | |
| CUDA 12.x | CUDA 13 as the only toolkit, as long as it cannot build for Pascal and Volta |
| One or two cards, also different ones | clusters |
| Qwen3.5 and Qwen4, dense and with experts; safetensors and GGUF | training and fine-tuning |
| Terminal, files, and a server for this machine | a server for the open internet (put a proxy with a login in front) |

The [README](README.md#what-runs) lists what runs today. Planned work is in the [issues](https://github.com/hsice-ki/ferrix/issues), among it: older and newer cards, faster answers for many requests, images.

## When something is done

1. `cargo build --release` works with no Python on the machine.
2. `eval/suite.sh` passes: same bits as before, or at least as close to Hugging Face in fp32.
3. It is at least as fast as before at every prompt length, or the loss is written down with a reason and an issue.
4. It is measured against llama.cpp where llama.cpp can do the same, and [docs/BENCHMARKS.md](docs/BENCHMARKS.md) says so.
5. The documentation says how to use it.
