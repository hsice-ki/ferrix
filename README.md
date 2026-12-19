# Ferrix

LLM inference engine in Rust and CUDA. Zero Python in the engine. NVIDIA only, CUDA 12.x. See `SPEC.md`.
Status: Qwen3.5-0.8B (bf16, safetensors) runs end to end; accuracy matches HF at bf16 noise level. Speed is a plain baseline, see `docs/PERF_LOG.md`.

## How to run

On gpu-server (Rust and CUDA PATH are set by the script for that call only):

```
scripts/run.sh generate ~/Desktop/models/Qwen3.5-0.8B-HF --prompt "The capital of France is" -n 32
```

Other commands (bench, verify, profile) and every measured field are described in `docs/MEASUREMENTS.md`. Ferrix tunes its GEMM tiles to the GPU at load: see `docs/AUTOTUNE.md`; mistakes and lessons are in `docs/FINDINGS.md`; speed history in `docs/PERF_LOG.md`; hardware-counter profiles in `docs/PROFILES.md`; compute-pipe utilization in `docs/COMPUTE.md`.
Test and reference harness (Python, not part of the engine) lives in `eval/`.

## Test suite (run after every change)

Needs a CUDA GPU, cargo, git and python3, a Hugging Face model folder, and a folder with one reference sub-folder per prompt (`fr p1 p2 p3 p4 med p5 p6 long`):

```
eval/suite.sh --model <HF model dir> --ref <reference dir> --speed
```

It builds the tree, runs the GPU self-tests, checks that 10 fresh processes give one logits hash, and compares logits and greedy output with `origin/main` on nine prompts. With `--speed` it also times 64, 1024 and 4096 tokens against the base. Results go to `target/suite-out/summary.txt`; the exit status is 0 only when every stage passes. Options are listed in the header of `eval/suite.sh`.
