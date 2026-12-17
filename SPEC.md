# SPEC: Ferrix

Status: DRAFT v2. TBD = unanswered, not a decision.

## Goal

Ferrix is an LLM inference engine written entirely in Rust and CUDA, with zero Python in the engine, for the owner. It starts on one RTX 3060 and is designed to adapt its kernels and parallelism to any NVIDIA GPU setup, so it uses as much of the available compute and memory bandwidth as theory allows.

## Users and platforms

- Users: the owner. Others: TBD.
- Run target: gpu-server (Linux, ssh `gpu-server`), 1x RTX 3060 12 GB, sm_86. Seen 2026-12-17: CUDA 12.9 at `/usr/local/cuda/bin/nvcc` (not on PATH), driver 580, rustup present at `~/.cargo/bin` but no default toolchain set (`rustup default stable` needed).
- Dev machine: Windows 11. Edit locally, sync with git, build and run on gpu-server.
- GPUs: NVIDIA only. AMD and Metal are out and will not be added.
- CUDA: 12.x only (currently 12.9). Never CUDA 13: it drops Pascal (P100, sm_60). Minimum target arch: sm_60. `cudarc` feature stays `cuda-12090`.
- Interface v1: CLI.

## Python rule

- Engine (the shipped binary, its build, its runtime): zero Python.
- Test suite, reference runs, benchmark harness: Python allowed, kept in a separate `tests/` or `eval/` area that the engine build never touches.

## Must have (v1)

1. Model: Qwen3.5-0.8B first (`~/Desktop/models/Qwen3.5-0.8B-HF`, bf16 safetensors). Then other Qwen models (2B, 4B seen on disk).
2. Architecture support for Qwen3.5: 24 layers, a 3:1 mix of linear-attention (Gated DeltaNet, conv kernel 4) and full-attention layers (gated output, head_dim 256, 8 heads, 2 KV heads), partial RoPE (0.25) with interleaved mrope, tied embeddings, vocab 248320. Text path only (vision config ignored in v1).
3. Weights: safetensors. GGUF is later.
4. Precision: full precision only (bf16 as stored). No quantized kernels in v1. [Reading of "full quant"; confirm.]
5. Tokenizer in Rust, matching the model's `tokenizer.json` and chat template.
6. Custom CUDA kernels called from Rust via `cudarc`. No fused/flash-attention kernels in v1.
7. KV cache for full-attention layers and recurrent state for linear-attention layers.
8. Sampling: greedy plus temperature, top-p, top-k. [TBD confirm.]
9. CLI: prompt in, streamed tokens out.
10. Kernels and launch config chosen from detected GPU properties (arch, SM count, shared memory, bandwidth), not hard-coded for the 3060. v1 does this for single GPU; the design must not block multi-GPU later.
11. Test and benchmark harness (see Definition of done).

## Non-goals (v1)

Later, tracked as GitHub issues: GGUF loading, quantized kernels, fused and flash-attention kernels, tensor/expert/pipeline/context parallelism, multi-GPU and mixed-GPU-generation setups, HTTP server, MoE models (Qwen 35B-A3B on disk), multimodal, speculative/MTP decoding.
Never: AMD, Metal.

## Name and branding

Ferrix. Repo and crate name: `ferrix`. (Local folder is still "Rust Engine".)

## Stack and hosting

- Rust + CUDA C++ (`.cu`, built by `nvcc` in `build.rs`, per-arch cubin/PTX; exact scheme TBD).
- `cudarc` for the driver API (try first; replace if it limits performance).
- Crates: use one only if it gives the fastest, leanest result; otherwise hand-write. Decide per component, record the reason. Candidates: `safetensors`, `tokenizers`, `serde_json`, `clap`.
- Local only. No cloud, no accounts.
- Models in `~/Desktop/models/<model>/` on gpu-server.
- VCS: git, HTTPS remote. Public GitHub repo `ferrix`: TBD (needs owner OK before creation).

## Settings

v1: `--model`, `--prompt`, sampling flags, max tokens. GPU arch, VRAM, SM count, and context fit are auto-detected and drive kernel and launch choices. No setting for anything the code can detect.

## Definition of done (v1)

1. `cargo build --release` on gpu-server succeeds with no Python on PATH.
2. Qwen3.5-0.8B generates coherent text for a fixed prompt via the CLI.
3. Accuracy: matches a reference engine. Plan: greedy token sequence identical to llama.cpp (and HF reference) over a fixed prompt set, plus per-layer or final-logit comparison within a bf16 tolerance. Exact tolerance: TBD.
4. Accuracy vs the model provider's published benchmark numbers: which benchmarks and how many: TBD.
5. Speed: decode and prefill tokens/s via `gpu-bench` against llama.cpp on the same model, same GPU, same prompt. Goal: match llama.cpp as closely as possible without fused kernels. Hard threshold: TBD.
6. `git ls-files` shows no Python in the engine tree.

## How to run

TBD. Target: one command that pushes, pulls on gpu-server, builds, and runs, e.g. `ssh gpu-server "cd ~/Desktop/ferrix && ~/.cargo/bin/cargo run --release -- --model ~/Desktop/models/Qwen3.5-0.8B-HF --prompt '...'"`.

## Open questions

See the list in chat.
