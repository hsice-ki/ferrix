# SPEC: Ferrix

## Goal

Ferrix is an LLM inference engine written in Rust and CUDA, with no Python in the engine. It started on one RTX 3060 and is designed to adapt its kernels and parallelism to any NVIDIA GPU setup, so it uses as much of the available compute and memory bandwidth as theory allows.

## Platforms

- NVIDIA GPUs only. AMD and Metal are out of scope and will not be added.
- Linux x86_64. The reference test machine has one RTX 3060 12 GB (sm_86), CUDA 12.9 and driver 580.
- CUDA 12.x only (currently 12.9). Never CUDA 13: it drops Pascal (P100, sm_60). Minimum target arch: sm_60. The `cudarc` feature stays `cuda-12090`.
- Interface: CLI.

## Python rule

- Engine (the shipped binary, its build, its runtime): no Python.
- Test suite, reference runs and benchmark harness: Python is allowed, kept in `eval/`, which the engine build never touches.

## In scope

1. Model: Qwen3.5-0.8B first (bf16 safetensors), then other Qwen3.5 sizes (see issue #24), then Qwen3.5-35B-A3B, whose experts do not fit the card (issue #109).
2. Qwen3.5 architecture: 24 layers, a 3:1 mix of linear-attention (Gated DeltaNet, conv kernel 4) and full-attention layers (gated output, head_dim 256, 8 heads, 2 KV heads), partial RoPE (0.25) with interleaved mrope, tied embeddings, vocab 248320. Text path only.
3. Weights: safetensors, or one GGUF file for Qwen3.5 2B Q4_K_M (Q4_K, Q5_K, Q6_K and Q8_0 tensors). Config and tokenizer come from the GGUF file. Experts (Q4_K, Q5_K, Q6_K) stay in the host's memory, with copies of the most used ones on the GPU. Those that are not there run on the CPU. Both multiply in fp32 with the same operations in the same order, so the bits do not depend on where one runs.
4. Precision: weights are read as bf16 and run as fp16 (exact except for values below 2^-17). Activations and the KV cache are fp16; the residual stream, every total and the final logits are fp32. Q4_K, Q5_K and Q6_K weights stay quantized on the GPU: decode multiplies them in fp32 and prefill unpacks them to fp16 tile by tile. The two Q8_0 matrices are unpacked to fp16 at load, and so is every matrix on a card without tensor cores.
5. Tokenizer in Rust, matching the model's `tokenizer.json`.
6. Custom CUDA kernels called from Rust through `cudarc`.
7. KV cache for the full-attention layers and recurrent state for the linear-attention layers.
8. Kernels and launch configuration chosen from the detected GPU (architecture, SM count, shared memory, bandwidth) and from measurements taken at load, not hard-coded for one card. Today this works for one GPU and for two different ones; the design must not block more.
9. Test and benchmark harness (see Definition of done).

## Not yet built

Tracked as GitHub issues: other GGUF models and quantizations, sampling beyond greedy, expert and context parallelism, more than two GPUs and mixed-generation setups, an HTTP server, multimodal input, speculative decoding.

## Stack

- Rust and CUDA C++ (`.cu`, built by `nvcc` from `build.rs`: one cubin per architecture plus PTX for newer GPUs).
- `cudarc` for the CUDA driver API.
- Crates are used only where they give the fastest, leanest result; otherwise the component is hand-written.
- Everything runs locally. No cloud services or accounts.

## Settings

CLI options are limited to the model, prompt, token count and a few developer overrides. GPU architecture, VRAM, SM count and context fit are detected, and anything the code can measure or detect has no setting. Auto-tuned values can be pinned with a flag and are stored in the tune table (see docs/AUTOTUNE.md).

## Definition of done

1. `cargo build --release` succeeds with no Python on PATH.
2. Qwen3.5-0.8B generates coherent text for a fixed prompt through the CLI.
3. Accuracy: logits and per-layer hidden states stay within the noise of Hugging Face bf16 over the nine reference prompts, and greedy output agrees (`eval/suite.sh`).
4. Speed: decode and prefill tokens/s compared with llama.cpp on the same model, GPU and prompt, using the protocol in docs/MEASUREMENTS.md.
5. `git ls-files` shows no Python in the engine tree (`src/`, `kernels/`, `build.rs`).

## How to run

See README.md.
