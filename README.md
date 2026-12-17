# Ferrix

LLM inference engine in Rust and CUDA. Zero Python in the engine. NVIDIA only, CUDA 12.x. See `SPEC.md`.
Status: Qwen3.5-0.8B (bf16, safetensors) runs end to end; accuracy matches HF at bf16 noise level. Speed is a plain baseline, see `docs/PERF_LOG.md`.

## How to run

On gpu-server (Rust and CUDA PATH are set by the script for that call only):

```
scripts/run.sh generate ~/Desktop/models/Qwen3.5-0.8B-HF --prompt "The capital of France is" -n 32
```

Other commands (bench, verify, profile) and every measured field are described in `docs/MEASUREMENTS.md`.
Test and reference harness (Python, not part of the engine) lives in `eval/`.
