# Ferrix

LLM inference engine in Rust and CUDA. Zero Python in the engine. NVIDIA only. See `SPEC.md`.

## How to run

```
scripts/run.sh --model ~/Desktop/models/Qwen3.5-0.8B-HF --prompt "Hello"
```

Run on gpu-server. The script sets the Rust and CUDA PATH for the call only. (Script lands with the first code commit.)
