#!/bin/sh
# Sets Rust and CUDA PATH for this call only; run on gpu-server.
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.0-x86_64-unknown-linux-gnu
cd "$(dirname "$0")/.." && exec cargo run --release -- "$@"
