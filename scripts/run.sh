#!/bin/sh
# Convenience wrapper for `cargo run --release -- <args>`: adds cargo and CUDA to PATH for this call only.
# Override the toolchain with RUSTUP_TOOLCHAIN=<name> if yours differs from the default below.
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH" RUSTUP_TOOLCHAIN="${RUSTUP_TOOLCHAIN:-1.100.0-x86_64-unknown-linux-gnu}"
cd "$(dirname "$0")/.." && exec cargo run --release -- "$@"
