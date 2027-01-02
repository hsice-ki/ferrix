#!/usr/bin/env bash
# `--control-vector`: a vector of zeros changes nothing, and a real one steers as it does in Hugging Face fp32 behind the same layer.
# Needs F, M08, PY and OUT_DIR.
# models: 08b
set -eu
HF_HUB_OFFLINE=1 "$PY" -I "$(dirname "$0")/steer.py"
