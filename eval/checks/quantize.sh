#!/usr/bin/env bash
# `--quantize q8_0`: a bf16 folder then gives the replies of the model's Q8_0 file. Needs F, M08, PY, and for a Q8_0 file in M08 its folder in HF_DIR.
# models: 08b 2b 4b 08b-q8 2b-q8 4b-q8
set -eu
"$PY" -I "$(dirname "$0")/quantize.py"
