#!/usr/bin/env bash
# Pictures in the requests of `serve`: colours, order, several at once, the next turn, all three APIs, and what is refused. A model without a picture part must say
# so. Needs F, M08, PY and OUT_DIR.
# models: 08b 2b 4b 35b-q4 qwen4-q4
set -eu
"$PY" -I "$(dirname "$0")/pictures.py"
