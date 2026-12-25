#!/usr/bin/env bash
# Tool calls through `serve`: parsing, streaming, history as Hugging Face renders it, --slots. Needs F, M08, PY and OUT_DIR.
set -eu
HF_HUB_OFFLINE=1 "$PY" -I "$(dirname "$0")/tools.py"
