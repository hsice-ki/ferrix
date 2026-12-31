#!/usr/bin/env bash
# Many clients on `serve --slots`: joins, leaves and long prompts change no reply, and nobody waits for a long prompt. Needs F, M08, PY and OUT_DIR.
# models: 08b 2b 08b-q4 2b-q4 08b-q8 2b-q8 35b-q4 qwen4-q4
set -eu
"$PY" -I "$(dirname "$0")/storm.py"
