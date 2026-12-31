#!/usr/bin/env bash
# What a request can ask of `serve` beyond text: JSON, forced calls, log probabilities, penalties, `n`, a thinking budget; the Messages and Responses APIs; keys,
# priorities, the queue, health and metrics. Needs F, M08, PY and OUT_DIR.
# models: 08b 2b 4b 08b-q4 2b-q4 4b-q4 08b-q8 2b-q8 4b-q8 35b-q4 qwen4-q4
set -eu
"$PY" -I "$(dirname "$0")/api.py"
