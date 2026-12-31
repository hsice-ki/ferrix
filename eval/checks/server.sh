#!/usr/bin/env bash
# `serve` driven from outside: same text as `generate`, several clients, clients that leave, bad requests, stop strings and speed.
# Needs F, M08, PY and OUT_DIR.
# models: 08b 2b 4b 08b-q4 2b-q4 4b-q4 08b-q8 2b-q8 4b-q8 35b-q4 qwen4-q4
set -eu
HF_HUB_OFFLINE=1 "$PY" -I "$(dirname "$0")/server.py"
