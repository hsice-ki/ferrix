#!/usr/bin/env bash
# `serve` driven from outside: same text as `generate`, several clients, clients that leave, bad requests, stop strings and speed.
# Needs F, M08, PY and OUT_DIR.
set -eu
HF_HUB_OFFLINE=1 "$PY" -I "$(dirname "$0")/server.py"
