#!/usr/bin/env bash
# Chat templates, thinking split, terminal chat and batch files, driven from outside. Needs F, M08, PY and OUT_DIR.
set -eu
HF_HUB_OFFLINE=1 "$PY" -I "$(dirname "$0")/chat.py"
