#!/usr/bin/env bash
# A chat turn re-reads only what is new (C02, C03): the self-test, then chat and batch driven from outside. Needs F, M08, PY and OUT_DIR.
# models: 08b 2b 4b 08b-q4 2b-q4 4b-q4 08b-q8 2b-q8 4b-q8 35b-q4 qwen4-q4
set -euo pipefail
SECONDS=0
"$F" cache-test "$M08" | sed 's/^/FEATURE /'
echo "FEATURE chat-cache self-test took $SECONDS s"
HF_HUB_OFFLINE=1 "$PY" -I "$(dirname "$0")/chat_cache.py"
