#!/usr/bin/env bash
# A chat turn re-reads only what is new (C02, C03): the self-test, then chat and batch driven from outside. Needs F, M08, PY and OUT_DIR.
set -euo pipefail
SECONDS=0
"$F" cache-test "$M08" | sed 's/^/FEATURE /'
echo "FEATURE chat-cache self-test took $SECONDS s"
HF_HUB_OFFLINE=1 "$PY" -I "$(dirname "$0")/chat_cache.py"
