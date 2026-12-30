#!/usr/bin/env bash
# `serve --slots 16` on two cards, with a copy of the model on each: the replies of one card, and faster. Needs F, M08, PY and OUT_DIR.
# models: 08b 2b
set -eu
"$PY" -I "$(dirname "$0")/copies.py"
