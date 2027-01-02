#!/usr/bin/env bash
# `generate --embeds`: the rows of the embedding table for a prompt's tokens give the reply of the prompt itself, cut into calls or not.
# Needs F, M08, PY and OUT_DIR.
# models: 08b 2b 4b
set -eu
HF_HUB_OFFLINE=1 "$PY" -I "$(dirname "$0")/embeds.py"
