#!/usr/bin/env bash
# Chats in files (`serve --chats`): after a restart of the server the next turn of a chat reads only its new text and gets the same answer, and a damaged file is
# noticed. Needs F, M08, PY and OUT_DIR.
# models: 08b 2b 4b 08b-q4 2b-q4 4b-q4 08b-q8 2b-q8 4b-q8 35b-q4 qwen4-q4
set -eu
"$PY" -I "$(dirname "$0")/chats.py"
