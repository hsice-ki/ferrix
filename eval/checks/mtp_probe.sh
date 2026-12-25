#!/usr/bin/env bash
# MTP probe (D06): hit rates and draft cost over eval/mtp_prompts.json, then the same guesses from a PyTorch version of the MTP layer.
set -eu
E=$(cd "$(dirname "$0")/.." && pwd)
D="$OUT_DIR/mtp"
mkdir -p "$D"
"$F" mtp-probe "$M08" --prompts "$E/mtp_prompts.json" --dump "$D"
"$PY" "$E/mtp_reference.py" "$M08" "$D"
