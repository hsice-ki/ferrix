#!/usr/bin/env bash
# Several requests in one decode step (--slots): each gets the bits it gets alone, and the total speed. Needs F and M08.
# models: 08b 2b 4b 2b-q4 4b-q4 08b-q8 2b-q8 4b-q8 35b-q4 qwen4-q4
set -euo pipefail
SECONDS=0
# the 4B's 9 slots of 8,192 tokens do not fit on 12 GB next to its weights: it starts at 4
"$F" batch-test "$M08" $([ "${MODEL_KIND:-}" = 4b ] && echo 4)
echo "FEATURE batch-test took $SECONDS s"
