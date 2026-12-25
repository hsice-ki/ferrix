#!/usr/bin/env bash
# Several requests in one decode step (--slots): each gets the bits it gets alone, and the total speed. Needs F and M08.
set -euo pipefail
SECONDS=0
"$F" batch-test "$M08"
echo "FEATURE batch-test took $SECONDS s"
