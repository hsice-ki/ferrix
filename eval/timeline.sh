#!/usr/bin/env bash
# Where the card sits idle: a prompt of 4,096 tokens and 32 answer tokens of one model under nsys.
# usage: eval/timeline.sh <ferrix> <model> <label>      writes its traces and results/timeline.jsonl into the current folder.
# NSYS and PY name other programs. Run it once per batch of changes, on every card, and read what moved (docs/TESTING.md).
set -euo pipefail
F=$1 M=$2 L=$3; NSYS=${NSYS:-/usr/local/cuda/bin/nsys}; PY=${PY:-python3}; HERE=$(cd "$(dirname "$0")" && pwd)
"$PY" -I "$HERE/timeline.py" --selftest
for run in "prefill 4096 1" "decode 512 32"; do
  read -r ph p n <<<"$run"
  args=(census "$M" --phase "$ph" --tokens "$p" --decode "$n")
  # not profiled first: it tunes on the first start, the profiled run then replays that table, and its time shows what nsys adds
  "$F" "${args[@]}" > "$ph-plain.log" 2>&1 || { tail -n 5 "$ph-plain.log"; exit 1; }
  grep '^census' "$ph-plain.log" | sed 's/^/not profiled: /'
  "$NSYS" profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -f true -o "$ph" \
    "$F" "${args[@]}" > "$ph.log" 2>&1 || { tail -n 5 "$ph.log"; exit 1; }
  grep -o 'census .*' "$ph.log" | sed 's/^/profiled:     /'
  "$NSYS" stats -r cuda_gpu_trace -f csv -o "$ph" "$ph.nsys-rep" > "$ph-stats.log" 2>&1 || { tail -n 5 "$ph-stats.log"; exit 1; }
  "$PY" -I "$HERE/timeline.py" "${ph}_cuda_gpu_trace.csv" "$L-$ph" "$(grep -oE '[0-9]+\.[0-9]+ ms' "$ph-plain.log" | head -n 1 | cut -d' ' -f1)"
done
