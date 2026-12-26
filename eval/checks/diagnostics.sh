#!/usr/bin/env bash
# Checks from outside the program: the census decode path, bench's list of lengths and numeric flags, verify's teacher-forced KL and
# fp32 layer compare, and the does-not-fit refusal. The test runner sets F (the binary), M08 (the 0.8B folder), PY and OUT_DIR.
set -euo pipefail
die() { echo "FEATURE FAIL: $*"; exit 1; }
REPO=$PWD
W="$OUT_DIR/diagnostics"; rm -rf "$W"; mkdir -p "$W"; cd "$W"   # result rows land in $W/results, empty in every repeat

# bench: a value that is not a number is refused before the model loads
for bad in "--prompt-tokens 64,abc" "-n x" "--reps"; do
  if "$F" bench "$M08" --label bad $bad > bad.log 2>&1; then die "bench $bad was accepted"; fi
  grep -q 'is not a number' bad.log || die "bench $bad: $(tail -n 1 bad.log)"
done
[ ! -e results/bench.jsonl ] || die "a refused bench wrote a row"
echo "FEATURE bench refuses '--prompt-tokens 64,abc', '-n x' and '--reps' without a value, and writes no row"

# the counts below are those of one card
export FERRIX_GPU=${FERRIX_GPU:-0}; FERRIX_GPU=${FERRIX_GPU%%,*}
# bench: a list is one load and one row per length, a single length keeps its label
"$F" bench "$M08" --label list --prompt-tokens 128,512 -n 32 --reps 5 > list.log 2>&1 || die "bench list: $(tail -n 3 list.log)"
"$F" bench "$M08" --label one --prompt-tokens 128 -n 32 --reps 5 > one.log 2>&1 || die "bench one: $(tail -n 3 one.log)"
[ "$(grep -c -E '^prefill [0-9]+ tok:' list.log)" = 2 ] && [ "$(grep -c '^decode: ' list.log)" = 2 ] || die "a list of two lengths did not print two results"
field() { grep "\"label\":\"$1\"" results/bench.jsonl |"$PY" -I -c 'import json,sys; r=json.loads(sys.stdin.read()); print(eval(sys.argv[1]))' "$2"; }
for l in list-p128 list-p512 one; do
  echo "FEATURE bench row $l: $(field $l '"prompt %d, prefill p50 %.3f ms, decode p50 %.3f ms/tok, %d launches/tok, %d warnings" % (r["config"]["prompt_tokens"], r["prefill"]["ms"]["p50"], r["decode"]["ms_per_tok"]["p50"], r["decode"]["launches_per_tok"], len(r["sanity_warnings"]))')"
done

# census: the profiled decode replays the CUDA graph, one graph launch and as many kernels per token as bench counts
NSYS=/usr/local/cuda/bin/nsys
census() { "$F" census "$M08" --phase decode --tokens "$1" --decode "$2"; }
"$NSYS" profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -f true -o census \
  "$F" census "$M08" --phase decode --tokens 256 --decode 20 > census.log 2>&1 || die "nsys: $(tail -n 5 census.log)"
"$NSYS" stats -r cuda_api_sum,cuda_gpu_trace -f csv -o census census.nsys-rep > stats.log 2>&1 || die "nsys stats: $(tail -n 5 stats.log)"
graphs=$("$PY" -I -c 'import csv,sys; print(sum(int(r["Num Calls"]) for r in csv.DictReader(open(sys.argv[1])) if r["Name"].startswith("cuGraphLaunch")))' census_cuda_api_sum.csv)
mkdir -p results; "$PY" -I "$REPO/eval/timeline.py" census_cuda_gpu_trace.csv census > timeline.log || die "timeline.py: $(tail -n 3 timeline.log)"
kernels=$("$PY" -I -c 'import json; print(json.loads(open("results/timeline.jsonl").readline())["kernels_per_step"])')
want=$(field list-p512 'r["decode"]["launches_per_tok"]')
[ "$graphs" = 20 ] || die "census decode made $graphs graph launches for 20 tokens"
[ "$kernels" = "$want" ] || die "census decode ran $kernels kernels per token, bench counts $want launches"
echo "FEATURE census decode: $graphs graph launches for 20 tokens, $kernels kernels per token (bench: $want); $(head -n 1 timeline.log)"
tok() { sed -n 's/.*last token \([0-9]*\).*/\1/p' "$1"; }
FERRIX_GRAPH=off census 256 20 > plain.log 2>&1 || die "census with the graph off: $(tail -n 3 plain.log)"
[ -n "$(tok census.log)" ] && [ "$(tok census.log)" = "$(tok plain.log)" ] || die "census last token: graph $(tok census.log), plain $(tok plain.log)"
! grep -q '^warning:' plain.log || die "census warned at 256 tokens, which stays on one side of the graph switch"
census 250 16 > straddle.log 2>&1 || die "census 250+16: $(tail -n 3 straddle.log)"
grep -q '^warning: 250 to 266 keys crosses 256' straddle.log || die "census did not warn that 250+16 crosses the graph switch"
echo "FEATURE census last token $(tok census.log) with and without the graph; warns at 250+16, not at 256+20"
echo "HASH census $(tok census.log)"

# verify: teacher-forced KL against HF fp32, checked again in numpy, and the fp32 layer compare
"$F" verify "$M08" "$HOME/gate/ref-suite9/p3" --label plain > plain-verify.log 2>&1 || die "verify without logits_forced.bin: $(tail -n 3 plain-verify.log)"
! grep -q '^forced:' plain-verify.log || die "verify printed forced scores without references"
R="$HOME/gate/ref-forced-08b"
if [ -d "$R" ]; then
  for p in fr p1 p2 p3 p4 med p5 p6 long; do
    "$F" verify "$M08" "$R/$p" --label "$p" > "v-$p.log" 2>&1 || die "verify $p: $(tail -n 3 "v-$p.log")"
  done
  "$PY" -I - "$R" results/accuracy.jsonl <<'PY' || die "teacher-forced scores (above)"
import json, sys
import numpy as np
ref, rows = sys.argv[1], {r["label"]: r for r in map(json.loads, open(sys.argv[2]))}
def logp(x):
    x = x.astype(np.float64); x -= x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))
bad = []
for p in "fr p1 p2 p3 p4 med p5 p6 long".split():
    r = rows[p]; f = r["forced"]; o, b = f["ours_vs_fp32"], f["hfbf16_vs_fp32"]
    v = np.fromfile(f"{ref}/{p}/fp32/logits_last.bin", "<f4").size
    a, h = (np.fromfile(f"{ref}/{p}/{d}/logits_forced.bin", "<f4").reshape(-1, v) for d in ("fp32", "bf16"))
    la = logp(a); kl = (np.exp(la) * (la - logp(h))).sum(axis=1)
    top = int((a.argmax(axis=1) == h.argmax(axis=1)).sum())
    lay = [x["ours_vs_fp32_rel_l2"] for x in r["layers"]]
    print(f"FEATURE forced {p:4} positions {f['positions']} kl {o['kl']:.3e} (max {o['kl_max']:.3e}) top1 {o['top1']} | hf bf16 kl {b['kl']:.3e} top1 {b['top1']} | "
          f"numpy bf16 kl differs {abs(kl.mean() - b['kl']):.1e} | layers ours first {lay[0]:.5f} max {max(lay):.5f}, {len(lay)} rows")
    if abs(kl.mean() - b["kl"]) > 1e-9 or abs(kl.max() - b["kl_max"]) > 1e-9 or top != b["top1"] or f["positions"] != len(a): bad.append(f"{p}: verify and numpy disagree")
    if o["kl"] > b["kl"]: bad.append(f"{p}: mean KL above the HF bf16 floor")
if bad: sys.exit("FEATURE FAIL: " + "; ".join(bad))
PY
  # the two reference sets come from different HF runs: say how far ours is from each, on one prompt
  rel() { sed -n 's/^logits: //p' "$1" | "$PY" -I -c 'import json,sys; print("%.5f" % json.loads(sys.stdin.read())["ours_vs_fp32"]["rel_l2"])'; }
  echo "FEATURE p3 logit rel_l2 against HF fp32: $(rel plain-verify.log) with ref-suite9, $(rel v-p3.log) with ref-forced-08b"
  echo "HASH verify$(cat v-{fr,p1,p2,p3,p4,med,p5,p6,long}.log | grep -E '^(forced|logits|greedy ours|[0-9]+ )' | sha256sum | cut -c1-16)"
else
  echo "FEATURE forced scores skipped: no ~/gate/ref-forced-08b"
fi

# load: a model that does not fit is refused from the file headers. Only a card that cannot hold the 4B runs this.
total=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.total --format=csv,noheader,nounits)
if [ "$total" -lt 9000 ]; then
  t0=$(date +%s%N)
  if "$F" generate "${M08%/*}/Qwen3.5-4B-HF" --prompt Hi -n 1 > nofit.log 2>&1; then die "the 4B was accepted on a $total MiB card"; fi
  ms=$(( ($(date +%s%N) - t0) / 1000000 ))
  grep -q 'does not fit on this card' nofit.log || die "the 4B failed another way: $(tail -n 3 nofit.log)"
  echo "FEATURE 4B on a $total MiB card, refused after $ms ms: $(grep 'does not fit' nofit.log)"
else
  echo "FEATURE does-not-fit check skipped: this card has $total MiB and holds the 4B"
fi
