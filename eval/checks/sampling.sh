#!/usr/bin/env bash
# Sampling: the kernels against an f64 reference (sample-test), their kept sets against the warpers of Hugging Face transformers, and `generate`
# driven from outside. Needs F (the binary), M08, PY and OUT_DIR.
set -eu
D="$OUT_DIR/sampling"; rm -rf "$D"; mkdir -p "$D"
"$F" sample-test "$M08" --dump "$D"

"$PY" - "$D" <<'EOF'
import json, sys
import numpy as np, torch, transformers
from transformers import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper, MinPLogitsWarper

def kept(x, t, k, p, mp):
    s = x[None]
    if t != 1.0: s = TemperatureLogitsWarper(float(t))(None, s)
    if k: s = TopKLogitsWarper(int(k))(None, s)
    if p < 1.0: s = TopPLogitsWarper(float(p))(None, s)
    if mp > 0: s = MinPLogitsWarper(float(mp))(None, s)
    return torch.isfinite(s[0]).nonzero().ravel().numpy()

d = sys.argv[1]
meta = json.load(open(d + "/settings.json"))
equal = tied = 0
rounded, bad = [], []
for r in range(meta["rows"]):
    x = np.fromfile(f"{d}/row{r}.f32", dtype="<f4")
    for i, s in enumerate(meta["settings"]):
        ours = np.fromfile(f"{d}/kept{r}_{i}.u32", dtype="<u4").astype(np.int64)
        theirs = kept(torch.from_numpy(x.copy()), *s)
        a, b = np.setdiff1d(ours, theirs), np.setdiff1d(theirs, ours)
        if not len(a) and not len(b): equal += 1
        # Hugging Face sorts unstably: which of two equal logits stays at the cut is not defined there
        elif len(a) == len(b) and np.array_equal(np.sort(x[a]), np.sort(x[b])): tied += 1
        else:
            line = f"row {r} settings {s}: ours {len(ours)}, HF {len(theirs)}, only ours {len(a)}, only HF {len(b)}"
            # The warpers sum probabilities in the precision of the logits. A set that the same warpers give for these logits in float64 differs
            # from their float32 run by that rounding; any other difference is a failure.
            (rounded if np.array_equal(kept(torch.from_numpy(x.copy()).double(), *s), ours) else bad).append(line)
for line in rounded: print("fp32 rounding:", line)
for line in bad[:20]: print("MISMATCH", line)
print(f"FEATURE hf-warpers (transformers {transformers.__version__}): {meta['rows']} real rows x {len(meta['settings'])} settings on float32 logits: "
      f"{equal} kept sets equal, {tied} differ only in which of equal logits stays, {len(rounded)} equal only with the warpers in float64, {len(bad)} differ")
sys.exit(1 if bad else 0)
EOF

# generate, from outside. The last line holds the timings and is not part of the text.
gen() { local name=$1; shift; "$F" generate "$M08" --prompt "Write a short poem about the sea." -n 48 "$@" > "$D/$name.out" 2> "$D/$name.err"; head -n -1 "$D/$name.out" > "$D/$name.txt"; }
speed() { tail -n 1 "$D/$1.out" | grep -o '[0-9.]* ms/tok'; }
gen seed1 --temperature 0.9 --seed 1
gen seed2 --temperature 0.9 --seed 2
gen free --temperature 0.9
S=$(sed -n 's/^ferrix: sampling .* seed \([0-9]*\)$/\1/p' "$D/free.err")
[ -n "$S" ] || { echo "FEATURE no seed printed FAIL"; exit 1; }
gen again --temperature 0.9 --seed "$S"
gen plain
gen zero --temperature 0
cmp -s "$D/free.txt" "$D/again.txt" || { echo "FEATURE the printed seed $S does not repeat the text FAIL"; exit 1; }
cmp -s "$D/plain.txt" "$D/zero.txt" || { echo "FEATURE --temperature 0 differs from plain generate FAIL"; exit 1; }
if cmp -s "$D/seed1.txt" "$D/seed2.txt"; then echo "FEATURE seeds 1 and 2 give the same text FAIL"; exit 1; fi
echo "FEATURE generate: a printed seed repeats its text, seeds 1 and 2 differ, --temperature 0 equals plain; decode greedy $(speed plain), sampled $(speed seed1)"
for bad in "--temperature -1" "--temperature 1 --top-p 2" "--temperature 1 --top-k -3" "--temperature 1 --min-p x" "--top-k 5" "--temperature"; do
  # shellcheck disable=SC2086
  if "$F" generate "$M08" --prompt x $bad > /dev/null 2> "$D/bad.err"; then echo "FEATURE '$bad' was accepted FAIL"; exit 1; fi
done
echo "FEATURE impossible settings are refused"
for n in seed1 seed2 plain; do echo "HASH generate $n $(sha256sum < "$D/$n.txt" | cut -c1-16)"; done
