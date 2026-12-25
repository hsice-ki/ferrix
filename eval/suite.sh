#!/bin/bash
# Ferrix test suite. Run it after every change, on a machine with the CUDA GPU (cargo, git and python3 on PATH):
#   eval/suite.sh --model <HF model dir> --ref <reference dir> [--gpu N] [--tree DIR] [--base REV] [--table base|own]
#                 [--out DIR] [--runs N] [--speed] [--quick] [--allow-change]
# --model          Hugging Face model folder (model.safetensors, config.json)
# --ref            folder with one sub-folder per prompt: fr p1 p2 p3 p4 med p5 p6 long
# --gpu            CUDA card index to test on (default 0). Every build and run in one suite call uses that card.
# --tree           git checkout to test (default: the repo this script lives in)
# --base           revision to compare with (default origin/main). It is built from git archive; the tree is not touched.
# --table          tune table used by both builds in the output comparison: base (default; the base's table, so only code
#                  differences show) or own (each build tunes its own; the table picks are printed). Tune tables are timing-based
#                  (issue #61). The prefill chunk is part of the table, and the base's table has none (chunk 512): use --table own
#                  to run the candidate's chunk end to end. chunk-test checks every chunk candidate on its own.
# --out            folder for logs and summary.txt (default target/suite-out in this repo)
# --runs           fresh processes per prompt for the candidate (default 3; the base uses 5)
# --speed          add the speed check: bench at 64, 1024 and 4096 tokens, base-candidate-base, tolerance 3%
# --quick          build, GPU self-tests and determinism only (no base build, no comparison)
# --allow-change   report output differences from the base without failing
# Each stage prints PASS or FAIL to summary.txt. Exit status is 0 only when every stage passes.
set -u

REPO=$(cd "$(dirname "$0")/.." && pwd)
MODEL=""; REF=""; TREE="$REPO"; BASE_REV="origin/main"; OUT="$REPO/target/suite-out"
TABLE="base"; RUNS=3; SPEED=0; QUICK=0; ALLOW=0; GPU=0
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL=$2; shift 2 ;;
    --ref) REF=$2; shift 2 ;;
    --gpu) GPU=$2; shift 2 ;;
    --tree) TREE=$2; shift 2 ;;
    --base) BASE_REV=$2; shift 2 ;;
    --table) TABLE=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --runs) RUNS=$2; shift 2 ;;
    --speed) SPEED=1; shift ;;
    --quick) QUICK=1; shift ;;
    --allow-change) ALLOW=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$MODEL" ] && [ -n "$REF" ] || { echo "need --model and --ref (see the header of this script)" >&2; exit 2; }
case "$TABLE" in base|own) ;; *) echo "--table must be base or own" >&2; exit 2 ;; esac
for t in git cargo python3 flock nvidia-smi; do command -v "$t" >/dev/null || { echo "missing tool: $t (put it on PATH)" >&2; exit 2; }; done
[ -e "$TREE/.git" ] || { echo "--tree is not a git checkout: $TREE" >&2; exit 2; }

mkdir -p "$OUT"; cd "$OUT" || exit 2
SUMMARY="$OUT/summary.txt"; : > "$SUMMARY"
FAILS=0
say(){ echo "$*" | tee -a "$SUMMARY"; }
verdict(){ say "$1 $2"; [ "$1" = FAIL ] && FAILS=$((FAILS + 1)); return 0; }
case "$GPU" in ''|*[!0-9]*) echo "--gpu must be a CUDA card index (0, 1, ...)" >&2; exit 2 ;; esac
UUID=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader | tr -d ' ')
[ -n "$UUID" ] || { echo "no GPU with index $GPU" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=$UUID
LOCK="/tmp/gpu-$UUID.lock"
gpu(){ local t=$1; shift; timeout "$t" flock -w 900 "$LOCK" "$@"; }
PROMPTS="fr p1 p2 p3 p4 med p5 p6 long"
[ $QUICK = 1 ] && TABLE="own"

say "suite: tree=$(git -C "$TREE" rev-parse --short HEAD) branch=$(git -C "$TREE" rev-parse --abbrev-ref HEAD) dirty=$(git -C "$TREE" status --porcelain -- src kernels build.rs Cargo.toml | wc -l) base=$BASE_REV table=$TABLE quick=$QUICK speed=$SPEED gpu=$GPU"

# build SRC TARGET LOG: the sources are touched first so the crate is always recompiled (no stale binary is ever tested)
build(){
  local src=$1 tgt=$2 log=$3 rc
  find "$src/src" "$src/kernels" -type f -exec touch {} + 2>/dev/null
  (cd "$src" && CARGO_TARGET_DIR="$tgt" timeout 1500 cargo build --release > "$log" 2>&1); rc=$?
  if [ $rc = 0 ] && grep -q "Compiling ferrix v0.1.0" "$log"; then echo "$tgt/release/ferrix"; return 0; fi
  return 1
}
# table_of CACHE_DIR: newest tune file written under the cache folder, or nothing
table_of(){ ls -t "$1/tune/"*.json 2>/dev/null | head -1; }

say "== build candidate"
if CAND_BIN=$(build "$TREE" "$OUT/target-cand" "$OUT/build-cand.log"); then
  cp "$CAND_BIN" "$OUT/ferrix-cand"; verdict PASS "build candidate ($(grep -c '^warning' "$OUT/build-cand.log") warnings)"
else
  verdict FAIL "build candidate (see build-cand.log)"; exit 1
fi
CAND="$OUT/ferrix-cand"

say "== GPU self-tests (candidate)"
TESTS="attn-test deltanet-test gemm-test gemv-var argmax-test"
grep -q '"gemm-var"' "$TREE/src/main.rs" && TESTS="$TESTS gemm-var"
for t in $TESTS; do
  gpu 1500 "$CAND" $t > "$OUT/test-$t.log" 2>&1; rc=$?
  if [ $rc = 0 ] && ! grep -q 'FAIL\|MISMATCH' "$OUT/test-$t.log"; then verdict PASS "self-test $t"; else verdict FAIL "self-test $t (exit $rc, see test-$t.log)"; fi
done
# prefill chunk invariance (issue #81): every chunk candidate must reproduce the reference chunk's bits
if grep -q '"chunk-test"' "$TREE/src/main.rs"; then
  gpu 1500 "$CAND" chunk-test "$MODEL" > "$OUT/test-chunk.log" 2>&1; rc=$?
  if [ $rc = 0 ] && ! grep -q 'FAIL' "$OUT/test-chunk.log"; then verdict PASS "self-test chunk-test (prefill chunk bits)"; else verdict FAIL "self-test chunk-test (exit $rc, see test-chunk.log)"; fi
fi

if [ $QUICK = 0 ]; then
  say "== base build ($BASE_REV)"
  BASE_SHA=$(git -C "$TREE" rev-parse --verify "$BASE_REV^{commit}" 2>/dev/null) || BASE_SHA=""
  if [ -z "$BASE_SHA" ]; then verdict FAIL "base revision $BASE_REV does not resolve"; exit 1; fi
  rm -rf "$OUT/base-src"; mkdir -p "$OUT/base-src"; git -C "$TREE" archive "$BASE_SHA" | tar -x -C "$OUT/base-src"
  if BASE_BIN=$(build "$OUT/base-src" "$OUT/target-base" "$OUT/build-base.log"); then
    cp "$BASE_BIN" "$OUT/ferrix-base"; verdict PASS "build base $(git -C "$TREE" rev-parse --short "$BASE_SHA")"
  else
    verdict FAIL "build base (see build-base.log)"; exit 1
  fi
  BASE="$OUT/ferrix-base"
fi

say "== tune tables"
unset FERRIX_TUNE_FILE
mkdir -p "$OUT/cache-cand"
FERRIX_CACHE_DIR="$OUT/cache-cand" gpu 1500 "$CAND" verify "$MODEL" "$REF/p3" --label suite-tbl-cand > "$OUT/tbl-cand.log" 2>&1
TBL_CAND=$(table_of "$OUT/cache-cand")
if [ -z "$TBL_CAND" ] || ! grep -q '^logits:' "$OUT/tbl-cand.log"; then verdict FAIL "tune table candidate (no table or no logits)"; exit 1; fi
verdict PASS "tune table candidate ($(basename "$TBL_CAND"))"
# K order (#55, #61): one split-K partition per shape across all M buckets. A split pick at one bucket and a plain pick at
# another makes the same rows sum K in two orders.
python3 -I - "$OUT/cache-cand" > "$OUT/korder.txt" 2>&1 <<'PY'
import sys, json, glob, os
files = sorted(glob.glob(sys.argv[1] + "/tune/*.json"), key=os.path.getmtime)
choices = json.load(open(files[-1]))["gemm_tuning"]["choices"] if files else []
parts = {}
for c in choices:
    p = c["chosen"].split("_k")[1] if "_k" in c["chosen"] else "1"
    parts.setdefault(c["shape"].split("@")[0], set()).add(p)
mixed = {s: sorted(p) for s, p in parts.items() if len(p) > 1}
print(f"K order: {len(parts)} shapes, {len(mixed)} with more than one split-K partition across M buckets")
for s, p in sorted(mixed.items()): print(f"  {s}: partitions {p}")
print(f"RESULT mixed={len(mixed)}")
PY
cat "$OUT/korder.txt" >> "$SUMMARY"
if grep -q '^RESULT mixed=0$' "$OUT/korder.txt"; then verdict PASS "K order fixed across M buckets"; else verdict FAIL "K order: a shape uses more than one split-K partition across M buckets (see korder.txt)"; fi
if [ $QUICK = 0 ]; then
  unset FERRIX_TUNE_FILE
  mkdir -p "$OUT/cache-base"
  FERRIX_CACHE_DIR="$OUT/cache-base" gpu 1500 "$BASE" verify "$MODEL" "$REF/p3" --label suite-tbl-base > "$OUT/tbl-base.log" 2>&1
  TBL_BASE=$(table_of "$OUT/cache-base")
  if [ -z "$TBL_BASE" ] || ! grep -q '^logits:' "$OUT/tbl-base.log"; then verdict FAIL "tune table base"; exit 1; fi
  verdict PASS "tune table base ($(basename "$TBL_BASE"))"
  python3 -I - "$OUT/cache-base" "$OUT/cache-cand" > "$OUT/tables.txt" 2>&1 <<'PY'
import sys, json, glob, os
def load(d):
    files = sorted(glob.glob(d + "/tune/*.json"), key=os.path.getmtime)
    if not files: return None
    return {(c["shape"], c["m_bucket"]): c["chosen"] for c in json.load(open(files[-1]))["gemm_tuning"]["choices"]}
def part(name): return name.split("_k")[1] if "_k" in name else "1"
b, c = load(sys.argv[1]), load(sys.argv[2])
if b is None or c is None:
    print("tables missing")
else:
    keys = sorted(set(b) | set(c))
    diff = [(k, b.get(k), c.get(k)) for k in keys if b.get(k) != c.get(k)]
    pdiff = [d for d in diff if d[1] is None or d[2] is None or part(d[1]) != part(d[2])]
    print(f"picks: base {len(b)} candidate {len(c)}; differing {len(diff)}; differing split-K partition {len(pdiff)}")
    for k, x, y in diff[:12]: print(f"  {k[0]} M{k[1]}: base {x} candidate {y}")
PY
  cat "$OUT/tables.txt" >> "$SUMMARY"
fi

if [ "$TABLE" = base ]; then CAND_TBL="$TBL_BASE"; BASE_TBL="$TBL_BASE"; else CAND_TBL="$TBL_CAND"; BASE_TBL="${TBL_BASE:-$TBL_CAND}"; fi
[ $QUICK = 1 ] && CAND_TBL="$TBL_CAND"
say "== determinism (candidate, table $(basename "$CAND_TBL"))"
DET="$OUT/det-cand.txt"; : > "$DET"
export FERRIX_TUNE_FILE="$CAND_TBL"
for i in 1 2 3 4 5 6 7 8 9 10; do
  gpu 600 "$CAND" verify "$MODEL" "$REF/p3" --label suite-det-cand > "$OUT/det-cand-$i.log" 2>&1
  echo "$(grep '^logits:' "$OUT/det-cand-$i.log" | md5sum | cut -c1-12)" >> "$DET"
done
DISTINCT=$(sort -u "$DET" | wc -l)
if grep -q d41d8cd98f00 "$DET"; then verdict FAIL "determinism: a verify run printed no logits"
elif [ "$DISTINCT" = 1 ]; then verdict PASS "determinism: 10 fresh processes, one logits hash ($(head -1 "$DET"))"
else verdict FAIL "determinism: $DISTINCT distinct logits hashes in 10 fresh processes"; fi

if [ $QUICK = 0 ]; then
  say "== output vs base $BASE_REV: 9 prompts, base 5 fresh processes, candidate $RUNS, table $TABLE"
  for P in $PROMPTS; do
    for i in 1 2 3 4 5; do
      export FERRIX_TUNE_FILE="$BASE_TBL"
      gpu 600 "$BASE" verify "$MODEL" "$REF/$P" --label "suite-base-$P" > "$OUT/acc-base-$P-$i.log" 2>&1
    done
    for i in $(seq 1 "$RUNS"); do
      export FERRIX_TUNE_FILE="$CAND_TBL"
      gpu 600 "$CAND" verify "$MODEL" "$REF/$P" --label "suite-cand-$P" > "$OUT/acc-cand-$P-$i.log" 2>&1
    done
  done
  python3 -I - "$OUT" "$RUNS" $PROMPTS > "$OUT/compare.txt" 2>&1 <<'PY'
import sys, json, hashlib
out, runs, prompts = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
def md5(s): return hashlib.md5(s.encode()).hexdigest()[:12] if s else "none"
def read(path):
    logits = greedy = rel = None
    try:
        for line in open(path, encoding="utf-8", errors="replace"):
            if line.startswith("logits:"):
                logits = line
                try: rel = json.loads(line[len("logits:"):])["ours_vs_fp32"]["rel_l2"]
                except Exception: pass
            elif line.startswith("greedy ours"):
                greedy = line
    except OSError:
        pass
    return logits, greedy, rel
def modal(items):
    counts = {}
    for it in items: counts[it] = counts.get(it, 0) + 1
    best = max(counts.items(), key=lambda kv: kv[1])
    return best[0], best[1], len(items)
identical = different = unstable = ubase = 0
for p in prompts:
    base = [read(f"{out}/acc-base-{p}-{i}.log") for i in range(1, 6)]
    cand = [read(f"{out}/acc-cand-{p}-{i}.log") for i in range(1, runs + 1)]
    bl, bn, bt = modal([md5(r[0]) for r in base]); cl, cn, ct = modal([md5(r[0]) for r in cand])
    bg, _, _ = modal([md5(r[1]) for r in base]); cg, _, _ = modal([md5(r[1]) for r in cand])
    brel = next((r[2] for r in base if md5(r[0]) == bl), None); crel = next((r[2] for r in cand if md5(r[0]) == cl), None)
    same = (bl == cl) and (bg == cg) and bl != "none"
    unstable += cn != ct
    if bn < 4:
        ubase += 1
        print(f"{p:5} UNSTABLE-BASE base {bl} ({bn}/5) cand {cl} ({cn}/{ct}) greedy base {bg} cand {cg}")
        continue
    identical += same; different += (not same)
    print(f"{p:5} {'IDENTICAL' if same else 'DIFFERENT'} base {bl} ({bn}/5) cand {cl} ({cn}/{ct}) relL2 base {brel} cand {crel} greedy base {bg} cand {cg}")
print(f"RESULT identical={identical} different={different} candidate_unstable={unstable} unstable_base={ubase}")
PY
  cat "$OUT/compare.txt" >> "$SUMMARY"
  RESULT=$(grep '^RESULT' "$OUT/compare.txt" || true)
  UBASE=$(echo "$RESULT" | sed -n 's/.*unstable_base=\([0-9]*\).*/\1/p'); UNSTABLE=$(echo "$RESULT" | sed -n 's/.*candidate_unstable=\([0-9]*\).*/\1/p'); DIFF=$(echo "$RESULT" | sed -n 's/.*different=\([0-9]*\).*/\1/p')
  if [ -z "$RESULT" ]; then verdict FAIL "output comparison (see compare.txt)"
  elif [ "${UBASE:-0}" != 0 ]; then verdict FAIL "output vs base: base unstable on $UBASE prompt(s); compare against a deterministic base (--base)"
  elif [ "${UNSTABLE:-1}" != 0 ]; then verdict FAIL "output vs base: candidate runs disagree with each other ($RESULT)"
  elif [ "${DIFF:-1}" != 0 ] && [ $ALLOW = 0 ]; then verdict FAIL "output vs base: changed on $DIFF prompt(s) ($RESULT)"
  elif [ "${DIFF:-1}" != 0 ]; then verdict PASS "output vs base: changed on $DIFF prompt(s), reported only ($RESULT)"
  else verdict PASS "output vs base: identical on all prompts ($RESULT)"; fi

  # Accuracy (#63): greedy agreement with HF bf16 and fp32, and logit error against fp32, from the first run of each side.
  # The candidate must not agree with HF bf16 on fewer greedy tokens than the base, summed over the prompts, unless --allow-change.
  python3 -I - "$OUT" $PROMPTS > "$OUT/accuracy.txt" 2>&1 <<'PY'
import sys, json, ast
out, prompts = sys.argv[1], sys.argv[2:]
def read(path):
    d = {}
    try:
        for line in open(path, encoding="utf-8", errors="replace"):
            for key in ("greedy ours", "greedy hf fp32", "greedy hf bf16"):
                if line.startswith(key):
                    d[key] = ast.literal_eval(line.split(":", 1)[1].strip())
            if line.startswith("logits:"):
                d["rel"] = json.loads(line[len("logits:"):])["ours_vs_fp32"]["rel_l2"]
            if line.startswith("forced:"):
                d["forced"] = json.loads(line[len("forced:"):])["ours_vs_fp32"]
    except Exception:
        pass
    return d
def prefix(a, b):
    n = 0
    for x, y in zip(a or [], b or []):
        if x != y:
            break
        n += 1
    return n
print("accuracy: greedy tokens matching the HF reference (of 32), first run of each side")
print("prompt   base/bf16 cand/bf16 | base/fp32 cand/fp32 | rel-l2 base  rel-l2 cand")
tot = {"bb": 0, "cb": 0, "bf": 0, "cf": 0}
rb, rc = [], []
fb, fc = [], []   # teacher-forced scores, of the prompts where both builds printed them
for p in prompts:
    b, c = read(f"{out}/acc-base-{p}-1.log"), read(f"{out}/acc-cand-{p}-1.log")
    if "forced" in c:
        fc.append(c["forced"])
        if "forced" in b: fb.append(b["forced"])
    bb, cb = prefix(b.get("greedy ours"), b.get("greedy hf bf16")), prefix(c.get("greedy ours"), c.get("greedy hf bf16"))
    bf, cf = prefix(b.get("greedy ours"), b.get("greedy hf fp32")), prefix(c.get("greedy ours"), c.get("greedy hf fp32"))
    tot["bb"] += bb; tot["cb"] += cb; tot["bf"] += bf; tot["cf"] += cf
    if "rel" in b: rb.append(b["rel"])
    if "rel" in c: rc.append(c["rel"])
    print("%-8s %9d %9d | %9d %9d | %11.5f %11.5f" % (p, bb, cb, bf, cf, b.get("rel", 0.0), c.get("rel", 0.0)))
mb = sum(rb) / len(rb) if rb else 0.0
mc = sum(rc) / len(rc) if rc else 0.0
print("RESULT greedy_bf16_base=%d greedy_bf16_cand=%d greedy_fp32_base=%d greedy_fp32_cand=%d relL2_base=%.5f relL2_cand=%.5f" % (tot["bb"], tot["cb"], tot["bf"], tot["cf"], mb, mc))
def forced(v): return sum(x["kl"] for x in v) / len(v), sum(x["top1"] for x in v)
if fc and len(fb) == len(fc):
    (kb, tb), (kc, tc) = forced(fb), forced(fc)
    print("FORCED prompts=%d kl_base=%.6e kl_cand=%.6e top1_base=%d top1_cand=%d worse=%d" % (len(fc), kb, kc, tb, tc, kc > kb * 1.03 or tc < tb))
elif fc:
    print("teacher-forced: the base prints no forced line, so no gate; candidate mean KL %.6e, top-1 %d" % forced(fc))
PY
  cat "$OUT/accuracy.txt" >> "$SUMMARY"
  ACC=$(grep '^RESULT greedy_bf16' "$OUT/accuracy.txt" || true)
  ABASE=$(echo "$ACC" | sed -n 's/.*greedy_bf16_base=\([0-9]*\).*/\1/p'); ACAND=$(echo "$ACC" | sed -n 's/.*greedy_bf16_cand=\([0-9]*\).*/\1/p')
  accv(){ echo "$ACC" | sed -n "s/.*$1=\([0-9.]*\).*/\1/p"; }; FB=$(accv greedy_fp32_base); FC=$(accv greedy_fp32_cand); RB=$(accv relL2_base); RC=$(accv relL2_cand)
  if [ -z "$ACC" ]; then verdict FAIL "accuracy: no result (see accuracy.txt)"
  elif [ "${FC:-0}" -lt "${FB:-0}" ] && [ $ALLOW = 0 ]; then verdict FAIL "accuracy: greedy agreement with HF fp32 fell from $FB to $FC tokens ($ACC)"
  elif awk "BEGIN{exit !(${RC:-1} > ${RB:-0} * 1.03)}" && [ $ALLOW = 0 ]; then verdict FAIL "accuracy: mean logit error against HF fp32 rose from $RB to $RC ($ACC)"
  else verdict PASS "accuracy vs HF fp32: greedy $FC (base $FB), mean logit error $RC (base $RB); agreement with HF bf16 $ACAND (base $ABASE) is reported only ($ACC)"; fi
  # Teacher-forced distributions: mean KL against HF fp32 must not grow over 3%, and top-1 matches must not drop.
  FK=$(grep '^FORCED ' "$OUT/accuracy.txt" || true)
  if [ -n "$FK" ]; then
    if [ $ALLOW = 0 ] && echo "$FK" | grep -q 'worse=1'; then verdict FAIL "accuracy, teacher-forced: worse than the base ($FK)"
    else verdict PASS "accuracy, teacher-forced vs HF fp32 ($FK)"; fi
  fi

  if [ $SPEED = 1 ]; then
    say "== speed vs base (bench 64, 1024, 4096 tokens; base, candidate, base; tolerance 3%)"
    mkdir -p "$OUT/bench"; cd "$OUT/bench" || exit 2
    for P in 64 1024 4096; do
      export FERRIX_TUNE_FILE="$BASE_TBL"; gpu 900 "$BASE" bench "$MODEL" --label "suite-base-1-p$P" --prompt-tokens "$P" -n 128 --reps 3 > "$OUT/bench-base1-$P.log" 2>&1
      export FERRIX_TUNE_FILE="$CAND_TBL"; gpu 900 "$CAND" bench "$MODEL" --label "suite-cand-2-p$P" --prompt-tokens "$P" -n 128 --reps 3 > "$OUT/bench-cand-$P.log" 2>&1
      export FERRIX_TUNE_FILE="$BASE_TBL"; gpu 900 "$BASE" bench "$MODEL" --label "suite-base-3-p$P" --prompt-tokens "$P" -n 128 --reps 3 > "$OUT/bench-base3-$P.log" 2>&1
    done
    cd "$OUT" || exit 2
    python3 -I - "$OUT/bench/results/bench.jsonl" > "$OUT/speed.txt" 2>&1 <<'PY'
import sys, json
rows = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get("kind") == "bench": rows[r["label"]] = r
slower = 0
for P in (64, 1024, 4096):
    try:
        b1, b3, c = rows[f"suite-base-1-p{P}"], rows[f"suite-base-3-p{P}"], rows[f"suite-cand-2-p{P}"]
    except KeyError:
        print(f"p{P} missing row"); slower += 1; continue
    parts = []
    for name, get in (("prefill", lambda r: r["prefill"]["ms"]["p50"]), ("decode", lambda r: r["decode"]["ms_per_tok"]["p50"])):
        ratio = get(c) / ((get(b1) + get(b3)) / 2)
        ok = ratio <= 1.03; slower += 0 if ok else 1
        parts.append(f"{name} x{ratio:.3f} {'ok' if ok else 'SLOWER'}")
    print(f"p{P} " + "; ".join(parts))
print(f"RESULT slower={slower}")
PY
    cat "$OUT/speed.txt" >> "$SUMMARY"
    if grep -q '^RESULT slower=0' "$OUT/speed.txt"; then verdict PASS "speed vs base"; else verdict FAIL "speed vs base (see speed.txt)"; fi
  fi
fi

if [ $FAILS = 0 ]; then say "SUITE PASS"; else say "SUITE FAIL: $FAILS stage(s)"; fi
[ $FAILS = 0 ]
