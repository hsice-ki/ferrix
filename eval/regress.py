"""Regression gate (issue #29): compare a bench row against a baseline row, exit 1 on slowdown.

usage: regress.py <candidate_label> <baseline_label> [--tol 0.03]
Speed mode checks prefill p50 ms and decode ms/token p50 of two bench rows (results/bench.jsonl); refuses rows
from a dirty tree or with sanity warnings.
Accuracy is not compared here: one run per build cannot tell a change from noise (#63). eval/suite.sh repeats each prompt.
"""
import json, sys

args = sys.argv[1:]
tol = 0.03
if "--tol" in args:
    i = args.index("--tol"); tol = float(args[i + 1]); del args[i:i + 2]
if len(args) != 2:
    sys.exit(__doc__)
rows = {}
for l in open("results/bench.jsonl"):
    r = json.loads(l)
    if r.get("kind") == "bench":
        rows[r["label"]] = r
cand, base = (rows.get(a) for a in args)
for name, r in zip(args, (cand, base)):
    if r is None:
        sys.exit(f"FAIL: no bench row '{name}'")
    if r.get("dirty"):
        sys.exit(f"FAIL: row '{name}' was measured on a dirty tree (protocol: invalid)")
    if r.get("sanity_warnings"):
        sys.exit(f"FAIL: row '{name}' has sanity warnings: {r['sanity_warnings']}")
checks = [("prefill p50 ms", cand["prefill"]["ms"]["p50"], base["prefill"]["ms"]["p50"]),
          ("decode ms/tok p50", cand["decode"]["ms_per_tok"]["p50"], base["decode"]["ms_per_tok"]["p50"])]
bad = False
for what, c, b in checks:
    ratio = c / b
    verdict = "ok" if ratio <= 1 + tol else "SLOWER"
    bad |= verdict == "SLOWER"
    print(f"{what:18} {args[0]} {c:.3f} vs {args[1]} {b:.3f} -> x{ratio:.3f} [{verdict}, tol {tol:.0%}]")
sys.exit(1 if bad else 0)
