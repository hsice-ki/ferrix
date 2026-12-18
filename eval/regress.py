"""Regression gate (issue #29): compare a bench row against a baseline row, exit 1 on slowdown.

usage: regress.py <candidate_label> <baseline_label> [--tol 0.03]
       regress.py --acc <candidate_sha_tag> <baseline_sha_tag> [--acc-tol 0.10]
Speed mode checks prefill p50 ms and decode ms/token p50 of two bench rows (results/bench.jsonl); refuses rows
from a dirty tree or with sanity warnings.
Accuracy mode compares the 9 prompt rows "acc-<tag>-<prompt>" (results/accuracy.jsonl): fails if any prompt's
logit rel L2 vs fp32 grows by more than acc-tol (WORSE), if the greedy prefix vs HF bf16 gets shorter (WORSE),
or if it changes at all in either direction (CHANGED: review, see issue #50).
"""
import json, sys

args = sys.argv[1:]
tol = 0.03
if "--tol" in args:
    i = args.index("--tol"); tol = float(args[i + 1]); del args[i:i + 2]
PROMPTS = ["fr", "p1", "p2", "p3", "p4", "med", "p5", "p6", "long"]
if args[:1] == ["--acc"]:
    acc_tol = 0.10
    if "--acc-tol" in args:
        i = args.index("--acc-tol"); acc_tol = float(args[i + 1]); del args[i:i + 2]
    if len(args) != 3:
        sys.exit(__doc__)
    accs = {}
    for l in open("results/accuracy.jsonl"):
        r = json.loads(l)
        accs[r["label"]] = r
    bad = False
    for pr in PROMPTS:
        c, b = accs.get(f"acc-{args[1]}-{pr}"), accs.get(f"acc-{args[2]}-{pr}")
        if c is None or b is None:
            sys.exit(f"FAIL: missing accuracy row for {pr} ({args[1]} or {args[2]})")
        if c.get("dirty") or b.get("dirty"):
            sys.exit(f"FAIL: dirty-tree accuracy row for {pr}")
        cr, br = c["logits"]["ours_vs_fp32"]["rel_l2"], b["logits"]["ours_vs_fp32"]["rel_l2"]
        cg, bg = c["greedy"]["match_prefix_vs_bf16"], b["greedy"]["match_prefix_vs_bf16"]
        ratio = cr / br
        verdict = "ok" if ratio <= 1 + acc_tol and cg == bg else ("WORSE" if cg < bg or ratio > 1 + acc_tol else "CHANGED")
        bad |= verdict != "ok"  # CHANGED = greedy prefix moved up: review it (issue #50)
        print(f"{pr:5} relL2 {cr:.5f} vs {br:.5f} x{ratio:.3f} | greedy prefix {cg} vs {bg} [{verdict}]")
    sys.exit(1 if bad else 0)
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
