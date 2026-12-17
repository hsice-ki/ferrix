"""Compare result rows (test harness, python allowed here only).

usage: compare.py accuracy <label_a> <label_b> ...   one line per label, logits and worst layer
       compare.py bench    <label_a> <label_b> ...   one line per label, speed
Reads results/accuracy.jsonl or results/bench.jsonl in the current directory.
"""
import json, sys

kind, labels = sys.argv[1], sys.argv[2:]
path = {"accuracy": "results/accuracy.jsonl", "bench": "results/bench.jsonl", "agg": "results/accuracy.jsonl"}[kind]
rows = {json.loads(l)["label"]: json.loads(l) for l in open(path)}
for lab in ([] if kind == "agg" else labels):
    r = rows.get(lab)
    if r is None:
        print(f"{lab}: MISSING"); continue
    tag = f"{lab:28} git {r.get('git','-'):8} dirty {str(r.get('dirty','-')):5}"
    if kind == "accuracy":
        L, g = r["logits"], r["greedy"]
        worst = max((x["ours_vs_fp32_rel_l2"] / x["hfbf16_vs_fp32_rel_l2"] for x in r["layers"]), default=float("nan"))
        print(f"{tag} | logit relL2 vs fp32 {L['ours_vs_fp32']['rel_l2']:.5f} (hf bf16 {L['hfbf16_vs_fp32']['rel_l2']:.5f}) "
              f"top1 {L['ours_vs_fp32']['top1_match']} | greedy prefix==hf bf16: {g['match_prefix_vs_bf16']} | worst layer ours/hfbf16 {worst:.2f}")
    elif r["kind"] == "reference":
        print(f"{tag} | prefill {r['prefill']['tok_s_median']:.0f} tok/s | decode {r['decode']['ms_per_tok']:.3f} ms/tok ({r['decode']['tok_s_median']:.1f} tok/s) [reference]")
    else:
        p, d = r["prefill"], r["decode"]
        print(f"{tag} | gemm {r['config'].get('gemm','fp32_tiled_64x64x16'):22} | prefill {p['ms']['p50']:.2f} ms p50 = {p['tok_s']:.0f} tok/s"
              f" | decode {d['ms_per_tok']['p50']:.3f} ms/tok p50 ({d['tok_s']:.1f} tok/s), {d['bw_pct_peak']:.1f}% bw"
              f" | sanity {len(r.get('sanity_warnings', []))} warn")


def agg():
    """compare.py agg <prefix_a> <prefix_b> <prompt names...>: per-prompt logit error ratios (ours/hf-bf16, both vs hf fp32) and means."""
    import statistics as st
    pa, pb, names = sys.argv[2], sys.argv[3], sys.argv[4:]
    rows = {json.loads(l)["label"]: json.loads(l) for l in open("results/accuracy.jsonl")}
    print(f"{'prompt':6} {'tok':>5} | {'hf bf16':>8} | {pa:>10} {'ratio':>6} | {pb:>10} {'ratio':>6} | greedy==hf-bf16 prefix")
    ra, rb = [], []
    for n in names:
        a, b = rows[f"{pa}-{n}"], rows[f"{pb}-{n}"]
        hf = a["logits"]["hfbf16_vs_fp32"]["rel_l2"]
        x, y = a["logits"]["ours_vs_fp32"]["rel_l2"], b["logits"]["ours_vs_fp32"]["rel_l2"]
        ra.append(x / hf); rb.append(y / hf)
        print(f"{n:6} {len(a['prompt_ids']):5} | {hf:8.5f} | {x:10.5f} {x/hf:6.2f} | {y:10.5f} {y/hf:6.2f} | {a['greedy']['match_prefix_vs_bf16']}/{b['greedy']['match_prefix_vs_bf16']}")
    for p, v in ((pa, ra), (pb, rb)):
        print(f"{p}: mean ratio ours/hf-bf16 {st.mean(v):.2f}  median {st.median(v):.2f}  max {max(v):.2f}  (n={len(v)})")


if kind == "agg":
    agg()
