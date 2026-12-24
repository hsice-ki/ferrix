"""Summarize an nsys GPU-trace CSV of decode steps into a scheduling row (test harness, python allowed here only).

usage: timeline.py <cuda_gpu_trace.csv> <label>
Capture: nsys profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -o rep -f true ferrix census <model> --phase decode ...
         nsys stats -r cuda_gpu_trace -f csv -o trace rep.nsys-rep
Writes/updates one row (kind: timeline) in results/timeline.jsonl: GPU span and idle time per token, the distribution of gaps between
consecutive kernels, the host-side token-to-token idle, and the top kernels by time per token.
"""
import collections, csv, json, statistics as st, sys, time

path, label = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(path)))
k = sorted((r for r in rows if r.get("GrdX", "") not in ("", "0")), key=lambda r: int(r["Start (ns)"]))
S = lambda r: int(r["Start (ns)"]); D = lambda r: int(r["Duration (ns)"])
toks, cur = [], []
for r in k:
    cur.append(r)
    if r["Name"].startswith("argmax"):
        toks.append(cur); cur = []
toks = toks[1:] if len(toks) > 1 else toks  # the first step is cold
span = [(S(t[-1]) + D(t[-1]) - S(t[0])) / 1e3 for t in toks]
busy = [sum(D(r) for r in t) / 1e3 for t in toks]
gaps = sorted((S(t[i + 1]) - (S(t[i]) + D(t[i]))) / 1e3 for t in toks for i in range(len(t) - 1))
inter = [(S(toks[i + 1][0]) - (S(toks[i][-1]) + D(toks[i][-1]))) / 1e3 for i in range(len(toks) - 1)]
by = collections.defaultdict(lambda: [0, 0])
for t in toks:
    for r in t:
        by[r["Name"][:30]][0] += 1; by[r["Name"][:30]][1] += D(r)
q = lambda p: gaps[int(p * (len(gaps) - 1))]
row = {"label": label, "kind": "timeline", "unix_time": int(time.time()), "steps": len(toks), "kernels_per_step": len(toks[0]),
       "gpu_span_us": st.mean(span), "kernel_sum_us": st.mean(busy), "idle_between_kernels_us": st.mean(span) - st.mean(busy),
       "idle_share_pct": 100 * (1 - st.mean(busy) / st.mean(span)),
       "gap_us": {"median": st.median(gaps), "mean": st.mean(gaps), "p90": q(0.9), "p99": q(0.99), "max": gaps[-1], "n": len(gaps)},
       "gaps_over_5us_per_step": sum(1 for x in gaps if x > 5) / len(toks),
       "step_to_step_idle_us": {"median": st.median(inter), "mean": st.mean(inter)},
       "top_kernels": [{"kernel": n, "calls_per_step": c / len(toks), "avg_us": d / c / 1e3, "us_per_step": d / 1e3 / len(toks),
                        "share_of_span_pct": 100 * d / 1e3 / len(toks) / st.mean(span)} for n, (c, d) in sorted(by.items(), key=lambda kv: -kv[1][1])[:14]]}
try:
    old = [l for l in open("results/timeline.jsonl").read().splitlines() if json.loads(l)["label"] != label]
except FileNotFoundError:
    old = []
open("results/timeline.jsonl", "w").write("\n".join(old + [json.dumps(row)]) + "\n")
print(f"{label}: {len(toks)} steps, {row['kernels_per_step']} kernels/step | GPU span {row['gpu_span_us']:.0f} us = kernels {row['kernel_sum_us']:.0f} + idle {row['idle_between_kernels_us']:.0f} ({row['idle_share_pct']:.1f}%)")
print(f"gap between kernels: median {row['gap_us']['median']:.2f} us, p99 {row['gap_us']['p99']:.2f} us, max {row['gap_us']['max']:.0f} us | step-to-step idle {row['step_to_step_idle_us']['median']:.1f} us")
for d in row["top_kernels"][:8]:
    print(f"  {d['kernel']:<28}{d['calls_per_step']:>7.1f}/step {d['avg_us']:>8.1f} us avg {d['us_per_step']:>8.1f} us/step {d['share_of_span_pct']:>5.1f}%")
