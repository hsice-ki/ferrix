"""Where a card sits idle: summarize an nsys GPU trace of one phase (test harness, python allowed here only).

usage: timeline.py <cuda_gpu_trace.csv> <label> [ms of the same run without nsys]      (eval/timeline.sh makes the trace; --selftest checks the arithmetic)
For each card: how the captured time splits into kernels, copies with no kernel beside them and nothing, between which pairs
of kernels the time without a kernel lies, and the kernels that take most of it. nsys slows the host down, above all at each
launch of a CUDA graph, so gaps between the steps of an answer are mostly its own: the time without nsys says what is real. Writes or replaces one row per label and card in results/timeline.jsonl.
"""
import collections, csv, json, os, sys, time


def merged(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def total(iv):
    return sum(b - a for a, b in merged(iv))


def short(name):
    return name.split("(")[0].replace("[CUDA ", "[")[:30]


def analyse(rows):
    """One card's rows of the trace. Times in ns."""
    kern, copy = [], []
    for r in rows:
        a = int(r["Start (ns)"]); b = a + int(r["Duration (ns)"])
        (kern if r.get("GrdX") not in (None, "", "0") else copy).append((a, b, r["Name"]))
    kern.sort(); copy.sort()
    every = [(a, b) for a, b, _ in kern + copy]
    span = max(b for _, b in every) - min(a for a, _ in every)
    busy_k, busy = total([(a, b) for a, b, _ in kern]), total(every)
    pairs = collections.defaultdict(lambda: [0, 0, 0, 0])  # total, times, longest, copying
    sizes = [0, 0, 0, 0]
    copies = merged([(a, b) for a, b, _ in copy])
    i, end, last = 0, None, None
    for a, b, name in kern:
        if end is not None and a > end:
            while i < len(copies) and copies[i][1] <= end:
                i += 1
            j, covered = i, 0
            while j < len(copies) and copies[j][0] < a:
                covered += max(0, min(copies[j][1], a) - max(copies[j][0], end))
                j += 1
            g = a - end
            p = pairs[(short(last), short(name))]
            p[0] += g; p[1] += 1; p[2] = max(p[2], g); p[3] += covered
            sizes[0 if g < 2e3 else 1 if g < 2e4 else 2 if g < 2e5 else 3] += g
        if end is None or b > end:
            end, last = b, name
    by = collections.defaultdict(lambda: [0, 0])
    for a, b, name in kern:
        v = by[short(name)]; v[0] += b - a; v[1] += 1
    steps, cur = [], []
    for _, _, name in kern:
        cur.append(name)
        if name.startswith("argmax"):
            steps.append(cur); cur = []
    steps = steps[1:] if len(steps) > 1 else steps  # the first step is cold
    return {"span_us": span / 1e3, "kernels_us": busy_k / 1e3, "copies_only_us": (busy - busy_k) / 1e3, "idle_us": (span - busy) / 1e3,
            "top": [{"kernel": k, "us": v[0] / 1e3, "calls": v[1]} for k, v in sorted(by.items(), key=lambda kv: -kv[1][0])[:6]],
            "kernels": len(kern), "steps": len(steps), "kernels_per_step": len(steps[0]) if steps else len(kern),
            "gap_us_by_size": [s / 1e3 for s in sizes],
            "gaps": [{"before": x, "after": y, "us": v[0] / 1e3, "times": v[1], "longest_us": v[2] / 1e3, "copying_us": v[3] / 1e3}
                     for (x, y), v in sorted(pairs.items(), key=lambda kv: -kv[1][0])[:10]]}


def show(label, dev, r, wall_us):
    share = lambda v: f"{100 * v / r['span_us']:.1f}%"
    print(f"{label}: {dev}{r['span_us'] / 1e3:.2f} ms under nsys = kernels {share(r['kernels_us'])} + copies alone {share(r['copies_only_us'])}"
          f" + idle {share(r['idle_us'])} ({r['kernels']} kernels)")
    if wall_us:
        print(f"  without nsys {wall_us / 1e3:.2f} ms, of which {max(0, 100 * (1 - r['kernels_us'] / wall_us)):.1f}% are not in a kernel")
    print("  kernels:  " + ", ".join(f"{t['kernel']} {100 * t['us'] / r['kernels_us']:.0f}% ({t['calls']})" for t in r["top"]))
    a, b, c, d = r["gap_us_by_size"]
    print(f"  time without a kernel, by the length of the gap: under 2 us {a:.0f} us, 2 to 20 us {b:.0f}, 20 to 200 us {c:.0f}, longer {d:.0f}")
    print("  where it lies:   total us  times  longest  copying  between")
    for g in r["gaps"][:8]:
        print(f"  {'':<15}{g['us']:>10.0f}{g['times']:>7}{g['longest_us']:>9.0f}{g['copying_us']:>9.0f}  {g['before']} -> {g['after']}")


def selftest():
    k = lambda n, a, d: {"Name": n, "Start (ns)": str(a), "Duration (ns)": str(d), "GrdX": "1"}
    r = analyse([k("a", 0, 10000), {"Name": "[CUDA memcpy]", "Start (ns)": "10000", "Duration (ns)": "4000", "GrdX": ""}, k("b", 20000, 10000)])
    assert (r["span_us"], r["kernels_us"], r["copies_only_us"], r["idle_us"]) == (30, 20, 4, 6), r
    assert r["gaps"] == [{"before": "a", "after": "b", "us": 10, "times": 1, "longest_us": 10, "copying_us": 4}], r["gaps"]
    print("timeline.py: selftest passed")


def main():
    path, label = sys.argv[1], sys.argv[2]
    wall_us = float(sys.argv[3]) * 1e3 if len(sys.argv) > 3 and sys.argv[3] else 0
    by_card = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r.get("Start (ns)", "").isdigit():
            by_card[r.get("Device", "0").rsplit("(", 1)[-1].rstrip(")")].append(r)  # the number: nsys names a lone visible card wrongly
    os.makedirs("results", exist_ok=True)
    try:
        old = [l for l in open("results/timeline.jsonl").read().splitlines() if json.loads(l)["label"] != label]
    except FileNotFoundError:
        old = []
    for dev, rows in sorted(by_card.items()):
        r = analyse(rows)
        show(label, f"card {dev}: " if len(by_card) > 1 else "", r, wall_us if len(by_card) == 1 else 0)
        old.append(json.dumps({"label": label, "kind": "timeline", "card": dev, "unix_time": int(time.time()), **r}))
    open("results/timeline.jsonl", "w").write("\n".join(old) + "\n")


selftest() if sys.argv[1] == "--selftest" else main()
