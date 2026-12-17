"""Aggregate an Nsight Compute capture of one phase into a compute census (test harness, python allowed here only).

usage: census.py <report.ncu-rep> <label> <phase> <tokens> <wall_ms_unprofiled>
Reads the raw page as CSV, weights every kernel's pipe utilization by its duration, and appends one row to results/census.jsonl.
Pipe percentages are of the peak at the profiler's locked clock, so they are comparable between kernels and phases;
FLOP counts are exact instruction counts (HMMA m16n8k16 = 4096 FLOP per warp instruction, FFMA = 2, FADD/FMUL = 1 per thread).
"""
import csv, io, json, subprocess, sys, time, collections

rep, label, phase, tokens, wall_ms = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5])
out = subprocess.run(["ncu", "-i", rep, "--csv", "--page", "raw"], capture_output=True, text=True, check=True).stdout
rows = list(csv.reader(io.StringIO(out)))
hdr, body = rows[0], [r for r in rows[2:] if len(r) == len(rows[0])]  # row 1 holds units
col = {h: i for i, h in enumerate(hdr)}
unit_of = {h: u for h, u in zip(hdr, rows[1])}
BYTES = {"byte": 1.0, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9}
def num(r, k):
    if k not in col or r[col[k]] in ("", "n/a"):
        return 0.0
    v = float(r[col[k]].replace(",", ""))
    return v * BYTES.get(unit_of.get(k, ""), 1.0) if k in ("dram__bytes.sum", "lts__t_bytes.sum") else v
KEYS = {
    "tensor": "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "fma": "sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed",
    "fmaheavy": "sm__inst_executed_pipe_fmaheavy.avg.pct_of_peak_sustained_elapsed",
    "alu": "sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_elapsed",
    "lsu": "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed",
    "xu": "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_elapsed",
    "sm_throughput": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
}
UNIT = {u: m for u, m in zip(hdr, rows[1])}.get("gpu__time_duration.sum", "ms")
SC = {"ns": 1e-6, "us": 1e-3, "usecond": 1e-3, "nsecond": 1e-6, "ms": 1.0, "msecond": 1.0}.get(UNIT, 1.0)  # to milliseconds
num_t = lambda r: num(r, "gpu__time_duration.sum") * SC
tot_ns = sum(num_t(r) for r in body)  # (name kept; unit is ms)
agg = {"kernels": len(body), "profiled_ms": tot_ns}
for k, m in KEYS.items():
    agg[k + "_pct_time_weighted"] = sum(num(r, m) * num_t(r) for r in body) / tot_ns
hmma = sum(num(r, "sm__inst_executed_pipe_tensor_op_hmma.sum") for r in body)
ffma = sum(num(r, "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum") for r in body)
fadd = sum(num(r, "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum") for r in body)
fmul = sum(num(r, "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum") for r in body)
tensor_flop, fp32_flop = hmma * 4096, 2 * ffma + fadd + fmul
agg.update(tensor_flop=tensor_flop, fp32_flop=fp32_flop, tensor_tflop_s_at_unprofiled_wall=tensor_flop / (wall_ms / 1e3) / 1e12,
           fp32_tflop_s_at_unprofiled_wall=fp32_flop / (wall_ms / 1e3) / 1e12,
           dram_gb=sum(num(r, "dram__bytes.sum") for r in body) / 1e9, l2_gb=sum(num(r, "lts__t_bytes.sum") for r in body) / 1e9)
# per kernel family (name up to the first digit-free prefix is enough: group by exact kernel name)
fam = collections.defaultdict(lambda: collections.Counter())
for r in body:
    nm = r[col["Kernel Name"]].split("(")[0]
    f = fam[nm]
    f["calls"] += 1
    f["ns"] += num_t(r)
    f["hmma"] += num(r, "sm__inst_executed_pipe_tensor_op_hmma.sum")
    f["ffma"] += num(r, "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum")
    f["dram"] += num(r, "dram__bytes.sum")
    f["l2"] += num(r, "lts__t_bytes.sum")
    for k, m in KEYS.items():
        f[k] += num(r, m) * num_t(r)
fams = []
for nm, f in sorted(fam.items(), key=lambda kv: -kv[1]["ns"]):
    d = {"kernel": nm, "calls": f["calls"], "ms": f["ns"], "share_pct": 100 * f["ns"] / tot_ns,
         "tensor_flop": f["hmma"] * 4096, "fp32_flop": 2 * f["ffma"], "dram_gb": f["dram"] / 1e9, "dram_gb_s_profiled_clock": f["dram"] / (f["ns"] / 1e3) / 1e9}
    d.update({k + "_pct": f[k] / f["ns"] for k in KEYS})
    fams.append(d)
row = {"label": label, "kind": "census", "phase": phase, "tokens": tokens, "unix_time": int(time.time()), "unprofiled_wall_ms": wall_ms, "totals": agg, "kernels": fams}
lines = []
try:
    lines = [l for l in open("results/census.jsonl").read().splitlines() if json.loads(l)["label"] != label]
except FileNotFoundError:
    pass
open("results/census.jsonl", "w").write("\n".join(lines + [json.dumps(row)]) + "\n")
print(f"{label}: {len(body)} kernels, profiled {agg['profiled_ms']:.2f} ms (locked clock), unprofiled wall {wall_ms:.2f} ms")
print(f"pipe utilization, time-weighted: tensor {agg['tensor_pct_time_weighted']:.1f}%  fma {agg['fma_pct_time_weighted']:.1f}%  alu {agg['alu_pct_time_weighted']:.1f}%  lsu {agg['lsu_pct_time_weighted']:.1f}%  xu {agg['xu_pct_time_weighted']:.1f}%")
print(f"work: tensor {tensor_flop/1e9:.1f} GFLOP ({agg['tensor_tflop_s_at_unprofiled_wall']:.1f} TFLOP/s over the unprofiled wall), fp32 CUDA-core {fp32_flop/1e9:.1f} GFLOP ({agg['fp32_tflop_s_at_unprofiled_wall']:.2f} TFLOP/s); DRAM {agg['dram_gb']:.2f} GB, L2 {agg['l2_gb']:.2f} GB")
print(f"{'kernel':<24}{'calls':>6}{'ms':>9}{'%':>6}{'tensor%':>9}{'fma%':>7}{'alu%':>7}{'lsu%':>7}{'xu%':>6}{'DRAM GB':>9}{'GB/s':>7}")
for d in fams[:14]:
    print(f"{d['kernel']:<24}{d['calls']:>6}{d['ms']:>9.3f}{d['share_pct']:>6.1f}{d['tensor_pct']:>9.1f}{d['fma_pct']:>7.1f}{d['alu_pct']:>7.1f}{d['lsu_pct']:>7.1f}{d['xu_pct']:>6.1f}{d['dram_gb']:>9.3f}{d['dram_gb_s_profiled_clock']:>7.0f}")
