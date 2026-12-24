# Nsight Compute profiles

Hardware-counter profiles of individual kernels. Numbers here come from the GPU, not from our own byte or FLOP estimates, and they supersede those estimates where they disagree. One section per profiled kernel and commit.

How to reproduce (GPU idle, bounded, under the lock; `-s` skips launches so the capture lands on the T = 512 case of `deltanet-test`):

```
export CUDA_VISIBLE_DEVICES=<uuid> PATH=/usr/local/cuda/bin:$PATH
timeout 500 flock -w 120 /tmp/gpu-<uuid>.lock ncu --target-processes all -k regex:dn_scan -s 262 -c 1 \
  --set full --import-source no -o /tmp/dn_scan_512 -f target/release/ferrix deltanet-test --label ncu
ncu -i /tmp/dn_scan_512.ncu-rep --page details      # sections
ncu -i /tmp/dn_scan_512.ncu-rep --page raw | grep smsp__average_warps_issue_stalled   # stall reasons
```

Notes: ncu locks the SM clock to about 1.3 GHz, so profiled durations are longer than normal runs (343 us here against 255 us unprofiled, same ratio as the clocks). Compare ratios and percentages, not absolute microseconds. The skip count `-s 262` depends on the test's launch order; change it if the test changes.

## dn_scan at T = 512, commit 70b7ba2 (RTX 3060, sm_86)

Launch: grid 64 blocks (16 heads x 4 slices) x 128 threads, 145 registers, 33 KB shared memory, 3 blocks per SM possible (limited equally by registers and shared memory), theoretical occupancy 25%, achieved 19%.

| metric | value | reading |
|---|---|---|
| duration / elapsed cycles | 343.7 us / 452K cycles at 1.31 GHz | |
| SM active cycles: avg / min / max | 370K / 337K / 448K | the busiest SM is active 21% longer than the average: load imbalance (below) |
| FMA pipe, % of peak when active | 40.2% (33.3% over elapsed time) | the kernel is not FMA-bound |
| issue slots busy / issued IPC (active) | 57% / 2.29 of 4 | |
| cycles with no eligible warp | 43% | 2.28 active warps per scheduler, only 0.92 eligible |
| instructions executed | 23.75M warp instructions, about 62% FFMA and 22% shared-memory loads | |
| shared-memory load wavefronts / bank conflicts | 5.15M / 8.4K (0.16%) | the swizzle works: no conflicts |
| DRAM / L2 / L1 throughput | 35.5% / 30.3% / 63.8% of peak | memory is not the limit |

Stall breakdown, warps stalled per issued instruction (sum 3.98 cycles per issue):

| reason | cycles | share | meaning |
|---|---|---|---|
| selected (issuing) | 1.00 | 25% | useful |
| short scoreboard | 0.72 | 18% | waiting on shared-memory loads (LDS) |
| not selected | 0.60 | 15% | eligible, another warp issued: scheduler contention, harmless |
| wait | 0.42 | 11% | fixed-latency dependency (FMA to FMA) |
| barrier | 0.31 | 8% | `__syncthreads` (28 per chunk) |
| long scoreboard | 0.26 | 7% | global loads (register-staged A tile) |
| mio throttle | 0.23 | 6% | shared-memory/special-function queue full |
| dispatch stall | 0.23 | 6% | |
| math pipe throttle, branch, no instruction, imc miss | 0.08 / 0.04 / 0.08 / 0.02 | 6% | |

### What the profile says

1. **Load imbalance costs about 17-20%.** 64 equal blocks on 28 SMs with 3 resident per SM: 8 SMs hold 3 blocks, 20 hold 2. The busiest SM is active 448K cycles, the average 370K. Perfect balance alone would give about 1.2x.
2. **Shared-memory latency is the biggest stall** (short scoreboard + mio throttle = 24% of issue cycles), with no bank conflicts. The inner loops load operands and then immediately use them; there is no software pipelining of the loads. Register double-buffering would need roughly 32 more registers (now 145; 3 blocks per SM allows at most 170), so it competes with residency.
3. **Barriers cost 8%** (2 `__syncthreads` per tile step, 14 steps per chunk). Merging the w and q products into one pass over S would cut the steps from 14 to about 10.
4. **Not the limit:** DRAM, L2, shared-memory bank conflicts, global-load latency (7%), divergence (31.98 of 32 active threads).

A balanced kernel with the FMA pipe at 70-80% would run in roughly 40% of the current time; a realistic target with the changes above is 1.3-1.5x on `dn_scan`, about 1.5 ms of the 39 ms p512 prefill.

## tc_64x64x32_s4 on MLP down (N = 1024, K = 3584, M = 512), commit 57c76bd (RTX 3060, sm_86)

Reproduce: `ncu -k regex:"^tc_64x64x32_s4$" -s 1050 -c 1 --set full ... ferrix gemm-tune` (the skip count lands on the MLP-down, M = 512 case; it depends on `gemm-tune`'s launch order).

| metric | value | reading |
|---|---|---|
| duration | 305 us at 1.31 GHz | |
| grid / resident | 128 blocks, 96 registers, 2 blocks per SM (56 slots) | 2.29 waves |
| L2 cache throughput | 81.2% of peak | **the limit** |
| DRAM throughput / L2 hit rate | 40.5% / 76.5% | |
| L1/TEX throughput | 55.5% | |
| tensor pipe active / hmma instructions | 37.0% / 18.5% of peak | |
| issue slots busy | 19.6% (no eligible warp 80%) | few warps, long instruction latencies |
| SM active cycles: avg / min / max | 354K / 275K / 398K | 12% imbalance at the end |
| top stalls (warps per issue) | math pipe throttle 2.92, wait 2.47, short scoreboard 1.16, long scoreboard 0.88, barrier 0.79 | |

Reading: with 64x64 tiles every output tile re-reads its X and W slabs from L2 (0.031 bytes per FLOP; 128x64 needs 0.023), so L2 bandwidth, not the tensor pipe or DRAM, caps the kernel. Tiles that cut L2 traffic need enough blocks to fill the SMs, which at N = 1024 means split-K, and that did not win (FINDINGS F26).

## Decode timeline (nsys), 19 steps after a 256-token prompt

The numbers below are from the plain launch path. `census --phase decode` now runs the CUDA-graph decode that `generate` uses; `--cuda-graph-trace=node` lists the kernels inside the graph one by one.

Capture: `nsys profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -f true ferrix census <model> --phase decode --tokens 256 --decode 20`, then `nsys stats -r cuda_gpu_trace -f csv` and `eval/timeline.py` (rows in `results/timeline.jsonl`).

| | before the GEMV change (v6) | after (107cfd9) |
|---|---|---|
| kernels per step | 424 | 424 |
| GPU span per step | 6061 us | 5697 us |
| sum of kernel durations | 5779 us | 5401 us |
| idle between kernels | 282 us (4.7%) | 296 us (5.2%) |
| gap between consecutive kernels, median / p99 | 0.64 / 1.0 us | 0.64 / 1.3 us |
| step-to-step idle (host sync + enqueue) | 20 us | 24 us |
| GEMV share of the span | 83.3% (5.05 ms) | 83.2% (4.74 ms) |

After the change the non-GEMV kernels sum to about 0.66 ms (RMSNorm 160 us, simple attention 135 us, DeltaNet decode 124 us, residual add 51 us, gated norm 46 us, conv 54 us, swiglu 29 us, gates 21 us), the idle gaps to 0.3 ms.
