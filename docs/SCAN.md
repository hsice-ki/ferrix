# DeltaNet scan: where the overhead is and what was tried

## What the scan does
Prefill splits the prompt into 64-token chunks. Each chunk must use the 128x128 memory matrix S left by the chunk before it, so the scan is a sequential chain over chunks. The kernel `dn_scan` (grid 16 heads x NS column slices) runs that chain for its slice of columns. Within one chunk the block runs 14 tiles: 4 for `w S`, 4 for `q S`, 2 for `Aq v`, 4 for `k^T v`. Each tile is staged from global memory into shared memory `Tl`, then multiplied.

At T=512 that is 8 chunks x 14 tiles = 112 tile steps per block. Cost is about 237 us per call (18 calls per prefill, 4.3 ms total, 11% of prefill; `docs/PROFILES.md`).

## Overhead, by source
Ordered by what the profiles support:
1. **Too few warps per SM.** 64 blocks x 4 warps on 28 SMs. Nsight shows about 43% of issue slots with no eligible warp. This is the main stall.
2. **Shared-memory latency** (24%), from the 4x4 register tiles reading `Tl`, `Ss`, `Vn` in every k step.
3. **Barriers** (8%). Two `__syncthreads` per tile.
4. **Real FP32 work.** The fp32 FMA floor for this math is about 1.5 ms per prefill at 512 tokens (1.07 GFLOP per layer, 12.7 TFLOP/s peak). Today's 4.3 ms is about 35% of peak.

So the reducible part is items 1 to 3, not the arithmetic.

Fixed overheads that do not depend on the kernel: `dn_scan` launches are not a bottleneck (18 per prefill), and the load-time autotune only picks the slice count (4 on this GPU) once per process, at 0.2 to 0.35 s of startup (`docs/AUTOTUNE.md`). Neither is per-token cost.

## Experiment 1: ping-pong staging (branch `scan-overhead`, commit ae98e23)
Change: `Tl` becomes `Tl2[2][2048]`. The next tile's store goes into the other buffer, so one barrier per tile is enough.

| | base (679d4da) | ping-pong |
|---|---|---|
| dn_scan per call, T=512 (single profile run, no A-B-A) | 237 us | 371 us |
| prefill 512 | 38.9 ms | 41.3 ms |
| shared memory per block | 33 KB | 41 KB |
| blocks per SM | 3 | 2 |
| `deltanet-test` | PASS | PASS, variants bit-identical |

Why it lost: the device gives 100 KB of shared memory per SM. At 33 KB per block (+1 KB reserved) three blocks fit. At 41 KB only two fit. With 64 blocks, 8 blocks wait for a second wave. Removing one barrier per tile saved less than the lost occupancy cost. Recorded as F33. Not merged.

Lesson: on this kernel shared-memory size sets occupancy, which matters more than barrier count. Any change must keep shared memory at or below 33 KB per block, or give up 3 blocks per SM on purpose.

## Experiment 2 (option A): drop the Vn buffer so ping-pong fits
Not built. The byte budget rules it out. Three blocks per SM need at most 33.1 KB per block (100 KB per SM, 1 KB reserved per block). `Ss` (16 KB) + `Tl` (8 KB) + `cs` already use 24.3 KB, so ping-pong `Tl` (16 KB) fits only if `Vn` (8 KB) goes. `Vn` holds v_new from tile 3 and is read in tiles 8 to 13, while `Tl` is written and read in every tile. There is no free slot. Removing `Vn` needs a different tile schedule or lower precision (rejected: accuracy). Recorded here so the option is not retried blind.

## Experiment 3 (option B): 256 threads, 2-row thread tiles
Branch `scan-b-256`. Each thread owns 2 rows x 4 cols; k order per element unchanged, so output is bit-identical. Launch configs in `src/gpu.rs` (`SCAN_VARIANTS`) and `src/selftest.rs` changed to 8 threads per column.

| | base (128 thr, 4x4) | B, default bounds | B, minBlocks 3 |
|---|---|---|---|
| dn_scan per call, T=512 (single run) | 237 us | 322 us | 304 us |
| registers / spill | not measured | 85 / 0 | 80 / 16 B |
| blocks per SM | 3 | 2 | 3 |
| `deltanet-test` | PASS | PASS | PASS |

Why it lost: occupancy went up as intended, but the 2x4 tile loads the `Ss` row for every 8 FMAs instead of every 16. Shared-memory reads per FMA doubled, and the scan is already shared-memory bound (24% stall in Nsight). Recorded as F34. Not merged.

## Next options (not tried)
- **D. Keep 4x4 tiles, raise warps another way.** Split the k loop of P1 and P2 across two half-blocks with a shared-memory reduction. Adds a reduction, so order changes unless the split is by output element. Untested.
- **C. Parallel chunk scan (changes rounding).** Only with the 9-prompt accuracy check passing. Not started.

Result of A and B: neither is a gain. Base dn_scan stays the best of the three. Any future change needs `deltanet-test` bit-identity, the 9-prompt accuracy check, and an A-B-A run (1 warm-up + 5 runs) before it can be called a gain.

## How to reproduce
```
scripts/run.sh deltanet-test
bash /tmp/dnprof2.sh        # per-op prefill profile, label scratch-dn (gpu-server)
```
The dnprof2 script deletes its scratch rows, so the numbers above are not kept in `results/`.

Correction (issue #50): the bit-identity claim above was checked only at T=512. On p6 (735 tokens, two chunks) the branch changes the logits in the 4th digit and flips greedy token 6. Do not merge the branch until #50 is closed.
