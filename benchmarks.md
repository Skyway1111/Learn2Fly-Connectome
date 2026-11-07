# Benchmarks

Current numbers on the development machine (RTX 5080, 16 cores), 2026-11-05. Earlier
measurements are in git history.

| What | Time |
|---|---|
| `check --watch`, save to report | 4.7 s |
| `check`, cold process, 1 seed | 8.0 s (4.6 s to ready) |
| `check --full`, 2 seeds: fast rows, PER, calcium, loom, propagation | 89 s (brain-wide adaptation keeps more lanes awake) |
| `check --kernel`, f64 GPU vs CPU on 5,000 cells | 3.5 s (a kernel rebuild adds about 40 s) |
| A joint read: 8,028 brain-seconds over 92 launches of 20 runs | 41.5 s, 33.2 s of it in the kernel; 173 s on 2026-11-05's morning code |
| Kernel, joint workload (whole brain, 18 runs, 6.2 s under sugar) | 4.6 ms per brain-second (5.1 at 34 runs) |
| Graph load (cached CSR) | 0.2 s |
| Extension import while its sources are unchanged | 0.1 s |
| Poisson input, 64 runs x 7.2 s x 4,000 cells, on the device | 0.1 s |
| Joint readout fit (L-BFGS-B, exact gradients) | 0.9 s |
| Learning battery, whole-MB rate model (`battery --learners fly`), GPU | 35 s (133 s with the calibration) |
| Learning battery, 19A's spiking circuit, 4 seeds, draft rows | 507 s |

Kernel phases per 1.8 ms block on the joint workload at 18 runs (CTA 0's clock), before and after
the lane records, the bitmap-driven scan and the hub queue: scan 55 -> 12 us, lanes 83 -> 64,
scatter 18 -> 29, barrier wait 43 -> 4; 7.29 -> 4.64 ms a brain-second. Per brain the kernel is
cheapest at 18 to 26 runs a launch (10: 5.08, 18: 4.64, 26: 4.76, 34: 5.12), so branch launches
hold 20 (`matched.LAUNCH_RUNS`). What did not pay: int32 inbox sums alone (2%), wider launches
alone (3%), fast f32 `exp` (0%), more scan chunks a pass (spills doubled the scan), gating the old
pass-based scan on the bitmap (its cost was pass latency), an L2 prefetch of the next lane.
