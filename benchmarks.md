# Benchmarks

Current numbers on the development machine (RTX 5080, 16 cores), 2026-11-05. Earlier
measurements are in git history.

| What | Time |
|---|---|
| `check --watch`, save to report | 4.7 s |
| `check`, cold process, 1 seed | 8.0 s (4.6 s to ready) |
| `check --full`, 2 seeds: fast rows, PER, calcium, loom, propagation | 95 s |
| `check --kernel`, f64 GPU vs CPU on 5,000 cells | 3.5 s (a kernel rebuild adds about 40 s) |
| A joint read: 7,297 brain-seconds over 55 launches of 34 runs | 63.9 s, 54.1 s of it in the kernel; 173 s on 2026-11-05's morning code |
| Kernel, joint workload (whole brain, 34 runs, 6.2 s under sugar) | 7.1 ms per brain-second |
| Graph load (cached CSR) | 0.2 s |
| Extension import while its sources are unchanged | 0.1 s |
| Poisson input, 64 runs x 7.2 s x 4,000 cells, on the device | 0.1 s |
| Joint readout fit (L-BFGS-B, exact gradients) | 0.9 s |

Kernel phases per 1.8 ms block on the joint workload at 34 runs (CTA 0's clock): scan 101 us,
lanes 156 us (763k of 5.6M lanes active), scatter 38 us, barrier wait 66 us. Every phase grows
linearly with the runs, so wider batches gain little (18 -> 34 runs: 7.27 -> 7.08 ms a
brain-second). The int32 inbox (one 32 B sector a line) moved the lanes 92 -> 83 us at 18 runs,
fast f32 `exp` and division nothing, and more scan chunks a pass (`CH` 8) doubled the scan
through register spills. What is left points at the lane state's layout: each active lane reads
v, ge, gi, ref, frozen and its mask from six arrays, about seven 32 B sectors for 30 B used.
