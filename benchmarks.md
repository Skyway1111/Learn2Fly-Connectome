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

## The Lobe (`learn2fly/lobe/`, design.md)

One enwik8 training step, 64 x 256 bytes, d 128, 4 layers, carried state, 2026-11-07:

| What | Eager | Compiled (warm cache) |
|---|---|---|
| Lobe, predict only | 17.9 ms | 14.0 ms (2.4 s warm-up; 38 s cold) |
| Lobe, two codes, N_f 256 | 20.2 ms | 12.3 ms |
| Lobe, text layer (two codes, 8 active fast units, no rings) | 17.7 ms | 11.5 ms |
| Lobe, predict and recall | 33.3 ms | |
| transformer | 10.0 ms | 7.5 ms |
| bf16 autocast (`--amp`): Lobe, two codes, transformer | 20.8, 23.8, 10.8 ms (slower at d 128) | |
| top k 32 of 512 over 64 x 256 rows | 0.115 ms (Triton bisection) | `torch.topk` 0.465 ms |
| Lobe, predict, 8 quaternion rings added | 22.2 ms | |
| quaternion prefix product, 64 x 256 x 8, forward and backward | 0.36 ms (Triton scan, closed-form gradient) | 13.65 ms as torch doubling steps |
| `structure` S3, 2 quaternion learners x 3 seeds, 5 workers | 1.2 min | |
| `structure` combine, rename, increment; 3 learners, 5 workers | 2.2 min | |
| `structure` parity, mod 5, S3; 4 learners x 3 seeds, 5 workers | 5.2 min | |

From the prototype's 36 ms (predict, eager): per-unit arithmetic on the k active values rather
than the dense code, 27.5 to 20.4 ms; the Triton top k and in-place scatter, 19.5; predict's
key is the read a step back, so its A and key-state products are the reads' a row down, 17.9.
What did not pay at 256 bytes: chunks of 64 or 128 (30.8 and 23.3 ms: more, smaller kernels);
the chunk's explicit inverse (23.2 ms at one chunk); CUDA graphs (`reduce-overhead`) overwrite
the carried state between chunks. The eager step is GPU-bound: the T x T x N products, the
triangular solve and its backward (2.3 ms), and dense (B, T, N) gradient accumulation lead.

Step time against width (4 layers, 64 x 256 bytes, eager; the text Lobe with its slow code 4d
wide and d/4 active against a transformer with heads of 64):

| d (parameters) | transformer fp32 / bf16 | Lobe fp32 / bf16 | ratio fp32 / bf16 |
|---|---|---|---|
| 128 (0.9M) | 9.0 / 10.6 ms | 17.4 / 21.2 ms | 1.93 / 2.00 |
| 256 (3M) | 17.2 / 11.6 | 24.6 / 24.4 | 1.43 / 2.10 |
| 512 (11-13M) | 47.9 / 28.7 | 55.0 / 50.6 | 1.15 / 1.76 |
| 1,024 (44-51M) | 143.5 / 88.6 | 148.5 / 126.1 | 1.03 / 1.42 |

The compartments' overhead amortizes with width; in bf16 the Lobe's fp32 selection and dense
4d-wide code tensor stay behind. Recall at 256 pairs (length 768): the Lobe 162 s (N_f 256) and
284 s (N_f 1,024) for 3,000 steps at d 64.
