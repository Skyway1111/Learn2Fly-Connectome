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

One enwik8 training step, 64 x 256 bytes, d 128, 4 layers, carried state, 2026-11-07; compiled steps
are the median of ten interleaved rounds of 20:

| What | Eager | Compiled |
|---|---|---|
| Lobe, text layer (fast compartment in layers 2-3, 16-bit selection) | 10.7 ms | 6.98 ms |
| transformer | 10.3 ms | 7.36 ms |
| sparse delta rule, one layer, forward and backward (`sparse_delta`, Triton) | 0.42 ms | the chunked solve 1.76 ms |
| linear scan `lscan`, 64 x 256 x 128, forward and backward | 0.49 ms | |
| top k 28 of 448 over 64 x 256 rows (`top`, any N) | 0.122 ms; 16-bit 0.076 ms | `torch.topk` 0.456 ms |
| quaternion prefix product, 64 x 256 x 8, forward and backward | 0.36 ms (Triton scan, closed-form gradient) | 13.65 ms as torch doubling steps |
| `structure` parity, mod 5, S3; one learner x 3 seeds, 3 workers | 2.1 min | |
| `structure` recall256, 2 learners, 2 workers | 3.2 min | |
| `tasks text` enwik8, 2,500 steps | 1.0 min | |

The sparse delta rule steps through a sequence one program per (sequence, 32 values): a step
gathers and scatters the k columns its key and read select, so its cost is independent of N_f; in
predict mode the key is the last read, so the write's columns and prediction carry in registers.
The backward walks back from F_T, undoing each write. 2.7 us a step at one program per sequence,
0.4 forward and 1.2 backward per step at blocks of 32 values and one warp. The text layer's step
went from 17.9 ms: the kernel for the chunked solve (16.9 to 12.5), `top` for any N (the slow code
at N 448 had fallen back to `torch.topk`, 12.0), the fast compartment in two of four layers,
16-bit selection (7.47 to 7.17 compiled), and the slow code kept in place by its k-th value
(`kth`: `where(a >= kth, relu(a), 0)`, no indices, scatter or gather; 6.98). What did not pay: the input projections fused into one GEMM (slower: a weight
copy a step and non-contiguous slices into `top`); a CUDA kernel with each lane owning one value
column in shared memory (2.2 ms against 0.42 without software-pipelined index loads, and nvcc 12.8
on sm_120 faulted unless a never-taken bounds check guarded the indices); and, earlier, chunks of
64 or 128 and CUDA graphs.

Step time against width (4 layers, 64 x 256 bytes, eager fp32 with TF32, median of five rounds;
the text Lobe with its slow code 4d wide and d/4 active against a transformer with heads of 64):

| d | transformer | Lobe | ratio |
|---|---|---|---|
| 128 (0.86M, 0.86M) | 10.3 ms | 10.7 ms | 1.04 |
| 256 (3.3M, 3.2M) | 18.3 | 19.5 | 1.07 |
| 512 (12.9M, 12.1M) | 51.1 | 53.2 | 1.04 |
| 1,024 (50.9M, 47.2M) | 156.4 | 161.6 | 1.03 |

The same table an hour earlier read 9.1 and 10.5, 19.1 and 18.2, 51.5 and 51.0, 153.5 and 161.6
ms: eager steps vary 5-10% between runs on this card, so compiled medians decide.

At d 1,024 the slow code's dense (B, T, 4d) tensor and the top k over 4,096 units lead. Under TF32
a sequence read in pieces of other lengths changes the GEMMs' rounding (1e-4), and a code's
selection can flip on it; in fp32 a stepwise read matches one call to 7e-7. Recall at 256 pairs
(length 768): 177 s (N_f 256) and 190 s (N_f 1,024) for 3,000 steps at d 64.
