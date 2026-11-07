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

One enwik8 training step, 64 x 256 bytes, d 128, 4 layers, carried state, 2026-11-07.
Compiled models with fused AdamW and gradient clipping, median of ten interleaved rounds of 20,
with no concurrent training jobs:

| What | Eager | Compiled |
|---|---|---|
| Lobe, sparse slow code 448, fast compartment in layers 2-3, 827,144 parameters | | 6.60 ms |
| Lobe, dense squared slow code, same parameters and recurrent state | | 6.45 ms |
| transformer, 859,136 parameters | | 7.27 ms |
| sparse delta rule, one layer, forward and backward (`sparse_delta`, Triton) | 0.42 ms | the chunked solve 1.76 ms |
| linear scan `lscan`, 64 x 256 x 128, forward and backward | 0.49 ms | |
| top k 28 of 448 over 64 x 256 rows (`top`, any N) | 0.122 ms; 16-bit 0.076 ms | `torch.topk` 0.456 ms |
| quaternion prefix product, 64 x 256 x 8, forward and backward | 0.36 ms (Triton scan, closed-form gradient) | 13.65 ms as torch doubling steps |
| `structure` parity, mod 5, S3; one learner x 3 seeds, 3 workers | 2.1 min | |
| `structure` recall256, 2 learners, 2 workers | 3.2 min | |
| `tasks text` enwik8, 2,500 steps | 1.0 min | |

Peak extra allocated memory per compiled training step is 574 MiB for the sparse Lobe,
614 MiB for dense squared, and 655 MiB for the transformer. This excludes resident parameters,
optimizer state and recurrent inputs. The activation changes quality without adding parameters.

Forgotten use counts, warmed GPU calls, including their final state and scratch allocations:

| B, T, N_f, k | dense scan | event counts | dense peak scratch | event peak scratch |
|---|---|---|---|---|
| 64, 256, 256, 8 | 0.153 ms | 0.111 ms | 48 MiB | 0.75 MiB |
| 128, 768, 1,024, 8 | 6.00 ms | 0.159 ms | 1,152 MiB | 5.00 MiB |
| 4, 4,096, 4,096, 8 | 3.32 ms | 0.799 ms | 768 MiB | 0.75 MiB |

`counts` applies decay only when a unit is touched, then decays the final N_f values once.
Scratch is O(B N_f + B T k), not O(B T N_f). Maximum count error against the dense scan is
8e-6 in these cases. Forward values and every sparse-delta gradient agree with a direct
float64 recurrence to 8e-6 on the checked shapes. The shifted kernel now supports unequal write
weights, so forgotten counts retain its register reuse. These are component timings, not full
training speedups. Full-bank F copies remain.

One actor step, 256 environments, d 64, two layers, median of ten interleaved rounds of 100:
eager 2.36 ms, `tasks.Actor` CUDA graph 0.188 ms, 12.5 times faster. The graph adds 36.8 MiB
of allocated tensors and 88 MiB of reserved device memory to 16.55 MiB of recurrent state for
the batch. This is an execution-cache tradeoff, not smaller model state. Input strides are
preserved for exact TF32 parity. Episodes start eagerly, and graph kernels read updated weights.
Quaternion and Boolean-register configurations retain eager stepping because they copy CPU tables.

The sparse delta rule steps through a sequence one program per (sequence, 32 values): a step
gathers and scatters the k columns its key and read select, so its cost is independent of N_f; in
predict mode the key is the last read, so the write's columns and prediction carry in registers.
The backward walks back from F_T, undoing each write. 2.7 us a step at one program per sequence,
0.4 forward and 1.2 backward per step at blocks of 32 values and one warp. The text layer's step
went from 17.9 ms: the kernel for the chunked solve (16.9 to 12.5), `top` for any N (the slow code
at N 448 had fallen back to `torch.topk`, 12.0), the fast compartment in two of four layers,
16-bit selection (7.47 to 7.17 compiled), and the slow code kept in place by its k-th value
(`kth`: `where(a >= kth, relu(a), 0)`, no indices, scatter or gather; 6.98); the latch's own
output map and the fast read's gate then cost one d x d product a layer and are paid for by a
narrower slow code (6.69 against the transformer's 7.07, the same day). Product keys for the slow
code (two halves of sqrt N sub-keys, `embedding_bag` over k rows) step 134.5 ms at d 1,024 against
the dense code's 182.3 and the transformer's 174.7, and cost 0.05 bits at d 128 and 512. What did not pay: the input projections fused into one GEMM (slower: a weight
copy a step and non-contiguous slices into `top`); a CUDA kernel with each lane owning one value
column in shared memory (2.2 ms against 0.42 without software-pipelined index loads, and nvcc 12.8
on sm_120 faulted unless a never-taken bounds check guarded the indices); and, earlier, chunks of
64 or 128 and full text-training CUDA graphs.

Step time against width, four layers and 64 x 256 bytes, eager fp32 with TF32 and fused AdamW.
The slow code is 4d wide. Five interleaved rounds of 20, after pruning unused readouts.
Dense squared saves memory but is about 3.5% slower than sparse at these widths:

| d | parameters, Lobe / transformer | sparse Lobe | dense squared Lobe | transformer |
|---|---|---|---|---|
| 512 | 12.61M / 12.87M | 57.27 ms | 59.22 ms | 52.99 ms |
| 1,024 | 49.34M / 50.91M | 155.80 ms | 161.34 ms | 150.64 ms |

Peak extra allocations at d 1,024 are 5,234, 4,977 and 4,835 MiB respectively. Large-width
compiled timing is unmeasured. Raw measurements are in `data/lobe/research-nov7/`.

At d 1,024 the slow code's dense (B, T, 4d) tensor and the top k over 4,096 units lead. Under TF32
a sequence read in pieces of other lengths changes the GEMMs' rounding (1e-4), and a code's
selection can flip on it; in fp32 a stepwise read matches one call to 7e-7. Recall at 256 pairs
(length 768): 177 s (N_f 256) and 190 s (N_f 1,024) for 3,000 steps at d 64.
