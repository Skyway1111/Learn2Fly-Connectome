# The fly brain on the GPU: the optimization plan

Two independent designs, one from the hardware up and one from the biology down, reviewed the
kernels and the loops around them on 2026-09-15. This plan kept what both agreed on and the
strongest unique lever of each, and gated its kernel rows on milestone 2's numbers. Those
numbers are now measured on the recorded RTX 5080, and they retire four of the designed
changes. The performance record is [benchmarks](../../benchmarks.md); `python -m learn2fly.validation.gpu_probe`
is the instrument.

## What the biology computes and what we compute instead

The learning circuit is 16,157 cells and 3.12 M edges, 226 of them PNs firing at 4.6 Hz and
two of them APL, graded senders pushed every 1.8 ms block whatever the network does. Per
replicate and simulated second under `TONIC`, measured: 0.18 M spike-driven synaptic events,
2.90 M from APL's push, and 81,000 rule pair-advances, almost all of them DAN doses. The
arithmetic floor for six replicates is about 5 ms per simulated second.

| Where the time goes | Measured | Source |
|---|---|---|
| A 2 ms launch in a probed head | kernel 0.102 ms, host outside it 0.601, the rule 0.793; 0.221, 0.797 and 1.218 at milestone 1 | `gpu_probe.py` |
| Probed heads per report | one launch each now, about 160,000 before | the kernel advances the rule, so `FINE_MS` no longer cuts them |
| A 25 s launch, circuit, six replicates | 43.6 us per 18-step block, against 169.8 at milestone 1: the cooperative loop and its two grid syncs 7.6, phase I 8.8, phase E and the event consumption 27.2 | `gpu_probe.floors`, differencing a graph with no edges |
| Whole brain, eight runs | 0.91 s for the gate's trial eight times, against 1.46 | `gpu_probe.py` |
| The rule on intertrial intervals | 0.040 s per simulated second against the kernel's 0.024, and 0.217 with the rule in the kernel: its phase costs a fixed amount per block and the circuit carries 0.35 rule events per block. The DAN doses are 336 ms of 338 on a synthetic 5 s tonic record | the rule split in benchmarks.md |

The circuit and the whole brain cost the same per step, so the circuit is latency-bound, not
throughput-bound. Exact time-skipping is impossible under tonic drive: every block carries
events, and a geometric decay replayed as a power is not the sequential product.

## Decisions

| Decision | Choice | Standing |
|---|---|---|
| Numerics | Keep dt 0.1 ms, the delay ring, the 18-step block, exponential Euler, both kernels' float order and `-fmad=false`. The CPU kernel stays the Brian2 oracle path. Change what is scheduled, not what is computed | Held. Every kernel change below is bit-identical on the circuit: the spike record, the probe voltages and the rule's strengths hash the same before and after |
| Host work per launch | Compose and clip only touched pairs, keep the efficacy resident and scatter its updates, one launch context per experience with the raster uploaded once and one D2H per launch | Built at milestone 1, completed here. A pair is marked only where its affine map moves, the packed `Consts` are cached per window shape, the generation tag is the block's kernel time so no launch clears the heads, `gpu.available()` is cached, and a context launch stops cutting per-window runs |
| Inert cells | Skip a lane in phase I whose cell is a zero-rate terminal, unprobed, not graded, with no release resource and no light | Retired. The census is 0 of 16,157 on the learning circuit and 11,838 of 165,122 on the whole brain, against the 11,652 on the circuit the row was designed for |
| Graded senders | Gather, not scatter: one drive per graded cell and run per block, added by each target from a per-target CSR at the block's first step | Built. 94% of the pool's traffic, and it lands ahead of the step's own events where the CPU queue puts it |
| Event order | Sort each state's block events by step, forced flag and sender before summation | Retired. The record already reproduces bit for bit across processes and builds, and f64 already matches the CPU spike for spike with `v` inside 1e-9. A sort per target and block would slow the hot path for no measured gain |
| Layout | `[field][run][neuron]` in f32 with a warp owning 32 neurons of one run; K accumulators unrolled into registers; the rule table transposed | Superseded by a smaller change. A warp owns `32 / B` whole neurons in the existing layout, which fills 30 of 32 lanes at six replicates over 30 consecutive words and needs no transpose. Phase I is 8.8 us of a 43.6 us block, so a transpose would address a fifth of what is left. The run-time-indexed accumulators stay in local memory, skipped by the lanes with no event |
| Occupancy | Not in the first plan | Added. Registers set the cooperative grid: eight more live values moved ptxas from 80 to 138 and the grid from 252 blocks to 84, which cost 2.3x. `step_loop` carries `__launch_bounds__(BLOCK, 3)` and `gpu.ext().blocks(f64)` reports the grid a build resolves to |
| Grid sized by n | Size the cooperative grid by the work | Retired. The scan reads 4.01, 2.83 and 2.47 s at 84, 168 and 252 blocks on one 25 s launch, so more blocks is strictly better and the two syncs are not the ceiling |
| The rule | A phase after integration in every block: one f64 thread per touched (pair, run) replays its KC's spikes and doses in step order through `_advance` and `_transduced` verbatim, composes onto `w`, clips, and rewrites its edges' efficacy in one declared order | Built, and taken where it pays. The forms are `learn2fly/core/cuda/rule.cuh` term for term, and on one experience at a block's `launch_ms` both paths give one record and strengths inside 6e-13. Its phase costs a fixed amount per block, so `Session.run` hands the rule over exactly where it would otherwise have chunked the launch: a 3 s probed head is one launch of 0.64 s against 1,500 costing 2.95, and a 25 s tonic launch keeps the host rule, which the whole-report walls settle |
| Branches and seeds | `Session.fork` tiles state and rule along the run axis: six intervals or two arms run as one batch | Built, and taken where it is free. A batch's rows share one length, so branches whose leads or heads differ have to be padded up to the longest and every run then carries a probe trace as long as the longest head: the six Handler intervals go from 38 s sequential to 57 batched. Where the shapes already agree, a receptor arm's two pinned intervals, batching gives 30 s against 36 with the block's output byte-identical, so nothing is padded and nothing is re-pinned |
| Intertrial intervals | Skip the network, run the rule alone on the forced raster, only with the row below and as a declared approximation | Recommend dropping. The network is 0.024 of an interval's 0.064 s per simulated second, so it saves 37% of the 213 s the background and S4 blocks cost, for a declared departure from the model |
| Fit | `Replay.solve` stores per-event coincidence and IP3 once; each gain solve becomes a closed-form replay | Built at milestone 1. `--fit` is 4.4 s after the graph load, and the stored replay is 1.11e-16 from the exact event loop at the solved constants |

## Floors

| Quantity | Milestone 1 | Now | Reachable | Basis |
|---|---:|---:|---:|---|
| Circuit, six replicates, one simulated second, kernel | 0.094 s | 0.024 s | 0.015 to 0.03 s | reached: 555 blocks near the sync floor with the integrate phase at 8.8 us |
| The same with the rule | 0.164 s | 0.068 s | 0.03 s | the rule is the remainder |
| The learning report | 2,085 s | 449 s | 2 to 5 min | the tonic blocks are 213 s of it, and only milestone 7's declared approximation touches them |
| Whole brain, one run, one simulated second | 0.24 s | 0.17 s | 0.05 to 0.15 s | compute-bound on `expf` |

## Exactness guards

| Change | Guard | State |
|---|---|---|
| Touched-pair apply and its marking, and the rule's row blocks | `np.array_equal` against the dense composition, every pair whose map moved is touched, and the record bit-identical at any block count | `tests/test_plasticity.py`, green |
| Graded gather, packed warps, the accumulator skip | f64 parity against the CPU kernel unchanged; the circuit's record, probe voltages and strengths hash the same before and after | `pytest tests`, 162 green, and the hashes on a 5 s tonic launch and a 2 s probed head at 2 ms |
| All of them together | `python -m learn2fly.learning.conditioning` line-identical; `python -m learn2fly.validation.reflexes --no-null --seeds 6` the same 17 check outcomes; `python -m learn2fly.learning.learning` the same 101 bound outcomes and the same six misses | run, green |
| The device rule | the forms against the numba loop at 1e-9 on random states, five rule variants, three arms and a fifty-dose chain; one experience both ways at a block's `launch_ms`, records identical and dw 6e-13 | `tests/test_rule_device.py`, green |
| Block-resolution efficacy | the launch block's `block` arm against its 2 ms arm: charge within the trial CV, mean log strength within 1e-3 | run: 0.000151 and 0.000934 against CVs of 0.0105 and 0.00834, and a delta of 2.7e-15 |
| Batched forks | six intervals batched equal sequential, f64 spike- and w-identical | `tests/test_plasticity.py`, green: records, probe voltages, strengths and efficacies all equal |

## Milestones

| # | Change | State |
|---|---|---|
| 1 | Touched-pair `apply` and `factor`, resident efficacy, persistent launch context, one D2H per launch, `Replay.solve`'s stored replay | Done, and its GPU guards run on the card for the first time. `tests/test_gpu.py`'s windowed-context check was red on `master`, on a bug in the check |
| 2 | The instrument: the launch's time split, the census, the grid scan | Done. A compiler-only toolkit ships neither `ncu` nor `nsys`, so the split is measured by differencing launches on a graph with no edges |
| 3 | Inert lanes, graded gather, grid sized by n, sorted event order | Done: the gather is built, the other three retired on milestone 2's numbers |
| 4 | The layout, unrolled accumulators, transposed table | Done by packed warps and the accumulator skip, with no transpose |
| 5 | The device rule and block-resolution efficacy; `FINE_MS` retired after its row | Done where it pays. `FINE_MS` stays at 2 ms for the host path and no longer cuts a launch the kernel's rule advances |
| 6 | `Session.fork`, one launch per trial with per-run probe windows | Done where it is free. Padding unequal branches costs more than the batch saves, so only scans whose shapes already agree are batched |
| 7 | The intertrial skip with its row | Recommend dropping. The network is 0.024 of an interval's 0.064 s per simulated second now, so the approximation saves 37% of the 213 s the tonic blocks cost, for a declared departure from the model |

## Unverified

What the 27 us of phase E and event consumption per block is spent on: the spike-driven pool
carries only 0.18 M events per replicate-second, and attributing the rest needs a profiler this
toolkit install does not ship. Whether a probed head can be short enough to batch unequal
branches, which is the only route left to the 2 to 5 min row and would move the trials' numbers.
Numba against CUDA f64 libm parity is settled at 1e-9 on a strength, and 1e-12 is indeed not
portable.
