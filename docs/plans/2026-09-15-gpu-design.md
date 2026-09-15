# The fly brain on the GPU: the optimization plan

Two independent designs, one from the hardware up and one from the biology down, reviewed
the kernels and the loops around them on 2026-09-15. This plan keeps what both agreed on
and the strongest unique lever of each. Measured facts are labelled; the rest are estimates
that the first two milestones settle. The performance record is [benchmarks](../../benchmarks.md).

## What the biology computes and what we compute instead

The learning circuit is 16,157 cells and 3.12 M edges, but 11,652 of the cells are boundary
terminals with zero rate whose output nothing can observe, 226 PNs fire at 4.6 Hz, and the
two APL cells are graded senders pushed unconditionally every 1.8 ms block. Per replicate
and simulated second under `TONIC` the spike-driven traffic is about 0.5 M synaptic events,
APL's push about 2.5 M more (its out-degree is unverified), the rule 133,000 pair-advances.
The arithmetic floor for six replicates is about 5 ms per simulated second. Measured: 0.28 s.

| Where the time goes | Measured or estimate | Source |
|---|---|---|
| A 2 ms launch in a probed head: host side | 3.2 to 3.8 ms measured on the CPU (`Rule.apply` gathers `alpha[:, rows]` over every edge though about 160 pairs move; `factor` six times; packing), 1 to 3 ms estimated for `gpu.launch`'s pool allocations, uploads, synchronize and D2H copies, against about 0.3 ms of kernel | `session.run`, `plasticity.Rule.apply`, `gpu.launch` |
| Probed heads per report | about 160,000 launches, 700 to 900 s | `FINE_MS` 2 on every pairing and every trial of the tonic blocks |
| A 25 s launch, circuit, six replicates | 0.50 ms per 18-step block measured, 25 to 30 times the byte and instruction floors: phase I puts runs on lanes, so 6 of 32 lanes work; `acc_e[KMAX]` is runtime-indexed and spills to local memory; two grid syncs per block; phase E serialises APL's fan-out on one block | `gpu/kernel.cu` phases E and I |
| Whole brain, eight runs | 0.43 ms per block measured, at the issue limit: 165k warps, two lane passes, about 1,100 instructions per block, half of them the 18 `expf` calls under `-fmad=false` | `benchmarks.md`, `gpu.py` |
| The rule on intertrial intervals | 0.045 s per simulated second under `prange`; the 60 min rest 1,277 s sequential | `plasticity._transduced` at 0.44 us per pair-advance |
| Unattributed in the step 4 report | 600 to 800 s | the per-launch GPU and WDDM overhead is the likely home |

The circuit and the whole brain cost the same per step, so the circuit is latency-bound,
not throughput-bound. Exact time-skipping is impossible under tonic drive: every block
carries events, and a geometric decay replayed as a power is not the sequential product.

## Decisions

| Decision | Choice |
|---|---|
| Numerics | Keep dt 0.1 ms, the delay ring, the 18-step block, exponential Euler, both kernels' float order and `-fmad=false`. The CPU kernel stays the Brian2 oracle path. Change what is scheduled, not what is computed |
| Host work per launch | Compose and clip only touched pairs, keep the efficacy resident on the device and scatter its updates, one launch context per experience with the raster uploaded once and one D2H per launch |
| Inert cells | A lane whose cell is a zero-rate terminal, unprobed, not graded, with no release resource and no light, is skipped in phase I; its forced spikes go from phase E into the ring with unit factors. A probe on an inert cell raises |
| Graded senders | Gather, not scatter: one drive per graded cell and run per block, added by each target from a per-target CSR at the block's first step. The sum order becomes deterministic |
| Event order | Each state's block events sorted by step, forced flag and sender before summation, matching the CPU kernel's delivery order, so f64 parity can tighten to equality |
| Layout | `[field][run][neuron]` in f32 with a warp owning 32 neurons of one run and runs tiled across blocks; K accumulators unrolled into registers; the rule table transposed for coalesced loads. Sixty-four replicates then fit in L2 and cost arithmetic only |
| The rule | A phase after integration in every block: one f64 thread per touched (pair, run) replays its KC's spikes and doses in step order through `_advance` and `_transduced` verbatim, composes onto `w`, clips, and rewrites its edges' efficacy in one declared order. The factor reaches phase E one block, 1.8 ms, late, the same form as today's one-launch lag. `FINE_MS` retires after its row |
| Branches and seeds | `Session.fork` tiles state and rule along the run axis: six intervals or two arms run as one batch |
| Intertrial intervals | Not skipped by the network. After a probed head the network runs `lif.baseline_ms`, the one constant for how long it takes to forget, then the rule alone advances on the forced raster with the network state held. Only with the row below, as a declared approximation |
| Fit | `Replay.solve` stores per-event coincidence and IP3 once; each gain solve becomes a closed-form replay, seconds instead of 96 |

## Expected floors

| Quantity | Today | Reachable | Basis |
|---|---:|---:|---|
| Circuit, six replicates, one simulated second | 0.28 s | 0.015 to 0.03 s | 555 blocks at the sync floor of about 30 us, the integrate phase in registers |
| The learning report | 4,015 s | 2 to 5 min | 7,500 simulated seconds at 0.02 s plus load, fit and reads; the rule on the device |
| Whole brain, one run, one simulated second | 0.24 s | 0.05 to 0.15 s | compute-bound on `expf`; the lane fix alone buys 2 to 3x |
| The 60 min rest | 1,277 s | seconds on the device | 0.4 Gflop f64 |

## Exactness guards

| Change | Guard |
|---|---|
| Touched-pair apply | `np.array_equal` against the dense result on the snapshot test |
| Inert lanes, graded gather | `tests/test_gpu.py` f64 parity unchanged; `python conditioning.py` frozen pins line-identical; the launch prints the inert count |
| Sorted event order | f64 parity tightened to equality on `v`; `python propagation.py` pins |
| Layout | per-state expressions unchanged; `test_f32_keeps_the_gate_outcomes`; `python reflexes.py --no-null --seeds 6` |
| Device rule | every trial's record through both rules, max abs dw at 1e-9 on both paths (numba and CUDA libm differ by ulps, so 1e-12 is not portable); the Handler pins to six digits; equal-time KC and DAN order is benign because a KC spike advances before its trace jumps |
| Block-resolution efficacy | the launch block once at launch_ms 1.8 against 2 on today's code: charge within the trial CV, mean log strength within 1e-3 |
| Batched forks | six intervals batched equal sequential, f64 spike- and w-identical |
| The intertrial skip | the background block twice from one snapshot, full against skipped: every post trial's MBON05 charge within the trial CV, labelled mean log strength within 1e-3, the endogenous KC and DAN spikes in skipped windows printed; the bounds gate, the count is reported |

## Milestones, cheapest first

| # | Change | Measured by |
|---|---|---|
| 1 | Touched-pair `apply` and `factor`, resident efficacy, persistent launch context, one D2H per launch, `Replay.solve`'s stored replay | `python learning.py --blocks launch,background` with roi columns identical; per-launch host time under 0.5 ms; `--fit` wall |
| 2 | Instrument: CUDA-event timing of `ext().run` against `parallel.launch` on one 25 s launch and 1,500 2 ms launches; `nsys` and `ncu` on a 1 s circuit launch and a 1 s whole-brain launch; the inert census and APL out-degree on both graphs; `grid.sync` at 84 against 252 blocks | the unattributed 600 to 800 s resolves; the E, I and sync split is a number |
| 3 | Inert lanes, graded gather, grid sized by n, sorted event order | `pytest tests/test_gpu.py` tightened; `python reflexes.py --no-null --seeds 6`; `python conditioning.py` |
| 4 | The layout, unrolled accumulators, transposed table | `reflexes` warm 0.24 to about 0.08 s per simulated second; parity |
| 5 | The device rule and block-resolution efficacy; `FINE_MS` retired after its row | the replay parity test; `python learning.py --blocks launch,background,s4` |
| 6 | `Session.fork`, one launch per trial with per-run probe windows and device snapshots | `python learning.py --blocks handler,arms`; the full report's wall and verdict |
| 7 | The intertrial skip with its row | `python learning.py --blocks background,s4`, then the full report |

Milestone 1 is a day and pays for itself on the next report. Milestones 3 to 5 are the
kernel work and want milestone 2's numbers first. Milestone 7 is a declared approximation
and stays out until its row holds.

## Status

Milestone 1 is in the code, 2026-09-15, on the guards that run without the card; the rows
that need it are listed. Milestones 3 to 7 are open and keep their gating: 3 to 5 want
milestone 2's numbers, 7 its row.

| Change | Where | Guard run | Guard pending on the RTX machine |
|---|---|---|---|
| Touched-pair `apply` and cached `factor`, `Rule.updates` for the kernel | `plasticity.Rule` | `np.array_equal` against the dense composition on twelve random launches, both rule paths | `python conditioning.py` frozen pins; `python learning.py --blocks launch,background` roi columns |
| Resident efficacy, one context per experience, three copies back per launch | `gpu.prepare`, `gpu.launch(context, window, eff_updates)`, `session.Session.run` | none: no CUDA here | `pytest tests/test_gpu.py` (the windowed-context test, the split session), per-launch host time |
| `Replay.solve` on a stored replay | `learning.store`, `learning.replayed`, `learning.Replay` | closed form against observe and apply at 1e-9 on three kinetics and four gain sets | `python learning.py --fit`: the printed gap at the solved constants, the constants' six digits, the wall |
| Milestone 2's probe and the grid cap | `gpu_probe.py`, `L2F_GRID` in `gpu/kernel.cu` | none | `python gpu_probe.py`, then with `--grid 84` and `--grid 252`; `nsys`, `ncu` by hand |

A direct write to `Rule.w` is followed by `Rule.refresh()`; `Rule.factor` is the cache.

## Unverified

The kernel against host split of the 0.28 s; the E, I and sync split and the local-memory
traffic of the accumulators; the inert count and APL out-degree on the whole brain; the
endogenous KC and DAN spikes per intertrial interval, which decide milestone 7; numba
against CUDA f64 libm parity, which sets the device rule's tolerance; the SM count and L2 of
this card. Milestone 2 measures all of them.
