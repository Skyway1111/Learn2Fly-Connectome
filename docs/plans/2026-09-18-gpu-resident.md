# Resident streams now, a one-barrier deterministic brain next

Performance plan after 9R's stream proved host-bound: the GPU sat 0 to 1% busy while the rule ran
on the CPU. Chosen by a four-design judge panel on 2026-09-18. The spine is a resident,
group-factored device rule on today's cooperative kernel. The grafts are fixed-point event sums,
an exact kernel diet, and a successor one-barrier kernel. Canonical numbers go to
[benchmarks](../../benchmarks.md).

## Targets

| Workload | Original baseline | Target |
|---|---:|---:|
| 19A candidate arm, 12 individuals, live and twin | 23.1 min, measured; 7.8 min after A1, A2 and S1 | under 5 min |
| 9R arm, with its level grid and matching | 80 to 90 min, extrapolated | under 6 min |
| The 16k-cell circuit, one brain | about 80x real time | 300x |
| The 165k-cell whole brain, one brain | unmeasured | 100x or more |

## Decisions

| Decision | Choice and reason |
|---|---|
| Order | A1 host trims first, since they are bit-identical and unblock 9R. Then A2 to A4, then part B. Each phase commits its benchmark rows |
| A1 | `Runner.factors`' whole-rule reductions once per trial, not per row, which removes an O(branches^2) term. A zero-gain rule skips `observe` and `apply` only if no latent gap can retrieve. `CausalRule.pairs()` runs only where a column's `rho` is over 0. Rule tables are cached per experience key. `selection.episode` is memoized on its scaled gains. `CausalRule.mod`, always 1, is cut |
| A2 | `rule.cuh` v2: constants per run and column in `causal.KEYS` order; the dosed pairs grouped by identical dose lists, 17 groups on the stream circuit; one warp per (run, group) closing the group's dopamine intervals once and striding its pairs. It runs in the head's rule phase and as a bulk pass after a coarse launch. The rule state stays on the device between segments |
| Fixed-point sums | In f32, synaptic events sum as int64 at 2^-40 nS, so a trajectory does not depend on push order or batch width. f64 keeps its float sums for the oracle |
| A3 | Live and zero-gain twin share one 24-run launch through per-run constants and seed groups |
| A4 | An exact active-lane list skips cells at exact rest with no live in-edge, a live-edge CSR drops the edges zero on both routes, and the slow route compiles out when every slow weight is zero |
| Part B | A persistent kernel with one barrier per 1.8 ms block, kind-specialized steps, Philox rasters on the device, and a certified sub-threshold propagator only if a census shows half the lane-blocks at rest |

## Status

| Piece | State | Evidence |
|---|---|---|
| A1 | Done: host trims, including reuse of the matched episode; slices 250.4 s to 129.6 s. The full arm at twelve individuals, with A2, the fixed-point sums and S1, 1,387 s to 467 s with every metric reproduced to three decimals | benchmarks.md, Performance A1 and A2's bulk pass; `tests/test_selection.py` |
| Fixed-point sums | Done: two processes agree to the last bit | `tests/test_gpu.py`, `data/gpu-hashes-fx2.log` |
| A2, the causal rule in the kernel | Done: 1e-9 against the numba loop | `tests/test_rule_device.py` |
| A2, dose groups and KC closure | Implemented: shared dopamine integration and anchored integrals close KC spikes in closed form | benchmarks.md, Performance A2 |
| A2, coarse replay | Done: `auto` replays a coarse launch's record on the device after a frozen network launch, matching the host rule to 1e-9 with M2's state; M0's slice 28.6 s to 19.1 s. The replay's group chain is latency-bound, and a doses-only chain is the next cut | benchmarks.md, Performance A2's bulk pass; `tests/test_rule_device.py` |
| A2, residency | Measured and not built: a slice uploads its rule in 8.0 ms and downloads it in 3.7 ms per experience, 0.5% of the slice, so the state keeps crossing per experience and the host's snapshot, fork and reports keep reading host arrays | benchmarks.md, Performance A2's bulk pass |
| Part B's S0 | Done: barrier, reduction and single-brain rows, the f32 census on the card (88.2% of whole-brain lanes at a fixed point at rest, 59.8% under sugar) and the ptxas register and spill gate | `data/gpu-rows-s0b.json`, `tests/test_gpu.py` |
| Part B's S1 | Done: the pushed-edge CSR, byte-identical, the circuit at 24 brains 309x to 453x | `data/gpu-hashes-s1.log` |
| Part B's S3 and S4, A4 | Done as one kernel: the inbox schedule, the PLAIN and FULL lanes and the exact sleep; byte-identical on the pinned slices, with every lane forced awake, and on a fifteen-workload matrix against the S1 kernel; the circuit at 12 brains 711x, the whole brain at rest 77x and 195x at 1 and 8 brains. The single-brain targets are latency-bound and out of reach; 8 brains under sugar is L2-bound | benchmarks.md, Part B's S3 and S4; `data/gpu-rows-s4e.json`, `gpu_matrix`, `data/gpu-matrix-s4d.log` |
| S5 | Done: the rasters on a thread pool; the 19A candidate arm 437 s to 330 s on one card, every metric reproduced | benchmarks.md, S5; `data/benchmark-19a-partb.log` |
| A3, S6, S7 | Open; A3's one-launch twin is unbuilt, S6's per-brain barriers are moot while the block is latency-bound, S7 is tier 3 | |

The strict fixed-point comparison defaults to zero tolerance. Historical float-sum references
require `--read-tol 1e-4`. The width, window, whole-brain and grid matrix is
`gpu_matrix`, `data/gpu-matrix-s4d.log`. The tier-3 chaos floor, result table and new 19A bundle remain open.

## Validation

- **Tier 1, f64 mechanism.** The numba loops and the CPU LIF stay unchanged as oracles. The network
  must give identical spikes, v within 1e-9 and g within 1e-12. The rule must hold M0's strengths
  within 1e-9 and M1 and M2 within a tolerance measured before A2.
- **Tier 2, f32 bytes.** `learn2fly.validation.gpu_probe --hashes` hashes the spike records, the
  strengths and the factors on pinned workloads. Historical float-sum reads and probe sums allow
  relative tolerance through `--read-tol`. Fixed-point comparisons require exact reads and sums.
  A1 must reproduce the pre-A1 hashes. After fixed-point sums, every change must keep the hashes
  across batch widths, launch partitions and processes.
- **Tier 3, f32 statistics.** Measure a chaos floor first: one ulp on one plastic factor per
  individual. A new engine must hold RMS(new - reference) at most 1.25 times that floor on Delta d,
  MBON charge and counts, keep the mean difference within 2 SE, and flip no verdict the floor does
  not also flip. 19A's recorded numbers stay as the host path's history; the rebaseline writes a new
  bundle beside them.

## Success criteria

1. A1: the pre-A1 hashes reproduced on every pinned workload. The 19A arm's wall is recorded before
   and after.
2. A2 to A4: tier 1 green, the tier-3 table written, and each wall row committed.
3. Part B: whole-brain rate rows, one brain and batched, at rest and under sugar, committed.
