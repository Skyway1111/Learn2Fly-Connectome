# GPU and CPU execution

`learn2fly/core/cuda/kernel.cu` runs N brains over one graph in one cooperative launch, `gpu.launch(c, runs,
state)`, which hands the device `State` back for a session to continue; `gpu.run_many(c,
jobs)` prepares and launches from rest. Every run has its own `Params`, stimuli, duration,
baseline and probes; the state (`v`, `ge`, `gi`, `gs`, `gb`, `x`, `x2`, `ref`, the mask, the
ring with its two factors, the two pending slow-input arrays by block parity, the step count)
is laid out (neuron, run) with runs contiguous. Runs are sorted by length so a step touches
only the runs still live. The per-run constants every step reads sit in shared memory as
struct-of-arrays, the run's trial start among them (`Consts.trial0`, its own baseline; `v_out`
rows are the longest trial wide). A spike's edges are `gpu.pushed`'s CSR, the edges it can
push: a nonzero fast or slow weight (`lif.routed`) from a sender that can spike, 15.5% of the
learning circuit's edges. A modulatory sender's fast weight is zero there, since the state `m`
it fed has no reader, and the kernel keeps no `m`; the CPU kernel does. The pushed CSR, the
graded gather's inline weights and the plastic column maps are cached on the arrays
`lif.routed` returns, which change with `ROUTES`. Weights are multiplied by per-run and
per-neuron factors at delivery, so `gain` and `inh_ratio` never copy the graph. The per-neuron
rules are a `(n, C, FIELDS)` table on the host (`gpu.rule_tables`, `lif.rules`' fields) with
one column per distinct rule set in the batch and a column index per run; the kernel reads
`gpu.families`' split of it, four constants per (cell, column) and a family row of the decays,
reversal and release terms, 8 to 11 rows a graph (`batch.h`). Slow-route inputs sum into `gb`
or `gs` by their sign at the block's end; probes write `v_out` and `g_out` per step. A graded
cell does not push: at a kernel-time block's first step it writes one drive per run to
`State.gdrive`, and one block later each of its targets gathers that drive through its own
CSR of graded in-edges (`gpu.graded_gather`) and adds it ahead of the step's own events,
where the CPU kernel's queue puts it. A launch ending inside a block stores the pending inputs
without applying them early.

The loop advances `K = delay` steps per block on kernel time `Batch.step0 + t`, the first
block of a continued launch ending at the next block boundary so the blocks are the CPU
kernel's. A spike at step t lands `delay` steps on, at the same offset of the next block, so
its edges scatter into the next block's inbox while the current block reads its own: a lane's
64 B line (`front`) holds six (step, route) keys claimed by CAS in arrival order with a sum
behind each, summed by atomic adds, a seventh key spills to the dense `acc` entry the mask's
low bits flag, a bitmap bit per lane tells the scan the lane has input, and the mask word also
carries the forced steps and the pending routes. In f32 every sum is
int64 at 2^-40 nS (`batch.h` `Sum`), the pending inputs included, so a trajectory does not
depend on the order the atomics land in: two processes, two batch widths, two launch splits and
a run with every lane forced awake give the same bits (`tests/test_gpu.py`). f64 sums doubles
in the atomics' order, and its parity with the CPU kernel holds v to 1e-9, not to the bit.
The ring carries only the spikes delivered at or after a launch's end, and the next launch's
prologue expands them with the efficacy then in force, which is where host updates and the
rule's finish land. Per block each CTA scans its chunks of lanes, one mask word per lane, ORs
the next block's forced bits from the raster bucketed by block (`gpu.bucketed`), and appends
the active lanes to the block's list; after a grid barrier every CTA integrates an equal slice
of that list, PLAIN lanes (`v`, `ge`, `gi`, `ref`; 98% of the whole brain) and FULL lanes
(the slow conductances, the resources, the drive, the probe and the graded push) through
two `__noinline__` functions whose arithmetic is the same to the bit, scatters the spikes its
lanes made as (spike, edge) pairs balanced over the CTA, and arrives at the second barrier.
A lane is active when its mask holds the awake bit its last integration left, an input or a
forced step, when its cell has a role (a probe, a driven cell, a graded sender, or a graded
target whose run's drive is nonzero), and it sleeps when its last step was the identity on it
with no input: the no-input map is autonomous, so a skipped block is the identity too. At
`PARAMS` 88% of the whole brain's lanes sleep at rest and 60% under sugar. `L2F_AWAKE=1`
integrates every lane every block for the check. Float64 parity is established for the cases
in `tests/test_gpu.py`, among them a driven cell whose forced spike lands on its own threshold
crossing. Float32 is the production precision. Individual spike trains can diverge even when
the tested gate outcomes agree.

A block is a chain of dependent memory round trips of about 0.7 us each, the scan, the list,
the state, the graded gather, the queue and the edges, plus the two barriers, so a sparse block
costs 10 to 20 us whatever its activity; `gpu.split` reads CTA 0's phase clocks. `step_loop`
runs one CTA of 512 threads per SM at 128 registers, so the lanes spill nothing and the shared
allocation leaves L1 room for the rest (`tests/test_gpu.py` pins both); `L2F_GRID` caps the
grid for `gpu_probe.py --grid`, and `gpu.ext().blocks(f64)` reports the grid a build resolves to.

The depression resources `x` and `x2` are two more registers per FULL lane, recovered every
step and released at spike time; the ring holds both factors beside each sender, and the
scatter multiplies the route's in last, in `lif.launch`'s float order. A run past its spike
cap or ring cap comes back censored in its slot, its records to that time kept, and the rest of
the batch completes. The inbox is 720 B per (cell, run), so a launch holds at most
`gpu.max_runs` runs, 36 whole brains or 360 circuit brains under `INBOX_BUDGET`; a fork wider
than that runs as several forks (`benchmark.run`). A censored row leaves `State.step` -1,
as an uneven batch does, so no launch continues that state. The spike cap per run is
`RECORD_BUDGET` over the launch's runs, so a caller whose runs fire millions of spikes
launches fewer at a time (`parallel.run_many`'s `batch`).

## Backends

`parallel.run_many(jobs, batch)` is the one entry point: the GPU when `gpu.available()`,
launched per graph in chunks of `batch` runs (`gpu.MAX_RUNS` by default) at
`parallel.PRECISION`, else a `ProcessPoolExecutor` of
`WORKERS` processes at `THREADS` numba threads over shared-memory copies of the graph arrays,
the forced list built by the parent since a worker has no neuron table. Either way the results
come back in job order with a run past a cap censored. `parallel.launch(c, runs, state)` is
the stateful entry a session uses, the GPU's batch state or one `lif.State` per run in this
process, and `snapshot` copies either. `reflexes.measure_many`,
`heldout.score`, `waveform.predict`, `propagation.predict`, `polarity.flicker`,
`kenyon.responses`, `conditioning.py`'s scans and `operating.py`'s experiments go through it;
nothing else calls a backend. `parallel.continuable(state)` reports whether a launch may
continue a state, which `session.Session` checks before `run` and `snapshot`.

## Weight uploads and the plastic columns

`gpu._upload` caches arrays by object identity, so the graph's weights upload once and an
in-place mutation of a host array would leave the device copy stale. The session's rule never
mutates them: a batch carries `plastic_col`, one int32 per graph edge naming its row in `eff`
or -1, built once per edge array by identity (`gpu._plastic`), and `eff`, a `(P, B)` float32
efficacy per plastic edge and run, unit for a run without a rule. Phase E multiplies the
edge's float32 weight by its run's efficacy before `exc`, in `lif.conductances`' order. Every
plastic run in a batch shares one edge array. When no run is plastic both tensors are empty
and the kernel sees null pointers, so the gate's launches pay nothing. Anatomical contact
counts and null provenance stay immutable either way.

## Branches in one batch

`session.Session` numbers its runs branch-major, run `g * len(seeds) + k` being branch g on
seed k, and `fork` tiles the device state and the rule from where the session stands, so every
branch carries that history and diverges under its own stimulus list alone. `run` then takes
one list per branch. Every branch runs the same `ms`, because a continued state carries one
block phase for all its rows, which is also why branches with different leads or heads are not
worth batching: padding them up to the longest costs more than the batch saves (benchmarks.md).

## The rule inside the launch

`session.Session.run` hands the backend a `plasticity.DeviceView` when it would otherwise cut
the launch into chunks for the rule, and `gpu.prepare_rule` uploads that rule's state and maps
for the experience. A phase after integration in every block then replays the block's KC spikes
and DAN doses through `learn2fly/core/cuda/rule.cuh`, composes what moved onto the strengths, and rewrites
those edges' efficacy, which phase E reads at the next block. Phase I hands it the spikes as
one word per rule cell and run with the block's steps as bits, behind a grid sync, and a
per-run word of the block's dose steps lets most rows skip the scan of the cells that dose
them. `gpu.download_rule` writes the state back where the report reads it, once per experience.

A coarse launch, one the session would not chunk, runs the network frozen and replays the rule
over the launch's spike record after it (`gpu._replay`, `replay_groups` and `replay_rows` in
`kernel.cu`): one thread per dose group and run walks the group's doses and member spikes in
step order, re-anchoring its running integrals at the sweep grid between events onto an epoch
table, and one thread per KC row and run then closes its pairs at its own spikes and its groups'
doses, summing over the epochs it trails. The intervals split where the host's event loop
splits them, so the result matches the host rule to a strength's 1e-9 with M2's protection
and tag included (`tests/test_rule_device.py`). Only a factored rule replays; an unfactored
rule's coarse launches stay on the host. `parallel.RULE_ON_DEVICE` forces the phase inside
every launch or the host throughout; the host rule is the parity oracle, the only path without
a card, and what a watched rule needs.

## One context per experience

`gpu.prepare(c, runs, state)` builds a `Context`: the rule table, the whole experience's
raster as a `(B, steps + 1)` table of global offsets into one `force_nrn`, the light drive,
the terminal mask, the probe and drive columns, the efficacy, the inbox and every output
buffer, uploaded or allocated once. `gpu.launch(c, runs, context=ctx, window=(a, b), eff_updates=...)`
then runs steps `[a, b)` of it: the window's raster and drive are contiguous slices made on
the device, `live` a view, and the rule's changed efficacies (`Rule.updates`, per run in the
caller's order) one index put into the resident `eff`. The per-run `Consts` differ between
windows only in `steps` and `trial0`, and a chunked experience takes three shapes of those at
most (before its trial, across it, after), so the context keeps the packed struct per shape.
Each lane clears the line and entries it reads and the scan the bitmap words, so the inbox is
empty at every launch's end and no launch clears it; the mask's role and kind bits are set per context. A launch on a context
reads nothing off the `runs` it is passed, so a session cuts them per window only for this
process's kernel. Three copies come back per launch, the counts and flags, the records they size, and one
buffer holding `v` and the four conductances, and each run's slice is cut on the host. A launch
without a context builds one for itself, so `run_many` is the same path with the window whole.
`session.Session.run` prepares the context once per experience and launches its chunks on it
(the [GPU plan](../plans/2026-09-15-gpu-design.md), milestone 1).
