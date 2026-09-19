# GPU and CPU execution

`learn2fly/core/cuda/kernel.cu` runs N brains over one graph in one cooperative launch, `gpu.launch(c, runs,
state)`, which hands the device `State` back for a session to continue; `gpu.run_many(c,
jobs)` prepares and launches from rest. Every run has its own `Params`, stimuli, duration,
baseline and probes; the state (`v`, `ge`, `gi`, `gs`, `gb`, `x`, `x2`, `ref`, the ring
with its two factors, the two pending slow-input arrays, the step count) is laid out
(neuron, run) with runs contiguous, so a warp
owns `32 / B` whole neurons and its lanes tile their runs, filling 30 of 32 lanes over 30
consecutive words at six replicates where one neuron a warp filled 6; a batch wider than a
warp keeps one neuron a warp with its lanes striding the runs. Runs are sorted by length so a
step touches only the runs still live. The per-run constants every step reads sit in shared memory
as struct-of-arrays, the run's trial start among them (`Consts.trial0`, its own baseline;
`v_out` rows are the longest trial wide). Phase E walks `gpu.pushed`'s CSR, the edges a spike
can push: a nonzero fast or slow weight (`lif.routed`) from a sender that can spike, 15.5% of
the learning circuit's edges. A modulatory sender's fast weight is zero there, since the state
`m` it fed has no reader, and the kernel keeps no `m`; the CPU kernel does. Phase E pushes one
event per nonzero route, `EV_SLOW` marking the slow one, which carries the sender's second
factor. The pushed CSR, the graded gather's inline weights and the plastic column maps are
cached on the arrays `lif.routed` returns, which change with `ROUTES`. Weights are multiplied by per-run
and per-neuron factors at delivery, so `gain` and `inh_ratio` never copy the graph, and the
per-neuron rules are a `(n, C, FIELDS)` table (`gpu.rule_tables`, `lif.rules`' fields) with one
column per distinct rule set in the batch and a column index per run, so a fit batch uploads
32 columns and a benchmark one. Slow-route events sum into `gb` or `gs` by their sign at the
block's end; probes write `v_out` and `g_out` per step. A graded cell does not push: at a
kernel-time block's first step it writes one drive per run to `State.gdrive`, and one block
later each of its targets gathers that drive through its own CSR of graded in-edges
(`gpu.graded_gather`) and adds it ahead of the step's own events, where the CPU kernel's queue
puts it. Two APL cells were 94% of the learning circuit's event pool traffic before that.
A launch ending inside a block stores the pending inputs without applying them early.

The loop advances `K = delay` steps per block on kernel time `Batch.step0 + t`, the first
block of a continued launch ending at the next block boundary so the blocks are the CPU
kernel's. Every input that lands inside a block comes from
a spike at least `delay` steps old, so it already sits in the ring when the block starts.
Phase E builds the block's inputs as per-neuron linked lists from the K ring slots and the
forced raster, one block per (run, step) pair, one pool atomic per warp. Phase I loads each
neuron's `v`, `g` and `ref` once, runs the K steps in registers with integration, threshold or forced-event detection, reset and event recording before
delivery of that step's pending fast inputs, and stores once. Its per-step accumulators are
indexed at run time and so live in local memory: a lane with no event in the block neither
clears them nor reads them, and adding their zeros is what it skips. In f32 every sum is int64
at 2^-40 nS (`batch.h` `Sum`), the pending inputs included, so a trajectory does not depend on
the order phase E's atomics deliver events in: two processes, two batch widths and two launch
splits give the same bits (`tests/test_gpu.py`). f64 keeps float sums in the pool's order,
and its parity with the CPU kernel holds v to 1e-9, not to the bit. Two grid syncs per block instead of three per step,
and one pass over the state per 18 steps instead of 18. Float64 parity is established for the
cases in `tests/test_gpu.py`, among them a driven cell whose forced spike lands on its own
threshold crossing. Float32 is the production precision. Individual spike trains can
diverge even when the tested gate outcomes agree.

An active-set pass was tried and dropped: 94% of neurons receive some input within a second of
the gate's stimuli, so skipping quiet neurons bought nothing on this graph. `benchmarks.md` has
the phase timings that led to the blocked design.

Registers set the cooperative grid. `step_loop` carries `__launch_bounds__(BLOCK, PER_SM)` so
ptxas fits `PER_SM` blocks of 256 threads in an SM's 65,536 registers rather than letting the
integrate phase's live range decide; the grid is that many blocks per SM, capped below by
`L2F_GRID` for the scan in `gpu_probe.py --grid`. `gpu.ext().blocks(f64)` reports what a build
resolves to, which is the number to read first when a kernel edit changes the wall.

The depression resources `x` and `x2` are two more registers per neuron in phase I, recovered
every step and released at spike time. The ring holds both factors beside each sender, phase E
copies the route's onto every event, and phase I multiplies it in last, in `lif.launch`'s
float order. A run
past its spike cap, ring cap or event pool comes back censored in its slot, its records to
that time kept, and the rest of the batch completes. A censored row leaves `State.step` -1,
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
the terminal mask, the probe and drive columns, the efficacy and every pool and output buffer,
uploaded or allocated once. `gpu.launch(c, runs, context=ctx, window=(a, b), eff_updates=...)`
then runs steps `[a, b)` of it: the window's raster and drive are contiguous slices made on
the device, `live` a view, and the rule's changed efficacies (`Rule.updates`, per run in the
caller's order) one index put into the resident `eff`. The per-run `Consts` differ between
windows only in `steps` and `trial0`, and a chunked experience takes three shapes of those at
most (before its trial, across it, after), so the context keeps the packed struct per shape.
The event lists' generation tag is the block's own kernel time, so a head an earlier launch
left behind reads as empty and no launch clears the `(n, B)` array. A launch on a context
reads nothing off the `runs` it is passed, so a session cuts them per window only for this
process's kernel. Three copies come back per launch, the counts and flags, the records they size, and one
buffer holding `v` and the four conductances, and each run's slice is cut on the host. A launch
without a context builds one for itself, so `run_many` is the same path with the window whole.
`session.Session.run` prepares the context once per experience and launches its chunks on it
(the [GPU plan](../plans/2026-09-15-gpu-design.md), milestone 1).
