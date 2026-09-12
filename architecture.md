# Architecture

One pipeline, five stages, each a module with one public surface. Data flows down; nothing
flows back up.

```
raw feathers (data/malecns-v1.0/)
   | build_graph.py           filter both endpoints to status == "Traced"
   v
graph.parquet + neurons.parquet          165,122 neurons, 25,563,197 edges
   | connectome.load()        sign by consensus_nt, sort by (pre, post), CSR
   v
Connectome(ptr, post, weight, neurons)   hot arrays + one cold table
   | lif.run(c, Params, ms, stimuli, seed)
   v
Spikes(t_ms, neuron, n)                  the only thing callers read
   | reflexes.measure / checks / objective   populations, trials, thresholds
   v
gate table, objective, exit code         fit.py pins PARAMS from the objective
   | heldout.score(c, PARAMS, seed)      four Shiu 2024 assays the fit never saw
   v
balanced accuracy per assay per wiring   the claim, real against the fitted nulls
```

## Connectome

`connectome.Connectome` is a CSR over presynaptic index: `ptr[i]:ptr[i+1]` are neuron i's
out-edges, `post` their targets, `weight` the synapse count signed by neuron i's transmitter.
Index order is the row order of `neurons.parquet`, so `neurons.iloc[i]` is neuron i's cold data
(bodyId, type, instance, flywireType, synonyms, consensus_nt). The hot arrays never carry
strings; `select(types)` turns type names into int32 indices once, outside any loop.

Two derived graphs keep the same shape. `rewired(seed, within=None)` is the null every
behaviour claim runs alongside. It sorts edges by (pre label, post label, sign, weight, random
key), shuffles `post` within consecutive blocks of `BLOCK` edges that never cross a label pair
or a sign, and shares `ptr` and `weight`. Out-degree, out-weights, in-degree and each neuron's
excitatory and inhibitory in-edge counts are exact. In-strength moves by a block's weight
spread: on the full graph 99% of synapses land on neurons whose excitatory in-strength moved
under 0.6% and inhibitory under 1.6%. `within` takes one label per neuron and keeps every
(pre label, post label) synapse count, so `within=neurons.type` asks whether a behaviour lives
at the cell-type level; a stratum smaller than `BLOCK` is one block, so the strength bound is
for the mixed null only. `null_report(c, null)` measures what a null changed: edge overlap
with the real graph, weighted in-strength deviation per sign, duplicate edges, self-loops.
`subgraph(idx)` is the induced graph on `idx`, reindexed, for tests. `silenced(idx)` zeroes the
out-weights of `idx` and shares `ptr` and `post`, which is what Shiu's `silence()` does.

## Kernel

`lif.run` builds the forced-spike raster in numpy, then calls one numba kernel that owns every
per-step array. Per step, in Brian2's order:

1. `_integrate`: exact exponential update of `v` and `g` for every neuron whose refractory
   counter is zero, in parallel over 256 chunks. Each chunk writes its threshold crossings into
   its own slice of a scratch array; a serial merge collects them in index order.
2. Forced spikes for this step are appended from the raster CSR.
3. `_deliver`: for every neuron that spiked `delay` steps ago, add its outgoing weights to the
   targets' `g`. Serial. Under `refractory_input="drop"` a refractory target ignores the input.
4. Reset spikers, set their refractory counter, push them into the delay ring buffer, record.

The ring buffer has `delay/dt + 1` slots of `n` int32 each. Spike output is two preallocated
int32 arrays of `SPIKE_CAP` entries; `Spikes` is a view of the filled prefix with times in ms.

Constants come in as one tuple. `Params.inh_ratio` scales inhibitory weights on top of `gain`
before the kernel sees them. The stimulus is not a Poisson process inside the kernel but a
raster drawn once by `_raster` with the seed, so the same raster can be handed to Brian2 in the
test. A `Stimulus` rate is one number or one per ms from `t0_ms`, read by integer ms, which is
how `reflexes.loom` ramps LC4 and LPLC2. Stimulated neurons get refractory counter zero, as
Shiu's PoissonInput targets. Once the spike count passes `SPIKE_CAP` the kernel returns, since
`run` raises anyway; a saturated candidate in the fit costs seconds, not minutes.

Cost per step at 0.2% activity is about 60 us: the integration pass is memory-bound over three
float64 arrays of 165k, delivery is a few thousand scattered adds. At 5% activity delivery
dominates and is the first thing the GPU port batches.

## Pool

`parallel.run_many(jobs)` runs independent `lif.run` calls on a `ProcessPoolExecutor` of
`WORKERS` processes at `THREADS` numba threads each. Each graph array is copied to shared memory
once, keyed by identity and unlinked when the array dies, so a `silenced` graph shares `ptr`
and `post` with its source and a `rewired` one `ptr` and `weight`; a worker maps the blocks by
name and keeps the last `MAPPED` graphs mapped. Results come back in job order, spike for spike
what the sequential call gives (`tests/test_lif.py`). `reflexes.measure` sends its seven trials
and `heldout.score` its 117 runs through it. The gain is 1.3-1.6x, bounded by memory bandwidth
on the delivery pass (`benchmarks.md`), which is why the GPU port stays on the to-do.

## Gate

`reflexes.py` owns the experiment: population selectors as type lists, seven trials per seed,
the check table with its thresholds, the provenance tables, and `PARAMS`. `measure` returns a
flat dict of numbers; `checks` turns it into pass/fail against `CHECKS`; `objective` sums, over
`CHECKS`, the distance outside each interval divided by the violated bound. One table is the
gate and the fit objective, so nothing is fit that the gate does not print. The loom is an
angular-size ramp, `loom`, 150 Hz at collision: a constant 150 Hz on 311 cells pins GF to its
refractory ceiling and cannot discriminate anything.

Two nulls run inside the gate on the same stimuli, seeds and `PARAMS`, listed in `NULLS`: the mixed
rewiring and the within-type rewiring. Each gets a provenance line, a direct-synapse and a
readout in-strength line per reflex in `PATHS`, its check table and one verdict per reflex
over the readout's whole check list. Null results are printed and reported, never enforced,
because a passing null is a finding about the wiring, not a bug.

## Fit

`fit.py` runs one optuna TPE study per wiring, the real graph and both `NULLS` at rewire seed 0,
over `SPACE`: six global `Params` fields, nothing per type. A trial is
`reflexes.objective(reflexes.measure(c, params, FIT_SEED))`, so it is deterministic and the
budget is a trial count, which a slow ignited candidate cannot shrink. Studies live in
`data/fit.db` and resume. The real wiring's best trial is `reflexes.PARAMS`, verbatim; `fit.py`
exits nonzero when they differ. `anatomical_gain`, the input-synapse ratio to FlyWire, is printed
beside the fitted gain as a prior, not enforced.

## Held-out

`build_heldout.py` reads Shiu's supplementary tables, `sez_neurons.pickle` and the v783
annotations and writes `data/shiu-2024/heldout.parquet`: one row per condition with the assay,
the MaleCNS types driven or silenced, the readout types and the experimental truth. Mapping:
v630 root id, v783 `cell_type`, `flywireType`, MaleCNS `type`; the ten silencing types by
`synonyms`. `heldout.score(c, p, seed)` runs every condition and returns expected, predicted and
the value behind the prediction; `summary` gives balanced accuracy per assay and their mean.
`fit.py` reads none of it during a fit and scores every wiring on it afterwards.

## Tests

`tests/test_lif.py` has two kinds of pin. Closed forms on a two-neuron chain fix the coupling
term, the delay, the refractory length, both `refractory_input` rules, `inh_ratio` and the
per-ms rate array without any external oracle. The Brian2 run on a 5,000-neuron sugar subgraph fixes the step order and the `drop`
semantics against Shiu's published model, spike for spike. Brian2 is used nowhere else.
`tests/test_connectome.py` pins the exact invariants of `rewired`, `silenced` and `subgraph` on a random
20,000-neuron subgraph of the real graph. `tests/conftest.py` loads the full graph once per
session for both files.

## Where the next steps attach

- Step 4, GPU batched kernel with state carry-over
  (`docs/plans/2026-09-12-gpu-batched-kernel.md`): one cooperative CUDA kernel runs N brains
  with their own `Params`, stimuli and durations over one graph, layout (n, N), integration
  over a per-run active set, delivery a spike-driven scatter with per-run scales. `run_many`
  takes and returns a `State` (`v`, `g`, `ref`, ring, active lists, step) so a brain-body
  exchange resumes mid-run; gate, one 1,000 ms run equals ten chained 100 ms runs spike for
  spike. `parallel.run_many` dispatches to it; `lif.run` stays the parity oracle.
- Step 5, structural rules, and step 10, search space: fields added to `Params`, each a named
  dimension. A per-neuron array only as a rule computed from the graph (input-synapse count,
  presynaptic depression state); a per-type parameter only once a rule has failed a held-out
  target.
