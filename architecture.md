# Architecture

One pipeline, four stages, each a module with one public surface. Data flows down; nothing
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
   | reflexes.measure / checks           populations, trials, thresholds
   v
gate table, exit code                    gain_fit.py pins GAIN from this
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
`subgraph(idx)` is the induced graph on `idx`, reindexed, for tests.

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

Constants come in as one tuple. The stimulus is not a Poisson process inside the kernel but a
raster drawn once by `_raster` with the seed, so the same raster can be handed to Brian2 in the
test. Stimulated neurons get refractory counter zero, as Shiu's PoissonInput targets.

Cost per step at 0.2% activity is about 60 us: the integration pass is memory-bound over three
float64 arrays of 165k, delivery is a few thousand scattered adds. At 5% activity delivery
dominates and is the first thing the GPU port batches.

## Gate

`reflexes.py` owns the experiment: population selectors as type lists, seven trials per seed,
the check table with its thresholds, the known-failure rows, the provenance tables, and `GAIN`.
`measure` returns a flat dict of numbers; `checks` turns it into pass/fail against `CHECKS`.
`gain_fit.py` reuses `measure` and `checks` to find the behavioural window, and computes the
anatomical estimate from `Connectivity_783.parquet` and the Schlegel annotations.

Two nulls run inside the gate on the same stimuli, seeds and gain, listed in `NULLS`: the mixed
rewiring and the within-type rewiring. Each gets a provenance line, a direct-synapse and a
readout in-strength line per reflex in `PATHS`, its check table and one verdict per reflex
over the readout's whole check list. Null results are printed and reported, never enforced,
because a passing null is a finding about the wiring, not a bug.

## Tests

`tests/test_lif.py` has two kinds of pin. Closed forms on a two-neuron chain fix the coupling
term, the delay, the refractory length and both `refractory_input` rules without any external
oracle. The Brian2 run on a 5,000-neuron sugar subgraph fixes the step order and the `drop`
semantics against Shiu's published model, spike for spike. Brian2 is used nowhere else.
`tests/test_connectome.py` pins the exact invariants of `rewired` and `subgraph` on a random
20,000-neuron subgraph of the real graph. `tests/conftest.py` loads the full graph once per
session for both files.

## Where the next steps attach

- Step 3, first fit: a search over a few global `Params` fields, scored by `reflexes.measure`
  plus held-out predictions, run on the real graph and both `NULLS` under one budget. A ramped
  loom `Stimulus` so GF sits below its refractory ceiling.
- Step 4, state carry-over: `run` takes and returns the kernel's per-neuron state (`v`, `g`,
  `ref`, the delay ring, step count) so a brain-body exchange resumes mid-run. Gate: one
  1,000 ms run equals ten chained 100 ms runs spike for spike.
- Step 5, GPU batching: a second `run` with the same `Params`, state and `Spikes` surface over
  N parameter sets. Delivery becomes one sparse matmul per step over the CSR; integration an
  elementwise op on an N x n block. Parity test against `lif.run` on both refractory rules.
- Step 10, search space: fields added to `Params`, each a named dimension, no per-neuron arrays
  until a held-out task demands one.
