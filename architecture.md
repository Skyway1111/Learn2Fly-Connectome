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

Two derived graphs keep the same shape. `rewired(seed)` permutes `post` and leaves `ptr` and
`weight` alone, so every neuron keeps its out-degree and weights, and the multiset of in-degrees
is preserved. `subgraph(idx)` is the induced graph on `idx`, reindexed, for tests.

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

The rewired null runs inside the gate on the same stimuli, seeds and gain. Its result is printed
and reported, never enforced, because a passing null is a finding about the wiring, not a bug.

## Tests

`tests/test_lif.py` has two kinds of pin. Closed forms on a two-neuron chain fix the coupling
term, the delay, the refractory length and both `refractory_input` rules without any external
oracle. The Brian2 run on a 5,000-neuron sugar subgraph fixes the step order and the `drop`
semantics against Shiu's published model, spike for spike. Brian2 is used nowhere else.

## Where the next steps attach

- Step 2, null fixture: a second constructor next to `rewired`, same return type, so every
  caller that takes a `Connectome` takes the null unchanged.
- Step 3, GPU batching: a second `run` with the same `Params` and `Spikes` surface over N
  parameter sets. Delivery becomes one sparse matmul per step over the CSR; integration an
  elementwise op on an N x n block. Parity test against `lif.run` on both refractory rules.
- Step 8, search space: fields added to `Params`, each a named dimension, no per-neuron arrays
  until a held-out task demands one.
