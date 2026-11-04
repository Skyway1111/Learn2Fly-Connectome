# Connectome representation

`connectome.Connectome` is a CSR over presynaptic index: `ptr[i]:ptr[i+1]` are neuron i's
out-edges, `post` their targets, `weight` the synapse count signed by neuron i's transmitter.
Index order is the row order of `neurons.parquet`, so `neurons.iloc[i]` is neuron i's cold data
(bodyId, type, instance, somaSide, flywireType, synonyms, consensus_nt, nt, `hex1` and `hex2`
for an optic-lobe intrinsic cell, and the receptive field `rf_x`, `rf_y`, `rf_sd` that
`build_graph.py` derives for every neuron with a hex-assigned input). The hot arrays never carry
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
`edge_x`, float32 per edge or None, sets a fast edge's release factor: fixed where non-negative,
the sender's second resource `x2` at −2, its own `x` at −1. Both resources deplete with every spike
and serve the sender's other edges. It is
a declared intervention, GPU only, refused with plastic edges or on graded senders, and part of
`key` when set. An all-negative array reproduces the unset kernel spike for spike; inside the MN9
replay it equals a per-sender static resource exactly ([the SEZ depression](../../research/validation/feeding-depression.md)).

The sign of every edge is its presynaptic neuron's `nt`: `consensus_nt` where MaleCNS has a
call, else FlyWire's per-type call through `flywireType`, which `build_graph.py` fills for 1,381
of the 3,602 neurons without one. `build_graph.NT_OVERRIDE` then assigns DPM GABA from
Haynes 2015. Its serotonin remains unmodelled. `baseline.dpm_reference` restores the original
dopamine label for explicit reference runs. The rest are excitatory, Shiu's convention. Two per-neuron
arrays are derived once per graph and read by both kernels. `in_synapses` is the sum of
|weight| onto each neuron. `modulatory` marks the neurons whose `nt` is in `MODULATORY`, the
transmitter set beside `SIGN`. `in_synapses` is anatomy, so `silenced` and `subgraph` keep
their parent's values while `rewired` computes its own. Every derived graph carries its
reference graph and row mapping. Acute changes keep each cell's reference leak.

## Data and anatomical controls

[Connectome sources](../../research/data/connectomes.md) records release, selection policy,
file schema, download sources, and licenses. [Null experiments](../../research/validation/nulls.md)
records the historical controls and their limits. Input counts describe anatomy, while
route weights describe modeled effective transmission. A zero route is an explicit modeling
assumption, not a zero anatomical contact count.

Electrical coupling requires evidence for its endpoints and effective conductance. Chemical
contact counts and transmitter identity do not directly specify a gap-junction graph.
