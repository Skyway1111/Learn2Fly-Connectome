# Null construction and anatomical claims

A null tests a declared anatomical question. Fixed real parameters test sensitivity.
Independent equal-budget refits test whether altered wiring can recover function.
Neither comparison establishes that randomized brains must never learn.

## Constructor and original setting

`connectome.rewired(seed, within=None)` sorts edges by (pre label, post label, sign, weight,
random key) and shuffles `post` within consecutive blocks of `BLOCK` edges that never cross a
label pair or a sign. Degrees, out-weights and per-neuron in-edge counts per sign are exact;
in-strength moves by a block's weight spread. Check tables, provenance and direct-path
numbers below: `python -m learn2fly.validation.reflexes`, 2026-09-12, gain 0.49, seeds 0-2, provenance on seed 0.

### BLOCK

Full graph, mixed null, seed 0, from `null_report(c, c.rewired(0))` with `connectome.BLOCK`
set to each value. In-strength change is the 99th percentile of every neuron's relative change
in in-strength of one sign, weighted by the neuron's real in-strength of that sign: 99% of
synapses land on neurons that moved less. An unweighted percentile over neurons is dominated
by the 88% whose blocks swap a weight-1 edge for another and reads 1.3% at 1,000 while MN9
moves 12%. `BLOCK` is the largest power of ten with both signs under 5%.

| BLOCK | exc change p99 | inh change p99 | null edges that are real edges | loom -> GF direct synapses (real 11,224) |
|---|---|---|---|---|
| 100 | 0.6% | 1.6% | 1.64% | 177 |
| 1,000 | 3.0% | 10.2% | 0.74% | 132 |
| 10,000 | 8.0% | 25.6% | 0.65% | 9 |

The previous global permutation of `post` gave MN9 674 of its 3,092 excitatory input synapses
and Giant Fiber 2,109 of 10,187, a drained readout. The gate now prints each readout's
excitatory in-synapses per cell under every null.

### Provenance and direct paths

| | mixed null | within-type null |
|---|---|---|
| null edges that are real edges | 1.64% | 39.7% |
| in-strength change p99, exc, inh | 0.6%, 1.6% | 40.8%, 53.6% |
| duplicate (pre, post) pairs | 92,689 | 1,118,361 |
| self-loops (real 101) | 368 | 16,896 |
| sugar -> MN9 direct synapses, real 0 | 0 / 1 / 0 | 0 / 0 / 0 |
| MN9 excitatory in-synapses per cell, real 3,092 and 291 | 3,113, 291 / 3,098, 291 / 3,102, 291 | 1,168, 2,215 / 1,467, 1,916 / 1,871, 1,512 |
| loom -> GF direct synapses, real 11,224 | 177 / 122 / 42 | 11,224 / 11,224 / 11,224 |
| GF excitatory in-synapses per cell, real 10,187 and 13,427 | 10,163, 13,279 / 10,179, 13,268 / 10,192, 13,349 | 10,351, 13,263 / 10,456, 13,158 / 11,179, 12,435 |
| build time per seed | 3.2 s | 3.9 s |

The within-type null keeps every type-to-type synapse count by construction. Two thirds of its
edges sit in (type pair, sign) strata smaller than `BLOCK`, 13% in strata of one or two edges,
which is where the 40% edge overlap and the large strength deviation come from: a stratum
smaller than `BLOCK` is one block, so a neuron in a type pair with a wide weight spread trades
a strong edge for a weak one. MN9 shows the other effect of a type stratum: the real wiring
gives one MN9 cell 3,092 excitatory synapses and the other 291, and shuffling targets within
the MN9 type splits the total between the two cells.

### Mixed null (the fixture), gain 0.49

| check | seed 0 | seed 1 | seed 2 | result |
|---|---|---|---|---|
| no stimulus: network Hz, active fraction | 0, 0 | 0, 0 | 0, 0 | pass |
| sugar 100 Hz: MN9 Hz 250-800 ms | 0 | 0 | 0 | FAIL |
| sugar 100 Hz: active fraction, GF Hz | 0.1%, 0 | 0.1%, 0 | 0.1%, 0 | pass |
| sugar + bitter: MN9 / sugar-alone MN9 | 0 | 0 | 0 | pass |
| bitter 100 Hz: MN9 Hz | 0 | 0 | 0 | pass |
| loom 150 Hz: GF Hz 220-500 ms | 33.9 | 64.3 | 3.6 | FAIL |
| loom 150 Hz: active fraction, MN9 Hz | 1.7%, 0 | 2.1%, 76.8 | 1.8%, 0 | FAIL |
| sugar 200-700 ms then nothing: network Hz, MN9 Hz at 1700-2000 ms | 0, 0 | 0, 0 | 0, 0 | pass |

Verdicts. sugar -> MN9 fails on every seed with MN9's drive intact (3,098-3,113 and 291
synapses): the readout is not starved, the path is gone. loom -> GF passes both GF checks on
seeds 0 and 1, at 34 and 64 Hz against 270 on the real wiring, with 11 and 22 GF spikes per
loom against 82; seed 1 also fires MN9 at 77 Hz under loom, an ignition. The null keeps 42-177
of the 11,224 direct loom-to-GF synapses, 0.4-1.6%, because a block of 100 edges of one
weight leaves a strong LC4-to-GF edge in place 1-2% of the time, and 311 loom neurons at 150 Hz
through that residue clear a 5 Hz floor. The floor was set for "GF responds at all", the fly's
one spike per loom, and does not separate 1% of the direct path from all of it. Any later
claim on the loom path reads the rate against the null's 34-64 Hz, not the pass word. At
`BLOCK` 1,000 the same null gave GF 0, 0 and 1.8 Hz.

### Within-type null (positive control), gain 0.49

| check | seed 0 | seed 1 | seed 2 | result |
|---|---|---|---|---|
| no stimulus: network Hz, active fraction | 0, 0 | 0, 0 | 0, 0 | pass |
| sugar 100 Hz: MN9 Hz 250-800 ms | 2.7 | 1.8 | 5.5 | FAIL |
| sugar 100 Hz: active fraction, GF Hz | 0.2%, 0 | 3.7%, 0 | 0.1%, 0 | pass |
| sugar + bitter: MN9 / sugar-alone MN9 | 0 | 0 | 0 | pass |
| bitter 100 Hz: MN9 Hz | 0 | 0 | 0 | pass |
| loom 150 Hz: GF Hz 220-500 ms | 266 | 266 | 266 | pass |
| loom 150 Hz: active fraction, MN9 Hz | 1.8%, 0 | 1.6%, 0 | 1.6%, 0 | pass |
| sugar 200-700 ms then nothing: network Hz, MN9 Hz at 1700-2000 ms | 0, 0 | 1.9, 16.7 | 0, 0 | FAIL |

Verdicts. loom -> GF passes on every seed at 266 Hz against 270 real, 81-82 GF spikes per
loom: this historical loom response survives a type-preserving shuffle. sugar -> MN9 passes all
five MN9 checks on seed 2 only, at 5.5 Hz; seeds 0 and 1 give 2.7 and 1.8 Hz against 5.5, 7.3
and 13.6 Hz real, and seed 1 ignites after sugar ends. The MN9 row above says why: the real
wiring puts 3,092 of MN9's 3,383 excitatory input synapses on one cell, and the type null
spreads them 1,168 to 2,215, so neither cell reaches threshold as often. Whether the taste
path also depends on which LB3 cells and second-order neurons connect is not separated here.

## Design alternatives and scope

Exact-weight groups were rejected: 1,190 of 1,358 weight values had fewer than 1,000 edges
and carried 9% of all contacts. They would preserve too many strong connections.
Stable sorting without random ties retained 39% real edges at block 100 and 9% at block 1000,
while position-wise equality misleadingly read 1%.
A strength-weighted percentile avoids domination by neurons in weight-one exchanges.

Superclass strata were rejected as a clean intermediate control. The visual-projection to
descending-neuron tail retained 35 to 39% of loom-to-GF synapses.
A Maslov-Sneppen topology followed by strength fitting requires iterative rewiring and a
large edge hash. Block permutation is a faster approximate alternative.
It is not an exact per-neuron strength-preserving simple-graph null.
Duplicates sum in the simulator. New self-loops and duplicate edges are reported.

`null_report` owns deviations, overlap, duplicates and self-loops.
`in_strength` separates signs. `edge_overlap` compares endpoint pairs, not array positions.
Tests pin degree, label-pair and seed invariants on a 20,000-neuron subgraph.
The full-graph strength bound is measured in the report, not enforced on that small subgraph.

## Interpreting comparisons

Within-type rewiring preserves type totals but redistributes input among individual cells.
Nonlinear dynamics can distinguish those distributions even on type-level assays.
A tie limits evidence for individual wiring under this model.
It does not prove the assay could never detect individual wiring.

A proposed stricter experiment preserves laterality, per-cell sign-specific strengths and
degrees, rejects new self-loops and duplicates, and varies the fraction of eligible edges changed.
Report residual real wiring in the tested circuit.
Use independent graph replicates as well as stimulus seeds.
Matched candidate sets or repeated optimizer seeds separate anatomy from optimizer luck.
Unilateral sugar, separate MN9 cells, loom positions and quantitative local perturbations
are candidate discriminators. No such controlled null campaign is completed.

For learning, a PN-to-KC shuffle that retains sparse expansion tests individual wiring.
A separate dense-code intervention tests sparsity.
