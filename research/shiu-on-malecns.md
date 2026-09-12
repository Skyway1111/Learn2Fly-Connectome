# The Shiu 2024 LIF on the traced MaleCNS graph

Numbers below come from `python reflexes.py` and `python gain_fit.py` (2026-09-11, `lif.py` kernel,
Brian2-equivalent step and refractory semantics, dt 0.1 ms, all 25.56M edges, 3 seeds). Re-run
those two commands to regenerate every table. The disposable probe that preceded the kernel used
looser refractory semantics and found a window near 0.55; those numbers are superseded.

Populations: sugar LB3a-d (77), bitter LB1a-d (38), looming LC4 + LPLC2 (311), MN9 (2), Giant
Fiber DNp01 (2). Stimuli are forced Poisson spikes, targets without refractory period, as in
Shiu's PoissonInput.

## Gate at the pinned gain 0.49

| check | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| no stimulus: network Hz, active fraction | 0, 0 | 0, 0 | 0, 0 |
| sugar 100 Hz: MN9 Hz 250-800 ms | 5.5 | 7.3 | 13.6 |
| sugar 100 Hz: active fraction, GF Hz | 0.2%, 0 | 0.2%, 0 | 0.2%, 0 |
| sugar + bitter: MN9 / sugar-alone MN9 | 0 | 0 | 0 |
| bitter 100 Hz: MN9 Hz | 0 | 0 | 0 |
| loom 150 Hz: GF Hz 220-500 ms | 270 | 270 | 270 |
| loom 150 Hz: active fraction, MN9 Hz | 1.8%, 0 | 2.0%, 0 | 1.8%, 0 |
| sugar 200-700 ms then nothing: network Hz, MN9 Hz at 1700-2000 ms | 0, 0 | 0, 0 | 0, 0 |

The same checks on the two rewired nulls are in "Null" below.

Known failures, measured not gated: GF fires 81-83 times per 300 ms loom (fly: 1), its refractory
ceiling; 20 Hz sugar gives 0 Hz MN9 at every gain tried, so there is no dose response. Step 3
fits both.

## Gain window

Behavioural: every check passes on 3 seeds only for gains in 0.48-0.495. Below, sugar-to-MN9
falls under 5 Hz (0.475 gives 4-5 Hz). From 0.50 up, at least one seed ignites a self-sustaining
state after sugar ends: network at 2.6 Hz, 4.7% of neurons active, MN9 at 20 Hz for the rest
of the run. By 0.55 two of three seeds ignite, and the probe found every seed ignited by 0.70.
The window is 3% wide, which is the main finding of step 1: with one global gain, the faithful
Shiu model on MaleCNS sits between "no feeding reflex" and "bistable brain". The window depends
on what a refractory neuron does with input: Brian2 drops it (`Params.refractory_input="drop"`,
the gate's setting), the probe kernel accumulated it and found its window near 0.55. The
`accumulate` setting exists in `lif.py` as a step-3 dimension; its window on this kernel is unmeasured.

Anatomical: input synapses per neuron for cell types present in both datasets, MaleCNS matched to
FlyWire v783 by `flywireType` against `cell_type` in the Schlegel annotations, FlyWire counts from
Shiu's `Connectivity_783.parquet` (edges down to 1 synapse).

| matched types | median MaleCNS/FlyWire input synapses | IQR | implied gain |
|---|---|---|---|
| 7,329 | 1.81 | 1.43-2.42 | 0.553 |

Per type the ratio spans 1.1 (L1) to 3.9 (DNp01), so a single gain is a first-order fix only.
The two estimates differ by 1.13x, inside the plan's 1.5x agreement bound. The anatomical gain
0.553 is itself inside the bistable band, so the behavioural centre is what is pinned.

## Taste selector provenance

`reflexes.py` prints synapses from each labellar bristle type onto the Shiu 2022 second-order
taste neurons, found by name in the `synonyms` column. Sugar side: G2N-1, Clavicle, Zorro, Usnea,
Phantom, Fudog. Bitter side: Scapula.

| type | n | to sugar second-order | to Scapula |
|---|---|---|---|
| LB1a | 11 | 3 | 123 |
| LB1b | 6 | 5 | 351 |
| LB1c | 16 | 66 | 1,738 |
| LB1d | 5 | 1 | 90 |
| LB1e | 19 | 143 | 23 |
| LB2a-d | 18 | 193 | 8 |
| LB3a | 17 | 1,685 | 3 |
| LB3b | 11 | 595 | 6 |
| LB3c | 23 | 2,771 | 3 |
| LB3d | 26 | 1,934 | 3 |
| LB4a-b | 12 | 266 | 1 |

LB1e is on the sugar side, so the bitter set is LB1a-d. Usnea and Phantom are GABA and Scapula
is glutamate in `consensus_nt`; all 77 LB3 cells are cholinergic. flybench's neuPrint export had
10 of 77 sugar GRNs glutamatergic, which is why it found no working gain. Presynaptic transmitter
outside {ACh, GABA, glutamate, histamine}, treated as excitatory, sits on 4.0% of edges and 2.6% of
synapses.

## Speed

`benchmarks.md`.

## Null

`connectome.rewired(seed, within=None)` sorts edges by (pre label, post label, sign, weight,
random key) and shuffles `post` within consecutive blocks of `BLOCK` edges that never cross a
label pair or a sign. Degrees, out-weights and per-neuron in-edge counts per sign are exact;
in-strength moves by a block's weight spread. Design and rejected alternatives:
`docs/plans/2026-09-12-rewired-null-fixture.md`. Check tables, provenance and direct-path
numbers below: `python reflexes.py`, 2026-09-12, gain 0.49, seeds 0-2, provenance on seed 0.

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
loom: the looming escape lives at the cell-type level of description. sugar -> MN9 passes all
five MN9 checks on seed 2 only, at 5.5 Hz; seeds 0 and 1 give 2.7 and 1.8 Hz against 5.5, 7.3
and 13.6 Hz real, and seed 1 ignites after sugar ends. The MN9 row above says why: the real
wiring puts 3,092 of MN9's 3,383 excitatory input synapses on one cell, and the type null
spreads them 1,168 to 2,215, so neither cell reaches threshold as often. Whether the taste
path also depends on which LB3 cells and second-order neurons connect is not separated here.

For step 10: per-type parameters are enough for the loom reflex. For the feeding reflex the
hemispheric asymmetry of MN9's input is part of the mechanism, so a per-type model must keep
per-cell wiring, which it does since wiring stays fixed, and a per-type parameterisation
starts from 2-6 Hz where the fly's wiring gives 5-14 Hz.

