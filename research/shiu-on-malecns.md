# The Shiu 2024 LIF on the traced MaleCNS graph

Numbers below come from `python reflexes.py` and `python gain_fit.py` (2026-09-11, `lif.py` kernel,
Brian2-equivalent step and refractory semantics, dt 0.1 ms, all 25.56M edges, 3 seeds). Re-run
those two commands to regenerate every table. The disposable probe that preceded the kernel used
looser refractory semantics and found a window near 0.55; those numbers are superseded.

Populations: sugar LB3a-d (77), bitter LB1a-d (38), looming LC4 + LPLC2 (311), MN9 (2), Giant
Fiber DNp01 (2). Stimuli are forced Poisson spikes, targets without refractory period, as in
Shiu's PoissonInput.

## Gate at the pinned gain 0.49

| check | seed 0 | seed 1 | seed 2 | rewired null |
|---|---|---|---|---|
| no stimulus: network Hz, active fraction | 0, 0 | 0, 0 | 0, 0 | 0, 0 |
| sugar 100 Hz: MN9 Hz 250-800 ms | 5.5 | 7.3 | 13.6 | 0 (fails) |
| sugar 100 Hz: active fraction, GF Hz | 0.2%, 0 | 0.2%, 0 | 0.2%, 0 | 0.1%, 0 |
| sugar + bitter: MN9 / sugar-alone MN9 | 0 | 0 | 0 | 0 |
| bitter 100 Hz: MN9 Hz | 0 | 0 | 0 | 0 |
| loom 150 Hz: GF Hz 220-500 ms | 270 | 270 | 270 | 0 (fails) |
| loom 150 Hz: active fraction, MN9 Hz | 1.8%, 0 | 2.0%, 0 | 1.8%, 0 | 0.8%, 0 |
| sugar 200-700 ms then nothing: network Hz, MN9 Hz at 1700-2000 ms | 0, 0 | 0, 0 | 0, 0 | 0, 0 |

The null is a seeded permutation of the `post` column, degrees preserved. It fails both reflexes
on every seed: sugar and loom spikes reach 0.1-0.8% of neurons and stop there.

Known failures, measured not gated: GF fires 81-83 times per 300 ms loom (fly: 1), its refractory
ceiling; 20 Hz sugar gives 0 Hz MN9 at every gain tried, so there is no dose response. Steps 8
and 9 own these.

## Gain window

Behavioural: every check passes on 3 seeds only for gains in 0.48-0.495. Below, sugar-to-MN9
falls under 5 Hz (0.475 gives 4-5 Hz). From 0.50 up, at least one seed ignites a self-sustaining
state after sugar ends: network at 2.6 Hz, 4.7% of neurons active, MN9 at 20 Hz for the rest
of the run. By 0.55 two of three seeds ignite, and the probe found every seed ignited by 0.70.
The window is 3% wide, which is the main finding of step 1: with one global gain, the faithful
Shiu model on MaleCNS sits between "no feeding reflex" and "bistable brain". The window depends
on what a refractory neuron does with input: Brian2 drops it (`Params.refractory_input="drop"`,
the gate's setting), the probe kernel accumulated it and found its window near 0.55. The
`accumulate` setting exists in `lif.py` for step 8; its window on this kernel is unmeasured.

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

What the step-1 null (global permutation of `post`) changes, measured 2026-09-12 on the full
graph, seed 0. It keeps every degree and moves every weight to a random target, so a neuron's
input strength becomes a random draw at the global mean of 4.85 synapses per edge.

| | real | step-1 null |
|---|---|---|
| median relative change in signed in-strength, all neurons | | 139% |
| median relative change in excitatory in-strength | | 53% |
| MN9 excitatory input synapses (two cells) | 3,092, 291 | 674, 274 |
| Giant Fiber excitatory input synapses | 10,187, 13,427 | 2,109, 1,728 |
| LC4 excitatory input synapses (first two) | 1,844, 1,870 | 1,533, 1,659 |
| self-loops | 101 | 382 |
| duplicate (pre, post) pairs | 0 | 87,675 |

The readouts lose 70-80% of their excitatory drive, so this null's reflex failure does not
separate "the path is gone" from "the readout is starved". Weight tail: 1,358 distinct signed
values; the 1,190 values with under 1,000 edges hold 78,760 edges and 11.0M of the 124.0M
synapses. Step 2 (`docs/plans/2026-09-12-rewired-null-fixture.md`) replaces the null with one
that preserves per-neuron strength and sign.
