# The Shiu 2024 LIF on the traced MaleCNS graph

Probe date 2026-09-11, disposable numba kernel, dt 0.1 ms, exact exponential integration, Shiu
constants, forced Poisson stimuli, seed 0 unless stated. The `reflexes.py` gate replaces these
numbers once step 1 lands.

Populations: sugar LB3a-d (77), bitter LB1a-e (57; the plan uses LB1a-d, see below), looming
LC4 + LPLC2 (311), MN9 (2), Giant Fiber DNp01 (2). Sugar 100 Hz 200-800 ms, MN9 read 250-800 ms.
Loom 150 Hz 200-500 ms, GF read 220-500 ms.

## Coarse sweep, all 25.56M edges

| gain | sugar MN9 Hz | active | sugar+bitter MN9 | bitter alone MN9 | loom GF Hz | loom active |
|---|---|---|---|---|---|---|
| 0.30 | 0 | 0.1% | 0 | 0 | 302 | 0.7% |
| 0.45 | 0 | 0.1% | 0 | 0 | 336 | 1.4% |
| 0.65 | 64 | 8.5% | 0 | 0 | 361 | 3.3% |
| 0.80 | 56 | 10.3% | 2.7 | 0 | 370 | 5.6% |
| 1.00 | 66 | 12.3% | 9.1 | 11 | 357 | 13.4% |
| 1.30 | 197 | 15.0% | 19 | 52 | 363 | 16.1% |
| 1.70 | 240 | 18.2% | 52 | 142 | 371 | 19.7% |

Baseline without stimulus is exactly silent at every gain. Loom never drives MN9. Edges >= 5 only
(6.24M edges) gives the same picture within a few Hz at every gain.

## Fine sweep, 3 seeds, all edges

| gain | sugar MN9 Hz | 20 Hz sugar MN9 | sugar+bitter MN9 | net Hz 1 s after sugar | MN9 1 s after | GF spikes per loom |
|---|---|---|---|---|---|---|
| 0.50 | 4 / 0 / 11 | 0 | 0 | 0 / 0 / 0 | 0 | 105 |
| 0.55 | 13 / 13 / 26 | 0 | 0 | 0 / 0 / 0 | 0 | 107 |
| 0.60 | 52 / 77 / 72 | 0 | 0 | 6.2 / 0 / 0 | 22 / 0 / 0 | 109 |
| 0.65 | 72 / 93 / 84 | 1 | 0 | 7.0 / 0 / 6.9 | 20 / 0 / 20 | 110 |
| 0.70 | 51 / 53 / 54 | 2 | 0.9 / 0 / 0 | 7.7 / 7.6 / 7.8 | 20 / 23 / 0 | 111 |
| 0.75 | 56 / 52 / 66 | 3 | 0.9 / 0 / 0 | 8.5 / 8.5 / 8.5 | 2 / 0 / 0 | 112 |

Every reflex passes on every seed, and the brain is silent 1 s after the stimulus, for gains from
about 0.52 to 0.58. Above 0.6 a seed-dependent self-sustaining state appears: about 7 Hz network
mean, 8-10% of neurons, MN9 at 20 Hz for as long as the run lasts. By 0.7 every seed ignites. The
Minecraft gain 0.65 sits inside this band. Dose response is absent at every gain: 20 Hz sugar
gives 0-3 Hz MN9. GF fires about 107 times per 300 ms loom at every gain, its refractory ceiling.

## Anatomy-implied gain

Input synapses per neuron for cell types present in both datasets. MaleCNS brain neurons are
matched to FlyWire v783 by `flywireType`. FlyWire counts come from Shiu's own
`Connectivity_783.parquet` (15.09M edges, 54.5M synapses, edges down to 1 synapse).

| edge set | matched types | neurons (M / F) | median ratio M/F | IQR | implied gain |
|---|---|---|---|---|---|
| all | 7,149 | 135,541 / 128,913 | 1.80 | 1.43 - 2.42 | 0.55 |
| >= 5 | 6,999 | 135,103 / 117,897 | 2.08 | 1.52 - 3.13 | 0.48 |

Per type the ratio spans 1.1 (L1) to 3.9 (DNp01), so a single gain is a first-order fix only.
The anatomical estimate 0.55 lands inside the behavioural window without being tuned to it.

## Taste selector provenance on this graph

Synapses from each labellar bristle type onto the Shiu 2022 second-order taste neurons, found by
name in the `synonyms` column. Sugar side: G2N-1, Clavicle, Zorro, Usnea, Phantom, Fudog.
Bitter side: Scapula.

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
10 of 77 sugar GRNs glutamatergic, which is why it found no working gain.

## Speed

Single core, numba: 7 to 12 s wall for 4.1 simulated seconds across the five conditions at one
gain, about 2.5 s per simulated second at 8% active. Graph load 20 s (all edges), 4 s (>= 5).
