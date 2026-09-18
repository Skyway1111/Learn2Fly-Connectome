# Reflex gate and gain-window history

`reflexes.py` owns populations, trials, `CHECKS`, `PATHS` and default `PARAMS`.
These tables retain their historical model and stimulus version.
The [scorecard](status.md) owns current numbers. [Fits](fit-history.md) and [nulls](nulls.md)
answer different questions from a fixed-parameter gate.

## Current measurement contract

`trials` supplies rest, sugar, bitter, combined, weak-sugar, loom, return and odour jobs.
Ethyl butyrate uses Hallem ORN rates from `operating.odour`.
`odour_targets` and `odour_peaks` compare five Bhandawat PN peaks with digitized curves
and their point spread. The network check extends through 300 ms after odour.

`measure_many` batches candidates through `parallel.run_many`. `numbers` reads each job.
`checks` applies inclusive intervals. `objective` sums normalized distances outside them.
Passing intervals all score zero. The gate cannot rank acceptable models.

Rates and fractions exclude `lif.terminals` and print the unforced-cell denominator.
`REST_FAMILIES` separates PN and LN classes and transmitters.
`MEASURED` prints canonical relay rates, contralateral GF, resting physiology and baseline windows.
A positive MN9 output alone does not establish the correct intervening taste circuit.

GF checks read ipsilateral `encoders.gf`. Direct drive is 2 to 6 mV, whole-trial spikes 0 to 1,
with none outside `GF_WINDOW`. Its window spans delayed 30 degrees through 30 ms after expansion.
`LOOM` starts at 200 ms and holds 90 degrees for 200 ms.
A capped trial fails; its truncated count is not a valid full-window rate.
Null outcomes are reported rather than enforced.

## Gate at gain 0.49, constant loom (steps 1 and 2)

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

The matching null checks are in [null history](nulls.md).

Known failures at this gain: GF fires 81-83 times per 300 ms constant loom (fly: 1), its
refractory ceiling, and 22-24 times under the ramped loom of "Fit"; 20 Hz sugar gives 0 Hz MN9,
so there is no dose response. Step 3 made both checks and fitted them.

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
The anatomical gain 0.553 is inside the bistable band. `fit.py` prints it beside the fitted gain
as a prior. Shiu's 0.275 synaptic-state increment per contact was itself chosen so that 100 Hz sugar gives about 80%
of maximal MN9 (`research/olfaction/methods-and-candidates.md`), so neither estimate is a measurement.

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

## Historical physiology-calibrated loom gate

`python -m learn2fly.validation.reflexes --gain G`, 2026-09-13, before any fit: Shiu's constants and one gain, six
seeds, real wiring and both nulls, under the loom encoder of `encoders.py` and the gate it
changed for the physiology-calibrated input. The loom is an r/v 40 ms disc from 5 to 90
degrees over 876 ms from 200 ms, held for 200 ms after. LC4 fires with angular velocity, LPLC2
with a Gaussian in log size, both 19 ms late and zero once the disc is static, on the right
cells recruited by receptive field: 4.0 effective LC4 cells at a 3.5 Hz peak and 3.2 effective
LPLC2 cells at 15.9 Hz, amplitudes pinned so the direct drive into the right GF at gain 1 peaks
at 2.47 mV for LPLC2 and 0.59 mV for LC4 (`python -m learn2fly.vision.encoders`). The read below predates the
tail and delay fix to `direct_drive_mv`, which moves the drive values by under 0.01 mV: the
gate at gain 0.8 reads 2.181 mV after it (`data/reflexes-loom.log`). The GF checks read the right
GF: encoder drive 2 to 6 mV, 0 or 1 spikes over the trial, no spike outside 986 to 1,125 ms.
`SIZE_REF` is 16,000, the right GF's input count. Logs: `data/reflexes-encoder-gain*.log`.

### Real wiring, six seeds

| gain | sugar 100 Hz: MN9 Hz | sugar 20 Hz: MN9 Hz | encoder drive, mV | GF spikes | net Hz after sugar ends | red |
|---|---|---|---|---|---|---|
| 0.7 | 26-40 | 0.9 on four seeds, 0 on seeds 4 and 5 | 1.91 | 0 | 0 | `weak_mn9`, `loom_gf_drive_mv` |
| 0.8 | 24-38 | 0.9-3.6 | 2.18 | 0 | 0 | none |
| 0.9 | 11-42 | 0.9-5.5, 0 on seed 5 | 2.46 | 0 | 0.16-0.21 on seeds 0-2, 3.0-3.2 on seeds 3-5 | `weak_mn9`, `quiet_net_hz` |
| 1.0 | 19-45 | 0.9-5.5, 0 on seed 3 | 2.73 | 0 | 0.6-0.7 on seeds 0 and 5, 4.2-4.4 on seeds 1-4 | `weak_mn9`, `quiet_net_hz` |

Gain 0.8 is green on every check and every seed: the step-1 model passes the gate with no
rule. The window is one gain wide at this sampling. Below it the 20 Hz sugar trial loses MN9
on two seeds and the drive falls 0.09 mV under the floor; above it half the seeds ignite
after sugar ends, the bistable band of `research/validation/taste-path.md`, now from 0.9.
The relays fire with MN9 at 0.8: Clavicle, G2N-1 and Zorro at 76 Hz, Usnea and Phantom at 132.

The GF never spikes under the loom at any gain, on any seed, and the loom trial's active
fraction is 0.000: the recruited cells make no downstream spike. Zero spikes are compatible with the subthreshold tethered recording condition, not a
validation of spike or takeoff probability. The drive is 2.2 to 2.7 mV against a 7 mV
threshold distance. The GF the contralateral eye's cells would reach is
silent too. The escape spike is not a fit target the taste path pays for.

### Nulls at gain 0.8, six seeds, one null instance per seed

| | mixed null | within-type null |
|---|---|---|
| sugar 100 Hz: MN9 Hz | 0.9, 35.5, 0, 0, 2.7, 3.6 | 16-36 |
| sugar 100 Hz: GF Hz | 10, 0, 5.5, 15.5, 43.6, 0 | 0 |
| sugar 20 Hz: MN9 Hz | 1.8 on seed 0, else 0 | 0.9 on seed 1, else 0 |
| encoder drive into GF, mV | 0.17, 0, 0, 0.12, 0.04, 0 | 0.70-1.48 |
| GF spikes under the loom | 0 | 0 |
| all 7 MN9 checks | 0 of 6 | 1 of 6 |
| all 4 GF checks, the drive alone | 0 of 6, 0 of 6 | 0 of 6, 0 of 6 |

The mixed null loses both reflexes: MN9 is silent or sporadic under sugar and GF fires under
sugar instead, and the recruited cells keep 0 to 6% of their GF synapses, so the drive is under
0.2 mV. The within-type null keeps the taste path at the type level, as before, and loses the
loom drive: the type stratum spreads each recruited cell's synapses over both GFs and over
cells the loom does not reach, 0.7 to 1.5 mV. The drive check is the first GF check the
within-type null fails on six of six seeds, and it is computed from the wiring and the
encoder, with no spike count in it. Both nulls are red at 0.7, 0.9 and 1.0 the same way.

The gain-0.8 result validates this gate at these seeds and historical settings.
It does not establish escape probability or independently identify input rates.

## Fresh-seed gain sweep

`python -m learn2fly.validation.reflexes --gain G --no-null --first-seed 6`, seeds 6 to 11, Shiu's constants, gains
0.72 to 0.88 by 0.02. Logs: `data/reflexes-window-gain*.log`. `PARAMS` does not change.

| gain | result | red check, values on the six seeds |
|---|---|---|
| 0.72 | red | `loom_gf_drive_mv` 1.96 under the 2 mV floor |
| 0.74 | red | `weak_mn9` 4.5, 0.9, 7.3, 1.8, 0.9, 0 |
| 0.76 | red | `weak_mn9` 6.4, 0, 3.6, 0.9, 0.9, 3.6 |
| 0.78 | green | `weak_mn9` 6.4, 1.8, 6.4, 2.7, 0.9, 4.5 |
| 0.80 | red | `weak_mn9` 9.1, 0.9, 6.4, 2.7, 1.8, 0 |
| 0.82 | green | `weak_mn9` 5.5, 1.8, 5.5, 6.4, 3.6, 1.8 |
| 0.84 | green | `weak_mn9` 7.3, 5.5, 11.8, 2.7, 6.4, 0.9 |
| 0.86 | red | `quiet_net_hz` 2.8 on seeds 8 and 11, the ignited state |
| 0.88 | red | `quiet_net_hz` 3.0 on seed 8 |

The window is 0.78 to 0.84 with a hole at 0.80, which is `PARAMS`. Below 0.78 the floor is the
drive check at 0.72 and the weak-sugar check above it; from 0.86 half the seeds ignite after
sugar ends. The hole is one spike: `weak_mn9` reads MN9 over 550 ms with a 0.5 Hz floor, so
0.9 Hz is one spike and 0 is none, and at gains 0.74 to 0.80 one seed in six lands on none.
The check is at the resolution of a single spike on two cells and cannot place the lower edge
of the window better than 0.04. The upper edge, ignition, is sharp at 0.86. The window's
width is 0.06 to 0.08 in gain, 8 to 10%, against the 20% the GF's calibration asks for above.

## Original gate scope

Baseline acceptance required network below 0.5 Hz and active fraction below 1%.
Sugar at 100 Hz required MN9 above 5 Hz over 250 to 800 ms, under 10% network activity
and GF below 2 Hz. Bitter halved sugar output; bitter alone kept MN9 below 2 Hz.
Return at 1700 to 2000 ms required network below 0.5 Hz and MN9 below 5 Hz.
These are historical criteria, not complete current physiological acceptance.

Original populations: 77 LB3a-d sugar cells, 38 LB1a-d bitter cells, 311 LC4 plus LPLC2,
two MN9 and two DNp01. [Held-out mapping](heldout.md) gives identifier provenance.
The disposable probe's approximate 0.55 window used different refractory semantics.
Its first coupling implementation was fourfold too large before correction.
Neither preliminary result describes the faithful baseline kernel.

## Baseline model and export distinction

The original current-based constants were rest/reset -52 mV, threshold -45 mV, tau_m 20 ms,
tau_s 5 ms, refractory 2.2 ms, delay 1.8 ms, dt 0.1 ms and synaptic-state increment 0.275.
All 25,563,197 edges were used, down to one contact.
The compared flybench neuPrint export had 176,422 bodies, edges at least five contacts,
and ten glutamatergic labels among 77 sugar GRNs. The traced flat-file graph differs.
Shiu's gain was fitted on FlyWire, so transferring it unchanged is not a calibration.
The anatomical comparison used 7,329 matched types, with DNp01 at ratio 3.9 and L1 at 1.1.
