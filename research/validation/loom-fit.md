# Loom-calibrated fit and search semantics

The historical `loom` studies use the current-based Shiu model.
[Reflex history](reflexes.md#historical-physiology-calibrated-loom-gate) gives the preceding sweep.
[GF waveforms](../vision/gf-results.md) test the accepted parameter region.

## Physiology-calibrated loom fit, 2026-09-13

`python -m learn2fly.validation.fit`, 2026-09-13, under the loom encoder and the gate of "Encoder": the same
protocol as step 6 with `gpu.EV_CAP` at 2^28, since at 2^26 the bitter trials of any candidate
near Shiu's constants overflowed the width-32 event slice and were failed trials (TRAPS.md).
`SIZE_REF` 16,000. Log: `data/fit-loom.log`. Studies: `"<wiring> loom"` in `data/fit.db`.

### Fitted parameters

| wiring | best | trial | gain | inh_ratio | tau_m | tau_s | refractory | input | size_power | release | tau_rec | modulatory | objective at seeds 0-5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real | 0.000 | 0 | 0.80 | 1.00 | 20.0 | 5.0 | 2.20 | drop | 0 | 0 | 1000 | 1 | 0 on all six |
| mixed null | 1.656 | 132 | 0.95 | 2.74 | 15.7 | 13.3 | 4.61 | drop | 0.07 | 0.00 | 984 | 0.81 | 1.69, 2.15, 1.14, 4.59, 1.65, 2.84 |
| within-type null | 0.000 | 416 | 0.88 | 0.78 | 26.5 | 10.7 | 2.96 | drop | 0.05 | 0.03 | 231 | 0.15 | 0 on all six |

The real wiring's best trial is the warm start, Shiu's constants at gain 0.8, and 131 of its
600 trials also score 0; 217 saturate, the size rule at `SIZE_REF` 16,000 makes a 350-synapse
cell 46 times stronger at `size_power` 1. `reflexes.PARAMS` is the warm start, verbatim. Its
three rule dials sit at their identity values, which `near_bounds` reports as bounds, and the
ablation changes no check: at this optimum the rules buy nothing the gate can see. The fitted
gain 0.80 sits above the anatomical prior 0.553, inside the bistable band the prior falls in.

### Gate, six seeds

Real wiring: the "Encoder" table at gain 0.8, objective 0 on every seed. The mixed null at its
own fit: MN9 at 0.9 to 4.5 Hz under sugar with no margin over bitter, the network at 0.6 Hz
after sugar ends, and the recruited cells' drive into GF 0.54 mV at gain 0.95, objective 1.1
to 4.6. The within-type null at its own fit passes every check on every seed: MN9 at 33 to 45
Hz under sugar and 10 to 19 Hz at 20 Hz sugar, and the drive at 2.04 mV. It clears the 2 mV
floor with `tau_s` 10.7 against Shiu's 5: the drive convolution integrates to synapses times
`w_syn` times `tau_s`, so doubling the synaptic time constant doubles the area of every input,
and the null's 1.0 mV at Shiu's constants becomes 2.0. Its unitary EPSP peak is 0.053 mV at
16 ms against 0.035 mV at 9 ms for the real wiring at gain 0.8 and 0.043 at Shiu's gain 1, so
the null's synapse has both a higher peak and a broader response, and an amplitude floor would not separate the
two. The 0.045 to 0.061 mV that Moreno-Sanchez 2024 report for GF is a passive
compartment-model value at a literature conductance, not a recording.

### Held-out, each wiring at its own fit

Balanced accuracy per assay, seeds 0-5, chance 0.5.

| assay | real | mixed null | within-type null |
|---|---|---|---|
| screen | 0.80-0.84 | 0.55-0.73 | 0.75-0.81 |
| required | 0.41-0.55 | 0.33-0.71 | 0.33-0.62 |
| grooming | 1.00 | 0.75 (1.00 on seed 5) | 0.50 |
| Ir94e | 0.50, 0.50, 1.00, 0.50, 0.50, 1.00 | 0.00-1.00 | 0.50-1.00 |
| mean | 0.70, 0.69, 0.80, 0.69, 0.71, 0.80 | 0.43, 0.52, 0.55, 0.73, 0.66, 0.64 | 0.67, 0.68, 0.53, 0.65, 0.59, 0.59 |

Verdicts. Real beats the fitted mixed null on 5 of 6 seeds (2 of 3 unseen) and the fitted
within-type null on 6 of 6 (3 of 3 unseen): both claims hold, the within-type one for the
first time. The within-type null loses grooming, 0.5 on every seed, because JO-F drives aBN1
at 6 to 20 Hz under it and not under the real wiring; the mixed null loses the screen. The real
wiring's misses are the same set as at step 3: marge, phantom, tentacular and usnea never fire
MN9, kitty and seagull fire it and should not, and silencing Clavicle, Fdg, Rattle, Usnea and
Zorro leaves MN9 at or above control, so only Roundup and one or two others of the seven
required types are found.

### What this says

- With the loom drive read from the recordings, the step-1 model at Shiu's constants and one
  gain is the gate's optimum, and the wiring claim holds against both nulls on held-out. The
  rules of step 5 are not needed at the gate; the taste path's one-gain window and the
  required-silencing assay are where they get their next chance.
- The fit is degenerate at the gate: 131 candidates score 0. The gate cannot rank the
  candidates it accepts, so the next discriminating targets are recordings, step 7.
- A type-preserving null with a free `tau_s` can pass a voltage floor. The gate is a wiring
  test only at fixed synaptic kinetics: the first comparison across wirings should freeze
  `tau_m` and `tau_s`, and the recording target should be the GF's time course, not a peak.
  Nothing in the gate changes after the read.

## What the accepted region means

The 131-way tie means 131 candidates satisfy gate inequalities on training seeds.
It does not mean identical internal responses or that wiring is irrelevant.
`fit.accepted` supplies an ensemble for discriminating measurements.
The null's 0.0526 mV unitary peak and 16.24 ms peak time differ from the real model's
0.0346 mV and 9.24 ms. EPSP area is `w_eff*tau_s`.
Doubling decay does not generally double a unitary peak or a changing stimulus's peak.

The Moreno-Sanchez 0.045 to 0.061 mV range is from passive compartment simulations at the
spike-initiation site and a literature conductance. It is a prior, not a recording interval.
An amplitude-only constraint would not reject the fitted null.

## Current fit implementation

`fit.py` asks `WIDTH=32` candidates at a time from TPE with constant-liar batching.
Each trial averages `reflexes.objective` across `FIT_SEEDS=range(3)`.
`SPACE` now contains gain, inhibition ratio, generic fast decay, refractory duration,
refractory-input rule, default release and recovery. Family rules and reversals are fixed.
The current suffix is `conductance`, not `loom`. Studies reside in `data/fit.db`.
`near_bounds` flags continuous values within 2% of their range.
`print_ablation` compares a mechanism with identity. `anatomical_gain` prints the contact prior.

A capped candidate becomes an Optuna failed trial. The sampler ignores failed outcomes
rather than learning a graded instability penalty. A mostly flat search with many failed or
unresolved trials does not prove an empty feasible set.
Current `PARAMS` are class defaults at `lif.NETWORK_GAIN`, not the old best-fit row.
The fit reports rather than biologically validating those defaults.

Resumed studies must match the model, graph, objective and input identity of earlier trials.
Source changes do not automatically create a new study name.
Compare robustness over a declared parameter distribution as well as the best score.
A one-in-a-thousand viable-wiring claim needs a declared wiring distribution and
thousands-scale independent graph sampling. Six stimulus seeds cannot establish it.

## Later conductance-search accounting

The 200-trial conductance search had 61 failed capped trials, 32 unresolved trials,
106 completed trials with a silent taste path and one objective 1.86.
The earlier wording “93 over cap” merged 61 known failures with 32 unresolved trials.
See [gain-wall experiments](../olfaction/gain-wall-experiments.md).
Those counts limit a search result; they do not identify its physiological cause.
