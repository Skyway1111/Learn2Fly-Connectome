# First global-fit experiment

This historical current-based model precedes the transmitter and encoder corrections.
Its fitted `PARAMS` is not the current conductance model.
[Structural fits](structural-fit.md) continue the search history.

## First global fit, 2026-09-12

`python -m learn2fly.validation.fit`, 2026-09-12: optuna TPE, sampler seed 0, 300 trials per wiring, each trial
`reflexes.objective` at stimulus seed 0 over the 15 checks in `CHECKS`, six global dimensions
(`fit.SPACE`). Three wirings: real, `rewired(0)`, `rewired(0, within=type)`. Validation on
stimulus seeds 0-2. Held-out: the 114 conditions of `data/shiu-2024/heldout.parquet`, balanced
accuracy per assay. ### Fitted parameters

| wiring | best objective | trial | gain | inh_ratio | tau_m | tau_s | refractory | refractory_input | objective at seeds 0, 1, 2 |
|---|---|---|---|---|---|---|---|---|---|
| real | 0.000 | 12 | 0.999 | 3.77 | 15.1 | 7.3 | 4.90 | accumulate | 0.00, 2.04, 1.98 |
| mixed null | 2.000 | 0 | 0.484 | 1.82 | 28.1 | 9.1 | 2.69 | drop | 2.00, 2.36, 2.33 |
| within-type null | 0.333 | 187 | 0.644 | 3.94 | 10.1 | 7.7 | 4.24 | accumulate | 0.33, 1.60, 1.67 |

That run pinned its best trial as its historical default. Three of its five continuous values
sit at a bound of `SPACE`: gain at the 1.0 ceiling, which is Shiu's unscaled 0.275 mV per synapse
on a graph with 1.81x more input synapses per neuron than FlyWire; inhibition at 3.77 of 4;
refractory at 4.90 of 5 ms. Only 2 of 300 trials reached 0. Two trials overflowed `SPIKE_CAP`
(gain 0.9-0.97 with inhibition 0.27) and were counted as failed. The mixed null sits on a plateau:
85 of 300 trials score exactly 2.0, which is "MN9 silent at 100 Hz and at 20 Hz sugar, everything
else quiet". No setting in the space gives it a sugar reflex.

### Gate at PARAMS, ramped loom

Real wiring. Seeds 0, 1, 2. The objective at seed 0 is 0 and at seeds 1 and 2 about 2: the fit
overfit its stimulus seed (`TRAPS.md`).

| check | seed 0 | seed 1 | seed 2 | result |
|---|---|---|---|---|
| no stimulus: network Hz, active fraction | 0, 0 | 0, 0 | 0, 0 | pass |
| sugar 100 Hz: MN9 Hz 250-800 | 8.2 | 11.8 | 5.5 | pass |
| sugar 100 Hz: active fraction, GF Hz | 1.7%, 0 | 3.4%, 0 | 3.9%, 0 | pass |
| sugar + bitter: MN9 / sugar-alone MN9 | 0 | 0 | 0 | pass |
| bitter 100 Hz: MN9 Hz | 0 | 0 | 0 | pass |
| sugar 20 Hz: MN9 Hz 250-800 (> 0.5) | 2.7 | 0 | 0 | FAIL |
| sugar 20 Hz MN9 / 100 Hz MN9 (< 0.9) | 0.33 | 0 | 0 | pass |
| loom ramp: GF Hz 400-550 | 20 | 26.7 | 26.7 | pass |
| loom ramp: GF spikes per cell 400-550 (0.5-3, fly 1) | 3.0 | 4.0 | 4.0 | FAIL |
| loom ramp: active fraction, MN9 Hz | 1.6%, 0 | 1.8%, 0 | 1.9%, 0 | pass |
| sugar 200-700 then nothing: network Hz, MN9 Hz at 1700-2000 | 0.20, 1.7 | 0.85, 0 | 0.82, 0 | FAIL |

Unmet on seeds 1 and 2: `weak_mn9`, `loom_gf_spikes` and the step-1 check `quiet_net_hz`. The
gate is red at `PARAMS`. Against gain 0.49 under the same ramped loom, which passes the twelve
step-1 checks on 3 seeds and fails only the two new ones (MN9 0 Hz at 20 Hz sugar, GF 22-24
spikes), the fit traded a step-1 check for a partial dose response. GF went from 22-24 spikes to
3-4, still above the fly's one.

Nulls at `PARAMS`, one null instance per seed as in step 2. Mixed null: MN9 0 Hz under sugar on
seeds 0 and 2; seed 1 ignites (MN9 12.7 Hz under sugar, 18.2 under bitter, 15 Hz after sugar
ends); GF 0 Hz under loom on every seed; the network stays at 0.6-1.0 Hz after sugar ends. All 7
MN9 checks pass on 0 of 3 seeds, all 3 GF checks on 0 of 3. Within-type null: MN9 3.6-6.4 Hz under
sugar, GF 50-63 Hz with 7.5-9.5 spikes per loom, network 0.05-0.9 Hz after sugar. All MN9 checks
on 0 of 3, all GF checks on 0 of 3, the GF drive check alone on 3 of 3. Direct-path and
in-strength lines are unchanged from "Null".

### Held-out, each wiring at its own fit

Balanced accuracy per assay; seeds 0, 1, 2. Chance is 0.5. The screen is 99 types with 13
positive, required 10 with 7, grooming 3 outcomes with 2 positive, Ir94e 2 with 1.

| assay | real | mixed null | within-type null |
|---|---|---|---|
| screen | 0.78, 0.76, 0.78 | 0.50, 0.50, 0.50 | 0.82, 0.78, 0.79 |
| required | 0.55, 0.55, 0.64 | 0.50, 0.50, 0.50 | 0.79, 0.76, 0.83 |
| grooming | 1.00, 1.00, 1.00 | 0.50, 0.50, 0.50 | 1.00, 1.00, 1.00 |
| Ir94e | 0.50, 0.00, 0.00 | 0.50, 0.50, 0.50 | 0.50, 0.00, 0.00 |
| mean | 0.71, 0.58, 0.61 | 0.50, 0.50, 0.50 | 0.78, 0.64, 0.66 |

Verdicts. Real beats the fitted mixed null on held-out mean on 3 of 3 seeds: the claim holds
against the strength-preserving null. The fitted within-type null beats the real wiring on 3 of
3 seeds: the claim fails against it. The mixed null scores 0.5 everywhere because it never fires
MN9, aBN1 or aDN1, so every prediction is negative.

Where the real wiring misses. Screen: marge, phantom, tentacular and usnea, true positives,
never fire MN9 on any seed, so 9 of 13 positives do; Shiu distinguishes Phantom and Tentacular's basal-inhibition problem from Usnea's
neuropeptide explanation. Kitty, fudog, gnome and sullivan fire MN9 on every
seed and should not, and 9-12 of the 86 negatives fire per seed. Required: silencing a required
type leaves MN9 at or above control (ratio 0.92-1.67) for Fdg, Rattle, Usnea and Zorro on seed
0, Clavicle, Fdg, Rattle and Usnea on seed 1, Clavicle, FMIn, G2N-1, Usnea and Zorro on seed 2,
so only 2-3 of the 7 required types are found. Silencing Phantom, not required, lowers MN9 to
0.08-0.33 on seeds 0 and 1. Ir94e: at 20 Hz sugar MN9 is silent on seeds 1 and 2, so the halving
is undefined and scored as wrong; at 100 Hz sugar LB1e drives MN9 to 0, a halving the fly does
not show.

## Search and interpretation

Original ranges: gain 0.2 to 1.0 and inhibition ratio 0.25 to 4, both logarithmic.
Membrane constant 10 to 40 ms, synaptic decay 2 to 15 ms, refractory 1 to 5 ms.
Refractory input was `drop` or `accumulate`. Rest, reset, threshold, dt and delay stayed fixed.
The objective summed normalized hinge distances outside the printed intervals.

The loom changed from constant 150 Hz to a size ramp on all 311 LC4 and LPLC2 cells.
Its collision-centred readout later proved incompatible with a desired 40-degree single spike.
The seed-zero optimum failed fresh seeds. That does not prove every global LIF fails.
The within-type null's higher score does not prove individual wiring irrelevant.
Its MN9 input redistribution is a confound documented in [nulls](nulls.md).

Original `w_syn=0.275` increments a synaptic state, not membrane voltage.
For that historical linear kernel:
`h(t)=w*tau_s/(tau_m-tau_s)*(exp(-t/tau_m)-exp(-t/tau_s))`.
At Shiu's constants, unitary peak is 0.0433 mV, time to peak 9.24 ms.
Gain 0.8 gives 0.0346 mV. Neither is a directly recorded GF unitary target.
Anatomical gain 0.553 is a contact-count prior, not a measured global conductance.

Graph signs and physiology changed after these trials. Stored scores are not current-model
results without matching source, graph, rules, stimulus and observation identities.

## Shiu source-model robustness

Biological correctness counts reported for the Shiu model in Supplementary Table 11.
These are source-model outputs, not Learn2Fly runs.

| Source-model perturbation | Correct of 164 | Associated stimulus change |
|---|---:|---|
| Baseline | 150 | Sugar 100 Hz |
| Synaptic increment -30% | 139 | Sugar increased to 150 Hz |
| Synaptic increment +30% | 144 | Sugar decreased to 30 Hz |
| Inhibition -50% | 144 | No retuned sugar rate stated |
| Inhibition +50% | 146 | No retuned sugar rate stated |
| Glutamate treated as excitatory | 123 | No retuned sugar rate stated |

The gain sweeps retuned input, so they do not isolate robustness to synaptic strength.
Shiu selected 0.275 so that 100 Hz sugar produced about 80% of maximal MN9 response.
Its source-model calibration does not promise accurate absolute firing rates.
Source: [Shiu 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11446845/),
`data/shiu-2024/supp_tables.xlsx`, Supplementary Table 11.
