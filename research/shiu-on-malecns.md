# The Shiu 2024 LIF on the traced MaleCNS graph

Numbers below come from `python reflexes.py` and `python fit.py` (`lif.py` kernel,
Brian2-equivalent step and refractory semantics, dt 0.1 ms, all 25.56M edges, 3 seeds). Sections
"Gate", "Gain window" and "Null" are the one-gain model of steps 1 and 2 at gain 0.49 with
Shiu's other constants and a constant 150 Hz loom, the fixed-parameter ablation. Section "Fit"
is step 3: the gate at the step-3 `PARAMS` under the ramped loom, the fitted nulls and the
held-out scores. Section "Second fit" is step 5: the seed-averaged fit with the size and
depression rules and why its taste path is silent. "Third fit" is step 6 on the signed graph. "Encoder" is the step-1 model read under the loom encoder, and "Fourth fit" the refit under it, which pins the current `PARAMS`. The disposable probe
that preceded the kernel used looser refractory semantics and found a window near 0.55; those
numbers are superseded.

Populations: sugar LB3a-d (77), bitter LB1a-d (38), looming LC4 + LPLC2 (311), MN9 (2), Giant
Fiber DNp01 (2). Stimuli are forced Poisson spikes, targets without refractory period, as in
Shiu's PoissonInput.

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

The same checks on the two rewired nulls are in "Null" below.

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
as a prior. Shiu's 0.275 mV per synapse was itself chosen so that 100 Hz sugar gives about 80%
of maximal MN9 (`research/missing-mechanisms.md`), so neither estimate is a measurement.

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

## Fit (step 3)

`python fit.py`, 2026-09-12: optuna TPE, sampler seed 0, 300 trials per wiring, each trial
`reflexes.objective` at stimulus seed 0 over the 15 checks in `CHECKS`, six global dimensions
(`fit.SPACE`). Three wirings: real, `rewired(0)`, `rewired(0, within=type)`. Validation on
stimulus seeds 0-2. Held-out: the 114 conditions of `data/shiu-2024/heldout.parquet`, balanced
accuracy per assay. Plan: `docs/plans/2026-09-12-first-fit-heldout.md`.

### Fitted parameters

| wiring | best objective | trial | gain | inh_ratio | tau_m | tau_s | refractory | refractory_input | objective at seeds 0, 1, 2 |
|---|---|---|---|---|---|---|---|---|---|
| real | 0.000 | 12 | 0.999 | 3.77 | 15.1 | 7.3 | 4.90 | accumulate | 0.00, 2.04, 1.98 |
| mixed null | 2.000 | 0 | 0.484 | 1.82 | 28.1 | 9.1 | 2.69 | drop | 2.00, 2.36, 2.33 |
| within-type null | 0.333 | 187 | 0.644 | 3.94 | 10.1 | 7.7 | 4.24 | accumulate | 0.33, 1.60, 1.67 |

The real wiring's best trial is `reflexes.PARAMS`, verbatim. Three of its five continuous values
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
never fire MN9 on any seed, so 9 of 13 positives do; tentacular, phantom and usnea are the
three Shiu 2024 blames on its own zero basal rate. Kitty, fudog, gnome and sullivan fire MN9 on every
seed and should not, and 9-12 of the 86 negatives fire per seed. Required: silencing a required
type leaves MN9 at or above control (ratio 0.92-1.67) for Fdg, Rattle, Usnea and Zorro on seed
0, Clavicle, Fdg, Rattle and Usnea on seed 1, Clavicle, FMIn, G2N-1, Usnea and Zorro on seed 2,
so only 2-3 of the 7 required types are found. Silencing Phantom, not required, lowers MN9 to
0.08-0.33 on seeds 0 and 1. Ir94e: at 20 Hz sugar MN9 is silent on seeds 1 and 2, so the halving
is undefined and scored as wrong; at 100 Hz sugar LB1e drives MN9 to 0, a halving the fly does
not show.

### What this says

- The Shiu 2024 held-out assays are type-level by construction: activate a type, silence a
  type, read a type. `rewired(within=type)` keeps every type-to-type synapse count, so it keeps
  every path those assays test, and its extra freedom (3,092 and 291 MN9 input synapses become
  1,168 and 2,215) gave it a more even MN9 drive that scores better on the screen and on
  silencing. A within-type win is "the assays live at the type level", not "wiring does not
  matter". The wiring claim is carried by the mixed null, which fails every assay.
- One global LIF cannot meet the gate on three seeds: the seed-0 optimum is a corner of the
  space and does not transfer. `research/missing-mechanisms.md` ranks what the class lacks; the
  top two, per-synapse strength that scales with cell size and short-term depression, are
  per-neuron rules readable from the graph, not per-type parameters.
- Specificity is the weak side, not sensitivity: 9-12 of 86 negative screen types drive MN9,
  and silencing 4-5 of the 7 required types leaves MN9 at or above control. A brain at 2x
  anatomical gain finds too many paths to MN9, and the silencing assay reads that as
  redundancy.

The next fit, "Second fit" below, averaged the objective over seeds 0-2 and added the size and
depression rules as dimensions.

## Second fit (step 5)

`python fit.py`, 2026-09-12: TPE, sampler seed 0, 600 trials per wiring, a trial the mean of
`reflexes.objective` over stimulus seeds 0-2, ten dimensions (`fit.SPACE`: the six step-3
dials plus `size_power`, `release`, `tau_rec`, `modulatory`), the same three wirings.
`CHECKS` gained `loom_gf_size_deg`, the disc's angular size at GF's first spike, 25-60 degrees,
and `loom_gf_spikes` counts over the whole trial. Validation on seeds 0-5, 3-5 unseen by the
fit. Plan: `docs/plans/2026-09-12-second-fit-structural-rules.md`. Log: `data/fit-step5.log`.

### Fitted parameters

| wiring | best | trial | gain | inh_ratio | tau_m | tau_s | refractory | input | size_power | release | tau_rec | modulatory | objective at seeds 0-5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real | 2.000 | 170 | 0.247 | 1.12 | 39.2 | 2.9 | 3.91 | drop | 0.33 | 0.13 | 156 | 0.88 | 2.00, 2.00, 2.00, 2.00, 2.17, 2.00 |
| mixed null | 2.788 | 533 | 0.679 | 1.59 | 15.1 | 11.4 | 3.39 | drop | 0.09 | 0.24 | 182 | 0.45 | 2.20, 2.68, 3.49, 3.16, 2.67, 4.05 |
| within-type null | 2.000 | 72 | 0.358 | 0.35 | 39.8 | 9.8 | 3.53 | drop | 0.56 | 0.50 | 108 | 0.07 | 2.00 on all six |

No dial of the real wiring's best trial is within 2% of a bound; the within-type null has
`tau_m` at its ceiling. The real wiring's best trial is `reflexes.PARAMS`, verbatim. 62 of its
600 trials scored 6.0, a brain that never fires GF or MN9, and one overflowed.

### Gate at PARAMS, six seeds

Real wiring. The objective is 2.0 on every fit seed and on two of the three unseen ones: the
two MN9 checks under sugar, each at its full penalty of 1. GF is right. It fires first at
47-58 degrees of disc size against the fly's 40, at 2.5-3.5 spikes per loom against the fly's
one, with the network silent everywhere else.

| check | seeds 0-5 | result |
|---|---|---|
| no stimulus: network Hz, active fraction | 0, 0 | pass |
| sugar 100 Hz: MN9 Hz 250-800 | 0 on every seed | FAIL |
| sugar 100 Hz: active fraction, GF Hz | 0.000, 0 | pass |
| sugar + bitter ratio, bitter MN9 | 0, 0 | pass |
| sugar 20 Hz: MN9 Hz (> 0.5) | 0 on every seed | FAIL |
| loom ramp: GF Hz 400-550 | 16.7-20 | pass |
| loom ramp: GF spikes per cell 200-650 (0.5-3) | 2.5, 3.0, 2.5, 2.5, 3.5, 3.0 | FAIL |
| loom ramp: disc deg at GF's first spike (25-60) | 53.6, 52.9, 58.0, 52.6, 47.4, 52.5 | pass |
| loom ramp: active fraction, MN9 Hz | 0.2%, 0 | pass |
| sugar then nothing: network Hz, MN9 Hz | 0, 0 | pass |

The sugar trial's active fraction is 0.000: no neuron beyond the 77 forced GRNs spikes. The
taste path is dead, not weak. `loom_gf_spikes` at exactly 3.0 costs the objective nothing and
still fails, because a check passes strictly inside its interval.

The fitted nulls at their own fits are the same kind of brain. The mixed null fires GF late
under the loom (72-101 degrees) and GF also fires at 1.8-3.6 Hz under sugar, where the real
wiring's GF is silent; the within-type null fires GF at 31-39 degrees with 2.5-3 spikes. MN9
is silent under both. Every wiring's held-out score is 0.5 on every assay
and seed (the mixed null 0.562 on seed 5), since MN9, aBN1 and aDN1 never fire. Real beats each
null on 0 of 6 seeds; both claims fail by tie.

The nulls at `PARAMS` (`python reflexes.py`, six seeds, one null instance per seed) give the
loom reflex its first wiring-specific verdict. The mixed null never fires GF on any seed: 180
degrees, 0 spikes, the drive check on 0 of 6, where at step 1 its 42-177 residual direct
synapses under the constant 150 Hz loom cleared the floor at 34-64 Hz. The within-type null
fires GF at 52-56 degrees with 2.5-3 spikes, all four GF checks on 2 of 6 seeds, the drive on
6 of 6: type level, as the 11,224 direct synapses it keeps predict. MN9 is silent under every
wiring, so the taste path has no verdict at this `PARAMS`.

### Why the taste path died

Probes on seeds 0-2, one `measure_many` launch per seed, at the step-3 `PARAMS` (gain 0.999,
inhibition 3.77, accumulate) with one rule turned on:

| variant | mean objective | MN9 under 100 Hz sugar |
|---|---|---|
| step-3 PARAMS, rules off | 2.65 (1.55, 3.33, 3.06) | fires on every seed |
| size_power 0.25 / 0.5 / 0.75 / 1.0 | 5.87 / 9.64 / 6.87 / 2.89 | silent |
| release 0.1, tau_rec 100 | 3.90 | silent |
| release 0.2, tau_rec 500 | 10.2 | silent |
| modulatory 0 / 0.5 | 3.22 / 3.27 | silent |

Every rule can only remove drive from the taste path, and at gain 1.0 that path had no margin
(MN9 at 5-12 Hz). The size rule renormalises `gain` to a median cell of 350 input synapses;
MN9's strong cell has 3,092 and gets 0.42x at power 0.4, so the gain ceiling of 1.0, kept from
step 3, binds. Gain above the ceiling restores feeding:

| gain, size_power 0.4, other dials step-3 | MN9 100 Hz / 20 Hz sugar, seed 0 | GF spikes, first-spike deg | net Hz after sugar | mean objective |
|---|---|---|---|---|
| 1.0 | 0 / 0 | 24.5, 15.8 | 0 | 9.09 |
| 2.0 | 10.9 / 0.9 | 6.5, 15.6 | 0.002 | 3.02 |
| 2.5 | 5.5 / 4.5 | 7.5, 15.5 | 0.62 | 3.06 |
| 3.0 | 5.5 / 39 | 6.0, 15.5 | 1.96 | 7.00 |

At gain 2.0 the dose response and the quiet return hold on seed 0 and GF fires 6.5 times from
16 degrees, as at step 3. The fitted real wiring tames GF by giving it 0.067 of Shiu's per-
synapse strength, 15x less than step 3, while MN9 fed at about 0.84 of it: a 12.5x separation
between two cells whose input counts differ 5.9x (18,368 against 3,092), which a power law
would need `size_power` 1.4 to give. That is a statement about two operating points with
different time constants, inhibition and refractory rules, not a proof that the class cannot
hold both reflexes (Astra's review, `docs/handoffs/2026-09-12-step5-second-opinion-astra.md`).
What separates the two cells in the fly is the drive, not the cell: LC4 and LPLC2 encode
velocity and size and stop before collision (`research/missing-mechanisms.md` row 4, step 7),
where our ramp climbs monotonically to 150 Hz on 311 cells.

Two corrections from that review. The size rule's premise in row 1 was miscalibrated: Shiu's
`w_syn` is an increment to `g`, and its voltage peak is 0.043 mV, at GF's measured unitary
EPSP, so GF is not over-driven per synapse and small cells are under-driven
(`research/missing-mechanisms.md` "Correction to row 1"). And the gate's GF checks are
inconsistent with the target: a fly-like single spike at 40 degrees falls at 390 ms, before
the `loom_gf` window of 400-550 ms, so the fly's answer fails the drive check. The fitted GF at
47-58 degrees, 431-390 ms, sits inside the window because the objective needed it there. Both
are fixed before the next fit, with `dose_ratio`'s guard and the strict bounds (`TRAPS.md`).

Two more facts from the probes. Depression at the sensory synapse is severe under forced
100 Hz drive: `release` 0.5 with `tau_rec` 500 leaves the GRN synapses near 4% (`TRAPS.md`), so
the fit keeps `tau_rec` at 100-250 ms and `release` near 0.13, the fast, shallow corner. And
`dose_ratio` divides by `max(sugar_mn9, 1e-9)`, so a candidate whose 20 Hz trial fires MN9
while its 100 Hz trial does not scores 1e9; depression makes that inverted dose response
reachable. TPE only ranks trials, so the plateau is not caused by it, but any reported mean over
seeds that includes such a candidate is meaningless. The guard is a step-10 fix.

### What this says

- The rules do what the literature says they do: with them, GF fires two to three times at
  the fly's angular threshold on six seeds, which no step-3 candidate achieved. The size rule
  alone accounts for that. Ablation at `PARAMS` on six seeds (`fit.print_ablation`):
  `size_power` back to 0 turns `loom_gf_size_deg` red, `release` back to 0 and `modulatory`
  back to 1 change no check. At this `PARAMS` depression and the modulatory scale are "not
  needed"; the fit left them at 0.13 with a 156 ms recovery and 0.88 because nothing in the
  gate moved with them.
- The taste path needs per-synapse strength above Shiu's at the cells that carry it, and
  the fit space cannot give it once `gain` is normalised at a median cell. Next, in order:
  the gate's GF window, ratio guard and strict bounds fixed and the studies renamed; a wider
  `gain` range as a cheap diagnostic that separates a range problem from a mechanism problem,
  with the step-3 model and the rules-off submodels enqueued as explicit trials; then the loom
  encoder of step 7, calibrated from upstream recordings rather than from GF's wanted answer;
  a background rest rate after that, entering through threshold, not the forced `Stimulus`.
- Held-out at 0.5 for every wiring carries no verdict. The step-3 result, real over the
  mixed null on 3 of 3, stands as the wiring claim for now. `PARAMS` is the record of this
  protocol's optimum, not an accepted model: a silent taste path costs two units and passes
  every specificity check for free.
- "Ablation changes no check" means no detected contribution at this operating point, not
  that depression is unnecessary in a brain whose taste path works.

## Third fit (step 6)

`python fit.py`, 2026-09-12, on the graph signed by `neurons.nt` (1,381 no-call neurons signed
from FlyWire, `research/ignition-and-taste-path.md`) under the corrected gate: `loom_gf` gone,
inclusive bounds, Hz margins for the two ratios. Same protocol as step 5 with `gain` in
0.2-2.0 and two warm starts per study, Shiu's constants at gain 0.8 and the step-3 model.
Plan: `docs/plans/2026-09-12-transmitter-sign-and-gate-corrections.md`. Log: `data/fit-step6.log`.

### Fitted parameters

| wiring | best | trial | gain | inh_ratio | tau_m | tau_s | refractory | input | size_power | release | tau_rec | modulatory | objective at seeds 0-5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real | 2.000 | 8 | 1.32 | 0.33 | 35.1 | 3.2 | 4.91 | accumulate | 0.60 | 0.67 | 112 | 0.28 | 2.00 on all six |
| mixed null | 1.878 | 157 | 1.53 | 1.91 | 20.4 | 12.8 | 4.52 | drop | 0.01 | 0.86 | 147 | 0.50 | 2.28, 1.73, 1.63, 3.01, 5.83, 3.57 |
| within-type null | 2.000 | 13 | 0.63 | 3.54 | 29.3 | 7.5 | 3.43 | accumulate | 0.66 | 0.26 | 637 | 0.43 | 2.00 on all six |

The step-3 warm start scored 3.4. The Shiu-at-0.8 warm start is a failed trial: its bitter trials overflowed the width-32 event slice, so the fit never saw it (TRAPS.md).
The real wiring's best is `reflexes.PARAMS`. Its dials sit inside their ranges; the mixed null
has `size_power` at its floor.

### Gate at PARAMS, six seeds

Real wiring: GF right and the taste path silent, as at step 5, now with GF at 39-60 degrees and
1.5-2.5 spikes per loom on every seed, both inside the fly's window, and 0.1% of neurons active
under sugar. `release` 0.67 with `tau_rec` 112 ms leaves the GRN synapses near 12%, and
`size_power` 0.6 takes the rest. The objective is exactly 2.0 on all six seeds: the two MN9
checks at full penalty, everything else green.

The within-type null is the same brain at 28-44 degrees. The mixed null found a compromise at
1.88: MN9 at 0.9-2.7 Hz under sugar, GF firing under sugar, margins negative on half the
seeds, GF at 22-105 degrees, 4-5% of neurons active. Held-out: real and within-type at chance
(0.50 and 0.56, the within-type null gets grooming), the mixed null 0.48-0.67 because its MN9
fires a little. Real beats the mixed null on 1 of 6 seeds (1 of 3 unseen) and the within-type
null on 0 of 6: both claims fail.

Ablation at `PARAMS`: `size_power` to 0 turns both GF checks and the dose margin red; `release`
to 0 turns both GF checks red; `modulatory` to 1 changes nothing. At this optimum the rules are
GF's, not the taste path's.

### What this says

- The sign fix and the gate corrections did what they were meant to: the signed graph stays
  under every cap at gain 1.0, the step-1 model passes every non-GF check over gain 0.7-1.0
  (`research/ignition-and-taste-path.md` "The gain window, re-measured"), and a fly-like GF
  now passes the GF checks.
- The fit still converges to a GF-only brain, with gain free to 2.0 and the taste path known
  to work at gain 0.8. The reason is the objective's shape under the current loom: GF at 60
  spikes costs up to 3, a silent taste path costs 2, and no candidate satisfies both while
  LC4 and LPLC2 ramp monotonically to 150 Hz on 311 cells. `TRAPS.md`.
- Nothing is refit until the loom encoder is in. With the encoder, the step-1 model at Shiu's
  constants is the first candidate to read the gate at, and the fit's job becomes what the
  rules buy on top of it, not how to tame GF.

## Encoder (step 11, first half)

`python reflexes.py --gain G`, 2026-09-13, before any fit: Shiu's constants and one gain, six
seeds, real wiring and both nulls, under the loom encoder of `encoders.py` and the gate it
changed (`docs/plans/2026-09-13-loom-encoder.md`). The loom is an r/v 40 ms disc from 5 to 90
degrees over 876 ms from 200 ms, held for 200 ms after. LC4 fires with angular velocity, LPLC2
with a Gaussian in log size, both 19 ms late and zero once the disc is static, on the right
cells recruited by receptive field: 4.0 effective LC4 cells at a 3.5 Hz peak and 3.2 effective
LPLC2 cells at 15.9 Hz, amplitudes pinned so the direct drive into the right GF at gain 1 peaks
at 2.47 mV for LPLC2 and 0.59 mV for LC4 (`python encoders.py`). The read below predates the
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
after sugar ends, the bistable band of `research/ignition-and-taste-path.md`, now from 0.9.
The relays fire with MN9 at 0.8: Clavicle, G2N-1 and Zorro at 76 Hz, Usnea and Phantom at 132.

The GF never spikes under the loom at any gain, on any seed, and the loom trial's active
fraction is 0.000: the recruited cells make no downstream spike. That is the fly's answer in
tethered recordings, where most looms stay under threshold, and the drive is 2.2 to 2.7 mV
against the 7 mV from rest to threshold. The GF the contralateral eye's cells would reach is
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

### What this says

- The encoder does what row 4 of `research/missing-mechanisms.md` asked: with LC4 and LPLC2
  rates read from the recordings and the drive ending with expansion, the GF is a cell at rest
  that a 2 to 3 mV pulse reaches, not a cell pinned to its refractory ceiling, and the fit no
  longer has to silence the taste path to tame it.
- The gate is a taste gate now. Every red cell in the table above is `weak_mn9` or
  `quiet_net_hz`; the loom checks pass at every gain. The taste path has a one-gain window
  between "no dose response" and "ignition after sugar ends", which is what the rules of steps
  5 and 6 were meant to widen.
- The step-1 model at 0.8 is the first candidate green on six seeds. `PARAMS` is that until
  the fit below reports what the rules buy over it.

## Fourth fit (step 11, first half)

`python fit.py`, 2026-09-13, under the loom encoder and the gate of "Encoder": the same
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
the null's synapse is not larger, only broader, and an amplitude floor would not separate the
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

### Second opinion

Astra (OpenAI gpt-6-astra) reviewed this section read-only on 2026-09-13:
`docs/handoffs/2026-09-13-loom-encoder-second-opinion-astra.md`, briefing
`docs/handoffs/2026-09-13-loom-encoder-second-opinion.md`. Four corrections are recorded
above and in `TRAPS.md`: the Moreno-Sanchez EPSP range is model-derived, and the null's
unitary peak sits inside it; the tie is a fact about the objective, since every passing
interval scores zero, not about the wiring; `direct_drive_mv` truncated the convolution at the
last stimulus sample and omitted the synaptic delay, which clipped the LC4 peak by 0.9%, fixed
and the LC4 amplitude re-pinned; `rf_sd` is the radial RMS, `sqrt(2)` times a per-axis sigma, so the
recruitment Gaussian is broader than moment matching. Three of Astra's directions are the
next step: the GF component waveforms at frozen Shiu constants as the first recording target,
with a second loom speed held out; an OFF-edge overlap rule for LC4 recruitment, which needs a
column-to-angle registration the wiring does not carry; and a finer gain sweep with fresh
seeds to measure the window instead of sampling it.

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

For step 8: per-type parameters are enough for the loom reflex. For the feeding reflex the
hemispheric asymmetry of MN9's input is part of the mechanism, so a per-type model must keep
per-cell wiring, which it does since wiring stays fixed, and a per-type parameterisation
starts from 2-6 Hz where the fly's wiring gives 5-14 Hz.

