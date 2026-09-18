# Historical fits with structural rules

These current-based experiments use former `size_power` and `modulatory` parameters.
Current code no longer exposes those dimensions.
Settings are retained to interpret `data/fit-step5.log` and `data/fit-step6.log`.

## Size, depression and modulation fit

`python -m learn2fly.validation.fit`, 2026-09-12: TPE, sampler seed 0, 600 trials per wiring, a trial the mean of
`reflexes.objective` over stimulus seeds 0-2, ten dimensions (`fit.SPACE`: the six step-3
dials plus `size_power`, `release`, `tau_rec`, `modulatory`), the same three wirings.
`CHECKS` gained `loom_gf_size_deg`, the disc's angular size at GF's first spike, 25-60 degrees,
and `loom_gf_spikes` counts over the whole trial. Validation on seeds 0-5, 3-5 unseen by the
fit. Log: `data/fit-step5.log`.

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

The nulls at `PARAMS` (`python -m learn2fly.validation.reflexes`, six seeds, one null instance per seed) give the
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
hold both reflexes under the matched-condition comparison.
What separates the two cells in the fly is the drive, not the cell: LC4 and LPLC2 encode
velocity and size and stop before collision (`research/olfaction/methods-and-candidates.md` row 4, step 7),
where our ramp climbs monotonically to 150 Hz on 311 cells.

Two corrections from that review. The size rule's premise in row 1 was miscalibrated: Shiu's
`w_syn` is an increment to `g`, and its voltage peak is 0.043 mV, near a published compartment-model GF unitary
EPSP. The former fivefold mismatch did not follow from the state-increment value
(`research/olfaction/methods-and-candidates.md` "Correction to row 1"). And the gate's GF checks are
inconsistent with the target: a fly-like single spike at 40 degrees falls at 390 ms, before
the `loom_gf` window of 400-550 ms, so the fly's answer fails the drive check. The old window favoured later GF timing. Step 6 corrected the drive window,
ratio guard and strict interval bounds.

Two more facts from the probes. Depression at the sensory synapse is severe under forced
100 Hz drive: `release` 0.5 with `tau_rec` 500 leaves the GRN synapses near 4% (`TRAPS.md`), so
the fit keeps `tau_rec` at 100-250 ms and `release` near 0.13, the fast, shallow corner. And
`dose_ratio` divides by `max(sugar_mn9, 1e-9)`, so a candidate whose 20 Hz trial fires MN9
while its 100 Hz trial does not scores 1e9; depression makes that inverted dose response
reachable. Penalties are summed and averaged before TPE ranks candidates, so an extreme ratio changes
candidate ranking. The corrected gate uses rate inequalities and a working positive control.

### Ablation at that optimum

Restoring `size_power=0` turned the first-spike-angle check red.
Restoring `release=0` or `modulatory=1` changed no check.
This means no detected contribution at this operating point, not that depression is
unnecessary in a functioning taste circuit.

## Signed graph and corrected gate

`python -m learn2fly.validation.fit`, 2026-09-12, on the graph signed by `neurons.nt` (1,381 no-call neurons signed
from FlyWire, `research/validation/taste-path.md`) under the corrected gate: `loom_gf` gone,
inclusive bounds, Hz margins for the two ratios. Same protocol as step 5 with `gain` in
0.2-2.0 and two warm starts per study, Shiu's constants at gain 0.8 and the step-3 model.
Log: `data/fit-step6.log`.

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

The sign correction widened feeding regimes, but the best scored candidate remained GF-only.
Its objective charged two units for absent feeding, while excessive GF output could cost more.
This explains a search preference without proving biological incompatibility.
The Shiu-at-0.8 warm start hit an event limit and never received its actual objective.
The [loom fit](loom-fit.md) corrects that input and event capacity.

## Protocol corrections from independent review

Exponent 1.42 follows from `log(0.84/0.067)/log(18368/3092)` under the assumed strengths.
Those strengths came from different operating points. They are not necessary biological
strengths and prove no impossibility. [Relay probes](taste-path.md) locate an earlier bottleneck.

Undefined ratios are not zero suppression. Inclusive tolerances now align objective zero
with interval acceptance. A best objective remains distinct from working positive controls.
Seeds 0 to 2 trained these fits. Seeds 3 to 5 were initially unseen, then became development
evidence when their failures guided choices. Each fitted null used one graph realization.

Partner count and concentration `sum(w_ij^2)/sum(w_ij)^2` were proposed diagnostics, not
adopted dimensions. Out-degree has no established excitability justification.
Static per-edge clipping does not reproduce dendritic saturation from coactive inputs.

## Original rule ranges and state

The added ranges were `size_power` 0 to 1, `release` 0 to 0.9,
`tau_rec` 100 to 2000 ms logarithmically, and `modulatory` 0 to 1.
Size scaling used `(350/input_synapses)^size_power` and one for cells without inputs.
Resources began at one, recovered each step and travelled with spikes at emission.
The modulatory multiplier applied to 541 dopamine, octopamine and serotonin cells under
the then-current labels. It was a static multiplier, not the later unused state `m`.
The studies were named `<wiring> step5`, with TPE seed zero and 600 trials each.
The original win criterion was real above each fitted null on at least four of six seeds.
