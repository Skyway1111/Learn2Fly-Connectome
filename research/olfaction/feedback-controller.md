# Threshold-distance controller experiments, steps 9c and 9d

Reference to the named historical models. Simulation outputs remain as run.
[Interpretation and unresolved tests](methods-and-candidates.md).

## The perturbation, its direction committed before the run

Apostolopoulou and Lin 2020: Kenyon cells compensate for APL over-activation and little for
APL loss. The rule here is symmetric. APL forced at 100 Hz through the mixture for six
iterations drives the KC rate under its 0.1 Hz target, the controller lowers the KC distance
and the rate climbs back toward target; on release the KCs overshoot and the distance is
raised again. APL silenced (`connectome.silenced`) lifts the KC rate above target and the
controller raises the distance, the same compensation in the other direction. Prediction: the
KC rate at the sixth iteration lies closer to target than at the first under both arms, so the
model reproduces the fly's over-activation arm and fails the fly's asymmetry, compensating for
the loss the fly does not. The score is the KC rate's distance from target at the sixth
iteration over its distance at the first, per arm; the fly's pattern would be a ratio well
under 1 for over-activation and near 1 for silencing.

## Controller output at the physiological gain

`python -m learn2fly.olfaction.operating --controller --seeds 6`, `data/operating-9c-controller.log`. From the
static distances at gain 0.1767 every trial of the mixture is censored at iteration 0, so
every neuron reads the 100 Hz cap and every distance is multiplied by 5 to 8 and clipped at
the 80 mV bound; at iteration 1 the brain is silent, every rate 0, and every distance comes
down by the same factor 0.23 to 18.7 mV (PN 16.3, ring 15.7, KC 65, DN 80); at iteration 2 the
brain is censored again. Six iterations alternate exactly (largest steps 2.08, 1.63, 1.52,
1.63, 1.52, 1.63). The record is uniform across cells at those iterations: at this gain a uniform distance either ignites
the brain or leaves it silent, and a censored trial reads every neuron alike, so the
controller carries no per-neuron information across an iteration and cannot separate the
families. This is the named failure 9d asks for.

## 9d: the fit over the rule's constants, reduced to the fixed gain grid

The original 9d proposal searched `ETA`, bounds, `PRE_HALF` and gain.
`PRE_HALF` was inactive because no slow route had been retained.
A full optimization with 25 controller iterations per candidate would take hours for a handful of trials.
The first implemented comparison therefore used `python -m learn2fly.olfaction.operating --grid --seeds 6` on six fixed gains.
Runs ended at convergence or the `CYCLE` alternation condition.
The intended follow-up was caching each converged point and checking the gate on three seeds.
The expected failures were the physiological gain and its half; a quarter gain tested the partially active lobe.
The initial suggestion that `ETA` could not affect the cycle was contradicted by the partial states below.

## 9d, first pass: the grid at ETA 0.5 cycles at every gain it reached

`python -m learn2fly.olfaction.operating --grid --seeds 6`, `data/operating-9d-grid.log`. At 1/32 of the
physiological gain (0.0055) the brain is silent at the static point, so every distance falls by
the factor 0.23 in one step and the brain ignites at the next iteration; the run alternated
and was called a cycle after 8 iterations, at 1/16 and 1/8 after 4. The run was stopped there:
the two top gains censor at the static point itself (the static read), so the same alternation
follows. The step size contributes to the observed cycle. From a silent read the multiplicative step at
`ETA` 0.5 takes a 20 mV distance to 4.6 mV in one iteration, across the ignition boundary, and
from a censored read back to the 80 mV bound. At 1/8 the second iteration was the state the
controller needs, partially active and uncensored (PN 30 Hz, LN 55, the rest silent), and the
next step left it. So the dial the plan lists first, `ETA`, is the one to move, and the sentence
above saying `ETA` cannot break the cycle was wrong for the gains where a partially active
state exists.

Second pass, `python -m learn2fly.olfaction.operating --grid --seeds 6 --eta 0.1`,
`data/operating-9d-grid-eta0.1.log`: from a silent read a distance falls by 0.75 per iteration
and from a censored read rises by 1.39, so the approach to the boundary is gradual and the
first active iteration lands in the partial regime, where the read differs between neurons.
Whether the controller then converges at any grid gain, and what MN9 does under sugar at that
fixed point, is the second pass's question; `ETA` 0.25 follows if 0.1 converges too slowly.

## 9d, second pass: no convergence observed at ETA 0.1

`data/operating-9d-grid-eta0.1.log`, 1,975 s. Every grid gain ends in the cycle, after 12, 12,
16, 10, 19 and 9 iterations from the lowest gain up. The smaller step changes the amplitude,
not the alternation: on a silent iteration every unrecorded neuron reads 0 and steps down by
0.75, on the next the brain is partly or wholly censored (7 to 24 of the 24 trials) and every
neuron reads 30 to 100 Hz and steps up by 1.3 to 1.4, and the two states alternate to the
budget. At an eighth of the physiological gain the second iteration held the antennal lobe near
its rates (PN 5.5 Hz, LN 13) with the rest of the brain silent, the one informative state seen
in either pass, and the bulk's next step down ignited the brain.

| gain | fraction | ETA 0.5 | ETA 0.1 |
|---|---|---|---|
| 0.0055 | 1/32 | cycle after 8 | cycle after 12 |
| 0.0110 | 1/16 | cycle after 4 | cycle after 12 |
| 0.0221 | 1/8 | cycle after 4 | cycle after 16 |
| 0.0442 | 1/4 | not run (censored at the static point) | cycle after 10 |
| 0.0883 | 1/2 | not run (censored at the static point) | cycle after 19 |
| 0.1767 | 1 | cycle after 6 (`--controller`) | cycle after 9 |

## Step-9 outcomes and unresolved causes

Neither tested step size reached the required resting rates with MN9 above 5 Hz under sugar.
No accepted point was available for the perturbation, regulated nulls or withheld checks.
`reflexes.PARAMS` retained the step-8 parameters at this historical stage.
The controller assigned about 158,000 unrecorded neurons the 3.45 Hz target and used a 100 Hz censor substitution.
Those choices prevented a clean test of physiological target feasibility.
The absence of intrinsic noise, adaptation and autonomous spiking was proposed as an explanation,
but these runs did not identify their absence as the cause or prove that no graded state exists.
The recorded-families-only probe below tested one narrower alternative.
Electrical routes, APL compartments, local graded activity and intrinsic dynamics remained candidates.
Later instrument and eLN-route tests changed the operating regime without adding those intrinsic mechanisms.

## A probe after the plan: the recorded families alone, the bulk held

`data/probe_bulk_zero.py`, `data/operating-9d-probe-bulk0.log` (`ETA` 0.1) and
`-eta0.5.log`: the controller at an eighth of the physiological gain with the 157,541
unrecorded neurons' target at 0, so that only the 7,581 neurons of the recorded families move
and the bulk keeps its static 20 mV, an attempt to regulate the antennal lobe on its own. No
trial is censored, and the lobe alternates on its own: at `ETA` 0.5 between PN 1.2 to 1.6 Hz
and 123 to 160 on alternate iterations; at `ETA` 0.1 between PN 0.1 to 2 Hz with LN 0.5 and PN
53 to 78 with LN 97 to 98, the one transit through PN 3.7 and LN 10 at the second iteration
leaving on the next step, a 2% change of the PN distance and 11% of the LN's. The lobe's rest
under the fast conductance is a step function of the LN threshold: silent on one side, 75 to
100 Hz on the other, and the recorded 4.6 and 3.45 Hz on neither. This is 9b's verdict with
the threshold as the lever in place of the gain, and localizes the observed alternation to this lobe configuration. It does not establish a missing class-wide state or exclude another route configuration.

## The closing gates

`python -m pytest tests`: 45 passed in 606 s (`data/tests-9-final.log`), Brian2 and f64 GPU
parity with the slow route, the per-neuron operating point, the baseline rule and the per-run
trial start. `python -m learn2fly.validation.reflexes` at `PARAMS`: red on three checks on six seeds, MN9 under
sugar at 100 and 20 Hz and the loom drive, the unforced network at 0.19 Hz and the antennal
lobe's LNs at 52 Hz at rest (`data/reflexes-9c.log`, 200 s). `python -m learn2fly.vision.graded` under the kept
input counts: the medulla-on polarity agreement 0.782 against the wiring's 0.717, unchanged
from step 8 (`data/graded-9.log`, 1,361 s). `python -m learn2fly.vision.encoders`, `build_receptors.py`,
`build_odour.py` and `build_bhandawat.py` exit zero.
