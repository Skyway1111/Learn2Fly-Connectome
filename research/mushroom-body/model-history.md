# Kenyon benchmark model history

Historical model results, 2026-09-13 to 2026-09-14.
The original predictions, numerical rows, and failed interpretations are retained for reproducibility.
The early APL assays forced spikes into a graded cell. Their saturation and drug results are superseded by [graded controls](apl-controls.md).
The original "withheld" label describes the initial split. Once these figures guided mechanism selection, they became development evidence.
Measured targets and recording conditions are in [physiology](physiology.md).

## Prediction and score

`python -u kenyon.py` at `PARAMS`, the step-8 fit's best trial, seed 0, `data/kenyon.log`; the
withheld figures' predictions were computed in one run with their targets, so the table is a
score, and the targets' script `build_kenyon.py` enters the repository in the commit after
this one. Twenty probed KCs per class per condition; no run was censored.

| observable | class | predicted | recorded | n |
|---|---|---|---|---|
| single glomerulus peak, mV (Fig 1D, S1G, calibration) | all | 8.0 | up to 15 | 9 |
| summation slope (Fig 1G) | all | 0.847 | 0.85 | 24 |
| summation slope | a/b, a'/b', g | 0.80, 0.92, 0.88 | 0.89, 0.75, 0.86 | 4, 5, 15 |
| offset per KC spike, mV (Fig 4C) | a/b, a'/b', g | -0.000, -0.005, 0.000 | -0.2, -1.1, -0.1 | 15, 19, 19 |
| unconnected KCs inhibited under Mz19 (Fig 3D, 3E) | all | 0% | about 50% | 19 |
| APL saturation, mV (Fig 5D) | all, by class | -0.44; -0.40, -0.44, -0.48 | -10, equal across classes | 22 |
| APL share under picrotoxin (Fig 5C) | all | 0.39 | 0.61 +- 0.05 | 10 |
| APL share under picrotoxin plus CGP | all | -0.09 | 0.26 +- 0.05 | 10 |

Fig 3 in full: connected KCs depolarise 2.5 to 3.1 mV during the Mz19 train with 0 to 0.05
spikes each and 0.03 to 0.18 mV of offset after it; unconnected KCs move under 0.06 mV.

The summation slope is 0.847 against 0.85, with each class within 0.17 of its recording.
The class ordering differs: a'/b' is highest in this model and lowest in the recording.
One glomerulus at 150 Hz produces 6 to 8 mV versus a recorded maximum of 15.
The original analysis estimated a twofold deficit in `G_SYN*gain*R_KC` under a linear approximation.
That estimate did not isolate holding potential, intrinsic resistance, and synaptic conductance.

The KC-to-APL-to-KC outputs are roughly 20 to 100 times below their comparison values.
The old forced APL drive was 400 Hz. It produced 0.44 mV hyperpolarization versus about 10 mV.
The input-count rule assigned APL `0.075*(16000/117013)**0.93`, about 12 MOhm.
The original estimate attributed about 14 mV of APL drive at `V_GRADED=10` to population input.
Changing resistance or the graded scale were candidate explanations for the low output.
The drug experiment had no GABA-B state in force and retained 0.43 of every GABA weight under PTX.
Its 0.39 response fraction versus 0.61 measured did not isolate a receptor-specific mechanism.

## After 9a

Step 9a's two data fixes, committed before this rerun (the 9a design recorded below):
the resistance rule is `R = R_X_N / N` with every recorded family at its recording, `lif.R_IN`
now one KC row at 10 GOhm and APL at 120 MOhm, and `R_X_N` the geometric mean of R x N over
the 12 rows, 4,294.6 GOhm.synapse, RMS log10 error 0.313, all calibration
(`physiology.print_resistance`); and the KC-to-KC fast excitation is zero through
`lif.ROUTES`, 642,933 edges and 1.15M synapses, with the graph and `in_synapses` untouched.
What the rule changes: a KC from 2.2 GOhm to 10, APL from 12 MOhm to 120, a DM6 PN from 0.44
GOhm to 1.8, and the median cell from 2.6 to 12.3.
The linear resistance ratio is about 4.7. The forced ORN drive is unchanged.

Predictions, written before any rerun. The gain grid for `reflexes.py --gain --no-null
--seeds 3` is fixed here: 0.002, 0.005, 0.007, 0.01, 0.014, 0.02.

- **Ignition.** The wall moves from gain 0.05 to about 0.01, the excitability ratio: quiet at
  0.002 and 0.005 (unforced network under 0.5 Hz, PN under 5 Hz), the antennal lobe saturated
  at 0.007 (PN and LN above 25 Hz, network under 1 Hz), the brain ignited at 0.01 (network above
  1 Hz) and censored at 0.014 and 0.02. The first family is ALPN and ALLN, as in
  the [gain-wall experiment](../olfaction/gain-wall-experiments.md), since the KC-to-KC zero does not touch the antennal lobe.
- **At `PARAMS` (gain 0.049) every Kenyon run is censored**, the brain past its cap from the
  baseline on. The benchmark is therefore also rerun at gain 0.005, the largest quiet gain on
  the grid, and each row below carries its prediction there. The scaling is linear in gain
  times R_KC where APL is forced (0.005 / 0.049 x 10 / 2.2 = 0.464) and gains a further
  10x on the KC-to-APL leg where a KC's spike drives APL (APL's own resistance, 12 to 120 MOhm).

| row | 8d at PARAMS | predicted at gain 0.005 | why |
|---|---|---|---|
| single-glomerulus peak, mV | 8.0 | 3.7 | linear in gain x R_KC |
| summation slope, all | 0.847 | 0.85 to 0.95 | a lower load, so nearer linear |
| offset per KC spike, mV, a/b, a'/b', g | -0.000, -0.005, 0.000 | -0.00, -0.02, -0.00 | 0.464 x 10, still near zero |
| unconnected KCs inhibited | 0% | 0% | APL's effect stays under 1 mV |
| APL saturation, mV, all | -0.44 | -0.20, equal across classes | APL forced, so 0.464 |
| APL share under PTX | 0.39 | 0.43 plus noise | no GABA-B yet, the blocked fraction |
| APL share under PTX plus CGP | -0.09 | 0 plus noise | |
| KC rest rate, Hz (new row) | 31.5 on the ignited seed | 0.00 at 0.005, above 1 at 0.01 | the KC loop is cut, PNs rest |
| calibration R_in, GOhm | 2.19, 1.74, 1.57 | 10, 10, 10 | the recording |

The KC-to-KC zero changes no Fig 1 or Fig 3 row on its own: at this load a probed KC's
depolarisation comes from its PNs, and the offset row's forced KCs do not excite the
probed cell through the loop, which was already near zero. If the calyx figures (Fig 1D,
1G) move the wrong way, the calyx split of KC-to-KC edges waits on the synapse-point file.

### Results, 9a

`python -m learn2fly.mushroom_body.kenyon` and `python -m learn2fly.mushroom_body.kenyon --gain 0.005`, seed 0, `data/kenyon-9a.log` and
`data/kenyon-9a-gain0.005.log`; `python -m learn2fly.validation.reflexes --gain g --no-null --seeds 3` over the
grid, `data/reflexes-9a-gain*.log`; the KC rest rate and the first spikers from a probe on the
rest trial at seed 0. Read on 2026-09-13 after the prediction above was committed (`2f57d87`).

| row | predicted at gain 0.005 | rerun at 0.005 | error |
|---|---|---|---|
| every run at `PARAMS` censored | yes | 27 of 27 censored | none |
| single-glomerulus peak, mV | 3.7 | 5.1 | +38% |
| summation slope, all | 0.85 to 0.95 | 0.880 (a/b 0.83, a'/b' 0.93, g 0.89) | inside |
| offset per KC spike, mV | -0.00, -0.02, -0.00 | -0.000, -0.000, -0.000 | inside |
| unconnected KCs inhibited | 0% | 0% | none |
| APL saturation, mV, all | -0.20, equal across classes | -0.28; a/b -0.19, a'/b' -0.32, g -0.33 | +40%, a/b half the others |
| APL share under PTX | 0.43 | 0.438 | none |
| APL share under PTX plus CGP | 0 | -0.000 | none |
| KC rest rate, Hz | 0.00 at 0.005, above 1 at 0.01 | 0.000 at 0.005, 0.007, 0.01 | wrong at 0.01: the brain is quiet there |
| calibration R_in, GOhm | 10 per class | 10 per class | none |

| gain | predicted | gate at Shiu's constants, 3 seeds | PN, LN rest Hz | first 2,000 unforced spikers at rest |
|---|---|---|---|---|
| 0.002 | quiet | quiet, MN9 0, relays 20 Hz | 0.00, 0.00 | olfactory 1,806, gustatory 133, ALLN 38 |
| 0.005 | quiet | quiet (net 0.001 Hz), MN9 0, relays 63 Hz | 0.10, 0.36 | olfactory, gustatory, ALLN 38 |
| 0.007 | antennal lobe saturated | quiet (net 0.003), MN9 0, relays 79 Hz | 0.25, 0.60 | olfactory, gustatory, ALLN 57 |
| 0.01 | ignited | quiet (net 0.006), MN9 0, relays 96 Hz | 0.64, 0.85 | olfactory, gustatory, ALLN 89, ALPN 54 |
| 0.014 | censored | censored at rest | | olfactory 1,082, ALPN 314, cb_intrinsic 303, ALLN 193 |
| 0.02 | censored | censored at rest | | |

The scaling predictions for Kenyon responses were within 40%. The instability threshold moved from 0.05 to 0.01-0.014.
The predicted isolated antennal-lobe saturation did not occur before broader ignition.
Under the old 8d kernel, ORNs with 49 GOhm resistance also fired on central input: 15.9 Hz versus 10.7 forced.
After the terminal correction, PN rates were 0.1 to 0.6 Hz and LN rates 0.4 to 0.9 through gain 0.01.
The recording comparisons were PN 1 to 5 and LN 2.3 to 4.6 Hz.
At gain 0.014, PNs, central-brain intrinsic neurons, and LNs exceeded the cap together.
Taste relays fired at 63 to 96 Hz from gain 0.005 under sugar, but MN9 remained silent at every tested quiet gain.
No tested gain in this experiment jointly passed rest and feeding.
The KC-to-KC zero changed no measured Kenyon row in this assay, so the calyx split was deferred.
The 5.1 versus 15 mV single-glomerulus result and 0.28 versus 10 mV APL result motivated receptor-specific tests.
They did not uniquely identify synaptic gain as the cause.

## At the frozen model: the prediction before the rerun

`reflexes.PARAMS` is the class defaults at gain 0.0565 (15a's phase B), 11.3 times 9a's quiet
gain 0.005 on the same resistances, and the eLN limbs are zero through `ROUTES` since 9f, so
the brain rests. Committed before `python -m learn2fly.mushroom_body.kenyon` runs on it:

- Every run completes: the brain at this gain rests at 0.003 Hz and the Kenyon stimuli are
  local drives.
- The rows that scale with gain times the KC's resistance move by 11.3 from 9a's reads: the
  APL saturation from -0.28 to about -3 mV against the recorded -10, the class order kept
  (a/b half the others); the single-glomerulus peak from 5.1 mV to above the a/b threshold
  32 mV above rest, so the probed KCs spike under one glomerulus at 150 Hz and the Fig 1D
  row reads as a spike count, not a peak; the summation slope stays near 0.85 for the
  probes that stay subthreshold and falls where they cross.
- The named failure shrinks from 20 to 100 times to about three on the APL rows: the
  offset per KC spike stays near 0 (a whole-cell APL at 120 MOhm moves under 0.1 mV on
  one spike), no unconnected KC is inhibited under Mz19, and the drug shares read the
  blocked fractions plus noise (0.43 and 0), since no GABA-B row is in force.
- The calibration rows are unchanged: R_in 10 GOhm per class, the thresholds and the held
  rates from `FAMILIES`.

The proposed compartment experiment targeted the predicted factor of three on Fig 5D,
the Fig 4C feedback offset, and Fig 3D's unconnected cells.
The original claim that a whole-cell APL could not produce those rows at any gain was not established by this scan.

### Results at the frozen model

`python -m learn2fly.mushroom_body.kenyon`, seed 0, `data/kenyon-15a-B.log`, no run censored.

| row | predicted | read | recorded |
|---|---|---|---|
| APL saturation, mV, all | about -3 | -10.7 | -10 |
| APL saturation by class, a'/b', a/b, g | a/b half the others | -15.7, -6.2, -10.3 | equal across classes |
| single-glomerulus peak, mV | above the a/b threshold | 28.9 (the max; means 5 to 12) | 15 |
| summation slope, all | near 0.85, lower where probes cross | 0.645 (a/b 0.59, a'/b' 0.81, g 0.63) | 0.85 |
| offset per KC spike, mV, a/b, a'/b', g | near 0 | -0.016, -0.038, -0.004 | -0.2, -1.1, -0.1 |
| unconnected KCs inhibited | 0% | 0% | about 50% |
| APL share under PTX | 0.43 plus noise | 0.645 | 0.61 |
| APL share under PTX plus CGP | 0 | -0.007 | 0.26 |

The old forced-spike APL saturation was 3.4 times the linear prediction and near the recorded magnitude.
The model's factor `(v-rest)+/V_GRADED` and conductance loading make that gain relation nonlinear.
The result did not validate graded light stimulation.
Remaining mismatches were a'/b' saturation about 2.5 times a/b, offsets 5 to 30 times too small,
no inhibited unconnected KCs, and the missing KC GABA-B route.
The maximum single-glomerulus response was about twice the target while summation fell below it.
KC threshold crossings under the 150 Hz stimulus were a candidate contributor.
The next recorded experiment was the bounded circuit in 10a.


## Limits carried forward

The step-8 Fig 4C assay stimulated 20 KCs per class together, rather than one KC.
Early nonzero-seed observations reconstructed probe IDs at seed zero while responses used the supplied seed.
The later observation table carries the actual `which` indices, and the bounded circuit uses one KC per run.
A single late offset cannot distinguish weak inhibition from inhibition that has already decayed.
Inada's holding potential, the KC's own baseline, and inhibitory reversal must be compared in one preparation.
The forced-spike saturation agreement at the frozen model did not validate native graded feedback.
The circuit and compartment tests that follow are in [circuit history](circuit.md).
