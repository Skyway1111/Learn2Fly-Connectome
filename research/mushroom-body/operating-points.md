# Operating points

Step 20 implements [the operating-point plan](../../docs/plans/2026-09-19-operating-points.md).
Step 14 is the reproduced reference. DPM's sourced GABA override is adopted; the other replacements remain explicit candidates.
The instruments are `mushroom_body.setpoint` and `learning.baseline`; evidence is archived in [operating-points-20](../assets/bundles/operating-points-20.json).

## Source corrections and interpretation

| Quantity | Evidence | Treatment |
|---|---|---|
| KC tuning width | Turner 2008, main PDF pp 4–5: 6 ± 12% of tested odours per KC | Per-cell solve target. The held-out bank retains the trial criterion and its separate recruitment target |
| KC recording hold | Inada 2017, STAR Methods pp 13–14: injected hyperpolarizing current | A recording intervention on the probed cells alone |
| Native α′/β′ frame | Chen rest/reset −42 mV, Inada threshold −44 mV, all uncorrected | Initialize from Chen's complete frame. The mixed start produces 1,253,731 spikes in one diagnostic trial versus 13,368 after replacing only α′/β′ thresholds with Chen's. A 192-trial solve censors at the mixed start |
| PN normalization | Olsen 2010, Eq 2 and 6, Modeling | Sum Hallem's 24 receptor channels, m 10.63 and denominator 190. The four glomerulus fits are checks, not calibration data |
| DPM transmitter | [Haynes 2015](https://elifesciences.org/articles/03868) | GABA sign override. Serotonin remains unmodelled |
| MBON14 spontaneous rate | Hafez 2023, Results and Fig 1E, local `data/papers/hafez-2023/main.txt` | 12.1 Hz was recorded ex vivo, not in vivo |
| DAN variability | Hige 2015 Fig S2A, ten pre-pulse rasters | No baseline events are visible. Zero mean makes the empirical Fano factor undefined |
| MBON11 baseline | Hige Fig 1D and 1H, four pre-odour raster windows, five trials each | Zero events under the recording hold cannot identify a positive native rate |
| Native DAN and MBON activity | [Huang 2024, Fig 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC11525173/?pdf=1), [author traces](https://zenodo.org/records/10998457) | Five PPL1 and six MBON types, 20 flies each. Axonal DAN and dendritic MBON voltage imaging at 1 kHz while flies can walk |
| Dissimilar KC correlation | [Campbell 2013, Fig 4C](https://pmc.ncbi.nlm.nih.gov/articles/PMC3685844/?pdf=1) | The means 0.15 and 0.11 concern pentyl acetate versus ethyl lactate and butyl acetate versus ethyl lactate, n 24. They are not an interval bounding every dissimilar pair |

Campbell's one-second pulses use 1:100 air dilution; GCaMP3 reads average 0.5–4.5 s after onset.
Without a calibrated GCaMP3 operator, the model's 0–4.5 s spike proxies remain unscored:
PA–BA r 0.30697, PA–EL 0.01716, BA–EL 0.27995, versus calcium means 0.70, 0.15, 0.11.
DoOR measures 65, 41, and 25 receptors; BA was in KC calibration. Evidence: PMC source
`data/papers/campbell-2013/main.html`, `data/baseline-20-campbell.parquet` and its vectors.
`build_hige.baseline_rasters` saves five zero-event windows, with no dark source pixels, in `data/hige-2015/baseline.parquet`.

[DoOR 2.0, pp 6–7](https://d-nb.info/1112944508/34) distinguishes whole-OSN assays from
individual receptors in empty-neuron preparations. Thus ac3B and Or35a are not interchangeable aliases.
Local drive takes the largest measured channel, using SFR only when all mapped channels are missing.
Four calibration odours have measured ac3B zero beside missing Or35a's 1.93827 Hz SFR; no bank odour changes under receptor-first imputation.
The lateral term separately uses Hallem/Olsen's 24-channel proxy with channel-specific SFR, not the sum of local glomerular inputs.
Unadopted whole-OSN substitution changes 24/96 ensemble sums and 3/25 bank sums: A +5.59%, lure +3.19%.
Local inputs stay fixed in this sensitivity, `data/operating-20-door-observation.log` and its PN vectors. Adoption would require recalibration.

`build_huang` reads 1,520 five-second trials; every detected MATLAB spike index maps to a fluorescence maximum.
Fano uses repeated trials within each fly; intervals bootstrap 20 flies, not pooled counts.
Burst ratio counts spikes within 20 ms of their predecessor, divided by all spikes.
MBON11 Fano is 0.82 at 100 ms and 0.92 at one second, versus 3.94 between five-second trials;
PPL101 gives 1.19, 0.93, 2.79. MBON18 burst ratio is 0.407 versus Poisson expectation 0.192.
These do not identify a unique boundary mechanism. Recording-relative changes within five seconds
leave physiological state, illumination, acquisition, and detection unresolved without continuous records.

Huang's PPL101 mean is 20.09 Hz, versus Vrontou's 0.888657 Hz patched-soma baseline.
MBON11 averages 37.16625 Hz and MBON14 15.47375 Hz. Vrontou also recorded in vivo,
but patched somata in immobilized flies. The discrepancy is retained as a preparation limit,
not attributed to a proven cause. Hafez's ex vivo MBON14 rate remains a separate observation.

The native boundary fits Huang's rates and burst fractions. The initial grid brackets lambda
at 0.1, 0.3, 1, 3, 10, and 100 times each target rate. The five-second Fano fit is rejected:
PPL101 matches mean rate and Fano at 19.205 Hz and 2.815 but predicts a burst fraction of
0.733, against 0.298 with a 95% interval of 0.251 to 0.348. PPL103 gives 0.733 against
0.215. Large independent quanta confuse slower variability with short bursts.
The burst-constrained candidate uses new validation seeds. Five-second and within-trial
Fano factors remain separate predictions, and neither identifies an upstream source.
Unrecorded DAN types retain the Vrontou rate transfer and prefer lambda at 10 times that
rate. The nearest rate-matching grid point can replace it. Both choices are assumptions.
`baseline --source patch` retains the earlier calibration alternative.

## Implementation constraints

The KC solve uses 96 distinct DoOR keys with at least 20 observations. Bank components and
the SFR row are excluded before the seed-7 draw. The eight-pass limit misses the target.
The extended solve runs 32 passes to separate slow convergence from bounded cells.
Class means cannot terminate the solve because they can conceal persistent hub cells.
The report prints residual per-cell error as well as class means.
An odour-only fit cannot identify 310 KCs with no stimulated uniglomerular PN contacts,
97 alpha/beta, 13 alpha-prime/beta-prime, and 200 gamma cells. Every one is silent across
the ensemble. Their native settings remain unchanged. Class means report both the
identified cells and the full population. A resumed pass verifies the frozen solution
after this scope correction. The all-cell attempt remains in `data/operating/20-all-kc-attempt`.
Offsets start at Chen's thresholds and remain expressed relative to Inada's means.
The controller's lower bound also keeps threshold 0.1 mV above reset, valid in both precisions.
Scaling retains Chen's native thresholds. Inada's thresholds remain held-out measurements.

Only step-20 threshold tables inherit their reference graph's key. The earlier olfactory
controller retains independent fits for rewired nulls. Recording holds travel with each
simulation job. They alter leak without changing the frozen thresholds.

The normalized plastic factor is `1 + sum(share * (w / w_star - 1))`. Unlabelled contacts
retain factor 1. The normalizer is a fixed parameter, not an additional learned state.
The membrane boundary adds one Poisson source per target and preserves intrinsic anatomy.
Signed coordinate brackets permit inhibition when the circuit exceeds its target without
added excitation. The sign is conditional on the circuit, not an identified upstream source.
Inhibitory residuals use the GABA route; their picrotoxin sensitivity is an explicit assumption.
Coupled boundary weights use coordinate brackets with other inputs fixed. DANs can share
a bracket step because their modulatory output has no fast membrane effect. A mixed
lambda choice is refitted before validation on seeds 1000 onward, separate from calibration.
Unresolved fitting misses do not establish that Poisson input is impossible.

## Measurements

| Plan row | Evidence | State |
|---|---|---|
| 1, graph | `data/build-graph-20.log` | 165,122 neurons, 25,563,197 edges, 124,025,046 contacts, 23,720 hex assignments, 95,929 receptive fields |
| 2–3, front end | `data/setpoint-20-front.log` | PN cosine 0.52828 to 0.50321. Glomeruli saturated for half the bank fall from 14 to 1. Candidate similar-pair PN r is 0.98078 including imputed channels, 0.97253 over 22 measured glomeruli |
| 4, APL | `data/operating/20-apl.json`, `data/setpoint-20-verdict.log` | Calyx contacts per KC: α/β 5.25856, α′/β′ 5.46906, γ 10.96594. Native-frame E_I −70.01406 mV gives −10.17265 mV before the KC solve. The final offset-class arm gives −9.91711 mV. Both match Fig 5D within 2.5% |
| 5–7, KC solve and held-out recordings | `data/setpoint-20-converged.log`, `data/setpoint-20-eligible.log`, `data/setpoint-20-verdict.log` | All four class means hold after 32 passes and one eligibility verification. Every arm misses Fig 2C and S1G. Full measurements below |
| 8–9, boundary and modulation | `data/baseline-20-boundary-final.parquet`, `data/baseline-20-final-modulation.parquet` | At final E 27.5, all 11 recorded means meet 5%, and 28 of 33 means including transferred targets meet 5%. Seven of 11 burst intervals hold. All 27 DAN types rise under light and fall under inhibition on both routes |
| 10–11, effective level and exact rest | `data/baseline-20-level-recovered-gpu.log`, `data/baseline-20-final.log` | E 27.5 gives 246.173 pC against 244.808 pC, within 0.56%. Mean identified fixed point 3.310992751, map residual 1.95e-14, no clipping |
| 12, launch and light calibration | `data/baseline-20-online-launch-modulation.log`, `data/operating/20-ns.json`, `data/teaching-20-launch.log` | First-pulse calibrations hold. The native device path passes both routes; excitatory 10 ms teaching/dose gap 0.00118 misses 0.001. Inhibitory mean delivery 16.54 misses 16 ± 0.5. Reference teaching holds 10 ms/device; 50 ms misses dose and spike bounds |
| 13, stages and stream | `data/baseline-20-stream*.log`, `data/baseline-20-stream.parquet` | All six arms complete. Reference clamp matches teacher-14 exactly. Middle clamp reproduces sparing 0.853 and novel lures 0.139. Both native arms fail the benchmark's acquisition and discrimination criteria |
| 14, physiology and heldout | [Combined scorecards](../validation/status.md#latest-combined-physiology-record) | Reference and 13A rows hold the historical columns. Native propagation BA falls 0.723→0.699, rho 0.529→0.497, and censored drug pairs rise 6→13. Native gate failures fall 17→14; six-seed held-out BA is 0.54781 versus reference ≈0.527. Recording ceilings differ historically |
| 15–16, attribution, budgets and verification | `data/baseline-20-code-attribution.parquet`, `data/baseline-20-stream-budget.parquet`, `data/tests-operating-20-complete.log` | Six-stage codes, comparators and stream budgets complete. The rule retains 113,856 allocated values, 8,620 independent adaptive values, 2,930,692 bytes per brain. All 476 tests pass under the 8 GiB job cap |

The initial mixed-frame APL run, `data/setpoint-20-apl.log`, misses Fig 5D by more than 95%.
Its reset-above-threshold condition invalidates that initialization, as the source table explains.

| Frozen arm | Eligible per-cell MAE | Bank recruitment | KCs answering at least 10 odours | Hub share of MBON05 input | Dissimilar population r | S1G peak, mV |
|---|---|---|---|---|---|---|
| Offset, uniform | 0.01042 | 11.075% | 1.0835% | 0.4051% | 0.85775 | 45.14 |
| Offset, class | 0.01035 | 8.754% | 1.5267% | 0.0193% | 0.77530 | 46.61 |
| Scaling, uniform | 0.00572 | 11.159% | 1.0342% | 0.4850% | 0.26066 | 52.03 |
| Scaling, class | 0.00605 | 8.626% | 1.1574% | 0.0028% | 0.56972 | 52.02 |

The class targets restore the recruitment order. Uniform arms exceed the 11% bank ceiling.
All S1G peaks exceed 15 mV. Removing hub cells does not imply separated population codes.
Offset-class remains the declared stream candidate. Its threshold discrepancy and the native
scaling arm's Inada misses prevent either from being called a validated excitability mechanism.

| Cumulative stage | A called KCs | Lure share of MBON05 inputs | B share of MBON11 inputs | Shen sparing | Shen novel lures |
|---|---:|---:|---:|---:|---:|
| Pins | 16.72% | 0.825 | 0.614 | 0.357 | 1.722 |
| Front end | 11.67% | 0.811 | 0.496 | 0.515 | 1.628 |
| APL split | 41.62% | 0.891 | 0.741 | 0.295 | 1.815 |
| KC set point | 8.45% | 0.738 | 0.222 | 0.818 | 1.704 |
| Boundary | 9.21% | 0.778 | 0.213 | 0.796 | 1.678 |
| Effective level and rest | 9.11% | 0.755 | 0.241 | 0.811 | 1.539 |

These comparator point estimates use each stage's frozen codes, not fitted stream outcomes.
The final allocated-budget store gives sparing 0.523 and novel lures 0.908; at the independent
state budget, 0.481 and 0.574. Per-individual tables retain the uncertainty needed for comparisons.

The middle-stage reproduction uses the reviewer's exact 4,061 offsets, imported by body ID
as `data/operating/20-reviewer.parquet`. The saved `homeo.py` and `net.py` identify an Inada
frame, uniform target, 20 mV update step, and a separately solved Hige level. The candidate
uses its own native-frame fit. Reproduction does not borrow the reviewer's cached code object.
The middle-stage clamp attempts to reproduce the reviewer. Its light arm extends that experiment with
step 14's light conductance and is not covered by the reviewer's targets.
Final odour codes use the same APL-to-MBON factor 0.5 as the learning trials. Historical
reference codes retain their original factor. Result-stage silent probes remove KC tonic
drive while retaining native boundary activity. Reference silent probes remove KC and DAN tonics.
Candidate run-in, rest, silent probes, and inter-trial gaps keep plasticity online at the
trial's launch resolution. Coarse replay freezes efficacy during the neural simulation and
omits evolving MBON-to-DAN feedback. Historical protocols retain their coarse background
segments. The conditional fixed-raster rest assay remains separate and intentionally frozen.

One seeded brain acquires A appetitively, then repeats 600 s of rest from one learned snapshot.
Against 2 ms, device recovery charge changes 0.0291% at MBON11, but the largest strength gap
is 0.06589 and the 99th percentile is 0.009822. Individual trajectories are not identical.
MBON11 rests at 37.8608 Hz at 2 ms, 37.0150 at 10 ms, 37.9675 on device, and 36.8467 coarse.
Its recovery read gives 18, 17, 18, and 18 spikes respectively. MBON05 gives seven throughout.
`data/operating-20-rest-feedback.log` and the saved strengths quantify this single-history numerical limit.
If device convergence fails, both stream consumers use the declared 2 ms host reference.
The 10 ms arm is not an assumed fallback. `data/operating-20-fallback.log` drives both consumers
and verifies caller settings are restored. The current native light metadata selects the GPU.

| Stream arm, 12 seeded individuals | Acquisition | A minus lure | Sparing | Load retention | Novel lures |
|---|---:|---:|---:|---:|---:|
| Reference clamp | 0.608 | 0.099 | 0.082 | 1.109 | 0.544 |
| Reference light | 0.615 | 0.085 | 0.012 | 1.214 | 0.433 |
| Middle clamp | 0.447 | 0.158 | 0.853 | 1.293 | 0.139 |
| Middle light | 0.477 | 0.206 | 0.799 | 1.333 | 0.140 |
| Native clamp | 0.035 | −0.198 | unreliable | 0.471 | 0.706 |
| Native light | 0.060 | −0.196 | unreliable | 0.477 | 0.680 |

All 19 metrics and intervals are in the combined stream table. Native acquisition intervals
span zero: clamp [−0.083, 0.148], light [−0.040, 0.164]. Sparing ratios 5.620 and 2.308 therefore
do not establish retention. Clamp A already reads 0.0388 above its frozen twin before reward.
The same-state reward-versus-zero-light control reproduces the original native-light prefix's readouts exactly.
Reward changes A-cued MBON05 log strength by −0.05152 [−0.05432, −0.04865], A's readout by
+0.09310 [0.02566, 0.15961], and the lure's by +0.25383 [0.14443, 0.36117]. The paired A-minus-lure
effect is −0.16073 [−0.27463, −0.03803] on the original sequential reads. A real write and a positive
reward effect coexist with poor specificity; the live-minus-frozen metric also includes ongoing plasticity.
Reward suppresses the lure's MBON05 response by 1.50 more evoked spikes [0.50, 2.58] than A's; raw counts give 1.25 [0.08, 2.33].
The charge contrast spans zero; the excess precedes baseline correction and score normalization (`data/operating-20-readout.log`).
Evidence: `data/operating-20-acquisition*.log` and saved per-individual frames and strengths.
Clamp punishment delivers 17.729 spikes per PPL101 cell per pulse; its aggregate 16.13 hides that excess.
Actual stream budget: 168 punishment episodes including twins, 144 in completed arms and 24
in an interrupted middle attempt. Memory preflights and the interrupted native naive cohort deliver none.

The whole-brain scorecard transfers frozen parameters under historical physiology inputs, without
learning-protocol KC tonic. It does not validate preservation of the bounded circuit's native operating point.
A five-second, one-seed control gives MBON11/14/12 rates 19.6/0/9.3 Hz with the boundary.
Adding KC tonic 0.1 Hz gives 37.2/15.4/10.5 Hz; MBON12 still misses its 21.54 Hz target.
Zero-boundary controls and all 33 target types are in `data/baseline-20-embedding.parquet`.
This identifies context dependence, not which exterior afferents account for the fitted residual.

The circuit has 33 boundary types and 356 source nodes. The ten-second, six-seed modulation
assay at E 27.5 and APL 0.5 lowers PPL101 from 19.84 to 5.90 Hz under inhibitory conductance.
MBON05's inhibitory route lowers PAM07 by 0.09167 Hz and PAM08 by 0.02567 Hz. Weak targets miss the route sign.
Recalibrated inhibitory-route light is 0.23894 nS for PAM08, 0.28601 for PAM07, and 3.50829
for PPL101. The three first-pulse targets hold; mean train delivery retains its small miss.

The scalar rest averages identifiable per-edge fixed points by synapse count. A finite-raster
fixed point does not establish stationarity under new activity. Gamma1 spans 1.977–4.160 and
peduncle 2.662–4.043. The 309 undosed labelled strengths per seed retain their initial values.
Uniform initialization and normalization at 3.31099 are conventions. After 3,600 s the three
starts remain at unweighted means 2.36598, 3.56623, and 5.16656. Uniform 3.31099 would drift
to 3.29057 on that raster. The weighted map time constant is 10,041.64 s.
Some full-hour contractions underflow in float64. Their unresolved clocks are below five
seconds, bounding the weighted time constant's resulting underestimate by five seconds.
The clearance control finds no mean overload: maximum measured influx is 1.41910 pulse
units/s against capacity 1.52084. The most active PPL101 cell fires 22.71 Hz.
`data/operating-20-clearance.log` records the per-cell rates and exact clearance replay.

The natural step-14 stream keeps MBON05 E_I at the network's -60 mV. The -109.35253 mV
value belongs to `teaching.reversal` under the recording pipette. The three pipette-derived
values are explicit sensitivity arms, not native defaults.
Bank-mean evoked spikes per MBON05 cell are 5.857 in the native arm and 2.520 with KCs held at −58 mV.
MBON05 E_I −150.7/−109.35/−47.74 mV gives 1.223/2.383/7.307 spikes; `data/baseline-20-sensitivity.parquet` retains every MBON.

At E 32 and APL 0.5, the sequential fit gives MBON11 56.63 Hz, MBON14 41.58, and PPL104
27.63, against 37.17, 15.47, and 9.76. Removing MBON sources lowers the first two to 3.68
and 11.13. `baseline-20-boundary-floor.parquet` retains the E 1, 8, 16, and 32 controls.
The joint solver alternates boundary and Hige fits. Loading rejects mismatched strengths.
Its excitatory-only E 32 arm gives Hige charge 243.15 pC and ten recorded rates, but zero-source
MBON12 remains at 30.31 Hz against 21.54. Its afferents include 1,797 GABA and 2,185 signed
glutamate contacts. CRE055 and CRE054 supply 796 and 379 GABA contacts through the silent
exterior. The signed residual tests missing inhibition without inventing their firing rates.
`data/operating/20-excitatory-joint-attempt` retains that arm. In the final signed candidate,
removing MBON12's own source raises its rate from 21.03 to 25.04 Hz. Independent-seed
validation and neighbor-aware controls are in `baseline-20-boundary-final.parquet`.
Hige returns the boundary's E 27.5. Transferred targets PAM09, PAM11, PPL107, PPL108, and
PPL202 miss 5%. Modulation illuminates DANs alone. Earlier mixed interventions remain archived.

| Final burst miss | Simulated | Recorded interval |
|---|---:|---|
| MBON12 | 0.41168 | 0.34144–0.40534 |
| MBON13 | 0.31044 | 0.21479–0.30248 |
| MBON17 | 0.34601 | 0.17760–0.22091 |
| PPL103 | 0.16681 | 0.19167–0.23317 |

These are misses of this fitted candidate, not proofs that no independent-input fit exists.
The boundary uses the simulator's Bernoulli approximation at 0.1 ms. MBON17's 959.11 Hz
source has probability 0.0959 per step, so its discretization is material to interpretation.
On independent seeds 9000–9095, MBON17's intact burst fraction is 0.33852 at 13.83 Hz.
Removing its added source leaves 0.33020 at 10.27 Hz. Removing anatomical afferents and
matching its mean with the same 959.11 Hz source gives 0.00433 at 13.69 Hz.
Thus incoming network activity dominates this candidate's burst excess. The control identifies
neither the responsible source cells nor a uniquely correct upstream mechanism.
Evidence: `data/baseline-20-mbon17-control.parquet`, `data/operating_20_controls.py`.

## Open experiments

Continuous voltage records with acquisition timing are needed to distinguish physiological
state changes from recording-relative variability. The point-neuron arms miss Inada under
his hold. Same-cell measurements of native rest, threshold, and somatic attenuation would
constrain that transfer without combining incompatible preparation values.
