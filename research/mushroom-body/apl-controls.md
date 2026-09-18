# APL controls and unresolved mechanisms

Reference for current step 1 and the subsequent representation experiment.
Historical model results are separated from untested candidates.

## Step 1: graded APL and the loading control

`python -m learn2fly.mushroom_body.kenyon --apl-only`, also with `--circuit` and `--compartments`, seed 0.
The logs are `data/kenyon-step1-full.log`, `data/kenyon-step1-circuit.log`, and
`data/kenyon-step1-compartments.log`. Every condition prints its model identity. All runs
are uncensored. Light adds conductance at 0 mV reversal, and APL emits no forced spikes.

Inada's methods specify 80 Hz amber light but do not calibrate opsin conductance or duty
cycle. Fig 5B's amber bar spans 1 s. These runs use that duration with effective sustained
conductances of 1, 4, 16, and 64 nS. They do not
map nS onto the paper's optical intensities. The saturation column reads 64 nS. Both drug
conditions use 4 nS. Each KC's response subtracts its own preceding 100 ms baseline.

The model retains native KC operating points. Inada held cells near -60 mV with injected
current, uncorrected for junction potential. Baseline subtraction does not match that
holding current or equalize inhibitory driving force. Class-wise differences therefore
cannot be assigned to transmission alone. The existing PTX arm keeps 0.428571 of every
GABA weight. With no KC GABA-B route in force, this is a phenomenological blocker arm,
not selective removal of GABA-A transmission.

| Preparation | Saturation, mV | a'/b' | a/b | g | PTX share | PTX plus CGP share |
|---|---:|---:|---:|---:|---:|---:|
| Recorded | -10 | Equal across classes | Equal | Equal | 0.61 +- 0.05 | 0.26 +- 0.05 |
| Full brain | -12.420 | -17.850 | -7.634 | -11.776 | 0.919 | 0.010 |
| Bounded circuit | -6.705 | -7.474 | -6.569 | -6.073 | 1.346 | -0.006 |
| APL compartments | -13.978 | -18.723 | -10.738 | -12.473 | 0.991 | -0.003 |

The direct assay now stimulates a graded cell. Its drug rows still fail. A PTX response
larger than the intact response on the bounded circuit reads the changed network state and
pre-light baseline as well as receptor blockade. It cannot be interpreted as a receptor
fraction. No resistance, transmission, or slow-inhibition constant was refitted.

### Loading and overlap, six seeds

`python data/record_step1.py`, `data/record-step1.log`, seeds 0 to 5, the same five odours and
2 s KC count window as 10a. The scripts and logs are local derived artifacts in `data/`.
The whole-cell control changes APL from 120 to 15 MOhm at the same membrane constant.
That matches the aggregate leak conductance and capacitance of eight 120 MOhm nodes.

| APL preparation | Recruitment range across odours and seeds | Similar KC r, mean +- SD | Similar KC z | Dissimilar KC r | Dissimilar KC z |
|---|---:|---:|---:|---:|---:|
| Whole, 120 MOhm | 0 to 0.049% | Undefined on silent trials | Undefined | Undefined | Undefined |
| Whole, 15 MOhm | 2.19 to 6.08% | 0.843 +- 0.026 | 1.236 +- 0.091 | 0.525 +- 0.019 | 0.584 +- 0.026 |
| Eight nodes per APL, 120 MOhm each | 2.83 to 7.54% | 0.860 +- 0.023 | 1.297 +- 0.088 | 0.561 +- 0.019 | 0.634 +- 0.028 |

Both loading-matched preparations recruit inside Turner's 1 to 11% bar. Their odour rows
are close, but not identical. Recruitment does not establish a need for locality. Both
similar-pair correlations remain well above Chen's z 0.52, or r 0.48.

| Prescribed input representation | Similar pair r | Dissimilar pair r |
|---|---:|---:|
| ORN rates, one entry per DoOR glomerulus | 0.689 | 0.656 |
| PN rates, one entry per driven PN in the bounded circuit | 0.958 | 0.573 |

The PN row is the actual prescribed input-rate vector, not measured PN spike-count
correlation. The ORN and PN rows have different population weights and coverage. KC count
correlations sit below the prescribed PN-rate correlation. Finite spike sampling also
contributes, so that decrease alone does not establish circuit decorrelation. Neither APL
preparation reaches Chen's comparison value. Step 6 tests per-claw drive before judging locality.

## Assay implementation

`kenyon.responses` submits one probed batch through `parallel.run_many`.
`calibration_table` reports the resolved family rules. `predictions` reduces traces to figure observables.
`print_table` compares those results with `data/inada-2017/kenyon.parquet` and its original role labels.

| Assay | Model protocol and observation |
|---|---|
| Fig 1D and S1G | `GLOMERULI`: DM6_adPN, VM2_adPN, DL5_adPN, VA2_adPN. `PN_HZ`: 50, 100, 150 Hz for `LIGHT_MS=300` ms. Read peak KC depolarization. |
| Fig 1G | Two glomeruli alone and together. Read KCs receiving both and regress the combined response against the sum. |
| Fig 3 | `SIDE=R` Mz19 PNs at `MZ19_HZ=200` for `MZ19_MS=500`. Read connected and unconnected cells during and after stimulation. |
| Fig 4C | `SPIKES`: 3, 6, 9, 12, 15 over `STEP_MS=500`. The circuit uses one KC per run. Read offset `OFFSET_MS=500` later. |
| Fig 5C to 5D | `APL_LIGHT_MS=1000`, separate from the current-step duration. `APL_NS`: 1, 4, 16, 64 nS. The saturation uses 64 and drug rows use 4. |
| Probes | `PROBES=20` per class, `T0=200` ms. Actual probe identities travel with responses as `which`. |
| Graded light | `Stimulus.conductance_ns` adds conductance at `E_E=0`. Voltage controls graded release. No forced APL spike or reset. |
| Graded output | Once per delay block, the event factor is `(v-v_rest)+/V_GRADED`. `V_GRADED` is an effective scale. |

The earlier architecture text's `APL_HZ` description was a forced-spike assay, not the current conductance assay.
Optogenetic central cells and sensory boundary terminals have different semantics.
Central stimulation must retain native threshold firing. Graded light must retain the absence of spikes.
Every acute intervention retains the reference cell's intrinsic leak and identity.

## Representation experiment

Step 6 ran this design. Its holding conditions, observation models, odour bank, reuse,
reliability and overlap live in [odour representation](odour-representation.md). The
predictions it entered on: recruitment within 6 +/- 5%, similar r moving from about 0.85
toward 0.48, dissimilar r near 0.4, on six stimulus seeds. Six stimulus seeds do not
represent six animals. The APL assignments the design asked for stay below.

## Strength, locality, and persistence

| Candidate or control | Named observation | Interpretation limit |
|---|---|---|
| Strength | Vary APL resistance and `V_GRADED`, retaining the loading-matched whole-cell control | A global rescue identifies effective inhibition, not spatial computation. |
| Locality | Compare whole cell and nodes at matched loading on unconnected KCs and feedback after one KC fires | A node partition can erase within-calyx locations even when the lobes are separated. |
| Persistence | Put the KC row of `GABA_B_ROUTES` in force and read early inhibition, decay, and late offset | A 500 ms offset cannot distinguish weak inhibition from fast decay by itself. |
| Coupling | Add axial coupling only if matched loading leaves a locality-specific residual | An exponential attenuation length is not an electrical conductance. |
| Combined mechanisms | Read early response, decay, and offset with locality and slow inhibition together | Known coexisting mechanisms need not rescue every row individually. |

Step 6's assignments, over its 25-odour bank at the loading control
([odour representation](odour-representation.md), `data/kenyon-step6-bank.log`). "Similar z" is
the Turner-binary axis; the reference arm reads 4.22% recruited and z 0.916.

- **Strength.** `V_GRADED` moves recruitment and overlap together and cannot separate them: 5
  gives 1.1% recruited and similar z 0.814, 20 gives 8.9% and 1.095. Reaching Chen's 0.52 by
  strength alone would leave recruitment far below Turner's bar. A global rescue identifies
  effective inhibition, not spatial computation. At the reference cell `V_GRADED` is not a
  strength knob: doubling it deepens Fig 5D, which reads the reversal's distance from a
  baseline that tonic APL output sets ([KC reversal](kc-reversal.md)).
- **Locality at matched loading.** Sixteen nodes at 120 MOhm each recruit 5.21% and read
  similar z 0.982. Locality does not lower the overlap at matched loading; it slightly raises
  it. The recruitment agreement between the two preparations is reproduced and, as recorded
  above, does not establish a need for locality.
- **Persistence.** The KC row of `GABA_B_ROUTES` in force lowers similar z to 0.859 at matched
  recruitment, 4.15%, and is the only arm that lowers the overlap without moving recruitment.
  Its Inada rows, read at the 120 MOhm reference cell with the route still in force, fail the
  offset bound outright: Fig 4C reads -0.000, -0.002 and -0.001 mV per KC spike for a'/b', a/b
  and g against the recorded -1.1, -0.2 and -0.1, and every unconnected KC is inhibited against
  Fig 3D and 3E's half. Slow inhibition raises the summation slope from 0.612 to 0.667 and
  leaves Fig 5D at -22.9 mV. It does not supply Inada's post-spike offset.
- **Unresolved.** The Fig 5C PTX and PTX-plus-CGP shares fail in every arm and at every
  inhibitory reversal: a receptor-selectivity question the transmitter-wide blocker cannot answer.

Assign each Inada failure to a strength, locality, or persistence constraint, or record the unresolved alternatives.
A passive network of identical 20 ms APL nodes supplies no intrinsic 500 ms memory.
Circuit recurrence could prolong activity, but that is a separate hypothesis.
[Amin 2020](https://elifesciences.org/articles/56954) measures localized activity and inhibition.
The study's attenuation is undetectable across roughly 250 to 300 um.
The earlier design recorded approximate space constants of 50 um in calyx and horizontal lobe and 25 um in vertical lobe.
It proposed `exp(-d/50 um)` coupling. That expression remains an attenuation hypothesis, not a pinned axial conductance.
APL axial coupling and intercellular gap junctions may share numerical machinery but require different biological parameters.

## Receptor and holding controls

Inada's KCs were held near -60 mV, without junction correction.
Native baseline subtraction does not reproduce that current injection or equalize inhibitory driving force between classes.
With `E_I=-60`, a pure GABA-A conductance cannot hyperpolarize a cell held at -60 by 10 mV.
At a -52 mV baseline, its limiting hyperpolarization is 8 mV.
The KC reversal and slow components therefore remain explicit open measurements.

The old PTX arm retained 0.428571 of every GABA weight.
It was a phenomenological blocker, not selective deletion of GABA-A.
The earlier receptor design used 0.35/0.74, about 0.47, as the slow share of identified KC inhibition.
`build_receptors.increment_share` then converted the voltage contribution into an increment under a 500 ms train.
That yielded an approximately 0.0006 slow increment share.
The later light-duration correction to 1,000 ms means the old pin must be rechecked against its exact protocol.
The PTX-plus-CGP remainder of roughly 0.26 is not evidence that the known GABA channels retain that fraction.
Network state, baseline, and other routes can contribute. No KC GABA-B row was in force in step 1.

## Sleep and homeostasis candidates

Chen 2026 reports nonspiking APL, about 120 MOhm, and an SK-mediated afterhyperpolarization after a 1 nA step.
Sleep loss increases and prolongs this response. NS8593 blocks it. KC intrinsic properties were unchanged in that comparison.
The unrun design adds a potassium conductance driven by APL depolarization.
Its amplitude and 70-to-30% decay are to be read from Fig 4C to 4E for normal and sleep-deprived animals.
The proposed `AHP` table and intervention are not implemented results.
The prediction is reduced inhibition and increased KC recruitment and similar-odor overlap under sleep-loss constants,
using Fig 2D's ratio without changing KC constants. The Inada controls precede this intervention.
[Chen 2026](https://eprints.whiterose.ac.uk/id/eprint/239294/1/1-s2.0-S0960982226002058-main.pdf)

Prolonged APL overactivation and loss of APL inhibition do not produce symmetric compensation.
The former can recruit compensation while the latter shows little.
Any later homeostasis model must predict the time course and this asymmetry, not restore every perturbation by definition.
[Apostolopoulou and Lin 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7368247/)

The anatomical and assay results remain in [physiology](physiology.md), [model history](model-history.md), and [circuit history](circuit.md).
Plasticity-specific KC receptor effects are described in [learning mechanisms](../learning/mechanisms.md).
