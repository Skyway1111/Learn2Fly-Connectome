# The timing rule, fit on Handler's rasters and measured on the frozen circuit

The constants here are step 2's. [Bounded rule](bounded-rule.md) records step 3's refit and resting measurements.
Step 2's record: the rule `plasticity.py` runs on the session's spike record, its constants
with their sources, the one shot, the development and held-out split, every measured block
of `python -m learn2fly.learning.learning`, and what missed. Evidence: `data/learning-fit.log` (the fit),
`data/learning-step2.log` (the report, six seeds), `data/handler-2019/handler.parquet` with
its overlays (`python -m learn2fly.build.build_handler`), `data/tests-step2-learning.log`. The circuit and
its readout are the [circuit baseline](circuit-baseline.md); the biology is in
[mechanisms](mechanisms.md).

## The rule

The rule is presynaptic and local. It reads KC and DAN spike times and the clock, nothing
else: no trial label, no interval sign, no postsynaptic variable. Every trace is a linear
filter driven by spike impulses, so between events it has a closed form and a launch
boundary cannot be seen (`Rule.observe` advances every trace to the launch's end,
`Rule.apply` moves the efficacy, the next launch reads it).

| State | Per | Dynamics |
|---|---|---|
| `k` | KC | +1 per KC spike, decays with `tau_k` |
| `D` | KC and compartment | +dose per DAN spike of a cell tiling the compartment on the KC's side, decays with `tau_d` |
| `G`, `I` | KC and compartment | the two-stage cascade `G' = (D - G) / tau_i`, `I' = (G - I) / tau_i`: IP3 |
| `u` | plastic edge | the log efficacy; the kernels read `exp(u)` on the edge's float32 weight |

Two drives accrue between applications. Depression is the coincidence integral
`Acc += int k D dt`, the calcium-sensitive cyclase. Potentiation is `Pot += I` at each KC
spike: IP3 must be present when the calcium rises, so the dopamine must precede the cue. An
edge's update sums over the compartments its synapses sit in, weighted by their synapse share
from the synapse file (`conditioning.Circuit.plastic`), and `u += eta_e Pot - eta_a Acc`. Two
observables sit beside the drives and feed nothing: cAMP `A' = -A / tau_a + k D + beta D`,
whose second term is the DAN-alone cAMP, and ER release `E`, fed by the `Pot` increments and
decaying with `tau_e`. The receptor arms delete a branch and nothing else: DopR1 sets `eta_a`
to 0 and `A`'s inputs to 0; DopR2 and the Gq inhibitor switch `G` and `I` off, so `Pot` and
`E` stay 0.

A DAN doses the compartments its type tiles (`build_mb_synapses.COMPARTMENT_DANS`: gamma1 to
gamma5 in the gamma lobe, `pedc` in the peduncle, alpha1 to alpha3 in the alpha lobe) on the
side of its KC targets, their majority soma side. The frozen dose is uniform, `1 / N` per
spike onto every KC of the compartment on that side with `N` the tiling cells there, so one
full commanded pulse doses 1. The anatomical dose, the cell's synapses onto the KC scaled so a
full pulse's mean over the compartment's KCs is 1, is the comparator, run on the Hige transfer
only. The dose unit is one commanded DAN spike per stimulation pulse in both preparations:
Handler's five 100 ms ATP pulses at 20 ms gaps become five spikes at 120 ms, and each of
Hige's 1 ms light pulses one spike. Hige's Fig S2D reports robust spikes per pulse without a
count per cell, so one spike per pulse is an assumption.

## The constants and their sources

`plasticity.RULE`, hash `f5d8dd287435ebc9`, from `python -m learn2fly.learning.learning --fit`
(`data/learning-fit.log`), which reads Handler-geometry rasters through the rule on the full
circuit's compartments: the frozen 38-cell cue at 20 Hz for 500 ms, the 31 gamma-4 cells once
per pulse, six seeds, the read on the 38 cued edges onto MBON05. The fit never sees a network
run or a held-out row. A first fit reduced the rule to the cued KCs' edges, which made every
tiling DAN right-sided by majority, doubled the dose's `N` and halved the dose; the network's
Handler block read twice the fitted log change at both pinned intervals, the reduction was
found, and the gains were refit on the full compartments. The time constants and `beta` are
scale-free and did not move.

| Constant | Value | Source |
|---|---|---|
| `tau_d` | 1,899 ms | Fig 5C's GRAB-DA1m decay after its peak, forward 1.89 s and backward 1.91 s, digitized from the traces with their 0.2 dF/F and 2 s bars |
| `tau_k`, `tau_i` | 3,000 ms, 500 ms | The Fig 5E cAMP and ER-calcium shapes over the six intervals, each with its two 6 s levels' mean subtracted and its largest magnitude set to 1, on a 8 by 7 grid by squared error. The score is flat in `tau_k` above 1 s (0.23 at 1 s, 0.20 at 3 s). The grid stops at 3 s, a declared prior on a calcium trace a 0.5 s cue can identify; an extended grid scored 5 s at 0.18 and 8 s worse |
| `eta_a`, `eta_e` | 3.151e-5 per ms, 0.0837 per IP3 unit | Fig 6E's wild-type ratios, forward 0.356 and backward 2.350, under the observation model below, solved exactly on the share-weighted per-edge sums: the unweighted mean coincidence integral per cued edge is 36,140 forward and 22,570 backward, the mean IP3 read 0 and 18.4, and those means alone do not reproduce the ratios |
| `tau_a`, `tau_e` | 2,577 ms, 6,426 ms | Fig 5D's 0 s cAMP return and -1.2 s ER return, observables only |
| `beta` | 5.125 | Fig 5E's DAN-alone cAMP at 6 s, 0.506 of the coincident peak at 0 s, an observable only |

The observation model: the relative change of MBON05's excitatory charge stands for the
relative change of the gamma-4 MBON's peak dF/F, and charge is linear in efficacy by the
baseline's efficacy scan. That is a declared assumption, used for the two pinned points
alone. Under it the fit predicts the pinned ratios exactly. The digitized numbers behind the
fit: cAMP 0.064, 0.096, 0.118, 0.147, 0.121, 0.084 dR/R and ER calcium 0.008, -0.071,
-0.043, 0.001, 0.017, 0.010 dF/F at -6, -1.2, -0.6, 0, 0.5 and 6 s (Fig 5E); the gamma-4
MBON 1.225 to 0.437 forward and 1.184 to 2.781 backward (Fig 6E).

## Handler's sign and the digitized development data

Fig 2E's axis reads "ISI (s) [DAN start - KC start]": -1.2 s is DAN first, backward pairing,
potentiation, and +0.5 s is KC first, forward pairing, depression. `learning.ISIS` and every
`isi_ms` in the report use that convention; the record's frozen pair, +200 ms forward and
500 ms after the last pulse backward, is -2,001 ms in it. An earlier sentence in
[mechanisms](mechanisms.md) had the signs reversed.

The digitizer calibrates each y axis from its tick marks where the render has them (Fig 2A,
5E's right axis, 6B, 6D, 6E to 6G), from the axis line's ends where it spans exactly the tick
range (Fig 2B, 2E, 5E's left axis), and reads points at their error bars and bars at their
fill's far end. Fig 2E's six significance calls agree with mean over SEM at 2.57: 1.7, 7.3,
0.9, -4.5, -7.3 and -0.9. Fig 2A's PPL bars read 0.67, 2.65, 1.84, -2.01 and -3.13 mm against
Fig 2B's points 0.85, 3.01, 2.15, -2.25 and -3.47, a 12% shortfall from reading the light
fill under the bar's outline; 2B is the read used. 2A's CsCh bars have no fill colour of
their own on the render and are not read.

## One shot

| Field | Definition |
|---|---|
| Cue | The frozen pattern: 38 right gamma KCs at 20 Hz for 1,000 ms, commanded |
| Reinforcement | The 31 right-projecting PAM08 and PAM07 cells, one commanded spike per pulse, four pulses at 2 Hz. The Handler-geometry instrument beside it uses a 500 ms cue and five spikes at 120 ms |
| Timing | `isi_ms`, Handler's convention. The frozen paired arm is +200 and the unpaired arm +11,000 |
| Experience afterward | The rest of the 25 s interval, unprobed, with no other cue. The reads are cue-only trials 25 s apart, two before and two after one train; a pairing at -6 s runs a 4.1 s lead before its trial |
| Readout | MBON05 excitatory charge over 0 to 1.4 s at -60 mV, and the ratio of post to pre |
| State | `u` per plastic edge, `k` per KC, `D`, `G` and `I` per KC and compartment, `A` and `E` beside them |
| Repetitions | One train. The reversal arm is a second train of the opposite sign on the same session |

## Development and held-out

| Role | Data |
|---|---|
| Development | Fig 5C for `tau_d`. Fig 5E at the six intervals for `tau_k` and `tau_i`, and for the observable-only `tau_a`, `tau_e` and `beta`. Fig 6E wild type at +0.5 and -1.2 s for the gains |
| Held out | Fig 2E at -6, -0.6, 0 and +6 s. Fig 6F, 6G and S7D. Fig S3's reversal. Fig 4's in vivo forward and backward. The gamma-5 mismatch. Hige gamma1pedc: forward charge and spikes, the CS- overlap, backward, one pulse, the threshold-removed run. Alpha2sc: four pulses against 120. The anatomical dose on Hige |

The 5 s row of the extended `tau_k` grid was looked at beside a raster preview of the six
intervals before the grid's cap was declared, so the +6 s bound below is a weaker test than
the plan committed to.

## Declared bounds and the reads

Evidence: `data/learning-step2.log`, six seeds, graph `27e368cac915e7ba`, rule
`f5d8dd287435ebc9`; every block prints the identity and the rule hash before it runs, and no
run censored. A read is the two post trials' charge over the two pre trials', per seed then
averaged; the factor is the cued edges' synapse-weighted efficacy on the output cell.

| Row | Bound or prediction | Read |
|---|---|---|
| Cue-only trials | `u` exactly 0, charge as in step 1 | Factor 1.000000 on every trial, 29.3 +- 1.2 pC, no DAN spike |
| Frozen paired arm, +200 ms | 40 to 70% depression | 75%: ratio 0.249 +- 0.022, factor 0.254, no edge flagged |
| Unpaired arm, +11 s | `abs(u)` under 1e-3 | Miss: 0.051, ratio 0.939. Ten seconds after the cue the 3 s trace holds 2.5% of its peak, and four pulses on that tail depress |
| Handler scan, 0 s | Depression | Holds: -0.636 |
| Handler scan, -6 and +6 s | Within 15% of the largest change | Holds: +0.207 and -0.150 against 1.404, both under 0.211; Fig 2E reads +0.21 and -0.09 |
| Handler scan, zero crossing | Between -1.2 and 0 s | Holds: +1.404 at -1.2 s, -0.064 at -0.6 s; Fig 2E's -0.6 s is +0.24 and not significant |
| Handler scan, rank order | Spearman at least 0.8 over the six | Holds: 0.89 |
| The pinned points on the network | The fit's 0.356 and 2.350 | 0.363 and 2.404: the observation model holds to 2% |
| Record geometry | Reported | +0.41, +0.55, -0.44, -0.71, -0.76, -0.22 at -6, -1.2, -0.6, 0, +0.5, +6 s: the 1.5 s train spreads dopamine wider than Handler's 0.6 s |
| DopR1 forward | No depression; the plan predicted near 0 against Handler's 23% gain | Holds: +0.013 |
| DopR1 backward | Potentiation | Holds in sign: 5.5-fold against Handler's 1.7-fold, 350 edge-replicates above the factor 4 flag |
| DopR2 forward and backward | Depression at both | Holds: -0.637 and -0.478; Handler reads -57% and -63% |
| Gq backward | No potentiation | Holds: -0.478, the DopR2 arm's read |
| Reversal on one session | Reported | Forward 0.363, then backward 0.768 of the original: the trains add in log units, -1.01 then +0.75, a partial reversal where Fig S3 reverses fully |
| In vivo, 10 s odour | Forward depression, backward potentiation | Both signs hold and both magnitudes are unphysical: the forward factor 0 with 654 edge-replicates flagged, the backward mean factor 2.3e6 with MBON05 firing 438 spikes per read. The unbounded log efficacy is step 3's bound |
| Mismatch, gamma-5 pulsed | MBON05 at most 5%, MBON21 above 15% | MBON05 -3.4% holds; MBON21 -9.4% misses, its gamma-5 synapses being 11% of its plastic set; MBON29 -23% with 32% |
| Hige gamma1pedc, forward +200 ms | Charge reduction at least 60% | Holds: 79%, ratio 0.213 +- 0.009, no edge flagged; Hige reads 90% of the charge and 80% of the spikes. The anatomical dose reads 70% |
| Hige CS-, one third of the cells shared | Reduction of 10 to 45% | Holds: 23%, ratio 0.766; Hige reads 27%. The anatomical dose 21% |
| Hige backward, -2,001 ms | At most 30% in magnitude | Miss, as predicted: a 6.0-fold potentiation where Hige reads no change, 377 edge-replicates flagged. The anatomical dose runs away to a mean factor 639 with MBON11 firing 228 spikes per read |
| Hige spikes | Reported where MBON11 spikes | Unavailable: MBON11 peaks at -50 mV under the cue and fires 0.28 spikes per read, all after the backward potentiation |
| Hige one pulse, +800 ms | About a quarter of the four-pulse log change | 35%: ratio 0.581, log change -0.54 against -1.55 for four pulses; Hige reads a robust LTD from one pulse |
| LTD without postsynaptic spikes | Bit-identical efficacy with MBON11's threshold removed | Holds: `u` identical to the last bit on every replicate, 0 spikes and a -49.5 mV peak with the threshold removed |
| Alpha2sc, four pulses at +200 ms | Reported: depression predicted against Hige's null | 83%, ratio 0.166 +- 0.011, where Hige reads no change in n 7: the compartment miss predicted. MBON18 cell 1288, 6,940 synapses on 872 edges, 6,728 of them in alpha2; PPL105 cell 1292 pulsed, the one the hemisphere rule sides with the cue |
| Alpha2sc, 1 min cue with 120 pulses | Reported: strong depression | 98%, ratio 0.017, 264 edge-replicates under the 0.02 flag; Hige reads a robust LTD |
| Wall | Fit under 1 min, report under 30 min, suite up to 3 min longer | The fit about 2 min on the full compartments, the report 1,234 s, the suite 625 s against step 1's 590 |

The compartment misses are the rule's compartment invariance: one rule with one set of constants
in gamma1pedc reproduces Hige's forward LTD and the CS- overlap without refitting, and
potentiates under backward pairing where gamma1pedc does not. The alpha2sc rows are read beside
it. Those differences are filed as open experiments under steps 9 and 13 of the
[roadmap](../../to-do.md), not refit here.

## After the freeze: the two reviews, cross-checked

Two read-only reviews on 2026-09-15, the [research review](../validation/research-review-2026-09-15.md)
and a second pass, cross-checked on the code, the logs, the circuit and the papers. Each item
is a model result or checked fact unless labelled a hypothesis. [Bounded rule](bounded-rule.md) records the step-3 measurements. Probes ran outside the repository.

- **No resting point** (model result: the rule on one KC and one DAN, dose 1 per spike, 1 s
  launches). Every trace is linear, so under a steady dopamine trace `D` a spontaneous KC
  spike adds `D` to `Pot` and `D tau_k` to `Acc`, a net log change of `D (eta_e - eta_a
  tau_k)`, -0.0108 `D` at the frozen constants, each arm alone ten times the net. Nothing
  bounds it, so every efficacy in a dosed compartment drifts, cued or not. The unpaired 5% is
  one instance. No block of the report runs a tonic rate.

  | Background, 600 s | Factor | Depression arm alone | Potentiation arm alone |
  |---|---:|---:|---:|
  | DAN 5 Hz, KC silent | 1.000 | 0 | 0 |
  | DAN 0.2 Hz, KC 0.1 Hz | 0.81 | -2.2 | +1.9 |
  | DAN 1 Hz, KC 0.1 Hz | 0.26 | -10.8 | +9.5 |
  | DAN 1 Hz, KC 1 Hz | 6e-6 | -108 | +95 |
  | DAN 5 Hz, KC 0.1 Hz | 0.001 | -54 | +48 |

  The one-KC world reproduces the record. The frozen paired arm gives a log change of -2.04
  per fully dosed edge, 0.251 through the cued edges' gamma4 shares against the record's
  0.254. Hige's backward reads 7.2-fold against 6.0, and one pulse 0.54 against 0.58.
- **A bounded form** (hypothesis, the form both reviews proposed): potentiation on the headroom
  `w_max - w`, depression on the strength `w`. Under background activity the fixed point is
  `w_max eta_e / (eta_e + eta_a tau_k)`, 0.47 `w_max` at the frozen gains, a maximum
  potentiation of 2.13-fold where Handler's backward point reads 2.35-fold and a maximum
  depression of 100% where Hige reads 90%. A depressed synapse relaxes back with constant
  `1 / ((eta_e + eta_a tau_k) D r_KC)`: 25 min at 0.2 Hz per DAN cell and 0.01 Hz KC, 30 s at
  1 Hz and 0.1 Hz. That is Berry 2012's forgetting rate as a function of two rates the model
  has not pinned. Suggestive only, because the gains were solved under the aggregation below.
- **One efficacy per edge scales the contacts outside the dosed compartment** (checked on the
  loaded circuit). `Rule.apply` sums the share-weighted drives into one log efficacy and the
  kernels scale every contact of the edge by it. 652 of MBON05's 1,146 edges span more than
  one named compartment, 69 have none, and the synapse-weighted gamma4 share is 0.711. On the
  38 cued edges at the -2.04 log change the shared-log factor is 0.251. With the dosed
  contacts at `exp(u)` and the rest at 1 it is 0.395, a 60% against a 75% depression. Cohn
  2015's compartmentalized presynaptic calcium along one KC axon favours independent contacts.
  The gains are conditional on the choice. Under independent contacts Hige's 90% needs at
  least 90% of MBON11's KC contacts in the dosed compartments, where the labels give 78% and
  the peduncle's 5 um rule leaves many unlabelled.
- **The verdict covers the Handler bounds alone** (program defect). `learning.HIGE_BOUNDS` is
  defined and never read. `handler_block` returns its bounds and every other block returns
  None, which the verdict counts as a pass. The Hige backward bound missed at sixfold and the
  log ends "the bounds hold" with exit code 0. The record names the miss and the program does not.
- **Expression lags induction by one launch** (checked in `session.py`). The factor is handed
  to a launch and the rule applied after it, so under the 50 ms pairing launches a change
  reaches the kernel up to 50 ms late. The reads two trials later cannot see it. A loop with
  endogenous DAN spikes inside a launch would.
- **`tau_d` is sensor-convolved** (observation, Sun 2018). GRAB-DA1m's off constant is 0.7 s
  in cells and about 3 s in slices under electrical stimulation, longer than the fitted 1.9 s,
  so Handler's decay may be the sensor's and clearance faster. Both pinned points sit on `D`'s
  tail.
- **What the transfers carry.** The CS- row is one third of the cells shared times 79%, 26%
  against the read 23%. It checks the propagation step 1 established, not selectivity. The
  receptor arms hold in sign by construction.
- **The compartment misses as time constants** (hypothesis). Hige's backward null tests the cue
  0.5 s after the last pulse. Aso and Rubin 2016 find gamma1pedc relief when the DAN precedes
  the odour by 20 to 60 s. Handler's broad PPL driver gives relief at -2 s, which the
  compartments it covers do not separate. A slower potentiation window in gamma1pedc, `tau_i`
  per compartment, carries the three, and the rule at 500 ms predicts nothing at -20 s
  anywhere. Hige's one pulse against alpha2sc's 120 reads as a dose sigmoid with a threshold
  and a ceiling per compartment. Step 3 of the [roadmap](../../to-do.md) owns the bound, the
  aggregation, the rates and the verdict. Steps 9 and 13 own the compartment constants.

## Limits

- The KC calcium trace's length is poorly identified. Fig 5E's shapes score 0.23 at 1 s and
  0.20 at 3 s, and the cap at 3 s is a declared prior. At 3 s the unpaired control ten seconds
  after the cue still couples at 5% and Handler's 6 s rows at 15 to 21%. Step 3's scan owns
  the trace's measurement.
- The log efficacy is unbounded. A 10 s odour at 20 Hz, forward or backward, and the
  anatomical dose under backward pairing run the factor past the flag at 4 or to 0, and
  MBON05 or MBON11 then fire. The bound is step 3's.
- The rule is compartment-invariant. Hige's backward null in gamma1pedc and the alpha2sc rows
  are read against it and miss where the compartments differ; those are steps 9 and 13's
  experiments, not this record's constants.
- The observation model is a declared assumption: MBON05's relative charge stands for the
  gamma-4 MBON's relative peak dF/F on two points, and no output cell spikes at the frozen
  pattern, so every spike row is unavailable.
- The dose is one commanded spike per stimulation pulse. Hige's Fig S2D shows robust spikes
  per 1 ms pulse without a count per cell, and the one-pulse row carries that unknown.
- Every PPL1 cell is bilateral: PPL101, PPL103, PPL105 and PPL106 put 38 to 58% of their KC
  synapses on each side, as do most PAM11 and PAM12 cells, while the gamma-4 PAM cells are
  lateralized. The hemisphere rule sides a bilateral cell by a small majority, so the
  gamma1pedc and alpha2sc blocks pulse the one cell it sides with the cue and the other cell's
  dopamine never reaches the pattern side. A bilateral dose is an open choice.
- The receptor arms hold in sign, not magnitude: DopR1's backward potentiation reads 5.5-fold
  against Handler's 1.7-fold. The reversal is partial where Fig S3's is complete. The mismatch
  moved MBON21 by 9% where 15% was predicted; the prediction did not weigh its gamma-5 share.
- An edge's update is diluted by its unlabelled synapses: MBON05's 3,211 contacts outside the
  tiled neuropils and MBON11's alpha-lobe contacts see no dopamine.
