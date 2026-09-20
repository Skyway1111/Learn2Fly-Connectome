# Odour representation: holding conditions, observation models, and the KC overlap

Step 6's record. It takes over the unrun representation design that stood in
[APL controls](apl-controls.md), which keeps step 1's results and the APL candidate table.
Instrument: `representation.py` and `kenyon.preparation`. Logs: `data/kenyon-step6-*.log`.
Plan: [2026-09-16-representation](../../docs/plans/2026-09-16-representation.md).

## Inada's preparation

Observation, Inada 2017 STAR Methods. "Cells were held at around 60 mV by injecting a
hyperpolarizing current unless otherwise mentioned." "Voltages were uncorrected for the liquid
junction potential." The KC internal solution is "140 KOH, 140 aspartic acid, 10 HEPES, 1 EGTA,
4 MgATP, 0.5 Na3GTP, 1 KCl, and 13 biocytin hydrazide"; the external saline is "103 NaCl, 3 KCl,
5 TES, 8 trehalose dehydrate, 10 glucose, 26 NaHCO3, 1 NaH2PO4, 1.5 CaCl2, 4 MgCl2" at 24 to
25 C. Chloride is therefore 1 mM inside the pipette against 117 mM outside.

Model result. A constant injected current is a leak shift at fixed leak conductance, so
`kenyon.preparation` sets the three KC `lif.FAMILIES` rows' rest to `INADA_HOLD_MV = -60` and
leaves v_th, v_reset, tau_m and R_in alone: -0.80, -1.80 and -1.20 pA for a/b, a'/b' and g at
`reflexes.PARAMS`. `model_identity`'s `rules=` digest hashes every uppercase `lif` name.

Assumption. Nernst at 25 C for 1 mM against 117 mM gives E_Cl -122.3 mV, `INADA_E_I_MV =
-109.3` in the model's uncorrected frame, if the pipette dialyses the KC's synaptic chloride
completely; the claws and lobe terminals sit far from the soma, so the realised reversal lies
between the native value and the pipette's.

Model result. The project's network default, `lif.E_I = -60`, is Wilson and Laurent 2005's PN
recording under a different pipette, and it is refuted at Inada's hold: a hold at E_I has no
driving force, so no conductance can produce Fig 5D's -10 mV. The KC-specific reversal this step
proposed is now `lif.E_I_FAMILY`'s row at -78.4 mV ([KC reversal](kc-reversal.md)).

Scope, measured, as this step ran it. `E_I` is one network constant, so the `IN_VIVO` families
move with it: 13 cells of 165,122, all ALPN or ALLN, by at most 0.049 mV, against the 4,061 KCs
held by 8 to 18 mV; in the bounded circuit every PN is a forced terminal, so the KC code never
sees it. The per-family column that replaced this arm moves nothing outside the Kenyon cells.

## The Inada rows at the hold

Model result, `python -m learn2fly.mushroom_body.kenyon --held --circuit`, seed 0, `data/kenyon-step6-inada.log`; unheld, `data/kenyon-10a-circuit.log`.

| Row | Recorded | Model, native point | Model, held at -60, E_I -109.3 |
|---|---:|---:|---:|
| Fig S1G peak, max over all probes, mV | 0 to 15 | 24.59 | 21.12 |
| Fig S1G peak, max of 9 drawn KCs at 150 Hz, mV | 15 | not read | 9.7 +- 4.9 |
| Fig 1G summation slope, all KCs | 0.85 | 0.609 | 0.612 |
| Fig 5D saturation, mV | -10 | -6.71 | -23.32 |
| Fig 5C PTX share | 0.61 +- 0.05 | 1.346 | 1.266 |
| Fig 5C PTX plus CGP share | 0.26 +- 0.05 | -0.006 | 0.004 |
| Fig 3D, 3E unconnected KCs inhibited | 0.5 | 0.783 | 1.000 |

Fig S1G's max is over nine cells, not 220 probed KCs and four glomeruli: at matched sampling the
model reads 9.7 +- 4.9 mV against 15, inside the range; at 150 Hz the distribution is median
-4.0, p90 7.6, p99 16.8, max 21.1 mV.

The hold does not move the Fig 1G slope, and passive algebra says it cannot. For a single
compartment the slope is set by the single-input peak alone: a 10 to 11 mV peak gives 0.85,
Inada's 15 mV cap gives 0.80, and the model's 21 to 25 mV gives 0.68 to 0.71 against the 0.61
it reads. Fig 1D and Fig 1G are one constraint on the PN-to-KC drive amplitude, not two.

## What Fig 5D pins

Model result, `python -m learn2fly.mushroom_body.kenyon --held --circuit --apl-only --e-i X`,
`data/kenyon-step6-ei.log`. The saturation is linear in the reversal, 0.42 mV per mV of driving
force, so the saturating APL conductance commands a fraction f = 0.42 of it and R times g_sat is
f / (1 - f) = 0.72.

| E_I, mV uncorrected | -60 | -75 | -78.4 | -81 | -90 | -109.3 |
|---|---:|---:|---:|---:|---:|---:|
| Fig 5D saturation, mV | -2.48 | -8.57 | -10 by interpolation | -11.07 | -14.88 | -23.32 |

Inada's -10 mV is one equation in two unknowns. At the model's APL conductance it puts the KC's
effective inhibitory reversal at -78.4 mV uncorrected, -91.4 corrected; at the pipette's -109.3
it needs the APL-to-KC conductance 3.6 times weaker. E_I = -60 is excluded either way, and the
per-family table the proposal named is `lif.E_I_FAMILY`, where -78.4 reads -9.76.

The PTX rows do not move with the reversal, 1.27 to 1.31 against 0.61 at every E_I, and the
PTX-plus-CGP row stays near zero against 0.26: receptor-selectivity failures, not driving-force
ones, since the arm scales every GABA weight rather than removing GABA-A.

## The odour bank

The bank is Turner 2008's own 25-odorant panel at his 1:1,000 effective dilution, the panel his
6 +- 5% recruitment bar was measured on, plus Chen 2026's two blends. DoOR carries 23 of the 25
(`kenyon.DOOR_CAS` maps five by CAS); pentenal and phenylethanol are dropped, never substituted.
The rates come from DoOR on Hallem's 1:100 scale, so every odour drives the PN population near
Olsen's R_max of 165 Hz, per-odour maxima 158 to 163 Hz; Turner's 1:1,000 and Chen's dilutions
are not reproduced.

Model result, `data/probe_door_scale.py`, `data/probe-door-scale.log`: the ORN rates scaled
linearly, one entry per glomerulus, Olsen's transform, Pearson r per pair. At DoOR's scale 12
to 31% of glomeruli sit above 0.9 R_max and the similar pair's PN-rate r is 0.929 where its
ORN-rate r is 0.689, the dissimilar pair's 0.416. At a tenfold dilution no glomerulus saturates
and the pairs read 0.721 and 0.704. Olsen's saturation manufactures the similar pair's excess,
and "similar" is a concentration-dependent label on this input. A linear scaling is not
Hallem's dose-response, so the dose model is step 11's, ahead of any further overlap reading.

Step 11's dose model, since fitted on Hallem's Table S2, reads that tenfold row differently:
under one saturating curve per receptor the similar pair's PN-rate r falls only to 0.897 over
the decade and 4 to 10% of glomeruli stay above 0.9 R_max, so the convergence to 0.721 and
0.704 is the linear scaling's and not the input's ([the dose model](../olfaction/dose-model.md)).

## The observation models

Three axes, reported side by side and never mixed.

| Axis | Window and population | Source |
|---|---|---|
| Prescribed PN rate | one entry per driven PN of the bounded circuit | the model's own input |
| KC spike count | 0 to 2 s from odour onset, every KC | Turner 2008's response window |
| KC calcium proxy | 175 KC somata drawn per fly, every ROI in the vector, per-ROI noise at a declared SNR | Chen 2026 Fig 2C to 2F |

Observation, Turner 2008. "KC firing rates were measured in successive 200-ms bins and averaged
across all trials. To qualify as a response, a KC's firing rate had to exceed 3.5 SD of baseline
firing rate in a window 0-2 s after odor onset on at least half of the trials (typically 3 of
6)." His 6 +- 5% is a mean and SD across odours; each of 71 KCs was tested with about 10 of them, range 6 to 14, and answered 6 +- 12%, his tuning width (Fig. 2B).
The recruitment reported since step 1 counted any spike on one trial, not his observable;
`representation.responded` applies the criterion and the across-trial rule.

Observation, Chen 2026. One ROI is one KC soma, "approximately 150-200 Kenyon cells were
selected per preparation", from "a single imaging plane". The response is dF/F over a 6 s window
after a 250 ms pulse, and the inter-odour correlation runs "between the response vectors (across
all ROIs)", responders and non-responders alike. His normal-sleep similar z is 0.55 over n 18
with a per-fly spread of roughly 0.15 to 1.0; his sleep-deprived mean is 1.05.

## Reliability first

Model result, `python -m learn2fly.mushroom_body.representation`, 25 stimuli, six trials, 4,061 KCs, the loading
control's 15 MOhm whole cell, `data/kenyon-step6-bank.log`. The same odour trial against trial,
Fisher z, meaned over the bank:

`report` joins each pair z to its axis's repeat z; count and dF/F repeats are trial against
trial, the binary code's split-half over the six trials.

| Axis | count | binary | dF/F, SNR inf | SNR 3 | SNR 2 | SNR 1 | Chen |
|---|---:|---:|---:|---:|---:|---:|---:|
| Repeat reliability, z | 1.742 | 1.189 | 1.782 | 1.163 | 0.912 | 0.476 | not reported |
| Similar pair, z | 1.366 | 0.916 | 1.323 | 0.970 | 0.776 | 0.416 | 0.52 |
| Similar over repeat | 0.784 | 0.770 | 0.742 | 0.834 | 0.851 | 0.874 | unknown |
| Dissimilar pair, z | 0.575 | 0.553 | 0.704 | 0.526 | 0.439 | 0.250 | 0.42 |
| Dissimilar over repeat | 0.330 | 0.465 | 0.395 | 0.452 | 0.481 | 0.525 | unknown |
| Similar over dissimilar | 2.38 | 1.66 | 1.88 | 1.84 | 1.77 | 1.66 | 1.24 |

This is the observation-model account the step owes, and no SNR closes it. Per-ROI noise lowers
both pair z values together, so the similar-over-dissimilar ratio is nearly invariant: 1.66 to
1.88 across the scan and 1.66 on the binary code, against Chen's 1.24. At SNR 2 the dissimilar
pair lands on Chen's, 0.439 against 0.42, while the similar pair sits 1.5 times too high, 0.776
against 0.52; the excess is specific to Chen's pattern-separation axis. Chen's 0.52 alone is
reached near SNR 1.3, where the model's repeat falls to about 0.6, too noisy to tell a repeat
from a similar pair.

## Recruitment, reuse and overlap by arm

Model result, the same run. Recruitment is a mean and SD across the 25 stimuli, against Turner's
6 +- 5%. "Similar z" is the Turner-binary axis, the reliable-cell code, noiseless.

Pair z is the Turner-binary axis. Chen's ratio is 0.52 over 0.42, 1.24.

| Arm | Recruited, Turner's criterion | Similar z | Dissimilar z | Ratio | Reuse excess |
|---|---:|---:|---:|---:|---:|
| Whole APL, 120 MOhm, the reference cell | 0.0001 +- 0.0004 | undefined | undefined | | 331 |
| Whole APL, 15 MOhm, the loading control | 0.0422 +- 0.0152 | 0.916 | 0.553 | 1.66 | 10.3 |
| 16 APL nodes, 120 MOhm each | 0.0521 +- 0.0183 | 0.982 | 0.593 | 1.66 | 8.9 |
| APL silenced | 0.3494 +- 0.1385 | 1.190 | 0.828 | 1.44 | 2.0 |
| 15 MOhm, `V_GRADED` 5 | 0.0112 +- 0.0045 | 0.814 | 0.488 | 1.67 | 29.2 |
| 15 MOhm, `V_GRADED` 20 | 0.0889 +- 0.0310 | 1.095 | 0.665 | 1.65 | 5.9 |
| 15 MOhm, KC GABA-B in force | 0.0415 +- 0.0147 | 0.859 | 0.651 | 1.32 | 10.4 |
| 15 MOhm, per-claw drive | 0.0454 +- 0.0139 | 1.048 | 0.682 | 1.54 | 11.4 |
| 15 MOhm, correlated PN trains | 0.0450 +- 0.0157 | 1.050 | 0.609 | 1.72 | 10.1 |
| 15 MOhm, jittered PN onsets | 0.0418 +- 0.0140 | 0.916 | 0.633 | 1.45 | 10.4 |

The any-spike rule reads within 0.001 of Turner's criterion on every arm, because a model KC has
no spontaneous rate and 3.5 SDs of an empty baseline is any spike; the 71-cell draw carries the
sampling spread, 0.0349 +- 0.0254 against the population's 0.0422 +- 0.0152. Slow KC GABA-B is
the only arm that moves the ratio, 1.66 to 1.32 against Chen's 1.24, and at matched recruitment;
every other arm holds 1.44 to 1.72 whatever it does to the absolute level.

Reuse is far from uniform. On the loading control 82.1% of KCs answer no odour, the busiest
answers all 25, and the expected shared-cell count is 10.3 times the equal-usage null `N q^2`.
By representation.md's `sum p_i^2 = N q^2 + N Var(p_i)` that alone inflates every pair overlap,
without any odour correlation.

The arms' assignments against the strength, locality and persistence table are in
[APL controls](apl-controls.md#strength-locality-and-persistence).

## Per-claw drive and the PN controls

Model result. Per-claw drive is the roadmap's first branch: every PN-to-KC edge carries one
claw's worth of conductance, the population mean, instead of its reconstructed synapse count. It
does not lower the overlap; similar z rises from 0.916 to 1.048 at 4.5% recruited.

An off-GPU sweep predicted this: the circuit already has 5.05 PN claws per KC, median 5, each
edge a median 17 synapses, so a claw is already an edge, and equalising, capping or pruning
claws moves the similar drive r only between 0.955 and 0.967. The overlap is inherited from the
prescribed PN-rate correlation of 0.958 and no re-weighting of the PN-to-KC map removes it. The
PN input-statistics controls do not lower it either, at matched marginal rates: a shared gamma
gain of CV 0.5 per ms raises similar z to 1.050, and onset jitter over ten latency groups
spanning 50 ms leaves it at 0.916.

## The branch taken

Neither per-claw drive at Inada's holding conditions nor APL locality at matched loading brings
the similar-odour correlation inside Chen's 0.48. The roadmap's third branch holds: the overlap
is a stated representation limit, carried as a declared parameter of step 7.

The declared parameter: at the loading control, 4.2% recruited on Turner's criterion, similar z
0.916 against Chen's 0.52, dissimilar 0.553 against 0.42, ratio 1.66 against 1.24, and the
similar pair at 0.770 of its own split-half repeat. Step 7's interference is
representation-limited there, not at Chen's.

## Step 5's trained state on an odour-driven cue

Model result, `python -m learn2fly.mushroom_body.representation --trained`, step 5's `interference.train` on
`kenyon.odour_stimulus` cues at the loading control, six trials. Each cue's cells are this
step's measured recruitment on Turner's criterion, so the shared share is measured, not
declared. The geometry is Inada's 500 ms odour with the record's shot.

| Cue | KCs on Turner's criterion | Plastic edges onto MBON05 | Gamma-4 synapses |
|---|---:|---:|---:|
| 4O:1M | 157 | 20 | 5 |
| 1O:4M | 133 | 17 | 3 |
| PA | 249 | 25 | 6 |

The headline is the share, a synapse count and not a noisy mean. For the similar pair it is
**1.0000**: every gamma-4 synapse through which 1O:4M reaches MBON05 sits on a cell 4O:1M also
drives, so learning B and reversing A are one write and no unshared part of B remains to
protect. The dissimilar pair measures 0.6667.

| Pair | Measured share | A's gamma-4 change | B's | B over A |
|---|---:|---:|---:|---:|
| 4O:1M, 1O:4M | 1.0000 | 0.27607 | 0.29712 | 1.076 |
| 4O:1M, PA | 0.6667 | 0.29029 | 0.23340 | 0.804 |

B's change tracks its measured share to 8% on the similar pair and overshoots by 21% on the
dissimilar one, against step 5's 5% bound on commanded patterns. The write is still local: B's
unshared group is untouched by A's own pairing, change -0.0000 at `learn_a`, and moves only
0.031 under the reversal against the shared group's 0.334. The residual is a sampling limit,
since an odour cue reaches the compartment through one to four gamma-4 synapses per group.

An odour-driven cue moves 9 to 10 of 1,122 untouched edges by at most 4.0e-06, where a
commanded cue moves none: the odour drives KCs outside the measured cue set.

Under an odour-driven cue the PN-to-KC shuffle enters the cue, and it moves the share.
`representation.shuffled_pn_to_kc` permutes the 20,492 PN-to-KC assignments, keeping every PN's
out-degree and every KC's in-degree and leaving the KC-to-MBON edges alone.

| Pair | Share, real | Share, shuffled | B over A, real | B over A, shuffled |
|---|---:|---:|---:|---:|
| 4O:1M, 1O:4M | 1.0000 | 0.7500 | 1.076 | 0.758 |
| 4O:1M, PA | 0.6667 | 0.6667 | 0.804 | 0.608 |

Model result: the real convergence concentrates the similar pair onto MBON05's readout more than
a degree-preserving shuffle does, 1.00 against 0.75, while the dissimilar pair's share is
unchanged. The shuffled arm tracks its own share more closely, to 1% and 9%, because its changes
are twice as large on more edges. Whether the excess is Zheng 2022's structured sampling or this
specimen's is not decided by one seed.
