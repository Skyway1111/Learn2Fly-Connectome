# The dose model: Hallem's dose-response per receptor, and the bank at Turner's and Chen's dilutions

Step 11's first paragraph, run for step 7's odour-driven rows. Instruments: `build_hallem.py`,
`kenyon.dose_rates`, `data/probe_dose_scale.py`, `representation.py --dilution`. Logs:
`data/odour-step7-dose-hallem.log`, `-dilution.log`, `-bank.log`. Plan:
[2026-09-16-dose-model](../../docs/plans/2026-09-16-dose-model.md). It replaces the linear
tenfold scaling step 6 carried in
[the odour bank](../mushroom-body/odour-representation.md#the-odour-bank).

## The source

Observation, Hallem and Carlson 2006 Table S2, Cell's supplement `mmc1.pdf` page 5. Twenty-four
receptors in the empty neuron against ten odorants at 10^-2, 10^-4, 10^-6 and 10^-8 v/v in
paraffin oil, spikes/s above spontaneous, 4 to 6 trials per cell by Turner 2008's account of
the same data. It is Figure 7C's source. The numbers are tabulated from the PDF's own text
layer, not digitized, so they carry no scale error.

All ten dose odorants are in Turner's 25-odour panel: ethyl acetate, pentyl acetate,
ethyl butyrate, methyl salicylate, 1-hexanol, 1-octen-3-ol, E2-hexenal, 2,3-butanedione,
2-heptanone, geranyl acetate. Hallem's screen has neither 3-octanol nor 4-methylcyclohexanol,
Turner's and Chen's blend components, so their 1:100 rates stay DoOR's merged consensus. That
substitution is step 6's and is unchanged here.

No source stood in for Table S2 and none had to. DoOR's 42 datasets carry no dose series: every
electrophysiology set is one concentration, almost all 10^-2, and its only concentration-tagged
entries are calcium EC50 tables on a different observable. Hallem, Ho and Carlson 2004 has no
supplementary table at all.

Calibration, `data/odour-step7-dose-hallem.log`.

| Check | Result |
|---|---|
| Table S2's 10^-2 block against Table S1's own rows | max abs difference 0 over 240 cells |
| DoOR's `Hallem.2006.EN` against Table S1 plus the spontaneous rate | equal on 2,258 of 2,280 matched names, 99.0% |
| Fig 7C's collapse, the ten odour vectors' mean pairwise distance | 370, 243, 140, 29 Hz over the four decades |

Observation. DoOR's `Hallem.2006.EN` column is Table S1 plus each receptor's spontaneous rate,
so DoOR carries absolute rates where the paper prints rates above spontaneous. `door_rates`
reads the merged matrix on that absolute scale and clips at 0, and the dose model keeps both
conventions: a diluted response decays to 0 Hz, which is where Hallem's own 10^-8 block sits,
mean -0.0 Hz, SD 5.4, range -14 to 30 over its 240 cells.

## The model

Model result. One saturating curve per receptor in log10 liquid dilution, on the receptor's own
normalised scale y = r / R_max(receptor):

    logit10 y(d) = logit10 y(-2) + n (d + 2),    r(d) = R_max * y(d)

The pair's 1:100 rate is its **position** on its receptor's curve, so nothing per pair is
fitted. `R_max` is the receptor's own DoOR maximum, `kenyon._ceilings`, because the matrix that
supplies a pair's rate must supply the ceiling that rate is a fraction of. The DoOR ceilings
agree with Hallem's own screen maxima to r 0.87, median ratio 0.84 over a range of 0.46 to
1.43, worst Or67c at 136 against 294 Hz; a screen ceiling below a DoOR rate would put that pair
off its own curve, so the DoOR ceiling is the one used. The model reproduces `door_rates`
exactly at d = -2, to 3e-14 Hz.

Observation. Hallem's own pairs keep a median 0.11 of their 10^-2 rate over two decades,
quartiles 0.02 to 0.28, where a linear scaling keeps 0.01. That spread across pairs at one
dilution is what a scalar cannot express and what the curve's position carries.

Model result. The slope is shared, `kenyon.DOSE_HILL = 0.68` per decade, fitted on 387 points
over 129 pairs whose 10^-2 rate clears 20 Hz, on 22 receptors. It is shared because the
held-out check refuses a per-receptor slope.

Observation, Si 2019 Neuron 101:950, PMC6756926, `data/papers/si-2019/`. Twenty-one ORNs
against 34 odorants reach this form independently: "all ORN-odorant pairs share the same
activation or dose-response function ... but with different sensitivities. Thus, the principal
free variable ... is the sensitivity." Their population fit over the 36 saturating pairs takes
one shared Hill coefficient at R^2 0.99, Fig 3A, and the per-pair EC50s follow a power law over
orders of magnitude, Fig 3B to 3D. Their coefficient is "~0.7" for spike rates against 1.42 for
calcium, checked against Kreher 2008's electrophysiology in Figs S4H and S4I. This model's 0.68
is that number on a different preparation and panel, and its position on the curve is the 1:100
rate rather than a fitted EC50, the same free variable read off one pin.

Assumption. A blend adds its components' doses at one receptor, the competitive-agonist rule,
so `MIXTURES`' 0.8 and 0.2 move the dilution instead of the rates. Chen's own blends are made
that way: 4O:1M is OCT at 1:62.5 with MCH at 1:187.5, which is 0.8 and 0.2 of their pure
1:50 and 1:37.5. Hallem ran no mixture series, so the rule is untested here, and the dilution
table below reports step 6's rate-sum blend beside it.

## The fit and the held-out check

Model result, leave one odorant out: every constant refitted without an odorant, then that
odorant's 10^-4, 10^-6 and 10^-8 predicted from its 10^-2 pin alone, 387 points.

| Form | rms, Hz | median abs, Hz | bias, Hz | rms at 10^-4 | at 10^-6 | at 10^-8 |
|---|---:|---:|---:|---:|---:|---:|
| Hill, one slope, adopted | 29.31 | 3.93 | -1.73 | 41.79 | 28.21 | 5.88 |
| Hill, per-receptor slope | 30.79 | 4.29 | 0.60 | 37.07 | 36.73 | 10.95 |
| One retained fraction per decade | 28.84 | 8.08 | 4.36 | 39.50 | 29.75 | 7.09 |
| Linear in the dilution, step 6's | 36.90 | 4.00 | -10.52 | 54.78 | 32.37 | 5.95 |

A per-receptor slope loses, 30.79 against 29.31: with 3 to 27 points per receptor two of the
22 fitted slopes run into the grid's 3.0 cap, Or19a and Or43a, so the slope is not identified
per receptor on this table. The constant-fraction form ties on rms and loses on the median and
on bias, and it is the null the step exists to replace: one fraction per decade is a scalar on
the ORN vector, so it moves no ORN correlation and has no ceiling above 10^-2. The linear
scaling loses on every column and under-predicts by 10.5 Hz.

Model result, per receptor, the shared slope's residual against its own fitted slope's, in Hz
rms. Five receptors carry most of the shared slope's error: Or85b 61.4, Or82a 51.4, Or19a 44.3,
Or7a 43.2, Or35a 36.8. Twelve sit under 11 Hz. The full table with each receptor's ceiling,
point count and own slope is in `data/odour-step7-dose-hallem.log`; the overlay of every point
against its fitted curve is `data/hallem-2006/overlay-table-s2.png`.

## The concentration axis

Observation, Turner 2008 Methods. His panel is "1:100 in paraffin oil", one tenth of a 37.5
ml/s carrier, "a 1:1,000 effective odor dilution". His Fig 5 protocol keeps the same 1:100
liquid dilution and raises the odour flow to 5.9 of 29.9 ml/s "to match that in the study of
Hallem and Carlson (2006)". Hallem's own delivery is therefore about 0.705 decades of air
dilution, `kenyon.HALLEM_FLOW`, not zero.

Model result. The roadmap's tenfold gap between DoOR's 1:100 and Turner's 1:1,000 compares
Hallem's liquid dilution with Turner's effective one and counts Hallem's own air dilution
twice. On Turner's own arithmetic his panel sits 0.295 decades below Hallem's delivery, a
factor of 2, not 10. Both axes are run and reported: `turner` corrects for the flow and
`turner-declared` does not.

Observation, Chen 2026 STAR Methods, the imaging rig: 1:37.5 MCH, 1:50 OCT and 1:1,000 PA in
mineral oil, with a 0.2 of 2.0 l/min sub-stream. His two blends are 1:46.875 MCH with 1:250
OCT, and 1:187.5 MCH with 1:62.5 OCT, exactly `MIXTURES`' shares of the pure dilutions.

| Protocol | model dilution, flow corrected | declared axis |
|---|---:|---:|
| DoOR's matrix, Hallem's 1:100 | -2.000 | -2.000 |
| Turner's 25-odour panel | -2.295 | -3.000 |
| Chen MCH | -1.869 | -2.574 |
| Chen OCT | -1.994 | -2.699 |
| Chen PA | -3.295 | -4.000 |

On the flow-corrected axis Chen's two alcohols sit at Hallem's own concentration and his PA
1.3 decades below it. His blends' components follow from the shares.

## The pairs per dilution

Model result, `data/probe_dose_scale.py`, `data/odour-step7-dose-dilution.log`: one entry per
glomerulus shared by the three stimuli, Olsen's transform, Pearson r per pair, off GPU. The
linear arm reproduces step 6's recorded run exactly, 0.689 and 0.929 at the pin and 0.721 and
0.704 a decade below.

| Arm and dilution | above 0.9 R_max, 4O:1M / 1O:4M / PA | ORN r sim | PN r sim | ORN r dis | PN r dis |
|---|---|---:|---:|---:|---:|
| linear, at the pin -2.000 | 0.24 / 0.12 / 0.31 | 0.689 | 0.929 | 0.656 | 0.416 |
| linear, Turner declared -3.000 | 0.00 / 0.00 / 0.00 | 0.689 | 0.721 | 0.656 | 0.704 |
| dose, rate-sum blend, Turner -2.295 | 0.22 / 0.08 / 0.24 | 0.667 | 0.928 | 0.612 | 0.468 |
| dose, rate-sum blend, Turner declared -3.000 | 0.08 / 0.04 / 0.10 | 0.625 | 0.897 | 0.418 | 0.620 |
| dose, dose-addition blend, at the pin -2.000 | 0.24 / 0.22 / 0.31 | 0.960 | 0.979 | 0.665 | 0.414 |
| dose, dose-addition blend, Turner -2.295 | 0.24 / 0.18 / 0.24 | 0.946 | 0.979 | 0.608 | 0.467 |
| dose, dose-addition blend, Turner declared -3.000 | 0.10 / 0.06 / 0.10 | 0.891 | 0.967 | 0.397 | 0.619 |
| dose, dose-addition blend, Chen PA -3.295 | 0.10 / 0.06 / 0.08 | 0.859 | 0.958 | 0.308 | 0.674 |

Model result. Dilution does not desaturate this input the way a linear scaling said it did. A
full decade below the pin, on the declared axis, the fitted model still leaves 4 to 10% of
glomeruli above 0.9 R_max and the strongest PN at 161 Hz of Olsen's 165, where the linear
scaling leaves none above 0.9 R_max and its strongest PN at 114 Hz. The similar pair's PN-rate
r falls from 0.929 to 0.897 over that decade under the fitted model and to 0.721 under the
linear one, so the separation step 6 read at a tenfold scaling is an artefact of over-diluting.

Model result. The blend rule is the larger of the two changes at the pin, where the dose
response is by construction inert: dose addition takes the similar pair's ORN-rate r from 0.689
to 0.960 and its PN-rate r from 0.929 to 0.979. It makes the similar pair more alike, not less,
so it cannot be the reason the pair fails to reach Chen's 0.52.

## The bank at the recorded dilutions

Model result, `python representation.py --bank --seeds 6` at five dilutions, 25 stimuli, six
trials, 4,061 KCs, the loading control's 15 MOhm whole cell, `data/odour-step7-dose-bank.log`.
No run censored on any arm. Pair z is the Turner-binary axis, the reliable-cell code; the
repeat is its split-half over the six trials. Step 6's row is `data/kenyon-step6-bank.log`. The
two Chen arms put his five odours at his own dilutions and the other 20 of Turner's panel at
Turner's, so their recruitment column mixes the two protocols and their pair z does not.

| Arm | Recruited, Turner's criterion | Repeat z | Similar z | over repeat | Dissimilar z | Ratio | Reuse excess |
|---|---|---:|---:|---:|---:|---:|---:|
| step 6, DoOR 1:100, rate-sum blend | 0.0422 +- 0.0152 | 1.189 | 0.916 | 0.770 | 0.553 | 1.66 | 10.3 |
| the pin, -2.000, dose addition | 0.0425 +- 0.0151 | 1.187 | 1.102 | 0.929 | 0.622 | 1.77 | 10.4 |
| Turner's panel, -2.295 | 0.0398 +- 0.0145 | 1.208 | 1.182 | 0.978 | 0.627 | 1.89 | 10.3 |
| Turner's panel, declared, -3.000 | 0.0330 +- 0.0141 | 1.240 | 1.219 | 0.983 | 0.587 | 2.08 | 10.2 |
| Chen's own dilutions | 0.0398 +- 0.0141 | 1.213 | 1.197 | 0.987 | 0.674 | 1.78 | 10.4 |
| Chen's own, declared axis | 0.0326 +- 0.0137 | 1.239 | 1.127 | 0.909 | 0.618 | 1.82 | 10.3 |
| the bars: Turner 2008 recruitment, Chen 2026 normal sleep | 0.06 +- 0.05 | not reported | 0.52 | unknown | 0.42 | 1.24 | |

Model result. At the pin the dose model's only change from step 6 is the blend rule, since the
dose response is inert there by construction: recruitment and the repeat reproduce step 6 to
0.0003 and 0.002, and dose addition alone raises the similar pair from 0.916 to 1.102 and the
dissimilar from 0.553 to 0.622.

Model result. Dilution lowers recruitment and raises the overlap. A full decade below the pin
recruitment falls from 4.25% to 3.30%, inside Turner's 6 +- 5% throughout, while the similar
pair rises from 1.102 to 1.219 against a repeat of 1.240, that is to 0.983 of its own
split-half repeat. At Turner's declared dilution this model cannot tell 4O:1M from 1O:4M any
better than it tells 4O:1M from a second presentation of itself. The similar-over-dissimilar
ratio rises from 1.66 to between 1.77 and 2.08, away from Chen's 1.24, on every arm. Reuse does
not move: 10.2 to 10.4 times the equal-usage null, 81.5 to 82.0% of KCs silent across the bank.

## The verdict

The roadmap's condition is whether the similar and dissimilar pairs read alike at the recorded
dilution. They do not, and the dose model moves them apart rather than together. At Turner's
panel dilution the similar pair's PN-rate r is 0.928 with the rate-sum blend and 0.979 with
dose addition, against the dissimilar pair's 0.467, and in the KC code the similar pair's z is
1.182 against 0.627. The tenfold linear scaling's apparent convergence, 0.721 against 0.704,
was an artefact of over-diluting an input whose saturation a scalar cannot express.

The fitted dose model keeps the pairs distinct at every recorded dilution, where the linear
scaling collapsed them, so step 7's odour-driven rows take the declared parameter at the
dilution they run at, from the table above. The recommended row is
Turner's flow-corrected panel: **3.98% +- 1.45% recruited on Turner's criterion, similar z
1.182 at 0.978 of its own repeat, dissimilar z 0.627, ratio 1.89**, against step 6's 4.2%,
0.916 at 0.770, 0.553 and 1.66. Step 7's interference is representation-limited there, more so
than step 6 declared, not less.

What the dose model does not do is bring the similar pair to Chen's 0.52. The overlap remains
what step 6 recorded it to be, an input-statistics limit that concentration does not touch, so
step 11's remaining branch stands: the input statistics cannot separate the labels without
per-ORN variability.

## Assumptions and open items

- The blend rule is dose addition at one receptor, untested against any mixture recording. Its
  effect is the two ORN-rate columns above, 0.689 against 0.960 for the similar pair at the pin.
- The slope is shared across receptors because 3 to 27 dose points per receptor do not identify
  a per-receptor slope. Si 2019 reaches the same conclusion on 21 ORNs and 34 odorants, so the
  shared slope is the published form and not only this table's limit.
- 3-octanol and 4-methylcyclohexanol carry DoOR's merged consensus, not Hallem's own screen,
  which Hallem never ran. Their positions on their receptors' curves inherit that consensus.
- The flow correction rests on Turner's statement that his Fig 5 protocol matches Hallem's, not
  on Hallem's own methods, which cell.com does not serve. Both axes are reported for that reason.
- Hallem's 10^-2 block is past the peak for 3 of 129 pairs, which the monotone curve cannot
  express; it under-predicts those by a median 27 Hz at 10^-4.
- **Open experiment.** Dilution raises the similar pair's z while lowering recruitment, 1.102 at
  4.25% to 1.219 at 3.30%, and reuse does not move with it, 10.4 to 10.2 times the null with
  82.0% to 81.5% of KCs silent. The reading to test is that a sparser code keeps the most
  strongly driven cells, which are the ones the similar pair shares. The control is step 6's own
  matched-loading instrument: raise `V_GRADED` or lower `--apl-mohm` at the diluted input until
  recruitment returns to 4.25%, then re-read the pair z. If the z falls back, the rise is
  recruitment and not concentration.

## Rerun

    python C:/Users/skywa/.claude/tools/gpu-run.py --label dose -- python representation.py \
        --bank --seeds 6 --dilution=-2.0 --dilution turner --dilution turner-declared \
        --dilution chen --dilution chen-declared

One command, five arms, at the loading control. Rerun it once the per-family KC inhibitory
reversal lands in `lif.FAMILIES`, adding `--held` to run under Inada's preparation. Step 5's
train on odour-driven cues takes the same flag, `--trained --dilution turner`, so step 7's
odour-driven rows train on the odours they report.

[Olfaction index](README.md) · [Odour representation](../mushroom-body/odour-representation.md)
