# The dose model: Hallem's dose-response per receptor, and the bank at Turner's and Chen's dilutions

Step 11's first paragraph, run for step 7's odour-driven rows. Instruments: `build_hallem.py`,
`kenyon.dose_rates`, `data/probe_dose_scale.py`, `representation.py --dilution`. Logs:
`data/odour-step7-dose-*.log`. Plan:
[2026-09-16-dose-model](../../docs/plans/2026-09-16-dose-model.md). It replaces the linear
tenfold scaling step 6 carried in
[the odour bank](../mushroom-body/odour-representation.md#the-odour-bank).

Step 20's explicit front-end arm uses Olsen's Eq 2 with the same receptor dose curves.
The lateral term sums Hallem's 24 receptors at `10.63 * sum(r) / 190`. Untested receptor
pairs remain NaN for statistics and receive DoOR's SFR drive in simulations. A glomerulus
without a recorded SFR retains the declared 4.6 Hz PN boundary. The reference arm keeps
Eq 1 and zero imputation. [Operating points](../mushroom-body/operating-points.md) owns the
measurements, mask counts, and limits of this comparison.

## The source

Observation, Hallem and Carlson 2006 Table S2, Cell's supplement `mmc1.pdf` page 5. Twenty-four
receptors in the empty neuron against ten odorants at 10^-2, 10^-4, 10^-6 and 10^-8 v/v in
paraffin oil, spikes/s above spontaneous, 4 to 6 trials per cell by Turner's account of the
same data. It is Figure 7C's source, tabulated from the PDF's own text layer, not digitized.

All ten dose odorants are in Turner's 25-odour panel: ethyl acetate, pentyl acetate, ethyl
butyrate, methyl salicylate, 1-hexanol, 1-octen-3-ol, E2-hexenal, 2,3-butanedione, 2-heptanone,
geranyl acetate. Hallem's screen has neither 3-octanol nor 4-methylcyclohexanol, Chen's blend
components, so their 1:100 rates stay DoOR's merged consensus, step 6's substitution unchanged.

No source stood in for Table S2 and none had to. DoOR's 42 datasets carry no dose series, only
calcium EC50 tables on another observable, and Hallem 2004 has no supplementary table at all.

Calibration, `data/odour-step7-dose-hallem.log`.

| Check | Result |
|---|---|
| Table S2's 10^-2 block against Table S1's own rows | max abs difference 0 over 240 cells |
| DoOR's `Hallem.2006.EN` against Table S1 plus the spontaneous rate | equal on 2,258 of 2,280 matched names, 99.0% |
| Fig 7C's collapse, the ten odour vectors' mean pairwise distance | 370, 243, 140, 29 Hz over the four decades |

Observation. DoOR's `Hallem.2006.EN` is Table S1 plus each receptor's spontaneous rate, so DoOR
carries absolute rates where the paper prints rates above spontaneous. `door_rates` reads that
scale and clips at 0, and the dose model keeps both conventions: a diluted response decays to
0 Hz, where Hallem's 10^-8 block sits, mean -0.0, SD 5.4, range -14 to 30 over 240 cells.

## The model

Model result. One saturating curve per receptor in log10 liquid dilution, on the receptor's own
normalised scale y = r / R_max(receptor):

    logit10 y(d) = logit10 y(-2) + n (d + 2),    r(d) = R_max * y(d)

The pair's 1:100 rate is its **position** on its receptor's curve, so nothing per pair is
fitted. `R_max` is the receptor's own DoOR maximum, `kenyon._ceilings`, because the matrix that
supplies a pair's rate must supply the ceiling that rate is a fraction of. The DoOR ceilings
agree with Hallem's own screen maxima to r 0.87, median ratio 0.84, range 0.46 to 1.43. Above
1.0 the screen maximum sits below a DoOR rate, which would put that pair off its own curve, so
the DoOR ceiling is the one used. The model reproduces `door_rates` exactly at d = -2, to
3e-14 Hz.

Observation. Hallem's pairs keep a median 0.11 of their 10^-2 rate over two decades, quartiles
0.02 to 0.28, where a linear scaling keeps 0.01. That spread at one dilution is what a scalar
cannot express and what the curve's position carries.

Model result. The slope is shared, `kenyon.DOSE_HILL = 0.68` per decade, fitted on 387 points
over 129 pairs whose 10^-2 rate clears 20 Hz, on 22 receptors. It is shared because the
held-out check refuses a per-receptor slope.

Observation, Si 2019 Neuron 101:950, PMC6756926, `data/papers/si-2019/`. Twenty-one ORNs
against 34 odorants reach this form independently: "all ORN-odorant pairs share the same
activation or dose-response function ... but with different sensitivities. Thus, the principal
free variable ... is the sensitivity." Their fit over the 36 saturating pairs takes one shared
Hill coefficient at R^2 0.99, Fig 3A, with the per-pair EC50s on a power law, Fig 3B to 3D, and
their coefficient is "~0.7" for spike rates against 1.42 for calcium. This model's 0.68 is that
number on another preparation and panel, its position read off one pin instead of a fitted EC50.

Assumption. A blend adds its components' doses at one receptor, the competitive-agonist rule,
so `MIXTURES`' 0.8 and 0.2 move the dilution and not the rates. Chen's blends are made that
way: 4O:1M is OCT at 1:62.5 with MCH at 1:187.5, 0.8 and 0.2 of their pure 1:50 and 1:37.5.
Hallem ran no mixture series, so the dilution table reports step 6's rate-sum blend beside it.

## The fit and the held-out check

Model result, leave one odorant out: every constant refitted without an odorant, then that
odorant's 10^-4, 10^-6 and 10^-8 predicted from its 10^-2 pin alone, 387 points.

| Form | rms, Hz | median abs, Hz | bias, Hz | rms at 10^-4 | at 10^-6 | at 10^-8 |
|---|---:|---:|---:|---:|---:|---:|
| Hill, one slope, adopted | 29.31 | 3.93 | -1.73 | 41.79 | 28.21 | 5.88 |
| Hill, per-receptor slope | 30.79 | 4.29 | 0.60 | 37.07 | 36.73 | 10.95 |
| One retained fraction per decade | 28.84 | 8.08 | 4.36 | 39.50 | 29.75 | 7.09 |
| Linear in the dilution, step 6's | 36.90 | 4.00 | -10.52 | 54.78 | 32.37 | 5.95 |

A per-receptor slope loses, 30.79 against 29.31: with 3 to 27 points per receptor two of the 22
fitted slopes hit the grid's 3.0 cap, so it is not identified per receptor here. The
constant-fraction form ties on rms and loses on the median and bias, and it is the null this
step replaces: one fraction per decade is a scalar on the ORN vector, so it moves no ORN
correlation and has no ceiling above 10^-2. The linear scaling loses on every column.

Model result, per receptor, the shared slope's residual in Hz rms. Five receptors carry most of
its error, Or85b 61.4, Or82a 51.4, Or19a 44.3, Or7a 43.2 and Or35a 36.8; twelve sit under 11.
The per-receptor table is in `data/odour-step7-dose-hallem.log` and the overlay, each pair's
pin an open circle, is `data/hallem-2006/overlay-table-s2.png`.

## The concentration axis

Observation, Turner 2008 Methods. His panel is "1:100 in paraffin oil", one tenth of a 37.5
ml/s carrier, "a 1:1,000 effective odor dilution". His Fig 5 protocol keeps the same 1:100
liquid dilution and raises the odour flow to 5.9 of 29.9 ml/s "to match that in the study of
Hallem and Carlson (2006)", so Hallem's own delivery is about 0.705 decades of air dilution,
`kenyon.HALLEM_FLOW`, and not zero.

Model result. The roadmap's tenfold gap between DoOR's 1:100 and Turner's 1:1,000 compares
Hallem's liquid dilution with Turner's effective one and counts Hallem's air dilution twice. On
Turner's own arithmetic his panel sits 0.295 decades below Hallem's delivery, a factor of 2.
Both axes run: `turner` corrects for the flow and `turner-declared` does not.

Observation, Chen 2026 STAR Methods, the imaging rig: 1:37.5 MCH, 1:50 OCT and 1:1,000 PA in
mineral oil, a 0.2 of 2.0 l/min sub-stream. His blends, 1:46.875 MCH with 1:250 OCT and 1:187.5
MCH with 1:62.5 OCT, are exactly `MIXTURES`' shares of those.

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
glomerulus shared by the three stimuli, Olsen's transform, Pearson r per pair, off GPU. Each
row puts all three stimuli at the dilution it names, where the bank arms below give each odour
its protocol's own. The linear arm reproduces step 6's run exactly.

| Arm and dilution | above 0.9 R_max, 4O:1M / 1O:4M / PA | ORN r sim | PN r sim | ORN r dis | PN r dis |
|---|---|---:|---:|---:|---:|
| linear, at the pin -2.000 | 0.24 / 0.12 / 0.31 | 0.689 | 0.929 | 0.656 | 0.416 |
| linear, Turner declared -3.000 | 0.00 / 0.00 / 0.00 | 0.689 | 0.721 | 0.656 | 0.704 |
| dose, rate-sum blend, Turner -2.295 | 0.22 / 0.08 / 0.24 | 0.667 | 0.928 | 0.612 | 0.468 |
| dose, rate-sum blend, Turner declared -3.000 | 0.08 / 0.04 / 0.10 | 0.625 | 0.897 | 0.418 | 0.620 |
| dose, dose-addition blend, at the pin -2.000 | 0.24 / 0.22 / 0.31 | 0.960 | 0.979 | 0.665 | 0.414 |
| dose, dose-addition blend, Turner -2.295 | 0.24 / 0.18 / 0.24 | 0.946 | 0.979 | 0.608 | 0.467 |
| dose, dose-addition blend, Turner declared -3.000 | 0.10 / 0.06 / 0.10 | 0.891 | 0.967 | 0.397 | 0.619 |
| dose, dose-addition blend, -3.295, Chen PA's | 0.10 / 0.06 / 0.08 | 0.859 | 0.958 | 0.308 | 0.674 |

Model result. Dilution does not desaturate this input the way a linear scaling said it did. A
full decade below the pin, on the declared axis, the fitted model still leaves 4 to 10% of
glomeruli above 0.9 R_max and the strongest PN at 161 Hz of Olsen's 165, where the linear
scaling leaves none above 0.9 R_max and its strongest PN at 114 Hz. The similar pair's PN-rate
r falls from 0.929 to 0.897 over that decade under the fitted model and to 0.721 under the
linear one, so the separation step 6 read at a tenfold scaling is an artefact of over-diluting.

Model result. The blend rule is the larger change at the pin, where the dose response is inert
by construction: dose addition takes the similar pair's ORN-rate r from 0.689 to 0.960. It
makes the pair more alike, so it cannot be why the pair misses Chen's 0.52.

## The bank: dilution against the Kenyon-cell reversal and the APL's strength

Model result, `python -m learn2fly.mushroom_body.representation --bank --seeds 6` over 25 stimuli, six trials, 4,061
KCs, the loading control's 15 MOhm whole cell. No run censored on any arm. Pair z is the
Turner-binary axis; the repeat is its split-half over the six trials. The `E_I` -60 columns are
`data/odour-step7-dose-bank.log` and are superseded by the held ones beside them: master now
puts the Kenyon-cell class at -78.4 mV ([KC reversal](../mushroom-body/kc-reversal.md)) and
step 7's rows run under the hold, `data/odour-step7-dose-bank-held.log`. The two Chen arms put
his five odours at his dilutions and the other 20 of Turner's panel at Turner's, so their
recruitment mixes protocols and their pair z does not.

| Dilution | recruited, -60 | at the hold | similar z / repeat, -60 | at the hold | dissim, -60 | hold | ratio, -60 | hold |
|---|---|---|---|---|---:|---:|---:|---:|
| the pin, -2.000 | .0425 +- .0151 | .0096 +- .0043 | 1.102 / 0.929 | 1.205 / 1.148 | 0.622 | 0.438 | 1.77 | 2.75 |
| Turner's panel, -2.295 | .0398 +- .0145 | .0094 +- .0051 | 1.182 / 0.978 | 1.016 / 0.946 | 0.627 | 0.492 | 1.89 | 2.07 |
| Turner declared, -3.000 | .0330 +- .0141 | .0089 +- .0062 | 1.219 / 0.983 | 0.814 / 0.765 | 0.587 | 0.599 | 2.08 | 1.36 |
| Chen's own | .0398 +- .0141 | .0093 +- .0050 | 1.197 / 0.987 | 1.151 / 1.073 | 0.674 | 0.425 | 1.78 | 2.71 |
| Chen's own, declared | .0326 +- .0137 | .0088 +- .0062 | 1.127 / 0.909 | 0.876 / 0.825 | 0.618 | 0.378 | 1.82 | 2.32 |
| Turner's, `V_GRADED` 20, the swept arm | | .0364 +- .0182 | | 1.143 / 0.934 | | 0.458 | | 2.50 |
| step 6, 1:100, rate-sum blend | .0422 +- .0152 | | 0.916 / 0.770 | | 0.553 | | 1.66 | |
| the bars: Turner, Chen | 0.06 +- 0.05 | | 0.52 | | 0.42 | | 1.24 | |

Model result, the two controls. At the pin the dose model's only change from step 6 is the
blend rule, and it reproduces step 6's recruitment and repeat to 0.0003 and 0.002. Without the
hold at the new reversal the bank reads .0171 +- .0073, the KC-reversal record's own number
reproduced exactly on the merged tree, `data/odour-step7-dose-pin-unheld.log`. The hold costs a
further 1.8 times, to .0096, because it sits the Kenyon cell 8 to 12 mV below its native rest
and leaves `v_th` where it is.

**The APL setting step 7's odour-driven rows declare: the model's `V_GRADED` 10 at the 15 MOhm
loading control**, 0.94% +- 0.51% recruited at the hold and Turner's dilution, below the lower
edge of Turner's 6 +- 5% band. `V_GRADED` 20 recruits 3.64% there, inside the band, but the
Kenyon-cell reversal is pinned by Fig 5D at 10 and Fig 5D reads -12.983 mV at 20 against Inada's
-10 ([KC reversal](../mushroom-body/kc-reversal.md)), so 20 is a swept arm and not a preparation
the pin holds in. Any row that reads the recruited fraction states which arm it used.

Model result, what the hold does to the pairs. It sharpens without decorrelating, as the
reversal did: recruitment falls about 4 times at every dilution and the dissimilar pair falls
further than the similar one, so the ratio rises from 1.77 to 2.75 at the pin and from 1.89 to
2.07 at Turner's, further from Chen's 1.24. At the pin and at Chen's own dilutions the similar
pair exceeds its own split-half repeat, 1.205 against 1.050 and 1.151 against 1.073: at 0.96%
recruited a repeat of one odour is no more reliable than the similar pair is correlated, which
is a sparseness limit on the observable and not a separation. Turner's declared axis is the one
arm where the hold lowers the ratio, to 1.36, by lowering the similar pair to 0.814, the
closest any arm has come to Chen's 0.52.

## The verdict

The roadmap's condition is whether the similar and dissimilar pairs read alike at the recorded
dilution. They do not, and the dose model moves them apart. At Turner's dilution the similar
pair's PN-rate r is 0.928 with the rate-sum blend and 0.979 with dose addition against the
dissimilar pair's 0.467; the tenfold linear scaling's apparent convergence, 0.721 against
0.704, was an artefact of over-diluting an input whose saturation a scalar cannot express.

**The joint parameter for step 7's odour-driven rows**, at the hold, Turner's flow-corrected
panel dilution and the model's `V_GRADED` 10: **0.94% +- 0.51% recruited on Turner's criterion,
similar z 1.016 at 0.946 of its own repeat, dissimilar z 0.492, ratio 2.07**, below Turner's
band. At `V_GRADED` 20 the same dilution reads 3.64% +- 1.82%, 1.143 at 0.934, 0.458 and 2.50,
inside the band and outside the reversal's pin. Both supersede the `E_I` -60 row, 3.98%, 1.182
at 0.978, 0.627 and 1.89, and step 6's 4.2%, 0.916 at 0.770, 0.553 and 1.66. Step 7's
interference is representation-limited there, more so than step 6 declared.

What the dose model does not do is reach Chen's 0.52 or his 1.24. The overlap remains an
input-statistics limit that neither concentration nor the reversal touches, so step 11's
remaining branch stands: the input statistics cannot separate the labels without per-ORN
variability.

## Assumptions and open items

- The blend rule is dose addition at one receptor, untested against any mixture recording. Its
  effect is the two ORN-rate columns above, 0.689 against 0.960 for the similar pair at the pin.
- The slope is shared across receptors because 3 to 27 dose points per receptor do not identify
  a per-receptor slope. Si 2019 reaches the same conclusion on 21 ORNs and 34 odorants, so the
  shared slope is the published form and not only this table's limit.
- 3-octanol and 4-methylcyclohexanol carry DoOR's merged consensus, which their positions on
  their receptors' curves inherit, since Hallem never screened them.
- The flow correction rests on Turner's statement that his Fig 5 protocol matches Hallem's, not
  on Hallem's own methods, which cell.com does not serve. Both axes are reported for that reason.
- Hallem's 10^-2 block is past the peak for 3 of 129 pairs, which the monotone curve cannot
  express; it under-predicts those by a median 27 Hz at 10^-4.
- **Open, half answered.** At `E_I` -60 dilution raised the similar pair's z while lowering
  recruitment, 1.102 at 4.25% to 1.219 at 3.30%, which read as a sparser code keeping the cells
  the similar pair shares. The `V_GRADED` 20 arm is that control: at the hold, raising
  recruitment from 0.94% to 3.64% raises the similar pair from 1.016 to 1.143, the opposite
  sign. So sparseness alone does not carry the dilution trend, and what does is open.

## Rerun

    python C:/Users/skywa/.claude/tools/gpu-run.py --label dose -- python -m learn2fly.mushroom_body.representation \
        --bank --seeds 6 --held --dilution=-2.0 --dilution turner --dilution turner-declared \
        --dilution chen --dilution chen-declared

Five arms at `V_GRADED` 10; `--graded 20` runs the swept arm. Step 5's train on odour-driven
cues takes the same flags, `--trained --held --dilution turner`, so step 7's odour-driven rows
train on the odours and the preparation they report.

[Olfaction index](README.md) · [Odour representation](../mushroom-body/odour-representation.md)
