# Step 11's dose model, for step 7's odour-driven rows

Fit Hallem and Carlson 2006's dose-response per receptor and hand step 7 an odour bank at
Turner 2008's and Chen 2026's declared dilutions. Step 6 carried the reason: at DoOR's 1:100
scale 12 to 31% of glomeruli sit above 0.9 of Olsen's ceiling and the similar pair's PN-rate r
is 0.93, where a linear tenfold scaling moves it to 0.72
([odour representation](../../research/mushroom-body/odour-representation.md#the-odour-bank)).
A linear scaling is not a dose-response, so the separation it reports is unearned.

## Source

Hallem and Carlson 2006 Table S2, supplement `mmc1.pdf` page 5: 24 receptors by 10 odorants by
four decades, 10^-2 to 10^-8, spikes/s above spontaneous. Tabulated from the PDF's own text,
not digitized. Ten of the twelve odorants sit in Turner's 25-odour panel. Table S1 on page 4,
the 110-odorant screen at 10^-2 plus the spontaneous rate, supplies each receptor's ceiling and
the calibration against DoOR's `Hallem.2006.EN` column.

## Model

One curve per receptor in log10 liquid dilution, on the receptor's own normalised scale
y = r / R_max(receptor):

    logit10 y(d) = logit10 y(-2) + n (d + 2),    r(d) = R_max * y(d)

Each odour-receptor pair's 1:100 rate is its position on its receptor's curve, and nothing per
pair is fitted. `R_max` is the receptor's own maximum, so the ceiling is per receptor. Only the
slope n is shared, and only if the held-out check refuses a per-receptor slope.

A blend adds its components' doses at one receptor, the competitive-agonist rule, which applies
`MIXTURES`' shares to the dilution instead of to the rates. It is an assumption reported with
its sensitivity, since Hallem ran no mixture series.

Spontaneous rates and negative responses keep `door_rates`' conventions. Values clip at 0 Hz
and a diluted response decays to that floor, which is where Hallem's own 10^-8 block sits.

## Decisions to rule

- The slope, global or per receptor. Ruled by leave-one-odorant-out held-out error.
- The comparison forms: a constant retained fraction per decade, which has no saturation, and
  the linear scaling step 6 used. Both must lose on held-out error before the Hill form enters.
- The concentration axis. Turner's 1:1,000 is an effective dilution and DoOR's 1:100 a liquid
  one, so the roadmap's tenfold gap counts Hallem's own air dilution twice. Turner matched his
  Fig 5 protocol to Hallem at 5.9 of 29.9 ml/s against his panel's 3.75 of 37.5, which puts
  Hallem 0.295 decades above Turner's panel. Both axes run and both are reported.

## Success criteria

1. `python -m learn2fly.build.build_hallem` passes its calibration checks. Table S2's 10^-2 block equals Table
   S1's rows exactly, DoOR's `Hallem.2006.EN` equals Table S1 plus the spontaneous rate, and
   the ten odour vectors' mean pairwise distance falls with every decade, as Fig 7C shows.
2. The fit reports per-receptor residuals with each receptor's point count, and a held-out
   table in which the adopted form beats the linear scaling.
3. A dilution table off GPU: the fraction of glomeruli above 0.9 R_max and the similar and
   dissimilar pairs' ORN-rate and PN-rate r per dilution, on the fitted model and on the linear
   scaling side by side, reproducing step 6's 12 to 31%, 0.93, 0.42, 0.72 and 0.70.
4. `python -m learn2fly.mushroom_body.representation --bank --dilution X` at the recorded dilutions, six seeds, at the
   loading control: recruitment on Turner's criterion, reliability first, similar and
   dissimilar z, the ratio and reuse, beside step 6's 4.2%, 0.916, 0.553 and 1.66.
5. The verdict as the roadmap declares it, and a one-command rerun for after the per-family KC
   reversal lands.

## Records

Results in `research/olfaction/dose-model.md`, linked from the olfaction index and pointed to
from the bank section of the odour-representation record. Builder rows in the verification
table and the asset catalogue. Append-only rows in `to-do.md` for step 11's first paragraph and
step 7's wait sentence, `research/validation/status.md`, `TRAPS.md`, `benchmarks.md` and
`architecture.md`. Logs under `data/odour-step7-dose-*.log`.
