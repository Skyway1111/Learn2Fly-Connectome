# Step 9's induction rows: the start, the dose, the window, the messengers, the sensor

Roadmap step 9's rows 1 to 3. Every number is a model result from `python -m learn2fly.learning.induction` on
`learning.OneKC`, the repository kernel on one KC and its tiling DAN cells, unless labelled
otherwise. Evidence: `data/induction-step9.log` and `.parquet`, bundle `induction-step9`; the
network rows are `data/learning-step9-arms-network.log`, `python -m learn2fly.learning.learning --blocks handler,arms`
at six seeds on the frozen rule `dfacca024c1686ca`. **Every one-KC row refits the two gains on
Handler's pins at its own constants**, so the instrument's rule is not the frozen one and the
log's identity line names both. The plan is
[2026-09-16-induction](../../docs/plans/2026-09-16-induction.md).
The step 4 audit this row set carries is [the transduction audit](transduction-audit.md).

## The findings

**The ceiling is a scale, not headroom.** Every update is `w -> a w + W_MAX b`, so the map is
homogeneous of degree one in the strength and the ceiling together. Started at a common share
of `W_MAX`, the two pinned ratios read 0.356481 and 0.837511 at `W_MAX` 8, 16 and 32, the same
to 7e-17. The rule's own resting point is a share of the ceiling, 0.3858, 0.3840 and 0.3852
measured at the three, so raising the ceiling raises the rest with it and changes no ratio.
The audit's "4.91 of headroom against the 7.25 the backward pin needs" was read at a fixed
rest; the rest is not fixed.

**The resting share is the gain ratio.** The closed form gives 0.41082 where
`eta_e / (eta_e + eta_a tau_k)` is 0.41076. Across Vrontou's six PPL1 baselines, 0.292 to
2.191 Hz, the measured share spans 0.4093 to 0.4125, a spread of 0.008, while the relaxation
time constant times the rate spans 217 to 233 min Hz, a spread of 0.073. **A tonic rate sets
the clock and not the resting point**, so no sourced rate distribution lowers the rest.

**Handler's backward pin is unreachable from the rule's own rest, at every gain.** The forward
pin fixes `eta_a` at 5.47e-5 whatever `eta_e` is, because the forward pairing is pure
depression and its ratio is start independent. Read from each rule's own measured rest, the
backward ratio peaks at 0.9898 across five decades of `eta_e` and never reaches 1, against the
pin's 2.350. The reason is structural: a pairing is itself an affine map with its own fixed
point, and the -1.2 s pairing's fixed point sits below the tonic rest in every row of the scan.
A dense 20 Hz cue accrues more coincidence per potentiating read than isolated tonic spikes do,
so from the rest that pairing nets depression. Neither the ceiling, nor the rates, nor the
gains move that ordering. Only the rule's form can.

## What each item moves

`python -m learn2fly.learning.induction --blocks ceiling rates start`. The Handler rows are the six intervals
through `learning.bounds`; the Hige rows are gamma1pedc's at one tiling cell.

| Item | Handler's rows | Hige's rows |
|---|---|---|
| The ceiling, 8 to 32 | nothing: every ratio is identical from a common share | nothing, the same |
| Vrontou's rates, 0.29 to 2.19 Hz | nothing: the rest moves 0.8% | nothing; the relaxation scales as 1/rate |
| The start, 1 to the tonic rest | the zero crossing leaves its window and the Spearman falls 1.00 to 0.54 | forward whole-cell 35.1% to 53.3%, backward 4.39 to 1.62 |

**The per-preparation start is the one item that moves a row, and it moves the two preparations
in opposite directions.** Handler's explant fit needs the silent start of 1: from the tonic
rest his zero crossing and his rank order both break. Hige's in vivo gamma1pedc needs the rest:
reading his rows from 3.118 takes the forward whole-cell fall from 35.1% to 53.3%, against the
declared 60% and the 69.9% his Fig 1F restates as charge, and turns the model's 4.39-fold
backward potentiation into 1.62, against the null Fig 1J reads. Neither preparation's start is
recorded in its source. The start stays `learning.FIT_START` 1.0, a declared parameter of every
fitted gain, and the Hige rows' improvement at the rest is now measured beside it.

## The dose and the window

`python -m learn2fly.learning.induction --blocks dose window`, from each column's own rest.

The write against the pulse count at 2 Hz, of the resting strength, at the adopted 100 ms
clearance:

| Pulses | 1 | 2 | 4 | 8 | 16 | 32 | 120 |
|---|---:|---:|---:|---:|---:|---:|---:|
| gamma1pedc and alpha2sc, 1 tiling cell | 0.077 | 0.337 | 0.622 | 0.852 | 0.982 | 1.000 | 1.000 |
| gamma4, 31 tiling cells | 0.076 | 0.336 | 0.618 | 0.850 | 0.982 | 1.000 | 1.000 |

**One saturating curve, no threshold, and no separation between the compartments.** Both of
Hige's compartments tile with one cell, `learning.HIGE` and `learning.ALPHA2` on the graph, and
a tiling count divides the dose per spike, so a commanded train delivers one unit at any count
and the instrument gives the two compartments one curve. Hige induces LTD in gamma1pedc with a
single pulse and fails in alpha2sc with four, where 120 are needed; the model writes 0.077 for
one pulse in either compartment and 0.622 for four. **The dose sigmoid needs a per-compartment
threshold that the tiling count does not supply.** At the bank's 30 ms clearance a single pulse
writes 0.031 against 0.077, a 2.5-fold separation that the dense train closes to under 1%,
which is the sparse-teaching trade [the bank](bank.md) measured.

The potentiation window, the change of the resting strength against the DAN train's lead:

| Lead, s | 0.5 | 1.2 | 2 | 5 | 10 | 20 | 30 | 60 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gamma1pedc | -0.485 | -0.098 | +0.623 | +0.045 | +0.00001 | 0 | 0 | 0 |
| gamma4 | -0.482 | -0.091 | +0.636 | +0.046 | +0.00001 | 0 | 0 | 0 |

The two rows differ only through the resting point each column settles at, since the tiling
count divides the dose. The window peaks at a 2 s lead, where the train clears the cue, and is
gone by 10 s. **Aso and
Rubin's gamma1pedc relief, the DAN leading the odour by 20 to 60 s, is exactly zero in this
model**, at either tiling count. A potentiation window per compartment is not a fitted constant
in reach of the current form: `tau_i` is 500 ms and the clearance 100 ms, and relief needs a
state that outlasts both by two orders of magnitude.

## Row 2: the messengers, with no refit

`python -m learn2fly.learning.induction --blocks messengers` and `python -m learn2fly.learning.learning --blocks handler,arms`, the
network at six seeds. Handler's Figs 6B, 6D, 6F and 6G are held out: no fit has seen them. Fig
5E's shapes are development data, since `tau_i`, `tau_a`, `tau_e` and `beta` were fitted to
them.

Wild type over the six intervals: the cAMP shape scores Spearman 0.829 against Fig 5E and the
ER release 0.986. On the network the same rule reproduces Fig 2E at Spearman 1.00 and both
pins within 10%.

| Prediction | Handler | Model | Verdict |
|---|---:|---:|---|
| DopR1 forward plasticity, 6F | 1.230 | 1.000 | the arm writes nothing at all |
| DopR1 backward plasticity, 6F | 1.698 | 5.267 | miss, and the wrong side of wild type |
| DopR2 forward plasticity, 6G | 0.425 | 0.356 | holds |
| DopR2 backward plasticity, 6G | 0.367 | 0.385 | holds |
| DopR1 cAMP, share of wild type, 6B | 0.252 and 0.257 | 0.000 | miss |
| DopR2 cAMP, share of wild type, 6B | 1.190 and 1.300 | 1.000 | holds |
| DopR1 backward ER, share of wild type, 6D | 0.731 | 1.000 | miss |
| DopR2 backward ER, share of wild type, 6D | -0.024 | 0.000 | holds |

**The DopR2 arm predicts Handler's mutant without a refit. The DopR1 arm fails structurally,
and no refit reaches it.** Three separate failures, each naming a missing operation:

1. **Potentiation with no KC spike after the dopamine.** Handler's forward pairing in DopR1
   flies potentiates 1.23-fold. The model's DopR1 forward ratio is exactly 1.00000, because its
   potentiation arm reads IP3 at a KC spike and the 500 ms cue is over before the train starts.
   [Persistence](persistence.md) measures the same gap from Pribbenow's side.
2. **A DopR1 contribution to potentiation.** Deleting the depression gain can only raise a
   potentiation ratio, so the arm reads above wild type at every gain: 1.63 against 0.67 at a
   tenth of `eta_e`, 5.27 against 2.35 at the fit, 8.00 against 4.06 at ten times. Handler
   reads 1.698 in DopR1 **below** his own 2.350 in wild type, so no gain pair holds Fig 6E and
   Fig 6F together.
3. **A second cAMP source.** The arm deletes the cAMP branch outright where a quarter of the
   signal survives in Handler's mutant. Himmelreich 2017 measures the source: DAMB couples to
   Gs as well as Gq, at about half dDA1's cAMP, so a DopR1 null keeps DAMB's share.

## Row 3: the sensor bracket

`python -m learn2fly.learning.induction --blocks sensor`. `learning.sensor` pins `vmax` so that the fluorescence,
not the dopamine, e-folds at Handler's Fig 5C 1.9 s.

**Sun's slice constant is refuted by Handler's own trace.** A sensor cannot decay faster than
its own off constant, so the largest off constant that pins any clearance is 1,755 ms at a
half-saturating dopamine of 0.05 pulse units and 1,796 ms at 10. Sun 2018's approximately 3 s
in slices lies above both: it cannot describe Handler's preparation, and the admissible bracket
is his cultured-cell 0.7 s up to about 1.8 s, where clearance becomes instantaneous.

The induction rows under the admissible bracket, beside the adopted rule, which applies no
sensor model:

| Arm | `vmax` against the adopted | rest at 31 cells | Hige forward | S4 at 40 min | held of 17 |
|---|---:|---:|---:|---:|---:|
| adopted, no sensor | 1.00 | 3.086 | 35.1% | 0.647 | 14 |
| off 0.7 s, K 0.05 | 2.45 | 1.123 | 30.7% | 0.758 | 14 |
| off 0.7 s, K 10 | 1.12 | 2.692 | 34.5% | 0.658 | 14 |

The refit absorbs the sensor on every Handler bound: all three arms hold the same 14 rows and
miss the same three. What the bracket moves is the resting point, 3.09 to 1.12, and the
gamma1pedc rows, which worsen in the direction that already misses. **A pulse unit stays a
normalised population pulse.** Contact counts, release per spike, extracellular volume, uptake
and receptor sensitivity are not separable from it, so a tiling count's rows read as operating
points and never as doses.

## Limits

The one-KC instrument averages background draws where the network averages its cued cells; the
bank's entry measured the two within 0.009 on one read schedule. The dose and window rows run
on the silent background, Handler's explant condition, from each column's tonic rest. The
gamma1pedc and alpha2sc tiling counts are the graph's, printed by
`python -m learn2fly.learning.learning --blocks alpha2sc`, and no source pins either compartment's dose per spike.
The messenger rows compare a model observable in arbitrary units with a fluorescence ratio, so
every messenger row is a share of wild type and never an amplitude. Vrontou's baselines are
mean traces from six PPL1 types, and no source gives a PAM baseline: `learning.TONIC` still
applies gamma1pedc's rate to every tiling cell.

## Sources

Handler 2019 Figs 2E, 5C, 5E, 6B, 6D, 6E, 6F and 6G, digitized by `build_handler.py`. Hige 2015
Figs 1J, S4C and S6F to S6I for the backward null, the reads and the one-pulse protocol, and his
alpha2sc protocol of 120 pulses over a 1 min odour. Aso and Rubin 2016 for gamma1pedc relief at
a 20 to 60 s lead. Vrontou 2021 Fig 4 for the six PPL1 baselines, `build_vrontou.py`. Sun 2018
for GRAB-DA1m's off constants, 0.7 s in cultured cells and about 3 s in slices. Himmelreich 2017
for DAMB's Gq EC50 of 56.7 nM against its Gs 7.37 uM and dDA1's Gs 0.61 uM, and for DAMB's
weaker cAMP coupling, about half dDA1's.
