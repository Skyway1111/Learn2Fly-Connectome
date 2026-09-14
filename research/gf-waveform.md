# The GF waveform: the first committed prediction

Step 7a. `waveform.py` runs `reflexes.PARAMS`, Shiu's constants at gain 0.8 with the encoder as
pinned, under Ache 2019's looms and reads the giant fiber's time course. Plan:
`docs/plans/2026-09-13-gf-waveform.md`. Encoder facts: `research/loom-encoder.md`.

## What is held out

The encoder took Ache's component shapes and pinned two amplitudes at r/v 40 (`encoders.K`).
Nothing else in the model has seen a GF recording. Held out: the recorded traces at r/v 10, 20
and 80, every recorded peak time, every rise and decay, and the shape at r/v 40. The r/v 40
amplitude is calibration and is labelled so below.

The figures under `data/papers/ache-2019/` were looked at while planning, before the table
below was computed. No constant that could move a prediction changed after the plan, and none
changes after this table. `build_waveform.py`, which digitizes the figures, was written after
the commit that holds this table.

## Conditions

The recording's disc: 10 to 90 degrees, r/v 10, 20, 40 and 80 ms, one eye, the ipsilateral GF.
Three conditions, each a stimulus set: `lc4`, LC4 alone, recorded as LPLC2 x Kir; `lplc2`,
LPLC2 alone, recorded as LC4 x Kir; `intact`, both, recorded as LC11 x Kir. The model carries
neither inhibitory component nor the pop-on, so the window runs from 60 ms after the disc
appears to 150 ms after expansion ends. Times are ms to virtual contact, negative before.

## Predictions

`python -u waveform.py`, 2026-09-13, 24 seeds per trace, log `data/waveform-predict.log`. The
drive is `encoders.direct_drive_mv`, the expected GF voltage. The simulation is the GF membrane
replayed by `lif.membrane` from a full-brain run, smoothed 10 ms as Ache smoothed the
recordings, averaged over the 24 seeds; its error bar is the SD over 200 bootstrap resamples of
the seeds. Rise and decay are the times from half maximum to the peak and from the peak to half
maximum.

| condition | r/v | peak, ms to contact | peak, mV | rise, ms | decay, ms |
|---|---|---|---|---|---|
| lc4 | 10 | 14 (17 +- 7) | 0.9 (0.5 +- 0.2) | 13 (14 +- 7) | 20 (20 +- 0) |
| lplc2 | 10 | 9 (10 +- 3) | 1.5 (1.9 +- 0.3) | 26 (31 +- 7) | 21 (23 +- 2) |
| intact | 10 | 12 (8 +- 2) | 2.3 (2.1 +- 0.3) | 24 (21 +- 5) | 20 (24 +- 2) |
| lc4 | 20 | 3 (6 +- 6) | 0.7 (0.8 +- 0.2) | 20 (10 +- 2) | 20 (20 +- 0) |
| lplc2 | 20 | -14 (-6 +- 19) | 1.8 (1.7 +- 0.2) | 49 (90 +- 23) | 30 (27 +- 18) |
| intact | 20 | 0 (2 +- 11) | 2.3 (1.9 +- 0.2) | 58 (54 +- 17) | 20 (21 +- 10) |
| lc4 | 40 | -18 (-20 +- 16) | 0.5 (0.7 +- 0.2) | 34 (18 +- 9) | 20 (19 +- 2) |
| lplc2 | 40 | -63 (-67 +- 25) | 2.0 (2.1 +- 0.2), calibration | 95 (92 +- 29) | 54 (54 +- 25) |
| intact | 40 | -56 (-20 +- 31) | 2.2 (2.2 +- 0.2), calibration | 99 (128 +- 31) | 52 (17 +- 30) |
| lc4 | 80 | -58 (-53 +- 210) | 0.3 (0.2 +- 0.1) | 64 (65 +- 13) | 19 (20 +- 11) |
| lplc2 | 80 | -164 (-195 +- 39) | 2.0 (2.3 +- 0.2) | 191 (132 +- 49) | 109 (139 +- 41) |
| intact | 80 | -158 (-187 +- 22) | 2.1 (2.3 +- 0.2) | 193 (168 +- 39) | 108 (117 +- 34) |

Drive peak relative to r/v 40, which no gain moves: lc4 1.86, 1.49, 1, 0.62; lplc2 0.76,
0.92, 1, 1.03; intact 1.06, 1.04, 1, 0.98.

What the table commits to:

- The intact peak sits 8 to 12 ms after contact at r/v 10, at contact at r/v 20, 56 ms
  before at r/v 40 and 158 ms before at r/v 80.
- The LC4 component decays with the membrane, 20 ms from peak to half, at every speed.
- The LPLC2 component peaks after the 42-degree time by the membrane's lag, 21 ms at r/v 80.
- The intact amplitude is flat across speed, 2.1 to 2.3 mV, 0.8 of the r/v 40 calibration
  because `PARAMS` is gain 0.8 and the amplitudes were pinned at gain 1.

One fact the simulation adds, not a prediction: a single trial of the model's GF is a few
unitary EPSPs of 1 to 2 mV, because the encoder recruits about four cells at 1 to 16 Hz and
each LC4 cell has 21 to 86 synapses on the GF. The trial-to-trial SD of the peak is 0.8 to 1.5
mV in every trace. The recordings' per-fly SEM is 0.6 mV on the intact peak, N 6, each fly a
mean of 3 to 4 looms.

## Targets

`python build_waveform.py`, written after the commit above, digitizes the figure JPGs into
`data/ache-2019/waveform.parquet`: the mean traces, Fig 3A's LPLC2 x Kir at four speeds, Fig
2H's LC4 x Kir at r/v 20 and Fig 4C's LC11 x Kir at four speeds, plus Fig 4B's peak times and
Fig 2E's peak amplitudes with SEM. Time is self-calibrated from each theta panel's 10-degree
step and 90-degree plateau. The hand-drawn scale bars agree within 4% once their line caps are
subtracted, and the pop-on transient, LC4's response to the disc appearing, sits 22 to 33 ms
after the disc in every trace with LC4 intact, which pins the time anchor. The peak of a mean
trace is a different estimator from Fig 4B's mean of per-fly peaks and lands within 10 ms of it
on the intact traces, 22 ms on the LC4 component at r/v 40 and nowhere on the LC4 component at
r/v 80, whose 0.3 mV bump sits in noise of the same size. So Fig 4B is the recorded peak time,
Fig 2E the recorded per-fly amplitude, and the mean trace the like-for-like target for the
drive, which is a mean over trials.

| trace | samples | pop-on, ms | trace peak, ms to contact | trace peak, mV | Fig 4B, ms | Fig 2E, mV |
|---|---|---|---|---|---|---|
| lc4 10 | 372 | 23 | 3 | 0.72 | 11 | 0.90 +- 0.25 |
| lc4 20 | 444 | 22 | -11 | 0.74 | -1 | 0.96 +- 0.31 |
| lc4 40 | 615 | 22 | -54 | 0.41 | -32 | 0.77 +- 0.14 |
| lc4 80 | 848 | 23 | noise | noise | -70 | 0.51 +- 0.11 |
| lplc2 20 | 576 | no LC4 | -34 | 1.90 | -33 | |
| intact 10 | 300 | 27 | -2 | 3.23 | -1 | 4.04 +- 0.84 |
| intact 20 | 298 | 29 | -19 | 3.65 | -18 | 4.85 +- 0.68 |
| intact 40 | 346 | 30 | -56 | 2.95 | -65 | 3.92 +- 0.63 |
| intact 80 | 398 | 33 | -155 | 2.31 | -165 | 3.25 +- 0.45 |

Fig 4B's LPLC2 component, LC4 x Kir, peaks at -10, -33, -108 and -213 ms: the undelayed
42-degree times, -26, -52, -104 and -208. The paper's eta-model line in that panel is drawn
without the 19 ms delay and the data follow it.

## Verdict

`python -u waveform.py --ensemble`, log `data/waveform.log`. z is the drive's distance from
the recording over the recorded SEM and the seed SD in quadrature; within reproducibility
means |z| at most 2. Full table in the log.

| observable | r/v 10 | r/v 20 | r/v 40 | r/v 80 | verdict |
|---|---|---|---|---|---|
| intact shape, R2 of the drive against the trace | 0.53 | 0.74 | 0.90 | 0.90 | Ache's fitted four-component model: 0.78, 0.86, 0.83, 0.81 |
| intact peak, ms to contact, predicted / Fig 4B | 12 / -1 | 0 / -18 | -56 / -65 | -158 / -165 | late by 13, 18, 9, 7 ms; z 5.4, 1.7, 0.3, 0.3 |
| intact peak, mV, predicted / trace / Fig 2E | 2.3 / 3.2 / 4.0 | 2.3 / 3.7 / 4.9 | 2.2 / 3.0 / 3.9 | 2.1 / 2.3 / 3.3 | 0.62 to 0.92 of the trace; z -3.4, -6.4, -3.2, -0.8 |
| intact rise and decay, ms, predicted / trace | 24, 20 / 20, 13 | 58, 20 / 37, 22 | 99, 52 / 69, 42 | 193, 108 / 131, 97 | rise z 0.8 to 1.6; decay z 4.3 at r/v 10, else under 0.3 |
| LC4 peak, mV, predicted / Fig 2E | 0.88 / 0.90 | 0.71 / 0.96 | 0.47 / 0.77 | 0.29 / 0.51 | z -0.1, -0.7, -1.3, -1.6, all within |
| LC4 peak, ms, predicted / Fig 4B | 14 / 11 | 3 / -1 | -18 / -32 | -58 / -70 | late by 3, 4, 14, 12; z 0.4, 0.8, 0.9, 0.1 |
| LC4 decay, ms, predicted / trace | 20 / 9 | 20 / 9 | 20 / 33 | 19 / noise | z 26, 30, -5.5 |
| LPLC2 peak, ms, predicted / Fig 4B | 9 / -10 | -14 / -33 | -63 / -108 | -164 / -213 | late by 19, 20, 45, 49; z 7.2, 1.0, 1.8, 1.2 |
| LPLC2 at r/v 20, predicted / trace | | peak 1.81 / 1.90 mV, rise 49 / 44, decay 30 / 27, R2 0.58 | | | z 0.4, 0.2, 0.2 |

What holds. The LC4 component's amplitude at all four speeds, including r/v 10, where Ache's
linear velocity term gives 2.4 mV and the model's 20 ms membrane blunts the 5,730 deg/s
transient to 0.88; the recording says 0.90. The LC4 component's peak time within 4 ms at the
fast looms. The LPLC2 component's amplitude, rise and decay at r/v 20. The intact shape at
r/v 40 and 80, R2 0.90 against a trace the model's amplitude undershoots, above the paper's
own fit. The intact rise and decay at every speed but the decay at r/v 10.

What misses, and what each says about the kinetics.

- **Every peak is late, and the LPLC2 component by 20 to 49 ms.** The model adds 19 ms of
  latency to both types, 1.8 ms of synaptic delay and the membrane's lag, 25 ms at r/v 80 on
  the slowly falling LPLC2 rate. The recorded LC4 component is at most 14 ms late, so 19 ms
  is right for LC4. The recorded LPLC2 component peaks at the undelayed 42-degree time, so
  its path is either 19 ms faster than LC4's or its Gaussian is centred near 38 degrees. That
  is an encoder constant per type, not a cell constant, and it decides the intact peak at fast
  looms, 13 to 18 ms late here.
- **The LC4 transient decays twice as fast as the membrane.** Half decay 9 ms at r/v 10 and
  20 against the model's 20, z 26 and 30, the largest misses in the table; the intact decay at
  r/v 10 is 13 against 20. A LIF decays at `tau_m` once its input stops, so the GF's effective
  membrane at this input is 13 ms or under, or the LC4-dependent dip, Ache eq 6, cuts the
  tail. Either way Shiu's global 20 ms is wrong for this cell.
- **The intact amplitude is 0.62 to 0.92 of the trace.** `PARAMS` is gain 0.8 and the
  amplitudes were pinned at gain 1, so 0.8 of the miss at r/v 40 and 80 is the gate's gain
  against the GF's. At r/v 10 and 20 the recording peaks highest, 3.2 to 3.7 mV, and the model
  is flat at 2.3 because the same membrane that blunts the LC4 transient blunts the sum. One
  gain serving the taste path's window and the GF's unitary EPSP is the first quantitative
  conflict between two circuits under one neuron model.

The accepted candidates as an instrument. `waveform.ensemble` takes the 131 zero-objective
trials of the real wiring's study, `fit.accepted`, and reads each observable's spread over
them against the noise above, drive only.

| observable | spread over the 131 | noise | ratio |
|---|---|---|---|
| LC4 decay, r/v 20 and 10 | 2.5 ms | 0.4 ms | 6.9, 6.1 |
| LPLC2 and intact peak mV, r/v 80, 20, 40 | 0.33 to 0.35 mV | 0.19 to 0.24 mV | 1.4 to 1.8 |
| LPLC2 and intact decay, r/v 10 | 2.4, 2.5 ms | 1.6, 1.7 ms | 1.5 |
| everything else | | | under 1.3 |

The observable that separates the accepted candidates most is the one the recording already
rejects: the LC4 decay at a fast loom, where the set spreads 2.5 ms around 20 and the fly reads
9. No accepted candidate reaches it, and no accepted candidate's amplitude, spread 0.35 mV,
reaches the 0.8 to 1.4 mV the intact traces ask for. The gate's acceptance region does not
contain the GF's kinetics. The next recording is not needed to rank the set; the next model
change is a membrane time constant that is not one number for 8,000 cell types, which is step
7c's question, and a per-type latency in the encoder.

## Gain window on fresh seeds

`python reflexes.py --gain G --no-null --first-seed 6`, seeds 6 to 11, Shiu's constants, gains
0.72 to 0.88 by 0.02. Logs: `data/reflexes-window-gain*.log`. `PARAMS` does not change.

| gain | result | red check, values on the six seeds |
|---|---|---|
| 0.72 | red | `loom_gf_drive_mv` 1.96 under the 2 mV floor |
| 0.74 | red | `weak_mn9` 4.5, 0.9, 7.3, 1.8, 0.9, 0 |
| 0.76 | red | `weak_mn9` 6.4, 0, 3.6, 0.9, 0.9, 3.6 |
| 0.78 | green | `weak_mn9` 6.4, 1.8, 6.4, 2.7, 0.9, 4.5 |
| 0.80 | red | `weak_mn9` 9.1, 0.9, 6.4, 2.7, 1.8, 0 |
| 0.82 | green | `weak_mn9` 5.5, 1.8, 5.5, 6.4, 3.6, 1.8 |
| 0.84 | green | `weak_mn9` 7.3, 5.5, 11.8, 2.7, 6.4, 0.9 |
| 0.86 | red | `quiet_net_hz` 2.8 on seeds 8 and 11, the ignited state |
| 0.88 | red | `quiet_net_hz` 3.0 on seed 8 |

The window is 0.78 to 0.84 with a hole at 0.80, which is `PARAMS`. Below 0.78 the floor is the
drive check at 0.72 and the weak-sugar check above it; from 0.86 half the seeds ignite after
sugar ends. The hole is one spike: `weak_mn9` reads MN9 over 550 ms with a 0.5 Hz floor, so
0.9 Hz is one spike and 0 is none, and at gains 0.74 to 0.80 one seed in six lands on none.
The check is at the resolution of a single spike on two cells and cannot place the lower edge
of the window better than 0.04. The upper edge, ignition, is sharp at 0.86. The window's
width is 0.06 to 0.08 in gain, 8 to 10%, against the 20% the GF's calibration asks for above.

## After 8a

The encoder's rates are Ache's components deconvolved through the EPSP at `p`
(`encoders.rates`, the exact discrete inverse of the alpha shape, clipped at zero), LC4 19 ms
late and LPLC2 undelayed, `ONTO_GF` pinned from the real wiring so a null is driven at the real
rate. The drive column is the component by construction; the simulated GF is the prediction.
`python -u waveform.py`, `data/waveform-8a.log`, `PARAMS` unchanged, 24 seeds.

The residual, the RMS mV no non-negative rate makes through the 20 ms membrane, and in
brackets its peak, the membrane's tail after expansion ends:

| component | r/v 10 | r/v 20 | r/v 40 | r/v 80 |
|---|---|---|---|---|
| LC4 | 0.78 (2.6) | 0.28 (1.2) | 0.10 (0.6) | 0.04 (0.3) |
| LPLC2 | 0.35 (1.5) | 0.19 (1.0) | 0.12 (0.8) | 0.10 (0.8) |

| observable | r/v 10 | r/v 20 | r/v 40 | r/v 80 | before 8a |
|---|---|---|---|---|---|
| intact shape, R2 of the drive against the trace | 0.10 | 0.52 | 0.56 | 0.51 | 0.53, 0.74, 0.90, 0.90 |
| intact peak, ms, drive / Fig 4B | 12 / -1 | -51 / -18 | -102 / -65 | -205 / -165 | late by 13, 18, 9, 7; now z 0.9, -6.7, -2.1, -1.1 |
| intact peak, mV, drive / trace / Fig 2E | 3.1 / 3.2 / 4.0 | 2.6 / 3.7 / 4.9 | 2.6 / 3.0 / 3.9 | 2.5 / 2.3 / 3.3 | 2.3, 2.3, 2.2, 2.1; now z -1.0, -3.0, -2.0, -1.4 |
| LC4 peak, mV, drive / Fig 2E | 2.6 / 0.90 | 1.2 / 0.96 | 0.6 / 0.77 | 0.3 / 0.51 | 0.88, 0.71, 0.47, 0.29; now z 4.6, 0.7, -0.8, -1.6 |
| LC4 peak, ms, drive / Fig 4B | 13 / 11 | 1 / -1 | -20 / -32 | -60 / -70 | z 2.7, 1.4, 0.8, 0.1 |
| LC4 decay, ms, drive / sim / trace | 20 / 9 / 9 | 19 / 20 / 9 | 20 / 20 / 33 | 19 / 20 / noise | sim z 3.7, 9.4, -4.1 |
| LPLC2 peak, ms, drive / Fig 4B | -26 / -10 | -53 / -33 | -104 / -108 | -208 / -213 | late by 19, 20, 45, 49; now z -2.3, -1.3, 0.2, 0.1 |
| LPLC2 at r/v 20, drive / trace | | peak 2.46 / 1.90 mV (z 2.4), rise 47 / 44, decay 30 / 27, R2 0.55 | | | peak 1.81, R2 0.58 |

What changed, and what each change says.

- **The LPLC2 latency is between 0 and 19 ms, near 0 at the slow looms.** Undelayed, the
  Gaussian lands on Fig 4B at r/v 40 and 80 (z 0.2, 0.1) and leads it by 16 to 20 ms at r/v
  10 and 20 (z -2.3, -1.3), where the 19 ms delay put it 19 to 20 ms late. An encoder constant,
  as 7a said, and not one number across speeds either.
- **7a's intact shape was the membrane standing in for the timing.** With the components at
  their own times the intact R2 at r/v 40 and 80 falls from 0.90 to 0.56 and 0.51 and the
  intact peak moves from 9 ms late to 37 ms early at r/v 40 and from 7 late to 40 early at
  r/v 80: the sum of Ache's weighted components peaks at the LPLC2 time (42 degrees, 2.5 mV
  against LC4's 0.6 at r/v 40) where the recorded intact peak sits at 63 degrees. In 7a the
  delayed, membrane-lagged LPLC2 Gaussian happened to peak there. So the recorded intact
  peak is not the components' sum at these weights: either LC4's share at the end of
  expansion is larger than the linear velocity term, or the size-tuned hyperpolarisation the
  encoder lacks (Ache eq 5, 37.5 ms delay) cuts LPLC2's contribution past 42 degrees. Astra's
  item 3 held: the timing agreement was filtering applied twice.
- **Ache's velocity term overshoots threefold at the fastest loom.** The LC4 component at
  r/v 10 is 2.6 mV (eq 3 at 5,730 deg/s) where the recording reads 0.90 +- 0.25, z 4.6. In 7a
  the 20 ms membrane blunted the 30 ms transient to 0.88 and "matched"; that too was the
  membrane. The LC4 to GF transfer is not linear in velocity at this speed, on LC4's side or
  the GF's (Moreno-Sanchez 2024: sublinear above about 100 co-active synapses).
- **The LC4 decay at r/v 20 stays the kinetics miss.** Drive and simulation decay in 20 ms
  against the recorded 9 (z 9.4). At r/v 10 the seed-mean simulation reads 9 while the drive
  reads 20; the deconvolved rate at that speed is a burst then nothing, so the mean of 24
  trials of a few unitary EPSPs is sharper than the expected drive, and the number is not
  read as the membrane's.
- **The intact amplitude no longer depends on gain.** The drive is the component at any gain,
  2.6 mV at r/v 40 against the trace's 3.0 and Fig 2E's 3.9 (z -2.0); the gap is the
  components' sum against the intact recording, Ache's own R2 0.83 at this speed, not the
  taste path's gain. The `--ensemble` spread on the drive is zero now by construction and is
  not reported.

So after 8a the misses that were the model's are two: the LC4 decay at r/v 20 and the intact
decay at r/v 10 and 20 (z 6.1 at r/v 20). The rest moved to the encoder: an LPLC2 latency
under 19 ms, a velocity term that saturates, and a component sum that does not peak where the
intact GF does.

## At the frozen model

`python physiology.py` at `reflexes.PARAMS`, the class defaults at gain 0.0565 (15a's phase
B), 24 seeds, `data/physiology-15a-B.log`: the intact R2 at r/v 40 reads 0.51 against 0.90
at 7a's fitted `PARAMS`, and the LC4 decay at r/v 20 reads 9 ms against the recorded 9, the
miss that was the model's closed. The GF's constants are unchanged (its 1.6 ms membrane, the
75 MOhm); what moved is the gain, half of 8d's 0.049 times the class's `tau_s` 5 against the
fit's 5.1 and no depression on the loom cells (`release` 0), so the drive check reads 2.58 mV
where the fly's is 3.3 to 4.9 and the intact waveform sits under the trace.
