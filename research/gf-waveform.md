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

To be written by `build_waveform.py`.

## Verdict

To be written after the targets exist.
