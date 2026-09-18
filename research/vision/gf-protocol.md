# Giant-fiber waveform protocol

The tables preserve step 7a's current-based Shiu model at gain 0.8 before target digitization.
They do not describe today's conductance model. See [versioned results](gf-results.md)
and [loom input](loom-input.md).

## Original commitment and reuse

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
drive is `encoders.direct_drive_mv`, the expected GF voltage. The historical simulation is the GF membrane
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

`python -m learn2fly.build.build_waveform`, written after the commit above, digitizes the figure JPGs into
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

## Current implementation

`waveform.predict(c, p, seeds)` runs three `CONDITIONS` at four `SPEEDS` through
`parallel.run_many`. It probes the ipsilateral GF through `Job.probe` and `Spikes.v`.
The historical `lif.membrane` replay above has been replaced by in-kernel probes.
`observe` extracts peak time, peak voltage, and half-maximum rise and decay within `WINDOW`.
`score` adds R2 and RMS at the recorded samples. `ensemble` reads accepted fit candidates
only where their study's model is applicable.

`build_waveform.py` uses a pixel box, trace colour, theta panel and voltage scale per figure.
Build checks require scale agreement within 5% and LC4 pop-on latency from 15 to 45 ms.
Baseline comes from the prestimulus median. No extra smoothing beyond the experiment's
10 ms enters simulated or digitized traces. `python -m learn2fly.vision.waveform` reports the benchmark.
`python -m learn2fly.build.build_waveform` checks the digitization.

## Interpretation limits

Ache's component equations describe GF voltage, not independently measured presynaptic rates.
After deconvolution, rate changes compensate for candidate dynamics.
Score the simulated GF separately from its reconstructed drive.

The figures were inspected while planning. A numerical commitment before digitization does
not make those figures untouched data. Once a failure selects a mechanism, that row is
development evidence. A new frozen condition is needed for another independent test.

Seed-bootstrap SD measures simulation sampling. It supplies no missing between-fly
uncertainty for decay extracted from one digitized mean trace.
Historical z values are preserved in the results; z 26 or 30 is not biological significance.
Compare R2 over matching windows before claiming an improvement over Ache's own fit.
The r/v 40 amplitude was calibration. No post-hoc peak rescaling belongs in a residual read.

Primary source: [Ache et al., 2019](https://doi.org/10.1016/j.cub.2019.01.079).
Local figures and text: `data/papers/ache-2019/`. LC4 isolation Fig 3A has N 5,
LPLC2 isolation Fig 2H N 7, and intact Fig 4C N 6.
