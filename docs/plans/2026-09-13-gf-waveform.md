# Plan: the GF waveform (to-do step 7a)

Research behind this: `research/loom-encoder.md`, the Ache 2019 recordings and the component
model. `research/shiu-on-malecns.md` "Fourth fit", why a peak cannot rank and a time course
can. `docs/handoffs/2026-09-13-loom-encoder-second-opinion-astra.md` items 1 and 4.

## Goal

The first committed prediction. The model that passed the gate, `reflexes.PARAMS` with the
encoder as pinned, predicts the giant fiber's membrane time course under looms the calibration
never saw. The prediction is scored against Ache 2019's recorded traces with the recording's own
error bar. Nothing is fit. If the shape is wrong, that is the result, and it names what the
LIF's kinetics get wrong.

## Decisions

- **Calibration against held out.** The encoder took the component shapes, Ache eq 3 and 4, and
  pinned two amplitudes at r/v 40. Held out: the recorded traces at r/v 10, 20 and 80, every
  recorded peak time, every rise and decay, and the shape at r/v 40. The r/v 40 amplitude is
  reported as calibration. Targets, all read from the figures under `data/papers/ache-2019/`:
  the LC4 component, LPLC2 x Kir, Fig 3A, N 5, at r/v 10, 20, 40 and 80; the LPLC2 component,
  LC4 x Kir, Fig 2H, N 7, at r/v 20; the intact response, LC11 x Kir, Fig 4C, N 6, at all
  four; peak times per component and intact, Fig 4B; peak amplitudes with SEM, Fig 2E.
- **The order of work is the commitment.** The predictions are computed, written into
  `research/gf-waveform.md` and committed before `build_waveform.py` exists. The figures were
  looked at while planning. The constants that could move a prediction were pinned before that
  and do not move after. That is the protection, and the doc says so.
- **The disc is the recording's.** `Loom(r_v_ms, start_deg=10, end_deg=90)`: the
  electrophysiology disc started at 10 degrees. Times are reported in ms to virtual contact, as
  Ache plots them. `reflexes.LOOM` stays at 5 degrees, the free-fly disc.
- **`lif.membrane(c, p, spikes, i)` replays one neuron's voltage from a spike record.** Every
  spike in `Spikes` that lands on `i` is delivered `delay` later with its `x * mod` factor, and
  the recorded spikes of `i` apply reset and refractory, in the kernel's step order. The replay
  is exact for the CPU kernel, so a test pins it: the reconstructed threshold crossings equal
  the recorded spikes of the spiking cells of the sugar subgraph, under both refractory rules
  and with depression on. No probe enters either kernel.
- **`waveform.py` owns the benchmark.** `SPEEDS`, `loom(r_v)`, `WINDOW`: from 60 ms after the
  disc appears, past the pop-on the model lacks, to 150 ms after expansion ends. `predict(c, p,
  seeds)` returns, per condition and speed, the direct drive and the simulated GF per seed
  through `parallel.run_many` and `membrane`, on one axis of ms to contact. A single simulated
  trial is a few unitary EPSPs, so the simulated prediction is the mean trace over `SEEDS`,
  24, the recordings' trial count, smoothed by the recordings' 10 ms, with a bootstrap SD over
  seeds as its error bar. `targets()`
  reads `data/ache-2019/waveform.parquet`. `score` gives, per trace, peak time, peak mV, R2 and
  RMS over `WINDOW`, with Ache's R2 definition. `main` prints predicted against recorded with
  the recorded SEM and the seed SEM, and each speed's peak as a ratio to r/v 40's, which no
  gain moves. `--ensemble` prints the spread over the accepted candidates. The exit code is
  nonzero only without targets: a benchmark reports, the gate gates.
- **`build_waveform.py` digitizes.** Per panel: a pixel box, the trace colour, and the theta
  panel below it. The 10-degree step and the 90-degree plateau of theta give t0 and t_end, so
  time is self-calibrated. Two checks: the hand-drawn scale bar within 5%, and the pop-on
  transient, LC4's response to the disc appearing, 15 to 45 ms after the disc in every trace
  with LC4 intact. Voltage comes from the scale bar, the baseline from the pre-stimulus
  median. Fig 4B markers and Fig 2E bar ends are found by colour. The script writes
  `data/ache-2019/waveform.parquet` and prints each trace's sample count, calibration error,
  pop-on latency, peak time beside Fig 4B's and peak mV beside Fig 2E's. The peak of a noisy
  mean trace is a different estimator from Fig 4B's mean of per-fly peaks, so Fig 4B is the
  recorded peak time and the trace peak is printed, not checked.
- **The score is against reproducibility.** A number is within reproducibility when it sits
  inside two recorded SEM of the recorded mean. Ache's own four-component fit reaches R2 0.78
  to 0.86 on the intact traces. That is the bar for a fitted model, and a frozen one is read
  against it. The intact comparison names the two inhibitory components as missing and never
  adds them.
- **The gain sweep and the ensemble ride along, as measurements.** `reflexes.py --first-seed`
  reads fresh seeds. Gains 0.72 to 0.88 by 0.02 on seeds 6 to 11 measure the window.
  `fit.accepted` returns the study's zero-objective trials. The spread of each waveform
  observable over them, divided by the recorded SEM, ranks what recording to get next. Neither
  changes `PARAMS`.
- **Rejected.** A voltage probe in the kernels, because one neuron's state is a function of the
  record. Ache's constant-velocity series, Fig 3D-F, because its peaks are the pop-on the
  encoder does not carry. Adding the inhibitory components to the prediction, because no input
  drives them. Rescaling the prediction to the recorded peak, because the amplitude is the
  prediction. Any refit.

## Success criteria

- `python -m pytest tests` passes with `membrane` pinned: spike-for-spike crossings on the sugar
  subgraph under `drop` and `accumulate` with `release` on, and the fan-in closed form.
- `research/gf-waveform.md` holds the prediction table with the seed SEM, in a commit that
  predates `build_waveform.py`.
- `python build_waveform.py` exits 0: every trace's self-calibration is within 5% of its scale
  bar and its pop-on latency, where LC4 is intact, is 15 to 45 ms.
- `python waveform.py` prints, per speed and condition, the predicted and recorded peak time,
  peak mV, R2 and RMS with both error bars, and the r/v 40 ratios. The doc records the verdict
  per observable and what the misses say about the kinetics.
- The gain window and the ensemble ranking are in the doc with the commands that made them.
- `CLAUDE.md` lists `waveform.py` and `build_waveform.py` under Code and Gates.
  `architecture.md` describes `membrane` and the benchmark. `to-do.md` 7a reads Done and names
  the next step.

## Banned shortcuts

- After the prediction commit: no change to `encoders.K`, the component constants, `DELAY_MS`,
  `PARAMS`, `WINDOW` or `SPEEDS`.
- The targets never feed a calibration. `python encoders.py` still pins `K` from eq 3 and 4 at
  r/v 40.
- No smoothing of the drive, and none of the simulated or digitized traces beyond the
  recording's 10 ms.
