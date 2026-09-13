# Plan: the loom encoder (to-do step 8, first half, pulled ahead of step 7)

Research behind this: `research/loom-encoder.md`, the recordings that say what LC4 and LPLC2
tell the GF and how much. `research/missing-mechanisms.md` row 4. `research/shiu-on-malecns.md`
"Third fit", why every fit under the size-ramp loom is a GF-only brain.

## Goal

The loom drive comes from the fly's measurements instead of a ramp. LC4 encodes angular
velocity, LPLC2 angular size, both end when expansion ends, a few retinotopically recruited
cells carry the drive, and the direct drive into the GF matches the recorded components. The
GF checks then test the fly's answer, and the step-1 model at Shiu's constants is read at the
gate before anything is refit.

## Decisions

- **`encoders.py` owns the loom.** `Loom(r_v_ms=40, start_deg=5, end_deg=90, t0_ms)` with
  `size_deg(t)`, `velocity_deg_s(t)`, `t_at(deg)` and `t_end`. Constants `LOOM_TYPES =
  ["LC4", "LPLC2"]`, `SIDE = "R"`, `DELAY_MS = 19`. Functions `stimuli(c, loom)`, one
  `Stimulus` per type, and `direct_drive_mv(c, p, stimuli, target)`. `reflexes` imports
  them, and `loom_size_deg` and the `LOOM_*` constants leave `reflexes`. The ramp starts at
  200 ms, the disc holds at 90 degrees for 200 ms, and the trial ends there.
- **Rates are the Ache 2019 components per ms, delayed 19 ms.** LC4 fires at
  `k_lc4 * theta_dot`. LPLC2 fires at `k_lplc2 * exp(-(ln theta - ln 42)^2 / (2 * 0.52^2))`
  while the disc expands and at zero while it is static. Both are zero after expansion ends.
  The shape constants are the paper's and are never fit.
- **Recruitment comes from the wiring.** Each cell's receptive-field centre and width are the
  synapse-weighted centroid and spread of its hex-assigned inputs, in columns. The loom sits
  at the ipsilateral population's centroid, and cell `i` gets weight
  `exp(-d_i^2 / (2 s_i^2))`. A cell with no hex-assigned input gets weight 0 and is counted.
  `Stimulus` gains an optional per-neuron `scale`, applied in `lif._raster`, so both kernels
  see it with no kernel change.
- **Two amplitudes, pinned, from the recorded decomposition.** `k_lplc2` and `k_lc4` are set
  once so that `direct_drive_mv` at Shiu's constants, gain 1 and `size_power` 0, into the
  ipsilateral GF peaks at 2.47 mV for the LPLC2 term and 0.42 mV per 1,000 deg/s for the LC4
  term, the weighted components of Ache 2019 eq 7. `python encoders.py` recomputes them,
  prints the recruited cells, the effective cell count and the peak rate per type, and exits
  nonzero if the pinned values drift. GF spike counts and timing never feed this step.
- **`direct_drive_mv` is the GF voltage the encoder alone predicts below threshold.** It
  convolves the per-ms input rate, rate times scale times synapses onto the target, with the
  LIF's EPSP at the candidate's `Params`, including `scale(c, p)` at the target. No kernel
  probe, no inhibition, no threshold. It is the drive check and the null's discriminator:
  the mixed null leaves the recruited cells 1 to 2% of their GF synapses.
- **GF checks read the ipsilateral GF; the contralateral GF is printed.** `loom_gf_drive_mv`
  peak in [2, 6]: the fly's means are 3.3 to 4.9, single animals 2 to 8, and gain 0.7 to 1.0
  spans 2.1 to 3.0 at the pinned amplitudes. `loom_gf_spikes` in [0, 1] over the trial: the
  fly fires at most once and often not at all, so there is no floor. `loom_gf_stray` equals
  0: spikes outside the window from the delayed 30-degree time to 30 ms after the delayed end
  of expansion. `loom_gf_size_deg` leaves. `loom_active` and `loom_mn9` read the whole trial.
  The loom entry of `PATHS` lists `loom_gf_drive_mv`, `loom_gf_spikes`, `loom_gf_stray` and
  `sugar_gf`.
- **Read before refit.** Run `python reflexes.py` at Shiu's constants for gain 0.7, 0.8, 0.9
  and 1.0, six seeds, real wiring and both nulls, and record the tables in
  `research/shiu-on-malecns.md` "Encoder" before any fit runs. Name whatever is red there.
- **The size rule re-anchors at the GF.** `SIZE_REF` becomes the GF's input count, 16,000.
  The GF is the one cell whose unitary EPSP is measured, and Shiu's value matches it at gain
  1, so the rule scales small cells up and cannot pass the drive check by shrinking the GF.
  `gain` stays 0.2 to 2.0.
- **The refit protocol is otherwise unchanged.** `STUDY = "loom"`, the same `SPACE`, warm
  starts, 600 trials, `FIT_SEEDS`, three wirings and verdicts with unseen seeds. `PARAMS` is
  the real wiring's best. `print_ablation` and `near_bounds` say whether any rule buys
  anything over Shiu's constants. Held-out is unchanged.
- **Rejected.** A peak rate chosen so that the GF fires once, because that moves the fit
  into the encoder. Driving all 311 cells, because the calibrated rates fall below 1 Hz.
  Receptive-field sizes from the papers, because the wiring has them. The inhibitory
  components and the pop-on, because no visual input carries them. A membrane probe in the
  kernels, because the convolution is exact below threshold.

## Success criteria

- `python encoders.py` exits 0 and prints per type the cells recruited above 1%, the
  effective count, the peak rate in Hz, and the direct-drive peak in mV beside the Ache
  target.
- `python -m pytest tests` passes with three new tests: `_raster` honours `scale` on both
  kernels, both loom stimuli are zero after `t_end + DELAY_MS`, and `direct_drive_mv` of one
  100 Hz input onto a cell with one synapse matches the closed-form EPSP train.
- `python reflexes.py` is green on six seeds on the real wiring at Shiu's constants for at
  least one gain in 0.7 to 1.0, and the mixed null is red on `loom_gf_drive_mv` and
  `sugar_mn9`. If the GF stays red, the table and the reason go in "Encoder" and the encoder
  stays as it is.
- `python fit.py` exits 0 with `PARAMS` the real wiring's `loom` best. The gate table, the
  ablation, the verdicts and the held-out scores go in `research/shiu-on-malecns.md` "Fourth
  fit".
- `architecture.md` describes the encoder and where step 8's second half attaches.
  `CLAUDE.md` lists `encoders.py` under Code and Gates. `to-do.md` step 8's loom half reads
  Done and the next step is one line.

## Banned shortcuts

- After the first `reflexes.py` read at Shiu's constants, no encoder constant, window or
  bound changes. If the gate is red, that is the result.
- The amplitudes come from the drive convolution at gain 1, never from a run's spike count.
- The nulls get the same encoder, recruited cells, seeds and `SPACE`.
- `tests/test_gpu.py` builds its own ramp and does not import the encoder.
