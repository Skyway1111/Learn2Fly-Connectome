# Plan: the search space (to-do step 8)

Research behind this: `docs/handoffs/2026-09-13-step7-read-astra.md` items 3 to 6 and the
revised order. `research/physiology-by-family.md` "What each rule bought" and "Nagel 2015's
final model". `research/causal-propagation.md` "Observation model". `research/gf-waveform.md`
"Verdict". `research/optic-lobe-polarity.md` "Results". `research/kenyon-cell-benchmark.md`.
`research/missing-mechanisms.md` rows 1, 2, 3, 5 and 6.

## Goal

The model class step 13 searches over, where each mechanism fixes a named step-7 failure and
is scored on a recording it never saw: the encoder and the propagation readout no longer
carry filtering or readout errors that pass as mechanism; every trial starts from a measured
baseline state; synapses are conductances, strength follows input resistance, excitability
is read per family and tested on Inada 2017's withheld figures; a graded optic lobe is
scored against Currier 2025 beside it; `fit.SPACE` and `PARAMS` are rewritten from the
result. Four parts in order, 8a to 8d. Each closes with its research note and a green gate.

## Decisions

### 8a. Stimulus and readout, no model change

- **The encoder's rates are Ache's components deconvolved.** Ache eq 3 and 4 are GF voltage,
  so `encoders.rates(loom, p)` returns per type the rate whose EPSP train at `p` reproduces
  the weighted component on the recruited synapses: `V + (tau_m + tau_s) V' + tau_m tau_s V''`
  over the unitary peak, clipped at zero. `K` holds the component amplitudes in mV, Ache's
  `C` times `W`. The delay is per type and minus `p.delay`: LC4 19 ms as measured, LPLC2 0 ms
  because the recorded LPLC2 peak sits at the undelayed 42-degree time (`TRAPS.md`). The
  clipped residual per component and speed, what no non-negative rate makes through this
  membrane, is a printed observable of `waveform.py` and the claim about the GF's kinetics.
  `python encoders.py` pins the residuals.
- **7a reruns unchanged otherwise.** The drive column equals the component by construction;
  the simulated GF column is the prediction.
- **The propagation readout saturates and is fit on the self pairs' dose curves.**
  `CALCIUM` becomes `SATURATION = (amplitude, half_pulses)`: integNorm is `A s / (s + s_half)`
  with `s` the spikes per cell over the window, fit on the five self pairs at 1, 5, 10, 20
  and 30 pulses, 25 points, R2 printed; `THRESHOLD` stays pinned on the training pairs.
  `SPIKES_PER_PULSE` stays 1, reported as a sweep over 0.5, 1, 2 and 4, since the self curves
  cannot separate it from `s_half`.
- **Overflow is censored.** A run past a cap returns the spikes recorded to that time and a
  `censored` flag. Scoring ranks a censored value above every uncensored one and prints it as
  `> x`; a dose or drug ratio with a censored term prints as a bound. Nothing is infinite.
- **Drugs run at the recorded 30 pulses.** `connectome.blocked(nts)` takes a fraction per
  transmitter. Picrotoxin keeps 0.43 of each GABA weight and none of glutamate, the GABA-B
  share read from Inada 2017 Fig 5C (PTX leaves 0.6 of APL's inhibition, PTX plus CGP 0.3).
  The full deletion stays as the stability stress test on its own row.
- **Recruitment stays whole-population**, as the paper stimulated. Nothing to read.

### 8b. Baseline state, depression where it has evidence

- **Every trial starts from a baseline state.** `lif.baseline(c, p, seed)` runs `BASELINE_MS`
  under `SPONTANEOUS`, spontaneous rates per sensory class read from recordings (ORN, GRN,
  JO, thermo and hygro) and pinned with sources in `research/physiology-by-family.md`
  "Baseline"; central neurons get no forced rate. Its `State` (v, g, x, ring) starts every
  gate trial, held-out condition, waveform and propagation run: `State` chaining on the GPU,
  a state argument on `lif.run`. `rest_net_hz` and `quiet_net_hz` become windows around the
  baseline network rate at the same seeds, so rest is the measured operating point and
  quiescence is the return to it. Suppressibility is tested where it is recorded: the eight
  inhibitory propagation pairs and GL-N1 to L-Ei, now nonzero from baseline, committed in the
  research note before the rescoring.
- **Depression per presynaptic family.** `release` and `tau_rec` become per-neuron arrays
  from `DEPRESSION`, a class to (release, tau_rec) table read from recordings: ORN from Nagel
  2015's fast component, LN from Nagel and Wilson 2016, identity elsewhere. `Params.release`
  and `tau_rec` are the value for families without a recording, a search dimension. One
  mechanism, `lif.by_family(c, table, default)`, turns a class table into a per-neuron
  array; 8c reuses it. Both kernels read per-neuron recovery factors. `State` is unchanged.

### 8c. Conductance synapses, excitability per family, two benchmarks

- **Synapses are conductances with reversal potentials.** `g` splits into `g_e` and `g_i`:
  `dv/dt = (v_rest - v + R_i (g_e (E_E - v) + g_i (E_I - v))) / tau_m`, `E_E` and `E_I`
  constants in `lif.py` from recordings, exponential Euler over `dt` with the conductances
  frozen within the step, Brian2 on the same method in the parity test. Every synapse adds
  `G_SYN * gain`, one conductance for the whole brain (Moreno-Sanchez 2024's 0.27 nS, Nagel
  2015's 0.28 nS), `inh_ratio` the inhibitory conductance's ratio. The cell's input
  resistance sets the voltage: `R_i = R_REF * (SIZE_REF / in_synapses_i) ** size_power`,
  with `size_power` a log-log fit to the recorded input resistances of at least four
  families (GF, PN, KC, T4), pinned with its R2, no longer a dial. `w_syn` goes.
- **Modulation as state.** Spikes from `MODULATORY` neurons land in a slow per-neuron state
  `m` with `TAU_MOD` instead of `g`. Nothing reads `m` in this step; step 10 does.
  `Params.modulatory` goes.
- **Excitability per family, read, never fit.** `v_th` and `tau_m` per neuron through
  `by_family`: the KC classes from Inada 2017 Fig 2C (a'/b' -44, a/b -39, g -36 mV against
  -60 held), PN from Kazama and Wilson 2008 and Gouwens and Wilson 2009, GF from Mu 2014 and
  Moreno-Sanchez 2024, the global value elsewhere. The tables live in `lif.py` with sources.
- **Graded units.** A per-neuron `graded` mask, APL in it. A graded cell never crosses
  threshold; once per `delay` block it emits one ring event whose factor is its rectified
  drive `(v - v_rest)+ / V_GRADED` over its out-edges, on the factor path a depressed spike
  already uses. `V_GRADED` is a constant.
- **`kenyon.py` is the Inada 2017 benchmark.** Facts and the calibration split:
  `research/kenyon-cell-benchmark.md`. Calibration: Fig 2B's rate against membrane potential
  per class under current injection checks `v_th`, `R_i` and `tau_m` together; Fig 1D and
  S1G check `G_SYN * R_KC` at the recorded PN rate. Predicted and committed before
  `build_kenyon.py` digitizes the figures: the summation slope 0.85 and its holding-potential
  dependence (Fig 1G, 1I); excitation then inhibition in a connected KC and pure inhibition
  in an unconnected one under the 13 Mz19 PNs at 200 Hz (Fig 3B, 3D, 3E); the offset per KC
  spike by class (Fig 4C, -0.2, -1.1, -0.1 mV per spike); equal APL-to-KC inhibition across
  classes (Fig 5D); the PTX share (Fig 5C). Voltage and spike observables are scored apart
  against the recorded SEM. The wiring-only table, KC-to-APL and APL-to-KC synapses per cell
  by class, is committed first as the anatomical prediction of Fig 4C and 5D.
- **`graded.py` is the optic-lobe benchmark.** A rate model in torch on
  `connectome.subgraph` of the optic-lobe superclasses, 103,268 cells and 12.5M edges:
  `tau dv/dt = -v + R_i W f(v) + I`, the kernel's `G_SYN`, `R_i`, `E_E` and `E_I`, `f` a
  rectifier around an operating point `V0`, photoreceptors driven by luminance. The three
  global constants `tau`, `V0` and `gain` are fit on the lamina's flicker, L1 to L5, the
  first synapse. Everything from the medulla on is predicted: the last-lobe sign against
  `polarity.parquet` with the wiring floor recomputed on the same types, and the flicker
  phase and modulation depth at the four frequencies per type. No camera: the centre filter
  is predicted under full-field noise and labelled so. The camera and the coupling into the
  kernel are step 9's.

### 8d. The search space

- `fit.SPACE` holds the class's global dials and nothing per type: `gain`, `inh_ratio`,
  `tau_s`, `refractory`, `refractory_input`, and `release` and `tau_rec` for the families
  without a recording. `size_power`, the `by_family` tables and the reversal potentials are
  pinned reads. A refit pins `PARAMS`. The verdict is every benchmark at once: gate,
  held-out, waveform, propagation, kenyon, graded.
- **The preference order is where a number lives.** A rule from the graph (`R_i`), a global
  constant (`SPACE`), a per-family value from a recording (`by_family` with a source), never
  a fitted per-type parameter.
- **Rejected.** Two-resource depression, until the baseline state leaves a named drive
  failure. A GABA-B time constant, until 8c's Fig 5C miss is measured. Graded optic-lobe
  units inside the kernel: 103k graded cells cost a block-wide delivery every 1.8 ms and
  step 9 decides the coupling. Fitting anything on a withheld figure. Ache's inhibitory
  components. Any change to the wiring.

## Success criteria

- 8a: `python encoders.py` pins `K` in mV and the residuals; `waveform.py` prints the residual
  per component and speed; `propagation.py --fit` pins `SATURATION` on 25 self-pair points
  with R2 printed; no `inf` in any table, every censored value flagged; picrotoxin at
  fraction and at deletion are two rows. `research/gf-waveform.md` and
  `research/causal-propagation.md` carry the rescored tables under "After 8a".
- 8b: `research/physiology-by-family.md` "Baseline" lists `SPONTANEOUS` with a source per
  class; the gate reads the baseline windows and is green on six seeds; the inhibitory-pair
  table is in a commit before the rescoring; `tests/test_gpu.py` pins a chained baseline
  start spike for spike in f64.
- 8c: `tests/test_lif.py` pins the conductance kernel against Brian2 exponential Euler on the
  sugar subgraph, spike for spike, with a graded cell and the modulatory state; f64 GPU
  parity holds. `size_power` prints with its fit; if R2 is under 0.9 the rule is reported as
  failed, the exponent stays at 7c's value and the failure is named. The wiring table and the
  prediction table sit in `research/kenyon-cell-benchmark.md` in commits before
  `build_kenyon.py` exists. `research/optic-lobe-polarity.md` "Graded" reports balanced
  agreement on the medulla-on types beside the wiring floor on the same types, and the
  flicker phase per frequency.
- 8d: `python fit.py` exits zero on the new `SPACE`; `python physiology.py` runs every
  benchmark on `PARAMS` in one table; `to-do.md` step 8 reads Done with the numbers;
  `CLAUDE.md`, `architecture.md` and `benchmarks.md` (kernel cost after the split) are
  current; traps appended.
- Throughout: every prediction table sits in a commit that predates the script that reads
  its targets.

## Banned shortcuts

- No constant in a `by_family` table, `E_E`, `E_I`, `G_SYN`, `SATURATION` or `SPONTANEOUS`
  is chosen by looking at a benchmark's targets. Each has a paper and a figure beside it.
- The baseline windows come from the baseline run, never from what lets a candidate pass. An
  ignited state is not a baseline.
- The deletion stress test is never reported under the picrotoxin name. A censored run is
  never reported as a number without its flag.
- The graded model's three constants are fit on the lamina only. The medulla-on score is
  computed once.
- `size_power` is fit to recorded input resistances only, never to a benchmark.

## Not yet specified

- Two-component depression, GABA-B as a second inhibitory time constant, APL as
  compartments: each waits on a named miss from 8b or 8c.
- The `SPONTANEOUS` values, the input-resistance table and the PN and GF thresholds: read
  in 8b and 8c from the named papers and pinned then.
- Step 9's coupling of `graded.py` into the kernel.
