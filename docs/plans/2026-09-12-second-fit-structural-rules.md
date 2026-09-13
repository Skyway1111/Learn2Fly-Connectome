# Plan: second fit, structural rules (to-do step 5)

Research behind this: `research/missing-mechanisms.md` rows 1, 3 and 9, the two rules and the
modulatory scale with their papers and numbers. `research/shiu-on-malecns.md` "Fit", what the
step-3 fit left red and why. `docs/plans/2026-09-12-first-fit-heldout.md`, the protocol this
repeats. `architecture.md` "GPU kernel", where a per-neuron read and a per-run state attach.

## Goal

The step-3 protocol rerun with a seed-averaged objective and four new `Params` dimensions,
three of them per-neuron rules the graph supplies, so that the real wiring meets the gate on
seeds it was never fit to and every fitted dial sits inside its range.

## Decisions

- **The objective is the mean of `reflexes.objective` over stimulus seeds 0-2.** `fit.py`
  makes one `measure_many` launch per seed, 224 runs each at `WIDTH` 32, so the event slice
  per run is unchanged. A candidate that overflows on any seed is a failed trial. Reason: the
  seed-0 optimum did not transfer (`TRAPS.md`), and three launches cost seconds on the GPU.
- **Validation and the gate run seeds 0-5, the fitted three and three unseen.** `reflexes.py`
  defaults to six seeds, nulls included. `fit.py` prints the gate table and held-out for all
  six. Green on 3-5 is the generalisation claim. Green on 0-2 alone is in-sample.
- **Size rule.** Every weight onto neuron j is multiplied by `(SIZE_REF / S_j) ** size_power`.
  `S_j` is the total input synapses of j, the sum of |weight| over its in-edges,
  `Connectome.in_synapses`. `SIZE_REF` is 350, the full graph's median over neurons with
  input, pinned so that `gain` keeps one meaning on every graph: mV per synapse at a median
  cell. `size_power` uniform 0-1, and 0 is the step-3 model. GF's measured 0.05 mV per
  synapse against Shiu's 0.275 implies 0.42-0.45 on GF's 16,051 and 20,684 synapses. A neuron
  with no input gets scale 1. `silenced` shares its parent's `in_synapses`, because anatomy
  does not change when a partner is silenced. `rewired` and `subgraph` compute their own.
- **Depression rule.** Each neuron holds one resource `x` in 0-1, starting at 1. Every step
  `x = 1 - (1 - x) * exp(-dt / tau_rec)`. On a spike the spike carries `release_i = x_i *
  mod_i` and then `x_i *= 1 - release`. Every synapse that spike delivers is `w * release_i`.
  `release` uniform 0-0.9, where 0 is off. `tau_rec` log-uniform 100-2,000 ms, around Nagel
  2015's 0.9 s and above the 125 ms Shih and Lo 2019 needed. Forced spikes deplete too, since
  the sensory synapse is where Nagel measured depression. Rejected: reading `x` at delivery
  time, which the blocked GPU kernel cannot do exactly because phase E runs before the block's
  phase I. Rejected: a lazy update from the last spike step, whose `pow` rounds differently on
  the two kernels and breaks f64 parity.
- **Modulatory scale.** `mod_i` is `modulatory` for the 541 neurons whose `consensus_nt` is
  dopamine, octopamine or serotonin, else 1. Uniform 0-1, and 1 is the step-3 model. It rides
  with the spike in the same factor as `x_i`. The 3,100 "unclear" and 502 untyped neurons
  stay excitatory. Their sign is step 10's dimension.
- **Presynaptic factors travel with the spike. The postsynaptic factor sits on the neuron.**
  CPU: the delay queue holds (neuron, release), and `w` gets `scale[post]` per edge at build.
  GPU: the ring and each event carry the release at state precision. Per-neuron scale columns
  live in one table with one column per distinct `(in_synapses, size_power)` in the batch,
  indexed per run, so a fit batch uploads 32 columns and held-out uploads one. Rejected: an
  (n, B) scale array per run, 7x the memory for the same numbers.
- **`lif.scale(c, p)` is the one home for the size rule and `lif.release_mask(c)` for the
  modulatory mask.** Both kernels read them. The float order per delivered synapse is
  `((float32(weight * gain * w_syn) * inh) * scale_j) * release_i` on both kernels, so f64
  parity stays bit-exact.
- **GF gets a threshold-crossing check.** `loom_gf_size_deg` is the angular size of the disc
  at each GF cell's first spike in the loom trial, averaged over the two cells, 180 for a cell
  that never fires. It passes in 25-60 degrees. The fly's GF spikes once when the disc reaches
  about 40 degrees, invariant across r/v (von Reyn 2014, restated in Chai 2025,
  PMC12115834). On our r/v 40 ms ramp that is 110 ms before collision. `loom_gf_spikes` counts
  over the whole trial, 200-650 ms, because the fly's count is per loom, not per window. At
  `PARAMS` GF fires stray spikes at 15-20 degrees that the 400-550 window never saw.
  `loom_gf` stays as the drive check for the null verdict.
- **Budget 600 trials per wiring, TPE seed 0, `constant_liar`, the same for all three
  wirings.** Ten dimensions against six, and 300 trials reached 0 only twice in six. The
  studies get new names, `f"{wiring} step5"`, in the same `data/fit.db`. The step-3 studies
  stay as the record. Held-out verdict: real beats the fitted null on the mean on at least 4
  of 6 seeds, so `WINS_NEEDED` becomes 4.
- **Unchanged from step 3:** the three wirings at rewire seed 0, `heldout.parquet` and the
  rules in `heldout.py`, the six step-3 dimensions and their ranges, `PARAMS` pinned verbatim
  with `fit.py` exiting nonzero on drift, `anatomical_gain` printed as a prior.

## Shape

```
connectome.py  Connectome.in_synapses: np.ndarray        # (n,) sum |weight| over in-edges; silenced shares parent's
lif.py         Params(+ size_power=0.0, release=0.0, tau_rec=1000.0, modulatory=1.0)
               SIZE_REF = 350.0; MODULATORY = {"dopamine", "octopamine", "serotonin"}
               scale(c, p) -> np.ndarray                 # (n,) float64 postsynaptic factor, 1 where in_synapses == 0
               release_mask(c) -> np.ndarray             # (n,) bool, consensus_nt in MODULATORY
               run(...)                                  # x per neuron, queue of (neuron, release), w *= scale[post]
gpu/batch.h    Consts(+ release, ad, modulatory, scale_col)   Batch(+ x, ring_x, ev_x, scale, mod_mask)
gpu/kernel.cu  build: an event carries its ring_x; integrate: x in registers, release on spike,
               acc += w * scale_j * release
gpu.py         State(+ x)                                # (n, B) T
               _scales(jobs) -> (table (n, C) T, col per run)
reflexes.py    LOOM_T0, LOOM_T_C; loom_size_deg(t_ms) -> degrees
               CHECKS + ("loom_gf_size_deg", ..., (25, 60)); loom_gf_spikes window 200-650
               numbers: first GF spike per cell -> loom_size_deg
               main(seeds=6)
fit.py         SPACE + size_power, release, tau_rec, modulatory; FIT_SEEDS = range(3); STUDY = "step5"
               fit(): objective = mean over FIT_SEEDS of reflexes.objective; FAIL on any overflow
               main(trials=600, seeds=6); WINS_NEEDED = 4
tests/test_lif.py         closed forms on the two-neuron chain: scale by (SIZE_REF/S)^power, the second
                          spike delivers (1 - release) times the recovered x, modulatory factor on a
                          dopamine presynaptic neuron
tests/test_connectome.py  in_synapses exact on the subgraph; silenced shares, rewired recomputes
tests/test_gpu.py         f64 parity with all four fields off identity, subgraph and full-graph gate
                          trials; chaining carries x; the scale table has one column per candidate
```

## Success criteria

- `python -m pytest tests` passes. The Brian2 run is untouched and passes at the defaults,
  which pins the defaults as the step-3 model. f64 parity holds spike for spike with
  `size_power` 0.5, `release` 0.5, `tau_rec` 500 and `modulatory` 0.3 on the sugar subgraph
  and on the full graph's gate trials.
- `python reflexes.py` at the new `PARAMS`: every check in `CHECKS`, with `loom_gf_size_deg`
  and the widened `loom_gf_spikes`, passes on seeds 0-5 on the real wiring. Each null's tables
  print for six seeds.
- `python fit.py`: 600 trials per wiring, the printed best for the real wiring is `PARAMS`,
  exit code 0. No fitted value of the six step-3 dials lies within 2% of its range of a
  bound. A rule fitted to 0 or 1 is printed as such and read in the results as "not needed"
  or "full", not as a failure.
- Real beats the fitted mixed null on held-out mean on at least 4 of 6 seeds. The within-type
  verdict is reported either way. A within-type win is the expected type-level finding
  (`TRAPS.md`), and step 6 answers it.
- `research/shiu-on-malecns.md` gains a "Second fit" section: fitted values per wiring with
  bound flags, the gate table on six seeds, held-out per assay per seed, the verdicts, and
  what each rule bought, measured as the checks that turn red when that one field is set back
  to identity at `PARAMS`. `research/missing-mechanisms.md` rows 1, 3 and 9 point at the
  `Params` field.
- `benchmarks.md`: `measure_many` per candidate with the new state, fit wall per wiring at
  600 trials, gate wall at six seeds, held-out per seed, with commands.
- `architecture.md` describes the two rules in "Kernel" and "GPU kernel" and drops the step-5
  line from "Where the next steps attach". CLAUDE.md gate lines carry the new times.
  `to-do.md` step 5 reads Done with the findings.
- `ruff check .` clean. `build_graph.py` and `build_heldout.py` counts unchanged.

## Banned shortcuts

- No check leaves `CHECKS`, no interval widens and no window moves after any trial has been
  told. The 25-60 degree interval and the 200-650 count window are committed before the first
  `fit.py` run.
- Seeds 3-5 are not in `FIT_SEEDS`, and no candidate is scored on them before `PARAMS` is
  pinned. The trial history in `data/fit.db` is the evidence.
- Nulls get the same `SPACE`, trial count, sampler seed and `FIT_SEEDS`. No null is refit or
  rebuilt after its score is known.
- `SIZE_REF` is not tuned. It is the measured median, pinned once.
- No parity criterion is met by dropping a field from the parity trials or loosening the
  tolerance. A divergence is a kernel bug until it is a proven float32 event.
- `PARAMS` is the best trial verbatim.

## Not yet specified

Conductance-based inhibition, a background Poisson rest rate and the uncertain-transmitter
sign: step 10, rows 2 and 5 of `research/missing-mechanisms.md`. Per-type parameters: only
after a rule fails a held-out target. Whether depression should spare forced sensory spikes,
if the fit drives `release` to 0 because 100 Hz sugar depletes the GRNs to about
`1 / (release * f * tau_rec)` of their strength. That outcome is a finding first.
