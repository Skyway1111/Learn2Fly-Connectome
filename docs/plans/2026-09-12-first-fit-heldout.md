# Plan: first fit and held-out prediction (to-do step 3)

Research behind this: `research/shiu-2024-predictions.md` (the held-out source and how it maps
into MaleCNS), `research/shiu-on-malecns.md` (gate numbers, gain window, both nulls),
`docs/plans/2026-09-12-rewired-null-fixture.md` (what the nulls preserve).

## Goal

A small global parameter set fitted to the reflex gate on the real wiring and, under the same
budget, on both nulls, then scored on four Shiu 2024 assays the fit never saw, so that "the
wiring carries the behaviour" is a claim against equally fitted nulls and not only against
fixed-parameter ablations.

## Decisions

- **Six global dimensions, nothing per type.** `gain` log-uniform in 0.2-1.0, `inh_ratio`
  (inhibitory gain over excitatory) log-uniform in 0.25-4, `tau_m` 10-40 ms, `tau_s` 2-15 ms,
  `refractory` 1-5 ms, `refractory_input` in {drop, accumulate}. `v_th`, `v_rest`, `v_reset`,
  `w_syn`, `delay`, `dt` stay at Shiu's values: threshold distance is degenerate with gain, delay
  is measured biology. A per-type gain would let the within-type null repair MN9's 3,092 versus
  291 split for free, so per-type dimensions wait for step 10.
- **The gate's check table is the objective.** The two known failures become checks:
  `loom_gf_spikes` in 0.5-3 per cell per loom (fly: 1), `weak_mn9` above 0.5 Hz at 20 Hz sugar,
  and `dose_ratio` (weak over strong MN9) under 0.9. Objective = sum over `CHECKS` of the hinge
  distance outside each interval divided by the violated bound (1 when the bound is 0), so a
  candidate meeting every check scores 0 and the objective has no unit. One table is the gate
  and the objective. Nothing is fit that the gate does not print.
- **Loom is a ramp everywhere.** LC4 and LPLC2 fire at 150 Hz times the angular size of a disc
  approaching with l/v = 40 ms, 2 atan((l/v) / (t_c - t)) normalised to 1 at collision t_c,
  then silent. `Stimulus.rate_hz` accepts a per-ms array. GF checks read the 100 ms before and
  50 ms after t_c. Reason: constant 150 Hz on 311 cells pins GF to its refractory ceiling, 270
  Hz real and 266 on the within-type null, so the constant loom cannot discriminate anything.
- **Same optimizer, same budget, per wiring.** optuna `TPESampler(seed=0)`, 300 trials, the
  objective evaluated at stimulus seed 0 so a trial is deterministic. Budget is trial count,
  not wall time, so a slow ignited candidate cannot buy a wiring fewer trials. Studies live in
  `data/fit.db` so a run resumes. optuna 4.8 is installed. No new dependency.
- **Three wirings:** real, `rewired(0)`, `rewired(0, within=type)`. One null instance each.
  Fitted params are validated on stimulus seeds 0-2. Per-rewire-seed fits belong to step 11.
- **The real wiring's best trial is pinned verbatim as `reflexes.PARAMS`**, replacing `GAIN`.
  `fit.py` exits nonzero when its real-wiring best differs from `PARAMS`, as `gain_fit.py` did
  for the window. Both nulls still run at `PARAMS` in the gate. The fixed-parameter ablation
  stays and the fitted-null comparison is added.
- **`gain_fit.py` goes.** The fit subsumes the behavioural window. `anatomical_gain` moves into
  `fit.py` and is printed beside the fitted gain as a prior, not enforced.
- **Four held-out assays, binary outcomes, Shiu's rules, experimental ground truth.**
  A. Screen: 99 split-GAL4 types (`research/shiu-2024-predictions.md`), each at 50 Hz for
  500 ms. Extension predicted when MN9 fires at all. Truth: PER fraction above 0. Balanced
  accuracy, because 86 of 99 are negative.
  B. Required: the 10 Shiu 2022 sugar-circuit types, each silenced under 100 Hz sugar. Required
  when MN9 is at or under 80% of the unsilenced run. Truth: Shiu 2022. Balanced accuracy.
  C. Grooming: JO-CE types at 150 Hz make aBN1 and aDN1 fire; JO-F types at 150 Hz leave aBN1
  silent. Three outcomes.
  D. Ir94e: LB1e at 100 Hz with 20 Hz sugar halves MN9; with 100 Hz sugar it does not. Two
  outcomes.
  Summary score = mean of the four balanced accuracies. Every assay is reported per wiring per
  seed. Water assays are out: MaleCNS has no water GRN subtype.
- **Ground truth is a built artifact.** `build_heldout.py` reads the xlsx, the pickle and the
  v783 annotations and writes `data/shiu-2024/heldout.parquet` (assay, condition, MaleCNS types,
  expected), printing counts the research doc pins, as `build_graph.py` does for the graph.
- **Silencing is a wiring view.** `Connectome.silenced(idx)` returns the graph with the
  out-weights of `idx` zeroed, `ptr` and `post` shared, which is what Shiu's `silence()` does.
- **The claim is a hypothesis the results doc settles either way.** Real wiring beats each
  fitted null on summary score on at least 2 of 3 seeds. A null that wins is a finding about
  what the wiring contributes at this level of description, written up, not tuned away.

## Shape

```
lif.py            Params(gain, inh_ratio=1.0, ...)          # inhibitory weights scale by gain * inh_ratio
                  Stimulus.rate_hz: float | np.ndarray      # per-ms rates over [t0_ms, t1_ms)
connectome.py     Connectome.silenced(idx) -> Connectome    # out-weights of idx zero; ptr, post shared
reflexes.py       PARAMS = lif.Params(...)                  # real wiring's best trial, pinned by fit.py
                  loom(neurons, t_c) -> Stimulus            # angular-size ramp, 150 Hz at t_c
                  CHECKS  + loom_gf_spikes, weak_mn9, dose_ratio; KNOWN_FAILURES keeps sugar_wall_s
                  measure(c, p, seed) -> dict; checks(m) -> list[Check]; objective(m) -> float
build_heldout.py  xlsx + sez_neurons.pickle + v783 annotations -> data/shiu-2024/heldout.parquet
heldout.py        score(c, p, seed) -> DataFrame[assay, condition, expected, predicted, value]
                  summary(df) -> dict[assay, float] plus "mean"   # balanced accuracy per assay
fit.py            SPACE; fit(c, name, trials) -> Params     # optuna study in data/fit.db, resumable
                  main(trials, seeds): fit real and both nulls; print fitted params and objective
                    per wiring, anatomical gain, held-out table per wiring per seed, verdict per null
tests/test_lif.py         inh_ratio and array-rate closed forms on the two-neuron chain
tests/test_connectome.py  silenced: ptr, post identical; weights zero on idx rows, unchanged elsewhere
```

`measure` is the one place gate trials run. `fit.objective` and the gate both read its dict.
`heldout.score` is the one place assay conditions become stimuli. Nothing in `fit.py` reads
`heldout.parquet` during a fit.

## Success criteria

- `python -m pytest tests` passes with the new pins. The Brian2 run is unchanged.
- `python build_heldout.py` prints the counts in `research/shiu-2024-predictions.md`: 99 screen
  types with 13 positives, 10 silencing types with 7 required, the JO-CE and JO-F type lists,
  LB1e for Ir94e.
- `python reflexes.py` at `PARAMS`: the real wiring passes the twelve step-1 checks on 3 seeds
  under the ramped loom. Each new check the fit meets on 3 seeds is gated. One it does not is
  printed with its value and named as unmet in the results section.
- `python fit.py`: 300 trials per wiring under one sampler seed. Prints per wiring the best
  objective, its params, the anatomical gain, the held-out table per assay per seed, the summary,
  and one verdict line per null. Exits nonzero if the real wiring's best is not `PARAMS`.
- `research/shiu-on-malecns.md` gains a "Fit" section: fitted params and objective per wiring,
  the gate table at `PARAMS`, held-out per assay per wiring per seed, the verdict per null, and
  what unmet checks say about the global LIF class.
- `benchmarks.md`: fit wall per wiring, held-out wall per wiring per seed, with commands.
- `architecture.md` describes the fit and held-out modules and drops its step-3 note. CLAUDE.md
  gates list `fit.py` and `build_heldout.py` and drop `gain_fit.py`. `to-do.md` step 3 reads Done.
- `ruff check .` clean. `build_graph.py` counts unchanged.

## Banned shortcuts

- No held-out type list, rate, window, rule or threshold changes after any held-out score has
  been seen. `heldout.parquet` and `heldout.py` are committed before the first `fit.py` run.
- Held-out truth comes from experiment columns only: PER fractions, Shiu 2022 required, imaging.
  Never from Shiu's model rate columns.
- Nulls get the same `SPACE`, objective, trial count, sampler seed and stimulus seed as the real
  wiring. No null is refit, reseeded or rebuilt after its score is known.
- No check leaves `CHECKS` because the fit cannot meet it.
- `PARAMS` is the best trial verbatim, not rounded or nudged afterwards.
- The screen is scored by balanced accuracy, never by accuracy.

## Not yet specified

Water assays, pending a water GRN subtype in MaleCNS. Uncertain-transmitter sign as a
dimension (edges from unknown-NT neurons zeroed or kept). Whether step 11 fits a null per
rewire seed. A second screen rate if 50 Hz turns out too easy for every wiring.
