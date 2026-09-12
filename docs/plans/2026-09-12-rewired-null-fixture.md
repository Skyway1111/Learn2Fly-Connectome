# Plan: rewired-null fixture (to-do step 2)

Research behind this: `research/shiu-on-malecns.md` (what the step-1 null changes, section
"Null"), `research/community-projects.md` (#15, #17: the readout-carries-the-behaviour failure).

## Goal

One null constructor that keeps every neuron's degrees, synaptic strength and input sign mix,
and only breaks who connects to whom, so that "the null fails" is a claim about the specific
wiring and not about a drained readout. Pinned by a contract test, run by the gate, used
unchanged by every later step.

## Decisions

- **The step-1 null is a confound, so it is replaced, not kept beside the new one.** Permuting
  `post` globally hands each neuron random weights: median signed in-strength moves 139%, MN9's
  excitatory input drops 3,092 to 674 synapses, GF's 10,187 to 2,109. A null that fails because
  the readout lost 80% of its drive tests nothing. `rewired(seed)` keeps its name and signature
  and becomes strength-preserving; no caller changes.
- **Mechanism: permute `post` within rank blocks of edges sorted by signed weight.** Edges are
  sorted by (stratum pair, sign, weight) and `post` is shuffled within consecutive blocks of
  `BLOCK` edges. `ptr` and `weight` are untouched, so out-degree and out-weights are exact;
  `post` is a permutation of itself, so in-degree is exact; blocks never cross a sign, so each
  neuron's excitatory and inhibitory in-strength are preserved to within the weight spread of a
  block. Rank blocks, not exact-value groups, because 1,190 of the 1,358 weight values have
  under 1,000 edges and hold 9% of all synapses: exact grouping would leave the strongest
  edges, the ones that carry the reflexes, in place.
- **Not Maslov-Sneppen swaps.** They avoid multi-edges and self-loops, which the kernel does not
  care about (duplicates sum; the real graph has 101 self-loops, the null 382). They cost a
  numba Markov chain with a 25M-entry hash set and a mixing parameter for a property nobody
  reads.
- **Not a cached artifact.** The null is a pure function of seed, built in seconds from the
  loaded graph. A parquet per seed is a second home for the graph that can go stale.
- **`BLOCK` is one module constant, chosen by measurement.** The smallest block at which fewer
  than 1% of edges keep their original target and the 99th-percentile relative change in
  per-neuron excitatory and inhibitory in-strength is under 5%, measured on the real graph.
- **One optional stratification: `within=` a per-neuron label array.** Each edge keeps its
  (pre label, post label) pair, so with `within=superclass` optic lobe stays wired to optic
  lobe and MN9 still hears central neurons, just random ones. Same code path, one extra sort
  key. It exists to answer one question this step must settle: do the reflexes need the
  micro-wiring, or only the macro-architecture? Any per-neuron label works; `superclass` (27
  values, 516 missing, missing is its own label) is the one the gate uses.
- **The gate reports two nulls this step: mixed and within-superclass.** Both fail, or one
  passes; either way the result is written up in `research/shiu-on-malecns.md`. If the
  stratified null tells the same story as the mixed one on every check, it leaves the gate's
  default run before the step closes. Nothing that does not change a verdict stays in a
  one-minute gate.
- **The gate prints what the null changed**, one line per null: fraction of edges retargeted,
  99th-percentile in-strength deviation, duplicate-edge count. A null whose provenance is
  hidden is the community failure with extra steps.
- **The contract lives in `tests/test_connectome.py`**, on a subgraph of the real graph so the
  weight tail is real. `subgraph` gets its first test in the same file.
- **Protocol for later steps stays where it is.** CLAUDE.md Invariants already say every
  behaviour claim runs the null alongside; `architecture.md` says gates enforce the real
  wiring and report the null. This step gives that rule a constructor worth calling, not a
  new framework.

## Shape

```
connectome.py   BLOCK: int                                   # rank-block size, pinned by measurement
                Connectome.rewired(seed, within=None) -> Connectome
                  post permuted within (pre label, post label, sign, weight-rank block);
                  ptr, weight, neurons shared with self
                Connectome.in_strength() -> (exc, inh)       # float64 [n] each, absolute synapses
                null_report(c, null) -> dict[str, float]     # retargeted, strength_dev_p99, duplicates
reflexes.py     NULLS = {"rewired": lambda c, s: ..., "rewired within superclass": lambda c, s: ...}
                main: real table, then one table and one provenance line per entry of NULLS
tests/test_connectome.py
                rewired: ptr, weight identical; in-degree identical; retargeted fraction;
                  exc and inh in-strength deviation; seed reproducible; seeds differ
                rewired(within=): every edge keeps its label pair
                subgraph: edge set equals the induced edges of the parent
```

`in_strength` is the one place the per-neuron strength is computed; the test, `null_report`
and any later step read it rather than re-deriving it from `post` and `weight`.

## Success criteria

- `python -m pytest tests` passes. On a real subgraph of at least 20,000 neurons,
  `rewired(seed)` returns identical `ptr` and `weight`, identical in-degree per neuron, at least
  99% of edges retargeted, and 99th-percentile relative change in excitatory and inhibitory
  in-strength under 5% among neurons with at least 20 input synapses of that sign. With
  `within=`, every edge keeps its (pre label, post label) pair. Same seed reproduces `post`
  bit for bit; different seeds differ.
- `python reflexes.py` at the pinned gain: the real wiring still passes every check on 3 seeds.
  Two null tables follow, each preceded by its provenance line. The strength-preserving null
  either fails sugar-to-MN9 or loom-to-GF on every seed, or `research/shiu-on-malecns.md`
  records that it passes and what that means for the step-1 claim. Same for the
  within-superclass null.
- `research/shiu-on-malecns.md` "Null" section holds: the three provenance numbers per null,
  both null tables at gain 0.49, the BLOCK measurement that pinned the constant, and the
  verdict on whether the stratified null stays in the gate.
- `benchmarks.md` has a row for `rewired()` wall time on the full graph.
- Whole gate under 90 s with both nulls; under 60 s once the second null is cut, if it is cut.
- `architecture.md` describes the null as built, and its "step 2" attachment note is gone.
  `to-do.md` step 2 reads Done with plan and findings paths.
- `ruff check .` clean. `build_graph.py` counts unchanged.

## Banned shortcuts

- No change to GAIN, populations, stimuli, thresholds or seeds between the real and null runs.
- `BLOCK` is pinned by the measurement above, never by which value makes the null fail.
- Blocks are rank blocks over the sorted edges. Grouping by exact weight value, which leaves
  the heaviest edges in place, is not an acceptable substitute.
- The stratified null is cut only if its verdict matches the mixed null on every check; not
  because the gate got slower.

## Not yet specified

Whether the search loop (step 9) needs a null per candidate or one per search. Nulls that
preserve hemisphere or neuropil, if the superclass null passes and finer strata are needed to
locate where the wiring stops mattering.
