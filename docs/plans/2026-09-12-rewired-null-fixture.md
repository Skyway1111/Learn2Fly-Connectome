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
- **Mechanism: a weight-stratified directed configuration model.** Edges are sorted by
  (stratum pair, sign, weight, random key) and `post` is shuffled within consecutive blocks of
  `BLOCK` edges. `ptr` and `weight` are untouched, so out-degree and out-weights are exact;
  `post` is a permutation of itself, so in-degree is exact; blocks never cross a sign, so each
  neuron's excitatory and inhibitory in-strength are preserved to within the weight spread of a
  block. Rank blocks, not exact-value groups, because 1,190 of the 1,358 weight values have
  under 1,000 edges and hold 9% of all synapses: exact grouping would leave the strongest
  edges, the ones that carry the reflexes, in place.
- **The random key below weight is required.** 59% of edges have weight 1 or 2 and the CSR
  is (pre, post)-ordered, so a stable sort leaves each neuron's equal-weight edges contiguous
  and a block permutes a neuron's targets among themselves. Measured: with a stable tie-break
  39% of null edges at BLOCK 100 and 9% at BLOCK 1,000 are edges of the real graph, while the
  per-position "same target" fraction reads 1%. The honest measure is the fraction of null
  (pre, post) pairs present in the real edge set, and it is the one reported.
- **Not Rubinov and Sporns 2011 `null_model_dir_sign`.** It builds a Maslov-Sneppen topology
  then rank-reassigns weights to fit strengths, which costs a numba Markov chain with a
  25M-entry hash set to avoid multi-edges the kernel does not care about (duplicates sum; the
  real graph has 101 self-loops, the null 382). The block permutation keeps out-weights exact
  and runs in seconds.
- **Not a cached artifact.** The null is a pure function of seed, built in seconds from the
  loaded graph. A parquet per seed is a second home for the graph that can go stale.
- **`BLOCK` = 100, the largest power of ten whose strength-weighted 99th-percentile relative
  change in per-neuron excitatory and inhibitory in-strength is under 5% on the full graph.**
  Weighted by each neuron's real in-strength of that sign, so the number reads "99% of synapses
  land on neurons whose in-strength moved less than this". An unweighted percentile over
  neurons is dominated by the 88% whose blocks swap a weight-1 edge for another and read 1.3%
  at 1,000 while MN9 moved 12%. Measured, exc and inh: 0.6% and 1.6% at 100, 3.0% and 10.2% at
  1,000, 8.0% and 25.6% at 10,000. Larger blocks randomise the weight tail harder (direct
  loom-to-GF synapses surviving: 177 at 100, 132 at 1,000, real 11,224), so the block is the
  largest the strength bound allows, not the smallest that clears a retargeting threshold.
- **One optional stratification: `within=` a per-neuron label array.** Each edge keeps its
  (pre label, post label) pair; strata smaller than `BLOCK` are one block, so the strength
  bound holds for the mixed null only and stratified nulls report their own deviation. Same
  code path, one extra sort key.
- **The gate brackets the reflexes with two nulls: mixed and within-type.** The mixed null is
  the fixture every later step runs. On the step-1 reflexes it cannot pass (a 77-to-2 path in a
  165k-node graph does not survive rewiring; LB3 convergence on its top target falls from 1,230
  to about 100 synapses), so here it is the negative control. It becomes informative later,
  when readouts are trained and a random reservoir can carry the behaviour. The within-type null
  keeps every type-to-type synapse count (loom-to-GF stays 11,224) and is the positive control:
  if it passes, the reflexes live at the cell-type level of description, which is what step 8's
  per-type parameters assume; if it fails, hemisphere or individual identity matters and step 8
  has to know. `within=superclass` is rejected: the heavy tail of the (visual_projection,
  descending_neuron, +) stratum is mostly loom-DN edges, so it retains 35-39% of loom-to-GF
  synapses and a pass would read as "macro-architecture suffices" when it is weight-tail leakage.
- **One verdict per reflex per null, on the readout's whole check list.** The step-1 gate
  collapsed sugar-to-MN9 and loom-to-GF into one "fails either" line, which hides the likely
  case of one passing and one failing. A reflex is the drive check plus the checks that say
  the readout is silent otherwise (`Path.checks`); the verdict counts seeds passing all of
  them and seeds passing the drive check alone. A null brain that ignites fires MN9 under
  sugar, under loom and after sugar ends, and the drive check alone would call that a pass.
- **The gate prints what each null changed.** One provenance line per null: fraction of null
  edges present in the real edge set, weighted 99th-percentile in-strength deviation per sign,
  duplicate-edge count, self-loops. Then per reflex: direct synapses from stimulus population
  to readout and the readout's excitatory in-synapses per cell, real vs null, so any verdict is
  read against how much of the direct path the null kept and whether the readout is starved.
- **The contract test pins exact invariants only.** `ptr`, `weight`, in-degree, label pairs
  under `within=`, seed reproducibility, on a real subgraph. The strength deviation and edge
  overlap are full-graph numbers and live in the gate's provenance line, not in a test on a
  subgraph with 1.5% of the edges and a thin tail. `subgraph` gets its first test in the same file.
- **Protocol for later steps stays where it is.** CLAUDE.md Invariants already say every
  behaviour claim runs the null alongside; `architecture.md` says gates enforce the real
  wiring and report the null. This step gives that rule a constructor worth calling, not a
  new framework.

## Shape

```
connectome.py   BLOCK = 100                                  # rank-block size, see Decisions
                Connectome.rewired(seed, within=None) -> Connectome
                  post permuted within (pre label, post label, sign, weight-rank block),
                  random tie-break; ptr, weight, neurons shared with self; `within` is any
                  per-neuron label array, factorized inside
                Connectome.in_strength() -> (exc, inh)       # float64 [n] each, absolute synapses
                Connectome.edge_overlap(other) -> float      # fraction of other.edges present in self
                null_report(c, null) -> dict[str, float]     # overlap, exc/inh_dev_p99, duplicates, self_loops
reflexes.py     NULLS = {"rewired": None, "rewired within type": "type"}   # name -> neurons column
                PATHS = [Path(label, stimulus, readout, checks), ...]    # checks: drive first
                main: real table; per null: provenance line, direct-path and readout in-strength
                  lines per PATHS entry, check table, one verdict line per reflex
tests/test_connectome.py
                rewired: ptr, weight identical; in-degree identical; seed reproducible; seeds differ
                rewired(within=): every edge keeps its label pair
                subgraph: edge set equals the induced edges of the parent
```

`in_strength` and `edge_overlap` are the one place each number is computed; the gate, the
provenance line and any later step read them rather than re-deriving from `post` and `weight`.

## Success criteria

- `python -m pytest tests` passes. On a real subgraph of at least 20,000 neurons,
  `rewired(seed)` returns identical `ptr` and `weight` and identical in-degree per neuron;
  with `within=`, every edge keeps its (pre label, post label) pair; same seed reproduces
  `post` bit for bit; different seeds differ.
- `python reflexes.py` at the pinned gain: the real wiring still passes every check on 3 seeds.
  For the mixed null the provenance line shows under 2% of its edges in the real edge set and a
  weighted 99th-percentile in-strength deviation under 5% for each sign. Each null's table is preceded by its
  provenance line and its two direct-path lines and followed by one verdict per reflex.
- `research/shiu-on-malecns.md` "Null" section holds: both nulls' provenance and direct-path
  numbers, both check tables at gain 0.49, the BLOCK measurement, and the verdict per reflex per
  null with what it means for step 8.
- `benchmarks.md` has a row for `rewired()` wall time on the full graph. Whole gate under 90 s.
- `architecture.md` describes the null as built, and its "step 2" attachment note is gone.
  `to-do.md` step 2 reads Done with plan and findings paths.
- `ruff check .` clean. `build_graph.py` counts unchanged.

## Banned shortcuts

- No change to GAIN, populations, stimuli, thresholds or seeds between the real and null runs.
- `BLOCK` is set by the strength bound above, never by which value makes a null pass or fail.
- Blocks are rank blocks over the sorted edges with a random tie-break. Grouping by exact
  weight value, or a stable sort, is not an acceptable substitute (Decisions, second and
  third bullets).
- Edge overlap is measured as null (pre, post) pairs present in the real edge set, never as
  per-position equality of `post`.

## Not yet specified

Whether the search loop (step 9) needs a null per candidate or one per search. Strata between
type and mixed (hemisphere, neuropil), if the type null passes and the mixed null fails and a
later step needs to locate where the wiring stops mattering.
