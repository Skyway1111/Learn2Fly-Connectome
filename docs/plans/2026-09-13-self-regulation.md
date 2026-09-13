# Plan: self-regulation, the operating point as an output (to-do step 9)

Research behind this: `to-do.md` step 9 (the sources, the withheld lists and the
falsification per part, not restated here), `research/gain-wall.md`,
`research/2026-09-13-project-review.md` findings 1 to 6 and 9, `research/physiology-by-family.md`
"Corrections after Astra's read", `research/kenyon-cell-benchmark.md` "Prediction and score".

## Goal

One frozen model whose per-neuron operating point is derived, never searched: the two data
errors fixed, inhibition by receptor route, every recorded family at one coherent operating
point, and one controller run to its fixed point only if the wall remains. The regulated real
wiring rests at the recorded rates, feeds and escapes at a gain near Tobin's, predicts the
withheld physiology within its spread and beats the regulated null.

## Decisions

### Throughout

- **Order and stop rule.** 9a, 9b, 9c, 9d. 9c's controller runs only if the static read
  leaves the wall; 9d only for a named failure. Each part closes with a prediction committed
  before its evaluation data is opened, its research note and green gates. Development
  checks (the 13 families, the target rates, the Kenyon figures already opened) never enter
  a verdict.
- **One reference frame,** junction-potential uncorrected, as Shiu's, Inada's and Kazama's
  are. A corrected study's values shift by its stated junction potential before they enter
  a table. Every table row carries its study and frame.
- **Anatomy apart from transmission.** `in_synapses` is anatomy from the full graph, so
  `subgraph` keeps the parent's counts, as `silenced` does (finding 6); `graded.py`'s numbers
  are re-reported under the kept counts, not gated. Effective transmission is a per-edge
  route, `ROUTES`, keyed by (pre family, post family): the fraction of an edge's conductance
  on the fast route and on the slow one. It is the one home for 9a's KC-to-KC zero and 9b's
  GABA-B shares, and a null reads it by the endpoints' families on its own edges.
- **The baseline lasts five times the slowest time constant,** at least `BASELINE_MS`. The
  gate prints the network rate over the last two 200 ms baseline windows as the stationarity
  check.
- **Per-neuron values** are a family read through `by_family` or a rule's output, never a
  fit per neuron. A null runs under the same rule and constants on its own wiring.

### 9a. Two data fixes

- **The resistance rule is `R = A / N`.** Exponent 1, the R x N invariant. `A` is the
  geometric mean of R x N over `R_IN`, printed with its RMS log10 error, all calibration.
  In `R_IN` the three KC entries become one at 10 GOhm and APL enters at 120 MOhm. A recorded
  family takes its recording through `by_family`, as `V_TH` does, and the rule fills the
  rest. `Params.size_power`, `SIZE_POWER`, `R2_NEEDED` and the GF anchor go.
- **KC-to-KC fast excitation is zero** through `ROUTES`; the graph and `in_synapses` stay.
  The calyx split waits on the synapse-point file and is done only if Fig 1 or Fig 3 move
  the wrong way.
- **The prediction** goes into `research/kenyon-cell-benchmark.md` "After 9a" before the
  rerun: the direction and size of change of every APL row, the KC rest rate, and the family
  and gain the brain ignites at under `reflexes.py --gain` over a gain grid fixed in the note.

### 9b. Inhibition by receptor, on the antennal lobe first

- **The local experiment** is `operating.antennal_lobe(c)`: the ALPN, ALLN, ALIN and ALON
  classes and the olfactory ORNs, plus every neuron presynaptic to them as a forced boundary
  cell, ORNs at `SPONTANEOUS` and the rest at 0 Hz by default, their share of the lobe's
  input synapses printed. The lobe's families sit at 9c's `FAMILIES` operating point.
- **One new synaptic state, `gb`,** GABA-B on both kernels: a conductance at `E_K` -97 mV
  with a time constant per postsynaptic family, read two ways. On a spiking cell it is a
  postsynaptic conductance. On a forced sensory terminal it divides release,
  `x_i / (1 + gb_i / PRE_HALF)`, on the factor path depression already uses, so presynaptic
  inhibition of ORN release is the LN-to-ORN edges the graph carries, given a meaning.
  `PRE_HALF` is one constant with a source.
- **Shares and time courses come from traces.** `build_receptors.py` digitizes the
  PTX-resistant remainder of Wilson and Laurent 2005's PN and LN traces and Inada 2017 Fig 4B
  and 5C into `data/receptors/gabab.parquet`. A single exponential per target family gives
  `ROUTES`'s slow share and `GABA_B`'s tau, each printed with its fit residual.
- **Three mechanisms, one at a time,** as three settings of `ROUTES`: the fast conductance
  alone, fast plus postsynaptic GABA-B, fast plus presynaptic. Each runs over a gain grid
  fixed in advance up to the physiological gain, the gain at which the unitary ORN-to-PN
  EPSP probe in the DM6 PN reads Kazama and Wilson 2008's 6.2 mV. The local score is the PN
  and LN rest rates against the recorded spread, the unitary EPSP and its depression under
  trains. Withheld locally: Bhandawat 2007's ORN-to-PN rate transform, digitized after the
  prediction is committed. A mechanism enters the full model only if it passes locally.

### 9c. The operating point, static first, then one controller at a time

- **`FAMILIES` replaces `V_TH` and `TAU_M`.** Per family: rest, threshold, reset, membrane
  constant, study and frame, read together. `Params.v_rest`, `v_th`, `v_reset` and `tau_m`
  are the defaults, with the default threshold 20 mV above rest. The kernels gain a
  per-neuron rest field.
- **The static run** is the gate's rest, sugar and quiet trials on the full graph over the
  gain grid, with 9a and 9b in place. A window where the antennal lobe rests at the recorded
  rates and MN9 fires 5 Hz or more under sugar at 100 Hz ends the part without a controller.
- **The controller is an outer loop, not kernel state.** `operating.py` runs the mixture as
  one GPU batch over the six seeds, measures each neuron's rate over the unstimulated
  windows, and moves `d_i`, the threshold distance, one multiplicative step toward its
  family's target with one constant `ETA` and bounds. It repeats until the largest step
  falls under a tolerance. The fixed point is frozen and cached per (tag, wiring key), and
  `Params.operating` names the tag, so every benchmark reads it through `rules` unchanged.
  The recorded thresholds are unpinned and become development checks. The second
  controller, an inhibitory scale `s_i`, runs separately under the same law, never beside `d_i`.
- **The mixture** is rest, sugar at 100 and 20 Hz and one odour at Hallem and Carlson 2006's
  recorded ORN rates over the Or set that maps to MaleCNS ORN types. No loom, no bitter
  (`CLAUDE.md` "Model welfare"). The error is read over unstimulated windows only, so the
  evoked share is zero and stated so. A censored trial counts as its cap rate.
- **Targets** are the recorded rest rates: PN 4.6, LN the mean of its two recordings, KC 0.1,
  ring neurons 5, DNs 0 Hz, and every other family the median of those. MBON-a3 and WL-L
  never enter the table.
- **The perturbation** the rule was not built on: APL over-activated for a run of iterations
  then released (compensation) against APL silenced (little), the direction committed first.
- **The null** is each of `NULLS` regulated on its own wiring under the same constants and
  iteration budget.

### 9d. A fit over the rule's constants only

- `fit.SPACE` holds `ETA`, the bounds, `PRE_HALF` and gain, nothing per family. A censored
  trial scores a penalty above every uncensored objective, never FAIL. The study's state
  counts print before a resume (`TRAPS.md`).

### Rejected

In-kernel homeostasis: the same fixed point at the cost of kernel state on both sides. A
slow potassium conductance in place of KC-to-KC excitation (finding 1). GABA-B from an
analysis window (finding 2). Two controllers under one target (finding 3). Depression on
every synapse as the feedback: it starves the forced drive (7c). Any change to the wiring.

## Shape

- `lif.py`: `R_IN`, `resistance(c)`; `FAMILIES`, `ROUTES`, `GABA_B` (tau per family, `E_K`),
  `PRE_HALF`; `conductances(c, p)` returns the fast and slow per-edge nS; `rules(c, p)` adds
  `v_rest` and reads `p.operating`; `Params.operating`.
- `operating.py`: `antennal_lobe(c)`, `unitary_epsp(c, p)`, `physiological_gain(c)`,
  `mixture(c, p, seed) -> list[Job]`, `iterate(c, p, seeds) -> np.ndarray`,
  `fixed_point(c, p)` (cached), `perturb(c, p, seeds)`, `print_local`, `print_static`.
  `python operating.py` rebuilds the cache, nonzero unless the per-family summary matches
  the pinned one.
- `build_receptors.py` writes `data/receptors/gabab.parquet` and prints the per-family fits.
- `gpu/kernel.cu`, `batch.h`: `gb` in the state, two edge weight columns, the rest field.
- `tests/test_lif.py`: `gb` against Brian2 on a chain, both readings, per-family rest.
  `tests/test_gpu.py`: f64 parity with the route split and `gb`.

## Success criteria

- 9a: `resistance` prints `A` and the RMS log10 error over `R_IN`. `python -m pytest tests`
  and `python encoders.py` are green. The "After 9a" prediction sits in a commit before the
  rerun, and the rerun's table reports each row's error beside it.
- 9b: Brian2 and f64 GPU parity hold with `gb` on both readings. `build_receptors.py` prints
  a share and tau per family with residuals. `print_local` prints the three mechanisms over
  the gain grid against the recorded rates, EPSP and depression, and a mechanism enters the
  model only with PN and LN rest inside the recorded spread at the physiological gain. The
  verdict is in `research/inhibition-by-receptor.md`, the Bhandawat prediction committed
  before its digitizing.
- 9c: `print_static` prints the grid and the window decision is recorded. If the controller
  runs, `python operating.py` reaches its fixed point within the iteration budget and prints
  per-family rate, target and landed threshold, plus the withheld rows for real and both
  nulls; `python reflexes.py` is green on six seeds at the frozen point with gain between
  0.3 and 3; the perturbation's committed direction is scored.
- 9d: `python fit.py` exits zero with `SPACE` holding no per-family value and no FAIL trial.
- Close: `to-do.md` step 9 reads Done with the numbers. `CLAUDE.md`, `architecture.md` and
  `benchmarks.md` (kernel cost with `gb`, the route split and the longer baseline) are
  current. Traps appended.

## Banned shortcuts

- No route share, time constant, target rate or table entry is chosen by looking at a
  benchmark or the gate. Each has a paper and a figure beside it.
- The gain grid is fixed in the note before the static run. A window is never found by
  adding gains afterwards.
- The controller never sees loom or bitter, never runs during a benchmark, and no withheld
  rate enters its targets.
- No per-neuron value is edited by hand. The cache is rebuilt from constants and seeds.
- A censored run is a penalty in the controller and in 9d, never dropped.
- A null's fixed point is its own. The real wiring's is never transplanted.

## Not yet specified

- The calyx split of KC-to-KC edges, which needs the synapse-point file.
- `s_i`'s bounds and the Chen 2026 current-step build script, when 9c reaches them.
- The Bhandawat 2007 figure and the odour's Or-to-type mapping, located at execution.
