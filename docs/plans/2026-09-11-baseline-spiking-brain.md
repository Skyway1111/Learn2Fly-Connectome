# Plan: baseline spiking brain (to-do step 1)

Research behind every decision here: `research/shiu-on-malecns.md` (probe numbers),
`research/community-projects.md` (what not to copy), `research/academic-tooling.md` (Shiu model).

## Goal

A Shiu 2024 LIF running on the full traced MaleCNS graph, with one global synaptic gain refit
for MaleCNS contact counts, that reproduces sugar-to-MN9, bitter suppression of it, and
looming-to-Giant-Fiber under a gate that also runs the rewired null.

## Decisions

- **Own kernel in numba, not stonkfly's C++.** stonkfly's 5 KB kernel is half dopamine rule, needs
  a C++ toolchain, and its importer keeps non-traced bodies (breaks our Invariants). The probe kernel
  is 60 lines of numba, runs ~2.5 s per simulated second single-core at 8% activity, and needs no
  compiler. Brian2 (cp314 wheel exists) is the oracle, not the engine.
- **Exact exponential integration, dt 0.1 ms.** Matches Brian2 `method='linear'` that Shiu used.
  The coupling term is `g * (e^{-dt/20} - e^{-dt/5}) / 3`; the probe's first version had this 4x
  too large and looked like a saturated brain. The equivalence test exists to catch this class.
- **Shiu constants unchanged:** V_rest -52, V_th -45, reset -52, tau_m 20 ms, tau_syn 5 ms,
  refractory 2.2 ms, delay 1.8 ms, 0.275 mV per synapse times `gain`. `gain` is the only free number.
- **All 25,563,197 edges, no synapse threshold.** Shiu's own v783 calibration file has edges down to
  one synapse. The sweep shows the reflex window barely moves between all edges and >=5.
- **Sign from `consensus_nt` only.** ACh +; GABA, glutamate, histamine -; dopamine, octopamine,
  serotonin, unclear, missing + (Shiu convention). The fraction of edges carrying an uncertain sign
  is printed by the gate, never hidden.
- **Gain is pinned by two independent estimates that must agree.** (a) Anatomical: median over
  FlyWire-matched cell types (`flywireType`) of input-synapse ratio MaleCNS/FlyWire, inverted.
  Probe: 1.8x, so gain ~0.55. (b) Behavioural: centre of the gain interval where every reflex check
  below passes on 3 seeds. Probe: sugar fails at 0.5, works at 0.65. Disagreement beyond 1.5x is
  a finding to write up, not a number to fudge.
- **Stimulus is forced Poisson spiking** of the named population at the task rate, seeded. Same
  effect as Shiu's PoissonInput with weight 250 x w_syn.
- **Populations by type, justified by connectivity, never by outcome.** Sugar GRNs LB3a-d (77),
  bitter GRNs LB1a-d (38), looming LC4 + LPLC2 (311), MN9 (2), Giant Fiber = type DNp01 (2; the
  `GF` type name exists only in the neuPrint export). LB1e is excluded: on our graph it sends 143
  synapses to sugar second-order neurons and 23 to Scapula. The LB-to-second-order table is
  reproduced by the gate from the graph, using the Shiu 2022 names in the `synonyms` column.
- **Rewired null runs inside the step-1 gate**, minimal form: a seeded random permutation of the
  `post` column, which preserves every neuron's in- and out-degree and moves weights with edges.
  Step 2 hardens this into a fixture; step 1 must not make a behaviour claim without it (Invariants).
- **Return to rest is a gate check, not a known failure.** Above gain 0.6 some seeds ignite a
  self-sustaining 7 Hz network state after sugar ends, the "never quiets" brain flybench saw at
  0.65. At 0.55 every seed is silent 1 s later. Quiescence defines the top of the gain window.
- **Known failures of this model class are measured and recorded, not fixed here:** GF at its
  refractory ceiling (107 spikes per loom vs 1 in the fly) and no dose response (20 Hz sugar gives
  0 Hz MN9). They are the search targets of steps 8 and 9.

## Shape

```
connectome.py   load(min_weight=1) -> Connectome(ids, ptr, post, weight, neurons)
                  CSR over graph.parquet + neurons.parquet, signed by consensus_nt
                Connectome.select(types: list[str]) -> int32 indices
                Connectome.rewired(seed) -> Connectome      # post permuted, degrees preserved
lif.py          Params(gain, dt=0.1, ...Shiu constants)
                run(c, params, duration_ms, stimuli, seed) -> Spikes(t_ms, neuron, n)
                  numba kernel; exact integration; ring-buffer delay; forced Poisson stimuli
                Spikes.rate(sel, t0, t1), Spikes.active_fraction(t0, t1), Spikes.count(sel, t0, t1)
reflexes.py     main(gain, seeds, null) -> exit code
                  prints the check table for real and rewired wiring; nonzero exit on any failure
                  of the real wiring; prints the LB-to-second-order provenance table
gain_fit.py     anatomical_gain() -> float      # matched-type input-synapse ratio vs FlyWire
                behavioural_window(gains, seeds) -> (lo, hi)
tests/test_lif.py   Brian2 equivalence on a subgraph; single-neuron analytic checks
```

`Spikes` is the only thing callers read. The kernel's arrays never leave `lif.py`.

## Success criteria

- `python reflexes.py` at the pinned gain, 3 seeds, real wiring, every seed:
  - no stimulus: network mean rate < 0.5 Hz and < 1% of neurons fire in 500 ms
  - sugar 100 Hz: MN9 > 5 Hz in 250-800 ms, < 10% of neurons fire, GF < 2 Hz
  - sugar + bitter: MN9 < 0.5 x sugar-alone MN9
  - bitter alone: MN9 < 2 Hz
  - loom 150 Hz on LC4 + LPLC2: GF > 5 Hz in 220-500 ms, < 10% of neurons fire, MN9 < 2 Hz
  - sugar 200-700 ms then nothing: in 1700-2000 ms network mean rate < 0.5 Hz and MN9 < 5 Hz
- The same table for the rewired null is printed alongside, and the null fails sugar-to-MN9 or
  loom-to-GF. If the null passes, the gate still exits 0 but the plan's claim is false and step 2
  starts from that fact.
- `tests/test_lif.py`: on a <= 5,000-neuron subgraph driven by a deterministic spike generator,
  the numba kernel and Brian2 (Shiu equations, `method='linear'`, dt 0.1 ms) produce the same
  spike count per neuron and every spike time within one dt.
- `gain_fit.py` prints both estimates; the pinned gain is inside the behavioural window and within
  1.5x of the anatomical estimate, or `research/shiu-on-malecns.md` explains why not.
- The measured known failures (GF spikes per loom, MN9 at 20 Hz vs 100 Hz sugar) appear in the
  gate output and in `research/shiu-on-malecns.md`.
- `benchmarks.md` records wall time per simulated second for the gate's sugar trial, with the
  command that reproduces it.
- `ruff check .` clean; `build_graph.py` counts unchanged.

## Banned shortcuts

- No per-neuron, per-type, or per-edge parameter other than the single global `gain`.
- No population chosen or trimmed because it makes a readout fire. Selectors are type names,
  and the connectivity table is printed, not consulted to pick members.
- No edge pruning, sign flipping, or stimulus rate change between the real and null runs.
- Gain is pinned before the null is run, never after.

## Not yet specified

GPU port and batching (step 3). Null fixture with strength preservation (step 2). Whether cells
with `unclear` or missing transmitter should be dropped rather than treated as excitatory.
