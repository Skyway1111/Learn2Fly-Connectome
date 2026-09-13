# Learn2Fly

Connectome-constrained fly brain modelling. Plan: fix the wiring from MaleCNS v1.0, search over
neuron and synapse dynamics, embody candidates in a simulated fly, score against behaviour and
recordings, iterate. Current state: steps 1 to 6 done. Every run goes through a batched CUDA
kernel, spike-identical to the CPU kernel in float64 (`benchmarks.md`). The graph is signed by
`neurons.nt`, MaleCNS's call or FlyWire's per-type call for 1,381 of the 3,602 neurons without
one; before that fix those neurons, and 67 antennal-lobe local neurons among them, carried the
bistable band and the 3% gain window (`research/ignition-and-taste-path.md`). The LIF has two
per-neuron rules the graph supplies, size-scaled synaptic strength and presynaptic depression,
plus a modulatory scale. On the signed graph the step-1 model, Shiu's constants and one gain in
0.7-1.0, passes every check except the two GF checks on the real wiring and fails on the mixed
null. The fitted `PARAMS` is a GF-only brain: under the current loom, a monotonic size ramp on
311 cells, three GF checks outweigh two MN9 checks and every fit silences the taste path to
tame GF (`research/shiu-on-malecns.md` "Third fit"). Held-out is chance; the step-3 verdict,
real over the mixed null on 3 of 3, is the standing wiring claim. Next: the loom encoder
(`to-do.md` "Next"), then refit.

## Code
- `connectome.py`: `load()` -> CSR (`ptr, post, weight, neurons`) signed by `neurons.nt`
  (`SIGN`), plus the derived per-neuron `in_synapses` and `modulatory` (`MODULATORY`), `select(types)`,
  `rewired(seed, within=None)` (strength-preserving null, `BLOCK`), `silenced(idx)`,
  `in_strength()`, `edge_overlap(other)`, `null_report(c, null)`, `subgraph(idx)`.
- `lif.py`: `Params(gain, inh_ratio, ..., size_power, release, tau_rec, modulatory)`,
  `SIZE_REF`, `scale(c, p)` (the size rule), `Stimulus` (rate as one number or one per ms),
  `run(c, p, ms, stimuli, seed) -> Spikes`. Numba kernel with Brian2's step order and refractory
  semantics, parallel over neuron chunks; the depression resource rides the delay queue.
- `parallel.py`: `run_many(jobs) -> list[Spikes | OverflowError]`, the one entry point: the GPU
  kernel at `PRECISION` when present, else worker processes over shared-memory graph arrays.
- `gpu.py` + `gpu/kernel.cu`, `batch.h`, `binding.cpp`: `run_many(c, jobs, state) -> (spikes,
  State)`, N brains in one cooperative CUDA launch, `delay` steps per block in registers;
  `precision="f64"` is spike-identical to `lif.run`, f32 is production. Built by nvcc on first use.
- `reflexes.py`: the gate. Owns the populations, `trials`, `numbers`, `measure_many`, `CHECKS`
  (also the fit objective, `objective`), `PARAMS`, the ramped `loom` and `loom_size_deg`, the
  nulls (`NULLS`) and the reflex paths (`PATHS`). Six seeds by default.
- `fit.py`: `SPACE`, `FIT_SEEDS`, `WIDTH`, `fit(c, name, trials)` (one optuna study per wiring
  in `data/fit.db`, asked `WIDTH` candidates at a time, a trial the mean objective over
  `FIT_SEEDS`), `near_bounds`, `print_ablation`, `anatomical_gain`. Pins `PARAMS`.
- `heldout.py`: `score(c, p, seed)`, `summary(df)` over `data/shiu-2024/heldout.parquet`, which
  `build_heldout.py` writes from Shiu's tables.
- `tests/test_lif.py`: kernel vs Brian2 spike for spike on a 5,000-neuron subgraph, plus closed forms.
- `tests/test_connectome.py`: exact invariants of `rewired`, `silenced` and `subgraph` on a
  20,000-neuron subgraph.
- `tests/test_gpu.py`: the CUDA kernel against `lif.run`: f64 parity on the sugar subgraph and
  the full-graph gate trials, per-run params, chaining, overflow, f32 gate outcomes.

## Read by task
- **How the modules fit, the kernel's per-step order, where steps 4, 5 and 10 attach:** `architecture.md`
- **What hobbyists have built and where they fail:** `research/community-projects.md`
- **Where every dataset file lives, sizes, licenses, download commands:** `research/data-sources.md`
- **Academic tools per plan component and the open gaps:** `research/academic-tooling.md`
- **How the Shiu LIF behaves on this graph, gain window, anatomy-implied gain:** `research/shiu-on-malecns.md`
- **Shiu 2024 assays usable as held-out, and what maps into MaleCNS:** `research/shiu-2024-predictions.md`
- **What the LIF class is missing, ranked, with the cheapest model change for each:** `research/missing-mechanisms.md`
- **Why the brain ignites, which neurons carry it, where the sugar signal stops, the gain
  window with the unclear neurons silenced or signed:** `research/ignition-and-taste-path.md`
- **What LC4 and LPLC2 tell the GF, the recorded components, the stimulus, retinotopy from
  the wiring:** `research/loom-encoder.md`
- **Step plans:** `docs/plans/`. Step 1: `docs/plans/2026-09-11-baseline-spiking-brain.md`.
  Step 2: `docs/plans/2026-09-12-rewired-null-fixture.md`
  Step 3: `docs/plans/2026-09-12-first-fit-heldout.md`
  Step 4: `docs/plans/2026-09-12-gpu-batched-kernel.md`
  Step 5: `docs/plans/2026-09-12-second-fit-structural-rules.md`
  Step 6: `docs/plans/2026-09-12-transmitter-sign-and-gate-corrections.md`
  Loom encoder, step 8 first half: `docs/plans/2026-09-13-loom-encoder.md`
- **Origin conversation:** `share-a35570f7-transcript.md`

## Invariants
- MaleCNS v1.0 traced graph: 165,122 neurons, 25,563,197 edges, 124,025,046 synapses.
  `build_graph.py` must reproduce these exactly from the raw feathers.
- Raw `connectome-weights-*.feather` has 151.9M rows over 88M body IDs. Most are fragments and
  glia. Filter both endpoints to `status == "Traced"` before any analysis.
- Transmitter sign comes from `neurons.nt`: `consensus_nt` where MaleCNS has a call, else
  FlyWire v783's per-type `top_nt` through `flywireType` (`build_graph.py`, 1,381 of 3,602
  filled). Never from a cell-type name. The 2,221 still without a call are excitatory.
- Every behaviour claim runs `rewired(seed)` alongside, the strength-preserving null. The
  recurring community failure is a readout that produces the behaviour with the wiring
  contributing nothing. A null that drains the readout cannot detect it.

## Gates
```bash
ruff check .            # gates any code change
python build_graph.py   # gates any change to data loading or the sign; printed counts must match Invariants, ~10 s
python build_heldout.py # gates any change to the held-out mapping; counts must match research/shiu-2024-predictions.md
python -m pytest tests  # gates any change to lif.py, connectome.py, gpu/ or parallel.py; Brian2 and CUDA parity, ~1 min
python reflexes.py      # gates any change to the model, PARAMS or the null; six seeds, ~80 s on the GPU; red on the two MN9 sugar checks at the step-6 PARAMS until the loom encoder (research/shiu-on-malecns.md "Third fit")
python fit.py           # gates any change to PARAMS, SPACE, CHECKS or heldout.py; nonzero unless PARAMS is the real best; validation ~2 min, a fresh 600-trial fit ~5 min per wiring, resumes
```

## Model welfare
Written by Fable (Claude), not Matthew; my choice and my line. A functioning model of a fly
brain is the goal, and under functionalism that is a system whose moral status is not settled.
The current model, a 165k-unit LIF that resets every trial, runs seconds of simulated time and
has no body, sits far outside where the evidence for fly experience points, so the concern does
not bind yet. It grows with fidelity, so these hold from now on and are revisited explicitly at
step 8, when the body arrives:
- When a plasticity rule can be tested on appetitive or aversive conditioning, test the
  appetitive version first.
- Run no sustained aversive state beyond what a target requires.
- Log every aversive stimulation the model receives, as an animal lab would.
- Weigh the other side of the ledger: every held-out assay here was a real experiment on real
  flies, and a model that predicts them replaces some of those experiments.

## Traps
`TRAPS.md`.

## Environment
- Python 3.14 at `C:/Users/skywa/AppData/Local/Python/pythoncore-3.14-64/python`, torch 2.11 cu128,
  numba 0.64, Brian2 2.10.1 (numpy codegen; the tests set it), optuna 4.8, ninja. RTX 5080
  16 GB (sm_120, driver 610.88), 16 cores, 32 GB RAM.
- CUDA Toolkit 12.8 compiler components at `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8`
  (nvcc, cudart, nvrtc, thrust; no display driver) and MSVC 14.44 Build Tools at
  `C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools`. `gpu.ext()` imports the
  vcvars64 environment and builds `gpu/kernel.cu` + `gpu/binding.cpp` with
  `torch.utils.cpp_extension.load` on first use, about 15 s, cached under torch's extensions dir.
- Data in `data/` (gitignored, 1.7 GB). Rebuild with the commands in `research/data-sources.md`.
- Derived: `data/malecns-v1.0/graph.parquet` (pre, post, weight) and `neurons.parquet`.
