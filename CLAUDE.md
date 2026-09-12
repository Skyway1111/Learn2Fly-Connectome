# Learn2Fly

Connectome-constrained fly brain modelling. Plan: fix the wiring from MaleCNS v1.0, search over
neuron and synapse dynamics, embody candidates in a simulated fly, score against behaviour and
recordings, iterate. Current state: steps 1 and 2 done. A Shiu LIF on the full traced graph
passes the reflex gate. The strength-preserving null loses the sugar reflex and keeps a weak
loom response; the within-type null keeps loom and halves sugar. Next: step 3, fit a small global
parameter set on CPU and predict held-out conditions against equally fitted nulls.

## Code
- `connectome.py`: `load()` -> signed CSR (`ptr, post, weight, neurons`), `select(types)`,
  `rewired(seed, within=None)` (strength-preserving null, `BLOCK`), `in_strength()`,
  `edge_overlap(other)`, `null_report(c, null)`, `subgraph(idx)`.
- `lif.py`: `Params(gain)`, `Stimulus`, `run(c, p, ms, stimuli, seed) -> Spikes`. Numba kernel
  with Brian2's step order and refractory semantics, parallel over neuron chunks.
- `reflexes.py`: the step-1 gate. Owns the populations, the check thresholds, `GAIN`, the two
  nulls (`NULLS`) and the reflex paths they are judged on (`PATHS`).
- `gain_fit.py`: the two gain estimates, anatomy vs FlyWire and the behavioural window, that pin `GAIN`.
- `tests/test_lif.py`: kernel vs Brian2 spike for spike on a 5,000-neuron subgraph, plus closed forms.
- `tests/test_connectome.py`: exact invariants of `rewired` and `subgraph` on a 20,000-neuron subgraph.

## Read by task
- **How the modules fit, the kernel's per-step order, where steps 3 to 5 and 10 attach:** `architecture.md`
- **What hobbyists have built and where they fail:** `research/community-projects.md`
- **Where every dataset file lives, sizes, licenses, download commands:** `research/data-sources.md`
- **Academic tools per plan component and the open gaps:** `research/academic-tooling.md`
- **How the Shiu LIF behaves on this graph, gain window, anatomy-implied gain:** `research/shiu-on-malecns.md`
- **Shiu 2024 assays usable as held-out, and what maps into MaleCNS:** `research/shiu-2024-predictions.md`
- **Step plans:** `docs/plans/`. Step 1: `docs/plans/2026-09-11-baseline-spiking-brain.md`.
  Step 2: `docs/plans/2026-09-12-rewired-null-fixture.md`
  Step 3: `docs/plans/2026-09-12-first-fit-heldout.md`
- **Origin conversation:** `share-a35570f7-transcript.md`

## Invariants
- MaleCNS v1.0 traced graph: 165,122 neurons, 25,563,197 edges, 124,025,046 synapses.
  `build_graph.py` must reproduce these exactly from the raw feathers.
- Raw `connectome-weights-*.feather` has 151.9M rows over 88M body IDs. Most are fragments and
  glia. Filter both endpoints to `status == "Traced"` before any analysis.
- Transmitter sign comes from `consensus_nt` in the neurotransmitter feather, never from cell type.
- Every behaviour claim runs `rewired(seed)` alongside, the strength-preserving null. The
  recurring community failure is a readout that produces the behaviour with the wiring
  contributing nothing. A null that drains the readout cannot detect it.

## Gates
```bash
ruff check .            # gates any code change
python build_graph.py   # gates any change to data loading; printed counts must match Invariants
python -m pytest tests  # gates any change to lif.py or connectome.py; Brian2 equivalence, ~20 s
python reflexes.py      # gates any change to the model, GAIN or the null; real wiring must pass, ~75 s
python gain_fit.py      # gates any change to GAIN; both estimates printed, ~4 min
```

## Traps
`TRAPS.md`.

## Environment
- Python 3.14 at `C:/Users/skywa/AppData/Local/Python/pythoncore-3.14-64/python`, torch 2.11 cu128,
  numba 0.64, Brian2 2.10.1 (numpy codegen; the tests set it). RTX 5080 16 GB, 16 cores, 32 GB
  RAM. g++ 15 (WinLibs) builds ctypes DLLs. No CUDA toolkit, no PyGeNN wheel for 3.14.
- Data in `data/` (gitignored, 1.7 GB). Rebuild with the commands in `research/data-sources.md`.
- Derived: `data/malecns-v1.0/graph.parquet` (pre, post, weight) and `neurons.parquet`.
