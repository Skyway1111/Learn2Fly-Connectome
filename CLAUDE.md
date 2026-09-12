# Learn2Fly

Connectome-constrained fly brain modelling. Plan: fix the wiring from MaleCNS v1.0, search over
neuron and synapse dynamics, embody candidates in a simulated fly, score against behaviour and
recordings, iterate. Current state: data downloaded, graph built, landscape surveyed. No model yet.

## Read by task
- **What hobbyists have built and where they fail:** `research/community-projects.md`
- **Where every dataset file lives, sizes, licenses, download commands:** `research/data-sources.md`
- **Academic tools per plan component and the open gaps:** `research/academic-tooling.md`
- **Origin conversation:** `share-a35570f7-transcript.md`

## Invariants
- MaleCNS v1.0 traced graph: 165,122 neurons, 25,563,197 edges, 124,025,046 synapses.
  `build_graph.py` must reproduce these exactly from the raw feathers.
- Raw `connectome-weights-*.feather` has 151.9M rows over 88M body IDs. Most are fragments and
  glia. Filter both endpoints to `status == "Traced"` before any analysis.
- Transmitter sign comes from `consensus_nt` in the neurotransmitter feather, never from cell type.
- Every behaviour claim runs a degree-preserving rewired-null control alongside. The recurring
  community failure is a readout that produces the behaviour with the wiring contributing nothing.

## Gates
```bash
ruff check .            # gates any code change
python build_graph.py   # gates any change to data loading; printed counts must match Invariants
```

## Traps
`TRAPS.md`.

## Environment
- Python 3.14 at `C:/Users/skywa/AppData/Local/Python/pythoncore-3.14-64/python`, torch 2.11 cu128.
- Data in `data/` (gitignored, 1.6 GB). Rebuild with the commands in `research/data-sources.md`.
- Derived: `data/malecns-v1.0/graph.parquet` (pre, post, weight) and `neurons.parquet`.
