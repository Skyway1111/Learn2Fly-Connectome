# Data-access and simulation tools

Survey recorded 2026-09-11. Timings belong to the cited hardware, model, and workload.

## Data access

| Library | What it does | Notes |
|---|---|---|
| navis (https://github.com/navis-org/navis) | neuron morphology and graph analysis, wraps neuprint and CAVE | Python, active |
| fafbseg-py (https://github.com/navis-org/fafbseg-py, docs https://fafbseg-py.readthedocs.io/) | FlyWire/FAFB connectivity, annotations, NT predictions, materialization versions | needs CAVE token |
| caveclient (tutorial https://github.com/seung-lab/FlyConnectome/blob/main/CAVE%20tutorial.ipynb) | low-level FlyWire/BANC chunkedgraph and annotation tables | needs token |
| FlyWire Codex (https://codex.flywire.ai/) | bulk v783 connections (synapse count, neuropil, NT) and neuron annotations, CSV/feather | no token for public v783 |
| flywire_annotations (https://github.com/flyconnectome/flywire_annotations) | Schlegel et al. hierarchical cell types for v783 | |
| neuprint-python (https://connectome-neuprint.github.io/neuprint-python/docs/) | hemibrain, MANC and `male-cns:v1.0` at https://neuprint.janelia.org | free token |
| MaleCNS downloads (https://male-cns.janelia.org/download/) | connectome-weights 1.1 GB, syn-partners 6.8 GB, body-neurotransmitters 42 MB, tbar-neurotransmitters 2.7 GB, annotations feather, SWC skeletons, CC-BY | R package natverse/malecns 0.4.2 (2026-08) defaults to v1.0 |
| Cell Type Explorer (https://reiserlab.github.io/celltype-explorer-drosophila-male-cns/) | browse MaleCNS types | |
| connectome-interpreter (https://github.com/YijieYin/connectome_interpreter, MIT, https://www.biorxiv.org/content/10.1101/2025.09.29.679410v1) | effective connectivity, path finding, differentiable per-cell-type firing-rate model with activation maximisation; FlyWire, hemibrain, MANC, MaleCNS, BANC, larva | laptop and Colab examples |
| fly_connectome_data_tutorial (https://github.com/sjcabs/fly_connectome_data_tutorial) | one tutorial across all datasets | |

The project uses local bulk files. Live services are optional acquisition and inspection tools.

## Simulation backends

| Simulator | Fly-scale evidence | Windows | Differentiable | Relevant scope |
|---|---|---|---|---|
| Brian2, CPU C++ standalone | Shiu 2024; 2.9 s per simulated second (Eon, v783) | yes | no | reference implementation |
| Brian2CUDA 1.0 (https://brian2cuda.readthedocs.io/) | Eon: 12 s per simulated second on this sparse network | Linux only | no | measured backend comparison |
| GeNN / PyGeNN 5.3-5.4 (https://genn-team.github.io/) | Eon: 0.5-1.0 s per simulated second on RTX 4070 | yes (MSVC 2019+, CUDA) | no | parameter-sweep batching |
| NEST GPU (https://github.com/nest/nest-gpu) | Eon: 0.95-34 s across reported cases | Linux | no | workload-dependent timing |
| Norse, snnTorch (PyTorch) | survey examples used layered SNNs under about 5k neurons per layer | yes | yes | fly-scale evidence not established by those examples |
| PyTorch sparse LIF (Eon backend) | 10 s per simulated second | yes | yes | differentiable implementation |
| BrainPy/brainstate + BrainTrace (JAX, https://github.com/chaobrain/brainx) | full FlyWire brain trained online in 8.9 GB GPU | CPU on native Windows, CUDA via WSL2 in the survey | yes, online, linear memory | whole-brain activity fitting |
| flyvis, connectome-interpreter (PyTorch rate) | 45k-unit optic lobe; whole-brain rate examples | yes | yes | rate-level modeling |

The project has its own batched CUDA backend. [Local performance](../../benchmarks.md)
records its measured costs; external timings do not establish a universal backend ranking.
