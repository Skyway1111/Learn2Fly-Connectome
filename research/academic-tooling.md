# Academic tooling and prior work for the connectome-to-embodied-fly plan

Researched 2026-09-11. Plan: fix wiring from a fly connectome, search over neuron and synapse parameters across a
population of candidate brains, embody each in a simulated fly, score against behavior and neural recordings, iterate.

## 1. Whole-brain spiking simulation

### Shiu et al. 2024, Nature 634:210, "A Drosophila computational brain model reveals sensorimotor processing"
- Paper: https://www.nature.com/articles/s41586-024-07763-9 (open text: https://pmc.ncbi.nlm.nih.gov/articles/PMC10187186/)
- Code: https://github.com/philshiu/Drosophila_brain_model (MIT, Brian2, runs on Windows, Mac, Linux)
- Data: `Connectivity_783.parquet` + `Completeness_783.csv` (or the v630 files used in the paper): a FlyWire
  connections table with per-connection synapse count and predicted neurotransmitter, which signs the edges
  (ACh +, GABA/Glu -). Download from FlyWire Codex: https://codex.flywire.ai/
- Model: LIF, V_rest -52 mV, threshold -45 mV, refractory 2.2 ms, tau_syn 5 ms. One free parameter: per-synapse
  weight 0.275 mV, calibrated so 100 Hz sugar-GRN drive yields plausible MN9 firing. ~127k neurons (v630),
  ~50 M synapses. No gap junctions, no neuromodulation, 0 Hz baseline, each neuron strictly E or I.
- Runtime: Brian2 C++ standalone on CPU; 30 x 1 s trials per experiment. Eon's re-benchmark (below) measures
  ~2.9 s wall-clock per simulated second, single-threaded, for the v783 network.
- Predictions: sugar/water GRN activation drives MN9 proboscis extension, bitter suppresses it, Ir94e GRNs are
  aversive (novel, validated), antennal grooming circuit outputs. 91% of 164 predictions matched experiment.
- Assessment: the baseline everyone builds on. It occupies the "wiring fixed, one global synaptic gain" point of
  the parameter space this plan wants to search. It has no fitted per-neuron dynamics, so it cannot produce
  spontaneous activity, oscillations or internal state, and its authors never ran it closed-loop with a body.

### Follow-ups 2025-2026
- Eon Systems `fly-brain` (https://github.com/eonsystemspbc/fly-brain, GPL-2.0): Shiu model on FlyWire v783 across
  Brian2, Brian2CUDA, PyTorch, NEST GPU, GeNN/PyGeNN 5.4 and Brian2GeNN, with a benchmark harness
  (`data/benchmark-results.csv`, RTX 4070, WSL2 setup script). GeNN: 0.5-1.0 s per simulated second. Brian2 CPU:
  2.9 s. Brian2CUDA 12 s and PyTorch 10 s, slower than CPU because the network is sparse and the per-step work is
  small. GPU backends pay 8-30 s setup/compile.
- Eon "virtual embodied fly" (https://eon.systems/updates/embodied-brain-emulation, 2026-03-10): Shiu LIF brain plus
  the Lappalainen visual model driving NeuroMechFly v2 in MuJoCo at a 15 ms brain-body sync step. Motor commands
  read from hand-picked descending neurons (DNa01/DNa02 steering, oDN1 forward speed, antennal DNs for grooming,
  MN9 for feeding); inputs are GRN, ORN and mechanosensory activations. The authors state the brain-body mappings
  were chosen by hand and vision is "somewhat decorative". No code released. This is the closest existing instance
  of the plan and it stops where the plan starts: no parameter search, no benchmark, no fitting.
- Shiu-style LIF applied to escape/feeding suppression: https://www.biorxiv.org/content/10.64898/2025.12.14.694122v1
  (full text not fetched, bioRxiv rate limit).
- "Whole-Brain Connectomic Graph Model Enables Whole-Body Locomotion Control" (Jin, Zhu, Zhang, Sui,
  https://arxiv.org/abs/2602.17997): connectome as a graph prior for an RL locomotion controller. Parameters are
  learned by RL, so it is not a mechanistic brain. Relevant only as a benchmark competitor.
- "Visual Function Profiles via Multi-Path Aggregation" (https://arxiv.org/abs/2512.06934): steady-state linear
  propagation through the whole-brain adjacency matrix; r=0.84 against recorded ON/OFF polarity. Cheap baseline for
  "does wiring alone predict polarity".
- Berg et al., Cell, Sept 2026, MaleCNS (https://www.cell.com/cell/fulltext/S0092-8674(26)00942-6; preprint
  https://www.biorxiv.org/content/10.1101/2025.10.09.680999v1): first complete male CNS, brain plus VNC with intact
  neck connective, 166,700 neurons, 11,710 types, neuprint dataset `male-cns:v1.0` (public since 2026-06-08).
  No published whole-CNS spiking model on MaleCNS was found. The Shiu recipe ports directly and MaleCNS ships
  per-neuron and per-T-bar NT predictions (section 4). Brain plus VNC in one dataset is what allows descending
  neuron to motor neuron to body closure without a hand-written VNC.
- State of Brain Emulation Report 2025 (Zanichelli, Schons, Freeman, Shiu, Arkhipov, https://arxiv.org/abs/2510.15745):
  field survey, no new tooling.

## 2. Connectome-constrained deep mechanistic networks

### Lappalainen et al. 2024, Nature 634:1132, flyvis
- Paper: https://www.nature.com/articles/s41586-024-07939-3 ; code: https://github.com/TuragaLab/flyvis ;
  PyPI `flyvis`; docs https://turagalab.github.io/flyvis/ ; tested on Linux, Python 3.9-3.12, PyTorch.
- Model: 64 optic-lobe cell types, 721 columns, ~45k neurons, threshold-linear rate units. Trained parameters:
  per-cell-type time constant and resting potential, per-type-pair synapse sign and strength scaling connectome
  counts. Trained by backprop on optical-flow estimation from Sintel. Shipped as an ensemble of 50 models via
  `flyvis download-pretrained`.
- Result: single-neuron tuning (T4/T5 direction selectivity and more) matched 26 experimental studies without
  fitting to any recording. Three precedents for this plan: the task is the objective, ensembles expose degenerate
  solutions, per-type parameters keep the search space to hundreds of numbers rather than millions.
- Whole-brain extension: none released. The Turaga lab moved to the body (flybody, section 3). Kim & Kim 2026
  (https://www.biorxiv.org/content/10.64898/2026.02.02.700492v1) analyse whole-brain visual feature routing from
  wiring alone, no trained model.
- Beiran & Litwin-Kumar, Nat Neurosci 2025, "Prediction of neural activity in connectome-constrained recurrent
  networks" (https://www.nature.com/articles/s41593-025-02080-4): a connectome alone under-determines activity;
  recordings from a subset of neurons make the unrecorded neurons predictable. This supports the plan's
  neural-recording benchmark and warns that a behavior-only objective leaves the parameter space degenerate.
- Cowley et al., Nature 2024, "knockout training" (https://pillowlab.princeton.edu/pubs/abs_Cowley2024knockouttraining.html):
  fits 23 LC types to courtship behavior across 459 fly pairs using per-type silencing data. Precedent for fitting
  to perturbation datasets, not only wild-type behavior.

## 3. Embodiment

### FlyGym / NeuroMechFly v2 (EPFL Ramdya lab)
- Paper: Wang-Chen et al., Nature Methods 2024, https://www.nature.com/articles/s41592-024-02497-y
- Code: https://github.com/NeLy-EPFL/flygym (Apache-2.0); docs https://neuromechfly.org/
- Current: v2.1.0, Python >=3.12,<3.15, `mujoco>=3.9,<3.10`, numpy 2, numba. Extras: `warp` (warp-lang 1.14 +
  mujoco_warp 3.9, GPU batched physics, NVIDIA only), `rl` (gymnasium 1.x, SB3 2.7), `examples`. v2.0 (2026-04)
  moved to the MuJoCo MjSpec API; v2.0.2 added vision on the GPU path (partial).
- Body: micro-CT mesh, 65 segments, 42 actuated leg DoFs under position control, per-leg adhesion actuators,
  default physics dt 1e-4 s.
- Observation dict: joint angles, velocities and torques, body pose and velocity, per-leg contact forces,
  end-effector positions, orientation and cardinal vectors, vision (2 eyes x 721 ommatidia x 2 channels from
  per-ommatidium cameras), olfaction (odor intensity at antennae and maxillary palps). Action dict: 42 joint
  targets plus 6 adhesion flags. Built-in controllers: CPG, decentralized rule-based, hybrid, kinematic replay of
  DeepFly3D poses. Shapes are from the Nature Methods paper; neuromechfly.org/api_ref returned 404 this session, so
  confirm against the installed package.
- Existing connectome hookups: the fly-following task drives the leg controller from the flyvis optic-lobe model
  (v1.0, 2024); Eon's embodied fly wires the Shiu LIF brain to it (unreleased). Both go from descending neurons to a
  hand-written leg controller. Nobody has closed the loop through a VNC model.
- Windows: pyproject has no OS restriction and MuJoCo ships Windows wheels, but CI runs Linux only and headless
  rendering docs assume EGL. Expect the CPU path to run natively and the Warp GPU path to be untested. Eon documents
  WSL2 for the brain side. Recommendation: WSL2 with CUDA for the whole stack.

### flybody (Google DeepMind and Janelia, Turaga lab)
- Vaxenburg et al., Nature 2025, https://www.nature.com/articles/s41586-025-09029-4 ; code
  https://github.com/TuragaLab/flybody (Apache-2.0). MuJoCo, 67 segments, 102 DoF, walking imitation, flight
  imitation, vision-guided flight tasks. Policies trained with DMPO via Acme and Ray (TensorFlow, Python 3.10).
- Assessment: better body (flight, adhesion, fluid model) but a heavier TF/Acme RL stack and no olfaction or
  connectome-facing sensory layer. FlyGym is the right first body; flybody is the upgrade path for flight.

## 4. Data access and analysis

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
| connectome-interpreter (https://github.com/YijieYin/connectome_interpreter, MIT, https://www.biorxiv.org/content/10.1101/2025.09.29.679410v1) | effective connectivity, path finding, differentiable per-cell-type firing-rate model with activation maximisation; FlyWire, hemibrain, MANC, MaleCNS, BANC, larva; runs on a laptop or Colab | the nearest ready-made differentiable whole-brain rate model |
| fly_connectome_data_tutorial (https://github.com/sjcabs/fly_connectome_data_tutorial) | one tutorial across all datasets | |

Assessment: data access is solved. The plan needs one edge list (pre, post, count, neuropil, NT) plus per-neuron
type, side and class: a few hundred MB from Codex or MaleCNS, no live API dependency.

## 5. Parameter fitting, degeneracy, recording targets, behavioral benchmarks

- Calabrese & Marder, Physiol Rev 2025, "Degenerate neuronal and circuit mechanisms important for generating
  rhythmic motor patterns" (https://journals.physiology.org/doi/abs/10.1152/physrev.00003.2024): many parameter sets
  produce the same circuit output and robustness depends on modulators. The plan should report populations of
  acceptable models, not one best fit, and use perturbation experiments to separate degenerate families.
- Currier & Clandinin, Cell 2025, "Infrequent strong connections constrain connectomic predictions of neuronal
  function" (https://www.cell.com/cell/abstract/S0092-8674(25)00518-5): recordings from 91 visual cell types.
  Wiring predicts orientation tuning but not receptive-field size; strong synapses are functionally homogeneous.
  Both a benchmark dataset and a prior: weight strong inputs, distrust weak ones.
- Wang et al., Nat Commun Jan 2026, BrainTrace (https://www.nature.com/articles/s41467-026-68453-w; code
  https://github.com/chaobrain/fitting_drosophila_whole_brain_spiking_model; ICLR 2026 submission
  https://openreview.net/pdf?id=wCBNxp1qWe): JAX/brainstate LIF network of the full FlyWire brain (v630 or v783).
  Synaptic scale factors are trained online with an eligibility-trace rule to match deconvolved rates in 68
  neuropils from whole-brain calcium imaging (Mann 2017, Turner 2021; 3 um, 1.2 Hz), ~8.9 GB GPU. The only
  whole-brain-scale spiking fit to fly recordings. It fits region-level activity and uses a GRU for unexplained
  external drive. Reuse its data pipeline and loss; do not expect cell-level fidelity.
- Whole-brain imaging data: Mann/Turner (Figshare 13349282), Aimon 2019, Pacheco 2021, Schaffer 2023. BIFROST
  (Brezovec) registers imaging to connectome template space. Light-beads microscopy (Nat Commun 2026,
  s41467-026-72437-1) records 28-60 vol/s in behaving flies. Okuno et al.
  (https://www.biorxiv.org/content/10.1101/2025.07.01.662601v3) compare functional and structural connectivity with
  FlyWire. All are neuropil or voxel level. No public single-neuron whole-brain recording aligned to FlyWire IDs
  exists; cell-level targets come from cell-type studies (Currier 2025, the 26 studies in flyvis, central-complex
  compass literature).
- Ring attractor: "From the fly connectome to exact ring attractor dynamics"
  (https://www.biorxiv.org/content/10.1101/2024.11.01.621596v1). The central complex is the best-characterised
  place to test whether a candidate reproduces a known dynamical regime (heading bump, path integration). Full
  text not fetched this session.
- Behavioral benchmark suites for simulated flies: none standardised. Available parts: FlyGym tasks (rough terrain
  walking, odor-plume taxis, fly following, path integration, head stabilisation), flybody imitation datasets
  (walking and flight trajectories), Cowley's 459-pair courtship dataset with LC silencing, Shiu's 164
  activation-to-behavior predictions. The plan must assemble its own scored suite.

## 6. Spiking simulators at ~170k neurons and 25 M synapses on one GPU

| Simulator | Fly-scale evidence | Windows | Differentiable | Verdict |
|---|---|---|---|---|
| Brian2, CPU C++ standalone | Shiu 2024; 2.9 s per simulated second (Eon, v783) | yes | no | reference, too slow for population search |
| Brian2CUDA 1.0 (https://brian2cuda.readthedocs.io/) | Eon: 12 s per simulated second, slower than CPU on this sparse network | Linux only | no | skip |
| GeNN / PyGeNN 5.3-5.4 (https://genn-team.github.io/) | Eon: 0.5-1.0 s per simulated second on RTX 4070; batching for parameter sweeps built in | yes (MSVC 2019+, CUDA) | no | best for LIF population sweeps |
| NEST GPU (https://github.com/nest/nest-gpu) | Eon: 0.95-34 s, unstable | Linux | no | skip |
| Norse, snnTorch (PyTorch) | layered SNNs, under ~5k neurons per layer | yes | yes | not for 25 M sparse recurrent synapses |
| PyTorch sparse LIF (Eon backend) | 10 s per simulated second | yes | yes | usable for gradient fits, slow for sweeps |
| BrainPy/brainstate + BrainTrace (JAX, https://github.com/chaobrain/brainx) | full FlyWire brain trained online in 8.9 GB GPU | CPU only on native Windows, CUDA via WSL2 | yes, online, linear memory | best for gradient fitting of the whole brain |
| flyvis, connectome-interpreter (PyTorch rate) | 45k-unit optic lobe; whole-brain rate model on a laptop | yes | yes | best for cheap rate-level screening |

Assessment: the community splits by objective. For forward simulation and evolutionary or CMA-style search, GeNN
with batching is the only backend shown to run the full fly brain near real time on a consumer GPU. For gradient
fitting, the JAX BrainTrace stack is the only demonstrated whole-brain example. No single tool does both, so a plan
that needs population search plus gradient refinement keeps two backends behind one parameter and edge-list format.

## Component, best existing tool, remaining gap

| Component of the plan | Best existing tool | Gap that remains |
|---|---|---|
| Connectome ingestion (FlyWire v783, MaleCNS v1.0) | Codex bulk CSV; MaleCNS download page + neuprint-python | none material; MaleCNS adds the VNC, FlyWire has more validated models |
| Baseline whole-brain neuron model | Shiu LIF (Brian2), Eon GeNN port | one global weight, no per-type dynamics, no gap junctions, no neuromodulation |
| Fast forward simulation of a candidate population | PyGeNN 5 with batching, 0.5-1 s per simulated second per model | no one has run batched multi-parameter fly brains; Windows build untested at this scale |
| Gradient fitting to recordings | BrainTrace (JAX/brainstate) | region-level only, needs a GRU for external drive, not coupled to a body |
| Cheap rate-level screening | connectome-interpreter differentiable model; flyvis for optic lobe | not validated brain-wide against activity |
| Body, sensors, effectors | FlyGym 2.1 (MuJoCo, 42 DoF, 721-ommatidia vision, olfaction, contacts) | no VNC; descending-neuron-to-leg controller is hand-written; Warp GPU path partial; Windows unverified |
| Brain-body interface | Eon's DN mapping (DNa01/02, oDN1, MN9, antennal DNs) | hand-chosen, code unpublished, 15 ms sync step; MaleCNS VNC could replace it but no model exists |
| Neural-recording benchmark | Currier 2025 (91 visual types); Mann/Turner whole-brain imaging; flyvis 26-study suite | no single-neuron whole-brain dataset aligned to connectome IDs |
| Behavioral benchmark | FlyGym tasks; flybody imitation data; Cowley courtship with LC silencing; Shiu 164 predictions | no standardised scored suite; must be assembled |
| Degeneracy handling | flyvis ensembles; Marder framework | no established method for ranking degenerate whole-brain solutions; perturbation datasets are sparse |
