# Published models and inference methods

Survey recorded 2026-09-11, with additions through 2026-09-14. Performance and availability
statements describe the cited survey conditions, not universal bounds.

## Whole-brain spiking simulation

### Shiu et al. 2024, Nature 634:210, "A Drosophila computational brain model reveals sensorimotor processing"
- Paper: https://www.nature.com/articles/s41586-024-07763-9 (open text: https://pmc.ncbi.nlm.nih.gov/articles/PMC10187186/)
- On this repository's mapped feeding screen its published predictions are the comparison column, 0.829
  ([held-out](../validation/heldout.md)).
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
- Scope: a commonly used whole-brain baseline. It occupies the "wiring fixed, one global synaptic gain" point of
  the parameter space this plan wants to search. It has no fitted per-neuron dynamics, and has no intrinsic spontaneous drive or implemented learning state in that configuration.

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
  were chosen by hand and vision is "somewhat decorative". No code released. The survey did not identify an accompanying physiological benchmark or parameter-search result.
- Shiu-style LIF applied to escape/feeding suppression: https://www.biorxiv.org/content/10.64898/2025.12.14.694122v1
  (full text not fetched, bioRxiv rate limit).
- "Whole-Brain Connectomic Graph Model Enables Whole-Body Locomotion Control" (Jin, Zhu, Zhang, Sui,
  https://arxiv.org/abs/2602.17997): connectome as a graph prior for an RL locomotion controller. Parameters are
  learned by RL, which does not establish physiological fidelity. Relevant only as a benchmark competitor.
- "Visual Function Profiles via Multi-Path Aggregation" (https://arxiv.org/abs/2512.06934): steady-state linear
  propagation through the whole-brain adjacency matrix; r=0.84 against recorded ON/OFF polarity. Cheap baseline for
  "does wiring alone predict polarity".
- Berg et al., Cell, Sept 2026, MaleCNS (https://www.cell.com/cell/fulltext/S0092-8674(26)00942-6; preprint
  https://www.biorxiv.org/content/10.1101/2025.10.09.680999v1): first complete male CNS, brain plus VNC with intact
  neck connective, 166,700 neurons, 11,710 types, neuprint dataset `male-cns:v1.0` (public since 2026-06-08).
  The survey did not identify a published whole-CNS spiking model on MaleCNS. The Shiu recipe ports directly and MaleCNS ships
  per-neuron and per-T-bar NT predictions [source records](../data/connectomes.md). Brain plus VNC in one dataset is what allows descending
  neuron to motor neuron to body closure without a hand-written VNC.
- State of Brain Emulation Report 2025 (Zanichelli, Schons, Freeman, Shiu, Arkhipov, https://arxiv.org/abs/2510.15745):
  field survey, no new tooling.

## Connectome-constrained rate models

### Lappalainen et al. 2024, Nature 634:1132, flyvis
- Paper: https://www.nature.com/articles/s41586-024-07939-3 ; code: https://github.com/TuragaLab/flyvis ;
  PyPI `flyvis`; docs https://turagalab.github.io/flyvis/ ; tested on Linux, Python 3.9-3.12, PyTorch.
- Model: 64 optic-lobe cell types, 721 columns, ~45k neurons, threshold-linear rate units. Trained parameters:
  per-cell-type time constant and resting potential, per-type-pair synapse sign and strength scaling connectome
  counts. Trained by backprop on optical-flow estimation from Sintel. Shipped as an ensemble of 50 models via
  `flyvis download-pretrained`.
- Result: single-neuron tuning (T4/T5 direction selectivity and more) matched 26 experimental studies without
  fitting to any recording. Three precedents for this plan: the task is the objective, ensembles expose degenerate
  solutions, per-type parameters keep the search space to hundreds of numbers rather than millions: 734 free parameters
  for 45,669 neurons under type sharing and spatial homogeneity (read on the Europe PMC text, 2026-11-02).
- Whole-brain extension: none released. The separate flybody project models embodiment. Kim & Kim 2026
  (https://www.biorxiv.org/content/10.64898/2026.02.02.700492v1) analyse whole-brain visual feature routing from
  wiring alone, no trained model.
- Beiran & Litwin-Kumar, Nat Neurosci 2025, "Prediction of neural activity in connectome-constrained recurrent
  networks" (https://www.nature.com/articles/s41593-025-02080-4): a connectome alone under-determines activity;
  recordings from a subset of neurons make the unrecorded neurons predictable. This supports the plan's
  neural-recording benchmark and warns that a behavior-only objective leaves the parameter space degenerate.
- Cowley et al., Nature 2024, "knockout training" (https://pillowlab.princeton.edu/pubs/abs_Cowley2024knockouttraining.html):
  fits 23 LC types to courtship behavior across 459 fly pairs using per-type silencing data. Precedent for fitting
  to perturbation datasets, not only wild-type behavior.

## Mushroom-body circuit models

The learning side's named comparison models. The first two have compartments and MBON-to-DAN
feedback with abstract synapses and no connectome geometry; neither carries a tonic
background, a biochemical cascade fit on recordings, or the crepine's contacts. Huang 2024 adds
recorded voltage and connectome constraints.

### Jiang and Litwin-Kumar 2021, PLoS Comput Biol 17(8) e1009205
- Paper: https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1009205
- Model: 20 output neurons, 20 dopamine neurons and 60 recurrent feedback neurons organized
  into compartments; each compartment's DAN gates a timing-dependent KC-to-MBON rule with
  eligibility traces; the output-circuit weights are meta-learned so dopamine-gated
  plasticity alone solves conditioning, extinction and second-order tasks. Reward prediction
  error emerges as a population mode across heterogeneously tuned DANs.

### Springer and Nawrot 2021, eNeuro 8(3) ENEURO.0549-20.2021
- Paper: https://www.eneuro.org/content/8/3/ENEURO.0549-20.2021
- Model: four MBONs with lateral inhibition and two DANs, each receiving feedback from one
  excitatory MBON; a sigmoid DAN rate encodes the prediction error, so DAN-gated depression
  of the MBON drive that feeds the DAN makes the teaching signal shrink as the association is
  learned, giving single-trial step-like acquisition and extinction as a parallel opposing trace.
- Checked on the PDF, 2026-09-18: rate units in 0 to 1; 100 PNs, half active per odour at 0.2
  to 0.8, times one factor in 0.8 to 1 per network; each PN onto 5 to 15 of 2,000 KCs at 0.2,
  the top 100 kept; every KC-to-MBON weight starts at 0.01. Eq 3 is a fraction,
  `-0.6 / (1 + 200 exp(-15 x))`; eq 6 is `1 / (1 + 10000 exp(-19 x))`; R 0.3, rho 0.8, and
  delta 0.0045 per trial, gated by KC and DAN activity and floored at 0. The text after eq 7
  names the two weight sets the other way round from eq 2, and eq 2's names are the ones eqs 5
  and 8 need. Their standard protocol is 12 training trials, with learning off at the test.
  `benchmark.Springer` runs these equations on this model's PN rates per glomerulus
  ([the benchmark](../learning/benchmark.md)).

### Huang et al. 2024, Nature 634:1141, "Dopamine-mediated interactions between short- and long-term memory dynamics"
- Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC11525173/ (open text), read 2026-09-19.
- Data and model: millisecond voltage imaging of DANs and MBONs in over 500 flies during
  olfactory conditioning, and a connectome-constrained circuit model. MBON-gamma1pedc>alpha/beta
  inhibits PPL1-alpha'2alpha2 and PPL1-alpha3. Depression of its CS+ response weakens that
  feedback, so those DANs carry an integrated valence signal that gates plasticity in
  MBON-alpha3. The model predicted the inter-stimulus-interval effects on memory and the
  valence-dependent extinction dynamics.
- Role here: the named comparison for step 21's compartment array. A short-term trace that
  regulates when the long-lived compartments learn is neither an independent bank nor a passive
  transfer into a slow weight, and it cautions against requiring every teaching signal to fall
  as a prediction improves.

## Credit-assignment comparators

### Seely and Gould 2026, "Augmented Lagrangian Predictive Coding", arXiv:2605.31022
- Paper: https://arxiv.org/abs/2605.31022 ; code: https://github.com/SakanaAI/pc-alm (MIT, JAX).
- Method: predictive coding whose per-layer residual `r_l = h_l - f_l(h_{l-1})` accumulates
  into a layer-local multiplier, `lambda_l <- lambda_l + alpha r_l`, so inference carries credit
  through the depth and the weight update approaches backpropagation's. Proposition 3's linear
  convergence holds for linear networks at fixed weights. The nonlinear case is empirical.
- Checked on the code, 2026-09-16: `run_pcalm` initialises the hidden states from a forward
  pass and the duals as zeros on every call. `stop_gradient` is applied to the inferred states
  and duals before the augmented objective is differentiated with respect to the weights. The
  optimizer is Adam, batches are shuffled, and every headline run is one epoch of MNIST or
  Fashion-MNIST on residual MLPs.
- Role here: a credit-assignment comparator for step 19's learned-representation rows, at the
  same sequential task, memory budget and old-memory tests as the rule. Its duals persist
  within one inference and never across experiences, so the method stores nothing between
  them and is not a candidate memory mechanism. A biological reading would first have to name
  the residual's physical route and an intervention that separates it from simpler mechanisms.
