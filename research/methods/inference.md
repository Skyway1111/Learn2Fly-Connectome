# Parameter inference and candidate recordings

Survey recorded 2026-09-11. Unfetched sources and negative search results retain that status.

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
  neuropils from whole-brain calcium imaging (Mann 2017, Turner 2021; 3 um, 1.2 Hz), ~8.9 GB GPU. A published
  whole-brain-scale spiking fit to fly recordings. It fits region-level activity and uses a GRU for unexplained
  external drive. Reuse its data pipeline and loss; do not expect cell-level fidelity.
- Whole-brain imaging data: Mann/Turner (Figshare 13349282), Aimon 2019, Pacheco 2021, Schaffer 2023. BIFROST
  (Brezovec) registers imaging to connectome template space. Light-beads microscopy (Nat Commun 2026,
  s41467-026-72437-1) records 28-60 vol/s in behaving flies. Okuno et al.
  (https://www.biorxiv.org/content/10.1101/2025.07.01.662601v3) compare functional and structural connectivity with
  FlyWire. All are neuropil or voxel level. The survey did not identify a public single-neuron whole-brain recording aligned to FlyWire IDs; cell-level targets come from cell-type studies (Currier 2025, the 26 studies in flyvis, central-complex
  compass literature).
- Ring attractor: "From the fly connectome to exact ring attractor dynamics"
  (https://www.biorxiv.org/content/10.1101/2024.11.01.621596v1). The central complex is the best-characterised
  place to test whether a candidate reproduces a known dynamical regime (heading bump, path integration). Full
  text not fetched the 2026-09-11 survey.
- Behavioral benchmark suites for simulated flies: none standardised. Available parts: FlyGym tasks (rough terrain
  walking, odor-plume taxis, fly following, path integration, head stabilisation), flybody imitation datasets
  (walking and flight trajectories), Cowley's 459-pair courtship dataset with LC silencing, Shiu's 164
  activation-to-behavior predictions. The plan must assemble its own scored suite.

## Extrasynaptic signaling as a candidate

Randi et al. 2023 measured causal signal propagation in C. elegans and established a
contribution from extrasynaptic signaling. This is evidence for a route class omitted by
chemical adjacency alone. It does not identify the cause of a fly-model mismatch or explain
the history of another simulation project. Receptor, baseline, electrical, and stimulation
alternatives remain distinguishable hypotheses. [Study](https://www.nature.com/articles/s41586-023-06683-4).

## Model comparison

Physiological parameters can be non-identifiable from one output. Search over plausible
model classes as well as constants, and compare ensemble disagreement with observation noise.
An optimizer's accepted candidates are not automatically a posterior or an unbiased sample
of feasible parameter volume. A dataset that selected a mechanism is development evidence.
Reserve a new condition after model selection for independent evaluation.

Nulls answer specified anatomical questions. Compare fixed parameters and equal-budget
refits separately. Preserve input strength and report the actual amount of rewiring.
An experimentally supported mechanism must predict an additional observable or intervention.
Matching a prior forecast of model failure is not biological validation.
