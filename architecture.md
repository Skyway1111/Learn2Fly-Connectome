# Architecture

Learn2Fly constrains neuronal dynamics with a traced MaleCNS graph and physiological data.
The model supports conductance-based simulation, persistent sessions, and a session-owned
local learning rule on the KC-to-MBON edges. Body coupling is planned, not implemented.

```text
source connectomes and recordings
    -> build/build_*.py: graph, metadata, digitized targets
    -> core/connectome.py: anatomical CSR and explicit interventions
    -> core/lif.py: family rules, input raster, simulation state
    -> core/parallel.py: batched CUDA or CPU execution
    -> voltage, conductances, spikes, and censor flags
    -> physiological benchmarks and reflex divergence checks
```

## Layout

The code is one package, `learn2fly/`, split by the topics of `research/`. Module names are
unique across the package, so a bare name in a document resolves with one glob. A module with
a `__main__` runs from the repository root as `python -m learn2fly.<topic>.<name>` and writes
its outputs to `data/` there. `learn2fly.DATA` is the one home of the data path.

| Package | Holds | Modules |
|---|---|---|
| `core/` | The simulator, resource limits, and identity | `connectome`, `lif`, `parallel`, `gpu` with `cuda/` (kernel, binding, batch layout, the rule phase, its bulk replay and its two rules), `session`, `limited`, `model_identity` |
| `build/` | Source connectomes and recordings into `data/` | `build_graph` and one `build_<source>` per digitized paper or table |
| `olfaction/` | ORN synapse, PN, antennal lobe, routes | `operating`, `kazama`, `synapse`, `census`, `pn`, `siz`, `lobe`, `traces`, `generator`, `routes` |
| `mushroom_body/` | KCs, APL, odour code | `kenyon`, `representation`, `pathway` |
| `learning/` | The circuit, the rule, its experiments | `conditioning`, `plasticity`, `causal`, `learning`, `interference`, `retention`, `persistence`, `induction`, `teaching`, `loop`, `bank`, `benchmark`, `selection`, `teacher`, `baseline`, `feedback` |
| `vision/` | Looming and the optic lobe | `encoders`, `waveform`, `graded`, `polarity` |
| `validation/` | Reflexes, fits, held-out sets, propagation, the contract's scorecard, the GPU probe and its byte matrix | `reflexes`, `fit`, `heldout`, `propagation`, `scorecard`, `gpu_probe`, `gpu_matrix` |

`tests/` is flat, one file per module under test. Throwaway scripts live under `data/` and
are outside the package.

## Implementation references

| Area | Code | Reference |
|---|---|---|
| Graph, signs, counts, derived graphs | `connectome.py`, `build_graph.py` | [Connectome](docs/simulation/connectome.md) |
| Dynamics, stimuli, probes, release | `lif.py` | [State and step order](docs/simulation/state-and-integration.md) |
| Batch execution and device state | `gpu.py`, `learn2fly/core/cuda/`, `parallel.py` | [Backends](docs/simulation/backends.md) |
| Persistent experiences and branches, probe rasters from a named stream through `run(key=...)` | `session.py` | [State and step order](docs/simulation/state-and-integration.md) |
| Bounded rule: compartments, doses, traces, affine maps, strengths; the transduction's saturable clearance and cooperative read | `plasticity.py` | [Bounded rule](research/learning/bounded-rule.md), [Tonic writing](research/learning/tonic-writing.md) |
| Model identity, a headline result's bundle, its archived copies and dirty patch, its check | `model_identity.py`, `research/assets/bundles/` | [Evidence conventions](research/methods/evidence.md) |
| Test and benchmark commands | `tests/`, benchmark entry points | [Verification](docs/simulation/verification.md) |
| Performance measurements | CPU and GPU kernels | [Benchmarks](benchmarks.md) |

## Scientific surfaces

| Area | Main modules | Research |
|---|---|---|
| Rest, sugar, bitter, odor, nulls, fits | `reflexes.py`, `fit.py`, `heldout.py` | [Validation](research/validation/README.md) |
| ORN synapse, PN, inhibition, rest | `operating.py`, `kazama.py` | [Olfaction](research/olfaction/README.md) |
| The ORN synapse's forms on matched preparations, its release reading, and a PN's input from the ORN census | `synapse.py`, `census.py`, `build_trains.py` | [ORN transmission](research/olfaction/orn-transmission.md) |
| The PN's passive cable, its tree march, the star reduced from it, and the spike generators at the SIZ under the recordings' conditions | `pn.py`, `siz.py` | [PN measurement](research/olfaction/pn-measurement.md) |
| The lobe's inhibitory configurations under a PN leak pinned at the recorded no-input rest, the presynaptic factor needed and delivered, the electrical-coupling bound, the GABA-A decay | `lobe.py`, `lif.TAU_I` | [Antennal lobe](research/olfaction/antennal-lobe.md) |
| The ORN synapse's trace forms on Fig 9B's currents; Fig 8C's step through the generators and persistent sodium's identification on the DC star | `traces.py`, `generator.py` | [Traces and generator](research/olfaction/traces-and-generator.md) |
| Recurrent routes and receptor atlases | `routes.py`, `build_routes.py`, `build_receptors.py` | [Routes](research/olfaction/routes-and-atlases.md) |
| KC physiology, APL, Inada's preparation and the KC frame, `kenyon.FRAMES` | `kenyon.py`, `build_mb_synapses.py` | [Mushroom body](research/mushroom-body/README.md), [KC frame](research/mushroom-body/kc-frame.md) |
| Frozen per-KC excitability, olfactory observation masks, calyx APL contacts, membrane boundary inputs, effective KC-to-MBON strength and affine rest | `setpoint.py`, `baseline.py`, `build_huang.py` | [Operating points](research/mushroom-body/operating-points.md) |
| Odour bank, observation models, reliability, reuse, the PN controls, step 5's odour read | `representation.py` | [Odour representation](research/mushroom-body/odour-representation.md) |
| The odour pathway's audit: KC operating-point arms, recruitment per class and side, mapping, the readouts an odour reaches; `--entry`, the declared frame's entry at held-out concentrations with the outputs and DANs probed | `pathway.py` | [Odour pathway](research/mushroom-body/odour-pathway.md), [KC frame](research/mushroom-body/kc-frame.md) |
| Learning circuit, MBON readouts, conditioning protocol | `conditioning.py` | [Circuit baseline](research/learning/circuit-baseline.md) |
| Gain refit, kinetics scan, resting point, the one-KC candidate screen, and network report | `learning.py`, `build_handler.py`, `build_vrontou.py`, `build_hige.py` | [Bounded rule](research/learning/bounded-rule.md), [Tonic writing](research/learning/tonic-writing.md) |
| Looming and optic-lobe physiology | `encoders.py`, `waveform.py`, `graded.py`, `polarity.py` | [Vision](research/vision/README.md) |
| Causal propagation and pharmacology | `propagation.py` | [Propagation](research/validation/propagation-protocol.md) |
| The completion contract's rows at one identity, Shiu's comparison column, the withheld set's digest | `scorecard.py`, `heldout.shiu` | [Contract](research/validation/contract.md) |
| Learning mechanisms and experiments | `conditioning.py`, `plasticity.py`, `learning.py` | [Learning](research/learning/README.md) |
| Interference, selective writing, the mAChR-B gate at experiment level, the sparse comparator | `interference.py`, `plasticity.py` | [Interference](research/learning/interference.md) |
| A candidate rule form screened by refit: `interference.gate_forms` over `learning.candidate_rows`, beside the one-KC off-target write | `interference.py`, `learning.py` | [The gate as a rule form](research/learning/gate.md) |
| Hallem's dose series, the per-receptor dose model, the bank at a declared dilution | `build_hallem.py`, `kenyon.dose_rates`, `representation.py --dilution` | [The dose model](research/olfaction/dose-model.md) |
| The MBON's chloride reversal as one family's row with its scope printed, the KC-to-MBON pin, the MBON-to-DAN teaching loop | `teaching.py` | [Teaching loop](research/learning/teaching-loop.md) |
| Cohn's sign by driver, receptor route and graph; Hige's gamma1pedc charge, spikes and unitary against the level, the APL-to-MBON weight, the resistance and the threshold; the declared `loop.LEVEL` with the silencing arms, the odour-driven output and the launch table | `loop.py` | [Loop physiology](research/learning/loop-physiology.md) |
| The old/new/lure benchmark: one schedule through uninterrupted individuals and every comparator, the level at the tonic rest, the fixed readout on MBON05 and MBON11, the frozen-plasticity twin, Shen 2023, the coupled store and Springer and Nawrot 2021 on the same schedule | `benchmark.py` | [The benchmark](research/learning/benchmark.md) |
| The voltage gate's argument under a commanded cue | `interference.py --voltage` | [The gate as a rule form](research/learning/gate.md) |
| Matched-history contrasts under tonic activity, A then B, the association stream | `retention.py`, `interference.py` | [Retention](research/learning/retention.md) |
| The compartment bank: constants by compartment column, two compartments on one KC code; the coupled multiscale comparator sized on three accounts | `bank.py`, `plasticity.py` | [The bank](research/learning/bank.md), [the cascade](research/learning/cascade.md) |
| The induction rows: the ceiling's homogeneity, the sourced tonic rates, the per-preparation start, the dose and window curves, the sensor bracket, the receptor arms against Handler's messenger panels | `induction.py`, `learning.OneKC` | [Induction](research/learning/induction.md) |
| Matched histories at one state, proactive interference against age, reminder recovery at two declared protocols with their delivery printed, Berry's rate windows, the explant's reads, the outputs silenced, Pribbenow's interventions by the operation each needs | `persistence.py`, `retention.py` | [Persistence](research/learning/persistence.md) |
| 9R's rule forms, in the kernel as `cuda/causal.cuh`: dopamine read per receptor coupling, causal cAMP and ER release, a KC calcium sensor, and M2's protection, write tag and latent per pair, all on `plasticity.Rule`'s state through `Rule.new`'s `form` key | `causal.py` | [Causal induction](research/learning/causal-induction.md), [Persistence candidates](research/learning/persistence-candidates.md) |
| 9R's report: the M1 grid by development and held-out rows, the voltage and anatomy module rows, the network episode and the matched stream, and M2's persistence rows on `selection.Bench` | `selection.py` | [Causal induction](research/learning/causal-induction.md), [Persistence candidates](research/learning/persistence-candidates.md) |
| Step 14's teacher: the gustatory census within three synapses and the whole brain live under the GRNs, the light per DAN type solved on the frozen twin, the launches under it, the DAN reads per type and cell with the write each produces, the eight arms on 19A's stream through `benchmark.Arm.teacher` and `Arm.route`, and the four diagnostics | `teacher.py`, `benchmark.py` | [The teacher](research/learning/teacher.md) |
| Step 14R's forks: step 20's circuit forked from one state into clones sharing their raster, MBON05's synapses onto the teacher DANs cut, scaled or the cell silenced (`Connectome.cut`, `scaled`), the teacher DANs' membranes probed over a head that covers the reward's window, the four stages from synaptic input to write, the light range and the launch block's one bound | `feedback.py`, `benchmark.py` | [Feedback](research/learning/feedback.md) |

## Boundaries

Anatomical weights remain immutable contact counts. Receptor routes, release factors, and the
session's learned efficacy have different meanings: the efficacy is a per-edge factor the rule
owns and the kernels read per launch, never a write to the graph. `Params` alone is not a
model identity: family tables, route tables, inputs, source files, measurement settings, and
`plasticity.RULE` also contribute.

`pn.py` holds the full passive PN cable, which marches on its tree, and `pn.reduce`, a star on
the bifurcation with nothing fitted and an exact propagator per probe step. `siz.py` fires that
star offline from a probe's conductances. `synapse.py` holds the ORN synapse's candidate forms
as event recursions and `census.py` draws a PN's feedforward input under one. `lobe.py` moves
`lif`'s tables inside context managers and restores them. None has been
adopted into the network kernel. The graded optic-lobe model is also a
separate experiment. Current looming inputs prescribe LC4/LPLC2 activity through an inverse
calculation, rather than deriving it from a retina-to-optic-lobe simulation.

The gate guards divergence and selected pathway responses. Physiology and learning require
their own observables and interventions. [Current results](research/validation/status.md)
records the model version associated with each current headline measurement.
