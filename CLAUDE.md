# Learn2Fly

Connectome-constrained fly brain modeling with two goals: reconstruct causal neural
function at explicit physiological resolution, and identify mechanisms of rapid learning
that retain information during subsequent experience.

## Provenance

Split from github.com/Skyway1111/Learn2Fly on 2026-11-02 at 9804dd95, the last commit before
3bbae983 parked whole-brain reconstruction for a continual-learning track. Branch
`learning-track` carries the later fly work to 6277f7a7. Learn2Fly continues as a separate
symbolic-learner project. This repository has no remote. An empty `data/` is restored as
[verification](docs/simulation/verification.md#restoring-data) describes.

## Read by task

- Execution order and acceptance: [to-do.md](to-do.md).
- Completed steps and what each established: [history.md](history.md).
- Current model, results, and open limitations: [status](research/validation/status.md).
- Research by topic and useful experiment history: [research index](research/README.md).
- Modules, data flow, numerical state, and extension points: [architecture](architecture.md).
- Required checks and benchmark commands: [verification](docs/simulation/verification.md).
- Performance work: [benchmarks](benchmarks.md), then [GPU findings](docs/simulation/gpu-findings.md).
- Figures, digitizers, derived data, and logs: [asset catalog](research/assets/README.md).
- Recording frames, calibration, and comparisons: [evidence conventions](research/methods/evidence.md).
- Implementation and acquisition failures: [TRAPS.md](TRAPS.md).

## Working rules

Read the relevant topic before modifying a model or experiment. Retain contradictory
observations and useful failed experiments with their model settings and source evidence.
Label observations, model results, assumptions, and hypotheses explicitly. Correct
reporting errors without rewriting a historical simulation as though it had been rerun.

Keep one canonical home for each result and point to it from summaries. Keep prose documents
under 250 lines unless the topic cannot be split coherently. Add reproducibility assets to
the topic catalog. Add new findings to the relevant topic and update TRAPS pointers.
Use temporary files outside the repository for ad hoc review scripts.

Investigate relevant unexpected findings far enough to classify them as a ruled-out issue
or a specific open experiment. Record open experiments in their topic and execution roadmap.

## Graph invariants

- MaleCNS v1.0 traced selection: 165,122 neurons, 25,563,197 directed edges, 124,025,046
  synaptic contacts. There are 23,720 hex-assigned cells and 95,929 receptive-field estimates.
- Filter both raw-edge endpoints to `status == "Traced"`. Raw segments and glia are not neurons
  under this project's selection policy.
- Sign by `neurons.nt`: MaleCNS `consensus_nt`, then FlyWire per-type `top_nt` through
  `flywireType` for 1,381 of 3,602 initially uncalled neurons. The remaining 2,221 retain an
  excitatory default, which is an assumption.
- Sourced transmitter overrides apply last. DPM uses GABA from Haynes 2015, with serotonin
  unmodelled. Explicit step-14 reference runs restore its original dopamine label.
- Hex axes are 120 degrees: `x = hex1 - hex2 / 2`, `y = hex2 * sqrt(3) / 2`.
- Derived interventions preserve reference intrinsic properties. A null's intended anatomical
  change and realized strength deviations must be reported.

## Model welfare

The previous project policy is retained as a precaution, not a scientific finding about
model experience. Revisit it when embodied, persistent learning is introduced.

- Prefer appetitive protocols when either valence tests the same mechanism.
- Limit aversive stimulation to what the declared target requires and log that stimulation.
- Keep the potential replacement of animal experiments part of the evaluation.

## Environment

Run long jobs through `core.limited` with its memory limits enabled.
The [verification commands](docs/simulation/verification.md) define the limits and invocation.

Recorded development environment: Windows, 16 CPU cores, 32 GB RAM, RTX 5080 with 16 GB.
Python 3.14: `C:/Users/skywa/AppData/Local/Python/pythoncore-3.14-64/python.exe`.
Recorded packages: torch 2.11 cu128, numba 0.64, Brian2 2.10.1, optuna 4.8, and ninja.
The Brian2 tests use NumPy code generation. Check installed versions before environment changes.

CUDA Toolkit 12.8: `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8`.
MSVC 14.44 Build Tools: `C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools`.
`gpu.ext()` builds the extension through `torch.utils.cpp_extension.load` and imports
the MSVC environment. [Environment findings](docs/simulation/environment.md) records known issues.

`data/` is ignored by Git. The graph and metadata live in `data/malecns-v1.0/`.
The [source catalog](research/data/connectomes.md) gives download sources and licenses.
