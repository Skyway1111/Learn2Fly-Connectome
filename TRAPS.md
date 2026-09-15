# Findings index

Detailed findings live with their topic. Add new root causes to that canonical record and
update this index when a new category is needed. Historical failures retain their original
configuration; current limitations are labeled separately.

| Problem | Reference |
|---|---|
| Delays, pending inputs, reset, refractory semantics, reference leak, probe identity | [Numerical findings](docs/simulation/numerical-findings.md) |
| Censored continuation, forced-spike collisions, soma side against dendrite side, stimuli outside a run | [Numerical findings](docs/simulation/numerical-findings.md) |
| CUDA synchronization, event pools, array identity, state ordering, compiler layout | [GPU findings](docs/simulation/gpu-findings.md) |
| Windows paths, compilation, redirected output, historical edit hooks | [Environment findings](docs/simulation/environment.md) |
| Data selection, release differences, schemas, source URLs | [Connectome sources](research/data/connectomes.md) |
| Source access, supplements, figure acquisition | [Acquisition findings](research/data/acquisition.md) |
| Scales, event detection, recording frames, masks, current/voltage distinctions | [Digitization findings](research/data/digitization.md) |
| Input moments, ORN census, release noise, covariance | [Input statistics](research/olfaction/input-statistics.md) |
| Threshold provenance and reduced-cable time-step error | [PN mechanisms](research/olfaction/pn-mechanisms.md) |
| Depression, conditioning history, and kinetic transfer | [ORN synapse](research/olfaction/orn-synapse.md) |
| Inhibitory routes, solved leak, gain, and controller interpretations | [Olfaction](research/olfaction/README.md) |
| APL loading, locality, persistence, and observation mismatch | [APL controls](research/mushroom-body/apl-controls.md) |
| Sparse representations, selective writing, retention, and recovery | [Learning](research/learning/README.md) |
| Frozen learning circuit, MBON readouts, the APL shunt, gamma compartments | [Circuit baseline](research/learning/circuit-baseline.md) |
| Handler's interval sign, the tau_k grid's cap, bilateral PPL1 cells, the unbounded efficacy, the Hige compartment misses | [Timing rule](research/learning/timing-rule.md) |
| An efficacy applied after the float32 gain product, a lazy trace read before its sweep, a rule built on a one-sided KC subset | [Numerical findings](docs/simulation/numerical-findings.md) |
| Gate degeneracy, fit bounds, null strength, and transmitter selection | [Validation](research/validation/README.md) |
| Loom inverse input, GF timing, optic-lobe polarity | [Vision](research/vision/README.md) |
