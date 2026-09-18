# Historical stage map

Historical stage labels belong to the recorded experiment sequence, not the current roadmap.
Topic records retain the source observations, numerical results, model settings, and relevant
hypotheses. Reviewer dialogue, duplicate plans, and subjective probability estimates are removed.

## Experiment sequence

| Historical label | Evidence home |
|---|---|
| Baseline, first fit, and early gain window | [Fit history](../validation/fit-history.md) |
| Anatomical null construction | [Nulls](../validation/nulls.md) |
| Structural rules and sign correction | [Structural fit](../validation/structural-fit.md), [taste path](../validation/taste-path.md) |
| CUDA implementation | [Backends](../../docs/simulation/backends.md), [performance](../../benchmarks.md) |
| Loom encoder and waveform | [Input](../vision/loom-input.md), [GF results](../vision/gf-results.md) |
| Causal propagation and optic-lobe polarity | [Propagation](../validation/propagation-results.md), [optic lobe](../vision/optic-lobe.md) |
| Conductance, resistance, and gain experiments | [Physiology](../olfaction/physiology-rule-tests.md), [gain](../olfaction/gain-wall-experiments.md) |
| Inhibition and controllers, 9a–9g | [Olfaction](../olfaction/README.md) |
| ORN synapse, 15a | [ORN transmission](../olfaction/orn-synapse.md) |
| Mushroom-body circuit, 10a and APL 15c | [Circuit](../mushroom-body/circuit.md), [controls](../mushroom-body/apl-controls.md) |
| Current-order instruments, step 1 | [Instrument retests](../olfaction/instrument-retests.md), [numerics](../../docs/simulation/numerical-findings.md) |
| Current-order PN rest, step 2 | [PN rest](../olfaction/pn-rest.md) |
| Current-order PN mechanisms, step 3 | [PN mechanisms](../olfaction/pn-mechanisms.md), [input statistics](../olfaction/input-statistics.md) |

## Retired record names

| Previous record | Primary topic home |
|---|---|
| `docs/plans/2026-09-11-baseline-spiking-brain.md` | [README](../validation/README.md) |
| `docs/plans/2026-09-12-first-fit-heldout.md` | [README](../validation/README.md) |
| `docs/plans/2026-09-12-gpu-batched-kernel.md` | [backends](../../docs/simulation/backends.md) |
| `docs/plans/2026-09-12-rewired-null-fixture.md` | [README](../validation/README.md) |
| `docs/plans/2026-09-12-second-fit-structural-rules.md` | [README](../validation/README.md) |
| `docs/plans/2026-09-12-transmitter-sign-and-gate-corrections.md` | [README](../validation/README.md) |
| `docs/plans/2026-09-13-causal-propagation.md` | [propagation-protocol](../validation/propagation-protocol.md) |
| `docs/plans/2026-09-13-gf-waveform.md` | [README](../vision/README.md) |
| `docs/plans/2026-09-13-loom-encoder.md` | [README](../vision/README.md) |
| `docs/plans/2026-09-13-physiology-by-family.md` | [README](../olfaction/README.md) |
| `docs/plans/2026-09-13-search-space.md` | [README](../olfaction/README.md) |
| `docs/plans/2026-09-13-self-regulation.md` | [README](../olfaction/README.md) |
| `docs/plans/2026-09-14-instruments-and-record.md` | [state-and-integration](../../docs/simulation/state-and-integration.md) |
| `docs/plans/2026-09-14-orn-synapse-and-mushroom-body.md` | [circuit](../mushroom-body/circuit.md) |
| `docs/plans/2026-09-14-pn-at-rest.md` | [README](../olfaction/README.md) |
| `docs/plans/2026-09-14-step9-reopened.md` | [README](../olfaction/README.md) |
| `docs/plans/2026-09-14-what-fires-the-pn.md` | [README](../olfaction/README.md) |
| `research/2026-09-13-project-review.md` | [evidence](evidence.md) |
| `research/2026-09-14-fable-review.md` | [input-statistics](../olfaction/input-statistics.md) |
| `research/2026-09-14-project-review.md` | [evidence](evidence.md) |
| `research/academic-tooling.md` | [published-models](published-models.md) |
| `research/causal-propagation.md` | [propagation-protocol](../validation/propagation-protocol.md) |
| `research/community-projects.md` | [community-models](community-models.md) |
| `research/data-sources.md` | [connectomes](../data/connectomes.md) |
| `research/gain-wall.md` | [gain-wall-experiments](../olfaction/gain-wall-experiments.md) |
| `research/gf-waveform.md` | [gf-results](../vision/gf-results.md) |
| `research/ignition-and-taste-path.md` | [taste-path](../validation/taste-path.md) |
| `research/inhibition-by-receptor.md` | [inhibition-local-results](../olfaction/inhibition-local-results.md) |
| `research/kenyon-cell-benchmark.md` | [physiology](../mushroom-body/physiology.md) |
| `research/loom-encoder.md` | [loom-input](../vision/loom-input.md) |
| `research/missing-mechanisms.md` | [inference](inference.md) |
| `research/optic-lobe-polarity.md` | [optic-lobe](../vision/optic-lobe.md) |
| `research/physiology-by-family.md` | [physiology-sources](../olfaction/physiology-sources.md) |
| `research/route-audit.md` | [routes-and-atlases](../olfaction/routes-and-atlases.md) |
| `research/shiu-2024-predictions.md` | [heldout](../validation/heldout.md) |
| `research/shiu-on-malecns.md` | [fit-history](../validation/fit-history.md) |
| `to-do.md`, steps 1 to 12 as written at `85ce80c` | [roadmap-2026-09-17-steps-1-12](../validation/roadmap-2026-09-17-steps-1-12.md) |

## Consolidated reviews and handoffs

The dated handoffs covered structural fits, looming, model resolution, physiology,
receptor routes, and continual learning. Their unique findings now reside in the
corresponding topic records. Shared scientific comparison rules are in [evidence](evidence.md).
Learning-specific hypotheses and corrections are in [learning](../learning/README.md).
Source-access and numerical defects are in the [findings index](../../TRAPS.md).
