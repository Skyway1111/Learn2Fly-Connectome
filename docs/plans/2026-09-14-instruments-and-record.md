# Instruments and the record

## Goal

Complete `to-do.md` step 1 with faithful interventions, continuous sessions, and identifiable benchmark results.

## Decisions

- Work on `master`, preserving the existing `to-do.md` edits.
- Keep intrinsic leak from each cell's reference graph under the same parameters and rules.
- Store unfinished slow and modulatory input in persistent state on both backends.
- Measure Kazama's individual VM2 EPSC amplitudes under the recorded stimulation history.
- Deliver APL light as conductance while retaining its graded release and absence of spikes.
- Print the code revision, graph hash, and effective rule identity for benchmark configurations.
- Keep corrected scientific results in the existing antennal-lobe and Kenyon notes.
- Follow `CLAUDE.md` gates. Existing physiological failures remain measurements, not targets for this repair.

## Shape

| Home | Responsibility |
|---|---|
| `connectome.py`, `lif.operating_point` | Reference cell identity and leak through graph transformations |
| `lif.State`, `gpu.State`, both kernels, `session.py` | Persistent pending inputs and true block boundaries |
| `lif.Stimulus`, preparation and kernels | Graded conductance stimulation |
| `operating.py` | VM2 current readout and 15a probe report |
| `kenyon.py` | Inada APL conductance assay and report |
| `model_identity.py`, benchmark entry points | Deterministic model identity |
| `tests/` | Intervention, split-session, current-readout, and graded-drive regressions |
| Existing research notes, `TRAPS.md` | Corrected interpretations and numerical evidence |

## Success criteria

`to-do.md` step 1 is the acceptance contract. The additional checks bind its implementation:

- Derived graphs retain reference leaks under acute changes, including DM6 near -72.7 mV at the default model.
- CPU and f64 GPU match an unsplit experience through a partial block with active slow and modulatory input.
- Session snapshots preserve the pending state and resume reproducibly.
- The current readout excludes the accumulated voltage response and uses VM2's stimulus history.
- APL receives conductance, emits no spikes, and releases through the graded path.
- Changing graph content, parameters, or runtime rules changes the reported identity.
- The 15a probe and Inada Fig 5C to 5D reruns carry identity lines.
- The notes record the loading control, resting event rate, and KC overlap beside PN and ORN overlap.
- Ruff and the complete test suite pass. The six-seed reflex gate is rerun and its failures reported.

## Banned shortcuts

- Do not refit physiology to hide a changed measurement.
- Do not flush pending inputs at an arbitrary launch end.
- Do not call forced APL spikes a graded light stimulus.
