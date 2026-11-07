# Learn2Fly

Goal, state and the run loop: [README.md](README.md). Where things live and the model's
equations: [architecture.md](architecture.md). What matches the data: [findings.md](findings.md).
Speed: [benchmarks.md](benchmarks.md). The Lobe, the general learner after `learning/general.py`,
is its own repository: [Lobe](https://github.com/Skyway1111/Lobe) (`../Lobe`).

## Working rules

- Edit the model in `learn2fly/model.py`; check with `python -m learn2fly.check` (under 10 s), and
  `--full` before calling a change done. Report results as observation
  (the paper's) or model value, with the source.
- A finding goes in findings.md, replacing what it supersedes. History lives in git.
- Every part, width and number is on trial for size and speed: before a choice is kept, ask why
  it cannot be smaller or faster (a width halved, a precision lowered, a part removed, a step
  fused) and run the cheapest test that answers. A choice not yet tried stays listed as untried
  where it is documented.
- Ad hoc scripts go outside the repository.

## Graph invariants

- MaleCNS v1.0 traced selection: 165,122 neurons, 25,563,197 directed edges, 124,025,046
  synaptic contacts. Both raw-edge endpoints `status == "Traced"`.
- Sign by `neurons.nt`: MaleCNS `consensus_nt`, then FlyWire per-type `top_nt` through
  `flywireType` for 1,381 of 3,602 uncalled neurons; the remaining 2,221 default to excitatory
  (an assumption). DPM is GABAergic (Haynes 2015).
- Hex axes are 120 degrees: `x = hex1 - hex2 / 2`, `y = hex2 * sqrt(3) / 2`.

## Environment

Windows, 16 cores, 32 GB RAM, RTX 5080 16 GB. Python 3.14 at
`C:/Users/skywa/AppData/Local/Python/pythoncore-3.14-64/python.exe`; torch 2.11 cu128, numba
0.64, optuna 4.8. CUDA 12.8 at `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8`, MSVC
14.44 Build Tools; `gpu.build` imports the MSVC environment itself. `data/` is ignored by Git.

## Model welfare

A precaution, not a finding about model experience: prefer appetitive protocols where either
valence tests the same mechanism, and limit aversive stimulation to what the experiment needs.
Revisit when the model is embodied and learns persistently.
