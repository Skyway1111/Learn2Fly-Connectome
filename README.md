# Learn2Fly

**Goal.** Build a model of one fly's brain from its connectome that is accurate to the
empirical papers. Then connect it to a digital fly body and watch it behave.

## Where it stands

1. **Brain from the connectome.** Done: MaleCNS v1.0, 165,122 traced neurons and 25.6M edges,
   brain and VNC, as conductance LIF neurons on the GPU at about 7 ms of GPU time per simulated
   brain-second.
2. **Accurate to the papers.** In progress. Feeding (proboscis extension, Shiu 2022 and 2024) is
   the active front; olfaction, the mushroom body and its learning rule, and looming escape each
   match some recordings and miss others. [findings.md](findings.md) has every row.
3. **Digital body.** Not started. FlyGym / NeuroMechFly v2 is the likely body; the VNC's motor
   neurons are already in the graph.
4. **Behaviour.** Not started. Comes with the body.

## Change something, see what it does

```
python -m learn2fly.check --watch      # reads the model on every save, ~4.5 s from save to report
python -m learn2fly.check              # one read
python -m learn2fly.check --full       # plus the joint PER likelihood, about a minute
```

The check reads the current model against the fast empirical rows: reflexes (rest, sugar and
bitter to MN9, loom to the giant fiber, odour to PNs), Shiu 2024's held-out activation calls,
required silencing and recorded rest rates. It prints what holds, what misses and by how much.
It reads one seed: a row or two moving is seed noise, so decide on `--seeds 3`. After a kernel
edit, `python -m learn2fly.check --kernel` holds the GPU against the CPU kernel in seconds.

The current model is `validation.joint.model` at the fitted values in
[learn2fly/current.json](learn2fly/current.json). Edit a value there, a table in
`learn2fly/core/lif.py`, a knob in `learn2fly/validation/solver.py` or `joint.py`, or the kernel
in `learn2fly/core/cuda/`, and the watcher reads again. [architecture.md](architecture.md) maps
what lives where.

Fit the feeding model's knobs to the PER data with
`python -m learn2fly.validation.joint --study NAME --sampler cmaes --start STUDY:TRIAL`.

## Data

`data/` is untracked. The graph comes from MaleCNS v1.0 (Berg et al., Cell 2026, CC-BY 4.0):
`body-annotations`, `body-neurotransmitters` and `connectome-weights` from
`storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/` into
`data/malecns-v1.0/`, FlyWire v783 annotations (Schlegel, commit 17fc5772) and Shiu's
`Drosophila_brain_model` files into `data/flywire-v783/` and `data/shiu-2024/`. Then
`python -m learn2fly.build.build_graph`. Each recording target has its builder in
`learn2fly/build/`, whose docstring names its source.
