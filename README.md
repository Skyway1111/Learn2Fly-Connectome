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

Everything that defines the model is in **[learn2fly/model.py](learn2fly/model.py)**. It opens
with `MECHANISMS`, every brain-level mechanism known in flies (76: cells, synapses,
neuromodulation, plasticity, structural change, internal states, glia, the periphery), each
marked modeled (a working switch), run only in a circuit experiment, or absent with what modeling
it would take. Then the cell and synapse tables with their sources, the edits to the graph, every
fitted knob with its cell group, value and bounds, and the stimulus boundary. Edit it, then:

```
python -m learn2fly.check --watch      # the fast check on every save, about 5 s from save to report
python -m learn2fly.check              # the fast check once, under 10 s
python -m learn2fly.check --full       # every empirical evaluation and impossible value, about 65 s
```

The fast check catches what is immediately wrong: a knob outside its bounds or a non-finite rule,
ignition or cells at impossible rates at rest, and the fast empirical rows (reflexes, Shiu 2024's
held-out activation calls, required silencing, recorded rest rates, the antennal lobe). It reads
one seed, so a row or two moving is seed noise. The full check adds the PER likelihood with every
condition the model misses, the relays' calcium, the readout's plausibility, the looming giant
fiber and causal propagation, on two seeds, and prints each failure. Both exit 1 on any failure.

Fit the knobs to the PER data with
`python -m learn2fly.validation.joint --study NAME --sampler cmaes --start STUDY:TRIAL`, then
`python -m learn2fly.check --adopt STUDY:TRIAL` writes a trial's values into model.py. After a
kernel edit, `python -m learn2fly.check --kernel` holds the GPU against the CPU kernel.

## Data

`data/` is untracked. The graph comes from MaleCNS v1.0 (Berg et al., Cell 2026, CC-BY 4.0):
`body-annotations`, `body-neurotransmitters` and `connectome-weights` from
`storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/` into
`data/malecns-v1.0/`, FlyWire v783 annotations (Schlegel, commit 17fc5772) and Shiu's
`Drosophila_brain_model` files into `data/flywire-v783/` and `data/shiu-2024/`. Then
`python -m learn2fly.build.build_graph`. Each recording target has its builder in
`learn2fly/build/`, whose docstring names its source.
