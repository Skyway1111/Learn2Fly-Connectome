# To do

Goal: a fly brain model whose behaviour comes from the MaleCNS wiring, found by searching over
dynamics with the wiring fixed, scored in a simulated body. Steps in order. Each gets its own plan
when started. Details for each live in `research/`.

1. Done - **Baseline spiking brain.** Shiu 2024 LIF on `graph.parquet`, gain refit to 0.49, reflexes
   pass with the rewired null failing. Gate: `reflexes.py`. Findings: `research/shiu-on-malecns.md`.
   Plan: `docs/plans/2026-09-11-baseline-spiking-brain.md`
2. Done - **Rewired-null control.** `rewired(seed, within=None)` keeps degrees, strengths and
   sign mix and breaks who connects to whom. The gate brackets each reflex with the mixed and
   within-type nulls. Findings: `research/shiu-on-malecns.md` "Null".
   Plan: `docs/plans/2026-09-12-rewired-null-fixture.md`
3. **First fit and held-out prediction, on CPU.** The central experiment, before any more
   infrastructure. A small global search space (excitatory and inhibitory gain, `tau_s`,
   `refractory_input`, a few more, no per-type dimensions) fit to the current gate plus the two
   known failures: GF spikes per loom near 1, MN9 responding to 20 Hz sugar. Loom driven by a
   ramped LC4/LPLC2 rate, not a constant 150 Hz, so GF sits below its refractory ceiling and the
   assay can discriminate. Held out: a slice of Shiu's 164 activation-to-behaviour predictions
   and the sugar-pathway silencing effects, mapped through `flywireType`. The same optimizer with
   the same budget runs on both step-2 nulls; each null's fitted objective is reported next to
   its held-out score. Claim: real wiring beats both fitted nulls on held-out, on 2 of 3 seeds.
   Whatever this needs, in parameters and evaluations, sizes step 5.
   Plan: `docs/plans/2026-09-12-first-fit-heldout.md`
4. **Kernel state carry-over.** `lif.run` takes and returns a state (v, g, refractory counters,
   delay ring, step count) instead of allocating fresh. Gate: one 1,000 ms run and ten chained
   100 ms runs are spike-identical. Embodiment (step 7) exchanges with the body every few ms and
   the step-5 port inherits the interface.
5. **Fast batched simulator.** Move the kernel to GPU (PyGeNN or JAX) and run N brains with
   different parameters in one call, sized by what step 3 needed. Target: hundreds of candidates
   per hour on the RTX 5080. Parity test against `lif.run` on both refractory rules.
6. **Sensory encoders.** Retinotopic camera-to-ommatidia mapping, mechanosensors, olfactory
   receptor neurons. Each encoder documented with which neuron types it drives and why.
7. **Body.** Install FlyGym, confirm it runs on Windows, drive the legs from VNC motor neuron
   rates instead of hand-picked descending neurons.
8. **Fly behaviour RL environment.** A scored, seeded task suite in the FlyGym body: looming
   escape, walking, phototaxis, odour approach, grooming, odour conditioning. One number per
   task, one summary score per brain.
9. **Neural benchmark.** Collect recordings aligned to cell types (Currier 2025 visual types,
   whole-brain imaging) and score simulated activity against them, so a brain has to match how
   neurons fire as well as what the body does.
10. **Search space.** Decide which parameters vary per cell type: time constants, gain, transmitter
    sign confidence, delays, neuromodulator scaling. Wiring stays fixed. Per-type dimensions
    enter only once step 3's global space has failed a held-out target.
11. **The loop.** Evolutionary or gradient search over the space, scored by steps 8 and 9, with
    step 2 as the control, fitted under equal budget as in step 3. Keep ensembles of winners,
    not one, to see degeneracy.
12. **Grow the model class when generalisation fails.** Gap junctions, neuromodulation, dendritic
    nonlinearity, added one at a time, each justified by a held-out task the smaller class failed.
13. **Learning.** Put plasticity rules in the search space and score on conditioning tasks. Only
    after steps 1 to 12 hold, or the search finds weights that memorise instead of a rule that learns.
