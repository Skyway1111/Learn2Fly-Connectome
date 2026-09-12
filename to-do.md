# To do

Goal: a fly brain model whose behaviour comes from the MaleCNS wiring, found by searching over
dynamics with the wiring fixed, scored in a simulated body. Steps in order. Each gets its own plan
when started. Details for each live in `research/`.

1.  Done - **Baseline spiking brain. Done.** Shiu 2024 LIF on `graph.parquet`, gain refit to 0.49, reflexes
   pass with the rewired null failing. Gate: `reflexes.py`. Findings: `research/shiu-on-malecns.md`.
   Plan: `docs/plans/2026-09-11-baseline-spiking-brain.md`

2. Done - **Rewired-null control.** `rewired(seed, within=None)` keeps degrees, strengths and
   sign mix and breaks who connects to whom. The gate brackets each reflex with the mixed and
   within-type nulls. Findings: `research/shiu-on-malecns.md` "Null".
   Plan: `docs/plans/2026-09-12-rewired-null-fixture.md`

3. **Fast batched simulator.** Move the kernel to GPU (PyGeNN or JAX) and run N brains with
   different parameters in one call. Target: hundreds of candidates per hour on the RTX 5080.
4. **Sensory encoders.** Retinotopic camera-to-ommatidia mapping, mechanosensors, olfactory
   receptor neurons. Each encoder documented with which neuron types it drives and why.
5. **Body.** Install FlyGym, confirm it runs on Windows, drive the legs from VNC motor neuron
   rates instead of hand-picked descending neurons.
6. **Fly behaviour RL environment.** A scored, seeded task suite in the FlyGym body: looming
   escape, walking, phototaxis, odour approach, grooming, odour conditioning. One number per
   task, one summary score per brain.
7. **Neural benchmark.** Collect recordings aligned to cell types (Currier 2025 visual types,
   whole-brain imaging) and score simulated activity against them, so a brain has to match how
   neurons fire as well as what the body does.
8. **Search space.** Decide which parameters vary per cell type: time constants, gain, transmitter
   sign confidence, delays, neuromodulator scaling. Wiring stays fixed.
9. **The loop.** Evolutionary or gradient search over the space, scored by steps 6 and 7, with
   step 2 as the control. Keep ensembles of winners, not one, to see degeneracy.
10. **Grow the model class when generalisation fails.** Gap junctions, neuromodulation, dendritic
    nonlinearity, added one at a time, each justified by a held-out task the smaller class failed.
11. **Learning.** Put plasticity rules in the search space and score on conditioning tasks. Only
    after steps 1 to 10 hold, or the search finds weights that memorise instead of a rule that learns.
