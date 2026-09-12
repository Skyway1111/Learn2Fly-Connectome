# To do

Goal: a fly brain model whose behaviour comes from the MaleCNS wiring, found by searching over
dynamics with the wiring fixed, scored against recordings and in a simulated body. Stretch: put
plasticity rules in the search and learn what a real brain's local credit assignment looks like.
Steps in order. Each gets its own plan when started. Details live in `research/`.

Two findings from step 3 set the order below. One global LIF meets the reflex gate only at the
corner of its parameter space and only on the seed it was fit to, and the literature says why:
the class lacks per-neuron rules the graph can supply (`research/missing-mechanisms.md`). And
the Shiu 2024 held-out assays are type-level, so a type-preserving null beats the real wiring on
them; the wiring claim needs cell-level targets, which means recordings.

1. Done - **Baseline spiking brain.** Shiu 2024 LIF on `graph.parquet`, gain refit to 0.49, reflexes
   pass with the rewired null failing. Gate: `reflexes.py`. Findings: `research/shiu-on-malecns.md`.
   Plan: `docs/plans/2026-09-11-baseline-spiking-brain.md`
2. Done - **Rewired-null control.** `rewired(seed, within=None)` keeps degrees, strengths and
   sign mix and breaks who connects to whom. The gate brackets each reflex with the mixed and
   within-type nulls. Findings: `research/shiu-on-malecns.md` "Null".
   Plan: `docs/plans/2026-09-12-rewired-null-fixture.md`
3. Done - **First fit and held-out prediction, on CPU.** Six global `Params` fields fitted to
   the gate's `CHECKS` per wiring under one optuna budget, `fit.py`, scored on four Shiu 2024
   assays the fit never saw, `heldout.py`. Real beats the fitted mixed null on 3 of 3 seeds;
   the fitted within-type null beats real on 3 of 3; the seed-0 optimum leaves the gate red on
   seeds 1 and 2. Findings: `research/shiu-on-malecns.md` "Fit".
   Plan: `docs/plans/2026-09-12-first-fit-heldout.md`
4. **Second fit: structural rules, not more dials.** Same protocol as step 3 with three changes.
   Objective averaged over stimulus seeds 0-2. Two per-neuron rules as dimensions, each one
   float per neuron in the kernel: synaptic weight scaled by total input synapses to a fitted
   power (Tobin 2017, Moreno-Sanchez 2024: unitary EPSP tracks input resistance, GF gets 0.05 mV
   per synapse against Shiu's 0.275), and presynaptic short-term depression with a release
   fraction and recovery tau (Nagel 2015: 0.78, 0.9 s; Shih and Lo 2019: stabilises the real
   graph and not a randomised one). A third cheap dimension scales edges from neuromodulatory
   neurons 0-1. GF scored on threshold-crossing time as well as spike count. Success: gate green
   on 3 seeds at `PARAMS`, no fitted value at a bound, GF at 0.5-3 spikes per loom, real beats
   the mixed null on held-out. If the within-type null still wins, that is expected and step 6
   supplies the cell-level targets.
5. **Kernel state carry-over.** `lif.run` takes and returns a state (v, g, refractory counters,
   depression, delay ring, step count) instead of allocating fresh. Gate: one 1,000 ms run and
   ten chained 100 ms runs are spike-identical. Embodiment (step 9) exchanges with the body
   every few ms and the step-7 port inherits the interface.
6. **Neural benchmark, pulled forward.** Recordings aligned to cell types and, where possible,
   to cells: Currier 2025 visual types, whole-brain imaging, the GF whole-cell traces (Mu 2014,
   Ache 2019), PN and KC rates (Turner 2008, Wilson and Laurent 2005 for the 2 Hz rest). One
   score per dataset, run beside `heldout.py`. Reason: behaviour assays are degenerate, many
   internals pass them (Lappalainen 2024's ensemble); recordings and cell-level targets are
   what separate the real wiring from a type-preserving null.
7. **Fast batched simulator.** Move the kernel to GPU (PyGeNN or JAX) and run N brains with
   different parameters in one call. Step 3 sized it: 300 trials of 7 simulated seconds per
   wiring took 25-35 min on CPU, and the CPU is memory-bandwidth bound at about 0.4 s wall per
   simulated second aggregate, so no process pool goes further (`benchmarks.md`). Target: a
   300-trial fit per wiring in minutes. Parity test against `lif.run` on both
   refractory rules and on the step-4 rules.
8. **Sensory encoders.** Loom per von Reyn 2017: LC4 from angular velocity, LPLC2 from angular
   size, both ending before collision, so the GF drive is a pulse and the single spike is a
   threshold crossing. Then retinotopic camera-to-ommatidia mapping with the optic lobe as graded
   units (54% of the graph is optic-lobe intrinsic and non-spiking, `research/missing-mechanisms.md`),
   mechanosensors, olfactory receptor neurons. Each encoder documented with which neuron types it
   drives and why.
9. **Body.** Install FlyGym, confirm it runs on Windows, drive the legs from VNC motor neuron
   rates instead of hand-picked descending neurons. Never score the escape path on a motor
   neuron: GF's motor outputs are electrical synapses the connectome does not carry.
10. **Fly behaviour RL environment.** A scored, seeded task suite in the FlyGym body: looming
    escape, walking, phototaxis, odour approach, grooming, odour conditioning. One number per
    task, one summary score per brain.
11. **Search space.** What varies and at what level, in this order of preference: a per-neuron
    rule readable from the graph, a global constant, and only after a rule has failed a held-out
    target, a per-type parameter. Candidates from the research: conductance-based inhibition with
    reversal potentials (the fitted 3.8x inhibitory ratio is a shunting proxy), a background
    Poisson input for the 2 Hz rest, uncertain-transmitter sign. Wiring stays fixed.
12. **The loop.** Evolutionary or gradient search over the space, scored by steps 6 and 10, with
    step 2 as the control, fitted under equal budget as in step 3. Keep ensembles of winners,
    not one, to see degeneracy.
13. **Grow the model class when generalisation fails.** Gap junctions where innexin expression is
    known (GF output side first), neuromodulators as a third factor rather than as synapses,
    dendritic nonlinearity. Added one at a time, each justified by a held-out task the smaller
    class failed.
14. **Learning.** Plasticity rules in the search space, scored on conditioning tasks. The mushroom
    body is the target: dopamine-gated three-factor rules at Kenyon-cell-to-output-neuron
    synapses, compartment by compartment, with the Handler 2019 timing rule as the first
    held-out target. Needs step 13's third-factor neuromodulation first, or the rule fits
    artefacts. Only after steps 1 to 13 hold, or the search finds weights that memorise instead
    of a rule that learns.
