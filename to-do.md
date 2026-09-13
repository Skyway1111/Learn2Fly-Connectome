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

A third finding, from the trace after step 5 (`research/ignition-and-taste-path.md`): the
3,602 neurons with no transmitter call, signed excitatory by Shiu's convention, carried the
bistable band, and 67 antennal-lobe local neurons among them carried most of it. Step 6 signed
them from FlyWire. On the signed graph the step-1 model, Shiu's constants and one gain, meets
every check except the two GF checks over gain 0.7-1.0 on the real wiring and not on the mixed
null. The GF checks fail because the loom drive is a monotonic size ramp on 311 cells, and any
fit under that drive converges to a GF-only brain (steps 5 and 6).

**Next: the loom encoder, the first half of step 8, pulled ahead of step 7.** Plan:
`docs/plans/2026-09-13-loom-encoder.md`. Facts: `research/loom-encoder.md`. LC4 fires with
angular velocity, LPLC2 with a Gaussian in angular size, both delayed 19 ms and both silent
once expansion stops at 90 degrees. A few cells recruited by receptive fields read from their
hex-column inputs carry it. Two amplitudes are pinned so the direct drive into the GF matches
the recorded LC4 and LPLC2 components, and a drive check in mV replaces the spike floor.
Success: `python reflexes.py` green on six seeds at Shiu's constants with one gain in
0.7-1.0, no rule needed; then the refit protocol decides whether the rules buy anything.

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
4. Done - **GPU batched kernel with state carry-over.** `gpu/kernel.cu` runs N brains with
   their own `Params`, stimuli and durations over one graph in one cooperative launch, `delay`
   steps per block in registers, spike-identical to `lif.run` in float64 and float32 in
   production; `State` chains runs; `parallel.run_many` dispatches to it. A candidate's seven
   gate trials cost 0.16 s at batch width 32 against 3.4 s on the CPU pool, a 300-trial fit
   68 s per wiring against 28 min, held-out 4 s per seed against 38. Numbers: `benchmarks.md`. Plan: `docs/plans/2026-09-12-gpu-batched-kernel.md`
5. Done - **Second fit: structural rules, not more dials.** Step-3 protocol with the objective
   averaged over stimulus seeds 0-2 and four `Params` dimensions added: `size_power` (weights
   onto a cell scale by its input count to a power), `release` and `tau_rec` (presynaptic
   depression carried with the spike) and `modulatory` (dopamine, octopamine and serotonin
   spikes scaled 0-1), on both kernels with f64 parity. GF gained a threshold-crossing check.
   Findings: GF now fires at 47-58 degrees with 2.5-3.5 spikes on six seeds, the fly's
   behaviour, and no dial is at a bound. The taste path is silent: every rule removes drive
   from a path that had no margin at gain 1.0, and the size rule renormalises gain at a median
   cell so the 1.0 ceiling binds; gain 2.0 restores feeding but GF over-fires again, a 12.5x
   separation the rule cannot give two cells 5.9x apart in input count. Held-out is chance for
   every wiring. Findings: `research/shiu-on-malecns.md` "Second fit". Second opinion and its
   corrections (the `loom_gf` window rejects a fly-like GF, `w_syn` is not an EPSP, the ratio
   guard poisons the seed mean): `docs/handoffs/2026-09-12-step5-second-opinion-astra.md`.
   Step 6 carries every fix.
   Plan: `docs/plans/2026-09-12-second-fit-structural-rules.md`
6. Done - **Transmitter sign from data, gate corrections, refit.** `build_graph.py` writes
   `neurons.nt`, FlyWire v783's per-type `top_nt` through `flywireType` for 1,381 of the 3,602
   neurons without a MaleCNS call, and the graph is signed by it. Gate: `loom_gf` gone (its
   400-550 ms window rejected a fly-like spike at 390 ms), inclusive bounds, Hz margins for the
   two ratios, the Shiu 2022 relay rates printed beside MN9. Fit: gain to 2.0, warm starts,
   unseen seeds in the verdict. Refit under all of it: the real wiring's best trial is again a
   GF-only brain, objective 2.0 on all six seeds, GF at 39-60 degrees with 1.5-2.5 spikes and
   MN9 silent, because three GF checks outweigh two MN9 checks while the loom drive is wrong.
   Held-out at chance. Findings: `research/shiu-on-malecns.md` "Third fit".
   Plan: `docs/plans/2026-09-12-transmitter-sign-and-gate-corrections.md`
7. **Neural benchmark, pulled forward.** Recordings aligned to cell types and, where possible,
   to cells: Currier 2025 visual types, whole-brain imaging, the GF whole-cell traces (Mu 2014,
   Ache 2019), PN and KC rates (Turner 2008, Wilson and Laurent 2005 for the 2 Hz rest). One
   score per dataset, run beside `heldout.py`. Reason: behaviour assays are degenerate, many
   internals pass them (Lappalainen 2024's ensemble); recordings and cell-level targets are
   what separate the real wiring from a type-preserving null.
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
    reversal potentials (the step-3 3.8x inhibitory ratio is a brake on the ignition that the
    transmitter sign carries; measure what is left of it after the sign fix), a background
    Poisson input for the 2 Hz rest. The uncertain-transmitter sign is a data step, not a fit
    dimension: FlyWire signs 1,381 of the 3,602, and the 2,221 VNC and untyped rest are the
    open question. Wiring stays fixed.
12. **The loop.** Evolutionary or gradient search over the space, scored by steps 7 and 10, with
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
