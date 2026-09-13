# To do

Goal: a fly brain model whose behaviour comes from the MaleCNS wiring, found by searching over
dynamics with the wiring fixed, scored against recordings and in a simulated body. Stretch: put
plasticity rules in the search and learn what a real brain's local credit assignment looks like.
Steps in order. Each gets its own plan when started. Details live in `research/`.

## What sets the order

Five findings, in the order they arrived.

- One global LIF met the step-3 gate only at a corner of its space and only on its fit seed,
  and the Shiu 2024 held-out assays are type-level, so a type-preserving null beat the real
  wiring on them. Cell-level targets mean recordings.
- The 3,602 neurons without a transmitter call, signed excitatory, carried the bistable band;
  step 6 signed 1,381 of them from FlyWire (`research/ignition-and-taste-path.md`).
- Every fit under the size-ramp loom converged to a GF-only brain. The fault was the
  stimulus, not the cell: with LC4 and LPLC2 driven as Ache 2019 recorded, the step-1 model at
  gain 0.8 passes the whole gate on six seeds with no rule, and the real wiring beats both
  fitted nulls on held-out (`research/shiu-on-malecns.md` "Encoder", "Fourth fit"). Two of
  the six steps so far were spent on a wrong stimulus and a batch cap that hid the answer
  (`TRAPS.md`). Check the drive before fitting the cell.
- The gate is exhausted as a fitness function. 131 candidates tie at objective 0, a silent
  escape path passes, and the within-type null clears the drive floor with a longer `tau_s`.
  An acceptance test cannot rank. The `missing-mechanisms.md` ranking does not set priority:
  the two failures it blamed on missing dynamics were sign and drive.
- The ceiling of the current class, the wiring plus one neuron model for 8,000 cell types, is
  a fly that does fly things. A body at this point yields fifty fly-like things and no fly. The
  half the connectome does not carry is what each cell is and what state it is in: intrinsic
  excitability, baseline activity, receptor and synaptic kinetics by cell family, modulation.
  OpenWorm had the wiring for 35 years and no targets, unsigned synapses, and a layer the
  graph does not carry (Randi 2023); when the worm's propagation was finally measured, the
  wiring predicted it weakly. Discussion and Astra's read:
  `docs/handoffs/2026-09-13-fly-or-fly-like.md` and `-astra.md`.

Standing rules from here. A step earns its place by a prediction committed before its
evaluation data is opened, with an error bar narrow enough to be wrong. An added mechanism
fixes a named failure and predicts something new without a refit, or it is cut. Errors are
judged against experimental reproducibility, not against a shuffled model. Nulls ask one
anatomical question each; "a randomised brain must never learn" is not a criterion. The six
seeds are stimulus replicates, not animals.

**Next: step 7c, physiology by cell family, with 7b's named failures as its targets.** 7b
scored the frozen model on Franconville 2018: above the synapse-count model and the mixed
null on the withheld pairs by one pair, tied with the within-type null, mecamylamine right
on 10 of 13 pairs, picrotoxin wrong on all 13 because the brain without its fast inhibitory
edges explodes under any cholinergic train. The targets 7c inherits, in order: the picrotoxin
explosion (stability without fast inhibition; the depression rule at identity is the first
candidate and needs no refit), IS-P onto the PB columnar types 5 to 200 times too weak on
cells with a tenth of the GF's input synapses (the size rule at identity), and inhibition
invisible at silent rest. Findings: `research/causal-propagation.md` "Results". Plan for 7b:
`docs/plans/2026-09-13-causal-propagation.md`.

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
   Findings: GF fired at 47-58 degrees with 2.5-3.5 spikes on six seeds and the taste path was
   silent, a GF-only brain. Held-out at chance. Findings: `research/shiu-on-malecns.md`
   "Second fit". Second opinion and its corrections:
   `docs/handoffs/2026-09-12-step5-second-opinion-astra.md`.
   Plan: `docs/plans/2026-09-12-second-fit-structural-rules.md`
6. Done - **Transmitter sign from data, gate corrections, refit.** `build_graph.py` writes
   `neurons.nt`, FlyWire v783's per-type `top_nt` through `flywireType` for 1,381 of the 3,602
   neurons without a MaleCNS call, and the graph is signed by it. Gate: `loom_gf` gone,
   inclusive bounds, Hz margins for the two ratios, the Shiu 2022 relay rates printed beside
   MN9. Fit: gain to 2.0, warm starts, unseen seeds in the verdict. The refit was again a
   GF-only brain, because the loom drive was wrong and the width-32 batch could not score
   Shiu's constants. Findings: `research/shiu-on-malecns.md` "Third fit".
   Plan: `docs/plans/2026-09-12-transmitter-sign-and-gate-corrections.md`
7. **Neural benchmark, in three parts, each a committed prediction.** One score per dataset
   beside `heldout.py`; one frozen model across all of them, never a fit per assay.
   - 7a. Done - **GF waveform** (Ache 2019). `waveform.py` scores `PARAMS`, frozen, against
     the recorded GF traces at r/v 10, 20, 40 and 80, per component and intact, the
     prediction committed before `build_waveform.py` digitized the figures. Holds: the LC4
     component's amplitude at every speed, the LPLC2 component's shape at r/v 20, the intact
     shape at r/v 40 and 80 at R2 0.90. Misses: every peak late, the LPLC2 component by 20 to
     49 ms, the LC4 transient's 9 ms decay against the membrane's 20, and the intact amplitude
     at 0.6 to 0.9 of the trace, gain 0.8 against the calibration's 1. The gain sweep on fresh
     seeds finds 0.78 to 0.84 green with a one-spike hole at 0.80, and the 131 accepted
     candidates spread most on the observable the recording already rejects, the LC4 decay.
     Findings: `research/gf-waveform.md`. Plan: `docs/plans/2026-09-13-gf-waveform.md`.
   - 7b. Done - **Causal propagation** (Franconville, Beron and Jayaraman 2018, eLife 37017).
     `propagation.py` stimulates `PARAMS`, frozen, as the paper stimulated 19 mapped
     central-complex types and scores the 40 withheld pairs, the dose curves and both drugs
     against the OSF tables, the matrix committed before the results were opened. Holds:
     E-PG to Delta7, ER6 and GLNO, P-EG to ER6, the sparse PB under E-PG, 17 of 18 recorded
     non-responses; balanced accuracy 0.658 against 0.636 for the mixed null and 0.589 for
     the synapse-count model, tied with the within-type null. Misses: IS-P onto the PB
     columnar types 5 to 200 times too weak, the eight inhibitory pairs at 0 (pre-registered),
     dose near linear where the fly saturates, and picrotoxin: the model saturates under
     every cholinergic train where the fly's responses shrink, so the second passing
     criterion fails. The mecamylamine ratio is on the right side of 1 on 10 of 13 pairs.
     Findings: `research/causal-propagation.md`. Plan: `docs/plans/2026-09-13-causal-propagation.md`.
   - 7c. **Physiology by cell family** (Currier and Clandinin 2025, Dryad, with Gouwens and
     Wilson 2009 PN current injection and Nagel, Hong and Wilson 2015 ORN-to-PN transmission
     as the input-output benchmarks that isolate the cell from the encoder). The hypothesis
     under test: shared equations with measured differences between cell families predict
     what identical parameters cannot, as Lappalainen 2024 found. This decides what step 11
     searches over.
   - Passing 7: one frozen model predicts two independently constrained circuits including a
     withheld perturbation, with errors within experimental reproducibility.
8. **Sensory encoders.** Loom half done: `encoders.py` drives LC4 with angular velocity and
   LPLC2 with a Gaussian in angular size per Ache 2019, 19 ms late, zero once the disc is
   static, on the right-eye cells a receptive field read from their hex-column inputs
   recruits (4.0 and 3.2 effective cells), amplitudes pinned so the direct drive into the
   right GF at gain 1 is the recorded 2.47 and 0.59 mV. Known limits: centre-distance
   recruitment suits LPLC2 and not LC4, an edge cell; the replacement is a time-dependent
   overlap between the darkening disc and each cell's input footprint, which needs a
   column-to-angle registration the wiring does not carry. Findings:
   `research/shiu-on-malecns.md` "Encoder", "Fourth fit". Plan:
   `docs/plans/2026-09-13-loom-encoder.md`. Second half, after step 7: retinotopic
   camera-to-ommatidia mapping onto the `hex1`, `hex2` columns with the optic lobe as graded
   units, mechanosensors, olfactory receptor neurons, each documented with the types it drives.
9. **Search space, decided by 7c.** In order of preference: a per-neuron rule readable from
   the graph, a global constant, a per-cell-family parameter read from a recording, and only
   then a fitted per-type parameter. Candidates: intrinsic excitability and baseline activity
   by family, conductance-based inhibition with reversal potentials, synaptic kinetics by
   receptor, a background rate for the 2 Hz rest entering through threshold. Modulation as
   state, not as a scalar on three transmitters' spikes. Wiring stays fixed.
10. **Local conditioning, before the body.** The gamma-4 mushroom-body circuit, appetitive
    first (`CLAUDE.md` "Model welfare"). Establish baseline KC recruitment, sparsity and
    KC-to-MBON transmission; fit a local dopamine-gated rule on a designated subset of Handler
    2019's pairing intervals; freeze it and predict the withheld intervals, reversal after
    repeated pairing, and the DopR1 and DopR2 perturbations; then Aso and Rubin 2016 for
    compartment-dependent acquisition and retention. Nulls ask one question each: an
    odour-preserving PN-to-KC shuffle tests whether individual assignments matter, a broken
    dopamine-to-compartment match tests that claim. Neural responses are scored before any
    behavioural decoder. Learning does not separate fly from fly-like; the pattern of
    transfer, reversal and intervention effects does.
11. **Body, with a question.** FlyGym on Windows, legs from VNC motor neuron rates, entered
    when a defined feedback or control question needs it, not as a demonstration. Never score
    the escape path on a motor neuron: GF's motor outputs are electrical synapses the
    connectome does not carry.
12. **Fly behaviour task suite.** A scored, seeded suite in the body: looming escape, walking,
    phototaxis, odour approach, grooming, odour conditioning. One number per task, run beside
    the recordings of step 7, never instead of them.
13. **The loop.** Evolutionary or gradient search over the space of step 9, scored by steps 7
    and 12, with step 2 as the control, under equal budget. Keep ensembles of winners, to see
    degeneracy and to choose the next measurement.
14. **Grow the model class when a prediction fails.** Gap junctions where innexin expression
    is known (GF output side first), neuromodulators as a third factor, dendritic nonlinearity.
    One at a time, each justified by a named failure and a new prediction.
15. **Learning at scale.** Plasticity rules in the search space across the mushroom body,
    scored on the conditioning tasks of step 12 with step 10's local result as the anchor.
    Needs step 14's third-factor neuromodulation first, or the rule fits artefacts.
