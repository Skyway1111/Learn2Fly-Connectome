# To do

Goal: a fly brain model whose behaviour comes from the MaleCNS wiring, found by searching over
dynamics with the wiring fixed, scored against recordings and in a simulated body. Stretch: put
plasticity rules in the search and learn what a real brain's local credit assignment looks like.
Steps in order. Each gets its own plan when started. Details live in `research/`.

## What sets the order

Six findings, in the order they arrived.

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
- Step 8's wall is not the input-resistance rule. The class has no feedback on a cell's own
  activity beyond its refractory period and the driving force's saturation, both
  instantaneous, so the network is a branching process with one loop gain, dead below it
  and past its cap above it, and normalising every cell by its input count gives every cell
  the same loop gain. Under the recorded spontaneous ORN rate the antennal lobe ignites within 50 ms
  at any gain from 0.05, because Shiu's 7 mV to threshold makes a PN an integrator of its 40
  ORNs where the fly's PN sits 20 mV below threshold. Widening the distance moves the wall
  threefold and opens no window; activity-dependent feedback is the only change that fires
  MN9 under the cap. Two data errors sit beside it: the resistance rule is anchored at the
  GF, the lowest R x N cell of the 13 recorded, and the KC-to-KC synapses, 63% of a KC's
  excitatory input, are muscarinic and net inhibitory in the fly (Manoim 2022). In the fly
  the parameters this search cannot find are outputs of each cell's own regulation (Baines
  2001; Kazama and Wilson 2008; Abdelrahman and Lin 2021), not inputs.
  `research/gain-wall.md`. The review of that reading and of this plan, which keeps
  receptor-specific meaning, labels calibration apart from withheld, tests one controller
  at a time and makes sequential learning step 10's first test:
  `research/2026-09-13-project-review.md`.

Standing rules from here. A step earns its place by a prediction committed before its
evaluation data is opened, with an error bar narrow enough to be wrong. An added mechanism
fixes a named failure and predicts something new without a refit, or it is cut. Errors are
judged against experimental reproducibility, not against a shuffled model. Nulls ask one
anatomical question each; "a randomised brain must never learn" is not a criterion. The six
seeds are stimulus replicates, not animals. A per-neuron value is derived by a rule with few
constants, never fit per neuron, and the rule earns its place by predicting recorded
physiology it was not given. A null runs under the same rule as the real wiring.

**Next: step 9, the operating point as an output, with the physiology it is not given
withheld.** Two data fixes first, each gated and each a prediction the Kenyon benchmark
rescores: the resistance rule re-anchored at its free intercept with the KC classes at one
input resistance, and the KC-to-KC synapses' fast excitation removed. Then inhibition by
receptor, tested on the antennal lobe alone since it ignites first: presynaptic GABA-B on
ORN release, a slow postsynaptic GABA-B at E_K and the fast conductance, one at a time
against the recorded PN and LN rates. Then the operating point, static first with the 13
families read in one reference frame, and, if the wall remains, one controller at a time,
the per-neuron threshold distance relaxed to a family target rate under the baseline and
natural appetitive stimuli, every per-neuron value derived, run to its fixed point and
frozen, with the recorded thresholds, the unused rest rates, Chen 2026's current steps,
held-out and propagation as the predictions and the regulated rewired wiring as the null. A
fit, over the rule's constants only, comes after and only for a named failure. Step 10
starts now in parallel on the mushroom-body subgraph with persistent learning state, and
its first acceptance test is sequential: learn A then B and keep A. The encoders' second
half, the body and everything after wait on a brain that holds still.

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
   - 7c. Done - **Physiology by cell family.** `physiology.py` runs `PARAMS` and three
     variants with nothing fit, Nagel 2015's depression, the size exponent that lifts the ORN
     to PN unitary EPSP to the recorded 7 mV, and both, through the gate, held-out, the GF
     waveform and propagation. Depression fixes 7b's two stability failures, picrotoxin
     saturation 7 of 7 to 0 and P-EN2 ignition 33% to 0, at 18 failed gate checks, all the
     forced 100 Hz sensory drive depleting to 5%. The measured size exponent, 0.93, saturates
     every benchmark. `polarity.py` predicts each recorded optic-lobe type's ON or OFF
     polarity from the signed type-level wiring alone, committed before the responses were
     opened: balanced agreement 0.741 on the 43 types sampled three or more times against a
     permutation null at 0.499, p 0.002; the LIF under the same flicker fires nothing past
     the photoreceptors. Findings: `research/physiology-by-family.md`,
     `research/optic-lobe-polarity.md`. Plan: `docs/plans/2026-09-13-physiology-by-family.md`.
   - Passing 7: one frozen model predicts two independently constrained circuits including a
     withheld perturbation, with errors within experimental reproducibility.
8. Done, verdict red - **Search space.** 8a: the encoder's rates are Ache's mV components
   deconvolved through the GF's EPSP with a per-type latency, so the drive is the component
   by construction; that moved 7a's LPLC2 timing miss to the encoder (near 0 ms latency at
   the slow looms), exposed that 7a's intact shape was the membrane's lag and that Ache's
   velocity term overshoots threefold at r/v 10, and left the LC4 decay at r/v 20 as the
   model's miss. The propagation readout saturates, fit on 25 self-pair points (R2 0.56);
   overflow is censored, never infinite; picrotoxin at the GABA-B share still explodes the
   brain. 8b: every run starts a second under recorded spontaneous sensory rates; the
   recorded ORN rate saturates the antennal lobe under Shiu's cell at every gain (PNs 25 to
   52 Hz against 1 to 5), and above gain 0.45 ignites the brain from rest. 8c: conductance
   synapses with recorded reversals on both kernels, Brian2 parity through the baseline,
   per-family threshold and membrane constant, the input-resistance rule (its read fails at
   R2 0.83), modulation as state, graded APL, probes; the Kenyon benchmark holds on linear
   summation (0.847 against 0.85) and fails on everything through APL; the graded optic lobe
   beats the wiring floor on the medulla-on types, 0.782 against 0.717, once its operating
   point sits below rest, with unfit dynamics. 8d: 200 trials over seven global dials find a wall at gain 0.05, not a
   window; `PARAMS` is the best trial and is red on seven checks, held-out at chance.
   Findings: `research/physiology-by-family.md`, `research/gf-waveform.md` "After 8a",
   `research/causal-propagation.md` "After 8a", `research/kenyon-cell-benchmark.md`,
   `research/optic-lobe-polarity.md` "Graded". Plan: `docs/plans/2026-09-13-search-space.md`.
   The probes after the verdict, where the wall comes from and what opens it:
   `research/gain-wall.md`.
9. **Self-regulation: the operating point as an output.** Four parts in order, each with its
   own committed prediction; the falsification is stated before the rule is built.
   - 9a. **Two data fixes.** The resistance rule anchored at its free intercept (the 8c
     log-log fit's 266 MOhm at 16,000 synapses, exponent 1), the three KC entries of `R_IN`
     as one 10 GOhm cell (Inada 2017 Fig 2A, p 0.30; Turner 2008) and APL at Chen 2026's
     120 MOhm, all calibration, since the 13 families set the intercept, and labelled so.
     The KC-to-KC synapses' fast excitation removed: KC axons carry no nicotinic receptors
     (Manoim 2022), so those edges are zero, and the muscarinic effect Manoim measured on
     calcium and cAMP is not a conductance and waits for step 15. Li 2020 puts 12% of a
     KC's calyx input on KC-to-KC synapses, where nicotinic receptors do exist; a split by
     neuropil needs the synapse-point file and is done if the calyx figures move the wrong
     way. Gates: `python encoders.py` re-pins, `python -m pytest tests`, the Kenyon
     calibration table. Prediction: what the Kenyon benchmark's APL rows and the ignition
     trace change by, written before the rerun.
   - 9b. **Inhibition by receptor, tested on the antennal lobe first.** The antennal lobe
     ignites first, so it is the local experiment: the ORNs at their recorded rate into the
     antennal-lobe subgraph with its anatomical input counts kept and its other inputs
     supplied as boundary drive, PNs and LNs at one coherent operating point (Gouwens and
     Wilson 2009's rest and threshold, Nagel 2015's membrane), and three mechanisms compared
     one at a time against the recorded PN and LN rest rates, the unitary ORN to PN EPSP and
     its depression under trains: presynaptic GABA-B inhibition of ORN release by LN
     activity (Root 2008, Olsen and Wilson 2008, Nagel 2015's final model), a slow
     postsynaptic GABA-B conductance at E_K (-97 mV, Gouwens and Wilson's calculation; no
     fly measurement exists), and the fast conductance alone. Shares and time courses per
     target family from recorded traces, never from an analysis window: Wilson and Laurent
     2005's PN traces (picrotoxin leaves 54% of the hyperpolarisation in PNs and 2% in
     LNs), Inada 2017 Fig 5C for KCs. What passes locally goes into both kernels with
     Brian2 parity, one state beside `gi` per receptor route. Predictions: the propagation
     picrotoxin ratios and the deletion row, Inada Fig 5D and the 2 to 3 s offset after a
     KC's spikes.
   - 9c. **The operating point, static first, then one controller at a time.** First the
     static case: the 13 families' rest, threshold and reset read together in one reference
     frame per study, the default threshold distance at the recorded 20 mV, 9a and 9b in
     place, and the gate's rest and sugar trials at gains up to the physiological one
     (unitary ORN to PN EPSP near Kazama and Wilson's 6 mV). If a window with MN9 in it
     opens, no controller is needed for stability and the step ends at 9d. If the wall
     remains, one controller at a time, never two under one rate target, since one rate
     does not identify two parameters: first an intrinsic one, the per-neuron threshold
     distance `d_i` moved toward a family target rate by a multiplicative update with one
     time constant and bounds, the family thresholds unpinned so that Turner 2008's 21.5 mV
     for KCs and Gouwens and Wilson's 20 mV for PNs are its predictions; then, separately,
     an inhibitory gain `s_i`. The target is the recorded rate over the mixture the rule
     runs under, the baseline and natural appetitive stimuli (rest, sugar at 100 and 20 Hz,
     an odour at recorded ORN rates; no loom, no bitter, per `CLAUDE.md` "Model welfare"),
     with the evoked share stated, so a family silent at rest is not driven to silence under
     stimulation. Rule constants: the targets per family where recorded (PN 4.6, LN 2.3 to
     4.6, KC 0.1, ring neurons 5, DNs 0 Hz) and one default, the update constant, the
     bounds. Run offline to its fixed point, frozen, pinned as the class's candidate.
     Development checks, labelled so: the recorded thresholds, the rest rates used as
     targets, the Kenyon figures already opened. Withheld: the rest rates not used as
     targets (MBON-a3 12 Hz, WL-L 31 Hz), Chen 2026's KC and APL current-step responses, the
     held-out assays, the GF waveform at its withheld speeds, propagation, and the
     controller's recovery after a perturbation it was not built on (Apostolopoulou and Lin
     2020: KCs compensate for APL over-activation and little for its loss). The null is the
     rewired wiring under the same rule, so the claim is that regulated real wiring predicts
     the recordings where regulated random wiring does not. Falsification: if the regulated
     brain at the physiological anchor cannot rest at the recorded rates with MN9 above
     5 Hz under sugar, self-regulation is insufficient and step 15's gap junctions and APL
     compartments come forward.
   - 9d. **A fit over the rule's constants only**, if 9c leaves a named failure, with an
     over-cap trial scored as a penalty rather than dropped. Never over seven global dials
     again.
   - Passing 9: the regulated real wiring rests at the recorded rates, feeds and escapes at
     a gain near Tobin's 0.1 nS per contact, predicts the withheld physiology within its
     experimental spread, and beats the regulated null on held-out and propagation.
     Plan: `docs/plans/2026-09-13-self-regulation.md`.
10. **Local conditioning, in parallel from now, on the mushroom-body subgraph.** The
    gamma-4 circuit, appetitive first (`CLAUDE.md` "Model welfare"), with 9a's KC-to-KC
    edges zeroed, the subgraph keeping its anatomical input counts and its boundary inputs
    supplied (PNs at recorded rates, DANs, the MBON feedback that crosses the cut), and a
    fixed operating point from Turner 2008 and Inada 2017 before any controller, so that
    learning is established on a fixed code and slow regulation is tested afterwards for
    whether it preserves the memory. Plastic state persists across trials: a session with
    resumable state on both kernels, a check that splitting one experience in two preserves
    its outcome, and identical snapshots for probes that could themselves change memory.
    Establish baseline KC recruitment, sparsity and KC-to-MBON transmission against Turner
    2008, Inada 2017 and Chen 2026. The rule is a reduction of Handler 2019, per KC-to-MBON
    connection in the MBON's compartment, which the graph carries without synapse
    coordinates: two traces, a coincidence trace (DopR1, cAMP) and an order-sensitive trace
    (DopR2, ER calcium, DAN before KC), plasticity their difference, window about 1.2 s and
    gone by 6 s, heterosynaptic, gated by that compartment's dopamine alone, which needs `m`
    per compartment rather than one per neuron. Per compartment an acquisition rate and a
    stability (Aso and Rubin 2016), tonic DAN activity as forgetting (Berry 2012),
    MBON-to-DAN feedback for extinction (Felsenberg 2017), and the mAChR-B voltage switch
    (Manoim Wolkovitz 2026) as the candidate for specificity, compared absent, constant and
    voltage-dependent at matched baseline coding. Fit on a designated subset of Handler's
    pairing intervals; freeze; predict the withheld intervals, Hige 2015's single-pairing
    observable (MBON-gamma1pedc spikes down 80%, a response in one compartment, not a
    weight), reversal after repeated pairing, the DopR1 and DopR2 perturbations, then Aso
    and Rubin's compartment rules. Then the continual test, before any transfer: learn A
    then B and retain A, reverse A and keep B, and interference against odour overlap and
    inter-task interval, scored apart as acquisition, retention, generalisation, reversal
    and forgetting, with Zhao 2023's dissociation as the withheld target (proactive
    interference under 20 minutes through CSW, Raf and MAPK in gamma KCs; retroactive at
    every interval through Rac1). Nulls ask one question each: an odour-preserving PN-to-KC
    shuffle tests whether individual assignments matter (Zheng 2022 says they are
    food-biased, not random), a broken dopamine-to-compartment match tests that claim.
    Neural responses are scored before any behavioural decoder. Then the second instance
    of the rule class: ring-neuron to E-PG plasticity in the central complex (Fisher 2019,
    Kim 2019; the rule of Fisher 2022, two factors with dopamine as the learning rate), a
    new map in 12 to 20 minutes of closed-loop experience in a minimal environment.
    Learning does not separate fly from fly-like; the pattern of transfer, reversal and
    intervention effects does, and one rule class serving two circuits is the claim.
11. **Sensory encoders.** Loom half done: `encoders.py` drives LC4 with angular velocity and
    LPLC2 with a Gaussian in angular size per Ache 2019, 19 ms late, zero once the disc is
    static, on the right-eye cells a receptive field read from their hex-column inputs
    recruits (4.0 and 3.2 effective cells), amplitudes pinned so the direct drive into the
    right GF at gain 1 is the recorded 2.47 and 0.59 mV. Known limits: centre-distance
    recruitment suits LPLC2 and not LC4, an edge cell; the replacement is a time-dependent
    overlap between the darkening disc and each cell's input footprint, which needs a
    column-to-angle registration the wiring does not carry. Findings:
    `research/shiu-on-malecns.md` "Encoder", "Fourth fit". Plan:
    `docs/plans/2026-09-13-loom-encoder.md`. Second half, after step 9, once the central
    brain holds still under stimulation: retinotopic camera-to-ommatidia mapping onto the
    `hex1`, `hex2` columns with the optic lobe as graded units, mechanosensors, olfactory
    receptor neurons, each documented with the types it drives.
12. **Body, with a question.** FlyGym on Windows, legs from VNC motor neuron rates, entered
    when a defined feedback or control question needs it, not as a demonstration. Never score
    the escape path on a motor neuron: GF's motor outputs are electrical synapses the
    connectome does not carry.
13. **Fly behaviour task suite.** A scored, seeded suite in the body: looming escape, walking,
    phototaxis, odour approach, grooming, odour conditioning. One number per task, run beside
    the recordings of step 7, never instead of them.
14. **The loop.** Evolutionary or gradient search over the rule constants of step 9 and the
    plasticity constants of step 10, scored by steps 7 and 13, with step 2 as the control,
    under equal budget. Keep ensembles of winners, to see degeneracy and to choose the next
    measurement.
15. **Grow the model class when a prediction fails.** Presynaptic inhibition, the LN
    division of ORN release in Nagel 2015's final model; gap junctions where innexin
    expression is known (GF output side first); APL as compartments (Amin 2020, length
    constant 50 um); neuromodulators and neuropeptides as a third factor and a state;
    dendritic nonlinearity. One at a time, each justified by a named failure and a new
    prediction.
16. **Learning at scale.** Plasticity rules in the search space across the mushroom body,
    scored on the conditioning tasks of step 13 with step 10's local result as the anchor.
    Needs step 15's third-factor neuromodulation first, or the rule fits artefacts.
