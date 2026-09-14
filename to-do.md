# To do

Goal: a fly brain model whose behaviour comes from the MaleCNS wiring, found by searching over
dynamics with the wiring fixed, scored against recordings and in a simulated body. Stretch: put
plasticity rules in the search and learn what a real brain's local credit assignment looks like.
Steps in order. Each gets its own plan when started. Details live in `research/`.

## What sets the order

Seven findings, in the order they arrived.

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
- Step 9's verdict, "the class has no graded rest state", generalised one loop to the whole
  model, and its instruments could not have told. Two reviews say so, checked against the
  code and rerun on 2026-09-13: `docs/handoffs/2026-09-13-step9-Astra-Review.md` and
  `-Fable-Review.md`. The instruments. A censored trial read every neuron at 100 Hz and a
  silent one at 0, so the controller's alternation was the solver's, and a distance clipped
  at its bound would have counted as converged. The PN's leak sat at the rest Gouwens and
  Wilson recorded under ORN input, and the model then added that input again. The GABA-B
  share was a voltage fraction converted at rest and given a 563 ms decay against the fast
  route's 5 ms, so 96% of the conductance-time went slow, 23 to 1 in area, and that is what
  silenced the PNs. A spike zeroed the fast conductances. Presynaptic inhibition divided
  release without sparing the resource. The Bhandawat prediction subtracted a rest the
  recording keeps and forced ORN rates on top of the spontaneous one. And 157k unrecorded
  neurons were given a 3.45 Hz target, which put the bulk at the ignition edge by
  construction. The loop. 150 of the 420 antennal-lobe LNs are cholinergic on this wiring,
  and their fast routes onto each other (250k synapses) and onto the PNs (223k) carry the
  lobe's ignition: the eLN-to-eLN route ignites on its own and the eLN-to-PN route drags the
  PNs. The fly's eLN-to-PN route is electrical, not nicotinic. Yaksi and Wilson 2010 found
  it unaffected by mecamylamine and abolished by shakB2, eLN activity saturating with
  intensity, eLNs under a barrage of IPSPs, and eLN-to-iLN transmission cholinergic. Huang
  2010's krasavietz eLNs add cholinergic eLN-PN contacts and reciprocal eLN-eLN ones. With
  the eLN-to-PN and eLN-to-eLN fast routes zeroed and nothing else changed, the lobe alone
  rests graded over an eightfold gain range, PN 0.3 to 6.7 Hz and LN 1.2 to 11.2, where the
  control steps from 0.7 to 48 Hz between 3/16 and 1/4 of the physiological gain. On the
  full graph with the sensory afferents as terminals, the class defaults with no fitted
  `Params` field pass 14 of 15 gate checks at 5/16 and 3/8 of the physiological gain on
  three seeds, weak sugar the miss (`data/review-9-routes.log`, this session; the reviewer's
  silencing runs, `data/review-9-fable-*.log`). Four red verdicts, four transmission errors
  the connectome cannot see and a recording can: the unclear local neurons (6), the loom
  drive (encoder), KC-to-KC (9a), the eLN routes (9). The connectome gives the sender's
  transmitter. The receiver's receptor decides the route, and that table exists per cell
  type in the single-cell atlases and has not been joined to the graph. Three limits stand.
  The Bhandawat transform stays three to four times too weak at every gain that rests the
  brain, read on the wrong axes (9e). The window closes between 3/8 and 1/2 on the next
  loops, the central-complex columnar types at 81% within-class excitatory input and the
  optic lobe's C3, Mi13 and Mi4. And the resting lobe's mean is carried by a tenth of the
  PNs, where the fly's every uniglomerular PN rests at 1 to 5 Hz.

Standing rules from here. A step earns its place by a prediction committed before its
evaluation data is opened, with an error bar narrow enough to be wrong. An added mechanism
fixes a named failure and predicts something new without a refit, or it is cut. Errors are
judged against experimental reproducibility, not against a shuffled model. Nulls ask one
anatomical question each; "a randomised brain must never learn" is not a criterion. The six
seeds are stimulus replicates, not animals. A per-neuron value is derived by a rule with few
constants, never fit per neuron, and the rule earns its place by predicting recorded
physiology it was not given. A null runs under the same rule as the real wiring. An
intervention that rescues a circuit names a lever, not a cause. A cause is a route with a
recording beside it, and it holds when a second observable the rescue was not built on moves
the right way. A censored trial is a flag, never a rate. The gain grid protects a
confirmatory test and does not forbid exploratory reads between its points, labelled as such.
Mechanisms that coexist in the fly are not each asked to rescue a circuit alone. No family
without a recording gets a target.

**Next: step 9 reopened as 9e to 9g, step 10 now in parallel.** 9e repairs the seven
instruments, each with a test, and reruns 9b's mechanisms and the Bhandawat check on them
before any verdict moves. 9f is the route audit: recurrent excitatory loops ranked by
within-group synapses per cell times the rule's resistance, each a route question with a
paper beside it. The eLN routes come first, on the lobe alone as 9b ran it, then the static
read and the gate. Sensory afferents become terminals at their recorded rate or silent. Then
the central-complex columnar loop, and `build_routes.py` joining the atlases' receptor
complement per cell type to the graph's postsynaptic side, so the table stops being filled
paper by paper. 9g runs the controller on the recorded families only, on a landscape that
grades, scored on the perturbation's recovery. Adaptation and noise enter only against a
current-step recording, never as a hold on a loop. Step 15's gap junctions come forward with
the antennal lobe as the first site, since the eLN-to-PN limb is shakB. Step 10 starts now on
the mushroom-body subgraph with persistent learning state, sequential learning its first
test. The encoders' second half, the body and everything after wait on a brain that holds
still under stimulation. The gate says that brain is one route away. The transform says it is not.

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
9. Done, red, reopened - **Self-regulation: the operating point as an output.** Four parts,
   each with its prediction committed before its data. 9a: the resistance rule is `R_X_N / N`
   with the recorded families at their recordings (R x N 4,295 GOhm-synapses, RMS log10 error
   0.31), KC-to-KC fast excitation zero through `ROUTES`, forced cells terminals; the Kenyon
   rows within 40% of the prediction at the quiet gain 0.005, the wall between 0.01 and
   0.014. 9b: the slow route `gb` on both kernels with Brian2 and f64 parity, shares and time
   courses digitized (PN 0.17 conductance share, 563 ms; KC 0.14, 280 ms; LN 0.004), the lobe
   alone at the physiological gain 0.1767 rests under no mechanism (fast ignites from a
   quarter of it, PN 124 and LN 204 Hz at it; postsynaptic GABA-B silences PNs at 0 Hz while
   LNs run at 97; presynaptic ignites as fast does), and Bhandawat 2007's transform,
   digitized after the commit, fails for every mechanism (r 0.05 to 0.64, RMS 142 to 163 Hz).
   9c: `FAMILIES` as the operating point, the static read finds no window (MN9 silent under
   sugar at every uncensored gain, the brain censored from half the physiological gain), and
   the controller cycles between the censored and the silent brain at the physiological gain.
   9d: over the fixed gain grid at `ETA` 0.5 and 0.1, no fixed point at any gain; the
   perturbation, the regulated nulls and the withheld checks have no point to run at;
   `PARAMS` keeps step 8's dials and is red on three checks (MN9 under sugar at 100 and 20 Hz,
   the loom drive) with the gate's silent-rest reads replaced by `IGNITED_HZ`. The bulk-held
   probe after the verdict: with the rest of the brain held, no LN threshold distance rests
   the lobe, silent or 75 to 100 Hz (`TRAPS.md`). Verdict as closed: the class has no graded
   rest state for a rate controller to hold. The two reviews found that verdict general
   where the cause is one loop, and the instruments unable to tell ("What sets the order",
   seventh). Findings: `research/inhibition-by-receptor.md`,
   `research/kenyon-cell-benchmark.md` "Results, 9a". Plan:
   `docs/plans/2026-09-13-self-regulation.md`. Reopened as three parts, each with its
   prediction committed before its rerun:
   - 9e. **Instruments.** Seven named defects, each a fix and a test. No verdict moves until
     all seven are in. (1) A censored trial is a flag. The controller reads each neuron's
     rate from the record up to the censor time and reports the iteration as ignited, never
     as 100 Hz. A step at a bound is not convergence. Solver failure, an alternation or a
     bound, is reported apart from target infeasibility. (2) The leak per family is solved so
     the rest under the spontaneous drive lands at the recording: the recorded rest minus the
     steady synaptic depolarisation at the baseline's end, one pass per family. The PN's
     baseline voltage then reads Gouwens and Wilson's -57.8 corrected within 1 mV. (3) The
     GABA-B shares come from the recording's own protocol run through the model: Wilson and
     Laurent's stimulus and picrotoxin subtraction over their window, the increment share
     fitted so the model's voltage share matches at the recorded time course. Then 9b's
     three mechanisms rerun at that share, the prediction first: the PN silencing under the
     postsynaptic route goes. (4) The spike reset keeps `ge` and `gi`, the oracle changed
     alongside and parity kept, the current convention's source in Shiu's code checked, and
     the change reported on the lobe and the gate. (5) Presynaptic inhibition scales release
     probability, so the resource depletes by what was released (Nagel 2015), with a chain
     test. (6) The Bhandawat prediction on the recording's axes: the peak rate with the rest
     inside it, and the forced ORN rate in place of the spontaneous one. The committed tables
     are rescored with the correction stated. (7) Targets for the recorded families only.
     The bulk keeps its static distance. Small fixes beside them: `by_family` applies rows
     from superclass to class to type by construction, not by dict order; `print_static`'s
     return column at a censored gain; the gate prints PN and LN rates by transmitter and the
     unforced denominator; the propagation readout's censored bound is a flag, not infinity;
     a driven central cell (an optogenetic stimulus) keeps its threshold while a terminal
     never fires on its inputs, two semantics in `Stimulus`.
   - 9f. **The route audit.** The loop table: recurrent excitatory loops ranked by
     within-group excitatory synapses per cell times the rule's resistance, each row a route
     question with the paper beside it, never a dynamics question first. The review's
     ranking, to be rebuilt as the table: lLN1_bc 2,896 within-type excitatory synapses per
     cell, FR1 483, PFNv 452, KCg-m 309, PEN 270 to 280, EPG 250; by class CX 0.81
     within-class, cb_intrinsic 0.65, ALLN 985 self synapses per cell. First the eLN routes:
     (eLN, PN) and (eLN, eLN) fast share 0 through `ROUTES`, (eLN, iLN) kept. The licence for
     the PN limb is Yaksi and Wilson 2010. The eLN-eLN limb's licence is weaker, since Huang
     2010 reports it reciprocal with the mechanism unstated, so that row is pinned from a
     paired recording or tested at Huang's coupling. Huang also reports eLN-to-iLN contacts
     rare where Yaksi and Wilson found them cholinergic, so the kept row carries both. The
     eLN-to-PN electrical limb enters with the gap junctions of step 15, brought forward, its
     coupling from Yaksi and Wilson's dual recordings. Sensory afferents (`superclass`
     cb_sensory, ol_sensory, vnc_sensory) are terminals at their recorded spontaneous rate
     where one exists, else silent, the forced mask apart from the rate. The lobe alone comes
     first, as 9b, scored per PN and not on the mean, since the fly's every uniglomerular PN
     rests at 1 to 5 Hz and the probe's mean is carried by a tenth of them. Then the static
     read and the gate over the grid with 5/16 and 3/8 added and labelled exploratory. Then
     the Bhandawat transform on 9e's axes as the withheld check. If the transform still
     fails, its two named candidates, tested on the lobe alone with the transform withheld:
     the ORN-to-PN route's own constant from Kazama and Wilson 2008's unitary EPSP, the one
     synapse in the brain with a measured unitary conductance, since the PN wants the full
     physiological gain where the rest of the brain rests at 3/8 of it; and the depression
     constants against their train. Then the next rows: the central-complex columnar loop
     (PFN, vDelta, PEN; Turner-Evans 2017's PEN activity and the resting bump of Seelig and
     Jayaraman 2015 held by Delta7) and the optic lobe's C3, Mi13, Mi4 and Lawf2, which step
     11's graded units may make moot. Beside the rows, `build_routes.py`: the receptor
     complement per cell type from the single-cell atlases (Özel 2021 and Kurmangaliyev 2020
     for the optic lobe, which resolve by type; Davie 2018, Croset 2018 and Li 2022 for the
     central brain, which resolve by family) joined to the graph's postsynaptic side, a route
     prior per family pair. A feasibility note comes first on which MaleCNS types the atlases
     reach, and the MaleCNS synapse positions split compartments where expression alone
     cannot (the KC calyx nicotinic against the axon's mAChR-B; APL). Success: `python
     reflexes.py` green on six seeds at a grid gain with no fitted `Params` field beside
     `gain`, the nulls red, and the loop table with a paper or an open question on every row
     above 200 synapses per cell.
   - 9g. **The controller on the recorded families.** Only once 9e and 9f leave a landscape
     that grades. Between 3/8 and 3/4 of the physiological gain the network with the eLNs
     silenced runs 0.04, 4.0, 17.9 and 25 Hz with PN 2 to 7 and LN 3 to 8
     (`data/review-9-fable-gate_eln_terminals.log`), and the recorded families want different
     gains, LN near 3/8, ring near 1/2, PN near 3/4, which is the per-cell regulation Kazama
     and Wilson measured. `d_i` moves for PN, LN, KC, ring and DN toward their recordings and
     the bulk holds. Convergence is declared only off the bounds. The comparison is a
     physiological initialisation against bounded homeostasis, with the perturbation scored
     on its recovery time course, Apostolopoulou and Lin 2020's asymmetry the withheld
     pattern, and the regulated nulls beside it. Adaptation enters only against a
     current-step recording and a named failure: Chen 2026 for KC and APL; Nagel and Wilson
     2016 for the LNs' diversity, rebound and slow facilitating inhibition; the nonspiking LNs
     of eNeuro 2023, spatially restricted with no spike broadcast, as the alternative to a
     whole-cell threshold. Never as a hold on a loop.
10. **Local conditioning, in parallel from now, on the mushroom-body subgraph.** The
    gamma-4 circuit, appetitive first (`CLAUDE.md` "Model welfare"), with 9a's KC-to-KC
    edges zeroed, the subgraph keeping its anatomical input counts and its boundary inputs
    supplied (PNs at recorded rates, DANs, the MBON feedback that crosses the cut), and a
    fixed operating point from Turner 2008 and Inada 2017 before any controller, so that
    learning is established on a fixed code and slow regulation is tested afterwards for
    whether it preserves the memory. Plastic state persists across trials: a session with
    resumable state on both kernels carrying delayed events, the release resources, the
    plasticity traces and the random state, a check that splitting one experience in two
    preserves its outcome, and identical snapshots for probes that could themselves change
    memory. One shot is defined before the first run: the odour's duration, the
    reinforcement pulses and the experience permitted after. Establish baseline KC
    recruitment, sparsity and KC-to-MBON transmission against Turner 2008, Inada 2017 and
    Chen 2026. The rule is a reduction of Handler 2019, per KC-to-MBON connection in the
    MBON's compartment, which the graph carries without synapse coordinates: two traces, a
    coincidence trace (DopR1, cAMP) and an order-sensitive trace (DopR2, ER calcium, DAN
    before KC), plasticity their difference, window about 1.2 s and gone by 6 s,
    heterosynaptic, gated by that compartment's dopamine alone, which needs `m` per
    compartment rather than one per neuron. Per compartment an acquisition rate and a
    stability (Aso and Rubin 2016), tonic DAN activity as forgetting (Berry 2012),
    MBON-to-DAN feedback for extinction (Felsenberg 2017), and the mAChR-B voltage switch
    (Manoim Wolkovitz 2026) as the candidate for specificity, compared absent, constant and
    voltage-dependent at matched baseline coding. Fit on a designated subset of Handler's
    pairing intervals; freeze; predict the withheld intervals, Hige 2015's single-pairing
    observable (MBON-gamma1pedc spikes down 80%, a response in one compartment, not a
    weight), reversal after repeated pairing, the DopR1 and DopR2 perturbations, then Aso
    and Rubin's compartment rules. Then the continual test, before any transfer: learn A
    then B and retain A, reverse A and keep B, and interference against odour overlap and
    inter-task interval, scored apart as acquisition, retention, retrieval, generalisation,
    reversal and forgetting. Interference against representation overlap is the primary
    target (Lin 2014), Zhao 2023's dissociation the withheld one (proactive interference
    under 20 minutes through CSW, Raf and MAPK in gamma KCs; retroactive at every interval
    through Rac1), and a recovery probe follows every forgetting read, since a memory that
    fails to express is not shown erased (Yang 2026). The baseline the rule must beat is a
    sparse associative memory on the same representations under the same memory budget, so
    a biological explanation is not a rediscovery of associative storage. The ingredients
    are tested apart from the outcome: the odour-preserving PN-to-KC shuffle (Zheng 2022
    says the assignments are food-biased, not random) and a dense-code variant with APL off
    should each lose learn-A-then-B if sparsity carries it, and a broken
    dopamine-to-compartment match tests that claim. Held as discriminators, not built now:
    nitric-oxide cotransmission from particular DANs (Aso 2019) and the thyrostimulin route
    from sugar to consolidation (Francés 2026), each separating a dopamine-only rule from
    one with a slow state. Neural responses are scored before any behavioural decoder. Then
    the second instance of the rule class: ring-neuron to E-PG plasticity in the central
    complex (Fisher 2019, Kim 2019; the rule of Fisher 2022, two factors with dopamine as
    the learning rate), a new map in 12 to 20 minutes of closed-loop experience in a minimal
    environment. Learning does not separate fly from fly-like; the pattern of transfer,
    reversal and intervention effects does, and one rule class serving two circuits is the
    claim.
11. **Sensory encoders.** Loom half done: `encoders.py` drives LC4 with angular velocity and
    LPLC2 with a Gaussian in angular size per Ache 2019, 19 ms late, zero once the disc is
    static, on the right-eye cells a receptive field read from their hex-column inputs
    recruits (4.0 and 3.2 effective cells), amplitudes pinned so the direct drive into the
    right GF at gain 1 is the recorded 2.47 and 0.59 mV. Known limits: centre-distance
    recruitment suits LPLC2 and not LC4, an edge cell; the replacement is a time-dependent
    overlap between the darkening disc and each cell's input footprint, which needs a
    column-to-angle registration the wiring does not carry. Findings:
    `research/shiu-on-malecns.md` "Encoder", "Fourth fit". Plan:
    `docs/plans/2026-09-13-loom-encoder.md`. Second half, after 9f, once the central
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
15. **Grow the model class when a prediction fails.** Gap junctions where innexin expression
    is known, the antennal lobe first (the eLN-to-PN limb is shakB, Yaksi and Wilson 2010,
    its coupling from their dual recordings; the GF output side after); APL as compartments
    (Amin 2020, length constant 50 um); neuromodulators and neuropeptides as a third factor
    and a state; dendritic nonlinearity. Presynaptic inhibition's release coupling moved to
    9e. One at a time, each justified by a named failure and a new prediction.
16. **Learning at scale.** Plasticity rules in the search space across the mushroom body,
    scored on the conditioning tasks of step 13 with step 10's local result as the anchor.
    Needs step 15's third-factor neuromodulation first, or the rule fits artefacts.
