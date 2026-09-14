# To do

Goal: a fly brain model whose behaviour comes from the MaleCNS wiring, found by searching over
dynamics with the wiring fixed, scored against recordings and in a simulated body. Stretch: put
plasticity rules in the search and learn what a real brain's local credit assignment looks like.
Steps in order. Each gets its own plan when started. Details live in `research/`.

## What sets the order

Eight findings, in the order they arrived.

- One global LIF met the step-3 gate only at a corner of its space and only on its fit seed,
  and the Shiu 2024 held-out assays are type-level, so a type-preserving null beat the real
  wiring on them. Cell-level targets mean recordings.
- The 3,602 neurons without a transmitter call, signed excitatory, carried the bistable band;
  step 6 signed 1,381 of them from FlyWire (`research/ignition-and-taste-path.md`).
- Every fit under the size-ramp loom converged to a GF-only brain. The fault was the stimulus:
  with LC4 and LPLC2 driven as Ache 2019 recorded, the step-1 model at gain 0.8 passes the
  whole gate with no rule and the real wiring beats both fitted nulls on held-out
  (`research/shiu-on-malecns.md` "Encoder", "Fourth fit"). Two steps went to a wrong stimulus
  and a batch cap that hid the answer (`TRAPS.md`). Check the drive before fitting the cell.
- The gate is exhausted as a fitness function: 131 candidates tie at objective 0, a silent
  escape path passes, the within-type null clears the drive floor with a longer `tau_s`. An
  acceptance test cannot rank. The `missing-mechanisms.md` ranking does not set priority: the
  two failures it blamed on missing dynamics were sign and drive.
- The ceiling of the current class, the wiring plus one neuron model for 8,000 cell types, is a
  fly that does fly things. The half the connectome does not carry is what each cell is and
  what state it is in: intrinsic excitability, baseline activity, receptor and synaptic
  kinetics by cell family, modulation. OpenWorm had the wiring for 35 years and no targets,
  unsigned synapses and a layer the graph does not carry (Randi 2023).
  `docs/handoffs/2026-09-13-fly-or-fly-like.md` and `-astra.md`.
- Step 8's wall was not the input-resistance rule. Under the recorded spontaneous ORN rate the
  antennal lobe ignited within 50 ms at any gain from 0.05, because Shiu's 7 mV to threshold
  makes a PN an integrator of its 40 ORNs. Two data errors sat beside it, the resistance
  rule's GF anchor and the KC-to-KC sign (Manoim 2022). `research/gain-wall.md`. The review
  of that reading, which keeps receptor-specific meaning, labels calibration apart from
  withheld and makes sequential learning step 10's first test:
  `research/2026-09-13-project-review.md`.
- Step 9's verdict, "the class has no graded rest state", generalised one loop to the whole
  model, and its instruments could not have told: a censored trial read as 100 Hz, a leak at
  the rest recorded under input, a GABA-B share converted at rest into 23 to 1 in conductance
  area, a reset that zeroed the fast conductances, presynaptic inhibition without the
  resource, the transform off the recording's axes, a target on 157k unrecorded neurons. Two
  reviews found it (`docs/handoffs/2026-09-13-step9-Astra-Review.md`, `-Fable-Review.md`),
  and the second found the loop: 150 cholinergic antennal-lobe LNs whose fast routes onto
  each other and onto the PNs carry the lobe's ignition, where the fly's eLN-to-PN limb is
  electrical (Yaksi and Wilson 2010).
- Step 9 reopened (9e to 9g) confirmed both reviews. With the seven instruments repaired, the
  two eLN limbs zeroed through `ROUTES` and every sensory afferent a terminal, the unchanged
  class with no fitted field rests the brain and feeds at 1/2 of the physiological gain, 13 of
  15 gate checks on six seeds with the nulls red (`research/route-audit.md`). Five red
  verdicts, five transmission errors the connectome cannot see and a recording can: the
  unclear LNs, the loom drive, KC-to-KC, the eLN routes, the sensory afferents. The repaired
  instruments turned the lobe from thirty times too hot to ten times too quiet and left a
  factor of three on each side of one synapse. At rest the spontaneous ORN drive depolarises a
  PN by 23 mV where Gouwens and Wilson's moves 7: the leak solves to -67.8 mV against their
  no-input rest of -52 uncorrected. Under an odour the Bhandawat transform is three to five
  times too weak at every gain that rests the brain. One release resource on Shiu's 20 ms
  membrane makes both. A unitary EPSP pinned at its recorded 6.19 mV peak is three times too
  wide in time, and at 100 Hz the resource is 5% of the synapse within 45 ms, so the PN's
  response is an onset burst. Nagel 2015 recorded the synapse the class lacks: two nicotinic
  components with their own depression (on a 10 Hz train the fast, IMI-resistant one f 0.77
  at 1,006 ms, the slow, curare-resistant one f 0.91 at 629 ms, Fig 2d), on a PN modelled
  with a 5 ms membrane, and presynaptic inhibition that slows the fast one's depression. The
  controller on the recorded families, run without ignition for the first time, moved the PNs
  and LNs toward their rates and did not settle in 50 iterations: a deterministic cell in this
  class is silent or firing, a family mean grades by mixing, and the ring neurons have no
  drive at rest to regulate against. Step 9 keeps the derived operating point, `FAMILIES`,
  the solved leak, the terminals and `ROUTES`. It sets the controller aside
  (`research/inhibition-by-receptor.md` "After 9e", "9g").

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
without a recording gets a target. A solved constant is an instrument, and where it lands is
a read: the leak solved under the drive is compared with the no-input rest. One constant per
family is a rule. A per-neuron distance walked toward a family rate is a fit, and it enters a
benchmark only with a withheld observable beside it. A mechanism tested in one state is
retested when the state changes: the three inhibition routes were compared only on an
ignited lobe. The gain the network rests at and the gain a family's synapse wants are
different numbers. `ROUTES` records the difference per family pair from its recording, never
as a second global gain.

- 15a and 10a (`docs/plans/2026-09-14-orn-synapse-and-mushroom-body.md`) gave the ninth
  finding, in two halves. The two-component ORN synapse at its own gain, the PN's recorded
  membrane constant and the rate per ORN type change nothing the lobe is judged on: the PNs
  rest twenty times too quiet on the 21.6 ms membrane and bimodally on the 5 ms one (14%
  firing, the median silent), the transform's r stays at 0.6, and the leak solved under the
  spontaneous drive sits 20 to 55 mV under Gouwens and Wilson's no-input rest under every
  setting, so the resting ORN drive on the PN at the pinned 6.19 mV EPSP is two to four
  times the fly's whichever membrane carries it. That is the PN's input side, not its
  synapse: Gouwens' cable attenuates 25 dendritic events of 15 mV to 6 at the spike-initiation
  zone, and a point neuron pinned to the somatic EPSP takes the whole drive at rest. On the
  mushroom body, the whole-cell graded APL shuts every KC under an odour (0% recruited, the
  Turner target 6 +- 5%), and split into one graded node per neuropil with no other change it
  recruits 3 to 7% per odour, sparseness 0.97 to 0.99 against Chen's 0.94, the similar
  odour pair more overlapping than the dissimilar one: the first mechanism entered against a
  named failure that predicts withheld rows it was not built on
  (`research/inhibition-by-receptor.md` "15a", `research/kenyon-cell-benchmark.md` "10a").

**Next: the PN's input side on the lobe, the compartments' coupling on the mushroom body,
then 10b.** In order. (1) 15a's remainder: the resting drive at the pinned EPSP is the
named failure, and the candidate with a recording is the dendritic attenuation Gouwens and
Wilson 2009 modelled, a per-family scale on the somatic EPSP read at the spike-initiation
zone; it enters only with their model's attenuation as the constant and the no-input rest as
the withheld check. Olsen and Wilson 2008's lateral inhibition (`build_lateral.py`) waits on
a lobe that rests. (2) 15c's coupling: the APL nodes' coupling by Amin 2020's exp(-d / 50 um)
through 15b's per-edge electrical weight, against the Inada rows the independent nodes leave
(a KC's own spikes leave no offset, 13% of unconnected KCs inhibited against 50%); Chen's
sleep-loss intervention runs when those pass. (3) 10b's plan when 10a closes, its odour rows
on more seeds first. (4) 9g's controller gets one background resume from its landed state at
ETA 0.1. (5) `routes.py`'s open rows get their paper in the order the trials ignite through
them, the central-complex columnar loop first; at the physiological gain the brain now
ignites without censoring, so the static read names the loop. (6) The Fly Cell Atlas head
file for the antennal-lobe LN row. The encoders' second half, the body and everything after
wait on a brain that holds still under an odour with its PNs at the recorded rates.

1. Done - **Baseline spiking brain.** Shiu 2024 LIF on `graph.parquet`, gain refit to 0.49,
   reflexes pass with the rewired null failing. Gate: `reflexes.py`. Findings:
   `research/shiu-on-malecns.md`. Plan: `docs/plans/2026-09-11-baseline-spiking-brain.md`
2. Done - **Rewired-null control.** `rewired(seed, within=None)` keeps degrees, strengths and
   sign mix and breaks who connects to whom. The gate brackets each reflex with the mixed and
   within-type nulls. Findings: `research/shiu-on-malecns.md` "Null".
   Plan: `docs/plans/2026-09-12-rewired-null-fixture.md`
3. Done - **First fit and held-out prediction, on CPU.** Six global `Params` fields fitted to
   the gate per wiring, `fit.py`, scored on four Shiu 2024 assays the fit never saw,
   `heldout.py`. Real beats the fitted mixed null on 3 of 3 seeds, the fitted within-type null
   beats real on 3 of 3, and the seed-0 optimum leaves the gate red on seeds 1 and 2.
   Findings: `research/shiu-on-malecns.md` "Fit".
   Plan: `docs/plans/2026-09-12-first-fit-heldout.md`
4. Done - **GPU batched kernel with state carry-over.** `gpu/kernel.cu` runs N brains with
   their own `Params`, stimuli and durations over one graph in one cooperative launch,
   spike-identical to `lif.run` in float64, float32 in production. `parallel.run_many`
   dispatches to it. A candidate's seven gate trials cost 0.16 s at batch width 32 against
   3.4 s on the CPU pool. Numbers: `benchmarks.md`. Plan:
   `docs/plans/2026-09-12-gpu-batched-kernel.md`
5. Done - **Second fit: structural rules, not more dials.** `size_power`, `release`,
   `tau_rec` and `modulatory` added on both kernels with f64 parity, and GF gained a
   threshold-crossing check. The fit was a GF-only brain with the taste path silent and
   held-out at chance. Findings: `research/shiu-on-malecns.md` "Second fit". Second opinion:
   `docs/handoffs/2026-09-12-step5-second-opinion-astra.md`.
   Plan: `docs/plans/2026-09-12-second-fit-structural-rules.md`
6. Done - **Transmitter sign from data, gate corrections, refit.** `build_graph.py` writes
   `neurons.nt`, FlyWire v783's per-type `top_nt` for 1,381 of the 3,602 neurons without a
   MaleCNS call, and the graph is signed by it. The gate's bounds are inclusive and the Shiu
   2022 relay rates print beside MN9. The refit was again a GF-only brain, because the loom
   drive was wrong and the width-32 batch could not score Shiu's constants. Findings:
   `research/shiu-on-malecns.md` "Third fit".
   Plan: `docs/plans/2026-09-12-transmitter-sign-and-gate-corrections.md`
7. **Neural benchmark, in three parts, each a committed prediction.** One score per dataset
   beside `heldout.py`, one frozen model across all of them, never a fit per assay.
   - 7a. Done - **GF waveform** (Ache 2019). `waveform.py` scores `PARAMS`, frozen, against
     the recorded GF traces at r/v 10, 20, 40 and 80, per component and intact, the
     prediction committed before `build_waveform.py` digitized the figures. Holds: the LC4
     component's amplitude at every speed, the LPLC2 component's shape at r/v 20, the intact
     shape at r/v 40 and 80 at R2 0.90. Misses: every peak late, the LC4 transient's 9 ms
     decay against the membrane's 20, the intact amplitude at 0.6 to 0.9 of the trace.
     Findings: `research/gf-waveform.md`. Plan: `docs/plans/2026-09-13-gf-waveform.md`.
   - 7b. Done - **Causal propagation** (Franconville, Beron and Jayaraman 2018).
     `propagation.py` stimulates `PARAMS`, frozen, as the paper stimulated 19 mapped
     central-complex types and scores the 40 withheld pairs, the dose curves and both drugs,
     the matrix committed before the results were opened. Holds: E-PG to Delta7, ER6 and
     GLNO, P-EG to ER6, 17 of 18 recorded non-responses, balanced accuracy 0.658 against
     0.636 for the mixed null and 0.589 for the synapse-count model, tied with the
     within-type null. Misses: IS-P onto the PB columnar types 5 to 200 times too weak, the
     eight inhibitory pairs at 0 (pre-registered), dose near linear where the fly saturates,
     and picrotoxin, which saturates the model where the fly's responses shrink. Findings:
     `research/causal-propagation.md`. Plan: `docs/plans/2026-09-13-causal-propagation.md`.
   - 7c. Done - **Physiology by cell family.** `physiology.py` runs `PARAMS` and three
     variants with nothing fit through the gate, held-out, the waveform and propagation.
     Depression fixes 7b's two stability failures at 18 failed gate checks, the forced 100 Hz
     sensory drive depleting to 5%, and the measured size exponent saturates every benchmark.
     `polarity.py` predicts each recorded optic-lobe type's ON or OFF polarity from the signed
     type-level wiring alone, committed before the responses were opened: balanced agreement
     0.741 on 43 types against a permutation null at 0.499, p 0.002. The LIF under the same
     flicker fires nothing past the photoreceptors. Findings:
     `research/physiology-by-family.md`, `research/optic-lobe-polarity.md`. Plan:
     `docs/plans/2026-09-13-physiology-by-family.md`.
   - Passing 7: one frozen model predicts two independently constrained circuits including a
     withheld perturbation, with errors within experimental reproducibility. Not yet met. The
     one model is the class defaults at the grid gain from "Next" (1), and every benchmark
     above was last run on step 8's `PARAMS`.
8. Done, verdict red - **Search space.** 8a: the encoder's rates are Ache's mV components
   deconvolved through the GF's EPSP with a per-type latency, so the drive is the component by
   construction. That moved 7a's LPLC2 timing miss to the encoder, exposed that 7a's intact
   shape was the membrane's lag, and left the LC4 decay at r/v 20 as the model's miss. The
   propagation readout saturates, and overflow is censored, never infinite. 8b: every run
   starts under recorded spontaneous sensory rates, and the recorded ORN rate saturates the
   antennal lobe under Shiu's cell at every gain. 8c: conductance synapses with recorded
   reversals on both kernels, Brian2 parity through the baseline, per-family threshold and
   membrane constant, the input-resistance rule, modulation as state, graded APL, probes.
   The Kenyon benchmark holds on linear summation (0.847 against 0.85) and fails on
   everything through APL. The graded optic lobe beats the wiring floor on the medulla-on
   types, 0.782 against 0.717. 8d: 200 trials over seven global dials find a wall at gain
   0.05, not a window. `PARAMS` is the best trial and is red on seven checks, held-out at
   chance. Findings: `research/physiology-by-family.md`, `research/gf-waveform.md` "After
   8a", `research/causal-propagation.md` "After 8a", `research/kenyon-cell-benchmark.md`,
   `research/optic-lobe-polarity.md` "Graded", `research/gain-wall.md`. Plan:
   `docs/plans/2026-09-13-search-space.md`.
9. Done - **Self-regulation: the operating point as an output.** Verdict: the operating point
   is derived, and the controller is set aside. 9a: the resistance rule `R_X_N / N` with the
   recorded families at their recordings (RMS log10 error 0.31), KC-to-KC fast excitation
   zero through `ROUTES`, forced cells terminals. The Kenyon rows land within 40% of the
   prediction at the quiet gain. 9b: the slow route `gb` on both kernels with Brian2 and f64
   parity, the lobe alone under three inhibition mechanisms, Bhandawat 2007's transform
   digitized after the commit. 9c, 9d: `FAMILIES` as the operating point. The static read
   found no window and the controller cycled at every grid gain, which 9e showed was the
   instruments'. 9e: seven instruments repaired with a test each (the eighth finding above),
   the physiological gain 0.1130 from the solved leak. 9f: `routes.py` ranks the recurrent
   excitatory loops with a licence or open question on every row above 200 synapses per cell
   (lLN1_bc 2,895, twice any other, the KC types zeroed, the central-complex columnar types,
   LgAG1, WG4 and FR1 open). The eLN rows enter `ROUTES` on Yaksi and Wilson 2010 and Huang
   2010. The lobe alone never ignites up to the physiological gain and rests ten times too
   quiet (PN 1.45 Hz with the median 0, LN 1.63). The full graph at the class defaults passes
   13 of 15 at 1/2 (MN9 82 Hz under sugar, the brain at 0.003 Hz, the weak-sugar dose and one
   seed's bitter margin the misses) and censors at 1, so the window's top is under 5/8. The
   transform's two single-resource candidates fail (r 0.55 at best). `build_routes.py` joins
   Davie 2018 and Özel 2021 (13.5% and 19.1% of the input synapses, no antennal-lobe LN). 9g:
   the controller on the recorded families at 1/2, no trial censored, outcome `budget` at ETA
   0.5 and 0.25, the PN and LN means two to three times over target with a tenth of the cells
   silent, the ring neurons at the bound with no drive. The perturbation and the regulated
   nulls have no point to run at, so Apostolopoulou and Lin 2020's asymmetry stays withheld.
   One resume from the landed state at ETA 0.1 runs in the background ("Next" 4). Findings:
   `research/inhibition-by-receptor.md`, `research/route-audit.md`,
   `research/kenyon-cell-benchmark.md` "Results, 9a". Plans:
   `docs/plans/2026-09-13-self-regulation.md`, `docs/plans/2026-09-14-step9-reopened.md`.
10. **Local conditioning, in parallel from now, on the mushroom-body subgraph.** The gamma-4
    circuit, appetitive first (`CLAUDE.md` "Model welfare"), with 9a's KC-to-KC edges zeroed,
    the subgraph keeping its anatomical input counts and its boundary inputs supplied (PNs at
    recorded rates, DANs, the MBON feedback that crosses the cut). Learning is established on a
    fixed code, and slow regulation is tested afterwards for whether it preserves the memory.
    - 10a. Done - **The circuit before the rule.** `kenyon.mushroom_body`: the 4,505 KC,
      MBON, DAN, APL and DPM cells with 11,652 presynaptic cells as a silent boundary, the
      uniglomerular PNs at Turner's 4.6 Hz and Olsen 2010's transform under an odour from
      DoOR's rates, the DANs silent, no controller. At the frozen model the whole-cell APL
      reads Inada's saturation at -9.6 mV (recorded -10) and shuts every KC under an odour:
      0% recruited against Turner's 6 +- 5%, 42% with APL silenced. `apl_compartments`
      (15c) recruits 3 to 7% per odour with sparseness 0.97 to 0.99 (Chen 0.94) and the
      similar pair above the dissimilar one (z 1.40 over 0.59, Chen 0.52 over 0.42); what it
      leaves is the offset after a KC's own spikes (0 against -0.2 to -1.1 mV) and the
      unconnected KCs under Mz19 (13% against 50%), so Chen's sleep-loss intervention waits.
      Sessions carry the state across launches on both kernels, a split experience
      spike-identical to the whole one (`session.py`); no plastic state yet. The synapse file
      resolves the lobes, the peduncle and the calyx and no compartment
      (`build_mb_synapses.py`), so a DAN's `m` lands by its MBON type (Aso 2014). Findings:
      `research/kenyon-cell-benchmark.md` "10a". Plan:
      `docs/plans/2026-09-14-orn-synapse-and-mushroom-body.md`.
    - 10b. **The rule.** A reduction of Handler 2019, per KC-to-MBON connection in the MBON's
      compartment: two traces, a coincidence trace (DopR1, cAMP) and an order-sensitive trace
      (DopR2, ER calcium, DAN before KC), plasticity their difference, window about 1.2 s and
      gone by 6 s, heterosynaptic, gated by that compartment's dopamine alone. Per compartment
      an acquisition rate and a stability (Aso and Rubin 2016), tonic DAN activity as
      forgetting (Berry 2012), MBON-to-DAN feedback for extinction (Felsenberg 2017), and the
      mAChR-B voltage switch (Manoim Wolkovitz 2026) as the candidate for specificity,
      compared absent, constant and voltage-dependent at matched baseline coding. Fit on a
      designated subset of Handler's pairing intervals, then freeze, then predict the
      withheld intervals, Hige 2015's single-pairing observable (MBON-gamma1pedc spikes down
      80%, a response in one compartment, not a weight), reversal after repeated pairing, the
      DopR1 and DopR2 perturbations, then Aso and Rubin's compartment rules. Neural responses
      are scored before any behavioural decoder.
    - 10c. **The continual test**, before any transfer: learn A then B and retain A, reverse A
      and keep B, and interference against odour overlap and inter-task interval, scored
      apart as acquisition, retention, retrieval, generalisation, reversal and forgetting.
      Interference against representation overlap is the primary target (Lin 2014), Zhao
      2023's dissociation the withheld one (proactive interference under 20 minutes through
      CSW, Raf and MAPK in gamma KCs, retroactive at every interval through Rac1), and a
      recovery probe follows every forgetting read, since a memory that fails to express is
      not shown erased (Yang 2026). The baseline the rule must beat is a sparse associative
      memory on the same representations under the same memory budget. The ingredients are
      tested apart from the outcome: the odour-preserving PN-to-KC shuffle (Zheng 2022) and a
      dense-code variant with APL off should each lose learn-A-then-B if sparsity carries it,
      and a broken dopamine-to-compartment match tests that claim. Held as discriminators, not
      built: nitric-oxide cotransmission from particular DANs (Aso 2019) and the thyrostimulin
      route from sugar to consolidation (Francés 2026).
    - Then the second instance of the rule class: ring-neuron to E-PG plasticity in the
      central complex (Fisher 2019, Kim 2019, Fisher 2022's two-factor rule with dopamine as
      the learning rate), a new map in 12 to 20 minutes of closed-loop experience in a minimal
      environment, once the columnar loop has its paper (15a) and the ring neurons a resting
      drive. Learning does not separate fly from fly-like. The pattern of transfer, reversal
      and intervention effects does, and one rule class serving two circuits is the claim.
    - Passing 10: one rule class, frozen after a designated subset of Handler's intervals,
      predicts the withheld intervals, Hige's observable, the receptor perturbations and
      interference against overlap, and beats the sparse associative baseline at the same
      budget.
11. **Sensory encoders.** Loom half done: `encoders.py` drives LC4 with angular velocity and
    LPLC2 with a Gaussian in angular size per Ache 2019, on right-eye cells a receptive field
    from their hex-column inputs recruits, amplitudes pinned so the direct drive into the
    right GF at gain 1 is the recorded 2.47 and 0.59 mV. Known limit: centre-distance
    recruitment suits LPLC2 and not LC4, an edge cell, and the replacement needs a
    column-to-angle registration the wiring does not carry. Findings:
    `research/shiu-on-malecns.md` "Encoder", "Fourth fit". Plan:
    `docs/plans/2026-09-13-loom-encoder.md`. Second half, once the central brain holds still
    under an odour: retinotopic camera-to-ommatidia mapping onto the `hex1`, `hex2` columns
    with the optic lobe as graded units, mechanosensors, olfactory receptor neurons, each
    documented with the types it drives.
12. **Body, with a question.** FlyGym on Windows, legs from VNC motor neuron rates, entered
    when a defined feedback or control question needs it, not as a demonstration. Never score
    the escape path on a motor neuron: GF's motor outputs are electrical synapses the
    connectome does not carry.
13. **Fly behaviour task suite.** A scored, seeded suite in the body: looming escape, walking,
    phototaxis, odour approach, grooming, odour conditioning. One number per task, run beside
    the recordings of step 7, never instead of them.
14. **The loop.** Evolutionary or gradient search over the constants no recording pins, the
    class's and step 10's plasticity constants, scored by steps 7 and 13, with step 2 as the
    control, under equal budget. Keep ensembles of winners, to see degeneracy and to choose
    the next measurement.
15. **Grow the model class when a prediction fails, one mechanism at a time, each justified by
    a named failure and a new prediction without a refit.** Begins now, brought forward by
    both step-9 reviews. The antennal lobe is the first site, `operating.local` and
    `transform` its instruments.
    - 15a. Done, verdict red - **The ORN synapse and the PN's membrane.** The kernel carries
      Nagel 2015's two components (a second release resource and a slow excitatory conductance
      on both kernels, the resources started at their steady state so the baseline is 1 s),
      the ORN-to-PN route at its own gain through `ROUTES` (the two-component EPSP at Kazama's
      6.19 mV, 1.93 times the network gain), the PN's membrane constant from Gouwens and
      Wilson's fits (21.6 ms; Nagel's 5 ms the labelled alternative) and the rate per ORN
      type from Dweck and Carlson 2023 (`data/spontaneous.parquet`, DM1's ORNs at 28 Hz);
      the PN class stays under the resistance rule, which is Kazama's size matching. Against
      the withheld bars: the DM1 leak sits at -108 mV on the 21.6 ms membrane and -69 on the
      5 ms one with setting B against the no-input rest -52 +- 5; the PN rest median stays 0
      under every setting, the per-type mean 0.25 Hz on 21.6 ms and 1.3 +- 4.4 on 5 ms with
      all three inhibition routes against Turner's 4.6 +- 4.2; the transform r 0.60 and RMS
      110 Hz at best against 0.8 and 87. The odour trial is in the gate with two checks, the
      PN peaks against the Bhandawat curves red and the network under `IGNITED_HZ` green; the
      full-graph gate at the 15a model passes 13 of 17, the frozen model's 14 of 15 losing
      the bitter margin on a seed and MN9 after sugar on two. The lateral inhibition check
      waits on a lobe that rests. Findings: `research/inhibition-by-receptor.md` "15a".
      Plan: `docs/plans/2026-09-14-orn-synapse-and-mushroom-body.md`.
    - 15b. **Gap junctions**, the antennal lobe first: the eLN-to-PN limb is shakB (Yaksi and
      Wilson 2010, its coupling from their dual recordings), a third per-edge weight applied in
      the integration step, the GF output side after, and the APL nodes' coupling (15c) as
      its second user. Enters only against a failure named first. A zeroed known route is a
      placeholder, not a licence.
    - 15c. Half done - **APL as compartments** (Amin 2020, length constant 50 um; Chen 2026's
      120 MOhm, non-spiking): the independent nodes recruit the fly's KC fraction (10a); the
      coupling between nodes enters against the offset and unconnected-KC rows they leave.
    - 15d. **Neuromodulators and neuropeptides** as a third factor and a state, per
      compartment, inside 10b.
    - 15e. Held: dendritic nonlinearity. Adaptation and intrinsic noise enter only against a
      current-step recording (Chen 2026 for KC and APL, Nagel and Wilson 2016 for the LNs, the
      nonspiking LNs of Schenk and Gaudry 2023) and a named failure, never as a hold on a
      loop.
16. **Learning at scale.** Plasticity rules in the search space across the mushroom body,
    scored on the conditioning tasks of step 13 with step 10's local result as the anchor.
    Needs 15d's third-factor neuromodulation first, or the rule fits artefacts.
