# To do

Goal: a fly brain model whose behaviour comes from the MaleCNS wiring, found by searching over
dynamics with the wiring fixed, scored against recordings and in a simulated body. Second goal,
in parallel from 5: a local rule on the real mushroom-body wiring that learns in one shot and
keeps what it learned while learning more, with the fly's interventions as the test. Numbers
give the default execution order, one number about one session of work. Step 5 states the
independent entry conditions for controlled learning. Each step gets its own plan when
started. Details live in `research/`, the gates in `CLAUDE.md`. Rewritten 2026-09-14 after
`research/2026-09-14-project-review.md` and that review's probes, which 1 records.

## What sets the order

Twelve findings, in the order they arrived. Each turned a verdict into a table or an instrument.

| # | finding | consequence | note |
|---|---|---|---|
| 1 | The behavioural gate cannot rank: 131 candidates tie at objective 0 and a silent escape path passes. | Recordings are the targets. The gate is a divergence guard. | `research/shiu-on-malecns.md` |
| 2 | The 3,602 unsigned neurons, signed excitatory, carried the bistable band. | Sign from data. The unclear stay excitatory until a call exists. | `research/ignition-and-taste-path.md` |
| 3 | Every fit under the size-ramp loom went to a GF-only brain. The stimulus was wrong. | Check the drive before fitting the cell. | `TRAPS.md`, `research/loom-encoder.md` |
| 4 | One neuron model for 8,000 types has a ceiling. The half the connectome does not carry is what each cell is and what state it is in. | Per-family reads, a recording each. | `docs/handoffs/2026-09-13-fly-or-fly-like*.md` |
| 5 | Step 8's wall: Shiu's 7 mV makes a PN an integrator of 40 ORNs. The resistance anchor and the KC-to-KC sign sat beside it. | The operating point per family from one study in one frame. Routes by receptor. | `research/gain-wall.md` |
| 6 | Step 9's instruments read a censored trial as 100 Hz, a leak at the recorded rest, a voltage share as a conductance share. | An instrument gets a test before its verdict counts. | `docs/handoffs/2026-09-13-step9-*.md` |
| 7 | The lobe ignited through 150 cholinergic LNs' fast routes. Zeroed, the brain rests and feeds at 1/2 of the physiological gain. Four red verdicts, four transmission tables. | A loop is a route question before a dynamics question. | `research/route-audit.md` |
| 8 | Under the tested input, the lobe alternates between silence and 100 Hz, the controller cycles, and MN9 is 0 Hz at 20 Hz sugar and 85 at 100. | Match input and voltage variance before attributing the failure to neuronal dynamics. | `research/inhibition-by-receptor.md` "9g" |
| 9 | 15a's joint failure. The fly's own numbers, 40 ORNs at 4 to 10 Hz, depressed to 0.37, 6.19 mV each, sum to 12 to 45 mV of resting drive where 7 to 9 is measured, and the model's 21 sits inside that range. Kazama Fig 2C shows about 45 events per second into a DM4 PN where the model puts 291. Mean over SD goes as the root of rate times width, so no scalar on the EPSP moves the leak check and the rate check together. The EPSP probe re-solved the leak when it silenced the ORNs: DM6 -44.8 mV against -72.7 on the lobe. | The resting input comes from one prep. A scalar attenuation cannot enter. An intervention keeps the cell. | `research/inhibition-by-receptor.md` "15a", `research/2026-09-14-project-review.md` |
| 10 | 10a's recruitment rescue survives matched loading. On six seeds, whole-cell APL at 15 MOhm recruits 2.2 to 6.1%, eight nodes at 120 recruit 2.8 to 7.5%. Similar KC count correlations remain 0.84 and 0.86 against prescribed PN rates at 0.96 and Chen's 0.48. Rate and count axes do not isolate decorrelation. No MBON has a target. The session's lost pending inputs are fixed in 1. | Loading alone restores recruitment. Test per-claw drive, matched holding conditions, locality and persistence separately. The MBON comes before a learning rule. | `research/kenyon-cell-benchmark.md` "Step 1", `research/2026-09-14-project-review.md` |
| 11 | Under Kazama's own ORN rates and detection rule the point PN sees 82 detected events/s at 16 pA where the trace shows 43 at 12.5, twice the tonic drive, the voltage SD matched at 3.4 mV, three of four unitary currents and potentials per glomerulus inside 2 SEM, and 0 Hz where the fly makes 1 to 5. The mismatch runs toward too much drive, so closing it lowers the fluctuation and quiets the cell further. Kazama's resting depression, 0.26 to 0.37 at 4 Hz, against Nagel's constants' 0.52 names the amplitude row. Fig 2A's uEPSP is 26 ms wide, not Nagel's 50. | The silence is not an input shortfall: 3's mechanisms enter against the rate row with the event count, the depression constant and the width carried as unresolved rows. A figure's trace is one window with a Poisson interval. | `research/inhibition-by-receptor.md` "Step 2" |
| 12 | Gouwens' cable, rebuilt from their published model with no constant fitted, explains step 2's three frame rows: the somatic uEPSP width 29 ms against 26 (the point 38), the clamp charge over peak 22.8 against 18.8 (the point 11.3), a point-equivalent resistance 2.8 times the somatic one against 2.1 to 2.6. The tuft is isopotential with the bifurcation, so the SIZ sees the soma's EPSP and the somatic threshold read arrives there at 0.62. An exponential term pinned on the rest shift has its separatrix 30 mV above rest. Both give 0 Hz on the kernel's own probe. The re-pinned depression, right at 4 Hz, leaves DM1's synapses at 4% under 28 Hz: the somatic SD is 1.5 to 1.7 mV against Gouwens' 3.4, read in the same preparation now. Gouwens Fig 7C's f-V rises a hertz per millivolt over 25 mV where a hard threshold at the model's SD is a step, and a LIF's mean somatic potential during firing cannot reach the recording's axis at all. | Neither mechanism adopted; the model frozen at the re-pinned baseline; the Olsen condition stays reserved. The rate row's residual is two named rows: the synapse's steady state above 20 Hz and the spike generator's softness. A somatic read of a dendritic process (Nagel's 9.3 ms, the somatic threshold) is a cable read before it is a constant. | `research/inhibition-by-receptor.md` "Step 3" |

## Standing rules

A step earns its place by a prediction committed before its evaluation data is opened, with an
error bar narrow enough to be wrong. An added mechanism fixes a named failure and predicts
something new without a refit, or it is cut. Errors are judged against experimental
reproducibility, never against a shuffled model. A null asks one anatomical question. "A
randomised brain must never learn" is not a criterion. The six seeds are stimulus replicates,
not animals. A per-neuron value comes from a rule with few constants, and the rule earns its
place by predicting physiology it was not given. A censored trial is a flag, never a rate. A
solved constant is an instrument, and where it lands is a read. One constant per family is a
rule. A per-neuron distance walked toward a target is a fit. A mechanism tested in one state is
retested when the state changes. The gain the network rests at and the gain a synapse wants are
different numbers, recorded per family pair in `ROUTES`. An intervention that rescues names a
lever, not a cause. A cause holds when a second observable moves the right way. An acute
intervention keeps the cell's intrinsic properties. A split of one cell into nodes is read
against the whole cell at the same electrical loading. A dataset that selected a mechanism is
development evidence whatever the optimizer saw. A new condition after the freeze is the test.
Every benchmark prints the model's identity: revision, graph, rule tables. An atlas join is a
prior on the kind of route, never a zero. The constant needs a recording. A shuffle that keeps
sparse expansion tests wiring, not sparsity. One rule class across circuits is a hypothesis.
The sparse associative baseline is a comparator, not an adversary.

## Done - Former to-do.md

| label | what it established | where |
|---|---|---|
| 1 baseline | Shiu's LIF on the traced graph, gain refit, the gate green with the null red. | `research/shiu-on-malecns.md` |
| 2 null | `rewired(seed, within)` keeps degrees, strengths and the sign mix. Both nulls run in the gate. | same, "Null" |
| 3 first fit | Six global dials. The within-type null beats real on the type-level held-out assays. | same, "Fit" |
| 4 GPU | N brains per launch, f64 spike-identical to the CPU kernel, f32 production. | `benchmarks.md` |
| 5 second fit | Size rule, depression and modulation as dials. A GF-only brain. | same, "Second fit" |
| 6 sign | `neurons.nt` from MaleCNS and FlyWire, inclusive gate bounds. The refit was still GF-only. | same, "Third fit" |
| 7a waveform | GF traces at four speeds committed and scored. The LC4 amplitude holds. The timing is the encoder's. | `research/gf-waveform.md` |
| 7b propagation | Franconville's 40 withheld pairs, BA 0.658 and 0.699 at the frozen model. Inhibition and picrotoxin red. | `research/causal-propagation.md` |
| 7c physiology | Depression stabilises and starves. The size exponent saturates. Polarity 0.741 from the wiring. | `research/physiology-by-family.md`, `research/optic-lobe-polarity.md` |
| 8 search space | The encoder by deconvolution, the baseline under recorded rates, conductances, a wall at gain 0.05. | `research/gain-wall.md` |
| 9a to 9g | The R x N rule, KC-to-KC zero, terminals, the slow route, `FAMILIES`, seven instruments, the eLN routes, the loop table, the atlas join. The controller set aside. | `research/inhibition-by-receptor.md`, `research/route-audit.md` |
| 10a circuit | The mushroom body with a silent boundary, sessions, the neuropil synapse file, the odour rows. The compartment rescue read as loading, finding 10. | `research/kenyon-cell-benchmark.md` "10a" |
| 11 loom | LC4 by angular velocity, LPLC2 by size, recruitment from receptive fields, `ONTO_GF` pinned. | `research/loom-encoder.md` |
| 15a ORN synapse | Two components at their own gain, the PN's membrane constant, the rate per type. Red on the leak and the rest, finding 9. | `research/inhibition-by-receptor.md` "15a" |
| PARAMS | The class defaults at gain 0.0565: 14 of 15 gate checks at the frozen model, 13 of 17 with the odour trial, 13 of 17 at step 2's model with the return after sugar red on three seeds. | `reflexes.py` |

## Done, current order

| Step | Result | Record |
|---|---|---|
| 1, instruments | Reference leaks survive interventions; CPU and f64 GPU sessions retain pending inputs; Kazama reads individual VM2 current; APL light is conductance; benchmark identities and loading/input controls are recorded. | `docs/plans/2026-09-14-instruments-and-record.md`; both `research/inhibition-by-receptor.md` and `research/kenyon-cell-benchmark.md`, "Step 1" |
| 2, the PN at rest | Kazama's Fig 2A, 2C, 4A, 4B, S2 and Gouwens' 7A digitized with the supplement's detection rule; the PN's fast decay Nagel's 9.3 ms (`TAU_S`) with the route and the GABA-B share re-pinned; probes carry the four conductances. The one table: detectability matched in kind, the SD matched (3.43 against 3.4 mV), the unitaries three of four per glomerulus, the rate (82 against 43/s), amplitude (15.9 against 12.5 pA), width (38 against 26 ms), tonic (16.5 and 52.7 against 7.2 to 9.0 mV), the rule's resistance (2.1 to 2.6 times the soma's) and leak (-97.5) unresolved or outside, the PN at 0.00 Hz. Development checks 1 to 4 fail; the physiological pass fails on the leak and the tonic. The named residual for 3: the silence is not an input shortfall. | `docs/plans/2026-09-14-pn-at-rest.md`; `research/inhibition-by-receptor.md` "Step 2"; `data/kazama-step2.log` |
| 3, what fires the PN | The ORN fast resource re-pinned on Kazama's prep (0.224 per spike over 3.5 s, `ORN_SYNAPSE["K"]`, on DM4's 4 Hz read and Fig 8F's digitized 20 Hz curve; the route gain 1.39 times the network's), the amplitude row inside, the tonic 11.6 mV, the SD 2.3 under the prep. Gouwens' cable rebuilt (`pn.py`) and reduced to three compartments; the frame rows explained with no constant; A dead by geometry; both 0 Hz on the probe. Gouwens Fig 7C digitized as the f-V observation. Neither adopted; the gate 13 of 17; the transform r 0.52. | `docs/plans/2026-09-14-what-fires-the-pn.md`; `research/inhibition-by-receptor.md` "Step 3"; `data/pn-step3.log`, `data/kazama-step3.log` |

## Next, default order

4. **The representation: what a KC fires on.** Match KC holding conditions before calibrating
   the PN-to-KC route against Inada Fig 1D and 1G, 15 mV under one glomerulus at 150 Hz and
   summation slope 0.85. Distinguish receptor-selective blockade from all-GABA scaling before
   interpreting APL's class differences. Compare PN and KC responses using comparable
   population definitions and matched stimulus histories and trial windows. Match the model's
   response measurement to the recording before judging biological agreement. Prescribed PN
   rates, stochastic KC counts
   and recorded calcium are distinct observables. Prediction: recruitment stays inside
   6 +- 5%, similar KC r falls from 0.85 toward Chen's 0.48, dissimilar r stays near 0.4,
   six seeds. The reuse table records each KC's share of an odour bank and repeated-odour
   reliability, to separate sampling variability from circuit decorrelation. Separate APL's
   strength, locality and persistence. For strength, vary `V_GRADED` and resistance, as in
   finding 10's loading control. Locality compares nodes with the whole cell at matched loading on the offset and
   unconnected rows. Amin's coupling enters only if that control leaves a row. Persistence
   tests `GABA_B_ROUTES`' KC row in force. Score each on the early response, the
   decay and the late offset. The similar-pair r below 0.6 is a provisional development
   target until the observations are matched. Biological pass requires that match,
   recruitment inside its bar and overlap inside the declared comparison bound. Assign
   each APL row to strength, locality or persistence, or record why it remains unresolved.
5. **10b, the circuit's output and the rule.** Controlled-input work can proceed while 2 to 4
   remain open. First establish a reproducible gamma-4 MBON response under controlled KC
   stimulation, the KC-to-MBON dynamic range for MBON05, 21 and 29, and specified PAM08 and
   PAM07 pulses. Begin plasticity experiments once the MBON response and session-state checks
   pass. Freeze this circuit configuration for those experiments. Dopamine per compartment
   is its DAN types' rate read from the session, never the pooled `m`. The session owns the
   KC-to-MBON weights. An unpaired control. One shot is defined in the note: stimulus duration,
   pulses, the experience permitted after. The rule is the smallest that carries Handler's
   sign, one eligibility trace with the dopamine timing
   read by sign. Handler's intervals are split fit and withheld before `build_handler.py`
   runs. Hige's observable, MBON spikes down about 80%, and the DopR1 and DopR2 branches are
   withheld. Freeze the rule before odour transfer, then record MBON odour responses and
   representation limits alongside the transfer result. Pass: the withheld intervals and
   Hige inside their bars without a refit, and the memory survives a launch boundary spike for spike.
6. **10c, learning that survives learning.** A then B, retain A. Reverse A, keep B.
   Interference against overlap and interval. A recovery probe after every forgetting read,
   Yang 2026. Matched snapshots. The ingredients apart: a dense code with APL off and a broken
   dopamine-to-compartment match should each lose retention, and the PN-to-KC shuffle tests
   individual wiring, not sparsity, Zheng 2022. The sparse associative comparator at the same
   memory budget. Where synapses change is recorded beside what is retained. Pass: A retained
   with B learned, A reversed with B kept, interference rising with overlap, on six seeds.
7. **Specificity and persistence.** mAChR-B absent, constant and voltage-dependent at matched
   coding, Manoim Wolkovitz 2026. Aso and Rubin 2016's compartment rates and stabilities.
   Tonic DAN forgetting, Berry 2012. MBON-to-DAN feedback as extinction, Felsenberg 2017. Two
   timescales per synapse, Benna and Fusi 2016, against Yang's recovery. Nitric oxide, Aso
   2019, and thyrostimulin, Frances 2026, held as discriminators. Pass: Aso and Rubin's
   compartment pattern and Zhao 2023's dissociation predicted from the frozen rule.
8. **Gap junctions and the lobe under odour.** A third per-edge weight in the integration
   step. The eLN-to-PN limb from Yaksi and Wilson 2010's coupling first. The eLN-to-eLN
   constant from a paired recording or a stated zero. APL coupling as the second user only if
   4 named locality. Then the three inhibition routes together on the resting lobe, one
   dropped at a time, against the lateral inhibition and the odour trial's Bhandawat check.
   The weak-sugar dose is read as finding 8's symptom, with intrinsic noise entering only
   against a recorded voltage SD. The return after sugar, red since step 2's 9.3 ms PN decay
   with MN9 at 22 to 38 Hz a second after sugar ends on four seeds, is the tonic row's
   second symptom, the pinned somatic peak carrying more charge downstream; it is read here,
   never repaired on its own. Finding 12's two rows enter here: the ORN synapse's steady
   state above 20 Hz, against Kazama Fig 9B to 9D's sustained trains and Fig 8F's 15 and
   50 Hz curves, where the pinned 3.5 s recovery leaves DM1's synapses at 4% under 28 Hz and
   the somatic SD at half of Gouwens' 3.4 mV; and the spike generator, whose replacement for
   the hard threshold is scored on Gouwens Fig 7C's f-V columns (`resting.parquet`, "rate at
   potential") and on the rate row, with the reserved Olsen condition as its withheld test
   through `build_lateral.py` and `pn.py`'s cable as the frame. Pass: the lateral
   inhibition's sign on most odours, and the gate green on six seeds with the nulls red.
9. **The open loops and the frozen row.** `routes.py`'s open rows in the order the trials
   ignite through them: the central-complex columnar loop, Turner-Evans 2017 and Seelig and
   Jayaraman 2015's resting bump, then LgAG1, WG4 and FR1. The Fly Cell Atlas head file for
   the LN row. The atlas join as priors. `physiology.py` on the frozen model with the identity
   line, held-out, propagation and picrotoxin included. `fit.SPACE` holds a constant no
   recording pins, or the fit keeps reporting. Pass: every open row licensed or a stated zero,
   and the physiology row current.
10. **The central complex learns.** Ring-neuron to E-PG plasticity, Fisher 2019, Kim 2019 and
    Fisher 2022's two-factor rule: a new map in 12 to 20 minutes of closed-loop experience in
    a minimal environment, with the ring neurons' resting drive from 9 as the prerequisite.
    One rule class across two circuits is the hypothesis. A circuit-specific difference is a
    finding.
11. **Encoders, second half.** Camera to ommatidia on `hex1` and `hex2`. The optic lobe as
    graded units coupled into the kernel, `graded.py`'s cells as events on the factor path.
    LC4 and LPLC2 read out, not forced, with the loom encoder as the check. Mechanosensors.
    ORNs from DoOR. More than one session, planned when reached.
12. **Body.** FlyGym on Windows, legs from VNC motor rates, entered for a defined feedback or
    control question. Never score the escape path on a motor neuron, since GF's outputs are
    electrical. `CLAUDE.md` "Model welfare" is revisited here.
13. **Task suite.** Looming escape, walking, phototaxis, odour approach, grooming and odour
    conditioning, one seeded number per task, run beside the recordings and never instead.
14. **The loop.** Search over the constants no recording pins and the plasticity constants,
    scored by 9 and 13, with the strength-preserving null as the control at equal budget.
    Keep ensembles of winners to see degeneracy and to choose the next measurement.
15. **Learning at scale.** Plasticity across the mushroom body, scored on 13's conditioning
    tasks with 6's local result as the anchor, after 7.
