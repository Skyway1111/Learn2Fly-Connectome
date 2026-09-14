# To do

Goal: a fly brain model whose behaviour comes from the MaleCNS wiring, found by searching over
dynamics with the wiring fixed, scored against recordings and in a simulated body. Second goal,
in parallel from 5: a local rule on the real mushroom-body wiring that learns in one shot and
keeps what it learned while learning more, with the fly's interventions as the test. Numbers
are execution order, one number about one session of work. Each gets its own plan when
started. Details live in `research/`, the gates in `CLAUDE.md`. Rewritten 2026-09-14 after
`research/2026-09-14-project-review.md` and that review's probes, which 1 records.

## What sets the order

Ten findings, in the order they arrived. Each turned a verdict into a table or an instrument.

| # | finding | consequence | note |
|---|---|---|---|
| 1 | The behavioural gate cannot rank: 131 candidates tie at objective 0 and a silent escape path passes. | Recordings are the targets. The gate is a divergence guard. | `research/shiu-on-malecns.md` |
| 2 | The 3,602 unsigned neurons, signed excitatory, carried the bistable band. | Sign from data. The unclear stay excitatory until a call exists. | `research/ignition-and-taste-path.md` |
| 3 | Every fit under the size-ramp loom went to a GF-only brain. The stimulus was wrong. | Check the drive before fitting the cell. | `TRAPS.md`, `research/loom-encoder.md` |
| 4 | One neuron model for 8,000 types has a ceiling. The half the connectome does not carry is what each cell is and what state it is in. | Per-family reads, a recording each. | `docs/handoffs/2026-09-13-fly-or-fly-like*.md` |
| 5 | Step 8's wall: Shiu's 7 mV makes a PN an integrator of 40 ORNs. The resistance anchor and the KC-to-KC sign sat beside it. | The operating point per family from one study in one frame. Routes by receptor. | `research/gain-wall.md` |
| 6 | Step 9's instruments read a censored trial as 100 Hz, a leak at the recorded rest, a voltage share as a conductance share. | An instrument gets a test before its verdict counts. | `docs/handoffs/2026-09-13-step9-*.md` |
| 7 | The lobe ignited through 150 cholinergic LNs' fast routes. Zeroed, the brain rests and feeds at 1/2 of the physiological gain. Four red verdicts, four transmission tables. | A loop is a route question before a dynamics question. | `research/route-audit.md` |
| 8 | The controller had nothing to hold. A deterministic threshold on Poisson input is a step function of drive, so the lobe is silent or at 100 Hz, the controller cycles, and MN9 is 0 Hz at 20 Hz sugar and 85 at 100. | The class needs a variance term before any rate is regulated. | `research/inhibition-by-receptor.md` "9g" |
| 9 | 15a's joint failure. The fly's own numbers, 40 ORNs at 4 to 10 Hz, depressed to 0.37, 6.19 mV each, sum to 12 to 45 mV of resting drive where 7 to 9 is measured, and the model's 21 sits inside that range. Kazama Fig 2C shows about 45 events per second into a DM4 PN where the model puts 291. Mean over SD goes as the root of rate times width, so no scalar on the EPSP moves the leak check and the rate check together. The EPSP probe re-solved the leak when it silenced the ORNs: DM6 -44.8 mV against -72.7 on the lobe. | The resting input comes from one prep. A scalar attenuation cannot enter. An intervention keeps the cell. | `research/inhibition-by-receptor.md` "15a", `research/2026-09-14-project-review.md` |
| 10 | 10a's rescue is loading, not locality. A whole-cell APL at 15 MOhm reproduces the eight nodes at 120 row for row: recruited 2 to 5%, similar z 1.37. The KC layer does not separate: similar-pair r 0.85 against its PN input's 0.93 and Chen's 0.48, invariant to APL's form and to an eightfold range of its strength. No MBON has a target. A session drops a partial block's pending slow and modulatory inputs. | APL's strength is the lever. The KC's per-claw drive sets the overlap. The session and the MBON come before a rule. | `research/kenyon-cell-benchmark.md` "10a", `research/2026-09-14-project-review.md` |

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

## Done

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
| PARAMS | The class defaults at gain 0.0565: 14 of 15 gate checks at the frozen model, 13 of 17 with the odour trial. | `reflexes.py` |

## Next, in order

1. **Instruments and the record.** (a) An acute intervention keeps the cell. The leak is
   solved once on the reference graph per neuron and carried by every derived graph, probe,
   silenced, blocked and bounded, so the DM6 PN reads -72.7 mV on the probe graph as on the
   lobe. (b) A session carries every pending input. The three pending arrays move into
   `lif.State` and `gpu.State`, and the GPU lands a partial block at its end, never early. The
   test splits an experience mid-block with a slow and a modulatory route active, on the CPU
   and the f64 GPU. (c) The tenth over first as Kazama read it: individual event amplitude in
   current, baseline subtracted, in VM2. (d) APL driven graded. Inada's light is a conductance
   on the cell, never forced spikes. Fig 5C to 5D rerun. (e) The model's identity on every
   benchmark print: revision, graph hash, the rule tables' hash. (f) The record. The loading
   control, the resting event rate, the KC overlap against its PN input and the ORN-space
   overlap go into their notes with traps. Pass: a test each for a to d, and the 15a probe
   columns and the Inada APL rows rerun under the identity line.
2. **The PN at rest, from one preparation.** `build_kazama.py` digitizes Kazama and Wilson 2008
   Fig 2C, the resting event rate and amplitude distribution into a DM4 PN, and Fig 2A, the
   unitary EPSP's half-width of about 50 ms. The resting drive a PN sees is that prep's: the
   per-type ORN rate where the paper gives it, DM4 4 Hz and VM2 7, the trace's event count as
   the check, the class elsewhere. The fast route's decay on a PN is Nagel's 9.3 ms as a
   per-family constant, and the slow share is re-read under it. One table, one row per
   constraint: EPSC amplitude and charge, EPSP peak and half-width, tonic depolarisation of 7
   to 9 mV, voltage SD at rest, PN rate, LN rate. Withheld: the leak against -52 +- 5, the PN
   median in 1 to 5 Hz, the LN mean in 2.3 to 4.6, the transform at r above 0.8 and RMS under
   87. Committed now: the mean lands inside, the SD near 3 mV, and the passive point neuron
   stays under 0.1 Hz, the residual that 3 names. Pass: the leak and the tonic inside their
   bars, the rate recorded either way.
3. **What fires the PN.** Two candidates against 2's table, neither prescribed. (A) An
   exponential term per family, the persistent sodium conductance of Gouwens and Wilson Fig 8,
   a 10 mV rest shift on low sodium and partly TTX-sensitive, as the pin, one constant. (B) A
   dendrite and a spike-initiation compartment with Gouwens' passive constants and Kazama's
   distributed sites, the somatic EPSP the observation, the driving force local. One is adopted
   with the reason written, on the PN rate, the transform and Olsen and Wilson 2008's lateral
   inhibition through `build_lateral.py` as withheld. Then the gate and `physiology.py` run on
   the frozen model. Pass: the lobe alone at PN median 1 to 5 Hz and LN 2.3 to 4.6 with no
   controller, and the transform's verdict recorded.
4. **The representation: what a KC fires on.** The PN-to-KC route at Inada Fig 1D, one
   glomerulus at 150 Hz makes 15 mV where the model makes 31, and Fig 1G, slope 0.85, both
   calibration, with the prediction first: recruitment stays inside 6 +- 5%, the similar
   pair's KC r falls from 0.85 toward Chen's 0.48, the dissimilar pair stays near 0.4, six
   seeds. The reuse table: per KC the share of an odour bank it joins, and repeated-odour
   reliability, both recorded. APL comes apart into strength, `V_GRADED` times the resistance,
   the lever finding 10 named; locality, the nodes against the whole cell at matched loading on
   the offset and unconnected rows, with Amin's coupling only if that control leaves a row; and
   persistence, `GABA_B_ROUTES`' KC row in force. Each is scored on the early response, the
   decay and the late offset. Pass: the similar pair under r 0.6 with recruitment inside the
   bar, and every APL row assigned to one of the three.
5. **10b, the circuit's output and the rule.** The gamma-4 MBONs, MBON05, 21 and 29, under an
   odour and the KC-to-MBON dynamic range at the frozen model. A specified PAM08 and PAM07
   pulse. Dopamine per compartment is its DAN types' rate read from the session, never the
   pooled `m`. The session owns the KC-to-MBON weights. An unpaired control. One shot is
   defined in the note: odour duration, pulses, the experience permitted after. The rule is
   the smallest that carries Handler's sign, one eligibility trace with the dopamine timing
   read by sign. Handler's intervals are split fit and withheld before `build_handler.py`
   runs. Hige's observable, MBON spikes down about 80%, and the DopR1 and DopR2 branches are
   withheld. Controlled KC and PAM stimulation first, odours after. Pass: the withheld
   intervals and Hige inside their bars without a refit, and the memory survives a launch
   boundary spike for spike.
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
   against a recorded voltage SD. Pass: the lateral inhibition's sign on most odours, and the
   gate green on six seeds with the nulls red.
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
    scored by 9 and 13, with step 2's null as the control at equal budget. Keep ensembles of
    winners to see degeneracy and to choose the next measurement.
15. **Learning at scale.** Plasticity across the mushroom body, scored on 13's conditioning
    tasks with 6's local result as the anchor, after 7.
