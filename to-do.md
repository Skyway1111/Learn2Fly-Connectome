# Research execution order

## Goals and starting point

1. Reconstruct fly neural function with explicit anatomical, physiological, and biochemical
   resolution, validated by recordings and interventions across circuits.
2. Identify local mechanisms of rapid acquisition, selective updating, and retention under
   continuing experience. Fixed-representation learning is an initial experiment, not the
   full claim about how brains learn.

[Current results](research/validation/status.md) defines the starting model.
[Research](research/README.md) holds observations, useful experiment history, and sources.
[Evidence conventions](research/methods/evidence.md) and [verification](docs/simulation/verification.md) apply throughout.

The order below is the [review of 85ce80c](research/validation/research-review-2026-09-17.md)'s,
adopted on 2026-09-17: correct the assays, test the step-12 odour entry, establish a functional
output and the behavioural baseline, repair causal induction, distinguish local persistence from
circuit retrieval, close the autonomous teacher, then expand. The two goals keep separate gates
and neither borrows the other's success. Track A, reconstruction, is met circuit by circuit under
each circuit's own recordings at a declared boundary, the whole-brain run its integration test;
"lower level than before" means a named comparison model and a prediction it cannot make, Shiu
2024 for the whole brain, Jiang and Litwin-Kumar 2021 and Springer and Nawrot 2021 for the
mushroom body ([published models](research/methods/published-models.md)). Track B, continual
learning, is met by online acquisition, retrieval and adaptation at a declared state and compute
budget, with no reset, no label oracle and no hidden replay.

## The milestone

**One preparation-consistent sensory pathway, one functioning learning circuit and one fixed
action readout that acquire an association in one declared episode, answer a similar untrained
lure correctly, acquire a later association without indiscriminate rewriting, keep useful old
associations while learning new ones, show a predicted change under a targeted intervention, and
update their teaching signal through identified neural pathways, with no reset between
experiences.** One shot is one specified sensory and outcome episode, recorded whole; a difficult
candidate never gets a longer episode or a denser reinforcement. The convincing result is a named
candidate that improves old/new/lure behaviour, keeps appropriate adaptation, predicts a held-out
perturbation and names which earlier failure it repaired, with its state and compute visible.

## What steps 1 to 12 established

A checkbox stood for four claims at once. Each completed step records them apart, and an
informative failed experiment stays complete as an investigation. The text each step stood on,
its pre-declared branches and its outcome as written, is
[the roadmap at 85ce80c](research/validation/roadmap-2026-09-17-steps-1-12.md).

| Step | Investigation | Biological criterion | In the reference model | Transferred | Record |
|---|---|---|---|---|---|
| 1 Learning circuit | executed | met: a linear charge readout, trial CV 0.011, paired equals unpaired at efficacy 1 | `conditioning.FROZEN` | not tested; the KC-to-MBON unitary is unpinned and MBON05 never spikes | [circuit baseline](research/learning/circuit-baseline.md) |
| 2 Timing rule | executed | met on Handler's held-out timing bounds and five receptor signs; unbounded | superseded by 3 and 4 | Hige's forward LTD and CS- transferred, his backward null did not | [timing rule](research/learning/timing-rule.md) |
| 3 Bounded write, resting point | executed | 67 of 73: a learned change relaxes within minutes and every read under tonic activity writes | the bounded form, `Rule` | no | [bounded rule](research/learning/bounded-rule.md) |
| 4 Tonic against phasic dopamine | executed, audited | no candidate holds every row; (b) holds Handler and misses Hige forward at 35%, the one-pulse CS- and S4 | `RULE` `dfacca024c1686ca` | the gamma1pedc transfer fails | [tonic writing](research/learning/tonic-writing.md), [audit](research/learning/transduction-audit.md) |
| 5 Interference, selective writing | executed | 69 of 69 on silence; weak activity writes 46 to 1 over the cue at 2 Hz | the share law, a silent-background law | the constant gate is a gain rescale; the voltage form is undecidable on a commanded cue | [interference](research/learning/interference.md) |
| 6 Representation fidelity | executed | unmet: similar-odour z 0.916 against Chen's 0.52, inherited from the PN rates | `lif.E_I_FAMILY` -78.4 mV for KCs | no: "similar" is concentration-dependent on this input | [odour representation](research/mushroom-body/odour-representation.md), [KC reversal](research/mushroom-body/kc-reversal.md) |
| 7 Retention, gate, bank | executed | unmet: the rest holds while a contrast contracts 1.2% a read and 25% a pairing; the gate loses the read at rest; an independent bank averages its columns | nothing adopted; `WEAK_HZ` 0.5 sourced | no | [retention](research/learning/retention.md), [gate](research/learning/gate.md), [bank](research/learning/bank.md) |
| 8 Teaching loop | executed | unmet: no output spikes at the frozen strengths, the gamma-4 loop is inhibitory against Cohn's sign, the locust-pinned level runs it backwards | MBON05's reversal as its family row | no | [teaching loop](research/learning/teaching-loop.md) |
| 9 Persistence, forgetting, recovery | executed; contracts repaired in step 0 | unmet: no write without a KC spike, no store a read does not erase; the DopR1 arm and the DopR2 baseline fail structurally | nothing adopted | Berry's three signs and the DopR2 plasticity ratios hold with no refit | [induction](research/learning/induction.md), [persistence](research/learning/persistence.md) |
| 10 PN measurement | executed | unmet: every generator fires 0 Hz at the assumed SIZ threshold and none reaches Gouwens' f-V | not a kernel row | the unfitted star tracks the cable at r 0.9998 | [PN measurement](research/olfaction/pn-measurement.md) |
| 11 ORN transmission | executed | unmet whole: K is DM4's synapse, no form holds above 20 Hz, DM1's tonic drive is 5 to 8 times the fly's | `lif` keeps K | no | [ORN transmission](research/olfaction/orn-transmission.md), [dose model](research/olfaction/dose-model.md) |
| 12 Antennal lobe, odour entry | executed | unmet whole: DM1 rests right under three inhibitory routes and nothing less; no configuration holds the rates with it | the pinned leak is a proposal; Inada's KC frame a candidate | no | [antennal lobe](research/olfaction/antennal-lobe.md), [odour pathway](research/mushroom-body/odour-pathway.md) |

What the working rule can claim after them: it writes locally among cued cells and
non-specifically across weakly active ones at the sourced 0.5 Hz; a cue-only read holds the rest
and contracts a learned contrast 1.2%, one new pairing 25%, so interference and not decay is the
loss; the gamma-4 teaching loop is inhibitory and open at the frozen strengths; and its only
memory is one strength per pair, which every read writes and no reminder restores. At Inada's own
frame the odour bank recruits 5.60% of KCs and the two cues reach 1,323 and 994 of MBON05's
gamma-4 synapses at a shared share of 0.6066: an unfitted entry condition for odour-driven
learning, not yet adopted or tested in a learning row.

## Requirements every step carries

The [evidence conventions](research/methods/evidence.md) hold each in full. A row that cannot
meet one says so in its verdict.

- Interventions are operations on mechanisms. A comparison whose operation the model lacks is
  `learning.UNSUPPORTED`, tallied apart and never a number a wrong mechanism can pass.
- Protocols declare their geometries and print what they delivered (`persistence.delivered`). A
  reduced protocol is named as one and lists its unmatched axes.
- Preparations keep their frames: one family's row, a declared arm, a pin conditional on the
  unknown it was solved with, a labelled cross-species unitary, no two studies in one KC frame.
- The closed loop converges as a loop: `python -m learn2fly.learning.teaching --blocks launch` after any change inside it.
- Retention has four axes, reported apart. At 0.98778 per read, four reads keep 95% of a
  contrast and ninety-six 31%, so "40 min" says nothing without the reads.
- Weak activity is a population, not a rate.
- Three budgets and a declared capacity. One discrimination criterion at matched acquisition
  ranks stores, never retained amplitude.
- Probes share their inputs, `Session.run(key=...)`, and a snapshot probe is not a retrieval.
- Every headline result is archived beside its manifest, `python -m learn2fly.core.model_identity --bundle`.
- No oracle reaches the plasticity implementation.

## Numbered work

Step 0 is done. 12R, 13A and 19A run alongside one another where dependencies permit, 9R follows
them, and 14, 13B and 15 to 19C wait. "Re-evaluate" means the roadmap changes before the next
step starts, with the reason recorded in the step's topic document.

### 0. Repair the experimental contracts. Complete, 2026-09-17

Recorded in the [review record](research/validation/research-review-2026-09-17.md) and
[persistence](research/learning/persistence.md), bundle `persistence-contracts`. Both P0 findings
held on the code. `persistence.postsynaptic_block` scored a dopamine-only write against Pribbenow
Fig 3h's acetylcholine-and-dopamine rise, a test a wrong mechanism could pass; the row is now
unsupported and each of the six interventions names the operation it needs, 2 of 6 expressible.
`persistence.history` delivered every cue at `RECORD`'s 1 s, so the recovery row compared 1 s
reminders with Yang's 1 min protocol; a history now declares its geometries and the recorded
diagnostic runs beside Yang's durations, both reduced. The recorded arm reproduces its record,
0.00312 to 0.00235 of acquisition. At Yang's durations the training nets potentiation under this
rule, -0.629 of the resting strength, and the 1 min reminders contract the contrast from 0.00327
to 0.00021 on every draw. Every unchanged block reproduces the archived log to the digit. The
cascade is sized on three accounts and holds one variable per unit at the rule's independent
adaptive state. Every bundle's small files are archived beside its manifest.

### 12R. Adopt and test the preparation-consistent KC entry. Now

Promote Inada's frame, his -60 mV hold with his Fig 2C thresholds, to a declared candidate behind
`python -m learn2fly.mushroom_body.kenyon --held --circuit` and the bank, printing the preparation and the identity so
the commands demonstrably select it. Keep the mixed frame as the reference arm and report every
row that moves: Fig 2B's rates, recruitment, the pair z and the -78.4 mV reversal were all solved
at Chen's thresholds. Measure class recruitment and reliability, weighted overlap, plastic
contacts reached, MBON input and membrane response and any teaching-loop effect, at held-out
concentrations and repeated trials. Then run `python -m learn2fly.learning.retention --blocks odour --odour` at the
adopted frame, where the power statement predicts both cues clear it. Split DoOR's `DL2d/v` label
with this parameter. `lif._KC` is not edited before the gate runs. Recruitment alone is not learning.

- If both cues write MBON05's gamma-4 set and the pair separates at a share under one: the
  odour-driven rows of 7 and 9R run on this frame, the class order it does not hold recorded.
- If the frame recruits but no odour-driven write reaches the readout: name the blocker, the
  operating point, the mapping or the output, before any lobe expansion.
- If Turner's class order cannot hold in one frame: Inada Fig 4C's a'/b' APL recruitment and
  Fig 2B's per-class slopes are the candidates, and 13A owns the APL loop.

**Complete when:** an odour reaches a powered plastic population in one declared configuration
with output and overlap measured under that identity, or the remaining blocker is isolated.

### 13A. The learning loop's physiology, with 14's sign and gain tests. Now

The gamma compartments' MBON-to-DAN routes come first, since 14 needs them, and every adopted
change prints `python -m learn2fly.validation.physiology` at the frozen identity with each moved row. The sign test:
silence MBON05 alone against MBON21 and MBON29 alone, read the gamma-4 DANs monosynaptically and
with the network live, against Cohn 2015 Fig 3D by sign; no DAN has to be a scalar
prediction-error unit, since Jiang and Litwin-Kumar's error is a population mode. The gain test:
KC-to-MBON conductance, MBON input resistance, APL loading and observation geometry discriminated
together against Hige's gamma1pedc trace at matched cell type, cue and hold, never against 200 pA
as a universal target, no candidate adopted without a second observable. Probes draw one keyed
raster and the loop reruns at 10 ms. Uncertain receptor routes stay explicit alternatives, never a
silent zero from transcript non-detection, and the bilateral PPL1 dose stays an open choice. Plan
[2026-09-16-induction](docs/plans/2026-09-16-induction.md).

- If the network read reverses the monosynaptic sign under MBON05's silencing: Cohn's excitation
  is multisynaptic; continue on the frozen sign with the route named.
- If only the cholinergic pair's silencing moves the DANs: the teacher is MBON21 and MBON29.
- If no arm moves the DANs at the frozen strengths: the gain test decides which strength is
  missing before 14 continues. A localized failure with its discriminating measurement is an exit.

**Complete when:** a constrained functional output and feedback range exists, or the failure is
localized with the measurement that would resolve it, at one identity with its scorecard.

### 19A. The old/new/lure baseline. Now

[The behavioural benchmark](research/learning/experiments.md#the-continual-learning-benchmark) on
the frozen rule, before any mechanism is selected: learn A, test a similar untrained lure, learn B
with a different outcome, test A again, reverse one contingency, return to an older cue, then scale
the count and add context changes and sensory variability, odour concentration and trial noise
first. One uninterrupted individual runs the stream; seeds estimate uncertainty and never reset
between tasks. A fixed readout is calibrated apart from the evaluated associations, and commanded
reinforcement is a labelled diagnostic stage. Report apart: new-association performance after one
episode, old-association performance against later exposure, the lure false-association rate,
reversal speed, performance against sensory variability, extinction and recovery, and the three
budgets. Controls: frozen plasticity, the Shen 2023 sparse learner, a retuned slow rule, a
budgeted coupled store and a reduced published MB model. Predeclare the criteria and the load
range; 16, 32 or 64 associations are engineering scales, never a fly's capacity. Report confidence
intervals and individual runs, censored failures included.

**Complete when:** the frozen rule's acquisition, discrimination and failure modes are quantified
on this stream at a declared budget, with a working neural output or a bounded output failure.

### 9R. Reopen step 9 as model selection: induction, then persistence

Step 9's findings stand. This step adds the repair: nested candidates at matched acquisition,
sensory code, budget and evaluation, with module-level rejections before any day-long run.

| Candidate | Definition | Question |
|---|---|---|
| M0 | The frozen rule under the corrected contracts | What does the real baseline do? |
| M1 | Causally connected receptor and eligibility induction, no new long-lived store | How much apparent forgetting was inappropriate writing or wrong induction? |
| M2 | M1 plus one explicit local persistent or protective state | Does local state improve useful retention and intervention predictions? |
| M3 | M1 plus an anatomically specified latent and recovery pathway | Can circuit storage and retrieval explain the missing history dependence? |
| M4 | Both, only if the simpler candidates fail distinct constraints | Are both needed at the requested level of explanation? |

**Induction first.** Make the messenger states causal where the interventions require it, or
justify a reduced equivalent that predicts them; cAMP and ER calcium drive no update today.
Separate receptor availability from downstream coupling, `G_s = g_1 r_1 + g_2 r_2` and
`G_q = q_2 r_2`, so a DAMB deletion removes both of its contributions and a Gq inhibition changes
one coupling; Himmelreich's eleven-fold sensitivity gap is a transduction row, not a second
process. Carry the dopamine dose, the sensor bracket and each preparation's start explicitly, and
predict Handler's DopR1 rows, the residual cAMP, the timing reversal and the single-input controls
with no refit per mutant. Give the write a local eligibility that persists between spikes and
rejects background coincidence: at matched reliable-cue acquisition compare false associations in
weak responders and novel lures under absent, constant and voltage-dependent modulation, on an
odour-driven cue where a KC's depolarization is the circuit's own, with the weak population drawn
at Honegger's fraction and reliability. A gate that acts as a smaller learning rate is not a gate.

**Then persistence,** once induction defects are separated from storage defects: M0 to M4 under
the three budgets, with a properly matched coupled multiscale comparator. Separate eligibility,
protection and content: after matching expressed efficacy, swap or erase the candidate state
between trained and control simulations and ask whether the future follows the content, changes
only susceptibility, or does not move. Intervene during acquisition, the interval, the reminder
and the test apart, with trained, naive and wrong-context controls, and vary delay, read count,
distractor count and overlap independently. A reproduction of Yang's recovery needs the context
input and the PPL1-alpha'2alpha2 route; until both exist the row stays step 0's reduced diagnostic.

- If M1 closes the DopR1 rows and cuts the lure write at matched acquisition: the induction was
  the defect, and persistence candidates enter on M1.
- If no M1 predicts a held-out intervention without a refit: the unsupported operation is named,
  and the vocabulary grows by that operation, never by an unconstrained molecular expansion.
- If M2 or M3 improves retrieval and interference beyond what weaker acquisition or uncounted
  memory explains: it is the candidate, the other the comparator on the next constraint.
- If neither does at matched budgets: report the full trade-off. M4 only then.

**Complete when:** a candidate predicts held-out interventions and improves the
acquisition-specificity trade-off with no hidden baseline or retention regression, and the
recovery and intervention rows discriminate the remaining candidates.

### 14. Replace commanded reinforcement with an identified teacher

Enters on 13A's output and 19A's stream. Connect the identified sensory reinforcement pathway
through step 8's loop. Hold induction fixed and compare the clamped teacher with the autonomous
one on the same measured DAN pattern, then hold the teacher fixed across induction models, so a
defect in one cannot hide in the other. Read cue, outcome, omission and feedback responses before
and after learning, and judge whether the population pattern writes the appropriate next update,
not whether mean dopamine falls. Diagnose continued full-strength rewriting by testing feedback,
induction selectivity, context representation and output calibration apart; a predicted cue need
not silence all teaching, and Felsenberg's parallel opposing trace is a gamma-5 read.
**Complete when** the continuous old/new/lure task runs with circuit-generated teaching, targeted
feedback interventions change it as predicted, and the physiological configuration stays explicit.

### 13B. Recurrent physiology beyond the learning loop. Reconstruction track

Central-complex resting activity, then LgAG1, WG4, FR1 and the other unresolved loops, on receptor
atlases as priors with uncertain routes kept explicit; a stated zero is an exclusion assumption.
Nothing in 12R to 14 waits on it, and no adoption from them lands without its scorecard.
**Complete when** one model identity accompanies the complete physiology scorecard, including
required-silencing failures, picrotoxin, nulls, and the circuits used for learning.

### 15. Learning in the central complex. A transfer test after the mushroom-body result

Constrain resting ring-neuron drive and heading dynamics, then test ring-to-E-PG mapping
plasticity in a minimal closed loop against Fisher's and Kim's protocols and Plitt 2025's
octopaminergic pairing. Separate map plasticity, heading dynamics and the seconds-scale working
memory of Janke's and Avritzer's tracks in the acceptance criteria; a several-second trajectory
need not be stored by the process that keeps an odour association for hours. Active calcium
dynamics enter when they discriminate a failure. One rule class across circuits is a hypothesis,
and a constrained difference is a finding.

### 16. Sensory encoding. Variability now, vision later

Odour concentration, history, noise and representation reliability enter 19A's benchmark now. The
retina and optic lobe, predicting LC4 and LPLC2 from stimulus input rather than imposing them,
wait until the olfactory result is informative or a task requires vision. **Complete when** new
stimulus conditions predict intermediate neural activity and preserve the downstream circuit
constraints without output-specific encoder refitting.

### 17. The body, for a defined control question

A minimal action-and-feedback environment comes first, the simplest question that separates the
candidate mechanisms; a fixed action readout with its calibration declared and unchanged is a
first benchmark, not a motor reconstruction. No hand-authored controller may identify the odour,
hold contingencies or stand in for a nonfunctional pathway, so controller-only and neural-ablation
controls run. FlyGym or flybody enter with stated timing and a welfare-policy review. **Complete
when** the selected behaviour depends on the modelled pathways and survives timing controls;
chemical-only GF motor output does not validate escape.

### 18. The task suite. One learning task now, the catalog as transfer tests

One odour-guided action with old/new/lure discrimination and causal ablations comes first. Escape,
walking, phototaxis, odour approach and grooming are added as distinct transfer tests, never as
prerequisites for the first learning result and never pooled into an aggregate score that can hide
a failed conditioning pathway. **Complete when** each task has explicit inputs, outputs,
acceptance bounds, model identity and causal controls that distinguish the neural model from the
decoder or body controller.

### 19B and 19C. Budgeted selection, then breadth

19B: mechanism selection at the three budgets, equal-budget null fits and retained ensembles to
expose degeneracy and choose discriminating measurements; step 6's odour-driven shuffle, share
1.00 real against 0.75 rewired on one seed, is where the wiring ensembles start. Search only
constants no recording identifies. PC-ALM stays a credit-assignment comparator whose duals reset
per inference, never a memory candidate. 19C: the compartment bank across the mushroom body, then
representation drift and generalization apart from fixed-code storage. **Complete when** gains
survive new physiology and task conditions within a declared budget, each claimed advance has its
own comparator, and limits are recorded rather than a numerical optimum called a fly.

## What is not added yet

No general molecular simulator, universal channel library, whole-brain replay, full locomotion
controller or new brain region for elaboration's sake. Each added state or route names the
observation it explains, the intervention it predicts and the simpler alternative it defeats.
Replay is not the first repair: a proposed neural replay is evaluated with its storage, compute
and sensory isolation explicit, never granted as an external buffer.
