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
[History](history.md) records what each completed step established.

The order below is the [review at 805d24d](research/validation/research-review-2026-09-19.md)'s,
adopted on 2026-09-19 after step 14, and it continues the
[2026-09-17 order](research/validation/research-review-2026-09-17.md): set the operating points by
homeostasis, repair the teacher's contracts on them, separate sensory information from synaptic
storage and behavioural expression, build the compartment array with its identified update
pathways, size the one-shot write and its causal induction, select at budget, then expand. The
two goals keep separate gates and neither borrows the other's success. Track A, reconstruction,
is met circuit by circuit under each circuit's own recordings at a declared boundary, the
whole-brain run its integration test; "lower level than before" means a named comparison model
and a prediction it cannot make, Shiu 2024 for the whole brain, Jiang and Litwin-Kumar 2021,
Springer and Nawrot 2021 and Huang 2024 for the mushroom body
([published models](research/methods/published-models.md)). Track B, continual learning, is met
by online acquisition, retrieval and adaptation at a declared state and compute budget, with no
reset, no label oracle and no hidden replay.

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

## Requirements every step carries

The [evidence conventions](research/methods/evidence.md) hold each in full. A row that cannot
meet one says so in its verdict.

- Interventions are operations on mechanisms. A comparison whose operation the model lacks is
  `learning.UNSUPPORTED`, tallied apart and never a number a wrong mechanism can pass.
- Protocols declare their geometries and print what they delivered (`persistence.delivered`). A
  reduced protocol is named as one and lists its unmatched axes.
- Preparations keep their frames: one family's row, a declared arm, a pin conditional on the
  unknown it was solved with, a labelled cross-species unitary, no two studies in one KC frame.
- An operating point is a set point solved on stimuli the experiment never uses and frozen
  during it. A pin fitted to one figure names the figure and what moved when a set point replaced it.
- A commanded input names what it cannot express. A forced tonic raster cannot dip, so an absent
  negative response under it is unsupported, not absent.
- The closed loop converges as a loop: `python -m learn2fly.learning.teaching --blocks launch` after any change inside it.
- Retention has four axes, reported apart. At 0.98778 per read, four reads keep 95% of a
  contrast and ninety-six 31%, so "40 min" says nothing without the reads.
- Weak activity is a population, not a rate.
- Three budgets and a declared capacity. One discrimination criterion at matched acquisition
  ranks stores, never retained amplitude.
- A diagnostic decoder locates information and supplies none to the learner. A sensitivity
  table names each row's quantity and ranks nothing.
- Probes share their inputs, `Session.run(key=...)`, and a snapshot probe is not a retrieval.
- Every headline result is archived beside its manifest, `python -m learn2fly.core.model_identity --bundle`.
- No oracle reaches the plasticity implementation.

## Numbered work

Steps 1 to 12, the contract repair, step 0, 12R, 13A, 19A, 9R and 14 are in [history.md](history.md).
14 took its third branch: MBON05's feedback moves the next write by under 0.3% at the rest level
and no omission signal exists there. The DANs' tonic spikes were forced, so no DAN could dip, and
the four diagnostics are four quantities that rank nothing, so feedback is untested as the
mechanism of prediction on this circuit rather than ruled out
([the teacher](research/learning/teacher.md)). 9R left `plasticity.RULE` in place: no M1 variant
improved on it, and each of its local persistence candidates holds one constraint the others miss
([persistence candidates](research/learning/persistence-candidates.md)). The odour-driven rows
run at `kenyon.FRAME`, Inada's frame ([KC frame](research/mushroom-body/kc-frame.md)), whose code
has hub cells: 15.5% of KCs answer ten or more of the 25 bank odours, every write lands on them
and every odour reads them, no APL strength changes that, and a per-cell set point removes it
([review at 805d24d](research/validation/research-review-2026-09-19.md)). The KC-to-MBON level is
13A's `loop.LEVEL` at the rule's silent start and `benchmark.REST_LEVEL` under `TONIC` at the
rule's rest, where 13A's level reads Hige's charge four times over
([the benchmark](research/learning/benchmark.md)). A candidate is scored on 19A's stream by its
own arm and frozen-plasticity twin against M0 rerun on the same engine, with 19A's bundle kept as
the host path's history. The GPU work runs beside the numbered steps under
[the resident plan](docs/plans/2026-09-18-gpu-resident.md) and [part B](docs/plans/2026-09-18-part-b.md),
its rows in [benchmarks](benchmarks.md). "Re-evaluate" means the roadmap changes before the next
step starts, with the reason recorded in the step's topic document.

### 20. Operating points set by homeostasis, not by pins. Both tracks

Every step since 10 met an operating-point failure and pinned it to one figure. This step
replaces the pins with set points solved on stimuli the benchmark never uses and frozen during
experiments. The KC half: each KC's excitability at a lifetime-sparseness set point on an
ensemble disjoint from every benchmark odour, with class set points and PN-to-KC synaptic scaling
as the arms that decide between threshold offsets and scaling, and APL-to-KC input split between
calyx and lobe. The DAN half: membrane-generated tonic activity from a calibrated conductance in
place of the forced raster (`retention.Runner.background`), an assumed boundary input until its
source is identified, matched on rate and variability and shown to move both up and down; MBONs
at their recorded spontaneous rates; one effective level for every KC-to-MBON edge, since
`loop.level_table` runs the 93 non-plastic MBON cells at 31% of 13A's drive; the rest and
`REST_LEVEL` re-solved on the result, with the three starts reported. The front end: Olsen's Eq 2,
DoOR's untested pairs masked instead of 0 Hz, and DPM signed GABA with serotonin unmodelled
(Haynes 2015) through a sourced override in `build_graph`, then the whole-brain scorecard, since
every graph key changes. Inada's hold stays the recorded cell's intervention and not the
population's rest, and the KC and MBON inhibitory reversals carry their brackets. **Complete
when** Turner's recruitment rows and Campbell's dissimilar r hold out of sample, a DAN dips under
inhibition and rises under light from its own baseline, 19A's stream and the physiology
scorecard are rerun on the result with Shiu's own screen as the floor, and each replaced pin is
named with what moved.

### 14R. The teacher's and the observation's contracts, on step 20's DANs. Learning track

Acute feedback forks: acquire with the intact circuit, clone the whole acquired state, block
MBON05's release in one clone, reuse the raster, and read membrane input, DAN spikes, dopamine
exposure and the next write in both clones, from the naive and from the acquired state. A small
light-drive range read at all four stages, since a OneKC check at 15, 16 and 17 spikes moves the
write and a flat response is not why the feedback effect is small. One bound for the launch
block's four quantities, where the plan said 1e-3 and the code's charge row reads the trial CV.
**Complete when** the teacher increases and decreases from its own baseline, the feedback effect
is read from one acquired state and stays interpretable across the admissible physiological
configurations, and where no configuration meets the data the conflicting measurement is named
before any learning constant moves.

### 16A. Information against expression, the 19A revision. Learning track

Repeated independent trials before and after A and B, read at the PNs, the KCs, the terminals and
every MBON, with a supervised decoder outside the model that locates where cue information is
lost and supplies nothing to the learner. Counterbalanced cue identities, overlap strata and
orders, reward and no-reward contingencies in the load, and a two-choice discrimination beside
the absolute lure score, with measured fly behaviour setting the biological bounds, since flies
generalise by similarity and choose by what is offered. **Complete when** the next limitation is
named as sensory evidence, writing or expression, biological generalisation and engineering
specificity have separate bounds, and a frozen evaluation set exists before any candidate is
selected.

### 21. The compartment array and its identified update pathways. Learning track

The memory system is about fifteen interacting compartments, and the benchmark writes two and
reads two. Label every compartment and make it plastic, dose from every DAN type, read every MBON
through Aso 2014b's valences, keep feedback live, and add the smallest experimentally supported
pathways the update protocol needs: octopamine onto PAM cells through OAMB for the sweet reward
(Burke 2012, with OA-VUMa2 among step 14's largest two-hop intermediates), the opponent pathway
appetitive extinction needs (Felsenberg 2017), and PPL1 dopamine on the APL during pairing (Zhou
2019). Huang 2024, gamma-1 feedback gating the alpha compartments' learning, is the named
comparison. 19C's compartment bank moves here. **Complete when** Aso and Rubin 2016's retention
and capacity, Felsenberg 2018's two traces and Ichinose 2015's window hold as development and
held-out rows, outcome, learned-cue and omission responses predict the next write, a pathway
perturbation changes the measured behaviour as predicted, and 19A's sparing, reversal and
extinction are reported on the array.

### 22. The one-shot write and its causal induction. Learning track

One pairing removes 80 to 90% of a gamma1pedc MBON's odour response (Hige 2015), and a 19A
episode removes about 10% of the cued strength. Fit Hige's in-vivo LTD beside Handler's explant
pins as two preparation contracts, and give each episode an odour that spans its reinforcement,
since three of `benchmark.GEOMETRY`'s four bursts land after the 500 ms odour. Compare M0 with
one downstream coincidence candidate on Yamada 2024's panel: activity alone, dopamine alone,
forskolin alone, forskolin with KC activation, and PKA against CaMKII inhibition, with one
intervention or timing regime reserved before fitting. Pribbenow's nicotinic roles enter only in
their measured circuit. **Complete when** one pairing writes within Hige's range with each
acquisition reported beside its write, baseline, first acquisition, read stability and the
reserved intervention coexist, and a candidate that predicts only the already selected timing
curves is retained as a failed result without its states.

### 19B. Budgeted selection, then the recovery branch

Mechanism selection at the three budgets, equal-budget null fits and retained ensembles to
expose degeneracy and choose discriminating measurements; step 6's odour-driven shuffle, share
1.00 real against 0.75 rewired on one seed, is where the wiring ensembles start. Search only
constants no recording identifies. PC-ALM stays a credit-assignment comparator whose duals reset
per inference, never a memory candidate. Where 16A and 22 leave a storage or access defect,
compare no added store, local protection, local content and a justified circuit interaction at
equal information budgets. Recovery needs the relevant context and the reminder-stage
intervention, and MBON-alpha2sc is behaviourally neutral, so it joins no valence sum. **Complete
when** gains survive new physiology and task conditions within a declared budget, each claimed
advance has its own comparator, and limits are recorded rather than a numerical optimum called a fly.

### 13B. Reconstruction returns, explicit. Reconstruction track, in parallel with 20

Central-complex resting activity, then LgAG1, WG4, FR1 and the other unresolved loops, on receptor
atlases as priors with uncertain routes kept explicit; a stated zero is an exclusion assumption.
PN measurement, glomerulus-specific ORN transmission, the antennal lobe's transformations and
local APL physiology each keep their own return gate from steps 10 to 12R, and learning proceeds
at a declared PN boundary while they stay open. MBON-alpha2sc's routes beyond two synapses belong
here, and so does MBON05's input resistance. **Complete when** one model identity accompanies the
complete physiology scorecard, including required-silencing failures, picrotoxin, nulls, and the
circuits used for learning, at or above Shiu's own screen.

### 15 to 19C. Transfer after the mushroom-body result

Each extension answers a new causal question, and whole-brain execution is integration evidence,
not a substitute for the circuit's physiological tests.

- 15, the central complex: resting ring-neuron drive and heading dynamics, then ring-to-E-PG
  mapping plasticity in a minimal closed loop against Fisher's and Kim's protocols and Plitt
  2025's octopaminergic pairing, with map plasticity, heading dynamics and seconds-scale working
  memory separated in the acceptance criteria. One rule class across circuits is a hypothesis, and
  a constrained difference is a finding.
- 16, sensory encoding beyond 16A: odour history and a context input that reaches
  PPL1-alpha'2alpha2, which Yang's recovery needs and the reduced context odour does not supply.
  The retina and optic lobe wait until the olfactory result is informative or a task requires
  vision. **Complete when** new stimulus conditions predict intermediate neural activity without
  output-specific encoder refitting.
- 17, the body: a minimal action-and-feedback environment for the simplest question that
  separates the candidate mechanisms, with controller-only and neural-ablation controls and no
  hand-authored controller that identifies the odour or holds contingencies. FlyGym or flybody
  enter with stated timing and a welfare-policy review. **Complete when** the selected behaviour
  depends on the modelled pathways and survives timing controls.
- 18, the task suite: one odour-guided action with old/new/lure discrimination and causal
  ablations first, then escape, walking, phototaxis, odour approach and grooming as distinct
  transfer tests, never pooled into one score. **Complete when** each task has explicit inputs,
  outputs, acceptance bounds, model identity and causal controls.
- 19C, breadth: representation drift and generalisation apart from fixed-code storage, after the
  compartment array of step 21.

## What is not added yet

No general molecular simulator, universal channel library, whole-brain replay, full locomotion
controller or new brain region for elaboration's sake, and no further slow variable per synapse
before the code's addresses are private. Each added state or route names the observation it
explains, the intervention it predicts and the simpler alternative it defeats. Replay is not the
first repair: a proposed neural replay is evaluated with its storage, compute and sensory
isolation explicit, never granted as an external buffer.
