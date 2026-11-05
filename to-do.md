# Research execution order

## Goal and starting point

A functionally complete simulated fly: one connectome-constrained individual whose sensory,
internal-state and action mappings, learning and causal structure match the fly's at a declared
grain, scored against recordings, behaviour and withheld interventions. The project's two goals
are its two tracks. Each keeps its own gate, and neither borrows the other's success.

1. Track A, reconstruction: fly neural function at explicit anatomical, physiological and
   biochemical resolution, validated by recordings and interventions. A circuit is met under its
   own recordings at a declared boundary, and the completion contract integrates the circuits.
   "Lower level than before" means a named comparison model and a prediction it cannot make:
   Shiu 2024 for the whole brain, flyvis for the optic lobe, and Jiang and Litwin-Kumar 2021,
   Springer and Nawrot 2021 and Huang 2024 for the mushroom body
   ([published models](research/methods/published-models.md)).
2. Track B, continual learning: online acquisition, retrieval and adaptation at a declared state
   and compute budget, with no reset, no label oracle and no hidden replay. Fixed-representation
   learning is an initial experiment, not the full claim about how brains learn.

[Current results](research/validation/status.md) define the starting model. [History](history.md)
records what each completed step established, and [research](research/README.md) holds the
observations and sources. The order below is the
[review at 906953b5](research/validation/research-review-2026-11-02.md)'s, adopted on 2026-11-02.
Step 23 declared what complete means. Next, restore the whole brain's functional floor. After that,
run identification, transmission classes, the mushroom-body repairs and the body interface
concurrently. Close the first loop under a declared state, expand, and evaluate one continuous
individual.

## The completion contract

**One model identity, run as one continuous individual with no reset, passes a withheld
scorecard across its declared modalities, internal states and behaviours, transitions between
tasks included. Each row stands at or above its named comparison model, and every behaviour is
selected and executed by modelled neurons through a validated body interface.** The
[contract record](research/validation/contract.md) declares the grain, the sensory and motor
boundary, the preparation states, the timescales, the intervention set, every row and the frozen
withheld set. Step 29 evaluates the contract. A row the model cannot express is unsupported,
tallied apart and never passed.

## The learning milestone

**One preparation-consistent sensory pathway, one functioning learning circuit and one fixed
action readout that acquire an association in one declared episode, answer a similar untrained
lure correctly, acquire a later association without indiscriminate rewriting, keep useful old
associations while learning new ones, show a predicted change under a targeted intervention, and
update their teaching signal through identified neural pathways, with no reset between
experiences.** One shot is one specified sensory and outcome episode, recorded whole. A difficult
candidate never gets a longer episode or a denser reinforcement. The convincing result is a named
candidate that improves old/new/lure behaviour, keeps appropriate adaptation, predicts a held-out
perturbation and names which earlier failure it repaired, with its state and compute visible. The
readout stays declared external until step 18 makes the choice in neurons downstream of the MBONs.

## Requirements every step carries

The [evidence conventions](research/methods/evidence.md) hold each in full. A row that cannot
meet one says so in its verdict.

- Every step reruns the scorecard at its model identity,
  `python -m learn2fly.validation.scorecard --model <identity> --bundle <label>`, 16 minutes at
  the reference and 46 at the native candidate. A step that lowers a row names the row and the reason. No step reads the
  withheld set.
- Interventions are operations on mechanisms. A comparison whose operation the model lacks is
  `learning.UNSUPPORTED`, tallied apart and never a number a wrong mechanism can pass.
- Protocols declare their geometries and print what they delivered (`persistence.delivered`). A
  reduced protocol is named as one and lists its unmatched axes.
- Preparations keep their frames: one family's row, a declared arm, a pin conditional on the
  unknown it was solved with, a labelled cross-species unitary, no two studies in one KC frame.
  Each preparation also declares its state from the source's methods: feeding, hydration,
  deprivation and retinal food.
- An operating point is a set point solved on stimuli the experiment never uses and frozen
  during it. A pin fitted to one figure names the figure and what moved when a set point replaced it.
- Parameters are inferred jointly under measurement uncertainty. A pin is a prior conditional on
  its unknowns, not an immutable constant. An ensemble's disagreement on withheld perturbations
  is its uncertainty, and optimizer restarts are not.
- A commanded input names what it cannot express. A forced tonic raster cannot dip, so an absent
  negative response under it is unsupported, not absent.
- A readout, controller or state switch outside the model, such as a decoder,
  `benchmark.learned`'s normal-CDF choice, a hand-written motor map, a position servo or a toggled
  state preset, is declared external and passes no behavioural row.
- Each transmission or unit class enters on its own discriminating experiment and adoption gate.
- The closed loop converges as a loop: `python -m learn2fly.learning.teaching --blocks launch` after any change inside it,
  every launch quantity at one bound against the host at one delay block, `learning.FINE_MS`.
- An intervention names its pathway. A cell's release block removes every output it has, so a
  feedback read cuts the pathway (`Connectome.cut`) beside the block, from one state on one raster.
- Retention has four axes, reported apart. At 0.98778 per read, four reads keep 95% of a
  contrast and ninety-six 31%, so "40 min" says nothing without the reads.
- Weak activity is a population, not a rate.
- Three budgets and a declared capacity. One discrimination criterion at matched acquisition
  ranks stores, never retained amplitude.
- A diagnostic decoder locates information and supplies none to the learner. A sensitivity
  table names each row's quantity and ranks nothing.
- Probes share their inputs, `Session.run(key=...)`, and a snapshot probe is not a retrieval.
- Every headline result is archived beside its manifest, `python -m learn2fly.core.model_identity --bundle`.
- No oracle reaches the plasticity implementation, and offline parameter inference is never the
  fly's online learning.

## Numbered work

Steps 1 to 12, step 0, 12R, 13A, 19A, 9R, 14, 20, 14R and 23 are in [history.md](history.md), and
[status](research/validation/status.md) holds the model they leave. Step 20 adopted DPM's GABA
override and left the other replacements as candidates, and the bounded circuit's resting context
does not transfer unchanged to the whole brain ([operating points](research/mushroom-body/operating-points.md)).
The GPU work runs beside the numbered steps under [the resident plan](docs/plans/2026-09-18-gpu-resident.md)
and [part B](docs/plans/2026-09-18-part-b.md), its rows in [benchmarks](benchmarks.md). "Re-evaluate"
means the roadmap changes before the next step starts, with the reason recorded in the step's
topic document.

### 24. The functional floor. Reconstruction track

On the 99 mapped types of Shiu's feeding screen, the reference reads 0.538 balanced accuracy,
with MN9 silent under 12 of 13 behavioural positives. Shiu's own predictions read 0.829. Grooming
and Ir94e sit at 0.500 ([held-out](research/validation/heldout.md)). At earlier versions the
[taste path](research/validation/taste-path.md) found the mechanism class: the gain that carries
the canonical sugar relays ignites a mushroom-body and central-complex state, and the inhibition
fitted against ignition silences the relays.

The two models differ in graph, sex, CNS territory, mapping, dynamics and protocol, so compare
matched arms rather than bisect:
- Shiu's code on his graph, reproducing Supp Table 3.
- His recipe on MaleCNS, in his code and in this kernel.
- The reference on MaleCNS.
- The reference on his graph, where the family tables map.

Match activated populations, laterality, duration, signs and boundary, and tune no arm until it
scores. Read conductances and voltages along each silent positive's pathway to MN9, since twelve
silent outputs may share one bottleneck. Add the reference's features to the Shiu arm one at a
time, then in the combinations the single steps implicate.

The first suspect is the resistance rule, `R = R_X_N / in_synapses` for every family without a
recording ([state and integration](docs/simulation/state-and-integration.md)). Under it one
activated type barely moves a cell with thousands of inputs. A size rule at power 0.4 ended the
taste path's sugar signal at hop 2, downstream of the relays, and Shiu's model has no such rule.
The kernel has no spike-frequency adaptation, and neither has Shiu's. Adaptation and per-cell
set points brain-wide, step 20's KC method, are repair candidates that may widen the window
between silence and ignition once the cause is attributed. They do not explain the regression,
and each enters on its own gate. Score the 86 negatives, spontaneous activity and post-stimulus
return beside the positives, so excitability cannot pass by making everything fire. Declare each assay's preparation from Shiu's methods. The screen's flies sat
48 h on retinal food with no stated deprivation, and the Ir94e rows are water-satiated.
**Complete when** the regression is attributed to graph, mapping, boundary or named dynamics
features, and one model identity reads at or above Shiu's predictions on the screen and its
other assays without losing a gate, propagation or pharmacology row the reference held. Rows:
every `heldout.*` at or above Shiu's model on MaleCNS on fresh seeds, every `gate.*`, `loom.*`, `prop.*` and
`pharm.picrotoxin` row the reference holds kept, and the gate's Shiu column scored by the arms.

State, 2026-11-03 ([matched arms](research/validation/matched-arms.md)). The attribution is complete:
graph and mapping cost 0.082, the protocol returns 0.071, the kernel against his code costs 0.12,
and the 20 mV threshold the reference needs against ignition silences the relays. The gate's Shiu
column is scored. No repair identity exists yet. Threshold, size power, inhibitory strength and
adaptation each fail to open a window between silence and ignition, alone and crossed, and
ignition under sugar starts in the SEZ premotor network the positives need. Shiu's own model on
MaleCNS reads 0.818 on the screen and 0.417 on required, under his published column. That matched
arm is the criterion (decided 2026-11-04, [contract](research/validation/contract.md#verdicts)).
The reference on his graph is not run. The repair proceeds through [the solver](research/validation/solver.md) and the
ranked [candidate mechanisms](research/validation/mechanisms.md), tonic gating first.

State, 2026-11-04 ([the GNG117 pair](research/validation/feeding-pair.md#where-step-24-stands)).
The latch-free feeding identity with GNG117 drive +0.125 mV (`solver.feeding_pair`) met the
readiness rule and failed its one confirmation read on seeds 200 to 217:
- `bitter_margin` misses on one seed by 0.45 Hz;
- `heldout.required` reads 0.407 against 0.417, from one false Phantom call.

Every other step-24 row held. `heldout.required` ties Shiu's MaleCNS score with different calls,
so one extra wrong call fails it. Readiness now includes the full required panel per seed on every
development block, and attempt 2's seeds are reserved ([contract](research/validation/contract.md#verdicts)).
- **The required circuit:** the SEZ cholinergic depression attenuates G2N-1's excitation at two
  stages ([required circuit](research/validation/feeding-required.md)).
- **The output-stage candidate:** `feeding-out` makes Clavicle robust and widens bitter's tails. At
  GNG117 drive 0 bitter and Clavicle hold on all 90 development seeds. It still fails three Ir94e
  seed-rows by one spike, from a broad loss of weak-sugar response
  ([SEZ depression](research/validation/feeding-depression.md)).
- **Still open:** no identity has reached attempt 2's readiness.

State, 2026-11-04, later ([joint model](research/validation/joint-model.md)). Matthew redirected step
24: hard criteria are observed values, the rest is bounded for plausibility, and the missing
mechanisms are built first and then fitted all at once.
- **What the first joint read showed:** five Fig 4 types leave MN9 silent when activated, where
  flies extend on 76 to 100%. Rattle's and Usnea's silencing changes nothing. Shiu's model on MaleCNS
  gets the same silencing backwards.
- **Built:** neuromodulation scoped to the feeding territory, GABA-B and peptide action at the sweet
  terminals, an endpoint-aware extension readout, bristle contact, flies as a population (dose
  ladders, individual and line expression, a Weibull readout with guess and lapse), and resting
  drive on the extension pools' inhibitors.
- **joint-2** reached 38% of the explainable deviance; the population, its readout bounded by
  measurement after Astra's review, 69% on joint-3's best. Its relays stay off under sugar, Phantom's
  route is silent at rest, and silencing is the fit's least wanted effect.
- **joint-4a, stopped at 61 trials:** its best gained through a 23% lapse, now bounded by 1 M
  sucrose's non-extension. In the model Phantom brakes the sugar relays through its fast and slow
  inhibition together, and Usnea, which flies need but which does not respond to sugar, fires
  under it ([joint model](research/validation/joint-model.md#results)). The sugar stimulus drives
  29 LB3 cells that call water by fingerprint, and water cells feed Usnea, Phantom and Fudog.
  The development relays' calcium enters the likelihood; Usnea's sugar null is confident and the
  model ranks it first. **Running:** joint-5, five receptor arms from one start under one objective
  ([receptor boundary](research/validation/receptor-boundary.md)); readout arms follow.
- **Open:** Rattle's necessity, the contact factorial, Fudog's burst.

### After 24, concurrently

Steps 25 to 27 and the mushroom-body track run beside one another. Each keeps its own gate, and
none adopts a change that lowers a row step 24 restored.

#### 25. Identification at scale, piloted. Reconstruction track

Steps 1 to 14R pinned about ten cell types figure by figure, and MaleCNS has about 11.7k. Pilot
joint inference under measurement uncertainty on one bounded circuit before scaling it:
- Family parameters are shared, and type deviations are released only where evidence supports
  them. Flyvis reduces 45,669 neurons to 734 free parameters this way, and its ensemble still
  disagrees.
- Observation models are explicit for calcium, spikes, recording holds and behaviour.
- Physiological and behavioural constraints are fitted jointly. Requirements that must hold are
  enforced apart rather than traded in one weighted loss.
- Ensembles are scored by their disagreement on withheld perturbations.
- A mapping-confidence record covers specimens, sexes, preparations and type taxonomies.

The pilot circuit is step 24's feeding pathway, under Shiu 2024's and Shiu, Sterne 2022's imaging
and silencing. Steps 1 to 14R's mushroom-body pins are its recovery check: inference that misses
a pin its data identify, or narrows one they do not, fails. Fit gradient-free on the production
kernel's batched runs, by ensemble Kalman inversion or CMA-ES, so no fit has to transfer. A
differentiable twin may supply starting points. Its surrogate gradient smooths the hard threshold
and leaks through silent relays, so a fit made on it counts only once it holds in the production
kernel within the pilot's bounds ([inference](research/methods/inference.md)). **Complete when** the pilot's ensemble predicts
withheld perturbations in the production kernel, its parameter uncertainty is reported, and the
contract names the next circuit to scale to. Rows: the pilot's withheld-perturbation rows enter
the contract, and none of 24's is lowered.

#### 26. Transmission classes, each on its own experiment. Reconstruction track

The graded optic-lobe model and the PN cable are probes outside the kernel
([architecture](architecture.md#boundaries)). The model has no electrical synapse, although the
giant fibre's escape outputs include electrical transmission
([embodiment](research/methods/embodiment.md)). Bring graded transmission into the kernel as a
unit class where the declared observations include graded responses and release. Test it first
on the optic-lobe motion pathway, against flyvis's ensemble, the recordings it matched and
Currier and Clandinin 2025's 91 types. Add electrical coupling on supported routes only, the
giant fibre's first, with uncertain strengths and an intervention that separates it from
chemical transmission. **Complete when** each class is adopted or rejected on its own
discriminating experiment and the scorecard is rerun. Rows: `vision.motion` and
`escape.electrical` scored, every `loom.*` kept.

#### 27. The brain-body interface. Both tracks

MaleCNS carries the VNC: 13,151 intrinsic, 6,365 sensory and 708 motor neurons. Descending
neurons can therefore reach motor neurons without a hand-written VNC. That chain is the
destination, not yet an interface. Specify and validate four things, each with its source
([embodiment](research/methods/embodiment.md)):
- motor-neuron recruitment;
- the map onto actuators: motor-neuron activity sets force through a muscle model, recruited
  in Azevedo 2020's size order. NeuroMechFly v2 drives 42 leg joints by position, and a
  position servo is an external controller;
- sensory encoding back into the VNC;
- delays, and the brain-body sync interval behaviour tolerates. A 2 ms launch spends 0.10 ms in
  the kernel and 0.60 ms on the host ([benchmarks](benchmarks.md)). If the tolerance is shorter
  than a launch, a resident session that streams body input and output joins the GPU work.

Start with replay. Dallmann 2025's proprioceptor activity across movement states constrains
input and presynaptic inhibition, and the model predicts a withheld state. The proboscis's
actuation and contact feedback, which step 28 needs, enter as a minimal environment. Review the
welfare policy before the first embodied run. **Complete when** each transmitted variable is
declared with its source and delay, motor neurons drive force rather than position, the replay predicts a withheld movement state, delay
sensitivity is measured, and controller-only and neural-ablation controls are defined. Rows:
`motor.force` and `motor.replay` scored.

#### The mushroom-body track: 16A, 22, then 21. Learning track

The context these steps start from:
- 9R left `plasticity.RULE` in place ([persistence candidates](research/learning/persistence-candidates.md)).
- The odour rows run at `kenyon.FRAME`, whose hub cells step 20 measured
  ([operating points](research/mushroom-body/operating-points.md)).
- The KC-to-MBON level is 13A's `loop.LEVEL` at the rule's silent start and
  `benchmark.REST_LEVEL` under `TONIC` at its rest ([the benchmark](research/learning/benchmark.md)).
- 14R measured the omission signal as the feedback's reach times the 5% of MBON05's response one
  pairing removes. The gamma-4 route's sign is the conflicting measurement, Cohn 2015 Fig 3D
  against MaleCNS's glutamate call. A prediction-error teacher there needs the excitatory sign,
  step 22's write depth, and either a pathway several times the anatomy's count or MBON05 at
  Hafez's excitability ([feedback](research/learning/feedback.md)).

A candidate is scored on 19A's stream by its own arm and frozen-plasticity twin, against M0
rerun on the same engine, with 19A's bundle kept as the host path's history. 22 runs before 21 because the write's depth is also the teacher's.

##### 16A. Information against expression, the 19A revision

Step 20's same-state reward-minus-zero-light control writes MBON05 and raises A's readout, but
raises the lure more. Preserve that causal contrast beside live-minus-frozen drift. Near-zero
acquisition makes the native sparing ratios unsuitable retention evidence. The excess lure
suppression is already visible in raw MBON05 spike counts; its charge contrast is unresolved.

Run repeated independent trials before and after A and B, read at the PNs, the KCs, the
terminals and every MBON. A supervised decoder outside the model locates where cue information
is lost and supplies nothing to the learner. Include counterbalanced cue identities, overlap
strata and orders, reward and no-reward contingencies in the load, and a two-choice
discrimination beside the absolute lure score. Measured fly behaviour sets the biological
bounds, since flies generalise by similarity and choose by what is offered. **Complete when**
the next limitation is named as sensory evidence, writing or expression, biological
generalisation and engineering specificity have separate bounds, and a frozen evaluation set
exists before any candidate is selected. A sensory limitation goes to its pathway's repair
before more memory machinery is added. Rows: `learn.discrimination`, `learn.lure` and
`learn.novel_lures`, with the decoder's rows beside them off the card.

##### 22. The one-shot write and its causal induction

One pairing removes 80 to 90% of MBON-gamma1pedc's odour response (Hige 2015). That is a
gamma1pedc response, not a gamma-4 efficacy. A 19A episode removes about 10% of gamma-4's cued
strength. Keep charge, spikes and efficacy apart. Fit Hige's in-vivo LTD on gamma1pedc beside
Handler's explant pins as two preparation contracts, and carry it to gamma-4 only as a stated
assumption. Give each episode an odour that spans its reinforcement, since three of
`benchmark.GEOMETRY`'s four bursts land after the 500 ms odour.

Compare M0 with one downstream coincidence candidate on Yamada 2024's panel: activity alone,
dopamine alone, forskolin alone, forskolin with KC activation, and PKA against CaMKII inhibition.
Reserve one intervention or timing regime before fitting. Pribbenow's nicotinic roles enter only
in their measured circuit. **Complete when** one pairing writes gamma1pedc within Hige's range,
with each acquisition reported beside its write. Baseline, first acquisition, read stability and
the reserved intervention must coexist. A candidate that predicts only the already selected
timing curves is retained as a failed result without its states. Rows: Hige's one-pairing
gamma1pedc write enters as `learn.gamma1pedc`, reported beside `learn.acquisition`.

##### 21. The compartment array and its identified update pathways

The memory system is about fifteen interacting compartments, and the benchmark writes two and
reads two. Build the array where the experiments demand it: a compartment, DAN type or pathway
enters when a scored row needs it. Label and make plastic every compartment that enters, dose it
from its DAN types, read its MBONs through Aso 2014b's valences, and keep feedback live.

Add the smallest experimentally supported pathways the update protocol needs:
- octopamine onto PAM cells through OAMB for the sweet reward (Burke 2012), with OA-VUMa2 among
  step 14's largest two-hop intermediates;
- the opponent pathway appetitive extinction needs (Felsenberg 2017);
- PPL1 dopamine on the APL during pairing (Zhou 2019).

By this step's end the outcome reaches the DANs through an identified route, with the light kept
as the declared entry until then. Huang 2024, gamma-1 feedback gating the alpha compartments'
learning, is the named comparison. 19C's compartment bank moves here. 14R's forks read any
MBON-to-DAN pathway from one state at four stages. The array carries its MBON-to-DAN gains as
declared sensitivities beside the anatomy, since gamma-4's pathway at its count teaches nothing a
read resolves. **Complete when** Aso and Rubin 2016's retention and capacity, Felsenberg 2018's
two traces and Ichinose 2015's window hold as development and held-out rows, and outcome,
learned-cue and omission responses predict the next write. A pathway perturbation must change
the measured behaviour as predicted, and 19A's sparing, reversal and extinction are reported on
the array. Rows: `learn.compartments` and `learn.outcome_route` scored, `learn.sparing`,
`learn.reversed` and `learn.extinction` read on the array.

### 28. The first closed loop, state-dependent feeding. Both tracks

Feeding needs one motor programme and no locomotion. Sugar at the labellum drives the GRNs, and
step 24's pathway drives MN9 and the proboscis. Contact and ingestion return sensory input, and
ingestion moves a satiety state that gates the next response. The state acts on neurons through
named modulatory routes: source cells, transmitter or peptide, receptor-bearing targets and the
parameter each moves. A modulatory spike reaches no membrane today (step 13A), and peptide release
is not in the connectome, so the routes take receptor atlases as priors with their uncertainty
explicit. Starved and fed states are declared from the sources' methods as starting conditions;
the loop's own ingestion moves the state between them, and a preset switched from outside passes
no row. No hand-authored controller identifies the stimulus. **Complete when**:
- the loop runs with step 25's transferred parameters in the production kernel;
- the state changes through the loop's own ingestion and acts through its named routes;
- the same cue gives state-dependent responses that match the sources;
- the behaviour depends on the modelled pathways under ablation;
- it survives timing and controller-only controls.

Rows: `feed.loop` and `state.satiety` scored, every `heldout.*` row 24 restored kept.

### 19B. Budgeted selection, then the recovery branch. Learning track

Select mechanisms at the three budgets, with equal-budget null fits and retained ensembles that
expose degeneracy and choose discriminating measurements. Step 6's odour-driven shuffle, share
1.00 real against 0.75 rewired on one seed, is where the wiring ensembles start. Infer constants
with step 25's method, every pin a prior conditional on its unknowns. PC-ALM stays a
credit-assignment comparator whose duals reset per inference, never a memory candidate.

Where 16A and 22 leave a storage or access defect, compare four options at equal information
budgets: no added store, local protection, local content, and a justified circuit interaction.
Recovery needs the relevant context and the reminder-stage intervention. MBON-alpha2sc is
behaviourally neutral, so it joins no valence sum. **Complete when** gains survive new physiology
and task conditions within a declared budget, each claimed advance has its own comparator, and
limits are recorded rather than a numerical optimum called a fly. Rows: every `learn.*` at
the three budgets.

### Expansion: 13B and 15 to 19C

Each step adds a contract row and keeps every earlier one. Whole-brain execution is integration
evidence, not a substitute for a circuit's physiological tests.

- 13B, reconstruction returns. Step 20's native candidate loses propagation accuracy and
  correlation and censors every recorded drug pair. Keep its boundary and pharmacology
  assumptions explicit beside the reference; the
  [combined scorecard](research/validation/status.md#latest-scorecard) owns the
  return columns. Work through central-complex resting activity, then LgAG1, WG4, FR1 and the
  other unresolved loops, on receptor atlases as priors with uncertain routes kept explicit. A
  stated zero is an exclusion assumption. PN measurement, glomerulus-specific ORN transmission,
  the antennal lobe's transformations and local APL physiology each keep their own return gate
  from steps 10 to 12R. MBON-alpha2sc's routes beyond two synapses belong here, as does MBON05's
  input resistance. **Complete when** one model identity accompanies the complete physiology
  scorecard, including required-silencing failures, picrotoxin, nulls and the circuits used for
  learning, with step 24's floor held. Rows: the native identity's `gate.*`, `prop.*` and
  `pharm.picrotoxin`, and the circuit physiology rows each return gate adds.
- 15, the central complex: resting ring-neuron drive and heading dynamics, then ring-to-E-PG
  mapping plasticity in a minimal closed loop against Fisher's and Kim's protocols and Plitt
  2025's octopaminergic pairing. The acceptance criteria separate map plasticity, heading
  dynamics and seconds-scale working memory. One rule class across circuits is a hypothesis, and
  a constrained difference is a finding. Rows: `cx.heading`.
- 16, sensory encoding beyond 16A: odour history, and a context input that reaches
  PPL1-alpha'2alpha2, which Yang's recovery needs and the reduced context odour does not supply.
  Then vision computed forward through step 26's graded optic lobe, replacing
  `encoders.rates`' deconvolved loom. **Complete when** new stimulus conditions predict
  intermediate neural activity without output-specific encoder refitting. Rows:
  `learn.yang` and `vision.forward`.
- 17, locomotion: walking and steering through step 27's interface, with the descending outputs
  identified by perturbation rather than hand-picked. FlyGym or flybody enter with stated timing.
  **Complete when** the selected behaviour depends on the modelled pathways and survives timing
  and controller-only controls. Rows: `walk.steer`.
- 18, the task suite. First, one odour-guided action with old/new/lure discrimination and causal
  ablations, the choice made by neurons downstream of the MBONs. Then escape, walking,
  phototaxis, odour approach and grooming as distinct transfer tests, never pooled into one
  score. **Complete when** each task has explicit inputs, outputs, acceptance bounds, model
  identity and causal controls. Rows: `learn.choice` and `behaviour.tasks`.
- 19C, breadth: learning under changing sensory representations and relevant contexts, apart
  from fixed-code storage, and transfer to another circuit under its own physiological
  constraints. No universal rule is required.

### 29. One continuous individual. Both tracks

The contract's evaluation. One model identity runs as one individual through step 23's withheld
set: tasks in sequence, transitions between declared states that the model's own inputs produce,
never a switched preset, learning carried across tasks, and
withheld interventions, with no reset between them. **Complete when** every withheld row is
passed, failed with its cause named, or unsupported with the missing operation named, and the
result is archived beside its manifest. Rows: every row, `state.transition` and the
withheld set's members.

## What is not added yet

- No general molecular simulator, universal channel library or whole-brain replay.
- No brain region added for elaboration's sake.
- No brain-wide electrical prior drawn from adjacency or proximity.
- No per-type free parameter outside step 25's hierarchy, and no differentiable twin before
  step 25's transfer.
- No further slow variable per synapse before the code's addresses are private.
- No hand-written controller: the body enters through step 27's validated interface.

Each added state or route names the observation it explains, the intervention it predicts and
the simpler alternative it defeats. Replay is not the first repair: a proposed neural replay is
evaluated with its storage, compute and sensory isolation explicit, never granted as an external
buffer.
