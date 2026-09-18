# Learning experiment contract and implementation state

Reference for proposed learning experiments and their prerequisites.
The numbered roadmap remains the execution order. This document preserves the design and its corrections.
The continual-learning baseline is recorded in [the benchmark](benchmark.md); no candidate has passed it.
[Mechanisms](mechanisms.md) gives the biological observations. [Representation](representation.md) gives the controls and limits.
[Evidence standards](../methods/evidence.md) defines identity, preparation matching, and the common comparison rules.

## Design history and decisions

| Record | Proposed experiment | Retained content and correction |
|---|---|---|
| 2026-09-13 fly-or-fly-like handoff | Pull conditioning before embodiment and compare real with rewired anatomy | Controlled learning precedes a body. A shuffled model need not lose basic associative learning. |
| Step-8 reviews | Match KC operating point, APL recruitment, and inhibition before assigning learning failure | Representation reliability and local modulation remain prerequisites for odor transfer. |
| Step-9 reviews | Run learning alongside local physiology, then sequential experience and slower regulation | Whole-brain resting physiology does not block controlled KC/DAN experiments. |
| 10a design, 2026-09-14 | Build bounded circuit, persistent sessions, synapse positions, and APL compartments before a rule | Circuit, inputs, and sessions exist. No plastic state was added in 10a. |
| 2026-09-14 project review | Establish gamma-4 MBON baseline and local reinforcement before plasticity | KC/APL agreement alone does not constrain the output being modified. |
| Current step 5 | Controlled MBON response, compartment dopamine, local timing rule, then odor transfer | Freeze circuit and rule separately. Reserve timing and receptor interventions. |
| Step 1, 2026-09-14 | Establish the circuit, its range, and both reinforcement modalities | Done and recorded in [circuit baseline](circuit-baseline.md). Charge is the primary readout; the spike range does not exist at any physiological pattern. |
| Fable review of 895fbe9 | Start step 5 immediately on loading-matched representation while 4 proceeds | Supported for controlled input. Odor transfer still reports overlap and observation limitations. |
| Review correction | Test write specificity before interpreting retention and measure a continuing stream | A two-memory result is an entry test, not a capacity demonstration. |
| Step 2, 2026-09-15 | Fit one local rule on Handler's rasters, measure it on the frozen circuit, transfer it to Hige's | Done and recorded in the [timing rule](timing-rule.md). The rule runs between launches on the spike record; the efficacy is the session's, never the graph's. |
| Two reviews, 2026-09-15 | Bound and localize the write, pin the resting point, close the teaching loop before the stream | Filed as roadmap steps 3 and 6. The cross-check is in the [timing rule](timing-rule.md#after-the-freeze-the-two-reviews-cross-checked). Retention with commanded reinforcement stays the entry and matches Aso and Rubin's optogenetic training. |
| Step 3, 2026-09-15 | Bound compartment strengths and measure tonic writing | [Bounded rule](bounded-rule.md): exact updates, a gain refit, explicit tonic rates, and start-dependent resting means. |
| Review after step 3, 2026-09-15 | Separate tonic from phasic dopamine before any retention read; run interference on the silent background meanwhile | [Tonic writing](tonic-writing.md): a read under tonic activity is a write, Hige recorded in vivo, the roadmap's learning steps reordered with branches. |
| Review after step 4, 2026-09-15 | Measure the contrast between matched histories before choosing a storage mechanism; audit the stimulation-to-measurement chain; bring teaching feedback forward | Filed as step 4's audit, step 7's benchmark and the minimal 8 and 14. [Review](../validation/research-review-2026-09-15-steps-3-4.md); the checks are in [tonic writing](tonic-writing.md#after-step-4-the-review-checked). |

## Circuit entry and baseline

[Circuit baseline](circuit-baseline.md) is the record: the frozen configuration and its
identity, the census, the range and efficacy tables, both reinforcement modalities, the APL
rows, and the limits. The summary below is the contract it satisfies.

The controlled experiment can proceed while PN physiology and representation remain unresolved.
It first requires a reproducible gamma-4 MBON response and adequate KC-to-MBON dynamic range.
The outputs are MBON05, MBON21, and MBON29, selected by synaptic partner rather than soma side.
The reinforcement cells are the 31 PAM08 and PAM07 cells with more synapses onto the pattern side.
A DAN-to-MBON anatomical pairing checks compartment identity, not the dose reaching each KC contact.
The existing MBON14 physiology row does not substitute for a recording target on these outputs.
MBON14 has recorded rest -56.7 +/- 2.0 mV, tau 16.06 +/- 2.3 ms, and resistance 926 MOhm, n=5, from Hafez 2023.
Its threshold remains a model default, as MBON05's, MBON21's, and MBON29's do.

The baseline contract includes controlled KC stimulation, explicit local DAN pulses, repeated response reliability, and an unpaired control.
Separate changes in KC activity, MBON excitability, short-term release, and persistent KC-to-MBON efficacy.
A measured baseline MBON response is necessary before interpreting a percentage suppression.
The circuit configuration freezes before learning experiments.
Naturalistic odor transfer occurs after the rule freezes and carries its representation limits beside the result.

No commanded KC pattern makes MBON05 spike, so excitatory charge is the frozen primary readout.
An APL shunt of 26.6 nS against 6.9 nS of mean excitation holds MBON05 below threshold.
Step 2 therefore transfers Hige's relative reductions, not his absolute currents.

## One-shot definition

The experiment records the following before the first pairing.

| Field | Required definition |
|---|---|
| Cue | KC pattern or odor, duration, intensity, population, and prior exposure |
| Reinforcement | DAN types, pulse count, pulse duration, interval, and rate or optical-drive assumptions |
| Timing | Cue-to-reinforcement convention and all tested delays |
| Experience afterward | Rest, intervening cues, rewards, reminder probes, and any consolidation or replay |
| Readout | MBON current, spikes, or behavior, with the window and baseline |
| State | All persistent variables permitted across experiences |
| Repetitions | One pairing means the declared event, not a training session with hidden repeated pulses |

Appetitive conditioning is the initial controlled experiment.
Aversive Hige and Yang protocols retain their own compartment and stimulus identities.
An appetitive analogue is a new prediction, not a replication of aversive evidence.

## Causal timing experiment

Handler's intervals were split into development and withheld sets before `build_handler.py`
ran; the split, the digitized numbers, the fit and every measured row are in the
[timing rule](timing-rule.md). The digitizer reads Fig 2B, 2E, 5C, 5D, 5E, 6B, 6D and 6E to
6G into `data/handler-2019/handler.parquet` with overlays. Hige 2015 is PMC4674068, its
supplement fetched beside it (`research/data/acquisition.md`).

The candidate rule operates online on local activity and local reinforcement history.
Neither a trial label nor the sign of a supplied inter-stimulus interval enters the update.
Receptor perturbations remove their modeled branch without retuning the rest.
The reserved tests include held-out timing, DopR1 and DopR2 effects, and cAMP or ER-calcium intermediates.
Hige transfer compares MBON charge and spikes and does not require postsynaptic MBON spikes for LTD.
The gamma-1pedc and alpha2sc induction difference is a separate compartment test.
A new condition after freezing is the confirmatory test. Data that select a mechanism are development data.

## Specificity before retention

The comparison is no mAChR-B modulation, constant modulation, and voltage-dependent modulation.
Match coding and initial acquisition when asking which mechanism protects other associations.
Report the natural, unmatched effect as well, because matching is an experimental control rather than native physiology.
If inactive cells have zero eligibility by construction, demonstrate an appropriate weak/basal signal before interpreting the receptor ablation.
Measure the location and size of synaptic updates beside trained and untrained cue responses.
Distinguish poor retrieval from absent storage and inaccurate biochemical modification from representation overlap.

## Sequential experience and capacity

The entry protocol learns A then B, tests both, reverses A, and checks that B remains.
Vary code overlap and interval, preserving identical snapshots for comparison.
Report acquisition, retention, generalization, reversal, spontaneous forgetting, and recovery separately.
A changed acquisition magnitude must not be mislabeled as changed retention.

Interference and selective-writing reads run on the silent background, where the rule holds.
Retention reads run at `learning.TONIC` on candidate b, where a read at rest is inert; the retention quantity is the contrast between matched histories, because the affine update can hold a rest while contracting a learned difference ([tonic writing](tonic-writing.md#after-step-4-the-review-checked)).
The [bounded-rule record](bounded-rule.md) measures the continuous writing and relaxation.
A continuing stream then increases the number of associations at fixed state budget and fixed learning parameters.
The reported curve includes new-cue acquisition and old-cue performance versus subsequent learning load.
No stimulus or task labels, optimizer state, cached examples, replay buffer, or extra slow variables are excluded from the budget.
The six seeds are stimulus replicates. Additional wiring realizations answer a different uncertainty question.
Finite capacity and appropriate selective forgetting are permitted biological outcomes.

| Control | Question | Matched quantity |
|---|---|---|
| Dense code, APL off | Does sparsity reduce interference? | Initial acquisition and downstream drive, with density and overlap reported separately |
| Density or overlap manipulation | Which representation property carries the effect? | Other population statistics where possible |
| PN-to-KC shuffle | Does individual wiring matter? | Sparse expansion and appropriate strengths |
| Dopamine compartment mismatch | Does reinforcement locality matter? | Teaching access and initial acquisition where feasible |
| Sparse associative comparator | Does the mechanism add explanatory or algorithmic value? | Representation, plastic-state budget, training exposure, and evaluation |
| Receptor intervention | Does selective writing protect unrelated cues? | Coding and initial acquisition |
| No later learning | Is loss time-dependent or caused by new writes? | Time, baseline state, and probe history |

An ablation need not fail retention by definition.
If it prevents acquisition, it has not isolated retention.
A shuffle preserving sparse expansion tests wiring, not the necessity of sparsity.

## The continual-learning benchmark

Counterfactual weight differences show what a write left behind. They do not show that one
behaving system retrieves the right association without those counterfactuals, and a
comparator's signal can rise after later training. The benchmark is behavioural, at a declared
capacity, and runs on the frozen rule as the roadmap's 19A before any mechanism is selected. It
reports each of these apart:

| Measure | Read |
|---|---|
| Old cues, new cues, novel lures | The response to each, and the false-association rate on lures |
| Different outcomes and contingencies | Two reinforcers, and a cue whose outcome changes |
| Reversal and context change | The response after reversal, and after a context shift |
| Sensory variability | Acquisition and retrieval when the cue varies in concentration and trial |
| Acquisition, retrieval errors, forgetting | Each its own column, never a combined score |

The target at the declared capacity is a favourable acquisition, retention and interference
trade-off, not zero forgetting. [The benchmark](benchmark.md) holds the schedule, the readout,
the declared criteria and the frozen rule's baseline. Representation drift is its own criterion,
tested apart from fixed-code storage: a protected weight at a moved address is not a memory.

## Three accounts

`interference.budget` reports the first two, and every report's wall time is the third. The
information account counts what can carry learned information: the labelled strengths, and
among them the drivers, pairs of KC row and compartment that take distinct updates
(`interference.drivers`). The memory account, `Rule.nbytes`, counts every byte a backend
carries per replicate. The compute account is the wall. A comparator is sized on the same
definitions. [The cascade](cascade.md) at the rule's allocated state holds 14 variables per
unit and at its independent adaptive state one, which is the difference between an allocation
match and a match of usable memory. The arrays differ by role:

| Array | Role | Carries learned information across experiences |
|---|---|---|
| `w` | efficacy per pair and compartment | yes, the drivers among the labelled strengths |
| `k`, `tk` | the KC calcium trace and its stamp | no, a trace of seconds |
| `dop`, `g`, `ip3` | dopamine and the cascade per pair and compartment | no, traces of seconds |
| `camp`, `er` | observables | no |
| `alpha`, `beta`, `ts`, `coin` | the affine map since `apply`, bookkeeping | no |
| `factors` | the kernel's read of `w` | no, derived |

## Reminder and persistence branches

A read or reminder can itself change memory.
Diagnostic probes run from matched snapshots on separate branches.
The main learning stream does not repeatedly receive recovery reminders after every forgetting measurement.
Yang-style recovery requires the paired cue, specified context inputs, and the relevant recovery pathway.
A recovery protocol declares its training, reminder and test geometries (`persistence.Recovery`), and its
block prints what the event list delivered. Until the context input and the PPL1-alpha'2alpha2 route exist,
the row is a reduced diagnostic and its comparison with Yang's recovery is unsupported ([persistence](persistence.md)).
Mock-trained, wrong-context, wrong-odor, and no-reminder branches distinguish recovery from new learning.

Candidate memory models include one decaying weight, interacting fast/slow synaptic states, and circuit-distributed silent storage.
A timed perturbation should distinguish transfer between readouts from parallel initial encoding.
NO, tonic DAN activity, postsynaptic receptor interventions, protein-synthesis effects, and thyrostimulin are discriminating extensions.
The model maps each intervention to a causal state or operation before interpreting agreement.
Arbitrary constants named after molecules do not constitute those mappings.

## Session implementation and continuation

`Session(c,p,seeds)` runs replicate brains in lockstep with `run(ms,stimuli,probe,launch_ms)`, `snapshot()`, and `restore()`.
It draws one raster per experience from `experience_seed` and slices that raster across launches.
Delayed events, resources, voltage, conductances, and elapsed kernel time persist.
The CPU state and GPU batch state retain `pending,pending_b,pending_s` until a true delay-block end.
Earlier CPU launches lost slow inputs, and CUDA partial launches applied them early.
A temporary two-neuron review probe read final gs 0.0977751 nS unsplit and zero split before the repair.
The bug did not explain the already reported independent odor trials.

The original session checks compare an unsplit experience with split launches and the first session launch with `lif.run`.
A GPU continuation test splits at 6,137 steps, intentionally off a delay-block boundary.
Spike times derive from one integer-step product, avoiding roundoff from repeated floating offsets.
Snapshot tests include the pending arrays and ring, not only spikes or voltage.
These continuation properties are prerequisites, not evidence that a learning rule works.
The rule's factor is handed to a launch and the rule applied after it, so expression lags induction by one launch length.
Endogenous teaching inside a launch needs a launch-length comparison read on currents, spikes and efficacy together.

Proposed plastic state belongs to the session as KC-to-MBON weight copies and the selected local traces.
It must not mutate the reference anatomy or leak calibration.
The 10a design noted that `gpu._upload` caches by array identity.
Future in-place plastic writes therefore require correct re-upload or explicit device-state ownership.
That future mutation path was noted in the design, not implemented by 10a.
Compartment dopamine comes from the relevant DAN types, with an explicit local filtering/dose model.
A per-launch mean rate must not discard the timing being tested.
The pooled `lif.m`, with `TAU_MOD=1000` ms and no reader, is not that compartment signal.
MaleCNS labels DPM dopamine in the original census. The design notes DPM serotonin/GABA cotransmission.
DPM must not be silently pooled into the dopamine teaching signal.

## Transfer and later scale

Central-complex learning is a distinct transfer hypothesis.
The roadmap names ring-neuron-to-E-PG plasticity, Fisher 2019, Kim 2019, and Fisher 2022's two-factor rule.
Its specified task is a new map during 12 to 20 min of closed-loop experience in a minimal environment.
The recorded resting ring-neuron drive is a prerequisite. Exact source protocols must be fetched before implementation.
One common rule class across mushroom body and central complex is a hypothesis.
Plitt 2025 gives its direct test. Octopaminergic EL neurons feed the postsynaptic heading back onto the presynaptic ER visual terminals,
and pairing their activation with a cue drives plasticity while the heading cells are silenced: the same presynaptic chemistry with the postsynaptic signal in the modulator.
[Plitt 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12724720/)
A circuit-specific difference is a finding, not automatic failure.

Whole-mushroom-body learning follows the local mechanism and persistence tests.
A body enters for a specified feedback or control question, not as a prerequisite for open-loop conditioning.
Slower homeostasis is tested after acquisition, for accommodation of input drift without erasing old associations.
A fixed one-second baseline is rechecked for stationarity when new slow states enter.
Recording caps and integration limits stay separate from biological forgetting.
