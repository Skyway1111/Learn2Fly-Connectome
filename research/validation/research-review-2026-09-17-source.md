# Learn2Fly: mechanistic review and revised path to continual learning

**Review date:** September 17, 2026  
**Repository:** `Skyway1111/Learn2Fly`  
**Reviewed revision:** `85ce80cbdab6fb1553151f5e83e28bfd1d84e358` (`master` at inspection)  
**Deliverable:** Scientific and software review; recommendations, not an implemented patch.

## Executive decision

**Continue the project, but change the execution order.** The remaining roadmap contains most of the right scientific questions. Its biggest weakness is not an obvious missing brain region or an overlooked magic molecule. It is that the experimental machinery can continue expanding while the smallest complete learning mechanism remains unresolved.

My recommended next milestone is:

> A preparation-consistent, odor-driven mushroom-body circuit that acquires an association in one defined episode, distinguishes it from similar untrained odors, retains useful old associations while learning new ones, and updates its teaching signals through identified neural pathways—without resetting memory between experiences.

This is a narrower and more informative goal than finishing every remaining subsystem before measuring learning. It is also a stronger result than a change in KC-to-MBON efficacy under commanded spikes.

The immediate work should combine **the step-12 KC operating-frame correction, a reopened step-9 mechanism repair, the narrow sign/gain experiments already called for in step 14, and the behavioral benchmark already described in step 19.** Keep broader projection-neuron, central-complex, vision, and embodiment work as a parallel reconstruction track. These recommendations mostly promote and sharpen good ideas already in `to-do.md`; they do not imply that the roadmap overlooked all of them. [R1]

My leading mechanistic hypothesis is that the project needs a combination of **selective biochemical eligibility, genuinely causal induction, information storage distinguishable from current expression, and context-appropriate teaching/retrieval**. I do not think the evidence identifies one particular slow synaptic variable as the answer. A local persistent state, a separate memory-bearing circuit, or both remain live possibilities.

Two concrete assay problems should be corrected before selecting a replacement mechanism:

* `persistence.postsynaptic_block` compares a **dopamine-only** model condition with a biological **acetylcholine-plus-dopamine** condition. A nonzero dopamine-only write can satisfy its current criterion for the wrong reason.
* `persistence.history` hardcodes `learning.RECORD`, whose cue is **1,000 ms**, including in the recovery experiment described as using **one-minute** reminders. That experiment is a reduced diagnostic, not a matched reproduction of the cited recovery protocol. [R5, R6]

These findings do not invalidate the whole project. They matter because an incorrect acceptance test can select an incorrect mechanism even when every numerical calculation is correct.

### Scope and evidence labels

I inspected the roadmap, the architecture and validation records, the critical plasticity/session execution path, the persistence/interference/bank experiments, the step-12 manifest, and the repository's mechanistic literature records. I cross-checked the most consequential biological interpretations against primary papers, including 2026 work.

**I did not independently rerun the whole-brain simulator or its test suite.** Container network access did not permit cloning. The GitHub connection did permit source inspection. The step-12 manifest was readable, but its named raw log `data/lobe-step12.log` returned 404 at the reviewed revision; `/data/` is ignored by Git. Consequently, numerical simulation outcomes below are **repository-reported**, not independently reproduced. This does not establish whether the raw artifacts exist elsewhere. I independently executed only the small algebra checks described in Appendix A. [R10, R11]

Throughout this report:

**Recorded result** means a repository result. **Code finding** means a directly inspected implementation property. **Measured biology** means a finding in a cited primary publication. **Inference** means my interpretation. **Proposed experiment/model** means a recommendation, not an established biological mechanism.

---

## 1. What has actually been accomplished?

### 1.1 Steps 1–12 are completed investigations, not twelve validated components

I agree with marking the investigations complete, provided the status system makes that meaning unmistakable. Several steps have successfully rejected a model form or exposed an incompatible measurement frame rather than produced a component ready for adoption. Those are useful scientific results.

I would record four independent fields for each step:

| Field | Meaning |
|---|---|
| Investigation executed | The specified experiment or scan was actually run. |
| Biological criterion met | The selected model satisfies the declared experimental constraints. |
| Integrated into reference model | The component is present in a named, reproducible configuration. |
| Transfer demonstrated | The result survives a condition not used to choose it. |

A checkbox should not silently stand for all four. Where a step's heading says “complete when” but its recorded outcome still misses that condition, label it **investigation complete; criterion unmet; not adopted**. Preserve the negative result rather than editing history into a success. [R1]

### 1.2 The strongest foundations

The architecture makes several important distinctions that should survive any refactor: anatomical contact counts are not the same thing as effective transmission; transmitter identity is not sufficient to determine every receptor-mediated sign; persistent synaptic efficacy is not short-term vesicle availability; and a stimulation command is not necessarily a physiological membrane trajectory. The session implementation carries state between experiences and supports controlled forks, snapshots, keyed input streams, and explicit handling of censored runs. [R2, R4]

The learning experiments also do more than plot attractive acquisition curves. They examine tonic writing, interference, matching of initial acquisition, specificity, receptor perturbations, and the difference between resting stability and retention of a learned deviation. `interference.budget` explicitly counts shared update drivers separately from labelled weights. These are good safeguards against misleading apparent capacity. [R7]

The weakness is therefore not a lack of skepticism. It is that several sound warnings remain documentation rather than enforced experimental interfaces.

### 1.3 Summary of steps 1–8

| Area | What I accept from the record | What it does not establish |
|---|---|---|
| Commanded local conditioning | The model can deliver controlled KC/DAN activity and measure local efficacy and MBON input charge. | Natural odor learning or a functioning behavioral output. |
| Timing rule and bounds | Bounded, causal-in-time updates are a substantial improvement over the original unbounded form. | Correct biochemical causation simply because branches carry receptor names. |
| Tonic dopamine | The project correctly discovered that a stable resting strength can coexist with contraction of learned differences. | Durable continual memory under realistic background statistics. |
| Interference and specificity | Overlap, off-target activity, and matching of acquisition were tested. | A general rejection of voltage-dependent muscarinic protection. |
| Compartment bank | The particular independent bank has not beaten its strongest relevant single-timescale control on the reported metric. | The uselessness of compartment specialization or coupled multiscale memory. |
| Teaching loop | Sign, gain, and the functional silence of the tested output pathway are explicit problems. | An autonomous teacher merely from anatomically present feedback. |

The reported 16-association retention of a weight/charge contrast is useful as a stress test. It is not yet a count of behaviorally retrievable memories. A retained contrast can be too small to classify reliably; a large contrast can generalize to the wrong odor. [R1, R7, R8]

## 2. My assessment of the recent results: steps 9–12

### Step 9: the most important result is a model-form limitation

The record shows that tuning gains, ceilings, and the existing kinetics does not reconcile the chosen acquisition, baseline, receptor, persistence, and specificity constraints. The receptor manipulations and state-sufficiency experiments are more informative here than another successful fit of the wild-type timing curve. [R1]

**I agree that the current reduction is inadequate for the claimed scope.** In particular, the implemented cAMP and ER-calcium observables do not drive efficacy changes. Potentiation is applied from the IP3-like state at a KC spike; the ER observable is updated afterward. The current model can therefore display a plausible messenger trace without making that messenger causally responsible for the learned change. [R2]

I would qualify three interpretations:

First, failure to reproduce an intervention may reflect a missing input operation, not necessarily a missing persistence mechanism. The postsynaptic assay is an example.

Second, convergence of the model's weights and short-lived rule states demonstrates loss of recoverable history **in that reduction under the tested drives**. It does not locate biological memory exclusively inside an individual synapse or exclude unmeasured network states.

Third, a wrong recovery prediction under a mismatched cue duration, compartment, context, and observation variable is not a quantitative replication failure in the strict sense. It remains a reason to test a better model, but its interpretation must be narrower. [R5]

### Step 10: valuable numerical work; unresolved physiological identification

The record reports a well-behaved passive/morphometric reduction and numerical convergence, while the proposed native spike-initiation description fails important firing constraints. Matching the somatic voltage fluctuations did not restore the observed spiking; the persistent-sodium candidate did not simultaneously match the waveform constraints. [R1]

**I agree with not adopting it as an identified mechanism.** Accurate integration of a proposed model and biological accuracy of that model are independent claims. A simulator can solve the wrong equations extremely well.

The next useful question is not “which extra channel makes it fire?” It is “which experiment distinguishes insufficient synaptic drive, excessive conductance, incorrect spike-initiation geometry, and a missing active conductance?” Baseline input resistance, subthreshold response shape, current-step latency, and the response to different starting voltages should constrain that distinction jointly.

### Step 11: the release model is not yet transferable

The important outcome is the failure of a shared release description to explain the selected glomeruli and the high-rate regime together. A form that fits one glomerulus but misses another is evidence against a universal parameterization, not automatically against the entire mechanistic family. Conversely, fitting a mean response while missing release variance or high-rate charge is not enough. [R1]

**I agree with retaining the bounded failure.** The receptor/dose work can still be useful independently, but it does not repair release or representation overlap by itself.

My main recommendation is to stop using an added neuronal current to compensate for an unresolved input/release error. Determine which part of the input model is identifiable from the existing measurements before expanding active membrane complexity.

### Step 12: both a warning and a shortcut

The reference-leak correction is scientifically important. A leak fitted while excessive drive is present can conceal a wrong operating point. The reported resting voltage, input resistance, PN firing, LN activity, and sustained odor transform still do not all hold in a single accepted configuration. The record's roughly threefold input-resistance discrepancy is a reason to examine conductance loading and release, not evidence identifying one missing ion channel. [R1]

The most immediately actionable result is the **KC recording-frame correction**. Mixing the held voltage from one preparation with a threshold definition from another had made the relevant gamma KCs effectively unreachable. Using the internally consistent Inada frame reportedly restores about **5.60% overall KC recruitment and 5.0% gamma recruitment**, with the tested odors reaching **1,323 and 994 gamma-4 contacts onto MBON05**. Their synapse-weighted overlap is about **0.6066**. [R1]

This changes the next experiment. There is now a specific, non-arbitrary entry condition to test odor-driven learning. It does **not** prove that the whole antennal lobe or MBON teacher is fixed. Nor does it mean the odor codes are sufficiently distinguishable: substantial recruitment and substantial overlap can coexist.

**I would perform the roadmap's stated `kenyon.py --held --circuit` and odor-retention follow-through before another broad lobe expansion.** Revalidate the output and feedback operating point under that exact configuration; do not combine a successful KC frame with the best MBON result from a different model identity. [R1]

### The integration problem

The validation record still describes important failures in the shared physiology scorecard. Historical successes from different code/graph/rule identities cannot be assembled rhetorically into a single validated fly. The step-12 bundle itself contains multiple rule identities, which is legitimate for a scan but is not one adopted model. [R3, R10]

Keep a named reference model even when it has known failures. Every proposed adoption should attach a complete scorecard and a regression explanation. “Attach the complete scorecard” must not become “all brain regions must pass before any learning hypothesis can be investigated.”

---

## 3. Concrete corrections before the next mechanism search

### 3.1 P0: the postsynaptic test currently rewards the wrong intervention

**Code finding.** In `persistence.postsynaptic_block`, the model conditions are dopamine alone, KC spikes alone, and the frozen KC/DAN pairing. The acceptance row reads the dopamine-alone change and tests `wrote != 0.0`. There is no exogenous acetylcholine operation in that experiment. [R5]

**Measured biology.** Pribbenow and colleagues paired focal acetylcholine with dopamine release while bypassing KC output; acetylcholine-only and dopamine-only conditions were controls. The experiment measures postsynaptic calcium plasticity in M6, not simply a dopamine-only efficacy change in a gamma1pedc toy. [P3]

**Consequence.** A model with indiscriminate dopamine-only writing could improve this test while becoming less biologically plausible. The failure of the present rule correctly flags missing experimental expressibility, but the numeric pass condition is unsuitable for model selection.

**Change.** Add an independent local acetylcholine input and distinguish:

| Operation | Required distinction |
|---|---|
| Stop KC spikes | Removes electrically driven KC activity. |
| Block KC vesicle release | Can preserve spikes and presynaptic intracellular signals. |
| Apply acetylcholine externally | Supplies postsynaptic transmitter without KC release. |
| Release dopamine | Supplies modulation independently of acetylcholine. |
| Change postsynaptic receptors | Alters the named induction/expression mechanism, not an arbitrary output gain. |

Until these operations exist, mark the comparison `unsupported_intervention`, not a quantitative test the model can pass by changing its dopamine-only response. Retain separate paired, unpaired, and single-input controls. Use the correct compartment and measurement operator.

This does not require implementing every receptor subunit immediately. It requires not collapsing experimentally distinguishable operations into the same input event.

### 3.2 P0: the recovery protocol is not the protocol its description names

**Code finding.** `persistence.history` constructs every cue through `toy.cue(t, RECORD)`. `learning.RECORD` has a 1,000-ms cue. `recovery_block` uses that helper while documenting one-minute reminders. The reminder duration is therefore a factor of 60 shorter than described. Its training geometry is inherited too. [R5, R6]

**Measured biology.** Yang and colleagues use one-minute odor reminders and context-dependent recovery, with evidence implicating a silent alpha2sc-related trace and a specific recovery pathway. [P4]

**Change.** Make cue, reinforcement, reminder, context, and read timing explicit protocol objects. A test should assert the actual delivered durations—not just constants in a comment. Then separate:

**Reduced structural diagnostic:** Does this model retain any recoverable information after its expressed contrast contracts?

**Protocol reproduction:** Does the model reproduce the specified training, context, reminder, intervention, and readout conditions?

The first remains useful. The second is not established by the current one-KC experiment. Avoid fitting to a single normalized behavioral ratio until the observation model and protocol are appropriate.

### 3.3 P1: the voltage-gate experiment lacks the relevant voltage in its deciding instrument

`interference.voltage_probe` explicitly notes that the commanded cue forces KC terminal events without driving the synaptic membrane trajectory. The calcium-trace Hill gate is a reduced activity proxy, not a measured axonal membrane-voltage gate. This distinction is already partly acknowledged in the code and should become a hard scope limit on its verdict. [R7]

The 2026 voltage-switch study reports voltage-dependent mAChR-B modulation and includes a model with separate dendritic and axonal calcium dynamics. It also represents strong reliable and weak unreliable KC populations. It is a close comparator, not merely a source of a scalar multiplier. [P5]

**Change.** First provide the gate with an axonal voltage/calcium signal appropriate to the experiment. Compare absent, constant, and activity/voltage-dependent modulation at matched acquisition and matched sensory representation. Do not infer that biology's mechanism is insufficient from a model in which the relevant depolarization is absent by construction.

### 3.4 P1: distinguish a measured weak-response distribution from a homogeneous Poisson rate

The interference runner assigns a weak Poisson rate to unintended cells. That is a useful controlled stressor, but the rate alone does not specify the biological distribution of inactive, weakly responding, and reliably responding cells. [R7]

For nonlinear learning, in general

\[
\mathbb E[F(X)] \ne F(\mathbb E[X]).
\]

A small number of intermittent bursts and a small continuous rate in every cell can have the same average count but different eligibility, calcium, overlap, and false-writing consequences. Add the fraction of weak responders, their trial reliability, burst statistics, and correlations as separate declared assumptions. Measure both per-cell off-target change and population-total false association.

### 3.5 P1: unify the budget account already started in `interference.budget`

The repository already recognizes that edges receiving identical updates from identical initial strengths are not independently writable memories. That is a strength, not a newly discovered oversight. [R7]

However, `bank.cascade_block` sizes its comparator from `rule.states`; it also counts two identically driven chains while simulating one. This is a declared storage-allocation comparison, not a clean equality of independently usable memory degrees of freedom. The differing background streams and time-step interpretation further limit the conclusion. [R8]

**Change.** Report at least three budgets: allocated bytes, independent adaptive state/precision, and compute. Use the same budget definition for all selection claims. Keep the current bank/cascade experiments as informative diagnostics, but do not use them to reject an entire multiscale memory family.

### 3.6 P1: archive results, not only their hashes

A hash can verify a file that someone possesses; it cannot reconstruct that file. The reviewed step-12 manifest identifies logs/tables and the environment, but the named raw log was not retrievable at the pinned revision. Some identities describe a dirty working tree. [R10, R11]

Create a durable run artifact containing the raw tables, logs, protocol specification, model configuration, source snapshot or dirty patch, environment lock, input-data versions, and evaluation code. A source commit plus a code hash is useful, but a clean source snapshot is more immediately reproducible than an unavailable working-tree state.

---

## 4. Why the present rule has a real memory problem

### 4.1 Resting equilibrium does not mean memory retention

The current bounded updates can be represented locally as compositions of affine maps:

\[
 w_{t+1}=a_t w_t+b_t.
\]

For two histories that receive the same subsequent inputs,

\[
 \Delta w_{t+1}=a_t\Delta w_t,
 \qquad
 \Delta w_T=\left(\prod_t a_t\right)\Delta w_0.
\]

The offset can maintain a stable mean while the product removes the information distinguishing two histories. This is why changing the baseline or obtaining zero net drift at equilibrium does not repair the forgetting demonstrated by the model. This argument concerns this affine reduction under common input, not every possible one-variable synapse. [R2]

The same issue explains why raising the weight ceiling alone is not a principled solution. For a potentiation update of the form

\[
 w' = f a w + W_{\max}(1-f),
\]

substituting \(x=w/W_{\max}\) removes the ceiling:

\[
 x'=fa x+(1-f).
\]

If the starting fraction and other quantities scale consistently, the normalized dynamics are unchanged. The step-9 ceiling scan has an understandable structural explanation, rather than merely an unlucky parameter search.

### 4.2 Reads and elapsed time are different axes

The repository reports an approximate cue-read retention factor of 0.98778. As an independent arithmetic check—not a new network simulation—this factor gives:

| Number of identical reads | Remaining contrast from this factor alone |
|---:|---:|
| 4 | 0.9520 |
| 96 | 0.3072 |

Its half-life is about 56.4 reads. At one read every 25 seconds, its e-fold time is about 33.9 minutes. The separate reported background factor of 0.9986 per 25 seconds has an e-fold time of about 297.4 minutes. These calculations use rounded repository factors and should not be substituted for a full interacting trajectory. [R1; Appendix A]

Thus “40-minute retention” is not a complete protocol specification. Four measurements and 96 measurements can impose very different learning histories.

The correct objective is not “reads never change anything.” A cue without an expected outcome can be meaningful new evidence. Felsenberg and colleagues demonstrate an extinction mechanism involving an opposing memory rather than simple elimination of the original trace. [P6]

The objective is **appropriate updating without indiscriminate destruction**. Keep non-destructive snapshot probes for diagnosis and separate real, cumulative retrieval histories for behavior.

### 4.3 Additional information is necessary; one particular location is not yet established

If two histories lead to exactly the same complete internal state and then receive identically distributed inputs, a Markov simulator cannot produce history-specific recovery. Recoverable distinctions must persist somewhere in its state, or be reintroduced by an input that carries the missing information.

That is an information argument, not a claim that every synapse needs exactly two molecular variables. Candidate locations include a latent synaptic state, another compartment's weights, receptor/structural state, or a persistent circuit configuration. The recovery controls must also exclude new conditioning caused by the reminder itself.

A useful next test is to match **expressed output**, then selectively equalize one candidate state at a time. Matching the entire state and observing identical futures merely confirms the simulator's state definition. Matching output while leaving a latent state distinct tests whether that state actually matters.

### 4.4 Independent banks and coupled stores solve different problems

For a fixed nonnegative mixture of two normalized retention signals,

\[
 R_{\rm mix}(t)=\lambda R_1(t)+(1-\lambda)R_2(t),\quad 0\le\lambda\le1,
\]

it follows that

\[
 R_{\rm mix}(t)\le\max(R_1(t),R_2(t)).
\]

That simple bound helps explain why an independent bank may not beat the better column on a particular scalar retention score. It does not imply that a bank cannot improve acquisition-retention trade-offs across tasks, or that anatomically routed, state-dependent readout is useless.

Benna and Fusi's coupled multiscale model exchanges information between internal variables; it is not just an average of independent stores. Its existence supplies a computational candidate, not the molecular equations of a fly. [P8]

There is also an important biological constraint on the goal: Aso and Rubin found compartment-specific differences in acquisition, retention, and capacity. Under their tested protocol, gamma1pedc retained only the latest odor comparison while alpha1 retained at least two. Requiring every isolated compartment to behave as a universal lifelong store would impose a target that biology itself need not meet. [P7]

---

## 5. What I think is missing for continual learning

### 5.1 Selective eligibility: deciding which local event may be changed

A global reinforcing event does not specify which of many active synapses caused a relevant outcome. The model needs a local variable that represents the appropriate recent event and rejects background coincidences.

The useful distinction is not simply “spike or no spike.” It is whether the local axonal or postsynaptic biochemical state warrants a write. A weak accidental event may produce an electrical response without crossing the biochemical condition for a durable change. Conversely, a relevant eligibility state can remain after the last spike and still interact with a later modulator.

My proposed implementation direction is to separate KC spike events, axonal calcium/eligibility, acetylcholine release, and postsynaptic induction where the relevant experiment requires them. Do not introduce all of these as independent tunable states everywhere. Introduce them at the particular causal boundaries the interventions expose.

**Deciding experiment:** at matched acquisition on the reliable cue population, compare false associations in weak responders and novel lures. Include the voltage-independent muscarinic control and realistic trial variability. A gate is useful only if it improves the acquisition-specificity trade-off rather than acting as a smaller learning rate.

**Confidence:** high that specificity must be represented; moderate that the first sufficient implementation will require a separate axonal biochemical state in this codebase.

### 5.2 Causal induction: the chemistry must do work

Handler's experiments constrain timing and opposing dopamine-receptor-linked pathways, not merely the sign of a fitted final curve. Himmelreich's experiments show that both dDA1/Dop1R1 and DAMB/Dop1R2 can engage Gs, while DAMB also engages Gq with different response properties. Removing a receptor is therefore not generally equivalent to deleting one arbitrary signed learning branch. [P1, P2]

The current implementation's messenger readouts are useful observables, but they do not close that causal chain. Adding more messenger plots without connecting them to induction would add appearance rather than explanatory power. [R2]

**Deciding experiment:** fit a limited set of wild-type measurements; freeze the rule; predict receptor/coupling perturbations, residual messenger responses, timing reversal, and appropriate single-input controls. Parameter changes must correspond to the targeted operation. Do not refit the whole model after every intervention.

This does not require literal simulation of every biochemical reaction. An effective variable is acceptable when it preserves the interventions and time scales being claimed. The failure is not abstraction itself; it is an abstraction that conflates operations the experiments distinguish.

**Confidence:** high that the present intervention vocabulary is insufficient for the stated biochemical ambition; lower confidence about the uniquely correct downstream molecular reduction.

### 5.3 Storage distinct from expression, plus a way to retrieve it

My strongest memory-specific candidate is **selectively stabilized, cue-addressable state that is not exhausted by current expressed efficacy**.

A slow scalar added beside `w` will not automatically provide this. If it receives every irrelevant write, it eventually stores interference. If it is perfectly protected but cannot influence the output when the right cue returns, it is an inaccessible archive. If it copies all recent activity without context, it can preserve the wrong association very effectively.

The implementation needs answers to three separate questions: what event writes the persistent state, what ongoing activity is allowed to alter it, and what local/circuit signal makes it influence expression again?

Test local persistence and anatomically separate memory pathways as competing, potentially complementary hypotheses. The recovery findings are a reason to include a circuit-level alternative, not to rename an arbitrary long time constant after a protein. [P4]

A practical first persistent state could be a bounded metaplastic variable controlling susceptibility or a locally written latent trace with a constrained retrieval coupling. Treat both as hypotheses. Require a held-out intervention that distinguishes them from simply reducing all learning rates.

**Confidence:** high that the tested contractive reduction needs another way to preserve useful distinctions; moderate about the location and structure; low about one unique molecular identity.

### 5.4 Autonomous teaching and selective re-evaluation

A protocol can legitimately command dopamine to isolate local plasticity. But a complete learning brain must determine how reinforcement, omission, novelty, and internal state affect its own future updates.

The proposed loop must be functional, not just present in the graph. In the recorded step-8 instrument, the chosen output's operating point prevents the hoped-for feedback behavior. Input charge can still be an informative physiological measurement, but it is not evidence that an output neuron is teaching or controlling behavior. [R1]

Jiang and Litwin-Kumar demonstrate that heterogeneous DAN activity can support an error-like population mode in a learned circuit model. That is a useful comparator and a warning against requiring every DAN to look like the same scalar error signal. It is not proof that the anatomical loop in Learn2Fly already computes that mode. [P11]

**Deciding experiment:** compare cue, outcome, and omission responses before and after learning; perturb the identified feedback pathways; and measure the resulting **next plasticity update and behavior**, not just whether average dopamine rises or falls.

Change the binary branch in step 14 that attributes continued rewriting only to weak or wrong-signed feedback. Incorrect eligibility, output calibration, context representation, or a biologically appropriate re-evaluation signal can produce similar observations. Diagnose the joint causal pathway.

**Confidence:** high that this is required for the autonomous-brain claim; moderate that it will improve retention without any additional persistence state. It may solve some destructive writing while leaving capacity and latent recovery unresolved.

### 5.5 Stable, discriminative addresses

A preserved weight is not a preserved memory if the same odor later activates a different address. Conversely, an odor code that recruits the right compartment but overlaps excessively with other odors may make interference unavoidable for a simple linear readout.

Step 12 solves a particular access problem. It does not settle reliability, concentration tolerance, overlap, or address drift. These should be measured separately rather than hidden inside an overall learning score. [R1]

Begin with fixed representations to isolate memory dynamics. Then vary odor concentration, trial noise, and sensory state; finally allow representation plasticity. Report where failure first appears. A model that solves stable-code association has achieved something useful, but not the entire representation-learning problem.

**Confidence:** high that address reliability and retrieval discrimination must be tested; uncertain whether additional representation learning is necessary for the first successful fly-like associative demonstration.

### 5.6 Baseline maintenance must not be confused with memory erasure

The recorded collapse in the receptor-deletion arm and the tonic-resting-point results suggest that the present background balance is carrying too much responsibility: maintaining useful transmission and storing learned deviations are entangled. [R1, R5]

A replacement should preserve a sensible untrained operating range without requiring continuous opposing learning to cancel perfectly. A constitutive reference, receptor availability, intrinsic excitability control, or a slow local homeostatic process are candidate reductions. Do not choose among them solely because one rescues a plot.

Also separate acute simulated blockade from developmental knockout, cell type, and recording preparation. A mutant allowed to develop under altered signaling is not necessarily equivalent to deleting a branch after equilibrating a wild-type model.

### 5.7 Consolidation and internal state: important, but not reasons to model all metabolism first

Francés and colleagues link long-term consolidation to brain sugar sensing and thyrostimulin signaling, including an aversive learning condition. This makes internal state a meaningful discriminator for later consolidation tests, not a universal prerequisite for immediate acquisition. [P9]

The repository also identifies Orb2-related molecular persistence as a candidate boundary. That supports investigating durable state rather than requiring atomistic protein simulation. [R9]

For the first continual-learning milestone, use a declared, locally acting consolidation gate only when the selected protocol needs it. Subsequently test whether nutritional/state manipulations dissociate immediate acquisition from later retention. Do not add nutrition, sleep, glia, every neuromodulator, and protein synthesis as an undifferentiated package: that would make a successful result difficult to explain.

---

## 6. The next model should be small, but causally structured

### 6.1 A proposed causal graph—not a claim of established fly equations

Use the smallest model that preserves the intervention distinctions:

```text
KC electrical activity ──> axonal calcium / eligibility ──> presynaptic induction
          │                         ▲                              │
          └──> vesicle release ──> acetylcholine                    │
                                     │                            ▼
                                     └──> postsynaptic induction ──> expressed efficacy
                                                                    ↕
DAN release ──> local dopamine ──> receptor/coupling branches ──> latent state or tag
                                                                    │
context + sensory state ──> identified circuit feedback ──> retrieval / next update
                                                                    │
                                                               MBON output
```

The postsynaptic branch is required where the selected experiment demands it; it should not be imposed as the same rule at every fly synapse. Similarly, a latent molecular state and a separate anatomical store are alternatives to test, not compulsory additions to every edge.

### 6.2 Dopamine and receptor coupling

An illustrative dopamine equation is

\[
\dot D_c=q_c S_{D,c}(t)-\frac{V_{\max,c}D_c}{K_{m,c}+D_c}.
\]

Here the release drive and clearance parameters have declared units or a declared normalized scale. This equation is a candidate reduction, not a verified adult-MB clearance law. Add spatial exchange only if the selected measurements identify its effect.

Separate receptor activation from downstream coupling:

\[
r_1=f_1(D_c),\quad r_2=f_2(D_c),
\]
\[
G_s=g_1r_1+g_2r_2,\qquad G_q=q_2r_2.
\]

Now a DAMB deletion removes its contributions to both branches, while a Gq perturbation changes the Gq coupling rather than deleting the receptor. This is a better experimental vocabulary than treating those interventions as interchangeable. The functions and coupling strengths still require fitting or bounded priors; they should not be declared measured merely because the topology is biologically motivated. [P2]

An illustrative cAMP equation could combine a calcium-dependent production term with receptor drive and an explicit removal term. An IP3-like state could feed a calcium-release process. The efficacy update would then depend on those states, not on an unrelated parallel coincidence integral carrying the same molecular names.

Do not assume that cAMP alone is sufficient for induction. Maintain a testable local coincidence requirement. Equally, do not force every allowed write to occur exactly at a KC spike if the relevant chemical state can persist between spikes.

### 6.3 Do not fit a sensor as though it were free dopamine

The sensor has its own observation dynamics. A generic observation model is

\[
F(t)=F_0+A\,[h_{\rm sensor}*g(D)](t)+\epsilon(t).
\]

A slow fluorescence decay need not equal slow extracellular clearance. Sun and colleagues' dopamine-sensor work supplies a reason to model observation kinetics separately; it does not automatically calibrate every sensor/preparation used by the project. [P12]

There is also a scale-identifiability issue. In a normalized dopamine model, rescaling concentration and its associated release, clearance, and activation parameters can preserve the observable trajectory. A functional EC50 in a heterologous assay is not automatically an in-vivo binding constant in the model's normalized units.

**Practical rule:** identify combinations of parameters that measurements actually constrain. Use dose-response rank and plausible ranges where absolute concentration is unavailable. Do not demand full chemical concentration calibration before any useful experiment, but do not claim nanomolar biochemical precision without it.

### 6.4 A slow state must have a specified job

Distinguish three different mechanisms:

| State type | What it can do | What it cannot guarantee alone |
|---|---|---|
| Eligibility trace | Associate a recent local event with a later modulator. | Preserve a memory across many later experiences. |
| Metaplasticity/protection state | Change how vulnerable a synapse is to later writes. | Reconstruct erased content if it carries no content itself. |
| Latent content-bearing trace | Retain information that is temporarily absent from expression. | Retrieve the right association without an appropriate access pathway. |

This is an especially important distinction. A variable that only says “this synapse was important” cannot, after the actual association has vanished everywhere, recover which outcome belonged to which cue. A successful recovery model must retain the needed content somewhere, not merely a confidence score.

For a local latent-trace candidate, specify a locally triggered write, its vulnerability to subsequent activity, and the pathway coupling it back to expression. For a metaplasticity candidate, show that the protected expressed state actually retains the content. For a circuit-store candidate, identify the anatomical route by which the retained distinction reaches the relevant output.

Fast acquisition plus slow vulnerability is not the same thing as making every process slow. Conversely, perfect protection cannot be an unlimited-capacity solution: the model still needs an allocation or forgetting policy as experiences accumulate.

### 6.5 Candidate comparison: separate induction from persistence

I would compare the following nested candidates before adding a large molecular inventory:

| Candidate | Definition | Main question |
|---|---|---|
| M0 | Frozen current rule, with corrected assay descriptions and protocols. | What does the real baseline do? |
| M1 | Causally connected receptor/eligibility induction; no new long-lived store. | How much apparent forgetting was inappropriate writing or wrong induction? |
| M2 | M1 plus one explicit local persistent-state hypothesis. | Does local extra state improve useful retention and intervention predictions? |
| M3 | M1 plus an anatomically specified latent/recovery pathway. | Can circuit storage/retrieval explain the missing history dependence? |
| M4 | Combined local and circuit mechanisms, only if simpler candidates fail distinct constraints. | Are both necessary at the requested level of explanation? |

Match initial acquisition, sensory codes, information budget, and evaluation conditions. Do not make M1 learn weakly and then praise M2 for retaining a larger initial change. Do not compare M2's final optimized setting with an untuned M0 or cascade.

Before requiring the full matrix, run small module-level experiments to reject impossible candidates cheaply. A postsynaptic-induction module can be tested in its proper compartment without waiting for a day-long whole-brain recovery simulation.

### 6.6 High-information discriminators

**Write selectivity:** matched reliable-cue acquisition versus weak-response/lure false learning. This distinguishes protection from a uniform smaller learning rate.

**Content versus protection:** after matching expressed efficacy, swap or erase the candidate latent/protection state between trained and control simulations. Ask whether the subsequent response follows the stored content, only changes susceptibility, or remains unchanged. This is an in-silico causal test, not a substitute for biological intervention evidence.

**Storage versus retrieval:** intervene during acquisition, the intervening period, reminder, or final test separately. Use trained and naive controls and incorrect-context reminders. A generic rewarding reminder is not sufficient evidence of recovery.

**Interference versus passage of time:** vary delay, read count, distractor count, and overlap independently. A single fitted decay constant should not be allowed to explain all four by changing the protocol underneath it.

**Teacher versus induction:** clamp the same measured DAN pattern into two induction models, then hold induction fixed and compare autonomous teacher circuits. Otherwise a change in one can conceal a defect in the other.

**Circuit versus scalar sign:** evaluate the plasticity and behavioral consequences of the full DAN response pattern. A mean dopamine decrease is neither necessary nor sufficient for the correct update.

---

## 7. Revised execution order for `to-do.md`

### 7.1 Keep the two project goals, but give them different gates

**Track A: mechanistic reconstruction.** Success means held-out physiological and intervention predictions at a stated level of resolution, under one model identity and explicit measurement preparations.

**Track B: continual learning.** Success means useful online acquisition, retrieval, and adaptation at a declared state/compute budget, with no hidden reset or label oracle.

The tracks should share mechanisms and report regressions, but neither should borrow the other's success. A strong learning algorithm is not automatically a faithful fly. A beautifully calibrated passive neuron is not automatically a solution to continual learning.

### 7.2 The immediate sequence

| Priority | Work item | Exit condition | Relation to current roadmap |
|---|---|---|---|
| P0 | Correct intervention/protocol contracts and archive baseline artifacts. | The implemented condition matches the named experiment, or is explicitly marked a reduced diagnostic. | Repairs step 9 and the evidence machinery. |
| P1 | Adopt and test the preparation-consistent KC entry condition as a candidate configuration. | Odors reproducibly reach the intended plastic contacts; output and overlap are measured under the same identity. | Follow-through on step 12. |
| P1 | Run the already proposed MBON/DAN sign and gain tests. | A constrained functional output/feedback range, or a localized failure with a discriminating measurement. | Narrow 13A/14A; do not wait for all of 13. |
| P1 | Establish the old/new/lure behavioral stream and budgets. | Baseline performance and failure modes are quantified before selecting a new mechanism. | Bring 19's existing benchmark into immediate execution. |
| P2 | Reopen step 9 as causal-induction model selection. | A candidate predicts held-out interventions and improves specificity at matched acquisition. | New explicit 9R milestone. |
| P2 | Compare local persistence and circuit recovery mechanisms. | Improvement on retrieval and interference that cannot be explained by weaker acquisition or extra uncounted memory. | 9R linked to the relevant subset of 14. |
| P3 | Replace the clamped teacher with an identified sensory reinforcement pathway. | Appropriate endogenous updating under cue, outcome, omission, and feedback perturbations. | Complete the relevant part of 14. |
| P4 | Expand representation variability, MB compartments, and a minimal environment. | Gains survive changing sensory conditions and a causal action readout. | Selected 17/19 work before broad task expansion. |

P1 items can run alongside one another where dependencies permit. P0 should precede model selection. “Reopen step 9” means preserve its completed findings and add a repair/selection milestone, not erase its negative results.

### 7.3 Specific changes to remaining steps 13–19

#### Step 13: split local learning-circuit closure from general recurrent physiology

Keep the requirement for a complete frozen-identity physiology report. Create **13A** for the exact MBON/DAN routes required by the immediate learning task and **13B** for central-complex resting dynamics and other unresolved loops.

Do not require 13B to finish before testing learning. Do require every adopted 13A configuration to report its effects on the full scorecard. Keep uncertain receptor routes as explicit alternatives rather than silently assigning physiological zero from transcript non-detection. Preserve the open bilateral-dose question; a majority-side assignment is a modelling choice, not an anatomical law. [R1]

#### Step 14: execute its good narrow experiments now; revise its diagnostic branching

This step already contains much of what I would recommend: distinct sign/gain tests, fixed input rasters for paired comparisons, a population interpretation of error, compartment-specific extinction, and launch-time constraints. Enforce those as executable gates. [R1]

First establish functional output and feedback under the candidate KC frame. Then compare clamped-teacher and autonomous-teacher performance with the induction rule held fixed. Finally connect the sensory reinforcement pathway.

Replace “continued full-strength writing means feedback is too weak or wrongly signed” with a branch that tests **feedback, induction selectivity, context, and output calibration separately**. Also avoid a universal requirement that a predicted cue cease all teaching: the criterion should be whether the pathway produces the appropriate update for the specified experience.

#### Step 15: keep it as a cross-circuit generalization test, not a prerequisite

The central complex is valuable precisely because it may expose limits of a mushroom-body-derived abstraction. Preserve the conditional nature of transferring the rule. A shared three-factor motif does not establish identical molecular equations, signs, or timescales across circuits.

Separate map plasticity, heading dynamics, and short-lived working memory in the acceptance criteria. A several-second trajectory representation need not be stored by the same process that preserves an odor association over hours. The listed active calcium dynamics should enter when they discriminate a relevant failure, not merely because LIF omits them. These are scope recommendations; I did not independently reproduce the central-complex studies listed in this step. [R1]

#### Step 16: defer full vision, not sensory variability

Keep the goal of predicting intermediate visual responses from stimulus input rather than imposing downstream activity. It is important for reconstruction. It is not required to resolve the current olfactory memory mechanism.

Bring odor concentration, history, noise, and representation reliability into the learning benchmark now. Defer the full retina/optic-lobe implementation until the olfactory result is informative or the target task specifically requires vision. [R1]

#### Step 17: preserve minimal embodiment and prevent a controller from hiding neural failure

The existing minimal-environment-first language is correct. Begin with the simplest action/feedback question that distinguishes the candidate mechanisms. A fixed action readout can be a useful first benchmark if its calibration is declared and unchanged; it should not be called a complete motor reconstruction.

Do not permit a hand-authored controller to identify the correct odor, remember contingencies externally, or compensate for a nonfunctional neural pathway. Test controller-only and neural-ablation controls. Keep the planned timing checks and welfare-policy review. [R1]

#### Step 18: separate the learning gate from the full behavioral catalog

Retain escape, walking, phototaxis, odor approach, grooming, and conditioning for the long-term reconstruction goal. Do not make all six prerequisites for the first learning result.

Initially require one odor-guided action with old/new/lure discrimination and appropriate causal ablations. Add tasks as distinct transfer tests rather than permitting a high aggregate score to conceal failure of conditioning or another essential pathway. [R1]

#### Step 19: turn “starts now” into named immediate deliverables

The text already says ensembles, equal-budget nulls, and the behavioral benchmark start now. That is correct. Create explicit **19A baseline benchmark**, **19B equal-budget mechanism selection**, and **19C expanded MB/representation transfer** entries so they cannot disappear behind step 19's position at the end. [R1]

Retain PC-ALM as a credit-assignment comparator, not a demonstrated persistent memory mechanism. More generally, distinguish an optimizer's temporary inference state from state retained across experiences.

### 7.4 What I would not add yet

I would not add a general molecular simulator, a universal channel library, whole-brain replay, a full locomotion controller, or a new brain region merely to make the system more biologically elaborate.

Each added state or route should name the observations it explains, an intervention it predicts, and a simpler alternative it defeats. Otherwise detail increases the number of ways to fit the past without increasing the ability to predict the next experiment.

---

## 8. The benchmark that would make the result convincing

### 8.1 Define one shot correctly

“One shot” should mean one specified sensory/outcome episode. It need not mean one spike, one dopamine pulse, or one time step. Record the complete episode and do not silently increase its duration or reinforcement density for a difficult candidate.

Also distinguish one-shot acquisition of a new association using an existing representation from learning an entirely new representation and decision structure from one observation. The first is an appropriate initial target. The second needs an additional benchmark.

### 8.2 Use a compact but adversarial stream

Start with a single cue association and a similar untrained lure. Then add another cue with a different outcome, reverse one contingency, and return to an older cue. Next scale the number of associations and introduce explicit context changes and sensory variability.

The task generator may know the correct outcomes. The neural plasticity implementation must not receive cue identity, task number, “this is a test,” or an oracle indicating that an old memory should be protected. If contexts are needed, they must be represented as current observable inputs or persistent internal state.

Use the same uninterrupted simulated individual through the experience stream. Independent individuals/seeds are for uncertainty estimates, not for resetting between tasks.

### 8.3 Measure several quantities instead of one retention number

| Quantity | Why it is necessary |
|---|---|
| New-association performance after one episode | Prevents apparent retention from simply reducing learning. |
| Old-association performance versus later exposure count | Measures useful continual retention. |
| Novel-lure false-association rate | Detects nonspecific writes and generalization errors. |
| Reversal/adaptation speed | Prevents perfect rigidity from being called successful memory. |
| Performance versus sensory variability | Separates address failure from synaptic forgetting. |
| Appropriate extinction/recovery | Tests access and updating, not just passive persistence. |
| Bytes, precision, adaptive degrees of freedom, and compute | Prevents hidden capacity advantages. |

Use a predeclared behavioral margin, classification measure, or choice probability with a fixed readout. Report physiology beside it, but do not substitute a raw weight change for correct choice.

Targets such as 16, 32, or 64 associations can be useful engineering scales. They are not automatically measured capacities of a fly, and the report must not present them as such. Choose a capacity/load range before selecting the winning model.

### 8.4 Separate four kinds of load

Measure retention as a function of **elapsed time**, **number of retrievals**, **number of new associations**, and **background activity statistics**. Hold the other axes fixed when identifying an effect. Include cue overlap as an additional controlled variable.

This prevents a model from seeming to explain a biological time course only because a different number of learning-inducing reads occurred along the way.

### 8.5 Use controls that answer different questions

A frozen-weight model measures non-learning biases. A simple sparse associative learner measures the benefit of the proposed memory dynamics. A retuned slow-rule control checks whether extra chemistry merely implements a smaller effective rate. A properly budgeted coupled-store model checks the extra-state explanation. A reduced published MB learning model checks whether connectome-scale complexity adds explanatory value.

For topology, compare ensembles that preserve relevant degree, sign/type, and compartment constraints. A completely shuffled graph may change representation quality, total drive, and circuit stability at once. Run both fixed-code memory comparisons and end-to-end anatomy comparisons; they answer different questions.

### 8.6 Statistics and selection discipline

Use a small reproducible screen for debugging and predeclared independent seeds/graphs for evaluation. Choose the final sample size or sequential stopping rule from the precision needed to distinguish candidates, not from whether a convenient seed count produces a positive mean.

Treat repeated tuning on a “held-out” dataset as development. Maintain a new test set of protocols or interventions. Report confidence intervals and individual runs, particularly when failures are censored. Compare candidates at matched acquisition and show the acquisition-retention-specificity trade-off rather than declaring a winner from one favorable operating point.

### 8.7 Rest and replay

Do not grant the model an uncounted external replay buffer or let the evaluation system rehearse old labels for it. But do not define continual learning to exclude every internally generated rest/replay process by fiat. A proposed neural replay mechanism can be evaluated with its storage, computation, biological constraints, and sensory isolation made explicit.

I would not implement replay as the first repair. Establish whether corrected eligibility, induction, and retrieval already explain the immediate failure before adding another memory system.

---

## 9. Coding and numerical design priorities

### 9.1 Make protocols and preparations machine-checkable

Introduce or consolidate a typed preparation specification containing the relevant cell type/compartment, recording configuration, imposed hold/current, chloride/reversal assumptions, temperature where available, threshold definition, and observation method. Unknown fields should remain unknown; do not fill them with a convenient average.

A protocol should explicitly contain training, reminder, and test geometries, including event duration, pulse count, spacing, and context. The generated event log should be checked against the protocol before the expensive simulation begins.

This is not administrative overhead. The step-12 operating-frame result and the recovery-duration mismatch show that protocol semantics can dominate the inferred mechanism.

### 9.2 Interventions should operate on mechanisms

Represent “spikes suppressed,” “release suppressed,” “receptor unavailable,” “Gq coupling reduced,” and “postsynaptic expression changed” as distinct operations. A molecular name should not silently select an unrelated gain change.

Each intervention record should state the target, timing, acute/chronic interpretation, intended mechanism, and off-target or preparation limitations. Unsupported interventions should be a separate status—not accidentally counted as a physiological success or treated as evidence identifying a particular replacement.

### 9.3 Extend the existing persistent-state discipline

The session abstraction is a strong starting point. Every added receptor, eligibility, latent, or homeostatic state must participate in snapshot/restore, fork, serialization, identity hashing, and resource accounting. [R4]

Retain paired common-input comparisons for causal diagnosis. Also evaluate independent future sensory realizations, so reproducible keyed rasters do not substitute for generalization. A snapshot probe used to estimate state should not be confused with a real cue re-exposure in the continuing animal's history.

### 9.4 Preserve numerical verification while changing the rule

The new causal chemical model may invalidate the exact affine shortcuts that work for the current reduction. Keep the simple exact solution as a reference where applicable; use an independently implemented small-system integrator for new nonlinear cases.

Retain or extend tests for time-step refinement, event ordering, simultaneous events, no-event advances, positivity/bounds, snapshot equivalence, CPU/device agreement, and stimulation-delivery fidelity. I am recommending these as adoption gates, not claiming that every one is currently absent.

For a closed feedback loop, refine the neural-to-plasticity synchronization interval as well as the neural time step. A converged neural kernel with a coarse efficacy update can still change the loop's effective delay and stability. The roadmap's 10-ms-or-shorter launch requirement is a reasonable explicit starting constraint; demonstrate convergence rather than treating the number itself as proof. [R1]

### 9.5 Avoid a new slow-timescale performance trap

Do not simulate every hour of chemistry at the fastest neural time step merely because both belong to the same model. Use analytic or event-driven advances where valid, sparse local updates, and separate tolerances for fast electrical and slow biochemical state.

But benchmark those reductions on the observables and interventions that matter. Averaging a tonic input before passing it through a nonlinear gate can change the model. Speedups should preserve the relevant stochastic distribution, not only its mean.

### 9.6 Count reachable memory, not just array cells

For the current uniform initialization and shared affine drivers, outgoing efficacy entries with the same KC/compartment driver remain equal. Appendix A independently checks this invariant. The code already counts these drivers in one budget report. [R2, R7]

Use the invariant to inform accounting; do not prematurely compress away future postsynaptic distinctions that the next model is intended to test. Allocated memory, independent adaptive variables, and effective information at finite precision are different quantities.

Report whether a long-lived signal survives reasonable state quantization and output noise. A tiny floating-point difference that a diagnostic can read directly is not automatically a usable biological memory.

### 9.7 Suggested artifact contract

Each accepted experiment should produce a machine-readable record containing: hypothesis/candidate ID, code and graph revision, rule configuration, preparation and protocol ID, delivered-stimulus summary, seeds, initial-state provenance, raw observables, acceptance rules, failure/censoring reasons, and state/compute budgets.

Keep the human-readable research narrative. Generate the decisive tables from the same raw artifacts used for the verdict, and archive the exact source used for the run. This gives another investigator a way to disagree with the interpretation without guessing how the result was produced.

---

## 10. How to pursue deeper fly reconstruction without stalling learning

### 10.1 The connectome constrains the problem; it does not determine the dynamics

A contact graph does not uniquely specify release probability, receptor location, conductance, membrane state, modulatory sensitivity, or learned history. Even the elementary expression

\[
I_{ij}=g_{ij}(t)\,[E_{ij}-V_i(t)]
\]

shows why contact count alone is insufficient: the same anatomical connection can contribute differently under different conductance and voltage conditions.

The reconstruction objective should be stated as **intervention-preserving accuracy at a declared scale**, rather than an unqualified claim of being “lower level than anything before.” Compare against whole-brain propagation models, compartmental learning models, and biochemical timing models separately. The repository's survey already recognizes several of these categories. [R12]

The closest immediate novelty test is whether Learn2Fly can make the **same mechanisms** explain timing, receptor interventions, ongoing activity, specificity, retention, and behavior under a connectome-constrained circuit. That would be more substantial than adding a large number of molecularly named variables.

### 10.2 Prioritize the PN/release measurements by identifiability

The recent PN and ORN failures suggest an experiment-selection problem, not just a parameter-search problem. Fit distinct measurements jointly: unitary peak, charge, input resistance, resting voltage, train response, variance, and latency. Separate preparation-specific observation effects from shared physiological parameters.

A useful local analysis is to perturb each uncertain parameter and compute the changes in these observables. Nearly parallel sensitivity directions indicate degeneracy: several mechanisms can compensate for one another. Choose the next measurement that separates those directions rather than collecting another response that they all fit.

This can be done first on a single-neuron or glomerular reduction. There is no reason to pay for a whole-brain run when the candidate already fails a discriminating local measurement.

### 10.3 Why presynaptic inhibition can be partly offset by reduced depletion

Consider an illustrative one-resource release model with firing rate \(f\), release fraction \(u\), recovery time \(\tau\), and resource availability \(x\):

\[
\dot x=(1-x)/\tau-ufx.
\]

At steady state, release flux is

\[
J=ufx=\frac{uf}{1+uf\tau}.
\]

If inhibition reduces release fraction to \(\alpha u\), the flux ratio is

\[
\frac{J_{\rm inhibited}}{J}
=\frac{\alpha(1+uf\tau)}{1+\alpha uf\tau}.
\]

At high activity this approaches one: reduced release also permits resource recovery. Thus a tenfold reduction in nominal release probability need not mean a tenfold reduction in sustained transmission. This is an illustrative derivation, not a quantitative fit to the repository's particular implementation.

The practical implication is to distinguish changes in release probability, available sites, replenishment, and postsynaptic responsiveness. Their effects on peak and sustained charge differ. The step-12 compensation result is not a reason to add arbitrary inhibition until the output happens to fit; it is a reason to identify the release process with appropriate train data. [R1]

### 10.4 Active channels should be introduced through discriminating predictions

A missing spike pattern does not uniquely identify persistent sodium, calcium, potassium, or a changed threshold. Nor does matching one of those patterns establish a native mechanism.

For each proposed active current, specify a prediction beyond the response used to introduce it—for example, dependence on initial voltage, a prepulse, a current-step duration, or a subthreshold waveform. Keep the measured input resistance and synaptic response constraints in the same fit. Otherwise an extra current can conceal excessive excitatory load or an incorrect spike-initiation geometry.

### 10.5 Receptor expression and omitted routes

The roadmap correctly treats transcript/receptor atlases as priors rather than proof of functional absence. Expression detection, subcellular localization, and functional transmission are distinct levels of evidence. Preserve uncertain routes explicitly and test plausible alternatives at the relevant anatomical location. [R1, R9]

This also applies to electrical coupling, cotransmission, and local modulatory effects. They may be important, but “the graph is missing a mechanism” is not sufficient justification to activate that mechanism everywhere. Admit it where a specific measurement or intervention makes it discriminating.

### 10.6 Do not make chemical detail synonymous with computational value

A reduced variable can summarize many reactions while preserving the relevant causal experiments. Conversely, a detailed reaction model can fail behavior because its output circuit is silent or its cue representation is unstable.

Add spatial and chemical resolution only where eliminating it loses an observation the project intends to explain. This is the most plausible way to make the reconstruction both deeper and tractable.

---

## 11. The “single recipe” intuition: what I agree with and what I would change

I agree with the useful part of your intuition: a complicated biological system can depend on a relatively small set of causal organizing principles. There is no need to treat learning as inscrutable merely because its implementation is chemical. A silicon model can represent electrical and biochemical state transitions without being made of the same molecules.

What does not follow is that adding the right list of ingredients to an anatomical graph will automatically produce the right organization. Wiring, operating points, localization, eligibility, feedback, and access to stored information determine how the ingredients interact.

One-shot learning also starts from structure. In this project, the connectome and the chosen sensory representation are already powerful prior organization. Learning a new association on that substrate is not learning everything about the world from one observation. That is not a criticism; it is the condition under which a strong one-shot result becomes understandable.

My preferred working “recipe” is therefore:

> A stable and discriminative address for an experience; a local condition that permits a selective write; a teaching pathway that represents the relevant outcome or mismatch; an information-bearing state protected from most irrelevant writes; and a retrieval/update pathway that accesses that state when appropriate.

This is a hypothesis about useful organization, not a claim that five boxes solve all cognition. Each box can be implemented in more than one way, and some biological mechanisms may serve more than one function.

The engineering target should also be finite and useful. No finite-state device can remember arbitrarily many independent associations exactly forever. Continual learning needs a favorable allocation, retention, generalization, and adaptation trade-off—not zero forgetting at unlimited load.

The immediate scientific opportunity is to discover the smallest causal model that survives the conflicting experiments already assembled in this repository. More breadth is not currently the limiting ingredient. **A complete, correctly tested path from experience to selective change to later useful behavior is.**

---

## 12. Final recommendation and confidence

**I agree with the project direction and much of the remaining roadmap. I do not agree with proceeding as though steps 1–12 now constitute a validated substrate on which learning will emerge merely by finishing 13–19.**

The recommended change is a dependency-aware reorder, not a wholesale rewrite:

**Correct the assays → test the step-12 odor-entry configuration → establish functional output and the behavioral baseline → repair causal induction → distinguish local persistence from circuit retrieval → close the autonomous teacher → expand.**

The highest-confidence conclusions are that the current biochemical intervention vocabulary is insufficient, two assay descriptions do not match their implemented inputs, the present affine rule contracts learned distinctions, and the available step-12 odor entry deserves immediate follow-through.

The most promising but still uncertain mechanism is selective eligibility combined with accessible persistent information and appropriate neural feedback. The evidence does not yet tell us whether a minimal successful implementation needs a local latent synaptic state, a distributed trace, or both.

A convincing next result would not be “the simulation looks more brain-like.” It would be a named candidate that improves old/new/lure behavior, preserves appropriate adaptation, predicts a held-out perturbation, and explains exactly which earlier failure it repaired—with its full state and compute cost visible.

---

## Appendix A. Independently executed checks

The review executed small standard-library calculations, not the repository simulator:

| Check | Result | Scope |
|---|---:|---|
| Equal starts under shared KC/compartment affine updates | Maximum difference 0.0 after 100 generated update steps. | Confirms the algebraic equality invariant in a standalone construction. |
| Ceiling-rescaled starts and affine updates | Maximum normalized difference 0.0 for ceilings 8, 16, and 32. | Confirms the stated homogeneity under the specified scaling assumptions. |
| `0.98778 ** 4` | 0.9520086935 | Arithmetic using a rounded repository-reported read factor. |
| `0.98778 ** 96` | 0.3071722244 | Same qualification. |
| Read-factor half-life | 56.3751 reads | Same qualification. |
| Read-factor e-fold at 25 s/read | 33.8883 min | Same qualification. |
| `0.9986 ** 96` | 0.8741579770 | Background factor alone, not the joint model. |
| Background-factor e-fold at 25 s/step | 297.4107 min | Same qualification. |

These checks support mathematical interpretations. They do not reproduce the biological datasets, verify the full GPU kernel, or establish a new learning result.

## Appendix B. Repository source map

All links below refer to the reviewed commit, not a moving branch. Original-source line ranges describe the inspected sections where useful; function names identify the key findings.

**[R1] Roadmap and reported outcomes:** [`to-do.md`](https://github.com/Skyway1111/Learn2Fly/blob/85ce80cbdab6fb1553151f5e83e28bfd1d84e358/to-do.md). Read across steps 1–19, with particular attention to steps 9–12 and remaining steps 13–19. Source of simulation outcome numbers and proposed follow-through commands.

**[R2] Learning rule and architecture:** [`plasticity.py`](https://github.com/Skyway1111/Learn2Fly/blob/85ce80cbdab6fb1553151f5e83e28bfd1d84e358/plasticity.py), inspected sections covering constants, transduction, event integration, `Rule` initialization and `apply`; [`architecture.md`](https://github.com/Skyway1111/Learn2Fly/blob/85ce80cbdab6fb1553151f5e83e28bfd1d84e358/architecture.md). Source of the distinction between observable messenger states and efficacy-driving updates.

**[R3] Integrated validation status:** [`research/validation/status.md`](https://github.com/Skyway1111/Learn2Fly/blob/85ce80cbdab6fb1553151f5e83e28bfd1d84e358/research/validation/status.md), inspected first 210 requested lines. Source of limitations of the shared physiology identity; not an independently rerun scorecard.

**[R4] Persistent execution:** [`session.py`](https://github.com/Skyway1111/Learn2Fly/blob/85ce80cbdab6fb1553151f5e83e28bfd1d84e358/session.py). Snapshot, restore, fork, execution, and input-stream handling.

**[R5] Persistence experiments:** [`persistence.py`](https://github.com/Skyway1111/Learn2Fly/blob/85ce80cbdab6fb1553151f5e83e28bfd1d84e358/persistence.py), inspected lines 1–450. Key functions: `history`, `postsynaptic_block`, `fast_gap`, `matched_block`, `interference_block`, `recovery_block`, `dopr2_block`.

**[R6] Protocol geometry:** [`learning.py`](https://github.com/Skyway1111/Learn2Fly/blob/85ce80cbdab6fb1553151f5e83e28bfd1d84e358/learning.py), inspected lines 1–165. `Geometry`, `RECORD`, `HANDLER`, and stimulation definitions.

**[R7] Interference, gating, and state accounting:** [`interference.py`](https://github.com/Skyway1111/Learn2Fly/blob/85ce80cbdab6fb1553151f5e83e28bfd1d84e358/interference.py), inspected lines 1–425. `Runner.background`, `voltage_probe`, `gate_forms`, `Fly`, and `budget`.

**[R8] Bank and cascade comparisons:** [`bank.py`](https://github.com/Skyway1111/Learn2Fly/blob/85ce80cbdab6fb1553151f5e83e28bfd1d84e358/bank.py), inspected lines 1–195 and 360–540. Compartment definitions, matching assumptions, `branch_rows`, `Cascade`, and `cascade_block`.

**[R9] Mechanistic research record:** [`research/learning/mechanisms.md`](https://github.com/Skyway1111/Learn2Fly/blob/85ce80cbdab6fb1553151f5e83e28bfd1d84e358/research/learning/mechanisms.md). Used to trace primary sources and identify already recognized limitations. Some referenced studies were not independently re-digitized or fully accessible during this review.

**[R10] Step-12 run manifest:** [`research/assets/bundles/lobe-step12.json`](https://github.com/Skyway1111/Learn2Fly/blob/85ce80cbdab6fb1553151f5e83e28bfd1d84e358/research/assets/bundles/lobe-step12.json). File hashes, model identities, and environment; not the underlying raw results.

**[R11] Artifact availability:** [`.gitignore`](https://github.com/Skyway1111/Learn2Fly/blob/85ce80cbdab6fb1553151f5e83e28bfd1d84e358/.gitignore) ignores `/data/`. A direct request for `data/lobe-step12.log` at this commit returned 404.

**[R12] Comparison-model survey:** [`research/methods/published-models.md`](https://github.com/Skyway1111/Learn2Fly/blob/85ce80cbdab6fb1553151f5e83e28bfd1d84e358/research/methods/published-models.md). Used to identify existing project comparators and avoid presenting them as missing recommendations. Its performance/availability statements are not independently re-benchmarked here.

## Appendix C. Primary research supporting the main mechanistic recommendations

The summaries in the main text are deliberately narrower than the full papers. Access dates were September 17, 2026. Publication dates, not search-index dates, determine the chronology.

**[P1] Handler et al. (2019).** *Distinct Dopamine Receptor Pathways Underlie the Temporal Sensitivity of Associative Learning.* Cell. [DOI: 10.1016/j.cell.2019.05.040](https://doi.org/10.1016/j.cell.2019.05.040). [Full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC9012144/). Used for the causal interpretation of timing and receptor-pathway constraints.

**[P2] Himmelreich et al. (2017).** *Dopamine Receptor DAMB Signals via Gq to Mediate Forgetting in Drosophila.* Cell Reports 21:2074–2081. [DOI: 10.1016/j.celrep.2017.10.108](https://doi.org/10.1016/j.celrep.2017.10.108). [PubMed](https://pubmed.ncbi.nlm.nih.gov/29166600/). Abstract and indexed primary-paper material verified; PMC full text was intermittently blocked. Used for receptor-versus-coupling distinctions, not a precise in-vivo concentration calibration.

**[P3] Pribbenow et al. (2022).** *Postsynaptic plasticity of cholinergic synapses underlies the induction and expression of appetitive and familiarity memories in Drosophila.* eLife 11:e80445. [Full text / DOI](https://elifesciences.org/articles/80445). Figure 3 and its experimental controls are central to the assay correction.

**[P4] Yang et al. (2026).** *Creating true and false memories from forgotten information in Drosophila.* Nature Neuroscience, published July 30, 2026. [DOI / full text: 10.1038/s41593-026-02381-2](https://www.nature.com/articles/s41593-026-02381-2). Used for reminder duration and the need to distinguish latent information from its retrieval; not treated as proof of a unique local molecular store.

**[P5] Manoim Wolkovitz, Tunc, et al. (2026).** *A voltage-dependent switch underlies efficient yet specific learning and memory.* Current Biology 36:954–967.e4. [DOI: 10.1016/j.cub.2026.01.014](https://doi.org/10.1016/j.cub.2026.01.014). [Full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC12948350/). A direct biological and computational comparator for the gating hypothesis.

**[P6] Felsenberg et al. (2018).** *Integration of Parallel Opposing Memories Underlies Memory Extinction.* Cell 175:709–722.e15. [DOI: 10.1016/j.cell.2018.08.021](https://doi.org/10.1016/j.cell.2018.08.021). [Full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC6198041/). Supports distinguishing extinction from indiscriminate erasure.

**[P7] Aso and Rubin (2016).** *Dopaminergic neurons write and update memories with cell-type-specific rules.* eLife 5:e16135. [Full text / DOI](https://elifesciences.org/articles/16135). Supports compartment-specific objectives rather than demanding universal retention from each compartment.

**[P8] Benna and Fusi (2016).** *Computational principles of synaptic memory consolidation.* Nature Neuroscience 19:1697–1706. [DOI: 10.1038/nn.4401](https://doi.org/10.1038/nn.4401). [Author preprint, titled *Computational principles of biological memory*](https://arxiv.org/abs/1507.07580). Used as a coupled-state computational hypothesis, not established fly biochemistry.

**[P9] Francés et al. (2026).** *Aversive learning hijacks a brain sugar sensor to consolidate memory.* Nature 654:476–484; online March 25, 2026. [DOI: 10.1038/s41586-026-10306-z](https://doi.org/10.1038/s41586-026-10306-z). [PubMed](https://pubmed.ncbi.nlm.nih.gov/41882363/). The verified abstract supports the specific consolidation/internal-state recommendation; no claim to independently reproduce all molecular results.

**[P10] Hervas et al. (2020).** Orb2 functional-amyloid work, [PubMed record supplied by the repository](https://pubmed.ncbi.nlm.nih.gov/32165583/). Mentioned through [R9] as an existing candidate, not independently analyzed in full in this review.

**[P11] Jiang and Litwin-Kumar (2021).** *Models of heterogeneous dopamine signaling in an insect learning and memory center.* PLoS Computational Biology 17:e1009205. [Full text / DOI](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1009205). Used for the heterogeneous teaching-signal comparator and the distinction between a population mode and a universal single-neuron error code.

**[P12] Sun et al. (2018).** *A genetically-encoded fluorescent sensor enables rapid and specific detection of dopamine in flies, fish, and mice.* Cell. [Full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC6092020/). Used to motivate explicit sensor observation dynamics, not to equate sensor kinetics across preparations.

**Additional repository-cited datasets:** Hige, Zhao, Ichinose, and the PN/ORN/central-complex studies remain important to implementation. Their numerical values in this review are attributed to the repository where I did not independently re-extract the original experimental data. The full central-complex, vision, and embodiment literature was not exhaustively audited here.
