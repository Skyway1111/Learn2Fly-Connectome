# Research review after learning steps 1 and 2

Review date: 2026-09-15. Reviewed revision: `8a257b3fdf9d78c8ff9b5dce4cda3ffb02d3bd9a`.
Scope: the project narrative, learning steps 1 and 2, implementation, neuroscience, chemistry, and proposed execution order.
The review was read-only. Recommendations are proposals, not changes to the [roadmap](../../to-do.md). Recorded results remain in their linked topic documents. Cross-checked the same day on the code, the loaded circuit and the papers. The verified findings with their numbers, and the second pass's own finding, are consolidated in the [timing rule](../learning/timing-rule.md#after-the-freeze-the-two-reviews-cross-checked), and the roadmap's steps 3 and 6 carry them.

## Judgment

Most of the roadmap makes sense, but several dependencies need to move earlier.
Step 1 establishes a useful learning instrument. Step 2 establishes a plausible plasticity rule with successful predictions and important falsifications.
The defensible description is "a frozen candidate rule implemented and tested," rather than "the causal learning rule identified."

The strongest working hypothesis concerns where a memory can be written, what makes that location writable, and how stored information remains accessible as the circuit changes.
Chemistry and anatomy jointly implement those operations. A compact set of mechanisms is plausible, but their joint sufficiency remains untested.

The two project goals need separate evidence. Reconstruction means predicting additional recordings and interventions at a declared physiological resolution.
Continual learning means retaining useful information while acquiring new information under a fixed resource budget.
A mechanism can advance reconstruction without outperforming a simple learning algorithm. An algorithm can improve retention without faithfully reconstructing a fly.

## Findings that affect the next steps

| # | Severity | Location | Issue | Evidence | Fix direction |
|---|---|---|---|---|---|
| 1 | High | [Rule.apply](../../plasticity.py#L279) | Different anatomical compartments share one learned efficacy on a neuron pair. | Compartment contributions are averaged in log space, then the entire edge is scaled, including contacts outside the stimulated compartment. | Compare separately writable edge-by-compartment state. |
| 2 | High | [Timing results](../learning/timing-rule.md) | Unbounded efficacy prevents a meaningful sustained-learning interpretation. | A 10-second cue produces effectively zero efficacy forward and approximately 2.3 million-fold efficacy backward. | Establish bounded induction and dose dependence before retention. |
| 3 | High | [Rule dynamics](../../plasticity.py#L163) | Molecular causal identification exceeds what the implementation demonstrates. | cAMP and ER-calcium variables are observers. Receptor arms remove predetermined update branches. | Compare causal reductions through interventions on intermediate states. |
| 4 | High | [Report verdict](../../learning.py#L681) | The automated conclusion overstates which bounds passed. | HIGE_BOUNDS is unused. Several blocks return None, which counts as success. The log says the bounds hold despite disclosed failures. | Separate execution, individual bounds, and biological failures. |
| 5 | Medium | [Session updates](../../session.py#L85) | Exact trace continuation does not establish convergence of the coupled learning circuit. | Efficacy changes between launches. A toy probe preserves final efficacy while total excitatory conductance changes by about 3% with launch length. | Check currents, spikes, teaching signals, and efficacy together. |

The top three priorities are bounded and spatially explicit writing, causal comparisons with matched observations, and retention under continuing experience against a simple associative baseline.

## What steps 1 and 2 establish

### Step 1 establishes a sensitive transmission assay

Freezing the circuit before adding learning was the right decision. Low variability, linear efficacy-to-charge scaling, and resolution of an 80% efficacy loss at 16.5 standard deviations establish sensitivity.
Selecting MBONs by actual synaptic partners rather than soma hemisphere was necessary.

MBON05 remains silent under the tested commanded patterns. The model's APL inhibition is responsible, and silencing APL restores substantial firing.
The experiment therefore measures changes in excitatory transmission. The connection from those changes to a native output response remains unresolved.
Charge is a legitimate plasticity assay. Preserve it while adding an output-physiology checkpoint before claims about learned circuit function.
The [circuit baseline](../learning/circuit-baseline.md) records these measurements and limitations.

### Step 2 tests a meaningful candidate

The implementation establishes several useful properties.

- The rule consumes activity and elapsed time without a forward or backward trial label.
- Its event-driven equations agree with an independent numerical integration.
- Learned efficacy persists in the session and reaches both kernels.
- Several timing predictions hold.
- Forward depression transfers to another compartment without refitting.

Some agreement follows from construction. Removing either update branch prevents its effect. These checks establish consistency, but receptor observations already motivated the architecture.
Data withheld from a parameter fit are not necessarily independent of mechanism selection.

Transfer results contain different amounts of independent information. Hige's forward reduction is useful.
The CS-minus result is partly supplied by the protocol's one-third overlap. One-third of 79% depression is approximately 26%, near the measured 23%.
That agreement checks the propagation of shared synaptic changes. It does not independently explain how biological representations achieve selective learning.
Uniform dopamine dosing also normalizes a full-compartment pulse to one. It does not independently predict anatomical differences in dopamine sensitivity.

The [timing record](../learning/timing-rule.md) contains failures central to the mechanism.

| Constraint | Model result | Interpretation |
|---|---|---|
| Unpaired reinforcement | Largest reported log change of mean cued-edge efficacy 0.051 against a prediction below 0.001 | Eligibility persists long enough to couple nominally unrelated events. |
| Gamma1pedc backward pairing | Sixfold potentiation where Hige reports a null | One compartment-invariant rule does not explain the transfer. |
| Alpha2sc short pairing | 83% depression where the experimental short protocol is ineffective | Compartment induction requirements are missing. |
| Reversal | Partial recovery of the original response | Opposing updates do not reproduce the complete reversal. |
| Longer stimulation | Efficacy approaches zero or grows without a biological bound | Saturation belongs before sustained-learning interpretation. |

Dose, eligibility duration, saturation, and compartment induction conditions belong near the beginning of the learning program.
They are not exclusively questions about slow forgetting.

### Spatial aggregation changes what local writing means

Suppose half the contacts between a KC and an MBON are depressed tenfold, while half remain unchanged.
Independent contacts transmit `0.5 * 0.1 + 0.5 * 1 = 0.55` of the original total.
The shared-log rule transmits `exp(0.5 * log(0.1)) = 0.316`. It changes the whole connection and produces a different total effect.

A read-only census of all KC inputs to MBON05 found 652 of 1,146 edges span multiple named compartments. Biological spread across those boundaries requires evidence.
A minimal comparison uses one efficacy per neuron pair and anatomical compartment, then sums their conductance contributions.
Untouched contacts retain efficacy one. There is no need for an independent biochemical simulation of every contact to test this distinction.

### Exact trace integration does not make launch length invisible to the circuit

The session holds efficacy fixed during a launch and updates it afterward. The continuation test keeps its output below threshold so efficacy cannot change spikes.
A temporary replay of that circuit produced these results.

| Launch length | Final log efficacy | Sum of sampled excitatory conductance | Peak voltage, mV |
|---|---:|---:|---:|
| Whole experience | -0.213964492 | 543.531 | -48.1675 |
| 17.3 ms | -0.213964492 | 537.495 | -48.2364 |
| 1 ms | -0.213964492 | 527.570 | -48.3498 |

The conductance column is a relative proxy at fixed sampling interval, not charge in pC.
The 2.94% difference demonstrates delayed expression of plasticity. It does not quantify an error in the full learning experiment or establish 1 ms convergence.
Before endogenous activity matters, compare several launch lengths on a near-threshold recurrent circuit with identical external rasters.
Measure currents, spikes, DAN activity, and final efficacy together.

## The overall research narrative

### Anatomy supplies useful predictions

Signed anatomy predicts 32 of 43 optic-lobe polarity labels. Circuit organization carries information about propagation and selected responses.
Some type-preserving shuffles perform similarly to real wiring. Current evidence establishes useful anatomical structure more strongly than the necessity of every individual connection.
Strength changes in a null also complicate an anatomical interpretation. The [null record](nulls.md) identifies the relevant controls.

### Physiology makes the operating state part of computation

Several findings share a common cause: an apparent mechanism problem can be a measurement or operating-condition problem.

- PN soma recordings do not directly measure the distant spike-initiation region. The reduced cable also requires numerical convergence.
- Changing APL compartment structure changed electrical loading. Matching loading weakened the original necessity claim for that compartment model.
- A silent inhibitory neuron cannot communicate a further decrease in firing.
- Matching sparse recruitment does not establish odor reliability or separation.
- Inferring visual input backward from a GF response limits what that response independently validates.

The latest joint physiology row remains mixed. Propagation improves, but held-out balanced accuracy is 0.516.
Weak-sugar and odor responses fail, recovery is imperfect, and all six picrotoxin runs censor.
These remain failures of the joint reconstruction even when individual instruments are useful. [Current scorecard](status.md).

A plausible circuit needs the right resting conditions, interaction types, and measurement interpretation. More biological parameters cannot reliably repair mistakes in those foundations.
For example, ordinary electrical coupling transfers current according to the voltage difference between cells.
Chemical excitation drives the receiving cell toward a reversal potential. Substituting one for the other changes feedback behavior qualitatively.
The eLN evidence identifies a specific electrical interaction, with endpoints and strengths still requiring constraints. [Yaksi and Wilson, 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC2954501/).

### Learning reveals which historical distinctions must survive

The organizing test is state sufficiency. If two histories become indistinguishable in retained model state, the model predicts identical futures under the same input distribution.
If flies respond differently under those conditions, the model discarded a causally necessary distinction.
That test gives a more precise guide to biological detail than the number of molecules represented.

## A mechanistic interpretation of the recipe

### Reliable representations determine which stored information a cue accesses

An odor must recruit a sufficiently repeatable population. Sparse recruitment reduces shared synapses, but average density is insufficient.
The same frequently active KCs could participate in many odors. Even fixed representations interfere when a local update changes shared synapses.
Stable addresses help, but shared addresses still collide. The [representation analysis](../learning/representation.md) gives the overlap calculation and its assumptions.

### Eligibility and local modulation select recent activity

Short-lived biochemical state lets a later outcome modify synapses associated with an earlier event.
Distinct receptor pathways can preserve event order and produce opposing changes.
Handler links dopamine receptor pathways, second messengers, timing, and bidirectional plasticity. The current rule captures a reduction of that organization.
A stronger causal test perturbs an intermediate operation, such as messenger clearance or calcium-release availability, and predicts a new timing or dose response. [Handler et al., 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC9012144/).

The fitted dopamine decay also needs an observation model. It comes directly from GRAB-DA1m fluorescence, although the sensor has its own response kinetics.
Its characterization reports an approximately 0.7-second off timescale. The fitted 1.9-second decay is not independently established as dopamine clearance.
Use a forward sensor model or sensitivity analysis. Subtracting the two timescales would not suffice. [Sun et al., 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6092020/).

### Permission to write can differ from permission to respond

The 2026 mAChR-B study reports a voltage-dependent switch. Receptor activity suppresses inappropriate plasticity in relatively inactive KCs.
Depolarization reduces that suppression in active KCs. This provides a concrete way to combine strong learning with specificity. [Manoim Wolkovitz, Tunc et al., 2026](https://www.sciencedirect.com/science/article/pii/S096098222600014X).

Step 3 correctly compares absent, constant, and voltage-dependent modulation. It needs weak or unreliable activity capable of generating unwanted writes.
If inactive cells have zero eligibility by construction, another protective mechanism has nothing to protect.

### Storage needs bounded dynamics and potentially more than one state

The present log efficacy has unlimited range. Finite receptor populations, release sites, or molecular states motivate bounded alternatives.
An illustrative two-state process is `ds/dt = P(t) * (1 - s) - D(t) * s`, with `0 <= s <= 1` and nonnegative drives.
Potentiating and depressing drives act on the fraction available to change. This is a candidate form, not an identified fly mechanism.
Its value is that saturation and reversal become testable consequences.

Longer persistence may require additional state. Postsynaptic receptor requirements limit a universally presynaptic account of MB memory induction and expression. [Pribbenow et al., 2022](https://elifesciences.org/articles/80445).
Reminder-driven recovery after behavioral forgetting also separates expression from storage. That result does not locate latent information inside a slow synaptic variable. [Yang et al., 2026](https://www.nature.com/articles/s41593-026-02381-2).

### The circuit must determine when to learn and retrieve

Commanded dopamine is appropriate for identifying a local rule. Autonomous learning requires useful teaching signals generated by the circuit.
Internal state can regulate later storage. Sugar sensing and thyrostimulin provide a specific, training-dependent consolidation constraint.
A reduced consolidation gate can test that dependency before comprehensive metabolic simulation. [Frances et al., 2026](https://www.nature.com/articles/s41586-026-10306-z).

The working synthesis is reliable coding, locally eligible synapses, selective permission to change, bounded storage, and context-appropriate retrieval and updating.
Evolution plausibly reuses these operations. One-shot learning nevertheless occurs in a system already shaped by development, evolved circuitry, and prior experience.
One encounter does not construct that machinery from scratch. No established carbon-specific obstacle follows from the mechanisms examined here.
The unresolved question is which reduced states and interactions preserve their causal behavior.

## Application of the requested resources

| Resource | Evidence and access limit | Application |
|---|---|---|
| [Janke, thesis 808](https://digitalcommons.rockefeller.edu/student_theses_and_dissertations/808/) | Public abstract only. Full thesis embargoed until 2026-10-03. hDeltaG activity includes a slow baseline rise, recent-distance-related modulation, leakage, and a sugar-associated reset. | Separate baseline, encoded vector, integration timescale, and reset. Compare recurrent activity, intrinsic state, and short-term synaptic mechanisms. |
| [Avritzer, thesis 837](https://digitalcommons.rockefeller.edu/student_theses_and_dissertations/837/) | Public abstract only. Full thesis embargoed until 2027-05-30. hDeltaA integrates recent traveling direction over roughly 7 to 10 seconds and influences steering in a context-dependent way. | Compare equal current heading after different trajectories, then equal trajectories under different contexts. Separate current state, remembered trajectory, and desired direction. |
| [fly-circuit-exploration](https://github.com/pwang724/fly-circuit-exploration) | Source discovery, spatial mappings, and candidate circuits are useful. Its audit withdraws earlier interpretations, including weak anatomical recurrence excluding activity memory. | Use its synaptic-store proposal as a hypothesis. Require tests separating stored displacement from current direction. |
| [Shen, Dasgupta, and Navlakha](https://arxiv.org/abs/2107.07617) | Sparse expansion and selective updates reduce interference with little machinery. Representations are fixed, targets select output weights, and one pass still uses many examples. CIFAR uses pretrained ResNet features. Weights are bounded, with saturation acknowledged. | Use as a step-4 comparator with matched representations, exposure, outputs, and persistent-state budget. It does not establish autonomous teaching or continual representation learning. |

The thesis methods and figures were unavailable and were not assessed. Their abstracts do not identify the physical storage mechanism.
The continual-learning preprint became the [2023 publication](https://repository.cshl.edu/id/eprint/41202/).

An independent code concern remains in the external repository's [closed-loop readout](https://github.com/pwang724/fly-circuit-exploration/blob/80b94e6608cf927ca2c9f2bbce0577c5a998684c/simulations/closed_loop_routes_tspace.py).
The expression `base = W * ((A_in @ b) + 0.3)` multiplies stored weights by current directional activity.
Uniform stored weights can produce a directional signal even when their stored vector sums to zero.
Equal-displacement experiments with different headings, and return-to-origin tests, would expose that ambiguity. This is an analytical observation, not a rerun of every route.
The [journey-vector presentation](https://github.com/pwang724/fly-circuit-exploration/blob/main/journey-vector/README.md) explicitly describes a scripted hypothesis film.

### Related findings that sharpen the reconstruction goal

Plitt and colleagues report an octopaminergic feedback pathway that supplies localized heading information to presynaptic visual terminals.
Pairing its activation with visual input can induce remapping while local postsynaptic heading-cell activity is silenced.
This resembles the MB's activity-plus-local-modulation organization. The work is a preprint and uses repeated presentations, not a single presentation.
Exact downstream chemistry remains unresolved, and activity-independent postsynaptic contributions are not fully excluded. [Primary text](https://pmc.ncbi.nlm.nih.gov/articles/PMC12724720/).

PFNa neurons can use hyperpolarization-associated T-type calcium spikes to invert a population vector.
This is a concrete case where added cellular detail enables a computation a generic LIF description misses.
The contribution to natural behavior remains less settled. [Ishida et al., 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC12758628/).

## Recommended roadmap dependencies

| Roadmap area | Recommendation |
|---|---|
| Step 2 completion | Describe a candidate rule implemented and tested. Preserve successes and falsifications. |
| Before substantial step 4 work | Resolve bounded induction, compartment aggregation, eligibility-tail sensitivity, and coupled numerical convergence. |
| Step 3 | Keep it next. Measure actual write locations alongside coding and initial acquisition. |
| Steps 5 to 7 | Continue in parallel with learning. Resolve observation geometry, then transmission and input statistics, then the joint antennal-lobe circuit. |
| Step 8 | Retain slow storage, forgetting, and recovery here. Bring immediate saturation and induction constraints forward. |
| Steps 9 to 11 | Add a small central-complex working-memory track and localized octopamine tests. |
| Step 13 | Permit an early minimal angular closed loop for a defined question. Full body mechanics can remain later. |
| Step 15 | Compare competing acceptable models and choose discriminating experiments throughout the project, starting now. |

Define "lower level than before" through a named comparison and a new prediction. Existing connectome models predict useful observables with simplified dynamics. Added detail must explain something those models cannot. [Lappalainen et al., 2024](https://www.nature.com/articles/s41586-024-07939-3).

## Priority experiment

After bounded writing is established, learn A once, learn overlapping B, reverse A, and test whether B survives.
Measure which synapses changed beside the output responses. Use identical representations across rule comparisons and match initial acquisition.
Compare absent, constant, and voltage-dependent write protection across overlaps and intervals.
Probe separate snapshot branches, then increase the association stream at fixed state budget beside the sparse associative comparator.

This separates altered cue representations, overwriting of shared synapses, and changed expression of stored information. An endpoint response alone cannot distinguish them.

## Scope and conclusion

Five focused tests passed, with four deselected, in 5.16 seconds. The run used PYTHONDONTWRITEBYTECODE=1 and NUMBA_DISABLE_JIT=1.
JIT was disabled, so this does not establish fresh backend parity. The command was:

```text
python -B -m pytest -p no:cacheprovider tests/test_plasticity.py -q -k 'event_loop or order_decides or same_record or each_receptor'
```

Temporary probes examined launch-length effects and compartment aggregation. No full learning or whole-brain rerun was performed.
The scratch scripts remained outside the repository at `%TEMP%/learn2fly-learning-audit-20260915.py` and `%TEMP%/learn2fly-contact-audit-20260915.py`.
These scripts are local review artifacts, not repository reproducibility assets. The reviewed code and graph census definitions above bound their interpretation.

Exhaustive molecular simulation, glia everywhere, greater global gain, and a full body before local conditioning have no demonstrated claim to solve the current failures.
The project preserves failed predictions well. Independently writable local state and retention under interference are the strongest next focus for answering a substantive question about continual learning.
