# Evidence and comparison rules

## Types of statement

| Label | Meaning |
|---|---|
| Observation | A recorded biological quantity with its study, preparation, protocol, and uncertainty |
| Model result | Output from a specified graph, dynamics, input, observation model, and run |
| Assumption | A value or reduction introduced without direct identification by the relevant experiment |
| Hypothesis | A proposed mechanism with an unperformed discriminating test |
| Historical result | An earlier configuration's measured output, retained to explain model selection |
| Superseded interpretation | An inference rejected by later evidence, with the reason recorded |

Objective prose retains these distinctions. An untested explanation does not become an
observation when its wording is changed. Historical run outputs remain unchanged; an error
in arithmetic, units, attribution, or reporting is corrected beside the relevant evidence.

## Identity and experimental frame

Record graph release and selection, source revision/hash, live rules, input protocol,
observation model, precision, seed count, and censoring. Module-level tables can change the
model while `Params` remains unchanged. `model_identity.py` records these inputs.

Bundle a headline result after its report: `python model_identity.py --bundle <label>
<log> <tables...>` writes `research/assets/bundles/<label>.json` with each file's SHA-256,
the identity and rule lines the log printed, the seed count and the environment.
`--check <label>` recomputes the digests. The files stay under the ignored `data/`, the
manifest is versioned, and the record cites its label. An instrument a record or a required
check invokes lives in the repository, never under `data/`.

Record sex, age, genotype, temperature, saline, junction-potential convention, recording
site, holding current, and input history when the source supplies them. MaleCNS is one male
specimen; physiology often comes from other specimens and preparations. A missing field
remains unknown, and uncertainty does not identify a particular compensating mechanism.

Somatic voltage, synaptic-site voltage, and spike-initiation voltage are distinct variables.
Current amplitude, integrated current, voltage peak, spike count, and calcium fluorescence
are distinct observables. Match both axes and trial windows before judging agreement.

## Calibration and prediction

Choose model alternatives and prediction bounds before inspecting their evaluation condition.
Data that selected a mechanism are development evidence even when no numerical optimizer
used them. Preserve a new condition or intervention after the model is frozen.

A solved parameter remains an inferred quantity. Its biological interpretation requires
matching the relevant preparation and checking another observable. An extreme solved leak
identifies inconsistency in the assumed drive and membrane model, not one unique cause.

Evaluate errors against experimental reproducibility. Simulation seeds measure variability
under modeled stochastic inputs; they are not independent animals. A digitized mean trace
does not supply the distribution of individual-animal peaks or kinetics.

## Interventions

Acute silencing and receptor blockade retain each cell's reference intrinsic properties.
A new biological preparation can have a new reference, explicitly stated.
Separate transmitter-wide output deletion from receptor-selective pharmacology.
Match stimulation modality: prescribed spikes, injected current, light conductance, and
natural sensory input are different interventions.

An intervention that rescues a result identifies an effective manipulation. Causal
attribution requires an additional observable or perturbation that distinguishes alternatives.
Mechanisms known to coexist can be tested jointly, with controlled comparisons to identify
their contributions. A failed joint intervention does not identify the failed component.

An intervention's scope is part of its contract. A recording preparation is one family's row
(`teaching.reversal`, `kenyon.preparation`). A network constant is a separate declared arm.
The block prints the population each reaches (`teaching.scope`). A cell-level override
enters when a recording needs one. A reversal or conductance solved from one current at one
hold is conditional on the other unknown until a second hold or an independent measurement
fixes it. Diagnostic probes taken before and after a learning event draw their inputs from a
named stream, `Session.run(key=...)`, so a drift control checks the match rather than
subtracting a difference.

## Anatomy and model resolution

Keep anatomical contacts separate from effective transmission and learned efficacy.
A transmitter label does not identify the receiver's receptor, compartment, or state.
Atlas expression is a prior, not evidence that an unobserved receptor or route is absent.
One graded neuron can have spatially restricted activity; a point unit is a reduction.

Nulls specify the property changed. A shuffle preserving sparse expansion tests individual
assignments, not whether sparsity is useful. Report input-strength changes, laterality,
duplicate edges, self-loops, and realized rewiring. Compare fixed-parameter sensitivity and
equal-budget refitting separately.

## Learning

Define one shot by cue duration, reinforcement pulses, and permitted later experience.
Distinguish acquisition, retention, expression, reversal, recovery, and generalization.
Measure actual synaptic changes alongside behavior or MBON response.
Compare retention at matched initial acquisition and count all persistent state in the budget.
Diagnostic probes use separate snapshot branches when they can alter learning.

Fixed sensory coding is an initial experimental condition, not a lifetime biological law.
Readout weights can interfere even when representations remain fixed. Test a continuing
stream and representation drift separately. Cross-circuit rule transfer is a hypothesis;
experimentally constrained circuit differences remain informative results.
