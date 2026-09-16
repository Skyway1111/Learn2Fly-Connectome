# Representation, interference, and research hypotheses

Reference for the assumptions underlying efficient continual learning.
The proposed operations are reliable coding, local timing, selective modification, persistent state, and controlled retrieval or revision.
Their joint sufficiency is untested in this project.
[Experiments](experiments.md) specifies the falsifiable comparisons.

## Stable coding is a starting assumption

Measured short-protocol stability in Hige supports controlled learning with a fixed code.
It does not establish that a fly never changes its representation.
Fable's 2026-09-14 review proposed permanently fixed addresses as the missing explanation.
The following evidence limits that hypothesis.

Baltruschat 2021 reports input-specific adult calyx reorganization with appetitive long-term memory.
PN bouton and microglomerular numbers change, as do KC dendritic odor-response dynamics.
The changes are associated with consolidation and suppressed by protein-synthesis interference.
These results contradict lifetime immutable sensory addresses without proving deep-network-like representation learning.
[Baltruschat 2021](https://pub.dzne.de/record/157730/files/19426.pdf?subformat=pdfa)

Dylla's trace conditioning changes alpha'/beta' KC odor responses.
Its calcium observation does not establish a particular change of spiking code.
[Dylla 2017](https://www.frontiersin.org/journals/neural-circuits/articles/10.3389/fncir.2017.00042/full)

The 2026-09-13 homeostasis review also identified a model risk.
Changes in KC excitability can recruit different cells and change which stored KC-to-MBON weights an odor reads.
Fixed coding isolates the local learning rule first. Later tests measure retention during slower regulation and input drift.

Abdelrahman 2021 combines a mushroom-body model with anatomical evidence for compensating variability.
Its equalized activity concerns responses across odors, not a measured adult controller for exact spontaneous firing targets.
[Abdelrahman 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8670477/)
Baines 2001 supports intrinsic compensation in developing motor neurons, not unrestricted transfer to adult KCs.
[Baines 2001](https://pubmed.ncbi.nlm.nih.gov/11222642/)
The equation `mean_rate_i(threshold_distance_i,inhibitory_gain_i,input_history)=target_i` does not identify both unknown properties.
An update rule selects a solution using its initial values, bounds, and update rates.
A spontaneous-rate target also does not automatically apply to an arbitrary mixture of rest and sensory stimulation.
A frozen homeostatic endpoint tests initialization. Online compensation requires its own perturbation and time-course comparison.

## Reuse, reliability, and overlap

A mean recruitment of 6% is compatible with different 6% subsets for each odor or the same frequently active cells.
Those representations have different interference and capacity.
The odor bank records each KC's use, repeated-odor reliability, concentration dependence, and irrelevant baseline variation.
Uniform usage is not a mandatory biological target. Systematic biases may encode useful ecological structure.

For independently sampled odors, let p_i be the probability that KC i participates.
With mean probability q, expected shared active cells are

`sum_i p_i^2 = N*q^2 + N*Var(p_i)`.

This is an illustrative model, not a measured fly law.
Unequal reuse increases expected overlap at fixed mean sparsity.
Measured pair overlap also depends on odor correlations and trial reliability.
Prescribed rates, finite counts, and calcium need matched observation models before comparison.

Lin 2014 finds that APL disruption impairs discrimination of similar odors while sparing dissimilar ones.
This supports an overlap-sensitive task rather than one arbitrary active-fraction target.
[Lin 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4000970/)

## Fixed representations still interfere

For fixed code x and a linear readout w, a write for B can change A.

`delta_w = eta*error_B*x_B`

`delta_output_A = eta*error_B*dot(x_A,x_B)`.

No representation changed in this example.
Shared synapses, repeated writes, saturation, and finite persistent state remain sources of interference.
Representation drift is one cause of forgetting, not its exclusive cause.
Selective biochemical protection of weak responders also does not protect every memory that genuinely shares active synapses.

For independent uniform binary subsets of size k among N cells, expected overlap is k^2/N.
Self-overlap is k, so relative interference under a simple local write scales as k/N.
This statement assumes the code statistics and write rule.
It does not guarantee near-orthogonality for any input or provide a universal biological forgetting law.
Identical inputs remain identical. Similar odors may remain strongly overlapping after sparse expansion.

Fable's proposed lifetime load of a few hundred odors had no empirical citation.
The focused source check found no supporting primary measurement.
It is not a biological capacity bound and does not establish negligible interference.
Finite-capacity curves under declared odor statistics replace that unsupported number.

## Anatomical nulls and comparators

The earliest conditioning proposal required real wiring to learn while rewired wiring failed.
The subsequent reviews rejected that universal criterion.
A PN-to-KC shuffle can retain sparse expansion and useful associative storage.
It tests dependence on individual wiring, not the existence of a sparse coding mechanism.

Caron 2013 motivates random-like convergence as a useful approximation.
Zheng 2022 documents structured sampling, so the fly's connectivity is not an independent uniform sampler.
Real anatomical bias need not maximize every arbitrary discrimination benchmark.
[Caron 2013](https://www.nature.com/articles/nature12063)
[Zheng 2022](https://www.sciencedirect.com/science/article/pii/S0960982222009903)

A strength-preserving null retains the declared anatomical quantity and runs on the same effective-rule scheme.
A dopamine-compartment mismatch asks a separate locality question.
Neither null is required to be unable to learn under every possible readout.

Sparse associative algorithms already provide relevant continual-learning comparators.
The 2021 preprint became the 2023 study, not two independent algorithmic precedents.
A reconstruction may match their capacity while explaining physiological interventions they do not represent.
An algorithmic improvement requires a separate matched-budget performance claim.
The budget has two accounts, independent adaptive state and computational cost. Edge-compartment strengths that receive
identical updates from identical starts are not separate degrees of freedom, equal array sizes are not equal capacity,
and diagnostic history must not become an external store.
[Shen, Dasgupta, and Navlakha 2023](https://repository.cshl.edu/id/eprint/41202/)
[Earlier preprint](https://arxiv.org/abs/2107.07617)

## Evolutionary hypothesis and limits

The handoffs proposed that mushroom bodies, vertebrate associative regions, and cephalopod vertical lobes repeat a compact recipe.
That analogy motivates candidate operations. It does not prove independent origin of exactly the same mechanism or its minimal complexity.
The 2026-09-14 version grouped cerebellum and dentate gyrus with the mushroom body and vertical lobe.
An earlier handoff used vertebrate pallium and a speculative neuronal-learning timeline.
Neither the evolutionary count nor the timeline establishes computational sufficiency.

Bidel 2023's octopus vertical-lobe connectome distinguishes the detailed architectures.
Most simple amacrine cells receive one input, with plasticity at that input connection.
The authors propose association modules involving additional cell classes, not just a fixed random mixing layer.
This supports testing operations across architectures while retaining their differences.
[Bidel 2023](https://elifesciences.org/articles/84257)

The first experimental learning event updates a system already shaped by genes, development, physiology, and prior experience.
It does not construct every representation or receptor from scratch.
No demonstrated carbon-specific obstacle follows from the mechanisms studied here.
That statement does not identify the sufficient reduced state or settle consciousness.

## State sufficiency and molecular abstraction

If two histories leave a candidate model in the same state but flies later respond differently to the same probe,
the model discarded a causally relevant distinction.
Pairing order, receptor perturbations, changing internal state, and recovery after apparent forgetting provide such tests.

A compact model may preserve conductances, local receptor-state effects, diffusion or compartment signals, and persistent efficacy.
It need not simulate every molecule.
Conversely, a receptor-expression table does not specify receptor localization, electrical transfer, dose, or biochemical history.
A measured atlas prior is not a complete dynamical model.

The proposed recipe separates the following operations.

| Operation | Candidate implementation | Discriminating observation |
|---|---|---|
| Recognize the cue | Sensory normalization and repeatable KC recruitment | Repeated-cue reliability and concentration transfer |
| Separate cues | Sparse expansion, appropriate inhibition, and useful overlap | Similar versus dissimilar discrimination |
| Retain recent relevance | Local calcium or second-messenger trace | Order and delay dependence |
| Permit local modification | Compartment dopamine and voltage-dependent receptor gating | Update locations and genotype effects |
| Preserve information | Persistent synaptic or circuit state | Memory contrast between matched histories and useful readout against load at a fixed state budget, not passive persistence |
| Express or revise information | MBON-DAN feedback and context-dependent retrieval | Reversal, extinction, reminder recovery, omissions and re-exposure without a trial label |

These are candidate operations, not a claim that all six have been implemented or jointly validated.
Two of them hide a dynamical requirement the anatomy does not show, both hypotheses. Preserving information needs a resting point
set by ongoing activity, so that forgetting is the write rule on background rather than a separate mechanism. Revising
information needs the teacher to fall silent for a predicted outcome, or every re-encounter rewrites at full strength.
The [timing rule's cross-check](timing-rule.md#after-the-freeze-the-two-reviews-cross-checked) measures the first on the frozen rule.
[Tonic writing](tonic-writing.md) then shows the bounded rule has a resting point but no transduction that separates
its own background from reinforcement, so every read under tonic activity is a write. Two further hypotheses follow.
The fifteen compartments differ in tiling cell count, gain, decay and capacity, so the mushroom body may hold a bank
of bounded stores at staggered timescales across anatomy. An independent bank is not the Benna and Fusi cascade, whose
fast and slow variables exchange information in both directions. The discriminating test is a fast and a slow compartment
under one rule form retaining A while learning B at matched total state, against one compartment and against a coupled
multiscale store; a failed bank does not by itself require a protected state. And a memory's expression can teach its own consolidation
and extinction through MBON-to-DAN loops (Ichinose 2015, Felsenberg 2018), so revision and consolidation may be one loop
read at two timescales.
The reconstruction objective requires anatomical, physiological, and intervention prediction at stated resolution.
The continual-learning objective separately requires retained information during new acquisition.
A local success on either objective need not wait for a complete whole-brain model.
