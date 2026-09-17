# Local learning mechanisms and biological constraints

Reference for candidate KC-to-MBON plasticity and its experimental constraints.
As of step 2 a candidate rule is implemented, the [timing rule](timing-rule.md). No continual-learning result is.
Electrical transmission, biochemical modulation, persistent efficacy, and memory expression are distinct modeled operations.
[Experiments](experiments.md) defines their tests. [Representation](representation.md) records the abstraction limits.

## Timing and dopamine receptors

Measured biology: Handler 2019 links forward and backward pairing to opposing gamma-4 KC-to-MBON plasticity.
DopR1-associated cAMP reflects coincidence. Forward and backward pairing can produce comparable cAMP.
DopR2-associated G-alpha-q signaling and ER calcium distinguish event order.
DopR1 loss removes forward-pairing depression and leaves weak potentiation.
DopR2 loss produces depression under both forward and backward pairing.
G-alpha-q inhibition prevents potentiation.
The knockout comparisons use forward +0.5 s and backward -1.2 s on Handler's axis, "ISI (s)
[DAN start - KC start]": positive is KC first, forward, depression; negative is DAN first,
backward, potentiation. The digitized curve and the rule it constrains are in the
[timing rule](timing-rule.md).

Candidate reduction: two opposing local contributions, or another state representation that preserves those interventions.
A signed timing curve is not a molecular explanation merely because its branches are named after receptors.
A single KC trace multiplied by instantaneous dopamine cannot respond to dopamine that ended before KC activity.
An online rule needs a dopamine-dependent state or equivalent history.
It cannot receive an experiment's forward/backward label or future event time.

The internal cAMP and ER-calcium signals supply tests in addition to the final weight change.
[Handler 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC9012144/)

Measured biology: Handler's dopamine trace is GRAB-DA1m fluorescence, whose own off constant
is 0.7 s in cells and about 3 s in slices under electrical stimulation. A decay read from it
is an upper bound on clearance until a sensor model is applied.
[Sun 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6092020/)

Measured biology: Vickrey 2013 measures transporter-mediated dopamine uptake in Drosophila
larva and shows that the diffusion assumption changes the inferred kinetics. Saturable uptake
is plausible; the adult mushroom body's 100 ms low-level constant is a declared model value.
[Vickrey 2013](https://doi.org/10.1021/cn400019q)

Measured biology: Handler shows that forward and backward pairing release equal dopamine, and
did not compare tonic with phasic release. His DANs were driven by five 100 ms ATP pulses on
P2X2 with no spike count reported, so one spike per pulse is the model's assumption. The
[tonic-writing record](tonic-writing.md) carries the consequence.

Measured biology: the receptors' dopamine sensitivities sit an order of magnitude apart and each
has more than one pathway. DAMB reaches half its Gq response at 56.7 nM against dDA1's 0.61 uM
at Gs, raises cAMP at about half dDA1's level, and "signals primarily through GqG at low levels
of DA". The model reads one dopamine variable through one curve on every branch, so it carries
neither ([induction](induction.md)).
[Himmelreich 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC6168074/)

Receptor identity: Handler's DopR2 is Dop1R2, DAMB, a D1-like receptor and Berry 2012's
forgetting receptor. Hiramatsu 2025's Dop2R is the D2-like receptor, enriched at synapses and
regulated dynamically beside Dop1R1 in the same neurons. The similar labels name different
receptors, so evidence tables use the unambiguous name.
[Hiramatsu 2025](https://doi.org/10.7554/eLife.98358.3)

## The causal chain as implemented

Four stages separate dopamine from an expressed efficacy. The working rule, `plasticity.RULE`,
models some transitions mechanically and represents others by fitted gains. The table names
which, so that a new state enters only where an intervention shows the boundary is wrong.

| Stage | In the rule | Kind |
|---|---|---|
| Dopamine delivery | A DAN spike adds `Compartments.dose` to `D` on its compartment's KC rows; `D` clears saturably at `km`, `vmax` | Mechanistic form, constants fitted; a pulse unit is a normalised population pulse, not a concentration |
| Receptor and transduction state | The KC trace `k`, the coincidence integral `k D`, and the cascade `D -> G -> IP3` at `tau_i` | Mechanistic form; the receptor arms delete a branch each |
| Induction | Depression `exp(-eta_a * coincidence)`, potentiation `exp(-eta_e * IP3)` at a KC spike | Fitted gains on Handler's two pins; no explicit induction machinery |
| Expressed efficacy | `w` per pair and compartment, clipped to `[0, W_MAX]`, mixed linearly into the kernel's factor | Presynaptic, one variable; no postsynaptic state |

`camp` and `er` are observables fitted to Handler's Fig 5 shapes. `er` is incremented after the
potentiation factor is applied and decays without reading anything back, and no update reads
`camp`. A messenger intervention the rule can predict only by refitting `eta_a` and `eta_e`
names the state the reduction lacks, roadmap 9's row 2. Pribbenow 2022's postsynaptic
requirements are row 4: one presynaptic efficacy can express "not dependent on postsynaptic
spikes" but not "entirely presynaptic storage".

## KC-to-MBON transmission and postsynaptic scope

Measured biology: Hige's gamma-1pedc protocol pairs a 1 s odor with four 1 ms light pulses at 2 Hz.
The first pulse starts 0.2 s after odor onset.
Backward pairing presents odor 0.5 s after the last light pulse.
Forward pairing reduces odor-evoked spikes by 80 +/- 5.7% and EPSC charge by 90 +/- 3.7%.
The recordings are in vivo whole-cell, so the flies' own PPL1 activity was present.
Fig S4C: the CS+ stays depressed at 10, 20, 30 and 40 min after one pairing, n 6, while the
CS- is not significantly depressed at 30 and 40 min. Fig S2D, digitized by `build_hige.py`:
one 1 ms light pulse fires a PPL1-gamma1pedc cell 16.2 times on average (n 4, 12.4 to 18.5),
and on S2A's ten trials the burst's last spike falls 238 ms after the pulse, 13 spikes on the
first pulse and 10 to 11 on the next three. One such pulse gives robust CS+ LTD with the CS- at
20 +/- 6.3% (Figs S6F to S6I).
These are measured outputs, not a universal per-contact update fraction.
LTD survives postsynaptic spike blockade.
The same short protocol fails in alpha2sc, where 1 min odor and 120 light pulses induce LTD.
Pre-pairing odor pulses are separated by 25 s, normally 3 to 10 trials, usually five, to establish baseline.
The measured KC somatic odor code and intrinsic excitability do not explain the gamma-1pedc response suppression.
This is a protocol-specific stability result, not lifetime fixed coding.
[Hige 2015](https://www.janelia.org/sites/default/files/Labs/1-s2.0-S0896627315009824-main.pdf)

Measured biology: Pribbenow 2022 identifies postsynaptic nAChR alpha5 requirements for appetitive induction.
Alpha2 and the scaffold Dlg contribute to expression and later memory.
The appetitive and aversive requirements differ.
A presynaptic-only model is therefore an initial reduction, not a universal biological conclusion.
Postsynaptic calcium plasticity can be induced with dopamine and acetylcholine while bypassing
KC output: an explant under TTX, focal acetylcholine onto the M6 dendrites with optogenetic PAM
dopamine, no KC axonal calcium and no KC release, and alpha2 knockdown blocks it (Fig 3h).
Blocking KC output during training abolishes appetitive memory and leaves aversive memory
intact. [Persistence](persistence.md) maps each intervention to an operation.
[Pribbenow 2022](https://elifesciences.org/articles/80445)

## Activity and selective modification

Measured biology: KC axonal mAChR-B affects calcium and dopamine-evoked cAMP.
Manoim 2022 supports lateral muscarinic modulation with subtype differences.
It does not identify a slow potassium conductance at every anatomical KC-to-KC contact.
[Manoim 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9613607/)

The 2026 voltage-switch study distinguishes strong reliable KCs from weak unreliable responders.
Depolarization reduces receptor activity, permitting effective learning in active cells while suppressing inappropriate modification elsewhere.
The oocyte GIRK assay measures receptor behavior, not a native KC-to-KC membrane conductance.
The study also includes a computational model, so reproducing its general mechanism alone is not a novel result.
[Manoim Wolkovitz 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC12948350/)

Candidate comparison: absent, constant, and voltage-dependent modulation at matched coding and initial acquisition.
If eligibility is exactly zero in every inactive KC, a receptor multiplier cannot further protect those cells.
Such a model may encode specificity by construction and make the receptor experiment uninformative.
Weak unreliable spikes can still generate off-target updates in a spike model.
The required check is whether the model represents the experimentally relevant weak or basal signal.
An axonal calcium or biochemical state separate from somatic spikes enters only when an intervention requires it.
The write-location measurement records changes in strongly recruited, weakly recruited, and unrecruited synapses.

## Compartment diversity and active forgetting

Measured biology: Aso and Rubin compare DAN-specific training requirements, decay, capacity, and updating.
Those differences constrain compartment-specific learning rules.
They do not identify arbitrary fitted time constants as the molecular cause.
Gamma1pedc forms an aversive memory when its DAN fires within 30 s after odour onset and an
appetitive one when the DAN precedes the odour by 20 to 60 s. Its capacity is one odour where
alpha1's is at least two. Hige's backward null tests a 0.5 s gap in the same compartment.
[Aso and Rubin 2016](https://elifesciences.org/articles/16135)

Measured biology: gamma-lobe DANs are never silent in vivo. Their activity fluctuates with
locomotion and state, with flailing raising gamma2/gamma3 and quiescence raising gamma4/gamma5.
Every gamma MBON excites or inhibits DANs in every compartment, and DAN activation alone
changes KC-evoked MBON responses within minutes. Movement explains part of the variance and
upwind pursuit the rest, so ongoing dopamine writes during behaviour. A tonic rate is a
required assumption of any retention experiment, not an optional one.
[Cohn 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4732734/),
[Zolin 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8556349/)

Measured biology: Berry 2012 is the tonic-dopamine forgetting constraint. One trial, 1 min of
odour with 12 shocks at 90 V, tested at 3, 6, 16 and 24 h. Blocking dopamine-neuron output for
40 min or more after training raises the 3 h score; 20 min of stimulation brings it to zero.
damb (Dop1R2, Handler's DopR2) mutants keep more at 3, 6 and 24 h with normal acquisition, which
dDA1 (Dop1R1) carries. Ongoing MP1 and MV1 activity is reported with no rate and no time
constant. `learning.TONIC` declares the rate assumption, the [bounded rule](bounded-rule.md)
records its consequences, and [persistence](persistence.md) maps each operation to a rate.
[Berry 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC4083655/)

Measured biology: nitric oxide cotransmission in a subset of DANs diversifies retention and updating.
NO can oppose dopamine, shorten retention, and facilitate updating.
This supplies a candidate discriminator between dopamine-only state and an additional signaling branch.
It does not require adding an arbitrary forgetting constant to every compartment.
[Aso 2019](https://elifesciences.org/articles/49257)

Vrontou 2021 records distinct baseline and stimulus responses across six PPL1 types.
`build_vrontou.py` supplies calibrated Figure 4 rates. Placais 2012 reports sustained calcium
oscillations associated with consolidation. Those oscillations do not pin a spike rate.
The [bounded-rule record](bounded-rule.md) owns the tonic assumptions and their consequences.
[Vrontou 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8612741/),
[Placais 2012](https://pubmed.ncbi.nlm.nih.gov/22366756/).

## Feedback, extinction, and recovery

Measured biology: in alpha'3 the odour's own PPL1 response depresses the active KC-to-MBON
synapses. The MBON's response to a repeated odour falls by half on the second exposure and by
80% within seven, recovers within an hour, and the DAN itself is the teacher with no external
reinforcement. Novelty habituates itself.
[Hattori 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5806120/)

Measured biology: extinction of an aversive memory needs PAM output during re-exposure, driven
by the avoidance MBONs' feedback onto gamma5 DANs. It writes a parallel appetitive memory in
M6 while the original depression in MVP2 remains. Omission is learned, not erased.
[Felsenberg 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6198041/)

Measured biology: Felsenberg 2017 identifies different MBON-DAN pathways for reward-memory extinction and reconsolidation.
Reward omission can recruit an opponent memory that neutralizes preference.
This supports error-dependent re-evaluation, not a universal teacher that becomes silent after acquisition.
[Felsenberg 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5392358/)

Dylla 2017 reports changed DAN cue responses during trace conditioning without the expected outcome or omission changes.
The negative result is specific to that measurement and protocol.
It limits a universal prediction-error claim without excluding error coding in other circuits.
[Dylla 2017](https://www.frontiersin.org/journals/neural-circuits/articles/10.3389/fncir.2017.00042/full)

Measured biology: Yang 2026 uses mild single-trial aversive conditioning.
A 1 min paired odor and shock is followed by 45 s clean air and 1 min unpaired odor.
Expression becomes undetectable after 24 h, but context-and-odor reminders can restore it, including one week later.
The reminders are three 1 min presentations of the paired odour 15 min apart in the training
chamber: performance runs -0.408 immediately, -0.048 at 24 h without them and -0.219 after
three, and a smooth tube, darkness, a novel odour or context alone all fail.
Recovery requires appropriate reminder inputs and PPL1-alpha'2alpha2 DAN activity during reminders.
A behaviorally neutral MBON-alpha2sc pathway carries a silent-trace constraint distinct from
the expressed pathway, absent 1 min after training and present at 6 h, so both traces begin at
training and differ in when they establish.
Protein-synthesis blockade, ricin in Kenyon cells, prevents later recovery.
The findings do not identify two timescales inside one synapse, and Yang reads the two traces
as parallel rather than transferred. The precise recovery signal is unresolved.
[Yang 2026](https://www.nature.com/articles/s41593-026-02381-2)

## Molecular persistence and consolidation

Computational result: interacting fast and slow synaptic variables can improve retention during continuing writes.
That establishes a candidate mechanism, not the exact fly equations. Its variables exchange information in both
directions, so a bank of independent stores at different timescales is a different model;
[representation](representation.md#state-sufficiency-and-molecular-abstraction) compares them.
[Benna and Fusi 2016](https://www.nature.com/articles/nn.4401)

Measured biology: MBON-alpha1 sends part of its output onto PAM-alpha1 dendrites, and blocking
PAM-alpha1, MBON-alpha1 or alpha/beta KCs for one hour immediately after odour-reward training
impairs 24 h memory, while the same block at 22 h does not. A memory's expression drives its
own consolidation through a recurrent MBON-to-DAN loop in its compartment.
[Ichinose 2015](https://elifesciences.org/articles/10719)

Measured biology: Orb2's assembled state regulates protein synthesis and supports a mechanism for enduring molecular change.
A persistent state may outlast the calcium or cAMP transient that initiated it.
Orb2 simulation is not a prerequisite for the first conditioning experiment.
[Hervas 2020](https://pubmed.ncbi.nlm.nih.gov/32165583/)

Measured biology: Francés 2026 links brain sugar sensing to thyrostimulin, KC Lgr1 signaling, metabolism, and long-term consolidation.
Some shorter-term and massed-training memories are spared by the relevant knockdowns.
This is a specific consolidation and internal-state discriminator, not a prerequisite for immediate acquisition.
A reduced consolidation gate can be tested before molecular metabolism is simulated.
[Francés 2026](https://www.nature.com/articles/s41586-026-10306-z)

## Molecular interference constraints

Measured biology: Zhao 2023 dissociates proactive and retroactive interference by interval and molecular perturbation.
Proactive interference is significant through 15 min but not from 20 min: his index falls from
75.0 with no first task to 48.8, 50.4, 54.5, 59.2 and 64.4 at 0, 5, 10, 15 and 20 min, and a
first task in a different context costs nothing.
Retroactive interference remains significant across the tested 0 to 60 min intervals.
Rac1 manipulations alter retroactive interference without the corresponding proactive effect.
CSW-Raf-MAPK supplies the contrasting pathway constraint: overexpressing CSW in gamma neurons
abolishes proactive interference while single-task learning and 3 h memory stay intact, so the
state that carries it is not the stored strength ([persistence](persistence.md)).
Naming two fitted decay constants after these molecules does not explain the dissociation.
[Zhao 2023](https://elifesciences.org/articles/83516)

## Anatomical and expression limits

The existing fast KC-to-KC route is zero, with anatomical contacts retained.
The original route audit counted these contacts as 63% of a KC's excitatory input under transmitter-only signing.
The traced circuit contains 33,915 calyx KC-to-KC contacts, about 3% of 1.15M total.
Li 2020's cited 12% concerns the share of KC calyx input, a different denominator.
Axonal muscarinic evidence does not by itself establish the calyx route's strength.
An atlas join is a prior on receptor kind, never a physiological zero.
At a 50% detection cutoff, the joined atlas misses mAChR-B despite detecting it in 24% of a/b and 16% of gamma cells.
KC classes also carry nicotinic alpha5, alpha6, beta1, Rdl, GABA-B-R1, and shakB in the reported join.
Expression alone does not place receptors at calyx versus axonal contacts.
The circuit mapping and contact census are in [mushroom-body circuit](../mushroom-body/circuit.md).
