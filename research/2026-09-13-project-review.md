# Research review: physiology, chemistry, and continual learning

Review of commit `799686f`, the research results, all ten handoff documents, the current
implementation, and primary literature checked on 2026-09-13. No simulations were rerun.

The direction is sound, but step 9 is not ready to implement as written. Its strongest claim,
that the gain wall identifies absent self-regulation, exceeds the experiments. Two proposed
data corrections also embed new, unverified mechanisms. Start local learning now, while
repairing the physiological experiments that will constrain its baseline circuit.

## Findings

| # | Severity | Location | Issue | Evidence | Fix direction |
|---|---|---|---|---|---|
| 1 | High | [to-do.md:175](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/to-do.md:175) | KC-to-KC modulation is being converted into a generic inhibitory current. | Manoim identifies axonal mAChR-B effects on calcium and dopamine-evoked cAMP. This does not identify a slow potassium conductance on every KC-to-KC contact. | Remove unsupported fast excitation in the supported axonal pathway. Represent its modulation separately and test its voltage dependence. |
| 2 | High | [to-do.md:180](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/to-do.md:180) | The proposed universal GABA-B calibration is unsupported. | Wilson and Laurent's PN result differs sharply from LNs. A voltage-response fraction is not a conductance fraction. Their 1.5 to 2.5 s interval is an analysis window. | Constrain receptor effects by target population and matched impulse/blocker experiments. Bring presynaptic inhibition into the antennal-lobe comparison. |
| 3 | High | [to-do.md:187](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/to-do.md:187) | A mean firing rate does not identify two physiological parameters. | Many threshold-distance and inhibitory-gain combinations produce the same mean rate. Changing threshold does not directly change leak resistance. | Compare one controller at a time against independently constrained physiology. Test perturbation recovery as well as its endpoint. |
| 4 | High | [to-do.md:173](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/to-do.md:173), [to-do.md:195](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/to-do.md:195) | The proposed withheld physiology is partly calibration evidence. | The 13-family resistance data determine the proposed free intercept. Existing thresholds and Kenyon failures already inform model selection. | Label these development checks. Reserve new preparations, families, stimulus combinations, or interventions for independent evaluation. |
| 5 | High | [kenyon.py:147](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/kenyon.py:147), [kenyon.py:209](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/kenyon.py:209) | The KC/APL benchmark still differs from its experiment. | It stimulates many KCs together for a single-KC target and forces spikes into graded APL. Nonzero-seed probes are also paired with spike counts reconstructed using seed zero. | Match holding potential and stimulus modality, stimulate individual KCs, and carry actual probe identities into the observation table. |
| 6 | High | [connectome.py:114](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/connectome.py:114), [lif.py:214](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/lif.py:214) | Cropping a circuit changes its cells' inferred physiology. | `subgraph` recomputes anatomical input counts from retained edges. The resistance rule then increases resistance. Cropping also removes background and feedback inputs. | Preserve anatomical denominators and declared cell rules. Supply and document boundary input before local calibration. |
| 7 | High | [gpu.py:199](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/gpu.py:199), [to-do.md:213](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/to-do.md:213) | Persistent learning and contact-local state are not represented yet. | Each GPU call creates fresh state. The loaded graph aggregates contacts into pre/post counts and has no contact compartment locations. | Support a continuous session or explicit resumable state. Use connection/compartment state first, and obtain contact coordinates before making bouton-level claims. |
| 8 | High | [to-do.md:213](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/to-do.md:213), [to-do.md:220](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/to-do.md:220) | Handler and Hige are being combined too literally. | Handler motivates a reduced opposing-pathway rule. Hige's roughly 80% reduction is MBON spiking in gamma-1pedc, not per-contact strength in gamma-4. | Separate model reduction, measured observable, and transfer between compartments. |
| 9 | High | [research/gain-wall.md:159](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/research/gain-wall.md:159), [fit.py:75](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/fit.py:75) | The gain-wall explanation is stronger than the evidence. | The model already has conductance saturation, inhibition, reset, refractoriness, and depression. The search ignores failed trials and has unresolved trials. | Report the observed stability-responsiveness tradeoff. Compare candidate causes locally before another broad search. |
| 10 | High | [to-do.md:261](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/to-do.md:261) | Continual learning lacks its own early acceptance test. | Timing-dependent conditioning does not test retention during subsequent learning. | Add sequential acquisition, interference, reversal, and retention to step 10, before central-complex transfer. |

The top three changes are to preserve receptor-specific meaning, repair the physiological
experiments before adding a controller, and make sequential learning an immediate target.

## What the project has established

| Result | Supported interpretation | Limit |
|---|---|---|
| CPU, Brian2, and CUDA parity reported in the tests and logs | There is a usable numerical foundation for comparing models. | Agreement between implementations does not validate shared biology. This review did not rerun parity. |
| Signing previously unclear neurons and correcting loom drive changed the outcome | Input and annotation errors can dominate a seemingly dynamical failure. | A passing reflex gate does not identify the mechanism. |
| 131 candidates tied at zero objective | The acceptance intervals stopped ranking acceptable candidates. | This is not evidence that 131 biological brains were reconstructed. |
| Optic-lobe polarity agreement 0.741 over 43 types | Signed anatomy contains predictive information. | The graded improvement on a different, common 39-type comparison is only three repaired labels and one new error. |
| KC summation slope 0.847 against 0.85 | A limited input-combination observable is compatible with the model. | This does not validate KC excitability or APL feedback. |
| Propagation predictions and type-preserving null ties | Type-level organization explains part of the measured propagation. | Individual wiring and quantitative transmission dynamics remain insufficiently validated. |
| The conductance model remains red | The current combination of assumptions has serious physiological inconsistencies. | Additional detail has exposed constraints, not automatically increased fidelity. |

The strongest research narrative is therefore about learning which measurements constrain
which mechanisms. The dangerous recurring step is promoting a successful rescue into a
unique causal explanation. Depression permits MN9 firing under a cap in one probe, while
other physiological requirements still fail. That establishes a useful intervention,
not the necessity or sufficiency of a homeostatic rule.

The saved `real conductance` study contains 107 COMPLETE, 61 FAIL, and 32 RUNNING trials at
review time. Its best completed trial, 197, matches `PARAMS`, objective 1.8586885963.
The nominal budget of 200 is not 200 completed, informative evaluations. The current summary
of 93 over-cap trials needs reconciliation with this database state.

## What the chemistry changes

An anatomical acetylcholine contact does not specify one computational operation. Its
effect depends on the receptor, target compartment, membrane state, and downstream pathway.
Manoim's 2022 experiments support axonal muscarinic modulation of KC calcium and cAMP,
with subtype differences in receptor expression. They do not warrant replacing all KC
contacts with one inhibitory conductance. [Manoim et al., 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9613607/)

A particularly relevant extension is the 2026 mAChR-B voltage-switch study. It supports
stronger suppression of plasticity in inactive KCs and relief of that suppression in active
KCs. This distinguishes activity selection from plasticity selection. Compare absent,
constant, and voltage-dependent lateral modulation at matched baseline coding, scoring
trained and untrained odors. Its conditioning evidence is not a demonstration of lifelong
one-shot retention. [Manoim Wolkovitz et al., 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC12948350/)

GABA requires similar care. Wilson and Laurent report that picrotoxin removes about 46% of
the PN hyperpolarization but 98% in LNs. The retained voltage fraction cannot directly set a
conductance fraction when reversal potentials differ. Their late analysis interval does
not measure a receptor decay constant. Use their response traces to constrain a reduced
model, with uncertainty. [Wilson and Laurent, 2005](https://wilson.hms.harvard.edu/sites/g/files/omnuum8421/files/wilson-lab/files/wilsonlaurent2005.pdf)

Presynaptic GABA-B suppression of ORN output is established and varies across glomeruli.
That mechanism belongs in the immediate antennal-lobe comparison because it controls the
input driving the observed instability. Its effect cannot be reproduced simply by adding
potassium conductance to downstream neurons. [Root et al., 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC2539065/)

Chen's 2026 paper offers a useful coherent KC/APL electrophysiology benchmark, including
current-step methods and APL membrane measurements. It also connects sleep loss to increased
SK-mediated APL afterhyperpolarization, reduced KC inhibition, and impaired separation of
similar odors. Adding adaptation to an inhibitory neuron can therefore increase activity
downstream. Calibration should use control physiology; the sleep and SK interventions can
challenge state-dependent predictions. [Chen et al., 2026](https://eprints.whiterose.ac.uk/id/eprint/239294/1/1-s2.0-S0960982226002058-main.pdf)

## What homeostasis can and cannot explain

Homeostatic compensation is a serious hypothesis. Baines demonstrates intrinsic compensation
in developing motor neurons, and Apostolopoulou and Lin demonstrate compensation after
prolonged APL overactivation. The latter also find little compensation after loss of APL
inhibition. A universal controller that restores every perturbation would miss that
asymmetry. [Baines et al., 2001](https://pubmed.ncbi.nlm.nih.gov/11222642/),
[Apostolopoulou and Lin, 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7368247/)

Abdelrahman and colleagues show that compensating variability can improve a mushroom-body
model and identify compatible anatomical correlations. Their equalized activity concerns
responses across odors. It does not establish that every adult cell regulates spontaneous
spikes toward an exact family target. [Abdelrahman et al., 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8670477/)

For the proposed controller, a single equation constrains two unknowns:

`mean_rate_i(threshold_distance_i, inhibitory_gain_i, input_history) = target_i`.

An update rule chooses one solution using its initial conditions, bounds, and relative update
rates. The target alone does not identify that solution as biological. Resting rates also
cannot serve unchanged as averages over an arbitrary mixture of rest and stimulation.
A zero-Hz target applied during sensory experience may suppress a useful evoked response.

Keep fast transmission, adaptation over repeated activity, and slower homeostatic changes
distinct. A frozen homeostatic endpoint can test a developmental initialization hypothesis.
It cannot establish online recovery or explain continual learning by itself. Measure
resistance under a specified current-step protocol, rather than renaming fitted threshold
distance as effective resistance. Compare physiological initializations with and without a
controller before deciding whether the controller is necessary.

Continuing to change KC excitability can also change which cells represent an odor. Stored
KC-to-MBON weights may then be read by a different representation. Establish learning with
fixed coding first, then test whether slower regulation preserves memory under input drift.
The controller and learning rule must eventually work together without erasing useful cues.

## A mechanistic hypothesis for efficient learning

My working hypothesis is a combination of reliable representations, selective modification
of synapses, and persistent state on more than one timescale. This is a testable synthesis,
not a claim that the general learning problem is solved.

| Function | Candidate physical implementation | What the model must predict |
|---|---|---|
| Represent a cue reliably | Sensory normalization, selective KC recruitment, local APL feedback | Repeated-odor reliability and overlap between similar odors |
| Mark recently relevant activity | Local calcium and second-messenger dynamics | Dependence on cue/reinforcement order and delay |
| Restrict which synapses change | Compartmental dopamine and receptor-dependent plasticity gating | Strong acquisition without inappropriate generalization |
| Retain useful information | Persistent synaptic efficacy and compartment-dependent stability | Memory after intervening experiences |
| Revise or forget selectively | DAN/MBON feedback and history-dependent plasticity | Reversal, extinction, and interference as distinct effects |

Handler supports opposing dopamine-receptor pathways, but a two-trace rule remains a reduced
model. Hige's approximately 80% effect measures MBON spikes in gamma-1pedc; integrated EPSC
charge fell approximately 90%. Neither is a universal per-contact update size.
[Handler et al., 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC9012144/),
[Hige et al., 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4674068/)

The acquisition-retention tradeoff is itself biological. Aso and Rubin find different
compartments with different acquisition, updating, and storage properties. Extinction can
recruit an opposing memory rather than erase the first. Appetitive memory also has documented
postsynaptic receptor requirements, so a presynaptic-only interpretation should remain
provisional. [Aso and Rubin, 2016](https://elifesciences.org/articles/16135),
[Felsenberg et al., 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5392358/),
[Pribbenow et al., 2022](https://elifesciences.org/articles/80445)

Zhao provides a direct sequential-learning target. CSW/Raf/MAPK and Rac1 manipulations
dissociate proactive and retroactive interference. Single-task learning can remain intact
while interference changes. A model that only changes acquisition strength cannot assume
it explains these effects. The paper identifies perturbation constraints, not a unique
molecular state equation. [Zhao et al., 2023](https://elifesciences.org/articles/83516)

## Revised experiment order

| Order | Work | Discriminating result |
|---|---|---|
| 1 | Repair KC/APL stimulation, holding potential, observations, and probe identity. Re-anchor resistance as calibration. | Matched current-step and synaptic responses agree together. |
| 2 | Compare local antennal-lobe and KC/APL models with receptor-specific effects and explicit boundary drive. | Unitary responses, sustained drive, inhibition, and recovery distinguish competing causes. |
| 3, in parallel | Establish persistent mushroom-body sessions and a Handler-constrained learning rule. | Acquisition and timing/receptor perturbations at fixed baseline physiology. |
| 4 | Compare plasticity specificity mechanisms and sequential experience. | Learn A, then B, retain both where appropriate, reverse A selectively, and measure interference versus odor overlap and interval. |
| 5 | Compare physiological initialization against bounded homeostasis. | Predict recovery time course, physiological endpoints, and known failures of compensation without refitting each perturbation. |
| 6 | Extend across compartments and into closed-loop central-complex learning. | Shared local-rule principles transfer while circuit-specific physiology remains explicit. |
| 7 | Integrate whole-CNS predictions and a body when sensory feedback becomes the question. | Preserve local intervention predictions while explaining behavior through the modeled pathways. |

For sequential tests, preserve learning state between experiences. Use identical snapshots
for diagnostic probes when the probe itself could change memory. Report acquisition,
retention of earlier cues, inappropriate generalization, reversal, and forgetting separately.
Define one-shot as a specified sensory/reinforcement event, not an ambiguous training session.
Begin with appetitive conditioning. Later matched aversive protocols retain their identity;
an appetitive analogue is a new prediction, not a replication of their evidence.

For implementation, preserve anatomical counts independently of effective transmission.
Add only the receptor routes and compartment states the selected experiments require.
Do not allocate molecular state on every whole-brain contact before showing why that
resolution changes a prediction. Numerical parity remains essential, but learning also
requires a meaningful continuation check: splitting the same experience must preserve the
state and outcome, including delayed events and stochastic input generation. Replace the
fixed one-second baseline with a stationarity check when slower states are introduced.
Separate recording limits from integration limits, since a cumulative spike cap depends on
run duration and batch size as well as activity.

## The two goals and the evolutionary intuition

The two goals need different scoreboards. Fly reconstruction asks whether one constrained
model predicts recorded voltages, activity, and interventions across circuits. Continual
learning asks what information survives while new information is acquired, and which local
mechanisms explain that behavior. A strong result on either can advance the other without
requiring the entire brain to work first.

The timing is favorable: MaleCNS v1.0 provides brain and VNC together. But anatomy does not
contain the complete physiological state or learning history of its specimen.
[MaleCNS project](https://male-cns.janelia.org/)

My inference is that compact causal rules are plausible, and carbon supplies no demonstrated
obstacle to implementing the mechanisms examined here in code. This does not imply that
their sufficient state variables are already known. Nor does evolution establish a single
easy recipe: the learning animal already inherits sensory organization, circuit structure,
and molecular machinery. One experience can update a prepared system without constructing
its representations from scratch.

Sparse expansion and selective associative updates already have computational continual-
learning precedents. The research opportunity here is to explain the fly's specific
interventions and learning limits, then test which principles transfer beyond its existing
representations. [Shen et al., 2021](https://arxiv.org/abs/2107.07617)

Greater detail than any previous work is not yet an established claim. Existing compartment
models are more detailed locally, and flyvis already predicts many visual responses.
Define the intended advance as joint anatomical, physiological, and learning prediction at
explicit resolution. Connectome-constrained inference also has theoretical support for using
selected recordings to constrain unobserved dynamics.
[Lappalainen et al., 2024](https://www.nature.com/articles/s41586-024-07939-3),
[Beiran and Litwin-Kumar, 2025](https://www.nature.com/articles/s41593-025-02080-4)

## Dismissed concerns

- A type-preserving null that learns is not a failed control. It can test dependence on
  individual assignments while preserving a useful coding architecture.
- A failed broad fit does not prove the model class has no solution. It can still justify
  replacing physiologically contradicted assumptions.
- Molecular fidelity does not require simulating every molecule. Reduced states are useful
  when they preserve the causal effects and interventions being claimed.
- Local conditioning does not need a complete body. A closed-loop map-learning claim does
  need the relevant feedback, which can initially be provided by a minimal environment.
- The conductance model's red verdict is not evidence against computational realization.
  It identifies failures of this implementation and calibration under these experiments.
