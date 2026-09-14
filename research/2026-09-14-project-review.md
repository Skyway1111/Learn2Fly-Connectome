# Research review: reconstruction, physiology, and continual learning

Astra's review for Matthew, 2026-09-14. Reviewed code: `f18d407942ea3d7542246dbe1591a8ac71f4aa10`.
Code line references below refer to that revision. This document includes the scientific
review and the subsequent probability estimates. Recommendations are proposed, not implemented.

**I would keep both goals, but change the immediate roadmap.** Steps 9efg made meaningful
progress. I agree that 15a fails its physiological targets, but disagree that it has cleared
the synapse and identified dendritic attenuation as the cause. And 10a's sparse recruitment
is promising, but does not yet establish a physiologically correct mushroom-body circuit.

My strongest biological bet remains that efficient learning comes from **selective access to
persistent state**: which activity can modify which synapses, in which compartment, at which
time. The current model loses some of that selectivity by combining signals too early. That
is a tractable computational problem. It does not require invoking anything inscrutable
about carbon.

The review covers the roadmap, all handoffs, research reports, relevant implementation, and
primary literature. Independent reviews examined the antennal lobe, mushroom body, and
numerical implementation. The findings below materially change the conclusions.

| # | Severity | Location | Issue | Evidence | Fix direction |
|---|---|---|---|---|---|
| 1 | Critical to interpretation | [operating.py](../operating.py), line 232. [lif.py](../lif.py), line 399. | Removing ORN input also changes the PN's intrinsic leak. | The no-input probe recomputes leak from the altered spontaneous drive. It changes two things during an ostensibly single intervention. | Derive intrinsic properties in the reference preparation and preserve them during acute interventions. |
| 2 | High | [operating.py](../operating.py), line 255. | The depression comparison uses different observables. | The model measures accumulated EPSP voltage. Kazama measures individual EPSC current amplitudes. Residual slow depolarization contaminates the model's ratio. | Match current, baseline subtraction, glomerulus, and stimulus history. |
| 3 | High | [to-do.md](../to-do.md), line 114. | Gouwens' result does not identify the proposed soma-to-spike-initiation attenuation factor. | The quoted 15 mV is local dendritic voltage, not the somatic EPSP being calibrated. | Compare a point model with a minimal spatial model that distinguishes recording site from spike-initiation site. |
| 4 | High | [kenyon.py](../kenyon.py), lines 197 and 339. | APL's calibration and compartment comparison contain confounds. | Light still forces spikes into nonspiking APL. Each new compartment inherits the whole-cell resistance and membrane constant. | Use graded stimulation and distinguish locality from changed electrical loading. |
| 5 | High | [lif.py](../lif.py), line 804. [gpu/kernel.cu](../gpu/kernel.cu), line 237. | Sessions do not preserve every slow input across arbitrary launch boundaries. | A two-neuron reproduction loses an entire slow input when the CPU experience is split mid-block. GPU code instead applies partial-block inputs early. | Carry pending inputs in persistent state. Test active slow and modulatory pathways across boundaries. |
| 6 | High | [kenyon.py](../kenyon.py), line 163. [to-do.md](../to-do.md), line 258. | The circuit before the rule has not yet constrained the learning circuit's output. | Present benchmarks score KCs and APL, without a baseline gamma-4 MBON response or KC-to-MBON transmission target. | Establish the target MBON's response and dynamic range before judging changes produced by learning. |

**On 9efg, I agree with the narrower conclusions now in the roadmap.** Preserving
conductance through spikes, correcting stimulus and background handling, fixing receptor
conversions, and restricting unsupported controller targets were necessary repairs.

The eLN intervention establishes something substantial: particular assumed recurrent routes
cause ignition in this model. Yaksi and Wilson supply physiological support for electrical
eLN-to-PN transmission in their recorded population. That makes receptor-specific and
route-specific interpretation the right direction. However, extending those observations to
all 150 cholinergic local neurons remains a modeling assumption. So does zeroing an
incompletely characterized eLN-to-eLN route. A stable circuit after deleting transmission is
not yet a reconstructed intact circuit. [Yaksi and Wilson, 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC2954501/)

Setting the controller aside is sensible. Its failure to converge within the tested budget
does not establish that biological homeostasis is unnecessary. Nor does it establish that
this class cannot support a graded operating regime. It establishes that this controller,
with these targets, inputs, and update sizes, did not converge.

I would resist the strongest sentence in Fable's handoff: "the parts the model lacks are
tables, not mysteries." Tables help specify receptors and routes. They do not determine
receptor localization, electrical transfer, biochemical state, or history-dependent effects.
The project's atlas join illustrates this: known KC mAChR-B expression appears in only
16 to 24% of cells under that detection measure. Turning a 50% expression cutoff into
"this route is absent" would discard known biology. Those joins should supply uncertain
priors, not hard physiological zeros. [Route-audit results](route-audit.md), line 195.

**15a's most important finding is a joint constraint failure. Its proposed explanation is
premature.**

The EPSP discrepancy can be reconstructed exactly without adding a mechanism. Using the
actual graph and existing voltage recurrence gives these values.

| DM6 connection and preparation | Contacts | Intrinsic leak | EPSP peak |
|---|---:|---:|---:|
| Median connection used for the pin | 28 | -72.72 mV | 6.19 mV |
| Same connection under the probe's recomputed leak | 28 | -44.8 mV | 3.81 mV |
| Actual probed connection under that probe leak | 40 | -44.8 mV | **5.32 mV** |

The last value reproduces the reported probe. The report attributes its lower amplitude to
a connection below the median. The actual connection has **40 contacts versus a median of
28**. The changed leak explains why the larger connection nevertheless produces the smaller
EPSP. [15a report](inhibition-by-receptor.md), lines 738 to 740.

This is more consequential than a mistaken sentence. The instrument cannot faithfully ask
what happens when sensory input is removed from the same neuron. It silently gives that
neuron a different intrinsic equilibrium. Acute transmitter blockade can encounter the same
problem.

The depression result has a separate ambiguity. Under the implemented resource equations,
the 7 Hz conditioning train followed by the 20 Hz test train gives these approximate ratios.

- Fast-resource tenth over first: **0.49**.
- Combined instantaneous conductance-increment tenth over first: **0.49**.
- Isolated charge-per-event tenth over first: **0.56**.

The reported total-EPSP ratio of 0.72 contains temporal summation. It cannot be read directly
as insufficient synaptic depression. The source measures individual current responses
relative to the preceding baseline, and the model uses a different glomerulus.
[Kazama and Wilson's methods](https://kazamalab.riken.jp/pdf/Neuron_Kazama%26Wilson_2008_supplement.pdf)

There are smaller but relevant problems in the transform. Its "0 Hz" condition supplies no
stimulus and therefore leaves spontaneous firing on. Varying one glomerulus while holding
the rest at baseline also differs from comparing responses to actual odors that activate
several glomeruli. The new whole-odor gate is a better direction, and its failure remains
meaningful. These issues limit the attribution of that failure to one feedforward synapse.
[operating.py](../operating.py), line 394.

**I would not implement the proposed scalar dendritic attenuation as currently justified.**
Gouwens first adjusted distributed dendritic conductances to reproduce somatic recordings.
Their approximately 15 mV local dendritic events collectively produce approximately 6 mV at
the spike-initiation zone. That does not mean a measured 6 mV somatic EPSP should be
multiplied by 6/15. Their spike threshold at that location is an assumption, rather than a
direct recording. [Gouwens and Wilson, 2009](https://wilson.hms.harvard.edu/sites/g/files/omnuum8421/files/wilson-lab/files/gouwenswilson2009.pdf)

There is a useful mathematical constraint here. If attenuation merely multiplies all input
conductances by `a`, and gain `g` is adjusted to recover the same EPSP, the model still
depends on the same product `a * g`. That cannot independently fix excess resting drive.

Spatial modeling becomes informative when it changes the relationship between transient
input, sustained input, somatic observation, and spike initiation. I would compare the point
neuron against the smallest spatial reduction that preserves those distinct quantities.
Full morphological simulation is not automatically necessary.

The next PN experiment should hold intrinsic properties fixed and jointly check current
amplitude and charge, voltage peak and width, intact versus input-removed resting voltage,
and spontaneous voltage fluctuations. Then predict spikes and actual odor responses. The
two-component synapse remains a reasonable hypothesis, but it has not been exonerated.

**10a is an encouraging operating-regime result, with a weaker mechanistic conclusion than
the notes claim.**

The robust statement is that, under the declared surrogate PN drive, replacing whole-cell
APL with neuropil units changes KC recruitment from zero to approximately 3 to 7%.

Three distinctions matter before treating this as the first completed mechanistic success.

First, each of the eight APL nodes inherits the whole-cell 120 MOhm resistance and the same
membrane constant. Under the passive interpretation, that creates eight times the aggregate
leak conductance and capacitance. Spatial isolation and electrical loading changed together.
A whole-cell control matched for effective inhibitory strength is needed to determine how
much of the rescue specifically requires locality.

Second, the direct APL assay still forces spikes into a nonspiking cell. Those events reset
voltage and release transmitter through the spike machinery. The -9.6 mV saturation match
therefore does not establish correct natural graded feedback.

Third, **correct recruitment is not correct representation**. The similar-odor correlation
is Fisher `z = 1.40`, or approximately `r = 0.89`, versus Chen's `z = 0.52`, approximately
`r = 0.48`. That is not a decorrelation pass. The numerical discrepancy needs caution because
Chen measures calcium under a different stimulus and history protocol, while the model
measures raw spikes. It cannot be counted as quantitative agreement.
[10a results](kenyon-cell-benchmark.md), line 390.

I still think local APL is biologically well motivated. Amin directly supports spatially
restricted activity and inhibition. The present eight-region partition is much coarser than
that evidence. Combining thousands of calyx contacts into one voltage erases within-calyx
spatial relationships. Connecting that node to the lobes cannot recover the information
already discarded. [Amin et al., 2020](https://elifesciences.org/articles/56954)

I would separate the two failures currently assigned to coupling.

- Which other KCs become inhibited primarily constrains spatial recruitment.
- Why inhibition remains 500 ms after stimulation constrains temporal persistence.

Passive coupling among identical 20 ms APL nodes supplies no intrinsic
hundreds-of-milliseconds memory. Active circuit dynamics could extend persistence, but that
is another hypothesis. Meanwhile, a slow KC inhibitory route already exists in the
implementation and is not in force. Compare spatial coupling, slow inhibition, and their
combination using the early response, decay, and late offset.

APL axial coupling and intercellular gap junctions can share numerical machinery. Their
biological parameterization differs. An exponential attenuation curve is not itself an
electrical conductance.

**The overall research narrative is a transition from recognizable behavior to increasingly
precise causal constraints.**

The early model demonstrated useful anatomical organization, while the fits showed that
the reflex gate could accept many different internals. Subsequent corrections showed how
wrong stimulation, transmission assumptions, or recording limits could masquerade as a
missing brain mechanism.

Step 7 changed the evidential standard. Recordings exposed errors that behavioral acceptance
concealed. The optic-lobe polarity result, 0.741 over 43 types, remains a clear demonstration
that signed anatomy contains predictive information. The propagation results provide
another, more qualified signal. Their headline balanced accuracy concerns excitation and
nonresponse. Inhibitory predictions remain a separate challenge.

The later work made the model more constrained, but successes cannot be accumulated across
versions as though they all describe one fly. The latest broad physiology row reports
held-out accuracy 0.551, propagation accuracy 0.699, GF R2 0.51, and persistent picrotoxin
failure. That row predates the subsequent 15a changes. The 13-of-17 gate result belongs to
the later model. [Frozen-model results](physiology-by-family.md), line 342.

This calls for a complete model identity: code revision, graph, family rules, route rules,
input specification, and observation model. Logging `Params` alone misses consequential
module-level changes.

There is a repeated methodological trap. A dataset can guide model selection without
appearing in an optimizer. Once a failure selects the next mechanism, that observable is
development evidence. "Never numerically fitted" does not preserve independence. Keep using
those rows, but reserve a new condition or intervention after the mechanism is frozen.

The project has established **anatomical predictive value, useful simulation machinery, and
several diagnosed failures of reduction**. It has not yet established one physiologically
adequate whole-brain model, and it has no continual-learning result yet. That is the current
evidence.

**The small-recipe intuition points toward something plausible, but the useful recipe
probably describes operations, not a list of ingredients.**

| Required operation | Plausible biological implementation |
|---|---|
| Recognize the cue consistently | Sensory normalization and reliable KC recruitment |
| Distinguish cues that should remain separate | Sparse expansion, selective inhibition, and appropriate overlap |
| Mark recently relevant activity | Local calcium and second-messenger traces |
| Permit modification at the right sites | Compartmental dopamine and activity-dependent receptor gating |
| Preserve selected modifications | Persistent efficacy and slower stabilization where required |
| Retrieve, revise, or suppress expression | MBON and DAN feedback and additional circuit state |

The chemically interesting distinction is between **selective firing and selective
modification**.

A cell may fire little yet still undergo inappropriate plasticity. Conversely, a large
learning signal can be safe if its effects are tightly restricted. The recent mAChR-B work
supports stronger suppression of plasticity in inactive KCs, with depolarization relieving
that suppression. The proposed comparison of absent, constant, and voltage-dependent gating
at matched baseline coding is exactly the experiment I would prioritize.
[Manoim Wolkovitz et al., 2026](https://pubmed.ncbi.nlm.nih.gov/41643673/)

Handler gives another specific causal constraint. Opposing dopamine-receptor pathways couple
event timing to different plasticity effects. A two-trace reduction is reasonable, provided
receptor perturbations remove the appropriate branch and predict intermediate responses.
Merely naming the positive and negative halves of a fitted timing curve after receptors
would explain much less. [Handler et al., 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC9012144/)

Persistence needs its own explanation. Calcium or cAMP need not remain elevated for days.
A transient signal can alter machinery whose effects persist. Orb2 provides a concrete
example of biochemical state changing the regulation of protein synthesis and supporting a
potentially self-maintaining process. That supports taking persistent molecular state
seriously, without making an Orb2 simulation a prerequisite for the first conditioning
experiment. [Hervas et al., 2020](https://pubmed.ncbi.nlm.nih.gov/32165583/)

Computational models likewise show how interacting fast and slow synaptic variables can
improve memory retention under continuing writes. They demonstrate a mechanism worth
testing, not proof that flies implement those exact equations.
[Benna and Fusi, 2016](https://www.nature.com/articles/nn.4401)

**The missing representation measurement I would add immediately is how often each KC gets
reused across odors.**

Six percent recruitment could mean a different six percent for each odor, or nearly the
same six percent every time. Those circuits have very different memory capacity.

For a simple illustrative model, let `p_i` be KC `i`'s probability of participating across
independently sampled odors, with mean `q`. Expected overlap between two odor codes is:

```text
sum_i p_i^2 = N * q^2 + N * Var(p_i)
```

At the same population sparsity, uneven reuse increases overlap. This is not a measured fly
law. It identifies why recruitment alone cannot establish useful memory addresses.

I would measure repeated-odor reliability, between-odor overlap, and the distribution of KC
usage across an odor bank. Physiological biases may be useful, so the target is not mandatory
uniformity. The experiment asks whether a few frequently recruited cells carry most
interference.

Then measure **where synapses actually change** during learning. That separates representation
overlap from inappropriate biochemical writing. Finally, measure what survives subsequent
learning.

The recent recovery results make that last distinction unavoidable. Behavior can disappear
while a silent trace remains capable of supporting later recovery. A model equating
forgetting with one decaying weight may miss that architecture.
[Yang et al., 2026](https://www.nature.com/articles/s41593-026-02381-2)

A general test for the right abstraction follows. **If two histories leave the candidate
model in the same state, but flies later respond differently to the same probe, the model
has discarded a necessary state variable.** That is a concrete way to discover missing
biology without starting with an exhaustive molecular inventory.

**I would revise the roadmap around these experiments, keeping learning in parallel.**

1. **Repair intervention and observation semantics first.** Freeze intrinsic properties
   during acute perturbations. Match EPSC and EPSP protocols. Replace forced APL spikes with
   graded stimulation. Fix session continuation. These are prerequisites for interpreting
   mechanisms.
2. **Run the matched PN comparison.** Test point versus minimally spatial dynamics against
   several simultaneous constraints. Keep dendritic attenuation as a candidate, without
   prescribing its answer.
3. **Separate APL locality, strength, and persistence.** Use controls matched for electrical
   loading or effective feedback, local stimulation, and full inhibitory time courses. Score
   odor reliability and overlap alongside recruitment.
4. **Start controlled-input 10b without waiting for every Inada row.** Establish a reproducible
   gamma-4 MBON response, a specified local DAN pulse, persistent plastic state, and an
   unpaired control. Use controlled KC and PAM stimulation to identify the rule. Freeze it
   before transferring to naturalistic odor representations.
5. **Make 10c the next learning test.** Learn A, then B. Test both from matched snapshots.
   Reverse A while retaining B. Vary overlap and interval. Probe recovery after apparent
   forgetting. Define one shot precisely and count all persistent state in the memory budget.
6. **Test transfer and embodiment when they answer a specific question.** Closed-loop
   central-complex learning is a valuable transfer test. A body becomes useful when feedback
   constrains the mechanism.

Three roadmap rules need adjustment alongside that ordering.

The PN-to-KC shuffle should not be required to lose learning "if sparsity carries it." It
preserves sparse expansion and can improve discrimination. Use it to test individual wiring
and ecological structure. Use density and overlap manipulations to test sparsity. The cited
Zheng study itself gives reasons not to expect the real arrangement to win every generic
discrimination task. [Zheng et al., 2022](https://www.sciencedirect.com/science/article/pii/S0960982222009903)

One shared plasticity rule across mushroom body and central complex should be a hypothesis.
Circuit-specific differences are not automatically failures of the project.

The sparse associative baseline should be a comparator, not an adversary that biology must
outperform. Sparse associative methods already mitigate catastrophic forgetting. A fly
reconstruction could match their performance while explaining physiological interventions
they cannot. An algorithmic advance would need a separate performance claim.
[Shen, Dasgupta and Navlakha, 2023](https://repository.cshl.edu/id/eprint/41202/)

**For the first goal, I would define the advance as joint anatomical, physiological, and
learning prediction at explicit resolution.** Local compartment models already go deeper
biophysically, and flyvis demonstrates substantial predictive value from connectome-constrained
models. Combining scale with causal learning fidelity is a meaningful ambition.
[Lappalainen et al., 2024](https://www.nature.com/articles/s41586-024-07939-3)

For the second goal, one-shot acquisition should be understood as updating an already
prepared system. Evolution and development supply much of its sensory organization and
molecular machinery. That makes compact learning rules plausible, but evolutionary history
does not establish a single easy recipe. I see no demonstrated substrate barrier for the
mechanisms examined here. Identifying which reduced states preserve their effects is the
hard part.

My **top three changes** are:

- Repair the simulated interventions before assigning another missing mechanism.
- Establish controlled KC-to-MBON learning while sensory and APL reconstruction continues.
- Measure selective writing and retained information, rather than treating sparsity or
  acquisition alone as continual learning.

I investigated and dismissed several stronger concerns:

- The session bug does not explain the already reported independent odor trials.
- The APL confounds do not show that compartmentalization is unnecessary.
- Numerical parity remains valuable. It verifies implementation within its tested scope.
- A failed controller or a learning-capable shuffled network does not defeat either goal.

What makes this project worth continuing is its growing ability to turn broad questions into
specific interventions. The next leap should come from preserving the right distinctions:
recording site, local signaling, timing, and persistent state. That is where I would put our
effort.

**My subjective probability of an interesting result is about 80%, given another 6 to 12
months of sustained work.** Here, "interesting" means a defensible mechanistic finding that
changes how we understand or model the circuit. These estimates express judgment, not
frequencies inferred from a statistical model.

| Outcome | Subjective probability |
|---|---:|
| A substantial insight worth sharing | 80% |
| A novel result that other neuroscience or learning researchers find useful | 35% |
| A biological mechanism that yields a broadly useful improvement in continual learning | 10% |
| Something approaching the full ambition of explaining how brains continually learn | A few percent |

The strongest reason for optimism is the ability to connect anatomy to mechanism, intervention,
and learning outcome. That gives an idea several independent opportunities to prove itself.
The promising territory is where simplified models erase distinctions biology preserves:
local inhibition, selective plasticity, and different forms of persistent memory.

The biggest risk is spending the entire project repairing physiology without reaching
learning experiments. That is why controlled KC-to-MBON learning should proceed in parallel.

My actual bet is that the project finds something interesting about **how a circuit permits
large, rapid updates while protecting other associations**. Whether that becomes a new
algorithm or a better explanation of the fly is considerably less certain. Either would
count.

**Verification scope.** The scientific review left the repository unchanged at `f18d407`.
Numerical checks used temporary scripts outside the repository. The PN calculation used the
actual graph and existing unitary recurrence. A two-neuron CPU session check reproduced loss
of a slow input across a split: final `gs` was 0.0977751 nS unsplit and zero split. The GPU
partial-block timing issue was identified by code inspection, not a GPU reproduction. The
full simulation suite was not rerun. Creating this review document does not change code,
parameters, results, or the roadmap.
