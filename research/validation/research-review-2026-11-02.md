# Research review at 906953b5, 2026-11-02

The dated source for the [roadmap](../../to-do.md)'s order after step 14R. The question was
whether the roadmap reaches a functionally complete simulated fly: sensory, internal-state and
action mappings, learning and causal structure matching the fly's at a declared grain. Two
independent reads of the revision, one by Claude and one by Astra, were written before either saw
the other's, then reconciled. Every claim below that names the code, the data or a record was
checked here. No simulation was rerun.

## Verdict

The order of [2026-09-19](research-review-2026-09-19.md) is a strong mushroom-body learning
programme with the whole-brain goal at its tail. Its milestone is one pathway, one learning
circuit and one readout. Completing it could still leave a set of validated circuit experiments
with no integrated individual that works across sensory conditions, internal states and
competing behaviours. On the mapped feeding screen the reference sits below its comparison model.

## What each read provided

| Read | Strongest contribution | Where it thinned, by the other's account |
|---|---|---|
| Claude | The feeding-screen regression against Shiu's own model; parameter identification that cannot scale past hand pins; unit class (graded transmission, electrical synapses) as a block that tuning cannot remove | Proposed the screen's score as whole-brain integration; a differentiable simulator and a brain-wide gap-junction prior before any failure required them; a starved preparation the source does not state |
| Astra | No completion gate for the whole fly; action selection outside the model; the sensory front bypassed; no step owning internal state; 22 before 21; Hige's gamma1pedc observable is not a gamma-4 efficacy | First order stayed depth-first on the mushroom body; underweighted identification at scale |

They agree that the roadmap needs a completion contract above the learning milestone, that the
functional floor is diagnosed first, and that identification, transmission classes, the
mushroom-body repairs and the body interface then run concurrently.

## Claims checked here

| Claim | Check | Verdict |
|---|---|---|
| Shiu's model scores about 0.83 on the mapped screen | Supp Table 3's 50 Hz MN9 columns against `heldout.parquet`'s 99 screen rows, positive if either MN9 fires | Held: 9 of 13 positives, 83 of 86 negatives, balanced 0.829; left MN9 alone 0.840. [Held-out](heldout.md) |
| The reference fails the screen by silence | `data/heldout-20.log` | Held: screen 0.538 on six seeds, MN9 at 0 Hz under 12 of 13 positives; grooming 0.500 with JO-F driving aBN1; Ir94e undefined, the 20 Hz sugar control silent |
| The repository has diagnosed this class of failure before | [Taste path](taste-path.md) | Held, at earlier model versions: the gain that carries the canonical sugar relays ignites a mushroom-body and central-complex state through antennal-lobe local neurons, PNs and the Kenyon cells' 63% self-input, and the inhibition fitted against ignition silences the relays the held-out assays test |
| Shiu's screen used starved flies | The preprint's methods, PMC10187186 | Not held. Screen flies sat 48 h on molasses with 0.4 mM retinal and no stated deprivation; the Ir94e rows are water-satiated; only Fudog's imaging is food-deprived, 18 to 24 h |
| Most neurons are visual | `neurons.parquet` superclass | Held: `ol_intrinsic` 89,390, `visual_projection` 9,201, `ol_sensory` 4,114, `visual_centrifugal` 563 of 165,122 |
| The VNC is missing | The same table | Not held: `vnc_intrinsic` 13,151, `vnc_sensory` 6,365, `vnc_motor` 708, `descending_neuron` 1,314 |
| The behavioural choice is computed outside the model | `benchmark.learned` | Held: `stats.norm.cdf` of a z-scored MBON05 and MBON11 sum |
| Looming input is not computed forward | `encoders.rates` | Held: LC4 and LPLC2 rates are deconvolved from target GF voltage components |
| The graded optic-lobe model runs in the kernel | [Architecture](../../architecture.md#boundaries) | Not held: a separate experiment |
| The roadmap identifies parameters at scale | [To-do at e1c4b24e](../../to-do.md), [inference](../methods/inference.md) | Not held: steps 1 to 14R pinned about ten cell types figure by figure; 19B searched only the mushroom body's unidentified constants |

## Gaps and whether the 2026-09-19 order closed them

| Gap | In that order |
|---|---|
| No test that one model with continuous state passes the combined repertoire | No. Track A was met circuit by circuit; step 18's tasks were never pooled and had no transitions between them |
| The feeding screen below Shiu's model | 13B, last among the numbered steps |
| Identification that scales: shared parameters, observation models, ensembles on withheld perturbations | No |
| Graded transmission and electrical synapses as unit classes | No. The graded model stayed a probe; the GF path's electrical output was named in [embodiment](../methods/embodiment.md) only |
| Action selected and executed by neurons | Partly, steps 17 and 18, whose gate is a dependence that an external controller can satisfy |
| Forward sensory computation | Partly, step 16, after the transfer steps |
| Internal state and natural reinforcement | No step owned either; the teacher's entry is light on the DAN membrane |
| Learning's generalisation beyond the selected protocol | 19C in one sentence |

## The order, and why

The completion contract comes first because no later step can be accepted without it. It is
cheap: the scorecards exist and need one command, one identity and a frozen withheld set. The
functional floor comes second because every whole-brain claim and every transfer step stands on
signal reaching motor neurons. The comparison is matched rather than bisected. Shiu's model and
the reference differ in graph, sex, CNS territory, mapping, dynamics and protocol, so no
controlled before-and-after exists: Shiu on his own graph, his recipe on MaleCNS, the reference
on MaleCNS and, where feasible, the reference on his graph, with features added back one at a time.

Identification, transmission classes, the mushroom-body repairs and the body interface then run
concurrently, since none waits on another and each has its own gate. Identification is piloted on
a bounded circuit and transferred to the production simulator before it is scaled. The pilot
uses structured sharing, as flyvis does with 734 free parameters for 45,669 neurons, and its
ensemble still disagrees on responses, so uncertainty is reported and not optimised away.
Mushroom-body step 22 moves before 21 because 14R measured the omission signal as the feedback's
reach times the write's depth. The first closed loop is feeding under a declared state, since it
needs one motor programme, MN9, and no locomotion. Expansion follows, and the whole fly is
evaluated last as one continuous individual.

## Dismissed and narrowed interpretations

| Interpretation | Why it does not follow |
|---|---|
| Shiu's model passes whole-brain integration | It scores higher on one mapped feeding screen. Neither score establishes whole-brain function |
| The neuron count sets experimental priority | Functional dependencies and discriminating evidence set it. The visual count sets the coverage the contract must eventually hold |
| A LIF unit cannot produce visual function under any tuning | A spiking approximation may reproduce behavioural observables while failing the finer causal contract. Graded transmission is required where the declared observations include graded responses |
| A brain-wide gap-junction prior | Chemical adjacency or proximity cannot identify electrical connectivity. Supported routes, uncertain strengths, discriminating interventions |
| 11.7k types need 11.7k fitted parameter sets | Family parameters first, type deviations where evidence releases them |
| Build a differentiable simulator first | A twin is a second model with its own validation burden. It earns its place by transferring a bounded circuit's fit to the production kernel |
| DNs to VNC to MNs to NeuroMechFly is an interface | It is the destination. Motor recruitment, actuator mechanics, sensory encoding and delays each need validation, or a controller hides the mismatch |
| Finish the mushroom body before breadth | The learning track runs beside the floor; its milestone becomes a module of the contract |

## An external review of the reorder

A third review read the reordered roadmap the same day, through biological, neuroscience and
systems lenses. Its citations of 0.825 and 0.614 shared synapses, the native light arm's -0.196,
the 2 ms launch's timing and Shiu's peptide reading of Usnea hold on the records.

| Point | Check | Disposition |
|---|---|---|
| Internal state needs endogenous routes, or step 29 keeps an external switch | Step 13A: a modulatory spike reaches no membrane. Step 28 named no route | Adopted: 28's state acts through named modulatory routes and moves by the loop's own ingestion; 29's transitions come from the model's inputs |
| The kernel has no intrinsic adaptation; the resistance rule starves high-in-degree cells | `lif.py` has no adaptation term. `R_i = R_X_N / in_synapses_i` for every family `R_IN` does not record | Adopted into 24, narrowed: Shiu reaches 0.829 with neither, so the rule is the first suspect and adaptation or brain-wide set points are window-wideners on their own gates |
| Position actuation hides an inverse-dynamics controller | NeuroMechFly v2 drives its leg joints by position ([embodiment](../methods/embodiment.md)) | Adopted: 27 maps motor neurons to force through a muscle model in Azevedo 2020's size order, and a position servo is external |
| Surrogate-gradient fits collapse under the hard threshold | The production kernel batches runs per launch | Adopted in a stronger form: 25 fits gradient-free on the production kernel, and a twin only seeds it |
| Closed-loop runs are host-bound | [Benchmarks](../../benchmarks.md): a 2 ms probed launch, 0.102 ms in the kernel and 0.601 ms on the host | Adopted: 27 measures the tolerated sync interval, and a resident streaming session follows if the tolerance is under a launch |

| Interpretation | Why it does not follow |
|---|---|
| E-PG/P-EN2 train ignition at 0% means no central-complex attractor activity | The row counts runaway runs under intact trains ([propagation results](propagation-results.md)), a pass. Whether a heading bump holds is untested, step 15's question |
| Graded transmission breaks the 1.8 ms delay block | A graded chemical synapse keeps its synaptic delay, so a block that carries voltage traces in place of spike events keeps the invariant. Only electrical coupling has no delay, and 26 adds it on small supported routes |
| The 89,390 optic-lobe intrinsic cells run on sub-millisecond graded release | Which types are graded is a per-type finding; many visual neurons spike |
| MaleCNS's glutamate call is the root of the gamma-4 sign conflict | 13A ran the excitatory receptor route by flipping MBON05's DAN edges (`loop.py`), and neither route reproduces Cohn Fig 3D's four compartments. The conflict is between measurements. A general receptor-signed table is absent; 13B's receptor atlases own it |
| Dendritic saturation is a step-24 repair | Conductance synapses already saturate toward `E_E` at the point, and the PN cable remains step 10's probe |
| Nitric oxide from DANs and serotonin from DPM | Candidates for step 21 when a scored row needs them, under the roadmap's rule for added routes |

## Verification this session

| Check | Result |
|---|---|
| Supp Table 3 scored on `heldout.parquet`'s screen rows | 0.829 either MN9, 0.840 left; recorded in [held-out](heldout.md) |
| `data/heldout-20.log` | Screen 0.538, required 0.583, grooming 0.500, Ir94e 0.500 |
| `neurons.parquet` superclass counts | As above |
| `benchmark.learned`, `encoders.rates`, Shiu's preprint methods | Read |
| The external review's citations | `lif.R_X_N`, `lif.GRADED`, `connectome.MODULATORY`, `loop.py`'s route flip, [benchmark](../learning/benchmark.md), [operating points](../mushroom-body/operating-points.md), [benchmarks](../../benchmarks.md), [propagation results](propagation-results.md) read |
| Simulations, tests | Not run |
