# Mechanistic review after step 14

Reviewed revision `805d24d21fe3fe0c7c42afd31eefdf3f27715cc8`, September 19, 2026. This report recommends changes. It does not change the model, its results, or `to-do.md`. Code locations refer to that revision, relative to the repository root. The review covers the recorded investigations through 14, including 12R, 13A, 19A, and 9R. Step 13B remains open.

## Verdict

**Continue the project, but change the next experiments.** The immediate problem is an incompletely identified learning circuit. More anatomical coverage or additional slow variables will not resolve the present ambiguity. The roadmap already defers most breadth appropriately. Its missing part is an explicit return to the failed mushroom-body assumptions after step 14, instead of treating the diagnostic ranking as a reason to tune MBON05 resistance first.

My leading hypothesis is that useful continual learning requires coordinated sensory discrimination, local induction, selective persistence, and state-dependent teaching and retrieval. The repository has tested parts of this combination, but several tests still prevent the relevant mechanism from operating. This is a hypothesis to discriminate, not a discovered recipe.

The two goals are scientifically coherent. I see no known requirement for carbon-specific chemistry to implement the learning computations at issue. That does not establish that the current variables capture the necessary dynamics. Evolution supplies structured sensory representations, specialized circuits, and molecular machinery before an animal's first learning episode. One-shot acquisition uses those prior capabilities. It need not mean that one universal synaptic rule discovers everything from scratch.

The timing is unusually favorable. MaleCNS v1.0 was released on June 8, 2026, and its paper appeared on September 3. But a wiring diagram does not supply the living brain's receptor distributions, operating state, or rules of change. [MaleCNS project](https://male-cns.janelia.org/). A primary modeling study demonstrates why recordings must constrain dynamics alongside connectivity. Its result supports maintaining admissible parameter ensembles rather than interpreting each fitted scalar as a uniquely identified biological quantity. [Beiran and Litwin-Kumar, 2025](https://www.nature.com/articles/s41593-025-02080-4).

## What the completed work establishes

Completion means that an investigation ran and recorded its outcome. It does not mean that its biological criterion passed. The distinction in [history.md](../../history.md) is correct.

| Work | Supported conclusion | Limit that matters next |
|---|---|---|
| 1 to 4, timing and bounded plasticity | The model can reproduce selected timing relationships with local bounded updates. | Baseline, receptor perturbations, and transfer across preparations do not all hold together. |
| 5 to 7, interference and retention | Shared activity produces shared writing. A stable untrained rest does not protect learned contrasts. | The simple rule contracts contrast during reads and cannot explain all useful retention. |
| 8, 13A, output and feedback | Output strength and circuit gain materially affect observable learning. | Several gains and ionic assumptions remain underidentified. |
| 10 to 12, sensory physiology | The investigations localize concrete PN, synapse, and antennal-lobe failures. | These failures were not repaired by moving the completed steps into history. Several candidate mechanisms remain offline probes. |
| 12R, KC entry | Correcting the reset/threshold inconsistency makes odors reach the learning pathway. | Population recruitment, class order, local APL feedback, and the native operating point remain unresolved. |
| 19A and 9R | One episode changes a fixed output. Persistence candidates separate susceptibility from recoverable content. | Useful acquisition, specificity, retention, and adaptation do not coexist in a validated candidate. |
| 14 | Membrane-generated reinforcement under light reproduces the forced-burst baseline. The current feedback changes writes little. | Forced tonic spikes remain. Natural reinforcement, decisive omission, and adequate opponent updating remain absent. |

The step-14 light arm acquires A at 0.615 calibrated SDs, against 0.608 under the clamp. Its lure ratio is 0.861 and its A-after-B ratio is 0.012. These are changes in a declared neural readout, not measurements of a behaving fly. The absence of a useful learning-dependent teacher is a valid result for this configuration. It is not evidence against biological feedback learning generally. [Step-14 record](../learning/teacher.md).

Here one episode includes four reinforcement bursts of approximately 16 DAN spikes each. It is not a single synaptic event. Preserve that exposure budget when comparing candidates.

## Ranked findings

Severity concerns consequences for scientific inference and future work. Several limitations are already acknowledged locally. The issue is whether the next decision respects them.

| # | Severity | Location | Issue | Evidence | Fix direction |
|---|---|---|---|---|---|
| 1 | High | `learning/retention.py:73`, `core/lif.py:945`, under `learn2fly/` | The teacher cannot suppress its imposed tonic spikes. | `driven=True` inserts each tonic event regardless of membrane voltage. The CPU reproduction preserved identical spike times under strong inhibition. | Establish a suppressible baseline before interpreting absent negative dopamine responses. |
| 2 | High | `learn2fly/learning/teacher.py:824`, `:846`, `:872`, `:900` | The diagnostic ranking compares different effects. | It ranks matched called-cell acquisition, cue-only writes, and raw rewarded writes by absolute size. | Keep the sensitivity tables. Replace their ranking with matched experiments on the failure each mechanism predicts. |
| 3 | High | `learn2fly/mushroom_body/kenyon.py:115`, `learn2fly/learning/loop.py:276` | A recording intervention becomes population physiology. | Inada's injected holding current is represented by changing every KC family's rest/reset. Hige calibration inherits it. | Separate native population parameters from the intervention on a recorded cell. |
| 4 | High | `learn2fly/learning/teaching.py:124`, `:144` | Chloride-only Nernst calculations are treated too much like identified inhibitory reversals. | The chosen MBON value depends on unspecified QX-314 salt, permeant anions, dialysis, and a shared junction correction. | Retain an observation-model bracket and jointly constrain reversal, inhibition, and excitability. |
| 5 | High | `learn2fly/learning/benchmark.py:87`, `:139`, `mushroom_body/kenyon.py:254`, `:285` | Task criteria and sensory assumptions can select the wrong repair. | An untrained lure must score below 0.5. The load is all rewarded. Mixtures and PN saturation remain reduced assumptions. | Separate biological generalization, differential discrimination, and engineering retention. Test information available in the actual trial responses. |
| 6 | High | `research/learning/causal-induction.md:21`, `learn2fly/core/cuda/causal.cuh:91` | The rejected chemistry is narrower than the conclusion suggests. | The selected production form writes from receptor drive and eligibility while cAMP remains a reporter. Relevant downstream coincidence interventions were not tested. | Reopen induction using intervention-distinguishable causal models, not another unconstrained receptor scan. |
| 7 | High | `learn2fly/learning/teacher.py:94`, `research/learning/persistence-candidates.md:133` | Short normalized paths are being asked to decide functional anatomy. | Signed contact-share products omit receiver gain and metabotropic action. The proposed recovery route requires the original teacher. | Test named receptor and recovery pathways. A failed proposed route does not exclude distributed recovery. |
| 8 | Medium | `learn2fly/learning/teacher.py:479` | The blocked feedback arms have different learning histories. | Silencing precedes run-in and acquisition. The second pairing starts at different learned strengths. | Add an acute intact/blocked comparison from the same acquired state, alongside the chronic intervention. |
| 9 | Medium | `research/mushroom-body/kc-frame.md:183`, `:195` | APL loading substitutes for unresolved local physiology. | The working 15 MOhm arm differs eightfold from the reference resistance. Global strength fails the class order and single-KC feedback. | Test a minimal spatial reduction with conserved loading and local physiological targets. |
| 10 | Medium | `to-do.md:81`, `research/methods/published-models.md` | Remaining steps omit explicit return gates and a relevant comparison model. | Failed sensory and learning dependencies sit in topic documents. Huang 2024 directly models interacting memory circuits but is absent from the model catalog. | Add the return sequence below and compare against that circuit mechanism. |

## The immediate teacher result needs a more discriminating assay

The tonic-spike issue is structural. In a minimal CPU experiment, the driven DAN produced five identical-time spikes before and after inhibitory input. Mean voltage fell from -52.0 to -59.85 mV. The imposed events survived. In the full model, inhibition can remove additional endogenous spikes, but cannot erase that tonic raster. Near the imposed baseline, this removes a major way to express an omission response.

The correction is a diagnostic arm with membrane-generated spontaneous activity. A calibrated tonic conductance or current is sufficient to test the issue. It remains an assumed boundary input until its biological source is identified. Match baseline rate and variability, then demonstrate both upward and downward modulation. Recompute the plastic resting state and output calibration because they depend on that baseline.

For acute feedback, first acquire with the intact circuit. Clone the entire acquired state, including resources and plastic variables. Block MBON release in one clone and reuse the input raster. Measure membrane input, DAN spikes, dopamine exposure, and the next weight update. Repeat before learning. This isolates the effect on the next update from the different histories produced by chronic silencing.

The ranking needs a separate correction. M2's called-cell write was deliberately matched, so ranking its small change penalizes successful matching. The context row measures a read without reward, while the resistance row measures a rewarded trial. A large absolute effect also need not improve learning. These tables show sensitivities, not which mechanism is missing.

Do not attribute the small feedback effect to receptor saturation without measuring it. M0 uses `n_hill=0`, a linear dopamine read. A OneKC check at fixed normalization changed log strength by -0.3824, -0.4339, and -0.4874 for 15, 16, and 17 spikes. This isolated check is not the network experiment, but it rules out an intrinsically flat write response near that count. Measure the input-to-spike-to-dopamine-to-write response over a small drive range.

## What is most likely missing for continual learning

The smallest useful division is functional. These roles need not each require a separate new variable.

| Role | Mechanistic requirement | Failure that distinguishes it |
|---|---|---|
| Identify the active input | A sufficiently reliable population pattern, including timing where informative. | Different relevant stimuli become indistinguishable before learning. |
| Select a local write | Recent terminal activity interacts with the applicable receptor and intracellular pathway. | Background activity is modified indiscriminately, or a molecular intervention has no causal effect. |
| Keep useful information | Efficacy, protection, or latent state survives the specified intervening experience. | Relevant distinctions disappear from the complete available state. |
| Control access and updating | Neural pathways combine current evidence, previous learning, and observable context. | Stored information cannot guide the right choice, or prediction and omission produce inappropriate writes. |

My strongest working hypothesis is a failure to coordinate these operations. A compact model can represent them without resolving every molecule. A reduced state earns its place when removing it makes two experimentally distinguishable histories indistinguishable, or removes a required intervention. An extra slow variable chosen only because it lengthens a retention curve does not meet that standard.

### Sensory evidence and an appropriate behavioral question

The benchmark's mixture codes strongly overlap at the plastic outputs. But high correlation is not identical information, and failure of several related learners is not an information-theoretic impossibility proof. Use independent repeated trials to measure whether a diagnostic decoder can distinguish the cues from PN, KC, terminal, and MBON activity. Keep that supervised decoder outside the learning model. Its purpose is to locate information loss, not supply a better controller.

The present sensory boundary deserves priority. `kenyon.pn_rate` implements Olsen's saturating transformation without lateral input. The mixture model assumes dose addition, and its two principal components lack the Hallem dose series used to constrain other odors. The recorded dose-addition assumption raises similar-mixture ORN correlation from 0.689 to 0.960 at the pin. This is substantial uncertainty upstream of every memory comparison. [Dose-model record](../olfaction/dose-model.md). Olsen's full experiment includes population-dependent normalization. That motivates a constrained test, but normalization does not guarantee separation of these particular mixtures. [Olsen et al., 2010](https://wilson.hms.harvard.edu/sites/g/files/omnuum8421/files/wilson-lab/files/olsenwilson2010.pdf).

Do not define every response to an untrained similar odor as false memory. Flies generalize according to sensory similarity. [Campbell et al., 2013](https://repository.cshl.edu/28391/1/Turner%20J%20Neuroscience%202013.pdf). Their choice can also depend on which alternative is available and on stimulus order. [Modi et al., 2023](https://elifesciences.org/articles/80923). Keep the absolute lure score as an engineering stress test, but add the corresponding two-choice discrimination and generalization protocols. Use measured fly behavior to set biological acceptance bounds.

Selective writing should not mean suppressing every weak responder. Reliable cells can support rapid coarse discrimination, while less reliable cells can carry distinctions between similar odors that become useful over training. [Srinivasan et al., 2023](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3002206). APL-mediated sparsening has causal support, but its target is useful discrimination, not the smallest possible active fraction. [Lin et al., 2014](https://www.aclinlab.org/uploads/3/9/2/6/39268489/nat_neurosci_2014_lin.pdf). Test the distribution of useful and unintended writes alongside behavior.

### Local coincidence that causes the write

An eligibility trace is a short-lived record of recent local activity. Dopamine must interact with that state through an operation that explains the relevant interventions. Naming a plotted trace cAMP is insufficient if changes to that trace cannot affect learning.

The most useful missing induction experiment is Yamada, Davidson, and Hige's. In their gamma-KC to gamma1pedc preparation, raising cAMP with forskolin alone does not reproduce presynaptic LTD. Pairing forskolin with KC activation does, including under dopamine-receptor blockade. PKA inhibitors block dopamine-paired LTD, whereas the tested CaMKII inhibitor does not. These results support coincidence downstream of cAMP production and provide a direct discriminator for a causal model. [Yamada et al., 2024](https://physoc.onlinelibrary.wiley.com/doi/full/10.1113/JP285745).

Start with the smallest candidate that represents that conjunction and its intervention ports. Jointly constrain the biochemical and observation parameters rather than retaining reporter-fit constants as unquestionable chemistry. Handler's gamma-4 timing experiments and gamma1pedc LTD need separate preparation and compartment contracts. Failure to share one rule unchanged can identify biological specialization.

Keep presynaptic release and postsynaptic sensitivity distinguishable where the chosen pathway requires them. Pribbenow's M4/6 experiments identify different nicotinic-receptor roles in induction and expression, including plasticity with externally supplied acetylcholine and dopamine. A dopamine-only writer cannot represent that intervention. [Pribbenow et al., 2022](https://elifesciences.org/articles/80445). A small receptor-availability state can test the hypothesis without a general molecular simulator.

Somatic spikes, terminal calcium, transmitter release, and synaptic efficacy are different variables. Bouton-resolved measurements find heterogeneous calcium changes alongside depressed acetylcholine release. [Davidson et al., 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10616905/). First test a local terminal eligibility reduction per KC and compartment. Escalate spatial resolution only if a within-compartment result requires it. Likewise, the current mAChR-B screen rejects its two-point voltage interpolation and mean-voltage statistic, not all receptor-state mechanisms. A voltage-independent mutant is a more discriminating target than an arbitrary difference between group means. [Manoim Wolkovitz et al., 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC12948350/).

### Persistent information, protection, and expression

The useful result from 9R is that these functions separate. M2-protect changes susceptibility. M2-latent carries recoverable information. A's gamma-4 depression can survive B while the opponent output cancels A's behavioral expression. Adding another protected weight does not necessarily repair that cancellation. [Persistence candidates](../learning/persistence-candidates.md), [benchmark](../learning/benchmark.md).

There is a simple conditional argument for missing state. If two histories end in the same complete model state and receive the same future input, a Markov model gives the same future distribution. If the biological protocol distinguishes those histories, the model omitted information or a relevant input. The missing information could be local molecular state, another circuit, or context. The argument does not identify a particular protein.

For the current affine update, `w_next = a * w + b`, identical future drives give `contrast_next = a * contrast`. At the measured 0.98778 per read, 96 reads retain about 31% of a contrast. That diagnoses this rule under those drives. It is not a theorem against recurrent learning, which can make future teaching depend on what was learned.

A useful candidate must preserve recoverable content while permitting legitimate changes. Test acquisition, read count, elapsed time, interfering associations, and reversal separately. Use state deletion or exchange to distinguish stored content from protection. Then determine whether the full output population still contains A's learned information when the fixed behavioral readout loses it. Any new decoder remains a diagnostic until its neural implementation is justified.

### Interacting teaching and retrieval pathways

There is a specific natural-reward candidate. Octopamine acts upstream of dopamine through OAMB-dependent signaling, and sweet-taste reinforcement involves beta-prime-2 and gamma-4 DAN populations. Nutrient-dependent reinforcement has different requirements. [Burke et al., 2012](https://www.nature.com/articles/nature11614), [Huetteroth et al., 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4372253/). Test a reduced OA-to-OAMB-to-PAM operation with the appropriate activation/blockade ordering. A tiny normalized contact-share product does not bound metabotropic gain. The precise MaleCNS cell mapping still needs verification.

Do not require a single gamma-4 self-loop to perform every update. Appetitive extinction can require aversive DAN and output pathways, and gamma-5 feedback populations differ from those supplying reinforcement. [Felsenberg et al., 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5392358/), [Otto et al., 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7443709/). Include the smallest experimentally supported opponent pathway when testing that extinction protocol. An omitted output that makes the behavior unsupported belongs in this bounded experiment, rather than waiting for the broad task catalog.

Cheng Huang and colleagues provide a particularly relevant comparison model. Voltage measurements and a connectome-constrained model show gamma-1 output feedback gating learning in longer-lived alpha compartments. Existing short-term memory regulates later learning. This differs from an independent bank or passive transfer into a slow weight. Their results also caution against demanding that every useful teaching signal decrease as a prediction improves. [Huang et al., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11525173/). Compare this mechanism before declaring that bank results reject interacting memory systems.

Yang's recovery result requires another correction to the candidate space. PPL1-alpha-prime-2-alpha-2 is needed during reminders, while the original punishment DANs are not. Thus a short route from MBON18 to the original teachers is not a necessary architecture. Context and KC-output pathways matter, and the exact recovery operation remains unresolved. MBON-alpha2sc is behaviorally neutral, so adding it directly to a valence sum is also unjustified. [Yang et al., 2026](https://www.nature.com/articles/s41593-026-02381-2). Compare context-gated access, local persistent tags, and identified downstream gating without assuming the answer.

### Active forgetting and delayed consolidation

Ning Huang and colleagues report aversive memory moving from gamma-1 presynaptic depression to gamma-4 potentiation, followed by fading. Rac1/Dia-dependent active-zone addition and Ephrin-dependent elimination distinguish those processes. [Huang et al., 2025](https://www.sciencedirect.com/science/article/pii/S0960982225006633). This is a useful future test of compartment interactions, not proof of a universal continual-learning mechanism. A reduced efficacy and release-site state can distinguish movement from local decay before explicit structural rewiring is considered.

One-shot acquisition, hours-long retention, protein-dependent consolidation, and lifelong capacity are separate claims. Do not require every one-shot association to become permanent. Conversely, forgetting an obsolete association can be useful. The objective is retention of relevant information with appropriate revision, under finite resources. Add protein synthesis, sleep, or metabolic gates when a chosen delayed-memory intervention requires them. None is a license to defer the first useful learning result until all biology is simulated.

## Physiology and chemistry that must be separated from memory

**Recording scope.** Inada's methods hold the recorded KC soma near -60 mV by injected current. They do not hold all 4,061 modeled KCs simultaneously. [Inada et al., 2017, recording methods](https://kazamalab.riken.jp/pdf/Neuron_Inada_2017.pdf). The reset correction in 12R was necessary, but the resulting population-wide frame remains a candidate operating point. A native model and a recording intervention must be distinct. Carry a small ensemble of native rest, threshold, and adaptation parameters where the data cannot identify one combination.

**Ionic reversal.** A chloride Nernst calculation is correct for its stated single-ion assumptions. It need not equal the GABA reversal in the recorded cell. Hige's unspecified QX-314 counterion, possible bromide permeability, bicarbonate, incomplete distal dialysis, and solution-specific junction offsets matter. Original insect measurements show that intracellular bromide can shift GABA reversal. That is cockroach evidence, not a fly-MBON permeability measurement. [Pinnock, David, and Sattelle, 1988](https://pubmed.ncbi.nlm.nih.gov/2451253/). The appropriate conclusion is uncertainty in the -109.35 mV pin, not a new confidently assigned reversal.

**Joint identifiability.** Synaptic current depends on release, receptor conductance, and driving force. Voltage response also depends on membrane impedance. A charge measurement alone cannot identify all of those factors. Nor does an alpha-3 MBON resistance determine MBON05's resistance. Fit or bracket the relevant combinations using charge, voltage, spikes, and inhibitory perturbations together. Preserve solutions that satisfy these constraints and choose the next recording or intervention where they disagree.

**Local inhibition.** Spatially restricted APL activity has direct experimental support. [Amin et al., 2020](https://elifesciences.org/articles/56954). The present local partitions are not thereby validated. Require the smallest proposed reduction to preserve total loading and reproduce local feedback, KC class differences, and odor responses together. Do not choose APL resistance solely because it produces a desirable recruitment percentage.

## Proposed changes to to-do.md

Keep the completed history. Insert explicit return steps before transfer to a new region. Keep reconstruction and learning scorecards separate. This is the proposed execution order, not another list of molecular features to install.

| Priority and placement | Bounded work | Exit and decision |
|---|---|---|
| 1. Add **14R, repair teacher and observation contracts** | Suppressible tonic arm. Acute common-state feedback forks. Separate the diagnostic quantities. Separate recorded-cell holds from native population state. Carry the inhibitory-reversal uncertainty. | The teacher can increase and decrease from a constrained baseline. Feedback effects remain interpretable across admissible physiological configurations. If no configuration meets current data, localize the conflicting measurement before tuning learning. |
| 2. Pull **16A and a 19A revision** forward | Check mixture and PN assumptions, trial reliability, available cue information, and two-choice versus absolute readout. Counterbalance cue roles and order. Add reward and unrewarded contingencies to the load test. | Identify whether the next limitation is sensory evidence, writing, or expression. Biological generalization and engineering specificity have separate bounds. A diagnostic decoder supplies no information to the learner. |
| 3. Add **9R2, causal induction** | Compare M0 with one downstream coincidence candidate on activity, dopamine, AC activation, and PKA intervention. Add the applicable postsynaptic intervention only in its measured circuit. | Baseline, first acquisition, read stability, and a newly reserved molecular intervention coexist. If the candidate cannot improve causal predictions, retain the failed result without adopting its extra states. |
| 4. Add **14C, one identified teacher and update pathway** | Keep light as a controlled entry. Test one natural sweet-reward operation and the selected opponent or inter-compartment pathway required by the update protocol. Resolve the necessary output rather than waiting for step 18. | Outcome, learned cue, and omission responses predict the next update. Pathway perturbation changes the measured behavior as predicted. A remaining imposed boundary is explicitly named. |
| 5. Run **19B with a focused 9R recovery branch** | Compare no added store, local protection, local content, and a justified circuit interaction only where earlier tests leave a storage/access defect. Use equal information budgets and count all computation. | Old and new associations remain distinguishable during continued learning, with acceptable reversal and transfer. If testing recovery, require the relevant context and reminder-stage intervention. |
| 6. Make **13B's reconstruction returns explicit** | PN measurement, glomerulus-specific ORN transmission, antennal-lobe transformations, local APL physiology, and broader recurrent loops retain their own return gates. | One model identity passes each claimed circuit's recordings and perturbations. Learning may proceed at a declared PN boundary while these remain open. |
| 7. Preserve **15, the rest of 16, 17, 18, and 19C as transfer** | Central complex, vision, minimal action feedback, broader behaviors, and changing representations follow the first informative mushroom-body result. | Each extension answers a new causal question. Whole-brain execution is integration evidence, not a substitute for the circuit's physiological tests. |

The first two priorities can use the existing instruments and cached observations. The small induction panel can proceed independently of the complete sensory reconstruction. The order prevents a large stream sweep from selecting among models when the relevant mechanism is absent or the input/readout already determines the answer.

## The fastest decisive experiment set

1. **Teacher modulation.** One naive and one acquired state, intact and acutely blocked feedback, suppressible baseline, and a small light-drive range. Read all four stages from membrane input to synaptic write. This decides whether the current small effect is robust or imposed by the assay.
2. **Information versus expression.** Repeated sensory trials before and after A and B, with PN, KC, and the full relevant MBON response. Compare independently evaluated cue discrimination with the fixed action readout. If A's information remains but behavior cancels, prioritize expression and competing pathways over another slow store.
3. **Causal induction.** Activity alone, dopamine alone, AC activation alone, paired conditions, and PKA inhibition. Reserve one intervention or timing regime before fitting. A candidate that predicts only the already selected wild-type timing curves has not advanced reconstruction.
4. **Continued learning.** Counterbalanced cue identities, overlap strata, orders, and reward/no-reward contingencies. Every test in the main history can affect learning. Report old/new performance, adaptation, inappropriate generalization, and resources separately. Freeze a new evaluation set before selecting the winner.
5. **Recovery, if that is the remaining defect.** Compare a trained cue, training CS-minus, and a novel cue under matched and changed contexts. Perturb acquisition and recovery pathways at their respective stages. Track active and latent readouts separately. Recovery alone does not establish that the correct content was restored.

Keep one-episode duration and reinforcement fixed. Use separate matched-acquisition arms to diagnose retention without describing gain matching as improved learning efficiency. The all-rewarded load remains useful for accumulation and false approach, but cannot by itself establish arbitrary association capacity. Measure stored distinctions, not just retained amplitude that later overlapping rewards can increase.

## Coding assessment and verification

The architecture supports this work. Immutable anatomical counts, session-owned plasticity, persistent electrical/resource state, paired rasters, frozen twins, and archived identities are useful boundaries. I found no demonstrated label oracle in the audited local rule. `Arm` and the experiment scheduler may know which physical stimulus to deliver. The learner must receive only that delivery and its neural consequences. Preserve this separation.

The immediate software need is clearer intervention scope and observation contracts, not a simulator rewrite. Tests should detect the forced-baseline omission limitation, mismatched acute starting states, and incomparable diagnostic quantities. Existing numerical parity tests remain necessary when changing the state layout. A molecular name should correspond to an operation with a distinct intervention, or remain an explicitly reduced variable.

Verification during this review is separate from the historical scientific runs:

| Check | Result and scope |
|---|---|
| Current CPU suite, CUDA disabled for the audit | 363 passed, 57 CUDA tests skipped in aggregate. Two Windows named-pipe failures passed in a narrow approved rerun outside the sandbox. Pytest temporary-directory permissions also needed an environment workaround. |
| `ruff check .` | Passed. |
| `python -m learn2fly.core.model_identity --check teacher-14` | Bundle intact. |
| Archived summary comparison | Every finite clamped-inhibitory metric matches archived 19A exactly. Maximum difference 0.0. |
| Minimal real CPU-kernel tonic test | Forced spike times survive inhibition, as described above. |
| OneKC dose sensitivity | The write remains sensitive around the declared burst count. This is an isolated instrument, not a network rerun. |
| Full GPU learning and physiology campaigns | Not rerun. Archived launch, response, calibration, and summary evidence were inspected. CPU passes establish tested numerical behavior, not biological validity. |

The archived stream path's charge difference from the 2 ms reference is about 0.000255. The 10 ms charge difference is about 0.0019 and was accepted against trial variability rather than the plan's original 0.001 bound. The actual stream path clears that bound. Record the criterion change when revising the assay. The blocked response histories also differ before the second pairing, 2.844875 versus 2.843370 in gamma-4 strength, confirming the acute/chronic distinction.

Further kernel optimization is not the main uncertainty in this decision. The recorded step-14 single arms take several minutes on the RTX 5080. Cheap analytical, single-cell, and pathway tests should reject bad candidates before those runs. Large searches over a structurally incomplete teacher would produce more precise answers to the wrong question. [Canonical timings](../../benchmarks.md).

## Claims that would count as progress toward both goals

For reconstruction, define the resolution by what the model can predict. A receptor-specific manipulation, release-versus-receptor dissociation, or compartment-specific recovery prediction that a named comparison model cannot express is substantive additional resolution. A larger state array or a larger connectome is not enough. Keep Shiu, Jiang and Litwin-Kumar, and Springer and Nawrot, and add Huang 2024 to the relevant comparison set. Do not claim unprecedented biological detail without that comparison.

For continual learning, the first result can remain a bounded olfactory circuit. It should acquire from one declared episode, retain useful distinctions during later experience, adapt when evidence changes, and predict a targeted failure. Show the result across cue assignments and plausible physiological configurations, with no hidden task switch or replay store. Then test representation drift and another circuit. Success in fixed-code associative memory is real progress, but does not solve all learning performed by brains.

## Top 3

1. Make the teacher and physiological operating point capable of expressing the effects being tested before interpreting their absence.
2. Separate sensory information, synaptic storage, and behavioral expression before choosing another persistence mechanism.
3. Use causal induction and identified inter-compartment/context pathways to test a small set of mechanisms, then expand only after informative transfer.

## Dismissed interpretations

| Interpretation | Why it does not follow |
|---|---|
| Step 14 disproves prediction-related teaching. | It tests one reduced circuit under imposed tonic spikes and a particular light drive. |
| Output calibration is proven to be the dominant repair. | The ranked diagnostics use different quantities and intervention magnitudes. |
| A low lure response is always more biological. | Generalization and discrimination depend on training and available choices. |
| More molecular detail must improve learning. | Additional states need a causal intervention they explain better than a simpler model. |
| One failed cAMP equation or voltage interpolation rejects its biological mechanism. | The experiments exclude the implemented form and assumptions, not the whole mechanism class. |
| Every memory needs replay, CaMKII bistability, or explicit protein simulation. | These are hypotheses for particular targets, not established prerequisites for this milestone. |
| A full body or central complex is the next missing ingredient. | The present failures can be discriminated within the olfactory learning circuit and a declared readout. |

The strongest feature of the work is its willingness to preserve failed predictions and expose confounds. Keep that standard. The opportunity now is to turn the specific failures into a small, causally interpretable circuit result, rather than making the model broader before its learning dependencies are resolved.
