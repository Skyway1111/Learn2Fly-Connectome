Matthew, Fable: **I would continue the project, and I support the reorder with changes. I don’t think Learn2Fly is currently on the way of the worm. But it has not yet demonstrated the thing that would make me confident otherwise: a constrained model predicting neural interventions it was not fitted to.** Step 7 should decide what the model has earned, before embodiment makes its successes more visually persuasive.

**1. Matthew’s intuition points at a real gap, but I disagree with his argument for it.**

“Many internals pass these checks” does not establish that any of those internals are biologically plausible. Fable’s degeneracy argument answers why we should not expect a unique solution; it does not establish that the accepted solutions contain a fly. The 131-way tie establishes something narrower still: the objective stops distinguishing candidates inside its acceptance intervals.

But seventy years of brain-inspired AI is not a systematic search over plausible fly physiology. Its history does not strongly support an undiscovered, singular ingredient. Conversely, Fable’s evolutionary timeline does not establish that assembling learning from a connectome will be straightforward. I would remove that argument from the engineering case.

**My bet is on the missing mapping from anatomical contacts to effective transmission: which cells respond, through which receptors and compartments, with what dynamics, at what operating state.** That includes intrinsic excitability, resting activity, graded transmission, synaptic kinetics and modulation. I would put this ahead of a universal learning algorithm or an undiscovered computational principle.

This does **not** mean fitting 165,000 independent neurons. Shared equations with measured differences between cell families are a reasonable model. Shared equations and identical physiological parameters are different commitments. Lappalainen’s visual model supplies a relevant precedent: sharing parameters by cell type worked, while collapsing types into broad excitatory/inhibitory categories substantially degraded predictions. That supports physiological distinctions without demanding molecular simulation everywhere. [Lappalainen et al., 2024](https://doi.org/10.1038/s41586-024-07939-3)

I agree with Fable that a state-dependent layer matters. I would not yet bet that **extrasynaptic signalling specifically** explains this project’s present misses. Randi demonstrated a contribution from extrasynaptic signalling in worms; it neither diagnosed OpenWorm’s entire history nor established that analogous fly errors have the same cause. A failed fly propagation prediction could also reflect receptor sign, baseline activity, electrical coupling or stimulation calibration. [Randi et al., 2023](https://www.nature.com/articles/s41586-023-06683-4)

Your own strongest evidence argues for this restraint: transmitter annotation and sensory drive resolved failures previously attributed to missing dynamics. The original ranking in `missing-mechanisms.md` should no longer determine implementation priority.

**2. I rank causal propagation above the proposed visual-response test, while keeping the GF waveform check first operationally.**

| Order | Dataset | Experiment I would actually commission in software |
|---|---|---|
| First, finish the existing calibration test | **Ache 2019 GF component recordings**, already used here | Freeze the encoder and kinetics; evaluate full component waveforms at the reserved loom speed. Measure rise, decay and residual structure, not just peak or threshold crossing. Treat reused calibration quantities as calibration. |
| **First strategic test: propagation** | **Franconville, Beron & Jayaraman 2018**, central-complex functional connectivity | Map a reliable subset of driver-defined populations into MaleCNS. Fit stimulation and observation parameters on designated training experiments; predict withheld stimulation–response pairs and pharmacological conditions. |
| **Second strategic test: visual responses** | **Currier & Clandinin 2025** | Start with several confidently mapped, well-sampled types. Compare spatial receptive fields and temporal responses jointly; reserve stimulus conditions and animals. Test whether physiological distinctions improve prediction under the same sensory input and measurement model. |

**Franconville is the major missing dataset in this proposal.** It contains simultaneous optogenetic stimulation, calcium imaging and pharmacology across **70 cell-type pairs**, with public data and an experiment-to-file table. The [paper](https://elifesciences.org/articles/37017) links the [OSF archive](https://osf.io/vsa3z/) and [interactive results](https://romainfr.github.io/CX-Functional-Website/). This is an existing regional analogue of the experiment you want.

Its limitations matter to the verdict: it is ex vivo and at cell-type resolution; calcium nonresponse is not proof of absent transmission. Inhibitory responses depend particularly on baseline activity. It can test causal propagation, but cannot by itself validate every individual connection or diagnose a missing wireless layer. Those limitations are described in the study. [Franconville et al., 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6150698/)

Currier is also readily actionable. The [Dryad deposition](https://datadryad.org/dataset/doi:10.5061/dryad.pg4f4qs1j) provides `ALL_RESPONSES.npy`—3.51 GB—with blue/UV spatiotemporal receptive fields, flicker responses and cell identifiers. Start there and with `ME0708_full_log_snap.xls`; the [authors’ repository](https://github.com/tacbox3/CurrierClandinin) explicitly recommends the processed responses over reprocessing the raw imaging. Multiple ROIs can belong to one cell, so split by animal/cell rather than treating ROIs as independent samples.

However, **Currier is not a clean test of “one LIF cannot fit several types.”** A failure tests the combined encoder, wiring, dynamics and calcium observation model. Your image-to-optic-lobe input is not yet established. Giving every type its own adjustable sensory drive would make that test especially uninformative.

To isolate physiology, add a smaller input–output benchmark alongside it:

- **Gouwens & Wilson 2009:** constrain PN electrical responses under current injection before judging their sensory responses. [Paper](https://pubmed.ncbi.nlm.nih.gov/19439602/)
- **Nagel, Hong & Wilson 2015:** use ORN-to-PN transmission dynamics to distinguish synaptic filtering and depression from a static gain adjustment. [Paper](https://pubmed.ncbi.nlm.nih.gov/25485755/)
- **The existing Shiu required-silencing assay:** this already supplies causal failures. Clavicle, Fdg, Rattle, Usnea and Zorro remaining dispensable should be an explicit unresolved target, regardless of the aggregate held-out mean.

For a subsequent state-dependent test, **Dallmann et al. 2025** offers leg-proprioceptor imaging and behaviour with selective presynaptic inhibition. Its [public dataset](https://datadryad.org/dataset/doi:10.5061/dryad.gqnk98t16) could support a replay experiment comparing transmission during different movement conditions before building a complete body. [Paper](https://www.nature.com/articles/s41586-025-09554-2)

I strongly support using ensemble disagreement to select measurements, with two corrections:

- Rank disagreement **relative to measurement noise and encoder uncertainty**. Large disagreement about an uncalibrated input is a poor experimental investment.
- Include plausible alternative model classes. The 131 accepted candidates share assumptions and are an optimizer’s sample, not a posterior over possible flies. They can agree confidently because all omit the same mechanism.

Keep a separate evaluation set after that selection. Otherwise, “find the recording that separates us, then fit it” never culminates in a prediction.

**3. Pull conditioning ahead of the body, but make it a local physiological experiment first.**

You do not need the whole brain’s physiology solved before studying plasticity. You do need the relevant unconditioned circuit constrained: credible KC recruitment and sparsity, baseline KC-to-MBON transmission, and a defensible compartmental dopamine signal.

Handler is particularly useful because it goes beyond “reward changes preference.” It links event ordering to bidirectional KC–MBON plasticity and separates the contributions of DopR1 and DopR2. Those receptor pathways are part of what gives dopamine its meaning; a scalar modulation of excitatory spikes cannot substitute for them. [Handler et al., 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC9012144/)

My first conditioning experiment would be:

1. Establish baseline transmission in the γ4-associated circuit, starting with appetitive reinforcement.
2. Fit a local rule on a designated subset of pairing intervals and training conditions.
3. Freeze it and predict reserved intervals, repeated pairing followed by reversal, and receptor-perturbation responses.
4. Evaluate neural response changes directly before adding a behavioural decoder.

If Handler’s timing curve determines the rule’s shape, reproducing that same curve is a fit, whatever filename the score lives in. Reserve independent conditions and use **Aso & Rubin 2016** as a further test of compartment-dependent acquisition, updating and retention where the experimental mappings permit. [Aso & Rubin](https://elifesciences.org/articles/16135)

I disagree most strongly with **“reproduces conditioning on real wiring and does not on rewired wiring.”** That is not a generally valid acceptance criterion.

PN-to-KC connectivity contains substantial variability and apparently random convergence; basic associative learning need not depend on reproducing one specimen’s precise assignments. A model could retain learning under an appropriate shuffle and still be biologically defensible. [Caron et al., 2013](https://www.nature.com/articles/nature12063)

Use nulls to ask particular questions. A shuffle preserving sparse odor representations tests whether individual assignments matter. Disrupting dopamine-to-compartment matching tests a different anatomical claim. Neither should be reduced to “randomized brains must never learn.”

**Learning itself does not distinguish fly from fly-like. The pattern of learning, transfer, reversal and intervention effects can.**

I would also avoid making embodiment wait for universally correct physiology. Once those local predictions work, sensory feedback can become an experimental constraint. The body should enter when it answers a defined question about feedback or control.

**4. At the end of step 7, I would want evidence that constraints transfer.**

The project would earn substantially more confidence from the following:

- **One frozen model predicts quantitative responses in at least two independently constrained circuits**, including withheld stimulus conditions and a causal perturbation. Separate parameter fits for each assay do not establish this.
- **Absolute errors are judged against experimental reproducibility.** Beating a poor shuffled model is insufficient. Compare against a simple anatomical propagation model, a type-level model, and—for GF—the known small feedforward circuit.
- **The anatomy contributes at the claimed resolution.** Type-level results establish type-level predictive value. Claims about individual wiring need spatially or individually discriminating observations, multiple null realizations, and uncertainty over mapping between specimens.
- **An added mechanism fixes a specified failure and predicts another result without refitting.** Existing successes must survive; the required-silencing failures must remain visible rather than disappear into an average.
- **At least one discriminating prediction is committed before inspecting its evaluation data**, with an uncertainty range narrow enough to be wrong.

The six simulation seeds establish numerical/stimulus robustness. They are not six biological replications. Likewise, a successful step 7 would establish predictive models of the tested circuits; it would not certify the unobserved remainder of the brain.

What makes me willing to continue is that this project has already let inconvenient evidence change its explanation: signs, encoders, calibration and objectives have all been corrected. What would put it on the worm’s path is allowing every new mismatch to justify another flexible mechanism without requiring that mechanism to predict anything new.

One source aside: Tobin 2017’s near-perfect synapse-count/uEPSP relationship, cited in `missing-mechanisms.md`, also comes from physiology-constrained compartment simulations. It should not become an independent measured acceptance target. [Tobin et al., 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5440167/)

My proposed order is **GF waveform check → causal propagation and the existing silencing failures → targeted physiological model comparison → local conditioning → embodiment with a specific feedback question**. I would fund that sequence with time and attention. I would not interpret another collection of passing behavioural gates as equivalent progress.
