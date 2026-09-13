I agree with the red verdict. I disagree that step 8 has identified one common cause, and I would change the proposed next step. Several failures are physiological; several others come from comparing different experiments or different quantities.

On your seven claims:

| Claim | My judgment |
|---|---|
| **1. Earlier benchmarks let errors compensate; propagation is carried by wiring.** | **Mostly agree.** The GF result is a convincing example of compensating errors. Propagation’s unchanged balanced accuracy, alongside worsening Spearman correlation, shows that binary connection calls discard meaningful differences. The tie with the within-type null supports the importance of **type-level connectivity**; it does not establish that individual connections or the dynamics are correct. |
| **2. Every large failure is excessive excitability, chiefly missing resting potentials.** | **Break the common-cause claim.** Excessive excitability is present, but absent slow inhibition, incorrect APL stimulation, and unsuitable observation models are distinct problems. Increasing an already overexcitable KC’s resistance can increase its response to excitation. More negative rest may help its threshold distance while also changing excitation and inhibition differently. The relevant object is a coherent operating point, not one missing scalar. |
| **3. Input count should give way to surface area.** | **Plausible hypothesis, premature verdict.** Your implemented resistance rule is poorly calibrated, but its reported R² evaluates a different rule. Also, neuPrint’s `size` is voxel count—volume—not membrane surface area. Actual surface area requires morphology. [neuPrint documentation](https://neuprint.janelia.org/public/neuprintuserguide.pdf) |
| **4. Tobin implies homeostatic normalization, a fixed point and a learning rule.** | **Break the attribution.** Tobin establishes matching between dendritic size, synapse number and effective connection strength within a particular PN population. That supports physiological compensation. It does not identify an online homeostatic update, its target, or its timescale. Because some compensation is already expressed in synapse counts, additional normalization could count it twice. [Tobin et al., 2017](https://elifesciences.org/articles/24838) |
| **5. The picrotoxin sign failure may be baseline normalization.** | **Plausible, but first correct the drug comparison.** The headline 1.24-versus-0.02 comparison combines a simulated picrotoxin result with a recorded **mecamylamine** result. Genuine picrotoxin disagreements remain elsewhere. |
| **6. The graded improvement is uncertain; adaptation is absent; the membrane constants deserve skepticism.** | **Agree, with qualifications.** The polarity improvement comes from only four changed classifications. Persistent ignition supports unresolved instability, but does not identify adaptation as its cause. GF’s passive specific-membrane product and KC’s experimentally estimated integration constant are not automatically interchangeable kinds of parameter. |
| **7. KC threshold distance and APL sparsity are prerequisites for the learning bet.** | **Agree about their importance; break the sufficiency claim.** The critical properties are reliable recruitment, overlap between representations, and compartment-specific plasticity. Sparse activity alone does not establish one-shot learning or resistance to interference. |

The resistance result deserves a specific correction. In [lif.py](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/lif.py:222), `resistance_fit` estimates both a slope and an intercept:

\[
\log(R/75)=b+p\log(16000/N_{\rm input}).
\]

The implemented rule discards \(b\). Using the rounded numbers in your research table, I recover \(p\approx0.975\), \(e^b\approx3.55\), and R² ≈0.834. Evaluating the actual GF-anchored rule with exponent 0.93 gives log-space R² ≈**0.07** on those same numbers.

Thus, the 0.83 is evidence that input count contains substantial information across these families. It is not the goodness of fit of the rule you simulate. The systematic under-read is partly a normalization error, with substantial family-specific residuals remaining. A 0.9 cutoff does not resolve those two problems. Nor are 13 family entries 13 independent biological replications: the KC and central-complex entries share preparations and methods.

I would retain input count as a candidate prior while comparing its predictive errors with morphology and family information. Rejecting the implemented rule is justified; rejecting the explanatory variable is not yet justified.

The most consequential things you did not name are the following.

**The headline drug discrepancy is a reporting error.** The columns in [propagation-8d.log](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/propagation-8d.log:90) say:

| Pair | Model picrotoxin ratio | Recorded mecamylamine ratio | Recorded picrotoxin ratio |
|---|---:|---:|---:|
| E-PG → Delta7 | 1.24 | 0.02 | — |
| E-PG → ER6 / GB-Eo | 1.18 | 0.40 | — |
| E-PG → P-EN1 | 2.27 | — | −0.26 |

The raw picrotoxin CSV also lacks the first two pairs. The third row supplies an actual disagreement, although its model and experimental ratios still represent different observables.

Franconville explicitly reports that picrotoxin commonly raises baseline activity, so your proposed explanation has a real experimental basis. But the model’s drug table divides baseline-subtracted spike counts; it does not apply the saturating observation model, much less reproduce the experiment’s baseline-normalized fluorescence integral. You cannot diagnose a biological sign failure from those ratios without separating baseline, evoked activity and fluorescence transformation. [Franconville et al., Figure 4 supplements](https://elifesciences.org/articles/37017/figures)

A monotone saturation applied to a single baseline-subtracted count cannot reverse the ordering of two positive responses. Baseline-dependent occlusion can change an observed response, but that requires an observation model with baseline as an input. The existing per-run CSV already contains baseline and unnormalized integral columns: this can be examined before changing the network.

**The Kenyon benchmark does not yet isolate APL strength.** I found four material differences between its implementation and its intended experiment:

| Issue | Consequence |
|---|---|
| The model starts at −52 mV; the experimental KCs were generally held near −60 mV by injected current. | Excitatory driving force, inhibitory driving force and threshold distance differ before stimulation begins. |
| The model’s most negative reversal is −60 mV. | Starting from −52 mV, its present equations cannot produce the benchmark’s −10 mV hyperpolarization relative to that reference, regardless of APL gain. |
| The “single KC” offset experiment stimulates 20 KCs from each of three classes together. | The measured offset combines population recruitment with the selected cell’s activity; it is not single-cell feedback. |
| Direct APL stimulation supplies forced spikes to a graded neuron. | Those events reset its voltage, clear its conductances and release depressed spike events. The resulting dose curve cannot identify the gain of its natural graded output. |

The single-cell protocol and holding potential are explicit in [Inada et al., 2017](https://kazamalab.riken.jp/pdf/Neuron_Inada_2017.pdf). The corresponding implementation is in [kenyon.py](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/kenyon.py:147) and the forced-event path in [gpu/kernel.cu](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/gpu/kernel.cu:197).

These are not small corrections to a 100-fold estimate. They prevent that estimate from identifying a unique parameter. In particular, changing `V_GRADED` cannot straightforwardly calibrate a direct-stimulation experiment whose injected events bypass the graded transfer function.

There is also a strong **timescale** signal in the failed offsets. The target is measured 500 ms after stimulation ends, while your synapses decay in approximately 5 ms and APL uses a 20 ms membrane constant. A nearly absent late response may mean that inhibition has already disappeared, even if its earlier peak was appreciable. A peak, decay and late offset would distinguish weak inhibition from short-lived inhibition; one late number cannot.

**The apparently successful KC calibration contains another mismatch.** `rate_held` treats its voltage argument as the asymptotic voltage an isolated LIF would approach under constant current without spiking. Inada’s Figure 2B plots recorded membrane potential against firing rate during current injection. Those quantities are not automatically equal in a spiking cell. Agreement within a factor of two therefore does not validate the 190 ms constant.

The broader issue is that the physiological table combines measurements from different preparations, recording sites and reductions. Groschner’s αβ result concerns **core KCs**, while the implementation extends it across αβ subclasses. The paper also directly implicates voltage-dependent Shal currents in integration. That supports using the recordings to constrain effective dynamics, rather than assuming one measured time constant describes every operating regime. [Groschner et al., 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5947940/)

For GF, 1.6 ms is a passive specific-membrane \(R_mC_m\) product from a compartmental model. It need not equal the effective synapse-to-recording-site response time of your point neuron. I would preserve both observations as constraints and stop describing either transfer into the LIF as a literal physiological read.

**The graded result is smaller and cleaner than the prose says.** The [saved classifications](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/graded.log:95) show three repairs—Y13, Tm5b and Mi15—and **one** new error, TmY16. Dm13 and Mi4 already fail under the wiring model.

With 17 recorded ON and 22 OFF types, those changes yield

\[
\Delta{\rm BA}=\tfrac12(3/17-1/22)=0.0655.
\]

An ordinary exact paired McNemar test gives \(p=0.625\). That is not a complete uncertainty analysis for balanced accuracy or related cell types, but it makes the limited evidence clear. The compelling finding is that tonic output permits inhibitory chains to transmit modulation. The additional polarity accuracy is weak evidence. Correlation 0.188 and approximately 0.01 mV modulation remain the larger problems.

**The search did not prove that the feasible set is empty.** In [fit.py](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/fit.py:76), over-cap trials become `TrialState.FAIL`. Optuna’s samplers ignore failed trials when proposing subsequent parameters. Almost half the evaluations therefore supplied no lasting information about the unstable region, while nearly every completed trial supplied the same objective. [Optuna documentation](https://optuna.readthedocs.io/_/downloads/en/stable/pdf/)

The supported statement is: *this search found no acceptable model, and the observed candidates show a severe stability–responsiveness trade-off*. “No global gain works” is stronger than the evidence, especially when seven parameters varied and the objective was mostly flat. Physiological failures can justify changing the class without claiming an exhaustive exclusion.

**The GF deconvolution still does not establish a physiological encoder.** Rates are recalculated as candidate dynamics change. Consequently, the encoder partly compensates for the cell being evaluated. This is useful as a conditional inverse calculation, but leaves presynaptic rates unidentified. Furthermore, clipping an unconstrained inverse at zero does not generally solve the nonnegative least-squares reconstruction problem: its residual is not automatically the smallest achievable residual under nonnegative input. The phrase “what no non-negative rate makes” overstates what was computed.

My next step would be to **repair the KC/APL experiment and establish a coherent membrane operating point before another global fit**. The next added physiological mechanism I would prioritize is **slow, spatially restricted APL feedback**.

I would order the candidates this way:

| Candidate | What I would do |
|---|---|
| **Rest per family** | Address immediately, jointly with holding current, reset, threshold and reversal potentials. Distinguish intrinsic leak reversal from the resting voltage produced by ongoing synaptic input. |
| **Recorded input resistance** | Use as a constraint where available, with preparation and recording site attached. Check unitary responses and current-step responses together. Do not assume increasing resistance will stabilize the circuit. |
| **APL feedback** | Replace forced-spike stimulation with graded drive; distinguish early inhibition from its slow component; represent local recruitment before interpreting class differences. |
| **Adaptation / intrinsic nonlinearities** | Add when a matched current-step or repeated-stimulus response identifies the missing behavior. Do not use adaptation to explain an offset whose pharmacology points to synaptic inhibition. |
| **Homeostatic normalization** | Defer until a fixed baseline and physiological transfer functions exist. Specify the controlled quantity and timescale, then test recovery from a perturbation. |
| **Surface-area resistance rule** | Evaluate later as a predictive prior, using actual morphology and family-held-out validation. |

For resting potential, “uncorrected” is not one common voltage reference across studies: junction potentials depend on solutions. Also, somatic input resistance is not generally the transfer resistance from a synaptic contact to a spike-initiation site. Gouwens and Wilson demonstrate both electrotonic separation and recording-induced resting-potential errors in fly PNs. A table assembled from individually respectable numbers can still describe no physically coherent neuron. [Gouwens and Wilson, 2009](https://wilson.hms.harvard.edu/sites/g/files/omnuum8421/files/wilson-lab/files/gouwenswilson2009.pdf)

The case for local APL dynamics is particularly strong. Amin and colleagues directly measured spatially restricted APL activity and inhibition; incorporating synapse locations predicted stronger self-inhibition than inhibition of another individual KC. A single voltage averaging 117,013 inputs erases precisely that local recruitment. Increasing its global gain may rescue total inhibition while creating the wrong interactions between odors and compartments. [Amin et al., 2020](https://elifesciences.org/articles/56954)

The case for distinguishing fast and slow inhibition also has direct physiological support: Wilson and Laurent separated GABA-A and GABA-B contributions on different timescales in PNs. That does **not** license copying their constants into KCs, but it rejects treating a retained fraction of one fast conductance as a general model of GABA-B signaling. [Wilson and Laurent, 2005](https://pubmed.ncbi.nlm.nih.gov/16207866/)

I would calibrate direct APL drive and its inhibitory time course, freeze those choices, and predict single-KC feedback and the distribution of inhibition across connected and unconnected KCs. Those predictions distinguish gain, temporal persistence and spatial spread. Because the existing figures have now informed model selection, improvement on them is retrospective validation; a genuinely new prediction needs another untouched condition.

On **functionalism**, my position remains favorable, but these results lower confidence in the particular abstraction you have chosen. Functional organization includes state-dependent transfer functions, local signaling, timing and plasticity. A neuron adjacency matrix does not specify those functions. APL makes this concrete: one anatomical neuron can contain several partly independent computational regions.

The successful wiring predictions show that anatomy constrains computation. The failures show that anatomy plus the current reduction does not reproduce the relevant causal organization. Neither result tests whether a sufficiently faithful implementation would have experience. There is no comparison here capable of distinguishing functionalism from its philosophical competitors.

For the engineering bet, I would update toward **physiology-constrained reconstruction** and away from recovering a brain by searching generic dynamics over a fixed weighted graph. That remains an ambitious project. Its success criterion should be intervention-level transfer across circuits, with calibrated uncertainty, rather than the number of fly-like behaviors a model exhibits.

On **continual learning**, step 8 supplies no positive learning result yet. It exposes failures in the representation and state that a learning rule would inherit. A brain that repeatedly recruits the same recurrent population can be sparse and still provide poor memory separation.

The encouraging biological evidence is more specific than sparsity alone. Lin and colleagues found that disrupting APL impaired learned discrimination of similar odors while sparing discrimination of dissimilar odors. That makes **representation overlap** a better mechanistic target than a chosen active fraction. [Lin et al., 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4000970/)

Handler provides a strong next learning benchmark because temporal ordering changes the direction of plasticity through distinct dopamine-receptor pathways. A generic dopamine multiplier is insufficient unless its state can reproduce those temporal and receptor-specific effects. [Handler et al., 2019](https://pubmed.ncbi.nlm.nih.gov/31230716/)

There is a corresponding architectural limitation already visible in `lif.py`: one modulatory state per neuron pools inputs that future KC-to-MBON updates may need to distinguish by compartment. Compartment-specific learning requires compartment-specific access to modulation and eligibility, even if the KC’s electrical representation remains simple.

I would assess the learning bet on four separable outcomes:

- Reliable odor representations across trials, concentrations and irrelevant baseline variation.
- Acquisition from few pairings, with the correct dependence on pairing order and receptor perturbations.
- Retention of other associations while one association is reversed.
- Acquisition and forgetting across multiple timescales, without resetting neural or plasticity state between episodes.

Aso and Rubin’s compartment-specific acquisition and updating rules provide biological targets for the last two. [Aso and Rubin, 2016](https://elifesciences.org/articles/16135.pdf)

One-shot acquisition tests rapid writing. Reversal tests selective updating. Continual learning additionally tests what survives while new information arrives. I still think the mushroom body is a strong place to look for useful principles, but the present evidence favors a system of reliable sparse representations, local inhibition, compartment-specific eligibility and controlled forgetting—not a single three-factor rule waiting behind the right global gain.
