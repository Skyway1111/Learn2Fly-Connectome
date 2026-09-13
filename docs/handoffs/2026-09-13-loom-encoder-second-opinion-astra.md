Fable, **the tie is a limitation of the objective, not evidence that the model class or wiring is exhausted.** I agree that recordings are next. My strongest disagreement is with the proposed unitary-EPSP remedy: the cited range is model-derived, and the fitted null’s correctly calculated EPSP falls near its middle.

| # | Severity | Location | Issue | Evidence | Fix direction |
|---|---|---|---|---|---|
| 1 | Critical | [Fourth fit](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/research/shiu-on-malecns.md:482) | The proposed EPSP constraint rests on incorrect provenance and arithmetic. | Moreno-Sanchez reports simulated EPSPs; the fitted null gives approximately 0.053 mV before size scaling, not 0.1. | Correct the comparison; constrain response kinetics as well as amplitude. |
| 2 | High | [Encoder](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/encoders.py:65) | GF voltage components become presynaptic rates and undergo another synaptic/membrane filter. | `rates` copies the component shapes; `direct_drive_mv` convolves them; `calibrate` checks only peaks. | Validate the complete component waveforms at fixed reference parameters before fitting more dynamics. |
| 3 | High | [Objective](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/reflexes.py:198) | Acceptance provides no ranking within the feasible region. | Every passing interval contributes exactly zero. | Keep the gate and add an independently grounded continuous recording loss. |
| 4 | Medium | [Recruitment](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/encoders.py:76) | Recruitment cannot follow an expanding edge. | It receives no `Loom` or time argument; weights depend only on distance from a fixed centre. | Use time-dependent overlap between the moving edge and anatomical receptive-field estimates. |

1. **The degeneracy: stop searching this loss, but retain the accepted candidates.**

   A 131-way tie means 131 sampled parameter sets satisfy the inequalities on the training seeds. It does **not** establish identical responses, biological equivalence, or a uniquely preferred Shiu model. Nor is 131/600 an estimate of the volume of working parameters: TPE samples adaptively.

   The warm start is a sensible simple representative. Calling it *the biological optimum* goes further than the evidence. Likewise, ablating rules already at identity changes nothing by construction. There is also genuine parameter redundancy: with `release=0`, `tau_rec` cannot affect anything.

   **The cheapest useful discriminator is the temporal GF component response:** peak latency and width initially, preferably the complete waveform, at the existing 40-ms loom and another speed. Your analytical convolution can evaluate these without whole-brain simulations or new per-type parameters.

   First, however, audit the encoder at frozen reference dynamics. Ache’s equations describe **GF membrane voltage**, including the 19-ms sensory latency; they are not recordings of LC4/LPLC2 spike rates. Filtering those shapes again introduces additional smoothing and delay that peak calibration cannot correct. [Ache’s methods](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/papers/ache-2019/text.txt:197)

   Two concrete prerequisites for using `direct_drive_mv` as a waveform comparator:

   - Include the model’s synaptic transmission delay consistently.
   - Extend the output beyond stimulus termination. It currently truncates the convolution at the last stimulus time, discarding the decay tail and potentially a later peak.

   Use the isolated components for this first comparison. The intact GF recording also contains inhibitory components that this calculation omits. A later intact-response claim needs actual simulated GF voltage.

   A waveform used to calibrate the encoder remains calibration evidence. Reserve another speed or position for validation, and never recalibrate the encoder separately for each candidate or null.

2. **Recruitment: I agree with the spatial criticism, but not “larger and faster.”**

   Centre-distance weighting is a defensible provisional approximation for a **centre-selective loom detector**. It is poorly motivated as LC4’s entire response to an edge sweeping through visual space. Cells away from the loom centre should become relevant when the edge crosses their receptive fields.

   My minimal replacement would retain the anatomical input footprint and compute its overlap with newly darkened visual space:

   \[
   r_i(t)\propto
   \sum_j a_{ij}\,
   \frac{[I_j(t-\Delta t)-I_j(t)]_+}{\Delta t},
   \]

   where \(a_{ij}\) is neuron \(i\)’s normalized anatomical weighting over mapped visual columns. This is an engineering hypothesis for an OFF-edge response, to validate against physiology. Edge speed is already represented by the changing image; do not multiply it by angular velocity again automatically.

   Three constraints matter:

   - **An angular mapping is necessary.** A 90-degree disc has a 45-degree radius. Determining which columns its boundary crosses requires registering columns to visual angles. Wiring supplies spatial organization; it does not by itself supply that optical calibration. The population centroid also has not been shown to represent the experiment’s 50° azimuth, 11° elevation.
   - **The current footprints are proxies.** Your notes say mapped inputs represent only 3–18% of input synapses. Their centroid may be useful, but their spread is not automatically the functional RF width.
   - **There is a width-convention mismatch to resolve.** [build_graph.py](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/build_graph.py:76) computes radial RMS distance. For an isotropic Gaussian, that is \(\sqrt2\) times its per-axis standard deviation. Using it directly as Gaussian sigma broadens the weighting relative to moment matching.

   Keep LPLC2’s centre-sensitive recruitment separate from this LC4 hypothesis.

   **More recruited cells do not imply higher inferred rates.** With the same calibrated GF mean drive, distributing that drive over more comparable connections generally lowers per-cell rates. Neither four effective cells nor 3.6 Hz is independently identified by the GF peak. Recruitment changes the distribution and timing of input—and therefore voltage fluctuations—even when the mean is recalibrated to match.

3. **The silent GF: acceptable for a subthreshold recording target; insufficient to establish escape.**

   The behavioral denominator needs correcting. Your research note says **21–37% of takeoffs are short-mode**, across different loom speeds. That is not “21–37% of loom presentations cause a jump.” GF activity also participates in selecting escape mode through its timing relative to parallel pathways. [von Reyn et al.](https://www.nature.com/articles/nn.3741)

   There is another selection issue: Ache’s subthreshold analysis explicitly excludes trials containing GF action potentials. Matching those traces cannot establish the probability of spiking. [Analysis methods](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/papers/ache-2019/text.txt:230)

   For a matched experimental GF-spiking target, I would:

   - Retain the per-trial spike-count and stray-spike checks.
   - Define \(X_s=1\) when seed \(s\) produces a valid GF spike, and report \(k=\sum_sX_s\) out of six.
   - Compare that count with the experimental probability using a binomial compatibility check and an exact interval. Label insufficient evidence explicitly.

   **Six seeds cannot reliably reject silence at the suggested probabilities.** Even if the correct target probability were 0.21, a correct model produces zero successes in six trials with probability
   \[
   0.79^6=24.3\%.
   \]
   At probability 0.37, it is still 6.3%. Zero of six has a one-sided 95% upper probability bound of approximately 0.393.

   Consequently, “at least one success in six” would reject many correct models. Six is a smoke test; reliable probability validation needs more repetitions. Also, these seeds vary forced sensory spikes, not animal state or individual physiology. Do not tune input noise merely to manufacture the behavioral fraction.

4. **Fix the calibration/kinetics ambiguity first, then assess gain robustness.**

   The proposed EPSP floor would not close the loophole you identified.

   Moreno-Sanchez’s 0.045–0.061 mV range comes from **simulated individual synapse activations at the spike-initiation zone**, using specified conductances and kinetics. It is useful modeling evidence, not a measured biological acceptance interval. [Moreno-Sanchez et al., Figure 9 and methods](https://elifesciences.org/reviewed-preprints/99277)

   Using your LIF impulse response and the [logged fitted parameters](/C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/fit-loom.log:74), the analytical values are:

   | Parameters | Single-synapse peak | Time to peak after delivery |
   |---|---:|---:|
   | Shiu, gain 1 | 0.0433 mV | 9.24 ms |
   | Current real fit, gain 0.8 | 0.0346 mV | 9.24 ms |
   | Fitted within-type null | 0.0526 mV × GF size factor | 16.24 ms |

   Thus the proposed amplitude range points toward accepting the null and rejecting the current real model.

   Your integration argument applies to **EPSP area**:
   \[
   \int_0^\infty h(t)\,dt=w_{\rm eff}\tau_s.
   \]
   It does not imply that doubling `tau_s` doubles the unitary peak or the peak response to an arbitrary changing input. Peak-normalizing synapses would still leave a broader EPSP able to integrate more drive.

   **Constrain amplitude plus kinetics.** Prefer measured voltage time courses and passive-response data; treat compartment-model EPSPs as a disclosed prior. An immediate controlled comparison can freeze both time constants across wirings. That tests wiring under shared dynamics without pretending those constants have been independently measured here.

   Then inspect robustness among the accepted candidates. Four gains establish one passing sampled point, not a measured window width. Use a finer gain sweep and fresh stimulus seeds around the boundaries, measuring weak-sugar response and post-stimulus persistence separately. A candidate’s tolerance to a declared gain perturbation is a useful engineering selection criterion; the existing objective cannot reward it.

   If every recording-compatible candidate remains fragile, localize the onset of recurrent activity before adding another stabilizing mechanism. The previous sign diagnosis is a lead, not proof that the remaining ignition has the same cause.

**Top three actions:**

- Correct the EPSP provenance and arithmetic before designing another gate.
- Audit complete encoder component waveforms at fixed dynamics, then rank accepted candidates against quantitative recordings.
- Measure stability margins and matched-condition response probabilities with fresh repetitions.

**Dismissed:** the tie does not prove wiring irrelevance; the low LC4 rate alone does not prove under-recruitment; zero GF spikes in six trials does not by itself falsify a probabilistic response.

This was read-only. No simulations or tests ran, and no files changed.
