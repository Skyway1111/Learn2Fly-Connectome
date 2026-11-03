# Current model and evidence

## Model configuration

[Step 20](../mushroom-body/operating-points.md) implements KC homeostasis, calyx-only APL input,
native membrane boundaries, and exact fixed-raster resting points. DPM's sourced GABA override
is adopted. The other replacements remain explicit candidates: all four KC arms miss held-out
Inada constraints, and both native stream arms miss acquisition and discrimination criteria.
A same-state reward control establishes a real write and a positive A response, but a larger
lure response. These results do not establish continual learning or a validated native model.

The comparison baseline retains the operating parameters recorded after PN step 3.
`reflexes.PARAMS` uses `lif.NETWORK_GAIN = 0.0565`. The ORN route has gain 0.07844,
approximately 1.388 times the network gain. Its fast resource uses effective release
0.2243 and recovery 3,507 ms, with the second excitatory component retained.

The network uses conductance LIF units, family-specific operating parameters, reference
leaks under acute interventions, graded APL, sensory terminals, and two release resources.
The default baseline is 1 s. GABA-B routes are implemented but not globally active by default.
The GABA-A reversal is `lif.E_I` -60 mV everywhere but the Kenyon cells, whose `lif.E_I_FAMILY`
row is -78.4 mV, read per neuron by both kernels, with
the KC GABA-B route pinned at Inada's hold ([KC reversal](../mushroom-body/kc-reversal.md)).
`gi` decays over `lif.TAU_I` where a family has a row and over its `TAU_S` value where it has
none. The table is empty, so every run is unchanged to the digit, and the rules hash is
`e7b895e993d83e89` ([antennal lobe](../olfaction/antennal-lobe.md)). No Kenyon-cell recording pins the
KC-to-MBON unitary, and MBON05 at Hige's chloride reversal is hyperpolarized by its APL shunt
([teaching loop](../learning/teaching-loop.md)).
The session owns bounded strength per KC-to-MBON pair and compartment, `plasticity.RULE`,
hash `dfacca024c1686ca`, mixed linearly into the factor read by both kernels per launch. The host
advances it per launch of `learning.FINE_MS`, one delay block, the kernel's own schedule
([feedback](../learning/feedback.md)).
Dopamine clears saturably at a 100 ms low-level constant with `vmax` pinned by Handler's
1.9 s train decay, and a commanded pulse is a burst of 16 spikes over 240 ms, Hige's Fig S2D.
The anatomy remains immutable. `learning.TONIC` pins KC 0.1 Hz and DAN 0.888657 Hz with
explicit rate-transfer assumptions. The [bounded-rule record](../learning/bounded-rule.md)
owns the bounded form; [tonic writing](../learning/tonic-writing.md) owns the transduction
and its candidates. Full PN cable, reduced alternatives, and graded optic-lobe models remain
separate probes.

The original learning-circuit record uses `conditioning.FROZEN` on
`kenyon.mushroom_body`, code `4a0fc893834a3ea2`, graph `27e368cac915e7ba`, rules
`be682e39761d9f37`. [Circuit baseline](../learning/circuit-baseline.md) records its census,
range, and limits; step 2 reproduced the graph and rule hashes before its rule entered. The
step-2 fit, interval scans, receptor arms, and Hige transfers are the
[timing rule](../learning/timing-rule.md), `data/learning-step2.log`.

## Latest scorecard

Step 23's scorecard runs every row of [the contract](contract.md) at one identity:
`python -m learn2fly.validation.scorecard --model reference|native --bundle <label>`, bundles
`scorecard-23-reference` (identity `173dcd194c7fa7e3`) and `scorecard-23-native` (identity `d5b7c2971eb1750a`),
code `82e682ec28e0b4c7`. The gate, held-out assays and propagation run on six seeds, the waveform on 24,
and 19A's stream under the light on twelve individuals. Each verdict reads the row's bound and
its comparison ([verdicts](contract.md#verdicts)).

| Row | Reference | Native candidate | Comparison |
|---|---:|---:|---:|
| Scored rows holding, of 44; 16 unsupported | 27 | 25 | |
| At or above the comparison, of 22 | 15 | 12 | |
| `gate.*` failures summed over six seeds | 17 | 14 | |
| `heldout.screen` | 0.538 | 0.538 | Shiu 0.829 |
| `heldout.required` | 0.569 | 0.569 | 0.583 |
| `heldout.grooming` | 0.500 | 0.583 | 0.500 |
| `heldout.ir94e` | 0.500 | 0.500 | 1.000, the paper's call |
| `heldout.mean` | 0.527 | 0.548 | 0.728 |
| `loom.gf_r2`, r/v 40 | 0.519 | 0.527 | Ache's components 0.83 |
| `loom.lc4_decay`, ms against 9 recorded | 10, z +0.6 | 10, z +1.1 | |
| `prop.ba` | 0.723 | 0.699 | synapse count 0.589 |
| `prop.rho` | 0.529 | 0.497 | 0.496 |
| `prop.is_p` misses | 3 | 3 | |
| `pharm.picrotoxin`, censored of 13 recorded pairs | 6 | 13 | |
| `prop.ignite_epg`, `prop.ignite_pen2` | 0%, 0% | 0%, 0% | |
| `learn.acquisition` | +0.614 [+0.381, +0.875] | +0.060 [-0.040, +0.164] | Springer 0.076, 0.058 |
| `learn.discrimination` | +0.085 [-0.190, +0.367] | -0.196 [-0.351, -0.054] | |
| `learn.*` rows holding, of 14 | 8 | 5 | |

Every whole-brain value reproduces step 20's logs at both identities (`data/physiology-20.log`,
`data/baseline-20-scorecard.log`, `data/heldout-20.log`), and the native stream reproduces
`baseline-20-result-light` to the digit. The 13A candidate's whole-brain columns equalled the
reference's there, and the historical step-14 reference read 17 gate failures, 0.522 held-out on
three seeds and propagation 0.723 and 0.529. Those logs remain the historical record.

The reference's 17 gate failures are six weak-sugar, six odour-PN-peak, one network-return and
four MN9-return failures; 13 of 17 checks hold on every seed. The native candidate holds the
network return and fails MN9's return on two seeds. Six seeds of the required assay read 0.569,
under Shiu's 0.583 on the same rule, where three read 0.583: one seed misses FMIn.

The reference's stream is its first under DPM's GABA. It acquires, +0.614, and neither
discriminates nor spares. The light, solved before the override, delivers 15.2 to 15.3 spikes on
the reward types' first pulse against the 16.2 it was solved to, and 15.84 per pulse over the
stream, within its bound. The native light delivers 16.61, outside it. The native candidate's
sparing, reversal and return hold over an acquisition whose interval contains zero, so they are
not retention evidence ([contract](contract.md#open)).

The native candidate keeps E 27.5, the calyx APL split, the frozen offset-class thresholds and
signed membrane boundaries. Its whole brain also runs at the APL's 15 MOhm loading control and
the KC native frame, a difference beyond those changes. Propagation accuracy and correlation
fall and every recorded drug pair censors, so it stays an explicit candidate. The inhibitory
residuals' GABA pharmacology is assumed, not identified.

## Other established results

- Signed anatomy predicts 32 of 43 optic-lobe polarity labels, balanced agreement 0.741.
  This is a static anatomical result, not a validation of the network dynamics.
- APL loading-matched configurations recruit KCs within Turner's range, 4.2% on his 3.5 SD
  criterion over his 25-odour panel. The similar-odour overlap is a declared representation
  limit: binary similar z 0.916 against Chen's 0.52 at 0.770 of its own repeat, and the
  similar-over-dissimilar ratio 1.66 to 1.88 against 1.24 under every observation model and
  every APL arm but slow KC GABA-B, which reaches 1.32 and fails Inada's post-spike offset.
  [Odour representation](../mushroom-body/odour-representation.md).
- The full passive PN cable improves waveform and clamp-frame comparisons, and at Kazama's
  -65 mV hold its clamp row reads 1.95 against the recorded 1.96.
- Step 10, on a reduction with nothing fitted and an exact solver, checked against the cable:
  at the assumed SIZ threshold, 17.8 mV above rest, every spike generator fires 0.00 Hz in all
  16 probed PNs, natively and under input scaled to Gouwens' 3.4 mV of somatic SD, where 1 to
  5 Hz needs 5.6 to 7.2 mV against a declared floor of 9.8. Under his whole-cell protocol no
  generator reaches his f-V, a more remote SIZ does not help, and the sodium-shift term that
  comes nearest widens the uEPSP to 45 ms against 26. The roadmap's third branch.
  [PN measurement](../olfaction/pn-measurement.md).
- Step 14, the teacher: no gustatory route reaches the reward's or the punishment's DANs above
  2.6e-4 of their input within three synapses and the whole brain live under the GRNs evokes no
  DAN spike, so the light on the DAN membrane is the declared entry. One conductance per DAN
  type, solved on the frozen twin, delivers Hige's 16.2 spikes per cell on the first pulse, the
  loop converges under it, and on the stream the light reproduces the clamp within a spike per
  read, A's acquisition 0.615 against 0.608. MBON05's feedback moves the next write by under
  0.3% and no omission signal exists at the rest level, under a forced tonic raster that cannot
  dip; the four diagnostics are four quantities that rank nothing, output calibration's move the
  largest at 4%, and 13A's level on the excitatory route is the one arm with an omission
  signal, where the lure reads as A. [The teacher](../learning/teacher.md).
- Step 14R, the feedback on step 20's DANs: forked from one state into clones that share their
  raster, MBON05's synapses onto the reward's DANs are 5.6% of their synaptic conductance on a
  cue-only read and 1.5% of their drive under the light; the DANs' membrane-generated count falls
  twelve spikes over the batch under that feedback on the inhibitory route and rises 7.5% on the
  excitatory, the teaching moves 0.6 to 0.8% and the write 1.7 to 2.5%, and the write follows the
  light a third either side for a tenth of it. The omission signal is one or two spikes over the
  batch on both routes, the feedback's reach times the 5% of MBON05's response one pairing
  removes; ten times the pathway shows the prediction-consistent dip on the excitatory route only.
  Step 14's release block read MBON05's KCg-m output more than its feedback. The route's sign is
  the conflicting measurement and no constant moved. The launch blocks read every quantity at one
  bound against the host at one delay block, `learning.FINE_MS`, since a longer host launch
  delivers its first steps with a stale efficacy. [Feedback](../learning/feedback.md).
- Step 9R, model selection: no causal M1 predicts Handler's DopR1 rows without a refit. The
  admitted variant holds M0's 21 of 32 held-out rows and, on the network at matched acquisition,
  writes 1.36 times M0's share into weak responders. M2-latent carries retrievable content,
  0.65 of acquisition after 24 h, and keeps novel lures at 0.46 on the stream. M2-protect changes
  susceptibility and sharpens discrimination to 0.16. No local state spares A from B, and M3 has
  no anatomical route. [Causal induction](../learning/causal-induction.md),
  [persistence candidates](../learning/persistence-candidates.md).
- Step 19A, twelve individuals: the old/new/lure baseline on the frozen rule. Under `TONIC` at
  the rule's rest the KC-to-MBON level solves at `benchmark.REST_LEVEL` 2.002, where 13A's level
  reads Hige's CS+ four times over. One reward episode gives A 0.608 calibrated SDs on a fixed
  MBON05-MBON11 readout against a frozen-plasticity twin, and one punishment gives B -0.633. The
  similar lure reads 0.84 of A, as it does for every comparator on this code, and B's punishment
  cancels A through their shared MBON11 input. Four of 12 individuals reverse B within four
  rewards, six exposures extinguish 0.12, and novel lures read 0.54 of acquisition after 16
  rewards. [The benchmark](../learning/benchmark.md).
- Step 13A, six seeds: Hige's gamma1pedc charge, read at his own odours, pipettes, hold and window,
  fixes one KC-to-MBON level, `loop.LEVEL` 6.381, with the APL-to-MBON weight at 0.5 and the APL at
  its loading control. It holds four of five held-out charge rows, and at that level MBON05's
  unitary EPSP is 0.90 of the locust mean step 8 pinned independently at 6.936. At the candidate
  MBON05 fires 2.0 to 3.7 spikes per odour trial at the frame where the frozen circuit fires none,
  its feedback alone moves the gamma-4 DANs, and one pairing moves their reinforcement response
  +0.024 spikes per cell per pulse through the frozen glutamate route and -0.324 through the
  excitatory alternative. Hige's spike count needs MBON11 six times the anatomy rule's excitability
  at every threshold within 10 mV of the hold, so it reads resistance and threshold together. No
  receptor route reproduces Cohn Fig 3D's four compartments, the whole brain live does not reverse
  the frozen gamma-4 sign, and Cohn Fig 3A is unsupported, since a dopaminergic spike reaches no
  membrane. Neither scorecard column moves under the candidate.
  [Loop physiology](../learning/loop-physiology.md).
- Step 12R: Inada's frame, his -60 mV hold under his Fig 2C thresholds with the reset at the hold,
  is the declared KC entry, and DoOR's `DL2d/v` reaches both glomeruli. At Turner's dilution an
  odour recruits 15.0% of KCs and writes 2,062 and 1,586 of MBON05's gamma-4 synapses at a shared
  share of 0.7062, and the odour-driven retention rows run: -0.302 of contrast against the
  commanded -1.862, A retaining 0.869 after B. Fig 2B's rates land within a factor of two, and
  Fig 5D, the reversal and the KC GABA-B pin do not move. [KC frame](../mushroom-body/kc-frame.md).
- The simulator implements durable electrical, short-term resource, and bounded plastic state.
  It has not demonstrated durable learned retention under continuing input or continual-learning capacity.
- The gamma-4 outputs give a reproducible, linear charge readout under a commanded KC cue.
  In the frozen untrained pattern scan, MBON05 stays silent: an APL shunt of 26.6 nS against 6.9 nS of mean excitation holds it below threshold.
- Step 2's local rule fit on Handler's rasters held every declared held-out timing bound on the
  network (Spearman 0.89 over six intervals), holds the five receptor-arm signs, and transfers
  Hige's forward LTD (79% against 90%) and CS- overlap (23% against 27%) to gamma1pedc without
  refitting. It potentiated gamma1pedc under backward pairing where Hige reads a null, its
  efficacy was unbounded, and its unpaired control coupled at 5%.
- The two 2026-09-15 reviews, cross-checked on step 2: the rule had no resting point, so under a tonic
  dopamine trace every efficacy in a dosed compartment drifts at `D (eta_e - eta_a tau_k)` per
  spontaneous KC spike, a factor 0.26 in ten minutes at 1 Hz and 0.1 Hz. One log efficacy per
  edge scales the contacts outside the dosed compartment, 0.251 against 0.395 for independent
  contacts on the cued edges. The report's verdict covers the Handler bounds alone.
  [Timing rule](../learning/timing-rule.md#after-the-freeze-the-two-reviews-cross-checked).
- Step 3 bounds each compartment strength and measures rapid tonic relaxation. The new
  Handler backward tail and Hige whole-cell LTD miss declared bounds. See the
  [bounded-rule record](../learning/bounded-rule.md) for the measurements and verdict.
- The review after step 3, on a one-KC replica of the rule validated against the kernel: under
  tonic activity every cue-only read rewrites the cued strengths, because the tonic dopamine
  trace is 0.56 of the trace at Handler's backward cue. No refit of the rule's constants
  retains for 40 min under reads. Hige recorded in vivo, so his retention is a
  tonic-condition observation. [Tonic writing](../learning/tonic-writing.md).
- Step 4 measured Hige's Fig S2D burst, 16 spikes per 1 ms light pulse, and ran three
  transduction candidates on one instrument and the network. Saturable clearance with the
  burst holds every Handler bound, the unpaired row, the five receptor signs, an inert read
  at rest (0.27% against a 3.7% CV) and full first-post retention, with a 288 min measured
  tonic relaxation against a 314 min closed form. The gamma1pedc transfer falls to 35%, so S4
  reads 0.64 at 40 min; no candidate holds every row and the induction's dose-response goes to
  step 9. On the network 95 of 101 bounds hold.
  [Tonic writing](../learning/tonic-writing.md#step-4-the-burst-the-kernel-and-the-candidates).
- The review after steps 3 and 4, checked on the code: a read from rest is an operating-point
  test, since every update under identical drives is affine and a learned contrast contracts
  while the rest holds; the one-spike closed-form taus were printed at 16 spikes, 1.2 and
  22 min where 18 and 355 were printed, and the kinetic scan's `tau_d` axis was inert under
  saturable clearance, both fixed. The burst on Handler's pulse, the fluorescence-pinned
  `vmax`, the anatomy-weighted whole-cell map and the silent fits' start at 1 are step 4's open
  audit. "Induction transfer, not retention" is the best-supported reading among the tested
  candidates, not a diagnosis. [Review](research-review-2026-09-15-steps-3-4.md),
  [tonic writing](../learning/tonic-writing.md#after-step-4-the-review-checked).
- Step 4's audit, on the one-KC instrument: candidate b survives five of the six items, the
  -6 s tail flipping only at 19 spikes per commanded pulse; the burst count, the tonic rates'
  spread and correlation and a forward sensor model are absorbed by the two-gain refit; only
  the conditional whole-cell map can express Hige's 90% charge fall; Hige's bounds sit on
  spikes where the model predicts charge, and one fitted threshold restates them without a
  flip. The open item is the fit's silent start, which no refit reaches from the tonic rest
  under `W_MAX` 8, so the start is a declared parameter of every fitted gain.
  [Transduction audit](../learning/transduction-audit.md).
- Step 5, on the silent background, six seeds, 69 of 69 bounds: the write is local, B's
  gamma-4 change under A's reversal equals its synapse-weighted shared share times A's, and an
  unfired cell keeps strength 1.0 exactly. With weak activity in unintended cells the rule
  potentiates them 46 to 1 over the intended write at 2 Hz; a constant mAChR-B gate is absorbed
  by a gain rescale, the voltage-dependent gate halves the unintended write at matched
  acquisition. On odour-driven cues the similar pair's measured share is 1.0000.
  [Interference](../learning/interference.md).
- Step 7's first block, the gate as a rule form: the roadmap's second branch. A full gate at the
  declared half-point of 7 trace units reaches Handler's two pinned ratios at no gains, because
  the -1.2 s pin fires its burst while the cued trace is still zero, and every half-point at or
  below 4 that does refit loses the read at rest, 0.065 to 0.271 against the trial CV 0.0155,
  because the gate removes the tonic write that builds the resting point. The gate stays out of
  `RULE`, which is unchanged at `dfacca024c1686ca`. `interference.WEAK_HZ` is now 0.5 Hz, sourced
  from Turner 2008's weak-responder spike counts and Honegger 2011's trial reliability. The
  voltage form is inert under a commanded cue: every probed KC sits at or below rest at every
  step. [The gate as a rule form](../learning/gate.md).
- Step 7's contrast benchmark, six seeds, 56 of 64 bounds: a cue-only read at 25 s moves the
  unmodified history's cued gamma-4 strength 0.00000 and contracts the learned contrast
  0.01224, so the inert read at rest scored the operating point and not retention. The
  contrast's per-25 s contraction is 0.9986 under background or an irrelevant cue, 0.98778
  under one retrieval, which reproduces step 4's independently fitted 34 min read-tau to
  4e-5, and 0.7476 under one new pairing at overlap 1/3. Every history's contrast contracts
  by one per-edge affine factor to 1.5e-13. Cue 0 of a sixteen-association stream keeps 0.392
  of its acquisition at fixed persistent state. In step 7's declared odour preparation the
  dissimilar pair separates on MBON05, share 0.6667, but an odour cue reaches the compartment
  through 5 gamma-4 synapses against the commanded cue's 747 and MBON21 and MBON29 carry none,
  so the odour-driven interference rows are underpowered by the representation and not by the
  rule. [Retention](../learning/retention.md).
- At Inada's hold, `lif.E_I` -60 mV is refuted for KCs: Fig 5D pins the effective reversal at
  -78.4 mV uncorrected at the model's APL conductance. A per-family reversal is a `lif.py`
  proposal, not a change made. [Odour representation](../mushroom-body/odour-representation.md).
- Step 11's dose model, fitted on Hallem 2006's Table S2 tabulated from Cell's supplement: one
  saturating curve per receptor, each pair's 1:100 rate its position on it, one shared slope of
  0.68 per decade because leave-one-odorant-out refuses a per-receptor slope. Diluting to
  Turner's panel neither desaturates this input nor separates the odour labels. A decade below
  the pin 4 to 10% of glomeruli stay above 0.9 R_max where a linear scaling leaves none, the
  similar pair's KC-code z rises from 0.916 to 1.219 at 0.983 of its own repeat, and the
  similar-over-dissimilar ratio rises from 1.66 to 2.08, away from Chen's 1.24. Step 7's
  odour-driven rows take that row. [The dose model](../olfaction/dose-model.md).
  Rerun at the Kenyon-cell reversal and Inada's hold, the joint parameter for step 7: at
  Turner's dilution and the model's `V_GRADED` 10, 0.94% +- 0.51% recruited, similar z 1.016 at
  0.946 of its own repeat, dissimilar 0.492, ratio 2.07, below Turner's band. `V_GRADED` 20
  recruits 3.64% there but the reversal's Fig 5D pin does not hold at it, so it is a swept arm;
  the bank without the hold reproduces the reversal record's 1.71% exactly, so the hold costs 1.8
  times on its own.
- Step 11's synapse and input model, no declared branch whole: `lif`'s ORN resource K was
  pinned across two glomeruli, and on matched preparations it is DM4's synapse. It holds DM4's
  own 4 Hz train and misses every VM2 7 Hz row, while forms fitted on VM2 read 7 Hz at 0.32 to
  0.35 inside the recorded 0.30 to 0.46 and miss DM4. Above 20 Hz no form is identified: the
  50 Hz amplitude, the 100 ms charge and the curare remainder all miss the same way. Fig 8G
  reads release as depleted sites, and that release supplies no voltage variance. The census at
  Kazama 2009's 3.44 Hz holds DM4's event rate and amplitudes with the pair's r at 0.40 to
  0.58 against 0.64. DM1's tonic drive reads 50 to 72 mV against 7 to 9 at any ORN rate.
  [ORN transmission](../olfaction/orn-transmission.md).
- Step 12, the joint antennal-lobe circuit, the roadmap's third branch. With the PN's leak pinned
  at Gouwens' rest without input, -52 mV, the resting voltage is an output. GABA-A with both
  GABA-B routes rests DM1 at -43.1 mV against the recorded -44.8 and holds its SD, 2.84 mV
  against 3.4, where GABA-A alone reads -33.7 mV. No configuration holds the PN rate, a median
  of 0 Hz under the point threshold, and none holds the LN rate with the voltage. The transform
  reaches r 0.61 and RMS 91 Hz under GABA-A alone, as an onset with no sustained response. A
  presynaptic factor that scales release probability leaves a depleted synapse's drive nearly
  whole, so DM1 needs a factor of 0.064 where the route delivers 0.11. Three rows put DM1's
  resting ORN conductance about three times the fly's, Gouwens Fig 1C's 0.88 GOhm against the
  loaded model's 0.34 among them. Electrical coupling shifts DM1's rest about -1 mV and flips
  no row. No declared synapse form fits Fig 9B's currents, whose plateau falls with the rate
  above 50 Hz. Every generator reads Fig 8C's latency ratio at 0.77 to 1.16 against 2.08, and
  persistent sodium is not identified. [Antennal lobe](../olfaction/antennal-lobe.md).
- Step 8, six seeds, 46 of 50 bounds: Hige's own voltage-clamp pipette puts the MBON's chloride
  reversal at -109.35 mV in the model's frame, so the 26.6 nS APL shunt hyperpolarizes and the
  frozen cue drives MBON05 below its own rest. The gamma-4 MBON-to-DAN loop is 93.3% MBON05's
  glutamate and inhibitory, against Cohn 2015 Fig 3D's net excitation, and it is silent at the
  frozen strengths because MBON05 never spikes. Pinned on the only recorded KC-to-MBON unitary,
  a locust one, the loop closes and runs backwards from the comparison models: one pairing
  raises the DAN response to reinforcement by +0.0121 spikes per cell per pulse and the trained
  cue's dose by 24%, against a silenced-MBON control. [Teaching loop](../learning/teaching-loop.md).
- The review of e6fe6ae, checked on the code and the sources: the reversal is now MBON05's own
  family row, on which the shunt reads -400.5 pC and -62.80 mV against the network swap's
  -355.1 and -61.00; Hige's "typically exceeded 200 pA" is a floor on gamma1pedc odour EPSCs,
  so the locust-pinned level is uncalibrated and not refuted; and in the declared odour
  preparation the recruited cells are all alpha/beta and alpha'/beta' cells, so the gamma-only
  readout has nothing to write. The roadmap carries its requirements from step 9.
  [Review](research-review-2026-09-16.md).
- The reversal is now `lif.E_I_FAMILY`'s one row, -78.4 mV for the Kenyon-cell class, read per
  neuron by both kernels and by the Brian2 oracle; no cell outside the Kenyon cells moves, so
  the whole-brain gate does not. At the hold it puts connected KCs under the Mz19 PNs at -1.65
  to -6.31 mV against Fig 3B's about -5 and the unconnected cells' 500 ms offset at -4.83 to
  -9.31 mV inside Fig 3D and 3E's -1 to -9 band, where -60 mV gives excitation and no inhibition
  at all and the pipette's -109.3 gives -18 to -30. Fig 5D reads -9.755 against -10. It costs
  the Fig 1G slope, 0.677 to 0.654 against 0.85, and it lowers recruitment at the loading
  control from 4.22% to 1.71% while moving the similar-over-dissimilar ratio away from Chen's
  1.24, 1.66 to 1.89. [KC reversal](../mushroom-body/kc-reversal.md).
- Step 9's induction rows, 30 of 46 bounds: the ceiling is a scale, since every update is
  homogeneous of degree one in the strength and `W_MAX` together, and the resting share is the
  gain ratio, which Vrontou's six sourced baselines move 0.8% while the relaxation tracks
  1/rate. From the rule's own rest Handler's backward pin is unreachable at every gain, best
  0.99 against 2.35. The per-preparation start moves Handler's rows and Hige's opposite ways;
  the dose is one saturating curve that separates neither compartment; the potentiation window
  is exactly zero at Aso and Rubin's relief; and Handler's 1.9 s decay caps an admissible
  sensor at about 1.8 s, refuting Sun's slice constant. With no refit the DopR2 arm predicts
  Fig 6G, and the DopR1 arm misses three ways no refit reaches, the last of which Himmelreich
  2017's eleven-fold Gq against Gs sensitivity sources. [Induction](../learning/induction.md).
- Step 9's persistence rows: matched histories reach 6.4e-7 per edge with their fast variables
  equal exactly and their futures then 2.8e-7 apart, so `Rule.w` carries the whole history and
  the circuit adds nothing. Three targets need a state it has not got: Zhao's proactive
  interference, whose size the model reproduces, 0.744 of a never-trained branch's write against
  his 0.651, while losing 0.090 of it over 20 min where he loses 0.596; Yang's three reminders,
  contracted from 0.0031 to 0.0024 of acquisition where the fly recovers to 0.537;
  and Hige's four reads. Berry's three operations reproduce in sign, while the DopR2 arm's
  baseline collapses to zero in four days against Handler Fig 6G's 0.827 and his own Fig S3A
  explant recovery needs 4.02 times `TONIC`. Every output silenced leaves the strengths bit
  identical, so expression drives no write. [Persistence](../learning/persistence.md).
- The review of 85ce80c, checked on the code and rerun: the postsynaptic test scored a
  dopamine-only write against an acetylcholine-and-dopamine experiment, and the recovery row
  delivered 1 s reminders against Yang's 1 min protocol. Both contracts are repaired, the two
  comparisons print unsupported, every unchanged block reproduces to the digit, and at Yang's
  durations the training nets potentiation under this rule while 1 min reminders contract the
  contrast fifteen-fold. The cascade at the rule's independent adaptive state has one variable
  per unit. The roadmap is reordered. [Review](research-review-2026-09-17.md).
- Step 7's compartment bank, six seeds, 40 of 43 bounds: one gamma-4 compartment keeps 0.266 of
  a pairing's write at 40 min under 25 s reads and 0.136 at 180 min, and that erasure is
  read-driven, not time-driven. A fast gamma and a slow alpha compartment under one rule form,
  fed by the same KC code and read as a sum, beat one compartment at the fast constants by
  0.031 and lose to one at the slow constants by 0.125 at identical state, since each column's
  retention depends on its own constants alone and the readout is their average. The coupled
  multiscale store at matched allocated state keeps 0.12 of its signal on `u_1` at 40 min, and
  at matched independent adaptive state it has one variable per unit and nothing by 20 min.
  [The bank](../learning/bank.md).

## Open correctness and identification issues

| Issue | Canonical record |
|---|---|
| The PN is silent at the assumed SIZ threshold on a converged reduction, and no tested generator reaches Gouwens' f-V or fires at -65 mV; the measured seal explains 2.0 of the 10.0 mV whole-cell shift; the uEPSC and uEPSP pair fixes no synaptic reversal; `lif`'s reversals are not shifted by the junction potential that shifts `FAMILIES` | [PN measurement](../olfaction/pn-measurement.md) |
| DM1's tonic drive five to eight times the recorded scale under every identified synapse and at any ORN rate, with 0.46 to 0.70 of the recorded voltage SD that release noise does not supply; the pair's r under the recording, where one antenna's contact counts anticorrelate across the two PNs; two sources 2.7-fold apart on DM4's ORN rate | [ORN transmission](../olfaction/orn-transmission.md#the-input-model), [Input statistics](../olfaction/input-statistics.md) |
| The PN's leak is still solved under its drive in `lif`, and the pinned leak with its re-pinned ORN route is a proposal; the LN's leak has no recording; `PRE_HALF` and the GABA-B shares are pinned at the solved leak; a division of release probability cannot lower a depleted synapse's tonic drive, so DM1's threefold excess needs a lower release ceiling or another presynaptic form; the PN rate waits on a generator that also delays Fig 8C's first spike by two intervals; no PN GABA-A decay is sourced | [Antennal lobe](../olfaction/antennal-lobe.md) |
| No synapse form identified above 20 Hz, where the recorded peak falls and the charge does not; K is DM4's synapse applied to every glomerulus, and a per-type `lif.DEPRESSION` row is a proposal; shared excitatory/inhibitory decay | [ORN transmission](../olfaction/orn-transmission.md), [step 15a's record](../olfaction/orn-synapse.md) |
| The KC inhibitory reversal under Inada's pipette, the PTX and PTX-plus-CGP shares at every reversal, the similar-odour overlap inherited from the prescribed PN rates, DoOR's 1:100 scale against Turner's 1:1,000 | [Odour representation](../mushroom-body/odour-representation.md), [APL controls](../mushroom-body/apl-controls.md) |
| The off-target write under weak activity, 26 to 1 after the voltage-dependent gate; the gate's three constants unsourced, and Handler's backward pin bounds the half-point from above at about 4.5 trace units; fixed-budget retention | [Interference](../learning/interference.md), [The gate as a rule form](../learning/gate.md), [Learning experiments](../learning/experiments.md) |
| The weak rate is sourced but the population is not: every unintended cell fires at the weak responder's own rate, where about 11% of KCs respond weakly to a given odour. The voltage form is untested rather than refuted, since a commanded cue delivers no depolarization | [The gate as a rule form](../learning/gate.md) |
| DoOR's scale is now a fitted dose model, but its blend rule is dose addition with no mixture recording behind it, its slope is shared because 3 to 27 points per receptor do not identify one, and 3-octanol and 4-methylcyclohexanol keep DoOR's merged consensus because Hallem never screened them | [The dose model](../olfaction/dose-model.md) |
| The Kenyon cells' reversal is one equation's solution at the model's APL conductance, not a measurement, and it reads -9.755 where Fig 5D reads -10; Fig 5D at saturation pins the reversal 10.6 mV below a pre-light baseline that tonic APL output sets, -67.8 mV where Inada's hold read -60, so the pin moves with `V_GRADED` and with how the hold is defined; inhibiting every unconnected KC or none against Inada's half; the loading control recruits 0.94% at the hold, below Turner's band, and the pair `V_GRADED` 20 at -72.7 mV that meets Fig 5D and the band is untested on the other Inada rows | [KC reversal](../mushroom-body/kc-reversal.md) |
| The off-target write's ratio depends on the start: 12.6 to 1 from strength 1 on silence against 0.17 to 0.20 from the tonic rest at the same 0.5 Hz; step 5's share law does not hold under `TONIC`; MBON05's charge contrast reverses sign at 5 Hz weak activity; the odour-driven rows have no gamma-4 synapse to write | [Retention](../learning/retention.md), [Interference](../learning/interference.md) |
| Reads at a depressed strength still write 1% per read and the matched-history contrast row is unmeasured; the gamma1pedc transfer under fast clearance; the one-pulse dose-response; the fit's silent start, unreachable from the tonic rest under `W_MAX` 8; the burst under continuous light; zero-dose gamma2 states; compartment invariance | [Tonic writing](../learning/tonic-writing.md), [Transduction audit](../learning/transduction-audit.md), [Bounded rule](../learning/bounded-rule.md); historical findings in [timing rule](../learning/timing-rule.md) |
| The KC-to-MBON level is 13A's context candidate and not a `lif.ROUTES` row, and at the tonic rest it is `benchmark.REST_LEVEL`; gamma compartments unresolved for MBON21 and MBON29 | [Circuit baseline](../learning/circuit-baseline.md), [Loop physiology](../learning/loop-physiology.md) |
| The KC-to-MBON level now rests on Hige's own gamma1pedc charge as well as the locust unitary, and it is conditional on the frame's recruitment, on his hold, which brackets it 5.13 to 6.38, and on the APL loading; MBON11 needs six times the anatomy rule's excitability for his spike count, which reads resistance and threshold together; the APL-to-MBON weight rests on two figures' different cells at 2 SEM; the MBON's chloride reversal is a prediction for Hige's pipette and turns on QX-314's unnamed salt; the model's gamma-4 MBON-to-DAN sign disagrees with Cohn 2015 Fig 3D | [Teaching loop](../learning/teaching-loop.md) |
| The odour rows run at Inada's frame, `kenyon.FRAME`, which recruits 15.0% +- 4.3% of KCs against Turner's 6 +- 5%, a/b at five times his share with a'/b' on it and g at four times, an order no APL strength changes and a point APL cannot set, since each a/b KC takes 33.6 APL synapses against 64.7 and 58.1 and Fig 4C reads -0.009 mV per spike against Inada's -1.1; the similar-over-dissimilar ratio stays near 2 against Chen's 1.24; no DAN fires under a plain odour and no MBON fires at the frozen strengths, though MBON05 fires at 13A's candidate level, and MBON05's charge moves under 1 pC between the learned branches at the frozen level, so the frame delivers a written state without a read that separates it; tau_m stays Chen's. The mixed frame, the reference arm, recruits 0.9% and no gamma cell | [KC frame](../mushroom-body/kc-frame.md), [Odour pathway](../mushroom-body/odour-pathway.md) |
| No write without a KC spike, so Handler's DopR1 forward potentiation is inexpressible; the model has no acetylcholine and no postsynaptic receptor operation, so Pribbenow's Fig 3h and his receptor knockdowns are unsupported comparisons rather than misses; no store a read does not erase, so Yang's reminder recovery is impossible under the affine update at 1 s or 1 min reminders, and no reproduction exists without a context input and the PPL1-alpha'2alpha2 route; a 1 min commanded cue with 12 pulses nets potentiation under this rule; the DopR1 arm's backward ratio sits above wild type at every gain, against Fig 6F; one shared read of `D` cannot carry Himmelreich's eleven-fold branch sensitivity, and the DopR2 arm's lifetime baseline collapses; Handler's Fig S3A explant recovery needs 4.02 times the assumed tonic rate; gamma1pedc and alpha2sc tile with one cell each, so no dose row separates them | [Induction](../learning/induction.md), [Persistence](../learning/persistence.md) |
| The causal read spends its eligibility wherever a trace meets dopamine, so no M1 variant selects weak responders against lures on the network; no local state at the KC-to-MBON synapse spares A from B's punishment through their shared MBON11 input; the protection reverses extinction on the stream; the latent recovers without the reminder's dopamine or a context, against Yang's controls | [Causal induction](../learning/causal-induction.md), [Persistence candidates](../learning/persistence-candidates.md) |
| The functional floor: the reference's 20 mV threshold, forced by ignition under sugar in the SEZ premotor network, silences the feeding relays, and no threshold, size power, inhibitory strength or adaptation opens a window; Shiu's own model on MaleCNS reads under his published screen and required columns | [Matched arms](matched-arms.md) |
| Step 20 corrects DPM's sign and supplies explicit homeostasis, APL split, boundary and normalized-strength arms. The native candidate still misses Inada thresholds and single-glomerulus peaks, four burst intervals, and benchmark acquisition and discrimination. Fitted baselines depend on the circuit's KC tonic; parameter transfer to historical whole-brain inputs does not preserve that context. Conditional affine fixed points do not establish stationarity or retention | [Operating points](../mushroom-body/operating-points.md) |

The 2026-09-14 review probes verified these specific defects and calculations, the
2026-09-15 reviews' probes verified the rule findings on the loaded circuit, and the review
after step 4's defects and arithmetic were verified on the code and `learning.resting`. None
reran a corrected whole-brain model or the learning report. Numerical parity remains evidence for the tested cases,
not a blanket guarantee or biological validation.

## Interpretation boundary

The record establishes anatomical predictive value, useful simulation machinery, constrained
local comparisons, and several diagnosed failures. It does not establish one physiologically
adequate whole-CNS reconstruction. The next execution steps are in [to-do.md](../../to-do.md).
