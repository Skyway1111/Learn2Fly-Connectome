# Current model and evidence

## Model configuration

The current scientific baseline is the model recorded after PN step 3 on 2026-09-14.
`reflexes.PARAMS` uses `lif.NETWORK_GAIN = 0.0565`. The ORN route has gain 0.07844,
approximately 1.388 times the network gain. Its fast resource uses effective release
0.2243 and recovery 3,507 ms, with the second excitatory component retained.

The network uses conductance LIF units, family-specific operating parameters, reference
leaks under acute interventions, graded APL, sensory terminals, and two release resources.
The default baseline is 1 s. GABA-B routes are implemented but not globally active by default.
The session owns bounded strength per KC-to-MBON pair and compartment, `plasticity.RULE`,
hash `dfacca024c1686ca`, mixed linearly into the factor read by both kernels per launch.
Dopamine clears saturably at a 100 ms low-level constant with `vmax` pinned by Handler's
1.9 s train decay, and a commanded pulse is a burst of 16 spikes over 240 ms, Hige's Fig S2D.
The anatomy remains immutable. `learning.TONIC` pins KC 0.1 Hz and DAN 0.888657 Hz with
explicit rate-transfer assumptions. The [bounded-rule record](../learning/bounded-rule.md)
owns the bounded form; [tonic writing](../learning/tonic-writing.md) owns the transduction
and its candidates. Full PN cable, reduced alternatives, and graded optic-lobe models remain
separate probes.

The learning circuit is frozen at that same model: `conditioning.FROZEN` on
`kenyon.mushroom_body`, code `4a0fc893834a3ea2`, graph `27e368cac915e7ba`, rules
`be682e39761d9f37`. [Circuit baseline](../learning/circuit-baseline.md) records its census,
range, and limits; step 2 reproduced the graph and rule hashes before its rule entered. The
step-2 fit, interval scans, receptor arms, and Hige transfers are the
[timing rule](../learning/timing-rule.md), `data/learning-step2.log`.

## Latest combined physiology record

Evidence: [physiology-step3.log](../../data/physiology-step3.log), 386 s wall time.
The run records revision `0b6084e6ff0f329b49e5054b3c4e27ad88db896b+dirty`, code hash
`e704177e76a8219b`, graph hash `58341e48b057d6d5`, and rule hash `24e4731c7d3c314e`.
The log also prints identities for benchmark-specific derived configurations.

| Measurement | Step 3 | Earlier 15a phase B |
|---|---:|---:|
| Failed gate checks, summed across six seeds | 17 | 6 |
| Shiu held-out balanced accuracy | 0.516 | 0.551 |
| GF waveform R2, r/v 40 | 0.52 | 0.51 |
| LC4 decay, ms, recorded reference 9 | 10 | 9 |
| Propagation balanced accuracy | 0.723 | 0.699 |
| Propagation Spearman correlation | 0.529 | 0.475 |
| IS-P misses | 3 | 3 |
| Picrotoxin censored | 6 of 6 | 6 of 6 |
| E-PG/P-EN2 train ignition | 0% / 0% | 0% / 0% |

The 17 failures are six weak-sugar failures, six odor-PN-peak failures, one network-return
failure, and four MN9-return failures. Four distinct checks fail at least once, so 13 of
17 checks pass on every seed. This is not 17 failures in a single trial.

The graph supports low unstimulated network activity and strong-sugar MN9 activation.
It does not yet reproduce the required resting physiology, weak-dose response, odor peaks,
or reliable post-sugar recovery. Improvement in propagation accompanies a decline in the
held-out mean. Historical scores cannot be combined into one model's validation claim.

## Other established results

- Signed anatomy predicts 32 of 43 optic-lobe polarity labels, balanced agreement 0.741.
  This is a static anatomical result, not a validation of the network dynamics.
- APL loading-matched configurations recruit KCs within the stated experimental range.
  Similar-odor count correlations remain about 0.84–0.86, with unresolved observation matching.
- The full passive PN cable improves waveform and clamp-frame comparisons.
  The reduced model's numerical and threshold interpretation prevent a definitive firing verdict.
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

## Open correctness and identification issues

| Issue | Canonical record |
|---|---|
| Assumed SIZ threshold mislabeled as somatic; reduced cable depends strongly on step size | [PN mechanisms](../olfaction/pn-mechanisms.md) |
| Resting-input inference, true ORN rates, conditional release variance, and covariance | [Input statistics](../olfaction/input-statistics.md) |
| Depression mismatch already at 7 Hz, shared excitatory/inhibitory decay | [ORN transmission](../olfaction/orn-synapse.md) |
| Holding conditions, calcium/spike observation, APL strength/locality/persistence | [APL controls](../mushroom-body/apl-controls.md) |
| Selective writing, fixed-budget retention | [Learning experiments](../learning/experiments.md) |
| Reads at a depressed strength still write 1% per read and the matched-history contrast row is unmeasured; the gamma1pedc transfer under fast clearance; the one-pulse dose-response; the burst count's transfer to Handler's pulse, the sensor-pinned clearance, the whole-cell map's baseline weighting and the silent fits' start; the burst under continuous light; zero-dose gamma2 states; compartment invariance | [Tonic writing](../learning/tonic-writing.md), [Bounded rule](../learning/bounded-rule.md); historical findings in [timing rule](../learning/timing-rule.md) |
| KC-to-MBON transmission strength unpinned; gamma compartments unresolved for MBON21 and MBON29 | [Circuit baseline](../learning/circuit-baseline.md) |

The 2026-09-14 review probes verified these specific defects and calculations, the
2026-09-15 reviews' probes verified the rule findings on the loaded circuit, and the review
after step 4's defects and arithmetic were verified on the code and `learning.resting`. None
reran a corrected whole-brain model or the learning report. Numerical parity remains evidence for the tested cases,
not a blanket guarantee or biological validation.

## Interpretation boundary

The record establishes anatomical predictive value, useful simulation machinery, constrained
local comparisons, and several diagnosed failures. It does not establish one physiologically
adequate whole-CNS reconstruction. The next execution steps are in [to-do.md](../../to-do.md).
