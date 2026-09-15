# Current model and evidence

## Model configuration

The current scientific baseline is the model recorded after PN step 3 on 2026-09-14.
`reflexes.PARAMS` uses `lif.NETWORK_GAIN = 0.0565`. The ORN route has gain 0.07844,
approximately 1.388 times the network gain. Its fast resource uses effective release
0.2243 and recovery 3,507 ms, with the second excitatory component retained.

The network uses conductance LIF units, family-specific operating parameters, reference
leaks under acute interventions, graded APL, sensory terminals, and two release resources.
The default baseline is 1 s. GABA-B routes are implemented but not globally active by default.
The session owns a local timing rule on the KC-to-MBON edges, `plasticity.RULE`, hash
`f5d8dd287435ebc9`, read by both kernels per launch; the pooled modulatory state stays unread
and the anatomy immutable. The full PN cable, reduced alternatives, and graded optic-lobe
model remain separate probes.

The learning circuit is frozen at that same model: `conditioning.FROZEN` on
`kenyon.mushroom_body`, code `4a0fc893834a3ea2`, graph `27e368cac915e7ba`, rules
`be682e39761d9f37`. [Circuit baseline](../learning/circuit-baseline.md) records its census,
range, and limits; step 2 reproduced the graph and rule hashes before its rule entered. The
rule's fit, its interval scans, the receptor arms and the Hige transfers are the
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
- The simulator implements durable electrical and short-term resource state.
  It has no demonstrated learned memory or continual-learning result.
- The gamma-4 outputs give a reproducible, linear charge readout under a commanded KC cue.
  No pattern makes MBON05 spike: an APL shunt of 26.6 nS against 6.9 nS of mean excitation holds it below threshold.
- One local rule fit on Handler's rasters holds every declared held-out timing bound on the
  network (Spearman 0.89 over six intervals), holds the five receptor-arm signs, and transfers
  Hige's forward LTD (79% against 90%) and CS- overlap (23% against 27%) to gamma1pedc without
  refitting. It potentiates gamma1pedc under backward pairing where Hige reads a null, its
  efficacy is unbounded, and its unpaired control couples at 5%.

## Open correctness and identification issues

| Issue | Canonical record |
|---|---|
| Assumed SIZ threshold mislabeled as somatic; reduced cable depends strongly on step size | [PN mechanisms](../olfaction/pn-mechanisms.md) |
| Resting-input inference, true ORN rates, conditional release variance, and covariance | [Input statistics](../olfaction/input-statistics.md) |
| Depression mismatch already at 7 Hz, shared excitatory/inhibitory decay | [ORN transmission](../olfaction/orn-synapse.md) |
| Holding conditions, calcium/spike observation, APL strength/locality/persistence | [APL controls](../mushroom-body/apl-controls.md) |
| Selective writing, fixed-budget retention | [Learning experiments](../learning/experiments.md) |
| Unbounded efficacy, the 3 s KC trace's coupling at 10 s, compartment invariance against Hige's backward and alpha2sc rows, bilateral PPL1 cells | [Timing rule](../learning/timing-rule.md) |
| KC-to-MBON transmission strength unpinned; gamma compartments unresolved for MBON21 and MBON29 | [Circuit baseline](../learning/circuit-baseline.md) |

The 2026-09-14 review probes verified these specific defects and calculations. They did not
rerun a corrected whole-brain model. Numerical parity remains evidence for the tested cases,
not a blanket guarantee or biological validation.

## Interpretation boundary

The record establishes anatomical predictive value, useful simulation machinery, constrained
local comparisons, and several diagnosed failures. It does not establish one physiologically
adequate whole-CNS reconstruction. The next execution steps are in [to-do.md](../../to-do.md).
