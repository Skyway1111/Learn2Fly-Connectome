# Findings index

Detailed findings live with their topic. Add new root causes to that canonical record and
update this index when a new category is needed. Historical failures retain their original
configuration; current limitations are labeled separately.

| Problem | Reference |
|---|---|
| Delays, pending inputs, reset, refractory semantics, reference leak, probe identity | [Numerical findings](docs/simulation/numerical-findings.md) |
| Censored continuation, forced-spike collisions, soma side against dendrite side, stimuli outside a run | [Numerical findings](docs/simulation/numerical-findings.md) |
| CUDA synchronization, event pools, array identity, state ordering, compiler layout | [GPU findings](docs/simulation/gpu-findings.md) |
| Registers set the cooperative grid and `grid.sync` does not; a graded sender's fan-out does not show in the spike record; a batch narrower than a warp wastes its lanes; a windowed-launch guard must clip the trial start into its window | [GPU findings](docs/simulation/gpu-findings.md), [Numerical findings](docs/simulation/numerical-findings.md) |
| A rule phase inside a cooperative launch is latency-bound at 0.35 events a block, and a dose advances one compartment and not the row; a dead run's `fired` goes stale; an event stamped as a window origin plus a step product rounds twice; padding unequal branches so they batch costs more than the batch saves | [GPU findings](docs/simulation/gpu-findings.md), [Numerical findings](docs/simulation/numerical-findings.md) |
| Windows paths, compilation, redirected output, historical edit hooks | [Environment findings](docs/simulation/environment.md) |
| Data selection, release differences, schemas, source URLs | [Connectome sources](research/data/connectomes.md) |
| Source access, supplements, figure acquisition | [Acquisition findings](research/data/acquisition.md) |
| Scales, event detection, recording frames, masks, current/voltage distinctions | [Digitization findings](research/data/digitization.md) |
| Input moments, ORN census, release noise, covariance | [Input statistics](research/olfaction/input-statistics.md) |
| Threshold provenance and reduced-cable time-step error | [PN mechanisms](research/olfaction/pn-mechanisms.md) |
| Depression, conditioning history, and kinetic transfer | [ORN synapse](research/olfaction/orn-synapse.md) |
| Inhibitory routes, solved leak, gain, and controller interpretations | [Olfaction](research/olfaction/README.md) |
| APL loading, locality, persistence, and observation mismatch | [APL controls](research/mushroom-body/apl-controls.md) |
| Sparse representations, selective writing, retention, and recovery | [Learning](research/learning/README.md) |
| Frozen learning circuit, MBON readouts, the APL shunt, gamma compartments | [Circuit baseline](research/learning/circuit-baseline.md) |
| Handler's interval sign, the tau_k grid's cap, bilateral PPL1 cells, the unbounded efficacy, the Hige compartment misses | [Timing rule](research/learning/timing-rule.md) |
| An efficacy applied after the float32 gain product, a lazy trace read before its sweep, a rule built on a one-sided KC subset, a verdict that counts a None block as a pass, the factor reaching the kernel a launch late, a stored replay's remainder as a difference of sums | [Numerical findings](docs/simulation/numerical-findings.md) |
| No resting point under tonic activity, one efficacy scaling contacts outside the dosed compartment, the sensor-convolved dopamine decay, the compartment misses as time constants | [Timing rule](research/learning/timing-rule.md#after-the-freeze-the-two-reviews-cross-checked); the [research review](research/validation/research-review-2026-09-15.md) is the dated source |
| Gate degeneracy, fit bounds, null strength, and transmitter selection | [Validation](research/validation/README.md) |
| Bounded updates require event-ordered affine composition; launch-summed drives reorder induction | [Bounded rule](research/learning/bounded-rule.md#state-and-observation) |
| Handler ROI against whole-cell ceiling floor; CRE gamma contacts dilute different reads | [Bounded rule](research/learning/bounded-rule.md#cre-contacts-and-dose-coverage) |
| Zero-dose gamma2 states preserve their starts; tonic writes relax in about a minute; early reads can write again | [Bounded rule](research/learning/bounded-rule.md) |
| Raw versus evoked spikes; unidentifiable relaxation; right-hand figure axes; dense allocation before a sparse draw | [Numerical findings](docs/simulation/numerical-findings.md), [Bounded rule](research/learning/bounded-rule.md) |
| A cue-only read under tonic activity is a write; the tonic dopamine trace is 0.56 of the backward-pairing trace; no refit of the rule's constants retains 40 min; Hige recorded in vivo; a spontaneous spike doses a full pulse where one DAN tiles a compartment | [Tonic writing](research/learning/tonic-writing.md) |
| A 1 ms light pulse is a 16-spike burst, not one spike; fast clearance separates Hige's 2 Hz pulses and cuts the gamma1pedc transfer by a third; a spontaneous KC spike inside a dopamine transient rewrites a pairing; a nonlinear trace needs quadrature, not a 1 ms sub-step; the per-launch sweep made the rule the report's bottleneck; a screen declared on the live `RULE` moves with it; a one-step forced window off the grid rounds to zero or two steps and the kernel delivered 12 of 16 | [Tonic writing](research/learning/tonic-writing.md#step-4-the-burst-the-kernel-and-the-candidates), [Numerical findings](docs/simulation/numerical-findings.md) |
| A closed-form helper's default spike count applied to a one-spike candidate; a scan axis inert once saturable clearance owns the timescale; a read from rest is an operating-point test, since the affine update contracts a learned contrast while the rest holds; a flat finite trajectory is not indefinite retention; Handler's DopR2 (Dop1R2, DAMB) is not Dop2R | [Tonic writing](research/learning/tonic-writing.md#after-step-4-the-review-checked); the [review after steps 3 and 4](research/validation/research-review-2026-09-15-steps-3-4.md) is the dated source; [mechanisms](research/learning/mechanisms.md#timing-and-dopamine-receptors) |
| Overlapping scatter markers split along the front marker's outline; a representative raster must land inside the summary panel's range | [Digitization findings](research/data/digitization.md) |
| Loom inverse input, GF timing, optic-lobe polarity | [Vision](research/vision/README.md) |
