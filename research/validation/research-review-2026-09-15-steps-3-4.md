# Research review after learning steps 3 and 4

Review date: 2026-09-15. Reviewed revision: `f17faafb516164d1b2586695d5c48a1e36e2611f`, step 4 half way.
Scope: the project narrative, learning steps 3 and 4, the remaining roadmap, and the plasticity rule and experiment drivers.
The review was read-only with no full-network rerun; its independent checks concern equations and reporting arithmetic alone.
The reviewer could not open `data/learning-step4.log`, which is local, so the project's numbers are repository-reported results there.
Integrated on 2026-09-16 at `f5e6a9b4e7e0ef98922ff3e9a9d7fa2f6e43dc07`, fourteen commits later, where step 4 had completed on the fourth branch.
The two program defects were verified on the code and fixed, the arithmetic reproduced with `learning.resting`, and the topic records and [roadmap](../../to-do.md) carry the rest.
The checked findings live in [tonic writing](../learning/tonic-writing.md#after-step-4-the-review-checked); this is the dated source.
The report is local at `data/papers/reviews/mechanistic-review-2026-09-15.pdf`, catalogued in [validation assets](../assets/validation.md).

## Judgment

The direction is sound and steps 3 and 4's decisions were necessary: bounded strengths, separate compartments, untouched contacts preserved, event-ordered composition.
The strongest reading of step 4 is not yet justified, and several remaining steps should move earlier.
Candidate b stays provisional. Burst normalization and saturable clearance separate weak background dopamine from strong reinforcement under the tested assumptions; they do not jointly explain acquisition and retention.

The recommended next milestone is selective, memory-preserving updating in a functioning feedback loop, with the stimulation-to-measurement chain accounted for.
That does not postpone local learning until the brain is reconstructed. It separates experiments on a candidate rule from evidence that the rule explains a fly's learning.
As the [earlier review](research-review-2026-09-15.md) said, the two goals need separate evidence. More named molecules are not more causal explanation; added state must predict an intervention or time course the simpler model cannot.

## Findings

| # | Severity | Location | Issue | Evidence | Disposition |
|---|---|---|---|---|---|
| 1 | High | [OneKC.read_moves](../../learning.py#L1039) | A cue-only read from rest against an unprobed control is an operating-point test, not a memory-protection test. | Under identical drives every update composes to `w' = a w + b`, so a learned contrast contracts by `a` while a rest that maps to itself does not move. | Open: the matched-history contrast row, step 7's benchmark. |
| 2 | Medium | [candidate_rows](../../learning.py#L1106) | The closed-form relaxation was printed at `resting`'s 16-spike default for the one-spike candidates. | Step 3 constants: 17.19 min at 16 spikes, 1.155 at one. The screen printed 17.9 and 355 min for its one-spike rows; corrected 1.20 and 22.3. Simulated rows carry their own count. | Fixed; the table corrected beside the printed values. |
| 3 | Medium | [scan](../../learning.py#L687) | The scan varied `tau_d` from the live `RULE`, whose saturable clearance never reads it. | `tau_low = km / vmax if km > 0 else tau_d`; the axis no longer changed the process it named. | Fixed: the scan zeroes `km` and `vmax`, step 3's linear instrument. |
| 4 | Medium | [Step 4 record](../learning/tonic-writing.md) | "What fails is the induction's transfer, not retention" is stronger than the evidence. | Pulse calibration, initial state and observation mapping also differ between the Handler and Hige rows. | Softened to the best-supported reading among the tested candidates. |
| 5 | Medium | Same | "Retains indefinitely" for the cooperative read. | A Hill read is positive at every positive dopamine; a flat 16 h trajectory under a 1e-10 cutoff is slow or unresolved drift over that horizon. | Corrected to the tested horizon. |
| 6 | Medium | [PULSE_SPIKES](../../learning.py#L73) | Hige's 16-spike light burst is assigned to Handler's ATP pulse, whose GCaMP validation counts nothing. | The digitized counts fall from 13 to 10 across pulses; under saturable clearance dense and sparse trains differ through release, timing, adaptation and uptake. | Open: sensitivity over the measured range and within-train attenuation, step 4's audit. |
| 7 | Medium | [clearance](../../learning.py#L898) | `vmax` is pinned to a 1.9 s fluorescence e-fold, a sensor observable. | GRAB-DA1m has its own kinetics; Vickrey 2013's transporter kinetics are larval and do not pin 100 ms. | Open: a forward sensor model against release and uptake-plus-diffusion alternatives. |
| 8 | Medium | [whole_cell](../../learning.py#L950) | The 0.78 dosed share is an anatomical share, not a share of baseline current. | With dosed contacts at rest `s` and undosed at 1, `R = (0.22 + 0.78 s r) / (0.22 + 0.78 s)`: at `s` 4.3 a fixed-share 0.51 reads 0.41. | Open: a declared alternative map in the audit, not a corrected result. |
| 9 | Medium | Silent fits | The silent fits start at strength 1; the tonic rows start at a rest several times larger, so headroom and normalized acquisition differ. | Removing background input does not reset a stored weight to one; preparation history must explain the difference. | Open, the audit. |
| 10 | Low | [Observers](../../plasticity.py#L479) | cAMP and ER calcium are observers, not causes, of the update. | Changing an observer's constant cannot show a causal effect on learning. | Recorded; a causal comparison is an intervention on an intermediate. |
| 11 | Low | Session launches | Exact trace integration is not coupled-circuit convergence. | Delayed expression still moves currents, threshold crossings and endogenous DAN activity. | Step 8 requires joint convergence of currents, spikes, teaching and state. |
| 12 | Low | Capacity comparisons | One resource account. | Strengths receiving identical updates from identical starts are not separate degrees of freedom; diagnostic history must not become an external store. | Steps 7 and 19 report adaptive state and compute separately. |
| 13 | Low | Evidence package | Pivotal logs are workstation-local. | The reviewer could not open the step 4 log. | Open: compact machine-readable tables in a versioned artifact. |
| 14 | Low | Receptor labels | DopR2 / Dop1R2 / DAMB is not Dop2R. | Hiramatsu 2025's Dop2R is D2-like, beside Dop1R1. | Disambiguated in [mechanisms](../learning/mechanisms.md#timing-and-dopamine-receptors). |

## A stable resting state can still erase memory

Depression is `w <- exp(-A) w` and potentiation `w <- exp(-E) w + W_max (1 - exp(-E))` for nonnegative drives `A` and `E`.
Under identical future KC and DAN events and traces any sequence composes to `w_after = a w_before + b`, so two histories that differ only in learned strength obey `dw_after = a dw_before`.
The retention quantity is the contrast between histories, not the drift of the rest.
The identity is conditional on the same future drives; a recurrent circuit whose teaching depends on its learned state need not follow one map.

The counterexample `w' = 0.8 w + 0.4` holds a rest of 2 fixed, moves a learned 0.4 to 0.72, and after sixteen reads leaves 2.8% of the contrast.
That is algebra, not candidate b's rate. The reviewer's steady-mean approximation for a 20-spike cue at the frozen constants retains 0.989 of the contrast per read, neglecting fluctuations and circuit coupling.
The network's depressed strength climbing from 1.38 to 1.87 over 24 reads, about 1% of the remaining memory per read, is the nearest measured row, in [tonic writing](../learning/tonic-writing.md#step-4-the-burst-the-kernel-and-the-candidates).

The experiment: matched histories ending depressed, unmodified and potentiated, with matched other state and future inputs, exposed to background, irrelevant cues, retrieval and new learning.
Measure the contrast's contraction after each event beside the output response, on isolated snapshot probes and on a cumulative trajectory, and report acquisition separately so a weak induction is not read as fast loss.
This sharpens homeostasis: stable operation is desirable, returning every memory-bearing coordinate to one equilibrium is not.
A single-state synapse may still suffice inside a selective feedback system; the experiment measures what such a system must preserve.

## The stimulation-to-measurement chain

Stimulation, DAN spikes, dopamine release and clearance, receptor signalling, transmission, voltage and calcium and spikes, behaviour.
A fit at the end compensates for errors earlier, and the architecture is explicit enough to examine the compensations.

| Stage | Present assumption | What to vary or add |
|---|---|---|
| DAN spikes | 16 spikes per pulse on Hige's light and Handler's ATP pulse alike | The digitized range, 12.4 to 18.5, and the 13-to-10 decline across pulses |
| Dose | A full compartment pulse is one unit regardless of tiling count | Weak tiling dependence under a linear read is partly the normalization |
| Tonic rates | One gamma1pedc PPL1 rate on every tiling DAN, PAM included; a KC baseline from another preparation | Distribution and correlation, not the means alone |
| Clearance | `vmax` from the 1.9 s fluorescence e-fold at a declared 100 ms low-level constant | Sensor state `ds/dt = k_on D (1 - s) - k_off s` read as fluorescence; release and uptake-plus-diffusion alternatives. Five instantaneous pulses against 16 spikes over 100 ms move the e-fold 44 ms, the reviewer's check |
| Observable | Handler's dendritic ratio as compartment strength; Hige's spike criteria as strength or charge | A threshold readout maps input 0.65 to spikes 0.35 at threshold 0.4615; Hige's synaptic currents bridge transmission and firing |
| Whole cell | `0.22 + 0.78 r` | `(0.22 + 0.78 s r) / (0.22 + 0.78 s)` when dosed contacts rest at `s` |
| Initial state | Silent fits from 1, tonic rows from the rest | Headroom differs; preparation history must explain it |

## The compact recipe, as a hypothesis

The [representation record](../learning/representation.md#state-sufficiency-and-molecular-abstraction) owns the operations table; the review's additions are its discriminators for preserving and revising information.
Selective writing may matter as much as slow storage: persistence does not stop the wrong information being written, and the mAChR-B comparison must match initial acquisition with weak activity present or a gate reads protective by weakening all learning.
The teacher cannot stay external: forced dopamine identifies a rule and hands it the timing and identity of its instruction. Heterogeneous DAN populations can carry prediction-error-like teaching without every DAN becoming a scalar error neuron, Jiang and Litwin-Kumar 2021.
A compartment bank is not the Benna and Fusi cascade, whose fast and slow variables interact in both directions; a failed bank does not by itself require a protected state.
One-shot learning updates a system whose representations, receptors and operating conditions already exist. State sufficiency remains the abstraction test.

## Roadmap changes

| Steps | Recommendation | Applied |
|---|---|---|
| 4, with 9's induction rows | Audit pulse calibration, initial state, sensor dynamics and observation mapping now; keep b provisional | Step 4 carries the audit as its open item |
| 5 and 6 | Together, centred on actual synaptic changes, weak activity, cue reliability and matched acquisition | The mAChR-B comparison is step 5's main comparison, not its third branch |
| 7 | Run now as a declared candidate-rule benchmark; repeat after the audit and feedback checks; contrast, cumulative retrieval and capacity against load | Step 7's contrast benchmark runs alongside 4's audit, in two resource accounts |
| 8 and a minimal 14 | Bring forward beside early 7 | Step 8 runs alongside 7 and requires joint convergence; 14's minimal form starts with it |
| 9 | Split early induction from later storage and expression; drop the categorical bank branch | Step 9's induction rows run with the audit; step 7's third branch compares a coupled multiscale store first |
| 10 to 13 | A parallel physiological track; convergence and matched preparations before adoption | Unchanged |
| 15 to 18 | A transfer test, intermediate sensory constraints, a defined closed loop with body-controller controls | Unchanged |
| 19 | Ensembles, nulls, generalization and budgets start now | Step 19 says so |

Decision language: "only X rescued this" becomes "X is the best-supported explanation among the tested candidates"; no visible drift is not indefinite retention; a passed structural test is not physiological validation; a fall in output is not loss of stored information.

## Independent checks

The reviewer's `readonly_checks.py` and `algebra_checks.json`, SHA-256 `93db90de...d4da` and `4e66782b...bdfe`, were not supplied with the report.
Rows marked reproduced were recomputed this session with `learning.resting` at `learning.TONIC`.

| Check | Result | Status |
|---|---|---|
| Affine composition over 120 bounded updates | Residual 4.4e-16; composite slope 0.187 | Reviewer's |
| Inert-rest counterexample, sixteen reads | Rest 2 to 2; 0.4 to 0.72; 2.81% of the contrast left | Algebra |
| Step 3 constants, closed form | 17.192 min at 16 spikes; 1.155 min at one | Reproduced |
| Frozen candidate b, closed form | 314.447 min at 16 spikes. The screen candidate's 323.3 min and the measured full-compartment 288.2 min are different quantities | Reproduced; [tonic writing](../learning/tonic-writing.md#after-step-4-the-review-checked) |
| Conditional whole-cell map | 0.51 to 0.410464 at dosed rest 4.3 and undosed 1 | Algebra |
| Threshold readout | Input 0.65 to spikes 0.35 at threshold 0.461538 | Algebra |
| Clearance calibration geometry | `vmax` 0.00152083755 and e-fold 1899.03 ms on five instantaneous pulses; 1854.66 ms after the last of 16 spikes over 100 ms | Reviewer's |
| Steady-mean contrast per 20-spike read | 0.98945 at the frozen constants | Reviewer's approximation |

## Sources the review added

Vickrey, Xiao and Venton 2013, transporter kinetics in larva, [doi](https://doi.org/10.1021/cn400019q), and Hiramatsu et al. 2025, Dop1R1 and Dop2R in the same neurons, [doi](https://doi.org/10.7554/eLife.98358.3), enter [mechanisms](../learning/mechanisms.md).
Jiang and Litwin-Kumar 2021 and Benna and Fusi 2016 are in [published models](../methods/published-models.md) and mechanisms. Hige 2015, Handler 2019, Sun 2018, Pribbenow 2022 and Manoim Wolkovitz 2026 are cited in the learning records.
