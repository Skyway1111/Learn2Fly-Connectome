# Step 2: the causal local learning rule

Execution plan for [to-do item 2](../../to-do.md): decisions, phases, predictions, and the
gate. The findings come from the code, from graph and synapse-file probes run on
2026-09-15, from Handler 2019 (PMC9012144, its seven figures and page text in
`data/papers/handler-2019/`) and from Hige 2015 (PMC4674068, the XML and the publisher
PDF in `data/papers/hige-2015/`). The step-1 record is
[circuit-baseline.md](../../research/learning/circuit-baseline.md).

## Acceptance, made checkable

| To-do clause | Evidence that closes it |
|---|---|
| Reproduce the frozen identity before a rule enters | `python -m learn2fly.learning.conditioning` at ca8b7e2 prints graph `27e368cac915e7ba` and rules `be682e39761d9f37`, no run censored, paired equal to unpaired. The code hash digests every source file and changes with any edit, so it is not the pin |
| Session-owned KC-to-MBON efficacy | `Session(c, p, seeds, rule=)` carries one efficacy vector per replicate over the plastic edges. The anatomy's `weight` is never written. Snapshot and restore carry the rule's state. The f64 parity test pushes a random efficacy through both kernels spike for spike |
| The smallest local states that distinguish order | Per KC, one calcium trace. Per KC and compartment, one dopamine trace and one two-stage IP3 trace. Nothing else feeds the efficacy. cAMP and ER calcium are observables beside them. The report prints the state count per replicate |
| Dopamine read by compartment | A DAN spike enters the compartment its type tiles, on the hemisphere its KC synapses name. `COMPARTMENT_DANS` holds the tiling, each entry verified by DAN-to-MBON pairing. A gamma-5 pairing moves MBON05's charge only through its off-gamma4 synapses |
| No trial label or future information | The rule reads past spike times and the clock, nothing else. A test feeds one spike train through two different launch splits and gets one state |
| One shot defined and Handler conditions split before fitting | The "One shot" and "Development and held-out" tables below, committed before `build_handler.py` runs |
| Held-out timing within declared bounds | The bounds table: the signs at the withheld intervals, the zero crossing, the null at 6 s, Spearman over the six |
| DopR1 and DopR2 within declared bounds | Each receptor arm deletes its branch without retuning. Five signed predictions, four must hold, the miss named |
| Hige transfers to the correctly mapped circuit without refitting | MBON11 under PPL101 with the frozen constants: the forward charge reduction, the one-third-overlap pattern and the backward arm inside the bounds table. The spike row where MBON11 spikes |
| LTD without postsynaptic MBON spikes | Structural, because the rule reads no postsynaptic variable. One run with MBON11's threshold removed gives bit-identical efficacy |
| Persistence across a launch-boundary spike | A session split at the step of a KC spike, and one split at a DAN pulse's step, reproduce the unsplit efficacy and every trace within 1e-12 |

## What the code and data say

**Handler's sign convention is the reverse of the project note.** Fig 2E's axis reads
"ISI (s) [DAN start - KC start]". So -1.2 s is DAN first, backward pairing,
potentiation, and +0.5 s is KC first, forward pairing, depression. Fig 6E labels them
that way. `mechanisms.md` says "forward -1.2 s and backward +0.5 s". Phase A corrects
the sentence and TRAPS gets the row.

**Handler's readout is dendritic calcium, and the text gives no per-interval number.**
The assay is an ex vivo explant. Acetylcholine iontophoresed onto the calyx for 0.5 s
drives the KCs. ATP on P2X2, five 100 ms pulses at 20 ms gaps over 0.6 s, drives the
PAM gamma4/5 DANs. The readout is the gamma-4 MBON's GCaMP6s peak in the 2 s after KC
stimulation, two pre and two post reads at least 20 s apart, one pairing, n 5 to 6. The
six intervals are -6, -1.2, -0.6, 0, +0.5 and +6 s. Read by eye from the figures, to be
digitized: the change in peak dF/F is about +0.15, +1.55, +0.3, -0.85, -0.5 and -0.1
(Fig 2E). Fig 6E's wild type reads 1.2 to 0.45 at +0.5 s, a 62% loss, and 1.2 to 2.8 at
-1.2 s, a 133% gain. cAMP, EPAC dR/R in the gamma4/5 KC axons, reads 0.07, 0.10, 0.11,
0.16, 0.11 and 0.07, and the level at 6 s is DAN-alone cAMP. ER calcium, dF/F, reads
+0.01, -0.065, -0.03, 0.0, +0.01 and +0.01 (Fig 5E). The knockouts at -1.2 and +0.5 s
(Fig 6): DopR1-/- has cAMP 0.03 to 0.04 in both, keeps the ER release, and reads 1.35 to
1.6 forward, an 18% gain, and 1.3 to 2.1 backward, a 60% gain. DopR2-/- keeps cAMP, loses
the ER release, and reads 1.05 to 0.5 forward, a 52% loss, and 1.2 to 0.45 backward, a
62% loss. The Gq inhibitor YM-254890 blocks the ER release and the potentiation (Fig S7).
Dopamine release is identical across forward, backward and DAN-alone pairing on GRAB-DA1m,
VMAT-pHluorin and DAN GCaMP (Fig 5A to C), and the GRAB trace decays within about 3 s.
Behavior (Fig 2A and B) uses a 2 s odor, a 1 s DAN pulse and the intervals -6, -2, 0, +1
and +6 s. In vivo (Fig 4), forward is a 10 s odor with the LED in its last second, and
backward is a 1 s LED, a 1 s gap, then the odor. One forward trial reverses one backward
trial and the reverse (Fig S3). The supplements sit behind PMC's download interstitial.
`acquisition.md` names the Playwright route.

**Hige 2015, from the XML.** MBON-gamma1pedc, whole-cell in vivo. Forward: a 1 s odor and
four 1 ms pulses at 2 Hz from 0.2 s, so at 0.2, 0.7, 1.2 and 1.7 s. Backward: the odor
0.5 s after the last pulse, so pulses at -2.0, -1.5, -1.0 and -0.5 s. One pairing. Reads
over 0 to 1.4 s with the spontaneous rate subtracted, held at -60 or -70 mV. Spikes fall
from 118 +- 8.3 to 24 +- 7.4, 80 +- 5.7%, n 7. Charge falls 90 +- 3.7% under QX-314, n 5.
The CS- at 33% KC overlap falls 27 +- 7.1% with four pulses and 20 +- 6.3% with one.
Backward has no effect, p > 0.05, n 7. The LTD lasts over 40 min. One pulse suffices in
gamma1pedc. In alpha2sc four pulses do nothing, n 7, and a 1 min odor with 120 pulses at
2 Hz gives a robust LTD, n 6. Pairing in voltage clamp suppresses 83% of the spikes and
leaves the LTD. The KC code and the KC excitability do not change. The spikes per light
pulse are in Fig S2, a supplement not yet fetched.

**The Hige circuit exists in the graph.** MBON11, gamma1pedc>alpha/beta, GABA: cell 1306
with its soma on the right receives 24,597 KC synapses, 14,398 in gL, 5,090 in PED and
1,985 in aL, from KCg-m, KCab and KCg-d. Cell 655 with its soma on the left receives
16,863. PPL101, one cell per side, pairs with MBON11 in gL with 1,517 synapses and in PED
with 529. MBON18, alpha2sc, acetylcholine, receives 6,940 and 6,985 KC synapses, all in
aL, from KCab. PPL105 pairs with MBON18 in aL with 404 synapses and with MBON13 in the
alpha-prime lobe with 619. PAM11 pairs with MBON07 in aL with 1,241 and PPL106 with
MBON14 in aL with 857. The compartment rule labels gL only. PED and aL have no references.

**Dopamine dose by anatomy.** DAN-to-KC synapses per KC per DAN cell: PAM08 and PAM07 in
gL 0.39, from 64 cells at 25 per KC. PPL101 2.29 in gL and 0.99 in PED, from one cell at
4.6 and 2.0 per KC. PPL105 1.42, PPL106 1.82, PAM11 0.23, PAM01 0.28, PAM12 0.30. Per
commanded pulse the 31 right PAMs put about 12 synapses of dopamine on a right gamma KC,
and one PPL101 spike puts about 6.6. Neither a per-cell-mean dose nor an anatomical one
predicts gamma1pedc's one-pulse sensitivity from anatomy. Hige's Fig S2 holds the missing
number.

**The kernels.** `m` is one state per postsynaptic cell, pooled over every modulatory
sender and every compartment at `TAU_MOD` 1,000 ms, and nothing reads it. It is not the
compartment signal and stays unread. A batch has one weight array: `gpu._upload(fast)`
caches by identity and `build()` reads `p.weight[e + lane]`. Per-replicate efficacy
therefore needs a per-run factor on the plastic edges. The CPU kernel takes its `fast`
array per launch and needs no kernel change. Both kernels multiply the float32 weight by
`exc = float32(gain * G_SYN)`. An efficacy applied after that product breaks f64 parity.
One applied to the float32 weight before it keeps parity. `Session.run` slices one raster
per experience across launches and returns every spike, forced and intrinsic, on session
time. `snapshot` copies the backend state only, and the restore test compares every
`State` field, so the rule's state rides the session's snapshot, not the kernel's.

**The rasters decide induction.** The rule is presynaptic and reads KC and DAN spike
times. At the frozen pattern both are commanded and the DANs fire nothing of their own.
Induction under any protocol therefore follows from the rasters, and the network enters
at expression, where charge is linear in efficacy by the efficacy scan. The fit runs on
rasters in seconds. The runs verify through the real pipeline.

## Decisions

1. **The rule runs between launches on the spike record, exactly.** The kernels get one
   addition, a per-run multiplier on the plastic edges. The rule's states are linear
   filters driven by spike impulses, so the state between events has a closed form, and a
   launch boundary is invisible to it. `Session.run(launch_ms=)` sets the resolution at
   which efficacy changes reach the kernel. The in-kernel alternative would put
   per-synapse traces in two kernels with parity tests for each. Two homes for one rule
   is rejected.
2. **Efficacy is a log factor per plastic edge.** `w_e = weight_e * exp(u_e)`, with `u` 0
   at the start and the anatomy immutable. At each launch end `u_e += eta_E * Pot_e -
   eta_A * Acc_e`. Step 2 sets no bound and flags a factor above 4 or below 0.02.
   Saturation and decay belong to step 8.
3. **States.** Per KC, `k_i`, the calcium trace with decay `TAU_K`. Per KC and
   compartment, `D_ic`, the dopamine trace with decay `TAU_D`, and `G_ic` then `I_ic`, a
   two-stage IP3 cascade with the one constant `TAU_I`. The cascade makes IP3 peak about
   `TAU_I` after the dopamine, which puts the ER release at -1.2 s above -0.6 s. A DAN
   spike adds `dose_jic` to `D_ic` for its target KCs. The frozen dose is the per-cell
   mean, `1 / N_c` per spike, uniform over the compartment. The anatomical dose, the
   DAN's synapses onto KC i in c over a declared normalizer, is the one comparator, run on
   the Hige transfer only.
4. **Two drives.** Depression accrues the coincidence integral `Acc_ic += int k_i D_ic dt`,
   the calcium-sensitive cyclase. Potentiation accrues `Pot_ic += I_ic(t)` at each KC
   spike, because IP3 must be present when the calcium rises, so the dopamine must
   precede the cue. A KC spike before any dopamine adds nothing to `Pot`. Dopamine without
   a recent KC spike adds nothing to `Acc`. Two observables sit beside the drives. `A_ic`,
   cAMP with decay `TAU_A`, is fed by `k D + BETA * D`, and the second term is the
   DAN-alone cAMP that never reaches the weight, which the null at 6 s requires. `E_ic`,
   ER calcium with decay `TAU_E`, is fed by the `Pot` increments.
5. **Compartment read.** An edge's update is the sum over the compartments its synapses
   sit in, weighted by the synapse share from the synapse file. `conditioning.plastic`
   grows one count column per compartment. `build_mb_synapses.COMPARTMENT_DANS` replaces
   `GAMMA_DANS`: gL as now, PED with PPL101 as `pedc`, aL with PAM11 as `a1`, PPL105 as
   `a2` and PPL106 as `a3`. The builder grows one tree per neuropil, so the gL labels do
   not move and the 87.5% reproduces. The builder's DAN-to-MBON pairing print verifies
   each entry.
6. **Hemisphere.** A DAN's compartment sits on the side of the KCs it synapses onto, the
   majority soma side of its DAN-to-KC targets. Step 1 selected by the same partner rule.
7. **Receptor arms.** DopR1-/- sets `eta_A` to 0 and `A`'s inputs to 0. DopR2-/- and the
   Gq inhibitor switch the `G`, `I` branch off, so `Pot` and `E` stay 0. Nothing else
   moves.
8. **Interval convention.** Handler's: `isi_ms` is the first DAN pulse onset minus the cue
   onset, forward positive. `FROZEN` keeps Hige's two numbers, 200 forward and 500 after
   the last pulse backward, which is -2,001 in Handler's convention. `learning.py`
   converts.
9. **Constants and their sources.** `TAU_D` comes from Fig 5C's GRAB-DA decay. `TAU_K`
   and `TAU_I` come from Fig 5E's cAMP and ER-calcium shapes over the six intervals, on
   a coarse grid with no optimizer. `eta_A` and `eta_E` come from Fig 6E's two wild-type
   points under the observation model below. `TAU_A`, `TAU_E` and `BETA` serve the
   observables only and come from Fig 5D and the level at 6 s. The dose unit is one
   commanded DAN spike per stimulation pulse in both preparations: Handler's five ATP
   pulses become five spikes at 120 ms, and each of Hige's light pulses becomes one spike.
   That is eight constants, three of them observable-only, all in `plasticity.RULE`,
   which enters the identity through `settings`.
10. **Observation model for Handler.** The relative change of MBON05's charge stands for
    the relative change of the gamma-4 MBON's peak dF/F. That is a declared linear
    assumption, used for the two pinned points only. The withheld intervals are scored on
    sign, rank order and the null, never on magnitude. cAMP and ER calcium are compared
    after their level at 6 s is subtracted and the largest magnitude is set to one.
11. **Modules.** `plasticity.py` holds `Compartments`, the per-edge shares and the DAN
    dose matrix from the synapse file, `Rule`, the constants, the arrays per replicate,
    the exact event loop in numba, `observe(spikes, t0, t1)`, `apply()` and `copy()`, and
    the `RULE` table. `learning.py` holds the step-2 report: the scans, the arms, the
    transfer and the bounds. `build_handler.py` is the digitizer. `conditioning.py`
    changes only in `plastic`'s columns and a `circuit(c, outputs, dans)` generalization.
    `session.py` gains the `rule` argument. `lif` and `gpu` gain the factor.
12. **Cue for the Hige circuit.** MBON11 reads gamma KCs in gamma1 and alpha/beta KCs in
    the peduncle, so its cue is 5% of all KC classes on the pattern side at 20 Hz for 1 s.
    The CS- is a second 5% pattern that shares one third of its cells. MBON18's cue is 5%
    of the alpha/beta KCs. The output cell, the control cell, the DANs and the plastic set
    are selected by synaptic partner as in step 1.

### One shot

| Field | Definition |
|---|---|
| Cue | The frozen pattern: 38 right gamma KCs at 20 Hz for 1,000 ms, commanded |
| Reinforcement | The 31 right-projecting PAM08 and PAM07 cells, one commanded spike per pulse, four pulses at 2 Hz. That is the record's shot. The Handler-geometry instrument beside it uses a 500 ms cue and five spikes at 120 ms over 0.6 s |
| Timing | `isi_ms`, decision 8. The frozen paired arm is +200 and the unpaired arm +11,000 |
| Experience afterward | The rest of the 25 s interval, unprobed, with no other cue. The reads are cue-only trials 25 s apart, two before and two after the train |
| Readout | MBON05 excitatory charge over 0 to 1.4 s at -60 mV, and the ratio of post to pre |
| State | `u` per plastic edge. `k` per KC. `D`, `G` and `I` per KC and compartment. `A` and `E` beside them. The counts printed |
| Repetitions | One train. The reversal arm is a second train of the opposite sign on the same session, reported as its own row |

### Development and held-out

| Role | Data |
|---|---|
| Development | Fig 5C for `TAU_D`. Fig 5E cAMP and ER calcium at the six intervals for `TAU_K` and `TAU_I`, and for the observable-only `TAU_A`, `TAU_E` and `BETA`. Fig 6E wild type at +0.5 and -1.2 s for `eta_A` and `eta_E` |
| Held out | Fig 2E at -6, -0.6, 0 and +6 s. Fig 6F, 6G and S7D, five signs. Fig S3 reversal. Fig 4 in vivo forward and backward, signs. The gamma-5 mismatch arm. Hige gamma1pedc: forward charge and spikes, CS- overlap, backward, one pulse, and the voltage-clamp analogue. Alpha2sc: four pulses against 120. The anatomical dose comparator on Hige |

### Declared bounds

| Row | Bound |
|---|---|
| Withheld intervals | The sign agrees at 0 s. The change at -6 and +6 s is at most 15% of the largest magnitude. The zero crossing lies between -1.2 and 0 s. Spearman over the six is at least 0.8 |
| Receptor arms | DopR1: no depression at +0.5 s and potentiation at -1.2 s. DopR2: depression at both. Gq: no potentiation at -1.2 s. Four of the five |
| Hige gamma1pedc | The forward charge reduction is at least 60%. The CS- reduction is 10 to 45%. The backward change is at most 30% in magnitude. Spikes are reported where MBON11 spikes. One pulse and alpha2sc are reported, not gated |
| Structural | Cue-only trials leave `u` at exactly 0. The unpaired arm moves `u` by under 1e-3. MBON11 with its threshold removed gives bit-identical efficacy. The split at a spike agrees within 1e-12 |

## Phases

### A. Reproduce, then the sources

Run `python -m learn2fly.learning.conditioning` at ca8b7e2 and check the two pins. Keep the log as
`data/conditioning-step2-entry.log`. Correct the sign sentence in `mechanisms.md`. Fetch
Handler's S3, S6 and S7 and Hige's supplement through the Playwright route, and record the
outcome either way. Hige's supplement holds Fig S2, the spikes per pulse, S4, the time
course, and S6, the one-pulse and 120-pulse rows. `build_handler.py` digitizes Fig 2E,
5C, 5E, 6B, 6D, 6E to 6G, and 2A and B into `data/handler-2019/*.parquet` with overlays.
It calibrates each axis from its ticks and checks the six stated significance calls and
the two Fig 6E ratios against its read. Add every file to the asset catalog. The two
tables above are committed before the digitizer runs.

### B. Kernel plumbing, tests first

| Change | Content | Test |
|---|---|---|
| `lif.Run.plastic` | `(edges, factor)` per run, a float32 factor per plastic edge, or None | |
| `lif.launch` | `w = routed(c)[0].copy(); w[edges] = float32(w[edges] * factor)` before `conductances` | A CPU run with factor 0.5 on every KC-to-MBON05 edge halves the charge to the closed form |
| `gpu.launch`, `batch.h`, `kernel.cu`, `binding.cpp` | `plastic_col` per edge, -1 elsewhere, built once per edge set by identity, and `eff (P, B)`. `build()` multiplies the float32 weight before `exc`. Null pointers when no run is plastic | The f64 parity test with a random factor on the plastic set is spike-identical to the CPU. The gate's wall does not move with a null column |
| `session.Session(rule=)` | Per launch, hand each replicate its factor. After each launch, feed the piece's spikes to `rule.observe`, then call `rule.apply`. `snapshot` returns the rule's copy and `restore` puts it back | The restore test's field list comes from the rule's dataclass. The split-at-spike test |

### C. The rule

`plasticity.py` stays under 250 lines. `Compartments(circ)` reads the synapse file into
the per-edge share matrix over compartments and, per DAN cell, its compartment, its side
and its target KCs with synapse counts. The uniform dose is `1 / N_c`, the anatomical dose
the counts. `Rule` holds arrays of shape `(B, ...)` and one numba event loop over the
merged, time-sorted KC and DAN spikes of a launch, with lazy exact accrual per KC and
compartment. Between events `k` and `D` decay, `G` and `I` follow their 2 by 2 linear
system driven by `D`, and `Acc` gains `k D tau_KD (1 - exp(-dt / tau_KD))` with
`1 / tau_KD = 1 / TAU_K + 1 / TAU_D`. `tests/test_plasticity.py` checks: a two-spike train
against scipy's integration of the same equations within 1e-9; KC before DAN gives `Pot`
0 and DAN before KC gives `Acc` from the tail only; the split at a spike and at a pulse;
the same spikes through two launch splits give one state; each receptor arm zeroes its
branch and nothing else; the compartment scatter puts a gamma-5 pulse on MBON05's g5
synapses alone; the state count.

### D. Fit on rasters, then freeze

`python -m learn2fly.learning.learning --fit` builds the Handler-geometry rasters at the six intervals,
reads `TAU_D` from Fig 5C, scores the `(TAU_K, TAU_I)` grid on the two normalized
messenger shapes, and solves the gains from the two Fig 6E points. `RULE` is then written
into `plasticity.py` by hand with the fit's log beside it, `data/learning-fit.log`, and
the rule hash printed. The fit never sees a network run or a held-out row.

### E. Measurements, predictions first

The blocks run in this order, six seeds each, with the identity and the rule hash printed
before each block, into `data/learning-step2.log`.

| Block | Content |
|---|---|
| The frozen protocol with the rule | Five cue-only trials, the snapshot, paired and unpaired. `u` and charge per trial. The DAN spikes outside pulses |
| Handler-geometry scan | Six intervals, two pre and two post reads. `A`, `E`, `u` and charge. The bounds evaluated |
| Frozen-geometry scan | The same six intervals with the record's shot. Reported as the record's curve |
| Receptor arms | DopR1, DopR2 and Gq at -1.2 and +0.5 s |
| Reversal and in vivo geometry | Forward then backward on one session. The 10 s odor, forward and backward |
| Mismatch | PAM01, gamma5, pulsed instead. MBON05, MBON21 and MBON29 |
| Hige gamma1pedc | MBON11 and PPL101 census. The baseline range. Forward, backward, one pulse, CS- overlap and the threshold-removed run. Uniform and anatomical dose |
| Hige alpha2sc | MBON18 and PPL105. Four pulses. A 1 min cue with 120 pulses |

### F. Freeze and record

| Document | Change |
|---|---|
| `research/learning/timing-rule.md`, new | The rule, the constants with sources, one shot, the split, every table, the receptor rows, the mismatch, the transfer with its misses, the limits, the log names |
| `research/learning/mechanisms.md`, `experiments.md`, `circuit-baseline.md`, `README.md` | The sign correction and the digitized numbers. The design-history row and the timing section point at the record. `build_handler.py` moves from planned to built. Pointers |
| `research/mushroom-body/circuit.md` | The compartment rule over PED and aL with the pairing checks |
| `docs/simulation/state-and-integration.md`, `backends.md`, `verification.md`, `numerical-findings.md` | The rule's place in the launch cycle and in the snapshot. The plastic columns. The `python -m learn2fly.learning.learning` and `build_handler.py` rows and the test file. The float32-order finding |
| `research/validation/status.md`, `architecture.md`, `benchmarks.md` | Session-owned plasticity present, the frozen rule identity, the issue row. The module rows and the boundary sentence. The walls |
| `research/assets/mushroom-body.md`, `inventory.tsv`, `research/data/acquisition.md` | The Handler and Hige files, the digitizer, the parquet, the overlays, the logs. The CDN and interstitial outcomes |
| `TRAPS.md`, `to-do.md` | The sign row and the float32 row. Item 2 complete with the record's path. The compartment differences filed under steps 8 and 9 |

## Predictions, committed before the runs

| Measurement | Predicted read | Why |
|---|---|---|
| Cue-only trials | `u` exactly 0, charge as in step 1 | No DAN spike, so `Acc` and `Pot` stay 0 |
| Unpaired arm | `abs(u)` under 1e-3 | `k` has decayed 10 s before the pulses |
| Frozen paired arm, +200 ms | Net depression of 40 to 70%, smaller than Handler's forward | The pulses at 0.2 and 0.7 s sit inside the cue, so `Acc` is large, and the cue's later spikes see a rising `I`, so `Pot` is nonzero |
| Handler scan, withheld | About 0 at -6 and +6 s. A small potentiation at -0.6 s. The depression at 0 s near the maximum | `I` peaks about `TAU_I` after the train. `Acc` is largest under full overlap |
| DopR1 forward | Near 0, not the recorded 18% gain | The explant's KC activity outlasts the 0.5 s pulse. The commanded cue does not |
| DopR2 backward | A depression about a third of the forward one | `D`'s tail overlaps the cue |
| In vivo 10 s odor | Forward depression, backward potentiation | `k` is saturated under the LED. `I` is high during the odor's first seconds |
| Mismatch | MBON05 changes at most 5%. MBON21 changes above 15% | The g5-labelled border share. MBON21 is a gamma4gamma5 cell |
| Hige forward, MBON11 | A charge reduction of 50 to 80%. Spikes 0 as for MBON05, so the spike row is likely unread | Two pulses inside the cue at the gamma-4 gains. The APL shunt |
| Hige CS- | 20 to 30% | One third of the edges are depressed |
| Hige backward | Potentiation, against the recorded null | The rule is compartment-invariant. The miss is the compartment difference |
| Hige one pulse | About a quarter of the four-pulse log change | One spike, unless Fig S2 gives more per pulse |
| Alpha2sc | Depression with four pulses, against the recorded null. Strong depression with 120 | The same rule in a2 |
| Wall | The fit under 1 min. The report under 30 min on the GPU. The suite up to 3 min longer | The fit reads rasters alone. The report runs about 60 sessions of 100 to 175 s |

## Risks and fallbacks

| Risk | Fallback |
|---|---|
| The dF/F-to-charge assumption misleads the gains | The withheld rows score sign and rank, not magnitude. The record names the assumption on the two pinned points |
| One `TAU_I` cannot put the ER peak at -1.2 s above -0.6 s | A second cascade constant, declared and counted, fit on the same Fig 5E shape |
| MBON11 never spikes | Charge only, as for MBON05. The spike row reads "unavailable" |
| Hige's backward and alpha2sc rows miss | Recorded as compartment differences and filed as open experiments under steps 8 and 9. No refit |
| The supplements stay unfetchable | The one-pulse row carries the spikes-per-pulse unknown. The reversal row cites the main text |
| The extra per-edge column slows the gather | Null pointers when no run is plastic. The gate's wall in benchmarks.md must not move |
| Unbounded potentiation runs away under the in vivo geometry | The flag at a factor of 4. Step 8 owns saturation |
| KC-evoked PAM spikes at larger patterns | None at the frozen pattern. The report prints the spikes outside pulses on every block |

## Complete when

`python -m pytest tests` is green with the new plumbing and rule tests. `python
build_handler.py` passes its calibration checks and the six significance reads. `python
conditioning.py` at HEAD reproduces the graph and rule pins. `python -m learn2fly.learning.learning` writes
`data/learning-step2.log` with the identity and the rule hash, every prediction row read
beside its prediction, the bounds table evaluated row by row, no run censored, and the
Hige transfer reported with its misses named. The phase F documents are current and
`TRAPS.md` points at the two new findings.
