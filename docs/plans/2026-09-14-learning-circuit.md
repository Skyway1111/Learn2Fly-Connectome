# Step 1: a continuous, measurable learning circuit

Execution plan for [to-do item 1](../../to-do.md): decisions, phases, predictions, and the
gate. The findings below come from the code, from a temporary census run on 2026-09-14,
and from Hige 2015's author manuscript, fetched the same day.

## Acceptance, made checkable

| To-do clause | Evidence that closes it |
|---|---|
| Split and snapshot runs preserve all state | The split and restore tests pass, and their array list comes from the `State` dataclasses, not a hand list |
| Censored runs cannot silently resume | A session whose launch censors refuses `run` and `snapshot` on both backends. `restore` of a pre-censor snapshot reproduces a fresh session spike for spike |
| Driven-event parity holds | The two-cell coincidence reads resource 0.8 on the CPU, and the f64 parity test covers a driven cell whose forced spike lands on its own crossing |
| Reproducible controlled KC-to-MBON responses | Five cue-only trials at 25 s spacing over six seeds show no trend and a trial CV of the MBON charge under 10% |
| Dynamic range of MBON05, 21, 29 | A pattern-size by rate table and a uniform-efficacy table (1, 0.5, 0.2, 0.1) per output, with the 0.2 level separated from 1.0 beyond the trial spread |
| Explicitly timed PAM08 and PAM07 activity in the relevant compartments | Four commanded spikes per DAN at the commanded steps, the optical arm's spikes per pulse beside them, and the gamma-4 synapse set resolved spatially |
| Commanded spikes separate from optical conductance | Two builders, a `modality` column in every table, and no per-launch mean rate anywhere |
| Freeze the circuit configuration | One `FROZEN` protocol dict whose `model_identity` hash is in the log and the record. Step 2 reproduces the hash before any rule enters |
| Paired and unpaired measurements have usable range | Paired and unpaired arms from one snapshot give identical MBON responses at efficacy 1, and the readout resolves an 80% efficacy loss |

## What the code and data say

**Defect: coincident forced and intrinsic events on the CPU.** `lif._kernel` runs
`_integrate`, which lists this step's crossings, then appends the raster's forced spikes
without a membership check. A driven central cell (`Stimulus.driven`, so `frozen > 0`)
that crosses on the step its forced spike lands is reset twice, pushed twice onto the ring,
depleted twice, and recorded twice. `learn2fly/core/cuda/kernel.cu` line 225 tests `crossed || forced`
and makes one event. Reproduction: with release 0.2 the CPU leaves `x` at 0.64, CUDA at 0.8.

**Defect: censored continuation.** `_kernel` returns at the first step after the cap, but
`lif.launch` advances `State.step` by `run.steps`. `gpu.launch` adds `t_max` to
`state.step` whether or not `overflow` flagged a run. `Session.run` launches the remaining
chunks of the experience against that state and advances `t_ms` and `experiences`. No
caller refuses to continue. `gpu.State.step == -1` already means "not continuable" for an
uneven batch, and `gpu.launch` refuses it. The CPU `State` has no sentinel.

**Existing coverage.** `test_a_session_carries_pending_inputs_and_restores_them` compares
a hand-listed set of arrays that equals every `State` field today. Step 2 adds fields, and
a hand list would miss them silently.

**Anatomy of the candidate circuit** (traced graph and `mb-synapses.parquet`, 2026-09-14):

| Cells | Count | Gamma-KC input synapses | Presynaptic gamma KCs | Notes |
|---|---:|---:|---:|---|
| MBON05 (gamma4>gamma1gamma2), glutamate | 2 | 19,025 and 16,952 | 793 and 1,046 | 16 to 24 synapses per KC edge. Rule R 0.19 and 0.21 GOhm |
| MBON21 (gamma4gamma5), ACh | 2 | 3,920 and 4,349 | 789 and 766 | 5 to 6 per edge. R 0.66 to 0.71 GOhm |
| MBON29 (gamma4gamma5), ACh | 2 | 2,444 and 2,546 | 978 and 1,027 | 2.5 per edge. R 0.92 to 0.94 GOhm |
| PAM07 (gamma4<gamma1gamma2) | 14, 7 per side | 11,865 onto KCs, 10,682 in gL | | 860 onto MBON05, 253 onto MBON21 |
| PAM08 (gamma4) | 50, 25 per side | 32,030 onto KCs, 28,593 in gL | | 2,197 onto MBON05, 617 onto MBON21, 321 onto MBON29 |
| Gamma KCs | 1,557: 793 L, 764 R | 49,236 onto the three outputs | all 1,557 | 19 to 45 synapses per KC onto the set, 5th to 95th percentile |

Three facts change the design. The soma side is not the dendrite side: the MBON05 with
its soma on the right receives exactly the 793 left gamma KCs, so the plan picks targets
by synaptic partners, never by `somaSide`. Gamma KCs synapse heavily onto their own DANs
(29,697 KCg-m synapses onto PAM08 and 9,550 onto PAM07), so a KC pattern can drive the
reinforcement cells by itself. The synapse feather carries `x_post, y_post, z_post`, and
the KC-to-MBON05 edges include axonal contacts in gamma1gamma2, so the gamma-4 plastic set
needs spatial resolution even for MBON05.

**Assumptions in play.** MBON and PAM operating points are the `Params` defaults: rest -52,
threshold -32, 20 ms. DAN events land in `m` only. No membrane or excitability effect of
dopamine is modeled, and no tonic DAN rate is pinned. APL is the whole cell at 120 MOhm,
with 566 to 596 GABA synapses onto each MBON05. The MBON's inhibitory reversal is `E_I`.

**Hige 2015, the protocol template.** In vivo MBON-gamma1pedc under aversive PPL1 pairing:
a 1 s odor, four 1 ms pulses at 2 Hz from 0.2 s after odor onset. Backward pairing starts
the odor 0.5 s after the last pulse. Pre-pairing trials come 25 s apart, typically five.
Spikes and EPSC charge are read over 0 to 1.4 s from odor onset with the spontaneous rate
subtracted, the voltage clamp at -70 or -60 mV with QX-314. The baseline is 118 +- 8 spikes
per trial with EPSCs above 200 pA sustained. Forward pairing cuts spikes by 80 +- 5.7% and
charge by 90 +- 3.7%. The appetitive gamma-4 analogue run here is a new prediction, not a
replication.

## Decisions

1. **Fix at the kernel and the state, not in the experiment.** The CPU dedupes forced
   spikes against this step's crossings with a boolean scratch. A censored launch leaves
   `State.step = -1` on both backends, and both launchers refuse a negative step with a
   message that names censoring. `Session.run` stops at the first censored launch, returns
   the pieces so far flagged censored, and refuses `run` and `snapshot` afterwards.
   `restore` revives the session.
2. **Whole-session refusal.** A GPU batch is one state object, so one censored seed stops
   every seed. `ceiling:` per-row continuation, if a learning run ever needs it.
3. **Structural snapshot test.** The compared arrays are every array field of `lif.State`
   and every tensor of `gpu.State`, so a new plastic field cannot be left out.
4. **Modalities.** The KC pattern is commanded: a Poisson raster on terminals
   (`driven=False`), so the cell's rate is the commanded rate. DAN pulses are commanded with
   `driven=True`, one forced spike at each pulse's first step on top of any intrinsic
   activity, the semantics every optogenetic drive in the repository uses. The optical arm
   is `conductance_ns` over the 1 ms pulse at the smallest conductance that fires every PAM
   once. Every table carries a `modality` column. The frozen primary is commanded.
5. **Outputs and sides.** MBON05 is primary: Handler 2019's cell, with a gamma-4-only
   dendrite. MBON21 and MBON29 are secondary. The pattern is the right gamma KCs. The
   outputs and the DANs are the cells with the most synapses from and onto those KCs. The
   left side is the untrained-hemisphere control at no cost.
6. **Compartments from the data.** `build_mb_synapses.py` gains the postsynaptic
   coordinates and a `compartment` column. Each KC-to-MBON synapse takes the compartment of
   the nearest DAN-to-KC synapse through `scipy.spatial.cKDTree`: PAM07 and PAM08 gamma4,
   PAM01 gamma5, PAM12 gamma3, PPL103 gamma2, PPL101 gamma1. MBON05's gL contacts validate
   the method, because its dendrite is gamma4 by type, so above 95% must land there. The
   gamma-4 set of all three outputs is the plastic set that step 2 makes session-owned.
7. **Readouts.** Spikes over 0 to 1.4 s minus the baseline rate times 1.4. Excitatory
   charge as the probe's `ge` times `(E_E - hold)` integrated over the window at a -60 mV
   hold, the model's `E_I`, so the GABA term is nulled. The mixed `clamp_current` read and
   the peak current are further columns. One run gives spikes and charge, because the
   probe's conductances ignore the cell's own spikes. A spike-blocked arm is a rate-0
   stimulus on the MBON, if step 2 needs one.
8. **Range by uniform efficacy through ROUTES, not weights.** Rows such as
   `(("class", "Kenyon_Cell"), ("type", "MBON05"))` at (0.5, 0), (0.2, 0), and (0.1, 0)
   inside `operating.routes`, one launch per level. Anatomical weights stay immutable. The
   row stands in for step 2's LTD endpoint.
9. **No refit in step 1.** Gain, resistances, thresholds, and the APL stay at the frozen
   model. If no physiological pattern gives a spike range, the charge readout becomes the
   frozen primary, and the KC-to-MBON transmission strength is recorded as an open issue
   with a named search for a recorded unitary or miniature KC-to-MBON EPSC.
10. **Protocol on sessions.** Six seeds in lockstep, 25 s trials, five cue-only trials, a
    snapshot, then the paired arm and the unpaired arm as branches from it. Unpaired puts
    the four pulses 10 s after cue offset. Appetitive PAM DANs satisfy the welfare policy.
    The log records every pulse.
11. **One home.** `conditioning.py` holds the protocol constants with their sources, the
    circuit selection, the two stimulus builders, the readouts, the scans, the session
    protocol, and `main`. `model_identity.print_identity(sub, p, settings=FROZEN)` names
    the configuration.

## Phases

Phase A and phase B are independent. Phase C needs both. Phase D closes the step.

### A. Kernel and session integrity, tests first

| Change | Where | Test, written red first |
|---|---|---|
| Forced spikes skip cells that crossed this step | `lif._kernel` | `test_rules.py`: chain 0 to 1, cell 1 driven with a forced spike on its crossing step, release 0.2. One record, `State.x[1] == 0.8` |
| The same case on the GPU | `test_gpu.py` | The job joins the closed-form parity test. `pairs` equal in f64 and f32 |
| `State.step = -1` after a censored launch, and launchers refuse `step < 0` | `lif.launch`, `gpu.launch` | Covered by the session test below |
| Stop at the first censored launch. Refuse `run` and `snapshot`. `restore` revives | `session.Session`, `parallel.continuable` | `test_lif.py`, parametrized cpu and f64: `SPIKE_CAP` and `gpu.CAP_OUT` patched to a few hundred, the first experience censors, the second raises, and `restore` then equals a fresh session |
| Array list from the dataclass fields | `test_lif.py` | The restore test, rewritten to enumerate `vars(State)` |
| Wording: `lif.drive` says "lit cells", and the `TAU_MOD` comment names step 2 as the reader | `lif.py` | none |

Gate: `python -m pytest tests` green, with the driven job in the f64 parity test.
Production results do not move: every gate stimulus is a terminal, and every benchmark runs
on the GPU, which already made one event. The CPU pool and the Brian2 oracle stay as they
are, because neither drives a central cell.

### B. Circuit anatomy and the module

| Deliverable | Content | Check |
|---|---|---|
| `build_mb_synapses.py` | Keeps `x_post, y_post, z_post`. Adds `compartment` by nearest DAN synapse among the six gamma DAN types, `<none>` beyond 5 um or outside gL. Prints the KC-to-MBON05, 21, 29 split by compartment | MBON05 gL synapses above 95% gamma4. The `ROWS` pin unchanged |
| `conditioning.py` constants | `CUE_MS 1000`, `WINDOW_MS 1400`, `ITI_MS 25000`, `TRIALS 5`, `PULSES 4`, `PULSE_MS 1`, `PULSE_HZ 2`, `FORWARD_MS 200`, `BACKWARD_MS 500`, `UNPAIRED_MS 10000`, `HOLD_MV -60`, `SEEDS 6`, each with its source | |
| `conditioning.circuit(c)` | Reuses `kenyon.mushroom_body(c)`. Selects the right gamma KCs, then the outputs and the DANs by synapse count with the pattern, and the plastic set as edge indices with compartment labels | `tests/test_conditioning.py`: the outputs are the three types, one cell each, and every DAN is PAM07 or PAM08 |
| `commanded(cells, hz, t0, ms)` and `pulses(dans, t0)` | A terminal raster. `driven=True` at `FORCE_EVERY_STEP` for one step per pulse | The raster holds exactly one spike per DAN per pulse at the commanded steps |
| `optical(dans, t0, ns)` | `conductance_ns` over `PULSE_MS` per pulse | The nS scan finds the one-spike level |
| Readouts | `mbon(spikes, idx, t0)`: spikes, excitatory charge, mixed clamp read, peak. `dan(spikes, idx, t0)`: spikes per pulse and outside. `delivered(spikes, pattern)` | Charge on a fan-in cell equals the closed form within 1e-9 |
| Scans and protocol | `range_scan` through `parallel.run_many`. `efficacy_scan` through `operating.routes`. `protocol` through `Session` with one snapshot and two branches. `main` writes the tables and the identity | Paired and unpaired share the KC raster, because the KC stimulus precedes the DAN stimulus in the list |

### C. Measurements, predictions first

The predictions below are committed before `python -m learn2fly.learning.conditioning` runs. Per gamma-KC
spike onto the right MBON05 dendrite the model adds about 20 synapses times 0.00565 nS,
0.11 nS on a 5 ms decay, 0.04 pC at a -60 mV hold.

| Measurement | Predicted read | Why |
|---|---|---|
| Range scan, MBON05 charge, 5% of 764 KCs at 20 Hz | About 30 pC over the window, peak 30 pA, CV about 4% | 760 spikes per s, linear in drive |
| Range scan, MBON05 spikes | 0 for every pattern up to 10% at 50 Hz, a few above 20% at 50 Hz | 3.4 nS reaches the 20 mV threshold, 8 times the 5% drive, before the APL shunt |
| MBON21 and MBON29 charge | 4 and 8 times smaller per KC spike than MBON05, with similar depolarization because their resistances are 3.5 and 5 times higher | 5.7 and 2.5 synapses per edge |
| APL silenced control | MBON05 spikes rise markedly. Charge within 5% | About 580 GABA synapses per block event at the APL's graded factor shunt the MBON. Charge reads `ge` alone |
| Against Hige's cell | The frozen model reaches 200 pA only near 20% of the KCs at 50 Hz, or 10% at 100 Hz | MBON11 has a similar synapse count, so the comparison holds in order of magnitude |
| Efficacy scan | Charge proportional to the level. Spikes monotone where nonzero | Charge is linear in `ge` |
| Paired against unpaired at efficacy 1 | Identical spikes and charge | DAN events reach `m` only, and the KC raster is shared |
| DAN commanded | 32 right PAMs, 4 spikes each at steps 2000, 7000, 12000, and 17000 after cue onset, plus intrinsic spikes only above about 15% at 50 Hz | 0.8 KC synapses per PAM08 per pattern KC, 4.4 GOhm |
| DAN optical | One spike per pulse for every PAM at 4 nS, none at 2 nS, never two | 1 ms at a 20 ms membrane constant. The 2.2 ms refractory period outlasts the pulse |
| Five cue-only trials | No trend, charge CV under 10%, the untrained side silent | No slow state in the circuit beyond `m` |
| Wall | Range scan under 1 min, protocol under 3 min, six seeds | 16,157 cells, one launch per scan level |

Runs, in order: the DAN modality calibration, the range scan, the efficacy scan at the
chosen pattern, the APL-silenced row and the 15 MOhm loading-matched row, then the protocol.
The chosen pattern is the smallest with a usable spike range, if one exists at or below 10%
of the KCs at 50 Hz. Otherwise it is 5% at 20 Hz with charge as the primary readout. A
censored run is a flag in the table, never a rate.

### D. Freeze and record

| Document | Change |
|---|---|
| `research/learning/circuit-baseline.md`, new | The frozen configuration and its identity, the census with the soma-side correction, the range and efficacy tables, DAN timing on both modalities, the APL rows, limitations, and the log names |
| `research/learning/experiments.md` | "Circuit entry and baseline" points at the record. The DAN and MBON census rows corrected |
| `research/mushroom-body/circuit.md` | The `compartment` column and its validation, with a pointer to the record for the counts |
| `docs/simulation/state-and-integration.md` | The two limits removed. The dedupe and the `-1` sentinel described in the step order |
| `docs/simulation/numerical-findings.md` | Two root-cause bullets and the soma-side trap |
| `docs/simulation/backends.md`, `verification.md` | The "uncovered exception" and "remain open" lines removed. `python -m learn2fly.learning.conditioning` and the test file listed |
| `research/validation/status.md` | The issue row closed. The frozen learning-circuit identity beside the model configuration |
| `TRAPS.md`, `architecture.md`, `benchmarks.md`, `research/assets/mushroom-body.md` | Pointer rows, the module row under learning, the walls, the log, and the builder column |
| `to-do.md` | Item 1 marked complete with the record's path. Step 2's first line reads the frozen identity |

## Risks and fallbacks

| Risk | Fallback |
|---|---|
| No spike range at any physiological pattern | Charge primary, decision 9. The strength question opens with the unitary search. Step 2 transfers Hige's relative reductions, not absolute currents |
| The APL shunt dominates the MBON | Report the APL rows beside the reference. The frozen protocol keeps the reference APL and names the shunt as the coupling to the open APL controls |
| KC-evoked PAM spikes in the unpaired arm | Reported as the circuit's own reinforcement signal. Step 2's rule must contend with it, and step 10 needs it |
| Fewer than 95% of MBON05's gL synapses land in gamma4 | The nearest-DAN rule is not the compartment. Fall back to gL-only for MBON05 and flag 21 and 29 as unresolved |
| The GPU refuses a censored batch mid-protocol | The protocol catches the error, records the arm as censored, and restores the snapshot |

## Complete when

`python -m pytest tests` is green with the four new tests. `python -m learn2fly.build.build_mb_synapses`
prints the compartment split with MBON05 above 95% gamma4. `python -m learn2fly.learning.conditioning` writes
`data/conditioning-step1.log` with the identity, every prediction row read beside its
prediction, no censored run in the frozen protocol, the efficacy-0.2 level separated from 1
beyond the trial spread on the primary readout, and paired equal to unpaired. The documents
in phase D are current, and `TRAPS.md` points at the new findings.
