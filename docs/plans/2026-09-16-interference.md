# Step 5: interference and selective writing on the silent background

Execution plan for [to-do item 5](../../to-do.md): learn A, learn B at three overlaps, reverse
A, test B, on snapshot branches, six seeds, measuring which strengths changed beside the
responses. The rule is candidate b as frozen, hash `dfacca024c1686ca`
([tonic writing](../../research/learning/tonic-writing.md)), on the appetitive gamma-4 circuit
`conditioning.FROZEN` ([circuit baseline](../../research/learning/circuit-baseline.md)). The
contract for the comparisons is [experiments](../../research/learning/experiments.md), and the
main comparison is the review's,
[after steps 3 and 4](../../research/validation/research-review-2026-09-15-steps-3-4.md).
Results go into `research/learning/interference.md`.

## What two off-GPU probes settled

Both are model results from `plasticity.Rule` on a two-KC toy at the frozen constants, run
this session. They set the plan's shape and are remeasured on the network as rows 1 and 6.

A strictly silent background decides branch 1 analytically. An unrecruited KC's strength after
a pairing is `1.0000` exactly: no cue, no calcium trace, no drive. So under commanded cues on
silence, B's change is its shared synaptic share times A's change to machine precision, and
the three-branch test is an instrument check rather than a measurement.

Weak activity in unintended cells reverses that, and by more than the cued write. With the
weak cell at 0.5, 2 and 5 Hz over a trial, a forward pairing that moves the cued strength to
0.5565 moves the weak cell's to 1.147, 1.545 and 3.081. The sign is potentiation under both
pairing directions: a sparse spike lands after the DAN burst has built IP3 and reads it, where
the cued cell's dense spikes accumulate coincidence instead. At 2 Hz the unintended write is
larger in magnitude than the intended one.

Weak activity is therefore a declared axis of the main table, not an extra for the receptor
arms. It is the only condition in which the roadmap's branches can be decided by measurement,
and it is the condition the mAChR-B comparison requires anyway.

## Decisions

| Decision | Choice and reason |
|---|---|
| Background | Two conditions, both without `TONIC`. **Silent** is Handler's explant, nothing but the commanded cue. **Silent plus weak** draws Poisson spikes at `WEAK_HZ` 2.0 on every non-cued KC of the pattern side through the trial. Silent is the locality instrument, weak is where the branches are decided. `WEAK_HZ` is an assumption: Manoim 2022 and Manoim Wolkovitz 2026 report 15 to 20% of KCs responding unreliably and weakly to an odour and give no rate |
| Cue and shot | The frozen protocol unchanged: `FRACTION` 0.05 of the pattern side's gamma KCs at 20 Hz for 1 s, the four-pulse `learning.RECORD` shot, bursts of 16, `ITI_MS` 25 s, `PRE` 2 reads |
| A and B | `learning.cue_cells` is A. B is the same size sharing 0, 1/3 and 2/3 of A's cells, `learning.cs_minus` generalized to a declared overlap. The measured synapse-weighted shared shares onto MBON05 are 0.0000, 0.3890 and 0.6841 at nominal cell overlaps 0, 0.342 and 0.658, which is 13 and 25 of 38 cells. Every prediction uses the measured share, never the nominal one |
| Reversal | `learning.reversal_block`'s convention: A again at -1200 ms, the potentiating arm, on the Handler geometry that block uses. Kept because it is the recorded convention and it is appetitive |
| Branching | Every probe runs from `Runner.mark`, as step 4's blocks do. The overlaps are **not** batched through `Session.fork`: each needs its own cue pair and so its own rule and session, and at 37 s for all three the batch would save nothing |
| The runner | `interference.Runner` subclasses `learning.Runner` and overrides cue construction alone, so a cue is a `Cue(name, cells, stimuli)` whose `stimuli(t0, p)` is `conditioning.commanded` here and `kenyon.odour_stimulus` for step 6. `learning.py` is not edited |
| Where the gate's constants live | **On the `Rule` at experiment level, not in `plasticity.RULE`.** `Rule.new` already reads the transduction keys with `rule.get(key, 0.0)`, so a `GATE` triple appended to `consts` reaches the numba loop from an experiment dict without entering `RULE`. A new `RULE` key would change `rule_hash` `dfacca024c1686ca`, which status, the roadmap and tonic-writing record, and would make `data/learning-rest.json` stale, so `resting_measurement` would raise and `--rest` would have to rerun. A gate that is off in the working rule does not belong in the model identity; `identity()`'s settings dict names it instead |
| Where the gate is implemented | **`plasticity.py` alone, with `parallel.RULE_ON_DEVICE = False` on the gate arms.** `consts` grows from 13 to 16 entries. `learn2fly/core/cuda/rule.cuh` reads indices 0 to 12 and ignores the rest, so `learn2fly/core/cuda/` is untouched and the 1e-9 device parity is unchanged. `Rule.new` raises if a gate constant is nonzero while the device path is selected. Cost: the host rule path put `learning.py` at 617 s against 454 s on device, about 35% more on the gated arms, a few minutes here. A device port would duplicate a rule that may not be adopted, so it becomes step 7's work if the gate is adopted |
| The gate's form | `g(k) = 1 - a_max * K^n / (K^n + k^n)` on the KC's own calcium trace `k`, scaling both gains for that KC row. It applies exactly at the spike read, where `k` is the post-spike value, and inside `_transduced`'s integrand for the coincidence, where `k(s)` is already evaluated at every node. The trace is gated and not the dose, because gating the dose would zero Handler's -1.2 s arm, whose DAN burst precedes the cue by 1.2 s while the cued cell's `k` is still zero |
| The gate's pins | Manoim Wolkovitz 2026 Fig 3A gives the only biophysical numbers: EC50 516 nM at -80 mV against 1,470 nM at +40 mV, a 2.85-fold shift, Emax unchanged, two potentials and no Boltzmann fit. Their own model uses a multiplicative term inversely proportional to KC activity instead. `a_max` 1.0, `n` 2 and `K` at the midpoint of an isolated spike's `k` 1.0 and the cue's `k` 13.0 are therefore assumptions, and a three-point sensitivity on `K` is a declared row. Fig 5B and Fig 6C's near-complete suppression of dopamine-evoked cAMP at rest against near-zero suppression during odour is the qualitative target |
| The three arms | Absent is `a_max` 0, the frozen rule bit for bit. Constant is `n` 0, so `g` is a scalar, the VID mutant. Voltage-dependent is the WT switch. Each runs at matched and at unmatched acquisition |
| Matching acquisition | One scalar on both gains per arm, solved off-GPU on the widened `learning.OneKC` toy so A's mean cued g4 log-strength change equals the absent arm's, then checked on the network as a bound. A constant gate multiplies both gains uniformly, so the match absorbs it exactly: the constant arm at matched acquisition is predicted to reproduce the absent arm to 1e-12, which is the matching instrument's own test |

## Rows

| # | Measurement | Instrument | Grouping | Bound or prediction |
|---|---|---|---|---|
| 1 | Where the write landed | `Rule.w` before and after each pairing | per pair: A-only, shared, B-only, untouched, by compartment | Silent: untouched and B-only exactly 1.0, every non-g4 compartment exactly 1.0 |
| 2 | A's acquisition | MBON05 charge over pre, and the cued g4 strength | per overlap, per seed | Depression at the frozen protocol's magnitude, equal across overlaps within the trial CV |
| 3 | B's acquisition after A | the same on B's cells | per overlap | Falls with overlap, since the shared cells are already depressed |
| 4 | **B's change under A's reversal** | B's charge ratio and mean g4 strength across the reversal | per overlap, six seeds | Silent: equals the measured shared synaptic share, 0.0000, 0.3890 and 0.6841, times A's change, within the trial CV |
| 5 | A's reversal itself | A's charge and strength | per overlap | Potentiation, reported separately so a weak reversal is not read as protection |
| 6 | The unintended write under weak activity | rows 1 and 4 in the weak condition | the untouched group as its own row | Off-target potentiation present. The branch is read here |
| 7 | Gate arms | rows 2, 4 and 6 for absent, constant and voltage-dependent | matched and unmatched | Constant matched reproduces absent to 1e-12. The voltage-dependent arm cuts the untouched group's change at unchanged A acquisition, or it does not |
| 8 | Comparator | Shen 2023 on the same codes | the same overlaps | Its interference is also the shared share. The divergence is retention under repeated writes |
| 9 | Persistent state | both accounts | | 9,703 labelled strengths, 4,868 distinct KC-row-and-compartment drivers, 5,662 edges on 1,813 KC rows. Finding 12's warning applies |
| 10 | Bounds and censoring | `frame_bounds`, as every block uses it | | No strength leaves [0, 8], no run censored |

## Controls and comparators

| Control | What it matches | What it asks | Note |
|---|---|---|---|
| Dense code, APL off | initial acquisition on A through the gain scalar; APL off keeps MBON05's drive readable | does sparsity reduce interference? | Density is the manipulation, `FRACTION` 0.05 to 0.20. Commanded cues make APL a readout effect and not a recruitment effect, which the record states |
| Dopamine-compartment mismatch | teaching access alone | does reinforcement locality matter? | `learning.mismatch_block`'s PAM01 gamma-5 shot. Acquisition on MBON05 cannot be matched, since the write lands in g5, so this is reported as a locality check on which compartment column moved and not as an interference row |
| PN-to-KC shuffle | nothing here | does individual wiring matter? | **Inert by construction, deferred rather than faked.** `conditioning.commanded` forces the KC rates directly, so `Connectome.rewired` on PN-to-KC edges never enters the cue. It runs in step 6's odour-driven read through this module's `train` entry |
| No later learning | time, baseline state, probe history | is loss time-dependent or caused by new writes? | The branch that learns B and skips A's reversal, from the same snapshot |
| Shen 2023 comparator | the same KC codes as phi, the same number of pairings, the same plastic-scalar budget in both accounts | does the mechanism add explanatory or algorithmic value? | Pure numpy, its own module in `interference.py`. Their rule: `w[:, target] += beta * phi`, every other entry `*= (1 - alpha)` at alpha 0, clipped to [0, 1], readout `argmax_j w_j . phi`, and the first layer holds no trainable parameters. Reversal maps to retraining A on the opposite output unit, and their interference is `beta * (phi_A . phi_B)`, the same overlap law |
| mAChR-B, the main comparison | coding and initial acquisition, with weak activity present | does selective writing protect unrelated cues? | Absent, constant and voltage-dependent, matched and unmatched. The unmatched effect is reported beside the matched one, because matching is a control and not physiology |

## Branches, as the roadmap declares them

- **B's change under A's reversal equals its shared synaptic share times A's change:** the write
  is local and the interference is representation-limited. Carry the measured shares to 6 and
  7. This is predicted for the silent condition and already exact off-GPU, so it is a
  confirmation there.
- **B changes more than its share:** the per-KC compartment map or the CS- aggregation is wrong.
  The off-target write above predicts this arm under weak activity, so the diagnosis must
  separate a map defect from the rule's own non-specific potentiation. Rows 1 and 6 do that by
  reporting the change in cells that share no synapse with A at all. Find the cause before 7.
- **B changes less than its share:** name what protected it from the mAChR-B comparison's
  matched rows, and report the gate's constants and their sensitivity with it.

## Gate

| Step | Command | Evidence |
|---|---|---|
| Cheapest check first | `python -m pytest tests/test_interference.py -k "not circuit"` | pure-function tests: the overlap patterns, the grouping, `g(k)` at its limits, the comparator's update against its equation, the matching scalar's fixed point |
| Matching scalars | `python -m learn2fly.learning.interference --match` | off-GPU, `data/interference-match.log` |
| Comparator | `python -m learn2fly.learning.interference --comparator` | off-GPU numpy, its table |
| The report | `python C:/Users/skywa/.claude/tools/gpu-run.py --label step5 -- python -m learn2fly.learning.interference`, in the background | `data/interference-step5.log`, estimated 45 to 60 min with the gated arms on the host rule path |
| Suite | `python C:/Users/skywa/.claude/tools/gpu-run.py --label step5 -- python -m pytest tests` | unchanged elsewhere: `plasticity.py`'s gate is off by default, so every step-4 row stays bit-identical |

Complete when the A, B and reversal table with actual synaptic changes at three overlaps and
six seeds stands beside the comparator and the mAChR-B rows in
`research/learning/interference.md`, at most 250 lines, and `train` is exported for step 6.
