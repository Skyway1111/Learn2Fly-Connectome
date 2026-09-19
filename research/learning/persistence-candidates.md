# Step 9R's persistence: M2 to M4 on the selected M1

Roadmap 9R's second half. Every number is a model result from
`python -m learn2fly.learning.selection` unless labelled. Evidence:
`data/selection-9r-persistence.log`, the one-KC rows at six draws, 196 s, exit 1, 94 of 140 bounds;
`data/selection-9r-module.log`, the anatomy row; `data/selection-9r-stream.log`, the network;
bundle `persistence-9r`. Code `2fd36fff9564070c` for the one-KC rows. The candidates sit on
[M1](causal-induction.md), the production form at the linear scale with no calcium sensor. The
plan is [2026-09-18-model-selection](../../docs/plans/2026-09-18-model-selection.md).

## The verdict

**The roadmap's fourth branch, with a local combination beside it.** No candidate improves
retrieval and interference together beyond what its own write and its counted state explain.
M3 cannot be built, since the connectome gives the alpha2 store no route to the readout's
teachers. M4 proper, local and circuit together, needs that route too. The trade-off, row by row:

- **M2-latent carries content, and a reminder retrieves it.** After two histories are matched in
  expressed strength and their latents swapped, the mock history with the trained latent moves
  0.80 of the way to the trained content. Three cue-only reminders at 24 h restore 0.65 of
  acquisition, where the wrong cue restores 0.0004. Sixty-four reads keep 0.90 of a contrast that
  M1 keeps at 0.32. The recovery needs neither dopamine nor a context, against Yang's
  PPL1-alpha'2alpha2 requirement, and an interfering pairing on the same cell overwrites the
  latent as fully as M1's strength.
- **M2-protect changes susceptibility and carries no content.** The swapped protection moves
  the mock's reads to 0.876 of their size and the content not at all. One interfering pairing on
  the cell leaves 0.248 of A's contrast against M1's 0.105. Nothing recovers, and Zhao's
  interference falls 0.089 of itself by 20 min against his 0.595.
- **M2-both, the two declared states together, holds both gains and misses the same rows.** It
  was added after the rows and carries no new constant. It recovers 0.66, keeps 0.93 over 64
  reads and 0.248 under the shared interfering pairing, and its swap follows the content.
  Delay-driven forgetting, Zhao's time course and the DopR2 baseline stay M1's.
- **On the network the protection sharpens discrimination and the latent spares load, and
  neither spares A from B.** M2-both discriminates at 0.184 against M0's 0.099 and keeps novel
  lures at 0.439 of acquisition. Every M2 loses A to B's punishment through the shared MBON11
  input, and the protection turns extinction into a small rise.
- **No local state touches forgetting by delay or by distractors.** After 4 h of background with
  no read, M1 keeps 0.344 of a contrast and the M2s 0.344 to 0.371, where M0 keeps 0.451. The
  latent needs the cue to act, and the protection decays in 22 min.

## The candidates, declared before their rows

| Candidate | State per pair | Constants and their source |
|---|---|---|
| M2-protect | protection `p`: each write of exponent `x` raises it by `(1 - p)(1 - exp(-lam x))`, it decays with `tau_p`, and every later write is scaled by `1 - p` | `tau_p` 22.1 min, where Zhao's interference keeps 0.405 of itself over 20 min; `lam` 0.440, so the record's pairing raises `p` by his 0-min loss 0.349, solved with the gains in turn |
| M2-latent | latent `u`: it copies the strength, `alpha w + beta`, while the write tag, the exponents leaked over a minute, is over 0.1; a KC spike whose trace reaches 5 pulls the pair toward `u` by `1 - exp(-rho)` | `rho` ln 2 / 15, so one record read's 15 such spikes restore half the gap; a read's writes stay under the tag |
| M2-both | both | no new constant |

Each refits its two gains on Fig 6E's pins. M2-latent's equal M1's, `eta_a` 0.0026199 and
`eta_e` 0.30480, since the latent copies every tagged write and so leaves no gap during a pinned
pairing. M2-protect's are 0.0030035 and 0.26734. Every M2 holds M1's four development rows and
its induction rows as M1 does, 21 of 32 held out. The latent holds the read at rest at 0.0013
against M1's 0.0034.

`tests/test_causal.py` checks the state. A second identical pairing writes less by the
protection, the protection decays on the pair's own clock, the latent copies a pairing and
ignores a read, and one read of a 20 Hz cue restores exactly half an erased gap.

## Content, susceptibility or neither

`selection.swap_rows`, gamma4's tiling, six draws. Trained and mock histories, 10 min of
background, every strength set to the mock's, M2's state swapped between a trained and a mock
copy, then three cue-only reads 10 min apart:

| Candidate | Trained | Mock | Trained, mock's state | Mock, trained's state | The future follows |
|---|---:|---:|---:|---:|---|
| M0 | -0.015 | -0.015 | -0.015 | -0.015 | neither |
| M1 | -0.013 | -0.013 | -0.013 | -0.013 | neither |
| M2-protect | -0.013 | -0.015 | -0.015 | -0.013 | susceptibility |
| M2-latent | +0.803 | +0.001 | +0.001 | +0.803 | content |
| M2-both | +0.814 | +0.001 | +0.001 | +0.814 | content |

Each entry is the move toward the trained content, as a share of it. Under M2-protect the
state moves the size of the reads' writes, 0.026 against the mock's 0.030, and not their target.

## Recovery and its controls

`selection.recovery_rows`, gamma1pedc's tiling, the record's 1 s cues: one pairing, 24 h of
background, three reminders 15 min apart, the test 30 min after the last, each arm against a
mock-trained history on the same draws. Contrast at the test, as a share of the unblocked
acquisition:

| Arm | M0 | M1 | M2-protect | M2-latent | M2-both |
|---|---:|---:|---:|---:|---:|
| reminders | 0.0025 | 0.0003 | 0.0005 | **0.647** | **0.660** |
| wrong cue, no reminder | 0.0026 | 0.0004 | 0.0005 | 0.0004 | 0.0005 |
| dopamine blocked at acquisition | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| dopamine blocked in the interval | 0.720 | 0.646 | 0.657 | 0.733 | 0.743 |
| dopamine blocked at the reminders | 0.0031 | 0.0004 | 0.0007 | 0.743 | 0.751 |
| dopamine blocked at the test | 0.0028 | 0.0004 | 0.0006 | 0.756 | 0.766 |

A reduced diagnostic: the reminders are cue-only, and the instrument has no context input and no
PPL1-alpha'2alpha2 route. Yang reads 0.118 before the reminders and 0.537 after. The latent's
recovery is of his size and is addressed by the cue, and it does not need the reminder's
dopamine. Yang's recovery fails without PPL1-alpha'2alpha2 activity and in a wrong context, so
the latent cannot be his mechanism as it stands. With dopamine blocked through the interval, no
candidate forgets before the reminders: tonic writes are the whole forgetting here.

## Delay, reads, distractors and overlap, one at a time

`selection.axes_rows`, gamma4's tiling: one pairing, then one axis varied over 40 min. Kept, as a
share of acquisition:

| Axis, level | M0 | M1 | M2-protect | M2-latent | M2-both |
|---|---:|---:|---:|---:|---:|
| delay 40 min | 0.879 | 0.842 | 0.871 | 0.842 | 0.871 |
| delay 240 min | 0.451 | 0.344 | 0.371 | 0.344 | 0.371 |
| 16 reads | 0.735 | 0.662 | 0.725 | 0.930 | 0.944 |
| 64 reads | 0.431 | 0.323 | 0.434 | 0.901 | 0.930 |
| 8 distractor episodes | 0.704 | 0.650 | 0.704 | 0.650 | 0.704 |
| 1 of 3 interfering pairings on this cell | 0.149 | 0.105 | 0.248 | 0.105 | 0.248 |
| 3 of 3 on this cell | 0.005 | 0.002 | 0.028 | 0.002 | 0.028 |

A distractor is another cue's reward episode, the pulses with this cell uncued. An interfering
pairing is a -1.2 s pairing, the other outcome's write. Reads protect only through the latent.
Interference and distractors are resisted only through the protection, and only partly.

## Zhao, Hige S4, Berry and the DopR2 baseline

| Row | M0 | M1 | M2-protect | M2-latent | M2-both | Source |
|---|---:|---:|---:|---:|---:|---|
| Zhao: a fresh A's shared cell writes, of a naive cell | 0.342 | 0.317 | 0.281 | 0.321 | 0.285 | |
| Zhao: the interference falls by 20 min, of itself | 0.010 | 0.036 | 0.089 | 0.045 | 0.099 | 0.595 |
| Hige S4 whole-cell at 40 min, of pre, at most 0.5 | 0.647 | 0.662 | 0.664 | 0.576 | 0.596 | 0.18 to 0.35 |
| Berry: 3 h kept, tonic | 0.494 | 0.390 | 0.423 | 0.390 | 0.423 | |
| Berry: blocked 80 min, driven 20 min | 0.668, 0.160 | 0.584, 0.089 | 0.597, 0.181 | 0.584, 0.089 | 0.597, 0.181 | signs |
| DopR2 baseline over 4 days, of wild type | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.827 |

Every candidate holds Berry's three signs. The shared cell's reduced write is carried by A's
depression of the strength, which relaxes over hours, so a protection of 22 min barely moves
the fall. The DopR2 arm still has only tonic depression, whatever M2 adds.

## M3 at module level

`--blocks anatomy`. MBON-alpha2sc, MBON18, holds Yang's silent trace, and PPL1-alpha'2alpha2,
PPL105, is the DAN his recovery needs. The share of each target's input synapses MBON18 supplies:

| Target | Stream's graph, direct | Stream's graph, one intermediate | MaleCNS, direct | MaleCNS, one intermediate |
|---|---:|---:|---:|---:|
| PPL101 | 0 | 5.4e-6 | 0 | 4.8e-5 |
| PAM07 | 0 | 8.8e-8 | 0 | 6.1e-7 |
| PAM08 | 0 | 1.7e-7 | 0 | 3.1e-5 |
| MBON05 | 0 | 2.7e-7 | 0 | 3.8e-6 |
| MBON11 | 4.3e-5 | 1.1e-5 | 4.3e-5 | 1.5e-5 |

The reduced context odour, gamma-valerolactone a decade below Turner's, evokes -0.13 +- 0.46
spikes per PPL105 cell over 700 ms and +0.08 +- 0.28 per PPL101 cell, twelve individuals.
**M3 is rejected at module level on both counts.** No context input reaches PPL105 in this model,
and the connectome carries no route from the alpha2 store to the gamma-lobe readout's teachers
within two synapses: the largest share is 4.8e-5, against a declared 1%. Yang reads the traces
as parallel and his recovery signal as unresolved. A route of three or more synapses, a context
pathway, or a readout that includes MBON18 is the operation the vocabulary lacks.

## The three budgets

On the stream's circuit:

| Candidate | Allocated states | Independent adaptive state | Bytes per individual | One-KC rows, s |
|---|---:|---:|---:|---:|
| M0 | 113,856 | 8,620 | 2,930,692 | 16.3 |
| M1 | 147,210 | 8,620 | 3,760,836 | 14.2 |
| M2-protect | 180,564 | 17,240 | 3,760,836 | 17.3 |
| M2-latent | 180,564 | 17,240 | 3,760,836 | 17.2 |
| M2-both | 213,918 | 25,860 | 3,760,836 | 17.3 |

M1 counts its cAMP as a driver state. Every 9R rule allocates M2's three arrays whether they are
on or not, so M1's bytes include them. The coupled store matched at M2's independent account,
two variables per driver, is on the stream below.

## On the network

`--blocks stream`, twelve individuals on 19A's schedule. Each learner has its own level and one
scalar on both gains, matching the called cells' MBON05 write after A's reward episode to M0's.
M2-protect and M2-both run at level 1.7888 with scalars 0.8839 and 0.8873, and M2-latent at M1's
1.5647 with 0.9507. M0 was rerun on the same engine; [M1's record](causal-induction.md#on-the-network)
has the engine check.

| Metric | M0 | M1 | M2-protect | M2-latent | M2-both |
|---|---:|---:|---:|---:|---:|
| acquisition, A's Delta d | 0.608 | 0.613 | 0.680 | 0.622 | 0.702 |
| discrimination, A less the lure | 0.099 | 0.056 | 0.163 | 0.064 | 0.184 |
| the lure, of A | 0.837 | 0.908 | 0.760 | 0.898 | 0.737 |
| sparing, A after B | 0.082 | -0.004 | -0.012 | -0.003 | -0.031 |
| return after the reversal | 0.711 | 0.709 | 0.572 | 0.668 | 0.505 |
| extinction over six exposures | 0.116 | 0.016 | -0.109 | 0.085 | -0.160 |
| novel lures at 16, of acquisition | 0.544 | 0.633 | 0.589 | 0.462 | 0.439 |
| weak responders' MBON05 write, of the called cells' | 0.059 | 0.080 | 0.083 | 0.081 | 0.083 |

- **The protection sharpens the network's discrimination and costs extinction.** M2-protect and
  M2-both discriminate at 0.163 and 0.184 against M0's 0.099, and their lure reads fall to 0.760
  and 0.737. The protection the pairing raises also shields A from the exposures that follow,
  so six cue-alone exposures raise A slightly instead of lowering it, and the reversal returns less.
- **The latent spares the network under load.** At 16 cues, M2-latent's and M2-both's novel lures
  read 0.462 and 0.439 of acquisition, inside the declared 0.5 that M0 and M1 miss.
- **No local state spares A from B.** Every candidate keeps about none of A after B's
  punishment. B cancels A through their shared MBON11 input, as in 19A, and that is the readout,
  not the synapse. A spared association needs a readout or circuit change.
- **No M2 adds selectivity to the weak responders.** Each writes about 0.08 of the called cells'
  write, M1's share, above M0's 0.059.

Benna and Fusi's coupled store on the same schedule at M2's independent accounts, 2 and 3
variables per driver over 8,620 drivers and 3,706 KCs, reads as 19A's 15-deep allocation: the
lure 0.958, sparing 0.069, novel lures 1.30 to 1.33. Depth past two buys nothing on this
schedule, and M2-both beats it at the same account on discrimination and on load.

Evidence: `data/selection-9r-stream.log`, 5,232 s, code `ae2ab3b6cb4eaff1`; M2-protect, M2-latent
and M2-both hold 16 of their 25 rows each. `data/selection-9r-coupled.log`, 1 s.

## Limits and open experiments

- The one-KC instrument reads one cell; the network enters at the stream.
- M2's constants rest on one pin each. `rho` is a declared half-gap per read, `K_R` 5 sits above
  a weak responder's trace, and `tau_p` and `lam` are Zhao's 0 and 20 min points read through
  the pairing. The latent's retrieval threshold makes tonic spikes retrieve nothing, which is
  what keeps forgetting M1's.
- Zhao's index is a behavioural score and the model's a strength write, so the row compares a
  time course and never a unit. The one-KC shared cell stands for the third of B's cells A shares.
- Yang's recovery at 24 h runs on the one-KC instrument with cue-only reminders; a network day
  is out of reach.
- Open: whether a latent written by a context-gated tag and read through PPL105's dopamine
  reproduces Yang's controls. That needs the context input and a route, which step 16 and 13B
  own.

## Sources

Zhao 2023, eLife 12:e83516, Fig 2B. Yang 2026, Nat Neurosci, PMC13533848, Figs 1c, 2e and 3c.
Hige 2015 Fig S4C. Berry 2012, Neuron 74:530, Figs 1A to 1D and 6A. Handler 2019 Fig 6G. Benna
and Fusi 2016 through [the cascade](cascade.md). The anatomy is MaleCNS v1.0's traced graph.
