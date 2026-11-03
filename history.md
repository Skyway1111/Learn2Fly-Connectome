# Research history

Completed steps and what each established. The open steps are in [to-do.md](to-do.md); a
step moves here once its topic record holds its outcome.

## Steps 1 to 12

A checkbox stood for four claims at once. Each completed step records them apart, and an
informative failed experiment stays complete as an investigation. The text each step stood on,
its pre-declared branches and its outcome as written, is
[the roadmap at 85ce80c](research/validation/roadmap-2026-09-17-steps-1-12.md).

| Step | Investigation | Biological criterion | In the reference model | Transferred | Record |
|---|---|---|---|---|---|
| 1 Learning circuit | executed | met: a linear charge readout, trial CV 0.011, paired equals unpaired at efficacy 1 | `conditioning.FROZEN` | not tested; the KC-to-MBON unitary is unpinned and MBON05 never spikes | [circuit baseline](research/learning/circuit-baseline.md) |
| 2 Timing rule | executed | met on Handler's held-out timing bounds and five receptor signs; unbounded | superseded by 3 and 4 | Hige's forward LTD and CS- transferred, his backward null did not | [timing rule](research/learning/timing-rule.md) |
| 3 Bounded write, resting point | executed | 67 of 73: a learned change relaxes within minutes and every read under tonic activity writes | the bounded form, `Rule` | no | [bounded rule](research/learning/bounded-rule.md) |
| 4 Tonic against phasic dopamine | executed, audited | no candidate holds every row; (b) holds Handler and misses Hige forward at 35%, the one-pulse CS- and S4 | `RULE` `dfacca024c1686ca` | the gamma1pedc transfer fails | [tonic writing](research/learning/tonic-writing.md), [audit](research/learning/transduction-audit.md) |
| 5 Interference, selective writing | executed | 69 of 69 on silence; weak activity writes 46 to 1 over the cue at 2 Hz | the share law, a silent-background law | the constant gate is a gain rescale; the voltage form is undecidable on a commanded cue | [interference](research/learning/interference.md) |
| 6 Representation fidelity | executed | unmet: similar-odour z 0.916 against Chen's 0.52, inherited from the PN rates | `lif.E_I_FAMILY` -78.4 mV for KCs | no: "similar" is concentration-dependent on this input | [odour representation](research/mushroom-body/odour-representation.md), [KC reversal](research/mushroom-body/kc-reversal.md) |
| 7 Retention, gate, bank | executed | unmet: the rest holds while a contrast contracts 1.2% a read and 25% a pairing; the gate loses the read at rest; an independent bank averages its columns | nothing adopted; `WEAK_HZ` 0.5 sourced | no | [retention](research/learning/retention.md), [gate](research/learning/gate.md), [bank](research/learning/bank.md) |
| 8 Teaching loop | executed | unmet: no output spikes at the frozen strengths, the gamma-4 loop is inhibitory against Cohn's sign, the locust-pinned level runs it backwards | MBON05's reversal as its family row | no | [teaching loop](research/learning/teaching-loop.md) |
| 9 Persistence, forgetting, recovery | executed; contracts repaired in step 0 | unmet: no write without a KC spike, no store a read does not erase; the DopR1 arm and the DopR2 baseline fail structurally | nothing adopted | Berry's three signs and the DopR2 plasticity ratios hold with no refit | [induction](research/learning/induction.md), [persistence](research/learning/persistence.md) |
| 10 PN measurement | executed | unmet: every generator fires 0 Hz at the assumed SIZ threshold and none reaches Gouwens' f-V | not a kernel row | the unfitted star tracks the cable at r 0.9998 | [PN measurement](research/olfaction/pn-measurement.md) |
| 11 ORN transmission | executed | unmet whole: K is DM4's synapse, no form holds above 20 Hz, DM1's tonic drive is 5 to 8 times the fly's | `lif` keeps K | no | [ORN transmission](research/olfaction/orn-transmission.md), [dose model](research/olfaction/dose-model.md) |
| 12 Antennal lobe, odour entry | executed | unmet whole: DM1 rests right under three inhibitory routes and nothing less; no configuration holds the rates with it | the pinned leak is a proposal; Inada's KC frame a candidate | no | [antennal lobe](research/olfaction/antennal-lobe.md), [odour pathway](research/mushroom-body/odour-pathway.md) |

What the working rule can claim after them: it writes locally among cued cells and
non-specifically across weakly active ones at the sourced 0.5 Hz; a cue-only read holds the rest
and contracts a learned contrast 1.2%, one new pairing 25%, so interference and not decay is the
loss; the gamma-4 teaching loop is inhibitory and open at the frozen strengths; and its only
memory is one strength per pair, which every read writes and no reminder restores. Step 12's audit
arm at Inada's thresholds read 5.60% of KCs recruited and 1,323 and 994 of MBON05's gamma-4
synapses at a shared share of 0.6066. That arm kept Chen's a'/b' reset above Inada's a'/b'
threshold, so its a'/b' cells fired at the refractory limit and drove the APL eightfold; the
correction is 12R's ([KC frame](research/mushroom-body/kc-frame.md)).

## Step 12R. Adopt and test the preparation-consistent KC entry. Complete, 2026-09-17

Recorded in [KC frame](research/mushroom-body/kc-frame.md), bundle `kc-frame-12r`, plan
[2026-09-17-kc-frame](docs/plans/2026-09-17-kc-frame.md). Inada's frame, his -60 mV hold under his
Fig 2C thresholds with the reset at the hold, is `kenyon.FRAME`, the declared candidate every
odour command runs at, and `--frame mixed` is the reference arm, which reproduces its archived
logs to the digit. DoOR's `DL2d/v` label reaches both glomeruli. The first exit: at Turner's
dilution both cues write MBON05's gamma-4 set, 2,062 and 1,586 synapses at a shared share of
0.7062, and the odour block runs its sequence, an odour writing -0.302 against the commanded
cue's -1.862 with A retaining 0.869 after B. Fig 2B's rates land within a factor of two in the
frame, and Fig 5D, the -78.4 mV reversal and the KC GABA-B pin do not move. Not held: 15.0% of
KCs recruited against Turner's 6 +- 5%, a/b five times his share with a'/b' on it, the pair
ratio near 2 against Chen's 1.24, no DAN and no MBON spike under a plain cue, and MBON05's charge
moving under 1 pC between the learned branches. The class order and the level are 13A's.

## Step 13A. The learning loop's physiology, the sign and gain tests. Complete, 2026-09-18

Recorded in [loop physiology](research/learning/loop-physiology.md), bundle `loop-13a`, plan
[2026-09-17-loop](docs/plans/2026-09-17-loop.md). The roadmap's third branch is taken and answered:
no arm moves the DANs at the frozen strengths, and Hige's gamma1pedc charge names the missing
strength. One KC-to-MBON level, `loop.LEVEL` 6.381 with `loop.APL_AT` 0.5, holds four of five
held-out charge rows, and at that level MBON05's unitary EPSP is 0.90 of the locust mean that step
8 pinned independently at 6.936. At the candidate MBON05 fires 2.0 to 3.7 spikes per odour trial at
Inada's frame where the frozen circuit fires none, MBON05's feedback alone moves the gamma-4 DANs,
the cholinergic pair moves nothing, and one pairing raises the DANs' reinforcement response. Two
failures are localized with their measurements. Hige's spike count needs MBON11 six times as
excitable as the anatomy rule at every threshold within 10 mV of the hold, and it reads resistance
and threshold together. No arm reproduces Cohn Fig 3D's four compartments: the frozen glutamate
route inhibits gamma-4 with the whole brain live, the excitatory alternative holds gamma-4 and
gamma-5 and misses gamma-2 and gamma-3, and Cohn Fig 3A is unsupported, since a dopaminergic spike
reaches no membrane in this model. The probes are keyed, `Runner.trial(stream=...)`, and the loop
converges at 10 ms at the candidate.

## Step 19A. The old/new/lure baseline. Complete, 2026-09-18

Recorded in [the benchmark](research/learning/benchmark.md), bundle `benchmark-19a`, plan
[2026-09-18-benchmark](docs/plans/2026-09-18-benchmark.md). 13A's level was solved at the rule's
silent start. Under `TONIC` at the rule's rest it reads Hige's CS+ at 990 pC against 245, and the
same row solved at the rest gives `benchmark.REST_LEVEL` 2.002. There MBON05 and MBON11 fire under
19 of 22 stream odours. Twelve uninterrupted individuals ran one schedule through a fixed readout,
`-z(MBON05) + z(MBON11)`, calibrated on a separate naive cohort. Each was paired with a
frozen-plasticity twin. One reward episode gives A 0.608 calibrated SDs, interval 0.41 to 0.86,
and one punishment gives B -0.633. The lure reads 0.84 of A, and every comparator on this code
reads it at 0.84 to 0.96, so the code sets it. B's punishment cancels A through the MBON11 input
their cells share while A's MBON05 depression survives. Four of 12 individuals reverse B within
four rewards, against all 12 at 13A's level. Six exposures extinguish 0.12, and novel lures read
0.54 of acquisition after 16 rewards, the least of any learner. Concentration, context and the
background do not move an association. Shen 2023, the coupled store at two sizings and Springer and
Nawrot 2021 ran the same schedule. A snapshot probe now ends at its head, which cut the candidate
arm from 1,849 s to 1,387 s with every stream read unchanged.

## Step 9R. Reopen step 9 as model selection: induction, then persistence. Complete, 2026-09-18

Recorded in [causal induction](research/learning/causal-induction.md) and
[persistence candidates](research/learning/persistence-candidates.md), bundles `induction-9r`,
`persistence-9r` and `stream-9r`, plan [2026-09-18-model-selection](docs/plans/2026-09-18-model-selection.md).
Induction took the roadmap's second branch. Of eighteen M1 variants declared before any was read,
nine refuse Fig 6E's pins structurally, since the -1.2 s pairing's cAMP outlasts its lead, and
eight lose a development row. The one admitted is the production form at the sensor bracket's
linear end with no calcium sensor. It holds 21 of 32 held-out rows, as M0 does, and 2 of
Handler's 6 DopR1 rows. mAChR-B's measured voltage dependence puts the weak responders' EC50 at
0.953 of the called cells', so the voltage arm is the constant arm. On the network at matched
acquisition, M1 writes 1.36 times M0's share into the weak responders and discriminates at 0.056
against 0.099. Persistence took the fourth branch, with a local combination beside it. M2-latent
carries content that a cue retrieves, 0.65 of acquisition after 24 h. M2-protect changes
susceptibility alone. M3 has no route from the alpha2 store to the readout's teachers. On the
network the protection sharpens discrimination to 0.184 and the latent keeps novel lures at
0.439. No local state spares A from B's punishment, which cancels A through the shared MBON11
input. M0 rerun on the kernel's fixed-point sums reproduces 19A's arm to three decimals.

## Step 14. Replace commanded reinforcement with an identified teacher. Complete, 2026-09-19

Recorded in [the teacher](research/learning/teacher.md), bundle `teacher-14`, plan
[2026-09-19-teacher](docs/plans/2026-09-19-teacher.md). The roadmap's third branch is taken. No
gustatory route reaches the reward's or the punishment's DANs above 2.6e-4 of their input within
three synapses, and the whole brain live under the labellar GRNs evokes no DAN spike, so the
gustatory afferent is unsupported and the light on the DAN membrane is the declared entry. One
conductance per DAN type, 0.24 and 0.28 nS on PAM08 and PAM07 and 4.9 nS on PPL101, solved on
the frozen twin, delivers Hige S2D's 16.2 spikes per cell on the first pulse on both receptor
routes, and the loop converges under it at 2 ms, 10 ms and the kernel's path. On the stream the
light reproduces the clamp within a spike per read, A's acquisition 0.615 against 0.608, and the
clamp reproduces 19A to the digit on both routes. MBON05's feedback moves the reward's DAN
response by 0.04 spikes per cell per pulse across acquisition, backwards on the inhibitory route
and forwards on the excitatory, and the next write by under 0.3%; no omission signal exists at
the rest level. The three declared signs hold under the light and under the clamp with the same
numbers, the rule's own state dependence. Of the four diagnostics, output calibration moves the
reward's write most, 4% at Hafez's resistance, and 13A's level on the excitatory route is the one
arm with an omission signal, where the lure reads as A. M2-both under the light keeps 9R's
discrimination gain, 0.128 against 0.085, and the teacher adds no state.

## Step 14R. The teacher's and the observation's contracts on step 20's DANs. Complete, 2026-09-20

Recorded in [feedback](research/learning/feedback.md), bundle `feedback-14r`, plan
[2026-09-20-feedback](docs/plans/2026-09-20-feedback.md). On step 20's bounded circuit, forked
from one state into clones that share their raster, MBON05's feedback is read at four stages: it
is 5.6% of the reward's DANs' synaptic conductance on a cue-only read and 1.5% of their drive
under the light, it lowers their membrane-generated count by twelve spikes over the batch on the
inhibitory route and raises it 7.5% on the excitatory, it moves the reward's teaching 0.6 to 0.8%
and the write 1.7 to 2.5%, and the light range shows the write a third either side for a tenth
of the light, so the effect is small upstream and not in a flat write. The omission signal is
one or two spikes over the batch at the native point on both routes, the feedback's reach times
the 5% of MBON05's response one pairing removes; ten times the pathway shows the
prediction-consistent dip on the excitatory route and nothing on the inhibitory, whose boundary
events a shunt barely moves. Step 14's release block read MBON05's 2,649 synapses onto KCg-m
more than its feedback, with the opposite sign on the excitatory route. The route's sign is the
conflicting measurement, Cohn 2015 Fig 3D against MaleCNS's glutamate call, and no constant
moved. A host launch longer than the delay block delivers its first steps with a stale efficacy,
so `learning.FINE_MS` is the block, the launch blocks read every quantity at one bound against
the host at one block, and the stream path holds every row exactly.

## Step 20. Operating points. Investigation complete, 2026-09-20

Recorded in [operating points](research/mushroom-body/operating-points.md), plan
[2026-09-19-operating-points](docs/plans/2026-09-19-operating-points.md). DPM's sourced GABA
override is adopted; the other repairs remain explicit candidates. The source-led calibration
separates native activity from recording holds, fits the boundary and effective strength jointly,
and solves the conditional affine rest exactly. Four KC arms miss held-out Inada constraints.
The six stream arms reproduce the reference and the reviewer's middle stage. Native acquisition
and discrimination fail despite a reward-specific MBON05 write; excess lure suppression is
present in raw spike counts, while its charge contrast is unresolved. Near-zero acquisition
invalidates the apparent sparing gains. The native whole-brain scorecard loses propagation
accuracy and increases picrotoxin censoring from six to all thirteen recorded pairs. These are completed negative results, not physiological validation
or a solution to continual learning. The next steps retain the circuit-context limits, test the
teacher from matched states, and separate sensory information, writing, and expression.
Resource limits and bounded GPU/host allocations let the six streams and scorecards complete
under an 8 GiB Windows job cap; [verification](docs/simulation/verification.md) owns the defaults.

## Step 0. Repair the experimental contracts. Complete, 2026-09-17

Recorded in the [review record](research/validation/research-review-2026-09-17.md) and
[persistence](research/learning/persistence.md), bundle `persistence-contracts`. Both P0 findings
held on the code. `persistence.postsynaptic_block` scored a dopamine-only write against Pribbenow
Fig 3h's acetylcholine-and-dopamine rise, a test a wrong mechanism could pass; the row is now
unsupported and each of the six interventions names the operation it needs, 2 of 6 expressible.
`persistence.history` delivered every cue at `RECORD`'s 1 s, so the recovery row compared 1 s
reminders with Yang's 1 min protocol; a history now declares its geometries and the recorded
diagnostic runs beside Yang's durations, both reduced. The recorded arm reproduces its record,
0.00312 to 0.00235 of acquisition. At Yang's durations the training nets potentiation under this
rule, -0.629 of the resting strength, and the 1 min reminders contract the contrast from 0.00327
to 0.00021 on every draw. Every unchanged block reproduces the archived log to the digit. The
cascade is sized on three accounts and holds one variable per unit at the rule's independent
adaptive state. Every bundle's small files are archived beside its manifest.

## Step 23. The completion contract and the scorecard. Complete, 2026-11-03

Recorded in [the contract](research/validation/contract.md) and
[status](research/validation/status.md#latest-scorecard), bundles `scorecard-23-reference` and
`scorecard-23-native`. The contract declares the grain, the sensory and motor boundary, nine
preparation states, the timescales and the intervention set, with 44 scored rows and 16
unsupported, each naming its missing operation and step. `python -m learn2fly.validation.scorecard`
reads the rows from the record and runs every scored one at one identity, and each later step's
acceptance names its rows. Shiu's published predictions, scored by `heldout.score`'s rules, are
the held-out column: screen 0.829, required 0.583, grooming 0.500 and Ir94e the paper's own call.
The synapse-count model is propagation's comparison. The withheld set is frozen by canonical
hash. It holds five sugar responses no fit or report read and a salted-hash rule that withholds
a quarter of every later source.

The reference holds 27 of 44 rows and stands at or above its comparison on 15 of 22. The native
candidate holds 25 and 12. Both identities reproduce step 20's whole-brain logs, and the native
stream reproduces its record to the digit. New beside them: the reference's first stream under
DPM's GABA acquires but neither discriminates nor spares, six seeds put the required assay under
Shiu's 0.583, and the native candidate's ratio rows hold over an acquisition that does not.
Moving the repository from `Learn2Fly/` had staled step 20's frozen tables, since every rules
hash digested the checkout's absolute path. Identities now hash repo-relative paths, and step
20's fingerprints were re-stamped after each verified at the old path ([traps](TRAPS.md)).
