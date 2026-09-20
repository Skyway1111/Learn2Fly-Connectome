# Feedback, step 14R: MBON05's feedback on step 20's DANs, read from one state

Roadmap step 14R's record. Every number is a model result from
`python -m learn2fly.learning.feedback` at six individuals unless labelled. Evidence:
`data/feedback-14r.log` (the forks and the engine control, 3,165 s, exit 1, 108 of 113 with 2
unsupported), `data/feedback-14r-launch.log`
(the launch block), `data/feedback-14r-periods.log` (the launch-period probe),
`data/teaching-14r-launch.log` (the loop's own gate), the tables `data/feedback-14r-*.parquet`,
the suite `data/tests-14r.log`; bundle `feedback-14r`. Plan:
[2026-09-20-feedback](../../docs/plans/2026-09-20-feedback.md). The preparation is step 20's
bounded-circuit candidate, `baseline.stage(c, "result", "offset-class")`: the native KC frame at
the offset-class set point, the calyx APL split, the Poisson boundary node per DAN cell, level
27.5, the normalized rest 3.311 and the light of `data/operating/20-ns.json`
([operating points](../mushroom-body/operating-points.md)). Nothing was refit. The whole brain
does not preserve these baselines, so no whole-brain fork ran, and the identity line names the
context.

The instrument is `feedback.Probe`, `benchmark.Runner` with the teacher DANs' membranes probed
over a head that covers the reward's window for tests and pairings alike, so every read of one
label draws one raster whatever its phase, state or fork. From one snapshot the runner is
grafted onto five graphs that share `ptr` and `post`: intact; `cut`, MBON05's synapses onto
PAM07, PAM08 and PPL101 zeroed (`Connectome.cut`), the feedback pathway alone; `blocked`, MBON05
release-blocked, step 14's intervention; and the pathway at three and ten times its synapse
count (`Connectome.scaled`). The four stages per read: the probed synaptic conductance integral
on the reward's DANs, nS ms per cell, excitatory and inhibitory apart; their spikes per cell; the
gamma-4 dose in pulse units with the rule's coincidence integral on A's cued gamma-4 pairs; and
A's cued gamma-4 log strength onto MBON05. A read is A alone or A's reward pairing, from the
naive state after the run-in or from the acquired state after the intact circuit's one reward
pairing. The reward's DANs are PAM07's 14 cells and PAM08's 50 as one population weighted by
cell, the read window is 0 to 1,940 ms from the cue's onset, and one spike over the batch is
0.0026 spikes per cell.

## MBON05's outputs, and why the block is not the feedback

MaleCNS v1.0 inside the bounded circuit: MBON05's two cells carry 2,649 synapses onto KCg-m,
1,400 onto MBON30, 406 onto MBON11, 131 onto the APL, 407 onto PAM07's 14 cells, 205 onto
PAM08's 50 and 11 onto PPL101. On PAM07 that is 29 synapses per cell of 1,108, 2.6% of its
input; on PAM08, 4 of 1,010, 0.4%; the KCs give PAM07 72% of its input. Step 14's release block
removed MBON05's inhibition of the gamma-m KCs and of MBON11 with its feedback. The `cut` clone
removes the 623 synapses onto the three teacher types and nothing else.

## The launch block's one bound

The plan bound the launch block's four quantities at `teaching.CONVERGE` 1e-3; the code's charge
row read the trial CV and its spike row a whole spike. Both launch blocks, `teacher.launch_block`
and `teaching.launch_block`, now read every quantity as the relative gap of its mean from the
reference within 1e-3, each count beside the gap one spike over the batch makes, 0.0137 for
MBON05's twelve spikes over six individuals and 4e-5 for the teaching signal. The reference is
the host at one delay block, 1.8 ms, which `learning.FINE_MS` now is: host launches of at most
one block and the kernel share one rule schedule, and a longer host launch delivers its first
steps with the launch's starting efficacy, which on this loop moves MBON05's charge 0.2 to 1.6%
and flips spikes where 1.0, 1.7 and 1.8 ms agree with the kernel to 1e-6 ([numerical
findings](../../docs/simulation/numerical-findings.md), `data/feedback-14r-periods.log`). No
recorded loop claim rested on MBON05's own read.

Model result, `--blocks launch`, both routes at level 27.5, six individuals, 650 s
(`data/feedback-14r-launch.log`): A's pairing at the four arms from one state, the inhibitory
route; the excitatory route's arms read the same to the digit shown, its 10 ms arm also moving
the teaching signal and the dose 1.2e-3.

| Route | Arm | MBON05 charge, pC | MBON05 spikes | Teaching, spikes per cell per pulse | Gamma-4 dose | Cued log strength gap |
|---|---|---:|---:|---:|---:|---:|
| inhibitory | 1.8 ms host, the reference | 166.5634 | 12.167 | 16.5319 | 8.2637 | 0 |
| inhibitory | 2 ms host | 166.1785, -0.23% | 12.000, one flip | 16.5326, +3.9e-5 | 8.2640 | 2.7e-4 |
| inhibitory | 10 ms host | 163.8991, -1.6% | 11.167, six flips | 16.5462, +8.7e-4 | 8.2708 | 1.7e-4 |
| inhibitory | stream path, the kernel | 166.5635, +7e-7 | 12.167 | 16.5319 | 8.2637 | 5.9e-8 |

**The stream path holds every row at 1e-3 and the stream runs on the kernel.** The 2 ms host arm
misses MBON05's charge and spikes on both routes, the 10 ms arm those and the excitatory route's
teaching signal and dose, as step 20 found under the old rows; the inhibitory route's delivered
mean, 16.54 of 16 within 0.5, misses as at step 20, the later pulses over-delivering once
MBON05's inhibition has fallen. 26 of 37 rows hold. The loop's own gate on the reference
circuit, `teaching --blocks launch` (`data/teaching-14r-launch.log`, 15 of 19): the 2 ms host
and the kernel's block hold every row against the 1.8 ms host, 10 ms misses MBON05's charge at
0.00107 and 50 ms misses the charge, the dose and the DAN count, as its record said. The host
fallback `benchmark.LAUNCH[0]` is the block.

## The four stages from one state

Model result, `--blocks forks`, the native configuration on each route, one raster per read,
the intact clone (`data/feedback-14r.log`, `data/feedback-14r-forks-stages.parquet`). The write
is the mean log change of A's cued gamma-4 strength onto MBON05 over the whole trial. MBON05's
evoked spikes are its output cell's over the cue window. The cut clone reads 45.69 exc and
13.08 inh nS ms, 1.667 spikes and 0.231 pulse units under the naive cue on either route.

| Route | State | Fork | Read | Synaptic input, exc, nS ms | inh | Spikes, reward's window | Per pulse | Dose, pulse units | Coincidence | Write | MBON05 spikes |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| inhibitory | naive | intact | A alone | 45.69 | 16.59 | 1.635 | | 0.227 | 22.0 | -0.00000 | 10.17 |
| inhibitory | naive | intact | A reward | 41.70 | 15.47 | 66.92 | 16.538 | 8.402 | 1,362 | -0.0517 | 10.50 |
| inhibitory | acquired | intact | A alone | 45.67 | 16.52 | 1.641 | | 0.228 | 22.0 | +0.0002 | 9.83 |
| inhibitory | acquired | intact | A reward | 41.66 | 15.00 | 66.91 | 16.536 | 8.401 | 1,371 | -0.0511 | 8.17 |
| excitatory | naive | intact | A alone | 49.18 | 13.06 | 1.792 | | 0.252 | 23.5 | -0.00000 | 10.17 |
| excitatory | naive | intact | A reward | 45.38 | 12.05 | 64.67 | 15.969 | 8.127 | 1,280 | -0.0489 | 10.50 |
| excitatory | acquired | intact | A alone | 49.06 | 13.18 | 1.794 | | 0.252 | 23.5 | +0.0001 | 9.67 |
| excitatory | acquired | intact | A reward | 44.79 | 12.25 | 64.53 | 15.940 | 8.109 | 1,285 | -0.0483 | 8.17 |

The light on the reward's DANs is 239 nS ms per cell over the four pulses, four times the DANs'
whole synaptic input over the read and seventy times MBON05's share of it. With the pathway cut
the naive cue alone drives the reward's DANs to 1.67 spikes per cell in the reward's window
against the tonic rate's 1.55, 0.23 pulse units against a reward's 8.1, so the cue's own write
is 3e-5 against the reward's 0.05 on both routes.

Intact less each clone, the feedback's move (`cut`) and step 14's block's (`blocked`), on the
naive state; the acquired state's rows are within 15% of these:

| Route | Read | Against | Input exc | Input inh | Spikes, reward's window | Per pulse | Dose | Coincidence | Write | Of the write |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| inhibitory | A alone | cut | -0.005 | +3.513 | -0.031 | | -0.0045 | -0.33 | +0.00001 | |
| inhibitory | A alone | blocked | -0.156 | +2.552 | -0.036 | | -0.0055 | -0.79 | +0.00001 | |
| inhibitory | A reward | cut | +0.019 | +3.468 | -0.396 | -0.099 | -0.0514 | -23.6 | +0.00089 | 1.7% |
| inhibitory | A reward | blocked | -0.107 | +2.845 | -0.344 | -0.084 | -0.0443 | -68.7 | +0.00333 | 6.4% |
| excitatory | A alone | cut | +3.491 | -0.013 | +0.125 | | +0.0205 | +1.21 | -0.00003 | |
| excitatory | A alone | blocked | +3.340 | -0.973 | +0.120 | | +0.0195 | +0.75 | -0.00003 | |
| excitatory | A reward | cut | +3.334 | -0.026 | +0.557 | +0.130 | +0.0740 | +32.2 | -0.00121 | 2.5% |
| excitatory | A reward | blocked | +3.145 | -0.670 | +0.659 | +0.156 | +0.0873 | -10.9 | +0.00112 | -2.3% |

**MBON05's feedback is 5.6% of the reward's DANs' synaptic conductance on a cue-only read and
1.2% of their drive under the light**, 3.5 nS ms per cell against 62 synaptic and 239 optical.
Per type, its conductance on a PAM07 cell is 10.7 nS ms and on a PAM08 cell 1.5, the anatomy's 29
against 4 synapses per cell. On the inhibitory route it lowers the reward's DANs' count in the
reward's window by 0.031 spikes per cell, 1.9% of the tonic count and twelve spikes over the
batch, PAM07's by 0.060 and PAM08's by 0.023: **the teacher decreases from its
membrane-generated baseline through feedback**, which no forced raster could show. On the
excitatory route it raises the count 0.125, 7.5%. Under the light it moves the teaching signal
0.099 and 0.130 spikes per cell per pulse, 0.6% and 0.8% of the 16 delivered, and the write 1.7%
and 2.5%. Step 14 read 0.048 and 0.057 per pulse and under 0.3% of the write at 19A's operating
point, where MBON05 fired four spikes per odour under a raster the DANs could not fall below;
here it fires ten and the DANs integrate it.

**Step 14's block is not the feedback.** On the inhibitory route the block moves the write 3.7
times the cut, +0.0033 against +0.0009; on the excitatory route the block moves it +0.0011 where
the cut moves it -0.0012, the opposite sign. The clones differ by +0.0024 on both routes, MBON05's
other outputs: its 2,649 synapses onto KCg-m inhibit the KCs, so the block frees them, the
coincidence rises 43 to 45 units where the DAN spikes move under 0.02 pulse units, and MBON05
itself fires 12.3 spikes against 10.2. Step 14's feedback rows measured the KCs' disinhibition
with the feedback.

## The omission signal

Model result, the trained cue alone less the naive cue on one raster in the reward's window,
intact, the reward's DANs pooled (`data/feedback-14r-forks-omission.parquet`): the
configurations table below carries it per physiology beside the pathway at three and ten
times its count.

**At the native point the omission signal is one or two spikes over the batch on either route,
under the read's resolution.** The stages give the arithmetic: the signal is the feedback's
reach into the DAN's count, 0.125 spikes per cell on the excitatory route, times the fraction of
MBON05's response one pairing removes, 0.5 of 10.2 spikes, 5%, which is 0.006 against one spike
over the batch at 0.0026. Where the product is large enough the route's sign shows: at ten times
the pathway on the excitatory route the trained cue lowers the reward's DANs 0.14 spikes per
cell, the prediction-consistent dip, on every physiology but Hafez's, where MBON05's response
rises after the pairing. On the inhibitory route no gain gives a signal, since MBON05's
inhibition removes 6% of the DANs' tonic count even at ten times the pathway: the boundary node
fires the DAN with single large events that a shunt barely moves, where an excitatory input adds
spikes readily. Hige 2015's one pairing removes 80 to 90% of a gamma1pedc MBON's response and
this rule's removes 5%, step 22's gap; with Hige's depth the excitatory route's signal would be
0.11 spikes per cell at the anatomy's pathway and about four, a full dip, at ten times it.

## The light range and the chain

Model result, the reward pairing at 0.9, 1.0 and 1.1 times `ns` on the intact circuit
(`data/feedback-14r-forks-chain.parquet`): the light moves the teaching signal 0.094 spikes
per pulse per nS ms per cell, so a tenth of the light is 2.2 spikes per pulse, 14%, and the write
moves from -0.0386 to -0.0641 on the inhibitory route and -0.0363 to -0.0609 on the excitatory,
a third either side; the write per pulse unit of dose is -0.0117 on both routes. **A flat write
is not why the feedback effect is small.** The feedback's dose move through the range's slope
predicts its write move within a factor of 1.6 on every configuration and state, the measured
move 1.43 to 1.61 times the prediction at the anatomy rule's resistance and 1.02 to 1.16 at
Hafez's: MBON05's response sits in the odour's first half second, so of the 0.52 spikes per cell
the feedback adds over a naive excitatory pairing 0.36 fall in the first pulse, where the KC
calcium trace is highest and a spike writes more than the light's average spike.

## The configurations

Model result, MBON05's physiology as acute forks, the feedback's move intact less cut on the
naive reads, the acquired within 15% (`data/feedback-14r-forks-moves.parquet`), and the omission
signal per fork, spikes per cell in the reward's window:

| Route | Physiology | MBON05 spikes, naive to acquired | Feedback's conductance, nS ms per cell | Dip or rise, reward's window | Per pulse under the light | Write move | Of the write | Omission signal | At x3 | At x10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| inhibitory | native | 10.17 to 9.83 | 3.51 inh | -0.031 | -0.099 | +0.00089 | 1.7% | +0.0052 | +0.0052 | +0.0026 |
| inhibitory | E_I -109.35 | 3.83 to 3.33 | 1.40 inh | -0.008 | -0.034 | +0.00035 | 0.7% | +0.0026 | +0.0026 | +0.0026 |
| inhibitory | E_I -47.74 | 12.17 to 12.17 | 4.23 inh | -0.036 | -0.116 | +0.00108 | 2.1% | +0.0078 | +0.0104 | +0.0052 |
| inhibitory | E_I -150.7 | 1.50 to 1.17 | 0.64 inh | -0.005 | -0.023 | +0.00023 | 0.4% | +0.0026 | +0.0052 | +0.0052 |
| inhibitory | Hafez 2023 | 13.17 to 12.33 | 31.9 inh | -0.203 | -0.913 | +0.00528 | 13.3% | +0.0052 | -0.0052 | -0.0104 |
| excitatory | native | 10.17 to 9.67 | 3.49 exc | +0.125 | +0.130 | -0.00121 | 2.5% | +0.0026 | -0.0260 | -0.1406 |
| excitatory | E_I -109.35 | 3.83 to 3.50 | 1.43 exc | +0.039 | +0.051 | -0.00051 | 1.0% | -0.0026 | -0.0234 | -0.0885 |
| excitatory | E_I -47.74 | 12.33 to 12.00 | 4.23 exc | +0.138 | +0.148 | -0.00148 | 3.0% | +0.0156 | +0.0234 | -0.1458 |
| excitatory | E_I -150.7 | 1.50 to 1.00 | 0.66 exc | +0.016 | +0.022 | -0.00023 | 0.5% | 0.0000 | -0.0286 | -0.1276 |
| excitatory | Hafez 2023 | 11.83 to 12.33 | 31.3 exc | +2.286 | +1.144 | -0.00802 | 16.5% | -0.0104 | -0.1641 | +0.2500 |

The feedback's sign is the route's in every configuration and state, and its size follows
MBON05's output: the pipette bracket moves MBON05's response between 1.5 and 12.3 spikes, the
feedback's conductance between 0.6 and 4.2 nS ms per cell and the write's share between 0.4%
and 3%. Hafez's 926 MOhm changes the loop's regime: MBON05's conductance on the DANs is nine
times the anatomy rule's at the same spike count, the cue alone drives the reward's DANs 2.3
spikes per cell through MBON05 on the excitatory route, 0.34 pulse units, and under the reward
MBON05 fires 23 evoked spikes against 12 under the cue alone on the same raster, which only the
DANs' dopamine can have done, the reward's potentiation of the uncued KCs' edges reaching a cell
ten times as excitable being the untested hypothesis. There the three-fold clone gives the
excitatory omission signal -0.16 spikes per cell, 1% of a cue-driven count of 17, and the
ten-fold clone writes -0.20 on a cue-only read, more than a reward, step 14's branch 2.

## The pathway at three and ten times its count

Model result, each gain clone less intact on the native configuration
(`data/feedback-14r-forks-gains.parquet`):

| Route | Gain | Cue alone, spikes per cell in the reward's window | Its dose, pulse units | Its write | Reward's teaching per pulse | Reward's write |
|---|---|---:|---:|---:|---:|---:|
| excitatory | x3 | +0.87 | +0.15 | -0.0003 | +0.22 | -0.0029 |
| excitatory | x10 | +4.73 | +0.78 | -0.0020 | +0.73 | -0.0123 |
| inhibitory | x3 | -0.03 | -0.004 | +0.0000 | -0.15 | +0.0015 |
| inhibitory | x10 | -0.06 | -0.009 | +0.0000 | -0.45 | +0.0039 |

At ten times the anatomy's synapses the excitatory route makes the cue a tenth of a teacher,
0.78 pulse units against a reward's 8.1, and the reward writes 25% more; the omission signal is
2% of that cue-driven count. The gain a prediction-error teacher needs is not a synapse count
alone: the signal scales with the depression one pairing leaves on MBON05, step 22's.

## The branch taken

Branch 2, with branch 4's sign. 108 of 113 declared rows hold, two unsupported, and the engine
control, `--blocks engine`, reproduces the native inhibitory configuration on the host at one
delay block to the printed digit, the feedback's acquired move on the omission count -0.031250
and on the write +0.000821 on both engines. The dip exists:
on the inhibitory route MBON05's feedback lowers the reward's DANs' count in the reward's window
by twelve spikes over the batch, and the route's sign holds at every stage in every
configuration. The omission signal is one or two spikes over the batch on both routes at the
native point, because the feedback's reach, 0.125 spikes per cell, times one pairing's 5% of
MBON05's response is under the read's resolution: the excitatory route's sign row misses on
three configurations by one to six spikes over the batch, and the row that asked the routes to
differ in sign at the anatomy's pathway misses, both reading one spike. Ten times the pathway
on the excitatory route shows the prediction-consistent dip and no gain shows one on the
inhibitory route, so the routes differ where a signal resolves. The fifth miss is the light's
first pulse at Hafez's resistance on the excitatory route, 17.0 against 16.2: `ns` was solved at
the native physiology, and MBON05 at 926 MOhm adds a spike through the cue. The pathway cut and
the whole-cell block disagree in sign on the excitatory route, so step 14's feedback rows read
MBON05's output onto the KCs more than its feedback. The route's sign is the conflicting
measurement, Cohn 2015 Fig 3D's excitation of the gamma-4 DANs against MaleCNS's glutamate
call, and the experiment [loop physiology](loop-physiology.md) named, MBON-gamma4 activation
with GluClalpha removed from the gamma-4 PAM cells, decides it. No learning constant moved.

What the next steps inherit: `feedback.Probe` and the forks read any MBON-to-DAN pathway from
one state at four stages on any circuit `benchmark.configured` builds. A prediction-error
teacher on gamma-4 needs the excitatory sign, a one-pairing depression of Hige's depth and a
pathway several times the anatomy's count or MBON05 at Hafez's excitability; step 21's array
carries its MBON-to-DAN gains as declared sensitivities beside the anatomy.

## Limits

- The forks are acute at a frozen operating point: the rest, the level and `ns` were solved on
  the intact circuit, and a chronic block or gain would move them.
- One state per fork, six individuals, one raster: the paired design leaves the flipped-spike
  divergence between clones, one spike over the batch, 0.0026 spikes per cell.
- Every number is the bounded circuit's; the whole brain does not preserve its baselines.
- The gain clones are sensitivities fitted to nothing; a synapse at ten times its count is an
  assumption about a gain no recording identifies.

## Traps

- A host launch longer than the delay block delivers its first steps with the launch's starting
  efficacy; `learning.FINE_MS` is the block and the launch blocks' reference the host at one.
- The trial CV is a variability between individuals and bounds no comparison of one individual
  with itself on one raster: one bound, `teaching.CONVERGE`, reads every launch quantity.
- A release block removes every output a cell has, so step 14's blocked forks read the KCs'
  disinhibition more than the feedback; `Connectome.cut` zeroes one pathway.
- A test's default head ends before the reward's window, so a conductance integral over it is
  truncated unless `Runner.head` covers it; two reads share a raster only with equal heads.
- `ge` is a `DataFrame` method, so a conductance column is read with brackets.

## Sources

Cohn 2015 Fig 3D and the sign test through [loop physiology](loop-physiology.md); Hige 2015
S2D's 16.2 spikes per pulse and the pipette bracket through [the teacher](teacher.md) and
[operating points](../mushroom-body/operating-points.md); Hige 2015's 80 to 90% through
[the benchmark](benchmark.md); Hafez 2023's resistance through `lif.R_IN`; MBON05's synapses
from MaleCNS v1.0 through `kenyon.mushroom_body`'s graph.
