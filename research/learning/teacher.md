# The teacher, step 14: a light on the DAN membranes against the commanded burst

Roadmap step 14's record. Every number is a model result from
`python -m learn2fly.learning.teacher` at six individuals for the census, the calibration, the
launches and the reads, and twelve for the stream, unless labelled. Evidence: `data/teacher-14.log`,
every block at one code, 3,636 s, exit 1, 190 of 251 declared bounds with 11 unsupported, the
misses 19A's own per arm and one context row since split per route; the diagnostics rerun at the
final code, `data/teacher-14-diagnose.log`, 4 of 4; the tables `data/teacher-14-*.parquet`, the
solved light `data/teacher-14-ns.json`, the smoke `data/teacher-14-smoke.log`, the suite
`data/tests-14.log`, the scorecard `data/physiology-14.log`; bundle `teacher-14`. Plan:
[2026-09-19-teacher](../../docs/plans/2026-09-19-teacher.md). The preparation is
[19A's](benchmark.md) at `benchmark.REST_LEVEL` 2.002 under `learning.TONIC` at the rule's rest,
and the instrument is `benchmark.Arm.teacher` and `Arm.route`.
`learning.stimuli` forces 16 spikes per DAN per pulse over 240 ms, so the DAN's membrane never
decides a reinforcement spike. When an arm carries a light, `benchmark.Runner.cue_stimuli`
replaces the forced bursts with one conductance, `ns` per DAN type, over each pulse's 240 ms on
every cell of the outcome's types, both hemispheres, and the DAN fires by its membrane under the
light, the KC drive, MBON05's feedback and the tonic background; `Runner.dan_reads` reads the
six gamma DAN types per trial. The tonic rate stays commanded, `learning.TONIC`'s 0.888657 Hz,
since the DANs are silent at the circuit's boundary without it, and the identity line names it.
A constant conductance is a declared reduction of ChR2's kinetics.

## The anatomy: no gustatory teacher within three synapses

`--blocks census`, MaleCNS v1.0, `teacher.hops`: `loop.two_hop`'s signed input share iterated.
Each row is per target cell from the 77 labellar sugar GRNs `reflexes.SUGAR` and the 38 bitter
GRNs `reflexes.BITTER`.

| Source | Target | 1 hop | 2 hops | 3 hops | Largest two-hop intermediates |
|---|---|---:|---:|---:|---|
| sugar LB3 | PAM08 | 0 | +2.2e-6 | +4.1e-5 | GNG289 +9.5e-7, OA-VUMa2 +6.2e-7 |
| sugar LB3 | PAM07 | 0 | +6.0e-7 | +3.5e-5 | OA-VUMa2 +5.4e-7, mAL4H -2.9e-7 |
| sugar LB3 | PPL101 | 0 | +1.2e-5 | +5.2e-5 | GNG321 +1.1e-5 |
| bitter LB1 | PAM08 | 0 | -6.4e-5 | -4.1e-5 | GNG323 -6.3e-5 |
| bitter LB1 | PAM07 | 0 | -2.8e-5 | -1.7e-5 | GNG323 -2.9e-5 |
| bitter LB1 | PPL101 | 0 | +4.2e-5 | +2.6e-4 | untyped +3.4e-5, GNG321 +7.8e-6 |

The largest gustatory share onto a teacher DAN within three synapses is 2.6e-4, bitter onto
PPL101, against the declared 1%, and Shiu 2022's second-order taste neurons, found by name in
the graph's `synonyms`, give the same picture in the log's relay rows. PAM07's direct input is
KCg-m 0.61, KCg-d 0.09, MBON05 -0.026 and PPL101 +0.017, and PPL101's is 0.60 from Kenyon cells.
The learning circuit holds the source of every input synapse of the three types and no GRN or
relay cell. The whole brain live under the sugar and the bitter GRNs at 100 Hz for 600 ms
evokes 0.000 spikes per PAM07, PAM08 or PPL101 cell, the model-level exclusion beside the
anatomy. **The gustatory teacher is unsupported.** The missing operation is a route of four or
more synapses, or OA-VUMa2's octopamine on an OAMB operation the model lacks. The light on the
DAN membrane, the modality Hige, Aso and Cohn used, is the declared entry.

## The calibration

`--blocks calibrate`: per route and DAN type, the light whose first pulse delivers Hige S2D's
16.2 spikes per cell within `learning.DELIVERED` 0.5, by 24 halvings of 0 to 16 nS on one keyed
raster. It runs on the frozen twin at the rest after the run-in, under the pairing's own cue, A
for the reward and B for the punishment, six individuals.

| Route | Type | Cells | ns | Pulse 1 | Pulse 2 | Pulse 3 | Pulse 4 | Cue alone, pulse 1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| inhibitory | PAM08 | 50 | 0.2423 | 16.200 | 15.743 | 15.763 | 15.700 | 0.187 |
| inhibitory | PAM07 | 14 | 0.2826 | 16.202 | 16.250 | 16.274 | 16.190 | 0.155 |
| inhibitory | PPL101 | 2 | 4.900 | 16.167 | 15.500 | 15.500 | 15.500 | 0.333 |
| excitatory | PAM08 | 50 | 0.2420 | 16.200 | 15.737 | 15.757 | 15.680 | 0.187 |
| excitatory | PAM07 | 14 | 0.2794 | 16.202 | 15.964 | 15.964 | 15.952 | 0.155 |
| excitatory | PPL101 | 2 | 4.900 | 16.167 | 15.500 | 15.500 | 15.500 | 0.333 |

Every type reaches the count, so branch 5 is not taken, and none solves to 0: the naive cue
alone drives a gamma-4 DAN to 0.19 spikes per burst window on either route, the tonic rate's
own 0.21, since MBON05 fires about 4 spikes per odour at the rest level and not the 100 of 13A's
level, where the excitatory route drove the set to 74.8 spikes. The two PPL101 cells take twenty
times the PAM cells' conductance, their input resistance being twenty times lower by the anatomy
rule. Hige S2A's decline across the train, 13.3, 11.2, 10.6 and 9.9, is held out: the constant
conductance holds the count flat within 0.5, and the decline needs ChR2's desensitization, an
operation the reduction lacks, so it prints unsupported. The light is counted over its own
240 ms, `benchmark.Runner.pulse_window`, where the forced burst is counted over its 230 ms.

## The launches under the light

`--blocks launch`, 19A's launch block with the light on each route: A's first pairing and test
from one state at 2 ms and 10 ms on the host and on the stream's own kernel path. A's cued mean
log strength differs by 3.5e-5 at 10 ms and 2.6e-9 on the stream path from the 2 ms arm on the
inhibitory route, and by 3.5e-5 and 1.2e-14 on the excitatory, within `teaching.CONVERGE` 1e-3.
The teaching signal, 15.919 and 15.870 spikes per cell per pulse, and the gamma-4 dose, 7.957
and 7.933 pulse units, are equal to the digit across the three launches, MBON05 fires 4.17
spikes on each, and its charge, 96.2 to 96.4 pC, sits within the trial CV 0.034. 13A's one
flipped DAN spike on the device block at its level does not recur at the rest level, so the
stream runs on the kernel. The loop's own gate, `python -m learn2fly.learning.teaching --blocks
launch`, does not change.

## The reads before and after A's reward

`--blocks responses`, six individuals from one naive state on keyed rasters: A naive, the lure
naive, A's reward, the lure after A, A acquired, A's reward again, and A acquired read again from
the same state under the context odour. Each route runs the clamp, the light, the light with
MBON05 release-blocked, with all three outputs blocked as the drift control, and with MBON05 at
Hafez's 926 MOhm. A's reward is the only pairing, under the welfare policy.

The DAN reads on the reward's types, spikes per cell, the light with nothing silenced:

| Route | Read | PAM08 per pulse | PAM07 per pulse | PAM08, cue window | PAM07, cue window |
|---|---|---:|---:|---:|---:|
| inhibitory | A reward | 15.827 | 16.199 | 45.5 | 46.5 |
| inhibitory | A reward again | 15.830 | 16.235 | 45.5 | 46.7 |
| inhibitory | A naive and A acquired, the cue alone | | | 1.190 | 1.155 |
| excitatory | A reward | 15.821 | 16.018 | 45.5 | 46.3 |
| excitatory | A reward again | 15.815 | 15.973 | 45.5 | 46.2 |
| excitatory | A naive, then A acquired, the cue alone | | | 1.217, 1.210 | 1.345, 1.298 |

MBON05's feedback is read against the MBON05-blocked fork, whose reads equal the all-blocked
fork's to the digit, so MBON21 and MBON29 move nothing, as 13A found. On the inhibitory route
MBON05 costs PAM07 0.048 spikes per cell per pulse on the naive pairing and 0.012 after
acquisition, so the reward's response moves +0.036 through feedback across A's acquisition, the
direction 13A read at the 2 nS probe. On the excitatory route MBON05 adds 0.057 before and
0.012 after, so the response moves -0.045, the prediction-consistent direction, and the trained
cue alone drives PAM07 0.048 spikes lower than the naive cue. PAM08 moves 0.003 and 0.006, and
on the inhibitory route the trained cue's DAN reads equal the naive cue's to the digit, since
MBON05's 4 spikes per odour at the rest level move no DAN spike in a cue window. **No omission
signal.** The trained cue alone reads 1.513 and 1.405 spikes per cell in the reward's window on
PAM08 and PAM07, the naive cue's numbers, on both routes and every fork at the anatomy rule; at
Hafez's resistance on the excitatory route it falls 0.036 on PAM07, the one dip. PAM01's
omission response is 0.000 on both routes, Felsenberg's gamma-5 read, unsupported since the
readout has no gamma-5 output, step 18's. Under the context odour the inhibitory route's DAN
pattern is the pattern without it, per cell; on the excitatory route the odour lowers PAM07's
cue read by 0.083 through its own drive of MBON05.

Every read's write, the mean log change of A's cued gamma-4 strength onto MBON05 over the read,
and the gamma-4 dose it injected in pulse units on a typical KC row:

| Route, teacher, fork | A naive | A reward | lure after A | A acquired | A reward again | Dose, a pairing |
|---|---:|---:|---:|---:|---:|---:|
| inhibitory, clamp | +0.00010 | -0.10978 | +0.00068 | +0.00077 | -0.10535 | 8.199 |
| inhibitory, light | +0.00010 | -0.10793 | +0.00066 | +0.00075 | -0.10408 | 8.072 |
| inhibitory, light, MBON05 blocked | +0.00010 | -0.10845 | +0.00066 | +0.00075 | -0.10395 | 8.079 |
| inhibitory, light, Hafez | +0.00010 | -0.10377 | +0.00063 | +0.00072 | -0.10111 | 7.995 |
| excitatory, clamp | +0.00010 | -0.10982 | +0.00069 | +0.00077 | -0.10538 | 8.204 |
| excitatory, light | +0.00010 | -0.10774 | +0.00067 | +0.00076 | -0.10342 | 8.055 |
| excitatory, light, MBON05 blocked | +0.00010 | -0.10757 | +0.00066 | +0.00075 | -0.10309 | 8.042 |
| excitatory, light, Hafez | +0.00005 | -0.11005 | +0.00070 | +0.00078 | -0.10447 | 8.173 |

A cue-only read injects 0.21 pulse units from the tonic rate, and gamma-1 and pedc take 0.23 on
any read, so MBON11's write is the tonic relaxation, +0.0007. **The three declared signs hold on
both routes under the light, and hold under the clamp with the same numbers.** The second pairing
writes 3.6% less than the first because it starts from the depressed strength, 2.84 against
3.19, the bounded update's own state dependence, since the clamp's dopamine is identical on both.
Those two strengths are unweighted means over every cued edge, and 7.4% of the edges carry no
gamma-4 synapse and sit at `W_START`, so both read low. The synapse-weighted writes above do not,
and the writes table's `g4 before` column now reads `benchmark.written`'s weighted strength.
An omission read moves A's cued strength +0.00075 toward the rest, the read's own 1.2%
contraction that [retention](retention.md) measured, and the lure's read writes 0.00066. Through
feedback the second pairing's write changes by 0.1% and 0.3%. At Hafez's resistance the naive
pairing writes 4.3% less on the inhibitory route and 2.3% more on the excitatory than with
MBON05 blocked.

## The stream, eight arms

`--blocks stream`, twelve individuals and their frozen twins per arm on 19A's schedule with its
probes, 3,271 s on the kernel. The clamped inhibitory arm reproduces 19A's bundled stream on
every metric with a largest gap of 0, and its sixty per-test lines equal the kernel rerun's
(`data/benchmark-19a-inbox.log`), the engine check. The clamped excitatory arm's lines equal
them too: under the clamp the route reaches no spike at the readout.

| Metric | clamp | light, inhibitory | light, excitatory | light, M2-both | light, bracket, inhibitory | light, bracket, excitatory | 19A's bound |
|---|---:|---:|---:|---:|---:|---:|---|
| acquisition, A's Delta d | 0.608 | 0.615 | 0.615 | 0.673 | 0.543 | 0.557 | above 0: every arm holds |
| discrimination | 0.099 | 0.085 | 0.085 | 0.128 | 0.008 | -0.013 | above 0: miss |
| lure, of A | 0.837 | 0.861 | 0.861 | 0.810 | 0.985 | 1.024 | at most 0.5: miss |
| outcome, B | -0.633 | -0.654 | -0.654 | -0.653 | -0.211 | -0.191 | below 0: holds |
| sparing | 0.082 | 0.012 | 0.012 | -0.022 | 0.382 | 0.495 | at least 0.8: miss |
| reversed within 4 | 0.333 | 0.333 | 0.333 | 0.250 | 1.000 | 1.000 | at least 0.5: the bracket holds |
| return | 0.711 | 0.622 | 0.622 | 0.473 | 1.171 | 1.215 | at least 0.5: holds |
| extinction | 0.116 | 0.019 | 0.056 | -0.245 | 0.048 | 0.042 | at least 0.2: miss |
| novel lures at 16 | 0.544 | 0.433 | 0.433 | 0.511 | 0.675 | 0.687 | at most 0.5: the light holds |

The light delivers 15.8 spikes per cell per pulse over the stream against the clamp's 16.2,
within `learning.DELIVERED` on every arm; every twin's strengths never move, no run censors,
and every strength stays finite in the bounds. The light reproduces the clamp within a spike
per read: A's acquisition 0.615 against 0.608, and sparing 0.012 against 0.082 and extinction
0.019 against 0.116 inside the 0.15 SD a single read moves ([the benchmark](benchmark.md)).
**No autonomous arm improves extinction or sparing over its clamp**, so branch 4 is not taken.
M2-both under the light keeps 9R's shape under the clamp, discrimination 0.128 against 0.184
and novel lures 0.511 against 0.439, and the protection turns extinction into a rise. At 13A's
level the bracket reverses B in every individual, keeps 0.38 to 0.50 of A after B, and reads
the lure as A.

Live minus twin, the learning-dependent change of the teacher: on the six arms at the rest and
9R's levels PAM07 moves by 0.04 spikes per cell in a cue window and 0.01 per pulse in an
episode, PAM08 by 0.01, and the other four types by 0. The omission read, the trained cue alone
in the reward's window, moves 0 on every test of those six arms. On the excitatory bracket arm
PAM07 fires 0.155 spikes per cell fewer than its twin under the trained cue alone at A
acquired, and 0.34 to 0.74 fewer under B's cue across B's four rewards, with the reward's
response 0.09 to 0.18 per pulse below the naive teacher's: the first and only arm with an
omission signal, at the level where the lure is A. Every arm's budgets are its induction
model's, 113,856 allocated states, 8,620 drivers and 2,930,692 bytes for the rule, 213,918
states and 3,998,020 bytes for M2-both, the teacher adding none; the walls are in
[benchmarks](../../benchmarks.md). The aversive stimulation is B's one punishment episode per
individual and twin, 192 episodes over the eight arms, on the two PPL101 cells, logged.

## The four diagnostics

`--blocks diagnose`, each its own table, and the move each makes in A's reward write on its
cued gamma-4 strength at the same route. The four moves are four quantities, so the table ranks
nothing ([review at 805d24d](../validation/research-review-2026-09-19.md)):

| Diagnostic | Intervention | Move of the reward's write, inhibitory | excitatory | What the table shows |
|---|---|---:|---:|---|
| output calibration | MBON05 at Hafez's 926 MOhm against the anatomy rule | +0.00416 | -0.00230 | feedback ten times stronger: the naive pairing writes 4% less on the inhibitory route and 2% more on the excitatory; the bracket arms at 13A's level reverse B and read the lure as A |
| context representation | A read under the reduced context odour against none | +0.00299 | +0.00298 | the odour's own drive of MBON05 and more KC spikes, 0.0037 against a plain read's 0.0008; the inhibitory route's DAN pattern is identical per cell, the excitatory route's moves 0.08 spikes on PAM07 through MBON05 |
| feedback | MBON05 release-blocked against none | -0.00052 | +0.00018 | 0.5% and 0.2% of the write; the light against the clamp differs by a spike per read |
| induction selectivity | M2-both against the rule under the light | -0.00004 | -0.00002 | the called cells' write is matched by 9R's scalar; the weak responders write 0.081 of it under M2-both against 0.058 under the rule, and the lure reads 0.810 against 0.861 |

Output calibration's move is the largest in magnitude, 4% of the write, as large as the rule's
own state dependence, 3.6%. Feedback is a rewarded write with MBON05 blocked, induction a
called-cell write 9R matched by construction, context a cue-only read, and output calibration a
rewarded write at another resistance, so the size of one says nothing about which mechanism is
missing. The context pathway is a named absence, step 16's: the inhibitory route's DAN
pattern under the context odour is the pattern without it, to the cell.

## The branch taken

Branch 3. **Neither route reduces the reward's write after acquisition beyond the rule's own
state dependence.** Through MBON05's feedback the excitatory route lowers the reward's DAN
response by 0.045 spikes per cell per pulse across acquisition, the prediction-consistent sign,
and the inhibitory route raises it by 0.036, 13A's backwards loop; both move the next write by
under 0.3%, and no omission signal exists at the rest level on either route. Feedback is not
the mechanism of prediction on this circuit at this operating point, under a forced tonic
raster that cannot dip. Of the four sensitivities the output's calibration moves the write most,
a size that ranks no mechanism: MBON05's resistance and level set how much of it reaches the
DANs, and at 13A's level on the excitatory route the omission signal appears with the lure
reading as A. Branch 2's cue-only write is not paid at the rest level, branch 1's sign shows in
the DAN count and not in the write, and branch 5 is not taken.

## The scorecard

`python -m learn2fly.validation.physiology` at six seeds, `data/physiology-14.log`, 351 s: 17
gate failures, held-out 0.522, GF R2 0.52, LC4 decay 10 ms, propagation 0.723, Spearman 0.529,
13A's row to the digit. The teacher applies by context, so `lif` does not change.

## Limits

- The tonic rate is commanded, and a change re-solves the rest and `REST_LEVEL`. The light is
  a constant conductance, so the train's decline is not reproduced and the count after the
  first pulse is 15.5 to 16.3. The gustatory afferent is unsupported.
- A read moves a spike per test, and the light against the clamp sits inside that.

## Traps

- Shiu 2022's second-order taste neurons are named in the graph's `synonyms` column and not
  its `type` column, so `Connectome.select` finds none; `teacher.cells_of` reads the synonyms.
- A 240 ms light counted over the burst's 230 ms window loses its last spikes, so the count
  window follows the teacher, `benchmark.Runner.pulse_window`.
- A sign the rule's state dependence produces cannot score feedback: the second pairing writes
  3.6% less from the depressed strength under the clamp, whose dopamine is identical.
- `benchmark.network` prints each arm's delivered table and returns the learned frame, which
  `benchmark.delivered` cannot read; the two-individual smoke found it after eight arms.
- A `driven` tonic spike is inserted whatever the membrane does, so no DAN dips below its
  commanded rate and an absent omission signal under it is unsupported. Step 20 replaces the
  raster with membrane-generated activity, and 14R reads the feedback on it.
- The MBON05-blocked forks silenced every MBON05 output, its 2,649 synapses onto KCg-m among
  them, so their feedback reading carries the KCs' disinhibition; 14R cuts the DAN pathway alone.
- The plan bound the launch block's four quantities at `teaching.CONVERGE` 1e-3. The code's
  charge row reads the trial CV, 0.034, under which the 10 ms arm's 0.0019 passed. The stream
  path's 0.000255 meets the plan's bound. 14R reads every launch quantity at one bound against
  the host at one delay block ([feedback](feedback.md)).

## Sources

Hige 2015 S2A and S2D through `build_hige.py`, Cohn 2015 Fig 3D through
[loop physiology](loop-physiology.md), Shiu 2022's relays through `reflexes.SECOND_ORDER`, Hafez
2023's MBON resistance through `lif.R_IN`. Felsenberg 2018 and Yang 2026 are the unsupported reads.
