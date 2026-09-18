# Learning circuit baseline, before any rule

The frozen gamma-4 circuit, its measured dynamic range, and the limits the measurements
expose. Evidence: `data/conditioning-step1.log`, `python -m learn2fly.learning.conditioning`, six seeds, 69 s,
no run censored. [Learning experiments](experiments.md) holds the experiment contract.
[Mushroom-body circuit](../mushroom-body/circuit.md) holds the compartment method.

## The frozen configuration

`conditioning.FROZEN` is the protocol dictionary, and every run in the log prints its
identity beside it. The frozen row is revision `e62e7fb+dirty`, code `4a0fc893834a3ea2`,
graph `27e368cac915e7ba`, rules `be682e39761d9f37`. Step 2 reproduced the graph and rule
hashes at `ca8b7e2` before its rule entered (`data/conditioning-step2-entry.log`, line for
line the step-1 log outside the identity lines); the rule's record is the
[timing rule](timing-rule.md). The graph is `kenyon.mushroom_body`, 16,157 cells. The parameters are
`reflexes.PARAMS`, gain 0.0565, with nothing refitted for this circuit. The code hash
digests the bytes of every source file, so a comment changes it; only the graph and rule
hashes carry scientific meaning.

| Field | Value |
|---|---|
| Cue | The first 5% of the right gamma Kenyon cells in `PATTERN_SEED` order, 38 cells, commanded at 20 Hz for 1,000 ms |
| Reinforcement | PAM08 and PAM07, the 31 cells with more synapses onto the pattern side, one commanded spike per 1 ms pulse, four pulses at 2 Hz from 200 ms after cue onset |
| Readout | Excitatory charge over 0 to 1,400 ms from cue onset at a -60 mV hold, primary; spikes, mixed clamp charge, peak current, mean inhibitory conductance and peak voltage beside it |
| Trials | Five cue-only trials 25 s apart, then a snapshot and two branches |
| Arms | Paired puts the pulses 200 ms after cue onset, unpaired 10 s after cue offset |
| Replicates | Six seeds in lockstep |

Hige 2015's aversive gamma-1pedc protocol supplies the timings: a 1 s odour, four 1 ms
pulses at 2 Hz from 0.2 s after odour onset, backward pairing starting the odour 0.5 s
after the last pulse, pre-pairing trials 25 s apart and typically five of them, and spikes
and excitatory charge read over 0 to 1.4 s from odour onset with the spontaneous rate
subtracted at a -70 or -60 mV clamp. `conditioning.py`'s constants are those numbers.

The appetitive gamma-4 run here is a new prediction, not a replication. The reinforcement
is the appetitive PAM dopaminergic cells, which satisfies the project's welfare policy, and
the log records every pulse.

Each trial runs as two experiences on one session: a probed head that holds the cue and the
read window, then the rest of the 25 s interval unprobed, which is where the unpaired arm's
pulses land. The split cuts the probe traffic sevenfold and changes no readout, because the
window sits entirely inside the head.

## The circuit by synaptic partner

The soma side does not name the dendrite. The MBON05 whose soma sits on the right receives
no synapse from the right gamma Kenyon cells, and the cell that receives all 16,448 of them
has its soma on the left. Every selection below is by synaptic partner.

| Cells | Selected | Synapses from the pattern side | The other cell |
|---|---|---:|---:|
| MBON05, glutamate, R 0.21 GOhm | cell 14675, soma L | 16,448 | 0 |
| MBON21, acetylcholine, R 0.66 GOhm | cell 15091, soma R | 4,328 | 24 |
| MBON29, acetylcholine, R 0.92 GOhm | cell 15115, soma R | 1,833 | 501 |
| PAM08 and PAM07 | 25 and 6 cells, all soma R | | |

MBON05 and MBON21 give a clean untrained-hemisphere control. MBON29 does not: its control
cell receives 501 synapses from the pattern side against 1,941 from the other hemisphere's
gamma Kenyon cells, so its two cells are not independent hemispheres.

Selection by partner keeps 31 of the 32 gamma-4 dopaminergic cells with a right soma. The
one it drops is a PAM07 that puts 146 synapses on the right gamma Kenyon cells against 159
on the left.

The plastic set is 5,662 Kenyon-cell-to-output edges carrying 49,708 synapses. The graph's
weight equals the synapse count on every edge, so the feather and the graph agree.

## The two reinforcement modalities

Commanded pulses put exactly one spike in each of the 31 cells at each of the four
commanded steps, and no other spike in the read window. The optical arm needs 4 nS to fire
every cell once per 1 ms pulse. At 2 nS about half the cells fire, at 1 nS none, and no
level fires a cell twice, because the 2.2 ms refractory period outlasts the pulse.

| Modality | Spikes per cell per pulse, 1 to 4 | Other spikes in the window |
|---|---|---:|
| Commanded | 1.00, 1.00, 1.00, 1.00 | 0 |
| Optical, 1 nS | 0, 0, 0, 0 | 0 |
| Optical, 2 nS | 0.50, 0.51, 0.45, 0.45 | 0 |
| Optical, 4, 8 and 16 nS | 1.00, 1.00, 1.00, 1.00 | 0 |

The forward train ends 1,701 ms after cue onset, past the 1,400 ms read window, as Hige's
does. A run shorter than the train drops the fourth pulse silently, which
`conditioning.duration` now prevents.

## Dynamic range: charge, not spikes

Seed mean and standard deviation of the output cells over six seeds. The pattern fraction
is of the 764 right gamma Kenyon cells.

| Pattern | MBON05 charge, pC | MBON21 | MBON29 | MBON05 peak, pA | Spikes |
|---|---:|---:|---:|---:|---|
| 2% at 20 Hz | 12.4 +- 1.0 | 2.7 | 0.8 | 74 | none |
| 5% at 20 Hz | 29.4 +- 1.4 | 7.1 | 3.5 | 91 | none |
| 5% at 100 Hz | 147.4 +- 1.4 | 35.9 | 17.7 | 261 | none |
| 10% at 100 Hz | 282.7 +- 2.9 | 67.4 | 31.6 | 408 | MBON21 1.2 |
| 20% at 100 Hz | 577.9 +- 5.8 | 123.1 | 60.4 | 760 | MBON21 65.8, MBON29 31.5 |

Charge is linear in the drive and reproducible: the trial coefficient of variation of the
seed mean is 0.011 and the per-seed one 0.037 at the frozen pattern. The raster delivers
the commanded rate, 19.9 Hz per cell at the frozen 20 Hz. No pattern makes MBON05 spike, so
the spike readout is unavailable and charge is the frozen primary. The Kenyon-cell-to-MBON
transmission strength is an open issue, and the named search is for a recorded unitary or
miniature Kenyon-cell-to-MBON excitatory current.

Per Kenyon-cell spike onto the MBON05 dendrite the model puts about 23 synapses of
0.00565 nS. MBON21 reads 4.1 times less charge than MBON05 at the same pattern and MBON29
8.4 times less, close to the 3.8 and 9.0 that the pattern's 16,448, 4,328, and 1,833
synapses give.

## The APL shunt is what keeps MBON05 silent

At 20% of the Kenyon cells at 100 Hz the reference APL puts a mean 26.6 nS of inhibition on
MBON05, against a mean 6.9 nS of excitation over the same window, 12.7 nS at its peak, on a
0.21 GOhm cell. The cell peaks at -38.5 mV against its -32 mV threshold and never fires.
Silencing APL drops the inhibition to 0.4 nS and the cell fires 100.8 spikes. The 15 MOhm
loading-matched whole cell sits between, at 10.2 nS and 1.0 spike.

| Pattern | Arm | MBON05 spikes | Charge, pC | Peak, mV | Mean inhibition, nS |
|---|---|---:|---:|---:|---:|
| 5% at 20 Hz | reference | 0 | 29.4 | -52.2 | 6.2 |
| 5% at 20 Hz | silenced | 0 | 29.4 | -44.5 | 0.0 |
| 5% at 20 Hz | 15 MOhm | 0 | 29.4 | -47.3 | 0.9 |
| 20% at 100 Hz | reference | 0 | 577.9 | -38.5 | 26.6 |
| 20% at 100 Hz | silenced | 100.8 | 449.0 | -31.8 | 0.4 |
| 20% at 100 Hz | 15 MOhm | 1.0 | 576.7 | -31.9 | 10.2 |

MBON21 and MBON29 receive almost no APL inhibition, 0.64 and 0.26 nS at the same pattern,
and fire in every arm. The APL shunt is specific to MBON05 among the three outputs.

Charge does not move with the APL at the frozen pattern, within 0.12%, for two reasons. The
readout holds at the model's inhibitory reversal, which nulls the GABA term, and the
pattern cells are commanded terminals, whose rate no inhibition can change. At 20% and
100 Hz charge falls 22% when APL is silenced, through the other Kenyon cells that APL also
suppresses. Under a commanded cue the APL arms cannot test inhibition of the cue itself.
An odour-driven cue is required for that.

## Efficacy through the routes

Uniform Kenyon-cell-to-output transmission set through `lif.ROUTES`, one launch per level,
with the anatomical weights untouched. Charge is proportional to the level, and the 0.2
level is separated from 1.0 far beyond the trial spread.

| Level | MBON05 charge, pC | MBON21 | MBON29 |
|---|---:|---:|---:|
| 1.0 | 29.39 +- 1.42 | 7.13 | 3.50 |
| 0.5 | 14.69 +- 0.71 | 3.57 | 1.75 |
| 0.2 | 5.88 +- 0.28 | 1.43 | 0.70 |
| 0.1 | 2.94 +- 0.14 | 0.71 | 0.35 |

The step's plan reads Hige 2015's baseline as EPSCs sustained above 200 pA and predicts the
model reaching that peak near 20% of the Kenyon cells at 50 Hz or 10% at 100 Hz. The model
reaches it at 10% and 50 Hz or 5% and 100 Hz, one grid step more sensitive. The 200 pA is
the plan's reading of the paper, not a number this project digitized, and nothing here
depends on it.

Step 8 quotes the sentence: Hige 2015 reports odour-evoked EPSCs that "typically exceeded
200 pA in amplitude and were sustained throughout the duration of the odor pulse", in vivo at a
-70 or -60 mV hold on MBON-gamma1pedc, a different cell from MBON05. Step 8 also pins the level
itself against the only recorded KC-to-MBON unitary, which is a locust one, and reports the two
sources pulling opposite ways on this level: [teaching loop](teaching-loop.md).

The readout resolves an 80% loss at 16.5 standard deviations of the efficacy-1 seed spread.
The row stands in for step 2's depression endpoint.

## The protocol and its controls

Five cue-only trials show no trend, a slope of -0.000 of the mean per trial. Paired and
unpaired give identical spikes and charge at efficacy 1, because dopamine events reach the
pooled modulatory state alone and the two arms branch from one snapshot with the same
Kenyon-cell raster. The untrained hemisphere fires no spike and reads at most 1.01 pC. No
run censored.

The reinforcement cells fire no spike of their own at the frozen pattern. They do at larger
ones: 10.2 spikes in the window at 5% and 100 Hz, 282 at 10% and 100 Hz, and 1,472 at 20%
and 100 Hz. The Kenyon-cell pattern drives its own reinforcement cells, which step 2's rule
must contend with, and which steps 8 and 14 need.

## Limitations

- No pattern gives MBON05 a spike range, so the primary readout is charge. Step 2 transfers
  Hige's relative reductions, not absolute currents.
- The compartment rule misses its own bar. 87.5% of MBON05's gamma-lobe Kenyon-cell
  synapses land in gamma4 against the 95% committed before the run. The gamma-lobe set is
  the fallback plastic set, and both counts are columns of `conditioning.Circuit.plastic`.
- MBON and PAM operating points are the `Params` defaults: rest -52 mV, threshold 20 mV
  above it, 20 ms. No dopamine effect on membrane or excitability is modeled, and no tonic
  dopaminergic rate is pinned.
- The Kenyon-cell cue is commanded on terminals, so no feedback reaches the cue. The APL
  and representation questions need an odour-driven cue.
- MBON29's two cells share input across hemispheres, so its untrained-side control is weak.
