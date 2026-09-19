# The old/new/lure baseline, step 19A

Roadmap step 19A's record. Every number is a model result from
`python -m learn2fly.learning.benchmark` at 12 individuals unless labelled. Evidence:
`data/benchmark-19a.log`, 5,312 s, exit 1, 88 of 121 declared bounds with 5 unsupported, code
`e270eba03ec95104`; its tables `data/benchmark-19a-*.parquet`; the code table
`data/benchmark-19a-codes.log` at the final code `357f065e7c5a166c`; the aborted first attempt
`data/benchmark-19a-attempt1.log`; the suite `data/tests-19a.log`; bundle `benchmark-19a`. The two
codes differ in the code table and three comments, which enter no stream number.
Plan: [2026-09-18-benchmark](../../docs/plans/2026-09-18-benchmark.md). The preparation is
`kenyon.FRAME` at the 15 MOhm loading control, Turner's dilution through the dose model, and
`learning.TONIC` from a 120 s run-in with the rule at its measured rest, w* 3.2677. Reinforcement
is commanded, the labelled diagnostic stage.

## The verdict

**The frozen rule acquires in one episode and discriminates nothing it was not given apart.** A's
learned index after one reward episode is 0.608 calibrated SDs, interval 0.410 to 0.856, and every
individual is positive; the choice probability rises from its twin's 0.441 to 0.644. The similar
lure reads 0.837 of A, and A less the lure is 0.099, interval -0.142 to 0.354. One punishment
episode turns B aversive, -0.633.

**Five failure modes, each localized.**

- **The lure is the code's.** Of the lure's MBON05 synapses 0.825 come from cells A also
  recruits, and of its MBON11 synapses 0.858. Every learner on this code reads it at 0.84 to 0.96
  of A.
- **A different outcome cancels A through the other output.** Of B's MBON11 synapses 0.614 come
  from cells A also recruits, so B's punishment lowers A's MBON11 drive by 5.3 evoked spikes. A's
  own MBON05 depression survives, 4.8 against the twin's 6.3, and the readout's balance hides it:
  A keeps 0.082.
- **Reward does not reverse punishment at the calibrated level.** B drives MBON05 at 3.5 evoked
  spikes, so four reward episodes move it one spike against an 8.5-spike MBON11 depression. Four
  of 12 individuals turn B positive. At 13A's level, where B drives MBON05 at 25, all 12 do.
- **No extinction.** Six cue-alone exposures lower A by 0.116, an interval spanning zero. Under
  commanded reinforcement a read's own write is the only extinction, and no omission signal exists.
- **Approach builds under load.** After 16 rewarded odours the three novel lures read 0.544 of the
  load cues' acquisition, and an odour's approach grows with its own MBON05 drive.

**A working output at the declared level.** MBON05 and MBON11 fire under 19 of the 22 stream odours
at the rest level. Three odours drive MBON05 under one evoked spike: 3-methylthio-1-propanol 0.25,
1-propanol 0.42 and ethyl propionate 0.83. The frozen level's output is bounded, at 0.66 and 1.28
evoked spikes, and its intervals span four times the candidate's.

## The level at the tonic rest

13A solved `loop.LEVEL` 6.381 with no rule, every strength at 1. Under `TONIC` every dosed strength
rests at w* 3.2677, and MBON11's efficacy factor there is 2.98. The level block reruns 13A's
development row, Fig 4H's CS+ at -60 mV with the APL weight at 0.5, on `TONIC` at the rest:

| Level | 4H CS+, dev | 4H CS- | 3D CS+ | 3D CS- |
|---|---:|---:|---:|---:|
| Hige 2015, pC | 244.8 +- 26.0 | 229.0 +- 26.0 | 248.5 +- 39.5 | 273.0 +- 45.9 |
| 13A's 6.381 at the rest | **990.3** | **631.0** | **1,056.6** | **670.4** |
| declared 2.002 | 245.5 | **156.3** | 296.3 | 187.8 |

Bold marks a miss at 2 SEM. The row solves at 2.0143, and `benchmark.REST_LEVEL` 2.002 sits 0.6%
from it. The declared level holds three of four bars. It misses 4H's MCH, as 13A did, since the
dose model keeps DoOR's merged consensus for that odour. At 13A's level on the rest, MBON05 fires 41
evoked spikes per odour on average, where 13A read 2 to 4. A pin is conditional on the efficacy it
was solved at ([TRAPS](../../TRAPS.md)).

## The readout and the twin

The fixed readout sums each type's evoked spikes over both hemispheres' cells. Aso 2014b puts
MBON-g4>g1g2 among the glutamatergic avoidance outputs and MBON-g1pedc>a/b among the GABAergic
attraction outputs, so approach is `d = -z05 + z11`. A naive cohort of separate individuals, seeds
from 1000, reads all 25 bank odours once and sets z and d's scale. At the candidate the cohort
reads 4.13 +- 2.33 spikes on MBON05 and 17.62 +- 9.20 on MBON11. Each odour's naive d is its innate
bias, from methyl salicylate's -2.00 to 2,3-butanedione's +1.79.

Every arm runs a frozen-plasticity twin: the same rule at the same rest with both gains zero, on
the same stimuli and seeds. Its strengths never move, and its rasters are the live individual's,
so Delta d = d - d(twin) isolates the learned efficacy. The twin is the second half of the live
rule's replicates, `Rule.live` False, and runs in the live individuals' session, so every launch
carries both (benchmarks.md, part B's A3). At the naive tests Delta d is 0.00 in 11 of
12 individuals and 0.09 in one, the rest's own tonic writing.

## The stream at the candidate

`benchmark.schedule`, one uninterrupted individual per seed. A is `4O:1M`, the lure `1O:4M` and B
`pentyl acetate`. Each episode is the odour with four 16-spike bursts from +200 ms, delivered at
16.20 spikes per cell per pulse on the 64 PAM08 and PAM07 cells or the 2 PPL101 cells. Every test
is one trial, a read that writes. Mean Delta d, with MBON05's and MBON11's evoked spikes against
the twin's:

| Test | Delta d | MBON05, twin | MBON11, twin |
|---|---:|---|---|
| A acquired | +0.608 | 4.67, 6.42 | 24.58, 24.42 |
| lure after A | +0.509 | 4.08, 5.58 | 20.50, 20.50 |
| B acquired | -0.633 | 2.83, 3.33 | 16.50, 25.83 |
| A after B | +0.050 | 4.83, 6.33 | 18.58, 23.92 |
| B after 4 rewards | -0.284 | 2.33, 3.33 | 17.17, 24.42 |
| A return | +0.432 | 3.50, 6.00 | 18.92, 23.75 |
| A after 6 exposures | +0.382 | 3.67, 6.17 | 18.50, 23.92 |
| A after 10 min | +0.580 | 3.58, 6.58 | 18.50, 23.58 |

The summary metrics, with 95% intervals over individuals:

| Metric | Candidate | Bound |
|---|---|---|
| Acquisition, Delta d | 0.608 [0.410, 0.856] | above 0: holds |
| Discrimination, A less the lure | 0.099 [-0.142, 0.354] | above 0: miss |
| Lure over A | 0.837 [0.53, 1.31] | at most 0.5: miss |
| Different outcome, B | -0.633 [-0.825, -0.435] | below 0: holds |
| Sparing, A after B over A | 0.082 [-0.35, 0.51] | at least 0.8: miss |
| Reversed within 4, of those that learned B | 0.333 [0.08, 0.58] | at least 0.5: miss |
| Return, A after the reversal | 0.711 [0.31, 1.32] | at least 0.5: holds |
| Extinction | 0.116 [-0.65, 0.53] | at least 0.2: miss; recovery unscored |

A's return after B's reversal is not A's memory alone. B's reward episodes depress MBON05 on the
cells B shares with A, 0.638 of B's MBON05 synapses, so A's index climbs back through B's writes.
The four axes at each A test print in the log. The stream confounds them, and 9R varies them apart.

## Probes: concentration, context, background

Snapshot branches read each association where it is expressed: A and the lure after A's
acquisition, B after B's. They are diagnostic, keyed, and never retrievals.

| Probe | A | B |
|---|---:|---:|
| At Turner's dilution, Delta d | 0.530 | -0.541 |
| The worse decade over Turner's | 0.801, +1 decade | 0.627, -1 decade |
| A context odour, gamma-valerolactone a decade below Turner's | 1.321 | 1.342 |
| The background off | 1.294 | 1.011 |

An association survives a decade either way, and a context odour does not dilute it. At 15% of KCs
recruited, the address moves little with concentration, so address shift is not this model's
failure yet. The context row is a reduced operation, a continuous PN drive. Yang's
context-dependent recovery is unsupported, since the model has no context pathway.

## Load

The 16 load odours are rewarded in `benchmark.draw`'s order and probed at loads 1, 2, 4, 8 and 16.
The first four cues at load 16 read 1.109 of their load-4 read, since later overlapping writes add
to them. The later eight cues' acquisition is 2.687 of the earlier eight's. The halves' odours set
that ratio: the later half holds geranyl acetate, methyl salicylate and linalool, the odours that
drive MBON05 hardest. The novel lures at load 16 read 0.544 of acquisition, interval 0.24 to 0.86.
Across the load-16 probe an odour's Delta d tracks its naive MBON05 drive, from ethyl propionate's
-0.17 to geranyl acetate's +1.63.

## The arms

| Arm | Acquisition | Lure | Sparing | Reversed | Extinction | Novel lures |
|---|---:|---:|---:|---:|---:|---:|
| candidate, REST_LEVEL | 0.608 | 0.837 | 0.082 | 0.333 | 0.116 | 0.544 |
| retuned slow rule, `bank.SLOW_MS` | 0.540 | 0.867 | 0.013 | 0.273 | 0.000 | 0.491 |
| variable, 0.3 decade per presentation | 0.544 | 1.026 | 0.559 | 0.083 | 0.296 | |
| frozen level, `lif.ROUTES` | 0.518 | 0.750 | 0.222 | 1.000 | 0.266 | |
| 13A's level at the rest | 0.553 | 1.031 | 0.440 | 1.000 | -0.041 | |

The slow rule, refit on Handler's pins at a 30 ms clearance constant, changes no row beyond its
interval: slower clearance is not a protective state. Per-presentation jitter keeps 0.895 of the
candidate's acquisition and turns the lure indistinguishable from A. 13A's level is the output's
bracket. There one episode moves MBON05 by 13 spikes and reward reverses B in every individual,
but a lure still reads as A. The frozen level's intervals span its own values, the bounded output.

## The comparators on the same schedule

Each learner's signal is its own approach read, normalized to A's acquisition. Shen 2023 and the
coupled store read the called codes; Springer and Nawrot 2021 read this model's PN rates per
glomerulus through their own 2,000-KC expansion.

| Learner | Lure | Outcome over A | Sparing | Reversed | Extinction | Old cues at 16 | Novel lures |
|---|---:|---:|---:|---:|---:|---:|---:|
| the rule, candidate | 0.84 | -1.04 | 0.08 | 0.33 | 0.12 | 1.11 | 0.54 |
| Shen 2023 | 0.84 | -0.47 | 0.36 | 1.00 | 0.00 | 2.13 | 1.72 |
| coupled store, 15 deep | 0.96 | -0.76 | 0.07 | 1.00 | 0.39 | 1.72 | 1.33 |
| coupled store, 1 deep | 0.96 | -0.78 | 0.03 | 1.00 | 0.61 | 1.24 | 0.99 |
| Springer and Nawrot 2021 | 0.87 | -0.48 | 0.08 | 1.00 | 0.01 | 2.10 | 0.95 |

The lure and sparing failures are shared by every learner on this code, so they are the
representation's: the similar pair's overlap, step 6's z of 0.916 against Chen's 0.52. Reversal
fails in the rule alone, and every comparator reverses at its first reward episode, since its two
outcomes act on one read with equal weight. The rule generalizes least under load, 0.54 against
0.95 to 1.72. Its bounded write saturates where a linear store only adds. Springer and Nawrot's
one-episode preference is 0.076 against their 12-trial protocol.

## The three budgets

| Learner | Allocated state | Independent state | Bytes | Wall, s |
|---|---:|---:|---:|---:|
| the rule, every network arm | 113,856 | 8,620 drivers | 2,930,692 | 1,387 candidate, 2,051 slow |
| Shen 2023 | 7,412 | 7,412 | 59,296 | under 1 |
| coupled store, allocated / independent | 111,180 / 7,412 | the same | 889,440 / 59,296 | under 1 |
| Springer and Nawrot 2021 | 4,000 | 4,000 | 32,000 | 4.9 for 12 networks |

The run is host-bound. At 12 individuals one pairing and three tests take 16.9 s: 7.3 s in the
kernel, 7.1 s in `Rule.observe` over the 22.5 s inter-trial remainders, and 2.5 s elsewhere. The
kernel's own rule takes 30.1 s for the same four trials. A snapshot probe ends at its head,
`learning.Runner.trial(whole=False)`, which cut the candidate arm from 1,849 s to 1,387 s with
every stream read unchanged ([benchmarks](../../benchmarks.md)).

## The loop at the operating point

A's first pairing and test from one state: A's cued gamma-4 mean log strength is 1.017641 at 2 ms
on the host, 1.017621 at 10 ms and 1.017665 on the stream's own device path. The gaps are 2.0e-5
and 2.5e-5, within `teaching.CONVERGE`. The episodes deliver 16.20 spikes per cell per pulse.

## The first attempt

`data/benchmark-19a-attempt1.log` placed the concentration, context and background probes after B's
punishment. There A's index had already fallen to 0.05, so each A ratio divided by nearly zero. The
run was stopped after the candidate arm. The final schedule probes A after A's acquisition and B
after B's. The probes are snapshot branches, so the stream's every test and every individual's
Delta d reproduce the attempt to the digit, and so do the load probes, which did not move. The
headline's own code table counted MBON11's 312 gamma-4 synapses where its punishment writes 33,892
in gamma-1 and pedc. The `codes` block now counts each output's own compartments over both cells,
`benchmark.WRITES`, and its log holds the table this record cites.

## Limits

- Commanded reinforcement on both hemispheres at one fixed geometry. No teacher, so no omission
  and no extinction signal. Step 14 owns the teacher.
- Aversive stimulation: B's one punishment episode per individual, four bursts on the 2 PPL101
  cells. It reached 12 live individuals and their 12 twins in each of the five arms, 120 episodes
  in all, logged under the model-welfare policy. The reversal and the load stream are appetitive.
- The readout is a declared linear balance of two outputs, calibrated per configuration. It is a
  first benchmark, not a motor reconstruction. One read per test leaves single-trial noise of
  about 0.15 SD between consecutive tests of A.
- The load-acquisition ratio reads the halves' odour drives, and 16 associations is an
  engineering scale the 25-odour bank bounds, never a fly's capacity.
- The context row is a reduced operation, and the probes are diagnostics, never retrievals.

## Open experiments

1. The lure. A code at Chen's similar-pair overlap, or a candidate that writes a subset of a cue's
   cells, is the test. 9R's selective eligibility at matched acquisition is the first candidate.
2. Cross-outcome interference. Whether a punishment's reach onto shared cells is reduced by a
   gate on weak responders or by compartment-specific induction, read on MBON11 with MBON05 apart.
3. Reversal against the output's operating point. MBON05's resistance, open in 13A, sets how many
   spikes an odour of B's code drives. Hafez 2023's 926 MOhm arm is the bracket.
4. Extinction needs an omission signal: step 14's teacher, read on this stream.

## Sources

Aso 2014b, eLife 3:e04580, the MBON valences. Springer and Nawrot 2021, eNeuro 8(3), checked on the
PDF ([published models](../methods/published-models.md)). Shen, Dasgupta and Navlakha 2023, and
Benna and Fusi 2016, through `interference.Fly` and `bank.Cascade`. Hige 2015 through
[loop physiology](loop-physiology.md).
