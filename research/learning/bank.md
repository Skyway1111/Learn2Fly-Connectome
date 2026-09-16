# The compartment bank: a fast gamma and a slow alpha store under one rule form

Roadmap step 7's third part. Every number is a model result from `python bank.py` at six seeds
unless labelled otherwise. Evidence: `data/bank-step7-entry.log` and `.parquet`,
`data/bank-step7.log`, `data/bank-step7-changes.parquet`, `data/bank-step7-reads.parquet`,
`data/bank-step7-grid.log`, `data/bank-step7-tiling.log`, the plan
[2026-09-16-bank](../../docs/plans/2026-09-16-bank.md). Identity
`code=e3423e2e9ccfc0da graph=27e368cac915e7ba`, rule `dfacca024c1686ca`, step 4's candidate b
unchanged: the [gate record](gate.md) settled the potentiation arm on the roadmap's second
branch, so the bank ran on the rule as step 4 froze it.

## The finding

**An independent bank interpolates its stores; it cannot beat the better one.** Two
compartments with their own constants, read as a sum, give a readout that is a synapse-weighted
average of the two columns. Retention is monotone in the one constant that separates them, so
the average sits between the fast column and the slow one at every read. At overlap 1/3 and
40 min the bank keeps 0.898 of A's acquisition where one compartment at the slow constants
keeps 1.024 and at the fast constants 0.868, at exactly the same state: the same circuit, the
same 104,979 states, sixteen different floats on one column.

The rule form gives the bank nothing to trade. The gains are refit on Handler's pins at each
clearance constant, so every column takes the same commanded write while slower clearance
lowers the tonic dopamine and with it the forgetting. Benna and Fusi's chain is not an average:
its variables exchange in both directions, which is the difference the hypothesis names.

## The entry condition

The roadmap's first branch, on one gamma-4 compartment at step 4's transduction:
`conditioning.FROZEN`, the measured resting strength 3.2677, a 120 s tonic run-in, five pre
reads, one forward pairing, then cue-only reads every 25 s through 40 min and single reads at
60, 90, 120 and 180 min. `data/bank-step7-entry.log`, 1,120 s, six seeds.

The cued gamma-4 strength rests at 3.2788, the pairing trial reads 1.5895 and the first post
read 1.3782, so the settled write is 1.901. Of that write, what each read leaves:

| Minutes after the pairing | 2.5 | 5 | 10 | 20 | 30 | 40 | 60 | 90 | 120 | 180 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Left, network | 0.938 | 0.867 | 0.740 | 0.535 | 0.384 | 0.266 | 0.242 | 0.210 | 0.183 | 0.136 |
| Left, one KC | 0.936 | 0.865 | 0.733 | 0.527 | 0.375 | 0.262 | 0.238 | 0.208 | 0.179 | 0.134 |
| MBON05 charge over pre | 0.577 | 0.604 | 0.666 | 0.765 | 0.808 | 0.927 | 0.898 | 0.903 | 0.892 | 0.923 |

**The entry holds at 40 min and its second half misses as declared.** One compartment keeps
0.266 of its write at 40 min, above the declared 0.25, and 0.136 at 180 min, above the declared
0.10. The decay is read-driven and not time-driven: the 25 s reads end at 40 min, and over the
next 140 min of background alone the trace loses only a further 0.13, where the rule-alone
relaxation is 288 min. A cue-only read under tonic dopamine writes about 1% of the remaining
memory back ([tonic writing](tonic-writing.md)); 96 of them erase three quarters of it.

The 90 and 120 min rows were declared against a one-KC prediction made under 25 s reads all the
way to 180 min, and they miss for that reason alone. Run on the network's own schedule the same
instrument predicts every point within 0.009 (the row above,
`C:/Users/skywa/tmp-bank/probe_schedule.py`), and its write, 1.8825, sits within 1% of the
network's 1.901. The declared bounds stand as they printed: 7 of 10, exit 1. The bank ran as
the roadmap's declared comparison either way.

## The instrument

One circuit carries both compartments, `conditioning.circuit` with two outputs, three DAN types
and two KC classes.

| Part | Measured on the graph |
|---|---|
| gamma4 | PAM08 and PAM07 onto MBON05 cell 14675, 14,996 labelled synapses on 1,146 edges, 31 tiling cells on the cued side |
| alpha1 | PAM11 onto MBON07 cell 14404, 4,429 labelled synapses on 935 edges, 8 tiling cells. Ichinose 2015's MBON-alpha1 to PAM-alpha1 loop, appetitive, so the welfare policy prefers it to alpha2sc's aversive PPL105 |
| The cue | One pattern-seed prefix per class at `learning.FRACTION` 0.05, 38 of 764 right gamma KCs and 46 of 925 right a/b KCs, delivered as one commanded 20 Hz cue over both prefixes |
| The shot | One `learning.RECORD` train on all 42 commanded DAN cells at +200 ms, so one reinforcement doses both compartments |
| The state | 3,812 plastic edges, 6,279 labelled strengths, 5,999 distinct KC-row-and-compartment drivers, 104,979 states per replicate |
| The background | `learning.TONIC` on every KC and every tiling DAN, each column started at its own closed-form resting strength scaled by 0.966039, the measured rest over the closed form at the adopted rule |

Per-compartment constants live in `plasticity.Rule.per_compartment`, a (C, 16) table the event
loop reads by column. The KC calcium trace and the ceiling stay shared, since the trace is the
cell's own and `apply` clips on one bound. A uniform table reproduces the single constants
vector bit for bit on a linear and on a transducing rule across launch splits
(`tests/test_bank.py`), and a varied rule has no device path, so every arm runs on the host.

## The declared search over the clearance constant

`python bank.py --grid`, the one-KC instrument at 31 tiling cells, the two gains refit on
Handler's two pins at each value. `data/bank-step7-grid.log`.

| `km / vmax` | eta_a | eta_e | closed-form rest | closed-form tau | one-KC rest at 16 h | one pairing's write |
|---:|---:|---:|---:|---:|---:|---:|
| 30 ms | 5.52e-5 | 0.03799 | 3.261 | 1,073 min | 2.384, not settled | 1.226 |
| 100 ms, adopted | 5.47e-5 | 0.03813 | 3.287 | 323 min | 3.086 | 1.791 |
| 300 ms | 5.40e-5 | 0.03851 | 3.332 | 108 min | 3.279 | 2.125 |
| 700 ms | 5.35e-5 | 0.03915 | 3.384 | 46 min | 3.348 | 2.362 |
| 1,899 ms, no clearance | 5.39e-5 | 0.04106 | 3.470 | 17 min | 3.452 | 2.664 |

The bank takes 100 ms for gamma4, where Handler's Fig 2E timing curve and Fig 6E's two ratios
pin it, and 30 ms for alpha1 as a **declared hypothesis**: no timing data pins an alpha1
constant, and 1,073 min of tonic relaxation is inside Berry 2012's hours and compatible with
Ichinose's 24 h alpha1 memory. Written from each column's own rest, the writes are 1.2555 for
gamma4 and 1.1358 for alpha1, a 10% difference, against a 4.5-fold difference in relaxation.

## The bank against one compartment at matched state

Learn A, learn B, then read both cues at 25 s and at 10, 20 and 40 min after B's pairing, under
`learning.TONIC`, six seeds, `data/bank-step7.log`, 2,569 s for nine arms, 40 of 43 bounds,
exit 1. Three arms, one circuit, one state: the bank, every column at the fast constants, every
column at the slow ones. Three conditions: B at the same overlap taught forward, B with no
shared cells, and B taught at the reversal's -1,200 ms, where its write potentiates the shared
cells and removes A's.

Every arm carries 104,979 states, 6,279 labelled strengths, 5,999 drivers and the same array
shapes, printed per arm. **A's retention while learning B, of its own acquisition, summed:**

| Condition | Arm | 25 s | 10 min | 20 min | 40 min |
|---|---|---:|---:|---:|---:|
| overlap 1/3, B forward | bank | 1.061 | 1.049 | 0.996 | **0.898** |
| | one fast | 1.056 | 1.035 | 0.976 | 0.868 |
| | one slow | 1.081 | 1.101 | 1.076 | **1.024** |
| overlap 0, B forward | bank | 0.931 | 0.927 | 0.890 | **0.797** |
| | one fast | 0.928 | 0.918 | 0.875 | 0.772 |
| | one slow | 0.941 | 0.964 | 0.950 | **0.894** |
| overlap 1/3, B erasing | bank | 0.735 | 0.735 | 0.712 | **0.624** |
| | one fast | 0.739 | 0.732 | 0.704 | 0.608 |
| | one slow | 0.721 | 0.744 | 0.743 | **0.685** |

**Acquisition, apart from retention**, the summed charge over pre at the read after each
pairing. A: bank 0.5620, one fast 0.5556, one slow 0.5848. B after A at overlap 1/3: 0.4999,
0.4949, 0.5182. The slow arm depresses about 6% less per pairing and retains about 14% more.
**The strengths A's pairing wrote in the cells B never drives**, which the readout cannot
separate from B's own write:

| Arm | g4 at 25 s | g4 at 40 min | a1 at 25 s | a1 at 40 min |
|---|---:|---:|---:|---:|
| bank | 0.934 | 0.784 | 0.962 | 0.909 |
| one fast | 0.934 | 0.784 | 0.937 | 0.784 |
| one slow | 0.960 | 0.909 | 0.962 | 0.909 |

A column's retention depends on its own constants and nothing else: the bank's gamma column
reproduces the fast arm's to every printed digit and its alpha column the slow arm's. The
columns do not interact, which is what makes the readout their average, 0.898 between 0.784 and
0.909 at gamma4's threefold share of the synapses.

**The bank beats one compartment at the fast constants in every condition, by 0.031, 0.025 and
0.016, and loses to one at the slow constants by 0.125, 0.097 and 0.062.** Three of the six
branch bounds hold and the discriminating three miss. The erasing condition is the one in which
A's memory is genuinely removed, 0.62 to 0.69 against 0.87 to 1.02 under forward training, and
the three arms keep their order there, so the result is not an artefact of B's valence.

Under a forward B both pairings depress, so B's write on the shared cells deepens A's readout
depression and its apparent retention rises above 1. That is generalization in the readout, not
retained information about A, which is why the `a_only` strengths and the erasing condition are
reported beside it.

## The cascade at matched state

Benna and Fusi 2016's coupled multiscale store, their equations verbatim from the preprint (arXiv:1507.07580v1, M.3): `u_i(t+1) = u_i +
n^(-2i+2) a (u_(i-1) - u_i) - n^(-2i+1) a (u_i - u_(i+1))` with `u_1(t+1) = u_1 + I(t) -
n^(-1) a (u_1 - u_2)`, `n` 2 and `a` 1/4, which is beaker areas `C_k = 2^(k-1)` and tube
conductances `g_(k,k+1) = 2^(-k-2)`; the last variable leaks by `u_(m+1) = 0`, the efficacy is
`u_1`, and one time step is one stored memory. Their stochastic discretization is not applied,
which favours the cascade. `tests/test_bank.py` checks the update against those equations and
against the beaker account, in which `sum_k C_k u_k` moves only by the input and the last leak.
At 3,525 KCs by two compartments by 14 variables it holds 98,700 states against the rule's
104,979. Two mappings of our protocol into their currency, both declared: a fresh random memory
every 25 s, their own benchmark, and our own trials, where an interval writes only the two
cue-only reads that end it, each worth 1% of a pairing. Of A's signal, the share left:

| Stream | 5 min | 10 min | 20 min | 40 min | 60 min |
|---|---:|---:|---:|---:|---:|
| Random memories, overlap 1/3 | 0.393 | 0.289 | 0.208 | 0.122 | 0.113 |
| Our reads, overlap 1/3 | 0.384 | 0.278 | 0.196 | 0.134 | 0.107 |
| Random memories, SNR | 6.16 | 6.11 | 4.61 | 2.72 | 2.96 |

Their readout is `u_1` alone, so a memory that has sunk into the slower beakers leaves the
efficacy the postsynaptic cell sees, which is the quantity our strengths report. Their
signal-to-noise ratio stays above 1 throughout, because the noise decays with the signal.

## The tiling count: the anatomy's own per-compartment difference

The fitted constants above are a hypothesis on the alpha side. One per-compartment difference
needs no fit: under step 4's cooperative read the tiling count sets a compartment's resting
point, since a spontaneous spike from one of 8 cells doses more than one of 31 and a squaring
read amplifies that. `python bank.py --tiling`, `data/bank-step7-tiling.log`, the gains refit
at each count. Candidate c is **not** the adopted rule; step 9 owns this row.

| Compartment | Tiling cells | Rest | One pairing's write | Left at 40 min | at 60 min |
|---|---:|---:|---:|---:|---:|
| gamma4 | 31 | 1.120 | 0.544 | 0.966 | 0.950 |
| alpha1 | 8 | 1.374 | 0.751 | 0.963 | 0.946 |
| gamma1pedc | 1 | 2.497 | 1.680 | 0.923 | 0.888 |

The anatomy separates the operating point and the write threefold from 31 cells to 1 and
leaves retention nearly common, 0.95, 0.95 and 0.89 at an hour. It also orders the compartments
the wrong way for a bank: fewest tiling cells writes most and forgets fastest, which matches
gamma1pedc in Aso and Rubin and Hige, and does not give alpha1 the slow store.

## What a fast compartment buys, and where the bank could still pay

The refit pins the commanded write, so the two columns acquire almost the same amount from a
dense train and the slow column is otherwise free. The cost of fast clearance appears in
sparser teaching. Each column's write from its own rest on the one-KC instrument, in the run's
own table:

| `km / vmax` | 5 pulses at 8 Hz, Handler's | 4 pulses at 2 Hz, the record's | 1 pulse, Hige's |
|---:|---:|---:|---:|
| 30 ms, the slow column | 2.411 | 1.740 | 0.154 |
| 100 ms, the fast column | 2.429 | 1.910 | 0.260 |

The slow column loses 41% of a single-pulse write and 9% of the four-pulse one, where the
dense train separates the columns by under 1%. That is step 4's trade, the gamma1pedc transfer
at 35% under 0.1 s clearance against 45% under 0.7 s ([tonic writing](tonic-writing.md)).
**A bank pays where the teaching is sparse**: the fast compartment takes a write the slow one
barely registers, and the slow one keeps it. The commanded four-pulse train is dense enough
that both columns learn it, so no row here reads that advantage. A single-pulse pairing over
the same horizon is the open experiment, step 9's dose-response on two compartments at once.

## The branch

**The roadmap's third branch: the bank does not retain A while learning B where one compartment
cannot at matched state.** Compartment diversity is not the best-supported explanation among
the tested candidates, and step 9 does not receive per-compartment constants from this record.
The cascade comparison at matched state is above and runs before 9 tests a protected state.

What could also fail a bank, in the roadmap's order, with what this record says about each.

| Candidate | What it would take | Evidence here |
|---|---|---|
| The tested constants | A family where the fast end is better early and the slow end better late | The one knob tested is monotone: the refit on Handler's pins leaves the commanded write equal and slower clearance only reduces forgetting. The trade exists in the sparse-teaching write, 0.154 against 0.260 for one pulse, and no row of this protocol reads it |
| Teaching | A pairing the fast column takes and the slow one misses | Not delivered. Commanded reinforcement is four dense bursts, which both columns take |
| Overlap | Different overlap in the two classes, so one store is spared what the other learns | Not tested. One odour identity gives both classes the same declared overlap here, which is the instrument's definition of the same KC code |
| The observation map | A readout that is not a sum, so the bank is not an average | The equal-weight sum is declared and each MBON is reported beside it. No cell reads both, and any fixed non-negative weighting is still an average |

The structural point stands under all four: independent stores summed at a readout give a
weighted average of their columns, so a bank can only beat the better single store where no
single store is better at every time.

## Limits

Weak activity in unintended cells is absent by design. The roadmap orders the bank after the
potentiation arm because a bank of stores that each mis-write weakly active cells measures the
off-target write; the arm is settled without a gate, so that write is still in the rule, and at
the sourced 0.5 Hz it outweighs the cued write 12.7 to 1
([interference](interference.md#weak-activity-in-unintended-cells)). Every row here is
therefore compartment diversity under commanded cues on a tonic background, and the bank under
weak activity is an open experiment. The summed readout is a declared observation map: no cell
reads MBON05 and MBON07 together, and each is reported beside the sum for that reason.

The alpha1 constants are a hypothesis with no timing data behind them. The rest correction
0.966039 transfers one measured relaxation to every column's closed form, since the slow
column's own relaxation is 18 h and no affordable run reaches it. The cue is one prefix per
class of the bank circuit's own permutation, not the frozen circuit's gamma prefix.

## Sources

The constraints the roadmap names, all in [mechanisms](mechanisms.md): Aso and Rubin 2016's
compartment decays and gamma1pedc's capacity, Hige 2015's 40 min in gamma1pedc, Handler 2019's
Fig S1B tens of minutes in gamma4 with Figs 2E and 6E's timing curve and two pins, Berry 2012's
hour-scale forgetting, and Ichinose 2015's MBON-alpha1 to PAM-alpha1 loop and 24 h memory.
Benna and Fusi 2016, Nature Neuroscience 19:1697, preprint
[arXiv:1507.07580](https://arxiv.org/abs/1507.07580).
[Representation](representation.md#state-sufficiency-and-molecular-abstraction) holds the
hypothesis.
