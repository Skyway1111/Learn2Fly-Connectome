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
the average sits between the fast column and the slow one at every read. A single store with
the slow column's constants retains more of A while B is learned, at exactly the same state,
because it is the same circuit with sixteen different floats.

The rule form gives the bank nothing to trade. The two gains are refit on Handler's pins at
each clearance constant, so every column acquires the same amount from the commanded pairing,
while slower clearance lowers the tonic dopamine and with it the forgetting. Within the tested
family the slow end is free: it forgets less at equal acquisition. Benna and Fusi's chain
exchanges information between its variables in both directions and does not take an average;
that is the difference the roadmap's hypothesis names, and it is the one that matters here.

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
network's 1.901. The declared bounds stand as they printed: 7 of 10, exit 1.

The bank ran as the roadmap's declared comparison either way.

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

Learn A, learn B, then read both cues at 25 s and at 5, 10, 20, 40 and 60 min after B's
pairing, under `learning.TONIC`, six seeds. Three arms, one circuit, one state: the bank, every
column at the fast constants, every column at the slow ones.

PENDING: the network table.

## What the readout can and cannot separate

Under a forward B both pairings depress, so B's write on the shared cells deepens A's readout
depression and A's apparent retention rises above its own acquisition. That is generalization
in the readout, not retained information about A. The strength table separates them: the
`a_only` group carries A's trace in cells B never drives, and the `0.33 erase` condition, where
B is taught at the reversal's -1,200 ms, is the condition in which B's write removes A's.

## The cascade at matched state

Benna and Fusi 2016's coupled multiscale store, their equations verbatim from the preprint
(arXiv:1507.07580v1, M.3): `u_i(t+1) = u_i + n^(-2i+2) a (u_(i-1) - u_i) - n^(-2i+1) a (u_i -
u_(i+1))` with `u_1(t+1) = u_1 + I(t) - n^(-1) a (u_1 - u_2)`, `n` 2, `a` 1/4, which is beaker
areas `C_k = 2^(k-1)` and tube conductances `g_(k,k+1) = 2^(-k-2)`; the last variable leaks by
`u_(m+1) = 0` and the efficacy is `u_1`. One time step is one stored memory. Their stochastic
discretization of each variable is not applied, which favours the cascade. The implementation
is checked against those equations and against the beaker account, in which the total `sum_k
C_k u_k` changes only by the input and the last leak (`tests/test_bank.py`).

At 3,525 KCs by two compartments by 14 variables it holds 98,700 states against the rule's
104,979. Two mappings of our protocol into their currency, both declared: a fresh random memory
every 25 s, their own benchmark, and our own trials, where an interval writes only the two
cue-only reads that end it, each worth 1% of a pairing. Of A's signal, the share left:

| Stream | 5 min | 10 min | 20 min | 40 min | 60 min |
|---|---:|---:|---:|---:|---:|
| Random memories, overlap 1/3 | 0.393 | 0.289 | 0.208 | 0.122 | 0.113 |
| Our reads, overlap 1/3 | 0.384 | 0.278 | 0.196 | 0.134 | 0.107 |
| Random memories, SNR | 6.16 | 6.11 | 4.61 | 2.72 | 2.96 |

Their readout is `u_1` alone, so a memory that has sunk into the slower beakers no longer
appears in the efficacy the postsynaptic cell sees, which is the comparison our strengths make.
Their signal-to-noise ratio stays above 1 throughout, because the noise decays with the signal;
that is their own currency and it is reported beside the share.

## The tiling count: the anatomy's own per-compartment difference

The fitted constants above are a hypothesis on the alpha side. One per-compartment difference
is anatomical and needs no fit: under step 4's cooperative read a compartment's tiling count
sets its resting point, because a spontaneous spike from one of 8 cells delivers a larger dose
than one of 31 and a squaring read amplifies the difference. `python bank.py --tiling`,
`data/bank-step7-tiling.log`, the gains refit at each count. Candidate c is **not** the adopted
rule; this is a hypothesis row that step 9 owns.

| Compartment | Tiling cells | Rest | One pairing's write | Left at 40 min | at 60 min |
|---|---:|---:|---:|---:|---:|
| gamma4 | 31 | 1.120 | 0.544 | 0.966 | 0.950 |
| alpha1 | 8 | 1.374 | 0.751 | 0.963 | 0.946 |
| gamma1pedc | 1 | 2.497 | 1.680 | 0.923 | 0.888 |

The anatomy separates the operating point and the write, threefold from 31 cells to 1, and
leaves retention nearly common: 0.95, 0.95 and 0.89 at an hour. It also orders the compartments
the wrong way for a bank, since the compartment with the fewest tiling cells writes most and
forgets fastest. That matches gamma1pedc's short-lived memory in Aso and Rubin and its strong
one-pulse LTD in Hige, and it does not give alpha1 the slow store.

## The branch

PENDING: the branch the network table returns.

## Limits

Weak activity in unintended cells is absent by design. The roadmap orders the bank after the
potentiation arm because a bank of stores that each mis-write weakly active cells measures the
off-target write; the arm is settled without a gate, so that write is still in the rule, and at
the sourced 0.5 Hz it outweighs the cued write 12.7 to 1
([interference](interference.md#weak-activity-in-unintended-cells)). Every row here is
therefore a statement about compartment diversity under commanded cues on a tonic background,
and the bank under weak activity is an open experiment.

The summed readout is a declared observation map: no cell reads MBON05 and MBON07 together.
Each MBON is reported beside the sum for that reason.

The alpha1 constants are a hypothesis with no timing data behind them. The rest correction
0.966039 transfers one measured relaxation to every column's closed form, since the slow
column's own relaxation is 18 h and no affordable run reaches it. The cue is one prefix per
class of the bank circuit's own permutation, not the frozen circuit's gamma prefix.

## Sources

Aso and Rubin 2016 for the compartment decays and gamma1pedc's capacity; Hige 2015 for the
40 min in gamma1pedc; Handler 2019 Fig S1B for tens of minutes in gamma4 and Figs 2E and 6E for
the timing curve and the two pins; Berry 2012 for hour-scale forgetting and its DAMB dependence;
Ichinose 2015 for the MBON-alpha1 to PAM-alpha1 loop and 24 h alpha1 memory
([mechanisms](mechanisms.md)). Benna and Fusi 2016, Nature Neuroscience 19:1697, preprint
[arXiv:1507.07580](https://arxiv.org/abs/1507.07580), for the coupled multiscale store.
[Representation](representation.md#state-sufficiency-and-molecular-abstraction) holds the
hypothesis this record tests.
