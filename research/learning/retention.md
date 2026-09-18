# Retention under tonic activity: the contrast benchmark, A then B, and the stream

Roadmap step 7's contrast benchmark, its A-then-B table and its association stream. Every
number is a model result from `python -m learn2fly.learning.retention` at six seeds unless labelled otherwise.
Evidence: `data/retention-step7.log`, 1,524 s, exit 1, 56 of 64 declared bounds, the blocks
389, 513 and 619 s; `data/retention-step7-strengths.parquet`; the plan
[2026-09-16-retention](../../docs/plans/2026-09-16-retention.md). Rule `dfacca024c1686ca`,
the frozen appetitive gamma-4 circuit `conditioning.FROZEN`, `learning.TONIC`, from the
measured resting point `w* = 3.2677`. The step 5 record is [interference](interference.md)
and the step 4 record [tonic writing](tonic-writing.md).

## The finding

**The rest holds while the contrast contracts, and the contraction is exact affine algebra.**
One cue-only read at 25 s moves the unmodified history's own cued gamma-4 strength by
0.00000 and contracts the learned contrast by 0.01224. The review's counterexample is now a
measurement: `learning.background_block`'s inert read at rest scored the operating point
while the memory it was taken to protect lost 1.2% per read.

**Interference dominates decay by two orders of magnitude.** Per 25 s event, the contrast's
contraction factor `a`:

| Event | `a`, 0.5 Hz | 2 Hz | 5 Hz | Loss per event |
|---|---:|---:|---:|---|
| Background alone | 0.99855 | 0.99854 | 0.99861 | 0.14% |
| An irrelevant cue, overlap 0 | 0.99871 | 0.99851 | 0.99859 | 0.14% |
| Retrieval, one cue-only read | 0.98778 | 0.98796 | 0.98777 | 1.2% |
| New learning, overlap 1/3 | 0.74760 | 0.75309 | 0.75331 | 25% |

**The retrieval row reproduces an independently fitted number.** Step 4 fitted a 34 min tau
to a depressed network strength climbing 1.38 to 1.87 over 24 reads, which predicts 0.98782
per 25 s read. The benchmark measures 0.98778 on the isolated instrument at the sourced weak
rate, a difference of 4e-5: one quantity reached as a drift of one history and as a contrast
between four.

As a schedule, 0.98778 per read keeps 95% of a contrast over four reads and 31% over ninety-six,
so a retention claim states reads, interfering associations, background and elapsed time apart.

**The affine closed form is exact on the network.** Under identical drives every update
composes to `w' = a w + b`, so each history's contrast against the unmodified arm must
contract by the same per-edge factor. Over every event, instrument, edge and seed the largest
disagreement between the three histories' factors is 3.4e-13 at 0.5 Hz and 2.2e-13 at 2 Hz.
The histories' delivered cue rates spread exactly 0 Hz within a seed at every rate, which is
the instrument's own test that the futures matched.

At 5 Hz the residual is 7.6e-6 and misses its 1e-6 bound, on the isolated new-learning event
alone. **Hypothesis**: during B's pairing A's unshared cells are driven rather than forced, so
their own inputs fire them through strengths the histories differ in, and at 5 Hz the circuit
is excited enough for the difference to land. The discriminating read is A's cells' spike
counts per branch during the new-learning trial, which this report does not record.

## The contrast benchmark

Four histories run as branches of one session: forward +200 ms, no shot at all,
`learning.reversal_block`'s -1200 ms, and -2000 ms. `Session.fork` tiles the state and the
rule and hands every branch the same stimulus list and the same per-seed raster seed, so the
120 s `TONIC` run-in is shared and the futures match by construction. The base is the
no-shot arm and the contrast is each other history minus it.

At `RECORD`'s geometry the -1200 ms train spans -1200 to +525 ms and overlaps the cue, so
from the tonic rest it nets **depression**, not the potentiation the same interval gives on
Handler's geometry from strength 1. It is reported as its own arm. -2000 ms clears the last
burst spike 275 ms before the cue and potentiates.

Acquisition, the t0 contrast at 0.5 Hz weak activity. No retention cell shares this table:

| History | Shot | Contrast in `w` | in log `w` | in MBON05 charge, pC |
|---|---:|---:|---:|---:|
| depressed | +200 ms | -1.86170 | -0.86433 | -47.20 |
| reversal | -1200 ms | -0.42459 | -0.14345 | -10.57 |
| potentiated | -2000 ms | +1.75670 | +0.42894 | +45.14 |

Retention, `contrast(t)/contrast(t0)` in `w`, on both instruments at 0.5 Hz:

| Event | isolated, depressed | reversal | potentiated | cumulative, depressed |
|---|---:|---:|---:|---:|
| background | 0.99859 | 0.99856 | 0.99859 | 0.99859 |
| irrelevant | 0.99873 | 0.99871 | 0.99873 | 0.99726 |
| retrieval | 0.98773 | 0.98776 | 0.98771 | 0.98515 |
| new learning | 0.73345 | 0.76257 | 0.72865 | 0.73207 |

The isolated probes run from the one snapshot after acquisition; the cumulative trajectory
runs the four events in sequence on one session. They agree at the first event by construction,
and after all four the cumulative contrast is 0.732 of acquisition against the isolated
new-learning event's 0.733: the three cheap events together cost about one read.

`w` is the coordinate in which `a` is exact. The log-strength contrast contracts faster,
0.98004 against 0.98773 at the retrieval, because the affine map is not multiplicative.

## The response, and where it disagrees with the state

MBON05 charge is the response. At 0.5 and 2 Hz its contrast tracks the strength contrast
within the trial CV. At 5 Hz it **reverses sign**: the depressed history reads +47.78 pC
against the unmodified one where its strength contrast is -1.88877, and the reversal arm
reads +81.75 pC at strength contrast -0.47739.

The cause is step 5's off-target write inside the histories themselves. A shot-bearing
history delivers a DAN burst that builds IP3 in every weakly active cell as well as the cued
ones, so those cells potentiate more in the shot arms than in the no-shot arm. At 5 Hz that
off-target potentiation outweighs the cued depression in whole-cell charge: MBON05's resting
charge is 152 pC at 0.5 Hz, 319 at 2 Hz and 655 at 5 Hz. **At 5 Hz the model's own readout
reports a depressed memory as potentiated**, where the sourced 0.5 Hz keeps the sign correct.

## A then B under TONIC

Three branches per row: the whole sequence, and one counterfactual per cue with that cue's
own shots omitted. A cue's contrast at any stage is the full branch minus its own
counterfactual, so no read enters the sequence, and acquisition is reported separately below.

A's retention after B, and B's retention under A's reversal, at 0.5 Hz:

| Overlap | Interval | A after B | A after its reversal | B under A's reversal |
|---:|---:|---:|---:|---:|
| 0 | 25 s | 0.96920 | 0.44513 | 0.96870 |
| 1/3 | 25 s | 0.72897 | 0.10114 | 0.83068 |
| 2/3 | 25 s | 0.53036 | -0.17934 | 0.63297 |
| 0 | 600 s | 0.93929 | 0.44055 | 0.96870 |
| 1/3 | 600 s | 0.70623 | 0.09738 | 0.82398 |
| 2/3 | 600 s | 0.51361 | -0.18208 | 0.62189 |
| 1/3, weak set at 11% | 25 s | 0.71966 | 0.08732 | 0.82086 |

Acquisition, each cue's own contrast at the trial that taught it:

| Overlap | A at learn_a | B at learn_b, 25 s | B at learn_b, 600 s |
|---:|---:|---:|---:|
| 0 | -1.88712 | -1.90281 | -1.90508 |
| 1/3 | -1.87351 | -1.43170 | -1.44879 |
| 2/3 | -1.88672 | -1.04426 | -1.07317 |

At overlap 2/3 A's contrast changes sign under its own reversal: the -1200 ms arm carries the
shared cells past the no-shot arm, so the cue reads as potentiated relative to a fly that
never learned it. The 600 s interval costs about 2 points of A's retention beyond the 25 s
one at every overlap, against the 20 to 44 points that learning B costs.

**Step 5's share law is a silent-background law and misses here.** B's gamma-4 change under
A's reversal runs above its synapse-weighted share of A's at every overlap: +0.63906 against
+0.45904 predicted at 1/3, +1.07889 against +0.91671 at 2/3, and +0.07076 against +0.00000 at
overlap 0, where on silence a B-only cell keeps strength 1.0 bit for bit. Under `TONIC` that
cell fires, so it takes its own write during A's reversal and B's aggregate change is no
longer A's change times a share.

**The write is still local.** The counterfactual says so: with B never learned, A's reversal
moves the shared and the A-only groups apart by 0.0048 to 0.0084 at the all-cells rows and
0.0292 at the 11% weak set, all inside 5% of B's change. The shared cells carry A's history
alone there and move as A's own do. What breaks the aggregate law is the third group, not the
second.

**The off-target ratio is a property of the starting point, not of the rule.** Step 5 measured
the unintended over intended total gamma-4 change at 12.6 to 1 at 0.5 Hz from strength 1 on a
silent background. Here, from the tonic rest at the same rate, A's pairing gives 0.17 to 0.20
firing every unintended cell and 0.034 at Honegger's 11% weak set. Two things changed
together: the cued depression is four times larger in absolute strength from 3.27 than from
1.0, and an unintended cell already sits near its own tonic equilibrium, so a burst moves it
0.018 instead of 0.29.

## The stream

Sixteen associations at the frozen cue size, drawn independently from the 764 pattern-side
gamma KCs, pairwise cell overlap 0.0502 +/- 0.0345. Seventeen branches: branch 0 runs the
whole stream and branch k+1 runs it with cue k's shot omitted, so every cue's contrast at
every load comes off `Rule.w` with no read entering the stream, at the same 60,467 rule states
and learning parameters at every load.

| Load | 1 | 2 | 4 | 8 | 12 | 16 |
|---|---:|---:|---:|---:|---:|---:|
| Cue 0, this rule | 1.0000 | 0.9379 | 0.8124 | 0.5873 | 0.4861 | 0.3919 |
| Cue 0, Shen 2023 | 1.0000 | 1.0526 | 1.1579 | 1.4211 | 1.5263 | 1.6842 |

Cue 0 keeps 0.392 of its acquisition after fifteen further associations. At load 16 the retained
share falls with a cue's age and with nothing else: 0.392, 0.441, 0.296, 0.482, 0.565, 0.557,
0.574, 0.606, 0.653, 0.662, 0.723, 0.820, 0.809, 0.858, 0.972 and 1.000 for cues 0 to 15.
Acquisition falls with load too, from -1.898 to -1.368, since each later cue is learned from a
background the earlier ones have depressed.

**The report was rerun on 2026-09-16 against a kernel fix** and only this block moved. Its
seventeen branches at six seeds are 102 runs, and the rule phase gave each warp lane one run, so
every run past the thirty-second kept a stale efficacy
([GPU findings](../../docs/simulation/gpu-findings.md)). Cue 0 reads branches 0 and 1 and
reproduces to four decimals; every cue from 4 on had read as a plateau at 0.76 to 0.97, and
acquisition as growing with load. No other block forks past 32 runs, and the contrast and
sequence blocks reproduce to five decimals.

The comparator grows instead of falling. Shen 2023's rule at alpha 0 adds `beta phi` to the
target column and never subtracts, so an earlier cue's read only increases as overlapping
later cues are written into the same column. Its state is 1,813 scalars against the rule's
9,703 labelled strengths, 4,868 distinct drivers and 60,467 states with the traces. The
computational account is the wall time: 1,577 s for this report against a sparse vector add
per association. It has no notion of forgetting to measure, step 5's lesson: it defines away
the failure this mechanism is exposed to.

## The odour-driven rows

The rows at the adopted KC frame, where both cues write the gamma-4 set and the sequence runs,
are in [KC frame](../mushroom-body/kc-frame.md). The rows below are the mixed frame's.

`python -m learn2fly.learning.retention --blocks odour --odour`, six seeds, 23 s, 1 of 5 bounds,
`data/retention-step7-odour.log`. Step 7's declared preparation
([dose model](../olfaction/dose-model.md)): Inada's hold at the per-family Kenyon-cell
reversal, the 15 MOhm loading control, the model's `V_GRADED` 10 and Turner's flow-corrected
dilution, where the bank recruits 0.94% +/- 0.51% on Turner's criterion. The pair is
`kenyon.DISSIMILAR`, 4O:1M against PA, delivered as `interference.Cue`s, so the odour rows run
the same stages and the same counterfactual branches as the commanded ones.

**The power statement**, per output: the recruited KCs and what they reach on MBON05's
compartment.

| Output | 4O:1M KCs, edges, g4 synapses | PA KCs, edges, g4 synapses | shared share |
|---|---|---|---:|
| MBON05 | 31, 3, 0 | 39, 6, 0 | undefined |
| MBON21 | 31, 0, 0 | 39, 0, 0 | none |
| MBON29 | 31, 0, 0 | 39, 0, 0 | none |

**Nothing to write.** Neither cue reaches a gamma-4 synapse on any output, so the block reports
the power statement and stops. Any further odour-driven row needs a readout the cue writes more
than a handful of synapses of.

The same rows at the swept `V_GRADED` 20, `data/retention-step7-odour-graded20.log`, 60 s, 5 of
9 bounds, 3.64% +/- 1.82% recruited: 144 and 238 KCs, 11 and 18 plastic edges, 5 and 6 gamma-4
synapses on MBON05, shared share 0.6667 against the similar pair's 1.0000, and no gamma-4 plastic
synapse on MBON21 or MBON29. An odour cue writes 5 gamma-4 synapses where the commanded cue
writes 747: A's acquisition contrast is -0.05923 against -1.86170, the unintended over intended
gamma-4 change 899.5 on 14,989 weakly active synapses against 5 cued, so both step-5 bounds miss
on that arithmetic; the share law predicts -0.01440 and reads -0.01162. A retains 0.865 after PA
is learned, and its own reversal deepens its depression to 1.234, the -1200 ms arm netting
depression from the tonic rest at `RECORD`'s geometry.

| Stage, `V_GRADED` 20 | 4O:1M contrast | retained | PA contrast | retained |
|---|---:|---:|---:|---:|
| learn_a | -0.05923 | 1.00000 | 0.00000 | |
| learn_b | -0.05120 | 0.86457 | -0.14069 | 1.00000 |
| reverse_a | -0.07311 | 1.23437 | -0.12565 | 0.89314 |

At either setting the interference reading stays the commanded rows'.

**Re-read on 2026-09-16: a class-specific operating point, not power**
([the review](../validation/research-review-2026-09-16.md)). The 31 and 39 recruited cells are
16 and 21 alpha'/beta' and 15 and 18 alpha/beta cells, not one gamma cell, on a plastic set that
is the gamma lobe's 1,557 cells and 165 others. Model gamma KCs rest 40 mV below their Chen 2026
ramp threshold where alpha'/beta' cells rest 10 mV and alpha/beta cells 32 mV below theirs, so the
declared operating points decide which class an odour recruits before any mapping does. Step
12's entry audit classifies the zero and hands over the readout
([odour pathway](../mushroom-body/odour-pathway.md)).

## Limits

The weak rate 0.5 Hz and its 0.2 to 0.8 Hz bracket are [gate](gate.md)'s; 2 and 5 Hz are the
sensitivity. Firing every unintended cell is an upper bound, and only one sequence row ran at
Honegger's 11% fraction. The main report's eight declared misses are seven share-law rows and
the 5 Hz affine residual; the odour block's four are two absent second outputs and two
underpowered step-5 bounds. All are explained above.

The four histories differ by one shot on one cue. A history that differs in its whole
experience is a different question and this instrument does not answer it: the affine
identity is conditional on matched future drives, and a feedback loop whose teaching depends
on its learned state need not follow one map. Step 8 owns that.

## Sources

Shen, Dasgupta and Navlakha 2023, Neural Computation, doi 10.1162/neco_a_01615, the update
and both metrics, through `interference.Fly` and `interference.budget`. Turner 2008 and
Honegger 2011 supply the weak-responder counts behind the 0.5 Hz rate, through [gate](gate.md).
Hige 2015 and Handler 2019 are cited in [tonic writing](tonic-writing.md), whose 34 min
read-tau this benchmark reproduces.
