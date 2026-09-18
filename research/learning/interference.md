# Interference and selective writing on the silent background

Roadmap step 5's record. Every number is a model result from `python -m learn2fly.learning.interference` at six
seeds unless labelled otherwise. Evidence: `data/interference-step5.log`,
`data/interference-changes.parquet`, `data/interference-match.log`, the plan
[2026-09-16-interference](../../docs/plans/2026-09-16-interference.md). Identity
`code=a3b32df54c80110f graph=27e368cac915e7ba`, rule `dfacca024c1686ca`, the frozen appetitive
gamma-4 circuit `conditioning.FROZEN`. 305 s, exit 0, 69 of 69 declared bounds hold.

## The finding

**The write is local among cued cells and non-specific across weakly active ones.** These are
two different questions and the roadmap's three branches only asked the first.

On the silent background the roadmap's first branch holds exactly: B's gamma-4 change under
A's reversal is its shared synaptic share times A's, and a cell that never fires keeps strength
1.0 bit for bit. Add weak activity to the unintended cells and the cued write is unchanged and
still perfectly local, while every weakly active cell potentiates. At 2 Hz the unintended
change outweighs the intended one by 46 to 1 in total synaptic change, and it accumulates
across stages.

**Mechanism** (model result): a sparse spike arrives after the DAN burst has built IP3 and
reads it, so it potentiates, where a cued cell's dense spikes accumulate the coincidence
integral and depress. The rule's depression needs the calcium trace and the dopamine together;
its potentiation needs only a spike while IP3 is high. Nothing distinguishes a cue from a
stray spike.

The two-KC toy predicted the network within its own frame. Toy, one weak cell through a
forward pairing: the cued strength 0.5565 while the weak cell reads 1.147, 1.545 and 3.081 at
0.5, 2 and 5 Hz. Network, the untouched group after A's pairing: +0.291, +1.074 and +2.235 at
the same rates against the cue's -0.42 to -0.44.

## A, B and A's reversal, silent background

Commanded cues at `FRACTION` 0.05, 38 of the 764 pattern-side gamma KCs, the `learning.RECORD`
shot, `PRE` 2 reads of each cue, then learn A, learn B, reverse A at -1200 ms. The shares are
gamma-4-synapse-weighted onto MBON05; the whole-synapse shares are 0.3890 and 0.6841.

| Overlap | Cells shared | Share | A's change | B's change | Predicted | Untouched |
|---|---:|---:|---:|---:|---:|---|
| 0 | 0 of 38 | 0.0000 | +1.76761 | -0.00000 | +0.00000 | exactly 1.0 |
| 1/3 | 13 of 38 | 0.3867 | +1.81011 | +0.73280 | +0.70004 | exactly 1.0 |
| 2/3 | 25 of 38 | 0.6757 | +1.84299 | +1.27440 | +1.24540 | exactly 1.0 |

Every overlap returns **branch 1**: the write is local and the interference is
representation-limited. Carry the measured shares to steps 6 and 7, not the nominal cell
overlaps.

B's change runs 4 to 5% above its share of A's. The prediction is linear and the rule is
affine, so shared cells, sitting at a lower strength after B's own pairing, take a larger
absolute step under the same map. The bound allows 5% of A's change and holds at every overlap.

A B-only cell that was read before A's pairing moves by 1.8e-11, not zero: the calcium trace
is exponential and never reaches zero, so the pre-read 25 s earlier leaves a residue. A cell
that never fired at all is exactly 1.0, `moved` 0.

## Weak activity in unintended cells

Every pattern-side gamma KC in neither cue draws Poisson spikes at `WEAK_HZ` through the whole
trial. The DANs stay silent, so cue-only reads remain inert; only the pairing trials write.

**Assumption:** 2.0 Hz. Manoim 2022 and Manoim Wolkovitz 2026 report that 15 to 20% of KCs
respond to an odour unreliably and weakly beside the 5 to 10% that respond strongly, and give
no rate. The rate has no source and the sweep below is the declared sensitivity.

| Weak rate | A's cued change | Untouched change | Unintended / intended | B's change vs predicted |
|---:|---:|---:|---:|---|
| 0 (silent) | -0.436 | 0.000 | 0 | +0.733 / +0.700 |
| 0.5 Hz | -0.421 | +0.291 | 12.7 | +0.746 / +0.706 |
| 2 Hz | -0.433 | +1.074 | 46.0 | +0.739 / +0.705 |
| 5 Hz | -0.436 | +2.235 | 93.2 | +0.738 / +0.699 |

Ratios are total synaptic change, the group's mean change times its gamma-4 synapses: 747 for
the cue against 13,805 for the 1,083 untouched edges at overlap 1/3. Branch 1 holds in every
row, so weak activity does not break locality among cued cells; it adds a separate
non-specific write the branch set does not measure.

The unintended write compounds. At 2 Hz the untouched group reads 1.000, then 2.074 after A,
2.699 after B and 3.057 after A's reversal. MBON05's resting charge triples, 29.405 pC silent
against 99.597 pC at 2 Hz, and every post read then sits above its pre read.

## The mAChR-B comparison

The gate scales both gains for a KC row by `g(k) = 1 - a / (1 + (k / k_half)^n)` on that row's
calcium trace, exactly at the spike read and at every quadrature node of the coincidence
integral. A third site scales the closed-form coincidence by the trace at the interval's start,
which is a no-op for every arm here, because a transducing rule spends its dopamine on the
quadrature path first; on a linear rule it would be an approximation over an interval as long
as `SWEEP_MS`. `gate_a` 0.9, `k_half` 7.0, `gate_n` 2. The constants live on the `Rule` the
experiment hands `Rule.new`, never in `plasticity.RULE`, so the working rule keeps
`dfacca024c1686ca` and each arm prints its own hash.

**Assumptions.** Manoim Wolkovitz 2026 Fig 3A pins only an EC50 shift from 516 nM at -80 mV to
1,470 nM at +40 mV, a 2.85-fold change with Emax unchanged, at two potentials and with no
Boltzmann fit; their own model uses a multiplicative term inversely proportional to KC
activity. The trace is a proxy for depolarization, and `k_half` 7.0 sits midway between an
isolated spike's trace 1.0 and the 1 s cue's 13.0. `gate_a` 1.0 was tested first and abolishes
the constant arm's learning at every gain, which Fig 4G contradicts, so 0.9 is used and leaves
a tenth of the write at rest. Gating the dose instead of the trace was rejected: Handler's
-1.2 s arm fires its burst while the cued cell's trace is still zero.

At overlap 1/3 under 2 Hz weak activity, after A's pairing:

| Arm | Scale | Rule | A's cells | Untouched | Unintended / intended |
|---|---:|---|---:|---:|---:|
| absent | 1.000000000 | `dfacca024c1686ca` | -0.433 | +1.074 | 46.0 |
| constant, native | 1.000000000 | `20d92c42f8f4cb00` | -0.053 | +0.125 | 43.9 |
| constant, matched | 10.000000000 | `61ddf4b8c56aff95` | -0.433 | +1.074 | 46.0 |
| voltage, native | 1.000000000 | `ecc138ed28433d69` | -0.223 | +0.305 | 25.2 |
| voltage, matched | 2.170123701 | `7e362e8bcf4d4f28` | -0.436 | +0.624 | 26.2 |

**The constant arm at matched acquisition reproduces the absent arm exactly.** The run declares
that as a bound, the largest change gap over every stage, group and compartment against 1e-12.
That is the matching instrument's own test rather than
a result about receptors: a scalar gate multiplies both gains uniformly, so a scalar on the
gains absorbs it, and the solved scalar is 10.000000000 against the predicted
`1 / (1 - gate_a)` within 1e-9. A constant gate cannot change specificity at any gain, which is
why the roadmap required matched acquisition: at its native gains the constant arm looks
protective, cutting the unintended change from 1.074 to 0.125, while its ratio barely moves.

**The voltage-dependent arm is selective.** At matched acquisition it holds A's write at -0.436
against the absent arm's -0.433 and cuts the unintended change from +1.074 to +0.624, a 43%
reduction in the ratio. Its native and matched ratios agree, 25.2 against 26.2, so the
selectivity is a property of the voltage dependence and not of weaker learning.

**The gate does not make the write specific.** At matched acquisition the unintended change
still outweighs the intended one 26 to 1. Selective writing as modelled here reduces the
non-specific write; it does not remove it.

**The gate's steepness is the lever** (model result, `data/probe_gate_sweep.py`,
`data/probe-gate-sweep.log`: the one-KC toy, the weak cell Poisson over a 17 s trial with the
frozen pulses, 48 draws, each gate's gains rescaled so the cued write stays the absent arm's
-0.586 in log strength). The weak cell's log change at 0.5, 2 and 5 Hz:

| Gate (a, n, k_half) | Gain scale | 0.5 Hz | 2 Hz | 5 Hz |
|---|---:|---:|---:|---:|
| absent | 1.00 | +0.19 | +0.75 | +1.22 |
| the run's (0.9, 2, 7) | 2.17 | +0.07 | +0.49 | +1.22 |
| (1.0, 4, 7) | 2.66 | +0.00 | +0.15 | +1.12 |
| (1.0, 8, 7) | 2.68 | +0.00 | +0.03 | +0.96 |

A full ceiling with a steep Hill removes the off-target write below about 2 Hz at unchanged
cued acquisition, and leaves a 5 Hz cell, whose trace sits at the half-point, unprotected. The
run's constants were too soft, not the mechanism too weak. Which regime the fly is in is the
weak rate's, which has no source; step 7 tests the gate as a rule form at declared steepness.

Branch 1 holds in every arm, so the gate protects nothing about B's cued cells. It was never
the mechanism for that: B's cued cells share synapses with A and the roadmap's third branch
does not arise.

## The sparse associative comparator

Shen, Dasgupta and Navlakha 2023 on the same KC codes, the same number of pairings, and both
resource accounts. Their rule verbatim: `w[:, target] += beta phi`, every other entry
`*= (1 - alpha)` at alpha 0, clipped to [0, 1], readout `argmax_j w_j . phi`, first layer
untrained. A's reversal is A retrained onto the opposite output unit.

| Overlap | Cell overlap | Our gamma-4 share | Their B / A | Ours |
|---:|---:|---:|---:|---:|
| 0 | 0.00000 | 0.0000 | 0.00000 | 0.000 |
| 1/3 | 0.34211 | 0.3867 | 0.34211 | 0.405 |
| 2/3 | 0.65789 | 0.6757 | 0.65789 | 0.691 |

Their interference is exactly the cell overlap, `beta (phi_A . phi_B)`; ours is the
synapse-weighted share, because a KC-to-MBON edge carries a contact count and their weights do
not. The distinction is the model's only representational content here, worth 4 points of
interference at overlap 1/3.

**Budget, two accounts,** both measured in the run and printed beside the table above.
Adaptive state: theirs is the KC rows by 2 output units; ours is the labelled strengths, of
which the distinct KC-row-and-compartment drivers are the count not receiving identical updates
from identical starts, and `Rule.states` adds the traces that feed them. Computational cost:
theirs is one sparse vector add per pairing; ours integrates a four-state cascade per KC and
compartment at every spike, and the whole run's wall time is that cost.

Their algorithm has no analogue of the off-target write above, because it has no notion of a
weakly active cell: `phi` is exactly the top-l code. That is the comparator's real lesson. Our
mechanism is not more capable here, it is exposed to a failure the algorithm defines away.

## Controls

| Control | Result |
|---|---|
| Dense code, APL off | `FRACTION` 0.20, 153 cells, APL out-weights zeroed. Branch 1 holds, +0.63272 against +0.60876 predicted at share 0.3417. The untouched group's per-synapse change is unchanged at +1.061, so density does not reduce the off-target write; it converts unintended cells into intended ones, taking the ratio from 46 to 8.3. MBON05 spikes here, 3.2 per pre read |
| Dopamine-compartment mismatch | Not rerun. `learning.mismatch_block` already records it: a PAM01 gamma-5 shot changes only MBON05's g5 contacts, and acquisition on MBON05 cannot be matched because the write lands outside g4. It is a locality check, not an interference row |
| PN-to-KC shuffle | **Deferred, not faked.** `conditioning.commanded` forces the KC rates directly, so `Connectome.rewired` on PN-to-KC edges never enters a commanded cue and the control is inert by construction. It runs in step 6's odour-driven read through `interference.train` |
| No later learning | Every stage reads both cues from the same session, so B's read after A's reversal has its own pre-reversal read beside it |

## Limits

A's and B's acquisition, rows 2 and 3 of the plan, are reported without a declared bound: the
frozen protocol's magnitude is step 1's row and repeating it here would not discriminate. The
suite gate is green, 224 tests, `data/tests-steps-4-5-6.log`.

The weak rate has no source. The gate's three constants are assumptions on top of a two-point
EC50 measurement. The calcium trace stands in for depolarization, which the LIF does have but
the rule does not read. Weak activity here is commanded on the pattern side alone and is
uncorrelated between cells, where a real odour drives correlated unreliable responders; step 6
reads the same table on odour-driven cues and will say whether the off-target write survives a
measured code. The reversal uses `learning.reversal_block`'s -1200 ms arm, whose potentiation
is bounded by `w_max` 8.0; no strength saturated in any run.

## Sources

Manoim Wolkovitz et al. 2026, the voltage switch, Curr Biol 36(4):954-967.e4,
[PMC12948350](https://pmc.ncbi.nlm.nih.gov/articles/PMC12948350/): Fig 3A's EC50s, the
KRSEAK-to-KDSPAK voltage-independent mutant, Fig 4G's reduced learning, Fig 6C's cAMP ratio.
Manoim et al. 2022, lateral axonal modulation, Curr Biol 32(20):4438-4450.e5,
[PMC9613607](https://pmc.ncbi.nlm.nih.gov/articles/PMC9613607/): Fig 5B, a 0.5 mM ACh puff
returns dopamine-evoked cAMP to baseline and mAChR-B knockdown abolishes that.
Shen, Dasgupta and Navlakha 2023, Neural Computation, doi 10.1162/neco_a_01615,
[preprint](https://arxiv.org/abs/2107.07617), the update and the two metrics.
[Mechanisms](mechanisms.md) holds the receptor observations; [representation](representation.md)
holds the overlap algebra and the comparator's terms.
