# Physiology by cell family: the two rules at measured values

Step 7c, part one. Plan: `docs/plans/2026-09-13-physiology-by-family.md`. The hypothesis:
shared equations with measured differences between cell families predict what identical
parameters cannot. The test: the two per-neuron rules `lif.Params` already carries, pinned from
recordings of one family each and never fit, through every frozen benchmark against `PARAMS`.
`python physiology.py`, six seeds, `data/physiology.log`.

## The pins

- **Depression.** Nagel, Hong and Wilson 2015, the ORN to PN synapse under 10 Hz trains: the
  EPSC keeps 0.78 of its amplitude per spike and recovers with 893 ms. `release` 0.22,
  `tau_rec` 893 ms, on every synapse in the brain.
- **Size.** The same paper's unitary ORN to PN EPSP is 7 mV in DM6 and VM2 PNs. On the graph
  one ORN puts a median 27 synapses on a DM6 PN and 38 on a VM2 PN, which at `PARAMS` is 0.94
  and 1.33 mV, since 0.275 mV per synapse at gain 0.8 peaks at 0.157 of the increment. Those
  PNs carry 2,368 and 2,065 input synapses against the GF's 16,000 anchor, so the exponent
  that closes each gap is 1.05 and 0.81, `size_power` 0.93: unitary strength almost exactly
  inverse to input synapse count, the input-resistance scaling of Tobin 2017.

## The table

| variant | gate checks failed of 96 | held-out BA | GF R2 r/v 40 | LC4 decay ms (rec 33) | propagation BA | Spearman | IS-P misses | picrotoxin saturated of 7 | E-PG ignites | P-EN2 ignites |
|---|---|---|---|---|---|---|---|---|---|---|
| identical | 0 | 0.731 | 0.89 | 19 | 0.658 | 0.582 | 5 | 7 | 0% | 33% |
| depression | 18 | 0.694 | 0.82 | 20 | 0.591 | 0.435 | 5 | 0 | 0% | 0% |
| size | 96 | saturated | saturated | saturated | 0.645 | 0.320 | 2 | 7 | 100% | 100% |
| both | 96 | saturated | saturated | saturated | 0.645 | 0.320 | 2 | 7 | 100% | 100% |

Ignition here is at 20 pulses only, so the identical row's E-PG rate differs from the 3% over
all pulse counts in `research/causal-propagation.md`.

## What each rule bought and cost

**Depression at Nagel's values fixes both stability failures 7b named and breaks the sensory
drive.** Under picrotoxin no train saturates the brain (0 of 7 against 7), and the P-EN2 train
no longer ignites it (0 of 30 runs against 10). The cost: 18 gate checks over six seeds, all
of one kind. MN9 is silent under 100 Hz sugar on every seed and the encoder's GF drive falls
to 1.84 mV from 3.3, because a forced Poisson input at 100 Hz settles near 1 / (1 + 0.22 x 100
x 0.893), 5% of its strength, the trap `TRAPS.md` recorded at step 5. The taste relays still
fire (Clavicle, G2N-1 and Zorro at 4 to 5 Hz), so the path is depleted, not shut. Held-out
drops from 0.731 to 0.694, the GF fit from 0.89 to 0.82, propagation from 0.658 to 0.591 with
the IS-P misses unchanged. So the rule that keeps the brain stable is the rule that starves
the forced sensory inputs: in the fly the ORN synapse depresses this much and the PN still
follows odours, because ORNs fire at 20 to 50 Hz, not the 100 Hz the gate forces, and because
the gate's stimulus stands in for a whole sensory population with one rate. A depression rule
needs sensory rates set by the recordings, not by Shiu's convenience, before its cost can be
read.

**The size rule at the measured exponent saturates the brain everywhere.** Every gate run,
every held-out run and every waveform run passes a cap; every propagation train ignites the
whole brain. The measured fact is real: PN unitary EPSPs are 5 to 7 times the model's at the
GF-anchored strength. But applied as one exponent, a Kenyon cell with a few hundred input
synapses gets 20 to 30 times the per-synapse strength and MN9 gets 4.6, and the graph has no
inhibition scaled to match. Step 5 found the same from the other side: a fitted size rule
needed gain 2.0 to keep the taste path, and pinned a GF-only brain. Inverse-to-input-count
scaling is what the measurements say within a family and what the whole brain cannot carry at
Shiu's gain, so the missing piece is what else scales with cell size, which conductance-based
inhibition with reversal potentials is the first candidate for
(`research/missing-mechanisms.md` row 2).

## Verdict on the hypothesis

A measured per-family difference did predict something identical parameters could not:
Nagel's depression, taken from one synapse and applied everywhere, removed the picrotoxin
explosion and the central-complex ignition without a refit, the two failures 7b ranked first.
It did not do so at no cost: it fails the gate's drive checks through the forced sensory
inputs, and it moves no pair-level miss. The measured size scaling predicted nothing, since
at this gain it saturates every benchmark. So the hypothesis holds for the mechanism that
sets stability and fails for the one that sets strength, and the class needs a second
family-scaled quantity, inhibition, before strength scaling can be tested. Step 9's search
space follows: depression on with the sensory rates measured, conductance-based inhibition,
then the size rule again.
