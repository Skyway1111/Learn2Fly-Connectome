# The odour pathway's audit, step 12's entry

In step 7's declared preparation an odour cue writes no gamma-4 synapse
([retention](../learning/retention.md#the-odour-driven-rows)). This record audits the pathway in
the roadmap's order and hands the milestone a readout. A number is a model result unless labelled.

Run: `python -m learn2fly.mushroom_body.pathway`, 25 odours by six trials by six arms, 65 s,
`data/pathway-step12-entry.log`, bundle `pathway-step12-entry`. Every arm is step 7's
preparation: Turner's flow-corrected dilution, the 15 MOhm loading control, `V_GRADED` 10 and the
family KC reversal. The arms differ only in the Kenyon cells' operating point.

## The verdict

**Input physiology. The declared preparation mixes two studies' frames.** It holds the KCs at
Inada 2017's -60 mV and keeps Chen 2026's thresholds. A model gamma cell then sits 50 mV below
threshold, where Inada's own gamma cells sat 24 mV below and Turner's in vivo cells 21.5 mV.
The [step 6 plan](../../docs/plans/2026-09-16-representation.md) declared that mismatch and left
it unpatched. It is the first failure: one study's frame recruits gamma cells and lands on
Turner's bar with nothing fitted.

| Audit item | Classification |
|---|---|
| Recruitment per class against the operating point | **The failure.** Two frames in one row |
| Laterality | Not a failure. A 3 to 14% drive asymmetry, amplified by a thresholded tail |
| Output and compartment selection | Not a failure. The same selection takes 1,323 synapses in one frame |
| Receptor-to-ORN mapping | A bounded miss. DoOR's `DL2d/v` reaches neither DL2d nor DL2v, 17 PNs |
| PN recruitment | Low, 0.38 +- 0.14 against 0.59 +- 0.14, and not limiting |
| Overlap with the plastic edges | Follows the class. No gamma cell, no gamma-4 synapse |

## The recordings

Observation. Three studies give a KC's distance from its hold to its threshold. No common
frame correction is applied.

| Study | Preparation | Hold, mV | Threshold, mV: a/b, a'/b', g | Distance, mV |
|---|---|---:|---|---|
| Turner 2008 | in vivo whole cell, no class split | -58 +- 2 | -36.3 | 21.5 |
| Inada 2017 Fig 2C | ex vivo, uncorrected, current steps, n 15, 10, 8 | -60 | -39, -44, -36 | 21, 16, 24 |
| Chen 2026 Fig 3 | ex vivo, corrected, a 600 ms ramp of -2 to 30 pA from -60 +- 5 | rest -65, -55, -61 | -33, -45, -21 | 32, 10, 40 |

Chen's threshold is the first spike's onset on a ramp. Inada's comes from a step protocol.
`lif._KC` carries Chen's row shifted 13 mV, and `kenyon.preparation` moves the rest alone, so the
declared preparation reads 40, 28 and 52 mV.

Observation, Turner 2008 Fig 2D, in vivo spikes on his 3.5 SD criterion. The histograms hold 29
a/b, 27 a'/b' and 15 g cells. With the 0 to 10% bin read as no response, the classes answer
4.1%, 10.7% and 2.3% of cell and odour pairs, together the text's 6%. "Only 1 of the 15 gamma KCs
we tested with this odor set (and 1 of the 23 total gamma KCs recorded at all odor
concentrations) showed a spiking response to an odor, although all had detectable subthreshold
responses." Fig 2E's mean response peaks near 0.2, 1.0 and 0.35 spikes/s.

Observation, Inada 2017 Fig 8A, in vivo GCaMP in the medial lobes under ethyl butyrate. The
gamma lobe is "nearly unresponsive" at 1e-9 and 1e-7 and responds from 1e-5, below the a'/b'
lobe at every concentration. No recording shows a gamma zero at Turner's 1e-3. The recorded
facts are the order a'/b' over a/b over g, and gamma cells that spike rarely. Handler 2019 and
Hige 2015 record odour-driven output from gamma compartments, which needs gamma spikes.

## Recruitment per class

The table gives the share of each class's cells on Turner's criterion, as a mean over the
25-odour bank.

| Operating point | a/b | a'/b' | g | Every KC | MBON05 gamma-4 synapses, 4O:1M and PA |
|---|---:|---:|---:|---:|---|
| Turner 2008, observation | 0.041 | 0.107 | 0.023 | 0.06 +- 0.05 | |
| Declared: Inada's hold, Chen's thresholds | 0.0087 | 0.0319 | 0.0000 | 0.0094 | 0, 0 |
| Chen's rest, Chen's thresholds | 0.0114 | 0.0686 | 0.0000 | 0.0168 | 0, 2 |
| **Inada's hold, Inada's thresholds**, Chen's reset | 0.0611 | 0.0561 | 0.0499 | **0.0560** | **1,323, 994** |
| The same + 4 mV | 0.1467 | 0.0678 | 0.0609 | 0.1003 | 1,387, 1,014 |
| The same + 8 mV | 0.1031 | 0.0428 | 0.0363 | 0.0672 | 906, 592 |
| The same + 12 mV | 0.0621 | 0.0228 | 0.0155 | 0.0375 | 519, 204 |

Inada's frame reads 5.60% against Turner's 6 +- 5% with nothing fitted. It does not hold
Turner's class order: a'/b' reads 5.6% against 10.7%, and gamma 5.0% against 2.3%.

Correction, 12R. This arm kept Chen's a'/b' reset, -42 mV uncorrected, above Inada's -44 mV a'/b'
threshold, so a recruited a'/b' cell fired at the refractory limit and drove the APL to 29 to
39 nS. The frame with its reset at the hold reads 15.0%, a/b 20.6%, a'/b' 11.1% and g 10.3%, in
[KC frame](kc-frame.md), whose `pathway-12r-audit.log` reruns this table with the `DL2d/v` split.

The offset rows are a sensitivity and not an adoption, and they are not monotone. Raising every
threshold 4 mV raises a/b from 6.1% to 14.7%. Fewer KC spikes drive the APL less, and the a/b
cells carry the fewest APL synapses, 32 per cell against 59. The sweep identifies no scalar
offset, which is step 12's rule already.

The subthreshold read shows that the drive was never short. In the declared arm a gamma cell's
odour peak is 24 to 27 mV at the 90th percentile and 36 mV at most, against 48 to 50 mV to
threshold. In Inada's frame the same cells peak 17 to 19 mV at the 90th percentile against 20
to 22 mV, and 7 to 17% of the 60 probed per side spike. Their inhibitory conductance is five
times larger there, 1.36 against 0.26 nS. Observation: Turner's cells all showed subthreshold
responses.

## Laterality

The review counted 2 a'/b' cells on the left and 14 on the right. The anatomy is symmetric: 113
uniglomerular PNs a side, 4.2 to 5.7 PN edges per KC on both sides, and each APL inhibits its
own side alone. Twelve glomeruli differ by one PN between the sides. That leaves the left KCs 3
to 14% less PN synapse-Hz under the two cues.

In the declared arm the tail amplifies that difference: 0.33% against 1.39% in a/b, and 1.5%
against 4.9% in a'/b'. In Inada's frame the sides read 6.2 and 6.0%, 5.2 and 6.0%, 4.5 and 5.5%.
The asymmetry belongs to a population far below threshold and not to the mapping.
`conditioning.SIDE` trains the right side, which is the better-driven one.

## Mapping and PN recruitment

- DoOR's mapping names the ac3A glomerulus `DL2d/v`. `kenyon._by_glomerulus` matches MaleCNS
  type prefixes, so `DL2d` and `DL2v`, 17 PNs, stay at rest under every odour. DoOR's `ac3A`
  column reads 116 Hz under propionic acid and 58 to 63 Hz under 2,3-butanedione,
  trans-2-hexenal and 1-octen-3-ol, all bank odours. The fix splits that one label onto both
  glomeruli. It is not applied, because it moves the identity of every odour-driven run since
  step 6. It enters with the next declared odour parameter.
- VM6's PNs are typed `VM6_adPN` and `VM6_lvPN` against the ORN types `VM6l`, `VM6m` and `VM6v`,
  so `kenyon.uniglomerular` leaves them out. DoOR has no VM6 row either way.
- Turner's PN criterion on a Poisson rest of 4.6 Hz is a prescribed rate above 23.8 Hz, 4 SD of
  a 200 ms bin. The bank recruits 0.38 +- 0.14 of PNs against his 0.59 +- 0.14. Half the PNs
  take no evoked drive and 15% sit above 0.9 R_max. PN recruitment does not limit the KCs here,
  since the KC drive already over-recruits gamma in one frame. Step 11 owns it: the prescribed
  rates carry no lateral excitation.

## The readout handed to the milestone

Keep MBON05's gamma-4 synapses, with `conditioning.OUTPUTS` unchanged, and run the KCs in one
study's frame. In Inada's frame 4O:1M's 289 cells reach 107 plastic edges and 1,323 of MBON05's
14,996 gamma-4 synapses. PA's 330 cells reach 83 edges and 994 synapses. A commanded cue reaches
747 ([retention](../learning/retention.md#the-odour-driven-rows)). MBON21 takes 350 and 262,
MBON29 157 and 127. Of PA's gamma-4 synapses on MBON05, 4O:1M also drives 0.6066, so the
dissimilar pair separates on this output. By synapse count the cells reach MBON09, MBON01,
MBON11 and MBON05 first, 6 to 9% of each.

A readout that the declared arm reaches is not recommended. Its 43 and 51 cells reach MBON03,
MBON09, MBON12, MBON31 and MBON13 at under 3% of each. The a'/b' compartments carry no label in
`build_mb_synapses.COMPARTMENTS`, and the validated teaching loop is gamma-4's.

## Open experiments, in order

Items 1, 3 and 4 are done in [KC frame](kc-frame.md): `kenyon.FRAME` is Inada's frame, the odour
block runs its sequence there, and `DL2d/v` reaches both glomeruli. Item 2 is 13A's.

1. **Adopt one frame for the KC rows, as a declared change.** Inada recorded his thresholds in
   the preparation every Inada row already runs in. The gate is `python -m learn2fly.mushroom_body.kenyon --held
   --circuit` and `python -m learn2fly.mushroom_body.representation --bank --held --dilution turner`. Fig 2B's rates,
   the recruitment, the pair z and the -78.4 mV of [KC reversal](kc-reversal.md) were all solved
   at Chen's thresholds. Do not edit `lif._KC` before that gate runs.
2. The class order. Inada's frame recruits the classes alike, where Turner's a'/b' leads gamma
   fourfold. Inada Fig 4C's a'/b'-specific APL recruitment and Fig 2B's per-class f-V slopes
   are the recorded candidates. Step 13 owns the APL loop.
3. Rerun `python -m learn2fly.learning.retention --blocks odour --odour` at the adopted frame. The power statement
   above predicts that both cues clear it.
4. The `DL2d/v` split, with the next declared odour parameter.
