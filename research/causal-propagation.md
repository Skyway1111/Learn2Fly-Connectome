# Causal propagation: Franconville, Beron and Jayaraman 2018

Dataset facts for step 7b, read on 2026-09-13 from the eLife article, its figures page, the
OSF project and the two GitHub repositories. Plan: `docs/plans/2026-09-13-causal-propagation.md`.

## The experiment

Ex vivo brains, 5 to 9 day old females, brain and VNC dissected out, perfused saline at 2 mM
Ca and 4 mM Mg. CsChrimson in the presynaptic candidate type, GCaMP6m in the postsynaptic
candidate, two-photon at 920 nm on a region holding only GCaMP arbors near the putative
contact. Stimulation: 590 nm LED through the objective, full field, 2 ms pulses at 30 Hz, 50
uW/mm2, trains of 1, 5, 10, 20 or 30 pulses. Four repeats per run, runs 2 minutes apart, five
randomised pulse counts per fly, at least six flies per pair. Drugs: mecamylamine 50 uM,
nicotinic block, and picrotoxin 10 uM, GABA-A and GluCl block, perfused 3 minutes then washed;
runs before, during and after. No TTX anywhere.

70 pairs over 24 cell types on 37 lines: the 43 anatomically overlapping pairs that the
reagents allowed of 59 possible, non-overlapping control pairs, and self-stimulation pairs
where one type carries both. Responses tend to saturate at 20 pulses. Inhibition is visible
only as a dip from an elevated baseline. Coverage gaps: no FB interneurons, no FB inputs.

## What was measured

Per repeat: dF/F0 with F0 the median of the dimmest 3% of frames; peak, time to peak,
integral from stimulus onset to peak, half-decay time, baseline. Per fly: medians and the
correlation across the four repeats. Per pair: medians across flies, the between-fly
correlation, and the correlation of the integral with the baseline, the state dependence.
Connection strength is the Mahalanobis distance of (scaled baseline-normalised integral,
between-fly correlation) from the non-overlapping pairs' distribution, signed by the integral;
`signif1` is p < 0.01 by bootstrap. `distanceNorm` is the distance over the trimmed maximum.

## Findings named in the text

E-PG to Delta7 strong excitation, Delta7 the only strong E-PG target. Delta7 to E-PG mixed,
to P-EN1 excitatory, to P-F3N2v inhibitory, to P-F1N3 rebound. P-EN1 to E-PG strong excitation;
E-PG to P-EN1 only under a stronger protocol. Ring neurons GB-Eo and L-Ei to E-PG inhibitory,
picrotoxin-sensitive. GL-N1 to P-EN inhibitory. IS-P excitatory onto several columnar types in
the PB. AMPG-E excitatory onto E-PG. PF-LCre to SMPL-L strong, mecamylamine-sensitive. E-PG
activation triggered no significant response in any of five other columnar types in the PB,
with or without picrotoxin: the PB is sparse at this resolution. Non-overlapping pairs gave
nothing or small unreliable fluctuations; self-stimulation always responded.

## Files

OSF `vsa3z`, CC BY 4.0, 12 files, flat; download `https://osf.io/download/<guid>/`:

| file | guid | content |
|---|---|---|
| stats_per_pair.csv | bngx4 | per pair and pulse count: `integNorm`, `integNormScaled`, `distance`, `distanceNorm`, `signif1`, `signif5`, `globalSignif`, `between_runs_corr`, `repeats_corr`, `baseline`, `decay_time`, `peakTime`, `expType`, `n` |
| stats_per_run.csv | 9vnqp | per run: `integNorm_median`, `integral_to_peak_median`, `baseline_median`, `half_decay_median`, `genotype`, `Drug`, `timeToDrug`, `preDrug`, `nPulses_median`, `expType` |
| stats_mecamylamine.csv | w4x39 | the mecamylamine runs, `integNorm_median` against `timeToDrug` |
| stats_picrotoxin.csv | 5a7a0d519f6c6e0010982774 | the picrotoxin runs |
| rawData.jld2, avgData.jld2, interpolatedData.jld2 | 2bw8d, p2zdq, crjte | traces per fly, Julia JLD2 (HDF5) |

GitHub `romainFr/CX-Functional-Analysis`: `LinesAndTypes.csv`, Table 1 of the paper;
`labbookTable.csv`, one row per fly with lines, region, drug. eLife Supplementary file 1,
`https://cdn.elifesciences.org/articles/37017/elife-37017-supp1-v2.csv`: `Cell_Pair,
genotype, region_imaged, data_folder, stack_number`, the design without the results. Website
`romainfr.github.io/CX-Functional-Website`, static JS with the same tables. `expType` is
`Overlapping`, `Non overlapping` or `Self stimulation`.

## Mapping into MaleCNS

Franconville names are Wolff 2015's; MaleCNS uses Hulse 2021's. Counted in `neurons.parquet`
on 2026-09-13, both hemispheres, transmitter from `nt`.

| Franconville | line | MaleCNS type | cells | nt | confidence |
|---|---|---|---|---|---|
| E-PG | 60D05 | EPG | 46 | ACh | high |
| P-EG | SS02191 | PEG | 18 | ACh | high |
| P-EN1 | 37F06 | PEN_a(PEN1) | 20 | ACh | high |
| P-EN2 | SS02232 | PEN_b(PEN2) | 22 | ACh | high |
| Delta7 | 55G08 | Delta7 | 42 | glutamate | high |
| IS-P | 47G08 | IbSpsP | 31 | ACh | high |
| S-P | SS00153 | SpsP | 4 | glutamate | high |
| GL-N1 | 76E11 | GLNO | 4 | GABA | high, long name identical, 2 per side, inhibitory as recorded |
| PF-LCre | 84H05 | PFL1 | 14 | ACh | high, long name identical and 7 per side; not PFL3 |
| P-F3N2d | 87G07 | PFNd | 40 | ACh | high, long name identical |
| P-F3N2v | 67D09 | PFNv | 20 | ACh | high, long name identical |
| P-F1N3 | 85H06 | PFNm_a, PFNm_b, PFNp_a to e | 338 | ACh | medium: the family is the NO3PM type by long name, the line labels 32 of 169 per side |
| L-N3 | 12G04 | LNOa | 2 | glutamate | high, long name identical |
| CreL-N2 | SS04420 | LCNOp, LCNOpm | 4 | glutamate | low: both LAL-CRE-NO types kept, the line labels 2 |
| GB-Eo | 18A05 | ER6 | 4 | GABA | high, the 18A05 split is ER6 |
| L-Ei | 75H04 | ER3p_a, ER3p_b | 18 | GABA | medium, the 75H04 split is ER3p a and b; the line labels ~30 per side |
| L-Em | 32A11 | ER1_a, ER1_b | 24 | GABA | low, three of four 32A11 splits are ER1, one ER3a |
| AMPG-E | 17H12 | EL | 18 | octopamine | medium, the 17H12 split is EL and both names carry the gall surround |
| WL-L | 26B07 | LAL138 | 2 | GABA | medium, named as WL-L in Hulse 2021 Fig 9 |
| EFBG, IMPL-F | 12C11, 49H05 | none found | | | unmapped |
| SMPL-L, SMPL-L2, L-Cre | 72H06, SS02615, 31A11 | LAL0xx, unresolved | | | unmapped |

Resolved on 2026-09-13 before any result was opened, from the Rubin lab's own crosswalk: Wolff
2025 (eLife 104764) Supplementary file 2 lists every hemibrain type with its Wolff long name
and the split-GAL4 lines built on the Franconville enhancers, and Hulse 2021 has no crosswalk
table of its own. Local copies under `data/franconville-2018/wolff-2025-*.xlsx`. The LAL
interneurons stay unmapped, since a population chosen by its PFL1 input cannot test PFL1's
output. Two asides for later: MaleCNS calls EL octopaminergic, so AMPG-E's recorded
excitation onto E-PG rides the modulatory dial in this model, and Franconville's "CPU1a" for
PF-LCre was an other-insect homology, not a type.

## Limits the paper states

Connections are not guaranteed monosynaptic. No response does not mean no connection. Full
field stimulation cannot test connections within a type and may recruit network effects.
Picrotoxin-insensitive inhibition is possible. Responses invade the whole neuron, so the
imaged region does not localise them. Ex vivo, and state-dependent.

## Committed prediction

Written before any result file was opened. `python propagation.py` at `reflexes.PARAMS`,
`SPIKES_PER_PULSE` 1, six seeds, on the 63 mapped pairs of the 76 in Supplementary file 1
(45 withheld, 13 training, 5 self). Spikes per post cell from train onset to 1 s after the
train, the seed mean, with the SD at 20 pulses. "Pre ignites" is the fraction of that pre
type's 30 runs whose network was still above 0.5 Hz at the end of the run. The drug columns
are the blocked response over the intact one at 20 pulses; `inf` is a run past the spike cap,
a brain that never stops. Log: `data/propagation-predict.log`.

| pre | post | split | 1 | 5 | 10 | 20 +- SD | 30 | 5/20 | 10/20 | pre ignites | mecamylamine | picrotoxin |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AMPG-E | E-PG | withheld | 0.05 | 0.14 | 0.14 | 0.45 +- 0.36 | 0.85 | 0.32 | 0.31 | 0% | 0.26 | inf |
| CreL-N2 | P-F3N2v | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| Delta7 | E-PG | training | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| Delta7 | IS-P | training | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| Delta7 | P-EG | training | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| Delta7 | P-EN1 | training | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| Delta7 | P-EN2 | training | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| Delta7 | P-F1N3 | training | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| Delta7 | P-F3N2d | training | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| Delta7 | P-F3N2v | training | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| Delta7 | PF-LCre | training | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| E-PG | AMPG-E | withheld | 0.84 | 2.04 | 4.82 | 7.19 +- 0.43 | 10.57 | 0.28 | 0.67 | 3% | 0.00 | inf |
| E-PG | Delta7 | withheld | 1.07 | 4.47 | 9.57 | 16.73 +- 0.55 | 25.10 | 0.27 | 0.57 | 3% | 0.00 | inf |
| E-PG | E-PG | self | 1.28 | 5.72 | 12.26 | 21.79 +- 0.84 | 32.63 | 0.26 | 0.56 | 3% | 0.93 | inf |
| E-PG | GB-Eo | withheld | 2.58 | 8.46 | 20.92 | 31.04 +- 1.94 | 46.00 | 0.27 | 0.67 | 3% | 0.00 | inf |
| E-PG | GL-N1 | withheld | 1.42 | 3.25 | 10.42 | 10.54 +- 2.07 | 14.83 | 0.31 | 0.99 | 3% | 0.00 | inf |
| E-PG | IS-P | withheld | 0.04 | 0.02 | 0.65 | 0.01 +- 0.01 | 0.01 | 3.00 | 121.00 | 3% | 0.00 | inf |
| E-PG | P-EN1 | withheld | 0.20 | 0.18 | 0.37 | 0.22 +- 0.17 | 0.23 | 0.85 | 1.69 | 3% | 0.00 | inf |
| E-PG | P-F1N3 | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 3% | nan | nan |
| E-PG | P-F3N2d | withheld | 0.00 | 0.00 | 0.00 | 0.03 +- 0.02 | 0.04 | 0.14 | 0.14 | 3% | 0.00 | inf |
| E-PG | P-F3N2v | withheld | 0.00 | 0.00 | 0.59 | 0.00 +- 0.00 | 0.00 | nan | nan | 3% | nan | nan |
| E-PG | PF-LCre | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 3% | nan | nan |
| GB-Eo | E-PG | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| GB-Eo | GB-Eo | self | 0.79 | 4.42 | 9.25 | 20.42 +- 1.66 | 31.00 | 0.22 | 0.45 | 0% | 1.00 | 1.00 |
| GL-N1 | GL-N1 | self | 0.79 | 4.42 | 9.25 | 20.42 +- 1.66 | 31.00 | 0.22 | 0.45 | 0% | 1.00 | 1.00 |
| GL-N1 | L-Ei | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| GL-N1 | L-Em | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| GL-N1 | P-EN1 | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| GL-N1 | P-EN2 | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| GL-N1 | P-F1N3 | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| GL-N1 | P-F3N2d | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| GL-N1 | P-F3N2v | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| IS-P | Delta7 | withheld | 0.00 | 0.67 | 0.81 | 1.60 +- 1.09 | 1.98 | 0.42 | 0.51 | 0% | 0.00 | inf |
| IS-P | E-PG | withheld | 0.00 | 0.63 | 0.88 | 1.77 +- 1.20 | 2.32 | 0.36 | 0.50 | 0% | 0.00 | inf |
| IS-P | P-EN1 | withheld | 0.00 | 0.36 | 0.52 | 0.97 +- 0.68 | 1.37 | 0.37 | 0.53 | 0% | 0.00 | inf |
| IS-P | P-F1N3 | withheld | 0.00 | 0.00 | 0.00 | 0.01 +- 0.00 | 0.01 | 0.33 | 0.42 | 0% | 0.00 | inf |
| IS-P | P-F3N2d | withheld | 0.00 | 0.07 | 0.11 | 0.19 +- 0.06 | 0.27 | 0.38 | 0.60 | 0% | 0.00 | inf |
| IS-P | P-F3N2v | withheld | 0.00 | 0.13 | 0.44 | 0.74 +- 1.31 | 0.77 | 0.18 | 0.60 | 0% | 0.00 | inf |
| IS-P | PF-LCre | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| L-Ei | E-PG | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| L-Ei | L-N3 | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| L-N3 | WL-L | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| P-EG | GB-Eo | withheld | 1.00 | 5.00 | 10.00 | 20.00 +- 0.00 | 30.00 | 0.25 | 0.50 | 0% | 0.00 | inf |
| P-EG | GL-N1 | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| P-EG | P-EN1 | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| P-EN1 | E-PG | training | 0.72 | 1.93 | 3.60 | 6.68 +- 0.53 | 10.10 | 0.29 | 0.54 | 0% | 0.00 | inf |
| P-EN1 | GL-N1 | training | 1.54 | 6.88 | 13.62 | 26.75 +- 1.90 | 41.08 | 0.26 | 0.51 | 0% | 0.00 | inf |
| P-EN1 | P-EG | training | 0.32 | 0.71 | 1.21 | 2.04 +- 0.37 | 3.15 | 0.35 | 0.60 | 0% | 0.00 | inf |
| P-EN1 | P-EN1 | self | 1.10 | 6.17 | 12.15 | 23.46 +- 2.14 | 35.88 | 0.26 | 0.52 | 0% | 0.87 | inf |
| P-EN1 | P-EN2 | training | 0.02 | 0.02 | 0.02 | 0.02 +- 0.02 | 0.02 | 1.00 | 1.00 | 0% | 0.00 | inf |
| P-EN2 | P-EN1 | withheld | 0.44 | 0.18 | 0.40 | 0.49 +- 0.67 | 0.62 | 0.37 | 0.81 | 23% | 0.00 | inf |
| P-F1N3 | GL-N1 | withheld | 0.00 | 0.42 | 0.42 | 2.75 +- 2.32 | 3.75 | 0.15 | 0.15 | 0% | 0.00 | inf |
| P-F1N3 | PF-LCre | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| P-F3N2d | GL-N1 | withheld | 0.00 | 0.71 | 1.62 | 2.50 +- 4.31 | 4.29 | 0.28 | 0.65 | 0% | 0.00 | inf |
| P-F3N2d | PF-LCre | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| P-F3N2v | CreL-N2 | withheld | 0.00 | 0.12 | 0.29 | 0.62 +- 0.61 | 0.83 | 0.20 | 0.47 | 0% | 0.00 | inf |
| P-F3N2v | GL-N1 | withheld | 0.00 | 2.00 | 3.62 | 6.88 +- 4.87 | 10.88 | 0.29 | 0.53 | 0% | 0.00 | inf |
| PF-LCre | L-Ei | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| PF-LCre | PF-LCre | self | 0.88 | 4.92 | 10.29 | 20.64 +- 1.59 | 30.54 | 0.24 | 0.50 | 0% | 1.00 | 1.00 |
| PF-LCre | WL-L | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| S-P | P-EN1 | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| S-P | P-F3N2v | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| S-P | PF-LCre | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |

What the matrix says, read before the results:

- E-PG's targets are Delta7 (16.7 spikes per cell at 20 pulses), ER6 (31.0), GLNO (10.5),
  EL (7.2), and almost nothing else: IS-P 0.01, P-EN1 0.22, P-F3N2d 0.03, P-F1N3, P-F3N2v and
  PFL1 zero. The PB is sparse under E-PG here, and E-PG to P-EN1 is below any threshold,
  both as the paper's text reads. E-PG to GL-N1 and E-PG to GB-Eo are the two the text does
  not name; the wiring says both are large.
- P-EN1 drives E-PG (6.7), GLNO (26.8) and P-EG (2.0); IS-P drives Delta7, E-PG and P-EN1 at
  1 to 2 spikes per cell and the PFN types under 1. Every glutamatergic and GABAergic pre
  type, Delta7, S-P, GL-N1, the ring types and L-N3, propagates nothing, the pre-registered
  miss: the recorded Delta7 to P-EN1 excitation will score as absent.
- The seed SD is a tenth of the mean or less on the strong pairs and comparable to it on the
  weak ones (IS-P to P-F3N2v 0.74 +- 1.31).
- Dose: the strong pairs are near linear in pulse count, 0.26 to 0.35 at 5 of 20 and 0.5 to
  0.67 at 10 of 20, so the model predicts no saturation at 20 pulses where the paper reports
  it.
- The E-PG train ignites the whole brain on 1 run of 30 and the P-EN2 train on 7 of 30, the
  bistable state of `research/ignition-and-taste-path.md`; an ignited run counts every post
  type.
- Mecamylamine removes every propagated response: 0.00 on every pair with an intact response,
  the self pairs at 0.87 to 1.00. Picrotoxin saturates the brain under every cholinergic pre
  type except PFL1 (the E-PG, P-EG, P-EN, IS-P and PFN trains all pass the spike cap), and
  changes nothing under the inhibitory pre types. So the model predicts every mecamylamine
  ratio well below 1 and every picrotoxin ratio far above 1, including the E-PG-presynaptic
  pairs, where "unmasking" is predicted as saturation.
