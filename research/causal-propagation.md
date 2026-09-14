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

## Results

`python build_propagation.py` (70 pairs in `stats_per_pair.csv`, 57 map: 39 overlapping, 13
non-overlapping, 5 self; 6 of the 76 design pairs have no result), then `python propagation.py
--fit` and `python propagation.py`, `data/propagation-fit.log` and `data/propagation.log`.

The fit is flat. On the 10 excitatory-or-none training pairs every `SPIKES_PER_PULSE` in the
grid gives balanced accuracy 0.667 and Spearman 0.307, since the responses scale with the
stimulation and the ranks do not move, so the tie keeps the committed 1. `CALCIUM` is 0.0715
integNorm per spike per cell, the self pairs' median 1.43 over 20 spikes, and `THRESHOLD`
0.312. The threshold cannot reproduce `signif1`: significant pairs run from integNorm 0.027
to 6.9 and non-significant ones up to 0.21, because the paper's call also weighs the
between-fly correlation.

Withheld, 40 pairs with a recording, 32 excitatory or none:

| model | balanced accuracy | Spearman |
|---|---|---|
| LIF at PARAMS | 0.658 | 0.582 |
| mixed null | 0.636 | 0.166 |
| within-type null | 0.658 | 0.607 |
| synapse count per post cell | 0.589 | 0.496 |

The LIF is above the synapse-count model and the mixed null on balanced accuracy, by one
pair over the null, and ties the within-type null, which also matches its Spearman: the assay
is type-level, as the Shiu held-out assays were. The mixed null keeps the E-PG to ER6, E-PG
to GLNO and P-EG to ER6 responses at full size, since those post types are small and the
block shuffle leaves their in-strength, and loses E-PG to Delta7 and every IS-P response,
which is where its Spearman goes.

What holds: E-PG to Delta7, ER6 and GLNO, P-EG to ER6, the sparse PB under E-PG (IS-P, P-EN1,
the three PFN types and PFL1 all under threshold, recorded not significant, so the
E-PG-presynaptic claim is 6 of 7 with the 7th an inhibitory pair), and 17 of the 18 recorded
non-responses.

What fails, in order of size:

- IS-P onto the PB columnar types: five recorded responses, P-F3N2d the largest in the
  withheld set at 2.57, E-PG 0.58, P-EN1 0.97, P-F1N3 0.49, P-F3N2v 0.055, predicted at
  0.0004 to 0.13, 5 to 200 times too small. IS-P has 48 to 55 synapses per PFN cell and 51
  per P-EN1 cell, so 31 cells firing together put about 5.7 mV of peak drive on a cell with
  a 7 mV threshold; the model sits just under. These cells have 1,100 to 2,300 input
  synapses against the GF's 16,000 the per-synapse strength is anchored to, so the size
  rule at identity is the first suspect. IS-P to E-PG has one synapse per E-PG cell and
  still responds in the fly.
- The recorded inhibition, eight withheld pairs, all predicted 0, the pre-registered miss.
  GL-N1 to L-Ei is recorded as excitation from a GABAergic type and is also 0.
- AMPG-E to E-PG: recorded 0.027 and significant, predicted 0.032, the same size, below the
  threshold. E-PG to AMPG-E: predicted 0.51, recorded 0.027 and not significant. EL is
  octopaminergic here.
- Dose: the model is near linear in pulse count, 0.27 at 5 of 20 and 0.5 to 0.67 at 10 of
  20 (E-PG to GLNO 0.99, one ignited run), where E-PG to Delta7 and P-EG to ER6 saturate by
  10 pulses in the fly (0.97, 1.56) and E-PG to ER6 does not (0.45).

Drugs, 20-pulse prediction against runs mostly at 30 pulses:

- Mecamylamine, 13 mapped pairs: predicted 0 on every pair with an intact response. Recorded
  0.02 to 0.43 on ten pairs (E-PG to Delta7 0.02, GLNO 0.19, ER6 0.40; P-EN1 to E-PG 0.23; IS-P
  to P-EN1 0.43), and above 1 on three: IS-P to P-F1N3 1.04, P-EG to ER6 1.22, P-EN1 to GLNO
  1.95, from 3 to 4 flies each. Right side of 1 on 10 of 13.
- Picrotoxin, 13 mapped pairs: the model saturates under every cholinergic pre type and EL,
  predicted infinite on 7 pairs, and changes nothing under the inhibitory pre types, 0 over
  0 on 6. Recorded 0.03 to 0.90 on all 13, negative on two: the fly's responses shrink or
  hold under picrotoxin, the inhibitory dips halve (GL-N1 to P-EN1 0.57, P-EN2 0.56), and
  nothing unmasks under E-PG (IS-P 0.12, P-EN1 -0.26, P-F1N3 0.44). Right side of 1 on 0 of 13.

Verdict: 7b does not pass. The first criterion holds, the LIF above both references on
balanced accuracy, narrowly; the second fails on every picrotoxin pair and three
mecamylamine pairs. The two findings that outrank the pair-level misses are the drug ones.
Removing the fast inhibitory edges makes this brain explode under any cholinergic train,
where the ex vivo fly holds its responses at 10 uM picrotoxin, so the model's stability
rests on GABA and glutamate synapses in a way the fly's does not; the fly has
picrotoxin-insensitive inhibition (GABA-B), adaptation and depression, and this model runs
its depression rule at identity. Even intact, the E-PG train ignites the whole brain on 1 of
30 runs and the P-EN2 train on 7 of 30, the bistable state of
`research/ignition-and-taste-path.md`, now reached from the central complex. Diagnosis
order from the plan: sign is not the fault here (every miss has the right sign or is the
pre-registered inhibition), baseline activity is the inhibition miss, and the picrotoxin
explosion is a stability mechanism before any wireless layer.

## Observation model

Read from the eLife text, figure legends and reviews on 2026-09-13 for step 8a, after
Astra's items 4 and 5 (`docs/handoffs/2026-09-13-step7-read-astra.md`). Items from the
Methods came through a summariser, three passes agreeing, and are marked [M].

- **Stimulation.** CsChrimson, 590 nm LED through the objective, 2 ms pulses at 30 Hz, about
  50 uW/mm2 out of the objective [M], trains of 1 to 30 pulses, four repeats per run, runs 2
  minutes apart. Nothing in the paper counts spikes per pulse or the fraction of cells
  recruited; the only efficacy check is that self-stimulation pairs always respond. The
  reviewers raised recruitment only as whole-population activation being unnatural.
- **Readout.** GCaMP6m at 920 nm. dF/F0 = (F - F0) / (F0 - B), B the dimmest 10% of pixels
  of the average image, F0 the median of the ROI in the dimmest 3% of frames of the whole
  experiment [M], so F0 is global and a run's baseline sits above it. Per run: peak, time to
  peak, integral from onset to peak, half-decay, baseline; `integNorm` is the integral over
  the baseline fluorescence, `integNormScaled` that over the largest measured. Per pair the
  median over runs. A pair is significant by the Mahalanobis distance of (scaled integral,
  between-fly correlation) from the non-overlapping pairs under a robust covariance, bootstrap
  99% [M]; the sign is the integral's.
- **Dose.** Both excitatory and inhibitory responses tend to saturate at 20 pulses (Fig 4
  supp 4). No numbers in the text; the curves are in `stats_per_pair.csv` per pulse count.
- **Drugs.** Mecamylamine 50 uM, picrotoxin 10 uM, perfused 3 minutes then washed, 30-pulse
  runs every 2 minutes from 4 minutes before the drug; before, during (6 to 11 minutes) and
  after are compared graphically, no test [M]. Picrotoxin usually raises the baseline, which
  raises the inhibitory driving force and partly balances the block (Fig 4 supp 3), and
  picrotoxin-insensitive inhibition is left open. Drugs were applied only where large
  responses had been seen.
- **Baseline.** The fluorescence baseline fluctuates spontaneously in most types, which is
  what makes inhibition visible as a dip; P-EG and PF-LCre fluctuate least. Integral and
  baseline correlate mildly even on excitatory pairs (Fig 3 supp 3).

So three things in the 7b table are readout, not synaptic strength: one spike per pulse is
an assumption the self pairs cannot separate from the calcium scale; the calcium scale is
linear where the fly saturates by 20 pulses; and the drug ratios were predicted at 20 pulses
against runs at 30. The IS-P misses are misses of the predicted observable until those are
resolved.

## After 8a

The readout, the censoring and the drugs changed; the model and the stimulation did not.
`python propagation.py --fit` and `python propagation.py` at `PARAMS`, six seeds,
`data/propagation-fit-8a.log` and `data/propagation-8a.log`.

- **The readout saturates.** Predicted integNorm is `A s / (s + s_half)` over `s` spikes per
  cell, fit on the five self pairs at all five pulse counts, 25 points: A 2.86, s_half 21.9
  spikes per cell, R2 0.56. The self curves saturate at different heights (E-PG 32 spikes at
  30 pulses reads 1.4 integNorm, P-EN1 36 spikes 2.3), and one amplitude for every indicator
  expression is what the 0.56 says. `THRESHOLD` refit on the training pairs: 0.456.
  `SPIKES_PER_PULSE` stays 1: at 0.5, 1, 2 and 4 the training balanced accuracy is 0.667 and
  the Spearman 0.307 every time, R2 0.59, 0.56, 0.51, 0.53, so the self curves cannot separate
  the spikes a pulse forces from the half point, as the plan said.
- **The withheld score is unchanged**, balanced accuracy 0.658 and Spearman 0.582, the mixed
  null 0.636 and 0.166, the within-type null 0.658 and 0.607, the synapse count 0.589 and
  0.496: a monotone readout with a refit cut moves no rank and no call. IS-P onto the PB
  columnar types is still 5 to 100 times too small in the readout's units (IS-P to P-F3N2d
  0.024 against 2.57).
- **Nothing is infinite.** A run past a cap keeps its records and prints as `> x`. The E-PG
  train ignites the brain on 1 of 30 intact runs as before, now as a censored count on that
  seed rather than an infinity over the pair.
- **Picrotoxin at the GABA-B share still explodes the brain.** Keeping 0.43 of every GABA
  weight and none of glutamate, at the recorded 30 pulses, every cholinergic and the EL train
  is censored: E-PG, P-EG, P-EN1, P-EN2, IS-P, the three PFN types and AMPG-E, 100% of runs,
  so every picrotoxin ratio on a responding pair is a bound above 2 to 9,000 where the fly's
  ratios are 0.03 to 0.90. The inhibitory pre types are unchanged at 0. The full deletion,
  its own row, censors the same nine pre types and none of the inhibitory ones. So the
  explosion is not the GABA-B share; the model's stability rests on the fast inhibition in a
  way the fly's does not, as 7b concluded, and 8b's baseline and 8c's conductances are the
  mechanisms this table waits on.
- **Mecamylamine is unchanged**: 0 on every propagated pair, self pairs at 0.86 to 1.00;
  recorded 0.02 to 0.43 on ten pairs and above 1 on three.

The dose ratios at 5 and 10 of 20 pulses are the same spike counts as before, near linear;
the readout's saturation enters only through the absolute integNorm.

## After 8d

`python -u propagation.py` at the step-8 `PARAMS`, six seeds, `data/propagation-8d.log`, the
conductance class from its baseline. The inhibitory-pair prediction and the score are in one
run, so this is a score, not a committed prediction.

- **Withheld pairs:** balanced accuracy 0.656 and Spearman 0.450 against the mixed null's
  0.500 and 0.004, the within-type null's 0.656 and 0.492, the synapse count's 0.589 and
  0.496. The LIF is above both references by a wider margin than at 7b, because the mixed
  null lost its responses at this gain while the real wiring kept E-PG to Delta7 (19.8
  spikes per cell at 20 pulses), E-PG to ER6 (29.5) and P-EG to ER6.
- **The nine recorded inhibitory pairs, and GL-N1 to L-Ei, read 0:** at gain 0.049 the post
  types are silent at baseline, so a suppression has nothing to take away. Suppressibility
  needs a baseline that fires the central-complex types, which this gain does not.
- **Nothing is censored intact or under a drug.** Picrotoxin at the GABA-B share leaves the
  brain under its cap: E-PG to Delta7 reads 33.7 against 27.1 intact, ratio 1.24, and E-PG to
  ER6 1.18. Neither pair has a recorded picrotoxin ratio; 0.02 and 0.40 are their recorded
  mecamylamine ratios, not picrotoxin's (Astra's correction,
  `docs/handoffs/2026-09-13-step8-read-astra.md`). The recorded picrotoxin pairs that the model
  also responds on are E-PG to P-EN1, model 2.27 against -0.26, and IS-P to Delta7 against
  -0.17, so the sign disagreement is real on those, and the comparison is still between a
  baseline-subtracted spike ratio and a baseline-normalised fluorescence integral under a drug
  that raises the baseline; the per-run CSV carries baseline and unnormalised integral columns,
  so the observation model can be checked before the network is. Mecamylamine removes every
  propagated response, as before.
- **The deletion censors one seed in six for every pre type, inhibitory ones included:** that
  seed's baseline ignites on its own (the gate's rest check, 0.52 Hz on seed 2), so the
  stress test reads the baseline's instability, not the train's.
- IS-P onto the PB columnar types is 0 to 0.02 spikes per cell, the same miss as 7b at a
  different gain; the E-PG train ignites 10% of runs, P-EN2 7%.

## At the frozen model

`python physiology.py` at `reflexes.PARAMS`, the class defaults at gain 0.0565 (15a's phase
B), six seeds, `data/physiology-15a-B.log`: balanced accuracy 0.699 on the withheld pairs
against 0.658 at 7b and 0.656 after 8d, Spearman 0.475, IS-P misses 3 of the columnar
pairs, picrotoxin censored on 6 of 6 seeds (the GABA and glutamate edges removed still
saturate the brain under any cholinergic train), and neither the E-PG nor the P-EN2 train
ignites a run (0% against 8d's 10% and 7%): the brain at rest is quieter and the trains
propagate further.
