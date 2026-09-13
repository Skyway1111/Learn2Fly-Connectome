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
| GL-N1 | 76E11 | GLNO | 4 | GABA | high, 2 per side and inhibitory as recorded |
| PF-LCre | 84H05 | PFL3 | 24 | ACh | medium, CPU1a |
| P-F3N2d | 87G07 | PFNd | 40 | ACh | medium, NO2 dorsal |
| P-F3N2v | 67D09 | PFNv | 20 | ACh | medium, NO2 ventral |
| P-F1N3 | 85H06 | PFNm_a, PFNm_b, PFNp_a to e | 338 | ACh | low, NO3; 32 per side recorded against 169 here |
| L-N3 | 12G04 | LNOa | 2 | glutamate | medium, NO3 anterior |
| CreL-N2 | SS04420 | LCNOp or LCNOpm | 2 | glutamate | low |
| GB-Eo | 18A05 | ER6 | 4 | GABA | medium, 2 per side, gall, inhibitory as recorded |
| L-Ei | 75H04 | ER3 family | 155 | GABA | low, inner ring, subtype open |
| L-Em | 32A11 | ER4m or ER2 | | GABA | low, middle ring |
| AMPG-E, EFBG, IMPL-F | 17H12, 12C11, 49H05 | none found | | | unmapped |
| SMPL-L, SMPL-L2, WL-L, L-Cre | 72H06, SS02615, 26B07, 31A11 | LAL0xx, unresolved | | | unmapped |

Hulse 2021's supplementary tables carry the Wolff-to-hemibrain crosswalk and the ring-neuron
nomenclature; the low rows are resolved there before any pair is scored, never from the
results. The LAL interneurons are not mapped by wiring, since a population chosen by its
PFL3 input cannot test PFL3's output.

## Limits the paper states

Connections are not guaranteed monosynaptic. No response does not mean no connection. Full
field stimulation cannot test connections within a type and may recruit network effects.
Picrotoxin-insensitive inhibition is possible. Responses invade the whole neuron, so the
imaged region does not localise them. Ex vivo, and state-dependent.
