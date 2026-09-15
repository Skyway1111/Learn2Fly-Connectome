# Causal-propagation protocol and observation model

Franconville, Beron and Jayaraman 2018 measures identified central-complex perturbations.
The [committed matrix](propagation-predictions.md) and [results](propagation-results.md)
preserve the original prediction/evaluation boundary.
Primary source: [eLife 37017](https://elifesciences.org/articles/37017).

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

## Observation model

Read from the eLife text, figure legends and reviews on 2026-09-13 for step 8a, after the independent protocol review. Items from the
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

## Current simulation and scoring

`design` reads design separately from response data. Self pairs calibrate readout.
Pairs with Delta7 or P-EN1 presynaptic are training; other mapped pairs were initially withheld.
The 76 design pairs become 70 recorded pairs, 57 mapped: 39 overlapping, 13 non-overlapping,
five self. Forty withheld pairs have recordings, 32 excitation or nonresponse for the headline score.

`train` gives 2 ms prescribed central-cell spike pulses at 30 Hz with `driven=True`.
`predict` runs one job per pre type, pulse count and seed, reading every mapped post type.
The train starts at `T0_MS=500` and the run ends `AFTER_MS=1500` after it.
`respond` subtracts baseline count scaled to the onset-to-`READ_MS=1000`-after window.
Self-stimulation counts are stochastic and may include recurrence, not exactly pulse count.

`readout` uses `A*s/(abs(s)+s_half)`.
`SATURATION=(2.8559,21.8742)` comes from self curves; `THRESHOLD=0.4557` from training pairs.
`SPIKES_PER_PULSE=1` retains `SWEEP=(0.5,1,2,4)` because efficacy and calcium scale are
not separately identified. `print_score` reports balanced accuracy, Spearman, inhibitory rows,
dose and drugs. The synapse-count comparator fits its threshold on the same training pairs.
`matrix` aggregates seed mean and SD, with any censored seed flagged.
A launch uses `BATCH=64` to preserve the shared event and record budgets.

`DRUG_PULSES=30` matches the experiment. Mecamylamine removes acetylcholine outputs.
Picrotoxin keeps `GABA_B_SHARE=(0.6-0.3)/(1-0.3)` of GABA weights and removes glutamate.
That is transmitter scaling based on an APL assay, not receptor-selective GABA-B kinetics
in each central-complex family. `DELETION` is a separate full-inhibition removal stress test.
Acute blocks keep reference leaks. Censored counts and ratios are bounds, not infinity.

## Limits to causal attribution

Experimental significance includes reliability; a threshold on model amplitude cannot
reproduce it exactly. IS-P's error is in the predicted observable until stimulation, baseline
and calcium conversion are constrained. A GABAergic source with excitatory polysynaptic
response permits disinhibition or rebound without reversing transmitter action.

Drug ratios divide baseline-subtracted spike counts. The experiment divides a
baseline-normalized fluorescence integral. A monotone saturation of a single positive evoked
count cannot reverse ordering. Baseline-dependent occlusion needs baseline as an input.
`stats_per_run.csv` includes baseline and unnormalized integral for this check.
No generic calcium-per-spike conversion is validated across all types.

Later mechanism choices reused these initially withheld rows. Those uses are development
evidence. A new condition after a freeze is needed for another independent validation.
