# Shiu experimental assays and identifier mapping

Source: [Shiu et al., Nature 2024](https://www.nature.com/articles/s41586-024-07763-9),
`data/shiu-2024/supp_tables.xlsx` and `sez_neurons.pickle`.
Only experimental ground truth enters `data/shiu-2024/heldout.parquet`.
Shiu-model outputs below are comparison predictions, not biological firing-rate targets.
`build_heldout.py` constructs the mapped benchmark.

## What the 164 are

| Prediction class | n | Ground truth | Usable here |
|---|---|---|---|
| Split-GAL4 SEZ types sufficient for proboscis extension (Fig 2, Supp Table 3) | 106 | fraction of flies extending under CsChrimson, column "MN9 Optogenetic Activation" | yes: 99 types map, 13 of the 14 positives |
| Sugar-circuit types respond, sufficient, required (Fig 1, Supp Table 2) | 24 | Shiu, Sterne et al. 2022 imaging and silencing | required: yes, 9 types, 6 required, Fdg contested and excluded |
| Bitter and Ir94e aversion at 50 mM and 1 M sucrose (Fig 3, Supp Table 9A) | 4 | PER counts, n = 26-32 | Ir94e rows yes. Bitter rows are already in the fit |
| Water-responsive and water-required types (Fig 4, Supp Tables 5-6, 9B) | 21 | imaging, GtACR1 PER | no: Shiu's 18 water GRNs are v783 `LB3`, our sugar set, and MaleCNS has no water subtype |
| JON grooming circuit (Fig 5, Supp Tables 7-8) | 7 | Hampel 2015 plus calcium imaging | yes: aBN1, aDN1, aDN2 and the JO types all map |

## Mapping into MaleCNS

| Shiu set | v783 cell types | MaleCNS |
|---|---|---|
| sugar GRNs (21) | LB3 | LB3a-d, 77 cells |
| bitter GRNs (21) | LB1c, LB1a,LB1d, LB1b | LB1a-d, 38 |
| Ir94e GRNs (18) | LB1e 11, LB2a-b 4, LB2c 3 | LB1e, 19 |
| water GRNs (18) | LB3 17, LB2d 1 | by output fingerprint (below) |
| JO-CE (70) | JO-EV1 to EV6, JO-ED1, JO-ED2, JO-CL, JO-CM, JO-CA1, JO-CA2 | by `flywireType` |
| JO-F (60) | JO-FV 47, JO-FD1 5, JO-FD2 6 | by `flywireType` |
| aBN1, aDN1, aDN2 | SAD093, DNg62, DNge078 | 2 cells each |
| MN9 | CB0701 | MN9, 2 |
| split-GAL4 screen (106 types) | 99 map through `cell_type`. bamboo, gallinule, meteor, Salivary_MN13, TH_VUM have no v783 id. vice, weaver have no MaleCNS match | 27 also carry a `synonyms` entry |

Ground-truth columns. Supp Table 3 col 1, PER fraction, 14 types above 0: roundup, G2N_1,
FMIn, TH_VUM, usnea 1.0; rattle 0.9; Fdg, bract 0.8; diatom, phantom 0.6; clavicle, tentacular
0.5; sink_sync 0.2; marge 0.1. Supp Table 2 col 5, required for sugar PER: Clavicle, FMIn,
G2N-1, Rattle, Usnea, Zorro yes; Bract, Phantom, Roundup no; Fdg carries Flood 2013's yes beside
Shiu 2022's no, and `build_heldout.required_call` excludes it. Supp Table 9A, Ir94e > Chrimson:
3 of 26 flies extend at 50 mM sucrose, 20 of 26 at 1 M; bitter: 3 of 30 and 5 of 30. Supp
Table 8, 150 Hz JO-CE in Shiu's model: aBN1 50.8 Hz, aDN1 13.4, aDN2 19.0; 150 Hz JO-F: aBN1
1.2, aDN1 0, aDN2 0, with the paper's imaging confirming aBN1 responds to JO-CE and not JO-F.

Shiu's rules, reused: extension predicted when MN9 fires at all; required when silencing a
type's outputs leaves MN9 at or under 80% of control. Shiu's own model scored 101 of 106 on the
screen at 50 Hz, 6 of 10 on required, 4 of 4 on aversion, 7 of 7 on grooming.
Supp Table 3's 50 Hz MN9 columns, scored here on the 99 mapped types (either MN9 fires),
read 9 of 13 positives and 83 of 86 negatives, balanced 0.829; the step-20 reference reads
0.538 with MN9 at 0 Hz under 12 of 13 positives (`data/heldout-20.log`). Checked 2026-11-02.

## Traps found

- The screen's positives are 14 of 106. Plain accuracy rewards a brain that never fires MN9
  with 87%. Score the screen by balanced accuracy.
- Supp Table 3 has MN9 left and right model columns. The behavioural column is one number per type.
- Supp Table 2 col 5 holds two studies in one cell for Fdg, and `startswith("Yes")` scored it
  required.
- `pd.read_csv` on the v783 annotations TSV with a `usecols` subset raises IndexError in
  pandas 3.0. Read with `dtype=str, low_memory=False`.

## Scoring implementation

The set has 113 conditions: screen 99 with 13 positives, required 9 with six, grooming three
with two, and Ir94e two with one (`data/build-heldout-contested.log`). At the step-14 model it
reads a mean balanced accuracy of 0.530 on five of six seeds and 0.510 on one, required 0.583
(`data/heldout-contested.log`). The 114-condition set, with Fdg scored as required, read 0.516
and 0.522 in the physiology logs.
The builder maps v630 IDs through v783 `cell_type`, then `flywireType` to MaleCNS `type`.
The ten silencing types use `synonyms`. Unmapped cases stay excluded with counts reported.

`heldout.score(c,p,seed)` returns assay, condition, expected, predicted and numerical value.
Screen uses 50 Hz, grooming 150 Hz, and Ir94e 100 Hz.
Central activation uses `driven=True`: prescribed spikes plus permitted intrinsic spiking,
not a simulated opsin conductance.

Screen and grooming trials last 600 ms. Stimulation and readout span 100 to 600 ms.
A positive response means any readout spike.
Required and Ir94e trials last 1000 ms, with sugar from 200 to 800 ms and readout at 250 to 800.
Required output must be at most 80% of control. Ir94e halving uses 20 or 100 Hz sugar.
A silent control gives an undefined ratio and cannot support a suppression claim.
`BATCH=32` avoids exhausting the shared event slice in crowded high-rate grooming runs.
Any censored assay raises `OverflowError`.

`summary` averages sensitivity and specificity within assays, then averages assays.
The 99-row screen does not outweigh the three-row grooming assay by sample count.
Report individual assays beside the aggregate. Three simulation seeds are not three animals.

## Independence and biological limitations

`fit.py` does not numerically optimize these assays. Using their failures to select
later mechanisms still makes them development evidence.
[Fit history](fit-history.md), [structural fits](structural-fit.md) and [loom fit](loom-fit.md)
identify the original training and initially unseen seeds.

Shiu distinguishes Phantom and Tentacular's basal-inhibition problem from a neuropeptide
explanation for Usnea. A generic background increase does not explain all three.
A screen or grooming call compares the readout with a blank run on the same seed, which shares its
background raster (`heldout.fires`). Where the blank is silent this is the any-spike rule, as in
Shiu's model, which has no spontaneous activity. Otherwise one spontaneous spike is no response.
Shiu's model on this mapping, arm by arm against the reference, is in [matched arms](matched-arms.md).
A forced output baseline cannot demonstrate suppression by network inputs.

Water and sugar separate by output fingerprint (`build_grn_modality`, `grn-modality.parquet`):
each LB3 cell's outputs onto Usnea, G2N-1, Zorro, Phantom, Clavicle, Fudog and the rest are called
by their multinomial log-likelihood ratio under the pooled profiles of Shiu's labelled FlyWire
cells. Water cells favour Fudog (7.1% against 0.6%), Phantom (7.9 against 2.1) and Usnea (7.6
against 4.0); sugar cells favour G2N-1 (5.1 against 1.9).
- **The calls:** all 17 LB3a cells call water (median 0.27 nats per synapse), and 12 of LB3b–d's 60
  do so weakly (within ±0.17). That is 29 of 77, against 18 of 39 labelled cells.
- **Checks** (one of Shiu's 21 sugar ids is absent from v783): leave-one-out on the 38 labelled
  cells calls 36 right, pooled or equal-weight. Without the Usnea, Phantom and Fudog features it
  calls 21 (pooled) and 30 (equal-weight), and the calls spread across LB3b–d, so the split rests
  on the destinations under test. A bootstrap over labelled neurons keeps all 17 LB3a calls stable
  and leaves 7 of LB3c–d unstable. MaleCNS's 5 LB2d cells call sugar. No MaleCNS annotation names
  a modality. LB3a alone and the full calls are an uncertainty arm, not a choice.
- **Status:** a derived mapping, not adopted ([receptor boundary](receptor-boundary.md)). Every sugar stimulus still drives all of LB3a–d.
  Until one is adopted, no stimulation of LB3 is an independent water test.
The model's quoted JO rates in Supp Table 8 are not recorded firing rates.

## Name normalization

The split-GAL4 pickle has `Asteroid` where Supp Table 3 has `asteroid`.
`build_heldout.py` matches lowercase names. Preserve that normalization when rebuilding.
The nominal 164 includes several categories and overlapping biological questions;
it must not be reported as 164 new independent mapped experiments.
