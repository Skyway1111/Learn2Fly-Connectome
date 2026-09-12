# Shiu 2024 predictions as a held-out set for MaleCNS

Researched 2026-09-12. Source: Nature 634:210 supplementary tables, `data/shiu-2024/supp_tables.xlsx`,
and the model repo's `sez_neurons.pickle`, both downloaded per `research/data-sources.md` section
2b. The paper's "164 predictions, 91% correct" (Supp Table 10) decompose as below. Only rows
whose ground truth is an experiment, not the Shiu model, can serve as held-out. Neuron IDs in
the tables are FlyWire v630. They map to MaleCNS through v783 `cell_type` in the Schlegel
annotations, then `flywireType` in `neurons.parquet`.

## What the 164 are

| Prediction class | n | Ground truth | Usable here |
|---|---|---|---|
| Split-GAL4 SEZ types sufficient for proboscis extension (Fig 2, Supp Table 3) | 106 | fraction of flies extending under CsChrimson, column "MN9 Optogenetic Activation" | yes: 99 types map, 13 of the 14 positives |
| Sugar-circuit types respond, sufficient, required (Fig 1, Supp Table 2) | 24 | Shiu, Sterne et al. 2022 imaging and silencing | required: yes, 10 types, 7 required |
| Bitter and Ir94e aversion at 50 mM and 1 M sucrose (Fig 3, Supp Table 9A) | 4 | PER counts, n = 26-32 | Ir94e rows yes. Bitter rows are already in the fit |
| Water-responsive and water-required types (Fig 4, Supp Tables 5-6, 9B) | 21 | imaging, GtACR1 PER | no: Shiu's 18 water GRNs are v783 `LB3`, our sugar set, and MaleCNS has no water subtype |
| JON grooming circuit (Fig 5, Supp Tables 7-8) | 7 | Hampel 2015 plus calcium imaging | yes: aBN1, aDN1, aDN2 and the JO types all map |

## Mapping into MaleCNS

| Shiu set | v783 cell types | MaleCNS |
|---|---|---|
| sugar GRNs (21) | LB3 | LB3a-d, 77 cells |
| bitter GRNs (21) | LB1c, LB1a,LB1d, LB1b | LB1a-d, 38 |
| Ir94e GRNs (18) | LB1e 11, LB2a-b 4, LB2c 3 | LB1e, 19 |
| water GRNs (18) | LB3 17, LB2d 1 | not separable |
| JO-CE (70) | JO-EV1 to EV6, JO-ED1, JO-ED2, JO-CL, JO-CM, JO-CA1, JO-CA2 | by `flywireType` |
| JO-F (60) | JO-FV 47, JO-FD1 5, JO-FD2 6 | by `flywireType` |
| aBN1, aDN1, aDN2 | SAD093, DNg62, DNge078 | 2 cells each |
| MN9 | CB0701 | MN9, 2 |
| split-GAL4 screen (106 types) | 99 map through `cell_type`. bamboo, gallinule, meteor, Salivary_MN13, TH_VUM have no v783 id. vice, weaver have no MaleCNS match | 27 also carry a `synonyms` entry |

Ground-truth columns. Supp Table 3 col 1, PER fraction, 14 types above 0: roundup, G2N_1,
FMIn, TH_VUM, usnea 1.0; rattle 0.9; Fdg, bract 0.8; diatom, phantom 0.6; clavicle, tentacular
0.5; sink_sync 0.2; marge 0.1. Supp Table 2 col 5, required for sugar PER: Clavicle, Fdg, FMIn,
G2N-1, Rattle, Usnea, Zorro yes; Bract, Phantom, Roundup no. Supp Table 9A, Ir94e > Chrimson:
3 of 26 flies extend at 50 mM sucrose, 20 of 26 at 1 M; bitter: 3 of 30 and 5 of 30. Supp
Table 8, 150 Hz JO-CE in Shiu's model: aBN1 50.8 Hz, aDN1 13.4, aDN2 19.0; 150 Hz JO-F: aBN1
1.2, aDN1 0, aDN2 0, with the paper's imaging confirming aBN1 responds to JO-CE and not JO-F.

Shiu's rules, reused: extension predicted when MN9 fires at all; required when silencing a
type's outputs leaves MN9 at or under 80% of control. Shiu's own model scored 101 of 106 on the
screen at 50 Hz, 6 of 10 on required, 4 of 4 on aversion, 7 of 7 on grooming.

## Traps found

- The screen's positives are 14 of 106. Plain accuracy rewards a brain that never fires MN9
  with 87%. Score the screen by balanced accuracy.
- Supp Table 3 has MN9 left and right model columns. The behavioural column is one number per type.
- `pd.read_csv` on the v783 annotations TSV with a `usecols` subset raises IndexError in
  pandas 3.0. Read with `dtype=str, low_memory=False`.
