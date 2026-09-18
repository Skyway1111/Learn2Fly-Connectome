# Recurrent routes and receptor atlas evidence

Reference to the named historical models. Simulation outputs remain as run.
[Interpretation and unresolved tests](methods-and-candidates.md).

## The route audit: recurrent excitatory loops, their papers, and the atlases' receptor prior

Step 9f classified recurrent excitatory routes in the graph and compared their modeled
transmission with recordings and receptor-expression priors. Recurrent-route errors were
one contributor to failed benchmarks; stimulus, observation and dynamics errors also occurred.

## The loop table

`python -m learn2fly.olfaction.routes`, `data/routes.log`. Per type and per class, the within-group excitatory
synapses per cell (edges signed positive with both ends in the group, over the group's cells),
their share of the group's excitatory input, the rule's median input resistance, and the
product, the mV a unit rate of the group makes on itself up to `G_SYN` and `tau_s`. Rows
above 200 synapses per cell and 4 cells; 13 reciprocal pairs and triplets (GNG117, DNg33,
GNG040 and the like, 2 cells each at 600 to 950 synapses per cell) are left out as pairs, not
population loops.

| type | cells | syn/cell | share | R GOhm | GOhm.syn | licence |
|---|---|---|---|---|---|---|
| lLN1_bc | 30 | 2,895 | 0.37 | 2.00 | 5,791 | eLN. Yaksi and Wilson 2010: eLN-to-PN electrical, eLN-to-iLN cholinergic. Huang 2010: eLN-to-eLN reciprocal, mechanism unstated. `ROUTES` zeroes the two cholinergic limbs; open: a paired eLN-eLN recording for the constant |
| LgAG1 | 25 | 352 | 0.96 | 9.61 | 3,384 | optic lobe, step 11's graded units; open |
| KCg-m and the six other KC types | 129 to 1,342 | 207 to 309 | 0.46 to 0.57 | 10.0 | 2,073 to 3,092 | Manoim 2022's assayed KC axonal compartments support excluding fast nicotinic excitation there; the class-wide `ROUTES` zero (9a) is a modeling generalization, with calyx contacts requiring separate evidence |
| WG4 | 96 | 216 | 0.63 | 10.13 | 2,189 | open |
| PFNa, PFNv, PFNd | 58, 20, 40 | 251, 452, 203 | 0.70, 0.72, 0.49 | 7.0, 3.8, 3.5 | 1,750, 1,728, 699 | the central-complex columnar loop: Turner-Evans 2017's P-EN activity and Seelig and Jayaraman 2015's resting bump held by Delta7; open, the resting bump as the target |
| ORN_DP1m, TRN_VP3a, SNta13 | 31, 6, 6 | 315, 222, 218 | 0.77, 0.53, 0.54 | 5.0, 5.3, 3.7 | 1,583, 1,177, 812 | sensory terminals (`lif.terminals`): their own inputs never fire them, so the loop is moot |
| FR1 | 18 | 483 | 0.47 | 2.84 | 1,374 | open: no recording of FR1's within-type transmission |
| PEN_b(PEN2), PEN_a(PEN1), EPG | 22, 20, 46 | 283, 272, 250 | 0.30, 0.27, 0.20 | 3.3, 2.5, 2.3 | 934, 686, 574 | the columnar loop, as PFN |
| LC17, LPLC2 | 353, 185 | 283, 250 | 0.25, 0.17 | 2.8, 2.4 | 801, 587 | optic lobe; LPLC2 is the encoder's forced cell under the loom |
| vMS12_a, IN19B040, INXXX149, lLN2X12, IN10B011, INXXX239 | 4 to 11 | 225 to 632 | 0.05 to 0.32 | 1 to 3 | 395 to 710 | open |

| class | cells | syn/cell | share | R GOhm | GOhm.syn | licence |
|---|---|---|---|---|---|---|
| ol_intrinsic | 89,274 | 233 | 0.92 | 15.4 | 3,583 | open; step 11's graded units |
| cb_intrinsic | 23,538 | 587 | 0.65 | 5.3 | 3,079 | pools every central type; read the type rows |
| Kenyon_Cell | 4,064 | 284 | 0.63 | 10.0 | 2,839 | Manoim 2022, `ROUTES` zero |
| CX | 2,950 | 424 | 0.81 | 5.8 | 2,459 | the columnar loop, open |
| vnc_intrinsic | 13,151 | 391 | 0.54 | 5.8 | 2,271 | open |
| ALLN | 420 | 985 | 0.27 | 2.0 | 1,970 | as lLN1_bc; the GABA and glutamate LNs' routes are the fast conductance |
| ascending_neuron, descending_neuron | 1,846, 1,314 | 210, 301 | 0.16, 0.14 | 3.5, 2.1 | 729, 644 | open |

The eLN row has the largest tabulated population-loop proxy: 5,791/3,384 = 1.71 times
the next type, LgAG1. This ranking excludes the small pairs and triplets listed above.
Silencing probes implicated the eLN routes in this model's lobe ignition.
Other candidates include the KC loop, the central-complex types that ignited at 1/2 of
the physiological gain, LgAG1 and WG4. Each listed row has a source or an open question.

## The eLN routes

`lif.ROUTES` zeroes `(ELN, ALPN)` and `(ELN, ELN)`, `ELN` the conjunction key `class ALLN, nt
acetylcholine`, 150 cells; `(ELN, iLN)` stays on the fast conductance.

- eLN-to-PN. Yaksi and Wilson 2010 (PMC2954501, `data/papers/yaksi-wilson-2010/`): dual
  recordings, 37 control pairs, transmission of both depolarisation and hyperpolarisation,
  not weakened by Cd2+ (n 6) or mecamylamine, abolished in shakB2 (19 pairs, p under 0.0001);
  the coupling coefficients are small at the soma and the paper reads them as underestimates.
  Electrical transmission is supported for the driver-defined pairs and preparation tested.
  Extending a zero fast-nicotinic route to every MaleCNS cholinergic ALLN-to-PN edge is a
  modeling hypothesis. Coupling constants require the paired-recording observation frame.
- eLN-to-iLN. Yaksi and Wilson: depolarising the eLN depolarises the iLN, mostly blocked by
  Cd2+ (n 6, p under 0.005) and by mecamylamine, so largely cholinergic, with an electrical
  component and stronger than the PN limb; Huang 2010 finds the contacts rare. The row keeps
  its fast conductance, and the graph decides how many contacts there are.
- eLN-to-eLN. Huang 2010 (Neuron 67, 1021, no open text): reciprocal connections between two
  krasavietz eLNs, the mechanism unstated. Zero until a paired recording gives a constant; the
  pre-correction runs (`data/review-9-fable-lobe2.log`) found this limb, 7,297 edges and 250k
  synapses, to be what ignites on its own once the PN limb is cut.
- eLN physiology. Yaksi and Wilson: barraged by spontaneous IPSPs, small attenuated spikes
  beside full ones, odour responses that saturate with intensity, at least three per lobe under
  krasavietz-Gal4. MaleCNS has 150 cholinergic ALLNs, 36% of the class against Eckstein 2024's
  18 to 27% in FAFB (the audit); the largest block, lLN1_bc, 30 cells, is the table's top row.

## The atlases' receptor complement

`python -m learn2fly.build.build_routes`, `data/build-routes.log`, `data/routes/receptors.parquet`. Two
atlases join today. Davie 2018's 57k-cell 10x brain (GEO GSE107451) resolves by family in the
central brain and by type in the optic lobe; its 116 annotations name MaleCNS neurons through
`ATLAS_TO_MALECNS` for 35 of them, 51,872 neurons and 13.5% of the graph's input synapses. Özel
2021's optic-lobe atlas (GSE142787, the clusters named by Nature's Supplementary Table 1)
resolves by type: 62 of its 87 named adult clusters are MaleCNS types, 71,097 neurons and
19.1% of the input synapses. Kurmangaliyev 2020 ships one 1.46 GB R object and the Fly Cell
Atlas head file is not joined; Croset 2018 resolves by family as Davie does.

Atlas resolution. A 10x atlas reads a few counts of most receptors in most neurons: at
a fifth of a cluster's cells with a count, every reached Davie cluster carries every receptor
class, nicotinic, muscarinic, GABA-A, GABA-B, GluCl and shakB alike. At half the cells the
table separates: the KC classes carry nAChR alpha5, alpha6 and beta1, Rdl, GABA-B-R1 and
shakB, and no muscarinic receptor at that cut (mAChR-B in 24% of a/b cells, 16% of gamma), so
expression alone does not place Manoim's axonal mAChR-B against the calyx's nicotinic
receptors; that split needs the synapse positions, as the plan expected. PNs carry seven
nicotinic subunits, mAChR-A, Rdl, GABA-B-R1, GluClalpha and shakB, the last consistent with
Yaksi and Wilson's shakB RT-PCR in PNs. Davie has no local-neuron annotation, so the eLN
question is out of its reach. Özel's log-normalised averages separate a cluster's own
transmitter from the rest at 2.0 (Mi1's VAChT 2.04 against C2's 0.35, C3's Gad1 4.0, Mi9's
VGlut 4.1); at that cut Tm3 and Tm9 carry no nicotinic subunit while T4/T5, Mi1, Mi4, Tm2 and
the LC types carry alpha5, alpha6 or alpha7, Rdl sits on nearly every type, GABA-B-R1 on T1,
Tm1, Tm20, LC4, LC17 and Dm12, and shakB on Tm3, L1 to L4, C2, C3, Dm8 and most LC types.

The atlas table supplies route priors at family or type resolution.
Low nicotinic expression on a cholinergic target motivates testing non-nicotinic transmission.
Low Rdl, Lcch3 or Grd motivates testing GABA-B; low GluClalpha leaves the glutamate sign unresolved.
`shakB` expression supports testing an electrical route but does not measure coupling conductance.
Expression absence never licenses a zero because sampling, localization and annotation are incomplete.
The local-neuron population is not annotated in either joined atlas, so its central route question remains open.
