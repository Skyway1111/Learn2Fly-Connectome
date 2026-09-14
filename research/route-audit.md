# The route audit: recurrent excitatory loops, their papers, and the atlases' receptor prior

Step 9f. Plan: `docs/plans/2026-09-14-step9-reopened.md`. The question the two step 9 reviews
left: every red verdict so far traced to one cholinergic loop the fly turns into something
else, so which loops does the graph carry, what does the recording say about each, and can the
single-cell atlases fill the receiver's side of the table instead of one paper at a time.

## The loop table

`python routes.py`, `data/routes.log`. Per type and per class, the within-group excitatory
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
| KCg-m and the six other KC types | 129 to 1,342 | 207 to 309 | 0.46 to 0.57 | 10.0 | 2,073 to 3,092 | Manoim 2022: no nicotinic receptor on KC axons; `ROUTES` zero (9a) |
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

What the table says. The eLN row is the heaviest loop in the brain by a factor of two, and the
review's silencing found it to be the lobe's ignition. The next rows are the KC loop, already
zeroed on Manoim's evidence, the central-complex columnar types the review saw ignite at 1/2
of the physiological gain, and LgAG1 and WG4, two types with no paper beside them. Every row
above 200 synapses per cell carries a licence or an open question.

## The eLN routes

`lif.ROUTES` zeroes `(ELN, ALPN)` and `(ELN, ELN)`, `ELN` the conjunction key `class ALLN, nt
acetylcholine`, 150 cells; `(ELN, iLN)` stays on the fast conductance.

- eLN-to-PN. Yaksi and Wilson 2010 (PMC2954501, `data/papers/yaksi-wilson-2010/`): dual
  recordings, 37 control pairs, transmission of both depolarisation and hyperpolarisation,
  not weakened by Cd2+ (n 6) or mecamylamine, abolished in shakB2 (19 pairs, p under 0.0001);
  the coupling coefficients are small at the soma and the paper reads them as underestimates.
  The route is electrical: no nicotinic conductance, and the gap junction is step 15's, its
  constant from those dual recordings.
- eLN-to-iLN. Yaksi and Wilson: depolarising the eLN depolarises the iLN, mostly blocked by
  Cd2+ (n 6, p under 0.005) and by mecamylamine, so largely cholinergic, with an electrical
  component and stronger than the PN limb; Huang 2010 finds the contacts rare. The row keeps
  its fast conductance, and the graph decides how many contacts there are.
- eLN-to-eLN. Huang 2010 (Neuron 67, 1021, no open text): reciprocal connections between two
  krasavietz eLNs, the mechanism unstated. Zero until a paired recording gives a constant; the
  reviewer's runs (`data/review-9-fable-lobe2.log`) found this limb, 7,297 edges and 250k
  synapses, to be what ignites on its own once the PN limb is cut.
- What the eLN is. Yaksi and Wilson: barraged by spontaneous IPSPs, small attenuated spikes
  beside full ones, odour responses that saturate with intensity, at least three per lobe under
  krasavietz-Gal4. MaleCNS has 150 cholinergic ALLNs, 36% of the class against Eckstein 2024's
  18 to 27% in FAFB (the review); the largest block, lLN1_bc, 30 cells, is the table's top row.

## The lobe alone with the eLN rows in

`data/run_9e.py`, phase 3, `data/operating-9e.log` (the rest rates) and
`data/operating-9e-local.log` (the probe columns on the masked background draw, `TRAPS.md`),
three seeds, every 9e instrument in place, the physiological gain 0.1130. The transform, the
withheld check, ran on the recording's axes at 3/8, 1/2 and 1 of it.

| gain | fraction | PN Hz | PN median | in 1-5 | active | LN Hz | EPSP mV | 10th | PN mV |
|---|---|---|---|---|---|---|---|---|---|
| 0.0035 | 1/32 | 0.00 | 0 | 0 | 0 | 0.00 | 0.07 | 0.59 | -44.8 |
| 0.0071 | 1/16 | 0.00 | 0 | 0 | 0 | 0.00 | 0.13 | 0.59 | -44.7 |
| 0.0141 | 1/8 | 0.00 | 0 | 0 | 0 | 0.00 | 0.27 | 0.59 | -44.6 |
| 0.0282 | 1/4 | 0.04 | 0 | 0.01 | 0.01 | 0.00 | 0.52 | 0.59 | -44.5 |
| 0.0353 | 5/16, exploratory | 0.06 | 0 | 0.01 | 0.02 | 0.01 | 0.64 | 0.59 | -44.5 |
| 0.0424 | 3/8, exploratory | 0.11 | 0 | 0.02 | 0.03 | 0.05 | 0.75 | 0.59 | -44.4 |
| 0.0565 | 1/2 | 0.24 | 0 | 0.02 | 0.04 | 0.15 | 0.98 | 0.59 | -44.3 |
| 0.1130 | 1 | 1.45 | 0 | 0.02 | 0.10 | 1.63 | 1.79 | 0.61 | -45.3 |

With the two cholinergic eLN limbs zeroed the lobe never ignites, at no gain up to the
physiological one, where 9e's phase 2 had it at PN 126 and LN 224 Hz: the loop the review
named is the ignition, on the repaired instruments as on the old ones. What is left is a lobe
too quiet, not too hot. The cholinergic PNs' mean reaches the recorded 1 to 5 Hz only at the
physiological gain (1.45), and there the median is 0, 2% of the PNs rest inside 1 to 5 and 10%
fire at all; the LNs rest at 1.6 Hz against 2.3 to 4.6. The reviewer's runs on the old
instruments had PN 6.7 and LN 11.2 at the physiological gain; the leak solved down under the
ORN drive takes that away, since a PN now sits 23 mV under its recorded rest with the drive
adding the 23 back, and fluctuations alone carry it to threshold. The per-PN score the plan
asked for fails at every fraction, as predicted: the mean was carried by a tenth of the PNs on
the old instruments and by a tenth on the new.

The transform, r 0.41, 0.42 and 0.57 at 3/8, 1/2 and 1 with RMS 154, 149 and 138 Hz against
the bar of 0.8 and 87 Hz: the PN rises with the ORN rate from 50 Hz of input and saturates,
the recording's shape, at 20 to 50 Hz where the recording sits at 140 to 260. Three to five
times too weak at every gain, as the review read it on the old axes. The two candidates the
plan names for this case are the section after the full graph.

## The full graph: the static read and the gate

`data/run_9f.py`, `data/operating-9f.log`. The static read over the grid and the two
exploratory fractions, three seeds, the class defaults with no fitted field beside gain, the
sensory afferents as terminals (the unforced denominator 149,210 of 165,122):

| gain | fraction | net Hz | PN | LN | KC | ring | DN | MN9 sugar | return | censored of 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0035 to 0.0282 | 1/32 to 1/4 | 0.000 | 0.00 to 0.01 | 0.00 | 0 | 0 | 0 | 0.00 | 0.000 | 0 |
| 0.0353 | 5/16, exploratory | 0.000 | 0.03 | 0.00 | 0 | 0 | 0 | 0.00 | 0.000 | 0 |
| 0.0424 | 3/8, exploratory | 0.000 | 0.06 | 0.02 | 0 | 0 | 0 | 0.00 | 0.000 | 0 |
| 0.0565 | 1/2 | 0.003 | 0.15 | 0.14 | 0.00 | 0.00 | 0.00 | 81.8 | 0.241 | 0 |
| 0.1130 | 1 | censored | | | | | | | | 9 |

The gate on six seeds with both nulls at 5/16, 3/8 and 1/2. At 5/16 and 3/8 the brain is
silent and MN9 never fires: red on the two MN9 floors. At 1/2, the absolute gain 0.0565 the
reviewer's 5/16 of the old anchor was, the real wiring passes 13 of 15 checks on every seed:
rest 0.002 to 0.004 Hz, MN9 78 to 85 Hz under sugar, 0 under bitter, the GF drive 2.58 mV with
no stray spike, the network under 0.01 Hz under the loom, the return within 0.24 Hz. The two
misses: the weak-sugar dose, MN9 at 0 Hz under 20 Hz sugar on every seed, the miss the review
predicted; and the sugar-plus-bitter margin, which passes on five seeds and reads -1.8 Hz on
seed 4. The mixed null fails every MN9 reflex on every seed and the GF drive (0 to 0.2 mV); the
within-type null feeds (MN9 49 to 93 Hz) with the weak dose and the drive red, the type-level
result of step 3 again. The antennal lobe at rest reads cholinergic PN 0.12 to 0.36 Hz, GABA LN
0.16 to 0.52 and glutamate LN 0.03 to 0.14 against the fly's 1 to 5 and 2.3 to 4.6: the lobe
is quiet by a factor of ten where 9b's was ignited by a factor of thirty, and the gain the
network rests at is half the gain the PN's unitary EPSP wants. That is the landscape 9g's
controller was asked for: between 1/2 and 1 the network goes from 0.003 Hz to censored, and
the recorded families sit under their targets at the greenest gain.

The plan's success criterion for 9f, the gate green on six seeds at a grid gain with the
nulls red, is not met: 13 of 15 at 1/2, the weak-sugar dose and one seed's bitter margin
short. The nulls are red. Two exploratory reads above 1/2 (`data/run_9g.py`,
`data/operating-9g.log`, three seeds, no nulls) locate the window's top. At 5/8 (0.0706) the
brain rests at 0.006 to 0.044 Hz and the weak dose passes on two seeds (MN9 34 to 43 Hz), but
sugar ignites the network (5 Hz through the trial, 11 to 13 Hz above rest after it ends, MN9
28 to 38 Hz a second later) and bitter fires MN9 at 41 to 47 Hz. At 3/4 (0.0847) the rest
itself is ignited at 16 to 17 Hz, with the cholinergic PNs at 1.9 to 2.6 Hz and the GABA LNs
at 0.5 to 0.6. The window with the brain at rest and MN9 firing is 1/2 to under 5/8 of the
physiological gain, 0.057 to 0.07, and the weak dose and the bitter margin trade against the
return inside it.

### At the frozen model

`reflexes.PARAMS` is the class defaults at gain 0.0565 since 15a's phase B, on the phase A
kernel with its 1 s baseline. `python reflexes.py`, six seeds, both nulls,
`data/reflexes-15a-B.log`, 140 s: the real wiring passes 14 of 15, the weak-sugar dose the
one miss (MN9 0 Hz on every seed); the bitter margin now passes on all six (6 to 20 Hz), so
9f's one red seed was seed spread. Rest 0.001 to 0.003 Hz, MN9 81 to 89 Hz under sugar, 0
under bitter, the GF drive 2.58 mV with no spike, the return within 0.25 Hz, the cholinergic
PNs 0.07 to 0.29 Hz and the GABA LNs 0 to 0.42 at rest. The mixed null fails every MN9 and
GF check on every seed; the within-type null feeds (the MN9 drive on six seeds) and fails
the rest. `python polarity.py` (`data/polarity-15a-B.log`) reads the wiring's 0.741 against
the permutation null's 0.499, p 0.002, unchanged: it runs no kernel.

## The transform's two candidates, on the lobe alone

`data/run_9f_candidates.py`, `data/operating-9f-candidates.log`, three seeds, the transform
withheld from both.

- **A, the ORN-to-PN route's own constant.** Kazama and Wilson 2008's unitary EPSP fixes the
  ORN-to-PN synapse at the physiological gain; with the network at 3/8, that route carries a
  `ROUTES` share of 8/3. The lobe rests at PN 0.05 and LN 0.00 Hz; the transform lifts to 30
  to 75 Hz at 100 Hz of ORN input and above, r 0.55 and RMS 129 Hz against the bars of 0.8
  and 87: fails, though nearer than any run at a single gain.
- **B, the depression constants against their train.** On the probe, Nagel 2015's (0.22, 893
  ms) read the tenth over first at 0.61 where Kazama and Wilson's 10 Hz train gives 0.34; a
  grid of five pairs reads 0.54 at best (0.50, 400 ms), with the 0.35 and 0.60 pairs above 1,
  since a PN firing at 1 Hz under the probe puts spikes in the difference trace. At (0.50,
  400) the transform falls to 10 to 25 Hz, r 0.52 and RMS 152: fails, and worse.

What the two say together. At 100 Hz of ORN input one release resource with Nagel's
constants settles at 5% of the synapse within 45 ms, so 40 ORNs at 100 Hz make 12 mV of steady
drive against a threshold 18 mV above rest, and the PN's peak 100 ms rate is the onset burst
alone. The recording's PN holds 150 to 250 Hz through that window. Nagel 2015's own model
rejects the single resource for the same reason and carries the sustained drive on a second,
curare-resistant component that barely depresses (r 0.0073, tau 33 s), beside presynaptic
inhibition that slows the fast component's depression. That is the named candidate for the
transform, a two-component ORN synapse with Nagel's constants, an addition to the class with a
recording beside it and a prediction it was not built on, and it is not in step 9's scope.

## The atlases' receptor complement

`python build_routes.py`, `data/build-routes.log`, `data/routes/receptors.parquet`. Two
atlases join today. Davie 2018's 57k-cell 10x brain (GEO GSE107451) resolves by family in the
central brain and by type in the optic lobe; its 116 annotations name MaleCNS neurons through
`ATLAS_TO_MALECNS` for 35 of them, 51,872 neurons and 13.5% of the graph's input synapses. Özel
2021's optic-lobe atlas (GSE142787, the clusters named by Nature's Supplementary Table 1)
resolves by type: 62 of its 87 named adult clusters are MaleCNS types, 71,097 neurons and
19.1% of the input synapses. Kurmangaliyev 2020 ships one 1.46 GB R object and the Fly Cell
Atlas head file is not joined; Croset 2018 resolves by family as Davie does.

What each atlas can say. A 10x atlas reads a few counts of most receptors in most neurons: at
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

The route prior the table gives a `ROUTES` row: a cholinergic input onto a cluster without a
nicotinic subunit is no fast route; a GABA input without Rdl, Lcch3 or Grd is GABA-B alone; a
glutamate input without GluClalpha is not an inhibitory conductance; shakB names a
gap-junction limb. The prior is per family and per type, not per compartment, and the
antennal lobe's local neurons, the row that matters most, are in neither atlas's annotations.
