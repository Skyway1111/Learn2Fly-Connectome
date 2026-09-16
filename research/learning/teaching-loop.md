# The teaching loop: the MBON's reversal, the KC-to-MBON pin, and the MBON-to-DAN feedback

Roadmap step 8's record. Every number is a model result from `python teaching.py` at six seeds
unless labelled otherwise. Evidence: `data/teaching-step8.log`, `data/teaching-step8-census.log`,
`data/teaching-step8-reversal.log`, `data/teaching-pin.parquet`, `data/teaching-loops.parquet`,
`data/teaching-dans.parquet`, `data/teaching-launch.parquet`. Plan
[2026-09-16-teaching](../../docs/plans/2026-09-16-teaching.md). The frozen appetitive gamma-4
circuit `conditioning.FROZEN`, rule `dfacca024c1686ca`.

## The MBON's inhibitory reversal

Observation, Hige 2015 STAR Methods, "In vivo whole-cell recordings". The external saline is
the Wilson lab's, the same one Inada used, so external chloride is 117 mM: NaCl 103, KCl 3,
CaCl2 1.5, MgCl2 4. Two pipette solutions. Voltage clamp, where `HOLD_MV` lives: cesium
aspartate 140, HEPES 10, EGTA 1, KCl 1, Mg-ATP 4, Na-GTP 0.5, biocytin hydrazide 13, QX-314 10.
Current clamp, where the spikes are read: L-potassium aspartate 125, HEPES 10, EGTA 1.1, CaCl2
0.1, Mg-ATP 4, Na-GTP 0.5, biocytin hydrazide 13. Hige cites Wilson et al. 2004 and states no
junction-potential correction, as Inada does, so the model's uncorrected frame is his.

Model result, `data/teaching-step8-reversal.log`, Nernst at 25 C, `lif.JUNCTION_MV` 13 mV.

| Pipette | Chloride in, mM | E_Cl, mV | Model frame, mV | Below `HOLD_MV` |
|---|---:|---:|---:|---|
| voltage clamp, KCl 1 | 1.0 | -122.35 | **-109.35** | yes |
| voltage clamp, QX-314 chloride | 11.0 | -60.74 | -47.74 | no |
| current clamp, CaCl2 0.1 | 0.2 | -163.70 | -150.70 | yes |

Assumption. The pin is the voltage-clamp solution as the paper states it, 1 mM KCl, which gives
-109.35 mV in the model's frame. That is Inada's KC number to 0.05 mV, from a different cell in
a different preparation, because both pipettes carry 1 mM KCl against the same saline.

The one row that does not put the reversal below -60 mV is the QX-314 reading. QX-314 is sold as
the chloride and as the bromide salt and Hige names neither, so 11 mM internal chloride is
admissible and it puts E_Cl at -47.74 mV, above the hold. **This is the open item of the
reversal.** The current-clamp solution settles the arm that matters for spikes: it carries no
QX-314 at all and its 0.2 mM chloride gives -150.70 mV.

Model result. `lif.E_I` -60 mV is Wilson and Laurent 2005's PN pipette and is refuted for this
MBON at Hige's own hold on the stated composition, as step 6 refuted it for KCs at Inada's.
At `HOLD_MV` the driving force on the shunt goes from 0 mV, where the GABA term vanishes, to
+49.35 mV, where it is an outward current the read cannot ignore.

## What the reversal does to the APL shunt

## What the KC-to-MBON unitary can be pinned to

Observation, and a negative result on step 1's named search. **No unitary or miniature
KC-to-MBON current is published for Drosophila.** Yamada, Davidson and Hige 2024 (J Physiol,
10.1113/JP285745) record KC-to-MBON EPSCs in voltage clamp and state: "We were unable to analyze
the miniature EPSCs, the size of which could have provided more mechanistic insight, due their
small size." The search is closed against a recorded negative from the lab that would make it.

Observation, the one sourced unitary, cross-species. Cassenaer and Laurent 2007 (Nature
448:709), locust KC to beta-lobe neuron, sharp-electrode paired recording in vivo: "Unitary
EPSPs were large (1.58 mV +- 1.11, n = 9 pairs)", range 0.55 to 4 mV, in about 2% of tested
pairs.

Observation, the same compartment as this circuit. Cohn 2015 Fig S6A records spontaneous EPSCs
in a gamma-4 MBON, whole cell at -70 mV in explant, control amplitudes about 0 to 7 pA; Fig 6A's
calycal-stimulation EPSC is about 2 pA before DAN activation, latency 3.8 +- 0.1 ms. Cohn
publishes no amplitude in text, so the pA figures are axis read-offs.

Aside, an error in a comparison model. Hafez 2023 (eLife 12:e77578) sets its KC-to-MBON
conductance from "the value determined to achieve the target MBON depolarization from
monosynaptic KC innervation (Hige et al., 2015b)". Hige 2015 contains no such measurement. The
preprint of the same work states the number is Cassenaer and Laurent's locust 1.58 mV and says
so plainly. The published citation lost the species.

## The APL-to-MBON weight

Observation, a second negative. No recording of APL-to-MBON current, conductance or voltage
exists in any preparation. Inada 2017 is the only electrophysiological APL study and it records
APL onto KCs, reporting amplitudes on figure axes alone. Lin 2014, Amin 2020 and Prisco 2021 are
calcium imaging. Hige 2015 and Yamada 2024, the only MBON voltage-clamp papers, do not mention
APL or GABA.

## The loops, anatomy

Model result, MaleCNS v1.0 traced selection, `data/teaching-step8-census.log`,
`data/teaching-loops.parquet`. A census is anatomy, not physiology.

Ichinose 2015's loop is present and ipsilateral. MBON07 (MBON-alpha1, glutamate) onto PAM11
(PAM-alpha1): 22 edges, 74 synapses, 73 of them ipsilateral. MBON07 puts synapses on no other
compartment DAN but one PAM08 edge of 2 synapses, so the alpha-1 loop is specific to its own
compartment.

The gamma-4 loop is MBON05's and it crosses the midline.

| MBON | Transmitter | DAN | Edges | Synapses | Ipsilateral |
|---|---|---|---:|---:|---:|
| MBON05 | glutamate | PAM07 | 16 | 407 | 2 |
| MBON05 | glutamate | PAM08 | 40 | 205 | 12 |
| MBON21 | acetylcholine | PAM08 | 16 | 19 | |
| MBON29 | acetylcholine | PAM08 | 16 | 18 | |
| MBON21 | acetylcholine | PAM07 | 5 | 6 | |
| MBON29 | acetylcholine | PAM07 | 1 | 1 | |

MBON05 carries 612 of the 656 gamma-4 MBON-to-DAN synapses, 93.3%, and under `connectome.SIGN`
its glutamate makes every one of them inhibitory. The cholinergic MBON21 and MBON29 supply the
44 excitatory ones. Only 14 of the 612 are ipsilateral, so the frozen circuit's loop runs from
the left-soma MBON05, the cell that receives the right gamma KCs, onto the right-soma PAM cells
it reinforces. Selection by synaptic partner already put both ends in the circuit.

Every gamma compartment's DAN receives MBON synapses, and every one but gamma-3's is dominated
by inhibition.

| DAN | Compartment | Excitatory synapses | Inhibitory |
|---|---|---:|---:|
| PPL101 | g1 and pedc | 312 | 613 |
| PPL103 | g2 | 179 | 463 |
| PAM12 | g3 | 412 | 226 |
| PAM07 | g4 | 175 | 937 |
| PAM08 | g4 | 292 | 787 |
| PAM01 | g5 | 63 | 320 |

## The transmitter audit

## The teaching loop under the frozen rule

## Launch-length convergence

## Branches

## Limitations
