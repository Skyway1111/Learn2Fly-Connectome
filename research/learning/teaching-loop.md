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
compartment. It is not, however, PAM-alpha1's largest MBON input: MBON06 (beta1>alpha,
glutamate) carries 279 synapses onto PAM11, 155 ipsilateral, and MBON11 (gamma1pedc, GABA) 84.
Ichinose's block of MBON-alpha1 removes 74 of the 464 MBON synapses PAM-alpha1 receives, 16%.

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

Observation, Cohn 2015 Fig 3D. Activating the gamma-4 MBON with ATP on P2X2 excites the gamma-4
DANs, p 6.61e-6, and the gamma-5 DANs, p 1.30e-5, and inhibits the gamma-2 and gamma-3 DANs,
p 1.61e-4 and 1.57e-3. Every DAN trace in that paper is min-max normalised per trace, so the
sign and the paired-t p value are the whole of the comparable content: there is no rate, no
dF/F and no percent change for any DAN anywhere in it. Cohn states the influence is
multisynaptic and does not claim a monosynaptic connection.

Model result. The monosynaptic route carries the opposite sign. `connectome.SIGN` maps
glutamate to -1 on the Shiu convention, and MBON05's glutamate is 93.3% of the gamma-4
MBON-to-DAN projection, so the model's gamma-4 MBON inhibits its own compartment's DANs.

Model result, the receptor prior, Davie 2018 through `build_routes.GENES`, read by
`teaching.receptor_prior`.

| Cluster | Cells | GluClalpha fraction | mean | mGluR fraction | VGlut fraction |
|---|---:|---:|---:|---:|---:|
| PAM | 222 | 0.788 | 1.658 | 0.036 | 0.171 |
| Dopaminergic | 125 | 0.728 | 1.342 | 0.208 | 0.312 |
| MBON | 257 | 0.646 | 1.421 | 0.249 | 0.323 |

The inhibitory glutamate receptor is called on the PAM cluster well above
`build_routes.EXPRESSED` 0.5, so the model's sign carries a receptor prior and is not an
artifact of the transmitter table alone. The gene list holds no ionotropic excitatory glutamate
receptor, so it cannot exclude one, and atlas expression is a prior rather than evidence that an
unobserved receptor is absent.

Three readings remain open and they are 14's first experiment. Cohn's net excitation could come
from the multisynaptic path he names; the PAM cells could carry an excitatory glutamate receptor
the gene list omits; or his gamma-4 MBON driver could recruit the cholinergic MBON21 and MBON29
beside MBON05, whose 44 synapses are excitatory in the model. Silencing MBON05 alone against
MBON21 and MBON29 alone separates the three.

## The teaching loop under the frozen rule

## Launch-length convergence

## Branches

## What the comparison models predict here

Springer and Nawrot 2021 build the loop from an **excitatory** MBON onto its compartment's DAN,
so depressing that MBON shrinks the teaching signal and gives step-like acquisition and
extinction. Jiang and Litwin-Kumar 2021 meta-learn the output-circuit weights until
dopamine-gated plasticity solves conditioning, extinction and second-order tasks, so the loop's
sign is an outcome of training rather than of anatomy, and a reward-prediction-error mode
emerges across heterogeneously tuned DANs. Neither carries connectome geometry.

The prediction neither can make is this one. In MaleCNS the gamma-4 MBON-to-DAN projection is
93.3% one glutamatergic cell, 97.7% contralateral, and inhibitory under a receptor prior that
calls GluClalpha on 78.8% of PAM cells. A depressing compartment therefore **releases** its own
teaching signal instead of shrinking it, and the release is measurable as DAN spikes per cell
per pulse with a silenced-MBON control beside it. Sign, count and laterality are all
connectome-derived, and none of the three is available to an abstract compartment model.

## Findings

- **A launch-length comparison reads identical arms unless it forces the host rule path.**
  `Session.run` builds a device view whenever `parallel.RULE_ON_DEVICE` is unset and a launch
  length is given, and then sets `chunk = steps`, so the kernel advances the rule and nothing is
  chunked. The first run of this block read 2, 10 and 50 ms bit for bit identical on charge,
  spikes, DAN counts and mean log strength. `learning.launch_block` already sets the flag to
  False for its host arms; `teaching.launch_block` does the same and keeps the device block as
  its own arm.
- **Two reinforcement probes taken a pairing apart do not share a raster.** `Session.snapshot`
  carries `experiences`, so every branch from one snapshot draws the same raster, but a snapshot
  taken after a pairing sits two experiences later and draws a different one. The
  MBON-output-silenced arm shares those rasters and carries no feedback, so its move between the
  probes is that drift alone and every reported effect subtracts it.
- **`conditioning.read`'s third positional parameter is named `cue`.** A caller labelling its
  rows `cue=` collides with it and raises "read() got multiple values for argument 'cue'".
  `teaching.pin_block` labels the column `stimulus`.
- **`lif.reference_leak` re-solves on the full 165,122-cell reference graph whenever any
  uppercase `lif` table changes.** A grid that switches `ROUTES`, `E_I` or `R_IN` per job pays
  it per job, and the cache holds one key, so alternating two configurations re-solves both
  every time. `teaching.pin_block` runs context by context and batches every job inside one.
- **Hafez 2023's published KC-to-MBON conductance cites Hige 2015 for a locust number.** The
  eLife text attributes it to "Hige et al., 2015b"; the preprint of the same work states plainly
  that the 1.58 mV is Cassenaer and Laurent 2007's locust KC to beta-lobe pair and lists the
  four reasons it is a weak transfer. Its synaptic tau 0.44 ms also matches Su and O'Dowd 2003's
  rise time, not their decay constant of 1.4 ms.

## Limitations

- **The cue is commanded on KC terminals, so the APL cannot shape it.** The GATE track measured
  that under a commanded cue every KC's membrane stays at rest, since a commanded spike is
  forced on a terminal, `v_reset` equals `v_rest` and APL holds the KCs below rest. Nothing in
  this step reads a KC's voltage: the rule's calcium trace runs on KC spike times, the unitary
  forces one KC spike and reads the MBON, and every voltage reported here is an MBON's or a
  DAN's, all free cells. The consequence for this step is the one `circuit-baseline.md` already
  states: the APL arms cannot test inhibition of the cue itself, and the odour-driven row of the
  pin grid is the only place they can.
- The reversal seam moves `lif.E_I` for every GABA-receiving cell, not the MBON alone. The block
  measures that scope; a per-family reversal in `lif.FAMILIES` is the minimal form and the
  REVERSAL track owns it.
- The pin is a cross-species assumption taken from a locust recording in a different cell class
  with a sharp electrode. It is reported and not written into `lif.ROUTES`.
- Cohn 2015's DAN traces are min-max normalised per trace, so the comparison to Fig 3D is by
  sign and p value alone. No DAN rate, dF/F or percent change exists to match a spike count
  against, and the paper measures no DAN response before against after pairing.
- The optical probe's delivered count depends on the cue rate, since the DANs' own KC input
  depolarises them. It is reported per condition rather than treated as a constant.
