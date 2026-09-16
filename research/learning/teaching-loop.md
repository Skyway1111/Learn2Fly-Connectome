# The teaching loop: the MBON's reversal, the KC-to-MBON pin, and the MBON-to-DAN feedback

Roadmap step 8's record. Every number is a model result from `python teaching.py` at six seeds
unless labelled otherwise. Evidence: `data/teaching-step8.log`, 90 s, 46 of 50 declared bounds,
exit 1 for four scientific misses; `data/teaching-step8-census.log`,
`data/teaching-step8-reversal.log`, `data/teaching-pin.parquet`, `data/teaching-loops.parquet`,
`data/teaching-dans.parquet`, `data/teaching-launch.parquet`. Identity
`code=e54cadd2a7a5b8c4 graph=27e368cac915e7ba`, rule `dfacca024c1686ca`, the frozen appetitive
gamma-4 circuit `conditioning.FROZEN`. Plan
[2026-09-16-teaching](../../docs/plans/2026-09-16-teaching.md).

## The finding

**The gamma-4 teaching signal is under MBON feedback, the feedback is inhibitory, and at the
frozen strengths it is silent.** MBON05 carries 93.3% of the compartment's MBON-to-DAN synapses
and fires no spike under any cue tested, so the loop is open. Given the one strength a source
constrains, it closes and runs backwards from the published models' assumption: depressing the
compartment **releases** its own DANs, so the response to a predicted cue's reinforcement rises.

## The MBON's inhibitory reversal

Observation, Hige 2015 STAR Methods, "In vivo whole-cell recordings". The external saline is the
Wilson lab's, the same one Inada used, so external chloride is 117 mM. The voltage-clamp pipette,
the frame `HOLD_MV` lives in, carries KCl 1 as its only named chloride beside QX-314 10; the
current-clamp one, where the spikes are read, carries CaCl2 0.1 and no QX-314. Hige cites Wilson
et al. 2004 and states no junction-potential correction, as Inada does, so his frame is the
model's uncorrected one. `teaching.PIPETTES` holds both compositions in full.

Model result, Nernst at 25 C, `lif.JUNCTION_MV` 13 mV.

| Pipette | Chloride in, mM | E_Cl, mV | Model frame, mV | Below `HOLD_MV` |
|---|---:|---:|---:|---|
| voltage clamp, KCl 1 | 1.0 | -122.35 | **-109.35** | yes |
| voltage clamp, QX-314 chloride | 11.0 | -60.74 | -47.74 | no |
| current clamp, CaCl2 0.1 | 0.2 | -163.70 | -150.70 | yes |

Assumption. The pin is the voltage-clamp solution as the paper states it, -109.35 mV in the
model's frame, which is Inada's KC number to 0.05 mV because both pipettes carry 1 mM KCl
against the same saline. At `HOLD_MV` the driving force on the shunt goes from 0 mV, where the
GABA term vanishes, to +49.35 mV, where it is an outward current the read cannot ignore.
`lif.E_I` -60 mV is Wilson and Laurent 2005's PN pipette and is refuted for this MBON at Hige's
own hold, as step 6 refuted it for KCs at Inada's.

The open item is QX-314, sold as the chloride and as the bromide salt with Hige naming neither.
At 11 mM internal chloride E_Cl is -47.74 mV, above the hold, and the conclusion flips. The
current-clamp solution settles the arm that matters for spikes: no QX-314 at all, 0.2 mM
chloride, -150.70 mV.

## What the reversal does to the APL shunt

Model result, `teaching.reversal_block`. The -60 mV rows reproduce `circuit-baseline.md`'s table
to its printed digits, so the pinned rows are the change alone. `charge_pc` is the excitatory
charge and carries no GABA term; `clamp_pc` is the mixed voltage-clamp read at `HOLD_MV`, inward
positive.

| Pattern | APL | E_I | Spikes | charge, pC | clamp, pC | Peak, mV | gi, nS |
|---|---|---:|---:|---:|---:|---:|---:|
| 5% 20 Hz | reference | -60 | 0 | 29.39 | +29.39 | -52.16 | 6.22 |
| 5% 20 Hz | reference | -109.35 | 0 | 29.39 | **-355.10** | **-61.00** | 5.57 |
| 20% 100 Hz | reference | -60 | 0 | 577.95 | +577.95 | -38.53 | 26.59 |
| 20% 100 Hz | reference | -109.35 | 0 | 577.87 | **-1201.19** | **-50.77** | 25.75 |
| 20% 100 Hz | silenced | -109.35 | 94.3 | 457.5 | +434.7 | -31.78 | 0.33 |
| 20% 100 Hz | 15 MOhm | -109.35 | 0 | 577.9 | -126.9 | -34.58 | 10.20 |

**At Hige's own pipette chloride the shunt hyperpolarizes.** At the frozen cue MBON05's peak
falls from -52.16 to -61.00 mV, below its own -52 mV rest: the cue drives the cell down. At the
largest pattern the peak falls 12.2 mV and the mixed clamp read turns from +578 pC inward to
-1201 pC outward, so at Hige's hold the model's MBON05 would record a GABA current and not the
EPSC he reports. The 15 MOhm loading control loses its one spike. Silencing APL is the check:
with no GABA conductance the reversal cannot matter, and 94.3 against 100.8 spikes is the
residual GABA from the other cells.

Scope of the swap on the bounded circuit: 4,064 Kenyon cells take 236,149 GABA synapses, 97
MBONs 38,216, 340 DANs 19,899, APL 3,612, DPM 1,750. Under a commanded cue the cue's KCs are
forced terminals, so the rows above move the MBONs, the DANs and APL.

## The KC-to-MBON unitary, step 1's named search

Observation, a negative. **No unitary or miniature KC-to-MBON current is published for
Drosophila.** Yamada, Davidson and Hige 2024 (J Physiol, 10.1113/JP285745) record KC-to-MBON
EPSCs in voltage clamp and state: "We were unable to analyze the miniature EPSCs, the size of
which could have provided more mechanistic insight, due their small size." The search closes
against a recorded negative from the lab that would make it.

Observation, the one sourced unitary, cross-species. Cassenaer and Laurent 2007 (Nature
448:709), locust KC to beta-lobe neuron, sharp-electrode paired recording in vivo: "Unitary
EPSPs were large (1.58 mV +- 1.11, n = 9 pairs)", range 0.55 to 4 mV, in about 2% of tested
pairs. Cohn 2015 Fig S6A is the closest read in this compartment, spontaneous EPSCs in a
gamma-4 MBON at -70 mV in explant, control amplitudes about 0 to 7 pA off the figure axis.

Model result. One forced spike in each of 24 cue KCs, 100 ms apart, APL silenced: MBON05
**0.228 +- 0.160 mV** over 0.097 to 0.933, MBON21 0.180, MBON29 0.116, on a mean 23.3, 5.9 and
2.7 contacts per edge; with APL at reference MBON05 reads 0.292 mV. The model's unitary is
**below the locust's recorded minimum**, 6.9 times under its mean.

Assumption, the pin. The uniform `lif.ROUTES` KC-to-output level that reaches Cassenaer's mean
is **6.936**, realising 1.542 mV, 0.976 of the target, with MBON21 at 1.225 and MBON29 at 0.790,
all three inside the locust range. It is reported and not written into `lif.ROUTES`: it is a
cross-species transfer from another cell class and a sharp electrode, and at that level MBON05's
peak clamp current on the frozen 5% 100 Hz cue reaches about 1,800 pA against Hige's recorded
"typically exceeded 200 pA". **Two sources pull opposite ways on one level at this connectome's
contact counts**, and that is what the pin leaves open.

Model result, the alternative reading. A unitary EPSP is the synapse times the cell's
resistance, and MBON05's 0.208 GOhm is `R_X_N` over its 20,613 input synapses, not a recording.
The only recorded MBON input resistance, MBON-alpha3's 926 +- 55 MOhm (Hafez 2023, n 5), puts
the same synapse at **1.012 mV, inside the locust range with no change to the route**. The
missing strength may be the MBON's input resistance rather than its synapse, and no recorded
resistance for MBON-gamma4 or MBON-gamma1pedc exists to decide it.

Observation, a third negative. No recording of APL-to-MBON current, conductance or voltage
exists in any preparation. Inada 2017 is the only electrophysiological APL study and it records
APL onto KCs with amplitudes on figure axes alone; Lin 2014, Amin 2020 and Prisco 2021 are
calcium imaging; neither MBON voltage-clamp paper mentions APL or GABA. The model's 596 APL
synapses onto MBON05 set that weight by contact count alone.

## The loops, anatomy

Model result, MaleCNS v1.0 traced selection. A census is anatomy, not physiology.

Ichinose 2015's loop is present and ipsilateral: MBON07 (MBON-alpha1, glutamate) onto PAM11
(PAM-alpha1), 22 edges, 74 synapses, 73 ipsilateral. MBON07 reaches no other compartment DAN but
one PAM08 edge of 2 synapses. It is not PAM-alpha1's largest MBON input: MBON06 (beta1>alpha,
glutamate) carries 279 synapses and MBON11 (gamma1pedc, GABA) 84, so Ichinose's block of
MBON-alpha1 removes 74 of the 464 MBON synapses PAM-alpha1 receives, 16%.

The gamma-4 loop is MBON05's and it crosses the midline.

| MBON | Transmitter | DAN | Edges | Synapses | Ipsilateral |
|---|---|---|---:|---:|---:|
| MBON05 | glutamate | PAM07 | 16 | 407 | 2 |
| MBON05 | glutamate | PAM08 | 40 | 205 | 12 |
| MBON21 | acetylcholine | PAM08 | 16 | 19 | 16 |
| MBON29 | acetylcholine | PAM08 | 16 | 18 | 5 |
| MBON21 | acetylcholine | PAM07 | 5 | 6 | 4 |
| MBON29 | acetylcholine | PAM07 | 1 | 1 | 0 |

MBON05 carries 612 of the 656 gamma-4 MBON-to-DAN synapses, 93.3%, all inhibitory under
`connectome.SIGN`; the cholinergic MBON21 and MBON29 supply the 44 excitatory ones. Only 5.9% of
the projection is ipsilateral, so the frozen circuit's loop runs from the left-soma MBON05, the
cell that receives the right gamma KCs, onto the right-soma PAM cells it reinforces. Selection
by synaptic partner already put both ends in the circuit.

Every gamma compartment's DAN receives MBON synapses, and every one but gamma-3's is dominated
by inhibition: PPL101 (g1, pedc) 312 excitatory against 613 inhibitory, PPL103 (g2) 179 / 463,
PAM12 (g3) 412 / 226, PAM07 (g4) 175 / 937, PAM08 (g4) 292 / 787, PAM01 (g5) 63 / 320.

## The transmitter audit

Observation, Cohn 2015 Fig 3D. Activating the gamma-4 MBON with ATP on P2X2 excites the gamma-4
DANs, p 6.61e-6, and the gamma-5 DANs, p 1.30e-5, and inhibits the gamma-2 and gamma-3 DANs,
p 1.61e-4 and 1.57e-3. Every DAN trace in that paper is min-max normalised per trace, so sign
and the paired-t p value are the whole of the comparable content: no rate, no dF/F and no
percent change for any DAN exists in it, and Cohn states the influence is multisynaptic.

Model result. The monosynaptic route carries the opposite sign, and the receptor prior backs it.
Davie 2018 through `build_routes.GENES`, read by `teaching.receptor_prior`: GluClalpha is called
on 78.8% of 222 PAM cells at mean 1.658, on 72.8% of 125 dopaminergic cells and on 64.6% of 257
MBONs, all well above `build_routes.EXPRESSED` 0.5. The sign is therefore not an artifact of the
transmitter table. The gene list holds no ionotropic excitatory glutamate receptor, so it cannot
exclude one, and atlas expression is a prior rather than evidence that an unobserved receptor is
absent.

Three readings stay open and they are 14's first experiment: Cohn's net excitation could come
from the multisynaptic path he names, the PAM cells could carry an excitatory glutamate receptor
the gene list omits, or his gamma-4 MBON driver could recruit the cholinergic MBON21 and MBON29
beside MBON05. Silencing MBON05 alone against MBON21 and MBON29 alone separates the three.

## The teaching loop under the frozen rule

**The loop is open at the frozen strengths.** Across the pin grid, at both reversals, no output
cell fires one spike under the frozen 5% cue at 20 Hz, under the same cue at 100 Hz, or under an
odour-driven PA cue at the 15 MOhm loading control, whose peak clamp current is 3 to 5 pA. Since
MBON05 never spikes its 612 synapses deliver nothing and the compartment's teaching signal is
not under its own output's control.

Model result, the optical drive, `conditioning`'s own 5 ms pulse windows. At the frozen 20 Hz
cue the 2 nS pulse delivers **0.4772 spikes per cell per pulse**, inside `circuit-baseline.md`'s
0.45 to 0.51. At the block's 100 Hz cue it delivers 0.6747, pulses 1 and 2 at 0.88 and 0.91 and
pulses 3 and 4 at 0.4516: the cue's own KC drive depolarises the DANs, so the delivered count is
a property of the condition, not of the light.

At the pinned level the loop closes and it is inhibitory. Under the 5% 100 Hz cue before any
pairing the DAN set fires 10.67 spikes in the read window with MBON output live against 12.83
with it silenced: **MBON feedback suppresses its own compartment's DANs by 2.17 spikes, 17%**,
with no learning involved.

The DAN response to a reinforcement pulse before and after one pairing, on snapshot branches.
Both probes are the 2 nS drive read over each pulse's 230 ms window. The silenced arm shares
their rasters and carries no feedback, so its move is the raster drift and the last column
subtracts it.

| Arm | Probe before | Probe after | Moved | Through feedback |
|---|---:|---:|---:|---:|
| frozen | 0.697581 | 0.709677 | +0.012097 | 0.000000 |
| KC route 6.936 | 0.686828 | 0.711022 | +0.024194 | **+0.012097** |
| KC route 6.936, MBON output silenced | 0.697581 | 0.709677 | +0.012097 | 0.000000 |

**The DAN response to a predicted cue's reinforcement rises; it does not fall.** One pairing
takes the cued gamma-4 strength from 1.0 to 0.0453 and MBON05's charge from 148.4 to 27.2 pC, a
81.7% fall, and the DANs that reinforced it answer the next reinforcement pulse with 1.8% more
spikes per cell, exactly doubling the arm's move over its own no-feedback control.

Re-exposure without reinforcement, the same subtraction on the DAN set's spikes in the read
window.

| Arm | Cue untrained | Cue trained | Moved | Through feedback |
|---|---:|---:|---:|---:|
| frozen | 11.00 | 11.67 | +0.67 | 0.00 |
| KC route 6.936 | 9.00 | 11.83 | +2.83 | **+2.17** |
| KC route 6.936, MBON output silenced | 11.00 | 11.67 | +0.67 | 0.00 |

In dose units the pinned arm goes from 0.017574 to 0.023106 pulse units against the control's
0.021479 to 0.022781, so the trained cue raises the gamma-4 dose the rule's own
`Compartments.dose` injects by **+0.00423 pulse units through MBON feedback, 24% of the
untrained dose**. The DANs still teach on re-exposure, and they teach more than before.

The other compartments, one probed cell each, same cue: none of PAM11 (alpha1), PAM01 (gamma5),
PAM12 (gamma3), PPL103 (gamma2) or PPL101 (gamma1, pedc) fires a spike, trained or untrained.
Their input does move. PPL101's excitatory charge falls from 45.08 pC untrained to 38.19 pC
trained and PAM12's from 2.45 to 1.09 pC, carried by the cholinergic MBON21 and MBON29 whose 143
and 43 synapses onto PPL101 are depressed with the rest. PAM11 reads 0.17 pC either way: the cue
is a gamma-lobe cue and the alpha-1 loop does not see it. **A trained cue's expression reaches
the slower compartments' DANs as subthreshold current and fires none of them.**

## Launch-length convergence

Model result, one snapshot, matched raster, the loop live at the pinned level. The 2, 10 and
50 ms arms advance the rule on the host; `block` is the kernel advancing it at its own 1.8 ms
block.

| Arm | MBON05 charge, pC | MBON05 spikes | DAN per pulse | Endogenous DAN spikes | gamma-4 dose | Mean log strength |
|---|---:|---:|---:|---:|---:|---:|
| 2 ms | 1006.294 | 14.00 | 0.686828 | 75.50 | 0.174760 | 0.001008 |
| 10 ms | 1005.224 | 14.33 | 0.686828 | 75.50 | 0.174760 | 0.001008 |
| 50 ms | 1004.505 | 14.17 | 0.688172 | 75.67 | 0.175085 | 0.001007 |
| block | 1006.302 | 14.00 | 0.686828 | 75.50 | 0.174760 | 0.001008 |

Against the 2 ms arm, with a trial CV of 0.0186 on the charge: 10 ms moves the charge 0.00106
and the mean log strength 1.5e-08 with the teaching signal and the dose identical; the device
block moves them 7.8e-06 and 6.2e-15, also identical; 50 ms moves the charge 0.00178 and the
strength 1.4e-06, both inside their bounds, but **its teaching signal does not converge**: a
sixth of a DAN spike appears, 0.00134 per cell per pulse, and the dose moves 0.00186 against the
declared 1e-3.

**The four columns converge together at 10 ms and at the kernel's block, and not at 50 ms.** The
currents and the learned state would have passed 50 ms on their own, which is the roadmap's
point: exact trace integration is not convergence of the loop. A loop claim on this circuit is
evidence at a launch length of 10 ms or shorter.

## Branches

**"The loop reads too weak at the frozen strengths: name the missing strength and pin it before
14."** Taken. Three candidate strengths are named and one has a source: the KC-to-MBON
transmission, 0.228 mV against a locust 1.58, reached at route level 6.936; MBON05's input
resistance, 0.208 GOhm from the anatomy rule against MBON-alpha3's recorded 926 MOhm, which
closes most of the same gap on its own; and the APL-to-MBON weight, which nothing constrains.

**"The DANs respond with the wrong sign: audit the MBON-to-DAN routes and transmitters before
14."** Taken, above. The sign survives the audit and disagrees with Cohn Fig 3D.

**"The DAN response to a predicted cue's reinforcement falls through MBON feedback: 14's
entry."** Not as written: at the pinned level the response **rises**, because the feedback is
inhibitory and depression releases it. The entry 14 receives is the rise.

### Step 14's entry line

> The gamma-4 teaching signal is under MBON feedback and the feedback is inhibitory. MBON05's
> glutamate carries 612 of the 656 gamma-4 MBON-to-DAN synapses, 94% of them contralateral, so
> depressing the KC-to-MBON05 drive releases the gamma-4 DANs instead of silencing them: one
> pairing raises the DAN response to the next reinforcement pulse by +0.0121 spikes per cell per
> pulse and the trained cue's own dose by 24%, both against a silenced-MBON drift control on the
> same rasters. At the frozen strengths MBON05 fires no spike and the loop is open, so 14 enters
> with the strength named and pinned at a KC-to-output level of 6.936, the level that reaches
> Cassenaer and Laurent 2007's locust unitary. 14's first perturbation is the sign test: silence
> MBON05 alone against MBON21 and MBON29 alone and read the gamma-4 DAN response, since Cohn
> 2015 Fig 3D reads the compartment's net MBON-to-DAN influence as excitatory where this
> projection is inhibitory and states his effect is multisynaptic. A loop claim needs a launch
> length of 10 ms or shorter.

## What the comparison models predict here

Springer and Nawrot 2021 build the loop from an **excitatory** MBON onto its compartment's DAN,
so depressing that MBON shrinks the teaching signal and gives step-like acquisition and
extinction. Jiang and Litwin-Kumar 2021 meta-learn the output-circuit weights until
dopamine-gated plasticity solves the tasks, so the loop's sign is an outcome of training rather
than of anatomy. Neither carries connectome geometry, so neither predicts the sign, the count or
the laterality of the projection. This step does, and it predicts the opposite of both: a
depressing compartment releases its own teaching signal, measurably, with a silenced-MBON
control on the same rasters.

## Findings

- **A launch-length comparison reads identical arms unless it forces the host rule path.**
  `Session.run` builds a device view whenever `parallel.RULE_ON_DEVICE` is unset and a launch
  length is given, then sets `chunk = steps`. The first run read 2, 10 and 50 ms bit for bit
  identical on charge, spikes, DAN counts and strength.
- **Two reinforcement probes taken a pairing apart do not share a raster.** `Session.snapshot`
  carries `experiences`, so branches from one snapshot match but a snapshot two experiences
  later does not. The silenced arm shares those rasters and carries no feedback, so its move is
  the drift and every reported effect subtracts it.
- **`learning.dan_timing` counts over the burst's 230 ms window, `conditioning.dan` over 5 ms.**
  A delivered count compared to `circuit-baseline.md`'s table must use the second.
- **`conditioning.read`'s third positional parameter is named `cue`**, so a caller labelling its
  rows `cue=` collides with it.
- **`lif.reference_leak` re-solves on the full 165,122-cell reference graph whenever any
  uppercase `lif` table changes**, and caches one key, so an alternating grid re-solves twice
  per switch.
- **Hafez 2023's published KC-to-MBON conductance cites Hige 2015 for a locust number.** The
  preprint states plainly that the 1.58 mV is Cassenaer and Laurent 2007's and gives four
  reasons the transfer is weak; its synaptic tau 0.44 ms is Su and O'Dowd 2003's rise time, not
  their 1.4 ms decay.

## Limitations

- The cue is commanded on KC terminals, so the APL cannot shape it: the GATE track measured that
  every KC's membrane stays at rest there. Nothing here reads a KC's voltage, but the APL arms
  cannot test inhibition of the cue itself and the pin grid's odour row is the only place they
  could.
- The reversal seam moves `lif.E_I` for every GABA-receiving cell. The scope is measured above;
  a per-family reversal in `lif.FAMILIES` is the minimal form and the REVERSAL track owns it.
- The pin is a cross-species assumption and is not written into `lif.ROUTES`.
- Cohn 2015's DAN traces are min-max normalised per trace, so the comparison is by sign and p
  value alone, and the paper measures no DAN response before against after pairing.
- The optical probe's delivered count depends on the cue rate and is reported per condition.
