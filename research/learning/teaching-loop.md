# The teaching loop: the MBON's reversal, the KC-to-MBON pin, and the MBON-to-DAN feedback

Roadmap step 8's record. Every number is a model result from `python -m learn2fly.learning.teaching` at six seeds
unless labelled otherwise. Evidence: `data/teaching-step8.log`, 90 s, 46 of 50 declared bounds, exit
1 for four scientific misses; `data/teaching-step8-{census,reversal,tests}.log` and
`data/teaching-{pin,loops,dans,launch}.parquet`, bundle `teaching-step8`; the reversal on MBON05's
own family row is `data/teaching-step8-local.log`, bundle `teaching-step8-local`. Identity `code=e54cadd2a7a5b8c4
graph=27e368cac915e7ba`, rule `dfacca024c1686ca`, the frozen appetitive gamma-4 circuit
`conditioning.FROZEN`. Plan [2026-09-16-teaching](../../docs/plans/2026-09-16-teaching.md).

**The finding.** The gamma-4 teaching signal is under MBON feedback, the feedback is inhibitory, and
at the frozen strengths it is silent: MBON05 carries 93.3% of the compartment's MBON-to-DAN synapses
and fires no spike under any cue tested. Given the one strength a source constrains, the loop closes
and runs backwards from the published models: depressing the compartment **releases** its own DANs,
so the response to a predicted cue's reinforcement rises.

## The MBON's inhibitory reversal

Observation, Hige 2015 STAR Methods, "In vivo whole-cell recordings". The external saline is the
Wilson lab's, the same one Inada used, so external chloride is 117 mM. The voltage-clamp pipette,
the frame `HOLD_MV` lives in, carries KCl 1 as its only named chloride beside QX-314 10; the
current-clamp one, where the spikes are read, carries CaCl2 0.1 and no QX-314. Hige cites Wilson et
al. 2004 and states no junction-potential correction, as Inada does, so his frame is the model's.
`teaching.PIPETTES` holds both; Nernst at 25 C, `lif.JUNCTION_MV` 13 mV.

| Pipette | Chloride in, mM | E_Cl, mV | Model frame, mV | Below `HOLD_MV` |
|---|---:|---:|---:|---|
| voltage clamp, KCl 1 | 1.0 | -122.35 | **-109.35** | yes |
| voltage clamp, QX-314 chloride | 11.0 | -60.74 | -47.74 | no |
| current clamp, CaCl2 0.1 | 0.2 | -163.70 | -150.70 | yes |

Assumption. The pin is the voltage-clamp solution as the paper states it, -109.35 mV in the model's
frame, which is Inada's KC number to 0.05 mV because both pipettes carry 1 mM KCl against the same
saline. At `HOLD_MV` the driving force on the shunt goes from 0 to +49.35 mV. `lif.E_I` -60 mV is
Wilson and Laurent 2005's PN pipette and is refuted for this MBON at Hige's own hold, as step 6
refuted it for KCs at Inada's. The open item is QX-314, sold as the chloride and as the bromide salt
with Hige naming neither: at 11 mM the reversal is -47.74 mV, above the hold, and the conclusion
flips. Every row is a prediction for its pipette, not an intact-fly value, and the current-clamp
row, -150.70 mV, is not the condition of every spike observation: Hige pools cell-attached
recordings, n 1 or 2 per figure, whose chloride is the cell's own.

## What the reversal does to the APL shunt

Model result, the reference APL unless the row says otherwise; the -60 mV rows reproduce
`circuit-baseline.md`'s table to its printed digits. `charge_pc` is the excitatory charge with
no GABA term, `clamp_pc` the mixed voltage-clamp read at `HOLD_MV`, inward positive.

| Pattern | APL | E_I | Spikes | charge, pC | clamp, pC | Peak, mV | gi, nS |
|---|---|---:|---:|---:|---:|---:|---:|
| 5% 20 Hz | reference | -60 | 0 | 29.39 | +29.39 | -52.16 | 6.22 |
| 5% 20 Hz | reference | -109.35 | 0 | 29.39 | **-355.10** | **-61.00** | 5.57 |
| 20% 100 Hz | reference | -60 | 0 | 577.95 | +577.95 | -38.53 | 26.59 |
| 20% 100 Hz | reference | -109.35 | 0 | 577.87 | **-1201.19** | **-50.77** | 25.75 |
| 20% 100 Hz | silenced | -109.35 | 94.3 | 457.5 | +434.7 | -31.78 | 0.33 |
| 20% 100 Hz | 15 MOhm | -109.35 | 0 | 577.9 | -126.9 | -34.58 | 10.20 |

**At Hige's own pipette chloride the shunt hyperpolarizes.** At the frozen cue MBON05's peak falls
from -52.16 to -61.00 mV, below its own -52 mV rest: the cue drives the cell down. At the largest
pattern the peak falls 12.2 mV and the mixed clamp read turns from +578 pC inward to -1201 pC
outward, so at Hige's hold the model's MBON05 would record a GABA current and not the EPSC he
reports, and the 15 MOhm loading control loses its one spike. Silencing APL is the check: with no
GABA conductance the reversal cannot matter, and 94.3 against 100.8 spikes is the residual GABA from
other cells. Scope of the swap on the bounded circuit: 4,064 Kenyon cells take 236,149 GABA
synapses, 97 MBONs 38,216, 340 DANs 19,899, APL 3,612, DPM 1,750.

**On MBON05's own family row the shunt hyperpolarizes more.** `teaching.reversal` sets the
type's `lif.E_I_FAMILY` row, 2 cells with 1,307 GABA synapses, beside the network swap as the
comparison arm (`data/teaching-step8-local.log`, six seeds). At the frozen cue the peak falls to
-62.80 mV and the mixed clamp read to -400.5 pC, at the largest pattern to -52.01 mV and
-1259.1 pC, with `gi` at the -60 arm's 6.222 and 26.588 nS. The network swap above understated
the effect, since it hyperpolarized the APL too, 0.66 and 0.84 nS less delivered. The pin grid
moves only on MBON05, still silent at the pinned level at -109.35.

## The KC-to-MBON unitary, step 1's named search

Observation, a negative. **No unitary or miniature KC-to-MBON current is published for Drosophila.**
Yamada, Davidson and Hige 2024 (J Physiol, 10.1113/JP285745) record KC-to-MBON EPSCs in voltage
clamp and state: "We were unable to analyze the miniature EPSCs, the size of which could have
provided more mechanistic insight, due their small size." The search closes against a recorded
negative from the lab that would make it. Cohn 2015 Fig S6A is the closest read in this compartment,
spontaneous EPSCs in a gamma-4 MBON at -70 mV in explant, control amplitudes about 0 to 7 pA off the
figure axis. The one sourced unitary is cross-species: Cassenaer and Laurent 2007 (Nature 448:709),
locust KC to beta-lobe neuron, sharp-electrode paired recording in vivo, "Unitary EPSPs were large
(1.58 mV +- 1.11, n = 9 pairs)", range 0.55 to 4 mV, in about 2% of tested pairs.

Model result. One forced spike in each of 24 cue KCs, 100 ms apart, APL silenced: MBON05 **0.228 +-
0.160 mV** over 0.097 to 0.933, MBON21 0.180, MBON29 0.116, on a mean 23.3, 5.9 and 2.7 contacts per
edge; with APL at reference MBON05 reads 0.292. The model's unitary is **below the locust's recorded
minimum**, 6.9 times under its mean.

Assumption, the pin. The uniform `lif.ROUTES` KC-to-output level reaching Cassenaer's mean is
**6.936**, realising 1.542 mV, 0.976 of the target, with MBON21 at 1.225 and MBON29 at 0.790, all
three inside the locust range. It is reported and not written into `lif.ROUTES`: it is a
cross-species transfer from another cell class and a sharp electrode, and at that level MBON05's
peak clamp current on the frozen 5% 100 Hz cue reaches about 1,800 pA where Hige's gamma1pedc
odour EPSCs "typically exceeded 200 pA". That phrase is a floor on another cell type under an
odour, not a ceiling on a gamma-4 cell under a commanded cue, so it does not refute the level.
**The level is uncalibrated, and only a matched trace, the same cell type, cue and hold, can
decide it**, 13A's gain test ([loop physiology](loop-physiology.md)). The alternative reading is the cell, not the synapse: a unitary EPSP is the
synapse times the resistance, and MBON05's 0.208 GOhm is `R_X_N` over its 20,613 input synapses,
not a recording. The only recorded MBON input resistance, MBON-alpha3's 926 +- 55 MOhm (Hafez 2023,
n 5), puts the same synapse at **1.012 mV, inside the locust range with no change to the route**,
and no recorded resistance for MBON-gamma4 or MBON-gamma1pedc exists to decide between them.

Observation, a third negative. No recording of APL-to-MBON current, conductance or voltage exists in
any preparation: Inada 2017 records APL onto KCs with amplitudes on figure axes alone, Lin 2014,
Amin 2020 and Prisco 2021 are calcium imaging, and neither MBON voltage-clamp paper mentions APL
or GABA, so the model's 596 APL synapses onto MBON05 set that weight by contact count alone.

## The loops, anatomy

Model result, MaleCNS v1.0 traced selection. A census is anatomy, not physiology.

| MBON | Transmitter | DAN | Edges | Synapses | Ipsilateral |
|---|---|---|---:|---:|---:|
| MBON07 (alpha1) | glutamate | PAM11 (alpha1) | 22 | 74 | 73 |
| MBON05 | glutamate | PAM07 | 16 | 407 | 2 |
| MBON05 | glutamate | PAM08 | 40 | 205 | 12 |
| MBON21 and MBON29 | acetylcholine | PAM08, PAM07 | 38 | 44 | 25 |

Ichinose 2015's loop is present and ipsilateral, and MBON07 reaches no other compartment DAN but one
PAM08 edge of 2 synapses. It is not PAM-alpha1's largest MBON input: MBON06 (beta1>alpha, glutamate)
carries 279 synapses and MBON11 (gamma1pedc, GABA) 84, so Ichinose's block removes 74 of the 464
MBON synapses PAM-alpha1 receives, 16%.

MBON05 carries 612 of the 656 gamma-4 MBON-to-DAN synapses, 93.3%, all inhibitory under
`connectome.SIGN`, and the cholinergic pair supplies the 44 excitatory ones. Only 5.9% is
ipsilateral, so the frozen circuit's loop runs from the left-soma MBON05, the cell that receives the
right gamma KCs, onto the right-soma PAM cells it reinforces: selection by synaptic partner already
put both ends in the circuit. Every gamma DAN receives MBON synapses and all but gamma-3's are
dominated by inhibition, excitatory against inhibitory: PPL101 (g1, pedc) 312 / 613, PPL103 (g2)
179 / 463, PAM12 (g3) 412 / 226, PAM07 (g4) 175 / 937, PAM08 (g4) 292 / 787, PAM01 (g5) 63 / 320.

### The transmitter audit

Observation, Cohn 2015 Fig 3D. Activating the gamma-4 MBON with ATP on P2X2 excites the gamma-4
DANs, p 6.61e-6, and the gamma-5 DANs, p 1.30e-5, and inhibits the gamma-2 and gamma-3 DANs, p
1.61e-4 and 1.57e-3. Every DAN trace in that paper is min-max normalised per trace, so sign and the
paired-t p value are the whole of the comparable content, and Cohn states the influence is
multisynaptic.

Model result. The monosynaptic route carries the opposite sign and the receptor prior backs it.
Davie 2018 through `build_routes.GENES`, read by `teaching.receptor_prior`: GluClalpha is called on
78.8% of 222 PAM cells at mean 1.658, on 72.8% of 125 dopaminergic cells and on 64.6% of 257 MBONs,
all above `build_routes.EXPRESSED` 0.5, so the sign is not an artifact of the transmitter table. The
gene list holds no ionotropic excitatory glutamate receptor, so it cannot exclude one. Three
readings went to 13A's sign test ([loop physiology](loop-physiology.md)). Cohn's excitation could
come from the multisynaptic path he names, the PAM cells could carry an excitatory glutamate
receptor the gene list omits, or his driver could recruit the cholinergic MBON21 and MBON29.

## The teaching loop under the frozen rule

**The loop is open at the frozen strengths.** Across the pin grid, at both reversals, no output cell
fires one spike under the frozen 5% cue at 20 or 100 Hz or under an odour-driven PA cue at the
15 MOhm loading control, whose peak clamp current is 3 to 5 pA.

Model result, the optical drive, `conditioning`'s own 5 ms pulse windows. At the frozen 20 Hz cue
the 2 nS pulse delivers **0.4772 spikes per cell per pulse**, inside `circuit-baseline.md`'s 0.45 to
0.51; at 100 Hz it delivers 0.6747, pulses 1 and 2 at 0.88 and 0.91 and pulses 3 and 4 at 0.4516,
the cue's own KC drive depolarising the DANs, so the delivered count is a property of the condition
and not of the light.

At the pinned level the loop closes and it is inhibitory. Under the 5% 100 Hz cue before any pairing
the DAN set fires 10.67 spikes in the read window with MBON output live against 12.83 with it
silenced: **MBON feedback suppresses its own compartment's DANs by 2.17 spikes, 17%**, before any
learning. The DAN response to a reinforcement pulse before and after one pairing, on snapshot
branches, over each pulse's 230 ms window, beside re-exposure without reinforcement read as the DAN
set's spikes in the read window. The silenced arm shares the probes' rasters and carries no
feedback, so its move is the raster drift and each `via feedback` column subtracts it.

| Arm | probe before | after | moved | via feedback | cue untrained | trained | moved | via feedback |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| frozen | 0.697581 | 0.709677 | +0.012097 | 0.000000 | 11.00 | 11.67 | +0.67 | 0.00 |
| route 6.936 | 0.686828 | 0.711022 | +0.024194 | **+0.012097** | 9.00 | 11.83 | +2.83 | **+2.17** |
| route 6.936, MBON silent | 0.697581 | 0.709677 | +0.012097 | 0.000000 | 11.00 | 11.67 | +0.67 | 0.00 |

**The DAN response to a predicted cue's reinforcement rises; it does not fall.** One pairing takes
the cued gamma-4 strength from 1.0 to 0.0453 and MBON05's charge from 148.4 to 27.2 pC, a 81.7%
fall, and the DANs that reinforced it answer the next pulse with 1.8% more spikes per cell, exactly
doubling the arm's move over its own no-feedback control.

In dose units the pinned arm goes from 0.017574 to 0.023106 against the control's 0.021479 to
0.022781, so the trained cue raises the gamma-4 dose the rule's own `Compartments.dose` injects by
**+0.00423 pulse units through MBON feedback, 24% of the untrained dose**. The DANs still teach on
re-exposure, and more than before.

The other compartments, one probed cell each: none of PAM11 (alpha1), PAM01 (gamma5), PAM12
(gamma3), PPL103 (gamma2) or PPL101 (gamma1, pedc) fires a spike, trained or untrained, while their
input moves. PPL101's excitatory charge falls from 45.08 pC untrained to 38.19 trained and PAM12's
from 2.45 to 1.09, carried by the cholinergic MBON21 and MBON29 whose 143 and 43 synapses onto
PPL101 are depressed with the rest; PAM11 reads 0.17 pC either way, the cue being a gamma-lobe one.
**A trained cue's expression reaches the slower compartments' DANs as subthreshold current and
fires none of them.**

## Launch-length convergence

Model result, one snapshot, matched raster, the loop live at the pinned level; the 2, 10 and 50 ms
arms advance the rule on the host and `block` is the kernel advancing it at its own 1.8 ms block.

| Arm | MBON05 charge, pC | MBON05 spikes | DAN per pulse | Endogenous DAN spikes | gamma-4 dose | Mean log strength |
|---|---:|---:|---:|---:|---:|---:|
| 2 ms | 1006.294 | 14.00 | 0.686828 | 75.50 | 0.174760 | 0.001008 |
| 10 ms | 1005.224 | 14.33 | 0.686828 | 75.50 | 0.174760 | 0.001008 |
| 50 ms | 1004.505 | 14.17 | 0.688172 | 75.67 | 0.175085 | 0.001007 |
| block | 1006.302 | 14.00 | 0.686828 | 75.50 | 0.174760 | 0.001008 |

Against the 2 ms arm, with a trial CV of 0.0186 on the charge: 10 ms moves the charge 0.00106 and
the mean log strength 1.5e-08 with the teaching signal and the dose identical, the device block
7.8e-06 and 6.2e-15 and also identical; 50 ms moves the charge 0.00178 and the strength 1.4e-06,
both inside their bounds, but **its teaching signal does not converge**: a sixth of a DAN spike
appears, 0.00134 per cell per pulse, and the dose moves 0.00186 against the declared 1e-3. **The
four columns converge together at 10 ms and at the kernel's block, and not at 50 ms**, where the
currents and the learned state would have passed on their own. Exact trace integration is not
convergence of the loop, and a loop claim here is evidence at 10 ms or shorter.

## Branches

The roadmap's second and third branches are taken: "too weak at the frozen strengths" with the
three candidate strengths named above, and "the wrong sign" surviving the transmitter audit
against Cohn Fig 3D. The first, "falls through MBON feedback", is not as written, since at the
pinned level the response **rises**. Step 14's entry line is in [the roadmap](../../to-do.md).
The comparison models predict the fall: Springer and Nawrot 2021 build the loop from an
excitatory MBON, so depressing it shrinks the teaching signal, and Jiang and Litwin-Kumar 2021
meta-learn the output weights, so the sign is an outcome of training. Neither carries connectome
geometry, and this step predicts the opposite of both.

## Findings and limitations

- **A launch-length comparison reads identical arms unless it forces the host rule path.**
  `Session.run` builds a device view whenever `parallel.RULE_ON_DEVICE` is unset and a launch
  length is given, then sets `chunk = steps`, so the first run read every arm bit for bit identical.
- **Two reinforcement probes taken a pairing apart do not share a raster.** `Session.snapshot`
  carries `experiences`, so branches from one snapshot match and a snapshot two experiences later
  does not. The silenced arm supplies the drift and every reported effect subtracts it.
- Three call-site traps: **`learning.dan_timing` counts over the burst's 230 ms window and
  `conditioning.dan` over 5 ms**, so a delivered count compared to `circuit-baseline.md` must use
  the second; **`conditioning.read`'s third positional parameter is named `cue`**, so a `cue=`
  label collides; and **`lif.reference_leak` re-solves on the full 165,122-cell graph whenever any
  uppercase `lif` table changes** and caches one key, so an alternating grid re-solves per switch.
- **Hafez 2023's published KC-to-MBON conductance cites Hige 2015 for a locust number**, where its
  preprint says plainly the 1.58 mV is Cassenaer and Laurent's; its synaptic tau 0.44 ms is Su and
  O'Dowd 2003's rise time, not their 1.4 ms decay.

Limitations of the step:

- The cue is commanded on KC terminals, so the APL cannot shape it and every KC stays at rest
  ([gate](gate.md)); only the pin grid's odour row tests inhibition of the cue itself.
- The reversal is MBON05's family row in `lif.E_I_FAMILY`, both cells of the type, with the
  network swap as the declared comparison arm. A cell row waits for a recording that needs one.
- Cohn 2015 measures no DAN response before against after pairing, so sign is the only axis.
