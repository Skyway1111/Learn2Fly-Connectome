# Kenyon cell physiology: Inada, Tsuchimoto and Kazama 2017

Dataset facts for step 8c, read on 2026-09-13 from the author-hosted PDF (Neuron 95:357,
doi 10.1016/j.neuron.2017.06.039, open archive; `kazamalab.riken.jp/pdf/Neuron_Inada_2017.pdf`
and `_supplement.pdf`, copies and extracted text under `data/papers/inada-2017/`). No raw
trace is deposited: no data statement, no repository link in Crossref, OpenAlex or Europe
PMC, one supplementary PDF with Figures S1 to S4 and Tables S1 and S2. Targets are digitized
from the figures, as `build_waveform.py` does for Ache 2019. Plan:
`docs/plans/2026-09-13-search-space.md`.

## The preparation

Ex vivo whole brain at room temperature, perfused saline with 1.5 mM Ca and 4 mM Mg.
Whole-cell current clamp at KC somata with 10 to 12 MOhm pipettes, the cell held near -60 mV
by hyperpolarizing current unless stated. PNs cell-attached, one per brain. Liquid junction
potential uncorrected. GABA antagonists: picrotoxin 5 uM (PTX) and CGP54626 10 uM (CGP).
TTX 1 uM.

## The stimuli

- **Single glomeruli (Figure 1).** ReaChR in VT33006-Gal4 labels 44 of 51 glomeruli (Table
  S1; not DC4, DM1, DP1l, V, VL1, VL2p, VM6). A pulsed 960 nm laser at 10 mW scans one 12 x
  12 um ROI at a time over a 6 x 6 grid and 18 planes 5 um apart. The lateral resolution is
  15.8 um, one glomerulus. PNs spike in 15 of 25 glomeruli tested at that power, reliably
  (Figure S1E, F). Under one ROI a PN peaks at 0 to 150 Hz and a KC at 0 to 15 mV (Figure
  S1G, 81 ROIs from 11 PNs, 67 ROIs from 9 KCs). Coactivation stimulates two or three ROIs
  173 ms apart.
- **Thirteen PNs (Figures 3, S3).** ReaChR in Mz19-Gal4, glomeruli DA1, DC3 and VA1d, under
  a 470 nm LED pulsed at 80 Hz at 0.7 to 11 uW; the PNs fire to 200 Hz (Figure S3A). A KC
  counts as connected when its dye-filled claws touch Mz19 boutons.
- **Current injection (Figures 2, 4).** Steps into the KC soma; Figure 4 uses 500 ms at 5
  to 40 pA.
- **APL (Figures 3G, 5).** ACh iontophoresis into the calyx for 500 ms; Arch in APL-Gal4
  under continuous light to silence; CsChrimson in APL under a 590 nm LED to activate.

## The measurements

| figure | observable | classes and n | values |
|---|---|---|---|
| 1G, 1H | coactivated response against the arithmetic sum of single-ROI responses | a/b 4, a'/b' 5, g 15 KCs | slope 0.89, 0.75, 0.86; all KCs 0.85, R2 0.81; three ROIs the same |
| 1I | the same at several holding potentials | 5 KCs | no difference from the sum (p 0.50); smaller responses when held depolarized, read as driving force |
| 2A | somatic input resistance | 24, 19, 33 | about 10 GOhm, no difference between classes (p 0.30) |
| 2B | firing rate against membrane potential under current steps | 15, 10, 7 | a'/b' steepest: about 14, 8 and 4 Hz at -30 mV, 22, 20 and 17 Hz at -20 mV for a'/b', a/b, g |
| 2C | firing threshold | 15, 10, 8 | a/b -39, a'/b' -44, g -36 mV; a'/b' lowest (p < 0.05 and 0.01) |
| 3B | a connected KC under Mz19 PNs at 0.7, 1.9 and 11 uW | one cell shown | a few mV of excitation, then a slow inhibition to about -5 mV over about 1 s at the strongest light |
| 3D, 3E | unconnected KCs under 6.5 uW | 19 KCs | k-means splits them: about half inhibited, -1 to -9 mV at 500 ms after light off, the rest near 0 |
| 3F | the offset under PTX plus CGP | 10 | about -5.5 to -2.5 mV |
| 3H | the offset after ACh iontophoresis with APL under Arch | 16 KCs from 5 brains, 7 paired | about -2.5 to -0.7 mV |
| 4C | offset 500 ms after a 500 ms current step against the spikes it evoked, 3 to 15 | 15, 19, 19 | slope about -0.2, -1.1, -0.1 mV per spike for a/b, a'/b', g; a'/b' steeper (p < 0.001) |
| 4D, 4E | the a'/b' slope under PTX plus CGP, and with APL under Arch | 7, 8, 7 and 6, 6, 7 | about -1.1 to -0.4, and -1.1 to -0.3 |
| S4 | the a'/b' slope under TTX | 5, 6, 5 | to about 0: KC spikes are needed |
| 5C | the APL CsChrimson response, normalized | 10 | saline 1, PTX about 0.6, PTX plus CGP about 0.3 |
| 5D, 5E | KC response against APL light intensity, exponential fit | 5, 8, 9 | saturates near -10 mV; offset, steepness and gain the same across classes (p 0.92, 0.24, 0.72) |

Figures 6 to 8 image APL lobes and KC populations in vivo under ethyl butyrate at five
dilutions and are not used here.

## What the paper concludes

KCs sum PN inputs linearly regardless of glomerulus. a'/b' KCs are the most excitable at
equal input resistance, through threshold. PN input recruits local GABAergic inhibition from
APL in some KCs and not in others of the same brain. One a'/b' KC spike recruits APL five to
ten times more strongly than an a/b or g spike, while APL inhibits every class equally, so
the specificity sits on the KC-to-APL side. APL responds within one lobe at weak odours and
across all lobes at strong ones.

## Mapping into MaleCNS

Counted in `neurons.parquet` on 2026-09-13.

| paper | MaleCNS types | cells | median input synapses |
|---|---|---|---|
| a/b KC | KCab-c, KCab-m, KCab-p, KCab-s | 1,810 | 425 |
| a'/b' KC | KCa'b'-ap1, KCa'b'-ap2, KCa'b'-m | 695 | 545 |
| g KC | KCg-d, KCg-m, KCg-s1 to s4 | 1,557 | 609 |
| APL | APL | 2, one per side, GABA | 117,013 |
| Mz19 PNs | DA1_lPN, DA1_vPN, DC3_adPN, VA1d_adPN, VA1d_vPN | | |
| VT33006 glomeruli | the uniglomerular `<glomerulus>_adPN`, `_lPN` and `_vPN` types of the 44 in Table S1 | | |

One ROI in Figure 1 is one glomerulus's PNs, two to eight cells, at the rates of Figure S1E.
The three KC classes' input counts run opposite to their excitability order, and Figure 2A
finds no input-resistance difference either, so the class difference is not size.

## Calibration and prediction

Calibration: Figure 2B and 2C set the per-class threshold and check it with the KC input
resistance and membrane time constant under current injection; Figure 1D and S1G check the
PN-to-KC strength at the recorded PN rate. Withheld: Figures 1G to 1I, 3B, 3D to 3F, 4C to
4E and 5C to 5E. The wiring alone predicts Figure 4C's class order from KC-to-APL synapses
per cell by class and Figure 5D's equality from APL-to-KC synapses per cell. That table is
committed before any target is digitized.

## Wiring prediction

Counted in the traced graph on 2026-09-13, before any figure was digitized. Inada Fig 4C is the
offset per KC spike by class, -0.2, -1.1 and -0.1 mV for a/b, a'/b' and g, read there as
a'/b' spikes recruiting APL five to ten times more strongly; Fig 5D is APL's inhibition equal
across classes. The wiring's own answer to both, synapses per cell:

| class | cells | KC to APL per KC | ratio to a/b | APL to KC per KC | ratio to a/b | PN synapses per KC |
|---|---|---|---|---|---|---|
| a/b | 1,810 | 43.4 | 1.00 | 33.6 | 1.00 | 84.8 |
| a'/b' | 695 | 59.8 | 1.38 | 64.7 | 1.93 | 79.4 |
| g | 1,556 | 57.9 | 1.33 | 58.1 | 1.73 | 116.9 |

So the wiring puts a'/b' 1.4x above a/b on the KC-to-APL side where the recording reads 5 to
10x, and puts g beside a'/b' where the recording puts g with a/b: the synapse count predicts
Fig 4C's order in part and its size not at all, so the class difference sits in the cells,
a'/b's threshold (-44 against -39 and -36) and what one of its spikes releases, not in its
synapse count. On the APL-to-KC side the wiring is unequal, a'/b' and g at 1.7 to 1.9x a/b,
where Fig 5D reads equal: a KC's input resistance (Inada Fig 2A, no class difference) does not
undo that, so the wiring predicts Fig 5D wrong unless APL's release onto a/b is larger per
contact. Both APLs are GABAergic with 117,013 input synapses each. The 29 Mz19 PNs (DA1, DC3,
VA1d) reach 407 a/b, 89 a'/b' and 601 g KCs with at least one synapse.

## Calibration

`kenyon.calibration_table` at the pinned reads, `build_kenyon.py`'s targets beside it; the
held-potential rate is the LIF's closed form, `1 / (refractory + tau_m ln((V - v_reset) / (V -
v_th)))`, which depends on no gain. Read on 2026-09-13.

| observable | a/b | a'/b' | g |
|---|---|---|---|
| R_in GOhm, rule at 0.93 / Fig 2A | 2.19 / 10.9 +- 1.1 | 1.74 / 11.5 +- 1.3 | 1.57 / 9.4 +- 0.6 |
| v_th mV, pinned / Fig 2C | -39 / -38.8 | -44 / -43.7 | -36 / -35.9 |
| rate at -30 mV, Hz, model / Fig 2B | 5.8 / 8 | 18 / 14 | 35 / 4 at tau_m 20; 3.8 at 200 |
| rate at -20 mV, Hz, model / Fig 2B | 9.9 / 20 | 28 / 22 | 62 / 17 at tau_m 20; 7 at 200 |

Three things the calibration says. The resistance rule under-reads every KC class fivefold,
the same failure the 13-family fit reported, so under the rule a KC's synaptic gain is a fifth
of the recorded cell's at the same conductance. The a/b and a'/b' rates at a held potential
sit within a factor of two of Fig 2B with the directly measured 190 and 118 ms, and would be
five times too fast at the R_in x C_m product of 26 ms, so the direct membrane constant is the
one the LIF needs. The g class has no direct measurement and at Shiu's 20 ms fires nine times
the recorded rate at -30 mV, inverting Inada's order of excitability; Turner 2008 measured
KC membrane constants above 200 ms without naming the class, and g takes that bound as its
read (`lif.TAU_M`), which puts it at 3.8 and 7 Hz against 4 and 17.

## Prediction and score

`python -u kenyon.py` at `PARAMS`, the step-8 fit's best trial, seed 0, `data/kenyon.log`; the
withheld figures' predictions were computed in one run with their targets, so the table is a
score, and the targets' script `build_kenyon.py` enters the repository in the commit after
this one. Twenty probed KCs per class per condition; no run was censored.

| observable | class | predicted | recorded | n |
|---|---|---|---|---|
| single glomerulus peak, mV (Fig 1D, S1G, calibration) | all | 8.0 | up to 15 | 9 |
| summation slope (Fig 1G) | all | 0.847 | 0.85 | 24 |
| summation slope | a/b, a'/b', g | 0.80, 0.92, 0.88 | 0.89, 0.75, 0.86 | 4, 5, 15 |
| offset per KC spike, mV (Fig 4C) | a/b, a'/b', g | -0.000, -0.005, 0.000 | -0.2, -1.1, -0.1 | 15, 19, 19 |
| unconnected KCs inhibited under Mz19 (Fig 3D, 3E) | all | 0% | about 50% | 19 |
| APL saturation, mV (Fig 5D) | all, by class | -0.44; -0.40, -0.44, -0.48 | -10, equal across classes | 22 |
| APL share under picrotoxin (Fig 5C) | all | 0.39 | 0.61 +- 0.05 | 10 |
| APL share under picrotoxin plus CGP | all | -0.09 | 0.26 +- 0.05 | 10 |

Fig 3 in full: connected KCs depolarise 2.5 to 3.1 mV during the Mz19 train with 0 to 0.05
spikes each and 0.03 to 0.18 mV of offset after it; unconnected KCs move under 0.06 mV.

What holds: linear summation, 0.847 against 0.85 over all KCs and each class within 0.17 of
its recording, with the class order not reproduced (a'/b' reads highest here, lowest in the
fly). At this gain a KC's conductance load is small, so the exponential-Euler cell is near
linear, and the wiring supplies the rest: the KCs that receive two glomeruli sum them. The
calibration figure sits at half: one glomerulus's PNs at 150 Hz peak a KC at 6 to 8 mV where
the recording reaches 15, so `G_SYN * gain * R_KC` is about half the fly's, the resistance
rule's fivefold under-read partly offset by the fitted gain.

What fails, all through APL: every KC-to-APL-to-KC number is 20 to 100 times too small. A
KC's own spikes leave no offset, no unconnected KC is inhibited, APL driven at 400 Hz
hyperpolarises a KC by 0.44 mV where the fly saturates at 10, and the drug shares are those of
a graded cell whose inhibition is already near zero. The class equality of Fig 5D holds
trivially at that size. APL's 117,013 input synapses put it at 0.075 x (16,000 / 117,013) **
0.93 = 12 MOhm under the rule, so 14 mV of drive at V_GRADED 10 is what a whole KC
population produces and one KC spike produces nothing; the graded unit's factor is a
declared scale, and this figure says it is 20 to 100 times too small, or APL's resistance is
not the rule's. The PTX share reads 0.39 against 0.61 because the model has no GABA-B and
its picrotoxin keeps 0.43 of each GABA weight; the difference is the small numbers' noise.

## After 9a

Step 9a's two data fixes, committed before this rerun (`docs/plans/2026-09-13-self-regulation.md`):
the resistance rule is `R = R_X_N / N` with every recorded family at its recording, `lif.R_IN`
now one KC row at 10 GOhm and APL at 120 MOhm, and `R_X_N` the geometric mean of R x N over
the 12 rows, 4,294.6 GOhm.synapse, RMS log10 error 0.313, all calibration
(`physiology.print_resistance`); and the KC-to-KC fast excitation is zero through
`lif.ROUTES`, 642,933 edges and 1.15M synapses, with the graph and `in_synapses` untouched.
What the rule changes: a KC from 2.2 GOhm to 10, APL from 12 MOhm to 120, a DM6 PN from 0.44
GOhm to 1.8, the median cell from 2.6 to 12.3, so the brain is about 4.7 times more
excitable per synapse and the ORN drive is unchanged.

Predictions, written before any rerun. The gain grid for `reflexes.py --gain --no-null
--seeds 3` is fixed here: 0.002, 0.005, 0.007, 0.01, 0.014, 0.02.

- **Ignition.** The wall moves from gain 0.05 to about 0.01, the excitability ratio: quiet at
  0.002 and 0.005 (unforced network under 0.5 Hz, PN under 5 Hz), the antennal lobe saturated
  at 0.007 (PN and LN above 25 Hz, network under 1 Hz), the brain ignited at 0.01 (network above
  1 Hz) and censored at 0.014 and 0.02. The first family is ALPN and ALLN, as in
  `research/gain-wall.md`, since the KC-to-KC zero does not touch the antennal lobe.
- **At `PARAMS` (gain 0.049) every Kenyon run is censored**, the brain past its cap from the
  baseline on. The benchmark is therefore also rerun at gain 0.005, the largest quiet gain on
  the grid, and each row below carries its prediction there. The scaling is linear in gain
  times R_KC where APL is forced (0.005 / 0.049 x 10 / 2.2 = 0.464) and gains a further
  10x on the KC-to-APL leg where a KC's spike drives APL (APL's own resistance, 12 to 120 MOhm).

| row | 8d at PARAMS | predicted at gain 0.005 | why |
|---|---|---|---|
| single-glomerulus peak, mV | 8.0 | 3.7 | linear in gain x R_KC |
| summation slope, all | 0.847 | 0.85 to 0.95 | a lower load, so nearer linear |
| offset per KC spike, mV, a/b, a'/b', g | -0.000, -0.005, 0.000 | -0.00, -0.02, -0.00 | 0.464 x 10, still near zero |
| unconnected KCs inhibited | 0% | 0% | APL's effect stays under 1 mV |
| APL saturation, mV, all | -0.44 | -0.20, equal across classes | APL forced, so 0.464 |
| APL share under PTX | 0.39 | 0.43 plus noise | no GABA-B yet, the blocked fraction |
| APL share under PTX plus CGP | -0.09 | 0 plus noise | |
| KC rest rate, Hz (new row) | 31.5 on the ignited seed | 0.00 at 0.005, above 1 at 0.01 | the KC loop is cut, PNs rest |
| calibration R_in, GOhm | 2.19, 1.74, 1.57 | 10, 10, 10 | the recording |

The KC-to-KC zero changes no Fig 1 or Fig 3 row on its own: at this load a probed KC's
depolarisation comes from its PNs, and the offset row's forced KCs do not excite the
probed cell through the loop, which was already near zero. If the calyx figures (Fig 1D,
1G) move the wrong way, the calyx split of KC-to-KC edges waits on the synapse-point file.

### Results, 9a

`python kenyon.py` and `python kenyon.py --gain 0.005`, seed 0, `data/kenyon-9a.log` and
`data/kenyon-9a-gain0.005.log`; `python reflexes.py --gain g --no-null --seeds 3` over the
grid, `data/reflexes-9a-gain*.log`; the KC rest rate and the first spikers from a probe on the
rest trial at seed 0. Read on 2026-09-13 after the prediction above was committed (`2f57d87`).

| row | predicted at gain 0.005 | rerun at 0.005 | error |
|---|---|---|---|
| every run at `PARAMS` censored | yes | 27 of 27 censored | none |
| single-glomerulus peak, mV | 3.7 | 5.1 | +38% |
| summation slope, all | 0.85 to 0.95 | 0.880 (a/b 0.83, a'/b' 0.93, g 0.89) | inside |
| offset per KC spike, mV | -0.00, -0.02, -0.00 | -0.000, -0.000, -0.000 | inside |
| unconnected KCs inhibited | 0% | 0% | none |
| APL saturation, mV, all | -0.20, equal across classes | -0.28; a/b -0.19, a'/b' -0.32, g -0.33 | +40%, a/b half the others |
| APL share under PTX | 0.43 | 0.438 | none |
| APL share under PTX plus CGP | 0 | -0.000 | none |
| KC rest rate, Hz | 0.00 at 0.005, above 1 at 0.01 | 0.000 at 0.005, 0.007, 0.01 | wrong at 0.01: the brain is quiet there |
| calibration R_in, GOhm | 10 per class | 10 per class | none |

| gain | predicted | gate at Shiu's constants, 3 seeds | PN, LN rest Hz | first 2,000 unforced spikers at rest |
|---|---|---|---|---|
| 0.002 | quiet | quiet, MN9 0, relays 20 Hz | 0.00, 0.00 | olfactory 1,806, gustatory 133, ALLN 38 |
| 0.005 | quiet | quiet (net 0.001 Hz), MN9 0, relays 63 Hz | 0.10, 0.36 | olfactory, gustatory, ALLN 38 |
| 0.007 | antennal lobe saturated | quiet (net 0.003), MN9 0, relays 79 Hz | 0.25, 0.60 | olfactory, gustatory, ALLN 57 |
| 0.01 | ignited | quiet (net 0.006), MN9 0, relays 96 Hz | 0.64, 0.85 | olfactory, gustatory, ALLN 89, ALPN 54 |
| 0.014 | censored | censored at rest | | olfactory 1,082, ALPN 314, cb_intrinsic 303, ALLN 193 |
| 0.02 | censored | censored at rest | | |

What moved as predicted: the Kenyon rows that scale with gain times R_KC, all within 40%, and
the wall's position, 0.05 to between 0.01 and 0.014, the excitability ratio. What did not: the
antennal lobe does not saturate before the brain ignites. Under 8d's kernel a forced ORN
terminal fired on its cholinergic LN input, 15.9 Hz against the 10.7 forced, and the rule's
49 GOhm terminals made that the lobe's first instability; with forced cells as terminals
(the commit above) the lobe rests at PN 0.1 to 0.6 Hz and LN 0.4 to 0.9 up to gain 0.01,
under the fly's 1 to 5 and 2.3 to 4.6, and the first cells over the cap at 0.014 are PNs,
central-brain intrinsics and LNs together. The taste relays fire at 63 to 96 Hz under sugar
from gain 0.005 with MN9 silent at every quiet gain, so the wall is unchanged in kind: no
gain rests the brain and feeds. The KC-to-KC zero changed no Kenyon row, as predicted; the
calyx split is not needed on this evidence. The single-glomerulus peak reads 5.1 mV against
the recorded 15 and the APL saturation 0.28 against 10: at a gain the brain tolerates a KC's
synaptic gain is a third of the fly's and APL's effect a thirtieth, the 8d finding at the
new resistances, and 9b's inhibition by receptor is what changes the APL rows next.

## At the frozen model: the prediction before the rerun

`reflexes.PARAMS` is the class defaults at gain 0.0565 (15a's phase B), 11.3 times 9a's quiet
gain 0.005 on the same resistances, and the eLN limbs are zero through `ROUTES` since 9f, so
the brain rests. Committed before `python kenyon.py` runs on it:

- Every run completes: the brain at this gain rests at 0.003 Hz and the Kenyon stimuli are
  local drives.
- The rows that scale with gain times the KC's resistance move by 11.3 from 9a's reads: the
  APL saturation from -0.28 to about -3 mV against the recorded -10, the class order kept
  (a/b half the others); the single-glomerulus peak from 5.1 mV to above the a/b threshold
  32 mV above rest, so the probed KCs spike under one glomerulus at 150 Hz and the Fig 1D
  row reads as a spike count, not a peak; the summation slope stays near 0.85 for the
  probes that stay subthreshold and falls where they cross.
- The named failure shrinks from 20 to 100 times to about three on the APL rows: the
  offset per KC spike stays near 0 (a whole-cell APL at 120 MOhm moves under 0.1 mV on
  one spike), no unconnected KC is inhibited under Mz19, and the drug shares read the
  blocked fractions plus noise (0.43 and 0), since no GABA-B row is in force.
- The calibration rows are unchanged: R_in 10 GOhm per class, the thresholds and the held
  rates from `FAMILIES`.

That is the failure 15c's compartments enter against: a factor of three on Fig 5D, and
Fig 4C's offset after a KC's own spikes and Fig 3D's unconnected KCs, which a whole-cell
APL cannot make at any gain.

### Results at the frozen model

`python kenyon.py`, seed 0, `data/kenyon-15a-B.log`, no run censored.

| row | predicted | read | recorded |
|---|---|---|---|
| APL saturation, mV, all | about -3 | -10.7 | -10 |
| APL saturation by class, a'/b', a/b, g | a/b half the others | -15.7, -6.2, -10.3 | equal across classes |
| single-glomerulus peak, mV | above the a/b threshold | 28.9 (the max; means 5 to 12) | 15 |
| summation slope, all | near 0.85, lower where probes cross | 0.645 (a/b 0.59, a'/b' 0.81, g 0.63) | 0.85 |
| offset per KC spike, mV, a/b, a'/b', g | near 0 | -0.016, -0.038, -0.004 | -0.2, -1.1, -0.1 |
| unconnected KCs inhibited | 0% | 0% | about 50% |
| APL share under PTX | 0.43 plus noise | 0.645 | 0.61 |
| APL share under PTX plus CGP | 0 | -0.007 | 0.26 |

The APL saturation lands on the recording, 3.4 times the linear prediction: APL's drive
onto a KC is not linear in gain at 120 MOhm, since the graded factor `(v - rest)+ /
V_GRADED` grows with APL's own depolarisation under its forced drive, and the KC's
conductance load at this gain is not small. What the frozen model leaves for 15c is
the class order (a'/b' 2.5 times a/b where the fly reads them equal), the offset after a
KC's own spikes (5 to 30 times too small), the unconnected KCs (none inhibited), the
GABA-B share (no row in force on the KCs), and the calyx rows: the single-glomerulus peak
now overshoots the recording by two and the summation slope has fallen under it, both the
signature of KCs crossing threshold under one glomerulus at 150 Hz. The Kenyon benchmark
moves to the mushroom-body circuit (10a) from here.

## 10a: the circuit before the rule, the bars before the run

`kenyon.mushroom_body(c)`: the 4,505 KC, MBON, DAN, APL and DPM cells with their 11,652
presynaptic cells as a silent boundary supplying 22.5% of the circuit's input synapses; the
383 cholinergic uniglomerular PNs on it rest at Turner 2008's 4.6 Hz as terminals and follow
Olsen 2010's Eq 1 (Rmax 165, sigma 12, exponent 1.5) over DoOR's ORN rates under an odour,
the 500 ms valve of Turner's protocol; the other PNs, the 661 central-complex cells and the
10,494 unclassed inputs stay silent, the DANs with them (no tonic rate is pinned; Berry
2012's is 10b's). The synapse file resolves the lobes, the peduncle and the calyx and no
compartment (`build_mb_synapses.py`: gL 1.13M, CA 0.51M, aL 0.38M, b'L 0.36M, bL 0.32M,
a'L 0.17M, PED 0.16M of the 3.92M synapses with an endpoint in the circuit), so 15c's APL
nodes are those seven plus one for the rest, and 10b's compartments come from the MBON
type (the DAN-to-MBON pairing checks: PAM08 and PAM07 onto MBON05 in gL, PAM06 onto MBON03
in b'L, PAM10 onto MBON06 in bL, PAM11 onto MBON07 in aL). 9a's calyx split by-product:
33,915 of the 1.15M KC-to-KC synapses sit in the calyx, 3%, against Li 2020's 12%.

The withheld rows, committed before `python kenyon.py --circuit --odours` runs, read over
0 to 2 s after odour onset (Turner's window) on the KCs of the circuit:

| row | bar | source |
|---|---|---|
| KCs recruited per odour, a spike in the window | 6 +- 5% | Turner 2008, 25 odours, n 71 KCs; Chen's 3 s.d. criterion on calcium is the same count in a silent population |
| population sparseness per odour | 0.94 +- 0.02 | Chen 2026 Fig 2D, normal sleep, n 18, on their S_p (Treves and Rolls, corrected for N) over spike counts |
| the similar pair's overlap, 4O:1M against 1O:4M, Fisher z | 0.52 +- 0.1 | Chen 2026 Fig 2E, normal sleep |
| the dissimilar pair's overlap, 4O:1M against PA | 0.42 +- 0.1 | Chen 2026 Fig 2F, normal sleep |
| similar above dissimilar | z(similar) > z(dissimilar) | Chen 2026 Fig 2C's matrix |

The odours' ORN rates come from DoOR's merged matrix (`door_response_matrix.csv`,
`data/hallem-2006/`) back-transformed to Hallem 2006's scale, since Hallem's own screen has
neither 3-octanol nor 4-methylcyclohexanol; DoOR covers 3-octanol on 40 of 52 receptors and
4-methylcyclohexanol on 19, a receptor it lacks reading 0, and a 4:1 mixture is the
proportion-weighted sum clipped at the scale's top, labelled as such.

Predictions: at the frozen gain a glomerulus at 150 Hz fires the KCs it reaches (the Fig 1D
row above), so an odour that drives ten glomeruli above 100 Hz recruits far more than 6% of
KCs, likely 20 to 40%, with sparseness under 0.8; the whole-cell APL at 120 MOhm, which
hyperpolarises every KC by 10 mV under its own 400 Hz drive, will not restore the fly's
sparseness, since its inhibition is uniform and late; the similar pair's overlap reads above
the dissimilar pair's, as the ORN vectors' overlap orders them, but both z values sit above
Chen's because the population is dense. 15c's compartments (`--compartments`) then enter
against the Inada rows the frozen model leaves (the class order, the offset, the unconnected
KCs) and are read on these rows beside them; the sleep-loss intervention waits on a pass.

### Results: the circuit with the whole-cell APL

`python kenyon.py --circuit --odours`, seed 0, `data/kenyon-10a-circuit.log`, no run
censored; the probe `data/probe_10a_odour.py`.

| row | bar | read |
|---|---|---|
| KCs recruited per odour | 6 +- 5% | 0% under every odour and both mixtures |
| population sparseness | 0.94 | 1 (nan where no KC fires) |
| the pairs' overlap | z 0.52, 0.42, similar above dissimilar | nan, nan |

The prediction was wrong in the other direction: not a dense population but a silent one.
The PNs fire as forced (7,198 spikes in the 500 ms odour against 7,469 expected), the
best-driven gamma KCs, 156 to 159 PN synapses from PNs above 100 Hz, peak at -29 to -33 mV
against their -8 mV threshold, and no KC of any class crosses. With APL silenced 42% of the
KCs fire (12,416 spikes over 2 s; a/b peaks -20, a'/b' -32, g -9 to -13 mV), inside the
prediction's 20 to 40%. APL itself rises from -50 to -32 mV under the odour, a graded factor
near two per block onto every KC at once, and that whole-cell shunt is what the fly's 6%
sits between: the model's APL is uniform and, on the circuit, too strong, where the frozen
model on the whole brain read it as too weak.

The Inada rows on the circuit (one KC per Fig 4C run, the boundary silent, the uniglomerular
PNs at 4.6 Hz): single-glomerulus peak 24.6 mV (recorded 15), summation slope 0.61 (0.85;
a'/b' 0.67, a/b 0.66, g 0.70), the offset per KC's own spike 0.000 in every class (-0.2,
-1.1, -0.1: one KC's spikes move the whole-cell APL not at all), unconnected KCs inhibited
under Mz19 78% (about 50%, the row the full graph read at 0%: with the circuit's PNs at
their rest APL sits high enough to reach every KC), APL saturation -9.6 mV (a'/b' -15.0,
a/b -4.6, g -9.1 against -10 equal across classes), the PTX share 0.42 (0.61) and the
PTX-plus-CGP share -0.72 (0.26; every GABA weight gone, the KC depolarises under the light).

### Results: APL as compartments, 15c

`python kenyon.py --compartments --odours`, seed 0, `data/kenyon-10a-compartments.log`: the
same circuit with each APL split into eight graded nodes, one per neuropil the synapse file
resolves and one for the rest, every contact kept, no other change.

| row | bar | whole-cell APL | APL as compartments |
|---|---|---|---|
| KCs recruited per odour, OCT, MCH, PA, 4O:1M, 1O:4M | 6 +- 5% | 0, 0, 0, 0, 0 | 5.4, 2.9, 7.1, 5.3, 4.6% |
| population sparseness | 0.94 +- 0.02 | 1 | 0.976, 0.988, 0.967, 0.976, 0.980 |
| the similar pair's overlap, z | 0.52 +- 0.1 | nan | 1.40 |
| the dissimilar pair's overlap, z | 0.42 +- 0.1 | nan | 0.59 |
| similar above dissimilar | yes | no read | yes |
| offset per own spike, a/b, a'/b', g | -0.2, -1.1, -0.1 | 0, 0, 0 | -0.006, -0.001, 0 |
| unconnected KCs inhibited under Mz19 | about 50% | 78% | 13% |
| APL saturation, all | -10 | -9.6 | -9.6 |
| single-glomerulus peak, summation slope | 15, 0.85 | 24.6, 0.61 | 31.2, 0.71 |

The compartments recruit KCs inside Turner's bar, but also multiply APL's aggregate leak
conductance and capacitance eightfold. A whole cell at 15 MOhm supplies the loading control
for eight nodes at 120 MOhm. Recruitment alone cannot identify locality. Similar-odour
overlap remains far above Chen's value, so the recruitment result is not a representation
pass. The direct APL saturation columns above used forced spikes and are superseded by
step 1's graded-conductance assay below.

The offset and unconnected rows remain separate constraints. Spatial recruitment could
explain which KCs are inhibited. Passive coupling among 20 ms nodes supplies no intrinsic
500 ms persistence. Step 4 separates strength, locality at matched loading, and slow
inhibition before another mechanism is adopted.

## Step 1: graded APL and the loading control

`python kenyon.py --apl-only`, also with `--circuit` and `--compartments`, seed 0.
The logs are `data/kenyon-step1-full.log`, `data/kenyon-step1-circuit.log`, and
`data/kenyon-step1-compartments.log`. Every condition prints its model identity. All runs
are uncensored. Light adds conductance at 0 mV reversal, and APL emits no forced spikes.

Inada's methods specify 80 Hz amber light but do not calibrate opsin conductance or duty
cycle. Fig 5B's amber bar spans 1 s. These runs use that duration with effective sustained
conductances of 1, 4, 16, and 64 nS. They do not
map nS onto the paper's optical intensities. The saturation column reads 64 nS. Both drug
conditions use 4 nS. Each KC's response subtracts its own preceding 100 ms baseline.

The model retains native KC operating points. Inada held cells near -60 mV with injected
current, uncorrected for junction potential. Baseline subtraction does not match that
holding current or equalize inhibitory driving force. Class-wise differences therefore
cannot be assigned to transmission alone. The existing PTX arm keeps 0.428571 of every
GABA weight. With no KC GABA-B route in force, this is a phenomenological blocker arm,
not selective removal of GABA-A transmission.

| Preparation | Saturation, mV | a'/b' | a/b | g | PTX share | PTX plus CGP share |
|---|---:|---:|---:|---:|---:|---:|
| Recorded | -10 | Equal across classes | Equal | Equal | 0.61 +- 0.05 | 0.26 +- 0.05 |
| Full brain | -12.420 | -17.850 | -7.634 | -11.776 | 0.919 | 0.010 |
| Bounded circuit | -6.705 | -7.474 | -6.569 | -6.073 | 1.346 | -0.006 |
| APL compartments | -13.978 | -18.723 | -10.738 | -12.473 | 0.991 | -0.003 |

The direct assay now stimulates a graded cell. Its drug rows still fail. A PTX response
larger than the intact response on the bounded circuit reads the changed network state and
pre-light baseline as well as receptor blockade. It cannot be interpreted as a receptor
fraction. No resistance, transmission, or slow-inhibition constant was refitted.

### Loading and overlap, six seeds

`python data/record_step1.py`, `data/record-step1.log`, seeds 0 to 5, the same five odours and
2 s KC count window as 10a. The scripts and logs are local derived artifacts in `data/`.
The whole-cell control changes APL from 120 to 15 MOhm at the same membrane constant.
That matches the aggregate leak conductance and capacitance of eight 120 MOhm nodes.

| APL preparation | Recruitment range across odours and seeds | Similar KC r, mean +- SD | Similar KC z | Dissimilar KC r | Dissimilar KC z |
|---|---:|---:|---:|---:|---:|
| Whole, 120 MOhm | 0 to 0.049% | Undefined on silent trials | Undefined | Undefined | Undefined |
| Whole, 15 MOhm | 2.19 to 6.08% | 0.843 +- 0.026 | 1.236 +- 0.091 | 0.525 +- 0.019 | 0.584 +- 0.026 |
| Eight nodes per APL, 120 MOhm each | 2.83 to 7.54% | 0.860 +- 0.023 | 1.297 +- 0.088 | 0.561 +- 0.019 | 0.634 +- 0.028 |

Both loading-matched preparations recruit inside Turner's 1 to 11% bar. Their odour rows
are close, but not identical. Recruitment does not establish a need for locality. Both
similar-pair correlations remain well above Chen's z 0.52, or r 0.48.

| Prescribed input representation | Similar pair r | Dissimilar pair r |
|---|---:|---:|
| ORN rates, one entry per DoOR glomerulus | 0.689 | 0.656 |
| PN rates, one entry per driven PN in the bounded circuit | 0.958 | 0.573 |

The PN row is the actual prescribed input-rate vector, not measured PN spike-count
correlation. The ORN and PN rows have different population weights and coverage. KC count
correlations sit below the prescribed PN-rate correlation. Finite spike sampling also
contributes, so that decrease alone does not establish circuit decorrelation. Neither APL
preparation reaches Chen's comparison value. Step 4 tests per-claw drive before judging locality.
