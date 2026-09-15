# Kenyon-cell measurements and calibration

Reference and research history. Source observations, anatomical counts, and model calibration are labelled by section.
The 2026-09-13 calibration precedes the current Chen-family operating points.
[Model history](model-history.md) and [APL controls](apl-controls.md) preserve the later tests and corrections.

Dataset facts for step 8c, read on 2026-09-13 from the author-hosted PDF (Neuron 95:357,
doi 10.1016/j.neuron.2017.06.039, open archive; `kazamalab.riken.jp/pdf/Neuron_Inada_2017.pdf`
and `_supplement.pdf`, copies and extracted text under `data/papers/inada-2017/`). No raw
trace is deposited: no data statement, no repository link in Crossref, OpenAlex or Europe
PMC, one supplementary PDF with Figures S1 to S4 and Tables S1 and S2. Targets are digitized
from the figures, as `build_waveform.py` does for Ache 2019. Plan:
[the research index](../README.md).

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
The three KC classes' input counts run opposite to their excitability order.
Figure 2A detects no input-resistance difference. Input count alone does not predict the recorded class ordering.

## Calibration and prediction

Calibration: Figure 2B and 2C set the per-class threshold and check it with the KC input
resistance and membrane time constant under current injection; Figure 1D and S1G check the
PN-to-KC strength at the recorded PN rate. Withheld: Figures 1G to 1I, 3B, 3D to 3F, 4C to
4E and 5C to 5E. The initial design tested whether contact counts predicted Figure 4C's class order
and Figure 5D's class equality. The count table preceded target digitization.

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

The KC-to-APL count ratio for a'/b' versus a/b is 1.4, compared with the recorded 5 to 10.
Gamma contact counts resemble a'/b', while the recorded response resembles a/b.
The initial hypothesis assigned this mismatch to thresholds and release per spike.
The measured thresholds are -44, -39, and -36 mV for a'/b', a/b, and gamma.
These observations do not distinguish release from local recruitment or recording transfer.
APL-to-KC counts are 1.7 to 1.9 times larger for a'/b' and gamma than for a/b, despite similar recorded saturation.
Unequal release per contact was one proposed explanation, not an identified cause.
Both APLs are GABAergic with 117,013 input synapses each.
The 29 Mz19 PNs, DA1, DC3, and VA1d, reach 407 a/b, 89 a'/b', and 601 gamma KCs.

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

The historical resistance rule reads about fivefold below the recordings, also seen in the 13-family fit.
At equal conductance, that gives about one fifth of the voltage gain in the linear limit.
The a/b and a'/b' closed-form rates are within a factor of two of Fig 2B using 190 and 118 ms.
Using the 26 ms R_in times C_m estimate would increase those rates roughly fivefold.
The old gamma assumption used Turner's class-unspecified membrane constant above 200 ms.
At Shiu's 20 ms, the predicted -30 mV rate was ninefold above the recorded value.
At 200 ms, gamma read 3.8 and 7 Hz against 4 and 17. That assumption was later replaced.
The mean-voltage mismatch below limits what this calibration establishes.


## Interpretation limits

The anatomical table does not identify receptor density, release per contact, recording transfer, or local recruitment.
Its class mismatch does not uniquely locate the difference in presynaptic release.
A matched response could also depend on local APL activity and the KC holding condition.
The old rate calculation uses an asymptotic LIF voltage.
Inada Fig 2B instead reports mean somatic voltage during current injection.
Agreement within a factor of two is therefore an indirect calibration, not a matched f-V result.

## Current family frame

Chen 2026 Fig 3 supplies rest, ramp threshold, and the membrane constant from a -1 pA step.
The model shifts the corrected voltages by `JUNCTION_MV=13` into its working frame.
That shift is a recording-frame assumption, not a universal junction correction across laboratories.

| Class | Rest and reset, corrected mV | Threshold, corrected mV | tau_m, ms | n |
|---|---:|---:|---:|---:|
| a/b | -65 | -33 | 187 | 11 |
| a'/b' | -55 | -45 | 130 | 7 |
| g | -61 | -21 | 127 | 25 |

`lif._KC` supplies `FAMILIES`. Groschner 2018's in-vivo constants, 190 and 118 ms, are comparison evidence.
Chen's a/b threshold is -20 mV in the model frame versus Inada's uncorrected -39.
Gamma is -8 versus -36. A difference across preparations is not a transferable threshold adjustment.
The current `R_IN` KC row is 10 GOhm. The historical size-rule calibration above is superseded.

## Source access

- [Inada 2017 main paper](https://kazamalab.riken.jp/pdf/Neuron_Inada_2017.pdf).
- [Inada supplement](https://kazamalab.riken.jp/pdf/Neuron_Inada_2017_supplement.pdf).
- [Chen 2026 paper](https://eprints.whiterose.ac.uk/id/eprint/239294/1/1-s2.0-S0960982226002058-main.pdf).
- `build_kenyon.py` writes `data/inada-2017/kenyon.parquet` from paper numbers and panel reads, with n and original role.
- Paper assets and extracted text remain in `data/papers/inada-2017/`.
