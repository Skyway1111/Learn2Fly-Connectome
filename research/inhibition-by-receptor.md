# Inhibition by receptor: the antennal lobe under three mechanisms

Step 9b. Plan: `docs/plans/2026-09-13-self-regulation.md`. The question: with 9a's two data
fixes in place, which inhibition rests the antennal lobe at the recorded rates at the gain
that gives a PN the recorded unitary EPSP, the fast conductance alone, the fast conductance
plus a slow postsynaptic GABA-B conductance, or the fast conductance plus presynaptic GABA-B
on the ORN terminals. Each mechanism is a setting of `lif.ROUTES` (`operating.MECHANISMS`),
run on the lobe alone with its anatomy kept and its other inputs as a forced boundary.

## The slow route

One synaptic state, `gb`, on both kernels: a conductance at `E_K` -97 mV (Gouwens and
Wilson 2009's calculation; no fly GABA-B reversal exists) with a time constant per
postsynaptic family, fed by the slow share of a GABAergic edge's conductance and landing once
per delay block as the modulatory input does, since it is metabotropic and never gated by the
target's refractory state. On a spiking cell it shunts the membrane. On a forced sensory
terminal (`lif.PRESYNAPTIC`, the ORNs: Root 2008 puts the GABA-B receptor on their axon
terminals) it divides what a spike releases, `x_i / (1 + gb_i / (PRE_HALF gain))`, the factor
path depression already uses, so the LN-to-ORN edges the graph carries are presynaptic
inhibition of ORN release. Brian2 parity holds on both readings and the f64 GPU kernel is
spike-identical to the CPU kernel with the slow route in force (`tests/test_lif.py`,
`tests/test_gpu.py`).

`PRE_HALF` is the one constant of the presynaptic reading, in nS per unit gain: the slow
conductance the median ORN terminal carries under the recorded LN rest rate, 3.45 Hz, the mean
of Wilson and Laurent 2005's 2.3 and Nagel and Wilson 2016's 4.6, times its GABAergic LN
synapses, `G_SYN`, the terminal's share and `tau_gb`. That makes the division Nagel 2015's:
release divided by the LN drive relative to its resting level, halved when the LNs double.

## Shares and time courses from the traces

`build_receptors.py` digitizes the PMC figure JPGs under `data/papers/` into
`data/receptors/gabab.parquet`, with the samples drawn back onto the panels in
`data/receptors/digitized.png` as the check, and fits one exponential per family:

| family | panel | what is read | result |
|---|---|---|---|
| PN | Wilson and Laurent 2005 Fig 2C3 | the CGP54626-sensitive component from its peak, 8.5 px per mV, 17.9 ms per px | amplitude -5.9 mV, tau 563 ms, RMS 0.24 mV |
| PN | text | picrotoxin blocks 46 +- 5% of the GABA hyperpolarisation, n 14 | voltage share 0.54 |
| LN | text | picrotoxin blocks 98 +- 3%, n 6 | voltage share 0.02 |
| KC | Inada 2017 Fig 5B | the picrotoxin-resistant trace's decay after APL's light, 12 px per mV, 12.2 ms per px | amplitude -4.8 mV, tau 280 ms, RMS 0.59 mV; this trace's CGP-sensitive part 0.16 of saline |
| KC | Inada 2017 Fig 5C, `build_kenyon.py` | picrotoxin leaves 0.61, both antagonists 0.26, n 10 | voltage share 0.35 of 0.74 identified, 0.47 |
| KC | Inada 2017 Fig 4B | an a'/b' KC's offset after its own spikes, the loop through APL | amplitude -21 mV, decay 1,777 ms, RMS 1.1 mV: a prediction target, not a pin |

The two Wilson and Laurent B2 panels were not digitized: the LN remainder is a flat line whose
size the text gives with its n, and the PN's share likewise. Fig 4B's decay is not a receptor
constant: it is the KC-to-APL-to-KC loop, listed as a 9b prediction in `to-do.md`, so the KC's
time constant comes from Fig 5B, the receptor's own decay once APL's drive stops.

A voltage share is not a conductance share (`research/2026-09-13-project-review.md` finding 2).
The pin is the slow route's conductance fraction that gives the recorded voltage share at the
family's rest under the model's reversals, g_B (E_K - v) against g_A (E_I - v), at the rest
`Params.v_rest` -52 mV until 9c's read: PN 0.1727, LN 0.0036, KC 0.1376 (`lif.GABA_B_ROUTES`),
with `lif.GABA_B` 563 ms for PNs and 280 ms for KCs and every other family, the LNs and the
ORN terminal included, at the PN's. Two limits stated: at Inada's holding potential of -60
the model's E_I leaves GABA-A no driving force, so the conversion cannot be done at the
recording's own potential; and the KC's 0.26 left under both antagonists is split between the
two routes in proportion, since the model has no third.

## The operating point

`lif.FAMILIES` replaces `V_TH` and `TAU_M`: per family, rest, threshold, reset and membrane
constant read together from one study in one frame, junction potential uncorrected, with a
corrected study's values shifted by the 13 mV of Gouwens and Wilson 2009's solutions. The
kernels carry a per-neuron rest and reset; every other family sits at Shiu's -52 with the
threshold 20 mV above it (`THRESHOLD_ABOVE_REST`), Turner 2008's KC distance and the gain-wall
probe's quiet one, in place of Shiu's 7.

| family | rest | threshold | reset | tau_m ms | study, preparation, frame |
|---|---|---|---|---|---|
| KC a/b | -52 | -20 | -52 | 187 | Chen 2026 Fig 3, ex vivo, corrected, n 11 |
| KC a'/b' | -42 | -32 | -42 | 130 | Chen 2026 Fig 3, n 7 |
| KC g | -48 | -8 | -48 | 127 | Chen 2026 Fig 3, n 25 |
| PN | -44.8 | -27 | -44.8 | default | Gouwens and Wilson 2009, in vivo, corrected, n 12; the threshold the paper assumes at the spike-initiation zone |
| LN | -57.5 | -39 | -57.5 | default | Wilson and Laurent 2005, in vivo, uncorrected, n 10 |
| MBON-a3 | -43.7 | -23.7 | -43.7 | 16.06 | Hafez 2023, ex vivo, corrected, n 5 |
| E-PG | -29.4 | -9.4 | -29.4 | default | Currier 2020 Table 1, in vivo, uncorrected, n 4 |
| GF, HS | default | default | default | 1.6, 4.9 | Moreno-Sanchez 2024's passive fit; Cuntz 2013 |

What the read says on its own. The KC thresholds two labs report in one frame differ by 20
to 30 mV (Chen's a/b at -20 against Inada's -39, g at -8 against -36), while the a'/b' order
holds in both, so a threshold is not a cross-lab quantity and the distance from rest within one
study is what the table carries: 32, 10 and 40 mV for the three classes against Turner
2008's 21.5 +- 5.6. The PN's rest under ORN input is the one direct measurement in the set,
and it puts a PN 45 mV below E_E and 15 above E_I, where Shiu's -52 gave inhibition 8 mV.
Currier's central-complex cells rest 30 mV above E_I in the uncorrected frame, which the
paper's reviewers questioned and the authors kept as measured. The reversals stay: E_I -60
from Wilson and Laurent's LN measurement, itself a bound, and E_K -97 by calculation.

## Results: the local experiment

`python operating.py --transform fast --transform postsynaptic --transform presynaptic`,
`data/operating-9b-local-families.log`. The lobe: 3,783 cells (ALPN, ALLN, ALIN, ALON and
the ORNs) with 12,426 boundary cells forced at 0 Hz supplying 8.5% of its input synapses,
2,247,920 edges, at the `FAMILIES` point. The physiological gain by the closed form is 0.1767
(28 synapses per DM6 ORN onto a 1,925 MOhm PN, 6.19 mV at `x` 1). Three seeds; every run
carries the 4.5 s baseline the rule gives (`lif.baseline_ms`, five times the ORN
depression's 893 ms). Rest inside the recorded spread means PN 1 to 5 Hz and LN 2.3 to 4.6.

| mechanism | gain | PN Hz | LN Hz | probed EPSP mV | tenth over first | censored |
|---|---|---|---|---|---|---|
| fast | 0.0055 | 0.00 | 0.19 | 0.10 | 0.59 | 0% |
| fast | 0.0110 | 0.02 | 0.68 | 0.20 | 0.60 | 0% |
| fast | 0.0221 | 0.17 | 1.23 | 0.37 | 1.23 | 0% |
| fast | 0.0442 | 47.63 | 108.35 | 0.38 | 3.46 | 0% |
| fast | 0.0883 | 84.45 | 156.73 | 0.63 | 2.34 | 0% |
| fast | 0.1767 (physiological) | 124.41 | 203.97 | 15.23 | 1.07 | 0% |
| postsynaptic | 0.0055 | 0.00 | 0.18 | 0.11 | 0.59 | 0% |
| postsynaptic | 0.0110 | 0.00 | 0.45 | 0.23 | 0.60 | 0% |
| postsynaptic | 0.0221 | 0.01 | 0.82 | 0.49 | 0.58 | 0% |
| postsynaptic | 0.0442 | 0.06 | 1.12 | 0.78 | 1.01 | 0% |
| postsynaptic | 0.0883 | 0.00 | 77.28 | 0.40 | 4.13 | 0% |
| postsynaptic | 0.1767 (physiological) | 0.00 | 96.66 | 0.69 | 4.62 | 0% |
| presynaptic | 0.0055 | 0.00 | 0.04 | 0.08 | 0.60 | 0% |
| presynaptic | 0.0110 | 0.02 | 0.14 | 0.11 | 0.61 | 0% |
| presynaptic | 0.0221 | 0.17 | 0.36 | 0.12 | 0.63 | 0% |
| presynaptic | 0.0442 | 43.71 | 104.30 | 0.00 | 0.62 | 0% |
| presynaptic | 0.0883 | 77.89 | 151.13 | 0.00 | 0.63 | 0% |
| presynaptic | 0.1767 (physiological) | 118.90 | 201.00 | 0.00 | 2661.09 | 0% |

What the table says.

- **The fast conductance alone** rests the lobe up to 1/8 of the physiological gain (PN 0.17,
  LN 1.23 Hz at 0.0221, under the recorded rates) and ignites it from 1/4 (PN 48, LN 108),
  reaching 124 and 204 Hz at the physiological gain. At Shiu's operating point
  (`data/operating-9b-local.log`, physiological gain 0.150) the ignition began at 1/8 with PN
  132 Hz, so the `FAMILIES` point moved the wall one grid step down in gain and halved the
  ignited rates, without opening a window: if the recorded rates sit anywhere they sit
  between the 1/8 and 1/4 rows, a factor of two in gain, and a window is not found by adding
  gains.
- **Postsynaptic GABA-B** silences the PNs at every gain (0.00 to 0.06 Hz) while the LNs
  ignite from 1/2 (77 Hz) and run at 97 Hz at the physiological gain. LNs carry almost no
  GABA-B (voltage share 0.02) and rest 2.5 mV above `E_I`, so nothing on this graph inhibits
  an LN; the PN's slow potassium conductance under 100 Hz of LN drive holds it far below
  threshold.
- **Presynaptic GABA-B** ignites exactly as the fast route does (44 and 104 Hz at 1/4, 119 and
  201 at the physiological gain): the loop that ignites is PN to LN to PN, which the terminal
  route never touches, while the ORN drive it does touch is divided to nothing (the probed
  EPSP reads 0.00 at the ignited gains; the terminal's `gb` under 200 Hz of LN firing is
  hundreds of times `PRE_HALF`).
- **The unitary EPSP probe** reads 0.10, 0.20 and 0.37 mV at the three quiet gains, 0.48 to
  0.52 of the closed form at those gains: the ORN terminal sits depressed under its own 10.7
  Hz (Nagel 2015's 0.22 and 893 ms leave `x` near a half), so the gain at which the network
  probe would read 6.19 mV is near 0.35, twice the closed form's and further into ignition.
  Either reading gives the same verdict. The train's tenth over first is 0.59 to 0.63 at the
  quiet gains against Kazama and Wilson's 0.34: from the depressed resting state a 10 Hz
  train depresses less than their recording, a discrepancy of the depression constants
  recorded here, not tuned.

**Verdict.** No mechanism passes at the physiological gain, nor at any grid gain, so by the
plan's rule none enters the full model: `lif.ROUTES` keeps 9a's KC-to-KC zero only, and
`GABA_B_ROUTES` stays a table a caller merges in. What the experiment identifies is the
lever: the lobe ignites through LN excitability, which no receptor route on this graph
regulates, since the LNs' only inhibition is a shunt at their own rest. 9c's controller moves
each LN's threshold distance toward its recorded rate, and the three mechanisms are to be
retested under that fixed point before any of them is dropped for good (`to-do.md`).

## The Bhandawat 2007 prediction, committed before the figure is digitized

Bhandawat 2007 Fig 6a is withheld: seven glomeruli's PN firing rate against ORN firing
rate. The model's prediction is the PN peak 100 ms rate above its own rest when the
glomerulus's ORNs are forced at 0 to 300 Hz for 500 ms, per mechanism at the physiological
gain and at a quarter of it, as `operating.transform` computes it. The score, fixed now: over
the 56 (glomerulus, ORN rate) points, the Pearson correlation between the predicted and the
digitized PN rate, and the RMS error in Hz; a mechanism passes the withheld check with a
correlation above 0.8 and an RMS error under a third of the digitized range. The prediction
itself: under the fast and the presynaptic route the PN rest is already 120 Hz, so the
increment is small and flat, and under the postsynaptic route the PNs are silent, so the
increment is near zero. Every mechanism is expected to fail this check; the tables are the
record.

**Bhandawat transform under fast at the physiological gain, 0.1767.** PN peak 100 ms rate above its rest, Hz, seed mean.

| glomerulus | ORN 0 Hz | ORN 25 Hz | ORN 50 Hz | ORN 100 Hz | ORN 150 Hz | ORN 200 Hz | ORN 250 Hz | ORN 300 Hz |
|---|---|---|---|---|---|---|---|---|
| DL1 | 1.7 | 4.2 | 5.8 | 7.5 | 8.3 | 9.2 | 7.5 | 7.5 |
| DM1 | 5.0 | 6.7 | 6.7 | 6.7 | 8.3 | 6.7 | 5.0 | 5.0 |
| DM2 | 7.5 | 15.0 | 19.2 | 20.8 | 21.7 | 20.0 | 21.7 | 21.7 |
| DM3 | 9.2 | 10.0 | 9.2 | 10.0 | 9.2 | 9.2 | 10.8 | 10.8 |
| DM4 | 5.8 | 8.3 | 8.3 | 10.8 | 8.3 | 6.7 | 9.2 | 9.2 |
| VA2 | 18.3 | 46.7 | 60.0 | 66.7 | 66.7 | 65.0 | 55.0 | 55.0 |
| VM2 | 3.3 | 21.1 | 37.8 | 47.8 | 54.4 | 53.3 | 48.9 | 46.7 |

**Bhandawat transform under fast at a quarter of it, 0.0442.** PN peak 100 ms rate above its rest, Hz, seed mean.

| glomerulus | ORN 0 Hz | ORN 25 Hz | ORN 50 Hz | ORN 100 Hz | ORN 150 Hz | ORN 200 Hz | ORN 250 Hz | ORN 300 Hz |
|---|---|---|---|---|---|---|---|---|
| DL1 | 4.2 | 10.0 | 13.3 | 15.8 | 15.8 | 16.7 | 16.7 | 15.0 |
| DM1 | 1.7 | 5.0 | 6.7 | 11.7 | 11.7 | 10.0 | 8.3 | 10.0 |
| DM2 | 6.7 | 22.5 | 30.8 | 35.8 | 35.0 | 33.3 | 33.3 | 28.3 |
| DM3 | 4.2 | 10.0 | 12.5 | 13.3 | 13.3 | 14.2 | 13.3 | 12.5 |
| DM4 | 3.3 | 5.0 | 7.5 | 5.8 | 6.7 | 8.3 | 7.5 | 7.5 |
| VA2 | 3.3 | 16.7 | 31.7 | 36.7 | 38.3 | 35.0 | 36.7 | 33.3 |
| VM2 | 3.3 | 5.6 | 13.3 | 25.6 | 27.8 | 27.8 | 27.8 | 26.7 |

**Bhandawat transform under postsynaptic at the physiological gain, 0.1767.** PN peak 100 ms rate above its rest, Hz, seed mean.

| glomerulus | ORN 0 Hz | ORN 25 Hz | ORN 50 Hz | ORN 100 Hz | ORN 150 Hz | ORN 200 Hz | ORN 250 Hz | ORN 300 Hz |
|---|---|---|---|---|---|---|---|---|
| DL1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| DM1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| DM2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| DM3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| DM4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| VA2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| VM2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

**Bhandawat transform under postsynaptic at a quarter of it, 0.0442.** PN peak 100 ms rate above its rest, Hz, seed mean.

| glomerulus | ORN 0 Hz | ORN 25 Hz | ORN 50 Hz | ORN 100 Hz | ORN 150 Hz | ORN 200 Hz | ORN 250 Hz | ORN 300 Hz |
|---|---|---|---|---|---|---|---|---|
| DL1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| DM1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| DM2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| DM3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| DM4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| VA2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| VM2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

**Bhandawat transform under presynaptic at the physiological gain, 0.1767.** PN peak 100 ms rate above its rest, Hz, seed mean.

| glomerulus | ORN 0 Hz | ORN 25 Hz | ORN 50 Hz | ORN 100 Hz | ORN 150 Hz | ORN 200 Hz | ORN 250 Hz | ORN 300 Hz |
|---|---|---|---|---|---|---|---|---|
| DL1 | 2.5 | 3.3 | 4.2 | 3.3 | 3.3 | 3.3 | 2.5 | 2.5 |
| DM1 | 10.0 | 8.3 | 8.3 | 8.3 | 8.3 | 8.3 | 8.3 | 8.3 |
| DM2 | 8.3 | 6.7 | 8.3 | 10.0 | 6.7 | 7.5 | 8.3 | 9.2 |
| DM3 | 10.0 | 10.0 | 9.2 | 8.3 | 6.7 | 10.8 | 13.3 | 13.3 |
| DM4 | 7.5 | 7.5 | 7.5 | 6.7 | 6.7 | 6.7 | 6.7 | 7.5 |
| VA2 | 10.0 | 6.7 | 6.7 | 10.0 | 11.7 | 5.0 | 6.7 | 6.7 |
| VM2 | 4.4 | 4.4 | 4.4 | 4.4 | 4.4 | 4.4 | 4.4 | 4.4 |

**Bhandawat transform under presynaptic at a quarter of it, 0.0442.** PN peak 100 ms rate above its rest, Hz, seed mean.

| glomerulus | ORN 0 Hz | ORN 25 Hz | ORN 50 Hz | ORN 100 Hz | ORN 150 Hz | ORN 200 Hz | ORN 250 Hz | ORN 300 Hz |
|---|---|---|---|---|---|---|---|---|
| DL1 | 8.3 | 7.5 | 5.8 | 6.7 | 6.7 | 7.5 | 6.7 | 5.8 |
| DM1 | 10.0 | 10.0 | 8.3 | 10.0 | 8.3 | 8.3 | 6.7 | 6.7 |
| DM2 | 10.8 | 10.8 | 10.0 | 13.3 | 10.8 | 15.0 | 11.7 | 9.2 |
| DM3 | 5.8 | 4.2 | 6.7 | 5.8 | 5.8 | 5.0 | 6.7 | 5.8 |
| DM4 | 5.8 | 5.0 | 5.8 | 5.0 | 4.2 | 5.0 | 4.2 | 4.2 |
| VA2 | 6.7 | 8.3 | 8.3 | 8.3 | 6.7 | 6.7 | 8.3 | 8.3 |
| VM2 | 4.4 | 3.3 | 3.3 | 3.3 | 4.4 | 3.3 | 3.3 | 3.3 |

## The Bhandawat 2007 check, digitized after the commit

`python build_bhandawat.py` reads the seven panels of Fig 6a (`nihms175728f6.jpg`): the axes
calibrated from the centred 0, 100 and 200 labels (43.3 px per 100 spikes/s on x, 46.3 on y),
the paper's own exponential fit y0 + A exp(kx) recovered from the curve's ink by a search over k
with least squares on the pixels within 6 spikes/s of the curve, 124 to 258 pixels per panel,
and the odour points from the eroded ink; `data/bhandawat-2007/digitized.png` draws the read back
on the figure and `transform.parquet` holds the curve at the grid rates inside the axes (0 to
250 spikes/s, 49 points; DM4's fit crosses zero near 8 spikes/s and is clipped at 0).
Responses on both axes are peak 100 ms rates without baseline subtraction, so the recorded
PN rest of a few spikes/s sits inside every value.

| glomerulus | ORN 0 Hz | ORN 25 Hz | ORN 50 Hz | ORN 100 Hz | ORN 150 Hz | ORN 200 Hz | ORN 250 Hz |
|---|---|---|---|---|---|---|---|
| DL1 | 36 | 67 | 96 | 146 | 190 | 228 | 260 |
| DM1 | 0 | 84 | 118 | 137 | 139 | 140 | 140 |
| DM2 | 142 | 164 | 178 | 194 | 201 | 204 | 205 |
| DM3 | 41 | 197 | 208 | 209 | 209 | 209 | 209 |
| DM4 | 0 | 67 | 118 | 148 | 153 | 154 | 154 |
| VA2 | 84 | 157 | 188 | 206 | 210 | 210 | 211 |
| VM2 | 48 | 152 | 160 | 160 | 160 | 160 | 160 |

The committed prediction against it (`operating.score_transform`, the bars fixed with the
prediction: r above 0.8 and RMS under a third of the digitized range):

| mechanism, gain | r | RMS Hz | verdict |
|---|---|---|---|
| fast at the physiological gain, 0.1767 | 0.38 | 142.4 | fails |
| fast at a quarter of it, 0.0442 | 0.64 | 145.1 | fails |
| postsynaptic at the physiological gain, 0.1767 | 0.00 (constant) | 162.7 | fails |
| postsynaptic at a quarter of it, 0.0442 | 0.00 (constant) | 162.7 | fails |
| presynaptic at the physiological gain, 0.1767 | 0.05 | 156.2 | fails |
| presynaptic at a quarter of it, 0.0442 | 0.09 | 156.1 | fails |

Every mechanism fails, as predicted: the recorded transform rises by 100 to 200 spikes/s over
the first 50 spikes/s of ORN input and saturates, and the model's PNs are either ignited
before the odour or silenced by the slow conductance. The check stands as the target for the
retest under 9c's fixed point.


## 9c. The static read: the grid, fixed before the run

The full-graph static read runs the gate's rest, sugar 100 Hz and quiet trials at the
class defaults (`lif.Params(gain=...)`, no fitted dial) with 9a's fixes and `FAMILIES` in
place, over `operating.GRID`: 1/32, 1/16, 1/8, 1/4, 1/2 and 1 of the physiological gain,
0.1767, the same six gains the local experiment used. Three seeds. The window decision reads
the antennal lobe's PN and LN rates against the recorded spread and MN9 under sugar against
5 Hz; no gain is added after the run.

`python operating.py --static`, `data/operating-9c-static.log`. Rates in Hz over the rest
trial's first 500 ms, unforced neurons; MN9 over 250 to 800 ms of the sugar trial; the quiet
return is the quiet trial's last 300 ms against rest; a censored run is one past its record cap.

| gain | net Hz | PN | LN | KC | ring | DN | MN9 sugar | quiet return | censored of 9 |
|---|---|---|---|---|---|---|---|---|---|
| 0.0055 | 0.000 | 0.00 | 0.18 | 0.00 | 0.00 | 0.00 | 0.00 | 0.000 | 0 |
| 0.0110 | 0.002 | 0.01 | 0.66 | 0.00 | 0.00 | 0.00 | 0.00 | -0.000 | 0 |
| 0.0221 | 0.004 | 0.14 | 1.22 | 0.00 | 0.00 | 0.00 | 0.00 | -0.000 | 0 |
| 0.0442 | 0.983 | 42.91 | 110.05 | 0.00 | 0.00 | 0.13 | 0.00 | -0.000 | 0 |
| 0.0883 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.000 | 9 |
| 0.1767 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.000 | 9 |

**Decision: no window, the controller runs.** MN9 is silent under sugar at every uncensored
gain, and the two top gains, 1/2 and 1 of the physiological, censor every run: the whole brain
ignites there. At 1/4 the antennal lobe ignites on its own (PN 43, LN 110 Hz, against 48 and
108 in the lobe alone) while the rest of the brain stays under 1 Hz, so the lobe's ignition is
the lobe's, not the brain's, and the taste path does not reach MN9 at any gain that leaves the
brain uncensored. The static operating point leaves the wall where 9a found it, one octave
higher in gain. 9c continues with the threshold-distance controller.

## The perturbation, its direction committed before the run

Apostolopoulou and Lin 2020: Kenyon cells compensate for APL over-activation and little for
APL loss. The rule here is symmetric. APL forced at 100 Hz through the mixture for six
iterations drives the KC rate under its 0.1 Hz target, the controller lowers the KC distance
and the rate climbs back toward target; on release the KCs overshoot and the distance is
raised again. APL silenced (`connectome.silenced`) lifts the KC rate above target and the
controller raises the distance, the same compensation in the other direction. Prediction: the
KC rate at the sixth iteration lies closer to target than at the first under both arms, so the
model reproduces the fly's over-activation arm and fails the fly's asymmetry, compensating for
the loss the fly does not. The score is the KC rate's distance from target at the sixth
iteration over its distance at the first, per arm; the fly's pattern would be a ratio well
under 1 for over-activation and near 1 for silencing.

## The controller at the physiological gain: a cycle, not a fixed point

`python operating.py --controller --seeds 6`, `data/operating-9c-controller.log`. From the
static distances at gain 0.1767 every trial of the mixture is censored at iteration 0, so
every neuron reads the 100 Hz cap and every distance is multiplied by 5 to 8 and clipped at
the 80 mV bound; at iteration 1 the brain is silent, every rate 0, and every distance comes
down by the same factor 0.23 to 18.7 mV (PN 16.3, ring 15.7, KC 65, DN 80); at iteration 2 the
brain is censored again. Six iterations alternate exactly (largest steps 2.08, 1.63, 1.52,
1.63, 1.52, 1.63). The read is all-or-nothing: at this gain a uniform distance either ignites
the brain or leaves it silent, and a censored trial reads every neuron alike, so the
controller carries no per-neuron information across an iteration and cannot separate the
families. This is the named failure 9d asks for.

## 9d: the fit over the rule's constants, reduced to the fixed gain grid

The plan's 9d fits `ETA`, the bounds, `PRE_HALF` and the gain. Two of those cannot act here
and one is out of budget: `ETA` and the bounds cannot break a cycle whose cause is the
all-or-nothing read at this gain (any multiplicative step on a step-shaped response
alternates between its two sides); `PRE_HALF` is not in force, since no slow route entered
the model. That leaves the gain, whose grid was fixed before 9b's run, and an optuna study
whose every trial is a 25-iteration controller run is hours per handful of trials. So 9d is
run as `python operating.py --grid --seeds 6`: the controller at each of the six grid gains,
a run ending at convergence or after a `CYCLE`-long alternation, each converged fixed point
cached by tag, wiring and gain and run through the gate's checks on three seeds, and the best
gate objective the candidate for `PARAMS`. The physiological gain and its half are expected to
cycle as above; whether the controller finds a fixed point at a quarter of it, where the static
antennal lobe ignites alone, or only below, is the question, and MN9 under sugar at that fixed
point is the falsification the plan states.

## 9d, first pass: the grid at ETA 0.5 cycles at every gain it reached

`python operating.py --grid --seeds 6`, `data/operating-9d-grid.log`. At 1/32 of the
physiological gain (0.0055) the brain is silent at the static point, so every distance falls by
the factor 0.23 in one step and the brain ignites at the next iteration; the run alternated
and was called a cycle after 8 iterations, at 1/16 and 1/8 after 4. The run was stopped there:
the two top gains censor at the static point itself (the static read), so the same alternation
follows. The cycle is the step's, not the gain's. From a silent read the multiplicative step at
`ETA` 0.5 takes a 20 mV distance to 4.6 mV in one iteration, across the ignition boundary, and
from a censored read back to the 80 mV bound. At 1/8 the second iteration was the state the
controller needs, partially active and uncensored (PN 30 Hz, LN 55, the rest silent), and the
next step left it. So the dial the plan lists first, `ETA`, is the one to move, and the sentence
above saying `ETA` cannot break the cycle was wrong for the gains where a partially active
state exists.

Second pass, `python operating.py --grid --seeds 6 --eta 0.1`,
`data/operating-9d-grid-eta0.1.log`: from a silent read a distance falls by 0.75 per iteration
and from a censored read rises by 1.39, so the approach to the boundary is gradual and the
first active iteration lands in the partial regime, where the read differs between neurons.
Whether the controller then converges at any grid gain, and what MN9 does under sugar at that
fixed point, is the second pass's question; `ETA` 0.25 follows if 0.1 converges too slowly.

## 9d, second pass: no fixed point at any gain at ETA 0.1

`data/operating-9d-grid-eta0.1.log`, 1,975 s. Every grid gain ends in the cycle, after 12, 12,
16, 10, 19 and 9 iterations from the lowest gain up. The smaller step changes the amplitude,
not the alternation: on a silent iteration every unrecorded neuron reads 0 and steps down by
0.75, on the next the brain is partly or wholly censored (7 to 24 of the 24 trials) and every
neuron reads 30 to 100 Hz and steps up by 1.3 to 1.4, and the two states alternate to the
budget. At an eighth of the physiological gain the second iteration held the antennal lobe near
its rates (PN 5.5 Hz, LN 13) with the rest of the brain silent, the one informative state seen
in either pass, and the bulk's next step down ignited the brain.

| gain | fraction | ETA 0.5 | ETA 0.1 |
|---|---|---|---|
| 0.0055 | 1/32 | cycle after 8 | cycle after 12 |
| 0.0110 | 1/16 | cycle after 4 | cycle after 12 |
| 0.0221 | 1/8 | cycle after 4 | cycle after 16 |
| 0.0442 | 1/4 | not run (censored at the static point) | cycle after 10 |
| 0.0883 | 1/2 | not run (censored at the static point) | cycle after 19 |
| 0.1767 | 1 | cycle after 6 (`--controller`) | cycle after 9 |

## The step-9 verdict

The plan's falsification reads: if the regulated brain at the physiological anchor cannot rest
at the recorded rates with MN9 above 5 Hz under sugar, self-regulation is insufficient. It
cannot, and not only at the anchor: the threshold-distance controller has no fixed point at
any grid gain under either step size, so there is no regulated point to run the perturbation,
the regulated nulls or the withheld checks at, and `reflexes.PARAMS` keeps step 8's dials. What
the two passes identify is why. The rest activity of this class is what the forced sensory rates
propagate; the model has no intrinsic noise, adaptation or spontaneous firing of its own, so
for the 158k neurons without a recorded rate a uniform threshold distance leaves the brain
either silent or ignited, and their target, the recorded median of 3.45 Hz, lies in neither
state. A rate controller needs a graded response to regulate against, and the antennal lobe
alone showed one, briefly, at an eighth of the gain. The controller is not the wrong tool; the
class has no state for it to hold.

What comes forward, in the plan's words, is step 15's gap junctions and APL compartments; on
this reading the nearer candidates are a source of graded rest activity for the unrecorded
families, spontaneous firing or adaptation as a class property with a recording beside it, and a
controller that moves the recorded families first while the unrecorded bulk holds its static
distance, which the probe below tests after the plan. The sugar path's silence at MN9 at every
uncensored gain (the static read) is the same wall step 8 found, now with the resistance rule
and the operating point read from recordings: the taste path needs a gain at which the antennal
lobe ignites.

## A probe after the plan: the recorded families alone, the bulk held

`data/probe_bulk_zero.py`, `data/operating-9d-probe-bulk0.log` (`ETA` 0.1) and
`-eta0.5.log`: the controller at an eighth of the physiological gain with the 157,541
unrecorded neurons' target at 0, so that only the 7,581 neurons of the recorded families move
and the bulk keeps its static 20 mV, an attempt to regulate the antennal lobe on its own. No
trial is censored, and the lobe alternates on its own: at `ETA` 0.5 between PN 1.2 to 1.6 Hz
and 123 to 160 on alternate iterations; at `ETA` 0.1 between PN 0.1 to 2 Hz with LN 0.5 and PN
53 to 78 with LN 97 to 98, the one transit through PN 3.7 and LN 10 at the second iteration
leaving on the next step, a 2% change of the PN distance and 11% of the LN's. The lobe's rest
under the fast conductance is a step function of the LN threshold: silent on one side, 75 to
100 Hz on the other, and the recorded 4.6 and 3.45 Hz on neither. This is 9b's verdict with
the threshold as the lever in place of the gain, and it locates the class's missing state in the
lobe itself: whatever gives the LNs a graded rest is the next candidate.

## The closing gates

`python -m pytest tests`: 45 passed in 606 s (`data/tests-9-final.log`), Brian2 and f64 GPU
parity with the slow route, the per-neuron operating point, the baseline rule and the per-run
trial start. `python reflexes.py` at `PARAMS`: red on three checks on six seeds, MN9 under
sugar at 100 and 20 Hz and the loom drive, the unforced network at 0.19 Hz and the antennal
lobe's LNs at 52 Hz at rest (`data/reflexes-9c.log`, 200 s). `python graded.py` under the kept
input counts: the medulla-on polarity agreement 0.782 against the wiring's 0.717, unchanged
from step 8 (`data/graded-9.log`, 1,361 s). `python encoders.py`, `build_receptors.py`,
`build_odour.py` and `build_bhandawat.py` exit zero.

## After 9e: the seven instruments, the prediction before the rerun

Plan: `docs/plans/2026-09-14-step9-reopened.md`. The instruments as built, each with its test
in `tests/test_lif.py` or `tests/test_rules.py`:

| defect | fix | what changed in the numbers |
|---|---|---|
| a censored trial read as 100 Hz | `operating.rates` reads the record to the censor time and counts the flag; `iterate` returns `converged`, `bound`, `alternation`, `ignited` or `budget`, convergence only off the bounds | none until 9g |
| the PN's leak at its recorded rest | `lif.depolarisation`: for `IN_VIVO` (PN, LN, E-PG) the kernel's rest field is the recorded rest minus the forced drive's mean-field depolarisation, per neuron; the reset and the threshold stay on the recorded rest | the PN's leak sits 10 to 15 mV under -44.8 at the physiological gain, so the unitary EPSP is read from the leak and the physiological gain moves |
| the GABA-B share a voltage fraction at rest | `build_receptors.increment_share` runs Wilson and Laurent's pulse and Inada's light through the kernel's step and solves the two increments | PN slow share 0.0193 (was 0.1727): 0.24 nS at 563 ms against 12 nS at 5 ms; LN 5.4e-5 (was 0.0036), pinned at the PN's fast conductance since the LN rests 2.5 mV above `E_I`; KC 5.8e-4 (was 0.1376) |
| a spike zeroed `ge` and `gi` | the reset leaves them, and they decay through the refractory period on both kernels and in the Brian2 oracle; Shiu's `model.py` zeroes `g` in its reset, a current-synapse convention | a 1,500-synapse impulse fires the chain cell three times where it fired once |
| presynaptic inhibition divided release alone | the factor scales release probability: the spike carries `x f` and depletes by `release f` (Nagel 2015) | an inhibited terminal keeps more resource |
| the Bhandawat prediction above rest, the ORN rate added to 10.7 Hz | `transform` reads the peak with the rest inside it; `lif.forced` cuts the spontaneous background under any stimulus on the same cell, so a forced rate is the cell's rate | the committed tables gain their rest and lose 10.7 Hz of ORN drive |
| 157k unrecorded neurons at a 3.45 Hz target | `targets` is nan outside PN, LN, KC, ring and DN; `held` keeps everyone else | none until 9g |

Beside them: `by_family` applies rows by specificity with conjunction keys; the gate prints
PN and LN by transmitter and the unforced count; `print_static` drops censored quiet trials
from its return column; `propagation.readout` carries the censored flag as a lower bound;
`Stimulus.driven` keeps a central cell's threshold under an optogenetic drive
(`propagation.train`, the Kenyon light and current stimuli, the held-out activations).

**The prediction, committed before `data/run_9e.py` runs.** The rerun is 9b's local experiment
with the eLN rows held out of `ROUTES`, so the lobe is 9b's lobe on the repaired instruments.

- The reset change alone (phase 1): the ignition wall moves down by at most one grid step,
  since a kept conductance is more excitation per spike, and the ignited rates rise; the quiet
  rows change under 20%.
- All seven (phase 2): the postsynaptic route leaves the PNs firing, since the slow
  conductance-time on a PN falls from 23 times the fast to 2.2 times, so its PN row reads
  within a factor of two of the fast row at every gain. The fast and presynaptic rows still
  ignite from a quarter of the physiological gain, since the eLN loop is untouched here. The
  physiological gain falls, since the EPSP is read from the leak with 10 to 15 mV more driving
  force. No mechanism passes the per-PN score. The transform on the recording's axes reads
  100 Hz and above under fast and presynaptic at the physiological gain, the ignited rest
  inside it, and fails the r bar under every mechanism.
- 9f (phase 3, the eLN rows in): the lobe rests graded over the grid as the review found, PN
  mean 0.3 to 7 Hz; the PN median stays under 1 Hz at every fraction, since the leak change
  lowers every PN and the mean was carried by a tenth of them; the transform rises with the
  ORN rate and saturates but stays two to four times under the recording, r under 0.8.

### Results, phase 1: the reset and refractory change alone

`data/operating-9e.log`, three seeds, the leak at the recorded rest, 9b's shares, the eLN
rows out; the physiological gain stays 0.1767. The columns: the cholinergic PNs' mean, median
and fraction inside 1 to 5 Hz and firing at all, the LN mean, the probed DM6 PN's mean
voltage over the 100 ms before its EPSP probe (the recorded rest -44.8). This phase's EPSP and
tenth columns were read on the split background draw (`TRAPS.md`) and are not reported.

| mechanism | gain | PN Hz | median | in 1-5 | active | LN Hz | PN mV |
|---|---|---|---|---|---|---|---|
| fast | 0.0055 | 0.00 | 0.00 | 0.00 | 0.00 | 0.21 | -43.7 |
| fast | 0.0110 | 0.03 | 0.00 | 0.00 | 0.01 | 0.78 | -42.9 |
| fast | 0.0221 | 0.28 | 0.00 | 0.01 | 0.02 | 1.45 | -41.5 |
| fast | 0.0442 | 75.7 | 43.3 | 0.02 | 0.59 | 158 | -29.6 |
| fast | 0.0883 | 127 | 158 | 0.02 | 0.67 | 217 | -28.5 |
| fast | 0.1767 | 170 | 234 | 0.02 | 0.69 | 266 | -30.9 |
| postsynaptic | 0.0055 to 0.0442 | 0.00 to 0.03 | 0 | 0 | 0.01 | 0.2 to 1.5 | -46.7 to -78.9 |
| postsynaptic | 0.0883, 0.1767 | 0.00 | 0 | 0 | 0 | 113, 137 | -83.8, -84.2 |
| presynaptic | 0.0055 to 0.0221 | 0.00 to 0.27 | 0 | 0.01 | 0.02 | 0.09 to 0.56 | -43.9 to -43.3 |
| presynaptic | 0.0442 to 0.1767 | 72 to 166 | 25 to 225 | 0.02 | 0.55 to 0.68 | 155 to 263 | -30.2 to -28.7 |

Against the prediction: the wall stays between 1/8 and 1/4, as predicted; the ignited rates
rise by a third (fast at the physiological gain, PN 170 against 124, LN 266 against 204),
more than the "under 20%" the quiet rows were given, though the quiet rows themselves move
by 0.1 Hz (PN 0.28 against 0.17 at 1/8, LN 1.45 against 1.23). The postsynaptic route at 9b's
shares still holds the PNs at 0 Hz with the probed PN at -84 mV, near `E_K`, the conversion
the review named. The probed PN's rest sits 1 mV above -44.8 at the quiet gains, the ORN
drive's depolarisation on a leak that already equals the recorded rest.

### Results, phase 2: all seven instruments, the eLN rows still out

The leak solve moves the anchor: the DM6 PN's leak at the physiological gain is -67.8 mV, 23
mV under its recorded rest, and the unitary EPSP read from that leak reaches 6.19 mV at gain
0.1130 (was 0.1767), so the grid's absolute gains fall by 36%. Gouwens and Wilson's PN rests
near -65 corrected, -52 uncorrected, once ORN input is removed; the model's -67.8 uncorrected
says the model's spontaneous ORN drive depolarises the PN by 23 mV where the fly's does 7, the
same factor of three the review's Bhandawat read found. The check the instrument was built
for holds: the probed PN's mean voltage at the quiet gains reads -44.8 to -44.5, within 1 mV
of the recording, under every mechanism.

The probe columns are `data/operating-9e-local.log`'s, read on the masked background draw.

| mechanism | gain | PN Hz | median | in 1-5 | active | LN Hz | EPSP | 10th | PN mV |
|---|---|---|---|---|---|---|---|---|---|
| every mechanism | 0.0035 to 0.0282 | 0.00 to 0.04 | 0 | 0 to 0.01 | 0 to 0.01 | 0.00 | 0.07 to 0.52 | 0.59 | -44.8 to -44.5 |
| fast | 0.0565 | 83.4 | 39.3 | 0.03 | 0.58 | 171 | 0.32 | 2.92 | -29.9 |
| fast | 0.1130 | 126 | 140 | 0.01 | 0.63 | 224 | 0.55 | 4.41 | -29.4 |
| postsynaptic | 0.0565 | 0.00 | 0 | 0 | 0 | 125 | 0.40 | 2.20 | -55.5 |
| postsynaptic | 0.1130 | 0.00 | 0 | 0 | 0 | 163 | 0.82 | 2.37 | -57.0 |
| presynaptic | 0.0565 | 76.4 | 8.7 | 0.02 | 0.53 | 165 | 0.01 | 1.00 | -30.3 |
| presynaptic | 0.1130 | 118 | 119 | 0.02 | 0.59 | 219 | 0.01 | 66.8 | -29.9 |

The probed EPSP at the quiet gains is 0.29 of the closed form, the terminal's steady release
under its own 10.7 Hz (Nagel's 0.22 and 893 ms give 0.32), and the train's tenth over first is
0.59 against Kazama and Wilson's 0.34 at every quiet gain, as 9b read it; on an ignited lobe
both columns are noise.

Against the prediction. The wall sits between 1/4 and 1/2 of the new physiological gain,
0.028 to 0.057, the same absolute gains as 9b's 1/8 to 1/4, so the leak solve did not move
it. Below the wall the lobe is dead, LN 0.00 at every quiet gain, since the LN's leak is
solved down under its ORN drive as the PN's is. The prediction that the postsynaptic route
would leave the PNs firing was wrong: at the ignited gains the LNs run at 125 to 163 Hz under
the eLN loop, and a 2% slow share at 563 ms under that rate still holds every PN at -56 mV, 30
mV under threshold. The three mechanisms cannot be told apart on this lobe until the loop
that ignites it is out, which is phase 3's question. The transform on the recording's axes
fails under every mechanism as predicted: under fast and presynaptic at the physiological
gain the PNs read 200 to 280 Hz flat across the ORN rate, the ignited rest inside them (r
-0.18 and -0.29, RMS 108 and 116 Hz); at a quarter of it nothing fires below 150 Hz of ORN
input but DM1, a step to 150 Hz (r 0.00, RMS 156); under postsynaptic every entry is 0.

Phase 3, the eLN rows in, is 9f's first result and sits in `research/route-audit.md`.

## 9g: the controller on the recorded families, the commitment before the run

The controller moves `d_i` for PN, LN, KC, ring and DN alone toward their recorded rates, the
other 157k neurons, the terminals and the graded cells at their static distance, and reports
its outcome, `converged` only off the bounds. It runs at the grid gain 9f's gate is greenest
at and its neighbours, `ETA` 0.5 first. The perturbation keeps 9c's committed direction: APL
over-activated for `PERTURB_ITER` iterations lowers the KC rate under its 0.1 Hz target, the
controller lowers the KC distance and the rate climbs back; on release the KCs overshoot and
the distance rises again; APL silenced lifts the KC rate and the controller raises the
distance. The rule is symmetric, so the model reproduces the fly's over-activation arm and
fails the fly's asymmetry, compensating for the loss Apostolopoulou and Lin 2020 found little
compensation for. The score per arm is the KC rate's distance from target at the last
iteration over its distance at the first; the fly's pattern is a ratio well under 1 for
over-activation and near 1 for silencing. The regulated nulls run beside it, each to its own
fixed point.

### 9g at ETA 0.5: the budget runs out, no trial censored

`data/run_9g.py`, `data/operating-9g.log`, 1/2 of the physiological gain (0.0565), six
seeds, 25 iterations. No trial censors at any iteration: the landscape the controller was
asked for is there. The families do not settle. From the static point (PN 0.20 Hz, LN 0.16,
KC 0.00, ring 0.00, DN 0.67) the first step takes the PNs to 15.8 Hz and the LNs to 30.9, and
from then on the PN mean moves between 7 and 50 Hz around its 4.6 target and the LN mean
between 11 and 64 around 3.45, while the KCs sit near their 0.1 (0.02 to 0.30) and the DNs at
0. The largest interior step stays near 2, a factor of seven, at every iteration, and the
cells pinned at a bound grow from 0 to 3,900 of the 7,600 moved. The two withheld rows read
MBON-a3 0 and WL-L 0 to 4 Hz against 12 and 31. The outcome is `budget`: neither the
whole-brain alternation 9d cycled in nor a bound with the interior settled, but per-cell
overshoot, a silent cell's distance falling by 0.2 in one step and a firing cell's rising by
3, on a family whose rate is a steep function of its distance. The plan's next setting,
ETA 0.25, follows.

### 9g at ETA 0.25: the budget runs out again, the families moving

`python operating.py --controller --perturb --nulls --fraction 0.5 --seeds 6 --eta 0.25`,
`data/operating-9g-eta0.25.log`. No trial censors. The silent fraction per family, printed from
this run on, shows what the means hid: the PNs go from 93% silent at 0.20 Hz to 9% silent at
8.2 Hz over 25 iterations (target 4.6), the LNs from 91% silent at 0.16 to 28% at 9.6 (target
3.45), the KCs from 100% silent to 79% at 0.07 (target 0.1), the DNs to 0 (target 0), and the
ring neurons stay 91% silent at 0.24 Hz (target 5). The largest interior step falls from 1.3
to 0.8, a factor of 2.2 per iteration for the cell that moves most, never near the 0.03 the
tolerance asks; the cells at a bound rise to 1,100 of the 7,600 moved, the ring neurons among
them at the 2 mV lower bound, silent, since no input reaches them at rest and the class has
no intrinsic drive to make a distance matter. The outcome is `budget`. The landed distances
are kept beside the cache (`data/operating/9c-<key>-g0.0565-budget-eta0.25.npy`) for a resume.

**9g's verdict.** On the landscape 9f leaves, the controller on the recorded families runs
without ignition at both step sizes, moves the PNs, LNs and KCs toward their recorded rates
and does not reach a fixed point within the plan's budget: the PN and LN means settle two to
three times above target with a tenth of the cells silent, and the ring neurons are
infeasible within the bounds, a target with no drive behind it. The perturbation and the
regulated nulls have no fixed point to run at, so Apostolopoulou and Lin's asymmetry stays
withheld. The next run is a longer budget from the landed state at ETA 0.25 or 0.1, and the
ring target set aside until the central complex has a resting drive (`routes.py`'s open row).

## 15a: the ORN synapse and the PN, the bars and the predictions before the runs

Plan: `docs/plans/2026-09-14-orn-synapse-and-mushroom-body.md` C. The model changes in two
commits, each read before the next: the spontaneous rate per ORN type
(`data/spontaneous.parquet`, Dweck and Carlson 2023 Fig 2D digitized by
`build_spontaneous.py`, its mean 10.43 and range 0.4 to 28.4 against the paper's 10.7 and
0.4 to 28.7, Hallem's `sfr` for the four types Dweck lacks), then the two-component synapse
(`DEPRESSION`'s ORN row, fast 0.23 per spike at 1,006 ms and slow 0.09 at 629, Fig 2d; the
slow component's charge share 0.198 of a first spike from Fig 2f's curare remainder,
`build_nagel.py`, so the increment shares on the 5 ms and 80 ms decays are 0.985 and 0.015;
`GS[ALPN]` 80 ms, Nagel's refit, since the supplement states no single exponential for the
curare waveform) with the PN's membrane constant 21.6 ms (Gouwens and Wilson Table 1's R_m
C_m, 16.6 to 30.6) and Nagel's 5 ms as the labelled alternative.

**One deviation from the plan.** The PN class stays under the resistance rule with `DM1_lPN`
at its 598 MOhm; the plan's class-wide 598 is not adopted. Kazama and Wilson 2008's finding
is that the unitary EPSC scales with the glomerulus while the unitary EPSP does not, because
a large PN's input resistance is lower (their Fig S2): R times the synapse count is the
invariant. That is the rule `R_X_N / N`, and under it the closed-form unitary EPSP at one
gain reads 7.2, 6.2, 5.2, 9.2 and 5.6 mV in DM1, DM6, DM4, VM2 and DL5 (88, 28, 78, 40 and
81 synapses per ORN onto 598, 1,925, 631, 2,080 and 628 MOhm), Kazama's flat 6.19 within the
per-cell spread. A class-wide 598 MOhm would read DM6 at 1.9 mV and DM1 at 7.2, and the
anchor would depend on the glomerulus it was computed on.

The withheld checks, in order, with their bars:

1. The DM1 PN's solved leak against Gouwens and Wilson's no-input rest: -52 mV uncorrected,
   the bar their in-vivo spread of 5 mV, so -57 to -47. At the frozen model the leak is
   -62.7 mV, 17.9 mV of resting depolarisation, 5.7 mV outside.
2. The cholinergic PNs' rest across glomeruli at the frozen gain: the per-type means'
   average inside Turner 2008's 4.6 +- 4.2 Hz and the median PN inside 1 to 5 Hz (Kazama and
   Wilson 2009). At the frozen model the class mean is 0.07 to 0.29 Hz with the median 0.
3. The Bhandawat transform: r above 0.8 and RMS under 87 Hz, `operating.score_transform`,
   never fitted on. 9f's best was r 0.55, RMS 129.
4. Olsen and Wilson 2008 Fig 1d and Olsen 2010 Fig 3H, digitized by `build_lateral.py`
   once the lobe rests, the bars fixed then with the digitized spread.

The predictions, from the closed forms of the pinned constants, committed here:

- **The rate alone changes little.** The steady release under Nagel's constants saturates at
  1 / (release tau_rec), 4.3 spikes per second: DM1's ORNs at 28.4 Hz (2.7 times the class
  mean, the paper's highest bar) put 3.75 against 3.45 effective spikes per second into their
  PN, 9% more, and DM6's at 9.1 Hz 15% less. The DM1 leak moves to about -64 mV and fails
  check 1 by the same margin; the physiological gain, read on DM6, moves under 5%; the PN
  rest spread widens across glomeruli by the steady release's 1.9-fold range (VM2's ORNs at
  3.7 Hz to DM1's), and the class mean stays under 0.5 Hz.
- **The two components at the pinned peak.** The slow component carries 0.25 of the fast
  one's charge per spike and depresses less, so at rest it adds 0.5 of the fast drive at
  10 Hz and 0.7 at 28 Hz. On the 21.6 ms membrane the fast conductance for a 6.19 mV peak is
  1.05 times today's: the DM6 resting drive rises to about 16 mV (leak -61) and DM1's to
  about 34 (leak -79), check 1 failing by 27 mV. On Nagel's 5 ms membrane the same peak
  needs 0.5 of the conductance: DM6 about 7.6 mV (leak -52) and DM1 about 16 (leak -61),
  failing by 9. Setting B's slow component (0.0073 at 33 s) sits three times lower at 28 Hz,
  so on the 5 ms membrane DM1 lands near -57, inside the bar; on the 21.6 ms one near -69,
  outside. No setting passes check 1 on Gouwens' membrane.
- **The rest rate stays quiet.** The leak is solved, so the rest voltage lands at -44.8
  whatever the drive; the rate is the fast EPSPs' coincidences 18 mV under threshold, and
  the slow component adds a smooth pedestal, not fluctuation. The PN median stays 0 and the
  mean under 0.5 Hz on the 21.6 ms membrane under both settings, and falls further on the
  5 ms one, whose EPSP is a fifth as wide. Check 2 fails, and check 4 waits.
- **The transform.** Setting A lifts r past 0.8: the slow component holds the PN through
  the 100 ms window at 100 Hz of ORN input and above, where the single resource fell to 5%
  within 45 ms, so the PN's peak rate rises with the ORN rate instead of stepping. Its RMS
  stays over 87 Hz, since the peak conductance is pinned and the recording's 150 to 250 Hz
  at high input is out of reach. Setting B passes both bars only if the 33 s recovery is
  real, which the sustained drive at 200 Hz would then show as a PN that never adapts.
- **The calibration rows** (development checks): the unitary EPSP 6.19 by construction; the
  resting depression at Kazama's 4 Hz reads the fast resource at 0.52 and the charge-weighted
  0.58 against their 0.37, since Nagel's 10 Hz constants depress less at 4 Hz than Kazama's
  cell did; under Kazama's protocol (7 Hz for 4 s, then 20 Hz for 500 ms, in VM2) the tenth
  test EPSP over the first reads about 0.45 against their Fig 8F's 0.35 +- 0.1 (the plan's
  "10 Hz" is Fig 8D's 20 Hz); the probed PN's rest -44.8 by the leak solve.

### The rate alone, commit 1

`data/read_15a_rates.py`, `data/operating-15a-rates.log`, three seeds, the single-resource
synapse and the 20 ms membrane with the per-type rates in. DM1's ORNs at 28.4 Hz put 22.3 mV
of resting drive on their PN against 17.9 under the class mean, 25% more where the prediction
said 9%, since the prediction used setting A's constants and commit 1 kept Nagel's single
resource (0.22, 893 ms), whose steady release saturates later; the DM1 leak moves from -62.7
to -67.1, 15 mV outside check 1's bar. DM6's drive falls 6% (11.1 mV) and the physiological
gain moves 1.4%, as predicted. The lobe's rest is unchanged: cholinergic PNs 0.07 to 0.37 Hz,
median 0, 2 to 7% active, LNs 0.05 to 0.28. The per-type table shows what the mean hides:
the 10% of PN types that fire are the VP2 thermosensory PNs (4 to 11 Hz, driven by the
arista's hot cells at 37 Hz); every olfactory uniglomerular PN is silent.

### The two components, commit 2, the ORN route at its own gain

`python operating.py --seeds 3` (`data/operating-15a-A.log`, setting A on the 21.6 ms
membrane) and the labelled alternatives (`--tau-m 5`, `--setting B`, both, the logs
`data/operating-15a-*.log`), each with its route gain derived under its own setting. The
pins at the default: the route gain 0.10883, 1.93 times the network's, the increments 0.985
on the 5 ms decay and 0.015 on the 80 ms one; PRE_HALF unchanged at 9.712; the GABA-B shares
re-pinned under the new leak and membrane, the PN's 0.0193 to 0.0184 and the LN's 5.39e-5
to 5.13e-5 (`build_receptors.py`).

| setting, membrane | route gain over the network's | DM1 leak, mV (bar -52 +- 5) | DM6 leak | DM1 drive, mV | PN rest Hz, median, active (fast route; all routes) | per-type mean +- sd (Turner 4.6 +- 4.2) | LN Hz (fast; all) | EPSP probe, mV | tenth over first (0.35) |
|---|---|---|---|---|---|---|---|---|---|
| A, 21.6 ms | 1.93 | -107.7 | -73.4 | 62.9 | 0.20, 0, 4%; 0.14, 0, 4% | 0.25 +- 1.2 | 0.16; 0.10 | 5.32 | 0.72 |
| A, 5 ms | 0.99 | -77.2 | -59.5 | 32.4 | 7.51, 0, 14%; 1.41, 0, 10% | 6.6 +- 21; 1.27 +- 4.4 | 3.81; 0.51 | 6.49 | 0.95 |
| B, 21.6 ms | 2.03 | -92.8 | -69.6 | 48.0 | 0.20, 0, 4%; 0.14, 0, 4% | 0.25 +- 1.2 | 0.16; 0.10 | 5.60 | 0.79 |
| B, 5 ms | 1.03 | -69.1 | -57.4 | 24.3 | 7.01, 0, 14%; 1.42, 0, 11% | 6.2 +- 19; 1.28 +- 4.4 | 3.56; 0.52 | 6.72 | 0.96 |

Check 1 fails under every setting: the nearest, setting B on Nagel's 5 ms membrane, lands
DM1 at -69 against the bar's -57, where the prediction had it inside; on the 21.6 ms membrane
the route needs twice the network gain for the pinned peak and DM1's leak sits 40 to 55 mV
under the recording. The membrane setting decides the lobe's rest as much as the synapse:
on 5 ms the route gain is the network's, the fast EPSP is narrow, and 14% of the PNs fire
at 7 Hz with the LNs at 3.6 to 3.8, a bimodal lobe whose median PN is still silent; on
21.6 ms the lobe is quiet by twentyfold. With all three inhibition routes the 5 ms lobe's
per-type mean, 1.3 +- 4.4 Hz, is the only read near Turner's 4.6 +- 4.2, and its median is 0.
No setting passes check 1 or 2, so none is adopted; the note's reason stands as the read: a
solved leak 20 to 55 mV under the no-input rest says the resting ORN drive on the PN is
two to four times the fly's at the pinned EPSP, whichever membrane carries it.

The resting depression at Kazama's 4 Hz reads the fast resource at 0.52 and the
charge-weighted 0.58 against their 0.37, as predicted. Against the predictions: the two
components on Gouwens' membrane put DM1 three times further outside check 1 than predicted
(-108 against -79), because the slow component's steady release at 28 Hz sits at 0.38 of full
against the fast one's 0.13, so at rest it carries 0.7 of the fast drive and the route at
1.9 times the network gain carries the rest; DM6 lands at -73 against the predicted -61. The
rest rate stays where predicted: the median 0, the mean 0.2 Hz, the LNs 0.16, ten to twenty
times under the recordings; check 2 fails. The 15a probe columns above contain two instrument
errors. Silencing the ORNs also re-solved the PN's leak from -72.72 to -44.8 mV. The probed
connection has 40 contacts against the median's 28, so the changed leak explains its 5.32 mV
EPSP. The 0.72 ratio measures accumulated DM6 voltage. Kazama's target measures individual
VM2 currents with a preceding baseline subtracted. Neither column establishes weaker unitary
transmission or insufficient depression. Step 1 below gives the corrected readings.

The transform (`data/operating-15a-transform.log`, the lobe at the network gain, three seeds):
under the fast route r 0.60 and RMS 110 Hz, under all three inhibition routes r 0.56 and RMS
117, against the bars 0.8 and 87. Check 3 fails, r up from 9f's 0.55 and RMS down from 129,
the prediction that setting A lifts r past 0.8 wrong: the PN peaks rise with the ORN rate
from 25 Hz on, as predicted, but saturate at 60 to 150 Hz where the recording reaches 150 to
250, and DM1 reads under 30 Hz at every rate, its ORNs' 28 Hz spontaneous rate leaving both
resources depleted when the odour arrives. Setting B reads the same, r 0.56 and RMS 111 under
the fast route, 0.52 and 120 under all three: its 33 s recovery adds nothing on a 500 ms
window, since the fast component carries the peak in both settings. On Nagel's 5 ms membrane
(setting A, the route at the network gain) r falls to 0.45 with RMS 122: the narrower EPSP
sums less, and the PNs that fire at rest fire under the odour no faster. Check 4, the lateral
inhibition, waits on a lobe that rests, and this one does not.

### The full graph with the odour trial

`python reflexes.py`, six seeds, both nulls, `data/reflexes-15a-C.log`, 153 s: the gate now
carries the odour trial (ethyl butyrate at Hallem's rates, `reflexes.TRIALS` 8) with two
checks, and at the 15a model (setting A, the 21.6 ms membrane, the route at 1.93 times the
network gain) the real wiring passes 13 of 17. The odour's PN peaks land inside the
digitized points' spread of their curve on 0 of the 5 Bhandawat glomeruli Hallem's screen
carries (RMS 117 Hz, the lobe's read again on the whole brain), while the unforced network
stays at 0.036 Hz through the odour and 300 ms after. The weak-sugar dose stays red; two
checks that the frozen model passed go red on a seed or two: the sugar-plus-bitter margin
on seed 2 (-1.8 Hz) and MN9 after sugar ends on seed 5 (23.3 Hz against the bar's 5),
the ORN route at twice the network gain feeding the taste path's second-order
cells for longer. Rest 0.001 to 0.003 Hz, MN9 79 to 94 Hz under sugar, the cholinergic PNs
0.07 to 0.29 Hz and the GABA LNs 0.16 to 0.28 at rest, the lobe as quiet on the whole brain
as alone. The mixed null fails every reflex; the within-type null feeds and fails the rest,
and its odour peaks sit 160 Hz from the curves against the real wiring's 117.

`python operating.py --static --seeds 3` (`data/operating-15a-static.log`, 97 s): over the
grid on 9e's 0.1130 the brain rests to 1/2 (net 0.002 Hz, PN 0.14, LN 0.12, MN9 83 Hz under
sugar, the return 0.25) and is silent under sugar below it (MN9 0 at 3/8 and under); at 1
it ignites without censoring now (net 25 Hz, ring 19, DN 54, the return -1.2). The window
with the brain at rest and MN9 firing is the one grid point, as 9f found, and the ORN route
at its own gain does not widen it.

## Step 1: corrected interventions and current readout

`python operating.py --seeds 3`, `data/operating-step1.log`, setting A at 21.6 ms.
The pins match. Every graph and active rule configuration prints its revision, source,
graph, and rule hashes. No run was censored. The default network-gain rows are:

| Mechanism | DM6 EPSP, mV | VM2 EPSC tenth/first | Probe baseline, mV | PN median, Hz | LN mean, Hz |
|---|---:|---:|---:|---:|---:|
| Fast | 8.61 | 0.49 | -72.7 | 0 | 0.16 |
| Postsynaptic | 8.62 | 0.49 | -72.7 | 0 | 0.10 |
| Presynaptic | 8.55 | 0.49 | -72.7 | 0 | 0.09 |
| All | 8.55 | 0.49 | -72.7 | 0 | 0.10 |

The first DM6 PN's reference leak is -72.72155899363085 mV, identical on the lobe and probe.
Its 40-contact connection gives the 8.61 mV probe. The median 28-contact connection still
pins 6.19 mV. Comparing those two connections is not a failed unitary calibration.

`operating.epsc_train` uses one connected VM2 ORN axon and the existing kernel's `ge + gs`.
Those conductances are voltage-independent on the isolated edge, so current is read at
Kazama's -65 mV voltage-clamp command. The protocol is 7 Hz for 4 s, then ten events at
20 Hz. Each amplitude subtracts the current just before its stimulus and averages the peak
over 0.6 ms, as specified in the [supplemental methods, page 2](https://kazamalab.riken.jp/pdf/Neuron_Kazama%26Wilson_2008_supplement.pdf).
This direct-synapse diagnostic includes the residual conductance and true slow-block timing.
It excludes network feedback and recording filters. The 0.49 ratio remains above the
0.35 +- 0.1 comparison bar, but the old 0.72 did not measure that observable.

### Resting event count

`python data/record_step1.py --inputs-only`, `data/inputs-step1.log`, reads distinct presynaptic
axons with at least one positive contact. The two DM4 adPNs have 32 and 30 cognate ORNs at
9.4 Hz: 300.8 and 282.0 events/s, mean **291.4**. The approximate 45 events/s in Kazama's
Fig 2C is a manual trace estimate. Step 2 digitizes its amplitudes and detection criterion.

Counting every ORN with a positive contact, including other glomeruli, gives 1,266.1 and
786.7 events/s. Those counts include weak contacts that may produce undetectable events.
Thus 291 is the cognate-input estimate, not the total event rate into the modeled PN.
The next preparation must state both the anatomical inclusion rule and the recorded event
threshold. The existing mean and variance mismatch remains a resting-input constraint.

### Verification

The complete suite passes 70 tests, including Brian2, both GPU precisions, pending-input
snapshots, and the CPU worker fallback. `data/tests-step1.log` records the run. Ruff and the
encoder pins pass. `python reflexes.py`, six seeds with both nulls, returns 1: 13 of 17 real
checks pass on every seed. The failures are weak sugar, sugar-plus-bitter suppression on
seed 2, late MN9 firing on seed 5, and the odour PN targets. Both nulls fail each complete
reflex path on all six seeds. `data/reflexes-step1.log` carries the model identities and rows.

## Step 2: the PN at rest, from one preparation

Plan: `docs/plans/2026-09-14-pn-at-rest.md`. The model change, the instrument, the recording's
numbers and the prediction, all committed before `python kazama.py` runs.

**The model change.** `lif.TAU_S` puts the PN's fast synaptic decay at Nagel 2015's 9.3 ms,
their tau_g, the faster exponential of the EPSC in IMI, on `ge` and `gi` alike, as the rule
field `ag` on both kernels; every other family keeps `Params.tau_s`, 5 ms. The route is
re-pinned under it: `ORN_PN_GAIN` 0.06754, 1.195 times the network gain (was 0.10883, 1.93
times), the increments 0.9721 fast and 0.0279 slow (the slow charge share 0.198 on 9.3
against 80 ms); the PN's GABA-B share 0.0284 (was 0.0184: the pulse's fast conductance is
8.2 nS at 9.3 ms against 12 at 5), the LN's 7.4e-5. At the pinned peak the wider decay carries
more resting charge: under the default rates the DM6 leak moves from -73.4 to -77.3 mV and
DM1's from -107.7 to -116.5.

**The instrument.** `Spikes.g` records `ge`, `gi`, `gs` and `gb` beside `v` on both kernels,
f64 spike- and probe-identical on the gate trials; `kazama.clamp_current` reads them at
Kazama's -65 mV; `operating.epsc_train` reads the probe instead of stepping the state.
`kazama.detect` is the supplement's rule at the figure's resolution: one binomial pass at
1 ms (their five at 10 kHz blur 0.16 ms), an event a falling run of the smoothed current
steeper than 1 pA/ms somewhere, its amplitude the trough below the sample before the run,
the floor 1.7 pA (Fig S3's mEPSC). The model's current is binned to 1 ms first.
`kazama.preparation` puts DM4's ORNs at 4 Hz and VM2's at 7, every other ORN at the class
mean 10.7, and solves the leak under that drive.

**The recording** (`python build_kazama.py`; `data/kazama-2008/resting.parquet`,
`traces.parquet`, the overlay `digitized.png`):

| read | value | check |
|---|---|---|
| Fig 2C spontaneous, DM4, 209 ms | 9 events, 42.9/s (Poisson 14 to 71); 12.5 +- 4.3 pA, median 11.4 | the text's 10.6 +- 1.2, n 3 |
| Fig 2C evoked at 4 Hz | 12.8 pA | the text's 10.7 +- 2.6 |
| Fig 2A, VM2 | uEPSC 15.9 pA, charge 299 pA ms; uEPSP 6.23 mV, half-width 26 ms | Fig 4A's VM2 12.8 +- 2.3, Fig 4B's 5.3 +- 0.7 |
| Fig 4A uEPSC, pA | DM6 13.0 +- 3.0, VM2 12.8 +- 2.3, DL5 36.9 +- 3.4, DM4 41.0 +- 4.0 (n 9, 10, 9, 10) | |
| Fig 4B uEPSP, mV | 5.48 +- 0.81, 5.33 +- 0.69, 7.00 +- 0.79, 6.86 +- 1.25 (n 7, 5, 5, 6) | the 23-cell mean 6.14 against the text's 6.19 |
| Fig S2 somatic input resistance, MOhm | 847 +- 72, 1006 +- 76, 358 +- 32, 259 +- 20 | Fig 4D's DM4 and DL5 control 301 +- 14 |
| Gouwens Fig 7A whole-cell, 2 s | voltage SD 3.4 mV from the column bottoms | at zero holding current |

Two reads to carry. Fig 2A's uEPSP half-width is 26 ms, not the "about 50 ms" Nagel 2015
attributes to that figure; a half-decay of about 25 ms fits it. And the arrivals: the two DM4
adPNs receive 32 and 30 cognate ORNs; cell 571 also carries 684 contacts from 20 DL2v ORNs,
34 each, and cell 622 58 from 16 DM1 ORNs, 3.6 each, so 571 reads as a mixed cell and the
table keeps the two apart.

**The closed forms** (`data/probe_step2_predictions.py`) under the preparation, the recording
in brackets:

| glomerulus | ORNs at, Hz | leak, mV | tonic, mV | arrivals/s, cognate (all) | rested uEPSC, pA | uEPSP, mV | half-width, ms |
|---|---|---|---|---|---|---|---|
| DM1 | 10.7 | -97.5 | 52.7 | 760 (1,100) | | | |
| DM6 | 10.7 | -79.6 | 34.8 | 567 (589) | 12.3 (13.0) | 6.4 (5.5) | 38 |
| VM2 | 7 | -71.6 | 26.8 | 252 (295) | 17.6 (12.8) | 8.8 (5.3) | 38 (26) |
| DL5 | 10.7 | -74.0 | 29.2 | 460 (471) | 35.6 (36.9) | 5.6 (7.0) | 38 |
| DM4 | 4 | -61.3 | 16.5 | 128 (845) | 34.2 (41.0) | 4.7 (6.9) | 38 |

**The prediction.**

- Detected events on DM4: cell 622 about 130/s (the 120 cognate arrivals at 4 Hz plus DM1's
  16 axons at 3.6 contacts, about 2.7 pA at their steady release, over the floor); cell 571
  several hundred, the DL2v axons at 34 contacts and 10.7 Hz. Both outside the trace's 14 to
  71.
- Amplitude: a cognate event about 18 pA (34.2 times the fast resource 0.52); cell 622's mean
  12 to 18 with the small DM1 events in, at or above the text's 8.2 to 13.0.
- Rested uEPSC: three of four inside 2 SEM, VM2 out; uEPSP: DM6, DL5 and DM4 inside, VM2
  out, the R x N rule's spread. Half-width 38 against 26, 1.5 times the trace's; charge 199
  against 299.
- Tonic: DM4 16.5 and DM1 52.7 mV against Gouwens' 7.2 to 9.0, both outside; DM1's leak
  -97.5 against -57 to -47, outside (development check 1 fails).
- Voltage SD: shot noise at 128 events/s of 2.4 mV peaks decaying over about 30 ms gives
  about 3.3 mV on DM4, near the recording's 3.4; the mean holds at -44.8 by the leak solve.
- PN rate: DM4 under 0.1 Hz, 17 mV under threshold at a 3.3 mV SD; the lobe's median 0 and the
  LN mean 0.1 to 0.2 (checks 2 and 3 fail); the transform's r under 0.8 (check 4 fails).

So the physiological pass is predicted to fail on the leak and the tonic rows while the SD row
matches: finding 9's rate-and-variance structure in the table's own terms, the mean, rate and
amplitude each two to three times the recording's and the fluctuation right.

### Results

`python kazama.py --seeds 3` (`data/kazama-step2.log`, 25 s), `python operating.py --seeds 3`
(`data/operating-step2.log`, 71 s), `python operating.py --transform fast --transform all
--fraction 0.5 --seeds 3` (`data/operating-step2-transform.log`), `python reflexes.py`
(`data/reflexes-step2.log`). No run censored. The table, the recording's bar in the verdict:

| constraint | recording | model | verdict |
|---|---|---|---|
| ORN arrivals into a DM4 PN, events/s | not counted | 128 cognate (32 axons), 845 all (99 axons; 571's DL2v 684 contacts) | the inclusion rule: every ORN with a positive contact, the detector decides |
| detected event rate, events/s | 43 (Fig 2C, 9 events) | 82 (cells 87, 76) | outside the trace's Poisson interval 14 to 71 |
| detected event amplitude, pA | 12.5 +- 4.3 (Fig 2C); 10.6 +- 1.2 (text, n 3) | 15.9 +- 12.2 (n 1,475) | outside the text's 8.2 to 13.0 |
| rested uEPSC, pA, DM6, VM2, DL5, DM4 | 13.0, 12.8, 36.9, 41.0 (Fig 4A) | 12.3, 17.6, 35.6, 34.2 | three of four inside 2 SEM, VM2 out |
| rested uEPSP, mV | 5.5, 5.3, 7.0, 6.9 (Fig 4B) | 6.4, 8.8, 5.6, 4.7 | three of four inside 2 SEM, VM2 out |
| somatic input resistance, MOhm | 847, 1,006, 358, 259 (Fig S2) | 1,814, 2,080, 651, 663 (the rule) | outside, the rule 2.1 to 2.6 times the soma's on every glomerulus |
| uEPSC charge, pA ms, VM2 | 299 (Fig 2A) | 199 | 0.66 of the trace's |
| uEPSP half-width, ms, VM2 | 26 (Fig 2A) | 38 | 1.47 of the trace's |
| tonic depolarisation, mV, DM1 and DM4 | 7.2 to 9.0 (Gouwens, DM1: the rest with over without input, the resting current on 598 MOhm) | 52.7, 16.5 | outside |
| leak, mV, DM1 | -57 to -47 (Gouwens, no input) | -97.5 under the prep, -116.5 under the default rates | outside, check 1 fails |
| voltage SD at rest, mV | 3.4 (Gouwens Fig 7A, DM1 whole-cell) | 3.43 at -45.5 (DM4); 3.7 (DM1) | matched in value, across preparations |
| PN rate, Hz | 1 to 5; Turner 4.6 +- 4.2 | 0.00 on every probed PN over 9 s; the lobe's median 0 | outside, check 2 fails |
| LN rate, Hz | 2.3 to 4.6 | 0.28 under the prep; 2.28 at the default rates, fast route | outside, check 3 fails by 0.02 at the default rates |
| the transform | r above 0.8, RMS under 87 | r 0.58, RMS 107 under fast; 0.56 and 115 under all (15a: 0.60 and 110, 0.56 and 117) | check 4 fails |

What the table says.

- **Against the prediction**, every row landed where it was put except the DM4 event rate, 82
  against the predicted 130. The detector merges every arrival that lands inside another's
  fall and rise, about 10 ms, so the detected count saturates near 100/s whatever the arrival
  rate (DM6's 567 arrivals/s read 85), and the rate row compares two counts under one rule,
  never the arrivals. Cell 571's DL2v drive adds 11/s to 622's 76.
- **The mismatches run toward too much drive**: the tonic twice the bar on DM4 and five times
  on DM1 at the class mean (seven under Dweck's 28 Hz), the detected rate twice the trace's,
  the amplitude 1.3 times, all under the paper's own ORN rate. The amplitude row has a named
  cause: the resting depression, Nagel's constants leaving 0.52 of the fast resource at 4 Hz
  where Kazama's DM4 shows 0.26 (10.7 over 41.0) and the pooled cells 0.37; at 0.26 to 0.37
  the cognate event reads 8.9 to 12.7 pA, inside the text's bar. That constant is 15a's
  calibration row with a second observable behind it now, the resting amplitude beside the
  train's tenth over first (0.49 against 0.35). The rate row stays open: one 209 ms window
  against the anatomy's 128 cognate arrivals at the paper's own 4 Hz, with no event frequency
  stated in the paper (Fig S3's 0.53 Hz is mEPSCs in TTX).
- **The rows matched**: three of four uEPSCs and uEPSPs across glomeruli within 2 SEM, the
  R x N rule's per-glomerulus read with no per-glomerulus constant, VM2 the exception both
  ways (the uEPSP reads 8.8 against 5.3); and the voltage SD, 3.43 against Gouwens' 3.4, read
  across preparations. The rule's resistances sit 2.1 to 2.6 times Fig S2's somatic reads on
  all four glomeruli while the currents land: the pinned somatic peak fixes the product of
  conductance and resistance, and the soma's frame divides it the other way. The width
  is 1.47 times the trace's and the charge 0.66: the point neuron on Gouwens' 21.6 ms membrane
  is wider than the soma's recording and narrower than the 50 ms Nagel 2015 attributes to it.
- **The lobe at the default rates moved**: with the PN's fast decay at 9.3 ms the cholinergic
  PNs' mean rest is 0.64 Hz (8% active, the median 0) and the GABAergic LNs' 2.28 under the
  fast route at the network gain, against 0.20 and 0.16 at 15a; at the physiological gain the
  PNs read 8.9 and the LNs 24.9, no trial censored. The transform is unchanged within 0.02 of
  r.
- **Development checks 1 to 4 fail; the physiological pass fails** on the leak and the tonic;
  the rate is recorded at 0.00 Hz.
- **The gate at this model** (`python reflexes.py`, six seeds, both nulls, 150 s): 13 of 17
  on the real wiring. The weak sugar dose stays red and the odour PN targets stay red (RMS
  118 to 121 Hz). The return after sugar goes red on seeds 0, 1 and 4, the unforced network
  1.9 to 2.0 Hz above rest at 1.7 to 2 s with MN9 at 22 to 27 Hz on seeds 0, 1, 4 and 5,
  where 15a's model held the return and lost MN9 on one seed; the sugar-plus-bitter margin
  passes on every seed now. At rest the cholinergic PNs read 0.23 to 0.85 Hz and the
  GABAergic LNs 0.28 to 0.87. Both nulls fail every reflex path on every seed.

**The verdict for 3.** The input mismatch runs toward too much drive, so closing it, fewer or
smaller events, lowers the SD from 3.4 toward 2.4 mV and leaves the point neuron further from
threshold: the PN's silence is not an input shortfall. Under matched observation the residual
is named: a passive point neuron 17 mV under threshold at the recorded fluctuation makes
0.00 Hz where the fly makes 1 to 5. Three input rows stay unresolved and are carried as they
are, the event count (one window against the anatomy), the amplitude (the depression
constant per preparation) and the width (the membrane at the soma); 3's two mechanisms enter
against the rate row with this model as the baseline.

## Step 3: what fires the PN

Plan: `docs/plans/2026-09-14-what-fires-the-pn.md`. One baseline re-pinned on Kazama's prep,
two mechanisms against it, each on the rows it can move, the verdict allowed to be neither.
Runs: `python operating.py --pins`, `python build_kazama.py`, `python kazama.py`
(`data/kazama-step3.log`), `python operating.py` (`data/operating-step3.log`), `python
operating.py --transform fast --transform all --fraction 0.5 --seeds 3`
(`data/operating-step3-transform.log`), `python reflexes.py` (`data/reflexes-step3.log`),
`python pn.py` (`data/pn-step3.log`), `python physiology.py` (`data/physiology-step3.log`).

**The instruments.** `build_kazama.py` digitizes two more panels. Kazama Fig 8F's three
curves (the uEPSC during a 15, 20 and 50 Hz test train after 7 Hz for 4 s, per pulse over
the first) are hollow markers read as holes in the ink, a closing mending the outlines the
curves cross, the whisker past the outline the SEM. Gouwens Fig 7C's twelve f-V curves are
read where they cross a potential, six columns from -65 to -40 mV; the rest points overlap
into one cluster and stay the text's -57.8 +- 1.5. Gouwens' NEURON model (ModelDB 118662) is
rebuilt in numpy by `pn.py`: 3,693 segments at the model's own nseg, cell 3's constants on
morphology 2, 8,237 um2 against Table 2's 8,308, the soma 32 with its neurite 526, the tuft
2,058 (1,023 branches), the axon 5,621.

**The predictions, in the plan and this section's working before the runs.**

- The re-pinned depression moves the amplitude row to about 12 pA and DM4's tonic toward
  12 mV, lowers the SD toward 2.4, leaves the PN at 0 Hz (finding 11).
- A: an exponential term with `v_T` the recorded threshold has its unstable point above
  `v_T` for any `Delta_T`; pinned on the rest shift it is shallow and the separatrix lands
  near 30 mV above rest. The rate row does not move.
- B: a somatic clamp collects a fast dendritic transient less completely than its charge, so
  the cable widens the somatic clamp's charge over peak from the point's 11.3 ms toward the
  recorded 18.8 and makes the point-equivalent resistance exceed the somatic one. The
  expectation for the SIZ was a larger event than the soma's; the cable's first read put the
  two equal, and every later read kept them so. With the somatic threshold read arriving at
  the SIZ at 0.62, the distance is 11 mV; at the recorded 3.4 mV SD that is under 0.1 Hz,
  at the model's SD 0.

**The baseline.** The fast resource's (release, tau_rec) by least squares on DM4's evoked
uEPSC at 4 Hz over the rested one (0.261 +- 0.068) and Fig 8F's nine 20 Hz points, each at
its whisker with a 0.04 floor: 0.2243 per spike recovering over 3,507 ms
(`lif.ORN_SYNAPSE["K"]`). DM4 at 4 Hz rests at 0.248; the train reads 0.86 0.74 0.66 0.59
0.55 0.51 0.48 0.46 0.44 against 0.86 0.78 0.70 0.47 0.52 0.45 0.46 0.42 0.36, the pipeline's
own tenth 0.47. A single depleting resource cannot fall below the interval ratio between the
conditioning and the test train, 50 over 143 ms, and Kazama's tenth sits at that floor; a
fit on the tenth alone ran to release 1 with a flat train, so the curve is the observable.
The checks not fitted: the 7 Hz steady state 0.16 where the text says about 0.6 and Fig 8D's
trace about 0.4, the 15 Hz eighth 0.58 against 0.66, the release 0.22 against Fig 5C's 0.79.
Under the deeper resting depression the solved leaks rise, so the same 6.19 mV needs more
conductance: `ORN_PN_GAIN` 0.07844, 1.388 times the network gain (was 1.195). The GABA-B
pins hold.

The table at the baseline (`data/kazama-step3.log`), against step 2's:

| row | recorded | step 2 | step 3 |
|---|---|---|---|
| detected event rate, events/s | 43 (14 to 71) | 82 | 72 |
| detected event amplitude, pA | 10.6 +- 1.2 (8.2 to 13.0) | 15.9 | 9.9, inside |
| rested uEPSC DM6, VM2, DL5, DM4, pA | 13.0, 12.8, 36.9, 41.0 | 12.3, 17.6, 35.6, 34.2 | 14.3, 20.4, 41.3, 39.8, three of four |
| uEPSC charge, VM2, of the trace's | 299 | 0.66 | 0.77 |
| tonic, DM1 and DM4, mV | 7.2 to 9.0 | 52.7, 16.5 | 36.0, 11.6 |
| leak, DM1, mV | -57 to -47 | -97.5 | -80.8 |
| voltage SD, DM4 under the prep, mV | 3.4 (DM1, intact) | 3.43 | 2.34 |
| PN rate, Hz | 1 to 5 | 0.00 | 0.00 |
| LN rate, Hz | 2.3 to 4.6 | 0.28 | 0.30 |

The lobe at the default rates: the cholinergic PNs 0.60 Hz mean, median 0, the LNs 2.18 under
the fast route at the network gain; DM1's leak -95.3 mV under 50.5 mV of resting drive, check
1 outside. The transform r 0.52, RMS 118 under fast (0.48 and 127 under all; step 2's 0.58
and 107), check 4 fails. The gate 13 of 17 on six seeds: the weak sugar dose, the odour PN
peaks, and the return after sugar with MN9 at 22 to 38 Hz on seeds 0, 1, 4 and 5 and the
unforced network above rest on seed 0 alone (step 2: seeds 0, 1 and 4). `physiology.py` at
this model (`data/physiology-step3.log`, 386 s): held-out 0.516 (15a's 0.551), the GF R2
0.52, the LC4 decay 10 ms against the recorded 9, propagation 0.723 (0.699) with Spearman
0.529 (0.475), IS-P misses 3, picrotoxin censored on every seed, E-PG and P-EN2 quiet.

**The observation the SD row needed.** Gouwens' 3.4 mV is a DM1 whole-cell read with the
antennae intact, about 2,000 arrivals per second, not Kazama's DM4 at 128. Step 2 compared
across preparations. `pn.py` runs the lobe under the default rates with the recorded
glomeruli's PNs probed, three seeds by three seconds, and reads DM1 there.

**A, the exponential term** (`pn.print_exponential`, the probe in `pn.probe_reads`). With
`v_T` 17.8 mV above rest, the TTX-sensitive rest shift 3.5 mV pins `Delta_T` at 13.3 mV and
the separatrix 30.1 mV above rest; the whole 10 mV pins 22.3 and 31.9. The term's slope at
rest leaves the effective leak at 0.74 and 0.55 of the passive one, so the cell is slower and
not nearer threshold. Integrated offline from the kernel's probe, where the point neuron's
replay reproduces the recorded voltage to 4e-5 mV, the term fires 0.00 Hz on every probed
cell under both preparations, 0.1 to 0.2 on two cells at the 10 mV pin where one excursion
ran away. A does not touch the rate row.

**B, the cable.** Against Gouwens' own figures: the somatic input resistance 482 MOhm
(recorded 598 +- 69), a somatic step reaching the bifurcation at 0.64, the SIZ at 0.62, the
tuft at 0.61, the far axon at 0.41 (Fig 4A's cell 3), a SIZ step reaching the soma at 0.94.
The unitary on 25 tuft branches at the family's 9.3 ms decay, solved to 6.19 mV at the soma
under the local driving force (1.29 nS, 7.9 mV at a site, 7.4 over the tuft), then the frame
rows:

| row | recorded | point | cable at 9.3 ms | cable at 5 ms |
|---|---|---|---|---|
| somatic uEPSP half-width, ms | 26 | 38 | 29.0 | 19.8 |
| somatic clamp charge over peak, ms | 18.8 | 11.3 | 22.8 | 15.6 |
| point-equivalent R over the somatic R_in | 2.07 to 2.56 | 1 by construction | 2.78 | 3.9 |
| clamp peak per mV of uEPSP, pA/mV | 2.4 to 5.9 | | 3.4 | |
| mEPSC at the soma, pA | 1.71; quantal 1.05 | | 0.92 | 1.01 |
| the SIZ's uEPSP over the soma's, and its SD | | 1 | 1.00, 1.01 | 1.00, 1.01 |
| the somatic threshold read at the SIZ, mV above rest | 17.8 | 17.8 | 11.0 | 11.0 |

No constant fitted: the three rows a point neuron cannot explain move most of the way to the
recording with Gouwens' constants and Nagel's decay, and the two shape rows want one local
decay between 5 and 9.3 ms. The tuft is isopotential with the bifurcation for distributed
input (a hub step reaches the tuft at 0.996, the coupling 241 nS), so the SIZ sees the soma's
EPSP and B's whole effect on the rate row is the threshold read. The reduction, a tuft, a hub
with the SIZ and the axon's load, and a soma with its neurite, takes its conductances from the
four DC reads exactly and its two capacitances from the unitary's somatic and hub waveforms:
tuft 0.99 nS and 14.5 pF through 241 nS, hub 1.87 nS and 0.40 pF, neurite 4.61 nS, soma
0.31 nS and 5.1 pF; its somatic unitary peaks at 11.7 ms against the cable's 9.3, half-width
27.7 against 29.0, the hub 6.65 against 6.19. On the probe, the tuft scaled by each cell's
input synapses over the DM1 lPN's and the input scaled so the reduction's somatic unitary is
the point model's (1.3 to 2.6), the leak solved for the recorded somatic rest, the threshold
11.0 mV above the hub's rest, the reset and hold at the hub:

| cell, default rates | somatic SD, mV | hub SD | point Hz | A Hz | B Hz |
|---|---|---|---|---|---|
| DM1 lPN 71, 81 | 1.45, 1.70 | 1.54, 1.95 | 0 | 0 | 0 |
| DM4 adPN 239, 263 | 1.69, 2.24 | 1.63, 2.10 | 0 | 0 | 0 |
| VM2 adPN 1563, 1882, 1903 | 3.30, 3.18, 2.97 | 2.47, 2.40, 2.27 | 0 | 0 | 0 |
| DM6 adPN, seven cells | 2.00 to 2.26 | | 0 | 0 | 0 |
| DL5 adPN 305, 14474 | 1.99, 2.10 | | 0 | 0 | 0 |

Under the prep DM1 reads 2.35 and 2.64, DM4 2.06 and 2.61, every rate 0. The SD row under the
default rates is 1.5 to 1.7 mV in DM1 against Gouwens' 3.4: at Dweck's 28.4 Hz the pinned
resource sits at 0.043, each event 0.3 mV, and 2,000 of them a second make 1.6. The
re-pinned depression, right at 4 Hz, over-depresses at 28 by a 3.5 s recovery whose steady
state falls as one over the rate, where Fig 8F's own 20 Hz train ends near 0.14 of rested.

**The f-V, the observation for the threshold.** Gouwens Fig 7C's columns: -65 mV 6.8, -60
8.9, -55 9.5, -50 18.3, -45 22.4, -40 30.7 Hz, about one hertz per millivolt over 25 mV. The
point neuron under a somatic holding current on DM1 (the same frame, junction uncorrected
by 13 mV): 0.0 Hz at every mean from -60.8 to -46.9, 5.4 Hz at -42.5. A hard threshold at
the recorded distance and the model's SD is a step where the recording is a ramp; and a
LIF's mean somatic potential during firing saturates below its threshold at the reset, so the
recording's axis cannot be reached by moving the threshold either. The threshold stays the
recorded read; the f-V is carried as the row the spike generator has to answer.

**The verdict.** Neither mechanism is adopted. A cannot move the rate row by geometry. B
explains the three frame rows of step 2 with no constant and is kept as the instrument in
`pn.py`; on the rate row it moves the threshold distance from 17.8 to 11.0 mV at the SIZ and
the fluctuation not at all, and at the model's fluctuation that is 0 Hz. The model is frozen
at the re-pinned baseline. The reserved Olsen and Wilson 2008 condition stays reserved. The
residual is now two named rows: the fluctuation, 1.5 to 1.7 mV in DM1 against 3.4 under a
resting depression that is right at 4 Hz and too deep at 28; and the spike generator, a step
where the recorded f-V is a ramp of a hertz per millivolt. Both are input to step 8, the lobe
under odour, where Kazama's Fig 9 trains and the odour's sustained rates test the synapse's
steady state, and the f-V columns test whatever replaces the hard threshold.
