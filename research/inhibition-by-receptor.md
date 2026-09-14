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

