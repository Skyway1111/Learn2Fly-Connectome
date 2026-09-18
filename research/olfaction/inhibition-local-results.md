# Antennal-lobe inhibition experiments, steps 9b and 9c

Reference to the named historical models. Simulation outputs remain as run.
[Interpretation and unresolved tests](methods-and-candidates.md).

## Results: the local experiment

`python -m learn2fly.olfaction.operating --transform fast --transform postsynaptic --transform presynaptic`,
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

Results.

- **The fast conductance alone** rests the lobe up to 1/8 of the physiological gain (PN 0.17,
  LN 1.23 Hz at 0.0221, under the recorded rates) and ignites it from 1/4 (PN 48, LN 108),
  reaching 124 and 204 Hz at the physiological gain. At Shiu's operating point
  (`data/operating-9b-local.log`, physiological gain 0.150) the ignition began at 1/8 with PN
  132 Hz, so the `FAMILIES` point moved the wall one grid step down in gain and halved the
  ignited rates, without opening a window: if the recorded rates sit anywhere they sit
  between the 1/8 and 1/4 rows, a factor of two in gain, and the predefined grid did not resolve a viable window.
- **Postsynaptic GABA-B** silences the PNs at every gain (0.00 to 0.06 Hz) while the LNs
  ignite from 1/2 (77 Hz) and run at 97 Hz at the physiological gain. LNs carry almost no
  GABA-B (voltage share 0.02) and rest 2.5 mV above `E_I`, so the resting hyperpolarizing effect is small. Shunting still opposes depolarization; the PN's slow potassium conductance under 100 Hz of LN drive holds it far below
  threshold.
- **Presynaptic GABA-B** ignites exactly as the fast route does (44 and 104 Hz at 1/4, 119 and
  201 at the physiological gain): terminal inhibition does not directly suppress the recurrent LN routes later isolated in step 9f, while the ORN drive it does touch is divided to nothing (the probed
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
`GABA_B_ROUTES` stays a table a caller merges in. The experiment identifies sensitivity to LN recruitment. It does not show that shunting inhibition is ineffective or that intrinsic excitability is the unique cause. 9c's controller moves
each LN's threshold distance toward its recorded rate, and the three mechanisms are to be
retested under a matched operating point before exclusion.

## The Bhandawat 2007 check, digitized after the commit

`python -m learn2fly.build.build_bhandawat` reads the seven panels of Fig 6a (`nihms175728f6.jpg`): the axes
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

`python -m learn2fly.olfaction.operating --static`, `data/operating-9c-static.log`. Rates in Hz over the rest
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

**Grid outcome: no accepted row; the controller was run.** MN9 is silent under sugar at every uncensored
gain, and the two top gains, 1/2 and 1 of the physiological, censor every run: the whole brain
ignites there. At 1/4 the antennal lobe ignites on its own (PN 43, LN 110 Hz, against 48 and
108 in the lobe alone) while the rest of the brain stays under 1 Hz, so the lobe's ignition is
the lobe's, not the brain's, and the taste path does not reach MN9 at any gain that leaves the
brain uncensored. The static operating point leaves the wall where 9a found it, one octave
higher in gain. 9c continues with the threshold-distance controller.
