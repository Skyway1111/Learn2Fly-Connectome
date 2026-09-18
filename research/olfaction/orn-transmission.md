# ORN-to-PN transmission and input statistics, step 11

Model results from `python -m learn2fly.build.build_trains`, `python -m learn2fly.olfaction.synapse` and `python -m learn2fly.olfaction.census` at
revision `a446965`, code `67e07c5e4d782257`, graph `58341e48b057d6d5`, rules
`38c6320a9edfc7b7`. The log is `data/census-step11.log`, the bundle `synapse-step11`, the plan
[2026-09-17-orn-transmission](../../docs/plans/2026-09-17-orn-transmission.md). The instruments
run outside the network kernel. `lif` is unchanged.

**Outcome: no declared branch holds whole.** The 7 Hz discrepancy was a cross-glomerulus pin,
not a property of the synapse or of the rates. Every declared form fitted on VM2 holds both
7 Hz trains and the 15 Hz curve, S1 and S3 miss the recovery after 7 Hz, and all miss the three
held-out sets above 20 Hz the same way. Fig 8G takes depleted
sites as the reading of release, and that release supplies no missing variance. The census
sets the mean. `lif.ORN_SYNAPSE["K"]` stays, now with a stated scope: it is DM4's synapse.

## The recordings

Observations. `build_trains.py` reads the vector panels at the PDF's own coordinates and the
two raster panels from the publisher's 2,075 px figures. Sources: Kazama and Wilson 2008 with
its supplement, Kazama and Wilson 2009 with its supplement, both from `kazamalab.riken.jp/pdf/`.

| Panel | Preparation | Read |
|---|---|---|
| Fig 8D, raster | VM2, one cell's averaged trace | 28 events at 7 Hz from rest, the first 8.62 pA, from event 15 on 0.353 of it |
| S8C, vector | VM2, one cell | 28 events at 7 Hz, a 1,138 ms pause, 10 more. The first 7.28 pA, from event 15 on 0.441 of it. Its 1 s bar reads 1.066 s on the 7 Hz clock |
| S8D, vector | VM2, mean +- SEM | The first event after a pause over the first of the train: 0.463, 0.559, 0.496, 0.692, 0.913, 1.000 at 0.5, 1, 2, 5, 10 and 30 s. Refit constant 6.88 s against the stated 7.5 |
| S8B, vector | VM2, after 50 to 200 Hz trains | 15 test pulses at 7 Hz, 0.24 pA rising to 2.63 pA with constant 419 ms |
| Fig 8G, raster | VM2, the 7 Hz train | Grey regression line 0.033 to 0.962, slope 0.929. The cloud's ink centres on amplitude ratio 0.298 and spans 0.123 to 0.625 |
| Fig 9C, 9D, raster | VM2, n 4 | Charge in the first 100 and 500 ms over its value at 100 Hz: 0.14, 0.22, 0.20, 0.34, 0.66, 1, 0.98 and 0.28, 0.43, 0.59, 0.76, 1.08, 1, 0.87 at 10, 15, 20, 30, 50, 100 and 200 Hz |
| 2009 Supp Fig 2a, vector | DM4, n 3 | 13 events at 4 Hz from rest, the last three 0.297 of the first |
| 2009 Fig 5a, vector | DM4 pair, one antenna | 2,438 synchronous pairs, r 0.623 against the printed 0.64, amplitudes 11.8 +- 6.5 and 15.8 +- 9.0 pA |
| 2009 Fig 5c, vector | DM4 ORNs, n 11 | Interval histogram, mode 60 ms, summing to 1 inside 500 ms with mean 164 ms |
| 2009 text | DM4 | 74.9 +- 8.6 spontaneous EPSCs a second with one antenna, 3.44 +- 0.16 Hz per ORN, 17.4 +- 0.9 ORNs per antenna |

Four reads of VM2's 7 Hz steady state disagree: 0.30, 0.35, 0.44 and 0.46. Their SD, 0.08,
stands for the spread between cells on the two single-cell traces.

Fig 5c's bins alone would make a 6.1 Hz ORN. An exponential tail that continues the last bins'
density meets 3.44 Hz with 0.180 of the intervals past 500 ms, 370 ms past it in the mean.
That tail is an assumption.

## The forms

Each form is an exact event recursion, checked against `scipy.integrate.solve_ivp` in
`tests/test_synapse.py`. The fit is SEM-weighted least squares on the development set, 48
starts. K and KW are fitted on nothing here.

| Form | Constants | Development chi2 per row | 7 Hz steady | 4 Hz steady |
|---|---|---|---|---|
| K, `lif`'s pin | u 0.2243, tau 3,508 ms | 6.07 | 0.157 | 0.248 |
| KW, Kazama 2009's | u 0.28, tau 2,400 ms | 5.76 | 0.180 | 0.282 |
| S1, one resource | u 0.175, tau 1,778 ms | 2.43 | 0.323 | 0.463 |
| S2, two parallel | u 1, tau 16.9 s, share 0.25; u 0.156, tau 1,123 ms | 1.90 | 0.353 | 0.467 |
| S3, recovery sped by activity | collapses onto S1, kappa 3e-7 | 2.43 | 0.323 | 0.463 |
| S4, pool and reserve | u 0.188, tau_n 1,255 ms, tau_r 8,726 ms, rho 0.14 | 2.11 | 0.326 | 0.368 |
| S5, two factors multiplied | u 0.222, tau 617 ms; u 0.027, tau 6,765 ms | 1.86 | 0.320 | 0.405 |

S5 is not in the plan. It entered after the four declared forms' first held-out read, when
every one sat above Fig 8F's 50 Hz curve. That curve selected it and is no test of it. It
changes nothing, and it is kept as a failed experiment.

A row holds inside 2 SEM. A set holds when four rows in five hold and the mean signed residual
is under 1 SEM. Each cell gives the share of rows inside, the residual, and the verdict.

| Set | K | KW | S1 | S2 | S4 |
|---|---|---|---|---|---|
| Fig 8D, 7 Hz, development | 0.48, -1.64, miss | 0.63, -1.68, miss | 0.89, +0.32, holds | 1.00, +0.23, holds | 0.89, +0.53, holds |
| S8C, 7 Hz, development | 0.22, -2.75, miss | 0.16, -2.68, miss | 0.95, -0.65, holds | 1.00, -0.69, holds | 0.92, -0.60, holds |
| S8D, recovery, development | 0.67, -1.19, miss | 0.33, +0.21, miss | 0.50, +2.09, miss | 0.83, +0.86, holds | 0.83, +0.88, holds |
| Fig 8F 20 Hz, development | 1.00, +0.19, holds | 0.89, -0.52, holds | 0.89, +1.20, miss | 0.78, +1.70, miss | 0.89, +0.96, holds |
| S8B, free plateau, development | 0.80, holds | 0.80, holds | 0.80, holds | 0.80, holds | 0.80, holds |
| Fig 8F 15 Hz, held out | 0.86, -1.32, miss | 0.57, -2.03, miss | 1.00, -0.28, holds | 1.00, +0.24, holds | 1.00, -0.57, holds |
| Fig 8F 50 Hz, held out | 0.21, +3.77, miss | 0.25, +3.36, miss | 0.04, +4.85, miss | 0.04, +5.64, miss | 0.04, +4.72, miss |
| Fig 9C, 100 ms charge, held out | 0.17, +3.86, miss | 0.17, +4.29, miss | 0.33, +3.40, miss | 0.33, +3.22, miss | 0.33, +3.51, miss |
| Fig 9D, 500 ms charge, held out | 0.67, +0.14, miss | 0.67, +0.24, miss | 0.67, +0.37, miss | 0.67, +0.21, miss | 0.67, +0.36, miss |
| Nagel's curare remainders, held out | 0.50, miss | 0.50, miss | 0.50, miss | 0.50, miss | 0.50, miss |
| DM4, 4 Hz train, held out | 1.00, -0.15, holds | 1.00, -0.55, holds | 0.00, +4.00, miss | 0.33, +2.60, miss | 0.00, +4.52, miss |

The held-out VM2 rms in SEM is 2.89 for S1, 3.08 for S2, 2.89 for S3, 2.93 for S4. S1 is the
best declared form, by its two constants where S3 ties.

### What the table says

- **The 7 Hz discrepancy was the pin.** K joined DM4's 4 Hz ratio to VM2's 20 Hz train. On VM2
  alone every form reads 7 Hz at 0.32 to 0.35, inside the recordings' 0.30 to 0.46. K and KW
  hold DM4's train and miss every VM2 7 Hz row. No VM2 form holds DM4's train: they read 4 Hz at
  0.37 to 0.47 where DM4 reads 0.30. DM4 depresses more at 4 Hz than VM2 does at 7 Hz. No form
  whose steady state falls with the rate can hold both, and S3, the one form that could,
  fitted no such term. The glomeruli differ.
- **Above 20 Hz every form misses the same way.** At 50 Hz the recorded amplitude falls to
  0.03 of its first by the sixth pulse and stays there. S1 reads 0.48 at that pulse. Curare
  leaves 0.547 of the 50 Hz charge, and every form leaves 0.30 to 0.41. So the fast component
  falls faster above 20 Hz than any per-spike depletion fitted from 7 to 20 Hz.
- **The charge does not fall with it.** In the first 100 ms the recorded charge at 10 Hz is
  0.14 of its value at 100 Hz, and S1 reads 0.20. At 200 Hz the recorded charge stops at 0.98
  and 0.87, and S1 reads 1.27 and 1.09, since its slow component keeps growing with the rate.
  The recording holds more charge at 100 Hz than the forms and a hard ceiling above it.
- **Hypothesis.** Above 20 Hz release loses its synchrony before it loses its charge, so a peak
  over a local baseline and a charge are different observables there. Fig 9B's four current
  traces would test it. They are undigitized.

## Release

Fig 8G regresses the first event's CV squared over a later one's on the amplitude ratio.
Every reading passes through the first pulse's (1, 1), so each is compared over the cloud's
own span, 0.123 to 0.625.

| Reading | Slope | At the cloud's amplitude, 0.298 |
|---|---|---|
| Recording | 0.929 | 0.322, the ink's centroid |
| Depleted sites, `Binomial(N A, p)` | 1.000 | 0.298 |
| Lowered probability, `Binomial(N, p A)` | 0.478 | 0.090 |

Depleted sites is inside the declared 0.2 of the line. Lowered probability is outside. The
test uses no fitted form.

## The input model

`census.py` draws each connected ORN as a renewal train with Fig 5c's interval shape scaled to
its rate. Contacts set each ORN's weight. Release is conditional on the ORN's own history. Both
components reach a passive point PN at `lif`'s constants, 60 s after a 30 s burn-in, seed 0.
The model is feedforward.

**DM4 with one antenna, at Kazama 2009's 3.44 Hz.** The model's rested uEPSC onto the two PNs
is 45.5 +- 10.1 and 47.5 +- 12.4 pA from the right antenna and 23.3 +- 12.1 and 39.2 +- 13.7
from the left, against the recorded 41.0 +- 4.0. The table gives the right and the left
antenna.

| Row | Recording | K | KW | S1 |
|---|---|---|---|---|
| Arrivals over the 1.71 pA floor, a second | 74.9 +- 8.6 | 80, 69 | 83, 73 | 106, 98 |
| Detected by `kazama.detect`, a second | 74.9 +- 8.6 | 48, 45 | 49, 47 | 55, 54 |
| Pair amplitude, pA, mean release | 11.8 +- 6.5, 15.8 +- 9.0 | 12.6 +- 5.2, 8.7 +- 4.6 | 14.1 +- 6.2, 9.6 +- 5.3 | 22.4 +- 7.7, 15.0 +- 7.2 |
| Pair r, mean release | 0.64 | 0.44, 0.55 | 0.50, 0.58 | 0.20, 0.47 |
| Pair r, depleted sites | | 0.40, 0.48 | 0.45, 0.52 | 0.18, 0.43 |
| Pair r, lowered probability | | 0.30, 0.39 | 0.37, 0.44 | 0.16, 0.37 |
| Pair r, KW at a constant interval | -0.01, Fig 5g | | -0.47, 0.21 | |

- The arrivals over the floor hold the event rate under K and KW. The 51.6 cognate arrivals
  are 15 ORNs at 3.44 Hz. The rest are other glomeruli's ORNs over the floor, which is why the
  recording exceeds 17.4 times 3.44. The `kazama.detect` row misses, 45 to 49 against 74.9 +-
  8.6: its 9.3 ms decay merges events the recording resolved, so the two rows bracket the rate.
- The amplitudes hold under K and KW and miss under S1. VM2's synapse is not DM4's.
- r sits under the declared 0.54 to 0.74 on six of eight K and KW rows. Release noise lowers
  it on every row, since each PN draws its own. The amplitude CV reads 0.48 on the mean release
  and 0.50 on depleted sites against the recorded 0.56.
- The constant-interval control reads the anatomy. The same ORN's contact counts onto the two
  PNs correlate -0.64 from the right antenna and 0.31 from the left, and the control reads
  -0.47 and 0.21. Interval history adds about 0.9 and 0.3 to those.
- At Dweck's 9.4 Hz for the same ORNs, K reads 167 and 137 arrivals a second and pair
  amplitudes of 5.6 and 4.5 pA, outside both rows. For DM4 the two rate sources differ 2.7-fold.

**Voltage, both antennae, mean release.** The leak is solved for the recorded rest, and each
read drops its first second, the climb from the leak. The trains are one stream and release
another, so a reading changes no spike. The recorded scale is 7.2 to 9.0 mV of tonic depolarisation and 3.4 mV of SD, Gouwens' DM1.

| Cell | Cognate ORNs at | K, tonic and SD, mV | KW | S1 |
|---|---|---|---|---|
| DM4 571, 622 | 32, 30 at 3.44 Hz | 12.0, 9.9 and 1.94, 2.41 | 12.7, 10.6 and 2.09, 2.60 | 17.3, 14.2 and 2.86, 3.56 |
| DM4 571, 622 | 9.4 Hz | 16.3, 15.5 and 1.72, 2.13 | 17.3, 16.5 and 1.84, 2.28 | 24.1, 22.8 and 2.64, 3.29 |
| DM1 159, 189 | 71, 74 at 28.44 Hz | 50.1, 50.5 and 1.55, 1.56 | 52.7, 53.0 and 1.63, 1.64 | 71.5, 72.0 and 2.33, 2.32 |

- Depleted sites moves no SD by more than 0.05 mV on the same spikes. DM1 159 under K reads
  1.55 and 1.60. At 2,500 arrivals a second a binomial draw per event averages out. Release
  noise is not the missing variance, and DM1's SD is 0.46 to 0.70 of the recorded 3.4.
- DM4 at its own rate lands 1 to 4 mV above the tonic scale under K and KW and 5 to 8 mV
  above it under S1. DM1 lands five to eight times above it under every synapse.
- No rate closes DM1's mean. A depleting resource releases at most `1 / (u tau)` rested events
  a second per ORN: 1.27 under K, 3.2 under S1. At 28.4 Hz K already releases 1.22. DM1's 72
  ORNs at about 7 mV each then carry about 50 mV at any rate above a few hertz. The scale
  needs a saturated release six times lower in DM1, which a rate census cannot supply.

## Branches and predictions

| Declared | Outcome |
|---|---|
| Branch 1, adopt | Fails. S1 holds Fig 8F's 15 Hz curve and misses the 50 Hz curve and both charge panels |
| Branch 2, no form holds the 7 Hz rows | Fails as declared. S2 and S4 hold all three. The discrepancy resolves on VM2 alone |
| Branch 3, conditional release closes the variance | Fails. Fig 8G takes depleted sites, the CV moves 0.48 to 0.50 against 0.56, r falls from 0.52 to 0.46, no voltage SD moves by 0.05 mV |
| Otherwise | Holds. The forms are recorded with their bounded misses and K stays in `lif` |

| Prediction | Outcome |
|---|---|
| 1. S1 fails its development set with 7 Hz under 0.1 | chi2 2.43, above 2. It reads 7 Hz at 0.32 and fails on S8D and the 20 Hz curve |
| 2. S2 fits best, half its share slow, misses 50 Hz low | Best of the declared, 1.90. The slow share is 0.25 at 16.9 s. It misses 50 Hz high |
| 3. No VM2 form holds DM4, each at 0.5 or above, S3 nearest | None holds. They read 0.37 to 0.47. S4 is nearest and S3 collapsed |
| 4. The charge saturates by 100 Hz | Wrong. The recording saturates and the forms do not, 1.27 and 1.09 at 200 Hz |
| 5. Fig 8G takes depleted sites, lowered probability under 0.4 | Depleted sites, 1.000 against 0.929. Lowered probability reads 0.478 |
| 6. r 0.5 to 0.7, under 0.1 at a constant interval | 0.44 to 0.58 under K and KW. The control reads the contact correlation, -0.47 and 0.21 |
| 7. DM4's rate 60 +- 5, amplitude 10 to 14 pA, DM1's SD under 2.5 and tonic over 15 mV | 69 to 83 with the other glomeruli's ORNs. 8.7 to 14.1 pA. 1.55 to 1.64 under K and KW. 50 to 53 mV |

## Proposals and open experiments

- **A `lif` proposal, not a change made.** K is DM4's synapse and S1 is VM2's. A
  `lif.DEPRESSION` row per recorded ORN type would carry each, and the other 50 glomeruli would
  keep K as an assumption. It moves the rules hash, so it lands with `python -m learn2fly.olfaction.operating
  --pins`, `python -m learn2fly.validation.reflexes` and `python -m learn2fly.validation.physiology` beside it.
- **The high-rate regime is unidentified.** No form here may be extrapolated past 20 Hz. The
  transform's failures sit there. The open experiment is Fig 9B's four current traces and Fig
  8E's, digitized, and a form whose peak and charge separate.
- **DM1's mean belongs to step 12.** Tonic presynaptic inhibition or a DM1 synapse that
  saturates six times lower are the candidates. A rate is not.
  [Step 12](antennal-lobe.md#dm1s-mean-against-the-presynaptic-route) ran both hand-offs. A
  division of release probability leaves a depleted synapse's drive nearly whole, and no
  declared form holds Fig 9B's traces ([traces and generator](traces-and-generator.md)).
- **r under the recording.** The pair Kazama recorded is one pair. The model's two antennae
  differ by 0.1 through the contact correlation alone. A second recorded pair would bound it.

## Limits

The fits weigh two single-cell traces at a declared 0.08. S8B's train rate is one value, 100 Hz,
for "50 to 200 Hz", and its plateau is free, so it constrains only a time course. Nagel's
trains are read off Fig 2c and 2e as six and twenty pulses in DM6, and their bar is the
panel's whisker. `kazama.detect` runs on a 9.3 ms decay, slower than the recorded EPSC, so
its rates merge more events than the recording did. The quantal variance is drawn per released
quantum, not split by site as the supplement's equation does. The PN is a passive point, and
[step 10](pn-measurement.md) holds what that omits.
