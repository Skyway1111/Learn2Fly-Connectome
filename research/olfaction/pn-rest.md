# PN interventions and resting measurements, current steps 1 and 2

Historical step-1 and step-2 outputs, with subsequent observation limits stated below.
The detector and tonic intervals in the original verdict column are retained as historical scoring rules.

## Step 1: corrected interventions and current readout

`python -m learn2fly.olfaction.operating --seeds 3`, `data/operating-step1.log`, setting A at 21.6 ms.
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
encoder pins pass. `python -m learn2fly.validation.reflexes`, six seeds with both nulls, returns 1: 13 of 17 real
checks pass on every seed. The failures are weak sugar, sugar-plus-bitter suppression on
seed 2, late MN9 firing on seed 5, and the odour PN targets. Both nulls fail each complete
reflex path on all six seeds. `data/reflexes-step1.log` carries the model identities and rows.

## Step 2: the PN at rest, from one preparation

The model change, the instrument, the recording's
numbers and the prediction, all committed before `python -m learn2fly.olfaction.kazama` runs.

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

**The recording** (`python -m learn2fly.build.build_kazama`; `data/kazama-2008/resting.parquet`,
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

`python -m learn2fly.olfaction.kazama --seeds 3` (`data/kazama-step2.log`, 25 s), `python -m learn2fly.olfaction.operating --seeds 3`
(`data/operating-step2.log`, 71 s), `python -m learn2fly.olfaction.operating --transform fast --transform all
--fraction 0.5 --seeds 3` (`data/operating-step2-transform.log`), `python -m learn2fly.validation.reflexes`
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

Results.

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
- **The gate at this model** (`python -m learn2fly.validation.reflexes`, six seeds, both nulls, 150 s): 13 of 17
  on the real wiring. The weak sugar dose stays red and the odour PN targets stay red (RMS
  118 to 121 Hz). The return after sugar goes red on seeds 0, 1 and 4, the unforced network
  1.9 to 2.0 Hz above rest at 1.7 to 2 s with MN9 at 22 to 27 Hz on seeds 0, 1, 4 and 5,
  where 15a's model held the return and lost MN9 on one seed; the sugar-plus-bitter margin
  passes on every seed now. At rest the cholinergic PNs read 0.23 to 0.85 Hz and the
  GABAergic LNs 0.28 to 0.87. Both nulls fail every reflex path on every seed.

**Implication for step 3.** In this fixed-shape model, lowering a global event-amplitude or rate scale to reduce tonic drive also lowers voltage variance. A scalar gain increase cannot jointly resolve both constraints. The comparison does not exclude missing input variance, correlation, kinetics or active amplification. Under matched observation the residual
is named: a passive point neuron 17 mV under threshold at the recorded fluctuation makes
0.00 Hz where the fly makes 1 to 5. Three input rows stay unresolved and are carried as they
are, the event count (one window against the anatomy), the amplitude (the depression
constant per preparation) and the width (the membrane at the soma); 3's two mechanisms enter
against the rate row with this model as the baseline.

## Observation limits and later checks

The 7.2 to 9.0 mV tonic interval is an approximate scale, not a measured confidence interval.
The 7.2 uses the estimated input-present rest -57.8 versus the approximate input-removed rest -65 mV.
The 9.0 uses -15 pA chosen for Gouwens' seal model times measured somatic resistance 598 MOhm.
That current is not an independent recorded tonic-current measurement.
Gouwens Fig 7A's zero-hold whole-cell voltage differs from the estimated cell-attached rest.
The study reports averages -47.8 and -57.8 mV, respectively, after junction correction.
The model uses the latter. Matching DM1 identity alone does not match holding and seal conditions.

Nine events in 209 ms give an exact central 95% Poisson interval 19.69 to 81.75/s.
The old 14 to 71 interval was Gaussian mean +- 2 sqrt(n)/duration, mislabeled as Poisson.
Step 3's approximately 72/s lies inside the exact interval; step 2's 82/s is marginally above it.
A selected display trace, noise and detector dead time introduce additional uncertainty.
`TAU_S[ALPN]` 9.3 ms also changes `gi`, although its source is Nagel's fast nicotinic EPSC.
The corresponding GABA-A decay lacks an independent source. Sugar-return causation requires an E/I split control.

`data/kazama-step2.log`: revision `b2d03a4fb6c6dee7a51311a1f55206fabe6d74bf+dirty`,
code `b89e5574d7acdf35`; full graph/rules `58341e48b057d6d5` / `1a3d380231811440`,
preparation graph/rules `4c21acf6717bd9fa` / `260745f324e5f6bd`.
`data/kazama-step3.log`: revision `0b6084e6ff0f329b49e5054b3c4e27ad88db896b+dirty`,
code `690fbd9b33536a04`; full rules `24e4731c7d3c314e`, preparation rules `39a4c8402fca133f`,
with the same two graph hashes. [Input statistics](input-statistics.md) records later numerical checks.

The step-2 5 to 9.3 ms fast-decay change cut route gain by 38% at the same 6.19 mV peak.
It moved the default DM6 leak from -73.4 to -77.3 mV and DM1 from -108 to -117 mV.
These are historical matched-peak model outputs; they do not isolate excitatory from inhibitory kinetics.
