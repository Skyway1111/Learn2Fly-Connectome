# Two-component ORN synapse experiments, step 15a

Reference to the named historical models. Simulation outputs remain as run.
[Interpretation and unresolved tests](methods-and-candidates.md).
[Step 11](orn-transmission.md) refits the fast resource on VM2 alone and finds the 7 Hz
discrepancy below in K's cross-glomerulus pin.

## 15a: the ORN synapse and the PN, the bars and the predictions before the runs

The step-15a model changed in two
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

`python -m learn2fly.olfaction.operating --seeds 3` (`data/operating-15a-A.log`, setting A on the 21.6 ms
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

`python -m learn2fly.validation.reflexes`, six seeds, both nulls, `data/reflexes-15a-C.log`, 153 s: the gate now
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

`python -m learn2fly.olfaction.operating --static --seeds 3` (`data/operating-15a-static.log`, 97 s): over the
grid on 9e's 0.1130 the brain rests to 1/2 (net 0.002 Hz, PN 0.14, LN 0.12, MN9 83 Hz under
sugar, the return 0.25) and is silent under sugar below it (MN9 0 at 3/8 and under); at 1
it ignites without censoring now (net 25 Hz, ring 19, DN 54, the return -1.2). The window
with the brain at rest and MN9 firing is the one grid point, as 9f found, and the ORN route
at its own gain does not widen it.
