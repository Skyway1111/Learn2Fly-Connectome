# The joint antennal-lobe circuit, step 12

Model results from `python -m learn2fly.olfaction.lobe`, `python -m learn2fly.olfaction.traces` and `python -m learn2fly.olfaction.generator`, with the
observations from `python -m learn2fly.build.build_trains` and `python -m learn2fly.build.build_kazama`. Logs:
`data/lobe-step12.log`, `data/traces-step12.log`, `data/generator-step12.log`. Bundle
`lobe-step12`. The [plan](../../docs/plans/2026-09-17-antennal-lobe.md) holds the decisions, the
bars and the predictions, committed before the runs. A number is a model result unless it is
labelled an observation.

**Outcome: the plan's third branch.** No inhibitory configuration holds all six rows or all but
one. With the PN's leak pinned at the recorded no-input rest, all three inhibitory routes
together rest DM1 at -43.1 mV against the recorded -44.8 and hold its voltage SD, 2.84 mV
against 3.4. The PN rate, the LN rate and the transform miss. Three independent rows put the
model's resting ORN conductance on a DM1 PN about three times the fly's. `lif` gains one field,
`TAU_I`, with no row in it. Nothing is frozen and the Olsen condition stays reserved.

Three deviations from the plan. The trace forms and the generator rows live in `traces.py` and
`generator.py`, not behind flags on `synapse.py` and `siz.py`, which were at the length limit.
Fig 9B is read by `build_trains.py`, beside Fig 9C and 9D. Its builder gates the traces'
charges on Fig 9D alone and prints them on Fig 9C, where they miss the plan's 2 SEM
([traces record](traces-and-generator.md)).

## The leak as a constraint

Every earlier lobe experiment solved the PN's leak so that the ORN drive rested the cell at
-44.8 mV. The excess drive then sat in a leak of -81 to -117 mV
([PN rest](pn-rest.md)). `lobe.constrained` sets the leak to Gouwens' rest without ORN input,
-52 mV uncorrected, keeps the threshold at -27 and the reset at -44.8, and takes the PN out of
`lif.IN_VIVO`. It reaches the lobe's 686 ALPN cells. The ORN route is re-pinned at that leak,
0.1023 against `lif`'s 0.07844, since Kazama recorded the 6.19 mV uEPSP with the antennae
removed. LNs keep their solved leak, because no LN rest without input is recorded. That is an
assumption of every row below.

The resting voltage is then an output. The tonic depolarisation and the old leak check are the
same row: 7.2 mV above a -52 mV leak is -44.8 mV.

## The configurations at the pinned leak

The lobe alone at the network gain, six seeds by 3 s, `GABA_B_ROUTES` and `PRE_HALF` as pinned.
Observations: DM1 rests at -44.8 +- 3.0 mV, n 12 at 2 SEM, and reads 3.4 mV of SD on one trace,
Gouwens Fig 7A, with a declared bar of 25%. PNs fire 1 to 5 Hz and LNs 2.3 to 4.6.

| Row | GABA-A alone | With postsynaptic GABA-B | With presynaptic GABA-B | All three |
|---|---|---|---|---|
| DM1 voltage, mV | -33.7, miss | -33.7, miss | -39.3, miss | -43.1, holds |
| DM1 SD, mV | 4.40, miss | 2.73, holds | 2.80, holds | 2.84, holds |
| Cholinergic PN median, Hz; mean; active | 0.00, miss; 7.9; 19% | 0.00, miss; 3.8; 16% | 0.00, miss; 8.0; 14% | 0.00, miss; 3.7; 11% |
| LN mean, Hz; GABA LNs | 4.64, miss; 9.4 | 1.39, miss; 2.9 | 3.37, holds; 6.8 | 1.30, miss; 2.6 |
| Transform r, RMS Hz, against 0.8 and 87 | 0.61, 91.4, miss | 0.62, 103.8, miss | 0.57, 115.5, miss | 0.57, 116.4, miss |
| The last 100 ms over the peak, from 100 Hz of ORN input up | 0.07 | 0.00 | 0.12 | 0.00 |
| VM2's PN peak at 50 Hz alone, then with every other ORN, Hz | 85.6, 27.8, holds | 86.7, 14.4, holds | 37.8, 7.8, holds | 50.0, 2.2, holds |
| Rows missed of six | 5 | 4 | 3 | 3 |

DM4, DM6, VM2 and DL5 rest at -39.2 to -45.5 mV under GABA-A alone and at -49.3 to -51.1 under
all three. Only DM1's rest is recorded, so those are reported and not scored.

- **The voltage and the SD hold together under all three routes and under nothing less.** DM1's
  SD under GABA-A alone is high because the cell fires at 20 Hz and the read includes its resets.
- **The PN rate misses alike in every arm, and the cause is step 10's.** A PN at -43 mV with
  2.8 mV of SD sits 16 mV under the point threshold. [Step 10](pn-measurement.md) puts the 1 to
  5 Hz band 2.0 to 5.3 mV above the SIZ's rest. The mean of 3.7 to 8.0 Hz comes from a tenth to
  a fifth of the PNs.
- **The LN rate trades against the voltage.** Postsynaptic GABA-B silences DM1's 20 Hz and the
  LNs lose that drive, 4.64 to 1.39 Hz. The presynaptic arm holds the LN rate and leaves DM1
  5.5 mV high.
- **The transform under GABA-A alone is the nearest any lobe has come**, r 0.61 and RMS 91.4
  against step 3's 0.52 and 118. It is an onset read. The last 100 ms of the 500 ms stimulus
  carries 0.00 to 0.12 of the peak, where a recorded PN sustains its response. The pinned resource
  empties within 50 ms at 100 Hz, which is the high-rate regime step 11 left unidentified.
- **The lateral sign holds in every arm.** Under GABA-A alone VM2's excitation is unchanged,
  1.02 and 1.07 nS, so the fall is postsynaptic. Under the presynaptic route the excitation
  falls, 0.66 to 0.58 nS. The magnitudes stay reserved.

**The leak's spread.** At -47 mV all three routes rest DM1 at -40.7 mV, 1.1 mV outside the bar,
and at -57 mV at -46.2, inside. The PN median is 0 Hz in all twelve cells of the table. The LN
rate holds under the presynaptic route at every leak, 4.36, 3.37 and 2.93 Hz, and under GABA-A
alone at -57 mV only, 3.59 Hz, where DM1's SD of 4.08 mV also enters its bar. The presynaptic
arm at -57 mV rests DM1 at -41.5 mV, 0.3 mV outside. No arm at any leak holds the voltage and
the LN rate together.

## DM1's mean against the presynaptic route

The route scales release probability, so a spike carries `x f` and depletes by `u f`
(`lif._kernel`). Each resource then settles at `1 / (1 + u f r tau)`. At DM1's 28.4 Hz `u r tau`
is 22 for the fast resource, so a tenfold factor leaves 0.38 of the steady drive. A depleted
synapse is nearly immune to a division of its release probability.

| Glomerulus | DM1 | DM4 | DM6 | VM2 | DL5 |
|---|---|---|---|---|---|
| Share of the model's excitation that rests the PN at -44.8 mV, GABA-A alone | 0.30 | 0.70 | 0.68 | 1.11 | 0.55 |
| Or the leak that would at the model's excitation, mV | -97.9 | -58.9 | -61.3 | -50.1 | -62.9 |
| The factor that share needs through the resources | 0.064 | 0.458 | 0.442 | 1.227 | 0.296 |
| Delivered factor, presynaptic route alone | 0.11 | 0.18 | 0.18 | 0.27 | 0.10 |
| Excitation share still needed there | 0.58 | 1.68 | 1.42 | 2.03 | 1.83 |
| Delivered factor, all three | 0.18 | 0.27 | 0.29 | 0.40 | 0.18 |
| Excitation share still needed there | 0.89 | 1.97 | 1.60 | 1.94 | 2.07 |

The glomeruli other than DM1 are read against DM1's recorded rest, an assumption. The delivered
factor is computed from every cognate terminal's mean `gb` under the LNs' rates. The probed
terminals' own time-mean factor agrees with it to 0.01.

- DM1's excitation is 3.3 times what it needs under GABA-A alone, still 1.7 times under the
  presynaptic route, and 1.1 times under all three. The route delivers a
  factor of 0.11 where `PRE_HALF` names 0.5 at the LN rest rate. The GABA LNs fire 6.8 Hz and
  not 3.45. DM1's terminals carry 2.3 times the median terminal's GABA-B contacts, DL5's 1.8 and
  VM2's 0.8, and a factor of 0.11 implies that the LNs on DM1's terminals fire near 12 Hz.
- The same route over-inhibits the four glomeruli whose ORNs fire 4 to 11 Hz, if they rest where
  DM1 does. One global factor cannot serve a 28 Hz glomerulus and a 4 Hz one.

## Three rows on the resting ORN conductance

| Row | Reading |
|---|---|
| The excitation share above, GABA-A alone | DM1's resting excitation is 3.3 times what rests it at -44.8 mV from a -52 mV leak |
| [Step 11](orn-transmission.md#the-input-model), feedforward | DM1's tonic drive is 50 to 72 mV against 7.2 to 9.0 |
| Gouwens Fig 1C, new | One DM1 PN's voltage falls 35.1 mV over 40 pA, 0.88 GOhm. The model's cell under its tonic load falls 13.5 mV, 0.34 GOhm, 2.6 times stiffer |

Observation, `build_kazama.hold_panel`: Fig 1C reads -46.9, -65.7 and -82.0 mV at 0, -20 and
-40 pA in Gouwens' corrected frame, with 4.5, 4.5 and 3.1 mV of SD. The SD falls with
hyperpolarisation where a passive cell's rises with its driving force. Spikes are not countable
at 9 ms a pixel: 19, 6 and 0 columns hold one, a floor.

## Fast excitation and inhibition apart

`lif.TAU_I` names `gi`'s decay per postsynaptic family, one rule field `agi` on both kernels and
in the Brian2 oracle. With no row a cell keeps its `TAU_S` value. `python -m learn2fly.validation.reflexes`
reproduces step 3's table to the digit, and the GPU grid stays at 252 blocks. The rules hash
moves to `e7b895e993d83e89` because the table and the field exist.

No PN GABA-A decay is sourced, so `TAU_I` carries no row. The bracket at matched charge per
event, the leak at the pin:

| PN GABA-A decay, ms | LN Hz, GABA-A alone | DM1 mV and SD | LN Hz, all three | DM1 mV and SD |
|---|---|---|---|---|
| 5 | 5.09 | -34.7, 4.82 | 1.32 | -43.1, 2.85 |
| 9.3 | 4.64 | -33.7, 4.40 | 1.30 | -43.1, 2.84 |
| 20 | 4.25 | -32.3, 4.00 | 1.32 | -43.3, 2.76 |

The decay moves the LN rate 17% under GABA-A alone and no verdict in either arm.

**The whole-brain gate**, six seeds, no nulls. The two splits are not charge-matched, since
step 2 moved both decays from 5 to 9.3 ms unmatched and the return went red there.

| Arm | MN9 at 1.7 to 2 s, Hz; seeds passing | Network return, seeds passing | Cholinergic PN and GABA LN rest, Hz | Odour PN RMS, Hz | Checks green of 17 |
|---|---|---|---|---|---|
| The frozen model | 21.7; 2 | 5 | 0.54, 0.67 | 119.8 | 13 |
| `gi` alone on 5 ms | 7.2; 4 | 4 | 0.67, 0.80 | 114.2 | 13 |
| `ge` alone on 5 ms, the route re-pinned | 3.3; 5 | 5 | 0.16, 0.27 | 129.4 | 12 |
| Leak pinned, GABA-A alone | 3.3; 5 | 5 | 6.71, 7.97 | 114.6 | 12 |
| Leak pinned, all three | 20.0; 2 | 4 | 2.90, 2.39 | 132.8 | 12 |

The frozen model's four red checks are the weak dose, the network return, MN9's return and the
odour PN peaks. The `ge` split and both pinned-leak arms add the sugar-plus-bitter margin on at
least one seed. Weak sugar reads 0 Hz on every seed of every arm. MN9's firing after the sugar ends
follows both decays, `ge`'s more. The pinned leak brings the lobe's rest rates on the whole
brain to 2.9 and 2.4 Hz under all three routes, from 0.5 and 0.7.

## Electrical coupling, bounded

Observation: Yaksi and Wilson 2010 Fig 4C, read by eye, n 37 pairs, gives a somatic eLN-to-PN
coupling coefficient of 0.0088 for depolarising and 0.0026 for hyperpolarising the eLN. The
authors call both underestimates. The graph puts 55 and 64 cholinergic ALLNs on the two DM1 PNs.
A pair's conductance is its coefficient over the PN's resistance, 0.24 to 0.94 nS a cell in
total. The shift is the linear steady state on the probed mean voltages.

| Configuration | Shift at rest, mV, hyperpolarising and depolarising coefficient | Lateral excitation under ethyl butyrate, mV | DM1's voltage with the shift, mV |
|---|---|---|---|
| GABA-A alone | -0.94, -2.87 | 0.13, 0.38 | -34.6, -36.5, miss |
| With postsynaptic GABA-B | -1.21, -3.66 | 0.60, 1.77 | -34.9, -37.4, miss |
| With presynaptic GABA-B | -1.34, -3.84 | 0.76, 2.12 | -40.6 misses, -43.1 holds |
| All three | -1.01, -2.95 | 0.70, 2.03 | -44.1, -46.0, holds |

Uniform pairs. Weighting a pair by its contacts moves a shift by under 0.3 mV. The eLNs rest 15
to 21 mV below the PN, so coupling hyperpolarises it. The reading that applies at rest is the
hyperpolarising one, about -1 mV, and it flips no row. At the depolarising coefficient the
presynaptic arm's voltage would hold and that arm would miss two rows, still branch 3. No
kernel route is built.

## The synapse and the generator

[Traces and generator](traces-and-generator.md) holds both hand-offs. No declared synapse form
fits Fig 9B's currents, whose plateau is 4.5 pA at 20 and 50 Hz and 2.4 at 200 Hz where `lif`'s
synapse carries 0.45. Every generator reads Fig 8C's latency ratio at 0.77 to 1.16 against 2.08.
Persistent sodium is not identified on the TTX shift and Fig 1C's three voltages.

## Predictions against outcomes

| Prediction | Outcome |
|---|---|
| 1. Branch 3, all three nearest on DM1's voltage, every arm at a PN median of 0 Hz | Holds. All three holds the voltage outright |
| 2. The presynaptic factor under 0.2 on DM1 where the leak needs 0.3 to 0.5; DM4 and VM2 pulled below rest | The factor is 0.11. The need is 0.064, not 0.3 to 0.5: the prediction forgot that depletion absorbs the factor. DM4 and VM2 fall to -47.9 and -49.0 |
| 3. The SD fails low under every arm | Wrong. It holds in three arms at 2.73 to 2.84 mV |
| 4. The GABA-A decay moves the LN rate under 30% and no verdict; the return follows `ge`'s decay | 17% and no verdict. MN9's late firing falls under either decay, 21.7 to 7.2 Hz with `gi` and to 3.3 with `ge`, so half right |
| 5. The transform r above 0.7, RMS over 87, the presynaptic arm flat at the high end | r 0.57 to 0.62. RMS 91 to 116. The presynaptic arm shifts the curve right and does not flatten it |
| 6. Coupling shifts DM1 by -1 to -3 mV and carries 2 to 8 mV of lateral excitation | -0.9 to -3.8 mV. Lateral excitation 0.1 to 2.1 mV, low, and mostly the PN's own fall under the odour |
| 7. F1 holds the 50 Hz amplitudes, F2 both charge panels, `tau_d` 50 to 300 ms | Wrong. Both miss the 50 Hz amplitudes and both charge panels, and neither fits its own traces. `tau_d` ran to its limit |
| 8. Every generator reads the latency ratio under 1.3, none accelerates | Holds: 0.77 to 1.16, and 1.00 |
| 9. Persistent sodium is not identified | Holds, with the half-activation alone closed |

## What branch 3 hands on

The roadmap's third branch re-evaluates the reference leak and the ORN drive before another
route enters.

- **The leak.** Pinned where recorded, it removes the old 30 to 65 mV discrepancy and leaves
  DM1 1.7 mV from its rest under all three routes. `lobe.constrained` is a `lif` proposal, not
  a change made: the PN row out of `IN_VIVO` at -52 mV, with `ORN_PN_GAIN` 0.1023. It moves the
  rules hash, so it lands with `python -m learn2fly.olfaction.operating --pins`, `python -m learn2fly.validation.reflexes` and
  `python -m learn2fly.validation.physiology` beside it. On the whole brain it costs one check, the
  sugar-plus-bitter margin on at least one seed, 12 green of 17 against 13.
- **The ORN drive.** DM1's resting conductance is about three times too large by three rows, and
  a division of release probability cannot remove it from a depleted synapse. The candidates are
  a DM1 synapse whose ceiling `1 / (u tau)` is three times lower, step 11's per-type
  `lif.DEPRESSION` row, or a presynaptic route that scales the ceiling and not the probability.
  Olsen and Wilson 2008's spontaneous EPSC rates under CGP would separate them and are not held.
- **The PN rate** waits on the generator: a threshold 2 to 5 mV above the SIZ's rest that also
  delays the first spike by two intervals.
- **The sustained transform** waits on a synapse form that holds Fig 9B's plateau.

## Limits

The LN leak is solved and not recorded. `PRE_HALF` and the GABA-B shares were pinned at the
solved PN leak and are not re-pinned at -52 mV. Fig 7A's SD bar is a declared 25% on one trace,
and the model's SD is a point cell's, which step 10 reads 0.63 to 0.94 of through the cable. The
coupling bound has no spikelets, since a LIF voltage carries no spike. Fig 1C is one cell at
640 px. The DC star ignores what the input's noise does to a Boltzmann's mean. Weak sugar reads
0 Hz in every arm, so no lobe configuration touches it.
