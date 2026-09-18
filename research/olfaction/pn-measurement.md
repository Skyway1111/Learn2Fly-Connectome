# The PN measurement and numerical comparison, step 10

Step 3 fired the PN at 0 Hz through a reduction whose update did not converge, under a threshold
read at the wrong site ([PN mechanisms](pn-mechanisms.md#reduction-time-step-check)). This step
repeats the test on a converged instrument under the recordings' own conditions and lands on
the roadmap's third branch: neither the recording geometry nor any tested spike generator
fires the PN or explains Gouwens' somatic f-V. A number below is a model result unless it is
labelled an observation. The [plan](../../docs/plans/2026-09-17-pn-measurement.md) holds the
decisions and the criteria declared before the runs.

Runs: `python -m learn2fly.olfaction.pn` (`data/pn-step10.log`, 7 s) and `python -m learn2fly.olfaction.siz`, three seeds by 3 s
(`data/siz-step10.log`, `data/siz-step10.parquet`, 226 s). Bundle `siz-step10`.

## The verdict

| Branch, as declared | Outcome |
|---|---|
| 1. The hard threshold 17.8 mV above the SIZ's rest fires the SD-matched DM1 PNs at 1 to 5 Hz, cell-attached | Fails: 0.00 Hz on both cells. The band needs 5.6 to 7.2 mV, and the declared uncertainty reaches down to 9.8 |
| 2. The hard threshold, its one distance fitted, puts all six f-V columns within 2 SEM and fires at -65 mV | Fails: 1 of 6 columns at the fitted 10.5 mV, chi-square 64.6, 0.0 Hz at -65 mV |
| 3. Neither | Holds |

## Predictions against outcomes

| Prediction, written before any run | Outcome |
|---|---|
| 1. A refit through the exact solver returns the capacitances toward `g tau_m`, the unitary's peak within 1 ms | Missed. The refit put 33.8 pF on the tuft and 1.2e-6 pF on the hub, the peak still 2.3 ms late. [The reduction](#the-reduction) replaced it |
| 2. Native input: SIZ SD within 20% of the soma's at 1.5 to 2.5 mV, 0.00 Hz at 17.8 mV, the band at 4 to 6 mV | The SDs agree within 2% at 1.2 to 2.3 mV and every cell reads 0.00 Hz. The band sits lower, 2.0 to 5.3 mV |
| 3. SD-matched: 0.00 Hz, the band at 7 to 9 mV, branch 1 fails | 0.00 Hz and branch 1 fails. The band sits lower, 5.6 to 7.2 mV |
| 4. The seal depolarizes the soma 2 to 4 mV against the recorded 10.0 | 2.0 mV |
| 5. The hard generator fails the f-V's shape at every distance, the 2 mV soft arm with it; the rest-shift pins flatten the slope and widen the uEPSP | Holds: chi-square 64.6, 62.4, 47.6 and 32.4 down the four generators, none passing, and the pins widen the uEPSP from 29.5 to 36.9 and 45.1 ms |
| 6. A 40 mV, 1 ms spike at the SIZ reaches the soma inside 5 to 15 mV | Missed: 20.1 mV. A 0.5 ms spike reads 12.8 mV |

## The cable converges at its own step

The full cable is the observation reference. The frame rows' unitary, by backward-Euler step:

| dt, ms | Soma peak, mV | Half-width, ms | SIZ peak, mV | Clamp peak at Kazama's hold, pA |
|---|---|---|---|---|
| 0.1 | 6.2064 | 29.00 | 6.2007 | 25.098 |
| 0.05 | 6.1978 | 28.95 | 6.1909 | 25.082 |
| 0.025 | 6.1936 | 28.95 | 6.1860 | 25.074 |
| 0.0125 | 6.1914 | 28.95 | 6.1836 | 25.070 |

The cable's 0.05 ms step puts the somatic peak 0.14% above the limit. `pn.march` solves each
step on the tree by Hines elimination, equal to the sparse solve to 1e-9 in voltage and in
clamp current ([benchmarks](../../benchmarks.md) holds the speed).

## The reduction

Step 3's reduction had a tuft, a hub holding the SIZ, and a soma. It took four DC reads and
fitted two capacitances through `reduced_run`, whose update froze each compartment's
neighbours over a step. Its slowest decay was 12.28 ms at the fit's 0.05 ms and 18.84 ms at
the probe's 0.1 ms, against 6.43 ms for the same constants integrated exactly. The fit
absorbed the update's error, so it matched the cable at 0.05 ms and ran a different cell at
0.1 ms.

Refitted through an exact solver, in a working tree no commit holds, the hub's capacitance
collapsed to 1.2e-6 pF, the tuft took 33.8 pF, and the somatic unitary still peaked at 11.6 ms
against the cable's 9.3. A capacitance that fits to zero marks a node. Two structural errors
sat behind it:

- The axon's 44 pF was lumped into the hub. In the cable it sits behind its axial resistance.
- The DC reads put the SIZ at the centre. For tuft input the SIZ is a side branch 10 um down
  the axon, as the soma is a side branch down the neurite. Dividing the tuft's attenuation by
  the SIZ's own gave 0.996 and a 241 nS coupling. From the bifurcation the tuft reads 0.966
  and the coupling is 27.8 nS.

`pn.reduce` builds a star on the bifurcation and fits nothing:

| Part | Membrane, nS | Capacitance, pF | Arm, nS | Source |
|---|---|---|---|---|
| Tuft | 0.989 | 16.3 | 27.76 | Its area; the bifurcation-to-tuft attenuation |
| Axon | 2.702 | 44.4 | 6.79 | Its area; the arm that gives the bifurcation its steady load |
| Soma with neurite | 0.237 | 3.9 | 5.06 | The somatic and bifurcation input resistances and their transfer |

The bifurcation is a node without membrane. The SIZ is a read 0.107 of the way down the
axon's arm, where a bifurcation step arrives at the cable's 0.970. Every capacitance is its
membrane times `R_M C_M`, so the slowest decay is exactly the cable's 16.4 ms. The star
reproduces the cable's input resistance at the soma and the bifurcation and its transfer to
the bifurcation and the SIZ to 1e-9. Against the cable on what built neither:

| Read | Cable | Reduction |
|---|---|---|
| Unitary at the soma: peak time and half-width, ms | 9.3, 29.0 | 9.1, 29.2, RMS 0.037 mV |
| Unitary at the SIZ: peak, mV, and its time, ms | 6.19 at 9.0 | 6.18 at 8.9, RMS 0.040 mV |
| A held-out second of a DM1 PN's conductances over 512 branches, soma: mean and SD, mV | 25.64, 1.19 | 25.86, 1.19, r 0.9998 |
| The same at the SIZ | 26.02, 1.20 | 26.24, 1.21, r 0.9998 |
| The bifurcation held at 0 for 2.2 ms: the share of its depolarisation the tuft keeps | 0.21 | 0.20 |
| The SIZ 0.5, 2, 5 and 20 ms after release, mV | 8.11, 13.92, 19.15, 24.61 | 9.88, 15.31, 19.80, 24.84 |

The cable's conductance is scaled by 0.989 so the two somatic unitaries agree. The star's
single tuft recharges the SIZ faster than the cable's branches do: 1.8 mV high at 0.5 ms,
3.4% high at 5 ms and 1% at 20 ms. The f-V's shortest interval is about 27 ms. The solver
is exact per probe step, `v_inf + expm(-C^-1 A dt)(v - v_inf)`, and `tests/test_pn.py` holds
it to 1e-6 mV against scipy's stiff integration and to 1e-10 across sub-steps.

## The frame rows at Kazama's hold

Observation: Kazama and Wilson 2008 clamped at -65 mV uncorrected with caesium in the pipette,
and recorded the uEPSP in current clamp with potassium. Step 3 clamped the cable at its rest.
The clamp now starts from the steady profile of Kazama's hold, 18 mV below the cable's rest.

| Row | Recorded | Point | Cable |
|---|---|---|---|
| Somatic uEPSP half-width, ms, VM2 | 26 | 38.2 | 29.0 |
| Clamp charge over peak, ms | 18.8 | 11.0 | 22.8 |
| Clamp peak times somatic resistance per mV of uEPSP | DM6 2.02 +- 0.58, VM2 2.41 +- 0.56, DL5 1.88 +- 0.32, DM4 1.55 +- 0.34 | | 1.95 |
| mEPSC at the soma, pA | 1.71; quantal 1.05 | | 1.08 |
| The SIZ's uEPSP over the soma's, and its SD | | 1 | 1.00, 1.01 |

The third row has no unit and no cell size in it, so the four recorded glomeruli and Gouwens'
DM1 share it, and it replaces step 3's point-equivalent resistance row. The recorded mean is
1.96. Clamped at its rest the cable reads 1.65. At Kazama's hold it reads 1.95.

The same row answers what the pair identifies. At a synaptic reversal of -20, 0, 20 and 40 mV
the ratio reads 2.13, 1.95, 1.87 and 1.81, all inside the recorded 1.55 to 2.41. One current
at one hold with one voltage at rest fixes the product of conductance and driving force. It
does not fix the reversal. The two recordings also differ in pipette cation, which the cable
does not model. `lif.E_E` stays an assumption, and nothing here enters `lif`.

## The threshold at the SIZ

Assumption: Gouwens and Wilson 2009 place a threshold "near -40 mV" at the SIZ in their
Discussion. `siz.threshold_distance` carries it 17.8 mV above the SIZ's rest, unattenuated.
The declared band is 9.8 to 25.8 mV: 3.0 mV for the rest's 2 SEM, n 12, and 5 mV for "near",
which has no stated interval. Step 3's 0.62 conversion is deleted.

Cell-attached, all 16 probed PNs, both preparations, three seeds by 3 s:

| Read | Default rates | Kazama's preparation |
|---|---|---|
| Kernel somatic SD, mV | 1.45 to 3.30 | 1.88 to 2.71 |
| Reduction somatic SD, mV, and the SIZ's over it | 1.18 to 2.29, 1.01 | 1.26 to 2.24, 1.01 |
| Hz at 17.8 mV: the kernel, the four generators, unreset upcrossings | 0.00 in every cell | 0.00 in every cell |
| The hard threshold's distance at 1 Hz and at 5 Hz, mV | 2.45 to 5.30, 1.95 to 3.86 | 2.70 to 5.00, 2.04 to 3.58 |

The reduction's SD is 0.63 to 0.94 of the point neuron's because the cable's unitary is
narrower at the same peak, 29 ms against 38. The band's distances are 1.5 to 2.5 SIZ SDs.

## The SD-matched arm

Observation: Gouwens Fig 7A reads 3.4 mV of somatic SD in a DM1 PN, whole-cell at no hold with
the antennae intact. The model's DM1 PNs read 1.2 and 1.6 mV. The arm scales the excitatory
conductances' deviations from their means by 3.33 and 3.32, so that the unspiking whole-cell
soma reads 3.4 mV, and solves the leak again. The clip at zero moves the mean excitation
0.5%. Inhibition keeps its record: it arrives in sparse bursts, and scaling its deviations
tripled its mean. The arm states what the recorded SD would do. Step 11 owns its source.

| Cell | Condition | Soma, mV | SIZ, mV | Soma SD | SIZ SD | Hz, every generator at 17.8 mV | d at 1 Hz | d at 5 Hz |
|---|---|---|---|---|---|---|---|---|
| 71 | cell-attached | -58.2 | -57.7 | 3.58 | 3.62 | 0.00 | 7.19 | 5.58 |
| 71 | whole-cell | -56.2 | -56.7 | 3.40 | 3.50 | 0.00 | 7.90 | 6.28 |
| 81 | cell-attached | -58.0 | -57.5 | 3.55 | 3.59 | 0.00 | 7.23 | 5.84 |
| 81 | whole-cell | -56.1 | -56.6 | 3.40 | 3.50 | 0.00 | 7.86 | 6.46 |

The 10.1 GOhm seal depolarizes the model's soma 2.0 mV. Observation: Gouwens reads 10.0 mV
between the whole-cell rest, -47.8 +- 1.6 mV, and the cell-attached one, -57.8 +- 1.5. The
tonic synaptic load leaves the seal's 5.7 pA about 350 MOhm, a fifth of the recorded shift.

## Gouwens' f-V protocol

Observation: Fig 7C, digitized as column means, reads 6.8 to 30.7 Hz at -65 to -40 mV under
somatic holding current. The columns merge overlapping curves and were development data in
step 3. The model runs his protocol: the seal on, a holding current swept every 5 pA at the
soma, the sweep's mean somatic potential in his corrected frame, the rate interpolated at his
columns. SD-matched input, the two DM1 PNs, each generator at its fitted distance:

| Generator | Distance, mV | -65 | -60 | -55 | -50 | -45 | -40 | Within 2 SEM | Chi-square |
|---|---|---|---|---|---|---|---|---|---|
| Recorded, Hz | | 6.8 | 8.9 | 9.5 | 18.3 | 22.4 | 30.7 | | |
| Hard | 10.5 | 0.0 | 0.0 | 0.1 | 0.9 | 6.9 | 33.4 | 1 | 64.6 |
| Soft, 2 mV | 10.0 | 0.0 | 0.0 | 0.1 | 1.4 | 9.4 | 36.8 | 1 | 62.4 |
| Soft, TTX pin, Delta_T 9.3 | 9.0 | 0.0 | 0.1 | 1.2 | 5.2 | 16.0 | 37.9 | 2 | 47.6 |
| Soft, whole pin, Delta_T 15.6 | 7.0 | 0.1 | 0.9 | 3.3 | 8.8 | 19.2 | 36.2 | 2 | 32.4 |

At the assumed 17.8 mV no generator exceeds 0.7 Hz at any column. The native input fits
worse at every generator, chi-square 77.4, 77.1, 66.4 and 53.3.

The 25 mV somatic sweep moves the SIZ's mean from -60.8 to -49.1 mV, 0.47 of the sweep, under
the tonic load. The recording changes its rate 4.5-fold across it and still fires 6.8 Hz
with the SIZ 3 mV below its rest. Each tested generator goes from silent to over 30 Hz
inside the same sweep. A softer generator nearer rest fits closer, and none reaches the two
deepest columns.

Outside the declared criteria, the SIZ read was moved down the axon's arm, since Gouwens'
three fits put a somatic step at the SIZ anywhere from 0.4 to 0.7:

| SIZ's place on the arm | A somatic step's share there | SIZ SD, mV | Hard, fitted distance, mV | Chi-square | Within 2 SEM |
|---|---|---|---|---|---|
| 0.107, Gouwens' | 0.617 | 3.50 | 10.5 | 64.6 | 1 |
| 0.5 | 0.546 | 3.01 | 9.0 | 64.9 | 1 |
| 1.0, the lumped axon | 0.455 | 2.46 | 7.0 | 61.3 | 1 |

A more remote site does not flatten the curve: its noise falls with its coupling to the soma.

## The generators

The soft generator is the exponential term at the SIZ. Its unit is `pn.siz_unit`, the SIZ
current that holds the soma 1 mV up under the cell's own tonic load, so a rest-shift pin
holds the shift it names. In the passive star's unit the 10 mV pin held the DM1 PNs' loaded
somata 5.6 and 5.8 mV up. A soft spike is called `pn.SOFT_CUT`, one Delta_T, past the
threshold. With `SOFT_CUT` at 5 the passive star integrates a fictitious upstroke that
charges its axon, so it fires again at once: the whole pin at 6.5 mV under 45 pA reads
95 Hz and still moves 1.5% between 4 and 8 sub-steps, where one Delta_T reads 60 Hz.

The waveform separates the pins from the geometry. One uEPSP from a quiet rest, at the
conductance that peaks the passive soma at 6.19 mV, each generator 17.8 mV above the SIZ's rest.
Observation: Kazama Fig 2A reads 26 ms.

| Generator | Soma peak, mV | Half-width, ms |
|---|---|---|
| Hard, and soft 2 mV | 6.18, 6.19 | 29.5 |
| Soft, TTX pin | 7.16 | 36.9 |
| Soft, whole pin | 7.91 | 45.1 |

The pins are the only arms that approach the f-V, and they widen a uEPSP that the passive
cable already over-reads. Sub-steps, the first DM1 PN, SD-matched, whole-cell under 45 pA,
each generator at its fitted distance, where every other read marches at 4:

| Generator | 1 | 2 | 4 | 8 sub-steps, Hz |
|---|---|---|---|---|
| Hard | 17.89 | 18.00 | 18.00 | 18.00 |
| Soft, 2 mV | 23.11 | 23.33 | 23.44 | 23.56 |
| Soft, TTX pin | 48.44 | 48.78 | 49.00 | 49.00 |
| Soft, whole pin | 56.33 | 56.89 | 56.89 | 56.89 |

## What would identify an active mechanism

The roadmap admits an active mechanism only with explicit parameter identification.

- The f-V alone cannot identify one. It is six merged columns that selected step 3's
  mechanisms, and distance, sharpness and resting current trade across the four fitted rows.
- The rest-shift pins fail two ways at once: 2 of 6 f-V columns, and a uEPSP 7 to 16 ms wider.
- Observation: Kazama and Wilson 2008 Fig 8C injects sustained somatic current, and rates over
  100 spikes/s end 500 ms at 104.2% of their start, n 8. Slow spike-frequency adaptation is
  therefore not the reason the recorded f-V is shallow.
- Hypothesis: the recorded curve needs a threshold within a few mV of the SIZ's rest and a rate
  that grows slowly above it, without a standing inward current that widens the uEPSP.
- The discriminating datum is an f-I curve with the antennae removed, which isolates the
  generator's rheobase and gain from the synaptic noise. Fig 8C is one cell's raster at one
  unstated current ([PN current step](pn-current-step.md)). Fig 1C's voltages, with the TTX
  shift, leave persistent sodium unidentified ([step 12](traces-and-generator.md#the-generator-rows)).

## Asides

- `lif.FAMILIES` shifts Gouwens' corrected potentials by `JUNCTION_MV`, 13 mV. `lif.E_E`, `E_I`
  and `E_K` are not shifted, and `E_K` -97 mV is his own corrected calculation. The PN's
  excitatory driving force at rest is 44.8 mV in the model and 57.8 mV in his frame.
- The leak solved under the DM1 PN's tonic drive is far below rest, so the lumped axon rests
  about 10 mV below the soma. At Gouwens' SIZ the gap is 0.5 mV ([solved leak](pn-rest.md)).
