# Giant-fiber results by model version

Historical simulations use the [waveform protocol](gf-protocol.md).
The [scorecard](../validation/status.md) owns the latest joint model result.
The [fresh-seed sweep](../validation/reflexes.md#fresh-seed-gain-sweep) tests gate robustness.

## Step 7a, current-based model at gain 0.8

`python -u waveform.py --ensemble`, log `data/waveform.log`. z is the drive's distance from
the recording over the recorded SEM and the seed SD in quadrature; within reproducibility
means |z| at most 2. Full table in the log.

| observable | r/v 10 | r/v 20 | r/v 40 | r/v 80 | verdict |
|---|---|---|---|---|---|
| intact shape, R2 of the drive against the trace | 0.53 | 0.74 | 0.90 | 0.90 | Ache's fitted four-component model: 0.78, 0.86, 0.83, 0.81 |
| intact peak, ms to contact, predicted / Fig 4B | 12 / -1 | 0 / -18 | -56 / -65 | -158 / -165 | late by 13, 18, 9, 7 ms; z 5.4, 1.7, 0.3, 0.3 |
| intact peak, mV, predicted / trace / Fig 2E | 2.3 / 3.2 / 4.0 | 2.3 / 3.7 / 4.9 | 2.2 / 3.0 / 3.9 | 2.1 / 2.3 / 3.3 | 0.62 to 0.92 of the trace; z -3.4, -6.4, -3.2, -0.8 |
| intact rise and decay, ms, predicted / trace | 24, 20 / 20, 13 | 58, 20 / 37, 22 | 99, 52 / 69, 42 | 193, 108 / 131, 97 | rise z 0.8 to 1.6; decay z 4.3 at r/v 10, else under 0.3 |
| LC4 peak, mV, predicted / Fig 2E | 0.88 / 0.90 | 0.71 / 0.96 | 0.47 / 0.77 | 0.29 / 0.51 | z -0.1, -0.7, -1.3, -1.6, all within |
| LC4 peak, ms, predicted / Fig 4B | 14 / 11 | 3 / -1 | -18 / -32 | -58 / -70 | late by 3, 4, 14, 12; z 0.4, 0.8, 0.9, 0.1 |
| LC4 decay, ms, predicted / trace | 20 / 9 | 20 / 9 | 20 / 33 | 19 / noise | z 26, 30, -5.5 |
| LPLC2 peak, ms, predicted / Fig 4B | 9 / -10 | -14 / -33 | -63 / -108 | -164 / -213 | late by 19, 20, 45, 49; z 7.2, 1.0, 1.8, 1.2 |
| LPLC2 at r/v 20, predicted / trace | | peak 1.81 / 1.90 mV, rise 49 / 44, decay 30 / 27, R2 0.58 | | | z 0.4, 0.2, 0.2 |

The accepted candidates as an instrument. `waveform.ensemble` takes the 131 zero-objective
trials of the real wiring's study, `fit.accepted`, and reads each observable's spread over
them against the noise above, drive only.

| observable | spread over the 131 | noise | ratio |
|---|---|---|---|
| LC4 decay, r/v 20 and 10 | 2.5 ms | 0.4 ms | 6.9, 6.1 |
| LPLC2 and intact peak mV, r/v 80, 20, 40 | 0.33 to 0.35 mV | 0.19 to 0.24 mV | 1.4 to 1.8 |
| LPLC2 and intact decay, r/v 10 | 2.4, 2.5 ms | 1.6, 1.7 ms | 1.5 |
| everything else | | | under 1.3 |

The LC4 decay separates accepted candidates most. Its 2.5 ms spread does not reach 9 ms.
The 0.35 mV amplitude spread does not cover the 0.8 to 1.4 mV intact gap.
These reject this accepted region, not every global LIF.
Initial attribution of the timing error to membrane kinetics was confounded by feeding
already filtered GF voltage shapes through another synaptic and membrane filter.

## Step 8a, deconvolved input

The encoder's rates are Ache's components deconvolved through the EPSP at `p`
(`encoders.rates`, the exact discrete inverse of the alpha shape, clipped at zero), LC4 19 ms
late and LPLC2 undelayed, `ONTO_GF` pinned from the real wiring so a null is driven at the real
rate. The drive column is the component by construction; the simulated GF is the prediction.
`python -u waveform.py`, `data/waveform-8a.log`, `PARAMS` unchanged, 24 seeds.

The residual of the clipped inverse, RMS mV with its peak in brackets, follows.
It is not a minimum achievable error over nonnegative input.

| component | r/v 10 | r/v 20 | r/v 40 | r/v 80 |
|---|---|---|---|---|
| LC4 | 0.78 (2.6) | 0.28 (1.2) | 0.10 (0.6) | 0.04 (0.3) |
| LPLC2 | 0.35 (1.5) | 0.19 (1.0) | 0.12 (0.8) | 0.10 (0.8) |

| observable | r/v 10 | r/v 20 | r/v 40 | r/v 80 | before 8a |
|---|---|---|---|---|---|
| intact shape, R2 of the drive against the trace | 0.10 | 0.52 | 0.56 | 0.51 | 0.53, 0.74, 0.90, 0.90 |
| intact peak, ms, drive / Fig 4B | 12 / -1 | -51 / -18 | -102 / -65 | -205 / -165 | late by 13, 18, 9, 7; now z 0.9, -6.7, -2.1, -1.1 |
| intact peak, mV, drive / trace / Fig 2E | 3.1 / 3.2 / 4.0 | 2.6 / 3.7 / 4.9 | 2.6 / 3.0 / 3.9 | 2.5 / 2.3 / 3.3 | 2.3, 2.3, 2.2, 2.1; now z -1.0, -3.0, -2.0, -1.4 |
| LC4 peak, mV, drive / Fig 2E | 2.6 / 0.90 | 1.2 / 0.96 | 0.6 / 0.77 | 0.3 / 0.51 | 0.88, 0.71, 0.47, 0.29; now z 4.6, 0.7, -0.8, -1.6 |
| LC4 peak, ms, drive / Fig 4B | 13 / 11 | 1 / -1 | -20 / -32 | -60 / -70 | z 2.7, 1.4, 0.8, 0.1 |
| LC4 decay, ms, drive / sim / trace | 20 / 9 / 9 | 19 / 20 / 9 | 20 / 20 / 33 | 19 / 20 / noise | sim z 3.7, 9.4, -4.1 |
| LPLC2 peak, ms, drive / Fig 4B | -26 / -10 | -53 / -33 | -104 / -108 | -208 / -213 | late by 19, 20, 45, 49; now z -2.3, -1.3, 0.2, 0.1 |
| LPLC2 at r/v 20, drive / trace | | peak 2.46 / 1.90 mV (z 2.4), rise 47 / 44, decay 30 / 27, R2 0.55 | | | peak 1.81, R2 0.58 |

What changed, and what each change says.

- **The LPLC2 latency is between 0 and 19 ms, near 0 at the slow looms.** Undelayed, the
  Gaussian lands on Fig 4B at r/v 40 and 80 (z 0.2, 0.1) and leads it by 16 to 20 ms at r/v
  10 and 20 (z -2.3, -1.3), where the 19 ms delay put it 19 to 20 ms late. An encoder constant,
  as 7a said, and not one number across speeds either.
- **7a's intact shape was the membrane standing in for the timing.** With the components at
  their own times the intact R2 at r/v 40 and 80 falls from 0.90 to 0.56 and 0.51 and the
  intact peak moves from 9 ms late to 37 ms early at r/v 40 and from 7 late to 40 early at
  r/v 80: the sum of Ache's weighted components peaks at the LPLC2 time (42 degrees, 2.5 mV
  against LC4's 0.6 at r/v 40) where the recorded intact peak sits at 63 degrees. In 7a the
  delayed, membrane-lagged LPLC2 Gaussian happened to peak there. So the recorded intact
  peak is not the components' sum at these weights: either LC4's share at the end of
  expansion is larger than the linear velocity term, or the size-tuned hyperpolarisation the
  encoder lacks (Ache eq 5, 37.5 ms delay) cuts LPLC2's contribution past 42 degrees. The earlier timing agreement depended on extra filtering.
- **Ache's velocity term overshoots threefold at the fastest loom.** The LC4 component at
  r/v 10 is 2.6 mV (eq 3 at 5,730 deg/s) where the recording reads 0.90 +- 0.25, z 4.6. In 7a
  the 20 ms membrane blunted the 30 ms transient to 0.88 and "matched"; that too was the
  membrane. The LC4 to GF transfer is not linear in velocity at this speed, on LC4's side or
  the GF's (Moreno-Sanchez 2024: sublinear above about 100 co-active synapses).
- **The LC4 decay at r/v 20 stays the kinetics miss.** Drive and simulation decay in 20 ms
  against the recorded 9 (z 9.4). At r/v 10 the seed-mean simulation reads 9 while the drive
  reads 20; the deconvolved rate at that speed is a burst then nothing, so the mean of 24
  trials of a few unitary EPSPs is sharper than the expected drive, and the number is not
  read as the membrane's.
- **The intact amplitude does not depend on gain.** The drive is the component at any gain,
  2.6 mV at r/v 40 against the trace's 3.0 and Fig 2E's 3.9 (z -2.0); the gap is the
  components' sum against the intact recording, Ache's own R2 0.83 at this speed, not the
  taste path's gain. The `--ensemble` spread on the drive is zero now by construction and is
  not reported.

So after 8a the misses that were the model's are two: the LC4 decay at r/v 20 and the intact
decay at r/v 10 and 20 (z 6.1 at r/v 20). The rest moved to the encoder: an LPLC2 latency
under 19 ms, a velocity term that saturates, and a component sum that does not peak where the
intact GF does.

## Frozen conductance model, 15a phase B

`data/physiology-15a-B.log`, `python -m learn2fly.validation.physiology`, class defaults at gain 0.0565,
24 waveform seeds. Intact R2 at r/v 40 is 0.51. LC4 decay at r/v 20 is 9 ms against 9 recorded.
GF uses a 1.6 ms passive membrane constant and 75 MOhm. Direct drive is 2.58 mV.
These values do not preserve step 7a's R2 0.90 or validate inferred LC4 spike rates.

Gain 0.0565 is not half of step 8d's 0.049. The old note's arithmetic was wrong.
Several model properties changed between versions, so the decay change is not isolated to gain.
`data/physiology-step3.log` later records R2 0.52 and LC4 decay 10 ms.
The [scorecard](../validation/status.md) owns that row's identity and remaining failures.

## Remaining distinctions

GF's 1.6 ms is a passive specific-membrane RmCm product from a compartment model.
It need not equal a point neuron's effective synapse-to-recording response time.
High-speed velocity saturation, component balance, omitted inhibition and functional
recruitment remain separable hypotheses. Missing hyperpolarization alone does not prove
the direction of an intact peak-time correction.
