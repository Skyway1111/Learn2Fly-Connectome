# Step 11: ORN-to-PN transmission and input statistics

The dose model is in. Step 11 still owes one synapse and input model that predicts mean,
amplitude distribution, temporal structure and held-out trains. `lif.ORN_SYNAPSE["K"]` was
fitted across two glomeruli, DM4's 4 Hz ratio with VM2's 20 Hz train, and it reads the 7 Hz
steady state at 0.16 ([PN mechanisms](../../research/olfaction/pn-mechanisms.md)).

## Established before the plan

- Kazama and Wilson 2008's supplement Fig S8 is vector art and undigitized. S8D is the 7 Hz
  steady state and its recovery, about 0.46 of rested after a 0.5 s pause and 1.0 after 30 s,
  their fit 7.5 s. S8B is the recovery after 50 to 200 Hz trains, complete within about 1 s.
  One resource has one recovery constant, so K cannot hold both.
- Fig 8D carries the 7 Hz train from rest in pA. Fig 9C and 9D carry the charge against
  frequency at seven rates from 10 to 200 Hz in two windows. Fig 8G carries the CV against
  the amplitude. None is digitized. Fig 8F's 15 and 50 Hz curves are digitized and unfitted.
- Kazama and Wilson 2009 is vector art in the lab's own PDFs at `kazamalab.riken.jp/pdf/`.
  Supplementary Fig 2a is a DM4 train at 4 Hz from rest, n 3, which falls to about 0.28. Fig
  5a is the paired spontaneous EPSC amplitudes, r 0.64. Fig 5c is the DM4 ORNs' interval
  distribution, n 11. The text gives the event rate step 2 lacked: 74.9 +- 8.6 EPSCs a second
  in a DM4 PN with one antenna, against 3.44 +- 0.16 Hz times 17.4 +- 0.9 ORNs.
- Their own model is the kernel's form at release 0.28 and 2.4 s with binomial release, N 51
  +- 11, p 0.79, q 1.05 pA. It reads r 0.65.

## Decisions

1. **Preparations stay matched.** Every fit is on VM2 under Kazama 2008's protocol. DM4 is a
   cross-glomerulus test, never pooled into a VM2 fit.
2. **Development and held-out sets are declared now.** Development: Fig 8D's 7 Hz train over
   its first event, Fig 8F's 20 Hz curve, S8D, and S8B's time course with a free plateau.
   Held out: Fig 8F's 15 and 50 Hz curves, Fig 9C and 9D, Fig 8G, Nagel 2015 Fig 2f's curare
   remainders at 10 and 50 Hz, and every DM4 row.
3. **Four forms and two fixed arms.** Each is an exact event recursion on the fast
   component's peak over its rested value.
   - K is the kernel's pinned constants. KW is Kazama 2009's published ones. Neither is fitted.
   - S1 is one resource: release `u`, recovery `tau`.
   - S2 is two parallel resources with shares `a` and `1 - a`.
   - S3 is one resource whose recovery rate is `1/tau + kappa c`, where `c` steps by one per
     spike and decays over `tau_c`. Activity speeds its recovery, so it is the one form here
     whose steady state need not fall with the rate.
   - S4 is a releasable pool refilled from a finite reserve, linear: `n' = (r - n)/tau_n`,
     `r' = (1 - r)/tau_r - rho (r - n)/tau_n`.
4. **The fit is SEM-weighted least squares** with a 0.04 floor on a normalized read, many
   starts, in log parameters. Forms are compared by held-out score, never by fit.
5. **A row holds within 2 SEM. A set holds when four rows in five hold and the mean signed
   residual is under 1 SEM.** "One model predicts" means every held-out VM2 set holds.
6. **The charge rows need both components.** The fast component rides the form. The slow one
   keeps `lif`'s resource and Nagel's 0.198 first-spike charge share on the PN's decays. The
   window's charge includes the conditioning train's tail, as the recording's does.
7. **Release is tested as two readings of one depression.** Depleted sites:
   `Binomial(N A, p)`. Lowered probability: `Binomial(N, p A)`. Fig 8G's slope separates
   them with no fit, since the first keeps `CV^2` inverse in `A` and the second flattens it
   by `(1 - p)/(1 - p A)`. Quantal variance is the mEPSC CV 0.24, split as the supplement does.
8. **The input model is the census, not a rate.** Each ORN is a renewal train with Fig 5c's
   interval shape scaled to its type's rate. Its weight is its contacts. Release is
   conditional on its own history. Both components reach a passive point PN at `lif`'s
   constants. DM4 with one antenna reads the event rate, the amplitudes and the pair's r.
   DM1 intact reads Gouwens' 3.4 mV. The model is feedforward only. Kazama 2009's
   Supplementary Fig 3 licenses that for the fluctuations. Nothing licenses it for the mean.
9. **Two modules.** `build_trains.py` digitizes to `data/kazama-2008/trains.parquet`.
   `synapse.py` holds the forms, the fit, the release test, the input model and the verdict.
10. **The kernel moves only on branch 1**, as its own commit with
    `python -m learn2fly.olfaction.operating --pins` and `python -m learn2fly.validation.reflexes` beside it.

## Declared before the runs

- **Branch 1, adopt.** One form holds every held-out VM2 set, and with conditional release
  holds the DM4 amplitudes, event rate and r.
- **Branch 2, the rate census and interval history are the variable.** No form holds the
  7 Hz rows at any setting.
- **Branch 3, conditional release with its pins.** The deterministic form underpredicts the
  amplitude variance, the release reading Fig 8G selects closes it, and r lands inside
  0.64 +- 0.1. Branches 1 and 3 can both hold.
- **Otherwise** the winning form is recorded with its bounded misses and K stays in `lif`.

## Predictions

1. S1 refit on VM2 alone fails its own development set. The early fall in Fig 8D with a 7.5 s
   recovery puts 7 Hz under 0.1. Reduced chi-square above 2.
2. S2 has the best development fit. A share near one half empties in the first events and
   recovers over seconds, and the rest recovers within a second. It holds 15 Hz and misses
   50 Hz low in the first 60 ms.
3. No form at VM2's constants holds DM4's 4 Hz train. Each reads 4 Hz at or above 0.5 where
   the recording reads 0.28. S3 comes nearest. The glomeruli differ, and the record says so.
4. Fig 9's charge saturates by 100 Hz in both windows under every two-pool form, carried by
   the slow component above 50 Hz.
5. Fig 8G takes depleted sites: a slope within 0.2 of 1, where lowered probability reads
   under 0.4.
6. With Fig 5c's intervals the pair's r is 0.5 to 0.7, and under 0.1 at a constant interval.
7. DM4's event rate is the census, 60 +- 5 a second with one antenna, and the mean amplitude
   is 10 to 14 pA. DM1's voltage SD lands under 2.5 mV against 3.4, and its tonic mean above
   15 mV against 7 to 9. The census at Dweck's 28 Hz carries too much mean for its variance
   under any form.

## Success criteria

1. `python -m learn2fly.build.build_trains` prints each panel's calibration checks: S8D's exponential refit
   within 1 s of the stated 7.5, Supplementary Fig 2a's thirteen points, Fig 5a's r within
   0.02 of 0.64, Fig 9's frequencies on their ticks, Fig 8D's event count and interval.
2. `tests/test_synapse.py` checks each recursion against `scipy.integrate.solve_ivp`, S2
   with one share against S1, the periodic steady state against `operating.periodic`, the
   binomial moments against their closed forms, and the renewal sampler's mean rate.
3. `python -m learn2fly.olfaction.synapse` prints the fits, the held-out table per form, the release test, the
   DM4 and DM1 input rows, and the branch verdict. `ruff check .` is clean, the suite passes,
   and `python -m learn2fly.core.model_identity --bundle synapse-step11` writes the manifest.
4. `research/olfaction/orn-transmission.md` holds every table beside its prediction. The
   olfaction index, status, the roadmap, verification, architecture, the asset catalogue,
   input statistics, the ORN synapse record and TRAPS point to it.
