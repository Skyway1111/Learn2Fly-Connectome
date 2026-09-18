# Step 10: the PN measurement and numerical comparison

Step 3's B arm fired 0 Hz through a reduction whose update does not converge. Its threshold
was a somatic read of an assumption Gouwens made at the SIZ. The
[PN mechanisms record](../../research/olfaction/pn-mechanisms.md#reduction-time-step-check)
holds both defects. This step makes the reduction a converged instrument, returns the
threshold to the SIZ, matches Gouwens' whole-cell protocol, and reads the roadmap's three
branches.

## Established before the plan

- The defect reproduces. The fitted reduction's slowest continuous decay is 6.43 ms. The
  implemented update decays at 12.28 ms at dt 0.05 and at 18.84 ms at dt 0.1.
- `pn.reduce` fitted the capacitances through that update, so the reduction is miscalibrated
  as well as misintegrated. A uniform passive membrane's slowest decay is `R_M C_M`, 16.4 ms.
- The full cable converges at its own step. Backward Euler at 0.05 ms puts the somatic
  unitary's peak 0.14% from the limit of dt 0.1, 0.05, 0.025 and 0.0125. The half-width moves
  0.03 ms and the clamp peak 0.05%. The cable stays the observation reference.

## Decisions

1. **The reduction's solver is exact.** The probe holds each conductance constant over a step,
   so a step is `v_inf + expm(-C^-1 A dt)(v - v_inf)`. A batched symmetric eigendecomposition
   gives every step's propagator. One numba loop marches the threshold, the refractory hold
   and the exponential term, with sub-steps. The linear march is sub-step invariant. The
   nonlinear march must converge in sub-steps.
2. **The reduction is a star on the bifurcation, and `pn.reduce` fits nothing.** The tuft, the
   axon, and the soma with its neurite each hang off the bifurcation by one arm. The
   bifurcation is a node without membrane. The SIZ is a read part-way down the axon's arm. The
   cable's DC reads give the arms and the soma's membrane. The regions' areas give the tuft's
   and the axon's membranes. `R_M C_M` gives every capacitance. Prediction 1 tested the
   three-compartment refit first, and the
   [record](../../research/olfaction/pn-measurement.md#the-reduction) holds why it lost. No
   recording enters the reduction.
3. **The cable marches on its tree.** A Hines elimination in numba replaces a sparse LU per
   step. It takes a conductance and a current per site per step and a clamp at any node. It
   records named nodes. Storing every segment cost 88 MB per unitary.
4. **The threshold is an assumption at the SIZ.** The SIZ read carries it 17.8 mV above its
   rest, unattenuated. The declared uncertainty is 3.0 mV, the rest's 2 SEM, plus 5 mV on Gouwens'
   "near -40 mV", for which he gives no interval. `frame_rows` loses the 0.62 conversion and
   its row. The identified quantity is the distance at which a cell fires 1 Hz and 5 Hz.
5. **The reset is the kernel's, at the bifurcation.** A spike holds the bifurcation at its rest
   for the refractory period. The tuft, the axon and the soma each relax toward it through
   its own arm. Upcrossings of the unreset SIZ voltage give the no-discharge bound.
6. **Hard and soft generators read the same conductances.** The hard generator is a threshold
   at the SIZ. The soft generator is the exponential term at the SIZ. Its sharpness takes
   three values: a declared 2 mV, unsourced for the fly and carrying no resting current, and
   step 3's two rest-shift pins. The term's unit is `pn.siz_unit`, the SIZ current that holds
   the soma 1 mV up under the cell's own tonic load, so a pin holds the shift it names. A soft
   spike is called `pn.SOFT_CUT` Delta_T past the threshold, step 3's convention. Past that
   point the runaway stands for the upstroke. The reset replaces the upstroke, and a passive
   star that integrates it charges its axon and fires again at once.
7. **The recorded SD is an arm, not a claim.** One factor scales the excitatory conductances'
   deviations from their means until the unspiking soma reads 3.4 mV under the whole-cell
   condition. Inhibition keeps its record, since scaling sparse bursts clips at zero and
   triples their mean. The leak is solved again. Step 11 owns the source of that variance.
8. **Gouwens' protocol frames the f-V.** The soma carries a 10.1 GOhm seal to 0 mV and a
   holding current. The read is the mean somatic potential over the sweep in his corrected
   frame. The holds step 5 pA, about 2 mV at the soma under his 5 mV columns. The table
   interpolates the model's rate at his six columns and prints the SIZ's mean beside the
   soma's. The fit searches the distances coarse to fine.
9. **The clamp rows take Kazama's hold.** The cable's clamp starts from the steady profile of a
   -65 mV uncorrected hold. The record states what the uEPSC and uEPSP pair identifies: the
   reversal's sensitivity against the spread of the recorded ratio. That ratio, the clamp's
   peak times the somatic resistance per mV of uEPSP, carries no cell size, so it replaces
   step 3's point-equivalent resistance row and `point_resistance`. Nothing enters `lif`.
10. `FV_PIN_MV` has no reader and goes. `reduced_run`'s frozen-neighbour update goes. So does
    `replay`: the kernel's own spike record gives the point column, and a test keeps the
    replay as the oracle for the probe's conductance convention.
11. **Two modules.** `pn.py` holds the instrument: the cable, its march, the frame rows, the
    reduction, its solver, and `print_check`, which reads the reduction against the cable on a
    probe's record and through a reset that holds both bifurcations. `siz.py` holds the
    experiment on the probe: the generators, Gouwens' protocol, and the verdict.

## Declared before the runs

The roadmap's branches, in operational form:

- **Branch 1, adopt the reduction.** Under the SD-matched arm with no seal and no hold, the
  hard generator at 17.8 mV fires the DM1 PNs at 1 to 5 Hz.
- **Branch 2, the spike generator is the open item.** Branch 1 fails. The hard generator runs
  Gouwens' protocol on the SD-matched input. SEM-weighted least squares fits its one
  threshold distance to the six columns. Every column lands within 2 SEM and the cell fires at
  -65 mV.
- **Branch 3, neither.** An active mechanism enters only with parameter identification. The
  soft arms take the same read. The record names the observable that would identify one.

The f-V columns were development data in step 3 and remain development data.

## Predictions

These stand as written before any run. "The hub" is the three-compartment reduction's middle
compartment, which decision 2 replaced with the SIZ read.

1. The refit returns the capacitances toward `g tau_m`. The tuft lands near 16 pF and the hub
   at tens of pF, where the broken update fitted 0.40. The somatic unitary peaks within 1 ms
   of the cable's 9.3 ms. Its half-width lands within 10% of the cable's 29.0 ms.
2. Native conductances: the hub's SD equals the soma's within 20%, at 1.5 to 2.5 mV. Every
   probed cell fires 0.00 Hz at 17.8 mV. The 1 to 5 Hz band needs 4 to 6 mV.
3. SD-matched: 0.00 Hz at 17.8 mV, which is 5 SD away. The band needs 7 to 9 mV, outside the
   declared 9.8 to 25.8 mV. Branch 1 fails.
4. The seal depolarizes the model's soma by 2 to 4 mV against the recorded 10.0 mV.
5. The hard generator fails the f-V's shape at every distance. A threshold unit's rate climbs
   steeply near its threshold, and the recording climbs 1 Hz/mV with 6.8 Hz at -65 mV. The
   2 mV soft arm fails with it. The rest-shift pins flatten the slope and widen the uEPSP,
   which the passive cable already reads at 29.0 ms against the recorded 26. Branch 3.
6. A 40 mV, 1 ms spike clamped at the SIZ reaches the cable's soma inside Fig 1B's 5 to 15 mV.

## Success criteria

1. `tests/test_pn.py` holds six checks. The solver matches `scipy.integrate.solve_ivp` to
   1e-6 mV, with the bifurcation kept as a fourth node. The linear march is sub-step
   invariant to 1e-10. The Hines march matches the sparse solve to 1e-9 in voltage and in
   clamp current, free, clamped at the soma, and clamped at a synaptic site off the root. The
   reduction's slowest decay equals `R_M C_M` to 1e-9. The DC reads at the soma, the
   bifurcation and the SIZ hold exactly. A soft spike is called `SOFT_CUT` Delta_T past its
   threshold. `tests/test_siz.py` checks the probe's conductance convention, that a pin holds
   the soma up by the shift it names under load, the SD-matched scale, and the distance read.
2. `python -m learn2fly.olfaction.pn` prints the cable's reads, the frame rows at Kazama's hold with the
   reversal's sensitivity, the cable's dt table, and the reduction beside the cable's unitary.
   `python -m learn2fly.olfaction.siz` prints these blocks in order:
   - one uEPSP from a quiet rest under each generator,
   - the reduction against the cable on a held-out second of probe conductance over 512
     branches, and on the recovery from a 2.2 ms reset,
   - per probed cell under both preparations, the somatic SD, the SIZ SD, each generator's
     rate, and the 1 Hz and 5 Hz distances,
   - the SD-matched arm,
   - the f-V table with the fitted distance,
   - the SIZ read moved down the axon's arm, outside the declared criteria,
   - a sub-step table for every generator, agreeing within 1% between 4 and 8 sub-steps,
   - the branch verdict.
3. `ruff check .` is clean, the whole suite passes, and
   `python -m learn2fly.core.model_identity --bundle siz-step10` writes the manifest.
4. `research/olfaction/pn-measurement.md` holds every table beside its prediction's outcome.
   These documents point to it: pn-mechanisms, the olfaction index, status, the roadmap,
   verification, architecture, benchmarks, the asset catalogue, and TRAPS.
