# PN cable and spike-initiation experiments, current step 3

Step-3 simulation outputs remain as run. Threshold and numerical interpretations are corrected below.
Both mechanisms remain outside the network kernel; these runs do not identify the cause of PN silence.
[Step 10](pn-measurement.md) reran B on a converged reduction with the threshold at the SIZ.
The fitted reduction and `reduced_run` behind the numbers below are at revision `b3e955c`.

## Step 3: what fires the PN

One baseline re-pinned on Kazama's prep,
two mechanisms against it, each on the rows it can move, the verdict allowed to be neither.
Runs: `python -m learn2fly.olfaction.operating --pins`, `python -m learn2fly.build.build_kazama`, `python -m learn2fly.olfaction.kazama`
(`data/kazama-step3.log`), `python -m learn2fly.olfaction.operating` (`data/operating-step3.log`), `python
operating.py --transform fast --transform all --fraction 0.5 --seeds 3`
(`data/operating-step3-transform.log`), `python -m learn2fly.validation.reflexes` (`data/reflexes-step3.log`),
`python -m learn2fly.olfaction.pn` (`data/pn-step3.log`), `python -m learn2fly.validation.physiology` (`data/physiology-step3.log`).

**The instruments.** `build_kazama.py` digitizes two more panels. Kazama Fig 8F's three
curves (the uEPSC during a 15, 20 and 50 Hz test train after 7 Hz for 4 s, per pulse over
the first) are hollow markers read as holes in the ink, a closing mending the outlines the
curves cross, the whisker past the outline the SEM. Gouwens Fig 7C's twelve f-V curves are
read where they cross a potential, six columns from -65 to -40 mV; the rest points overlap
into one cluster and stay the text's -57.8 +- 1.5. Gouwens' NEURON model (ModelDB 118662) is
rebuilt in numpy by `pn.py`: 3,693 segments at the model's own nseg, cell 3's constants on
morphology 2, 8,237 um2 against Table 2's 8,308, the soma 32 with its neurite 526, the tuft
2,058 (1,023 branches), the axon 5,621.

**The predictions, in the plan and this section's working before the runs.**

- The re-pinned depression moves the amplitude row to about 12 pA and DM4's tonic toward
  12 mV, lowers the SD toward 2.4, leaves the PN at 0 Hz (finding 11).
- A: an exponential term with `v_T` the assumed threshold has its unstable point above
  `v_T` for any `Delta_T`; pinned on the rest shift it is shallow and the separatrix lands
  near 30 mV above rest. The rate row does not move.
- B: a somatic clamp collects a fast dendritic transient less completely than its charge, so
  the cable widens the somatic clamp's charge over peak from the point's 11.3 ms toward the
  recorded 18.8 and makes the point-equivalent resistance exceed the somatic one. The
  expectation for the SIZ was a larger event than the soma's; the cable's first read put the
  two equal, and every later read kept them so. Under the historical somatic-threshold interpretation, the distance arriving at
  the SIZ at 0.62, the distance is 11 mV; at the recorded 3.4 mV SD that is under 0.1 Hz,
  at the model's SD 0.

**The baseline.** The fast resource's (release, tau_rec) by least squares on DM4's evoked
uEPSC at 4 Hz over the rested one (0.261 +- 0.068) and Fig 8F's nine 20 Hz points, each at
its whisker with a 0.04 floor: 0.2243 per spike recovering over 3,507 ms
(`lif.ORN_SYNAPSE["K"]`). DM4 at 4 Hz rests at 0.248; the train reads 0.86 0.74 0.66 0.59
0.55 0.51 0.48 0.46 0.44 against 0.86 0.78 0.70 0.47 0.52 0.45 0.46 0.42 0.36, the pipeline's
own tenth 0.47. The steady-state ratio for the tested single-resource model is bounded by the interval ratio between the
conditioning and the test train, 50 over 143 ms, and Kazama's tenth sits at that floor; a
fit on the tenth alone ran to release 1 with a flat train, so the curve is the observable.
The checks not fitted: the 7 Hz steady state 0.16 where the text says about 0.6 and Fig 8D's
trace about 0.4, the 15 Hz eighth 0.58 against 0.66, the release 0.22 against Fig 5C's 0.79.
Under the deeper resting depression the solved leaks rise, so the same 6.19 mV needs more
conductance: `ORN_PN_GAIN` 0.07844, 1.388 times the network gain (was 1.195). The GABA-B
pins hold.

The table at the baseline (`data/kazama-step3.log`), against step 2's:

| row | recorded | step 2 | step 3 |
|---|---|---|---|
| detected event rate, events/s | 43 (14 to 71) | 82 | 72 |
| detected event amplitude, pA | 10.6 +- 1.2 (8.2 to 13.0) | 15.9 | 9.9, inside |
| rested uEPSC DM6, VM2, DL5, DM4, pA | 13.0, 12.8, 36.9, 41.0 | 12.3, 17.6, 35.6, 34.2 | 14.3, 20.4, 41.3, 39.8, three of four |
| uEPSC charge, VM2, of the trace's | 299 | 0.66 | 0.77 |
| tonic, DM1 and DM4, mV | 7.2 to 9.0 | 52.7, 16.5 | 36.0, 11.6 |
| leak, DM1, mV | -57 to -47 | -97.5 | -80.8 |
| voltage SD, DM4 under the prep, mV | 3.4 (DM1, intact) | 3.43 | 2.34 |
| PN rate, Hz | 1 to 5 | 0.00 | 0.00 |
| LN rate, Hz | 2.3 to 4.6 | 0.28 | 0.30 |

The lobe at the default rates: the cholinergic PNs 0.60 Hz mean, median 0, the LNs 2.18 under
the fast route at the network gain; DM1's leak -95.3 mV under 50.5 mV of resting drive, check
1 outside. The transform r 0.52, RMS 118 under fast (0.48 and 127 under all; step 2's 0.58
and 107), check 4 fails. The gate 13 of 17 on six seeds: the weak sugar dose, the odour PN
peaks, and the return after sugar with MN9 at 22 to 38 Hz on seeds 0, 1, 4 and 5 and the
unforced network above rest on seed 0 alone (step 2: seeds 0, 1 and 4). `physiology.py` at
this model (`data/physiology-step3.log`, 386 s): held-out 0.516 (15a's 0.551), the GF R2
0.52, the LC4 decay 10 ms against the recorded 9, propagation 0.723 (0.699) with Spearman
0.529 (0.475), IS-P misses 3, picrotoxin censored on every seed, E-PG and P-EN2 quiet.

**DM1 voltage-SD comparison.** Gouwens' 3.4 mV is a DM1 whole-cell read with the antennae intact. The model's DM1 cognate inputs contribute about 2,000 arrivals/s; Kazama's DM4 model receives 128. Step 2 compared across preparations, and the DM1 comparison still differs in whole-cell versus estimated cell-attached voltage. `pn.py` runs the lobe under the default rates with the recorded
glomeruli's PNs probed, three seeds by three seconds, and reads DM1 there.

**A, the exponential term** (`pn.print_exponential`, the probe in `pn.probe_reads`). With
`v_T` 17.8 mV above rest, the TTX-sensitive rest shift 3.5 mV pins `Delta_T` at 13.3 mV and
the separatrix 30.1 mV above rest; the whole 10 mV pins 22.3 and 31.9. The term's slope at
rest leaves the effective leak at 0.74 and 0.55 of the passive one, so the cell is slower and
not nearer threshold. Integrated offline from the kernel's probe, where the point neuron's
replay reproduces the recorded voltage to 4e-5 mV, the term fires 0.00 Hz on every probed
cell under both preparations, 0.1 to 0.2 on two cells at the 10 mV pin where one excursion
ran away. A does not touch the rate row.

**B, the cable.** Against Gouwens' own figures: the somatic input resistance 482 MOhm
(recorded 598 +- 69), a somatic step reaching the bifurcation at 0.64, the SIZ at 0.62, the
tuft at 0.61, the far axon at 0.41 (Fig 4A's cell 3), a SIZ step reaching the soma at 0.94.
The unitary on 25 tuft branches at the family's 9.3 ms decay, solved to 6.19 mV at the soma
under the local driving force (1.29 nS, 7.9 mV at a site, 7.4 over the tuft), then the frame
rows:

| row | recorded | point | cable at 9.3 ms | cable at 5 ms |
|---|---|---|---|---|
| somatic uEPSP half-width, ms | 26 | 38 | 29.0 | 19.8 |
| somatic clamp charge over peak, ms | 18.8 | 11.3 | 22.8 | 15.6 |
| point-equivalent R over the somatic R_in | 2.07 to 2.56 | 1 by construction | 2.78 | 3.9 |
| clamp peak per mV of uEPSP, pA/mV | 2.4 to 5.9 | | 3.4 | |
| mEPSC at the soma, pA | 1.71; quantal 1.05 | | 0.92 | 1.01 |
| the SIZ's uEPSP over the soma's, and its SD | | 1 | 1.00, 1.01 | 1.00, 1.01 |
| historical threshold conversion, mV above rest | 17.8 | 17.8 | 11.0 | 11.0 |

With the somatic EPSP scale calibrated and no new intrinsic cable constant fitted: the three rows a point neuron cannot explain move most of the way to the
recording with Gouwens' constants and Nagel's decay. The two shape rows motivate testing a local decay between 5 and 9.3 ms. The tuft is isopotential with the bifurcation for distributed
input (a hub step reaches the tuft at 0.996, the coupling 241 nS), so the SIZ sees the soma's
EPSP and B's whole effect on the rate row is the threshold read. The reduction, a tuft, a hub
with the SIZ and the axon's load, and a soma with its neurite, takes its conductances from the
four DC reads exactly and its two capacitances from the unitary's somatic and hub waveforms:
tuft 0.99 nS and 14.5 pF through 241 nS, hub 1.87 nS and 0.40 pF, neurite 4.61 nS, soma
0.31 nS and 5.1 pF; its somatic unitary peaks at 11.7 ms against the cable's 9.3, half-width
27.7 against 29.0, the hub 6.65 against 6.19. On the probe, the tuft scaled by each cell's
input synapses over the DM1 lPN's and the input scaled so the reduction's somatic unitary is
the point model's (1.3 to 2.6), the leak solved for the recorded somatic rest, the threshold
11.0 mV above the hub's rest, the reset and hold at the hub:

| cell, default rates | somatic SD, mV | hub SD | point Hz | A Hz | B Hz |
|---|---|---|---|---|---|
| DM1 lPN 71, 81 | 1.45, 1.70 | 1.54, 1.95 | 0 | 0 | 0 |
| DM4 adPN 239, 263 | 1.69, 2.24 | 1.63, 2.10 | 0 | 0 | 0 |
| VM2 adPN 1563, 1882, 1903 | 3.30, 3.18, 2.97 | 2.47, 2.40, 2.27 | 0 | 0 | 0 |
| DM6 adPN, seven cells | 2.00 to 2.26 | | 0 | 0 | 0 |
| DL5 adPN 305, 14474 | 1.99, 2.10 | | 0 | 0 | 0 |

Under the prep DM1 reads 2.35 and 2.64, DM4 2.06 and 2.61, every rate 0. The SD row under the
default rates is 1.5 to 1.7 mV in DM1 against Gouwens' 3.4: at Dweck's 28.4 Hz the pinned
resource sits at 0.043, each event 0.3 mV, and 2,000 of them a second make 1.6. The
re-pinned depression, right at 4 Hz, over-depresses at 28 by a 3.5 s recovery whose steady
state falls as one over the rate, where Fig 8F's own 20 Hz train ends near 0.14 of rested.

## Somatic holding-current comparison

Gouwens Fig 7C column means are -65 mV 6.8 Hz, -60 8.9, -55 9.5, -50 18.3,
-45 22.4 and -40 30.7, about one hertz per millivolt over 25 mV.
The point neuron under DM1 somatic holding current gives 0 Hz from -60.8 to -46.9 mV
and 5.4 Hz at -42.5, after conversion to the paper's corrected axis.
The implementation's reset constrains its mean voltage during firing.
The mismatch motivates matching the soma/SIZ observation geometry and active dynamics;
it does not identify spike-generator softness or establish a recorded threshold.

## Step-3 decision

Neither mechanism was adopted. The retained baseline had the re-pinned ORN resource.
The reserved Olsen and Wilson condition remained unopened.
The primary TTX-pinned A and B probes gave 0 Hz. A at the 10 mV upper-bound pin gave 0.1 to 0.2 Hz in two cells.
A's result rejects its chosen EIF parameterization; it does not exclude active sodium mechanisms.
B's full-cable frame reads remain useful. Its reduced-model firing result is not a converged cable test.
The retained fast resource already fails the 7 Hz absolute steady-state read, in addition to high-rate constraints.
Steps 10 to 12's candidate tests include the synapse's absolute train amplitudes and recovery,
matched soma holding-current responses, and the reserved lateral-inhibition condition.

## Threshold provenance and observation frame

Gouwens and Wilson 2009 assume a threshold near -40 mV at the SIZ in their Discussion.
They do not record that threshold at the soma. `lif.FAMILIES` correctly calls it assumed.
`pn.threshold_distance` instead calls it a recorded somatic threshold, and `frame_rows` and
`probe_reads` multiply its 17.8 mV distance by 0.62, yielding 11.0 mV.
That conversion is unsupported. The 11.0 mV row above records what the old code computed.
It is neither a measured SIZ threshold nor a corrected simulation result.

Fig 7C varies somatic holding current while the SIZ is electrically distant.
The paper attributes persistent spikes during somatic hyperpolarization to that separation.
The gradual somatic f-V does not uniquely identify soft local spike initiation.
The point-cell sweep omits this geometry and seal conductance.
The image-column means merge overlapping curves; their crossing counts and SEM are not twelve independent cells.
Fitting a new mechanism to those same columns makes them development data.

The 3.5 mV TTX-sensitive shift is a DC constraint. The 10 mV whole shift is a separate upper-bound condition.
A Boltzmann persistent sodium conductance ordinarily requires maximum conductance, midpoint and slope.
A two-parameter reduction must state which quantity is fixed; f-V alone does not identify its local activation law.

## Reduction time-step check

`reduced_run` freezes neighboring voltages during each compartment's exponential update.
The fitted reduction has `g_dh` 241 nS and hub capacitance 0.40 pF, giving an axial mode about 0.001575 ms.
The fit uses `pn.DT` 0.05 ms, while the probe uses `Params.dt` 0.1 ms.
The following independent calculation uses the printed, rounded reduction, not a new network run.

| Read | Continuous equations | dt 0.001 ms | dt 0.05 ms | dt 0.1 ms |
|---|---|---|---|---|
| Slowest passive decay, ms | 6.437 | 6.515 | 12.292 | 18.861 |
| Soma peak from one 0.05 nS exponential event, mV | not run | 0.38266 | 0.28147 | 0.22050 |
| Peak time, ms | not run | 8.602 | 11.65 | 14.0 |

The passive matrix is `G`, with diagonal capacitance `C`.
Continuous decay rates are eigenvalues of `-C^-1 G`.
The implemented update has `M_ii = exp(-dt G_ii/C_i)` and
`M_ij = (1-M_ii)(-G_ij/G_ii)` for off-diagonal entries.
Its eigenvalues give the numerical decay times above.
The event uses 9.3 ms decay, 100 ms duration, no inhibition and no spike threshold.
The reduction parameters are tuft 0.99 nS, 14.5 pF; hub 1.87 nS, 0.40 pF;
neurite 4.61 nS; soma 0.31 nS, 5.1 pF; tuft-hub coupling 241 nS.
A coupled implicit solve or matrix exponential and a convergence check are prerequisites for interpreting B.
This defect does not establish that a corrected B would fire.
The check script was `C:/Users/skywa/AppData/Local/Temp/learn2fly_pn_review.py`.

## Exact reproduction identity and source

`data/pn-step3.log`: revision `0b6084e6ff0f329b49e5054b3c4e27ad88db896b+dirty`,
code `7544a84118a58577`, graph `58341e48b057d6d5`, rules `24e4731c7d3c314e`.
The cable uses `R_M` 20,800 Ohm cm2, `C_M` 0.79 uF/cm2 and `R_I` 266.1 Ohm cm.
Their product is 16.4 ms, distinct from the point family's 21.6 ms median.
`cable_0` is a 1 um by 10 um cylinder, 32 um2; the first 8 um of `cable_1` contains soma membrane.
That section tapers from 10 to 0.4 um over 64 um.
Moving its entire membrane to the reduced soma misses hub resistance by 15%.
The four DC reads constrain the reduction's conductances; its two capacitances are fitted.
The cable contains 512 terminal tuft branches among 1,024 tuft sections in the implementation.
The original report's 1,023 branch count refers to the source morphology convention.
[Gouwens and Wilson 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC2709801/),
[ModelDB 118662](https://modeldb.science/118662), and the local `modeldb/` files supply the source.

