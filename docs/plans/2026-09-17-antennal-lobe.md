# Step 12: the joint antennal-lobe circuit

Steps 10 and 11 left the lobe with a silent PN, a tonic drive five to eight times Gouwens'
scale in DM1, and no synapse form above 20 Hz. Every earlier lobe experiment solved the PN's
leak under its ORN drive. The resting voltage was therefore an input, and the drive's excess
sat in a leak of -81 to -117 mV. This step pins the leak where Gouwens recorded it, makes the
resting voltage an output, and reads the inhibitory configurations against every resting row.

## Established before the plan

- The cheapest check ran first: two seeds by 3 s on the lobe alone at the network gain, the PN
  leak at the no-input rest of -52 mV, the ORN route re-pinned there at 0.1023. DM1's mean
  voltage reads -33.8, -31.7, -38.0 and -41.9 mV under GABA-A alone, with postsynaptic GABA-B,
  with presynaptic GABA-B and with all three, against the recorded -44.8. The other four
  recorded glomeruli sit at -39.3 to -52.4. The PN median is 0 Hz in every arm. The LN mean is
  4.7, 1.4, 3.5 and 1.3 Hz. The presynaptic factor on the probed terminals is 0.09 to 0.30,
  where `PRE_HALF` names 0.5 at the LN rest rate. These numbers are development data, and the
  predictions below were written after them.
- `python -m learn2fly.olfaction.operating --pins` matches at `8f1c870`, rules `38c6320a9edfc7b7`.
- No PN GABA-A decay is sourced. Wilson and Laurent 2005's iontophoresis is slower than the
  cleft. Nagel 2015 smooths LN rates with a 25 ms alpha function. A search found no unitary
  LN-to-PN IPSC. `TAU_S[ALPN]` 9.3 ms is Nagel's nicotinic constant, and it sets `gi` as well.
- Yaksi and Wilson 2010 Fig 4C, read by eye on the PMC figure, n 37 pairs: the eLN-to-PN
  coupling coefficient is 0.0088 for depolarisation and 0.0026 for hyperpolarisation. Both are
  somatic, and the authors call both underestimates. The graph puts 55 and 64 cholinergic
  ALLNs on the two DM1 PNs.
- Kazama Fig 9B is four averaged current traces, 20 to 200 Hz, with a 2 pA by 100 ms bar, on
  the 1,920 px figure. Gouwens Fig 1C is three 2.5 s voltage traces at 0, -20 and -40 pA on a
  640 px figure.

## Decisions

1. **The PN's leak is a constraint.** `lobe.constrained` sets the ALPN row to leak -52 mV,
   `operating.NO_INPUT_REST_MV`, with the threshold at -27 and the reset at the recorded rest,
   -44.8. It takes ALPN out of `lif.IN_VIVO` and re-derives `ORN_PN_GAIN` at that leak, since
   Kazama recorded the uEPSP with the antennae removed. The resting voltage, the tonic
   depolarisation and the leak check become one output row. LNs keep the solved leak, since no
   LN rest without input is recorded. Gouwens' spread, -47 and -57, runs as two sensitivity arms.
2. **Four configurations, nothing fitted.** GABA-A alone, with postsynaptic GABA-B, with
   presynaptic GABA-B, and all three, at the pinned `GABA_B_ROUTES` and `PRE_HALF`, on the
   lobe alone at the network gain, six seeds by 3 s.
3. **Fast excitation and inhibition get separate decays.** `lif.TAU_I` names the GABA-A decay
   per postsynaptic family and defaults to the cell's `TAU_S` value, so every existing run is
   bit identical. It is one rule field, `agi`, on both kernels and the Brian2 oracle. With no
   source, the PN's GABA-A decay is a bracket: 5 ms, `Params.tau_s` and the value before step
   2, then 9.3 and 20 ms, at matched charge per event. The sugar-return control is the same
   split on the whole brain.
4. **DM1's mean is read against the presynaptic route first.** Per recorded glomerulus, the
   closed form gives the release factor the pinned leak needs for -44.8 mV. The probes' `gb`
   gives the factor the route delivers on every cognate terminal.
5. **Rows and bars.**

   | Row | Bar | Source |
   |---|---|---|
   | DM1 resting voltage, mV | -44.8 +- 3.0 | Gouwens, n 12, 2 SEM |
   | Cholinergic PN rate, median, Hz | 1 to 5 | Kazama 2009 |
   | LN rate, mean, Hz | 2.3 to 4.6 | Wilson and Laurent 2005, Nagel and Wilson 2016 |
   | DM1 somatic SD, mV | 3.4 +- 25%, the bar an assumption on one trace | Gouwens Fig 7A |
   | Transform | r above 0.8, RMS under 87 Hz, the last 100 ms over the peak printed | Bhandawat 2007, opened data |
   | Lateral inhibition, sign | VM2's PN peak under its own ORNs at 50 Hz falls when every other ORN type fires at 50 Hz with them | Olsen and Wilson 2008's text |
   | Weak sugar, post-sugar return | the gate's bars, six seeds, no nulls | `reflexes.CHECKS` |

   The reserved Olsen magnitudes, Olsen and Wilson 2008 Fig 1d and Olsen 2010 Fig 3H, stay
   undigitized unless branch 1 holds.
6. **Electrical coupling is bounded before it is built.** The endpoints are the graph's
   cholinergic ALLN to PN pairs. The conductance is Fig 4C's coefficient over the PN's somatic
   resistance per connected pair, uniform and contact-weighted. A linear steady-state solve on
   the probed voltages gives the coupling's shift of each PN's rest and its lateral excitation
   under an odour. A kernel route enters only if the bound moves a row past its bar.
7. **The high-rate synapse is fitted on traces, not peaks.** `build_kazama.py` reads Fig 9B's
   four traces by colour. Two forms let the peak and the charge separate. In F1 the fast
   component's receptors desensitize per release and recover over `tau_d`, and the slow
   component keeps `lif`'s resource. F2 is F1 with the slow component saturating at a ceiling.
   Development: the 20 and 100 Hz traces. Held out: the 50 and 200 Hz traces, Fig 8F's 50 Hz
   amplitudes, Fig 9C and 9D, Nagel's curare remainders. Step 11's bars apply.
8. **The generator rows.** Fig 8C's step goes through `siz.py` per generator. The current is
   solved to 104.3 Hz with the antennae removed. The reads are the latency over the first
   three intervals against 2.08 +- 0.04 and the last-over-first rate against 1.23. Fig 1C is
   digitized for the mean voltage, the SD and the spike count per hold.
9. **Persistent sodium enters only if identified.** It is a Boltzmann conductance at the SIZ
   with `g`, `v_half` and `k`, fitted on the TTX-sensitive 3.5 mV rest shift and Fig 1C's three
   mean voltages under his seal and the model's tonic load. Identified means each constant's
   profile interval at chi-square plus one spans under a factor of two. Held out: the six f-V
   columns, the uEPSP half-width, Fig 8C's two ratios, the cell-attached rate. Unidentified,
   it stays out and the record names the datum that would fix it.
10. **Modules.** `lobe.py` holds decisions 1, 2, 4, 5 and 6 and the verdict. `synapse.py` takes
    the trace forms, `siz.py` the step and the sodium rows, `build_kazama.py` the two panels.
11. **`lif` moves only by decision 3,** with `python -m pytest tests`, `python -m learn2fly.olfaction.operating
    --pins` and `python -m learn2fly.validation.reflexes` beside it, bit identical at the default. No configuration
    is frozen into `lif` unless branch 1 holds.

## Declared before the runs

- **Branch 1, freeze.** One configuration holds the resting voltage, both rates, the SD, the
  transform and the lateral sign together. It is frozen and the Olsen condition opens.
- **Branch 2, a bounded failure.** One configuration holds every row but one.
- **Branch 3, re-evaluate.** No configuration holds all but one. The record states what the
  leak and the ORN drive would have to be, per glomerulus, before another route enters.

## Predictions

1. Branch 3. "All three" comes nearest on DM1's voltage, inside 3 mV of the bar's edge. Every
   arm fails the PN rate at a median of 0 Hz, since -45 mV with 2.5 mV of SD sits 18 mV under
   the point threshold. That is step 10's open generator and not an inhibitory failure.
2. The presynaptic route over-delivers. Its factor is under 0.2 on DM1's terminals where the
   pinned leak needs 0.3 to 0.5, and it pulls DM4 and VM2 below their rest.
3. The SD row fails low under every arm, 2 to 3 mV in DM1, and falls further under
   presynaptic inhibition.
4. The GABA-A decay moves the LN rate by under 30% across 5 to 20 ms at matched charge and
   moves no verdict. On the whole brain the post-sugar return follows `ge`'s decay, not `gi`'s.
5. The transform under the pinned leak rises to r above 0.7 with RMS still over 87 Hz, and
   the presynaptic arm flattens the high-rate end.
6. Coupling shifts DM1's rest by -1 to -3 mV, since the eLNs rest below the PN, and carries 2
   to 8 mV of lateral excitation under an odour.
7. F1 holds the 50 Hz amplitudes and misses the 200 Hz charge high. F2 holds both charge
   panels. `tau_d` lands between 50 and 300 ms.
8. Every generator reads Fig 8C's latency ratio under 1.3 against 2.08, and none accelerates.
9. Persistent sodium is not identified: three voltages and one shift leave `v_half` and `k`
   trading along a ridge.

## Success criteria

1. `python -m pytest tests` passes with `agi` in both kernels, f64 parity kept, and
   `python -m learn2fly.validation.reflexes` reproduces its prior table at the default.
2. `python -m learn2fly.build.build_kazama` gates Fig 9B on its own figure: the four traces' charges in 100
   and 500 ms over the 100 Hz trace's fall inside Fig 9C and 9D's bars at 20, 50 and 200 Hz.
3. `python -m learn2fly.olfaction.lobe` prints each configuration's rows, the needed and delivered factors, the
   coupling bound, the kinetics bracket and the verdict. `python -m learn2fly.olfaction.synapse --traces` and
   `python -m learn2fly.olfaction.siz --step --sodium` print theirs. Logs under `data/`, bundle `lobe-step12`.
4. `research/olfaction/antennal-lobe.md` holds every table beside its prediction. The index,
   status, roadmap, verification, architecture, asset catalogue and TRAPS point to it.
