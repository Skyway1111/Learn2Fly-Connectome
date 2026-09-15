# Gain and feedback experiments, step 8

Reference to the named historical models. Simulation outputs remain as run.
[Interpretation and unresolved tests](methods-and-candidates.md).

## Protocol and historical model

Probes run 2026-09-13 after step 8's red verdict, on the full graph through `parallel.run_many`
(GPU, f32), seed 0. Shiu's constants unless a column says otherwise, and no depression outside
the ORN table unless stated. Three trials per candidate, each after the 1 s baseline under
`SPONTANEOUS`: rest (500 ms), sugar (LB3a-d at 100 Hz, 200 to 800 ms) and quiet (sugar 200 to
700 ms, 2,000 ms). "CENS" is a run past a cap, a mean rate above about 8 Hz over the brain.
Rates are Hz per neuron over the unforced population. The fly's rest is PN 1 to 5, LN 2 to 5,
KC 0.1. The probe scripts were throwaway. Every setting needed to repeat a row is in the row.

## The resistance rule's anchor is the GF, the lowest cell in the set

`lif.R_IN`, the 13 recorded families against their median MaleCNS input count. The product
R x N is the near-invariant, not R:

| family | R MOhm | N_syn | R x N, 10^3 GOhm.syn |
|---|---|---|---|
| GF | 75 | 18,368 | 1.4 |
| T4 | 5,280 | 246 | 1.3 |
| LN | 2,000 | 1,050 | 2.1 |
| DNp03 | 281 | 9,382 | 2.6 |
| HS | 205 | 18,242 | 3.7 |
| KC a/b | 10,900 | 416 | 4.5 |
| MBON-a3 | 926 | 6,028 | 5.6 |
| P-EN1 | 2,520 | 2,254 | 5.7 |
| KC g | 9,400 | 618 | 5.8 |
| P-EN2 | 3,300 | 1,828 | 6.0 |
| KC a'/b' | 11,500 | 551 | 6.3 |
| PN DM1 | 598 | 12,876 | 7.7 |
| E-PG | 2,300 | 4,350 | 10.0 |

R x N median 5.6, geometric mean 4.1, range 1.3 to 10, all in 10^3 GOhm.syn. The rule `R = A / N` at exponent 1 anchored
at the median puts 9 of 13 families within 2x and 11 within 3x, RMS log10 error 0.30. The rule
as simulated, 75 MOhm at the GF with exponent 0.93, puts 2 of 13 within 2x, RMS 0.65. The GF
is the lowest R x N cell in the set, and the anchor carries its 4x down to every family. T4 is
the other 4x outlier, on the same side. So the "fourfold to tenfold under-read of small cells"
is the anchor, and the rule with its intercept freed, the 8c log-log fit's 3.55 x 75 = 266
MOhm at 16,000 synapses, was retained as a candidate prior. Under that normalization, at that anchor the median neuron (350
input synapses) sits at 16 GOhm and 85% of neurons above 5 GOhm, so the brain is 3.5x more
excitable everywhere and needs its inhibition and thresholds scaled with it.

## The antennal lobe ignites first, within 50 ms

Rest trial, unforced spikes per 50 ms bin during the baseline, Shiu's constants (7 mV to
threshold), GF anchor:

| gain | first 50 ms | steady baseline | first 2,000 unforced spikers |
|---|---|---|---|
| 0.03 | 43 | 50 to 90, rising to 500 by 400 ms into the trial | ALPN, vnc_intrinsic, ascending |
| 0.05 | 1,693 | 37,000 to 40,000, then 115,000 once the trial starts, censored at 449 ms | cb_intrinsic 1,951: ALPN 627, ALLN 168, lateral horn types; in_synapses median 570, none under 50 |
| 0.07 | 24,711 | 330,000, censored at -653 ms | ALPN 556, ALLN 195 |
| 0.10 | 100,968 | 580,000, censored at -793 ms | ALPN 534, ALLN 181 |

The antennal lobe ignites first, within 50 ms of the run's start, at PN rates above 100 Hz
(3,905 PN spikes per 50 ms over 686 cells at gain 0.05). The lateral horn follows, then the
central complex and everything else. The first spikers are ordinary cells with hundreds of
inputs, not the 7,097 poorly connected fragments under 50 synapses, which are mostly sensory
and carry 819,000 output synapses between them.

The historical calculation used a DM6 resistance of 442 MOhm and 27 contacts per ORN at 0.005 nS,
giving a 0.7 mV unitary EPSP. Forty ORNs at 10.7 Hz through a 20 ms membrane produced
about 6 mV mean depolarization and 2 mV fluctuation against Shiu's 7 mV threshold distance.
Recorded PN unitary EPSPs are about 6 mV and spontaneous rates 1 to 5 Hz.
Gouwens' approximate rest -58 mV and assumed SIZ threshold near -40 imply a distance about 18 mV;
that threshold is not a measured somatic quantity.
Turner 2008 measures KC threshold 21.5 +- 5.6 mV above a -58 mV rest, n 17.
Nagel 2015's 5 ms model membrane is a fitted prior; ORN synapses are depressed at rest.
These distinguish input and cell assumptions but do not alone identify the cause of ignition.

## Threshold and feedback sweeps

Rest and sugar trials. "quiet" means the unforced network under 0.1 Hz with PN and LN at or
under the fly's rates. "AL" means the antennal lobe alone above 10 Hz. "ignited" means the
brain above 1 Hz or 15% active but under the cap.

| change, on top of Shiu's constants | gain 0.1 | 0.3 | 0.5 | 1.0 |
|---|---|---|---|---|
| none (7 mV to threshold) | CENS | CENS | | CENS |
| E_I -80 mV | CENS after the baseline, 16% active | CENS | | CENS |
| APL out-weights x30 | CENS | CENS | | CENS |
| KC-to-KC edges removed | CENS | CENS | | CENS |
| E_I -80 and APL x30 | CENS after the baseline | CENS | | CENS |
| median anchor | CENS | CENS | | CENS |
| 15 mV to threshold | AL (PN 66, LN 98) | CENS | | CENS |
| 20 mV to threshold | quiet (PN 0.2, LN 0.5; relays 90 Hz under sugar, MN9 0) | CENS (CX 33 Hz) | | CENS |
| 25 mV | quiet (relays 63, MN9 0) | AL (PN 47, LN 166) | | CENS |
| 30 mV | quiet (relays 42, MN9 0) | AL, LNs at 137 Hz | | CENS, 20% active |
| rest -60, threshold -40, E_I -70 | quiet (PN 0.4; relays 106, MN9 0) | CENS | | CENS |
| 20 mV, PN tau_m 5 ms | quiet (PN 0.7, LN 0.7; relays 90, MN9 0) | CENS (PN 48, LN 57, CX 16) | CENS | CENS |
| 20 mV, PN tau 5, median anchor | CENS | CENS | CENS | CENS |
| 20 mV, PN tau 5, depression 0.2 / 500 ms on every synapse | dead (relays 0.3) | AL (PN 11, LN 16; MN9 0.9, relays 11) | ignited (PN 33, LN 63, 20% active; MN9 3.6; no return) | CENS |
| 20 mV, PN tau 5, median anchor, depression 0.2 / 500 | AL (PN 23, LN 47; **MN9 7.3**, relays 23; 17% active under sugar; 1.4 Hz after) | CENS | CENS | CENS |
| same, depression 0.5 / 300 | AL (PN 14, LN 20; MN9 2.7; 0.25 Hz after) | CENS | CENS | CENS |
| same, depression 0.5 / 1,000 | AL (PN 11, LN 14; MN9 0) | CENS, 55% active | CENS | CENS |

Effects under this model.

- **These three individual interventions did not rescue ignition.** E_I at -80
  (3.5x the driving force at rest), APL at 30x and the KC-to-KC edges removed each leave the
  brain past its cap at gain 0.1, because the antennal lobe ignites before any of them acts.
- **The threshold distance shifts ignition in this sweep.** 7 to 20 mV moves it from 0.05 to
  between 0.1 and 0.3, and 30 mV to between 0.3 and 1.0. At 20 mV and gain 0.1 the rates are
  below the recorded ranges (PN 0.2 to 0.7 Hz, LN 0.5 to 0.7) and the sugar relays fire at 90 Hz. MN9 is
  silent. No single distance opens a window with MN9 in it: the antennal lobe saturates at
  3x the gain that rests it, and MN9 needs more than that.
- **Pinned family thresholds fight a global distance.** At 30 mV the LNs, pinned at -39 (13
  mV from the model's -52 rest), become the most excitable cells in the brain and run at
  137 Hz. The tables sit in different reference frames. Inada held KCs at -60, Wilson and
  Laurent's LNs rest near -55, and the model rests everything at -52. That requires a
  coherent operating point, and it is a per-family read for 13 families of 8,000.
- **Global depression fired MN9 under the cap in this tested set.**
  Depression on every synapse at Nagel-like values, the mechanism that holds the step-8 fit's
  class under its cap and that 7c found removes both stability failures, gives the
  median-anchored brain at gain 0.1 an MN9 at 7.3 Hz under sugar, with the antennal lobe at
  5x the fly's rest rate and a network that does not quite return. It is a crude stand-in on
  the presynaptic side only, and it starves the forced 100 Hz drive (7c). The fly's feedback
  sits on the postsynaptic side too.

## Additional source constraints

Read on 2026-09-13 from the primary papers in primary-source checks. Every number below
was fetched, none recalled.

- **KC-to-KC synapses are net inhibitory.** Manoim 2022 Curr Biol (PMC9613607): each KC
  contacts 109 to 190 other KCs, over 80% of a KC's local axonal input is KC-derived, KC
  axons are devoid of nicotinic receptors, and optogenetic activation of some gamma KCs
  decreases the odour responses of the others through mAChR-B. On this graph KCs get 63% of
  their excitatory input synapses from KCs, signed by `consensus_nt` acetylcholine. Fast excitation on those axonal contacts is unsupported; the anatomical transmitter label alone does not determine the receptor effect.
- **The invariant Kazama and Wilson 2008 measured is the postsynaptic millivolt.** Unitary
  ORN to PN EPSP 6.19 +- 0.45 mV, flat across glomeruli (p > 0.43), while the unitary EPSC
  varies strongly (29 +- 2.6 pA, p < 1e-6) and tracks glomerular volume. Lowering R_in with
  Kir2.1 raises the EPSC. These observations support compensation between synaptic efficacy and input resistance. They do not identify an online homeostatic update, target or timescale. Abdelrahman, Vasilaki and
  Lin 2021 PNAS is the published connectome-scale version for the mushroom body: every KC
  equalised to one mean activity A0 +- 6% by scaling excitation, inhibition or threshold, and
  the hemibrain shows the anatomical signature (PN input count anti-correlated with synapses
  per connection, PN synapses correlated with APL synapses). Apostolopoulou and Lin 2020 show
  KCs compensating in vivo for four days of APL over-activation. Baines 2001 and Mee 2004:
  blocking transmission raises Na and K currents in motor neurons over hours, sensed through
  calcium, not spike count. The literature comparison at this stage did not identify a fly connectome model using this homeostatic gain rule. flyvis
  trains 734 per-type parameters, Shiu has one, BrainTrace fits per-synapse weights by
  gradient.
- **The KC operating point.** Turner 2008: R_in about 10 GOhm, rest -58 mV, threshold 21.5
  +- 5.6 mV above rest, 0.1 +- 0.4 Hz spontaneous. Inada 2017: R_in not different across the
  three classes (p 0.30, n 24, 19, 33), so the three `R_IN` entries are one number.
- **APL.** Chen 2026 Curr Biol (PMC13075853), the first whole-cell recording: R_in about 120
  MOhm, non-spiking. The rule gives 12. Amin 2020: length constant 50 um. Inada Fig 4B: the
  hyperpolarisation after a KC's spikes decays over 2 to 3 s.
- **GABA-B.** Wilson and Laurent 2005: in PNs picrotoxin blocks 46 +- 5% of the GABA
  hyperpolarisation and CGP54626 97% of the remainder, measured in a 1.5 to 2.5 s analysis window. In LNs picrotoxin
  blocks 98%. No fly GABA-B reversal has been measured. E_K is -97 mV by calculation (Gouwens
  and Wilson).
- **Rest rates for targets.** PN 4.6 +- 4.2 (Turner 2008), LN 2.3 to 4.6, KC 0.1, ring
  neurons R1 4.5 and R3a 5.2 (Okubo 2020), MBON-a3 12 ex vivo (Hafez 2023), WL-L 31 (Okubo),
  DNp07 and DNp10 silent (Ache 2019 Nat Neurosci). DANs, E-PG, GF, LC4 and LPLC2 have no
  published rate.

## Interpretation and candidate tests

The sweep found a stability-responsiveness tradeoff under the specified gain, membrane and route assumptions.
It did not prove that this model class lacks a stable responsive state.
Conductance saturation, inhibition, reset, refractoriness and depression already provide feedback.
Input normalization does not make every recurrent circuit's effective loop gain identical.
The proposed extensions were per-family operating points, slow inhibition, adaptation,
and an outer-loop homeostatic rule with a perturbation-recovery test.
Subsequent route and instrument corrections changed the observed operating regimes.
[Controller results](feedback-controller.md) and [route experiments](route-experiments.md)
record those tests, including their failures and the absence of a regulated fixed point.

