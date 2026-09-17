# Inhibitory routes and operating-point calibration

Reference to the named historical models. Simulation outputs remain as run.
[Interpretation and unresolved tests](methods-and-candidates.md).

## Inhibition by receptor: the antennal lobe under three mechanisms

Step 9b. The question: with 9a's two data
fixes in place, which inhibition rests the antennal lobe at the recorded rates at the gain
that gives a PN the recorded unitary EPSP, the fast conductance alone, the fast conductance
plus a slow postsynaptic GABA-B conductance, or the fast conductance plus presynaptic GABA-B
on the ORN terminals. Each mechanism is a setting of `lif.ROUTES` (`operating.MECHANISMS`),
run on the lobe alone with its anatomy kept and its other inputs as a forced boundary.

## The slow route

One synaptic state, `gb`, on both kernels: a conductance at `E_K` -97 mV (Gouwens and
Wilson 2009's calculation; no fly GABA-B reversal exists) with a time constant per
postsynaptic family, fed by the slow share of a GABAergic edge's conductance and landing once
per delay block as the modulatory input does, since it is metabotropic and never gated by the
target's refractory state. On a spiking cell it shunts the membrane. On a forced sensory
terminal (`lif.PRESYNAPTIC`, the ORNs: Root 2008 puts the GABA-B receptor on their axon
terminals) it divides what a spike releases, `x_i / (1 + gb_i / (PRE_HALF gain))`, the factor
path depression already uses, so the LN-to-ORN edges the graph carries are presynaptic
inhibition of ORN release. Brian2 parity holds on both readings and the f64 GPU kernel is
spike-identical to the CPU kernel with the slow route in force (`tests/test_lif.py`,
`tests/test_gpu.py`).

`PRE_HALF` is the one constant of the presynaptic reading, in nS per unit gain: the slow
conductance the median ORN terminal carries under the recorded LN rest rate, 3.45 Hz, the mean
of Wilson and Laurent 2005's 2.3 and Nagel and Wilson 2016's 4.6, times its GABAergic LN
synapses, `G_SYN`, the terminal's share and `tau_gb`. That makes the division Nagel 2015's:
release divided by the LN drive relative to its resting level, halved when the LNs double.

## Shares and time courses from the traces

`build_receptors.py` digitizes the PMC figure JPGs under `data/papers/` into
`data/receptors/gabab.parquet`, with the samples drawn back onto the panels in
`data/receptors/digitized.png` as the check, and fits one exponential per family:

| family | panel | what is read | result |
|---|---|---|---|
| PN | Wilson and Laurent 2005 Fig 2C3 | the CGP54626-sensitive component from its peak, 8.5 px per mV, 17.9 ms per px | amplitude -5.9 mV, tau 563 ms, RMS 0.24 mV |
| PN | text | picrotoxin blocks 46 +- 5% of the GABA hyperpolarisation, n 14 | voltage share 0.54 |
| LN | text | picrotoxin blocks 98 +- 3%, n 6 | voltage share 0.02 |
| KC | Inada 2017 Fig 5B | the picrotoxin-resistant trace's decay after APL's light, 12 px per mV, 12.2 ms per px | amplitude -4.8 mV, tau 280 ms, RMS 0.59 mV; this trace's CGP-sensitive part 0.16 of saline |
| KC | Inada 2017 Fig 5C, `build_kenyon.py` | picrotoxin leaves 0.61, both antagonists 0.26, n 10 | voltage share 0.35 of 0.74 identified, 0.47 |
| KC | Inada 2017 Fig 4B | an a'/b' KC's offset after its own spikes, the loop through APL | amplitude -21 mV, decay 1,777 ms, RMS 1.1 mV: a prediction target, not a pin |

The two Wilson and Laurent B2 panels were not digitized: the LN remainder is a flat line whose
size the text gives with its n, and the PN's share likewise. Fig 4B's decay is not a receptor
constant: it is the KC-to-APL-to-KC loop, retained as a prediction target, so the KC's
time constant comes from Fig 5B, the receptor's own decay once APL's drive stops.

A voltage share is not a conductance share ([observation constraints](methods-and-candidates.md)).
The pin is the slow route's conductance fraction that gives the recorded voltage share at the
family's rest under the model's reversals, g_B (E_K - v) against g_A (E_I - v), at the rest
`Params.v_rest` -52 mV until 9c's read: PN 0.1727, LN 0.0036, KC 0.1376 (`lif.GABA_B_ROUTES`),
with `lif.GABA_B` 563 ms for PNs and 280 ms for KCs and every other family, the LNs and the
ORN terminal included, at the PN's. Two limits stated: at Inada's holding potential of -60
the model's E_I leaves GABA-A no driving force, so the conversion cannot be done at the
recording's own potential; and the KC's 0.26 left under both antagonists is split between the
two routes in proportion, since the model has no third.

## The operating point

`lif.FAMILIES` replaces `V_TH` and `TAU_M`: per family, rest, threshold, reset and membrane
constant read together from one study in one frame, junction potential uncorrected, with a
corrected study's values shifted by the 13 mV of Gouwens and Wilson 2009's solutions. The
kernels carry a per-neuron rest and reset; every other family sits at Shiu's -52 with the
threshold 20 mV above it (`THRESHOLD_ABOVE_REST`), Turner 2008's KC distance and the gain-wall
probe's quiet one, in place of Shiu's 7.

| family | rest | threshold | reset | tau_m ms | study, preparation, frame |
|---|---|---|---|---|---|
| KC a/b | -52 | -20 | -52 | 187 | Chen 2026 Fig 3, ex vivo, corrected, n 11 |
| KC a'/b' | -42 | -32 | -42 | 130 | Chen 2026 Fig 3, n 7 |
| KC g | -48 | -8 | -48 | 127 | Chen 2026 Fig 3, n 25 |
| PN | -44.8 | -27 | -44.8 | default | Gouwens and Wilson 2009, in vivo, corrected, n 12; the threshold the paper assumes at the spike-initiation zone |
| LN | -57.5 | -39 | -57.5 | default | Wilson and Laurent 2005, in vivo, uncorrected, n 10 |
| MBON-a3 | -43.7 | -23.7 | -43.7 | 16.06 | Hafez 2023, ex vivo, corrected, n 5 |
| E-PG | -29.4 | -9.4 | -29.4 | default | Currier 2020 Table 1, in vivo, uncorrected, n 4 |
| GF, HS | default | default | default | 1.6, 4.9 | Moreno-Sanchez 2024's passive fit; Cuntz 2013 |

Cross-preparation differences. The KC thresholds two labs report in one frame differ by 20
to 30 mV (Chen's a/b at -20 against Inada's -39, g at -8 against -36), while the a'/b' order
holds in both, so a threshold is not a cross-lab quantity and the distance from rest within one
study is what the table carries: 32, 10 and 40 mV for the three classes against Turner
2008's 21.5 +- 5.6. The PN's rest under ORN input is estimated by matching whole-cell and cell-attached firing rates,
and it puts a PN 45 mV below E_E and 15 above E_I, where Shiu's -52 gave inhibition 8 mV.
Currier's central-complex cells rest 30 mV above E_I in the uncorrected frame, which the
paper's reviewers questioned and the authors kept as measured. The reversals stay: E_I -60
from Wilson and Laurent's LN measurement, itself a bound, and E_K -97 by calculation.

## Later calibration state

The fractions above are the original static conversion and are superseded by protocol-based fits.
[Instrument retests](instrument-retests.md) retain the 9e pulse fits and their failures.
At the step-3 configuration, `GABA_B_ROUTES` slow increments are PN 0.0283987,
LN 0.0000740543 and KC 0.000575921. These are fitted protocol increments, not receptor abundance.
The PN fast decay used for that fit is 9.3 ms, with slow decay 563 ms.
The KC slow decay is 279.6 ms. ORN-terminal GABA input is assigned entirely to the slow route.
The KC increment above was solved at `lif.E_I` -60 and the a/b rest. The Kenyon-cell class
carries its own reversal, `lif.E_I_FAMILY` -78.4, so the pin is solved at Inada's -60 mV hold
with that reversal and reads 0.00831522, fast 0.013 nS and slow 0.0001 nS per light event
([KC reversal](../mushroom-body/kc-reversal.md)). The PN and LN rows are unchanged.
These rows are available but inactive until merged into `ROUTES` by an experiment.
Their transfer assumptions remain open. The GABA-A time course has its own table since step 12,
`lif.TAU_I`, which carries no row because no PN GABA-A decay is sourced. A 5 to 20 ms bracket
at matched charge moves no resting verdict ([antennal lobe](antennal-lobe.md#fast-excitation-and-inhibition-apart)).
The shares above were pinned at the solved PN leak and are not re-pinned at the recorded one.
