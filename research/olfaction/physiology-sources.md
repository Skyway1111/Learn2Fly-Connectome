# Membrane and synapse constraints by family

Reference to the named historical models. Simulation outputs remain as run.
[Interpretation and unresolved tests](methods-and-candidates.md).

## Nagel 2015's final model

Read from the PMC full text on 2026-09-13 (PMC4289142) for step 8b. The Results were read
verbatim; the Methods equations came through a summariser and are checked against the PDF
before any number is pinned. The single-resource fit above, f 0.78 and tau 893 ms, is the
paper's Figure 1c and reproduces the 10 Hz electrical train; the paper rejects it because
with recorded ORN rates as input it predicts a transient where PNs respond to a 2 s odour
pulse with sustained depolarization, and attenuation within a few hundred ms of a dense
random train. The pharmacology splits the EPSC into a fast, IMI-resistant component (f 0.77,
tau 1006 ms at 10 Hz) and a slow, curare-resistant one (f 0.91, tau 629 ms), 0.22 and 0.06 nS
of a 0.28 nS unitary conductance, unitary EPSC 13.5 pA and EPSP 7 mV in a model PN with
E_leak -70 mV, E_syn -10 mV, R_m 800 MOhm and tau_m 5 ms, 40 ORNs per PN.

The final model drives each component by ORN rate s(t): dA/dt = -r s A + (1 - A) / tau_A,
dg/dt = k s A - g / tau_g. Fast: r 0.23 per spike, tau_A 1006 ms, k 20 nS per spike, tau_g
9.3 ms. Slow, refit to PN odour responses under picrotoxin plus CGP54626 because curare
leaves some fast component: r 0.0073, tau_A 33,247 ms, k 1.8, tau_g 80 ms. Presynaptic
inhibition divides the ORN rate by the LN population rate filtered by a 25 ms alpha function,
the time constant of the PN EPSC suppression after optogenetic LN activation, and it needs
both picrotoxin and CGP54626 to remove, so it is GABA-A and GABA-B together, not GABA-B
alone. No postsynaptic inhibition in the main model. What it reproduces: 20 ms and 2 s
pulses, sparse and dense random trains, and a flatter response across sine-squared
frequencies; the impulse response half-width falls from 145 to 90 ms with inhibition.
LN spontaneous rate 4.6 +- 2.8 Hz (n 45); 50 Hz is within the odour-evoked ORN range.

## Baseline

Step 8b. Every run starts `lif.BASELINE_MS`, 1,000 ms, under `lif.SPONTANEOUS` before its
stimuli, and the spontaneous drive continues through the trial, so a trial begins at the
network's operating point and `Spikes.t_ms` is negative during the baseline. Both kernels
prepend it (`lif.forced`); these step-8b runs carried no state between calls; later `session.py` carries it explicitly. The rates, read on 2026-09-13
from the primary recordings:

| family | selector | cells | Hz | source |
|---|---|---|---|---|
| ORN | `class` olfactory | 2,639 | 10.7 | Dweck and Carlson 2023 Sci Adv Fig 2D: 32 ORN classes on one rig, in vivo, 100 s without airflow, n 5 per class; mean 10.7, median 9.2, SD 7.2, range 0.4 to 28.7. Hallem and Carlson 2006 Table S1: mean 13.8 over 24 Ors in the empty neuron. de Bruyne 1999: most palp neurons 3 to 13 at 20 C. |
| GRN | `class` gustatory | 1,428 | 1.5 | Dweck and Carlson 2023 Fig 2B and 2E: labellar bitter I-a 1.6 +- 0.2, S-a 0.7, S-b 1.0 spikes/s (n 9 to 17); sugar under 2 and water under 3 where they could be told apart. The class also holds the leg, wing and pharyngeal GRNs, unrecorded; one number for the class. |
| hot cells | `type` TRN_VP2 | 7 | 37 | Budelli 2019 Neuron: arista hot cells 37 +- 6 Hz at 25 C, n 14 (17 at 20, 74 at 30), recorded in Ir93a mutants where their spikes are visible. |
| cold cells | TRN_VP3 | 7 | none | Budelli 2019: history-dependent, about 27 or 90 Hz at 25 C by the temperature arrived from; no baseline number. |
| JO | JO-* | 672 | none | No per-cell rate exists: Lehnert 2013 saw hundreds of spontaneous events per second in the GF from the whole population; Azevedo 2017, Patella 2018, Kamikouchi 2009, Yorozu 2009 record central cells, calcium, or evoked trains only. |
| hygrosensory | HRN_* | 66 | none | Enjin 2016, Knecht 2016 and 2017, Frank 2017: imaging only. |

Central rates the baseline predicts, printed by the gate and never forced: antennal-lobe PNs
1 to 5 Hz (Kazama and Wilson 2009), LNs 2.3 +- 0.2 (Wilson and Laurent 2005, cell-attached,
n 12) and 4.6 +- 2.8 (Nagel and Wilson 2016, loose patch), Kenyon cells 0.1 +- 0.4 (Turner
2008).

Depression per presynaptic family, `lif.DEPRESSION`: ORN release 0.22 and tau_rec 893 ms
(Nagel 2015 Fig 1c, the retained fraction f 0.78, r = 1 - f). Nagel and Wilson 2016 Fig 6
fits the ORN to LN synapse at f 0.75 and tau 1,566 ms, n 9: the same presynaptic cell onto
another family, which one resource per presynaptic neuron cannot carry beside the PN row. It
is not pinned; the difference, 0.25 against 0.22 and 1.75x slower recovery, is what a
per-edge resource would add. Every other family takes `Params.release` and `tau_rec`. Three
numbers near 0.75 in this literature are three quantities: Nagel's retained fraction, Nagel
and Wilson's LN retained fraction, and Kazama and Wilson 2008's vesicular release probability
0.79 per site.

The gate's network rates and active fractions are over the unforced neurons, rest is the
operating point a second into the drive with ceilings 0.5 Hz and 2% active (the fly's
spontaneously active central families at their recorded rates are under 1% of the graph),
and quiescence is the return to within `reflexes.RETURN_HZ` of rest.

## Conductances

Step 8c. Synapses are conductances with reversal potentials, both kernels on exponential Euler
with the conductances frozen within the step (`lif._integrate`, `learn2fly/core/cuda/kernel.cu`; Brian2 on the
same method is the parity oracle in `tests/test_lif.py`). Every synapse adds `G_SYN * gain` nS
to the target's `ge` or, from a GABA, glutamate or histamine cell, `gi` times `inh_ratio`; the
membrane is `dv/dt = (v_rest - v + R_i (ge (E_E - v) + gi (E_I - v))) / tau_m`. The constants,
read on 2026-09-13:

| constant | value | source |
|---|---|---|
| `E_E` | 0 mV | The one fly measurement of the nicotinic reversal is +8.9 +- 1.7 mV, n 9, in culture (Su and O'Dowd 2003); in situ it was never resolved (Gu and O'Dowd 2006); Nagel 2015, Gouwens 2009 and Moreno-Sanchez 2024 model it at -10 citing Hille's textbook. 0 sits between the measurement and the models. |
| `E_I` | -60 mV | Wilson and Laurent 2005: GABA hyperpolarises PNs from threshold to -56 +- 2 mV, n 10, near E_Cl, a bound; Su and O'Dowd's -37 is a pipette-set chloride in culture; no GluCl reversal is measured in the central brain (Liu and Wilson 2013 is current clamp only). |
| `G_SYN` | 0.1 nS per contact | Tobin, Wilson and Lee 2017: the compartment-model conductance per synaptic contact that gives 5 mV unitary EPSPs in DM6 PNs. Moreno-Sanchez 2024's 0.27 nS is Gouwens 2009's free parameter spread over 25 dendritic sites (misprinted there as 2.7e-4), and Nagel 2015's 0.28 nS is a whole ORN's unitary connection at the soma, so neither is a per-contact number. `gain` scales it. |
| `R_REF` | 75 MOhm | The GF's input resistance, 50 to 100 MOhm (Lehnert 2013 supplement, quoted by Jang 2023; no n), the anchor at `SIZE_REF`. |

**The input-resistance rule fails its read.** `R_i = R_REF (SIZE_REF / in_synapses_i) **
size_power`, the exponent a log-log fit of the recorded somatic input resistances against each
family's median input synapses in MaleCNS (`lif.R_IN`, 13 families, `lif.resistance_fit`):

| family | recorded MOhm | input synapses | rule at 0.93 |
|---|---|---|---|
| GF | 75 (Lehnert 2013) | 18,368 | 66 |
| PN DM1 | 598 (Gouwens and Wilson 2009, n 14) | 12,876 | 92 |
| KC a/b, a'/b', g | 10,900, 11,500, 9,400 (Inada 2017 Fig 2A, n 24, 19, 33) | 425, 545, 609 | 2,190, 1,740, 1,570 |
| T4 | 5,280 (Groschner 2022) | 234 | 3,830 |
| HS | 205 (Cuntz 2013, n 14) | 17,224 | 70 |
| E-PG, P-EN1, P-EN2 | 2,300, 2,520, 3,300 (Currier 2020, n 4 to 6) | 4,350, 2,254, 1,828 | 253, 466, 564 |
| MBON-a3 | 926 (Hafez 2023, n 5) | 6,028 | 187 |
| DNp03 | 281 (Croke 2026, n 3) | 9,383 | 123 |
| LN | 2,000 (Wilson and Laurent 2005, 1 to 4 GOhm, n 7) | 1,050 | 946 |

The free fit reads exponent 0.975 with R2 0.83 (0.87 without the GF, 0.96 without HS, 1.02
without the PN) and an intercept 3.55 times the GF's 75 MOhm: T4 sits 3x below the line,
E-PG 2.4x above, HS and GF at 17,000 to 18,000 synapses differ 2.7x. The rule as simulated,
exponent 0.93 anchored at the GF, has R2 0.06 on the same 13 numbers in log space (Calibration
correction): the 0.83 says input count carries
information across families, and the rule's failure is mostly its anchor, the GF being the
least-supported entry and the lowest, with family residuals of 2 to 3x on top. The exponent
stays at 7c's 0.93 and `R_REF` at the GF, so the rule under-reads every small cell by 4 to
10x. The table spans 75 MOhm to 11.5 GOhm and are not 13 independent replications;
the KC and central-complex entries share preparations. Excitatory conductance saturation is
in the model now (the driving force shrinks as v rises), as required by the conductance model.

Modulatory spikes (dopamine, octopamine, serotonin senders, `connectome.MODULATORY`) land in a
per-neuron state `m` with `TAU_MOD` 1,000 ms, collected once per delay block, and nothing reads
`m` until step 10; `Params.modulatory` is gone. A graded cell (`lif.GRADED`, APL) never crosses
threshold and once per delay block sends one event whose factor is its rectified drive over
`V_GRADED`, 10 mV, a declared unit rather than a recording. Probes replace the voltage replay:
`Job.probe` names neurons whose voltage both kernels record every step of the trial
(`Spikes.v`), exact under the nonlinear update and under APL's graded input, which a replay
could not see.

## Excitability

Historical step-8c choices used `lif.V_TH` and `lif.TAU_M` for family thresholds and membrane constants.
The table combines recordings, transferred model parameters and defaults; it is not a table of direct measurements.
Other families used `Params.v_th` and `tau_m`, Shiu's -45 mV and 20 ms:

| family | v_th mV | tau_m ms | source |
|---|---|---|---|
| KC a/b | -39 | 190 | Inada 2017 Fig 2C, n 10 (held near -60, junction potential uncorrected, as Shiu's frame); Groschner 2018 Fig 2H, in vivo, n 108 |
| KC a'/b' | -44 | 118 | Inada 2017 Fig 2C, n 15; Groschner 2018 Fig 2Q, n 18 |
| KC g | -36 | Shiu's 20 | Inada 2017 Fig 2C, n 8; no direct measurement |
| LN | -39 | Shiu's 20 | Wilson and Laurent 2005, n 10 |
| GF | Shiu's -45 | 1.6 | Mu 2014 gives a current threshold only (600 pA no spike, 640 one); Moreno-Sanchez 2024's passive fit, R_m 2,299 Ohm cm2 and C_m 0.7 uF/cm2 |
| HS | Shiu's -45 | 4.9 | Cuntz 2013 Table 3, n 14 |
| MBON-a3 | Shiu's -45 | 16.06 | Hafez 2023 Table 1, n 5 |

The step-8c source search identified direct tau_m measurements in four fly families.
At that stage, PN, GF beyond its passive fit, T4, central-complex types, DNs and APL had
no direct effective time-constant measurement assigned in this table.
This was the search's coverage, not evidence that such recordings do not exist.
Later work incorporated Gouwens' PN cable fits, as [PN mechanisms](pn-mechanisms.md) records.
Nagel 2015's PN 5 ms was adjusted to an EPSP half-width rather than directly measured.
The KC value comes from an in vivo measurement; the
R_in x C_m product of the same paper, 10.9 GOhm x 2.41 pF, is 26 ms, and Fig 2B of Inada is
the check: a LIF at -39 with 190 ms and 10.9 GOhm fires 6 Hz at -30 mV and 10 at -20 against
the recorded 8 and 20 for a/b, where 26 ms would give 43 and 73. A 13 mV liquid-junction
split runs through the whole dataset (corrected: Gouwens, Groschner, Maimon, Azevedo, Okubo;
uncorrected: Kazama, Inada, Turner-Evans, Currier, Ache), larger than most between-family
differences it would explain; Shiu's frame is uncorrected and the tables use uncorrected
values.
