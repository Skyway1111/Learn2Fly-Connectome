# Physiology by cell family: the two rules at measured values

Step 7c, part one. Plan: `docs/plans/2026-09-13-physiology-by-family.md`. The hypothesis:
shared equations with measured differences between cell families predict what identical
parameters cannot. The test: the two per-neuron rules `lif.Params` already carries, pinned from
recordings of one family each and never fit, through every frozen benchmark against `PARAMS`.
`python physiology.py`, six seeds, `data/physiology.log`.

## The pins

- **Depression.** Nagel, Hong and Wilson 2015, the ORN to PN synapse under 10 Hz trains: the
  EPSC keeps 0.78 of its amplitude per spike and recovers with 893 ms. `release` 0.22,
  `tau_rec` 893 ms, on every synapse in the brain.
- **Size.** The same paper's unitary ORN to PN EPSP is 7 mV in DM6 and VM2 PNs. On the graph
  one ORN puts a median 27 synapses on a DM6 PN and 38 on a VM2 PN, which at `PARAMS` is 0.94
  and 1.33 mV, since 0.275 mV per synapse at gain 0.8 peaks at 0.157 of the increment. Those
  PNs carry 2,368 and 2,065 input synapses against the GF's 16,000 anchor, so the exponent
  that closes each gap is 1.05 and 0.81, `size_power` 0.93. This is an exponent inferred
  under the present kinetics, gain and GF anchor from two PN populations, not a measured size
  law: Nagel's 7 mV is a model amplitude matched to earlier recordings (Kazama and Wilson
  2008 record 6.2 mV), and Tobin 2017's normalisation comes from compartment models of DM6
  PNs. Astra's correction, `docs/handoffs/2026-09-13-step7-read-astra.md`.

## The table

| variant | gate checks failed of 96 | held-out BA | GF R2 r/v 40 | LC4 decay ms (rec 33) | propagation BA | Spearman | IS-P misses | picrotoxin saturated of 7 | E-PG ignites | P-EN2 ignites |
|---|---|---|---|---|---|---|---|---|---|---|
| identical | 0 | 0.731 | 0.89 | 19 | 0.658 | 0.582 | 5 | 7 | 0% | 33% |
| depression | 18 | 0.694 | 0.82 | 20 | 0.591 | 0.435 | 5 | 0 | 0% | 0% |
| size | 96 | saturated | saturated | saturated | 0.645 | 0.320 | 2 | 7 | 100% | 100% |
| both | 96 | saturated | saturated | saturated | 0.645 | 0.320 | 2 | 7 | 100% | 100% |

Ignition here is at 20 pulses only, so the identical row's E-PG rate differs from the 3% over
all pulse counts in `research/causal-propagation.md`.

## What each rule bought and cost

**Depression at Nagel's values fixes both stability failures 7b named and breaks the sensory
drive.** Under picrotoxin no train saturates the brain (0 of 7 against 7), and the P-EN2 train
does not ignite it (0 of 30 runs against 10). The cost: 18 gate checks over six seeds, all
of one kind. MN9 is silent under 100 Hz sugar on every seed and the encoder's GF drive falls
to 1.84 mV from 3.3, because a forced Poisson input at 100 Hz settles near 1 / (1 + 0.22 x 100
x 0.893), 5% of its strength, the trap `TRAPS.md` recorded at step 5. The taste relays still
fire (Clavicle, G2N-1 and Zorro at 4 to 5 Hz), so the path is depleted, not shut. Held-out
drops from 0.731 to 0.694, the GF fit from 0.89 to 0.82, propagation from 0.658 to 0.591 with
the IS-P misses unchanged. So the rule that keeps the brain stable is the rule that starves
the forced sensory inputs, and a lower input rate does not rescue that: at steady state the
transmitted drive is f / (1 + U tau f), which rises with f and saturates near 1 / (U tau), 5
spikes per second of effective input, so 20 Hz transmits 4.1 and 100 Hz 4.9, and the encoder's
LC4 at 16 Hz already sits at a quarter of its strength. Nagel's own paper rejects this one
resource for sustained odour responses and fits fast and slow excitatory components with
different depression plus presynaptic inhibition. So the pin is an ablation that shows what
one shared resource buys, stability, and what it costs, sustained drive; the mechanism that
gives both is synapse-specific (Astra, `docs/handoffs/2026-09-13-step7-read-astra.md`).

**The size rule at the measured exponent saturates the brain everywhere.** Every gate run,
every held-out run and every waveform run passes a cap; every propagation train ignites the
whole brain. The measured fact is real: PN unitary EPSPs are 5 to 7 times the model's at the
GF-anchored strength. But applied as one exponent, a Kenyon cell with a few hundred input
synapses gets 20 to 30 times the per-synapse strength and MN9 gets 4.6, and the graph has no
inhibition scaled to match. Step 5 found the same from the other side: a fitted size rule
needed gain 2.0 to keep the taste path, and pinned a GF-only brain. Inverse-to-input-count
scaling is what the measurements say within a family and what the whole brain cannot carry at
Shiu's gain, so the missing piece is what else scales with cell size, which conductance-based
inhibition with reversal potentials is the first candidate for
(`research/missing-mechanisms.md` row 2).

## Verdict on the hypothesis

A measured per-family difference did predict something identical parameters could not:
Nagel's depression, taken from one synapse and applied everywhere, removed the picrotoxin
explosion and the central-complex ignition without a refit, the two failures 7b ranked first.
It did not do so at no cost: it fails the gate's drive checks through the forced sensory
inputs, and it moves no pair-level miss. The measured size scaling predicted nothing, since
at this gain it saturates every benchmark. So the hypothesis holds for the mechanism that
sets stability and fails for the one that sets strength. Astra's read: this is a
demonstrated trade-off, not an identified mechanism, since the rule breaks other benchmarks
and predicted no newly withheld quantity; and the strength problem has two parts, a larger
PN EPSP and small cells that do not then fire to everything, for which the bet is intrinsic
excitability matched to synaptic strength (Inada 2017: similar KC input resistance across
classes, different thresholds; Groschner 2018: Shal/Kv4 in KC dendrites). Step 8's order is
in `to-do.md`.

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
prepend it (`lif.forced`); no state is carried between calls. The rates, read on 2026-09-13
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

### Results, 8b

`python reflexes.py --no-null` at `PARAMS`, six seeds, `data/reflexes-8b.log`; `--gain` 0.3,
0.45, 0.6 and 0.7 on three seeds, `data/reflexes-8b-gain*.log`. The f64 GPU kernel is
spike-identical to the CPU kernel through the baseline (`tests/test_gpu.py`).

| gain | rest, unforced Hz | rest, active | PN Hz (fly 1-5) | LN Hz (fly 2.3-4.6) | sugar MN9 Hz | 20 Hz sugar MN9 | result |
|---|---|---|---|---|---|---|---|
| 0.3 | 0.37 | 0.6% | 25 | 64 | 0 | 0 | red: taste path silent |
| 0.45 | 0.63 | 1.2% | 36 | 83 | 1 to 3 | 0 to 2 | red |
| 0.6 | 0.95 | 2.5% | 44 | 97 | 7 to 10 | 1 to 4 | red: rest |
| 0.7 | 1.28 | 3.5% | 49 | 104 | 8 to 14 | 0 | red: rest, weak sugar |
| 0.8, PARAMS | 2.56 | 5.2% | 52 | 110 | 13 to 26 | 0 to 1 | red: the ignited state |

The recorded ORN rate through Shiu's cell saturates the antennal lobe at every gain the
taste path allows. A PN has a median 2,434 input synapses, about 40 ORNs at 27 to 38
synapses each, and Shiu's 7 mV threshold distance with a 20 ms membrane fires it at 25 Hz
even at gain 0.3 with the ORN synapses depressed to a third; the fly's PN rests 20 to 25 mV
below its threshold (Gouwens and Wilson 2009: -58 mV with ORN input, threshold assumed -40)
and its LNs fire at 2 to 5 Hz, not 64 to 110. Above gain 0.45 the saturated antennal lobe
carries the rest of the brain into the ignited state 7b and `ignition-and-taste-path.md`
describe, now reached from the sensory periphery at rest rather than from a stimulus. So 8b's
gate criterion fails at every global gain, and the failure is named: per-family excitability
and conductance-based inhibition, 8c. The propagation rescoring from the baseline waits for a
model with a baseline; its inhibitory-pair prediction is committed before that rescoring, at
8d.

## Conductances

Step 8c. Synapses are conductances with reversal potentials, both kernels on exponential Euler
with the conductances frozen within the step (`lif._integrate`, `gpu/kernel.cu`; Brian2 on the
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
exponent 0.93 anchored at the GF, has R2 0.06 on the same 13 numbers in log space (Astra's
correction, `docs/handoffs/2026-09-13-step8-read-astra.md`): the 0.83 says input count carries
information across families, and the rule's failure is mostly its anchor, the GF being the
least-supported entry and the lowest, with family residuals of 2 to 3x on top. The exponent
stays at 7c's 0.93 and `R_REF` at the GF, so the rule under-reads every small cell by 4 to
10x. The 13 recordings span 150 MOhm to 11.5 GOhm and are not 13 independent replications;
the KC and central-complex entries share preparations. Excitatory conductance saturation is
in the model now (the driving force shrinks as v rises), as Astra asked.

Modulatory spikes (dopamine, octopamine, serotonin senders, `connectome.MODULATORY`) land in a
per-neuron state `m` with `TAU_MOD` 1,000 ms, collected once per delay block, and nothing reads
`m` until step 10; `Params.modulatory` is gone. A graded cell (`lif.GRADED`, APL) never crosses
threshold and once per delay block sends one event whose factor is its rectified drive over
`V_GRADED`, 10 mV, a declared unit rather than a recording. Probes replace the voltage replay:
`Job.probe` names neurons whose voltage both kernels record every step of the trial
(`Spikes.v`), exact under the nonlinear update and under APL's graded input, which a replay
could not see.

## Excitability

Per-family threshold and membrane constant, `lif.V_TH` and `lif.TAU_M`, read, never fit; every
other family takes `Params.v_th` and `tau_m`, Shiu's -45 and 20 ms:

| family | v_th mV | tau_m ms | source |
|---|---|---|---|
| KC a/b | -39 | 190 | Inada 2017 Fig 2C, n 10 (held near -60, junction potential uncorrected, as Shiu's frame); Groschner 2018 Fig 2H, in vivo, n 108 |
| KC a'/b' | -44 | 118 | Inada 2017 Fig 2C, n 15; Groschner 2018 Fig 2Q, n 18 |
| KC g | -36 | Shiu's 20 | Inada 2017 Fig 2C, n 8; no direct measurement |
| LN | -39 | Shiu's 20 | Wilson and Laurent 2005, n 10 |
| GF | Shiu's -45 | 1.6 | Mu 2014 gives a current threshold only (600 pA no spike, 640 one); Moreno-Sanchez 2024's passive fit, R_m 2,299 Ohm cm2 and C_m 0.7 uF/cm2 |
| HS | Shiu's -45 | 4.9 | Cuntz 2013 Table 3, n 14 |
| MBON-a3 | Shiu's -45 | 16.06 | Hafez 2023 Table 1, n 5 |

tau_m has been measured directly in four fly families only; PN, GF (beyond the passive fit),
T4, the central-complex types, DNs and APL have none, and Nagel 2015's PN 5 ms was adjusted to
an EPSP half-width, not measured. The KC value is the direct in vivo measurement; the
R_in x C_m product of the same paper, 10.9 GOhm x 2.41 pF, is 26 ms, and Fig 2B of Inada is
the check: a LIF at -39 with 190 ms and 10.9 GOhm fires 6 Hz at -30 mV and 10 at -20 against
the recorded 8 and 20 for a/b, where 26 ms would give 43 and 73. A 13 mV liquid-junction
split runs through the whole dataset (corrected: Gouwens, Groschner, Maimon, Azevedo, Okubo;
uncorrected: Kazama, Inada, Turner-Evans, Currier, Ache), larger than most between-family
differences it would explain; Shiu's frame is uncorrected and the tables use uncorrected
values.

### Results, 8c

At `PARAMS` (gain 0.8) the conductance model runs past a cap on the first gate trial. On one
seed at Shiu's other values, gain 0.02 is a dead brain (MN9 0, PNs 0.1 Hz) with the cholinergic
taste relays at 73 Hz, and 0.05, 0.1 and 0.2 run past a cap: under the resistance rule at
0.93 a Kenyon cell has 2.2 GOhm and a 190 ms membrane, the graph's 63% KC self-input closes
the loop, and shunting inhibition at 8 mV of driving force is six times weaker against
excitation than the current-based 0.275 mV was. The 8d fit searches gain 0.002 to 0.5 and
`inh_ratio` to 16 for a window; the Kenyon benchmark's calibration figures are what bound the
KC constants independently of the gate.

## Search space

Step 8d. `fit.SPACE` holds the class's global dials, `gain`, `inh_ratio`, `tau_s`,
`refractory`, `refractory_input`, `release` and `tau_rec`; the exponent, the family tables and
the reversals are pinned reads. `python -u fit.py --trials 200 --real-only`, the real wiring's
study "real conductance", `data/fit-8d.log` and `data/fit-8d-real.log`; the nulls' fits were
not run, since the real wiring's verdict below does not depend on them.

Of 200 trials, 61 ran past a cap on some seed, 32 (trials 32 to 63, one batch) were asked
and never told, because the first run stopped before that batch reported and the resumed
study kept them as running, and 107 scored; 106 of those scored 2.0, a
silent taste path, and one scored 1.86: gain 0.049, `inh_ratio` 0.58, `tau_s` 5.1, refractory
1.6, drop, `release` 0.031 with `tau_rec` 944 ms. The space has a wall, not a window: below
gain 0.05 the brain is silent, above it the brain runs past a cap, and the best sits on the
wall. `PARAMS` is that trial, red on seven checks over six seeds: MN9 at 2.7 to 3.6 Hz under
100 Hz sugar (floor 5), 0 to 0.9 under 20 Hz, the sugar-plus-bitter margin negative on four
seeds, rest ignited on one seed (0.52 Hz, 2.5% active) and its return red with it, and the
loom drive at 1.85 mV under the 2 mV floor because the fitted release, applied to the LC4 and
LPLC2 cells the encoder recruits, depletes them. Held-out balanced accuracy 0.43 to 0.55, mean
0.49, chance. The ablation: `release` back to 0 runs past a cap on every seed, so the whole
class is held under its cap by depression alone at this gain, and the anatomical prior for
gain, 0.553 on the synapse-count ratio, is eleven times the fitted value.

So the class 8c built, conductance synapses with recorded reversals, a per-family threshold
and membrane constant, and the input-resistance rule anchored at the GF, has no global gain
at which the antennal lobe rests, the taste path feeds and the loom drives, and the reason is
the one 7c named from the other side: the rule under-reads every small cell fourfold to
tenfold (the 13-family fit, the KC calibration), so at a gain the large cells need the small
ones saturate, and at a gain the small ones tolerate the large ones are silent. What each
benchmark says at this point is in its own note; the Kenyon calibration is the sharpest, a
KC at half the recorded synaptic gain and an APL a hundredth of its recorded effect.

`python physiology.py` at `PARAMS`, `data/physiology-8d.log`, every benchmark in one table:

| gate checks failed of 96 | held-out BA | GF R2 r/v 40 | LC4 decay r/v 20 | propagation BA | Spearman | IS-P misses | picrotoxin censored | E-PG ignites | P-EN2 ignites |
|---|---|---|---|---|---|---|---|---|---|
| 24 | 0.466 | censored | censored | 0.656 | 0.450 | 5 | 0 | 8% | 8% |

The waveform benchmark has no score because at least one of its 24 runs per trace ran past
a cap: the baseline that ignites on one gate seed in six ignites under the loom too, and a
censored trace is not scored. The Kenyon and graded benchmarks report in their own notes.

## Corrections after Astra's read

`docs/handoffs/2026-09-13-step8-read-astra.md`, 2026-09-13. Three factual corrections are
recorded in place above and in the propagation and polarity notes: the picrotoxin "0.02"
was mecamylamine's, the graded model adds one error not three, and the resistance rule's own
R2 is 0.06 where 0.83 was the free fit's. Findings of Astra's that change the next step:

- The fit did not show the feasible set is empty: over-cap trials were told to optuna as
  FAIL, which TPE ignores, so 61 of 200 evaluations carried no information about the unstable
  region, and 32 more were never evaluated at all. The supported claim is "this search found no acceptable model and a severe
  stability-responsiveness trade-off." A penalty value in place of FAIL is the fix.
- The Kenyon benchmark does not isolate APL's strength: the model KC starts at -52 mV where
  Inada held near -60; E_I at -60 cannot hyperpolarise a cell at -52 by the recorded 10 mV
  whatever APL's gain; the "single KC" offset forced 20 KCs per class together; forcing APL's
  spikes bypasses its graded transfer function and resets it; the offset is read 500 ms
  after the step with 5 ms synapses and a 20 ms APL membrane, so a short-lived inhibition
  and a weak one read the same. `rate_held` uses the LIF's asymptotic voltage where Fig 2B
  plots the recorded mean potential during the step, so the factor-of-two calibration
  agreement validates less than it appears to.
- The deconvolved encoder recomputes rates per candidate, so it partly compensates the cell
  under test; clipping the exact inverse at zero is not the non-negative least-squares
  solution, and "what no non-negative rate makes" overstates the residual.
- Amin 2020: APL's inhibition is spatially restricted and self-inhibition through local
  synapse placement is stronger than inhibition of another KC; one voltage over 117,013
  inputs erases that. Lin 2014: APL disruption impairs discrimination of similar odours and
  spares dissimilar ones, so representation overlap, not an active fraction, is the learning
  target. Handler 2019 and Aso and Rubin 2016 set the learning benchmark's shape:
  order-dependent, receptor-specific, compartment-specific plasticity; one `m` per neuron
  cannot carry compartment-specific modulation.
- Astra's order for the next change: a coherent membrane operating point per family (rest,
  holding, reset, threshold and reversals together, junction potential per study), the
  KC-to-APL experiment repaired (graded APL drive, early and late inhibition apart, local
  recruitment) and its inhibitory time course calibrated and frozen before a new
  prediction, recorded input resistance as a constraint with preparation attached, then
  adaptation and homeostatic normalisation only once a matched perturbation identifies
  them, and the surface-area rule as a later prior against morphology, not voxel counts.

## At the frozen model

`python physiology.py` at `reflexes.PARAMS`, the class defaults at gain 0.0565 (15a's phase
B) on the phase A kernel, `data/physiology-15a-B.log`, 375 s against about an hour under
the 4.5 s baseline. The resistance read is unchanged (R x N 4,294.6 GOhm.syn, RMS log10
error 0.313). One row, the baseline 15a and 10a move from:

| gate checks failed, 6 seeds | held-out BA | GF R2 r/v 40 | LC4 decay ms r/v 20 (recorded 9) | propagation BA | Spearman | IS-P misses | picrotoxin censored | E-PG ignites | P-EN2 ignites |
|---|---|---|---|---|---|---|---|---|---|
| 6 (the weak-sugar dose on every seed) | 0.551 | 0.51 | 9 | 0.699 | 0.475 | 3 | 6 of 6 | 0% | 0% |

At step 3's model (`data/physiology-step3.log`, 386 s; the ORN fast resource on Kazama's
prep, the route at 1.388 times the network gain, the odour trial in the gate): the same
columns read 17 (the weak dose and the odour peaks on six seeds, the return after sugar on
five), 0.516, 0.52, 10, 0.723, 0.529, 3, 6 of 6, 0%, 0%. Propagation and its Spearman rise,
held-out falls 0.035, the GF waveform holds.

Against 8d's `PARAMS` (24 failed, held-out 0.466, GF R2 nan, propagation 0.656, Spearman
0.450, IS-P misses 5, E-PG and P-EN2 igniting 8%): every column moves the right way but the
GF waveform's fit, and held-out sits at 0.55 above the 0.5 of chance it read at 8d.
