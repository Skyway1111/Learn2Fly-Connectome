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
