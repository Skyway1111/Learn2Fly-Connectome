# Family-rule experiments, steps 7c and 8

Reference to the named historical models. Simulation outputs remain as run.
[Interpretation and unresolved tests](methods-and-candidates.md).

## Physiology by cell family: the two rules at measured values

Step 7c, part one. The hypothesis:
shared equations with measured differences between cell families predict what identical
parameters cannot. The test: the two per-neuron rules `lif.Params` already carries, pinned from
recordings of one family each and never fit, through every frozen benchmark against `PARAMS`.
`python -m learn2fly.validation.physiology`, six seeds, `data/physiology.log`.

## The pins

- **Depression.** Nagel, Hong and Wilson 2015, the ORN to PN synapse under 10 Hz trains: the
  EPSC keeps 0.78 of its amplitude per spike and recovers with 893 ms. `release` 0.22,
  `tau_rec` 893 ms, on every synapse in the brain.
- **Size.** The same paper's unitary ORN to PN EPSP is 7 mV in DM6 and VM2 PNs. On the graph
  one ORN puts a median 27 synapses on a DM6 PN and 38 on a VM2 PN, which at `PARAMS` is 0.94
  and 1.33 mV, since 0.275 mV per synapse at gain 0.8 peaks at 0.157 of the increment. Those
  PNs carry 2,368 and 2,065 input synapses against the GF's 16,000 anchor, so the exponent
  that closes each gap is 1.05 and 0.81, `size_power` 0.93. This is an exponent inferred
  under the step-7c kinetics, gain and GF anchor from two PN populations, not a measured size
  law: Nagel's 7 mV is a model amplitude matched to earlier recordings (Kazama and Wilson
  2008 record 6.2 mV), and Tobin 2017's normalisation comes from compartment models of DM6
  PNs. The exponent is calibration, with the measurement distinction retained here.

## The table

| variant | gate checks failed of 96 | held-out BA | GF R2 r/v 40 | LC4 decay ms (rec 33) | propagation BA | Spearman | IS-P misses | picrotoxin saturated of 7 | E-PG ignites | P-EN2 ignites |
|---|---|---|---|---|---|---|---|---|---|---|
| identical | 0 | 0.731 | 0.89 | 19 | 0.658 | 0.582 | 5 | 7 | 0% | 33% |
| depression | 18 | 0.694 | 0.82 | 20 | 0.591 | 0.435 | 5 | 0 | 0% | 0% |
| size | 96 | saturated | saturated | saturated | 0.645 | 0.320 | 2 | 7 | 100% | 100% |
| both | 96 | saturated | saturated | saturated | 0.645 | 0.320 | 2 | 7 | 100% | 100% |

Ignition here is at 20 pulses only, so the identical row's E-PG rate differs from the 3% over
all pulse counts in the causal-propagation benchmark.

## Rule ablations

**Depression at Nagel's values fixes both stability failures 7b named and breaks the sensory
drive.** Under picrotoxin no train saturates the brain (0 of 7 against 7), and the P-EN2 train
does not ignite it (0 of 30 runs against 10). The cost: 18 gate checks over six seeds, all
of one kind. MN9 is silent under 100 Hz sugar on every seed and the encoder's GF drive falls
to 1.84 mV from 3.3, because a forced Poisson input at 100 Hz settles near 1 / (1 + 0.22 x 100
x 0.893), 5% of its strength, as the step-5 steady-state calculation showed. The taste relays still
fire (Clavicle, G2N-1 and Zorro at 4 to 5 Hz), so the path is depleted, not shut. Held-out
drops from 0.731 to 0.694, the GF fit from 0.89 to 0.82, propagation from 0.658 to 0.591 with
the IS-P misses unchanged. So the rule that keeps the brain stable is the rule that starves
the forced sensory inputs, and a lower input rate does not rescue that: at steady state the
transmitted drive is f / (1 + U tau f), which rises with f and saturates near 1 / (U tau), 5
spikes per second of effective input, so 20 Hz transmits 4.1 and 100 Hz 4.9, and the encoder's
LC4 at 16 Hz already sits at a quarter of its strength. Nagel's own paper rejects this one
resource for sustained odour responses and fits fast and slow excitatory components with
different depression plus presynaptic inhibition. The global-resource ablation demonstrates improved stability
with impaired sustained transmission. A mechanism preserving both outcomes needs synapse-specific evidence.

**The size rule at the calibrated exponent saturated the tested runs.**
Every gate, held-out and waveform run exceeded a cap; every propagation train ignited the brain.
The PN unitary EPSPs were 5 to 7 times the model's GF-anchored values.
Applying the exponent globally raised KC per-synapse strength 20 to 30-fold and MN9 strength 4.6-fold.
Inhibition was not independently scaled to those changes.
The earlier fitted size rule needed gain 2.0 to retain taste-path drive and converged to a GF-only model.
The unresolved question is how membrane excitability and excitation and inhibition scale together.
Conductance-based transmission was the next tested candidate.

## Scope of the rule-transfer result

The global depression ablation removed the tested picrotoxin saturation and P-EN2 ignition,
while weakening sensory drive and reducing the held-out and propagation scores.
This is a demonstrated transfer tradeoff, not identification of a sufficient biological mechanism.
The size exponent produced saturated runs at this gain and supplied no successful physiological prediction.
The strength question has two parts: larger PN EPSPs and selective firing in small cells.
Inada 2017 reports similar KC resistance with different class excitability.
Groschner 2018 identifies Shal/Kv4 in core KC dendrites as a candidate integration and latency mechanism.
The [source constraints](physiology-sources.md) separate these measurements from model priors.

### Results, 8b

`python -m learn2fly.validation.reflexes --no-null` at `PARAMS`, six seeds, `data/reflexes-8b.log`; `--gain` 0.3,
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
1.6, drop, `release` 0.031 with `tau_rec` 944 ms. In the sampled candidates, gain below about 0.05 gave silence and higher gain often exceeded the cap; the best trial sat near that boundary. `PARAMS` is that trial, red on seven checks over six seeds: MN9 at 2.7 to 3.6 Hz under
100 Hz sugar (floor 5), 0 to 0.9 under 20 Hz, the sugar-plus-bitter margin negative on four
seeds, rest ignited on one seed (0.52 Hz, 2.5% active) and its return red with it, and the
loom drive at 1.85 mV under the 2 mV floor because the fitted release, applied to the LC4 and
LPLC2 cells the encoder recruits, depletes them. Held-out balanced accuracy 0.43 to 0.55, mean
0.49, chance. The ablation: `release` back to 0 runs past a cap on every seed, so the whole
class is held under its cap by depression alone at this gain, and the anatomical prior for
gain, 0.553 on the synapse-count ratio, is eleven times the fitted value.

The step-8d search found no accepted combination for resting lobe, feeding and loom drive.
It did not exhaust the feasible parameter set. Failed and unresolved trials limited the search evidence.
The rule's 4 to 10-fold resistance under-read and family-specific response differences remained unresolved.
At this model the KC synaptic response was about half its calibration target and the APL effect about one hundredth.
Those comparisons also had stimulation, holding and observation defects described below.

`python -m learn2fly.validation.physiology` at `PARAMS`, `data/physiology-8d.log`, every benchmark in one table:

| gate checks failed of 96 | held-out BA | GF R2 r/v 40 | LC4 decay r/v 20 | propagation BA | Spearman | IS-P misses | picrotoxin censored | E-PG ignites | P-EN2 ignites |
|---|---|---|---|---|---|---|---|---|---|
| 24 | 0.466 | censored | censored | 0.656 | 0.450 | 5 | 0 | 8% | 8% |

The waveform benchmark has no score because at least one of its 24 runs per trace ran past
a cap: the baseline that ignites on one gate seed in six ignites under the loom too, and a
censored trace is not scored. The Kenyon and graded benchmarks report in their own notes.

## Corrections after the calibration audit

Three factual corrections from the 2026-09-13 calibration audit are
recorded in place above and in the propagation and polarity notes: the picrotoxin "0.02"
was mecamylamine's, the graded model adds one error not three, and the resistance rule's own
R2 is 0.06 where 0.83 was the free fit's. Additional calibration constraints:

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
- The proposed calibration sequence: a coherent membrane operating point per family (rest,
  holding, reset, threshold and reversals together, junction potential per study), the
  KC-to-APL experiment repaired (graded APL drive, early and late inhibition apart, local
  recruitment) and its inhibitory time course calibrated and frozen before a new
  prediction, recorded input resistance as a constraint with preparation attached, then
  adaptation and homeostatic normalisation only once a matched perturbation identifies
  them, and the surface-area rule as a later prior against morphology, not voxel counts.
