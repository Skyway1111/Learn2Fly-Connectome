# Optic-lobe polarity and temporal response

Currier and Clandinin 2025 supplies a signed-wiring baseline and a local graded-model benchmark.
Source: [Dryad dataset](https://doi.org/10.5061/dryad.pg4f4qs1j), `data/currier-2025/`.
These results are distinct from the whole-brain loom encoder.

## The experiment

Two-photon calcium imaging of single optic-lobe neurons, GCaMP8m in sparse SPARC labelling,
54 flies, 571 ROIs from 510 cells, 91 types by the Nern 2025 names, 43 of them sampled three
or more times. Stimuli: 2D ternary noise in blue and UV for spatiotemporal receptive fields,
and full-field sinusoidal flicker at 0.1, 0.5, 1 and 2 Hz, 2 s grey, 10 s stimulus, 2 s grey.
`ALL_RESPONSES.npy` holds per ROI the centred blue and UV filters and the four flicker traces.

## Committed prediction

Written before `ALL_RESPONSES.npy` was opened; the ROI log gave the type names and cell
counts, the design. `python -m learn2fly.vision.polarity`, `data/polarity-predict.log`.

The wiring's polarity per type: the type-level input-fraction matrix of the traced graph
signed by the source's transmitter, light entering at the ten photoreceptor types with
polarity +1, followed over four synapses with each hop weighted by its input fraction, the
sign of the sum. A photoreceptor is histaminergic, so L1, L2 and L3 read OFF and Mi1 two hops
on reads ON, as the fly does. 41 ON, 49 OFF of 90 named types.

| type | cells | influence | polarity | hops |
|---|---|---|---|---|
| T2 | 4 | 0.0026 | ON | 1 |
| L2 | 6 | -0.1421 | OFF | 1 |
| L1 | 21 | -0.2678 | OFF | 1 |
| Lawf2 | 1 | -0.0057 | OFF | 1 |
| L3 | 1 | -0.1146 | OFF | 1 |
| Tm2 | 4 | -0.0389 | OFF | 1 |
| Y3 | 1 | 0.0014 | ON | 2 |
| Tm16 | 1 | 0.0037 | ON | 1 |
| L4 | 8 | -0.0609 | OFF | 1 |
| Dm11 | 1 | -0.1788 | OFF | 1 |
| Dm13 | 3 | -0.0037 | OFF | 1 |
| Mi9 | 16 | -0.0316 | OFF | 1 |
| TmY19a | 1 | 0.0020 | ON | 1 |
| Pm7 | 1 | 0.0144 | ON | 2 |
| Tm5Y | 1 | -0.0049 | OFF | 1 |
| TmY14 | 7 | 0.0027 | ON | 1 |
| T2a | 14 | 0.0032 | ON | 1 |
| TmY15 | 2 | 0.0083 | ON | 1 |
| MeTu1 | 1 | -0.0038 | OFF | 1 |
| C3 | 10 | 0.0790 | ON | 1 |
| Mi1 | 13 | 0.0336 | ON | 1 |
| TmY5a | 5 | 0.0049 | ON | 1 |
| TmY10 | 3 | -0.0048 | OFF | 1 |
| Mi2 | 14 | -0.0078 | OFF | 1 |
| T1 | 2 | -0.0765 | OFF | 1 |
| Cm12 | 1 | -0.0076 | OFF | 1 |
| Pm2a | 2 | 0.0008 | ON | 2 |
| Cm8 | 1 | 0.0072 | ON | 1 |
| Pm10 | 2 | 0.0059 | ON | 2 |
| Tm3 | 61 | 0.0711 | ON | 1 |
| Tm29 | 4 | 0.0080 | ON | 1 |
| TmY16 | 4 | -0.0011 | OFF | 2 |
| Mi4 | 12 | -0.0086 | OFF | 1 |
| Pm8 | 1 | -0.0064 | OFF | 2 |
| T3 | 3 | 0.0057 | ON | 2 |
| Tm1 | 9 | -0.0346 | OFF | 1 |
| Dm12 | 1 | -0.0531 | OFF | 1 |
| TmY19b | 1 | 0.0034 | ON | 2 |
| Dm15 | 5 | -0.0896 | OFF | 1 |
| Tm12 | 5 | 0.0010 | ON | 1 |
| Tm6 | 1 | 0.0018 | ON | 1 |
| Pm4 | 1 | 0.0092 | ON | 2 |
| Pm9 | 2 | 0.0094 | ON | 2 |
| L5 | 4 | 0.0366 | ON | 1 |
| Cm10 | 1 | -0.0422 | OFF | 2 |
| Dm3a | 4 | -0.0182 | OFF | 1 |
| Y14 | 1 | 0.0029 | ON | 1 |
| Pm3 | 3 | -0.0057 | OFF | 1 |
| R8p | 2 | 1.0000 | ON | 1 |
| Tm4 | 5 | -0.0370 | OFF | 1 |
| C2 | 5 | 0.0824 | ON | 1 |
| TmY3 | 7 | 0.0028 | ON | 1 |
| TmY9a | 4 | 0.0007 | ON | 1 |
| MeTu4d | 1 | -0.0042 | OFF | 2 |
| TmY13 | 1 | 0.0126 | ON | 1 |
| Tm38 | 1 | 0.0096 | ON | 1 |
| Pm5 | 3 | -0.0233 | OFF | 2 |
| Tm9 | 17 | -0.0345 | OFF | 1 |
| Tm5a | 1 | -0.0292 | OFF | 1 |
| Y13 | 4 | -0.0009 | OFF | 2 |
| Tm5b | 3 | -0.0214 | OFF | 1 |
| Tm37 | 2 | 0.0275 | ON | 1 |
| Pm1 | 4 | 0.0336 | ON | 2 |
| Mi15 | 4 | -0.1091 | OFF | 1 |
| TmY9b | 1 | -0.0034 | OFF | 1 |
| Tm40 | 2 | 0.0248 | ON | 1 |
| Mi14 | 3 | 0.0104 | ON | 1 |
| Dm3b | 3 | -0.0194 | OFF | 1 |
| TmY18 | 3 | 0.0094 | ON | 1 |
| R7y | 1 | 1.0000 | ON | 1 |
| Tm20 | 4 | -0.0661 | OFF | 1 |
| Cm6 | 1 | -0.0102 | OFF | 1 |
| Mi13 | 1 | -0.0084 | OFF | 1 |
| Tm5c | 2 | -0.0775 | OFF | 1 |
| Dm8a | 1 | -0.1301 | OFF | 1 |
| MeLo13 | 1 | -0.0006 | OFF | 2 |
| Dm10 | 2 | 0.0219 | ON | 1 |
| Tm36 | 1 | 0.0136 | ON | 1 |
| R7p | 2 | 1.0000 | ON | 1 |
| Cm7 | 1 | -0.0042 | OFF | 1 |
| Cm3 | 1 | -0.0106 | OFF | 1 |
| Dm9 | 2 | -0.4818 | OFF | 1 |
| Tm34 | 2 | -0.0057 | OFF | 2 |
| Dm3c | 3 | -0.0095 | OFF | 1 |
| Cm27 | 1 | -0.0259 | OFF | 1 |
| Dm16 | 3 | -0.0291 | OFF | 1 |
| Dm2 | 4 | 0.0002 | ON | 1 |
| Cm5 | 1 | -0.0036 | OFF | 1 |
| Cm1 | 1 | 0.0491 | ON | 1 |
| Cm4 | 1 | -0.0032 | OFF | 1 |

The LIF at `PARAMS` under the same flicker, every photoreceptor forced at 20 Hz times the
luminance, six seeds: 3 of 90 types spike in any run, the three photoreceptor types
themselves, at the forced rate with modulation 1.0 at 0.1 Hz falling to 0.76 at 2 Hz. No
other type fires a spike at any frequency. That is the pre-registered class result: every
photoreceptor inhibits a lamina that rests silent, so a silent-rest spiking model transmits
nothing into the optic lobe. The polarity model is the wiring's answer; the LIF has none.

## Results

`python -m learn2fly.build.build_polarity`, then `python -m learn2fly.vision.polarity`, `data/polarity.log`. The npy holds
571 ROIs from 510 cells over 91 types, filters of 80 by 80 degrees by 60 samples at 20 Hz
over the 3 s before a frame, z-scored and centred. The type filter is the strongest patch of
the ROI-mean filter, and its last lobe is the same-sign run beyond three SD of the first
second, ending where the tail decays before 0 ms. Every one of the 43 types sampled three or
more times has a lobe: 18 ON, 25 OFF in blue, and UV agrees on 40 of them.

The wiring's polarity agrees on 32 of 43, balanced agreement 0.741 against a permutation
null at 0.499, p 0.0024. Right: the lamina (L1, L2, L4 OFF, L5 ON), the ON pathway (Mi1,
Tm3, C2, C3, T4), the OFF pathway (Tm1, Tm2, Tm4, Tm9, Mi9), and Dm2, Dm3a to c, Dm15,
Dm16, Pm1, Pm3, Pm5, Tm12, Tm20, Tm29, TmY3, TmY10, TmY16, TmY18, Mi2, T2.

Wrong, eleven: predicted ON but recorded OFF, TmY9a, Mi14, TmY5a, TmY14, T3 and T2a, all
with influence under 0.011, the smallest in the table; predicted OFF but recorded ON, Mi4,
Mi15, Y13, Dm13 and Tm5b. Mi4 is the one strong miss: its top inputs are L5 (ON, +0.13),
TmY16 (-0.08), Dm4 (-0.07), Mi9 (OFF, -0.07, an inversion that reads ON) and Mi1 (ON), and
the four-hop sum lands at -0.009. The signed-fraction sum treats every input as linear and
tonic; Mi4's ON response in the fly rides on Mi9's OFF-to-ON inversion and on L5, which is
what the sum's disinhibition terms carry at hop two, and the inhibitory Dm and TmY inputs
outweigh them here. Five of the six ON-for-OFF misses have influence below 0.006, where the
sum is a few weak paths of either sign.

The LIF under the flicker: 3 of 91 types spike, the photoreceptors, forced. Nothing else,
at any frequency, on any seed. So on this dataset the wiring alone gets the sign of 32
types and the neuron model gets none, and the difference is the class: a spiking cell at
rest cannot pass an inhibitory synapse, and the optic lobe is a chain of them from the first
synapse on. A graded model tests tonic transmission. Baseline-active spiking models can also transmit
a decrement; the silent-rest failure does not uniquely identify graded cells.

## Graded

Step 8c. `graded.py`: a rate model in torch on the induced graph of the four optic-lobe
superclasses, 103,268 cells and 12.5M edges, `tau dv/dt = -v + R_i sum_j G_SYN gain w_ij
tau_s f(v_j) (E_j - v)` with the kernel's constants, `f` the rectifier `(v - V0)+ /
V_GRADED` per ms, photoreceptors clamped to `PEAK_HZ` times the luminance. Three constants on
a grid, `tau`, `V0` and `gain`, fit on the lamina's flicker (L1 to L5 at 0.5, 1 and 2 Hz, the
mean correlation with the recorded traces); everything from the medulla on predicted. No
camera: the centre filter is under full-field flicker and labelled so. `python -u graded.py`,
`data/graded.log`, 37 minutes.

The first grid put `V0` at or above rest (`data/graded-v0-above-rest.log`): a cell at rest
emitted nothing, the photoreceptors' histaminergic input only hyperpolarised the lamina, and
nothing propagated, so every medulla type read OFF at phase 180 degrees, balanced agreement
0.432 against the wiring's 0.717 on the same types. That is the silent-rest fact of 7c in a
rate model, and the operating point is the mechanism the plan named: with `V0` below rest a
cell has tonic output for a hyperpolarisation to take away.

With `V0` in -10, -5, -2 and 0 mV: the fit takes tau 50 ms, V0 -2 mV, gain 0.1, lamina
correlation 0.188, the best of 64 points and low everywhere (0.10 to 0.19). Predicted on the
39 medulla-on types with three or more cells:

| | model | wiring's four-hop sum, same types |
|---|---|---|
| balanced agreement with the recorded last lobe | 0.782 | 0.717 |

The model fixes three of the wiring's misses (Y13, Tm5b, Mi15, all recorded ON), keeps
eight (TmY9a, Mi14, TmY5a, TmY14, T3, T2a, all ON for a recorded OFF, the weak-influence group
of the 7c note, and Dm13 and Mi4, OFF for a recorded ON) and adds one, TmY16. The gain is
four changed calls of 39; an exact paired McNemar test on them gives p 0.63 in the paired comparison, so the polarity number is not
evidence of a better model, and the finding is the mechanism: tonic output lets an
inhibitory chain pass modulation.
Phase per type is the right sign at every frequency, medians 0 to 4 degrees for ON and 170 to
180 for OFF, but the modulation depths are 0.01 mV, a hundredth of a millivolt, at a gain
the lamina fit chose: the sign propagates through the graded wiring and the amplitude does
not, and the lamina correlation says the time course is wrong at every grid point. So the
graded optic lobe is above the wiring floor on polarity by 0.065 with 39 types, on the
mechanism the plan named, and its temporal dynamics remain inaccurate. Camera registration and a temporal lamina
benchmark are prerequisites for interpreting an integrated visual pathway.

## Implementation and uncertainty

`polarity.signed_matrix` computes signed fractions of each postsynaptic type's input.
`polarity.polarity` follows light over `HOPS` and classifies summed influence.
`flicker` forces photoreceptors at `PEAK_HZ` times luminance.
`build_polarity.py` extracts ROI-mean filter lobes and flicker traces into `polarity.parquet`.
`print_score` compares blue polarity on types sampled at least `MIN_CELLS` times.

`graded.optic_lobe` takes the four-superclass induced graph.
`Model.run` updates conductance-based rate units in torch.
`fit` chooses `TAU_MS`, `V0_MV` and `GAIN` on `LAMINA` at `FIT_FREQS`.
`predict` evaluates 14 s and reports polarity, phase and modulation.
This local model remains outside the spiking kernel.

The 0.741 result uses 43 types. The common graded comparison uses 39 medulla-on types,
17 recorded ON and 22 OFF. Delta BA is `0.5*(3/17-1/22)=0.0655`.
Exact paired McNemar p is 0.625. It does not capture related types or animal-level uncertainty.
The label-permutation p value tests label association, not the proposed physiology.
Uncertainty of last-lobe labels and sensitivity to hop count remain unmeasured controls.

## Candidate validation design

The processed response array is about 3.51 GB. `ME0708_full_log_snap.xls` links cells and
animals. Multiple ROIs can belong to one cell; split evaluation by cell or animal, not ROI.
Spatial RF and temporal flicker comparisons should share one sensory and observation model.
Giving every type its own adjustable sensory input would confound the intended physiology test.

## Physiological motivation for graded units

[Mu, Ito, Bacon and Strausfeld 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3358351/)
describes graded medulla relays and nonspiking lobula outputs with narrow axons below
about 0.5 um, alongside spiking long-axon neurons.
[Groschner 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8891015/) constrains passive T4
responses near 5.3 GOhm without spikes in that preparation.
The historical graph census was 54.1% `ol_intrinsic` neurons, with 38% of contacts touching one.
A superclass census is not a proof that every member is nonspiking.
These recordings motivate heterogeneous transmission; the local flicker test must still
distinguish operating point, graded release and baseline-active spiking explanations.
