# Original causal-propagation prediction

Historical step 7b, current-based Shiu model at gain 0.8, before numeric response CSVs were read.
Qualitative paper findings had already been read. The full matrix is retained.
`inf` and `nan` preserve historical output conventions; they are not biological data.
See [protocol](propagation-protocol.md) and [evaluation](propagation-results.md).

## Original committed matrix

Written before any result file was opened. `python -m learn2fly.validation.propagation` at `reflexes.PARAMS`,
`SPIKES_PER_PULSE` 1, six seeds, on the 63 mapped pairs of the 76 in Supplementary file 1
(45 withheld, 13 training, 5 self). Spikes per post cell from train onset to 1 s after the
train, the seed mean, with the SD at 20 pulses. "Pre ignites" is the fraction of that pre
type's 30 runs whose network was still above 0.5 Hz at the end of the run. The drug columns
are the blocked response over the intact one at 20 pulses; `inf` is the historical cap marker,
not measured infinity or indefinite persistence. Log: `data/propagation-predict.log`.

| pre | post | split | 1 | 5 | 10 | 20 +- SD | 30 | 5/20 | 10/20 | pre ignites | mecamylamine | picrotoxin |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AMPG-E | E-PG | withheld | 0.05 | 0.14 | 0.14 | 0.45 +- 0.36 | 0.85 | 0.32 | 0.31 | 0% | 0.26 | inf |
| CreL-N2 | P-F3N2v | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| Delta7 | E-PG | training | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| Delta7 | IS-P | training | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| Delta7 | P-EG | training | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| Delta7 | P-EN1 | training | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| Delta7 | P-EN2 | training | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| Delta7 | P-F1N3 | training | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| Delta7 | P-F3N2d | training | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| Delta7 | P-F3N2v | training | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| Delta7 | PF-LCre | training | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| E-PG | AMPG-E | withheld | 0.84 | 2.04 | 4.82 | 7.19 +- 0.43 | 10.57 | 0.28 | 0.67 | 3% | 0.00 | inf |
| E-PG | Delta7 | withheld | 1.07 | 4.47 | 9.57 | 16.73 +- 0.55 | 25.10 | 0.27 | 0.57 | 3% | 0.00 | inf |
| E-PG | E-PG | self | 1.28 | 5.72 | 12.26 | 21.79 +- 0.84 | 32.63 | 0.26 | 0.56 | 3% | 0.93 | inf |
| E-PG | GB-Eo | withheld | 2.58 | 8.46 | 20.92 | 31.04 +- 1.94 | 46.00 | 0.27 | 0.67 | 3% | 0.00 | inf |
| E-PG | GL-N1 | withheld | 1.42 | 3.25 | 10.42 | 10.54 +- 2.07 | 14.83 | 0.31 | 0.99 | 3% | 0.00 | inf |
| E-PG | IS-P | withheld | 0.04 | 0.02 | 0.65 | 0.01 +- 0.01 | 0.01 | 3.00 | 121.00 | 3% | 0.00 | inf |
| E-PG | P-EN1 | withheld | 0.20 | 0.18 | 0.37 | 0.22 +- 0.17 | 0.23 | 0.85 | 1.69 | 3% | 0.00 | inf |
| E-PG | P-F1N3 | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 3% | nan | nan |
| E-PG | P-F3N2d | withheld | 0.00 | 0.00 | 0.00 | 0.03 +- 0.02 | 0.04 | 0.14 | 0.14 | 3% | 0.00 | inf |
| E-PG | P-F3N2v | withheld | 0.00 | 0.00 | 0.59 | 0.00 +- 0.00 | 0.00 | nan | nan | 3% | nan | nan |
| E-PG | PF-LCre | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 3% | nan | nan |
| GB-Eo | E-PG | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| GB-Eo | GB-Eo | self | 0.79 | 4.42 | 9.25 | 20.42 +- 1.66 | 31.00 | 0.22 | 0.45 | 0% | 1.00 | 1.00 |
| GL-N1 | GL-N1 | self | 0.79 | 4.42 | 9.25 | 20.42 +- 1.66 | 31.00 | 0.22 | 0.45 | 0% | 1.00 | 1.00 |
| GL-N1 | L-Ei | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| GL-N1 | L-Em | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| GL-N1 | P-EN1 | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| GL-N1 | P-EN2 | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| GL-N1 | P-F1N3 | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| GL-N1 | P-F3N2d | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| GL-N1 | P-F3N2v | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| IS-P | Delta7 | withheld | 0.00 | 0.67 | 0.81 | 1.60 +- 1.09 | 1.98 | 0.42 | 0.51 | 0% | 0.00 | inf |
| IS-P | E-PG | withheld | 0.00 | 0.63 | 0.88 | 1.77 +- 1.20 | 2.32 | 0.36 | 0.50 | 0% | 0.00 | inf |
| IS-P | P-EN1 | withheld | 0.00 | 0.36 | 0.52 | 0.97 +- 0.68 | 1.37 | 0.37 | 0.53 | 0% | 0.00 | inf |
| IS-P | P-F1N3 | withheld | 0.00 | 0.00 | 0.00 | 0.01 +- 0.00 | 0.01 | 0.33 | 0.42 | 0% | 0.00 | inf |
| IS-P | P-F3N2d | withheld | 0.00 | 0.07 | 0.11 | 0.19 +- 0.06 | 0.27 | 0.38 | 0.60 | 0% | 0.00 | inf |
| IS-P | P-F3N2v | withheld | 0.00 | 0.13 | 0.44 | 0.74 +- 1.31 | 0.77 | 0.18 | 0.60 | 0% | 0.00 | inf |
| IS-P | PF-LCre | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| L-Ei | E-PG | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| L-Ei | L-N3 | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| L-N3 | WL-L | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| P-EG | GB-Eo | withheld | 1.00 | 5.00 | 10.00 | 20.00 +- 0.00 | 30.00 | 0.25 | 0.50 | 0% | 0.00 | inf |
| P-EG | GL-N1 | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| P-EG | P-EN1 | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| P-EN1 | E-PG | training | 0.72 | 1.93 | 3.60 | 6.68 +- 0.53 | 10.10 | 0.29 | 0.54 | 0% | 0.00 | inf |
| P-EN1 | GL-N1 | training | 1.54 | 6.88 | 13.62 | 26.75 +- 1.90 | 41.08 | 0.26 | 0.51 | 0% | 0.00 | inf |
| P-EN1 | P-EG | training | 0.32 | 0.71 | 1.21 | 2.04 +- 0.37 | 3.15 | 0.35 | 0.60 | 0% | 0.00 | inf |
| P-EN1 | P-EN1 | self | 1.10 | 6.17 | 12.15 | 23.46 +- 2.14 | 35.88 | 0.26 | 0.52 | 0% | 0.87 | inf |
| P-EN1 | P-EN2 | training | 0.02 | 0.02 | 0.02 | 0.02 +- 0.02 | 0.02 | 1.00 | 1.00 | 0% | 0.00 | inf |
| P-EN2 | P-EN1 | withheld | 0.44 | 0.18 | 0.40 | 0.49 +- 0.67 | 0.62 | 0.37 | 0.81 | 23% | 0.00 | inf |
| P-F1N3 | GL-N1 | withheld | 0.00 | 0.42 | 0.42 | 2.75 +- 2.32 | 3.75 | 0.15 | 0.15 | 0% | 0.00 | inf |
| P-F1N3 | PF-LCre | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| P-F3N2d | GL-N1 | withheld | 0.00 | 0.71 | 1.62 | 2.50 +- 4.31 | 4.29 | 0.28 | 0.65 | 0% | 0.00 | inf |
| P-F3N2d | PF-LCre | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| P-F3N2v | CreL-N2 | withheld | 0.00 | 0.12 | 0.29 | 0.62 +- 0.61 | 0.83 | 0.20 | 0.47 | 0% | 0.00 | inf |
| P-F3N2v | GL-N1 | withheld | 0.00 | 2.00 | 3.62 | 6.88 +- 4.87 | 10.88 | 0.29 | 0.53 | 0% | 0.00 | inf |
| PF-LCre | L-Ei | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| PF-LCre | PF-LCre | self | 0.88 | 4.92 | 10.29 | 20.64 +- 1.59 | 30.54 | 0.24 | 0.50 | 0% | 1.00 | 1.00 |
| PF-LCre | WL-L | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| S-P | P-EN1 | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| S-P | P-F3N2v | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |
| S-P | PF-LCre | withheld | 0.00 | 0.00 | 0.00 | 0.00 +- 0.00 | 0.00 | nan | nan | 0% | nan | nan |

What the matrix says, read before the results:

- E-PG's targets are Delta7 (16.7 spikes per cell at 20 pulses), ER6 (31.0), GLNO (10.5),
  EL (7.2), and almost nothing else: IS-P 0.01, P-EN1 0.22, P-F3N2d 0.03, P-F1N3, P-F3N2v and
  PFL1 zero. The PB is sparse under E-PG here, and E-PG to P-EN1 is below any threshold,
  both as the paper's text reads. E-PG to GL-N1 and E-PG to GB-Eo are the two the text does
  not name; the wiring says both are large.
- P-EN1 drives E-PG (6.7), GLNO (26.8) and P-EG (2.0); IS-P drives Delta7, E-PG and P-EN1 at
  1 to 2 spikes per cell and the PFN types under 1. Every glutamatergic and GABAergic pre
  type, Delta7, S-P, GL-N1, the ring types and L-N3, propagates nothing, the pre-registered
  miss: the recorded Delta7 to P-EN1 excitation will score as absent.
- The seed SD is a tenth of the mean or less on the strong pairs and comparable to it on the
  weak ones (IS-P to P-F3N2v 0.74 +- 1.31).
- Dose: the strong pairs are near linear in pulse count, 0.26 to 0.35 at 5 of 20 and 0.5 to
  0.67 at 10 of 20, so the model predicts no saturation at 20 pulses where the paper reports
  it.
- The E-PG train ignites the whole brain on 1 run of 30 and the P-EN2 train on 7 of 30, the
  bistable state of `research/validation/taste-path.md`; an ignited run counts every post
  type.
- Mecamylamine removes every propagated response: 0.00 on every pair with an intact response,
  the self pairs at 0.87 to 1.00. Picrotoxin saturates the brain under every cholinergic pre
  type except PFL1 (the E-PG, P-EG, P-EN, IS-P and PFN trains all pass the spike cap), and
  changes nothing under the inhibitory pre types. So the model predicts every mecamylamine
  ratio well below 1 and every picrotoxin ratio far above 1, including the E-PG-presynaptic
  pairs, where "unmasking" is predicted as saturation.

## Prediction limits

These drug columns used 20 pulses and full transmitter deletion.
They do not implement the later 30-pulse retained-GABA approximation.
The inhibitory failures were predicted from silent rest.
Anticipating a failure is not successful reproduction of that physiology.
Dose linearity, E-PG sparsity and IS-P failures remain readable from this matrix.
Later scores must identify their changed observation model.
