# Causal-propagation results by model version

[Protocol](propagation-protocol.md) defines the readout.
The [original matrix](propagation-predictions.md) remains unchanged.
These versions use different model dynamics and drug/readout implementations.

## Step 7b evaluation

`python -m learn2fly.build.build_propagation` (70 pairs in `stats_per_pair.csv`, 57 map: 39 overlapping, 13
non-overlapping, 5 self; 6 of the 76 design pairs have no result), then `python -m learn2fly.validation.propagation
--fit` and `python -m learn2fly.validation.propagation`, `data/propagation-fit.log` and `data/propagation.log`.

The fit is flat. On the 10 excitatory-or-none training pairs every `SPIKES_PER_PULSE` in the
grid gives balanced accuracy 0.667 and Spearman 0.307, since the responses scale with the
stimulation and the ranks do not move, so the tie keeps the committed 1. `CALCIUM` is 0.0715
integNorm per spike per cell, the self pairs' median 1.43 over 20 spikes, and `THRESHOLD`
0.312. The threshold cannot reproduce `signif1`: significant pairs run from integNorm 0.027
to 6.9 and non-significant ones up to 0.21, because the paper's call also weighs the
between-fly correlation.

Withheld, 40 pairs with a recording, 32 excitatory or none:

| model | balanced accuracy | Spearman |
|---|---|---|
| LIF at PARAMS | 0.658 | 0.582 |
| mixed null | 0.636 | 0.166 |
| within-type null | 0.658 | 0.607 |
| synapse count per post cell | 0.589 | 0.496 |

The LIF is above the synapse-count model and the mixed null on balanced accuracy, by one
pair over the null, and ties the within-type null, which also matches its Spearman: these results provide type-level evidence without establishing individual-wiring fidelity. The mixed null keeps the E-PG to ER6, E-PG
to GLNO and P-EG to ER6 responses at full size, since those post types are small and the
block shuffle leaves their in-strength, and loses E-PG to Delta7 and every IS-P response,
which is where its Spearman goes.

What holds: E-PG to Delta7, ER6 and GLNO, P-EG to ER6, the sparse PB under E-PG (IS-P, P-EN1,
the three PFN types and PFL1 all under threshold, recorded not significant, so the
E-PG-presynaptic claim is 6 of 7 with the 7th an inhibitory pair), and 17 of the 18 recorded
non-responses.

What fails, in order of size:

- IS-P onto the PB columnar types: five recorded responses, P-F3N2d the largest in the
  withheld set at 2.57, E-PG 0.58, P-EN1 0.97, P-F1N3 0.49, P-F3N2v 0.055, predicted at
  0.0004 to 0.13, 5 to 200 times too small in the observation model's units. IS-P has 48 to 55 synapses per PFN cell and 51
  per P-EN1 cell, so 31 cells firing together put about 5.7 mV of peak drive on a cell with
  a 7 mV threshold; the model sits just under. These cells have 1,100 to 2,300 input
  synapses against the GF's 16,000 the per-synapse strength is anchored to, so the size
  rule at identity is the first suspect. IS-P to E-PG has one synapse per E-PG cell and
  still responds in the fly.
- The recorded inhibition, eight withheld pairs, all predicted 0, the pre-registered miss.
  GL-N1 to L-Ei is recorded as excitation from a GABAergic type and is also 0.
- AMPG-E to E-PG: recorded 0.027 and significant, predicted 0.032, the same size, below the
  threshold. E-PG to AMPG-E: predicted 0.51, recorded 0.027 and not significant. EL is
  octopaminergic here.
- Dose: the model is near linear in pulse count, 0.27 at 5 of 20 and 0.5 to 0.67 at 10 of
  20 (E-PG to GLNO 0.99, one ignited run), where E-PG to Delta7 and P-EG to ER6 saturate by
  10 pulses in the fly (0.97, 1.56) and E-PG to ER6 does not (0.45).

Drugs, 20-pulse prediction against runs mostly at 30 pulses:

- Mecamylamine, 13 mapped pairs: predicted 0 on every pair with an intact response. Recorded
  0.02 to 0.43 on ten pairs (E-PG to Delta7 0.02, GLNO 0.19, ER6 0.40; P-EN1 to E-PG 0.23; IS-P
  to P-EN1 0.43), and above 1 on three: IS-P to P-F1N3 1.04, P-EG to ER6 1.22, P-EN1 to GLNO
  1.95, from 3 to 4 flies each. Right side of 1 on 10 of 13.
- Picrotoxin, 13 mapped pairs: the model saturates under every cholinergic pre type and EL,
  reported as capped, using the historical infinity marker, on seven pairs, and changes nothing under the inhibitory pre types, 0 over
  0 on 6. Recorded 0.03 to 0.90 on all 13, negative on two: the fly's responses shrink or
  hold under picrotoxin, the inhibitory dips halve (GL-N1 to P-EN1 0.57, P-EN2 0.56), and
  nothing unmasks under E-PG (IS-P 0.12, P-EN1 -0.26, P-F1N3 0.44). Right side of 1 on 0 of 13.

The original acceptance criterion required higher balanced accuracy than both references
and the correct direction on every drug pair. The first held narrowly; the second failed.
Full inhibitory-transmitter deletion is broader than picrotoxin.
Caps show instability under that intervention, not infinite firing or one identified missing stabilizer.

## After 8a

The readout, the censoring and the drugs changed; the model and the stimulation did not.
`python -m learn2fly.validation.propagation --fit` and `python -m learn2fly.validation.propagation` at `PARAMS`, six seeds,
`data/propagation-fit-8a.log` and `data/propagation-8a.log`.

- **The readout saturates.** Predicted integNorm is `A s / (s + s_half)` over `s` spikes per
  cell, fit on the five self pairs at all five pulse counts, 25 points: A 2.86, s_half 21.9
  spikes per cell, R2 0.56. The self curves saturate at different heights (E-PG 32 spikes at
  30 pulses reads 1.4 integNorm, P-EN1 36 spikes 2.3), and one amplitude for every indicator
  expression is what the 0.56 says. `THRESHOLD` refit on the training pairs: 0.456.
  `SPIKES_PER_PULSE` stays 1: at 0.5, 1, 2 and 4 the training balanced accuracy is 0.667 and
  the Spearman 0.307 every time, R2 0.59, 0.56, 0.51, 0.53, so the self curves cannot separate
  the spikes a pulse forces from the half point, as the plan said.
- **The withheld score is unchanged**, balanced accuracy 0.658 and Spearman 0.582, the mixed
  null 0.636 and 0.166, the within-type null 0.658 and 0.607, the synapse count 0.589 and
  0.496: a monotone readout with a refit cut moves no rank and no call. IS-P onto the PB
  columnar types is still 5 to 100 times too small in the readout's units (IS-P to P-F3N2d
  0.024 against 2.57).
- **Nothing is infinite.** A run past a cap keeps its records and prints as `> x`. The E-PG
  train ignites the brain on 1 of 30 intact runs as before, now as a censored count on that
  seed rather than an infinity over the pair.
- **Picrotoxin at the GABA-B share still explodes the brain.** Keeping 0.43 of every GABA
  weight and none of glutamate, at the recorded 30 pulses, every cholinergic and the EL train
  is censored: E-PG, P-EG, P-EN1, P-EN2, IS-P, the three PFN types and AMPG-E, 100% of runs,
  so every picrotoxin ratio on a responding pair is a bound above 2 to 9,000 where the fly's
  ratios are 0.03 to 0.90. The inhibitory pre types are unchanged at 0. The full deletion,
  its own row, censors the same nine pre types and none of the inhibitory ones. A retained fast-weight fraction does not test metabotropic GABA-B dynamics.
  The result identifies a stability failure in this intervention model.
- **Mecamylamine is unchanged**: 0 on every propagated pair, self pairs at 0.86 to 1.00;
  recorded 0.02 to 0.43 on ten pairs and above 1 on three.

The dose ratios at 5 and 10 of 20 pulses are the same spike counts as before, near linear;
the readout's saturation enters only through the absolute integNorm.

## After 8d

`python -u propagation.py` at the step-8 `PARAMS`, six seeds, `data/propagation-8d.log`, the
conductance class from its baseline. The inhibitory-pair prediction and the score are in one
run, so this is a score, not a committed prediction.

- **Withheld pairs:** balanced accuracy 0.656 and Spearman 0.450 against the mixed null's
  0.500 and 0.004, the within-type null's 0.656 and 0.492, the synapse count's 0.589 and
  0.496. The LIF is above both references by a wider margin than at 7b, because the mixed
  null lost its responses at this gain while the real wiring kept E-PG to Delta7 (19.8
  spikes per cell at 20 pulses), E-PG to ER6 (29.5) and P-EG to ER6.
- **The nine recorded inhibitory pairs, and GL-N1 to L-Ei, read 0:** at gain 0.049 the post
  types are silent at baseline, so a suppression has nothing to take away. Suppressibility
  needs a baseline that fires the central-complex types, which this gain does not.
- **Nothing is censored intact or under a drug.** Picrotoxin at the GABA-B share leaves the
  brain under its cap: E-PG to Delta7 reads 33.7 against 27.1 intact, ratio 1.24, and E-PG to
  ER6 1.18. Neither pair has a recorded picrotoxin ratio; 0.02 and 0.40 are their recorded
  mecamylamine ratios, not picrotoxin's under the corrected drug-column reading. The recorded picrotoxin pairs that the model
  also responds on are E-PG to P-EN1, model 2.27 against -0.26, and IS-P to Delta7 against
  -0.17, so the sign disagreement is real on those, and the comparison is still between a
  baseline-subtracted spike ratio and a baseline-normalised fluorescence integral under a drug
  that raises the baseline; the per-run CSV carries baseline and unnormalised integral columns,
  so the observation model can be checked before the network is. Mecamylamine removes every
  propagated response, as before.
- **The deletion censors one seed in six for every pre type, inhibitory ones included:** that
  seed's baseline ignites on its own (the gate's rest check, 0.52 Hz on seed 2), so the
  stress test reads the baseline's instability, not the train's.
- IS-P onto the PB columnar types is 0 to 0.02 spikes per cell, the same miss as 7b at a
  different gain; the E-PG train ignites 10% of runs, P-EN2 7%.

## Frozen conductance model, 15a phase B

`data/physiology-15a-B.log`, `python -m learn2fly.validation.physiology`, gain 0.0565, six seeds.
Withheld balanced accuracy 0.699, Spearman 0.475. Three IS-P columnar pairs are missed.
Picrotoxin censors six of six seeds. Intact E-PG and P-EN2 trains ignite no runs,
against step 8d's 10% and 7%. Quiet intact activity does not imply correct pharmacology.

`data/physiology-step3.log` later records BA 0.723 and Spearman 0.529,
with three IS-P misses and picrotoxin still censored on six seeds.
The [current scorecard](status.md) owns the latest model identity and joint results.

## Comparison limits

Binary accuracy can stay fixed while rank agreement worsens.
The initial LIF-over-mixed-null margin was one pair, without an independent null-graph spread.
Stimulus seeds do not supply graph uncertainty.
A type-null tie and success on 17 of 18 nonresponses do not validate transmission magnitude.
Rows used to choose subsequent mechanisms are development evidence after that use.
