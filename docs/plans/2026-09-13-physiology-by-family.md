# Plan: physiology by cell family (to-do step 7c)

Research behind this: `research/missing-mechanisms.md` rows 1, 3, 5 and 6 with their sources,
`research/causal-propagation.md` "Results", the three failures 7b named, and
`docs/handoffs/2026-09-13-fly-or-fly-like-astra.md` sections 1, 2 and 4.

## Goal

Test the hypothesis the step carries: shared equations with measured differences between cell
families predict what identical parameters cannot. Two parts. First, the two per-neuron rules
already in `lif.Params` at identity, pinned from recordings of two families and never fit,
run through every frozen benchmark against `PARAMS`: does a measured rule fix a named 7b
failure and hold everywhere else without a refit. Second, the optic lobe against Currier and
Clandinin 2025: the wiring's committed prediction of each recorded type's response polarity
and the model class's prediction of its flicker response, scored per type. The outcome
decides what step 9 searches over.

## Decisions

- **`physiology.py` owns part one.** `VARIANTS`: `identical` is `reflexes.PARAMS`;
  `depression` sets `release` 0.22 and `tau_rec` 893 ms, Nagel, Hong and Wilson 2015's ORN
  to PN fit (retained fraction 0.78 per spike, recovery 893 ms), applied to every synapse;
  `size` sets `size_power` so the unitary ORN to PN EPSP at `PARAMS` reaches Nagel's 7 mV in
  the DM6 and VM2 PNs while the GF's stays at its 16,000-synapse anchor, `size_power(c)`
  printed with its derivation; `both` sets all three. `evaluate(c, p, seeds)` runs the gate
  on the real wiring, `heldout.score`, `waveform.predict` and `score`, and
  `propagation.evaluate` (real wiring and the two drugs, no nulls), and `main` prints one
  table: gate checks failed over six seeds, held-out mean balanced accuracy, intact GF R2 at
  r/v 40 and the LC4 decay, propagation balanced accuracy and Spearman, the IS-P misses, the
  pairs picrotoxin saturates, and the E-PG and P-EN2 ignition rates. One row per variant.
- **Nothing is fit.** Every number in a variant comes from a paper; every benchmark is a
  prediction. A variant that breaks the gate is reported as broken and still scored on the
  rest, since the question is what each mechanism buys and costs.
- **`propagation.evaluate(c, p, rec, seeds)` is the refactor.** The scorer's numbers as a
  dict, with `print_score` reading it, so the variant table and `python propagation.py` are
  one code path.
- **`polarity.py` owns part two.** The wiring's polarity prediction per optic-lobe type: the
  signed type-to-type input-fraction matrix from `connectome.load()`, photoreceptors R1-R6,
  R7 and R8 as the source with polarity +1 (more light, more histamine), propagated over one
  to four synapses with each hop attenuated by its input fraction, the sign of the sum as the
  type's polarity. A two-inversion path (photoreceptor, L1, Mi1) reads ON, as the fly does.
  `flicker(c, p, freq, seeds)` runs the LIF with every photoreceptor forced at a rate
  following Currier's full-field sinusoid, 2 s grey, 10 s at 0.1, 0.5, 1 or 2 Hz, 2 s grey,
  and reads each type's rate per 200 ms bin. The pre-registered class prediction: every
  photoreceptor is histaminergic onto a lamina that rests silent, so the LIF transmits
  nothing and every type reads zero; the polarity model is the wiring's answer.
- **Scores.** Polarity: agreement of the predicted sign with the recorded sign of the centre
  temporal filter's last lobe, over the types Currier sampled three or more times, balanced
  over ON and OFF, against a null that shuffles type labels of the signed matrix. Flicker:
  the fraction of recorded types the LIF modulates at all, and for any it does, the phase
  against the 0.1 Hz luminance.
- **`build_polarity.py` builds the targets.** Downloads `ALL_RESPONSES.npy` and the ROI log
  from Dryad into `data/currier-2025/`, groups ROIs by cell and type, and writes
  `polarity.parquet`: per type, the cell count, the last-lobe sign and peak z of the blue
  and UV centre filters, and the four flicker traces. Prints the ROI, cell and type counts
  and how many types match a MaleCNS type name.
- **Prediction before results.** The polarity table for every optic-lobe type with a recorded
  name candidate is written to the research note and committed before `build_polarity.py`
  opens the npy. Part one has no fit, so its predictions are the run itself.
- **Rejected.** A per-type baseline rate, a conductance-based synapse and a graded optic lobe:
  step 9 mechanisms, and this step is their target list. Fitting `size_power` or `release` on
  any benchmark. Using Currier's spatial receptive fields, which need the retinotopic input
  step 8 does not have. Gouwens and Wilson 2009 as a pin: it gives PN input resistance and
  passive constants but no unitary EPSP or f-I number the model reads.

## Success criteria

- `python physiology.py` prints the variant table on six seeds; every cell in it comes from a
  run this session, logged under `data/physiology.log`.
- `research/physiology-by-family.md` records per variant what it fixed and what it broke,
  with the numbers, and the verdict on the hypothesis: whether a measured per-family
  difference predicted something identical parameters did not, at no cost elsewhere.
- `research/optic-lobe-polarity.md` holds the committed polarity table in a commit before
  `build_polarity.py` exists, then the score, the null and the LIF flicker result.
- `to-do.md` 7c reads Done and step 9's search space is rewritten from the results.
  `CLAUDE.md` and `architecture.md` list the new modules and gates. Traps appended.

## Banned shortcuts

- No parameter in a variant is chosen by looking at a benchmark.
- No change to `PARAMS`, the encoder, `propagation.TYPES` or any pinned number.
- The polarity prediction does not change after the commit that holds it.
