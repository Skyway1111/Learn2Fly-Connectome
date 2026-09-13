# Plan: causal propagation (to-do step 7b)

Research behind this: `research/causal-propagation.md`, the experiment, the files and the
type mapping. `docs/handoffs/2026-09-13-fly-or-fly-like-astra.md` section 2, why this is the
fly's Randi experiment. `research/gf-waveform.md`, the two questions 7a left open.

## Goal

The wiring's second committed prediction, at a circuit the gate never touched. The frozen
model, `reflexes.PARAMS`, is stimulated as Franconville 2018 stimulated the central complex,
one cell type at a time, and predicts which of the tested types respond, how strongly, how
the response grows with pulse count and what each drug removes. The withheld pairs and every
drug condition are scored against the recording, against a synapse-count model and against
both nulls. If the wiring predicts propagation as weakly as the worm's did, this is where it
shows, and the diagnosis runs sign, baseline activity, electrical coupling, then the wireless
layer.

## Decisions

- **`propagation.py` owns the benchmark.** `TYPES`, the Franconville-to-MaleCNS mapping with
  a confidence per row, from the research note; `PULSES = (1, 5, 10, 20, 30)`; `train(n)`,
  one `Stimulus` per pulse, 2 ms wide at 30 Hz, on every cell of the pre type on both sides,
  since the light was full field; `predict(c, p, pairs, seeds)`, one run per pair, pulse
  count and seed, 500 ms before the train and 1,500 ms after; `respond`, the post type's
  spikes per cell from train onset to 1,000 ms after its end; `score`; `main`. Six seeds.
- **The stimulation has one number.** `SPIKES_PER_PULSE`, the expected spikes a 2 ms
  CsChrimson pulse forces per cell, as a Poisson rate over the pulse. Fitted once on the
  training pairs, below.
- **The observation is pinned on self-stimulation.** A self pair's post cells are its
  stimulated cells, so their spike count is `SPIKES_PER_PULSE` times the pulse count exactly,
  and the recorded self-pair `integNorm` at 20 pulses gives the dF/F per spike per cell,
  `CALCIUM`, one number, from pairs that test no connection. A pair's predicted `integNorm`
  is `CALCIUM` times its post spikes per cell. No calcium kinetics: the recorded integral runs
  to the peak and the count runs to 1 s after the train, the same window at this resolution.
- **Responding is a threshold on the prediction.** `THRESHOLD` on predicted `integNorm`,
  fitted on the training pairs against `signif1`. Two fitted numbers in total, no per-pair
  and no per-type parameter.
- **Training and withheld, declared now.** Training: the self-stimulation pairs and every
  pair whose pre type is Delta7 or P-EN1, the two pre types with the most partners and both
  signs. Withheld: everything else, so every E-PG-presynaptic pair, the sparse-PB claim; every
  ring, IS-P, S-P and LAL-NO pair; and all drug runs.
- **Drugs are edges removed.** `connectome.blocked(nts)` zeroes the out-weights of neurons
  whose `nt` is in the set and shares `ptr` and `post`, like `silenced`. Mecamylamine is
  `{"acetylcholine"}`, picrotoxin `{"gaba", "glutamate"}`, since picrotoxin blocks GluCl too.
  The prediction per drug pair is the ratio of the blocked to the intact response; the
  recording's is the median `integNorm` 6 to 11 minutes into the drug over the 4 minutes
  before. Unmasking under picrotoxin is the same run read on the E-PG-presynaptic pairs.
- **Inhibition at silent rest is pre-registered as a miss.** The model rests at zero spikes,
  so no pair can show a dip. The recorded inhibitory pairs, ring to E-PG, GL-N1 to P-EN,
  Delta7 to P-F3N2v, are scored and will fail. That is the named failure a baseline-activity
  mechanism in step 9 must fix, and its prediction is fixed here: those pairs flip sign while
  the excitatory pairs' scores do not move.
- **Scores.** On the withheld pairs, excitatory or none: balanced accuracy of `THRESHOLD`
  against `signif1`, and Spearman of predicted against recorded `integNorm` at 20 pulses.
  Dose response: for pairs both call responding, the ratio of the 5 and 10 pulse responses to
  the 20 pulse one, against the recorded saturation. Drugs: predicted against recorded ratio
  per drug pair. Inhibitory pairs: listed with their predicted sign.
- **Reference models, run on the same split.** A synapse-count model: the pre type's
  synapses per post cell, thresholded, fitted like `THRESHOLD`. The LIF earns its place by
  beating it on the withheld pairs. The mixed null, the wiring claim, and the within-type
  null, which keeps every type-to-type count and says whether the assay sees below the type.
- **The prediction is committed before the results are opened.** The named findings in the
  text were read while planning and are in the research note. Unopened: every number, the
  full matrix, the dose curves and the drug ratios. Order of work: `propagation.py` predicts
  every tested pair among the mapped types from Supplementary file 1, the design, with
  `SPIKES_PER_PULSE` at 1 and `THRESHOLD` unfitted; the table goes into the research note and
  is committed; then `build_propagation.py` opens the CSVs and the two numbers are fitted on
  the training pairs. `PARAMS` and the encoder do not move.
- **`build_propagation.py` builds the targets.** Downloads `stats_per_pair.csv`,
  `stats_per_run.csv`, the two drug CSVs, `LinesAndTypes.csv` and Supplementary file 1 into
  `data/franconville-2018/` and writes `propagation.parquet`: one row per pair, pulse count
  and condition with `integNorm`, `distanceNorm`, `signif1`, `expType`, `n`, and the MaleCNS
  types the pair maps to or none. Prints the counts: 70 pairs tested, how many map, of those
  overlapping, non-overlapping and self, and the drug runs per pair.
- **Mapping is settled before scoring.** The low-confidence rows are resolved from Hulse
  2021's crosswalk and ring nomenclature before `build_propagation.py` runs, and the mapping
  never changes after. Unmapped types drop their pairs and the count is printed.
- **Rejected.** A calcium kernel with a fitted decay, because the integral-to-peak needs
  none. A background rate to make inhibition visible, because that is a step-9 mechanism and
  this benchmark is its target. Mapping LAL interneurons by their PFL3 input. A per-type
  stimulation strength, because CsChrimson expression per line is not measured. Fitting on
  a random split, because a declared structural split is auditable.

## Success criteria

- `python build_propagation.py` exits 0 and prints the counts above; the parquet holds every
  tested pair with its mapping.
- `research/causal-propagation.md` holds the committed matrix, predicted response per mapped
  pair at 20 pulses with its seed SD and the dose ratios, in a commit before
  `build_propagation.py` exists.
- `python propagation.py` prints per withheld pair the predicted and recorded `integNorm`,
  `signif1` and the model's call; the balanced accuracy and Spearman for the LIF, the
  synapse-count model and both nulls; the dose ratios; the drug ratios; the inhibitory list.
- Verdict recorded in the note: whether the LIF beats the synapse-count model and the mixed
  null on the withheld pairs, what the E-PG-presynaptic pairs say against the sparse PB, and
  what the drug and unmasking runs say. Passing 7b: the LIF above both on balanced accuracy,
  and the drug ratios on the right side of 1 for every drug pair.
- `CLAUDE.md` lists `propagation.py` and `build_propagation.py` under Code and Gates, and
  `connectome.blocked` under `connectome.py`. `architecture.md` has the benchmark beside the
  GF waveform. `to-do.md` 7b reads Done and names the next step. Traps appended.

## Banned shortcuts

- After the prediction commit: no change to `TYPES`, `PULSES`, the windows, `PARAMS` or the
  split.
- `SPIKES_PER_PULSE` and `THRESHOLD` are fitted on the training pairs only, once.
- No number from the results CSVs enters the note before the commit that holds the matrix.
- A pair the model gets wrong is a finding, never a reason to move a type between the mapped
  and unmapped sets.
