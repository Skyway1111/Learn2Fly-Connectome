# Step 19A: the old/new/lure baseline

Execution plan for [to-do 19A](../../to-do.md). The benchmark's contract is
[experiments](../../research/learning/experiments.md#the-continual-learning-benchmark), and the
review's is [section 8](../../research/validation/research-review-2026-09-17-source.md).
Record: `research/learning/benchmark.md`. Instrument: `learn2fly/learning/benchmark.py`.

## Goal

The frozen rule's acquisition, discrimination and failure modes, measured on one stream run by
uninterrupted individuals through a fixed calibrated readout of neural output, beside five
controls on the same stream at declared budgets.

## Decisions

| Decision | Choice and reason |
|---|---|
| The output's level | 13A solved its level at the rule's silent start. At the tonic rest, w* 3.27, that level reads Hige's Fig 4H CS+ at 998 pC against his 245 on a probe of 2026-09-18. The level is re-solved on the same development row in this preparation, TONIC with the rule at rest and APL weight `loop.APL_AT`: about 2.0, where MBON05 fires 2.3 to 3.9 evoked spikes per odour trial. `benchmark.REST_LEVEL` is declared from the block's own solve, and Hige's held-out bars print at it. 13A's literal level at the rest is a bracket arm |
| Preparation | `kenyon.FRAME`, the 15 MOhm loading control, Turner's dilution through the dose model, and `learning.TONIC` from a 120 s run-in with the rule at its measured rest. No weak stream is imposed. The weak population is the odour's own and prints as a population |
| Cues | Bank names. A is `4O:1M`, the similar lure `1O:4M`, Chen's pair, and B `pentyl acetate`. A's components, 3-octanol and 4-methylcyclohexanol, are never load cues. One seed orders the other 20 bank odours into 16 load cues, 3 novel lures and 1 context odour. A cue's read set is its Turner-called cells at its dilution |
| Outcomes | Two commanded reinforcers on both hemispheres: reward on PAM08 and PAM07, gamma-4, and punishment on PPL101, gamma-1 and pedc. Each episode is `learning.RECORD`'s four 16-spike bursts from +200 ms. Commanded reinforcement is the labelled diagnostic stage. Punishment is B's one episode per individual, and its delivery prints under the welfare policy. The reversal and the load stream are appetitive |
| Fixed readout | Aso 2014b: MBON-g4>g1g2, MBON05, is glutamatergic and drives avoidance; MBON-g1pedc>a/b, MBON11, is GABAergic and drives attraction. y is a type's evoked spikes summed over both hemispheres' cells. d is -z05 + z11, standardized. z and the standardization come from a separate naive cohort, seeds from 1000, reading all 25 bank odours once per arm. The choice probability is Phi(d), and a test is called where abs(d) exceeds 1 |
| The learned index | Every arm runs a frozen-plasticity twin: the same rule at the same start with both gains zero, on the same stimuli and seeds, so the rasters match. Delta d is d(live) - d(twin) per individual and test. The twin's own d is the non-learning bias |
| The stream | One schedule drives the network and every comparator. Adversarial: naive tests of A, lure and B; A + reward; lure; A; B + punishment; B, A, lure; probes; B + reward four times, B tested after each; A; A alone six times; A; 10 min of background; A. Load: 16 cues + reward, each tested once; probes at loads 1, 2, 4, 8 and 16; a final test of every cue, oldest first. A test is one trial and a write |
| Probes | Snapshot branches, one cue per branch, on keyed rasters, labelled diagnostic and never retrievals. They read A, the lure and B at Turner's dilution and a decade either side, with the background off, and with a context odour a decade below Turner's as continuous PN drive. At each load they read every learned cue, A, B, the lure and the novel lures |
| Probe placement, added after the first attempt | The first attempt probed after B's punishment, where A's index was 0.05, so every A ratio divided by nearly zero. A and the lure are probed after A's acquisition and B after B's. A probe ends at its head, `learning.Runner.trial(whole=False)`, since its fork is discarded; the stream's reads do not move |
| The code table, added after the headline | Each readout type's share with A counts the compartments its outcome writes, `benchmark.WRITES`, over both cells, in its own `codes` block. The headline's table counted MBON11's gamma-4 contacts |
| Arms | candidate: REST_LEVEL and `RULE`, both sections. Retuned slow rule: `bank.column_rule(bank.SLOW_MS)` at its closed-form rest, both sections. Variable: the candidate with each presentation's dilution drawn at 0.3 decade SD, one pulse shared by the individuals as from one olfactometer, adversarial section. Frozen level: `lif.ROUTES`, the reference arm, adversarial. 13A's level at the rest, adversarial |
| Comparators on the schedule | Shen 2023 through `interference.Fly` with two outputs, and the coupled store through `bank.Cascade` with two stores at both `bank.sizings`, read the called codes. Springer and Nawrot 2021 runs their equations and constants on this model's PN rates per glomerulus. A comparator's signal is its own approach read, normalized to A's acquisition. Context, background and jitter rows are n/a for a learner without that input |
| Individuals | 12 per arm. The 95% interval is a percentile bootstrap over individuals, 10,000 draws on one seed. Every individual's Delta d prints for the named tests |
| Loop convergence | The candidate's first pairing and test run at 2 ms, at 10 ms on the host and at the device block, and the cued gamma-4 strength, MBON05's spikes and the delivered pulses are compared |
| Four axes | Each A test prints its elapsed time, reads of A, later associations and background. The stream confounds them, and 9R varies them apart |

## Shape

`learn2fly/learning/benchmark.py` is the one home: the constants; `Runner(retention.Runner)`
with the trial's outcome DANs and an optional context drive; `schedule() -> list[Step]`;
`codes(...)`, the read sets and PN rates per cue key; `run(...) -> pd.DataFrame`, one session
over the schedule with its probes; `calibrate(...) -> Readout`; `learned(live, twin, readout)`;
the `Shen`, `Store` and `Springer` learners, each with `trial(code, us) -> float`,
`probe(code) -> float` and `rest(trials)`; `metrics(table) -> pd.Series` for any learner; the
blocks `codes`, `level`, `launch` and `stream`; and `main`. Tests: `tests/test_benchmark.py`.
`learning.Runner` is not edited.

## Success criteria: the benchmark's declared bounds

Each bound prints in the verdict per network arm, on Delta d. A miss is the baseline's failure
mode, not a defect.

1. Output: every stream odour's calibration mean evoked spikes exceeds 1 on MBON05 and MBON11.
2. Acquisition: Delta d of A after one episode, interval above 0.
3. Discrimination: Delta d of A less the lure's, interval above 0; the lure reads at most 0.5 of A.
4. Different outcome: Delta d of B after its punishment episode, interval below 0.
5. Sparing: A after B keeps at least 0.8 of its acquisition.
6. Reversal: of the individuals whose B read negative after its punishment, at least half
   turn B positive within four reward episodes.
7. Return: A after the reversal keeps at least 0.5 of its acquisition.
8. Extinction: six cue-alone exposures lower A by at least 0.2 of its return value.
9. Recovery: 10 min of rest restores at least 0.25 of the extinction loss, scored only where
   criterion 8 holds, since a share of an absent loss measures nothing.
10. Load acquisition: the last eight cues' mean acquisition is at least 0.5 of the first eight's.
    Means over cues, since one odour's drive of the readout is not another's.
11. Load retention: the first four load cues at load 16 keep at least 0.5 of their load-4 probe.
12. Novel lures at load 16 read at most 0.5 of the mean load-cue acquisition.
13. Concentration: A a decade either side of Turner's keeps at least 0.5 of A at it.
14. Trial noise: the variable arm's acquisition of A is at least 0.5 of the candidate's.
15. Context, reduced: A in context keeps at least 0.5 of A without. Yang's context-dependent
    recovery prints unsupported, since the model has no context pathway.
16. Structure: no run censored, strengths bounded, pairings deliver 16 +- 0.5 spikes per pulse,
    the rule's state count fixed across the stream, the twin's strengths never move.
17. Loop: the 10 ms and device arms reproduce the 2 ms arm's cued strength within 1e-3 in mean
    log strength.
18. The record holds every row with bundle `benchmark-19a`, and the roadmap moves 19A to history.

## Banned shortcuts

- No criterion, margin, load range, jitter or arm changes after the first headline run. A change
  is a new declared arm beside the old.
- The readout is calibrated on naive individuals only, never on a trained response.
- No learner gets a second episode, a denser reinforcement or a longer cue.
- No plasticity implementation receives a cue identity, a test flag or an outcome label beyond
  the commanded DAN spikes.
