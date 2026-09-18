# Step 7: the contrast benchmark, A then B under TONIC, and the association stream

Execution plan for [to-do item 7](../../to-do.md)'s paragraph "Then the contrast benchmark".
The retention quantity is the contrast between matched histories, never the drift of the rest:
under identical drives every update composes to `w' = a w + b`, so a learned difference
contracts by `a` while a rest that maps to itself holds
([review after steps 3 and 4](../../research/validation/research-review-2026-09-15-steps-3-4.md),
finding 1; [tonic writing](../../research/learning/tonic-writing.md#after-step-4-the-review-checked)).
The rule is candidate b, hash `dfacca024c1686ca`, on the appetitive gamma-4 circuit
`conditioning.FROZEN`. The measured shares 0.3867 and 0.6757 and the weak-activity axis come
from [interference](../../research/learning/interference.md). Results go to
`research/learning/retention.md`.

## Decisions

| Decision | Choice and reason |
|---|---|
| The instrument | Matched histories are branches of one session, not separate runs. `Session.fork` tiles the state and the rule, every branch takes the same stimulus list and the same per-seed raster seed, so future inputs match by construction and one 120 s `TONIC` run-in serves every history in a block |
| The histories | Four, one shot apart on the same cue and the same trials: forward +200 ms (depressed), no shot at all (unmodified, the contrast's base), -1200 ms (step 5's `reversal_block` convention) and -2000 ms (potentiated). At `RECORD`'s geometry the -1200 ms train spans -1200 to +525 ms and overlaps the cue, so from the tonic rest `w* = 3.2677` it nets depression; -2000 ms clears the last burst spike 275 ms before the cue, so those spikes read IP3 alone. Both are reported, and only the forward and backward signs are declared |
| Background | `learning.TONIC`, KC 0.1 Hz and DAN 0.888657 Hz, with `interference.locality_block`'s weak activity replacing TONIC's KC rate on every pattern-side KC in no cue. Main row 2 Hz, sweep 0.5 and 5 Hz. The rate has no source and the GATE track is sourcing it |
| The rest | `learning.at_rest` writes the measured `w_star` onto every dosed labelled strength, then a 120 s run-in through the runner's own background, so weak activity is in force from the first millisecond |
| The contrast's two coordinates | `w` is the affine coordinate, where `a` is exact. Log strength is the reported coordinate, where it is not. Both print. MBON05 charge is the response, read on a snapshot branch so a read never enters the trajectory it measures |
| The closed form | `a` is measured per edge as `(w_h - w_base)(t) / (w_h - w_base)(t0)`. The prediction is that every history gives the same per-edge `a`, and their largest disagreement is the declared residual. `Rule.alpha` between `apply` calls is the same number, and `tests/test_retention.py` checks the two against each other on a toy rule |
| Reads | The retrieval event is a cue-only read at 25 s. Charge reads are extra, on a snapshot, labelled by instrument and event: the two instruments reach one event on different session clocks and so on different rasters |
| A then B | Three branches: the whole sequence, and one counterfactual per cue with that cue's own shots omitted. A cue's contrast at any stage is the full branch minus its own counterfactual. No read enters the sequence |
| The stream | N+1 branches: branch 0 runs the whole stream, branch k+1 runs it with cue k's shot omitted. Every cue's retention against load then comes off `Rule.w` at every load at no simulation cost, and no reminder enters the stream ([experiments](../../research/learning/experiments.md), "Reminder and persistence branches"). Cues are independent draws of the frozen size from the pattern side, so the overlap statistic is what the draw gives |
| Odour rows | Built behind `--odour`, deferred by default. They wait on the per-family KC reversal in `lif.FAMILIES` and step 11's dose model, step 6's carried items. `kenyon.DISSIMILAR` only, since the similar pair's measured gamma-4 share is 1.0000 |
| Hooks in `learning.py` | Two, additive and bit-identical for existing callers: `learning.at_rest(comp, seeds)` lifted out of `tonic_runner`'s body, and `tonic_runner`'s run-in routed through `runner.background` in place of `tonic_stimuli` |

## Rows, with bounds or predictions

| # | Measurement | Bound or prediction |
|---|---|---|
| 1 | Matched futures | The histories' delivered cue rates spread exactly 0 Hz at every read |
| 2 | Acquisition, the t0 contrast | The forward shot's is negative, the backward shot's positive. Reported per history and never in a retention cell |
| 3 | The affine closed form | Every history's contrast contracts by one per-edge factor, the largest disagreement under 1e-6 |
| 4 | Retention per event and instrument | `contrast(t)/contrast(t0)` beside `a` and beside 0.98782 per 25 s, the 34 min read-tau's nearest measured number. No bound: the benchmark measures it |
| 5 | The operating point | One retrieval moves the unmodified arm's own cued g4 strength under `READ_CV` 0.0155 while it contracts the contrast further than that. The review's counterexample, measured |
| 6 | A then B, the share law | `interference.branch_rows` unchanged. Predicted to miss under TONIC: the law holds on a silent background, where a B-only cell that never fires keeps strength 1.0 exactly. Under TONIC it fires and takes its own write during A's reversal |
| 7 | A then B, locality | With B never learned, A's reversal moves the shared and the A-only group apart by at most 5% of B's change, since the shared cells then carry A's history alone |
| 8 | A's retention against interval | A retains less across the overlaps after 600 s than after 25 s |
| 9 | B's acquisition against overlap | Smaller in magnitude at overlap 2/3 than at 0, since the shared cells are already depressed |
| 10 | The stream | Cue 0 retains at load N at most what it retained at load 1, and `Rule.states` is the same at every load |
| 11 | Both accounts | `interference.budget`: independent adaptive state and wall time, beside Shen 2023 extended to the same stream |
| 12 | Bounds and censoring | `learning.frame_bounds` on every block: no run censored, no strength outside [0, `W_MAX`], the burst delivered |

## Branches

- **The contrast contracts where the rest holds:** the affine identity is the mechanism, the
  benchmark measures its rate per event, and step 7's bank test is the next question.
- **The contrast holds where the rest holds:** the affine identity failed on the network, which
  means the histories' drives were not matched. Row 3's residual finds that first.
- **A history reaches 0 or `W_MAX`:** `apply` clips, the map stops being affine, and row 3
  misses with the saturated count beside it. `Rule.saturated` is in every trial row.

## Gate

| Step | Command | Evidence |
|---|---|---|
| Cheapest first | `python -m pytest tests/test_retention.py` | the contrast algebra against `Rule.alpha`, the history matching, the stream's bookkeeping |
| One seed | `gpu-run.py --label retention -- python -m learn2fly.learning.retention --seeds 1 --stream-n 4` | every block runs, `data/retention-step7-seeds1.log` |
| The report | `gpu-run.py --label retention -- python -m learn2fly.learning.retention` | `data/retention-step7.log`, `data/retention-step7-strengths.parquet` |
| Suite | `gpu-run.py --label retention -- python -m pytest tests` | the two `learning.py` hooks change no existing number |

`learning.resting_measurement` raises when `plasticity.RULE`'s hash moves, because
`data/learning-rest.json` is keyed by it. If the GATE track's mAChR-B gate enters `RULE`,
`python -m learn2fly.learning.learning --rest` reruns before this report does, and the report is then a rerun of
the same command at the new hash.

Complete when the contrast table, the A-then-B table and the stream curve stand in
`research/learning/retention.md`, at most 250 lines, with acquisition reported apart from
retention and every number carrying its log path.
