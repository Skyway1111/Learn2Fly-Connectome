# The constraint solver

`learn2fly.validation.solver` reads a model of the fly brain against every fast measurement and
names each problem. It is the inner loop for fitting knobs and for finding missing mechanisms.
Its first questions came from step 24's [matched arms](matched-arms.md).

```sh
python -m learn2fly.validation.solver --arm ref "ref@th=13@inh=6.5"   # knobless arms, diagnosed
python -m learn2fly.validation.solver --model explore --probe --fit 48  # knobs probed, then fitted
```

Run under `core.limited --ram-gb 12 --reserve-gb 4`. Logs go to `data/solver/`.

## The model

- **`Model`:** a `matched.spec` arm with `Knob`s.
- **A knob** moves one per-cell field over a selection of cells (`("superclass", ...)`,
  `("type", (...))` or `("all",)`):
  - threshold and drive, in mV onto `v_th` and onto the leak's `v_rest`;
  - resistance, a log10 factor;
  - reversal, mV onto `e_i`;
  - inhibition, a log10 factor on `Params.inh_ratio`.
- **Limits:** a knob's bounds narrow to its measurement and margin where it has one. A fit cannot
  leave a measurement. A knob pinned at that edge is reported as absorbing a gap.
- **`MODELS`** holds the reference, his recipe and `explore`. `explore` has six unsourced knobs: the
  central, descending and optic thresholds, the drive of MN9's inhibitors, the central drive and
  inhibition.

## The constraints

One evaluation forks one settled baseline per seed into these, three seeds by default:
- the gate's eight trials, read by `reflexes.numbers` against `reflexes.CHECKS`;
- the 104 screen, grooming and Ir94e conditions, each a call row, with their balanced accuracy
  against Shiu's column;
- the recorded resting rates in `solver.REST`.

Two things are not read here. The required assay needs a silenced graph per type, and stays with
`matched arm`. Propagation and learning stay with the scorecard.

An ignited run is a wrong call and fails a stability row, so runaway activity never earns credit.

## What the report names

| Label | Meaning and its evidence |
|---|---|
| UNSTABLE | the brain ignites while settling, in a gate trial or under a held-out condition |
| UNREACHABLE | a demonstrated exclusion: the source is modulatory, and the kernels give modulatory spikes no membrane effect |
| NO TWO-HOP ROUTE | the source only inhibits and none of its targets inhibits the readout; a longer or non-synaptic route is not excluded |
| INACTIVE AT REST | the two-hop disinhibition exists, and none of its intermediates fired at the measured rest; they may fire during the assay |
| MISS | a gate, rest or aggregate row outside its interval, or the calls that should fire or stay silent |
| NO KNOB MOVES (probe) | a quarter-range move of every knob leaves the row's violation where it was |
| CONFLICT (probe) | every move that helps the row hurts the named others |
| ABSORBING | a fitted knob pinned at its limit |

`--probe` moves each knob a quarter of its range each way, halving a move that ignites up to
three times, so a row next to the stability cliff reads the stable side.

`--fit N` is a compass search over N reads within the limits, minimizing `loss`: the summed
violation, with each held-out assay weighted once.
- Each knob moves up then down by its step, with the same backoff.
- The first improving move is taken, and every step halves when none improves.
- A candidate's read stops at its first ignition.

A random evolution strategy, tried first, never left the reference in 48 reads. Its samples fell in
the ignition directions, while the probe's single descending-threshold move already lowered the
loss.

## Cost and parity

`Bench` holds one arm open across candidates: its graph, routing, selections, identity and
Shiu's parsed column. Each candidate is its own rule table on the bench's wiring. It aliases the
bench's routing and terminal entries, so the GPU's edge partitions and uploads carry over. It also
memoizes its uploaded table and family split (`rule_memo`, read by `gpu.rule_tables` and
`gpu.prepare`), and launches stream so a fit stops early.

- **Measured:** 13.5 s for the first read, then 8.1 to 8.8 s per candidate. The held-out calls take
  6.8 s of that and the gate 0.9.
- **Parity:** the zero-knob reference read through the bench's table, memo and aliases matches the
  plain reference graph on all 128 rows exactly.
- **Boundary:** the aliasing is sound while knobs move per-cell fields alone. A knob that changed
  routing, grading, signs or terminals would need its own graph.

## Reviews before the first fit

Two reviews found these, all fixed before the fit:

| Found | Fix |
|---|---|
| Ignited held-out runs could count as hits | a wrong call and a stability row; `matched.ignited` counts every censored run |
| UNREACHABLE claimed more than two-hop evidence supports | the labels above |
| The leak's semantics depended on whether a per-cell knob was zero | every candidate's table is `lif.rules` at its own Params, the leak solved under the drive at its inhibition, as the reference solves it |
| The loom's direct drive read `lif.resistance` and `operating_point`, not the candidate's table | both read a graph's own table where it carries one; the drive is computed once per candidate |
| Shiu's spreadsheets reparsed per evaluation, outside the timer | parsed once; `read` times evaluation and scoring together |
| Routing, identity and rule tables rebuilt per candidate and per launch | `Bench`, `_share` and `rule_memo` |

Still open: candidates do not share launches. That needs one launch to carry several rule tables
and settled states.

## First readings

The reference, three seeds:
- **UNREACHABLE:** diatom, which is serotonergic.
- **INACTIVE AT REST:** marge, phantom, tentacular and usnea. Usnea's route is 19 synapse products
  wide.
- **MISS:** `weak_mn9`, `odour_pn_inside`, and the PN and LN rests (0.74 and 0.43 Hz against 1 to 5
  and 2 to 5).
- **Silent where the fly responds:** seven positives.
- **Respond where the fly doesn't:** JO-F to aBN1, and the Ir94e 20 Hz call.

The first `explore` probe ran before the ignition fix. It found:
- no knob moving the screen positives at a quarter-range step;
- central drive raising the PN and LN rests only by breaking the quiet return.

The rerun's record is `data/solver/explore-probe-fit.log`.

## The three-seed trap

A fit on three seeds found the feeding model's best point: MN9's excitatory premotor threshold
−4.0 mV with depression 0.20, the screen at 0.822. That point sits on a knife edge:
- at −4.5 mV nearly every negative fires MN9, and at −3.5 mV the positives drop out
  (`screen-grid.log`);
- on nine seeds the screen reads 0.746 (0.822, 0.622 and 0.794 per three), because on some seeds
  the premotor network tips into its everything-fires regime (`best-six-seeds.log`).

So results fitted on three seeds are optimistic at a critical operating point. Fits now run on six
seeds (`--seeds 6`), and a result counts once seeds the fit never saw confirm it (`--seed0`).

Fitted on six seeds (`feeding-six-seed-fit.log`, `-2.log`):
- **Runaway not penalized:** loss 0.268, but on about one seed in six 65 negatives fire MN9, and
  the screen reads 0.74.
- **Runaway penalized** (`model.premotor_regime`): no runaway seed, depression falls to 0, the
  positives drop out and the screen reads 0.624.

The earlier 0.822 relied on a bistable premotor network. Threshold, depression, tonic drive and
inhibition leave no robust window between passing the weak positives and a local runaway: step
24's silence-against-ignition window, now inside MN9's premotor circuit. Closing it needs a
stabilizing mechanism these knobs lack.

**The failing seeds, localized** (`regime-localize.log`, `cx-exclude.log`). Two of nine seeds fail,
4 and 5, where 99% and 86% of the negatives fire MN9; the other seven sit at 1 to 3%. On seed 4
a blank trial alone drives MN9 to 8 Hz, and SEZ activity climbs from 0.04 to 2 to 3 Hz and stays
there. The state is spontaneous, not stimulus-driven, and brain-wide: over 6,300 cells run 20 Hz
above the passing seed. The cells that differ most are central-complex PFN types (PFNm_a,
PFNp_b, PFNp_c) and LNOa. Sparing the central complex from the central-drive knob removes that
route, but then the brain ignites under the quiet trial. The feeding rows are blocked by
whole-brain stability, not by the feeding circuit's knobs.

**The first robust point** (`feeding-damp-fit.log`, `feeding-damp-heldout.log`). The arm is
`ref@excite=GNG642+GNG643@damp=.*\d+m:0.5`: excitatory edges among the 1,019 male-specific
central cells halved, which removes seed 4's spontaneous flip. The fit runs on six seeds with a
local runaway counted like ignition, the lobe's rows open.

| Seeds | Screen | Rows holding | Runaway seeds |
|---|---:|---:|---|
| fit, 0 to 5 | 0.705 | 113 of 125 | none |
| held out, 6 to 11 | 0.719 | 113 of 125 | none |

Every gate row holds except `bitter_margin` on one held-out seed, and Ir94e and grooming hold. The
reference reads 0.538 and Shiu's column 0.829.

Still missing:
- **Positives:** Fdg, rattle and FMIn, with G2N_1 on some seeds. More premotor excitability
  brings them back with false positives.
- **False positives:** kitty and trumpet, both on anatomically strong routes.

The window between the weak positives and permissiveness remains the feeding side's limit.
