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
  against Shiu's model on MaleCNS (`heldout.criterion`);
- the recorded resting rates in `solver.REST`.

Two things are not read here. The required assay needs a silenced graph per type, and stays with
`matched arm`. Propagation and learning stay with the scorecard.

An ignited run is a wrong call and fails a stability row, so runaway activity never earns credit.

**The paired call.**
- **The rule:** a screen or grooming call fires when the readout's spikes over 100 to 600 ms
  outnumber those of a blank fork on the same seed.
- **Why the blank is exact:** forks draw their seed's one background raster. Outside the driven
  cells it is identical across all 102 conditions on the seeds checked.
- **Under any-spike:** one spontaneous MN9 spike fired every condition's call.
- **Agreement with Shiu:** where the blank is silent this is Shiu's any-spike rule, and his
  model's blank always is.
- **Reported beside it:**
  - the any-spike score (`heldout.screen any-spike`);
  - the paired count differences and each seed's blank spikes.
- **An ignited blank** counts its seed's calls as ignited.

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

## Fits

The feeding model's fits, their seed checks and the mechanisms they exposed are in
[the feeding fit](feeding.md).
