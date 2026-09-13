# Plan: transmitter sign from data and gate corrections (to-do step 6)

Research behind this: `research/ignition-and-taste-path.md`, the trace that found the sign
carrying the bistable band and the step-3 optimum bypassing the taste circuit.
`docs/handoffs/2026-09-12-step5-second-opinion-astra.md`, the review that found the GF window,
the EPSP miscalibration and the ratio guard. `research/missing-mechanisms.md` row 0.

## Goal

The model and the gate corrected for every error the step-5 session found, refit once under
the corrected model with the same protocol, so that `PARAMS`, the gate table and the held-out
scores describe a model whose taste path runs through the Shiu 2022 circuit and whose remaining
red checks are the loom drive alone.

## Decisions

- **Sign from `neurons.nt`, built once.** `build_graph.py` writes `nt`: `consensus_nt` where
  MaleCNS has a call, else FlyWire v783's majority `top_nt` per `cell_type` through
  `flywireType`. 1,381 of the 3,602 neurons without a call get one; 2,221, mostly VNC, stay
  excitatory under Shiu's convention. `SIGN` and `MODULATORY` read `nt`; `consensus_nt` stays
  as the raw record. Rejected: a fitted sign dimension, since the data answers it for the
  neurons that matter, and silencing them, which removes real synapses.
- **`loom_gf` leaves `CHECKS`.** A fly-like single GF spike at 40 degrees falls at 390 ms,
  before its 400-550 ms window, so the check rejected the target. `loom_gf_spikes`, 0.5-3 per
  cell over the loom, is the drive check for the null verdict.
- **Bounds are inclusive.** A check passes when `low <= value <= high`, so acceptance and the
  objective, which is zero at a bound, agree.
- **Margins, not ratios.** `bitter_margin` is `0.5 * sugar_mn9 - bitter_sugar_mn9` and
  `dose_margin` is `0.9 * sugar_mn9 - weak_mn9`, both at least 0, in Hz. The old ratios
  divided by a 1e-9 guard and scored 1e9 on an inverted dose response.
- **The relays are provenance.** `MEASURED` prints the sugar-trial rates of Clavicle, G2N-1 and
  Zorro and of Usnea and Phantom beside MN9, so a side route is visible.
- **`gain` spans 0.2-2.0.** The signed graph stays under every cap at gain 1.0, and the size
  rule renormalises gain at a median cell, where the taste path needs about 2.0. Studies are `"<wiring> step6"`. Each new study starts
  from two enqueued trials, Shiu's constants at gain 0.8 and the step-3 model, so the search
  cannot miss the two points the gate has been read at.
- **The verdict reports unseen seeds separately.** `WINS_NEEDED` stays 4 of 6.
- **Unchanged:** the ten dimensions, 600 trials, TPE seed 0, `FIT_SEEDS` 0-2, validation on
  0-5, the three wirings, `heldout.py`, `PARAMS` pinned verbatim.

## Success criteria

- `python build_graph.py` prints the invariant counts and "signed from FlyWire: 1,381".
- `python -m pytest tests` passes, with a test that the 833 FlyWire-inhibitory neurons carry
  negative weights and the rest of the no-call set positive.
- `python fit.py` exits 0 with `PARAMS` the real wiring's step-6 best. The gate table at
  `PARAMS`, the relay rates, the held-out scores and the verdicts with the unseen split are in
  `research/shiu-on-malecns.md` "Third fit". Whatever is red is named there.
- `to-do.md` step 6 reads Done and the next step is one line.

## Banned shortcuts

- No check or bound changes after the first step-6 trial is told.
- Nulls get the same `SPACE`, warm starts, trial count and sampler seed.
- The 2,221 unsigned neurons are not silenced or signed by guess.
