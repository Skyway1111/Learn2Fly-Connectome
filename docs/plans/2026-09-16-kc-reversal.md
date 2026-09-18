# The per-family Kenyon-cell inhibitory reversal

Step 6's carried item and one of step 7's two prerequisites for its odour-driven rows
([to-do 6](../../to-do.md), "Carried to 7 and 11"). Fig 5D refutes `lif.E_I` -60 mV for Kenyon
cells at Inada's hold and pins the effective reversal at -78.4 mV uncorrected at the model's APL
conductance ([odour representation](../../research/mushroom-body/odour-representation.md), "What
Fig 5D pins"). This plan turns that proposal into a declared value and retests every row that
read the old one. Results: [KC reversal](../../research/mushroom-body/kc-reversal.md). Logs:
`data/kenyon-step7-ei-*.log`.

## The seam

`E_I` is one network constant, read by the CPU kernel, the CUDA kernel, the Brian2 oracle,
`clamp_current` and `depolarisation`. The minimal per-family form is the file's own idiom: a
family table with a network default, read by `by_family` inside `lif.rules`, which is already the
one home for every per-neuron column both kernels carry.

| Decision | Choice and reason |
|---|---|
| Where the value lives | `lif.E_I_FAMILY`, beside `E_I`, one row, `("class", "Kenyon_Cell"): -78.4`. Not a fifth `FAMILIES` column, which the roadmap named: `FAMILIES` is keyed per Kenyon-cell type, so a column there writes one fact into 13 rows. A reversal is a synaptic constant, not an operating point, and `GS`, `TAU_S` and `GABA_B` already have this shape |
| How it reaches the kernels | An `"e_i"` key in `lif.rules`, so it is per-neuron table field 17, `FIELDS` 17 to 18, which both kernels and `gpu.rule_tables` already carry. No new upload and no new argument |
| The CUDA side | `Consts::e_i` is deleted, not shadowed, so the value has one home. `learn2fly/core/cuda/kernel.cu` reads `rule[E_I_F]` where it read `s.e_i[b]`, and `gpu._consts`' format string drops one double with it ([GPU findings](../simulation/gpu-findings.md), the hand-packed struct) |
| The clamp | `lif.clamp_current(g, hold_mv, e_i=None)`, the network `E_I` when None. `conditioning.HOLD_MV = lif.E_I` is the MBON's hold and stays -60. The MBON's own reversal is step 8's, another track's |
| The resting dv | `depolarisation` reads the per-neuron array. `IN_VIVO` is ALPN, ALLN and EPG, no Kenyon cell among them, so every leak outside the mushroom body is bit-identical, and `reference_leak`'s cache key gains `E_I_FAMILY` |
| The preparation | `kenyon.preparation(e_i_mv=None)` patches `E_I_FAMILY`'s Kenyon-cell row, never `lif.E_I`. None keeps the declared value, so `--held` alone runs at -78.4 and `--e-i X` sweeps. `INADA_E_I_MV` -109.3 stays as the declared pipette arm |
| The oracle | `tests/test_lif.py`'s Brian2 group takes `e_i : volt (constant)` per neuron from `rules["e_i"]`, so the oracle reads each neuron's own reversal |

## The value

Assumption, declared: -78.4 mV uncorrected, -91.4 corrected, for every Kenyon cell. It solves one
equation in two unknowns, Fig 5D's -10 mV saturation, at the model's APL conductance. The
saturation is linear in the reversal at 0.42 mV per mV of driving force.

Declared arm, not adopted: the pipette's -109.3 mV, Nernst for 1 mM KCl against 117 mM, which
reaches Fig 5D's -10 mV only with the APL-to-Kenyon-cell conductance 3.6 times weaker.
`kenyon.INADA_E_I_MV` keeps it.

Refuted and retained: `E_I` -60 for Kenyon cells at the hold. A hold at the reversal has no
driving force, so no conductance produces Fig 5D's -10 mV.

## Rows to retest, each at -78.4 and at -60

`python -m learn2fly.mushroom_body.kenyon --held --circuit`, the same with `--apl-only`, each also at `--e-i -60`.

| Row | Recorded | Step 6's entry at E_I -109.3 |
|---|---:|---:|
| Fig 3F, connected Kenyon-cell inhibition, mV | -5.5 to -2.5 | the Fig 3 block |
| Fig 3H, unconnected Kenyon-cell inhibition, mV | -2.5 to -0.7 | the Fig 3 block |
| Fig 3D and 3E unconnected cells inhibited | 0.5 | 1.000 |
| Fig 5C PTX share | 0.61 +- 0.05 | 1.266 |
| Fig 5C PTX plus CGP share | 0.26 +- 0.05 | 0.004 |
| Fig 5D saturation, mV | -10 | -23.32. At -78.4 it reads -10 by construction, so it is not a test |
| Fig S1G peak, mV | 0 to 15 | 21.12, and it must not move |
| Fig 1G summation slope | 0.85 | 0.612. Passive algebra says the reversal cannot move it |

Then step 1's loading table, `conditioning.apl_rows` through its public surface
([circuit baseline](../../research/learning/circuit-baseline.md), "The APL shunt"). MBON05's
charge under the commanded cue must hold within the trial CV, because the cue is commanded and
the charge readout holds at the MBON's `HOLD_MV`. What can move is the Kenyon-cell population APL
suppresses, so the 20% at 100 Hz pattern's inhibition, peak and spikes are the read.

Then `python -m learn2fly.mushroom_body.representation --bank --apl` at the loading control, six seeds, against step 6's
4.22% recruited, similar z 0.916, dissimilar 0.553 and reuse excess 10.3.

## Gate

Cheapest check first: `tests/test_lif.py`'s step recurrence and the Brian2 oracle on the CPU, then
`gpu.ext().blocks(f64)` after the kernel edit, since registers set the grid, then
`tests/test_gpu.py`, then the reports. Every GPU command runs under
`python C:/Users/skywa/.claude/tools/gpu-run.py --label reversal --`.

- `tests/test_kenyon.py`'s scope pin generalized: outside the Kenyon cells no leak moves at all,
  which is stronger than step 6's 13 cells by at most 0.049 mV.
- A f64 parity case in `tests/test_gpu.py` with a per-family reversal set, so the CUDA field and
  the CPU column are held against each other at a value that is not the default.
- `tests/test_rules.py`: `by_family` precedence on the new table.
- The rules hash before, `24e4731c7d3c314e` at `reflexes.PARAMS` on the full graph, and after.
- `python -m pytest tests` once at the end, and `ruff check .` clean.

## Branches

- If a retest row moves toward the recording at -78.4, record it as the reversal's evidence.
- If a row that -60 or -109.3 held fails at -78.4, record a bounded failure with its number. The
  value is pinned by Fig 5D and is not fitted to the other rows, so no tuning follows.
- If the loading control's recruitment or similar z leaves step 6's declared parameter, step 7's
  odour-driven rows enter on the new number, stated in both homes.
