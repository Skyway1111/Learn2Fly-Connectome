# Step 4: separate tonic from phasic dopamine

Execution plan for [to-do item 4](../../to-do.md): the candidates, their declared constants,
the rows every candidate reads, and the branch each outcome takes. The finding it answers is
in [tonic writing](../../research/learning/tonic-writing.md): the tonic dopamine trace is
0.56 of the trace at Handler's backward cue, so a read is a write. The step 3 record is the
[bounded rule](../../research/learning/bounded-rule.md). Step 4's results go into
tonic-writing.md.

## Decisions

| Decision | Choice and reason |
|---|---|
| The instrument | `learning.OneKC` runs the repository kernel on one KC and N tiling cells. The review's 1 ms Euler probe agreed with the kernel within 5e-4. The kernel itself needs no validation and carries every candidate's transduction |
| The burst | `build_hige.py` digitizes Hige Fig S2D: one 1 ms light pulse fires a PPL1-g1pedc cell 16.2 times (n 4, 12.4 to 18.5), and the burst's last spike falls 238 ms after the pulse on S2A's ten trials. `PULSE_SPIKES = 16`, `BURST_MS = 240`, spikes evenly spaced. A spontaneous spike is 1/16 of a pulse |
| Handler's pulse | The same 16 spikes over the 100 ms ATP pulse. This is a declared assumption: Handler's DAN GCaMP (Fig S6A) validates activation per train and counts no spikes. The LED's ten 100 ms steps carry 16 each |
| Where the constants live | `plasticity.RULE` gains `km`, `vmax`, `n_hill` and `k_hill`, all zero for the linear rule, so the rule hash and every identity line carry them |
| The kernel | Saturable clearance has the implicit solution `(d0 - D) + km ln(d0 / D) = vmax dt`, which bracketed Newton solves to 1e-15. The cascade, the coincidence integral and cAMP are linear functionals of the read `a(D(s))`, which Gauss-Legendre integrates with two to five nodes on sub-intervals of half the shortest constant, D exact at every node. A trace under 1e-10 pulse units is spent, and the closed forms take over. The split test holds at 1e-9 on this path and at 1e-12 on the linear one. The replicates run in parallel |
| The calcium trace | `tau_k` 1,000 ms for every candidate but the step 3 control. The step 3 scan's only rows with unpaired coupling under 1e-3 have this constant, and Fig 5E scores 0.23 at 1 s against 0.20 at 3 s |
| Clearance pins | `vmax` comes from Handler's Fig 5C 1.9 s e-fold of the five-pulse train at the declared low-level constant `km / vmax`: 0.1 s from the review, and 0.7 s from Sun 2018's sensor bound |
| The cooperative read | Only on top of the 0.1 s clearance: (n, K) of (2, 0.5) from the review, then (2, 1) and (3, 1.5), K in pulse units |
| Reads that write | Hige presented both odours at each S4 time point in vivo, so the S4 block keeps every read in the session, the CS- one interval after the CS+. Step 3's branched reads stay the historical protocol |
| Receptor signs | All five gate. Step 3 accepted four |

## Candidates, in order of cost

| Candidate | `spikes` | `tau_k` | `km`, `vmax` | read |
|---|---:|---:|---|---|
| step 3 rule | 1 | 3,000 | linear, 1,899 ms | D |
| a: the burst | 16 | 3,000 | linear | D |
| a: the burst, tau_k 1 s | 16 | 1,000 | linear | D |
| b: clearance 0.1 s | 16 | 1,000 | pinned at 0.1 s | D |
| b: clearance 0.7 s | 16 | 1,000 | pinned at 0.7 s | D |
| b: clearance 0.1 s, one spike | 1 | 1,000 | pinned at 0.1 s | D |
| c | 16 | 1,000 | pinned at 0.1 s | Hill (2, 0.5), (2, 1), (3, 1.5) |

Every candidate refits `eta_a` and `eta_e` on Handler's two pinned ratios and nothing else.

## The rows, on the instrument and on the network

| Row | Instrument | Network block |
|---|---|---|
| Handler's four withheld bounds and the pinned points | six intervals through `bounds()` | handler |
| Unpaired under 1e-3 | RECORD geometry at +11 s | frozen, now a bound |
| The five receptor signs | Handler geometry, three arms | arms, each a bound |
| Hige forward at least 60%, CS- 10 to 45% | one tiling cell, whole-cell through the 0.78 dosed share | hige |
| One-pulse CS- 7 to 33% | one tiling cell, one third of the whole-cell change | hige, a CS- read after the one-pulse pairing |
| A read at rest moves the cued strength less than the trial CV | 31 cells, one cue against the same background, CV 0.0155 | background, `roi` against `roi_before`, the block's own CV |
| Half the pairing's depression at the first post read | 31 cells | background |
| S4 CS+ at most 0.5 of pre at 40 min | one cell, cumulative reads | s4 |

The instrument runs both tilings and reports the other. The bounds apply at the network's.

## Branches, as the roadmap declares them

- If (a) alone closes the S4 and read rows: adopt 16, the rule unchanged, go to 7.
- If (a) falls short and (b) closes them with every Handler bound: adopt `km` and `vmax`.
- If (b) closes S4 but the one-pulse CS- falls under 7%: the tiling count first, then (c).
- If none retains 40 min under every Handler bound: record the best row, file a protected
  second state under 9, re-evaluate 7's entry.

## Gate

`python -m learn2fly.build.build_hige` passes its checks. `python -m learn2fly.learning.learning --candidates` prints every
row of every candidate to `data/learning-candidates.log`. The adopted candidate enters
`RULE` through `python -m learn2fly.learning.learning --fit`, then `--rest`, then `python -m learn2fly.learning.learning` with the
new rows in the verdict, `data/learning-step4.log`. `python -m pytest tests` passes. The
record, status, TRAPS, benchmarks and the roadmap carry the outcome and the branch taken.
