# Step 9's induction rows and step 14's sign and gain rows

Step 13A ran item 14's two experiments under its own plan,
[2026-09-17-loop](2026-09-17-loop.md), which supersedes the sign and gain rows below.

Execution plan for [to-do item 9](../../to-do.md) rows 1 to 3 and item 14's two narrow
experiments, on the frozen rule `plasticity.RULE`, hash `dfacca024c1686ca`, and the frozen
gamma-4 circuit `conditioning.FROZEN`. Records: `research/learning/induction.md` for 9, the
[teaching loop](../../research/learning/teaching-loop.md) for 14. Every block carries the
[requirements every step from 9 carries](../../to-do.md#requirements-every-step-carries).

## Decisions

| Decision | Choice and reason |
|---|---|
| Order | 14's sign test first, since it reuses step 8's loop block and costs seconds. Then 9's row 1 on the one-KC instrument and the network, then row 2's messenger predictions, then row 3's sensor bracket. 14's gain test after the sign test, since its candidates change the loop |
| The sign test's arms | MBON05 alone silenced, MBON21 and MBON29 alone silenced, all three silenced, none. `Connectome.silenced` as step 8's drift control used it. Two reads per arm: the monosynaptic read, the gamma-4 DANs' `gi_ns` and `charge_pc` under the cue, and the network read, their spikes per reinforcement pulse with every other cell live |
| The sign's comparison | Cohn 2015 Fig 3D by sign alone, as step 8 declared. No DAN is required to match a scalar prediction-error template; Jiang and Litwin-Kumar's error is a population mode |
| Probe rasters | `Session.run(key=...)` through `learning.Runner.trial`: the reinforcement probe before and after the pairing draws one named stream, so the silenced arm checks the match and subtracts nothing |
| The gain test's target | Hige 2015 Fig 3's gamma1pedc EPSC under his 1 s odour at his hold, read on the model's gamma1pedc MBON under an odour-scale cue at `HOLD_MV`, the cell type, the stimulation and the hold matched. "Typically exceeded 200 pA" is a floor on that trace, not a gamma-4 ceiling |
| The gain test's candidates | The KC-to-output route level, MBON input resistance with Hafez 2023's 926 MOhm as the alternative to the anatomy rule, the APL-to-MBON weight, and the observation geometry, soma against dendrite clamp. Each candidate must hold step 8's unitary row and the gamma1pedc trace together, and none is adopted without a second observable |
| Row 1's three items | A raised `W_MAX` until Handler's two pins are reachable from the tonic rest; Vrontou 2021's per-type baselines as the tonic rate distribution; a per-preparation start. Each reports which Handler and Hige rows it moves |
| Row 2's instrument | `learning.py --arms` at the wild-type gains: each receptor arm's predicted cAMP and ER traces beside `build_handler.py`'s digitized panel where one exists under that intervention. Where none exists the row is a prediction filed for a recording |
| Row 3's bracket | Sun 2018's GRAB-DA1m off constants, 0.7 s in cells and about 3 s in slices, as two sensor arms of step 4's forward sensor model. The gains refit under each, and every induction row printed under both |
| Weak activity | Absent on the induction rows, Handler's explant condition. The sign and gain rows run on the silent background as step 8 did |
| Launches | 10 ms on the host for any row that reads the loop, and `python -m learn2fly.learning.teaching --blocks launch` after any change to the routes or the strengths |
| Bundles | `python -m learn2fly.core.model_identity --bundle` per block, labels `induction-step9` and `sign-step14` |

## Rows

| # | Measurement | Instrument | Bound or prediction |
|---|---|---|---|
| 1 | The gamma-4 DANs' response to a reinforcement pulse under each silencing arm, monosynaptic and network reads | `teaching.py --blocks sign` | The sign of the change under each arm beside Cohn Fig 3D. The monosynaptic read is inhibitory by construction; whether the network read reverses it is the result |
| 2 | The trained cue's gamma-4 dose on re-exposure under each arm | the same | Reported, no bound |
| 3 | The four gain candidates against Hige's gamma1pedc trace | `learning.py --blocks hige` extended | A candidate inside Hige's range that holds the unitary row is admissible |
| 4 | Row 1, the ceiling | `learning.py --fit`, `--rest` | The `W_MAX` that reaches both pins from the tonic rest, and its cost on the read at rest |
| 5 | Row 1, the rate distribution | `learning.py --rest` | The resting point and relaxation under Vrontou's per-type rates beside `TONIC` |
| 6 | Row 1, the start | `learning.py --candidates` | Each Handler and Hige row at the per-preparation start beside the silent start |
| 7 | Row 2, messenger predictions | `learning.py --arms` | Each arm's cAMP and ER traces from the wild-type gains, no refit, beside the panel |
| 8 | Row 3, the sensor bracket | `learning.py --audit` | The induction rows under both constants, their spread the sensor's uncertainty |
| 9 | Loop convergence after rows 1 to 3 | `teaching.py --blocks launch` | Currents, spikes, the teaching signal, the dose and the strengths together at 10 ms and the block |
| 10 | Bounds and censoring | `learning.frame_bounds` | No strength outside `[0, W_MAX]`, no run censored |

## Branches

- **The network read reverses the monosynaptic sign under MBON05's silencing:** Cohn's
  excitation is multisynaptic, and 14 continues on the frozen sign with the route named.
- **Only the cholinergic pair's silencing changes the DAN response:** Cohn's driver read the
  pair, and the loop's teacher is MBON21 and MBON29; 14 continues on them.
- **No arm changes the DAN response at the frozen strengths:** the loop is open there, as step
  8 found, and the gain test decides which strength is missing before 14 continues.
- **A gain candidate holds the gamma1pedc trace and the unitary row:** it is the pin's
  candidate and enters 14 with its second observable named.
- **Row 2 needs a refit under an arm:** the state the reduction lacks is named and row 5 runs
  before any storage row.

## Gate

| Step | Command | Evidence |
|---|---|---|
| Cheapest first | `python -m pytest tests/test_teaching.py tests/test_learning.py` | the silencing arms, the keyed probe, the arm instrument |
| The sign block | `python C:/Users/skywa/.claude/tools/gpu-run.py --label sign -- python -m learn2fly.learning.teaching --blocks sign launch` | `data/teaching-step14-sign.log`, bundle `sign-step14` |
| The induction rows | `python C:/Users/skywa/.claude/tools/gpu-run.py --label induction -- python -m learn2fly.learning.learning --blocks fit,rest,candidates,arms,audit` | `data/learning-step9-induction.log`, bundle `induction-step9` |
| Suite | `python -m pytest tests` | every other step's rows bit identical |

Complete when rows 1 to 3 are recorded in the teaching loop's record with their bundle, rows
4 to 8 in `research/learning/induction.md` at most 250 lines with theirs, and the roadmap's
9 and 14 carry the outcomes.
