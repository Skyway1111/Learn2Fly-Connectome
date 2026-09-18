# Step 9's rows 4 to 6: the postsynaptic side, state sufficiency, storage against expression

This plan executes rows 4 to 6 of [to-do item 9](../../to-do.md) on the frozen rule
`plasticity.RULE` `dfacca024c1686ca` and the frozen circuit `conditioning.FROZEN`. Rows 1 to 3
follow [2026-09-16-induction](2026-09-16-induction.md). `research/learning/induction.md`
records rows 1 to 3 and `research/learning/persistence.md` records rows 4 to 6. Every block
carries the [requirements every step from 9 carries](../../to-do.md#requirements-every-step-carries).

## Decisions

| Decision | Choice and reason |
|---|---|
| Modules | `induction.py` owns rows 1 to 3 on `learning.OneKC`. `persistence.py` owns rows 4 to 6 and imports `retention.py` for the tonic runner, the cues and the contrast reads. Step 7's report stays frozen, so the roadmap's row 5 line names `persistence.py` |
| Horizons | The network runs every row under 40 min and every silencing row. `learning.OneKC` runs 24 h and 5 d, since the bank's entry measured it within 0.009 of the network on the same read schedule ([bank](../../research/learning/bank.md)) |
| Seeds | Six everywhere, network and one-KC alike. A one-KC row draws its own background per seed, since `OneKC.run` replicates one event list rather than redrawing it, and prints the spread where the row turns on a difference |
| The store criterion | The cued contrast against the trial CV of MBON05 charge, never retained amplitude ([evidence](../../research/methods/evidence.md)) |
| Matched state | Two histories on one cue, forward against the potentiating shot, then the same pairing repeated until the per-edge strengths agree within `MATCH_TOL`. The rule's own contraction does the matching. `k`, `dop`, `g` and `ip3` are functions of the spike record alone, and the block prints their gap as the test |
| Row 4's model test | A DAN burst with no KC spike, from the rest, stands in for Pribbenow Fig 3h's ACh and dopamine under TTX. The rule reads IP3 at a KC spike, so its predicted write is zero |
| Row 5's targets | Zhao Fig 2B's proactive interference against A's age, on the network in one batch of branches. Yang Fig 1c's three reminders at 24 h, on the one-KC. Hige Fig S4C's reads to 40 min, on the one-KC |
| Row 6's Berry arms | The tonic DAN rate is the operation. A shibire block is rate 0 over a window, a TrpA1 window a raised rate. DAMB is the `dopr2` arm, whose lifetime baseline the block measures |
| Storage against expression | `Connectome.silenced` on the outputs during acquisition and during a retention window, on keyed rasters. The block reads the rule's state and the expressed charge apart |
| Parallel against transfer | The outputs silenced through a pairing and the interval after it. If the rule's state comes back bit identical, expression drives no write anywhere and no second compartment can add to that, so the bank circuit's two columns are not run. Ichinose 2015's 1 h block is the target the row is read against |
| Handler Fig S3A | `build_handler.py` digitizes the explant's ten post-pairing reads at 0.5 min as panel `S3A`. If the render cannot be read against the panel's own axis, no number enters and the row says so |
| Bundles | `python -m learn2fly.core.model_identity --bundle` per report, labels `induction-step9` and `persistence-step9` |

## Rows

| # | Measurement | Instrument | Bound or prediction |
|---|---|---|---|
| 1 | The write from a DAN burst with no KC spike | `persistence.py --blocks postsynaptic` | Exactly zero. Pribbenow Fig 3h measures an increase, so a zero names the missing operation |
| 2 | Each Pribbenow intervention as an operation on the model | the same, printed | Each row labelled expressible or inexpressible |
| 3 | Matched histories: the fast-variable gap, the strength gap, one subsequent input | `persistence.py --blocks sufficiency` | Fast variables equal, strengths within `MATCH_TOL`, futures within the contraction of that gap |
| 4 | Proactive interference against A's age, 0.4 to 20 min, beside a never-trained branch | the same | Reported beside Zhao Fig 2B's fall from 26 to 11 points over the same interval |
| 5 | Three reminders at 24 h on a memory below the trial CV | the same, one-KC | The model's recovery against Yang Fig 1c's 54% of acquisition |
| 6 | The `dopr2` arm's baseline over 4 days of `TONIC`, and its forgetting against wild type | `persistence.py --blocks forgetting` | Handler Fig 6G's DopR2 pre response, 0.83 of wild type, and Berry Fig 6A's slower forgetting |
| 7 | Rate 0 for 40 and 80 min, a raised rate for 5 and 20 min | the same | Berry Fig 1A to 1D's signs and ordering |
| 8 | The explant's ten reads at 0.5 min | the same, with `build_handler.py` | The model's loss on a silent and on a tonic background against Fig S3A |
| 9 | Acquisition and expression silenced apart; the slow column under a silenced fast output | the same | The rule's state bit identical under a silenced output; acquisition reported apart |
| 10 | Bounds and censoring | `learning.frame_bounds` | No strength outside `[0, W_MAX]`, no run censored |

## Branches

- **The matched histories' futures differ:** a state outside `Rule.w` carries history in this
  circuit. Localize it before any storage row.
- **Proactive interference falls with A's age as Zhao's does:** the tonic relaxation carries it.
  Otherwise the model lacks a state with a timescale of minutes.
- **The `dopr2` baseline survives days:** forgetting is the write rule on background. If it
  collapses, the DopR2 mapping needs a branch-specific dopamine sensitivity. Himmelreich 2017
  measures 11-fold, and that is a transduction row, not a second process.
- **A reminder recovers nothing:** Yang's recovery needs a state the model lacks. Circuit
  storage against a slow synaptic variable at matched state is the next experiment.

## Gate

| Step | Command | Evidence |
|---|---|---|
| Cheapest first | `python -m pytest tests/test_persistence.py` | the matched construction and the silencing arms |
| The induction rows | `python -m learn2fly.learning.induction` | `data/induction-step9.log`, bundle `induction-step9` |
| The persistence rows | `python C:/Users/skywa/.claude/tools/gpu-run.py --label persistence -- python -m learn2fly.learning.persistence` | `data/persistence-step9.log`, bundle `persistence-step9` |
| Suite | `python -m pytest tests` | every other step's rows bit identical |

The plan is complete when both records hold their rows at most 250 lines each with their
bundles, and the roadmap's item 9 carries the six verdicts.
