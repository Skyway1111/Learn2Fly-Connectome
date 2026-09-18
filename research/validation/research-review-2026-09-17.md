# Research review at 85ce80c, 2026-09-17

The dated source for the [roadmap](../../to-do.md)'s execution order and for the contract repairs
made on this date. The reviewer's full text is
[research-review-2026-09-17-source.md](research-review-2026-09-17-source.md) and the proposed
order [research-review-2026-09-17-roadmap.md](research-review-2026-09-17-roadmap.md). Both were
delivered as recommendations, not patches. The review read the repository at `85ce80c` on GitHub,
did not rerun the simulator or its tests, and executed only small standard-library checks. Every
claim below that names the code or a record was checked here before anything changed.

## The review's reading

Continue, but reorder. The roadmap has the right questions and the wrong dependency: machinery kept
growing while the smallest complete learning mechanism stayed unresolved. Two acceptance tests
could select a wrong mechanism with every number right. The postsynaptic test scored a
dopamine-only write against an acetylcholine-and-dopamine experiment, and the recovery row
delivered 1 s reminders against a one-minute protocol. The next milestone is a
preparation-consistent, odour-driven mushroom-body circuit that acquires in one episode, answers a
lure, keeps old associations while learning new ones and teaches itself through identified
pathways, with no reset. The order is corrections first, then the step-12 odour entry, a functional
output and a behavioural baseline, then causal induction, then local persistence against circuit
retrieval, then the autonomous teacher, then breadth. The review's leading mechanistic hypothesis
is selective eligibility, causal induction, storage distinguishable from expression and
context-appropriate teaching and retrieval together. It names no single slow variable as the answer.

## Claims checked on the code and the records

| Claim | Check | Verdict |
|---|---|---|
| `persistence.postsynaptic_block` scores the dopamine-alone write with `wrote != 0.0` and has no acetylcholine operation, so a dopamine-only writer would pass for the wrong reason | `persistence.py` at 85ce80c, lines 162 to 175. The recorded row was a miss at exactly zero, so no past conclusion was wrong. The contract was | Confirmed, fixed |
| `persistence.history` builds every cue and shot from `learning.RECORD`, a 1,000 ms cue, including the recovery block read against Yang's 1 min reminders, and the training geometry is inherited too | Lines 143 and 144. `learning.minute()` existed and was unused there. Yang's Methods, fetched: a 1 min odour with 12 shocks at 5 s intervals, three 1 min reminders 15 min apart, the test about 1 h after the last | Confirmed, fixed |
| cAMP and ER calcium are observables that drive no efficacy update | `plasticity._observe` lines 432 to 437. [Mechanisms](../learning/mechanisms.md) already said so | Confirmed, 9R's first item |
| The voltage-gate probe cannot decide the voltage form, since a commanded cue forces terminals and drives no synapse | `interference.voltage_probe`. [Gate](../learning/gate.md) reads "untested, not refuted" | Confirmed, now an unsupported row in `--gate`'s verdict |
| `bank.cascade_block` sizes the cascade from `rule.states`, which counts the fast traces, and counts two identical chains while simulating one | Lines 494 to 497. The bank circuit's 104,979 states hold 5,999 drivers, so the cascade had about 17 times the rule's information-bearing state | Confirmed, fixed: three accounts at two sizings |
| The weak population is one Poisson rate on every unintended cell, not a distribution of reliability and burst statistics | `interference.Runner.background`. `retention.WEAK_FRACTION` draws Honegger's 11% on one row | Confirmed, a 9R and 19A requirement |
| A hash cannot reconstruct a file; `data/` is ignored and the manifests describe dirty trees | `.gitignore` and the fourteen manifests. `kazama-step12-fig8c` and `synapse-step11` had already lost a file each to step 12's rebuilds | Confirmed, fixed: files at most 256 KB are copied beside the manifest with the dirty patch |
| 0.98778 per read keeps 0.952 over four reads and 0.307 over 96, half-life 56.4 reads, e-fold 33.9 min at 25 s | Appendix A against [retention](../learning/retention.md) | Confirmed |
| The affine map is homogeneous of degree one in the strength and the ceiling, so a ceiling scan supplies no headroom | [Induction](../learning/induction.md) measured it | Confirmed |
| Step 14's branch attributed continued rewriting to weak or wrong-signed feedback alone | `to-do.md` at 85ce80c, step 14 | Confirmed, rewritten |
| The step-12 bundle carries 17 rule identities, a scan and not one adopted model | `lobe-step12.json` | Confirmed |
| `interference.budget` already counts drivers apart from labelled strengths | `interference.budget` | Confirmed, factored as `interference.drivers` |

Two readings were qualified rather than adopted as written. The review's Pribbenow table counts
two interventions as expressible. On the code the two are Figs 1a and 1b through
`Connectome.silenced`, a release block with spikes intact, whose prediction (the write unchanged)
holds 1a and misses 1b, neither run. Fig 2b, which the record had counted expressible as "a scale
on the output's input", is not: an output gain is not the named receptor mechanism. And the
review's protocol reproduction of Yang's recovery is not built. It needs a context input and the
PPL1-alpha'2alpha2 route, which are 9R's, so the recovery block runs two declared reduced
protocols and marks the comparison with Yang's number unsupported.

## What changed on this date

| Where | Change |
|---|---|
| `learning.py` | `UNSUPPORTED`, `scored`, `tally`. `verdict` prints `n/a` and exits on the scored rows alone. Every report's summary line tallies the unsupported apart |
| `persistence.py` | `History` carries the cues', shots' and reminders' geometries. `events` and `delivered` read the durations off the event list. `Recovery` protocols, the recorded 1 s diagnostic beside Yang's durations. The Fig 3h row unsupported. `OPERATIONS` and the six interventions by the operation each needs |
| `bank.py` | `sizings`: the cascade at the allocated and at the independent account, the three budgets printed |
| `interference.py` | `drivers`. `VOLTAGE_SCOPE` in `--gate`'s verdict and `--voltage`'s print |
| `model_identity.py` | `archive`, `dirty_patch`, `retro_archive`, `--archive`. `check` covers the copies. `.gitattributes` keeps them byte for byte, since the logs are CRLF |
| Tests | Seven new: the unsupported status, the delivered geometries, the recovery reads, the cascade sizing, the archive with the dirty patch, the retro-archive of a stale file |
| Records | [persistence](../learning/persistence.md), [bank](../learning/bank.md), [evidence](../methods/evidence.md), [experiments](../learning/experiments.md), [status](status.md), [TRAPS](../../TRAPS.md), [verification](../../docs/simulation/verification.md), [architecture](../../architecture.md) |
| Roadmap | Rewritten to the review's order. Steps 1 to 12 as a four-field ledger, their text archived verbatim in [roadmap-2026-09-17-steps-1-12](roadmap-2026-09-17-steps-1-12.md) |

## The reruns

`python -m learn2fly.learning.persistence`, six seeds, 619 s, `data/persistence-contracts.log` and
`data/persistence-step9.parquet`, bundle `persistence-contracts`, code `100bfbbe5c9c30e9`. Exit 1,
30 of 36 scored bounds hold, 2 unsupported. Every block whose logic did not change, the matched
histories, the proactive interference, the DopR2 baseline, Berry's windows, the explant and the
silenced outputs, reproduces the archived `persistence-step9` log to every printed digit. Only
the wall times differ. The rerun overwrote the live `data/persistence-step9.parquet`, so `--check
persistence-step9` names it stale while its archived copy holds, the case the archive was built for.

The recovery block at both protocols, each printing what its event list delivered:

| Protocol | Delivered | Acquisition contrast | Before the reminders | After the test |
|---|---|---:|---:|---:|
| RECORD's 1 s cues, the recorded diagnostic | cue 1,000 ms, 20 spikes; 4 pulses over 1,725 ms; 3 reminders of 1,000 ms; the test 30 min after the last | +1.916 | 0.00312 of acquisition | 0.00235 |
| Yang's durations | cue 60,000 ms, 1,200 spikes; 12 pulses over 55,225 ms; 3 reminders of 60,000 ms; the test 61 min after the last | -0.629 | 0.00327 | 0.00021 |
| Yang Fig 1c | | | 0.118 | 0.537 |

The recorded arm reproduces its record. Yang's durations show two things the 1 s geometry hid.
Under this rule the training nets potentiation, since 1,200 commanded spikes at 20 Hz read the
IP3 that 12 bursts build, where a 1 s cue depresses. A KC firing at 20 Hz for a minute is the
`learning.minute()` convention and an assumption, since odour responses are phasic. And the 1 min
reminders contract the contrast fifteen-fold where the 1 s reminders took a quarter, on every
draw of six: the affine erasure scales with the reminder's spikes. Both arms are reduced
diagnostics, and the comparison with Yang's 0.537 prints unsupported.

`python -m learn2fly.learning.bank --blocks state cascade`, 21 s, `data/bank-contracts-cascade.log`, bundle
`bank-contracts-cascade`. The allocated sizing reproduces the recorded cascade rows to the digit.
At the independent sizing the chain has one variable, 0.041 of A's signal at 10 min and the noise
after ([the cascade](../learning/cascade.md)).

`python -m pytest tests`: 336 passed in 512 s, the 28 warnings Brian2's deprecations.
`ruff check .` is clean.

## Not adopted, and why

- The intervention operations themselves, exogenous acetylcholine, a postsynaptic receptor state
  and a Gq coupling apart from DAMB's availability, and a typed preparation specification, are
  9R's and 12R's work. This date adds the vocabulary and the status, not the mechanisms.
- The weak-population distribution stays a declared axis. No experiment was built for it without
  its plan.
- The M0 to M4 ladder and 19A's benchmark enter the roadmap as declared work, not as results.
