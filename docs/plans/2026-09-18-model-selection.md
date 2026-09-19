# Step 9R: model selection, induction then persistence

Execution plan for [to-do 9R](../../to-do.md). Records: `research/learning/causal-induction.md`
for M1, `research/learning/persistence-candidates.md` for M2 to M4. Rule forms:
`learn2fly/learning/causal.py`, in the kernel as `cuda/causal.cuh`. Report: `learn2fly/learning/selection.py`. Step 9's
records stand. 19A's stream is M0, bundle `benchmark-19a`.

## M1, the causal transduction

| Decision | Choice and reason |
|---|---|
| Receptor reads | Per coupling, Himmelreich 2017's functional EC50s: dDA1-Gs 0.61 uM, DAMB-Gs 7.37 uM, DAMB-Gq 56.7 nM. `r = sD / (sD + EC50)` on the compartment's dopamine `D` in pulse units |
| The scale `s` | uM per pulse unit, never fitted. GRAB-DA1m's EC50 of 130 nM over step 9's admissible sensor bracket, half-saturation 0.05 to 10 pulse units (`learning.SENSOR_K`), gives `s` 2.6, 0.184 and 0.013, each an arm |
| Coupling | `G_s = r_1s + 0.5 r_2s`, since DAMB's cAMP is about half dDA1's. `G_q = r_2q` |
| Operations | DopR1 null: `r_1s = 0`. DopR2 null: `r_2s = r_2q = 0`, both of DAMB's contributions. Gq inhibited: `G_q = 0`, DAMB's Gs kept. No arm deletes a gain |
| KC eligibility | The calcium trace `k` persists between spikes. `E(k) = k` when absent, else `k * k^m / (K^m + k^m)` with `K` 3 trace units and `m` 1 or 3: a cooperative calcium sensor that keeps the cue's linear read, k 5 to 13, and rejects one or two spikes. `K` sits below step 7's admissible 4.5 |
| cAMP, causal | `dA/dt = G_s (E(k) + beta) - A / tau_a`: Rutabaga's coincidence and the basal drive. Depression rate `eta_a A E(k)`, the level form. The reduced equivalent, rate `eta_a G_s E(k)`, is its declared control |
| ER release, causal | IP3 through the two-stage cascade on `G_q`. A KC spike releases `I S(k+)`, where `S` is the same sensor and 1 when absent, and potentiates by `eta_e` times the release. The read is spike-locked, since Fig 5E reads no release at 0 s |
| Constants | `tau_k`, `tau_i`, `tau_a`, `tau_e`, `beta`, the clearance and `W_MAX` come from `RULE`. The two gains refit on Fig 6E's pins from the explant start 1 |
| Grid | 3 scales, 3 eligibilities and 2 depression forms: 18 variants, each named before any is read |
| mAChR-B | On the network, `G_s` is scaled by `1 - a X / (X + EC50(V))`. `X` is the compartment's lateral acetylcholine from its KCs' spikes. EC50 is log-linear between Manoim Wolkovitz's 516 nM at -80 mV and 1,470 nM at +40 mV. The absent arm has `a` 0, the constant arm fixes EC50 at rest, and the voltage arm reads the KC's own `V`. Manoim 2022: the receptor returns dopamine-evoked cAMP to baseline |

## M1's rows, on the one-KC instrument unless marked

Development rows select among variants: the pins refit to 1e-7, Fig 5E's cAMP and ER shapes at
Spearman 0.8 or more, a read at rest under `READ_CV`, and half the depression left at the first
post read. Held-out rows, which each variant predicts with no refit per mutant: Fig 2E's bounds;
the five receptor signs; Fig 6F and 6G within 25%; Fig 6B and 6D within 30%, or both under 0.1;
the DopR1 forward write off 1; Gq's potentiation lost, Fig S7D; the DopR2 baseline at 1, 2 and 4
days within 25% of Fig 6G's 0.827; dopamine alone and KC alone writing exactly 0; Hige's forward,
CS- and one-pulse rows; S4 at 40 min; Aso and Rubin's relief at a 20 s lead; and the weak cell's
off-target ratio at 0.5 Hz, at matched acquisition, against M0's 0.298. Each preparation's start
prints: 1 for Handler, the rest for Hige. Selecting among variants on held-out rows makes those rows
development data for every later stage.

## M1 on the network

- Module first. Under A at Turner's dilution, read the membrane of A's called cells and of its
  weak responders per launch. The weak responders are the odour's own, 9.8% at 0.22 reliability,
  against Honegger's 11% at 0.2 to 0.4. The voltage arm is a gate only if the weak responders'
  EC50 sits at least 10% below the called cells'. Otherwise the constant and voltage arms are
  rejected at module level, with the numbers.
- Stream. 19A's schedule runs the arm and its frozen twin, with `REST_LEVEL` re-solved at the
  variant's rest on the same Fig 4H row. For matched acquisition, one scalar on both gains puts
  A's first-episode cued MBON05 write at M0's. The reads are 19A's metrics, and per cell the weak
  responders' false write after A's episode, MBON05 and MBON11 apart.

## Persistence, M2 to M4, on the selected M1

| Candidate | Definition |
|---|---|
| M2-latent | Per pair `u`, copied from `w` when a trial writes more than 0.1 in log strength. While `E(k)` is up, `w` relaxes toward `u` at a rate at which one read restores half the gap. Content, addressed by the cue |
| M2-protect | Per pair `p`, raised by `(1 - p) 0.35` at such a write and decaying with `tau_p`. Every later write is scaled by `1 - p`. Zhao Fig 2B's 0 and 20 min points pin 0.35 and `tau_p` as development data |
| M3 | The alpha2 compartment, PPL105 and MBON18, as a parallel slow store with a route to the readout's teachers. It is built only if module rows show a context input reaching PPL105 and MBON18 reaching PPL101 or PAM07 and PAM08 directly or in two hops. Otherwise it is rejected with the missing operation named |
| M4 | Only if M2 and M3 fail distinct constraints |

The rows:

- Swap and erase `u` or `p` between matched trained and mock histories. Read whether the future
  follows the content, the susceptibility, or neither.
- Block dopamine during acquisition, the interval, the reminder or the test, with trained, naive
  and wrong-cue controls.
- Vary delay, read count, distractor count and overlap one at a time.
- Zhao, Hige S4, Yang's reduced diagnostic at both protocols, Berry's windows, Handler S3A and the
  DopR2 baseline.
- Run each candidate on the stream at matched acquisition.
- Count three budgets: allocated state and bytes, independent adaptive state
  (`interference.drivers` plus one per pair), and wall time. The coupled store at the matched
  independent account runs beside them.

## Added after the first rows

| Change | Reason |
|---|---|
| The level form's refusal prints each variant's backward reach, `W_MAX exp(-D_b)` | Every level variant missed the pins, and the reason is structural, not the solver's |
| M2-protect's pin is p's rise on the record's pairing from gamma4's rest, silent, with `lam` and the gains solved in turn | The one-KC instrument reads Zhao through the pairing, and a tonic background makes p's rise a draw |
| M2's latent is copied inside the event loop, as `alpha w + beta`, whenever the tag is over | A copy at `apply` only, which the one-KC instrument calls at reads, fought the pairing's own writes |
| M2-both: both declared states on one rule, no new constant | Each M2 holds a constraint the other misses. M4 proper, local and circuit, needs M3's route |
| The anatomy row reads the whole MaleCNS graph beside the stream's | The stream's mushroom-body graph keeps only part of MBON18's output, so a missing route there could be the selection's |

## Branches, as the roadmap declares

1. An M1 holds the DopR1 rows and cuts the lure or weak write at matched acquisition: the
   induction was the defect, and M2 and M3 enter on it.
2. No M1 predicts a held-out intervention without a refit: the unsupported operation is named.
3. M2 or M3 improves retrieval and interference beyond weaker acquisition or uncounted state: it
   is the candidate, and the other is the comparator on the next constraint.
4. Neither does: the full trade-off is reported. M4 runs only then.

## Gate

| Step | Command | Evidence |
|---|---|---|
| Cheapest | `python -m pytest tests/test_causal.py tests/test_selection.py` | M1's quadrature against a fine integration, the operations, the states' fork and copy |
| M1 rows | `python -m learn2fly.learning.selection --blocks transduction` | `data/selection-9r-m1.log`, bundle `induction-9r` |
| Network | `python -m learn2fly.learning.selection --blocks voltage anatomy stream` | `data/selection-9r-stream.log`, bundle `stream-9r` |
| Persistence | `python -m learn2fly.learning.selection --blocks persistence` | `data/selection-9r-persistence.log`, bundle `persistence-9r` |
| Suite | `python -m pytest tests`, `ruff check .` | Every other step's rows unchanged |

## Banned shortcuts

No refit per mutant. No constant is chosen on a held-out row before its prediction prints. No
learner gets a longer episode or a denser reinforcement. No oracle, cue identity or test flag
reaches the plasticity. A gate that is a smaller learning rate is not counted as a gate. Aversive
episodes are logged.

**Complete when** a candidate predicts held-out interventions and improves the
acquisition-specificity trade-off with no hidden baseline or retention regression, and the recovery
and intervention rows discriminate the remaining candidates, or the branch taken is recorded.
