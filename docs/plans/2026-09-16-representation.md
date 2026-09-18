# Step 6: representation fidelity

Execution plan for [to-do item 6](../../to-do.md): Inada's holding conditions, the APL
candidates at matched loading, the observation model, the odour bank, and the branch each
outcome takes. Step 1's results and the unrun design are in
[APL controls](../../research/mushroom-body/apl-controls.md). Step 6's results go into a new
`research/mushroom-body/odour-representation.md`, which takes over that document's
"Representation experiment" section. apl-controls.md keeps the APL rows and a pointer.

## Reconnaissance already run

Model results from three probes on the graph and the prescribed rates alone, no kernel
launched: `%TEMP%/learn2fly/claws.py`, `obs.py` and `hold.py`.

- The circuit already has 5.05 PN claws per KC, median 5, p10 2, p90 8, each edge a median 17
  synapses. Equalising weight per claw, capping a claw's drive at the p50 to p99 of all claws,
  and keeping only a KC's top 2 to 4 claws all move the similar-odour drive r between 0.955 and
  0.967, and the top-6% binary r between 0.756 and 0.804, against 0.967 and 0.804 now. No
  per-claw re-weighting closes the 0.85-to-0.48 gap. The similar-pair overlap is inherited from
  the prescribed PN-rate correlation, 0.958.
- Chen's ROI is one KC soma, about 175 per imaging plane, its response a 6 s dF/F after a 250 ms
  pulse, with every ROI in the correlation vector, responders and not. Drawing 175 of the model's
  KCs and adding per-ROI noise to its own top-6% code gives Fisher z 1.19 +- 0.33 similar and
  0.48 +- 0.17 dissimilar without noise, 0.76 and 0.37 at SNR 2, 0.43 and 0.22 at SNR 1, against
  Chen's normal-sleep 0.55 and 0.42 with a per-fly spread of roughly 0.15 to 1.0. The observation
  model can carry the whole gap.
- A `lif.FAMILIES` rest patch is exactly Inada's holding current. A constant injected current is a
  leak shift at fixed leak conductance. Setting the three KC rows' rest to -60 mV leaves v_th,
  v_reset, tau_m and R_in untouched and implies -0.8, -1.8 and -1.2 pA for a/b, a'/b' and g.
- Passive algebra makes the Fig 1G slope a function of the Fig 1D peak, not of the hold. A 10 to
  11 mV single-glomerulus peak gives slope 0.85, Inada's 15 mV cap gives 0.80, and the model's
  24.6 mV gives 0.71 against the 0.609 it reads. Fig 1D and Fig 1G are one constraint.

## Decisions

| Decision | Choice and reason |
|---|---|
| The holding current | `kenyon.preparation()`, a context manager setting the three KC `lif.FAMILIES` rows' rest to `INADA_HOLD_MV = -60`, with v_th, v_reset, tau_m and R_in unchanged. `reference_leak` re-keys on `repr(FAMILIES)`, so its cache invalidates, and `model_identity`'s `rules=` hashes every uppercase `lif` name, so the arm stamps its own identity. The shape is `conditioning.apl_resistance`'s. No `lif.py` edit |
| The chloride reversal | The same context manager sets `lif.E_I` to `INADA_E_I_MV = -109`. Inada's pipette holds 1 mM KCl against 117 mM external chloride, so E_Cl is -122 mV, which is -109 in the uncorrected frame the model works in. The project's -60 is Wilson and Laurent's PN recording under a different pipette. Without this change the hold sits at E_I and Fig 5D's -10 mV is unreachable by construction. Declared per preparation, never the network default |
| The intrinsic frame | Chen's rest, threshold and tau_m stay. The Inada arm changes protocol facts only. The 19 mV threshold-distance difference against Inada's uncorrected -39, -44 and -36 is reported as a declared mismatch, not patched |
| The observation model | Three axes reported side by side and never mixed. Prescribed PN rate. KC spike count on Turner's criterion, 3.5 SD of baseline over 0 to 2 s on at least 3 of 6 trials, his 71-cell sample size. Chen's calcium proxy, 175 KC somata drawn at random, a 6 s window, every ROI in the vector, per-ROI noise at a stated SNR. Chen's z is compared only on the third |
| The repeat reliability | The six seeds are repeat trials of one preparation, so the same-odour across-seed r is the model's reliability and the ceiling on every pair r. Reported before any pair comparison |
| The odour bank | Turner 2008's own 25 odorants at his 1:1,000 through `kenyon.door_rates`, plus Chen's 4O:1M and 1O:4M; DoOR carries 23 of the 25, so 25 stimuli. The recruitment bound's own panel, so this step selects no odour. The concentration mismatch, Hallem at 1:100 against Turner's 1:1,000 and Chen's 1:37.5 to 1:1,000 by odour, is declared, not corrected |
| The correlated-PN control | `Stimulus(idx, rate_hz=m, scale=per_PN_rate)` with `m` a per-ms gamma series of mean 1 shared by every PN: a common multiplicative gain at matched marginal rate. The timing arm splits the same draw into ten latency groups, one `Stimulus` each, at a declared jitter. Both use `lif.Stimulus` as it stands |
| The per-claw arm | A falsification row, not a candidate: one kernel run of the equal-weight-per-claw map to confirm on the real circuit what the off-GPU probe reads. `replace(sub, weight=...)` on the PN-to-KC edges alone |
| The instrument | A new `representation.py` holds the bank, the three observation models, reliability, reuse, the PN controls and step 5's read-back. `kenyon.py` is 589 lines under a file-length waiver for two topics already, and must not import `learning.py`. `kenyon.py` gains `preparation()` and a `--held` flag that puts it in force for the Inada figures, because Inada's protocol constants already live there. `representation.py` imports it, so there is one home and no import cycle |
| The record homes | `odour-representation.md` takes the holding conditions, the observation model, the bank, reuse, reliability, overlap and the branch. `apl-controls.md` takes the strength, locality and persistence assignments beside its existing candidate table, and a pointer where the unrun design was |

## The rows

| Row | Instrument | Window and population | Bound |
|---|---|---|---|
| Fig 1D at the hold | `kenyon.py --held --circuit` | Peak over 300 ms per (KC, glomerulus) pair; the max of a draw matched to S1G's 67 pairs from 9 KCs, not the max over 1,000 probes | 15 mV at 150 Hz, inside S1G's 0 to 15 range |
| Fig 1G at the hold | the same run | KCs receiving both glomeruli, mean over 300 ms | Slope 0.85 at R2 0.81; a/b 0.89, a'/b' 0.75, g 0.86 |
| Fig 5C and 5D at the hold | `kenyon.py --held --apl-only` | Last 100 ms of 1,000 ms light minus the pre-light baseline | -10 mV saturation, PTX share 0.61, PTX plus CGP 0.26 |
| APL strength | `representation.py --apl` | Recruitment and the pair r over the bank, APL resistance and `V_GRADED` scanned, the whole-cell loading control retained | A global rescue identifies effective inhibition, not spatial computation |
| APL locality at matched loading | the same | Whole cell at 15 MOhm against eight nodes at 120 MOhm, the six-seed table's arms, on the bank | The step 1 rows, similar r 0.843 and 0.860, are the entry |
| APL persistence | the same | The KC row of `GABA_B_ROUTES` in force: early inhibition, decay, the 500 ms offset | Fig 3F -5.5 to -2.5 mV, Fig 3H -2.5 to -0.7 mV |
| Recruitment on Turner's criterion | `representation.py --bank` | 0 to 2 s, 3.5 SD of baseline on at least 3 of 6 seeds, 71 KCs drawn | 6 +- 5% per odour over 25 odours |
| Repeat reliability | the same | The same odour seed against seed, on each observation model | Reported first; it caps every pair r |
| Reuse across the bank | the same | Per KC, the share of the bank it answers; `sum p_i^2 = N q^2 + N Var(p_i)` against the uniform null | Uniform usage is not a target. The excess over `N q^2` is the report |
| Overlap on Chen's model | the same | 175 somata, 6 s, every ROI, noise at SNR infinite, 3, 2 and 1 | Similar z 0.52 and dissimilar z 0.42, the per-fly spread carried |
| Per-claw drive | `representation.py --claws` | The equal-weight map on the same bank and observation models | Off-GPU it moves the binary r by 0.05. The kernel row confirms or refutes |
| Independent against correlated PN | `representation.py --pn` | Matched marginal rates and histories; recruitment, reliability and both pair r | A difference is an input-statistics result, never a KC mechanism |
| Step 5's read-back | `representation.py --trained` | Step 5's train function on `kenyon.odour_stimulus` cues, a similar and a dissimilar pair, `conditioning.circuit`'s `plastic` strengths before and after, on snapshot branches | B's change equals its measured shared-cell share times A's change |

## Branches, as the roadmap declares them

- If per-claw drive at Inada's holding conditions brings the similar-odour r inside Chen's 0.48
  bound, adopt it. The off-GPU probe predicts it will not. The kernel row decides.
- If only APL locality at matched loading does, record locality as the best-supported explanation
  among the tested candidates, with its loading control.
- If neither does, record the overlap as a stated representation limit and carry it as a declared
  parameter of step 7, with an observation-model account stating how much of the 0.85-to-0.48 gap
  the 175-ROI draw and the dF/F SNR carry, and how much the circuit must.

## Gate

Off-GPU first every time: `python -m learn2fly.mushroom_body.representation --dry` prints the bank's PN rates and the
job count before any launch. Then each command under
`python C:/Users/skywa/.claude/tools/gpu-run.py --label step6 --`. `python -m learn2fly.mushroom_body.kenyon --held
--circuit` writes `data/kenyon-step6-inada.log` and `--held --circuit --apl-only --e-i X` the
reversal scan to `data/kenyon-step6-ei.log`. `python -m learn2fly.mushroom_body.representation --bank --claws --pn
--apl` writes every arm to `data/kenyon-step6-bank.log`, and `--trained`, with `--shuffle`,
writes `data/kenyon-step6-trained.log` and `-shuffle.log` once step 5's function exists.
`python -m pytest tests` passes, with `tests/test_kenyon.py` gaining the
preparation's algebra, that the rest moves while v_th and R_in do not and the cache invalidates
and restores, and `representation.py`'s pure functions, Turner's criterion, the reliability
estimator and the correlated draw's marginal rate. `ruff check` and `ruff format` run on my files
only. The record, status, TRAPS, benchmarks and the roadmap carry the outcome and the branch taken.
