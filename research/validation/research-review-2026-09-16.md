# Research review at e6fe6ae, 2026-09-16

The dated source for the [roadmap's requirements](../../to-do.md#requirements-every-step-carries)
and for the seams added on this date. The review read the repository at `e6fe6ae`, the
learning records, `plasticity.py`, `session.py` and `teaching.py`, the PC-ALM paper and code,
and the underlying sources. It did not rerun the GPU experiments. Each of its claims that names
the code or a source was checked here before anything changed.

## The review's reading

The next problem is a circuit that writes selectively, expresses what it learned, and generates
the right subsequent teaching signal, all under one frozen physiology. Only then can the project
tell what a long-term protected state must add. Step 7's contraction result, the failed gate
transfer, the odour rows' inactive pathway, and step 8's inverted feedback sign are the
findings, because each names where a plausible story stops working. The review's changes make
the completed steps' caveats conditions of the next results, and the roadmap carries them.

## Claims checked on the code and the sources

| Claim | Check | Verdict |
|---|---|---|
| Under matched drives every update composes to `w' = a w + b`, so a rest can hold while a learned contrast contracts | `plasticity._advance` and `_observe` multiply `alpha` and shift `beta` per event; `apply` composes them. [Retention](../learning/retention.md) measures 0.98778 per read | Confirmed |
| cAMP and ER calcium are observables that drive no update | `_observe` writes `er[i, c] += ip3[i, c]` after the potentiation factor is applied, and no update reads `camp` | Confirmed |
| `teaching.reversal` moved the network constant `lif.E_I`, not the recorded MBON | Confirmed on `teaching.py`. The seam is now MBON05's family row in `lif.E_I_FAMILY`, the network constant a declared arm, and `teaching.scope` counts each | Fixed, rerun below |
| The Nernst values -109.35 and -47.74 mV in the model's frame | `tests/test_teaching.py` reproduces them | Confirmed |
| Hige's spike dataset pools cell-attached recordings that impose no pipette chloride | `data/papers/hige-2015/main.txt` lines 837 to 841: n 1 or 2 per figure, "indistinguishable" from whole cell | Confirmed, recorded |
| "200 pA" is not a ceiling and not gamma-4 | Line 333: odour EPSCs in MBON-gamma1pedc "typically exceeded 200 pA" | Confirmed, corrected in [teaching loop](../learning/teaching-loop.md) and roadmap 8 and 14 |
| Session rasters are keyed by the experience counter, so probes a pairing apart differ | `session.experience_seed(seed, k)` | Confirmed. `Session.run(key=...)` draws from a named stream |
| A required check invoked a script under the ignored `data/` | `docs/simulation/verification.md` named `data/probe_gate_voltage.py` | Fixed: `python -m learn2fly.learning.interference --voltage` |
| The weak population is spread over more cells and a longer interval than the sources describe | [Gate](../learning/gate.md) "Limits" already said so | Confirmed, now a requirement |
| The cascade comparator's 0.12 at 40 min sits beside an SNR of 2.72 | [Bank](../learning/bank.md) "The cascade at matched state" | Confirmed, caveat recorded |
| PC-ALM's duals reset per inference call, `stop_gradient` precedes the weight step, Adam, shuffled batches, one epoch, a linear convergence theorem | `pcalm/inference.py` and `pcalm/training.py` on GitHub, the arXiv full text, fetched 2026-09-16 | Confirmed, recorded in [published models](../methods/published-models.md) |

Two of the review's readings were not adopted as written. A cell-level reversal override is
not built: MBON05 has two cells, one per hemisphere, and Hige's preparation names the type, so
the family row is the recording preparation and a cell row waits for a recording that needs
one. And the other experiment scripts under `data/` stay there for now, catalogued with their
SHA-256 in [assets](../assets/mushroom-body.md); the rule that an instrument a record invokes
lives in the repository applies from this date.

## The reversal on its own family, rerun

Model result, `python -m learn2fly.learning.teaching --blocks reversal pin`, six seeds, `data/teaching-step8-local.log`,
bundle `teaching-step8-local`. The family arm reaches 2 cells with 1,307 GABA synapses; the
network arm reaches 4,505 cells with 299,626. At the frozen 5% 20 Hz cue with the reference APL:

| Arm | clamp, pC | Peak, mV | gi, nS |
|---|---:|---:|---:|
| network -60 | +29.39 | -52.16 | 6.222 |
| MBON05 -109.35, the preparation | **-400.50** | **-62.80** | 6.222 |
| network -109.35 | -355.10 | -61.00 | 5.565 |

The network arm understated the MBON's own shunt: it hyperpolarized the APL with the MBON, so
the APL delivered 0.66 nS less. On the family row the conclusion of step 8 stands and is
larger. The pin grid changes only where it should: MBON21 and MBON29 keep their -60 mV counts
under the family arm, and MBON05 at the pinned level 6.936 still fires no spike at -109.35.

## The odour pathway, a class-specific operating point

Model result on the tree at `e6fe6ae`, in step 7's declared preparation
(`retention.odour_block`'s setup: Inada's hold at the family KC reversal, the 15 MOhm loading
control, `V_GRADED` 10, Turner's dilution), six trials. `representation.report` prints the same
per-class count for every odour of the bank, `python -m learn2fly.mushroom_body.representation --bank --held --dilution turner`:

| Cue | Recruited on Turner's criterion | alpha'/beta' L, R | alpha/beta L, R | gamma L, R | Fired on any trial |
|---|---:|---|---|---|---:|
| 4O:1M | 31 | 2, 14 | 1, 14 | 0, 0 | 54 |
| PA | 39 | 3, 18 | 2, 16 | 0, 0 | 99 |

The frozen plastic set is the gamma lobe's 1,557 cells and 165 others, and the KCs with a
gamma-4 synapse onto MBON05 are 1,039 gamma cells and 18 alpha'/beta' cells. Neither odour
recruits a gamma cell, so the 5 and 7 plastic edges are the others' non-gamma-4 contacts and
the zero gamma-4 synapse count follows. `lif.FAMILIES` puts the gamma classes 40 mV below
their Chen 2026 ramp threshold, the alpha'/beta' classes 10 mV and the alpha/beta classes 32 mV,
so the declared operating points decide which class an odour recruits before the PN-to-KC
mapping does. The mapping and the readout are therefore not the failure. The class operating
point is, and it is step 12's entry row. `representation.report` now prints recruitment per
class beside its totals.

## What changed on this date

| Where | Change |
|---|---|
| [Roadmap](../../to-do.md) | The milestone, the requirements section, 9's six rows, 12's entry, 14's sign and gain rows, 19's behavioural benchmark, corrections in 7 and 8 |
| `teaching.py`, `conditioning.read` | The reversal as one family's row with its scope; the clamp read takes the probed cell's own reversal |
| `session.py` | `experience_seed(seed, k, key)` and `Session.run(key=...)` |
| `interference.py` | `voltage_probe` and `--voltage`; `budget` reports bytes |
| `plasticity.Rule.nbytes` | The memory account beside `states` |
| `model_identity.py` | `--bundle` and `--check`; seven bundles under `research/assets/bundles/` |
| `representation.report` | Recruitment per KC class |
| Records | [Teaching loop](../learning/teaching-loop.md), [retention](../learning/retention.md), [gate](../learning/gate.md), [bank](../learning/bank.md), [mechanisms](../learning/mechanisms.md), [experiments](../learning/experiments.md), [KC reversal](../mushroom-body/kc-reversal.md), [evidence](../methods/evidence.md), [published models](../methods/published-models.md), [status](status.md) |
| Plan | [2026-09-16-induction](../../docs/plans/2026-09-16-induction.md) |

Not rerun: the loop, teaching and launch blocks of step 8 on the family row, since they read
the DANs and not the MBON's clamp; the plan's gate reruns them with 14's sign rows.
