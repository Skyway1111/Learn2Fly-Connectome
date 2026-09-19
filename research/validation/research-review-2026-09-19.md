# Research review at 805d24d, 2026-09-19

The dated source for the [roadmap](../../to-do.md)'s order after step 14. Two reviews read
revision `805d24d` on the same day as recommendations that changed nothing. One is a mechanistic
review of the teacher's and the induction's contracts
([source](research-review-2026-09-19-mechanistic-source.md)). The other reviews the KC code, the
operating points and the memory system
([source](research-review-2026-09-19-homeostasis-source.md)). This record combines them. Every
claim below that names the code, the data or a record was checked here before anything changed.
The second review's network runs were not repeated here and are marked as its own.

## What each review provides

| Review | Its evidence | Strongest contribution | Where it thins |
|---|---|---|---|
| Mechanistic: the teacher, induction, contracts | Code reading at the cited lines, the CPU suite, a minimal CPU-kernel tonic probe, a OneKC dose check, the archived summaries against 19A | The observation contracts. A forced tonic raster cannot dip, so step 14's missing omission signal is partly built in. The four diagnostics are four quantities and rank nothing. Chronic silencing gives the blocked arms a different history from the intact arm. A recorded cell's hold is not the population's rest, and a chloride Nernst is not a measured reversal. Its induction panel, Yamada 2024's forskolin-with-KC-activation LTD under PKA and CaMKII inhibition, is the sharpest discriminator on offer for the rejected chemistry | It puts the teacher's repair first. A suppressible DAN baseline is itself an operating point that re-solves the rest and the level, so it belongs with the other set points. It asks whether A's information survives when the readout cancels and does not measure where the information goes |
| Homeostasis: the KC code, the operating points, the memory system | Runtime probes on the revision, its own: `benchmark.codes` at three graded scales, a per-KC threshold calibration on 96 DoOR odorants disjoint from the bank, 19A's comparators on each code, twelve individuals on the full stream | One mechanism, hub cells, explains three recorded failures at once: the pair ratio no APL arm moved, B's punishment cancelling A through the cells that drive MBON11 hardest, and the novel lures. A per-cell set point solved on held-out odours moves sparing from 0.08 to 0.85 and novel lures from 0.54 to 0.14 under the unchanged rule, the first pass on either. Its next two constraints come with sizes: a 10% write against Hige's 80 to 90%, and two plastic outputs against about fifteen compartments | Its network numbers are one reviewer's runs and were not reproduced here. Threshold offsets move the a/b class mean 3.1 mV off Inada's Fig 2C, which it notes and leaves to the scaling arm. It lists DPM's synapses onto the APL, where Haynes 2015's evidence is GABA onto the alpha'/beta' KCs |

The two agree on the forced tonic spikes, on a return to the mushroom body before any new region,
and on 19B and the transfer steps as written. They differ on what comes first. The section on the
order resolves the difference.

## Claims checked here

| Claim | Check | Verdict |
|---|---|---|
| A `driven` tonic spike survives any inhibition | `lif._kernel` inserts every `force_nrn` event whatever the voltage and skips only a cell that crossed on the same step. `kernel.cu` ORs the `forced_at` bit with `crossed` | Holds on both kernels |
| `lif.V_GRADED` is frozen inside `@njit(cache=True)` and in the pool's workers | The kernel read the module global. `representation.graded` set it after the first compile. `gpu.launch` passed it at call time, and a pool worker imported its own module | Held. Fixed, with a test |
| `startswith("Yes")` scores a contested cell as required | Supp Table 2 col 5 for Fdg reads "Yes (Flood et al., 2013) No (Shiu, Sterne et al., 2022)" | Held. Fixed |
| The cued mean log strength counts edges with no gamma-4 synapse at `W_START` | The synapse table: 147 of the 1,999 KC-to-MBON05 edges, 7.4%, carry no gamma-4 contact, and 619 of the 4,184 onto MBON11, 14.8%, carry none in gamma-1 or pedc. `benchmark.written` weights by synapse. `launch_block` and `teacher.sequence` averaged over edges | Held. Fixed |
| The diagnostics rank four quantities | `feedback_table` reads a rewarded write with MBON05 blocked, `induction_table` a called-cell write 9R matched by construction, `context_table` a cue-only read, and `calibration_table` a rewarded write at another resistance | Held. The ranking is removed |
| `loop.level_table` runs the non-plastic MBONs at 31% of 13A's drive | One level for every KC-to-MBON edge, 2.002. The plastic edges carry the rest strength 3.27 on top, 6.54 against 13A's 6.381. The other 93 MBON cells carry 2.002 alone | Held. Step 20 |
| DPM is typed dopaminergic | `consensus_nt` reads dopamine on both DPM cells. Haynes 2015, read this session: GABA and serotonin by antibody and Gad1, VGAT and Trh knockdowns, and a picrotoxin-blocked chloride rise in the mushroom body | Held. Step 20 |
| Three of 19A's four bursts land after the odour | `GEOMETRY` is a 500 ms odour, `FORWARD_MS` 200, pulses at 0, 500, 1,000 and 1,500 ms | Held. Step 22 |
| The rest is identified to about 10% | `data/learning-rest.json`: w* 3.268, 3.248 and 3.588 from three starts | Held. Step 20 re-solves it |
| The launch block's charge criterion changed | The plan bound the block's four quantities at `teaching.CONVERGE` 1e-3. The code's charge row reads the trial CV, 0.034. The 10 ms arm's 0.0019 passed under it, and the stream path's 0.000255 meets the plan's bound | Held. Recorded in [the teacher](../learning/teacher.md) |
| Huang 2024 is absent from the comparison set | Fetched: Nature 634:1141. Voltage imaging over 500 flies and a connectome-constrained model, with MBON-gamma1pedc's inhibitory feedback onto PPL1-alpha'2alpha2 and PPL1-alpha3 gating MBON-alpha3's plasticity | Held. Added to [published models](../methods/published-models.md) |
| Hub cells, the calibration's sparing and lures, the twelve-individual stream | The reviewer's scripts outside the repository. The archived codes hold per-cue rows and not per-KC trials | Not reproduced. Step 20 reruns them inside the repository |
| The minimal tonic probe and the OneKC dose check | The first reviewer's. The code reading above gives the probe's answer | Not repeated |

## Defects

| # | Where | Defect | Disposition |
|---|---|---|---|
| 1 | `lif.V_GRADED` in `_kernel` and the pool | A `--graded` arm on the CPU or in the pool ran at 10 | Fixed. The scale is a launch argument on both paths, and `parallel.run_many` ships the parent's. `test_the_graded_scale_is_read_at_launch_by_the_kernel_and_the_pool` |
| 2 | `build_heldout.py`, `startswith("Yes")` | Fdg's two-study cell scored as required | Fixed. `required_call` returns no call for a cell that carries both. The set holds 113 conditions, required 9 with six. At the step-14 model it reads 0.530 on five of six seeds and 0.510 on one, required 0.583 (`data/heldout-contested.log`). The 114-condition set read 0.516 and 0.522 |
| 3 | `benchmark.launch_block`, `teacher.sequence` | The cued strength averaged over edges, diluted by the 7.4% with no gamma-4 synapse | Fixed. Both read `benchmark.written`'s synapse-weighted mean. The record's 3.19 and 2.84 are the unweighted values and stand as written |
| 4 | `teacher.diagnose_block` | Four quantities ranked by absolute size | Fixed. The sensitivities print unranked with their quantities. The records withdraw the ranking and keep the numbers |
| 5 | `retention.Runner.background`, both kernels | Forced tonic DAN spikes survive inhibition | Step 20: membrane-generated tonic activity, then the rest and the level re-solved |
| 6 | `loop.level_table` | 93 MBON cells at 31% of the calibrated drive | Step 20: one effective level for every KC-to-MBON edge |
| 7 | MaleCNS `consensus_nt` | DPM dopaminergic, so 32,795 synapses onto KCs and 3,521 onto the APL carry nothing | Step 20: a sourced override in `build_graph`, then the whole-brain scorecard, since every graph key changes |
| 8 | The point KC | Lobe APL contacts inhibit the spiking compartment, so the class order is an artifact | Step 20: calyx and lobe input split |
| 9 | `benchmark.GEOMETRY` | The odour ends before three bursts | Step 22: an odour that spans its reinforcement, scored beside the record |
| 10 | `data/learning-rest.json` | Three starts, three rests | Recorded. Step 20 |
| 11 | `teaching.launch`'s charge row | The trial CV in place of the plan's bound | Recorded. 14R names one bound |
| 12 | `teacher.sequence`, the blocked arms | Silencing precedes run-in, so the blocked and intact arms start the second pairing apart, 2.844875 against 2.843370 | 14R: acute forks from one acquired state |
| 13 | `kenyon.preparation`, `teaching.reversals`, the APL loading | A recorded cell's hold as population rest, a chloride Nernst as the reversal, a resistance chosen for a recruitment | Step 20 carries the hold as an intervention and the reversals as brackets |

## The order, and why

The homeostasis review puts the operating points first and the mechanistic review puts the
teacher's repair first. The operating points go first. A suppressible DAN baseline is one of
them, so the teacher's repair needs step 20's DANs either way. The KC half is the cheapest
decisive result on the table. It costs minutes on the card and, in the reviewer's runs, moves two
failing metrics to passing under the unchanged rule with the bank held out. The mechanistic
review's second priority, sensory information against synaptic storage and behavioural
expression, becomes 16A and runs before the compartment array, because its decoder decides
whether step 21 must repair expression or storage. The array absorbs 14C's identified pathways
and takes Huang 2024 as its comparison model. The one-shot write absorbs 9R2's induction panel.
19B and the transfer steps stay as written. The order is in [to-do.md](../../to-do.md).

Three requirements join the roadmap's list. An operating point is a set point solved on
held-out stimuli and frozen during an experiment. A diagnostic decoder locates information and
supplies none to the learner. A commanded input names what it cannot express.

## Dismissed and narrowed interpretations

| Interpretation | Why it does not follow |
|---|---|
| Step 14 disproves prediction-related teaching | It ran one reduced circuit under a tonic raster that cannot dip, with four diagnostics on four quantities |
| Output calibration is the dominant repair | Its 4% move is the largest of four incomparable sensitivities |
| A lower lure response is more biological | Flies generalise by similarity and choose by what is offered. The absolute lure score is an engineering stress test |
| One failed cAMP equation rejects coincidence chemistry | The rejected form wrote from receptor drive and eligibility with cAMP as a reporter. Yamada's downstream conjunction was never tested |
| The next missing ingredient is another slow variable, replay, or a body | 9R measured the first and its gains are small beside the code's. The present failures separate inside the olfactory circuit at a declared readout |
| Global APL inhibition can fix the overlap | Sparsening from 16.7% to 1.9% of KCs raised B's share over chance from 4.8 to 76 times, because hub cells fall silent last |
| The set point fixes the similar pair | The calibrated similar z, 0.96, stays input-limited against Chen's 0.54. The dissimilar r, 0.12, lands in Campbell's range |

## Verification this session

| Check | Result |
|---|---|
| `ruff check .` | Passed after the fixes |
| `tests/test_heldout.py`, the graded and pool tests in `tests/test_lif.py` | 4 passed in 42 s, the pool spawned |
| `python -m learn2fly.build.build_heldout` | 113 conditions, required 9 with six, Fdg excluded. `data/build-heldout-contested.log` |
| `python -m learn2fly.validation.heldout --seeds 6` on the card | Mean 0.530 on seeds 0 to 3 and 5, 0.510 on seed 4. `data/heldout-contested.log` |
| `python -m pytest tests`, the card present | 422 passed, 28 Brian2 deprecation warnings, 589 s. `data/tests-review-19.log` |
| The synapse table's zero-compartment edges | 7.4% onto MBON05 and 14.8% onto MBON11, counted on `mb-synapses.parquet` |
| Network reruns of 19A, 14 or the calibration | Not run. The archived results stand, with their old statistics named |
