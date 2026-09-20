# Step 20: operating points set by homeostasis, not by pins

Execution plan for [to-do 20](../../to-do.md), both tracks. Record:
`research/mushroom-body/operating-points.md`, bundle `operating-points-20`. The front-end rows
join [the dose model](../../research/olfaction/dose-model.md) and the transmitter override
[connectome](../simulation/connectome.md). Instruments: `learn2fly/mushroom_body/setpoint.py`
for the KC half and `learn2fly/learning/baseline.py` for the DAN and MBON half, on `kenyon`,
`representation`, `benchmark` and `teacher`. The step enters on step 14's model: `kenyon.FRAME`
Inada, `learning.TONIC` forced, `benchmark.REST_LEVEL` 2.002, `plasticity.RULE` unchanged.
Every replacement enters as a switch whose reference arm is the pin, and the reference arms
reproduce `teacher-14`'s clamp to the digit before any default flips.

## The pins, and what replaces each

| Pin | Where | Fitted to | Set point or repair | Solved on |
|---|---|---|---|---|
| Inada's -60 mV hold as every KC's rest and reset | `kenyon.preparation`, `FRAMES` | Fig 2C, 2B | Native rest from Chen's rows, `lif._KC`; the hold a leak shift on the probed cells alone | no fit |
| One PN-to-KC gain per contact, so PN synapse count predicts a KC's odour count at Spearman 0.64 to 0.70 | `lif.G_SYN`, no `ROUTES` row | nothing | Per-KC excitability at a lifetime-sparseness set point | 96 DoOR odorants disjoint from the bank |
| The class order, a/b 20.6% over a'/b' 11.1% | the point KC's lobe-heavy APL contacts, 33.6 per a/b cell | none holds | APL-to-KC contacts split by neuropil: calyx on the spiking compartment, lobe and peduncle named as an unmodelled output operation | anatomy |
| KC E_I -78.4 mV | `lif.E_I_FAMILY` | Fig 5D at the model's somatic APL conductance | Re-solved on the calyx contacts and carried as the bracket -72.7, -78.4, -109.3 | Fig 5D |
| Olsen's Eq 1, no lateral term | `kenyon.pn_rate` | Olsen 2010 | Eq 2: s = m Σ_24 r_i / 190, m 10.63 for every glomerulus, Olsen's own population setting | no fit |
| DoOR's untested pairs at 0 Hz | `kenyon._receptor_rates` `.fillna(0.0)` | nothing | NaN-aware statistics and measured-channel glomerular maxima. Wholly unmeasured glomeruli use `SFR`. Counts printed | no fit |
| DPM dopaminergic, 32,795 KC and 3,521 APL synapses carrying nothing | MaleCNS `consensus_nt` | nothing | `build_graph.NT_OVERRIDE = {"DPM": "gaba"}`, Haynes 2015; serotonin unmodelled and named | source |
| DAN tonic spikes forced at 0.888657 Hz, unable to dip | `retention.Runner.background`, `driven=True` | Vrontou Fig 4Q | A Poisson boundary node per DAN cell, fitted to native rate and short burst fraction | Huang 2024 Fig 1 for five PPL1 types. Other DANs retain the declared Vrontou transfer |
| MBONs silent at rest | no row | nothing | The same boundary drive on the six MBON types with native recordings | Huang 2024 Fig 1. Hafez and Hige remain separate preparation comparisons |
| `loop.level_table` at 2.002 on every edge, w* 3.27 on four plastic cells | `loop.level_table`, `Rule`'s factor | Hige 4H CS+ | One effective level E on every KC-to-MBON edge; the plastic factor is w / w* | Hige 4H CS+ at the rest |
| w* from a 3600 s fit, three starts 3.25 to 3.59 | `learning.rest` | the raster | The composed affine map's exact fixed point on the raster; the starts check that clipping never binds | the raster |
| MBON05 E_I -60 mV in the native stream | network default, `teaching.reversal` for recordings | no native chloride measurement | Keep the native arm and carry the pipette bracket -150.7, -109.35, -47.74 separately | Hige's solutions |

## Decisions

| Decision | Choice and reason |
|---|---|
| Order | Sources, front end, APL split, KC set point, then boundary and E solved jointly at APL-to-MBON weight 0.5. Recheck native baselines on the final circuit before w*, light calibration, and downstream runs. Preserve the sequential fit as an attribution stage |
| The KC frame | Initialize from Chen's complete native rest, reset, threshold, and tau_m. Native transfer remains an assumption. Inada's -60 mV hold enters `kenyon.preparation(cells=...)` as a leak shift on probed cells. His thresholds remain held out. Turner's -58 mV is a sensitivity arm |
| The set point | Per KC, the per-trial response probability on Turner's 3.5 SD criterion over the ensemble: 96 DoOR odorants with at least 20 measured receptors, disjoint from `representation.BANK` and `kenyon.ODOURS`, at Turner's dilution, two trials each, seed 7. Target 0.06, Turner's tuning width, 6 +- 12%. Eight passes of a bounded proportional update, offsets in -15 to +40 mV, then frozen. The solve's observable is per trial and the test's is Turner's 3 of 6, declared |
| The arms | Threshold offsets against PN-to-KC conductance scaling per cell, each at one set point and at class set points, Turner's 4.1, 10.7 and 2.3%. Offsets enter `lif.rules` after `operating_point` through `Params.operating` and `lif.OPERATING`, the dormant per-neuron threshold table, keyed by the reference graph and the arm so every derived graph of the circuit reads them. Scaling enters as `weight[edge] *= scale[post]` on the PN-to-KC edges, `teaching.scaled`'s idiom |
| What decides between the arms | Inada under his hold on the probed cells: Fig 2C's class thresholds and Fig 2B's rates move under offsets and not under scaling; Fig S1G's single-glomerulus peak and Fig 1G's slope move under scaling. Abdelrahman 2021's hemibrain row, 6 to 15% fewer synapses per PN-KC connection per added PN, is already in the graph's contact counts and identifies neither a conductance scale nor a threshold, so it is not a bound |
| The APL split | `kenyon.apl_split`: `mb-synapses.parquet`'s neuropil per APL-to-KC contact, `CA` on the KC's compartment and `PED` and the lobes removed from it, since the kernel has no presynaptic operation and the lobe contacts' operation is a named absence. The KC's total load onto the APL is unchanged. Fig 3B, 3D and 5D re-read on the calyx contacts and E_I re-solves there, the bracket printed |
| The boundary drive | One Poisson source per DAN and rated MBON. Signed coordinate brackets permit inhibition where the zero-source circuit exceeds its target. Per-type lambda and weight fit mean rate and burst fraction with feedback live. Validate on disjoint seeds. Multiscale Fano remains a prediction. The residual sign, unidentified source, and unmeasured DAN rate transfers remain assumptions |
| Up and down | Per DAN type at 6 seeds over 10 s windows: nothing; the light at step 14's `ns`; the same conductance at E_I; MBON05 commanded at 20 Hz on each receptor route. The rate rises under the light, falls under the E_I conductance and moves with MBON05 in the route's sign, each from the type's own baseline |
| E and the rule | `loop.level_table(E)` on every KC-to-MBON edge and launch factor w / w*. E solves on Hige 4H CS+ at rest and prints beside 13A's 6.381 and 19A's 2.002 times 3.268. With native boundary activity, run-in, gaps, silent probes, and rest update plasticity online so MBON-to-DAN feedback sees evolving strengths. Historical reference segments retain their declared coarse replay |
| w* | Compose per-edge affine maps over the 3600 s raster. Report beta / (1 - alpha), undosed contacts, and the weighted mean. Three starts verify the map and clipping, not finite-time convergence. Uniform initialization at that scalar remains a convention. Rest metadata includes boundary constants and effective level |
| `ns` | Step 14's calibration reruns on the boundary drive, `teacher --blocks calibrate`, so the light still delivers 16.2 spikes per cell on the first pulse; the change in `ns` is a moved pin, named |
| The front end's scope | Eq 2 uses Hallem's 24-channel population proxy with channel-specific SFR imputation. Local drive uses measured-channel glomerular maxima, with SFR only where no channel is measured. Whole-OSN and individual-receptor assays are distinct. Olsen's DM4, DL5, VM7 and DM1 parameters are checks. Masked counts and A/lure overlap print |
| The scorecard | `physiology` and `--candidate` at one code, `reflexes` with both nulls, after the graph rebuild. Shiu's own model's 0.829 on the screen is the reviewer's number, not reproduced here, and is the floor for any "lower level" claim; step 20's own bound is that no column falls below `physiology-14.log`'s row without the moved column named. Reproducing Shiu's screen inside the repository is 13B's |
| Attribution | The comparators and the codes, seconds each, run at every stage: the pins; plus the front end; plus the split; plus the set point; plus the boundary drive; plus E and w*. The stream runs at three stages: the pins on this code, the set point alone on the old front end, and the result. The reviewer's homeostatic row, sparing 0.853 and novel lures 0.139 at twelve individuals, is the reproduction target for the middle stage |
| Welfare | Six stream arms require 144 punishment episodes including twins. An interrupted middle-stage run adds 24 delivered episodes to the actual budget. Memory preflights, boundary calibration, modulation, and the KC solve deliver no punishment; PPL101's `ns` calibration illuminates two cells |
| Code | `setpoint.py`: blocks `ensemble`, `solve`, `bank`, `inada`, `apl`. `baseline.py`: `boundary`, `modulation`, `level`, `rest`, `stages`, `stream`. Edits: `build_graph.NT_OVERRIDE`; `kenyon.pn_rate` takes the odour's receptor Series; `kenyon._receptor_rates` and `_by_glomerulus`; `kenyon.preparation(cells=)`; `kenyon.apl_split`; `lif.rules` reads `OPERATING` by reference; `loop.level_table` and `Rule`'s factor; `learning.rest`; `build_hige.py` reads S2A's pre-pulse rasters and Fig 1's pre-odour spikes; `build_campbell.py` or a sourced constant with its figure. Tests: `tests/test_setpoint.py`, `tests/test_baseline.py`; Eq 2 at s = 0 equals Eq 1; a NaN pair reaches no statistic; the per-neuron threshold reaches the CPU kernel, the pool and the card; E on every edge and factor 1 at w*; a boundary node's spike reaches only its cell |

Execution follows source-led revisions in the [operating-point record](../../research/mushroom-body/operating-points.md).
Hige's zero pre-pulse counts cannot identify Fano variability. Huang 2024's author-detected
spikes now constrain native rates and burst fractions for 11 types. The five-second Fano
fit fails its burst prediction. Vrontou and Hafez remain preparation comparisons. Unmeasured DAN
types retain the declared rate transfer. See the record for source acquisition and intervals.
Campbell Fig 4C gives named-pair calcium means. Spike proxies remain unscored without its observation model.
The native α′/β′ reset exceeds the starting Inada threshold and censors the ensemble batch.
Both arms initialize from Chen's complete native frame. Offsets remain relative to Inada,
with a 0.1 mV threshold-over-reset floor. Inada remains held out. An extended 32-pass solve
follows the eight-pass miss and separates slow convergence from bounded cells.
KCs without stimulated olfactory PN input retain native settings, since their excitability
is unidentifiable on this ensemble. Frozen fits are revalidated after the eligibility correction.

| Quantity | Source | State |
|---|---|---|
| Turner's tuning width 6 +- 12%, his -58 mV hold, 0.1 +- 0.4 Hz | Turner 2008, text, `data/papers/turner-2008/main.pdf` | 6–14 tested odours per cell. The approximately 3% answering at least 10 of 25 is a reviewer-derived prediction, not a direct source bound |
| Inada's hold by hyperpolarizing current, voltages uncorrected | Inada 2017 STAR Methods | read this session |
| Olsen's Eq 2, m 10.63 for all glomeruli, the 190 | Olsen 2010 | read this session |
| DPM releases GABA and serotonin, not dopamine | Haynes 2015 eLife 4:e03868 | read at the review |
| MBON-alpha3 spontaneous 12.1 Hz ex vivo | Hafez 2023, `data/papers/hafez-2023` | read and preparation corrected |
| MBON-gamma1pedc's subtracted spontaneous rate | Hige 2015 Fig 1 rasters | zero visible baseline events under the hold, native rate unidentified |
| PPL1-gamma1pedc baseline variability | Hige S2A's ten pre-pulse rasters | zero visible events, Fano undefined. Huang author traces supply native data |
| Campbell 2013's dissimilar population r | J Neurosci 33:10568, Fig 4C | source fetched. Means 0.15 and 0.11 concern two named odour pairs, not every dissimilar pair |
| Abdelrahman 2021's anatomy row | PNAS 118:e2102158118 | read this session; not a bound |

## Rows

| # | Measurement | Bound or prediction |
|---|---|---|
| 1 | `build_graph` with the override: the invariants, DPM's sign, its 36,316 synapses now inhibitory; `reflexes` six seeds with both nulls | Invariants hold; the gate's changed checks named |
| 2 | Eq 2 against Eq 1 on the bank at the PNs: glomeruli above half R_max for half the bank, 14 under Eq 1; the bank's mean pairwise PN cosine, 0.53 under Eq 1 | Prediction: fewer saturated glomeruli and a lower cosine; Olsen's four glomeruli within his printed R_max and sigma |
| 3 | The mask: masked receptors per bank odour, A and the lure's shared masked set, the similar and dissimilar PN r with and without the mask | Reported; the similar PN r falls when the shared set leaves the statistic |
| 4 | The split: APL-to-KC contacts per class in CA against PED and the lobes; Fig 3B, 3D, 3E and 5D on the calyx contacts; E_I re-solved with the bracket | 5.3 and 5.5 calyx contacts per a/b and a'/b' KC; Fig 5D within 2.5% at the re-solved E_I |
| 5 | Four arms: pass count, offset or scale distribution, within-class PN-contact Spearman, threshold means | Record the eight-pass miss and extended solve. Identified-cell class means within 0.01 of their declared targets. Unstimulated KCs retain native values |
| 6 | The held-out bank on each arm: recruitment on Turner's criterion, per class, silent fraction, KCs answering 10 or more, similar and dissimilar z, dissimilar population r, hub cells' MBON05 share | Turner 6 +- 5% and the class order a'/b' above a/b above g; 10 or more at about 3%; Campbell's named pairs as unscored spike proxies with calibration overlap disclosed; Chen's similar z as an input limit |
| 7 | Inada's rows under his hold on the probed cells, each arm | Fig 2B within a factor of two; Fig 2C within 2 SEM on the arm that decides; S1G's peak at most 15 mV |
| 8 | Boundary lambda, weight, rate, burst fraction, and multiscale Fano before and after E | Final-circuit rate within 5% and burst fraction within the recorded interval, or each miss named. Fano remains a prediction |
| 9 | Modulation: light, E_I conductance, MBON05 commanded on both routes, per type | Up under the light, down under the conductance, the route's sign under MBON05, each from its own baseline |
| 10 | E on Hige 4H CS+ at the rest; the level table beside 13A's and 19A's; every MBON's evoked spikes under the bank at E | Within `benchmark.LEVEL_TOL` of the solve; the 93 cells' drive relative to the four |
| 11 | Per-edge fixed points, scalar mean, undosed contacts, three trajectories, tau_s | Three-start affine-map residual within 1e-6. Report clipping and remaining trajectory gaps separately |
| 12 | `teaching --blocks launch`, `teacher --blocks calibrate launch` | Converge at 2 ms, 10 ms and the block; `ns` per type reported beside step 14's |
| 13 | The stages: comparators and codes at every stage; the stream at three stages, clamp and light, 19A's metrics | The pins stage reproduces `teacher-14` to the digit; the middle stage against the reviewer's row; the result against 19A's bounds |
| 14 | `physiology` and `--candidate`, `heldout --seeds 6` | No column below step 14's row without the moved column named |
| 15 | Each replaced pin with what moved: recruitment, Fig 2C, E_I, `ns`, E, w*, MBON05's spikes per odour | The record's table |
| 16 | Budgets and walls per block; bounds and censoring | Reported; the set point and the boundary nodes add no learned state |

## Branches, declared before any row prints

1. **Offsets hold Turner and miss Fig 2C; scaling holds Fig 2C and misses S1G.** Then each arm
   names its recording, both stay as declared arms, and the offset arm is the candidate for the
   stream, since Fig 2C was read under a hold that the arm reproduces as an intervention.
2. **No single set point gives the class order.** Then class set points are adopted and the order
   is a set-point fact, not an anatomical prediction, and the record says so.
3. **The set point removes the hub cells and the stream does not move as the reviewer's did.**
   Then the middle stage is the reproduction attempt, the differences between his outside scripts
   and the repository's path are named, and the result stage stands as the measurement.
4. **No lambda and w match both the rate and the Fano factor.** Then the reachable pairs print,
   the rate is matched and the variability miss is recorded; a bursting or correlated boundary is
   the next candidate, named and not built.
5. **E on every edge makes MBON21, MBON29 or a feedback DAN change the write.** Then the moved
   quantities print and 14R inherits the DANs as they are.
6. **A DAN dips under the E_I conductance but not under MBON05 on either route.** Then the
   feedback's strength, not the baseline, limits the omission signal, and 14R reads it.
7. **The override or Eq 2 lowers a scorecard column.** Then the sourced change stays, the moved
   column is named, and the row is 13B's return gate.

## Gate

| Step | Command | Evidence |
|---|---|---|
| Cheapest first | `python -m pytest tests/test_setpoint.py tests/test_baseline.py tests/test_kenyon.py tests/test_loop.py tests/test_lif.py` | Eq 2, the mask, the per-neuron threshold, E, the boundary node |
| The graph | `python -m learn2fly.build.build_graph`, `python -m learn2fly.validation.reflexes` | invariants, `data/build-graph-20.log`, `data/reflexes-20.log` |
| The front end and the split | `python -m learn2fly.mushroom_body.setpoint --blocks apl`, `python -m learn2fly.mushroom_body.representation --bank --held --dilution turner` at each front-end switch | `data/setpoint-20-apl.log`, `data/representation-20-*.log` |
| The solve and the bank | `python -m learn2fly.mushroom_body.setpoint --blocks ensemble solve bank inada` | `data/setpoint-20.log`, the frozen tables under `data/operating/` |
| The boundary and the level | `python -m learn2fly.learning.baseline --blocks boundary modulation level joint rest launch final-modulation` | `data/baseline-20-*.log`, frozen tables under `data/operating/` |
| The loop | `python -m learn2fly.learning.teaching --blocks launch`, `python -m learn2fly.learning.teacher --blocks calibrate launch` | converge to the digit at every launch |
| The stages and the stream | `python -m learn2fly.learning.baseline --blocks stages stream` | `data/baseline-20-stream.log`, `data/baseline-20-*.parquet`, bundle `operating-points-20` |
| The scorecard | `python -m learn2fly.validation.physiology`, then `--candidate`, `python -m learn2fly.validation.heldout --seeds 6` | one row each at one code |
| Suite | `python -m pytest tests`, `ruff check .` | the reference arms unchanged to the digit before the flip |

## Banned shortcuts

No set point solved on any bank odour, on A, the lure, B or a load cue. No offset, scale,
lambda, w, E or w* refit on a stream metric, a scorecard column or Chen's z. No arm chosen for
the recruitment it produces. No forced spike on a DAN or an MBON outside a declared
reinforcement burst. No pin re-fitted to a figure once its set point exists; a set point that
misses a figure misses it. A bound whose source was not read or digitized this step is a
prediction, printed unscored. A recorded cell's hold reaches the probed cells alone.

## Complete when

Every pin in the table above is either replaced by a set point solved on stimuli the benchmark
never uses and frozen, or carried as a bracket with its ends printed. Turner's recruitment rows
hold on the bank or their misses are named. Campbell's named pairs disclose the calcium-frame
and calibration-overlap limits. A DAN's rate rises under light and falls under inhibition from its own
membrane-generated baseline. E covers every KC-to-MBON edge. Per-edge fixed points satisfy the
composed map, with heterogeneity and undosed contacts reported. The loop converges, `ns` is recalibrated, and 19A's stream and the physiology
scorecard are rerun on the result with every metric beside 19A's, 14's and Shiu's floor. The
record holds rows 1 to 16 with bundle `operating-points-20`, each replaced pin with what moved,
`status.md` and `TRAPS.md` point at it, and the roadmap's 20 carries the branches taken.
