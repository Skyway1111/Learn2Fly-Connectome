# Step 3: bound and localize the write, and pin the resting point

Execution plan for [to-do item 3](../../to-do.md): decisions, phases, predictions, and the
gate. The findings come from the code, from the two reviews' cross-check in the
[timing rule](../../research/learning/timing-rule.md#after-the-freeze-the-two-reviews-cross-checked),
from three probes run on 2026-09-15 outside the repository (the synapse-file census, the
bounded refit on the fit's own rasters in 50 ms pieces, the closed-form resting point), and
from the sources: Turner 2008 and Hige 2015's supplement (local, `data/papers/`), Sun 2018,
Berry 2012, Cohn 2015 and Vrontou 2021 (fetched, PMC). Step 2's record stays the timing rule.
This step's record is a new document, `research/learning/bounded-rule.md`.

## Acceptance, made checkable

| To-do clause | Evidence that closes it |
|---|---|
| One bounded state per KC-to-MBON pair and compartment, untouched contacts at one | `Rule.w` has shape (replicates, edges, compartments), starts at 1, and an edge's kernel factor is `1 + sum_c share_c (w_c - 1)`. A test puts half an edge's synapses in a dosed compartment and reads the linear mix, never the shared log. A test drives a strength with a huge dose and reads it inside `[0, W_MAX]` to the last bit |
| Potentiation on the headroom, depression on the strength | Between events `w` shrinks by `exp(-eta_a dAcc)`. At a KC spike the headroom `W_MAX - w` shrinks by `exp(-eta_e I)`. The scipy oracle integrates the same equations and agrees within 1e-9 |
| Refit the two gains on the same two Handler points and record the movement | `python -m learn2fly.learning.learning --fit` prints the old and the new gains side by side with the ceiling's floor, `data/learning-fit-step3.log`. The rule hash changes and every block prints it |
| Pin a tonic DAN rate and a spontaneous KC rate as declared assumptions | `learning.TONIC` names both rates with their sources, and the record's assumption table carries them. Berry 2012 and Cohn 2015 give no rate. The KC rate is Turner 2008's and the DAN rate is Vrontou 2021's digitized PPL1-gamma1pedc baseline |
| Measure the resting point and its relaxation constant | `python -m learn2fly.learning.learning --rest`: Poisson rasters at the pinned rates through the rule alone, `w*` and `tau` fitted from three starts, the closed form beside them, a rate grid with the 40 min contour. The background block reads the same relaxation on the network |
| Read them against Berry's forgetting and Hige's 40 min LTD | The rate grid names the largest `r_KC r_DAN` at which a depression outlasts 40 min. The S4 block reads the model at 10, 20, 30 and 40 min after one pairing under the pinned background |
| Scan `tau_d` under the sensor's kinetics and `tau_k` over its flat grid | `python -m learn2fly.learning.learning --scan`: the gains refit at each grid point on the rule alone, the four Handler bounds, the unpaired coupling, `w*` and `tau` per point, `data/learning-scan.log` |
| Wire `HIGE_BOUNDS`, return every block's bounds to the verdict | Every block returns `list[tuple[str, bool]]`. `main` prints one table of every declared bound and exits nonzero on any miss. A unit test feeds the verdict a missed row |
| Compare launch lengths on a near-threshold circuit with endogenous DAN spikes | The launch block: the 5% cue at 100 Hz, where the PAMs fire about ten spikes of their own, under the pinned background, one pairing at four launch lengths on one raster, with charge, spikes, the DANs' own spikes and the final strengths read together |
| The 10 s odour and the anatomical dose stay inside the bound | Both rows print their saturated count and their whole-cell factor. No strength leaves `[0, W_MAX]` and no output cell spikes at the read |
| The report's exit code covers every declared bound | The bounds table below is the declaration. `learning.main` returns 1 on any declared miss and 0 otherwise. The reported predictions print beside the bounds and never gate |

## What the code, the graph and the papers say

**One efficacy scales contacts the dopamine never reached.** The plastic set has 5,662
edges and 9,196 (edge, compartment) cells with a synapse. 2,854 edges span more than one
labelled compartment, 652 of MBON05's 1,146. `Rule.apply` folds the compartments into one
log efficacy and both kernels scale every contact of the edge by `exp(u)`. Independent
contacts need no kernel change: a per-edge factor `1 + sum_c share_c (w_c - 1)` is still
one float32 per edge and run.

**The crepine holds a sixth of the gamma-4 output's contacts, unlabelled.** MBON05 receives
2,906 of its 17,180 KC synapses (16.9%) in CRE, MBON21 21.4% and MBON29 17.4%, and every one
reads `<none>`, so it stays at 1 under any dosing. PAM08, PAM07 and PAM01 put 3,309, 1,160
and 3,585 synapses onto KCs in CRE, a tenth of their gamma-lobe count: the medial tip of the
gamma lobe crosses the neuropil boundary. `COMPARTMENT_DANS` lists gL, PED and aL, so
`build_mb_synapses.compartments` builds no tree over CRE. MBON11's unlabelled contacts are
different. 2,438 (9.9%) sit in `CentralBrain-unspecified` with no DAN reference, and 1,764
(7.2%) in a1 sit on its alpha-lobe axon under PAM11, not PPL101. Under independent contacts
MBON11's PPL101-dosed share is 78%, the ceiling on Hige's 90%.

**The bounded refit is feasible under a compartment read, not under the whole-cell read.**
On the fit's own rasters, composed in 50 ms pieces (potentiate, then depress, per piece), the
per-(cued KC, g4) drives are `Acc` 50,510 forward and 31,530 backward and `Pot` 0 and 25.7.
Read on the cued edges' g4 contacts alone, Handler's ROI, the backward point is reachable
above a ceiling of 4.05 (4.45 at `tau_k` 1 s). Read on MBON05's whole-cell charge with its
30% undosed contacts at 1, the floor is 12.6 (16.0 at 1 s) and the gains move 1.9 and 1.2
times. The whole-cell model puts Handler's dendritic observation onto contacts Handler did
not image, so the fit reads the compartment.

| Ceiling, ROI read, `tau_k` 3 s | `eta_a` (times frozen) | `eta_e` (times frozen) | `w*` at 0.2, 1, 5 Hz DAN | `tau` at (1, 0.1) Hz | `tau` at (0.2, 0.01) Hz |
|---|---|---|---|---|---|
| 6 | 2.16e-5 (0.68) | 0.0467 (0.56) | 2.55, 2.67, 3.29 | 0.9 min | 40 min |
| 8 | 2.16e-5 (0.68) | 0.0274 (0.33) | 2.41, 2.53, 3.14 | 1.0 min | 49 min |
| 16 | 2.16e-5 (0.68) | 0.0106 (0.13) | 2.27, 2.39, 2.99 | 1.3 min | 59 min |
| 32 | 2.16e-5 (0.68) | 0.0048 (0.06) | 2.22, 2.33, 2.93 | 1.3 min | 64 min |

**The resting point is not the anatomy, under any ceiling.** Under a steady dopamine trace
`D = r_DAN tau_d` (the uniform dose sums to one per compartment pulse) each spontaneous KC
spike shrinks the headroom by `exp(-eta_e D)` and the strength by `exp(-eta_a tau_k D)`. The
fixed point is `w* = W_MAX (1 - exp(-eta_e D)) / (1 - exp(-(eta_e + eta_a tau_k) D))` and
the relaxation rate is `r_KC (1 - exp(-(eta_e + eta_a tau_k) D))`. The two Handler points
fix the ratio of the gains, so `w*` sits at 2.2 to 2.7 times the anatomical strength for
every ceiling from 6 to 32, and the relaxation takes one minute at Turner's 0.1 Hz KC rate
and a 1 Hz DAN. Hige's LTD outlasts 40 min, which needs `r_KC r_DAN` under about 0.002 Hz
squared. This is the step's central measurement, and it is a falsification with a number.

**The rates.** Turner 2008: KCs in vivo held at -58 mV fire 0.1 +- 0.4 spikes/s, n 71, and
14 of the 71 fired no spontaneous spike (`data/papers/turner-2008/main.txt`). Vrontou 2021
(PMC8612741) recorded all six mushroom-body PPL1 types whole-cell in vivo. PPL1-gamma1pedc,
gamma1 and gamma2alpha'1 are "persistently active" and the alpha types "sporadically
firing". Fig 4K and 4Q show the gamma1pedc pre-odour baseline at about 1 Hz, gamma1 at about
2 Hz and the alpha types near 0, on a 400 ms moving average with the 1 s before the valve as
the baseline. No PAM cell has a recorded rate. Berry 2012 imaged MP1 and MV1 with GCaMP3 at
2 Hz and reports "activity per second" with no event rate. Blocking DAN output after
training enhances 3 h and 6 h retention and not 16 or 24 h, and `damb` enhances 3, 6 and
24 h. Cohn 2015 imaged sytGCaMP in behaving flies: gamma4/gamma5 DANs high in quiescence,
gamma2/gamma3 in flailing, no rate. In its explant, DAN activation alone potentiates the
gamma-4 KC-to-MBON current. Placais 2012, as Ichinose 2017 summarizes it, reports 0.1 Hz
calcium oscillations in MP1 and MV1. Hige 2015 Fig S4C: the CS+ stays depressed at 10, 20,
30 and 40 min after one pairing (n 6), and the CS- (27% at first) is not significantly
depressed after 30 min.

**The sensor.** Sun 2018: GRAB-DA1m's off constant is 0.7 +- 0.06 s in HEK cells by
antagonist displacement at 10 uM dopamine, about 3 s in mouse NAc slices after ten pulses
at 100 Hz, the on constant 60 ms in cells and 0.1 s in slices, EC50 130 nM. The fly decay
constants exist only as labels in its Fig 3M. Handler's 1.9 s is therefore at most the
clearance and at least the sensor, so the scan runs 0.7 to 1.9 s.

**The verdict and the lag.** `HIGE_BOUNDS` is defined and unread. `main` folds `is not
False`, so seven blocks that return None pass. `FINE_MS` is 50 ms and the factor reaches the
kernel one launch late. At the frozen cue no DAN fires on its own. At 5% of the KCs at
100 Hz the PAMs fire 10.2 spikes in the window and MBON05 peaks at 261 pA without a spike,
so that pattern is the near-threshold circuit with endogenous teaching.

## Decisions

1. **State.** `Rule.w`, shape (B, E, C), one strength per plastic edge and labelled
   compartment, 1 at the start. The kernel factor is `1 + sum_c share_ec (w_ec - 1)`, so a
   contact without a label stays at 1 and the kernels do not change. `u` goes.
2. **Update, exact in event order.** Per KC and compartment the launch accumulates an
   affine map `(alpha, beta)` in place of `acc` and `pot`. The depression over an interval
   multiplies both by `exp(-eta_a dAcc)`. A KC spike that reads IP3 `I` maps `w` to
   `W_MAX - (W_MAX - w) exp(-eta_e I)`, so `alpha *= f` and `beta = beta f + W_MAX (1 - f)`
   with `f = exp(-eta_e I)`. `apply` sets `w = alpha[row] w + beta[row]` and resets the map.
   A launch split stays invisible to the rule. A per-launch sum of drives applied to a
   bounded state would not give that. The gains and `W_MAX` enter the numba loop's constants.
3. **Ceiling.** `W_MAX = 8`, twice the floor the probe read, a declared assumption. The fit
   prints the floor (the smallest ceiling that reaches Handler's backward point with the
   potentiation saturated) and fails if `W_MAX` is under 1.5 times it. The fit log carries
   the gains, `w*` and `tau` at 6, 16 and 32 beside it. `FLAG` goes. The report prints the
   count of labelled strengths within 1% of either bound as `saturated`, never gated.
4. **Observation model for the fit.** The relative change of the synapse-weighted strength
   of the cued edges' g4 contacts on MBON05 stands for the relative change of the gamma-4
   MBON's peak dF/F, Handler's dendritic ROI. Every block reports the network's whole-cell
   charge beside it. The two differ by the undosed share. The two pinned points and their
   ratios are unchanged. The fit's gain solve becomes a two-parameter least squares that
   replays the rule exactly on the two pinned rasters per evaluation.
5. **The crepine joins the compartment rule.** `COMPARTMENT_DANS["CRE"] = {"PAM08": "g4",
   "PAM07": "g4", "PAM01": "g5"}`: one more tree, the gL, PED and aL labels unchanged, the
   builder's 12,213 g4 synapses in gL reproduced and the CRE split printed. MBON05's dosed
   share rises from 71% toward 88%. MBON11's 2,438 central-brain contacts have no reference
   and stay at 1, a recorded limit.
6. **The tonic rates, declared.** `learning.TONIC`: `kc_hz = 0.1` (Turner 2008) and
   `dan_hz` the digitized PPL1-gamma1pedc pre-odour baseline from Vrontou 2021 Fig 4Q,
   expected about 1 Hz, applied per cell to every tiling DAN on both sides, the PAMs
   included, which is the assumption. Both as `Stimulus(..., driven=True)`, so the cells
   keep their thresholds. The KC background is cut under the cue as `lif.background` cuts.
   The frozen block, the Handler and record scans, the arms, the reversal, the mismatch and
   the Hige transfers stay on the silent background, the explant's condition and step 2's.
   The background, S4 and launch blocks run under `TONIC`. The to-do's attribution to Berry
   and Cohn is corrected: they establish that the activity is ongoing and state-dependent,
   not its rate. Correction after the run: Hige recorded in vivo, so the silent background
   is Handler's explant condition only, and the Hige rows omit tonic activity his flies had.
7. **The resting point is measured on the rule alone, then read on the network.** `--rest`
   draws Poisson rasters at the pinned rates over the full compartments for 60 min from
   three starts, 1, the paired arm's depressed strength and `W_MAX`, and fits `w*` and
   `tau` on the mean labelled strength, with the closed form printed beside them. A grid
   over `dan_hz` in {0.1, 0.3, 1, 3} and `kc_hz` in {0.01, 0.03, 0.1, 0.3} names the 40 min
   contour. The background block starts every labelled strength at the measured `w*`, runs
   a 2 min run-in, five cue-only trials, the paired arm, and post reads every 25 s for
   10 min, and fits the network's `tau`.
8. **Time constants do not move.** `tau_d`, `tau_k`, `tau_i`, `tau_a`, `tau_e` and `beta`
   stay frozen. The two gains and `W_MAX` are the only changes to `RULE`. `--scan` refits
   the gains at each of `tau_d` in {700, 1000, 1400, 1899} by `tau_k` in {1000, 1500,
   2000, 3000, 5000} on the rule alone and prints, per point, the six Handler changes under
   the observation model, the four bounds, the unpaired coupling at +11 s, `w*` and `tau` at
   the pinned rates. The point that would satisfy the unpaired bound is named for step 10
   and not adopted. Adopting it would make the unpaired row development data.
9. **Verdict.** Every block returns its bounds. `main` prints one table and exits 1 on any
   declared miss. Declared bounds and reported predictions are separated below. The Hige
   backward and the alpha2sc four-pulse rows leave the bounds: step 2 recorded their misses
   as the compartment invariance, step 10 owns the compartment constants, and step 3
   changes none of them. Their reads print beside step 2's under "reported".
10. **Launch length.** The pairing trial on the 5%-at-100 Hz cue under `TONIC` at launch
    lengths head (unsplit), 50, 10 and 2 ms on one raster: MBON05 and MBON21 charge and
    spikes, the DANs' spikes outside the pulse windows, and the final strengths. `FINE_MS`
    stays 50 ms if the 50 ms row is within the trial CV of the 2 ms row on charge and within
    1e-3 on the mean log strength. Otherwise it moves to the converged length. Trial heads
    under background run at `FINE_MS` and the interval as one launch, so no read sees a
    factor more than 50 ms stale.
11. **The digitizer.** `build_vrontou.py` reads the six PPL1 types' pre-odour baselines
    from Fig 4's rate panels (K to L, Q to R), each axis calibrated from its ticks, with an
    overlay, into `data/vrontou-2021/vrontou.parquet`. The same panels hold the odour and
    shock responses step 6 reads, so the builder serves more than one number.
12. **Modules.** `plasticity.py`: the state, the map, `W_MAX`, `factor`, `saturated`,
    `states` counting the labelled strengths. `learning.py`: the fit's floor and
    sensitivity, `--scan`, `--rest`, `TONIC`, the background, S4 and launch blocks, every
    block's bounds, the verdict. `build_mb_synapses.py`: CRE. `build_vrontou.py`, new.
    `session.py` is unchanged: `Rule.copy` copies every array by `vars`, so the snapshot
    carries the new fields.

### Declared assumptions

| Assumption | Value | Source, and what it is not |
|---|---|---|
| `W_MAX` | 8 | Twice the probe's floor of 4.05. No recording pins a KC-to-MBON ceiling. The sensitivity rows carry 6, 16 and 32 |
| `kc_hz` | 0.1 | Turner 2008, 0.1 +- 0.4 spikes/s, n 71, in vivo, held at -58 mV, 14 cells silent |
| `dan_hz` | Vrontou 2021 Fig 4Q's gamma1pedc baseline, about 1 Hz | One PPL1 type's in vivo rate applied to every tiling DAN. No PAM rate exists. The grid spans 0.1 to 3 Hz |
| Observation model | The g4 contacts' strength stands for the gamma-4 MBON's peak dF/F | Handler imaged the dendrite in gamma4. The whole-cell read is reported beside it |
| Dose | One commanded spike per pulse, uniform `1 / N` | Unchanged from step 2 |

### Declared bounds, which gate the exit code

| Row | Bound |
|---|---|
| Handler scan, withheld | The sign at 0 s. The change at -6 and +6 s at most 15% of the largest. The zero crossing between -1.2 and 0 s. Spearman at least 0.8 |
| The pinned points on the network | Within 10% of 0.356 and 2.350 on the g4 read, the whole-cell read printed |
| Receptor arms | DopR1: no depression at +0.5 s, potentiation at -1.2 s. DopR2: depression at both. Gq: no potentiation at -1.2 s. Four of five |
| Hige gamma1pedc | Forward whole-cell reduction at least 60%. CS- 10 to 45%. Efficacy bit-identical with MBON11's threshold removed |
| Bound and locality | No strength outside `[0, W_MAX]` on any block, the 10 s odour and the anatomical dose included. Cue-only trials on the silent background leave every strength exactly 1. A gamma-5 pulse moves MBON05's g5 contacts alone |
| Background | The five cue-only trials' trend within two trial SDs. The network's relaxation constant within 1.5 times the rule-alone `tau`. No output cell spikes at the resting point's cue |
| Launch length | The 50 ms row within the trial CV of the 2 ms row on charge, within 1e-3 on the mean log strength |
| Structural | Every block ran, no run censored, the split at a spike within 1e-12, the fit's constants equal `RULE` |

### Reported predictions, which never gate

The frozen paired arm's depression (40 to 70% in step 2's declaration, read 75%). The
unpaired coupling. Hige backward and one pulse, alpha2sc four pulses and 120 pulses, the
anatomical dose rows, the in vivo geometry, the mismatch, DopR1's backward magnitude, the
reversal, the S4 time course, `w*` against the anatomy, `tau` against 40 min, and every
saturated count.

## Phases

### A. Sources and the graph

Fetch Vrontou 2021's Fig 4 (the CDN blob curls) and Placais 2012's abstract into
`data/papers/` and record the outcomes in `acquisition.md`. Write `build_vrontou.py` and run
it. The gamma1pedc baseline becomes `TONIC["dan_hz"]`. Add CRE to `COMPARTMENT_DANS`, rerun
`python -m learn2fly.build.build_mb_synapses` (it streams the 2.97 GB feather, the wall is in its log),
check that the gL labels and the 12,213 g4 count reproduce, and record the CRE split per
output. Update `tests/test_conditioning.py`: a gamma label sits on a gL or CRE synapse,
MBON05's g4 share is read over every KC contact, the g5 border share is re-read. Add the
files to the asset catalog.

### B. The state and the map, tests first

| Change | Content | Test |
|---|---|---|
| `Rule.w`, `alpha`, `beta` | (B, E, C) strengths at 1. (B, N, C) maps at (1, 0). `acc`, `pot` and `u` removed | The dataclass restore test picks the new fields up by `vars` |
| `_advance` | `f = exp(-eta_a dAcc)`, `alpha *= f`, `beta *= f` | The scipy oracle integrates `w' = -eta_a k D w` with the headroom jump at KC spikes: agreement within 1e-9 |
| `_observe` | At a KC spike per compartment: `f = exp(-eta_e I)`, `alpha *= f`, `beta = beta f + W_MAX (1 - f)` | The order test's closed forms on two-event trains, potentiation then depression |
| `apply` | `w = alpha[rows] w + beta[rows]`, then reset | The split test: any launch split gives one `w` within 1e-12 |
| `factor` | `1 + (share (w - 1)).sum(-1)` in float32 | Half an edge's synapses dosed reads the linear mix 0.55, never 0.316 |
| Bound | | A dose of 1e6 leaves `w` at exactly 0 and at exactly `W_MAX` |
| Arms | `eta_a` 0 leaves `alpha` at 1 under depression. IP3 off leaves `beta` at 0 | The arm test, its additivity assertion replaced by the two closed forms |
| `states`, `saturated` | Traces plus labelled strengths. The count within 1% of a bound | The state count on the toy and on the circuit |

### C. The fit, the scan, the resting point

`learning.fit` keeps the time constants and the observables as they are. It solves the
gains by least squares, replays the rule exactly on the two pinned rasters and reads the g4
contacts, finds the floor by bisection with `eta_e` saturated, checks the ceiling, prints the
sensitivity rows, and prints the old and the new gains together. `RULE` is written by hand
from the log and the hash printed. `--scan` and `--rest` run as decided, each with its own
log. `--rest` draws its Poisson rasters from exponential gaps, not through `_raster`, so an
hour of background is a few hundred thousand events. A test checks the rule-alone resting
mean on a regular train against the closed form within 5%.

### D. Blocks and the verdict

Every existing block returns its rows. The new blocks: `background` (decision 7), `s4` (the
Hige circuit under `TONIC`, one forward pairing, reads at 10, 20, 30 and 40 min beside Fig
S4C's normalized CS+ and CS-), and `launch` (decision 10). `main` prints the bounds table
and returns the verdict. A unit test feeds `verdict` one missed row. `identity` prints
`TONIC` in the settings of the blocks that use it. The order is frozen, handler, record,
arms, reversal, mismatch, hige, alpha2sc, background, s4, launch, into
`data/learning-step3.log`.

### E. Runs, predictions first

`python -m learn2fly.learning.learning --fit` (`data/learning-fit-step3.log`), `--scan`, `--rest`, then
`python -m learn2fly.learning.conditioning` at the new synapse file (the frozen pins must reproduce with the
CRE labels: the graph and rule hashes do not depend on the compartment columns, the census
print changes), `python -m learn2fly.learning.learning`, `python -m pytest tests`, and `python -m learn2fly.validation.reflexes
--no-null --seeds 6` for the gate's wall.

### F. Record

| Document | Change |
|---|---|
| `research/learning/bounded-rule.md`, new | The state and the map, the ceiling and its floor, the observation model, the CRE finding, the refit with the gains' movement, the assumption table, the resting point and `tau` with the grid and the 40 min contour, the S4 row, every block's read beside step 2's, the launch table, the limits |
| `research/learning/timing-rule.md` | A pointer at the top: the constants there are step 2's. The cross-check section points at the record for what step 3 measured |
| `research/learning/mechanisms.md`, `experiments.md`, `README.md` | Vrontou and Placais under compartment diversity. The design-history row. The retention sentence names `TONIC` |
| `research/mushroom-body/circuit.md` | CRE in the compartment rule, the new shares, the 12,213 reproduced |
| `docs/simulation/state-and-integration.md`, `verification.md`, `numerical-findings.md` | The session's rule paragraph on the strengths and the map. The `--fit`, `--scan`, `--rest` and `build_vrontou.py` rows. The findings: a bounded state composed per launch from summed drives is not split-invariant, the whole-cell observation model's floor, the crepine contacts |
| `research/validation/status.md`, `architecture.md`, `benchmarks.md` | The model row: one strength per pair and compartment, the new rule hash, `TONIC`. The module rows. The walls |
| `research/assets/mushroom-body.md`, `inventory.tsv`, `research/data/acquisition.md` | The Vrontou figure, digitizer, parquet and overlay. The CDN route |
| `TRAPS.md`, `to-do.md` | The four new rows. Item 3 complete with the record's path and the measured `w*` and `tau`. The tonic write filed under step 10 with the candidate mechanism |

## Predictions, committed before the runs

The probe's numbers are 50 ms-piece approximations without the CRE labels. The
implementation's exact map and the relabelled shares will move them by some percent.

| Measurement | Predicted read | Why |
|---|---|---|
| The floor, the gains | Floor 4.0 to 4.5. `eta_a` about 2.2e-5, 0.7 times the frozen. `eta_e` about 0.03 at `W_MAX` 8, a third of the frozen | The g4 read needs the dosed contacts at 0.356, not at 0.356 to the power of one over the share. The headroom is seven times the strength |
| Labelled strengths | About 11,000 over 5,662 edges after the CRE labels | 9,196 now, plus the crepine cells |
| Frozen paired arm, whole-cell | 60 to 75% depression, the dosed contacts near 0.2 | The gains fall, and the undosed share falls from 30% to 12% |
| Unpaired arm | About 5%, as in step 2 | `tau_k` does not move |
| Handler scan, withheld | The four bounds hold. The +0.207 at -6 s shrinks | The drives are step 2's and the map is monotone in them. Potentiation on the headroom is weaker far from saturation |
| Pinned points on the network | Within 5% of 0.356 and 2.350 on the g4 read. Whole-cell about 0.44 and 2.16 | Step 2 held the observation model to 2% |
| DopR1 backward | Four to sixfold whole-cell against Handler's 1.7 | The potentiation alone reaches most of the headroom |
| Hige forward, whole-cell | 55 to 62%, a likely miss of the 60% bound. The g1-plus-pedc read about 74% | 78% of MBON11's contacts are dosed and the gains are 0.7 times step 2's |
| Hige CS- | 18 to 24% | One third of the cells shared |
| Hige backward | About fivefold, capped | The ceiling. The compartment window is step 10's |
| In vivo 10 s odour | Forward whole-cell about 0.14 with the dosed contacts at 0. Backward about 7 with MBON05 at about 200 pC and no spike | Saturation both ways. 282 pC fires nothing in step 1's scan |
| Anatomical dose, Hige | Forward 60 to 75%. Backward capped near the ceiling, MBON11 quiet | No runaway is possible |
| Alpha2sc | Four pulses about 75%, 120 pulses about 90% | 91% of MBON18's contacts in a2 |
| Mismatch | MBON05 at most 5%. MBON21 10 to 25%. MBON29 25 to 35% | The g5 shares, with CRE's g5 labels added |
| `w*` at the pinned rates | 2.3 to 2.6 times the anatomy. The baseline charge about 65 to 75 pC, no MBON05 spike | The gain ratio. 147 pC fires nothing |
| `tau` at the pinned rates | About 1 min at 1 Hz and 0.1 Hz. 40 min needs `r_KC r_DAN` under about 0.002 | The closed form |
| Background block | The cue-only trials stationary after the run-in. The paired depression half gone by the second post read | `tau` about a minute |
| S4 block | The depression gone at 10 min where Hige reads 70 to 80% at 40 min: the one-state rule's clearest miss | The same `tau` |
| Scan | Every point's four bounds hold. `tau_k` 1 s puts the unpaired coupling under 1e-3 and raises `w*` to about 3.5. `tau_d` 0.7 s lowers `Acc` and raises `eta_a` | The KC trace's tail. `D`'s integral |
| Launch length | Charge within 3% between the head and 2 ms, the strengths equal to 1e-3. `FINE_MS` stays | The reviews' toy read 2.9%. The rule sees one raster |
| Wall | The fit under 5 min, the scan under 1 h, `--rest` under 15 min, the report under 45 min, the suite up to 3 min longer | Two-parameter solves replay 12 rasters. The new blocks add about 15 min |

## Risks and fallbacks

| Risk | Fallback |
|---|---|
| The exact map's floor exceeds 5.3, so `W_MAX` 8 fails the 1.5 check | `W_MAX` becomes the smallest integer at or above twice the printed floor, recorded as the movement of a declared value |
| The Hige forward bound misses at 55 to 60% | The miss stands with its cause named: MBON11's 22% undosed contacts and the point neuron's equal weight on axonal contacts. No bound moves after a read |
| The CRE tree relabels gL synapses | The builder asserts the gL labels bit-identical to the current parquet before it writes |
| `w*` far above 1 makes an output cell spike at the resting point | The charge readout stays primary below 147 pC. A spiking cell is reported with its rate and the read moves to the g4 contacts' strength |
| The network's `tau` disagrees with the rule alone | The DAN's own spikes under the cue add dopamine. The block prints them, and the disagreement is a finding |
| The scan's 20 refits exceed an hour | Two seeds per point. Or record the per-event drives once per raster and compose the map in numpy for any gains |
| The digitized baseline is far from 1 Hz | The pin is whatever the panel reads. The grid covers 0.1 to 3 Hz either way |
| The 60 min Poisson run on the full compartments is slow | One compartment, the right gamma4, reproduces the record as the reviews' one-KC world did |

## Complete when

`python -m pytest tests` is green with the state, map, bound, mix, verdict and CRE tests.
`python -m learn2fly.build.build_mb_synapses` reproduces the gL labels and prints the CRE split.
`python -m learn2fly.build.build_vrontou` passes its calibration checks. `python -m learn2fly.learning.learning --fit` prints
the floor, the ceiling check, the old and the new gains, and constants equal to `RULE`.
`--scan` and `--rest` write their logs. `python -m learn2fly.learning.conditioning` reproduces the frozen pins.
`python -m learn2fly.learning.learning` writes `data/learning-step3.log` with every block's rows, the bounds
table evaluated row by row, the S4 and background reads, the launch table, no run censored,
and an exit code that is the bounds table's. The phase F documents are current, `TRAPS.md`
points at the four findings, and the to-do carries the measured `w*` and `tau` with the
tonic write filed under step 10.
