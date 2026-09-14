# Plan: the ORN synapse on the lobe (15a) and the mushroom-body circuit before the rule (10a)

Research behind this: `to-do.md` "Next" and the eighth finding, `research/route-audit.md` "The
transform's two candidates", `research/inhibition-by-receptor.md` "After 9e" and "9g",
`research/kenyon-cell-benchmark.md` "Results, 9a", the two reviews under `docs/handoffs/`,
`architecture.md` "Where the next steps attach", and the papers under `data/papers/` read for
this plan: nagel-2015, gouwens-wilson-2009, kazama-wilson-2008, olsen-wilson-2008, olsen-2010,
chen-2026, amin-2020. Four phases. A is the kernel, B the frozen model, then C (15a) and D
(10a) in parallel. A precedes B because A's changes are inert at B's model and shorten every
run, so B's hour of benchmarks runs once.

## Goal

One frozen model with every benchmark rerun on it. On the lobe alone, a two-component ORN
synapse and a PN read from its own recordings rest the lobe at the recorded rates and predict
the Bhandawat transform and Olsen's lateral inhibition without a refit. On the mushroom body
alone, a fixed operating point with persistent sessions and APL compartments brings the Inada
APL rows within a factor of two and predicts Chen 2026's sleep-loss intervention. Every
prediction is committed in its note before its data is opened.

## What the papers pin

Read for this plan. Each enters `lif.py` with its citation beside it.

| constant | value | source |
|---|---|---|
| ORN-to-PN fast component | r 0.23 per spike, tau_A 1,006 ms, decay 9.3 ms, 0.22 nS | Nagel 2015 Fig 2d, Methods, Supp Fig 3 |
| slow component, measured | f 0.91 (r 0.09), tau 629 ms, 0.06 nS, decay from Supp Fig 3 | Nagel 2015 Fig 2d. Europe PMC has no supplement (404), fetch it from PMC's article page |
| slow component, refit | r 0.0073, tau_A 33,247 ms, decay 80 ms | Nagel 2015 Figs 7 to 8 model, Supp Fig 5, a second labelled setting |
| charge split | Fig 2f's curare and IMI remainders, both drugs block 70 +- 12% at 50 Hz | Nagel 2015, digitized by `build_nagel.py` |
| PN membrane | R_m x C_m 21.6, 30.6 and 16.6 ms for cells 1 to 3; 598.3 MOhm, n 14, antennae removed; rest -65 corrected without ORN input, -55 to -60 with | Gouwens and Wilson 2009 Table 1, Results |
| Nagel's PN | tau_m 5 ms chosen so a unitary EPSP has a 50 ms half-width, R_m 800 MOhm | Nagel 2015 Methods, a model prior, the labelled alternative |
| unitary EPSP | 29.0 +- 2.6 pA at 0.033 Hz (n 45), 6.19 +- 0.45 mV (n 23), antennae removed | Kazama and Wilson 2008 |
| resting depression | spontaneous EPSCs 10.6 pA with antennae intact over 29.0 recovered, 0.37 at DM4's 4 Hz; VM2 ORNs 7 Hz | Kazama and Wilson 2008 Fig 2C, Fig 8D |
| the train | a 7 Hz conditioning train, then a 500 ms test train at 10 or 50 Hz; the tenth over first is read inside the test train | Kazama and Wilson 2008 Fig 8D to 8F |
| the intra-glomerular transform | PN = Rmax ORN^1.5 / (ORN^1.5 + sigma^1.5), Rmax 165, sigma 12; input gain s = m x total ORN drive, m 10.63 for VM7 and 4.19 for DL5 | Olsen 2010 Eq 1 to 4, Fig 1B, 3H |
| lateral inhibition | VM7 and VC1 input-output curves with antennae intact and removed, 20 odours, 18 and 13 of 20 disinhibited | Olsen and Wilson 2008 Fig 1d. DoOR carries the odours (checked) |
| spontaneous ORN rates | 32 native classes in vivo, the class mean 10.7 the model uses today | Dweck and Carlson 2023 Sci Adv Fig 2D, PMC10656072. Hallem's empty-neuron `sfr` is in `odour.parquet` |
| APL | non-spiking, graded, 120 MOhm; an SK afterhyperpolarisation after a 1 nA step, larger and longer after sleep loss, abolished by NS8593; KC intrinsic properties unchanged | Chen 2026 Fig 4B to 4J, Fig 3, Fig S2 |
| APL's spread | activity attenuates to nothing across 250 to 300 um; space constant 50 um in the calyx and horizontal lobe, 25 um in the vertical lobe | Amin 2020 Fig 4, 5, 8 |

The wiring, counted for this plan with `data/probe_plan_mb.py`: the mushroom body is 4,505
cells (KC 4,064, MBON 97, DAN 340, APL 2, DPM 2). 22.5% of its input synapses cross the cut:
PNs 401,641 (390,928 onto KCs) and unclassed central inputs to the DANs and MBONs 401,112. The
DAN-to-MBON direct synapses pair the gamma-4 compartment without coordinates: PAM08 (50 cells)
and PAM07 onto MBON05, MBON21 and MBON29, the three MBONs that read gamma KCs alone.

## Decisions

### A. The kernel: a second resource, a slow excitatory conductance, the steady start, sessions

1. **A second release resource `x2`** per neuron beside `x`. `DEPRESSION` rows become
   (release, tau_rec, release2, tau_rec2) and `rules` adds `release2` and `ad2`. The ring
   carries two factors, `x f` and `x2 f`. A fast-route event lands with the first, a
   slow-route event with the second. A family without a second resource keeps `x2` at 1.
2. **A slow excitatory conductance `gs`** at `E_E`, decaying by `TAU_GS` per postsynaptic
   family (`GS`, the PN's the default). A positive slow-route weight feeds it. The existing
   `w_slow` column serves both signs: negative into `gb` as now, positive into `gs`, landing
   per delay block like `gb`. No third edge column. `depolarisation` and `unitary_epsp` sum it.
3. **The resources start at their mean-field steady state** under the spontaneous drive, the
   formula `depolarisation` already uses, as the rule fields `x0` and `x20`. `baseline_ms`
   then reads the postsynaptic constants alone: tau_m, tau_s, `TAU_GS`, and the GABA-B decays
   when in force. Every run's baseline falls from 4.5 s to 1 s, and Nagel's 33 s resource
   costs nothing. Guard: the gate at the frozen gain is unchanged within its seed spread and
   the stationarity rows are flat.
4. **Sessions.** `gpu.run_many(c, jobs, state=None) -> (spikes, state)` and `lif.simulate`
   take the state in and hand it back: `v`, `ge`, `gi`, `gs`, `gb`, `m`, `x`, `x2`, `ref`, the
   ring and the step count. `Consts.step0`, already in the kernel and always 0, continues the
   ring. `trial0` is 0 after a session's first launch. `session.py` holds
   `Session(c, p, seeds)`, replicate brains as one batch: `run(ms, stimuli, probe) ->
   list[Spikes]` on session time, `snapshot()` and `restore()` for a probe that could itself
   change memory. A raster is drawn once per experience with a seed derived from the
   session's and sliced per launch, so no random state crosses a launch. Checks: an experience
   run whole and split in two is spike-identical on the CPU and on the f64 GPU, and a
   session's first launch equals `lif.run`.
5. `gpu._rule_key` lists the new fields. `gpu._upload` caches by array identity, so a session
   that mutates its weights (10b) re-uploads per launch. Noted, not built.

Rejected: a per-edge conductance time constant (the two states `ge` and `gs` carry the two
components), an absolute per-edge gain in the kernel (a `ROUTES` share at the frozen gain is
the same number), Brian2 for the session (the CPU kernel is the session's oracle).

### B. The frozen model

- `reflexes.PARAMS = lif.Params(gain=0.0565)`, 1/2 of 9e's physiological gain 0.1130 and the
  gate's greenest point with nothing fitted. The comment carries the derivation. `fit.py`
  drops its pin check and reports. The `CLAUDE.md` gate line says so until `SPACE` holds a
  constant no recording pins.
- Rerun on it and record in each note under "At the frozen model": `reflexes.py` (13 of 15
  expected, the weak dose and one seed's bitter margin red, the exit code left honest),
  `physiology.py`, `kenyon.py`, `polarity.py`. Nothing moves in response.
- Prediction before `kenyon.py`: the APL rows scale with gain times the KC's resistance,
  11.3 times 9a's read at gain 0.005. So Fig 5D's saturation lands near -3 mV against -10,
  the named failure shrinks from 20 to 100 times to about three, and the single-glomerulus
  peak crosses threshold. That is the failure 15c enters against, restated with the read.

### C. 15a, the ORN synapse and the PN, on the lobe alone

Constants first, in `lif.py`, each with its row above. Then one commit with the predictions.
Then the run.

- **The PN class at its recordings.** `R_IN`'s PN row keys the cholinergic uniglomerular PNs
  (`operating.EPN`) at 598 MOhm. `FAMILIES`' ALPN membrane constant is Gouwens and Wilson's
  own current-pulse fit, R_m x C_m, the median 21.6 ms (16.6 to 30.6), not the default.
  Nagel's 5 ms runs as the labelled alternative (`--tau-m 5`). Both run for a cable reason:
  Kazama's 6.19 mV is a somatic EPSP, Gouwens' model attenuates 25 dendritic events of 15 mV
  to about 6 at the spike-initiation zone, and a point neuron stands for that zone, whose
  waveform neither paper records. The no-input rest read tells the two apart. The one that
  passes is adopted only with that reason written, never as a fit.
- **Spontaneous rate per ORN type.** `build_spontaneous.py` writes `data/spontaneous.parquet`
  from Dweck and Carlson 2023 Fig 2D (native ORN classes, fetched with `data/papers/fetch.py`'s
  pattern), with Hallem's `sfr` from `odour.parquet` where Dweck lacks the class, one source
  per row. `lif.spontaneous` reads it, the class mean 10.7 the fallback. Kazama's DM4 4 Hz and
  VM2 7 Hz are the check on the table. This changes the to-do's "Hallem per Or": the
  empty-neuron `sfr` is the receptor's rate in ab3A (mean 13.8, and DM4 reads 2 against
  Kazama's 4), while the native class rate is what the PN sees.
- **The two components.** `DEPRESSION`'s ORN row has setting A, Fig 2d as measured, fast
  (0.23, 1,006) and slow (0.09, 629), and setting B, Supp Fig 5's slow (0.0073, 33,247).
  `ROUTES` gains `(olfactory, ALPN): (S (1 - q), S q)`, with `q` the slow component's charge
  share from Fig 2f and `S = ORN_PN_GAIN / 0.0565`. `ORN_PN_GAIN` is the closed-form gain at
  which the two-component unitary EPSP in the DM6 PN, from its solved leak at `x = x2 = 1`
  (Kazama's prep), peaks at 6.19 mV. `operating.physiological_gain` bisects it with the share
  set to `g / p.gain` inside the loop, and `python operating.py` exits nonzero unless the
  pinned `S`, `q` and `TAU_GS` match. `TAU_GS[ALPN]` is Supp Fig 3's single exponential, else
  the refit's 80 ms stated as such. ORN-to-LN edges stay (1, 0): no EPSP pins them, and Nagel
  and Wilson 2016's LN depression stays recorded, not pinned. The presynaptic factor `f`
  scales both components' release, Nagel's reading. `PRE_HALF` and `GABA_B_ROUTES` are
  re-pinned under the new leak and membrane (`build_receptors.py` is nonzero on drift).
- **Calibration**, development checks only: the unitary EPSP 6.19 mV from a probe whose ORN
  is silent for five recovery constants before its spike; the resting depression 0.37 at
  DM4's rate, the spontaneous EPSC over the recovered one; the tenth over first 0.34 under
  Kazama's protocol, a 7 Hz conditioning train then the 10 Hz test train, which replaces
  today's train on the 10.7 Hz background in `operating.epsp_jobs`; the probed PN's rest -44.8.
- **Withheld**, committed in the note before the rerun, in this order:
  1. The DM1 PN's solved leak against Gouwens' no-input rest, -52 uncorrected, inside their
     spread. The resting drive is read under the per-type rate first, before any synapse
     change, so the rate's share of the factor of three is read on its own.
  2. The cholinergic PNs' rest-rate spread across glomeruli against Turner 2008's 4.6 +- 4.2,
     with the median inside 1 to 5 Hz, at the frozen gain.
  3. The Bhandawat transform, r above 0.8 and RMS under 87 Hz, opened and never fitted on.
  4. Once the lobe rests: Olsen and Wilson 2008 Fig 1d and Olsen 2010 Fig 3H, digitized by
     `build_lateral.py` after the commit. The odours' ORN rates come from DoOR's Hallem
     column, the antennal ORNs run at their rates or silent, the palp ORNs at theirs. The
     observables are the disinhibition per odour in VM7 and VC1 and the suppression factor
     `s` against the total ORN drive, with the bars fixed in the note. The three inhibition
     routes run together first, as the fly has them, then one dropped at a time. This is the
     check that tells the routes apart, which the transform cannot.
- **Predictions to commit.** The note carries the numbers at execution. The per-type rate
  alone closes part of the factor of three, in proportion to the DM1 ORNs' rate over 10.7.
  At a pinned peak the two-component synapse raises the resting drive on Gouwens' membrane,
  since the slow component's charge barely shows in the peak, and lowers it on Nagel's 5 ms.
  Setting A lifts the transform's r past 0.8 while its RMS stays short. Setting B passes both
  only if the 33 s recovery is real. The lateral inhibition's sign holds on most odours under
  presynaptic inhibition and fails under the postsynaptic route alone.
- **Then the full graph.** The odour trial from `operating.odour` enters `reflexes.trials`
  with two checks: the seven Bhandawat glomeruli's PN peak within the digitized points'
  spread of their curve at ethyl butyrate's ORN rate, and the unforced network under
  `IGNITED_HZ` during and 300 ms after. `print_static` runs over the grid and the gate at the
  frozen gain with both nulls. `routes.py`'s open rows get their paper only if the odour
  trial ignites through them, the columnar loop first (Turner-Evans 2017, Seelig and
  Jayaraman 2015, Delta7). That is an entry condition, not a task.
- Not a candidate here: the weak-sugar dose, which has no recording. `E_I` on Kenyon cells:
  Inada's KCs held at -60 hyperpolarise 10 mV under APL, which the model's -60 reversal
  cannot make at that holding potential, an open row until a KC reversal is recorded. 15b's
  gap junctions, which enter only against a failure this phase leaves in the resting lobe.

### D. 10a, the circuit before the rule, on the mushroom body alone

- **The subgraph.** `mushroom_body(c)` in `kenyon.py`, on `operating.antennal_lobe`'s
  pattern: KC, MBON, DAN, APL and DPM with the anatomy kept and every presynaptic cell
  outside as a forced boundary. The uniglomerular PNs are terminals at Turner's 4.6 Hz at
  rest and, under an odour, at Olsen 2010's Eq 1 (Rmax 165, sigma 12) over Hallem's ORN
  rates for the odour's window. The multiglomerular PNs and the unclassed central inputs
  are silent. The DANs are silent at rest, since no tonic rate is pinned and Berry 2012's is
  10b's, and driven only by a reinforcement. MBON-to-DAN feedback stays inside the cut. 10a
  does not wait on 15a.
- **The operating point is fixed**: Chen's KC rows, APL graded at 120 MOhm, the MBON14 row,
  the class defaults elsewhere, KC-to-KC zero through `ROUTES`, no controller.
- **The synapse table.** `build_mb_synapses.py` streams the traced-only `syn-partners`
  feather (2.97 GB, `research/data-sources.md`) and keeps every synapse with an endpoint in
  the subgraph as (pre, post, neuropil) in `data/malecns-v1.0/mb-synapses.parquet`. Read
  the first record batches before the full pull to confirm that the neuropil column names
  the MB compartments. If it stops at the lobes, the compartments are the lobes plus the
  calyx and the note says so. Three readers: a KC's APL contacts per compartment (15c), the
  compartment a DAN's `m` lands on (10b, checked against the wiring's PAM08 and PAM07 to
  MBON05, MBON21 and MBON29 pairing), and 9a's calyx split of KC-to-KC edges as a by-product.
- **15c, APL as compartments.** `apl_compartments(c)` splits each APL into one graded node
  per compartment, each with the in- and out-contacts its neuropil holds, the recorded 120
  MOhm read per node, `V_GRADED` unchanged. The nodes are independent first, Amin's
  "attenuates to undetectable levels across the neuron", a graph transform and no kernel
  change. The exp(-d / 50 um) coupling enters only if the Inada rows want it, and then as
  15b's per-edge electrical weight with APL its first user and the eLN-to-PN limb its second.
  The named failure: Fig 4C's offset after a KC's own spikes and Fig 3D's unconnected KCs,
  which a whole-cell APL cannot make at any gain, and Fig 5D's remaining factor after B.
- **The Kenyon benchmark on the circuit.** `kenyon.py` runs on `mushroom_body(c)` at
  `PARAMS`. Fig 4C stimulates one KC per run, as the recording did. Probe identity is already
  carried (`which`). The light and current stimuli stay `driven`. The table keeps its roles:
  Fig 2A to 2C and 1D are calibration, Fig 1G to 1I, 3, 4C to 4E and 5C to 5E are withheld,
  opened before and never fitted on.
- **New withheld targets**, committed before the run: KC recruitment and population
  sparseness per odour against Turner 2008 and Chen 2026 Fig 2D's normal-sleep values, and
  the pairwise overlap between the similar and the dissimilar odour pair. Turner 2008 is not
  in PMC and the journal answers curl with 403, so it is fetched with Playwright
  (`TRAPS.md`). The odours are OCT, MCH, PA and the 4:1 mixtures from DoOR, a mixture's ORN
  rate the rate sum clipped at the Or's maximum, labelled.
- **The intervention**, after the compartments pass the Inada rows: APL gains Chen's SK
  afterhyperpolarisation, a slow potassium conductance recruited by the node's own
  depolarisation, its amplitude and 70-to-30% decay pinned from Fig 4C to 4E under the 1 nA
  step (`AHP`, normal-sleep and sleep-deprived rows). That is a current-step recording on the
  cell it enters, 15e's condition. The prediction: recruitment and the similar-odour overlap
  rise under the sleep-deprived constants by Fig 2D's ratio, with no KC constant touched
  (Fig 3).
- **Sessions in 10a** carry no plastic state yet. What 10b needs is left in place: the
  session owns a copy of the KC-to-MBON weights, dopamine per compartment is that
  compartment's DAN types' rate per launch read from the session's spikes rather than the
  KC's pooled `m`, and the one shot is defined in the note before the first pairing (the
  odour's duration, the reinforcement pulses, the experience permitted after).

### 10b and 10c, entry only

Fetch Handler 2019 (PMC9012144), Hige 2015 (PMC4860018) and Aso and Rubin 2016 (PMC4987137)
with `data/papers/fetch.py`. `build_handler.py` digitizes the pairing-interval curve with the
fit and withheld intervals split in the note before the digitizing. Their plan is written when
10a closes. The to-do's 10b and 10c text is its content.

## Shape

- `lif.py`: `DEPRESSION` four-tuples, `GS` and `TAU_GS`, the `rules` fields `release2`,
  `ad2`, `ags`, `x0` and `x20`, `spontaneous` from the parquet, `simulate` with state in
  and out, the kernels' `x2` and `gs`, `ROUTES`' ORN row and `ORN_PN_GAIN`. `gpu/batch.h`
  and `kernel.cu`: the fields, `x2`, `gs`, the second ring factor, the signed slow event.
  `gpu.py`: `State` with `x2` and `gs`, `run_many(state=)`, `step0`. `parallel.py`: the
  state through the pool. `session.py`: `Session`.
- `operating.py`: `physiological_gain` under the share, `epsp_jobs` with Kazama's protocol
  and the recovered probe, the resting-depression column, the per-glomerulus rest spread,
  `--tau-m`, the `all` mechanism, `lateral(c, p)` and `print_lateral`, `--setting A|B`.
- `reflexes.py`: `PARAMS`, the odour trial and its two checks. `fit.py`: the pin check goes.
- `kenyon.py`: `mushroom_body`, `apl_compartments`, one KC per Fig 4C run, the sparseness
  and overlap rows, the intervention rows. New: `build_spontaneous.py`, `build_nagel.py`,
  `build_lateral.py`, `build_mb_synapses.py`, each nonzero on drift from its pins.
- Tests: `test_lif.py` chains for `x2`, `gs`, the steady start and the split experience;
  `test_gpu.py` f64 parity with the new state, `step0` and a session; `test_rules.py` the
  per-type spontaneous rate and the four-tuple depression.

## Success criteria

- A: `python -m pytest tests` is green with the Brian2 oracle carrying `gs` and the steady
  start. A split experience is spike-identical on both kernels. The gate at `PARAMS` is
  unchanged within its seed spread on the 1 s baseline. `benchmarks.md` carries the run cost
  before and after.
- B: `PARAMS` is the class defaults at 0.0565. Every benchmark note has "At the frozen model"
  with fresh numbers. The Kenyon prediction sits in a commit before the rerun.
- C: `python operating.py` exits zero on the pins. The calibration rows read within their
  SEM. The four withheld checks are scored in `research/inhibition-by-receptor.md` "15a"
  against the committed bars, settings A and B and both membranes reported, one adopted with
  its reason. The full-graph static read and the gate with the odour trial run at the frozen
  gain on six seeds with both nulls, the outcome recorded whichever way it falls.
- D: `mb-synapses.parquet` is written with its neuropil resolution stated. `kenyon.py` on the
  circuit prints every row at `PARAMS` with the compartments in and out. The sparseness and
  overlap rows and the intervention's ratio are scored against their committed bars in
  `research/kenyon-cell-benchmark.md` "10a". The session's checks are green.
- Close: `to-do.md` 15a and 10a carry their numbers. `CLAUDE.md`, `architecture.md` and
  `benchmarks.md` are current. Traps are appended. `ruff check .` is green.

## Banned shortcuts

No constant is read off a benchmark: `S`, `q`, the membrane constants, the rates and the AHP
each have their row above. The membrane setting is chosen by the no-input rest read with its
reason written, never by the transform. No gain is added to the grid. The frozen gain is the
confirmatory point and the grid a labelled scan. A censored trial is a flag. Neither the
transform nor the Inada rows are fitted on, however many times they are opened. Compartment
coupling and the APL afterhyperpolarisation enter only against the named failure each is
listed for. The controller stays aside, and nothing here reads `Params.operating`.

## Not yet specified

- Supp Fig 3's slow decay and Fig 2f's split, read when the supplement is fetched.
- The bars for the lateral-inhibition observables and the sparseness rows, fixed in the notes
  at commit time with the digitized spread beside them.
- Whether the neuropil column reaches compartments. The fallback is stated above.
- MaleCNS calls DPM dopaminergic. The fly's DPM is serotonergic and GABAergic. Harmless while
  `MODULATORY` pools the three and nothing reads `m`, but 10b must not count DPM as dopamine.
  Goes to `TRAPS.md` with 10a.
