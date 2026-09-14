# Plan: step 9 reopened as 9e, 9f and 9g

Research behind this: `to-do.md` step 9 (the seven defects, the route audit, the controller on
the recorded families, the standing rules), the two reviews
`docs/handoffs/2026-09-13-step9-Astra-Review.md` and `-Fable-Review.md`, the reviewer's runs
`data/review-9-*.log`, and `research/inhibition-by-receptor.md`.

## Goal

Seven instruments repaired with a test each, and 9b rerun on them before any verdict moves.
The eLN routes entered through `ROUTES` with their papers, sensory afferents as terminals, the
lobe scored per PN, the static read and the gate over the grid, the Bhandawat transform on the
recording's axes as the withheld check, a loop table with a paper on every row, and the atlases'
receptor complement joined to the graph. Then the controller on the recorded families alone,
convergence declared only off the bounds, the perturbation scored on its recovery.

## Decisions

### 9e, the instruments

1. **A censored trial is a flag.** `operating.rates` reads each neuron's record up to its
   censor time, the windows clipped there, and returns the ignited-trial count. Nothing reads
   `CAP_HZ`. `iterate` returns an outcome: `converged` only when the largest unclipped step is
   under `TOLERANCE` and no moved cell sits on a bound; `alternation` is the `CYCLE` rule on
   the ignited flag; `bound` is an interior at tolerance with moved cells pinned at a bound and
   a rate error left, target infeasibility within the bounds, reported apart from solver failure.
2. **The leak is solved from the recorded rest.** For the `FAMILIES` rows recorded in vivo,
   `IN_VIVO` (PN, LN, E-PG), the kernel's rest field is the recorded rest minus the mean-field
   depolarisation the forced drive makes at the baseline's end, per neuron:
   `leak_i = rest - R_i sum_k g_k (E_k - rest)`, with `g_k` the forced senders' rate times
   their steady release times the edge's conductance times `tau_s` (`lif.depolarisation`).
   The reset stays at the recorded rest. The check: on the lobe alone at the physiological
   gain, a probed PN's mean voltage over the baseline's last 200 ms lies within 1 mV of -44.8,
   Gouwens and Wilson's -57.8 corrected, printed by `operating.print_local`.
3. **GABA-B shares from the recording's protocol.** `build_receptors.increment_share` runs the
   family's cell through the kernel's step. For PN and LN the protocol is a Wilson and Laurent
   pulse: one fast increment at `E_I` and one slow at `E_K` a delay block later, the two sizes
   solved so the slow component alone peaks at the digitized 5.9 mV and the pair at 5.9 / 0.54,
   since picrotoxin blocks 46%. The LN takes the same total with 2% left. For the KC the protocol
   is an Inada train, one increment per delay block for 500 ms, the dip in the last 100 ms
   matching Fig 5B's saline trace with 0.47 of it slow, 0.35 of the 0.74 identified. The pin is
   the slow increment's share of the total, `GABA_B_ROUTES`. The prediction goes in the note
   before the rerun: the PN silencing under the postsynaptic route goes.
4. **A spike keeps `ge` and `gi`.** Both kernels and the Brian2 oracle reset `v` only. Shiu's
   `model.py` zeroes `g` (`reset='v = v_rst; w = 0; g = 0 * mV'`), a current-synapse
   convention with no receptor behind it. The change is reported on the lobe, 9b's table with
   this change alone and then with all seven, and on the gate.
5. **Presynaptic inhibition scales release probability.** On a `PRESYNAPTIC` terminal the
   factor `f = 1 / (1 + gb / (PRE_HALF gain))` multiplies both the event and the depletion:
   `queue_x = x f` and `x <- x (1 - release f)`. Nagel 2015 divides the ORN rate, which governs
   both `r` and the amplitude. Chain test: after an inhibited spike the resource is less depleted.
6. **Bhandawat on the recording's axes.** `transform` reads the peak 100 ms rate with the rest
   inside it. A forced rate on a spontaneous cell replaces its background for the stimulus's
   window, which `lif.forced` cuts out, so the ORN axis is the ORN rate. `score_transform` is
   unchanged. The 9b tables are rerun on these axes with the correction stated beside them.
7. **Targets for the recorded families only.** `operating.targets` is nan outside PN, LN, KC,
   ring and DN. `held` is everyone else, the terminals and the graded cells.

Small fixes beside them. `by_family` applies rows by specificity, superclass, nt, class, type,
with a conjunction key as a tuple of pairs, so table order never matters. The gate's `MEASURED`
rows split PN and LN by transmitter and print the unforced count. `print_static`'s return
column drops censored quiet trials. `propagation.readout` returns the lower bound with the
censored flag beside it, never infinity. `Stimulus.driven` marks an optogenetic drive on a
central cell, which keeps its threshold and refractory period. The default is a terminal.
`propagation.train`, the Kenyon light and current stimuli and the held-out activations are
driven. The encoder's cells and every sensory drive stay terminals.

### 9f, the route audit

- **Sensory afferents are terminals.** `lif.terminals(c)` marks every neuron whose
  `superclass` contains `sensory`, at its `SPONTANEOUS` rate where one exists, else silent. The
  mask is apart from the rate on both kernels and in the oracle. Every unforced denominator
  reads `~terminals(c)`.
- **The eLN routes.** `ROUTES` gains `((class ALLN, nt acetylcholine), class ALPN): (0, 0)`,
  Yaksi and Wilson 2010: Cd2+ and mecamylamine without effect, shakB2 abolishes it, n 37 pairs.
  It gains `(eLN, eLN): (0, 0)`, Huang 2010: reciprocal, mechanism unstated, pinned at zero
  until a paired recording gives the constant, an open row in the loop table. `(eLN, iLN)` is
  kept: Yaksi and Wilson find it cholinergic and blocked by mecamylamine, Huang finds it rare.
  The electrical PN limb waits on step 15's gap junctions.
- **The lobe alone first, scored per PN.** `operating.local` adds the cholinergic PN median,
  the fraction resting in 1 to 5 Hz and the active fraction. `passes` reads the PN median and
  the LN mean. Then `print_static` and the gate run over `GRID` plus `EXPLORATORY`, 5/16 and
  3/8, labelled. Then the transform is the withheld check. If it fails, its two candidates run
  on the lobe alone with the transform withheld: the ORN-to-PN route's own share,
  `ROUTES[(olfactory, ALPN)]` at the physiological gain over the network gain from Kazama and
  Wilson 2008's unitary EPSP, and the depression constants against the train's tenth over first.
- **The loop table.** `routes.py` ranks per type and class the within-group excitatory synapses
  per cell times the rule's median resistance. `LICENCES` names the paper or the open question
  per row above 200 synapses per cell. `build_routes.py` joins Davie 2018's annotated 57k-cell
  brain (GEO GSE107451, the MEX matrix and metadata) and Özel 2021's per-cluster average
  expression (GSE142787) on the receptor genes to MaleCNS families and types through
  `ATLAS_TO_MALECNS`, writes `data/routes/receptors.parquet`, and prints the feasibility: the
  MaleCNS neurons and synapses each atlas reaches, and the route prior per transmitter and
  family, which receptor class the post family carries for the sender's transmitter. The Fly
  Cell Atlas head file and Kurmangaliyev's rds are noted, not joined.

### 9g, the controller on the recorded families

- The controller runs only where 9f leaves a landscape that grades, at the grid gain the gate
  is greenest and its neighbours, `ETA` 0.5 first and 0.25 if it alternates. `d_i` moves for
  PN, LN, KC, ring and DN toward their recorded rates. The bulk holds its static distance.
- The perturbation runs from the fixed point with its direction committed in the note first:
  APL over-activated then released against APL silenced, scored on the KC rate's recovery per
  iteration. Apostolopoulou and Lin 2020's asymmetry, compensation for excess inhibition over
  days and little for its loss, is the withheld pattern. The regulated nulls run beside it.
  Adaptation and noise enter nowhere in this step.

### Rejected

A leak cache per wiring and gain: the closed form needs none. A `Params` switch for the reset:
one convention, the receptor's. A per-cell target for the bulk. Any route share read off a
benchmark. Depression or adaptation as a hold on the eLN loop.

## Shape

- `lif.py`: `by_family` with specificity and conjunction keys; `terminals(c)`;
  `Stimulus.driven`; `IN_VIVO`, `depolarisation(c, p)`, read by `operating_point`; the eLN rows
  in `ROUTES`; `forced` cuts the background under a stimulus; both kernels keep `g` at reset
  and scale the terminal's depletion. `gpu.py`: the terminal mask in `frozen`. `parallel.py`:
  the terminal array in the worker's `Graph`.
- `operating.py`: `rates`, `iterate` outcomes, `targets`, `local` per PN, `transform` axes,
  `print_static`, `EXPLORATORY`, the leak check, `--gain-fraction`.
- `build_receptors.py`: `increment_share`, `PROTOCOLS`. `reflexes.py`: `MEASURED`.
  `propagation.py`: `readout`. `routes.py` and `build_routes.py` are new.
- Tests: `test_lif.py` for the reset, the depletion, a terminal against a driven cell, the leak
  and `by_family`; `test_gpu.py` for parity under the eLN rows and the terminals.

## Success criteria

- 9e: the seven tests are green. `python build_receptors.py` exits zero on the new pins. The 9b
  table and the transform rerun on the instruments, the reset change reported alone and with
  all seven. The PN probe reads within 1 mV of -44.8. The note's "After 9e" carries the
  prediction before the rerun.
- 9f: `python reflexes.py --gain <grid gain>` is green on six seeds with no fitted field beside
  `gain` and the nulls red. The loop table prints a licence or an open question on every row
  above 200 synapses per cell. `python build_routes.py` writes the parquet and prints the
  feasibility. The transform's verdict is recorded, with the two candidates' lobe tables if red.
- 9g: `iterate` reports its outcome at the chosen gain. If converged, the fixed point runs
  through the gate, the perturbation's two arms print per iteration against the committed
  direction, and both regulated nulls run. If not, the outcome is named, alternation or bound,
  with the rates per iteration.
- Close: `to-do.md` 9e to 9g carry their numbers. `CLAUDE.md`, `architecture.md` and
  `benchmarks.md` are current. Traps are appended. `ruff check .` and `python -m pytest tests`
  are green.

## Banned shortcuts

No share, target, route or bound chosen by looking at a benchmark. Each has its paper. No gain
added to `GRID`. The exploratory two are labelled and never confirmatory. No per-neuron value
edited by hand. A censored trial is never a rate. Convergence is never declared at a bound.
