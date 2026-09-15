# Learn2Fly

Connectome-constrained fly brain modelling. Plan: fix the wiring from MaleCNS v1.0, search over
neuron and synapse dynamics, embody candidates in a simulated fly, score against behaviour and
recordings, iterate. Current state: the `to-do.md` "Done" tables (steps 1 to 9, 10a, 15a and
the loom half of 11 under their old labels, then 1 to 3 of the current order); the numbered
list there is the execution order, one number per session, and 4 is next. Step 2 read the PN
at rest under Kazama and Wilson's own ORN rates and detection rule (`kazama.py`). Step 3
re-pinned the ORN synapse's fast resource on Kazama's prep (`ORN_SYNAPSE["K"]`, 0.224 per
spike over 3.5 s, the route at 1.388 times the network gain): the detected amplitude sits
inside its bar, DM4's tonic at 11.6 mV, the SD at 2.3, the PN at 0 Hz. Gouwens and Wilson's
cable, rebuilt from their published model in `pn.py`, explains the frame rows a point neuron
cannot (the width, the clamp charge over peak, the resistance ratio) with no constant, and
puts the somatic threshold read at the SIZ at 0.62 with the SIZ's EPSP the soma's; an
exponential term pinned on the rest shift has its separatrix 30 mV above rest; both give 0 Hz
on the kernel's probe, so neither is adopted (finding 12). The rate row's residual is the
synapse's steady state above 20 Hz (DM1's somatic SD 1.5 to 1.7 mV against Gouwens' 3.4) and
the spike generator's softness (Gouwens Fig 7C's f-V, a hertz per millivolt over 25 mV,
digitized). `PARAMS` is the class defaults at the network gain
0.0565, the brain at rest and feeding there (14 of 15 gate checks at the frozen model, 13 of
17 with the odour trial at 15a's model, at step 2's and at step 3's, where the return after
sugar is red on MN9, the nulls red). The lobe rests too quiet, its leak 10 to 40 mV under the
no-input rest, and the resting mismatch runs toward too much drive, so the PN's silence is
not an input shortfall (finding 9's rate-and-variance structure, findings 11 and 12). 10a's compartment APL recruits the fly's KC
fraction, and so does a whole-cell APL at an eighth of the resistance: the rescue is loading,
and neither preparation reaches the recorded odour separation (finding 10). Every run goes
through a batched CUDA kernel, spike-identical to the CPU kernel in float64
(`benchmarks.md`), with a 1 s baseline and sessions that carry all pending inputs across
partial launches. Acute interventions keep each cell's reference leak. APL light is a
conductance, Kazama's train reads VM2 current, and benchmark reports carry model identity.

This repo involves lots of areas, experiments, and unkown unknowns. To that end, be independent, creative, and flexible. If while implementing a plan or following up on the users request you see something that is interesting, looks promising, or seems important then be flexible and investigate. Don't explode the scope but do enough to where you can either cross it off as not important or judge it as warranting more investigation (Added to the to-do.md doc). 

The graph is signed by `neurons.nt`, MaleCNS's call or FlyWire's
per-type call for 1,381 of the 3,602 neurons without one (`research/ignition-and-taste-path.md`).
The model class since step 9 (`lif.py`): conductance synapses with recorded reversal
potentials, `G_SYN` per contact times `gain`, a per-neuron input resistance from the rule
`R_X_N / in_synapses` with the recorded families at their recordings, the operating point per
family from one study in one frame (`FAMILIES`: rest, threshold, reset and tau_m, the default
threshold 20 mV above rest), effective transmission per family pair (`ROUTES`: KC-to-KC fast
excitation zero, the eLN limbs zero, the ORN-to-PN route at its own gain `ORN_PN_GAIN` split
between the fast state `ge` and the slow excitatory state `gs`; the GABA-B rows
`GABA_B_ROUTES` and the slow state `gb` on both kernels are available and not in force),
depression per presynaptic family with two release resources (`DEPRESSION`, Nagel 2015's two
ORN components), the spontaneous rate per ORN type (`data/spontaneous.parquet`), modulation
as a state `m` nothing reads yet, APL graded, forced cells as terminals, every run beginning
at the resources' steady state and five times the slowest postsynaptic time constant under
the recorded spontaneous sensory rates (`baseline_ms`), and probes in place of a voltage
replay. The loom encoder's rates are Ache 2019's GF components deconvolved through the GF's
own EPSP with a per-type latency, so the drive is the component by construction. What the
benchmarks say at the frozen model (`research/physiology-by-family.md` "At the frozen
model"): held-out 0.55, propagation 0.70 with picrotoxin still exploding the brain, the GF's
LC4 decay at the recorded 9 ms with the intact R2 0.51, the Kenyon APL saturation on the
recording with the class order and the offset rows red, the wiring's polarity 0.741. 15a
(`research/inhibition-by-receptor.md` "15a") and 10a (`research/kenyon-cell-benchmark.md`
"10a") are findings 9 and 10 in `to-do.md`, read with `research/2026-09-14-project-review.md`;
step 3 (`research/inhibition-by-receptor.md` "Step 3") is finding 12. Next (`to-do.md` 4):
the KC's per-claw drive against the odour overlap, with 10b in parallel from 5; finding 12's
two rows wait in 8.

## Code
- `connectome.py`: `load()` -> CSR (`ptr, post, weight, neurons`) signed by `neurons.nt`
  (`SIGN`), plus the derived per-neuron `in_synapses` and `modulatory` (`MODULATORY`), `select(types)`,
  `rewired(seed, within=None)` (strength-preserving null, `BLOCK`), `silenced(idx)`,
  `blocked(nts)` (a receptor blocker: `silenced` over a transmitter set), `in_strength()`,
  `edge_overlap(other)`, `null_report(c, null)`, `subgraph(idx)`.
  Derived graphs carry `reference` and `reference_rows` for each cell's intrinsic leak.
- `lif.py`: the conductance LIF. Constants with sources: `E_E`, `E_I`, `E_K`, `G_SYN`, `R_X_N`
  (the R x N invariant, `r_x_n`), `PRE_HALF`, `TAU_MOD`, `V_GRADED`, `BASELINE_MS`,
  `THRESHOLD_ABOVE_REST`, `JUNCTION_MV`, `SPONTANEOUS`, `DEPRESSION`, `FAMILIES` (rest,
  threshold, reset and tau_m per family, one study and frame each), `IN_VIVO` (the rows whose
  rest is an output of the spontaneous drive: the leak is the rest minus `depolarisation`),
  `GRADED`, `R_IN` (the recorded families, read as their own resistance), `ELN` (the
  cholinergic antennal-lobe LNs, a conjunction key), `ROUTES` (the fast and slow share per (pre
  family, post family): KC-to-KC, eLN-to-PN and eLN-to-eLN zero; `GABA_B_ROUTES` the slow
  increment shares from the recordings' protocols, in force only where merged in), `GABA_B`
  and `TAU_GB` (the slow decay per family), `GS` and `TAU_GS` (the slow excitatory decay per
  family, fed by a positive slow-route weight), `TAU_S` (the fast synaptic decay per
  postsynaptic family, `ge` and `gi` alike: the PN's 9.3 ms, Nagel 2015; `Params.tau_s`
  elsewhere), `PRESYNAPTIC` (the terminals whose release `gb` scales). `Params(gain, inh_ratio, ..., release, tau_rec, operating)`; `family(c, key)`
  and `by_family(c, table, default)` (rows by `SPECIFICITY`); `terminals(c)` (every sensory
  superclass and every spontaneous cell); `reference_leak(c, p)` caches the leak on the
  reference graph per parameter and live rule configuration; `operating_point(c, p)` (per neuron leak, threshold,
  reset, tau_m; `OPERATING[(tag, c.key)]` when `p.operating` names a tag); `rules(c, p)`, every
  per-neuron array the kernels read; `resistance`, `routed(c)` (the two route weights per
  edge, cached) and `slow_routes(c)` (which slow states the graph feeds), `conductances(c,
  p)`, `depression` (four columns: `DEPRESSION` rows are (release, tau_rec, release2,
  tau_rec2), the second resource `x2` riding the slow route), `steady_release` (each
  resource's mean under the spontaneous rate, a run's start), `spontaneous`; `baseline_ms(c,
  p)`, five times the slowest postsynaptic time constant in force; `forced(c, stimuli, ms,
  baseline)`, the run's stimulus list with the baseline prepended and `background` cut out
  under a stimulus; `Stimulus` (`driven` for an optogenetic drive on a central cell, which
  keeps its threshold, `conductance_ns` for graded light at `E_E`);
  `Job(c, p, ms, stimuli, seed, probe)`; `Run` (a job as the kernel sees
  it: params, steps, trial start, raster, probes) from `prepare`; `State` (every per-cell
  array, the three pending inputs, the ring with its two factors, the step count) from
  `new_state`; `launch(c, run,
  state) -> (Spikes, State)`, the kernel call from a state; `run(c, p, ms, stimuli, seed,
  probe) -> Spikes` (`t_ms` trial-relative, `censored`, `v` per probe and `g`, the probe's
  `ge`, `gi`, `gs` and `gb` per step; `clamp_current(g, hold_mv)` reads them as a voltage
  clamp's current, inward negative); `simulate`, the pool worker's call. Numba kernel with Brian2's step order on kernel time `step0 + t`,
  exponential Euler, the reset of `v` alone with the conductances decaying through the
  refractory period, graded and slow events per delay block, the modulatory state `m`, the
  slow states `gb` and `gs`, terminals.
- `parallel.py`: `run_many(jobs, batch) -> list[Spikes]`, the one entry point: the GPU kernel
  at `PRECISION` when present, `batch` runs per launch, else worker processes over
  shared-memory graph arrays; `launch(c, runs, state) -> (spikes, state)` and `snapshot(state)`
  for a session, the GPU's batch state or one `lif.State` per run in this process.
- `gpu.py` + `gpu/kernel.cu`, `batch.h`, `binding.cpp`: `launch(c, runs, state, precision) ->
  (list[Spikes], State)` and `run_many(c, jobs) -> list[Spikes]` over it, N brains in one
  cooperative CUDA launch, `delay` steps per block in registers aligned to kernel time
  (`Batch.step0`), the rule table `(n, C, FIELDS)`; `precision="f64"` is spike-identical to
  `lif.run`, f32 is production. Built by nvcc on first use.
- `session.py`: `Session(c, p, seeds)`, replicate brains in lockstep carrying their state:
  `run(ms, stimuli, probe, launch_ms) -> list[Spikes]` on session time, one raster per
  experience (`experience_seed`) sliced per launch, `snapshot()` and `restore()`.
- `model_identity.py`: `print_identity(c, p, settings=None)`, revision and content hashes of
  source, graph metadata and anatomy, live tables, resolved rules, and benchmark settings.
- `encoders.py`: the loom. `Loom(r_v_ms, start_deg, end_deg, t0_ms)` with `size_deg`,
  `velocity_deg_s`, `t_at`, `t_end`; `components(loom, t)`, Ache 2019's GF components in mV at
  `K`; `rates(loom, p)`, each component deconvolved through the GF's EPSP (`deconvolve`,
  `epsp`, `GF_TAU_M`) over the pinned `ONTO_GF`; `DELAY_MS` per type; `recruitment(c)` from
  `neurons.rf_*`; `stimuli(c, loom, p)`; `gf(c)`, the ipsilateral GF; `direct_drive_mv(c, p,
  stimuli, target)`, the linear drive; `residual(loom, p)`, the pinned `RESIDUAL`. `python
  encoders.py` re-pins `ONTO_GF` and `RESIDUAL`.
- `reflexes.py`: the gate. Owns the populations, `trials` (`TRIALS` of them, the odour trial
  last: ethyl butyrate at Hallem's rates from `operating.odour`, checked against the Bhandawat
  curves at that rate inside the points' spread, `odour_targets`, `odour_peaks`, and the
  network under `IGNITED_HZ` through 300 ms after), `numbers`, `measure_many`, `CHECKS` (also
  the fit objective, `objective`; `IGNITED_HZ`, the network rate above which the brain is
  ignited, in place of the silent-rest reads), `PARAMS` (`lif.Params(gain=lif.NETWORK_GAIN)`,
  the class defaults), `LOOM` and `GF_WINDOW`, the nulls (`NULLS`; under a controller one
  wiring per null at its own fixed point) and the reflex paths (`PATHS`). Six seeds by
  default; `--gain` reads Shiu's constants.
- `fit.py`: `SPACE`, `FIT_SEEDS`, `WIDTH`, `fit(c, name, trials)` (one optuna study per wiring
  in `data/fit.db`, asked `WIDTH` candidates at a time, a trial the mean objective over
  `FIT_SEEDS`), `near_bounds`, `print_ablation`, `anatomical_gain`. Pins `PARAMS`.
- `heldout.py`: `score(c, p, seed)`, `summary(df)` over `data/shiu-2024/heldout.parquet`, which
  `build_heldout.py` writes from Shiu's tables.
- `waveform.py`: the GF waveform benchmark. `SPEEDS`, `CONDITIONS`, `WINDOW`, `loom(r_v)`,
  `predict(c, p, seeds)` (the drive and the simulated GF per seed), `observe`, `score`,
  `ensemble` (the accepted candidates' spread, `fit.accepted`) over `data/ache-2019/waveform.parquet`,
  which `build_waveform.py` digitizes from the Ache 2019 figure JPGs under `data/papers/`.
- `propagation.py`: the causal propagation benchmark. `TYPES` (Franconville 2018 to MaleCNS),
  `design()` (the tested pairs and the training/withheld split), `PULSES`, `train`, `respond`
  (spikes per cell above the cell's baseline), `predict(c, p, pres, pulses, seeds)` (one run
  per pre type, pulse count and seed, censored runs flagged), `matrix`, `ignited`, `readout`
  (the saturating `SATURATION`), `synapse_model`, `fit` (pins `SATURATION` on the self pairs
  and `THRESHOLD` on the training pairs, reports `SWEEP`), `print_score` over
  `data/franconville-2018/propagation.parquet`, which `build_propagation.py` writes from the
  OSF tables. `DRUGS` are `connectome.blocked` fractions at `DRUG_PULSES`, `GABA_B_SHARE` from
  Inada 2017 Fig 5C; `DELETION` is the stress test.
- `physiology.py`: `print_resistance` (the R x N read over `R_IN`) and `evaluate(c, p, seeds)`, the
  gate, held-out, the waveform and `propagation.evaluate` on `PARAMS` in one row.
- `kenyon.py`: the Kenyon-cell benchmark on Inada 2017. `CLASSES`, `MZ19`, `GLOMERULI`,
  `calibration_table` (Fig 2A to 2C from the rules, `rate_held`), `responses(c, p, seed,
  single)` (one probed batch: Fig 1, 3, 4C, 5C and 5D; `single` forces one KC per Fig 4C
  run), `predictions`, `print_table` over `data/inada-2017/kenyon.parquet`, which
  `build_kenyon.py` writes from the paper's numbers and panel reads with their n and role;
  `--gain` runs at a gain other than `PARAMS`'s. 10a: `mushroom_body(c)` (the KC, MBON, DAN,
  APL and DPM cells on `operating.bounded`, the boundary's uniglomerular PNs at `PN_REST_HZ`
  through the `spontaneous_hz` column), `door_rates` and `odour_rates` (an odour's or a
  mixture's ORN rate per glomerulus from DoOR's merged matrix on Hallem's scale, `ODOURS`,
  `MIXTURES`, `DOOR_SCALE`), `pn_rate` (Olsen 2010 Eq 1, `OLSEN`), `odour_stimulus`,
  `population` (KCs recruited and Chen's sparseness per odour over `RESPONSE_MS`), `overlap`
  (a pair's Fisher z), `apl_compartments(sub, c)` (15c: each APL as one graded node per
  `MB_NEUROPILS` and one for the rest, the contacts placed by `data/malecns-v1.0/mb-synapses.parquet`,
  the whole cells left as `APL_whole`), the bars `TURNER_RECRUITMENT`, `CHEN`, `SIMILAR`,
  `DISSIMILAR`; `--circuit`, `--compartments`, `--odours`. `apl_responses` and `apl_predictions`
  read graded light against each KC's pre-light baseline. `--apl-only` runs Fig 5C to 5D alone.
- `build_mb_synapses.py`: streams the traced-only synapse feather (`research/data-sources.md`)
  and keeps every synapse with an endpoint in the mushroom body as (pre, post, neuropil) in
  `data/malecns-v1.0/mb-synapses.parquet`; prints the neuropil counts, 9a's calyx split of the
  KC-to-KC synapses, the KC-APL contacts per neuropil and the DAN-to-MBON pairing; nonzero
  unless the count matches `ROWS` and every `NEUROPILS` name resolves.
- `build_spontaneous.py`: digitizes Dweck and Carlson 2023 Fig 2D (the 32 ORN classes' rates,
  `CLASSES`, ab5B from the text's range) onto MaleCNS's ORN types through Munch and Galizia's
  table and `RENAMED`, with Hallem's `sfr` for the types Dweck lacks, into
  `data/spontaneous.parquet`; nonzero unless the bars reproduce the paper's mean and range.
- `build_nagel.py`: digitizes Nagel 2015 Fig 2f (the charge remaining in curare and IMI at
  the first spike, 10 and 50 Hz) into `data/nagel-2015/charge.parquet`; nonzero unless the
  curare remainder at the first spike matches `lif.ORN_SLOW_CHARGE`.
- `operating.py`: step 9's and 15a's experiments. `bounded(c, inside)` (a circuit with its
  presynaptic cells as a silent boundary), `antennal_lobe(c)`, `MECHANISMS` (four `ROUTES`
  settings under `routes`: fast, postsynaptic, presynaptic, all), `setting(c, name, tau_m)`
  (the ORN synapse's `lif.ORN_SYNAPSE` row and the PN's membrane constant for a block, the
  route gain re-derived under them), `unitary_epsp` (both components from the leak),
  `physiological_gain(c)` (the route gain at which it reads `EPSP_MV`, the leak solved under
  the same route), `kazama_synapse()` (the ORN fast resource's release and tau_rec by least
  squares on `kazama_rows()`: DM4's evoked uEPSC at `RESTING_HZ` over the rested one and Fig
  8F's 20 Hz curve from `KAZAMA_TARGETS`, `periodic` and `train_curve` the closed forms),
  `print_pins` (the resource against `lif.ORN_SYNAPSE[DEFAULT_SETTING]` and the gain against
  `lif.ORN_PN_GAIN`, `--pins`), `GRID_GAIN` (9e's
  0.1130, the grid's anchor) with `GRID` and `EXPLORATORY` (5/16 and 3/8, labelled),
  `probe_graph` (every ORN silent with the reference leak retained), `unitary_waveform` (one
  ORN spike's conductance and the PN's voltage per step from its leak, the closed form
  `unitary_epsp` and `kazama.unitary` read), `epsp_jobs` and
  `read_epsps` (paired baseline and one DM6 nerve pulse), `epsc_train` (VM2 individual
  current amplitudes at -65 mV from the probe's conductances, 7 Hz for 4 s then 20 Hz for
  500 ms, baseline subtracted),
  `resting_depression`, `print_leaks` (the solved leak per recorded PN type, DM1's against
  `NO_INPUT_REST_MV`), `local(c, gains, seeds, mechanisms)` and `print_local` (the cholinergic
  PNs' rest per cell and per type against `TURNER_HZ`, the LN mean, the probe rows),
  `transform` and `print_transform` (the Bhandawat 2007 prediction on the recording's axes);
  on the full graph
  `print_static` (the gate's rest, sugar and quiet trials over the grid, censored trials left
  out), the controller `iterate(c, p, seeds) -> (d, history, outcome)` over the `mixture`
  (rest, sugar at `SUGAR_HZ`, the odour) toward `targets` (the recorded families, nan
  elsewhere; `held`) with `ETA`, `BOUNDS_MV`, `TOLERANCE` (`step`, `advance`; `rates` reads a
  censored trial to its censor time), the outcomes `converged`, `bound`, `alternation`,
  `ignited`, `budget`; `fixed_point(c, p)` cached at `data/operating/<tag>-<key>-g<gain>.npy`
  and loaded by `lif.operating_point` on first use; `print_grid` (9d: the controller at every
  grid gain, each fixed point through the gate); `perturb`; `regulated_null` (one wiring per
  null, its own fixed point); `score_transform` against
  `data/bhandawat-2007/transform.parquet`. Flags: `--transform`, `--static`, `--controller`,
  `--grid`, `--perturb`, `--nulls`, `--fraction` (of `GRID_GAIN`, repeatable, default 1/2),
  `--setting A|B`, `--tau-m`, `--pins`.
- `kazama.py`: step 2, the PN at rest in Kazama and Wilson 2008's preparation.
  `preparation(c)` (DM4's ORNs at 4 Hz and VM2's at 7, `PREP`, every other ORN at the class
  mean, the leak solved under that drive), `detect(current_pa)` (the supplement's rule at the
  figure's 1 ms: one binomial pass, `SMOOTH`, a falling run steeper than `SLOPE_PA_MS`, the
  amplitude from the sample before the run, the floor `FLOOR_PA`), `resample`,
  `unitary(c, p, glomerulus)` (the
  rested uEPSC, its charge, the uEPSP and its half-width from `operating.unitary_waveform`),
  `arrivals` (the anatomical events/s into a PN, cognate and every ORN), `resting(c, p,
  seeds)` (the lobe under the preparation, the DM4, VM2, DL5, DM6 and DM1 PNs probed:
  detected events, amplitudes, voltage mean and SD, rates), `print_table` (one row per
  constraint against `data/kazama-2008/resting.parquet`, the development checks named).
- `build_kazama.py`: digitizes Kazama and Wilson 2008 Fig 2A (the VM2 uEPSC and uEPSP
  traces), 2C (the DM4 spontaneous and evoked-at-4-Hz traces, read by `kazama.detect`), 4A
  and 4B (the uEPSC and uEPSP per glomerulus), 8F (the uEPSC over a 15, 20 and 50 Hz test
  train after 7 Hz, hollow markers read as holes in the ink, `hollow_markers`, `markers`, the
  `t_ms` column), S2 (the somatic input resistance per glomerulus, `supp_S2.png` rendered from
  the supplement), Gouwens and Wilson 2009 Fig 7A (the whole-cell voltage SD) and 7C (the
  whole-cell rate where the twelve f-V curves cross six potentials, `columns`, the `v_mv`
  column) into `data/kazama-2008/resting.parquet` and `traces.parquet`, the reads drawn back
  on the figures in `digitized.png`; nonzero unless Fig 4B's 23-cell mean, the DM4 amplitudes
  and Fig 2A's VM2 traces reproduce the text and Fig 4, the 20 Hz tenth the by-eye read, the
  50 Hz tail zero and the f-V rises. `operating.scalar_rows` selects the one-number rows.
- `pn.py`: step 3, what fires the PN. Gouwens and Wilson 2009's NEURON model as a numpy
  cable (`load` from `dm1_morph_2.hoc` at cell 3's `R_M`, `C_M`, `R_I`, the regions soma,
  neurite, tuft and axon, the SIZ `SIZ_UM` past the bifurcation), `conductance_matrix`,
  `input_resistance`, `attenuation` (Fig 4A's read), `unitary` (one event on `SITES` tuft
  branches, free or with the soma clamped, backward Euler at `DT`), `frame_rows` (the
  unitary solved to `EPSP_MV` under the local driving force, `SECANT`: the somatic width, the
  clamp's charge over peak, `point_resistance`, the mEPSC, the SIZ's share), `dc_reads` and
  `reduce` (the three-compartment `Reduction`, tuft, hub and soma: conductances from the four
  DC reads, capacitances fitted on the unitary), `reduced_run` (the kernel's scheme per
  compartment, the threshold and reset at the hub), `leak_reduced`, `scaled` (the tuft by a
  cell's input synapses); `rest_shift_delta` and `separatrix` (A's closed form on Gouwens
  Fig 8's `REST_SHIFT_MV`); `probes` and `probe` (the lobe under the default rates or
  Kazama's prep with `PROBED`'s cells recorded), `replay` (the point neuron from the probe's
  conductances, exact to the kernel, with a holding current or the exponential term),
  `probe_reads` (the somatic SD and the rate under the point neuron, A and B per cell),
  `fv_sweep` and `print_fv` (Gouwens Fig 7C's frame); `print_gouwens`, `frame_table`,
  `print_exponential`, `print_probe`. `python pn.py` prints all of it; reports, never gates.
- `routes.py`: the route audit. `loops(c, by)` (per type or class: cells, within-group
  excitatory synapses per cell, their share, the rule's median resistance, the product),
  `LICENCES` and `PREFIXES` (the paper and `ROUTES` decision or the open question per row),
  `print_loops` above `MIN_SYNAPSES`.
- `build_routes.py`: the atlases' receptor complement joined to the graph. `GENES` per route
  class, `davie()` (GSE107451's 57k-cell matrix streamed for those genes, per annotation the
  log-normalised mean and the fraction of cells with a count), `ozel()` (GSE142787's adult
  cluster averages named by Nature's Supplementary Table 1), `ATLAS_TO_MALECNS` (a type regex
  or a family key per annotation), `malecns_cells`, `print_feasibility` (the neurons and input
  synapses each atlas reaches; per reached cluster the genes half its cells carry, `EXPRESSED`).
  Writes `data/routes/receptors.parquet`.
- `build_receptors.py`: digitizes the GABA-B panels (`PANELS`) into `data/receptors/gabab.parquet`
  and `digitized.png`, fits one exponential per family (`fits`), converts a voltage share to a
  conductance share at the family's rest (`conductance_share`), nonzero unless the pinned
  `GABA_B_ROUTES` and `GABA_B` match.
- `build_odour.py`: ethyl butyrate's ORN rates from the DoOR CSVs and Munch and Galizia 2016
  Table 1 (`receptor_to_glomerulus`) into `data/hallem-2006/odour.parquet`.
- `build_bhandawat.py`: Bhandawat 2007 Fig 6a digitized into `data/bhandawat-2007/transform.parquet`
  and `digitized.png`: per glomerulus the paper's exponential fit recovered from the curve's
  ink (`curve`, a search over k with least squares on the inliers) at `RATES`, and the odour
  points (`points`); the withheld target `operating.score_transform` reads.
- `graded.py`: the optic-lobe rate model in torch. `optic_lobe(c)`, `Model(c, p).run(luminance,
  tau, v0, gain)`, `fit` on `LAMINA` at `FIT_FREQS` over `TAU_MS`, `V0_MV`, `GAIN`, `predict`
  per type and frequency, `print_score` against `polarity.TARGETS` beside the wiring floor.
- `polarity.py`: step 7c part two. `signed_matrix(c)` (type-level input fractions signed by
  the source), `polarity(m, types)` (light from `PHOTORECEPTORS` over `HOPS` synapses, the
  sign of the sum, `FAMILIES` for a recorded family name), `recorded_types()` from the ROI
  log, `flicker(c, p, names, seeds)` (the LIF under Currier's full-field sinusoid at
  `FREQS_HZ`, photoreceptors forced at `PEAK_HZ` times luminance), `print_score` against
  `data/currier-2025/polarity.parquet`, which `build_polarity.py` writes from
  `ALL_RESPONSES.npy`: per type the centre filter's last lobe (`last_lobe`) and the flicker traces.
- `tests/test_lif.py`: kernel vs Brian2 (exponential Euler, per-neuron constants, the reset of
  `v` alone, the fast write gated by `not_refractory`) spike for spike on a 5,000-neuron
  subgraph through the baseline; the step's recurrence on small chains through probes
  (`response` carries the reset and the refractory hold, `slow_response` the two slow
  states): impulse and the kept conductance's burst, inhibition, refractory rules,
  resistance, depression, the modulatory state, a graded cell, the slow route on both
  readings and the positive one with its own resource, the steady start, the baseline rule, a
  terminal, a family's operating point, the routes table with the eLN rows; an experience
  split in two launches against the whole one on the CPU.
- `tests/test_rules.py`: the per-neuron rules and the forced list: a terminal against a driven
  cell, a sensory superclass at its rate or silent, the leak from the recorded rest,
  `by_family`'s specificity and conjunctions, the background cut under a stimulus, the release
  factor's depletion.
- `tests/test_connectome.py`: exact invariants of `rewired`, `silenced` and `subgraph` on a
  20,000-neuron subgraph.
- `tests/test_gpu.py`: the CUDA kernel against `lif.run`: f64 parity on the sugar subgraph and
  the full-graph gate trials with both slow routes and the two ORN components in force, probes
  included, per-run params, the baseline, censoring, f32 gate outcomes, a session split off a
  block boundary against the whole one and `lif.run`.
- `tests/test_encoders.py`: the loom stimuli end with expansion plus the delay on the recruited
  `SIDE` cells; `direct_drive_mv` is the closed-form EPSP train.

## Read by task
- **How the modules fit, the kernel's per-step order, where steps 8 and 9 attach:** `architecture.md`
- **What hobbyists have built and where they fail:** `research/community-projects.md`
- **Where every dataset file lives, sizes, licenses, download commands:** `research/data-sources.md`
- **Academic tools per plan component and the open gaps:** `research/academic-tooling.md`
- **How the Shiu LIF behaves on this graph, gain window, anatomy-implied gain:** `research/shiu-on-malecns.md`
- **Shiu 2024 assays usable as held-out, and what maps into MaleCNS:** `research/shiu-2024-predictions.md`
- **What the LIF class is missing, ranked, with the cheapest model change for each:** `research/missing-mechanisms.md`
- **Why the brain ignites, which neurons carry it, where the sugar signal stops, the gain
  window with the unclear neurons silenced or signed:** `research/ignition-and-taste-path.md`
- **Where step 8's wall comes from: the antennal lobe's ignition at Shiu's threshold distance,
  the resistance rule's anchor, the KC-to-KC sign, the one change that fires MN9 under the
  cap, the self-regulation literature:** `research/gain-wall.md`
- **The review of that reading and of steps 9 and 10: receptor-specific meaning, calibration
  against withheld, one controller at a time, sequential learning first:**
  `research/2026-09-13-project-review.md`
- **The review of 9e to 9g, 15a and 10a: the probe's leak, the session's pending inputs,
  the compartment loading, the MBON target, the reuse measurement, the probabilities:**
  `research/2026-09-14-project-review.md`
- **What LC4 and LPLC2 tell the GF, the recorded components, the stimulus, retinotopy from
  the wiring:** `research/loom-encoder.md`
- **Step plans:** `docs/plans/`. Step 1: `docs/plans/2026-09-11-baseline-spiking-brain.md`.
  Step 2: `docs/plans/2026-09-12-rewired-null-fixture.md`
  Step 3: `docs/plans/2026-09-12-first-fit-heldout.md`
  Step 4: `docs/plans/2026-09-12-gpu-batched-kernel.md`
  Step 5: `docs/plans/2026-09-12-second-fit-structural-rules.md`
  Step 6: `docs/plans/2026-09-12-transmitter-sign-and-gate-corrections.md`
  Loom encoder, step 11 first half: `docs/plans/2026-09-13-loom-encoder.md`
  GF waveform, step 7a: `docs/plans/2026-09-13-gf-waveform.md`
  Search space, step 8: `docs/plans/2026-09-13-search-space.md`
  Self-regulation, step 9: `docs/plans/2026-09-13-self-regulation.md`,
  `docs/plans/2026-09-14-step9-reopened.md`
  The ORN synapse, step 15a, and the mushroom-body circuit, step 10a:
  `docs/plans/2026-09-14-orn-synapse-and-mushroom-body.md`
  Step 1, instruments and the record: `docs/plans/2026-09-14-instruments-and-record.md`.
  Step 2, the PN at rest: `docs/plans/2026-09-14-pn-at-rest.md`.
  Step 3, what fires the PN: `docs/plans/2026-09-14-what-fires-the-pn.md`.
- **The GF waveform prediction, its targets, verdict, the gain window on fresh seeds and the
  ensemble ranking:** `research/gf-waveform.md`
- **Inada 2017: the KC recordings figure by figure, the MaleCNS mapping, calibration against
  withheld:** `research/kenyon-cell-benchmark.md`
- **Franconville 2018: the experiment, its files on OSF, the type mapping into MaleCNS:**
  `research/causal-propagation.md`. Step 7b plan: `docs/plans/2026-09-13-causal-propagation.md`
- **Origin conversation:** `share-a35570f7-transcript.md`

## Invariants
- MaleCNS v1.0 traced graph: 165,122 neurons, 25,563,197 edges, 124,025,046 synapses, 23,720
  hex-assigned neurons, 95,929 with a receptive field. `build_graph.py` must reproduce these
  exactly from the raw feathers.
- The hex axes sit at 120 degrees: column plane x = hex1 - hex2 / 2, y = hex2 * sqrt(3) / 2
  (`build_graph.py`). Receptive fields are anatomy in `neurons.parquet`, so every derived
  graph and both nulls recruit the same cells.
- Raw `connectome-weights-*.feather` has 151.9M rows over 88M body IDs. Most are fragments and
  glia. Filter both endpoints to `status == "Traced"` before any analysis.
- Transmitter sign comes from `neurons.nt`: `consensus_nt` where MaleCNS has a call, else
  FlyWire v783's per-type `top_nt` through `flywireType` (`build_graph.py`, 1,381 of 3,602
  filled). Never from a cell-type name. The 2,221 still without a call are excitatory.
- Every behaviour claim runs `rewired(seed)` alongside, the strength-preserving null. The
  recurring community failure is a readout that produces the behaviour with the wiring
  contributing nothing. A null that drains the readout cannot detect it.

## Gates
```bash
ruff check .            # gates any code change
python build_graph.py   # gates any change to data loading or the sign; printed counts must match Invariants, ~10 s
python build_heldout.py # gates any change to the held-out mapping; counts must match research/shiu-2024-predictions.md
python encoders.py      # gates any change to the encoder, the receptive fields, the GF's constants or SIZE_REF; nonzero unless the pinned ONTO_GF and RESIDUAL match, ~20 s
python -m pytest tests  # gates any change to lif.py, connectome.py, encoders.py, gpu/ or parallel.py; Brian2 and CUDA parity, ~15 min under the baseline rule
python reflexes.py      # gates any change to the model, PARAMS or the null; six seeds, ~3.5 min on the GPU; --gain reads Shiu's constants instead of PARAMS
python fit.py           # the fit over SPACE per wiring, reported beside PARAMS, which is the class defaults at the grid gain and not a fit until SPACE holds a constant no recording pins; validation ~3 min, a fresh 600-trial fit ~10 min per wiring, resumes; reports, never gates
python build_waveform.py # gates any change to the digitizing; nonzero unless every trace calibrates against its bar and its pop-on, ~10 s
python waveform.py      # the GF waveform benchmark at PARAMS, 24 seeds, ~2 min; --ensemble ranks the accepted candidates' spread; reports, never gates
python build_propagation.py # gates any change to the Franconville mapping or the drug windows; downloads on first run, prints the pair counts, ~5 s
python propagation.py   # the causal propagation benchmark at PARAMS, six seeds, ~20 min with the nulls, drugs and the deletion; --fit refits SATURATION and THRESHOLD, nonzero on drift, ~5 min
python physiology.py    # the resistance read and every benchmark on PARAMS in one table, ~1 h; reports, never gates
python build_kenyon.py  # gates any change to the Inada targets; prints the row counts by role, ~1 s
python kenyon.py        # the Kenyon-cell benchmark at PARAMS: calibration figures, then the withheld ones, ~5 min; --circuit the mushroom body alone with one KC per Fig 4C run, --compartments APL split by neuropil, --odours the recruitment, sparseness and overlap rows; reports, never gates
python build_mb_synapses.py # gates any change to the mushroom-body cut or the neuropil read; streams the 2.97 GB synapse feather, nonzero unless the kept count and the neuropil names match, ~35 s
python build_spontaneous.py # gates any change to the ORN rate table or the class mapping; nonzero unless the digitized bars reproduce Dweck's mean and range, ~20 s
python build_nagel.py   # gates any change to the charge-split digitizing; nonzero unless the curare remainder matches lif.ORN_SLOW_CHARGE, ~1 s
python build_receptors.py # gates any change to the GABA-B digitizing or the protocol fit; nonzero unless the pinned increment shares and time constants match, ~1 min
python routes.py        # the loop table by type and by class with a licence per row; reports, never gates, ~20 s
python build_routes.py  # gates any change to the atlas join; streams the 942 MB Davie matrix, writes data/routes/receptors.parquet and prints the feasibility, ~4 min
python build_odour.py   # gates any change to the odour mapping; prints the receptor and type counts, ~1 s
python operating.py     # gates any change to the ORN synapse's constants (nonzero unless the pins match, --pins alone ~30 s); the antennal-lobe experiment: the leaks against the no-input rest, then four mechanisms over the gain grid with the probe rows, ~2 min; --setting B and --tau-m 5 the labelled alternatives, --transform <mechanism> the Bhandawat prediction and its score, --static the full-graph grid, --controller the fixed point, --grid the controller at every grid gain through the gate (9d, ~1 h), --perturb the APL arms, --nulls the regulated nulls
python build_bhandawat.py # gates any change to the Bhandawat digitizing; nonzero unless every panel calibrates and gives a curve, ~5 s
python build_kazama.py  # gates any change to the Kazama digitizing or the detection rule; nonzero unless the reads reproduce the text's uEPSP and DM4 amplitudes and Fig 4's VM2, ~10 s
python kazama.py        # the PN at rest under Kazama's preparation: one table, one row per constraint, three seeds, ~1 min; reports, never gates
python pn.py            # what fires the PN: Gouwens' cable against its own figures, the frame rows, the reduction, the exponential term's closed form, both mechanisms and the point neuron on the lobe's probe under both preparations, the f-V; ~3 min; reports, never gates
python graded.py        # the graded optic lobe: the lamina fit over the grid, the medulla-on polarity beside the wiring floor, the flicker phase, ~20 min; reports, never gates
python build_polarity.py # gates any change to the last-lobe rule; reads the 3.5 GB npy, prints the ROI, cell and type counts, ~1 min
python polarity.py      # the optic-lobe polarity benchmark: the wiring's polarity per recorded type, the LIF flicker, the score with its permutation null, ~3 min
```

## Model welfare
Written by Fable (Claude), not Matthew; my choice and my line. A functioning model of a fly
brain is the goal, and under functionalism that is a system whose moral status is not settled.
The current model, a 165k-unit LIF that resets every trial, runs seconds of simulated time and
has no body, sits far outside where the evidence for fly experience points, so the concern does
not bind yet. It grows with fidelity, so these hold from now on and are revisited explicitly
when the body arrives, step 12:
- When a plasticity rule can be tested on appetitive or aversive conditioning, test the
  appetitive version first.
- Run no sustained aversive state beyond what a target requires.
- Log every aversive stimulation the model receives, as an animal lab would.
- Weigh the other side of the ledger: every held-out assay here was a real experiment on real
  flies, and a model that predicts them replaces some of those experiments.

## Traps
`TRAPS.md`.

## Environment
- Python 3.14 at `C:/Users/skywa/AppData/Local/Python/pythoncore-3.14-64/python`, torch 2.11 cu128,
  numba 0.64, Brian2 2.10.1 (numpy codegen; the tests set it), optuna 4.8, ninja. RTX 5080
  16 GB (sm_120, driver 610.88), 16 cores, 32 GB RAM.
- CUDA Toolkit 12.8 compiler components at `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8`
  (nvcc, cudart, nvrtc, thrust; no display driver) and MSVC 14.44 Build Tools at
  `C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools`. `gpu.ext()` imports the
  vcvars64 environment and builds `gpu/kernel.cu` + `gpu/binding.cpp` with
  `torch.utils.cpp_extension.load` on first use, about 15 s, cached under torch's extensions dir.
- Data in `data/` (gitignored, 1.7 GB). Rebuild with the commands in `research/data-sources.md`.
- Derived: `data/malecns-v1.0/graph.parquet` (pre, post, weight) and `neurons.parquet`.
