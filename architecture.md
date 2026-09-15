# Architecture

One pipeline, five stages, each a module with one public surface. Data flows down; nothing
flows back up.

```
raw feathers (data/malecns-v1.0/)
   | build_graph.py           filter both endpoints to status == "Traced"
   v
graph.parquet + neurons.parquet          165,122 neurons, 25,563,197 edges
   | connectome.load()        sign by neurons.nt, sort by (pre, post), CSR
   v
Connectome(ptr, post, weight, neurons)   hot arrays + one cold table
   | encoders.stimuli(c, Loom)  the loom as LC4 and LPLC2 rates on the recruited cells
   | lif.run(c, Params, ms, stimuli, seed)
   v
Spikes(t_ms, neuron, n)                  the only thing callers read
   | reflexes.measure / checks / objective   populations, trials, thresholds
   v
gate table, objective, exit code         fit.py pins PARAMS from the objective
   (every lif.run above goes through parallel.run_many: gpu/kernel.cu when a GPU is present)
   | heldout.score(c, PARAMS, seed)      four Shiu 2024 assays the fit never saw
   v
balanced accuracy per assay per wiring   the claim, real against the fitted nulls
```

## Connectome

`connectome.Connectome` is a CSR over presynaptic index: `ptr[i]:ptr[i+1]` are neuron i's
out-edges, `post` their targets, `weight` the synapse count signed by neuron i's transmitter.
Index order is the row order of `neurons.parquet`, so `neurons.iloc[i]` is neuron i's cold data
(bodyId, type, instance, somaSide, flywireType, synonyms, consensus_nt, nt, `hex1` and `hex2`
for an optic-lobe intrinsic cell, and the receptive field `rf_x`, `rf_y`, `rf_sd` that
`build_graph.py` derives for every neuron with a hex-assigned input). The hot arrays never carry
strings; `select(types)` turns type names into int32 indices once, outside any loop.

Two derived graphs keep the same shape. `rewired(seed, within=None)` is the null every
behaviour claim runs alongside. It sorts edges by (pre label, post label, sign, weight, random
key), shuffles `post` within consecutive blocks of `BLOCK` edges that never cross a label pair
or a sign, and shares `ptr` and `weight`. Out-degree, out-weights, in-degree and each neuron's
excitatory and inhibitory in-edge counts are exact. In-strength moves by a block's weight
spread: on the full graph 99% of synapses land on neurons whose excitatory in-strength moved
under 0.6% and inhibitory under 1.6%. `within` takes one label per neuron and keeps every
(pre label, post label) synapse count, so `within=neurons.type` asks whether a behaviour lives
at the cell-type level; a stratum smaller than `BLOCK` is one block, so the strength bound is
for the mixed null only. `null_report(c, null)` measures what a null changed: edge overlap
with the real graph, weighted in-strength deviation per sign, duplicate edges, self-loops.
`subgraph(idx)` is the induced graph on `idx`, reindexed, for tests. `silenced(idx)` zeroes the
out-weights of `idx` and shares `ptr` and `post`, which is what Shiu's `silence()` does.

The sign of every edge is its presynaptic neuron's `nt`: `consensus_nt` where MaleCNS has a
call, else FlyWire's per-type call through `flywireType`, which `build_graph.py` fills for 1,381
of the 3,602 neurons without one. The rest are excitatory, Shiu's convention. Two per-neuron
arrays are derived once per graph and read by both kernels. `in_synapses` is the sum of
|weight| onto each neuron. `modulatory` marks the neurons whose `nt` is in `MODULATORY`, the
transmitter set beside `SIGN`. `in_synapses` is anatomy, so `silenced` and `subgraph` keep
their parent's values while `rewired` computes its own. Every derived graph carries its
reference graph and row mapping. Acute changes keep each cell's reference leak.

## Kernel

`lif.run` is `prepare` then `launch`. `prepare` prepends the baseline (`lif.forced`:
`baseline_ms(c, p)` under `SPONTANEOUS`, five times the slowest postsynaptic time constant in
force, `tau_m`, `tau_s`, the `GS` decays where a positive slow route is and the `GABA_B` ones
where a negative one is, at least `BASELINE_MS`, the trial's stimuli shifted after it) and
draws the forced-spike raster in numpy: a `Run` (params, steps, trial start, raster, the
stimulated mask, probes). `launch(c, run, state)` calls one numba kernel from a `State`
(`new_state`: every cell at its rest, the release resources at their mean-field steady state
under the spontaneous rate, `steady_release`, so their recovery constants cost the baseline
nothing; the ring empty) and hands the state back, the ring's phase in `State.step`, so a
session continues where a launch ended. Pending modulatory, slow inhibitory, and slow
excitatory inputs live in `State` until the next complete delay block ends.
`Spikes.t_ms` is trial-relative, negative during the
baseline. Per step, in Brian2's order, on kernel time `step0 + t`:

1. `_integrate`: exponential Euler of `v` with the conductances frozen within the step, for
   every neuron whose refractory counter is zero, in parallel over 256 chunks: `total = R_i
   (ge + gi + gb + gs)`, `v_inf = (v_rest,i + R_i ((ge + gs) E_E + gi E_I + gb E_K)) / (1 +
   total)`, `v = v_inf + (v - v_inf) am_i exp(-dt total / tau_m,i)`; then `ge` and `gi` decay
   by the cell's family's `TAU_S` constant (`rules["ag"]`, the PN's 9.3 ms, `Params.tau_s`
   elsewhere), `gb` by its family's `GABA_B` constant and `gs` by its `GS` one, after the
   membrane update; a refractory cell holds `v` while every conductance decays. A crossing of
   the neuron's own `v_th_i` is a spike unless the cell is graded or a terminal: every sensory
   superclass (`lif.terminals`) and every forced cell not marked `Stimulus.driven`, whose own
   inputs never fire it, where a driven cell, an optogenetic drive on a central neuron, keeps
   its threshold and refractory period. The two release resources recover and `m` decays
   every step, frozen or not.
2. Forced spikes for this step are appended from the raster CSR; probed neurons' voltages
   and their four conductances are written (`Spikes.v`, `Spikes.g`), after the step's decay
   and before its deliveries.
3. `_deliver`: for every event `delay` steps old, add the sender's fast-route conductance
   times the event's first factor to the targets' `ge` (excitatory) or `gi` (inhibitory), its
   slow-route conductance times the second factor to the pending `gb` input when negative
   and the pending `gs` input when positive, or the event to the pending modulatory input
   from a `MODULATORY` sender. Serial. Under `refractory_input="drop"` a refractory target
   ignores the fast input; the slow and modulatory inputs are never gated.
4. At a block's first step (`(step0 + t) % delay == 0`) every graded cell pushes one event
   whose factors are both `(v - v_rest,i)+ / V_GRADED`. Reset spikers to `v_reset,i`, leaving
   `ge` and `gi` (a spike closes no receptor; Shiu's reset zeroes `g`, a current-synapse
   convention), set their refractory counter, push them into the delay ring with factors
   `x_i f` and `x2_i f`, with `f = 1 / (1 + gb_i / (PRE_HALF gain))` on a `PRESYNAPTIC`
   terminal and 1 elsewhere, deplete `x_i` by `release_i f` and `x2_i` by `release2_i f` (the
   factor scales release probability, Nagel 2015), record. At a block's last step the pending
   modulatory and slow inputs land in `m`, `gb` and `gs`.

The ring buffer has `delay/dt + 1` slots of `n` int32 each with two factors beside each entry.
Spike output is two preallocated int32 arrays of `SPIKE_CAP` entries; past the cap the run
stops and comes back `censored` with the records to that time, never an error.

`session.Session(c, p, seeds)` runs one brain per seed in lockstep and keeps the backend's
state between `run(ms, stimuli, probe, launch_ms)` calls, each an experience on session time:
the first prepends the baseline, one raster per replicate is drawn for the whole experience
with a seed derived from the replicate's (`experience_seed`, the replicate's own for the first,
so the first launch is `lif.run`) and sliced per launch of `launch_ms`, so a split experience
is the unsplit one spike for spike on either kernel. `snapshot` and `restore` copy the state
for a probe that could itself change memory.

Every synapse is `G_SYN * gain` nS (`lif.conductances`), times `inh_ratio` when inhibitory,
in float32 order shared by both kernels, split between the fast route and the slow one by
`ROUTES`, keyed by (pre family, post family) and read by `lif.routed` once per graph: the
one home for 9a's KC-to-KC zero and 9b's GABA-B shares (`GABA_B_ROUTES`, in force only where
a caller merges them in). Per-neuron constants come from one table (`lif.rules`): `R_i =
R_X_N / in_synapses_i` (`resistance`; the recorded families in `R_IN` read their recording),
the leak, threshold, reset and `tau_m` from `FAMILIES` through `operating_point` with `Params`
as the default, a recorded rest without a threshold sitting `THRESHOLD_ABOVE_REST` under it,
or with `Params.operating` naming a controller's per-neuron distances in `lif.OPERATING`. The
leak is the recorded rest, except for `IN_VIVO` (PN, LN, E-PG), whose rest was recorded under
the spontaneous sensory drive: there the leak is the rest minus `depolarisation`, the
mean-field depolarisation the forced senders' rate, steady release and conductance make at
the baseline's end, per neuron, while the threshold and the reset stay on the recorded rest.
`reference_leak` solves this on the reference graph once per parameter set and live rule
configuration. Probes, blockers, silencing, rewiring, and bounded circuits index that solution.
`release`, `tau_rec`, `release2` and `tau_rec2` come from `DEPRESSION` and the resources'
steady starts `x0` and `x20` from them, `graded` from `GRADED`, the slow decays from `GABA_B`
and `GS`, the terminal flag from `PRESYNAPTIC`. A table row's key is a `(column, value)` pair
or a tuple of them, a conjunction (`ELN`, the cholinergic antennal-lobe LNs), and `by_family`
applies rows by `SPECIFICITY`, superclass, nt, class, type, so a type row wins over its class's
whatever the table's order. `E_E`, `E_I`, `E_K`, `G_SYN`, `R_X_N`, `PRE_HALF`, `TAU_MOD` and
`V_GRADED` are module constants with their sources. The stimulus is a raster drawn once by
`_raster` with the seed, duplicates dropped, so the same raster can be handed to Brian2 in the
test. A `Stimulus` rate is one number or one per ms from `t0_ms`, read by integer ms, with an
optional `scale` per neuron. `background` turns `SPONTANEOUS` into constant-rate stimuli and
cuts them out under any stimulus on the same cell, so a forced rate is the cell's rate.
Terminals, the spontaneous ones included, get refractory counter zero, as Shiu's PoissonInput
targets.

`Job.probe` names neurons whose voltage is recorded every step of the trial (`Spikes.v`, from
0 ms) with their `ge`, `gi`, `gs` and `gb` beside it (`Spikes.g`), so a voltage clamp is a
read at any hold, `kazama.clamp_current`; the waveform benchmark probes the GF, the Kenyon
benchmark its KCs, `operating.epsc_train` and `kazama.resting` their PNs. No replay: a probe
is exact under the nonlinear update and under APL's graded input. This kernel is the
parity oracle; the GPU kernel below is what every benchmark runs on.

`Stimulus.conductance_ns` supplies light conductance at `E_E`, separate from the spike raster.
`lif.drive` stores only driven cells over time. Both kernels add that conductance during
integration, and a session slices it with its raster. APL releases through its graded
voltage-dependent factor and emits no light-forced spikes.

## GPU kernel

`gpu/kernel.cu` runs N brains over one graph in one cooperative launch, `gpu.launch(c, runs,
state)`, which hands the device `State` back for a session to continue; `gpu.run_many(c,
jobs)` prepares and launches from rest. Every run has its own `Params`, stimuli, duration,
baseline and probes; the state (`v`, `ge`, `gi`, `gs`, `gb`, `m`, `x`, `x2`, `ref`, the ring
with its two factors, the three pending input arrays, the step count) is laid out
(neuron, run) with runs contiguous, so a warp
owns one neuron and its lanes stride the runs, and runs are sorted by length so a step
touches only the runs still live. The per-run constants every step reads sit in shared memory
as struct-of-arrays, the run's trial start among them (`Consts.trial0`, its own baseline;
`v_out` rows are the longest trial wide). Each edge carries its fast and its slow weight
(`lif.routed`) and phase E pushes one event per nonzero route, `EV_SLOW` marking the slow
one, which carries the sender's second factor. Weights are multiplied by per-run
and per-neuron factors at delivery, so `gain` and `inh_ratio` never copy the graph, and the
per-neuron rules are a `(n, C, FIELDS)` table (`gpu._tables`, `lif.rules`' fields) with one
column per distinct rule set in the batch and a column index per run, so a fit batch uploads
32 columns and a benchmark one. A modulatory sender's events carry `EV_MOD` in `ev_k` and sum
into `m` at the block's end, slow-route events sum into `gb` or `gs` by their sign the same
way; graded cells push at a kernel-time block's first step; probes write `v_out` and `g_out`
per step.
A launch ending inside a block stores the pending inputs without applying them early.

The loop advances `K = delay` steps per block on kernel time `Batch.step0 + t`, the first
block of a continued launch ending at the next block boundary so the blocks are the CPU
kernel's. Every input that lands inside a block comes from
a spike at least `delay` steps old, so it already sits in the ring when the block starts.
Phase E builds the block's inputs as per-neuron linked lists from the K ring slots and the
forced raster, one block per (run, step) pair, one pool atomic per warp. Phase I loads each
neuron's `v`, `g` and `ref` once, runs the K steps in registers in the CPU kernel's exact
order (integrate, apply the step's inputs under the refractory rule, threshold or forced spike,
reset, ring push, record), and stores once. Two grid syncs per block instead of three per step,
and one pass over the state per 18 steps instead of 18. A float64 instantiation is
spike-identical to `lif.run` on the full graph (`tests/test_gpu.py`); float32 is production and
keeps the gate's check outcomes while individual spike trains diverge, as chaos requires.

An active-set pass was tried and dropped: 94% of neurons receive some input within a second of
the gate's stimuli, so skipping quiet neurons bought nothing on this graph. `benchmarks.md` has
the phase timings that led to the blocked design.

The depression resources `x` and `x2` are two more registers per neuron in phase I, recovered
every step and released at spike time. The ring holds both factors beside each sender, phase E
copies the route's onto every event, and phase I multiplies it in last, in `lif.launch`'s
float order. A run
past its spike cap, ring cap or event pool comes back censored in its slot, its records to
that time kept, and the rest of the batch completes. The spike cap per run is `RECORD_BUDGET`
over the launch's runs, so a caller whose runs fire millions of spikes launches fewer at a
time (`parallel.run_many`'s `batch`).

## Backends

`parallel.run_many(jobs, batch)` is the one entry point: the GPU when `gpu.available()`,
launched per graph in chunks of `batch` runs (`gpu.MAX_RUNS` by default) at
`parallel.PRECISION`, else a `ProcessPoolExecutor` of
`WORKERS` processes at `THREADS` numba threads over shared-memory copies of the graph arrays,
the forced list built by the parent since a worker has no neuron table. Either way the results
come back in job order with a run past a cap censored. `parallel.launch(c, runs, state)` is
the stateful entry a session uses, the GPU's batch state or one `lif.State` per run in this
process, and `snapshot` copies either. `reflexes.measure_many`,
`heldout.score`, `waveform.predict`, `propagation.predict`, `polarity.flicker`,
`kenyon.responses` and `operating.py`'s experiments go through it; nothing else calls a backend.

## Gate

`model_identity.print_identity(c, p)` prefixes benchmark reports with the revision and source,
graph, and rule hashes. The graph hash includes neuron metadata and anatomy. The rule hash
includes `Params`, live `lif` constants and tables, resolved per-cell rules, spontaneous
rates, and any explicit benchmark settings. Source content distinguishes runs made before
a commit. Each changed graph or rule
configuration receives its own identity line in intervention reports.

`reflexes.py` owns the experiment: population selectors as type lists, the eight trials per
seed (`trials`: rest, the four sugar and bitter trials, the loom, the quiet trial, and since
15a the odour trial, ethyl butyrate at Hallem's ORN rates from `operating.odour`, whose two
checks read each Bhandawat glomerulus's PN peak against its digitized curve at that rate
inside the points' spread, `odour_targets`, and the network under `IGNITED_HZ` through 300
ms after), the check table with its thresholds, the provenance tables, and `PARAMS`, the
class defaults at `lif.NETWORK_GAIN`.
`numbers` turns the seven spike trains into a flat dict; `measure_many` runs a batch of
candidates through `parallel.run_many` and `measure` is the one-candidate case; `checks` turns
the dict into pass/fail against `CHECKS`; `objective` sums, over
`CHECKS`, the distance outside each interval divided by the violated bound. One table is the
gate and the fit objective, so nothing is fit that the gate does not print. Network rates and
active fractions are over the unforced neurons, everyone but `lif.terminals`, whose count the
gate prints: rest is the operating point a second into the spontaneous drive and quiescence
is the return to within `RETURN_HZ` of it. `MEASURED` prints the antennal lobe's rest by class
and transmitter (`REST_FAMILIES`). The loom trial
runs `encoders.Loom()` from 200 ms and holds the disc at 90 degrees for 200 ms after
expansion. The GF checks read the ipsilateral GF, `encoders.gf`: the encoder's direct drive
in mV (`loom_gf_drive_mv`), at most one spike over the trial, and no spike outside
`GF_WINDOW`, the disc at 30 degrees at the shorter latency to 30 ms after expansion ends at
the longer. The drive check is the null's discriminator, because a mixed null leaves the
recruited cells 1 to 2% of their GF synapses. The contralateral GF's spikes and the
antennal-lobe PN and LN rest rates, the baseline's predictions against the recordings, are
printed.

## Encoder

`encoders.py` turns the loom into forced rates. `Loom(r_v_ms, start_deg, end_deg, t0_ms)` is
the disc: `size_deg(t)` is `2 atan(r/v / (contact - t))` clipped to the start and end sizes,
`velocity_deg_s(t)` is its derivative during expansion and zero outside, `t_at(deg)` and
`t_end` are the times. `components(loom, t)` are Ache 2019's GF components in mV: LC4 at `K`
times angular velocity, LPLC2 at `K` times a Gaussian in log size centred on 42 degrees, both
zero once the disc is static. `rates(loom, p)` deconvolves each component through the GF's
EPSP at `p` (`deconvolve`, the exact discrete inverse of the alpha shape of `GF_TAU_M` and
`tau_s`), clips at zero, and divides by the population's linear drive per spike,
`per_synapse_mv(p)` times `ONTO_GF`, the recruited cells' effective synapses onto the
ipsilateral GF pinned from the real wiring, so a null is driven at the real rate and its drive
falls with its synapses. The latency is per type, `DELAY_MS`, LC4's 19 ms and LPLC2's 0, less
the synaptic delay and the EPSP's one-ms lag. `recruitment(c)` weights each `SIDE` cell of a
type by `exp(-d^2 / 2 sd^2)`, with `d` the distance of its receptive-field centre from the
population's centroid and `sd` its own width, read from `neurons.rf_x`, `rf_y` and `rf_sd`.
`build_graph.py` writes those from each cell's hex-assigned inputs, so they are anatomy of the
real wiring and a rewired null keeps the same recruited cells. `stimuli(c, loom, p)` is one
`Stimulus` per type with those weights as `scale`. `direct_drive_mv(c, p, stimuli, target)`
is the target's expected linear depolarisation per ms from the stimuli alone: rate times
scale times synapses onto it times its conductance, resistance and driving force at rest,
depressed in the mean, convolved with the target's EPSP; a modulatory sender adds nothing. No
threshold, no network. `residual(loom, p)` is the RMS mV between that drive and the
component, what no non-negative rate makes through the membrane. `python encoders.py` pins
`ONTO_GF` and `RESIDUAL` and exits nonzero on drift. No GF spike count feeds the encoder.

Two nulls run inside the gate on the same stimuli, seeds and `PARAMS`, listed in `NULLS`: the mixed
rewiring and the within-type rewiring. Each gets a provenance line, a direct-synapse and a
readout in-strength line per reflex in `PATHS`, its check table and one verdict per reflex
over the readout's whole check list. Null results are printed and reported, never enforced,
because a passing null is a finding about the wiring, not a bug.

## Fit

`fit.py` runs one optuna TPE study per wiring, the real graph and both `NULLS` at rewire seed 0,
over `SPACE`: the class's seven global dials, `gain`, `inh_ratio`, `tau_s`, `refractory`,
`refractory_input`, `release` and `tau_rec`, nothing per type; the exponent, the family
tables and the reversals are pinned reads. The study is asked `WIDTH` candidates at a time, TPE with a constant liar, and they
are measured in one `measure_many` call per stimulus seed in `FIT_SEEDS` and told together. A
trial is the mean of `reflexes.objective` over those seeds, so it is deterministic and the
budget is a trial count, which a slow ignited candidate cannot shrink; a candidate that
overflows on any seed is a failed trial. Studies live in `data/fit.db` under `"<wiring>
loom"` (`STUDY`) and resume. The real wiring's best trial is `reflexes.PARAMS`, verbatim; `fit.py` exits
nonzero when they differ. After the fit it validates every wiring on six seeds, the three fitted
and three unseen, flags any dial within `NEAR_BOUND` of a bound, and measures what each rule
buys by setting it alone back to identity. `anatomical_gain`, the input-synapse ratio to
FlyWire, is printed beside the fitted gain as a prior, not enforced.

## Held-out

`build_heldout.py` reads Shiu's supplementary tables, `sez_neurons.pickle` and the v783
annotations and writes `data/shiu-2024/heldout.parquet`: one row per condition with the assay,
the MaleCNS types driven or silenced, the readout types and the experimental truth. Mapping:
v630 root id, v783 `cell_type`, `flywireType`, MaleCNS `type`; the ten silencing types by
`synonyms`. `heldout.score(c, p, seed)` runs every condition and returns expected, predicted and
the value behind the prediction; `summary` gives balanced accuracy per assay and their mean.
`fit.py` reads none of it during a fit and scores every wiring on it afterwards.

## GF waveform benchmark

`waveform.py` is the first recording benchmark, step 7a, beside `heldout.py`. `predict(c, p,
seeds)` runs `PARAMS` under Ache 2019's disc, `loom(r_v)` at 10 to 90 degrees for each of
`SPEEDS`, in three `CONDITIONS`: LC4 alone, LPLC2 alone and both, the paper's LPLC2 x Kir, LC4
x Kir and LC11 x Kir. Per trace it returns the direct drive, `encoders.direct_drive_mv`, the
component itself by construction, and the probed GF of `SEEDS` full-brain runs through
`parallel.run_many`, smoothed by the recordings' 10 ms and read as a mean over seeds, since
one trial is a few unitary EPSPs; `print_residuals` prints what the membrane cannot make.
`observe` reads peak time in ms to contact, peak mV and the half-maximum rise and decay inside
`WINDOW`; `score` puts those beside the digitized mean trace, Fig 4B's peak time and Fig 2E's
per-fly peak with SEM, and adds R2 and RMS of the model at the trace's samples; `ensemble` reads
each observable's spread over `fit.accepted` against the recorded SEM and seed SD. The targets
come from `build_waveform.py`, which digitizes the figure JPGs under `data/papers/ache-2019/`:
a colour mask per panel, time self-calibrated from the theta panel's 10-degree step and
90-degree plateau with the scale bar and the pop-on latency as checks. Nothing here feeds a
calibration; `encoders.K` is pinned by `python encoders.py` from the component equations.

## Causal propagation benchmark

`propagation.py` is the second recording benchmark, step 7b, beside `waveform.py`. `TYPES`
maps each Franconville 2018 driver population to its MaleCNS types with a confidence;
`design()` reads the tested pairs from Supplementary file 1 and splits them: self pairs, the
training pairs (pre type Delta7 or P-EN1) and the withheld rest. `predict(c, p, pres, pulses,
seeds)` runs one full-brain job per pre type, pulse count and seed: `train` forces every cell
of the pre type with `PULSES` 2 ms Poisson bursts at 30 Hz from `T0_MS`, `SPIKES_PER_PULSE`
spikes per cell each (`driven`, so the cells keep their threshold), and `respond` reads every
mapped post type's spikes per cell from onset to `READ_MS` after the train, so one run serves
every pair with that pre type. A run past a GPU cap comes back with its count to the cap and
the censored flag, a lower bound printed as `> x`, never infinity, and each run's network rate
over its last 500 ms is kept so `ignited` can say how often a pre type lights the whole brain.
Jobs go to `parallel.run_many` in launches of `BATCH`, since the record budget is split per
launch. The drugs are `connectome.blocked` graphs, mecamylamine the cholinergic out-edges
and picrotoxin the GABA and glutamate ones, run at `SCORED` pulses; a drug pair's prediction
is the blocked over the intact response.

Scoring joins the seed-mean matrix to `build_propagation.py`'s parquet: predicted `integNorm`
is the saturating `readout`, `A s / (|s| + s_half)` over `s` spikes per cell above the cell's
baseline rate, `SATURATION` fit on the self pairs' dose curves and `THRESHOLD` on the training
pairs by `--fit`, `SPIKES_PER_PULSE` 1 with `SWEEP` reported. A censored run reads as above
every other and prints as `> x`; a ratio with a censored term prints as a bound. `print_score`
reports the withheld pairs, excitatory or none, under the LIF, the synapse-count model
(`synapse_model`, its cut fit on the same training pairs) and both `reflexes.NULLS`, as
balanced accuracy and Spearman, then the recorded-inhibitory pairs and GL-N1 to L-Ei with
their predicted suppression from the baseline, the dose ratios and the drugs at
`DRUG_PULSES`: `connectome.blocked` fractions per transmitter, mecamylamine none of
acetylcholine, picrotoxin `GABA_B_SHARE` of GABA and none of glutamate, and the full
`DELETION` on its own row as the stability stress test. `build_propagation.py` downloads
the OSF and GitHub tables and writes one row per pair, pulse count and condition; a drug
row's `ratio` is the per-fly median response 6 to 11 minutes into the drug over the 4
minutes before, median over flies.

## Physiology by cell family

`physiology.py` prints the input-resistance read (`lif.r_x_n`: the R x N invariant's geometric
mean over `R_IN` and its RMS log10 error) and runs `PARAMS` through every benchmark in one table: `evaluate` runs
the gate, `heldout.score`, `waveform.score` and `propagation.evaluate` on the real wiring, a
run past a cap counting as failed or nan. The per-family rules it once switched on as
variants are pinned reads in `lif.py` now.

## Kenyon-cell benchmark

`kenyon.py` is Inada 2017 at `PARAMS`. `calibration_table` reads Fig 2A to 2C from the pinned
rules: each class's `R_i` under the rule, its threshold, and the LIF's closed-form rate held
at `HELD` by current (`rate_held`). `responses` runs one batch of probed full-brain jobs: one
glomerulus's PNs at `PN_HZ` for `LIGHT_MS` (Fig 1D, S1G, the peak KC depolarisation), two
glomeruli singly and together on KCs that receive both (Fig 1G, the summation slope), the
`SIDE` Mz19 PNs at `MZ19_HZ` on connected and unconnected KCs (Fig 3, the response during and
the offset after), each probed KC forced to `SPIKES` spikes over `STEP_MS` (Fig 4C, the offset
per spike by class), and APL driven at `APL_HZ` intact, under picrotoxin at `GABA_B_SHARE` and
under every GABA weight removed (Fig 5C and 5D). `predictions` reduces those to one number per
recorded observable, `print_table` puts them beside `build_kenyon.py`'s targets, the text's
numbers and the panel reads with their n and role, calibration or withheld.

## Graded optic lobe

`graded.py` is the optic-lobe benchmark beside `polarity.py`, a rate model in torch on
`optic_lobe(c)`, the induced graph of the four optic-lobe superclasses. `Model.run` steps `tau
dv/dt` with the kernel's `G_SYN`, `R_i`, `E_E` and `E_I`, presynaptic activity the rectifier
`(v - V0)+ / V_GRADED` per ms, photoreceptors clamped to `PEAK_HZ` times the luminance. `fit`
takes the grid point of `TAU_MS`, `V0_MV` and `GAIN` whose lamina traces (`LAMINA`) correlate
best with the recorded flicker at `FIT_FREQS`; `predict` runs the fitted model under Currier's
full 14 s at every frequency and reads per type the polarity (the trace's correlation with the
luminance), the phase and the modulation depth; `print_score` gives balanced agreement with
the recorded last lobe on the medulla-on types, `polarity.polarity`'s four-hop floor on the
same types, and the phase per frequency. No camera: the centre filter is under full-field
flicker and labelled so.

`polarity.py` is the optic-lobe benchmark against Currier 2025 and needs no kernel.
`signed_matrix` reduces the graph to types: each type's share of another type's input
synapses, signed by the source's transmitter. `polarity` starts light at the photoreceptor
types with polarity +1 and follows it over `HOPS` synapses, each hop scaled by its input
fraction, and reads the sign of the sum, so a histaminergic photoreceptor makes L1 OFF and
Mi1 two hops on ON. `flicker` forces every photoreceptor at `PEAK_HZ` times Currier's
full-field sinusoid and reads each recorded type's rate per bin; at silent rest nothing past
the photoreceptors fires, the class prediction. `build_polarity.py` reads `ALL_RESPONSES.npy`,
571 ROIs over 91 types, and writes per type the signed peak of the last lobe of the
ROI-mean centre filter, blue and UV, and the four flicker traces. `print_score` compares the
wiring's sign with the blue last lobe over the types sampled `MIN_CELLS` or more times,
balanced over ON and OFF, against a label-permutation null.

## Antennal lobe and the operating point

`operating.py` is step 9's and 15a's experiment module. `bounded(c, inside)` is a circuit as
a `subgraph` with its anatomy kept and every presynaptic cell outside it as a silent
boundary, its own inputs zeroed so it fires only when forced; `antennal_lobe(c)` is the
lobe's classes and the ORNs on it, the ORNs at their `SPONTANEOUS` rates. A mechanism is a
`ROUTES` setting (`MECHANISMS`: fast, postsynaptic, presynaptic, all) applied under the
`routes` context manager, and `setting(c, name, tau_m)` swaps the ORN synapse's
`lif.ORN_SYNAPSE` row and the PN's membrane constant for a block, deriving the ORN route's
gain under them. `physiological_gain` bisects the closed-form two-component unitary
ORN-to-PN EPSP (`unitary_epsp`, from the PN's leak, which is linear in the route's share and
read at two shares) to `EPSP_MV`; `print_pins` checks `lif.ORN_PN_GAIN` and the route's
increment shares against it. `local` runs each mechanism over `GRID` on `GRID_GAIN` (and
`EXPLORATORY`, labelled) with paired probed runs on `probe_graph`, every ORN silent as in
Kazama and Wilson's prep, for the EPSP, Kazama's 7 Hz then 20 Hz protocol and the probed
PN's rest voltage (`epsp_jobs`, `read_epsps`), scoring the cholinergic PNs per cell and per
type, their median against `REST_HZ` and their type means against `TURNER_HZ`;
`print_leaks` reads the solved leak per recorded PN type against Gouwens and Wilson's
no-input rest; `transform` is the Bhandawat prediction on the recording's axes, the peak
rate with the rest inside it against the forced ORN rate. On the
full graph, `print_static` is the gate's rest, sugar and quiet trials over the grid with
censored trials left out of every mean, and the controller is an outer loop, never kernel
state: `iterate` runs the `mixture` (rest, sugar at `SUGAR_HZ`, the odour from
`data/hallem-2006/odour.parquet`) over the seeds, reads each neuron's rate over the
unstimulated windows to a censored trial's censor time (`rates`, the censored count a flag),
and moves the recorded families' threshold distances (`targets`, nan elsewhere; `held`) one
multiplicative `step` toward their targets under `ETA`, `BOUNDS_MV` and `TOLERANCE`
(`advance`). It returns an outcome: `converged` with no moved cell on a bound, `bound`,
`alternation` (the `CYCLE` rule on the ignited flag), `ignited` (no record) or `budget`. The
landed distances live in `lif.OPERATING[(tag, c.key)]`, cached by `fixed_point` at
`data/operating/<tag>-<key>.npy` only when converged, and `Params.operating` names the tag so
every benchmark reads them through `rules`. `perturb` is the APL over-activation and
silencing from the fixed point, through `rates` with the APL drive as an extra stimulus.

`kazama.py` is step 2's read of the PN at rest in one preparation. `preparation(c)` is the
graph with the ORNs at Kazama and Wilson 2008's own rates, DM4 at 4 Hz and VM2 at 7 (`PREP`),
every other ORN at the class mean, and its own reference, so the leak is solved under that
drive. `resting` runs `operating.antennal_lobe` on it with the recorded glomeruli's PNs
probed, reads each PN's clamp current from `Spikes.g` at `HOLD_MV`, bins it to the figure's
`SAMPLE_MS` and runs `detect`, the supplement's rule with one binomial pass, a falling run
steeper than `SLOPE_PA_MS` and the floor `FLOOR_PA`; `build_kazama.py` runs the same `detect`
on the digitized Fig 2C trace, so the two event counts share one observation model.
`unitary` reads the rested uEPSC, its charge, the uEPSP and its half-width from
`operating.unitary_waveform`; `arrivals` counts the anatomical events per second into a PN
from its cognate ORNs and from every ORN with a positive contact. `print_table` puts each
row beside `data/kazama-2008/resting.parquet` with its bar and names the development checks.
The ORN synapse's fast resource is `lif.ORN_SYNAPSE["K"]`, solved by `operating.kazama_synapse`
on that table's DM4 4 Hz row and Fig 8F's 20 Hz curve; `setting`'s default is `DEFAULT_SETTING`
and the gain is re-derived under any other.

`pn.py` is step 3's instrument, outside the kernel. Gouwens and Wilson 2009's NEURON
morphology is parsed into a passive cable (`load`: one segment per nseg, the frustum area
and the axial half-resistance per segment, the regions from the tree's roots), whose
conductance matrix answers the steady reads (`input_resistance`, `attenuation`) and whose
backward-Euler transient (`unitary`) gives one event on `SITES` tuft branches with the local
driving force, free or with the soma clamped. `frame_rows` solves the synapse to the
recorded somatic peak and reads what a point neuron cannot: the somatic width, the clamp's
charge over its peak, the resistance a point neuron would need (`point_resistance`), the
SIZ's share. `reduce` folds the cable into three compartments, the tuft, the hub with the
SIZ and the axon's steady load, and the soma with its neurite: the conductances from the
four DC reads, the two capacitances fitted on the unitary; `reduced_run` steps it with the
kernel's per-compartment scheme, the neighbours frozen within the step, the threshold, reset
and hold at the hub, a holding current on the soma. The mechanisms are read on the kernel's
own probe: `probe` runs `operating.antennal_lobe` with `PROBED`'s cells recorded, `replay`
reproduces the point neuron from the recorded conductances (each step's value is the record
over its decay), and adds a holding current or the exponential term; `probe_reads` scales
the input so the reduction's somatic unitary is the point model's for each cell, scales the
tuft by the cell's input synapses over the DM1 lPN's, solves the leak for the recorded rest
(`leak_reduced`) and puts the threshold the cable's attenuation times the somatic distance
above the hub's rest. The kernel carries none of it: adoption of a compartmental family
attaches as side voltages per cell in both kernels' state, the synapses landing on the tuft
and the threshold at the hub.

## Mushroom body

`kenyon.mushroom_body(c)` is 10a's circuit: the KC, MBON, DAN, APL and DPM cells on
`operating.bounded`, with the boundary's uniglomerular PNs (a cholinergic PN whose type
names a glomerulus with ORNs, `uniglomerular`) resting at `PN_REST_HZ` through the
`spontaneous_hz` column and every other boundary cell silent. Under an odour
(`odour_stimulus`) those PNs follow Olsen 2010's Eq 1 (`pn_rate`, `OLSEN`) over the odour's
ORN rate per glomerulus, which `door_rates` reads from DoOR's merged matrix
(`data/hallem-2006/door_response_matrix.csv`, InChIKey rows, receptors mapped to glomeruli by
`door_mappings.csv`) back-transformed to Hallem 2006's scale, a mixture the proportion-weighted
sum clipped at the scale's top (`ODOURS`, `MIXTURES`). `population` runs the odours and reads
the KCs recruited over `RESPONSE_MS`, Chen 2026's population sparseness and the count vectors
whose pairwise Fisher z `overlap` gives, against the bars in `research/kenyon-cell-benchmark.md`
"10a". `apl_compartments(sub, c)` is 15c's graph transform: each APL becomes one graded node
per neuropil of `MB_NEUROPILS` and one for the rest, with the contacts
`data/malecns-v1.0/mb-synapses.parquet` places in that neuropil (both directions, the
synapse counts preserved), each node keeping type APL so it reads `R_IN`'s 120 MOhm and
`GRADED`, the whole cells left contactless as `APL_whole`; the nodes are independent, Amin
2020's reading. `build_mb_synapses.py` writes the parquet from the traced-only synapse
feather, whose `primary_post` resolves the lobes, the peduncle and the calyx and no
compartment. The Inada benchmark runs on the circuit with `--circuit` (one KC per Fig 4C run)
and on the split APL with `--compartments`.

## Route audit

`routes.py` ranks the recurrent excitatory loops: per type and per class, the within-group
excitatory synapses per cell, their share of the group's excitatory input, the rule's median
resistance and their product, and prints every row above `MIN_SYNAPSES` with its licence, the
paper and the `ROUTES` decision or the open question (`LICENCES`, `PREFIXES` for a family's
types). `build_routes.py` joins the atlases to the graph: Davie 2018's annotated 57k-cell
brain (GEO GSE107451, the Matrix Market matrix streamed for the receptor genes, the metadata's
UMI totals for the log-normalisation) and Özel 2021's per-cluster adult averages (GSE142787,
the clusters named by Nature's Supplementary Table 1), the `GENES` per route class, into
`data/routes/receptors.parquet` (atlas, cluster, gene, mean, fraction, cells). Its report is
the feasibility: which MaleCNS neurons and input synapses each atlas reaches through
`ATLAS_TO_MALECNS` (a type regex or a family key), and per reached cluster the genes half its
cells carry, the route prior a `ROUTES` row cites.

## Tests

`tests/test_lif.py` has two kinds of pin. The step's own recurrence on two- and three-neuron
chains (`response`, which carries the reset, the refractory hold and the input rule) fixes
the exponential-Euler update, the delay, the refractory length, the kept conductance and the
burst it makes, both `refractory_input` rules, `inh_ratio`, the resistance rule, depression,
the modulatory state, the graded cell, the slow route on both readings, a terminal's division
and a family's operating point, through probes, without any external oracle. The Brian2 run on
a 5,000-neuron sugar subgraph, exponential Euler with per-neuron `r`, `tau_m`, `v_th`, rest,
reset and slow decay, the reset of `v` alone, the fast write gated by `not_refractory` and the
slow input landing per block, fixes the step order and the `drop` semantics spike for spike
through the baseline. Brian2 is used nowhere else. `tests/test_rules.py` pins the per-neuron
rules and the forced list: a terminal against a driven cell, the sensory superclasses, the
leak from the recorded rest, `by_family`'s specificity and conjunctions, the background cut
under a stimulus, and the release factor's depletion.
`tests/test_connectome.py` pins the exact invariants of `rewired`, `silenced` and `subgraph` on a random
20,000-neuron subgraph of the real graph. `tests/test_encoders.py` pins that the loom
stimuli end with expansion plus the delay and recruit a few `SIDE` cells of the right type,
and that `direct_drive_mv` is the closed-form EPSP train. `tests/conftest.py` loads the full
graph once per session for every file.

## Where the next steps attach

- The transform's named candidate, Nagel 2015's two-component ORN synapse, is carried by the
  kernels since 15a's phase A: the second resource `x2` and the slow excitatory conductance
  `gs` are inert until `DEPRESSION`'s ORN row names a second component and `ROUTES` puts a
  positive slow share on the ORN-to-PN edges with `GS` naming the PN's decay; the Bhandawat
  transform is its withheld check and the train's tenth over first its calibration.
- Plastic state (10b) attaches to `session.Session`: a copy of the KC-to-MBON weights the
  session owns, re-uploaded per launch since `gpu._upload` caches by array identity.
- The controller resumes from a landed state: `operating.fixed_point` keeps a non-converged
  run's distances beside its cache, and a `d` handed to `iterate` continues from them under a
  longer budget. A family with no drive at rest (the ring neurons) needs a resting input
  before a rate target means anything. The inhibitory scale `s_i` would be one more field
  multiplying `gi` at delivery, under its own tag.
- Step 15's gap junctions attach as a third per-edge weight beside the fast and slow routes,
  a conductance between the two cells' voltages applied in the integration step, the
  antennal lobe's eLN-to-PN limb first with its coupling from Yaksi and Wilson 2010's dual
  recordings; `routes.py`'s open rows name the others.
- Step 11, second half: a camera-to-ommatidia mapping lands on the `hex1` and `hex2` columns
  `build_graph.py` carries and drives the optic-lobe intrinsic cells as graded units. The
  loom encoder then becomes a check on that pipeline, with LC4 and LPLC2 rates read out
  instead of forced. Each new encoder is a module beside `encoders.py` with its own
  `stimuli(c, ...)`.
- Step 11's coupling of `graded.py` into the kernel: the optic-lobe cells' graded output as
  events on the factor path, once the camera drives the photoreceptors.
- Step 10 reads `m`, the modulatory state each neuron already carries.
- A new per-neuron read attaches as a field of `lif.rules` and `batch.h`'s `Field`; a new
  per-run state beside `m` in both kernels' state and `gpu.State`.
