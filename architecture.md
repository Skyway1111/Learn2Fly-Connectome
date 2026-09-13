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
transmitter set beside `SIGN`. `in_synapses` is anatomy, so `silenced` keeps
its parent's while `rewired` and `subgraph` compute their own.

## Kernel

`lif.run` builds the forced-spike raster in numpy, then calls one numba kernel that owns every
per-step array. Per step, in Brian2's order:

1. `_integrate`: exact exponential update of `v` and `g` for every neuron whose refractory
   counter is zero, in parallel over 256 chunks. Each chunk writes its threshold crossings into
   its own slice of a scratch array; a serial merge collects them in index order.
2. Forced spikes for this step are appended from the raster CSR.
3. `_deliver`: for every neuron that spiked `delay` steps ago, add its outgoing weights to the
   targets' `g`. Serial. Under `refractory_input="drop"` a refractory target ignores the input.
4. Reset spikers, set their refractory counter, push them into the delay ring buffer, record.

The ring buffer has `delay/dt + 1` slots of `n` int32 each. Spike output is two preallocated
int32 arrays of `SPIKE_CAP` entries; `Spikes` is a view of the filled prefix with times in ms.

Constants come in as one tuple. `Params.inh_ratio` scales inhibitory weights on top of `gain`
before the kernel sees them, and so does the size rule: `lif.scale(c, p)` is
`(SIZE_REF / in_synapses_j) ** size_power` per target neuron, 1 for a neuron without input, and
`run` multiplies each edge's weight by its target's factor. `SIZE_REF` is 16,000, the
ipsilateral GF's input count. The GF is the one cell with a modelled unitary EPSP
(Moreno-Sanchez 2024, a passive compartment model), and Shiu's `w_syn` matches it at gain 1,
so the rule scales small cells up and leaves GF alone. The
depression rule is
per-neuron state: `x` starts at 1, every step `x = 1 - (1 - x) * exp(-dt / tau_rec)`, and a
spike carries `x_i * mod_i` down the delay queue beside the neuron index, then `x_i *= 1 -
release`. `mod_i` is `Params.modulatory` where `c.modulatory` is set, else 1. Every delivered
synapse is `weight * factor`, in the same float order on both kernels. Forced spikes deplete
too. The stimulus is not a Poisson process inside the kernel but a
raster drawn once by `_raster` with the seed, so the same raster can be handed to Brian2 in the
test. A `Stimulus` rate is one number or one per ms from `t0_ms`, read by integer ms, with an
optional `scale` per neuron on that rate. That is how `encoders.stimuli` shapes and recruits
LC4 and LPLC2 without either kernel knowing. Stimulated neurons get refractory counter zero, as
Shiu's PoissonInput targets. Once the spike count passes `SPIKE_CAP` the kernel returns, since
`run` raises anyway; a saturated candidate in the fit costs seconds, not minutes.

Cost per step at 0.2% activity is about 60 us: the integration pass is memory-bound over three
float64 arrays of 165k, delivery is a few thousand scattered adds. This kernel is the parity
oracle; the GPU kernel below is what the gate, the fit and the held-out scorer run on.

Neither kernel records voltage. `lif.membrane(c, p, spikes, i, steps)` replays one neuron from
a `Spikes` record: every recorded spike that lands on `i` is delivered `delay` later with the
factor it carried, the sender's release resource rebuilt from its own spike times, and `i`'s
recorded spikes apply reset and refractory, in the step order above. One neuron's state is a
function of its inputs and its own spikes, so the replay is exact for `lif.run` and
`tests/test_lif.py` pins it spike for spike. On f32 GPU output it is the same replay of a
slightly different record.

## GPU kernel

`gpu/kernel.cu` runs N brains over one graph in one cooperative launch, `gpu.run_many(c, jobs,
state)`. Every run has its own `Params`, stimuli and duration; the state is laid out (neuron,
run) with runs contiguous, so a warp owns one neuron and its lanes stride the runs, and runs
are sorted by length so a step touches only the runs still live. The per-run constants every
step reads sit in shared memory as struct-of-arrays, and the ones a spike reads (`v_reset`,
`release`, `modulatory`) stay in global memory, since 512 runs of them would push the f64 struct
past the 48 KB static limit. Weights are multiplied by per-run and per-neuron factors at
delivery, so `gain`, `inh_ratio`, `w_syn` and the size rule never copy the graph: the size
rule is a `(n, C)` table with one column per distinct `size_power` in the batch and a column
index per run, so a fit batch uploads 32 columns and the held-out scorer one.

The loop advances `K = delay` steps per block. Every input that lands inside a block comes from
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

The depression resource `x` is one more register per neuron in phase I, recovered every step
and released at spike time. The ring holds the factor `x_i * mod_i` beside each spiker, phase E
copies it onto every event that spike makes, and phase I multiplies it in last, after the
target's scale, in `lif.run`'s float order.

`State` carries `v`, `g`, `x`, `ref`, the ring with its factors and each run's step count, so a
later call resumes where the runs stopped; ten chained 100 ms runs equal one 1,000 ms run spike
for spike. A run
past its spike cap, ring cap or event pool comes back as an `OverflowError` in its slot and the
rest of the batch completes.

## Backends

`parallel.run_many(jobs)` is the one entry point: the GPU when `gpu.available()`, batched per
graph in chunks of `gpu.MAX_RUNS` at `parallel.PRECISION`, else a `ProcessPoolExecutor` of
`WORKERS` processes at `THREADS` numba threads over shared-memory copies of the graph arrays.
Either way the results come back in job order with an overflowed run as its error.
`reflexes.measure_many` sends seven trials per candidate and `heldout.score` its 117 runs
through it; nothing else calls a backend.

## Gate

`reflexes.py` owns the experiment: population selectors as type lists, the seven trials per
seed (`trials`), the check table with its thresholds, the provenance tables, and `PARAMS`.
`numbers` turns the seven spike trains into a flat dict; `measure_many` runs a batch of
candidates through `parallel.run_many` and `measure` is the one-candidate case; `checks` turns
the dict into pass/fail against `CHECKS`; `objective` sums, over
`CHECKS`, the distance outside each interval divided by the violated bound. One table is the
gate and the fit objective, so nothing is fit that the gate does not print. The loom trial runs
`encoders.Loom()` from 200 ms and holds the disc at 90 degrees for 200 ms after expansion. The
GF checks read the ipsilateral GF, `encoders.gf`: the encoder's direct drive in mV
(`loom_gf_drive_mv`), at most one spike over the trial, and no spike outside `GF_WINDOW`, the
disc at 30 degrees to 30 ms after expansion ends. The drive check is the null's discriminator,
because a mixed null leaves the recruited cells 1 to 2% of their GF synapses. The
contralateral GF's spikes are printed.

## Encoder

`encoders.py` turns the loom into forced rates. `Loom(r_v_ms, start_deg, end_deg, t0_ms)` is
the disc: `size_deg(t)` is `2 atan(r/v / (contact - t))` clipped to the start and end sizes,
`velocity_deg_s(t)` is its derivative during expansion and zero outside, `t_at(deg)` and
`t_end` are the times. `rates(loom)` gives Hz per ms of expansion per type, the Ache 2019
components: LC4 at `K["LC4"]` times angular velocity, LPLC2 at `K["LPLC2"]` times a Gaussian
in log size centred on 42 degrees, both zero once the disc is static. `recruitment(c)` weights
each `SIDE` cell of a type by `exp(-d^2 / 2 sd^2)`, with `d` the distance of its
receptive-field centre from the population's centroid and `sd` its own width, read from
`neurons.rf_x`, `rf_y` and `rf_sd`. `build_graph.py` writes those from each cell's
hex-assigned inputs, so they are anatomy of the real wiring and a rewired null keeps the same
recruited cells. `stimuli(c, loom)` is one `Stimulus` per type with those weights as `scale`,
starting `DELAY_MS` after the disc. `direct_drive_mv(c, p, stimuli, target)` is the target's
expected depolarisation per ms from the stimuli alone: rate times scale times synapses onto
it, depressed in the mean under `release` and `tau_rec`, convolved with the EPSP at `p`,
including `scale(c, p)` at the target. No threshold, no network. `K` is pinned so that the
drive at Shiu's constants into the ipsilateral GF peaks at the recorded components, 2.47 mV
for LPLC2 and 0.42 mV per 1,000 deg/s for LC4. `python encoders.py` recomputes `K` and exits
nonzero on drift. No GF spike count feeds the encoder.

Two nulls run inside the gate on the same stimuli, seeds and `PARAMS`, listed in `NULLS`: the mixed
rewiring and the within-type rewiring. Each gets a provenance line, a direct-synapse and a
readout in-strength line per reflex in `PATHS`, its check table and one verdict per reflex
over the readout's whole check list. Null results are printed and reported, never enforced,
because a passing null is a finding about the wiring, not a bug.

## Fit

`fit.py` runs one optuna TPE study per wiring, the real graph and both `NULLS` at rewire seed 0,
over `SPACE`: ten global `Params` fields, six LIF constants and the four rule dials, nothing
per type. The study is asked `WIDTH` candidates at a time, TPE with a constant liar, and they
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
x Kir and LC11 x Kir. Per trace it returns the direct drive, `encoders.direct_drive_mv`, and
the GF membrane of `SEEDS` full-brain runs through `parallel.run_many` and `membrane`, smoothed
by the recordings' 10 ms and read as a mean over seeds, since one trial is a few unitary EPSPs.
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
spikes per cell each, and `respond` reads every mapped post type's spikes per cell from onset
to `READ_MS` after the train, so one run serves every pair with that pre type. A run past a
GPU cap comes back as infinity, a brain that never stops, and each run's network rate over
its last 500 ms is kept so `ignited` can say how often a pre type lights the whole brain.
Jobs go to `parallel.run_many` in launches of `BATCH`, since the record budget is split per
launch. The drugs are `connectome.blocked` graphs, mecamylamine the cholinergic out-edges
and picrotoxin the GABA and glutamate ones, run at `SCORED` pulses; a drug pair's prediction
is the blocked over the intact response.

Scoring joins the seed-mean matrix to `build_propagation.py`'s parquet: predicted `integNorm`
is `CALCIUM` times spikes per cell, a pair responds above `THRESHOLD`, and both numbers plus
`SPIKES_PER_PULSE` are pinned by `--fit` on the training pairs alone, the self pairs giving
`CALCIUM`. `print_score` reports the withheld pairs, excitatory or none, under the LIF, the
synapse-count model (`synapse_model`, its cut fit on the same training pairs) and both
`reflexes.NULLS`, as balanced accuracy and Spearman, then the recorded-inhibitory pairs with
their predicted sign, the dose ratios and the drug ratios. `build_propagation.py` downloads
the OSF and GitHub tables and writes one row per pair, pulse count and condition; a drug
row's `ratio` is the per-fly median response 6 to 11 minutes into the drug over the 4
minutes before, median over flies.

## Physiology by cell family

Step 7c asks whether a measured difference between cell families predicts what identical
parameters cannot. `physiology.py` builds four `Params` from `reflexes.PARAMS` with nothing
fit: `depression` sets `release` and `tau_rec` from Nagel 2015's ORN to PN fit; `size` sets
`size_power` so the model's unitary ORN to PN EPSP, the median synapses one ORN puts on one
DM6 or VM2 PN times the per-synapse peak at `PARAMS`, reaches the recorded 7 mV while the
GF's strength stays at its `SIZE_REF` anchor; `both` sets all three. `evaluate` runs each
through the gate, `heldout.score`, `waveform.score` and `propagation.evaluate` on the real
wiring, a run past a cap counting as failed or nan, and `main` prints one row per variant.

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

## Tests

`tests/test_lif.py` has two kinds of pin. Closed forms on a two-neuron chain fix the coupling
term, the delay, the refractory length, both `refractory_input` rules, `inh_ratio` and the
per-ms rate array without any external oracle. The Brian2 run on a 5,000-neuron sugar subgraph fixes the step order and the `drop`
semantics against Shiu's published model, spike for spike, and `membrane` replays the busiest
cells of that run and crosses threshold at the recorded spikes and nowhere else, under both
refractory rules with depression on. Brian2 is used nowhere else.
`tests/test_connectome.py` pins the exact invariants of `rewired`, `silenced` and `subgraph` on a random
20,000-neuron subgraph of the real graph. `tests/test_encoders.py` pins that the loom
stimuli end with expansion plus the delay and recruit a few `SIDE` cells of the right type,
and that `direct_drive_mv` is the closed-form EPSP train. `tests/conftest.py` loads the full
graph once per session for every file.

## Where the next steps attach

- Step 9, second half: a camera-to-ommatidia mapping lands on the `hex1` and `hex2` columns
  `build_graph.py` carries and drives the optic-lobe intrinsic cells as graded units. The
  loom encoder then becomes a check on that pipeline, with LC4 and LPLC2 rates read out
  instead of forced. Each new encoder is a module beside `encoders.py` with its own
  `stimuli(c, ...)`.
- Step 8, search space: fields added to `Params`, each a named dimension. A per-neuron array
  only as a rule computed from the graph, as `in_synapses` and `modulatory` are; a per-type
  parameter only once a rule has failed a held-out target. A new per-neuron read attaches in
  phase I beside `scale`, a new per-run state beside `x`.
