# Simulation state and integration

`lif.run` is `prepare` then `launch`. `prepare` prepends the baseline (`lif.forced`:
`baseline_ms(c, p)` under `SPONTANEOUS`, five times the slowest postsynaptic time constant in
force, `tau_m`, `tau_s`, the `GS` decays where a positive slow route is and the `GABA_B` ones
where a negative one is, at least `BASELINE_MS`, the trial's stimuli shifted after it) and
draws the forced-spike raster in numpy: a `Run` (params, steps, trial start, raster, the
stimulated mask, probes). `launch(c, run, state)` calls one numba kernel from a `State`
(`new_state`: every cell at its resolved intrinsic leak, the release resources at their mean-field steady state
under the spontaneous rate, `steady_release`, so their recovery constants cost the baseline
nothing; the ring empty) and hands the state back, the ring's phase in `State.step`, so a
session continues where a launch ended. Pending modulatory, slow inhibitory, and slow
excitatory inputs live in `State` until the next complete delay block ends.
`Spikes.t_ms` is trial-relative, negative during the
baseline. Per step, in the implemented order, on kernel time `step0 + t`:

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
2. Forced spikes for this step are appended from the raster CSR, skipping any cell that
   already crossed in step 1, so a driven central cell forced on its own crossing step makes
   one event on both kernels. Probed neurons' voltages and their four conductances are
   written (`Spikes.v`, `Spikes.g`), after the step's decay and before its deliveries.
3. At a block's first step, enqueue graded release with factor
   `max(v - v_rest, 0) / V_GRADED`. Reset spiking cells to `v_reset`, retain their
   conductances, set refractory counters, enqueue both release factors, deplete resources,
   and record spikes. The presynaptic factor is
   `f = 1 / (1 + gb / (PRE_HALF * gain))` for designated terminals, otherwise 1.
   Saved factors are `x * f` and `x2 * f`; depletion uses `release * f` and `release2 * f`.
4. Deliver events whose delay has elapsed. Fast positive and negative routes enter `ge`
   and `gi`. Slow negative and positive routes enter pending `gb` and `gs`; modulatory
   events enter pending `m`. The fast write respects `refractory_input="drop"`, including
   on the spike step because reset precedes delivery. Slow and modulatory writes are ungated.
5. At a complete block's last step, apply the pending slow and modulatory inputs.

The ring buffer has `delay/dt + 1` slots of `n` int32 each with two factors beside each entry.
Spike output is two preallocated int32 arrays of `SPIKE_CAP` entries; past the cap the run
stops and comes back `censored` with the records to that time, never an error. A censored
launch stopped before its last step, so the state it leaves is not the state at the
requested duration. Both backends set `State.step` to -1 there, and both launchers refuse a
negative step (`parallel.continuable`).

`session.Session(c, p, seeds)` runs one brain per seed in lockstep and keeps the backend's
state between `run(ms, stimuli, probe, launch_ms)` calls, each an experience on session time:
the first prepends the baseline, one raster per replicate is drawn for the whole experience
with a seed derived from the replicate's (`experience_seed`, the replicate's own for the first,
so the first launch is `lif.run`) and sliced per launch of `launch_ms`, so a split experience
reproduces the unsplit one spike for spike. `snapshot` and `restore` copy the state for a
probe that could itself change memory. `run` stops at the first censored launch and returns
the pieces so far, every replicate's flagged censored because the experience ended short for
all of them, and the session clock stays where the runs stopped. `run` and `snapshot` then
raise until a `restore` revives the session. A GPU batch is one state object, so one
censored replicate stops every replicate. Probe buffers are nan-filled, so the samples a
censored run never wrote read as absent rather than as the allocation's contents.

Every synapse is `G_SYN * gain` nS (`lif.conductances`), times `inh_ratio` when inhibitory,
in float32 order shared by both kernels, split between the fast route and the slow one by
`ROUTES`, keyed by (pre family, post family) and read by `lif.routed` once per graph: the
one home for 9a's KC-to-KC zero and 9b's GABA-B shares (`GABA_B_ROUTES`, in force only where
a caller merges them in). Per-neuron constants come from one table (`lif.rules`): `R_i =
R_X_N / in_synapses_i` (`resistance`; the recorded families in `R_IN` read their recording),
the leak, threshold, reset and `tau_m` from `FAMILIES` through `operating_point` with `Params`
as the default, an assumed threshold `THRESHOLD_ABOVE_REST` above a recorded rest when no threshold is available,
or with `Params.operating` naming a controller's per-neuron distances in `lif.OPERATING`. The
leak is the recorded rest, except for `IN_VIVO` (PN, LN, E-PG), whose rest was recorded under
the spontaneous sensory drive: there the leak is the rest minus `depolarisation`, the
mean-field depolarisation the forced senders' rate, steady release and conductance make at
the baseline's end, per neuron, while the threshold and the reset stay on the recorded rest.
`reference_leak` solves this on the reference graph once per parameter set and live rule
configuration. Probes, blockers, silencing, rewiring, and bounded circuits index that solution.
`release`, `tau_rec`, `release2` and `tau_rec2` come from `DEPRESSION` and the resources'
steady starts `x0` and `x20` from them, `graded` from `GRADED`, the slow decays from `GABA_B`
and `GS`, the terminal flag from `PRESYNAPTIC`, and `e_i`, the GABA-A reversal the step's
`v_inf` reads, from `E_I_FAMILY` with `E_I` as the default: the Kenyon cells' -78.4 mV is the
one row ([KC reversal](../../research/mushroom-body/kc-reversal.md)). A table row's key is a `(column, value)` pair
or a tuple of them, a conjunction (`ELN`, the cholinergic antennal-lobe LNs), and `by_family`
applies rows by `SPECIFICITY`, superclass, nt, class, type, so a type row wins over its class's
whatever the table's order. `E_E`, `E_I`, `E_K`, `G_SYN`, `R_X_N`, `PRE_HALF`, `TAU_MOD` and
`V_GRADED` are module constants with their sources; `E_I` is the network default a family row
can replace, and `E_E` and `E_K` are per run in the kernels' `Consts` where `e_i` is per neuron. The stimulus is a raster drawn once by
`_raster` with the seed, duplicates dropped, so the same raster can be handed to Brian2 in the
test. A `Stimulus` rate is one number or one per ms from `t0_ms`, read by integer ms, with an
optional `scale` per neuron. `background` turns `SPONTANEOUS` into constant-rate stimuli and
cuts them out under any stimulus on the same cell, so a forced rate is the cell's rate.
Terminals, the spontaneous ones included, get refractory counter zero, as Shiu's PoissonInput
targets.

`Job.probe` names neurons whose voltage is recorded every step of the trial (`Spikes.v`, from
0 ms) with their `ge`, `gi`, `gs` and `gb` beside it (`Spikes.g`), so a voltage clamp is a
read at any hold, `lif.clamp_current`; the waveform benchmark probes the GF, the Kenyon
benchmark its KCs, `operating.epsc_train` and `kazama.resting` their PNs. The probe records the implemented trajectory. Its algebraic clamp read does not model
electrode feedback, space-clamp error, or voltage-dependent changes caused by a real clamp. This kernel is the
parity oracle; the GPU kernel below is what every benchmark runs on.

`Stimulus.conductance_ns` supplies light conductance at `E_E`, separate from the spike raster.
`lif.drive` stores only driven cells over time. Both kernels add that conductance during
integration, and a session slices it with its raster. APL releases through its graded
voltage-dependent factor and emits no light-forced spikes.

## The session's rule

`Session(c, p, seeds, rule)` carries a `plasticity.Rule`: bounded strength `w` per plastic
edge, compartment, and replicate, plus local traces. [Bounded rule](../../research/learning/bounded-rule.md)
records the equations, assumptions, and refit.
The anatomy's `weight` is never written. Per launch the session hands each replicate its
factor, `1 + sum_c share_c (w_c - 1)` in float32, as `Run.plastic = (edges, factor)`; both kernels multiply the
edge's float32 fast weight by it before the gain product (`lif.conductances`, `kernel.cu`'s
event build), so f64 parity holds. After the launch the session feeds the launch's spikes on
session time to `rule.observe(spikes, t1)`, which runs the rule's exact event loop and
advances every trace to `t1`, then `rule.apply()` composes the accumulated affine map on `w`.
Depression scales both map coefficients. A KC spike scales the existing map and adds the
bounded headroom contribution. Unlabelled strengths remain one. The event loop marks each
pair whose map moved (`Rule.touched`), `apply` composes and clips those pairs alone, which is
the dense composition bit for bit since an untouched map is the identity, and refreshes the
cached per-edge factor (`Rule.factors`) on their edges; `Rule.updates(b)` hands the kernel
the columns that changed since it last asked. A strength written directly is followed by
`Rule.refresh()`. A
launch boundary is invisible to the rule, so `launch_ms` sets only the resolution at which
efficacy changes reach the kernel. `snapshot` copies the rule with the backend state and
`restore` puts both back. A censored launch skips the rule, as the session is dead until a
restore. The restore tests in `tests/test_lif.py` and `tests/test_plasticity.py` compare every
field of the backend's `State` and of the rule's dataclass, so a field a snapshot misses fails
them instead of passing unnoticed.

The session prepares one GPU launch context per experience, the intrinsic table, the raster,
the drive and the efficacy resident, and launches its chunks as windows of it with the rule's
changed efficacies scattered in ([backends](backends.md)). The next experience prepares a
new one, including intervening family-rule changes. The context is not persistent state.

## Additional modeling assumptions

The PN threshold in `FAMILIES` is an assumed value at the spike-initiation zone, not a
recorded somatic threshold. `siz.py` applies it at the SIZ, unattenuated, with a declared band.
`TAU_S` applies the excitatory PN decay of 9.3 ms to inhibition too, an unvalidated transfer.
The initialized resource is a mean, but subsequent `x` and `x2` vary with actual spike
intervals. Conditional stochastic vesicle release is not implemented.
