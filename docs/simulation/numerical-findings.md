# Numerical implementation findings

Findings from recorded development and validation runs through 2026-09-20.
Historical parameter values and timings describe those runs. Current behavior is stated where
a prior implementation was corrected. Source-specific acquisition failures are observations
of the recorded environment, not permanent properties of external services.

- **The alpha-synapse coupling term is `g * (a - b) * tau_s / (tau_m - tau_s)`**, with `a` and `b`
  the per-step membrane and synaptic decay factors, so `g * (a - b) / 3` for 20 and 5 ms. A 4x
  error here looks like a plausible but saturated brain (15% active, MN9 at 230 Hz), not like a
  bug. The Brian2 equivalence test in `tests/test_lif.py` pins it.

- **`np.searchsorted` with 25M random queries takes 49 s, with sorted queries 1.6 s.** Sort the
  queries first. `np.unique` on 25M int64 takes 12 s where `np.sort` plus `np.diff` takes 0.4 s.

- **The numba integration pass barriers every 0.1 ms step, so 16 threads on 16 cores stall on
  any other load.** A browser using one core made the kernel 3-8x slower run to run. `lif.py`
  leaves two cores free: 0.38 s per simulated s against 0.59 with all 16 on the same load.

- **Python block-buffers stdout when redirected, optuna logs to stderr.** A `fit.py` log shows
  every trial and none of the report until exit. Run `python -u` when tailing a long run.

- **The CPU kernel is memory-bandwidth bound, not core bound.** One run on 2 threads takes
  1.05 s per simulated second alone and 2.97 s with six others beside it. Seven 2-thread workers
  give 1.3-1.6x over one 14-thread run, not the 3.3x a thread scan predicts. `benchmarks.md`.
  More CPU processes will not make a fit fast; the GPU port will.

- **Forced 100 Hz drive depletes a depressing sensory synapse to a few percent.** With
  `release` 0.5 and `tau_rec` 500 ms the sugar GRNs settle near `1 / (1 + release * f *
  tau_rec)` of their strength, about 4%, and the sugar subgraph makes 15 downstream spikes
  where it made 3,400 without depression. A parity test that pins its activity floor at the
  undepressed count fails for physics, not for a kernel bug; `tests/test_gpu.py` uses `release`
  0.1 with `tau_rec` 100 ms for the propagating case.

- **Brian2 refractory flags affect conditional writes.** A synaptic variable marked
  `(unless refractory)` can reject `on_pre` input while refractory. The current comparison
  resets voltage alone and lets conductances decay. Input-drop and input-accumulation rules
  are separate choices. The step recurrence and Brian2 tests constrain their timing.

- **`x[i, j, :, rois]` puts the ROI axis first.** Two scalar indices and an array index
  separated by a slice are advanced indices, and numpy moves their broadcast dimension to the
  front, so the "time course" came out with one entry per ROI and every last lobe read 0.
  Index the array axis alone, `x[..., rois][i, j]`.

- **The exact inverse of the alpha EPSP has a one-sample lag.** `epsp[0]` is 0, so the
  increment that reproduces `V[t]` sits at `t - 1`; a deconvolution aligned to `V` drops the
  first sample and misses the onset by the component's first value. `encoders.deconvolve`
  returns one sample before `V` starts and the stimulus starts one ms earlier.

- **Cropping must preserve anatomical denominators and intrinsic properties.**
  Earlier `subgraph` behavior recalculated `in_synapses` from retained edges and changed
  resistance. Derived graphs now retain the original anatomical counts and reference leak.
  Boundary drive and lost feedback still require an explicit experimental definition.

- **A per-presynaptic depression resource cannot carry two measured synapses of one cell.**
  Nagel and Wilson 2016's ORN to LN fit (0.25, 1,566 ms) and Nagel 2015's ORN to PN (0.22,
  893) are the same ORN onto two targets; only one can be pinned per cell. The LN row is
  recorded, not pinned.

- **Probe identities belong to their actual replicate.** Earlier Kenyon observations
  combined nonzero-seed probes with cells reconstructed from seed zero. Observation tables
  must carry the recorded cell indices rather than resample their selection.

- **A forced cell at a recorded 49 GOhm fires on its own inputs.** With the resistance rule at
  its 9a anchor, the ORN terminals forced at 10.7 Hz crossed threshold on cholinergic LN input
  and ran at 15.9 Hz. A forced cell is a terminal on both kernels and in the Brian2 oracle: its
  own inputs never fire it. Any new forcing goes through `_raster`'s stimulated mask.

- **`gb` decayed before the membrane update is one spike off Brian2.** Brian2's exponential
  Euler reads the block's slow conductance for the whole step; the decay applies after the
  update, like `ge` and `gi`, and the test caught a 2-against-1 spike count at one neuron.

- **Delay blocks run on kernel time, not trial time.** A slow or modulatory input lands at
  the end of the block that holds it, and the block boundaries count from the run's first
  step, baseline included, so a trial-relative step lands at `block_end(step)` in the tests.

- **A `by_family` default lands on every unmatched neuron.** `operating_point`'s no-threshold
  mask defaulted to 1.0 and moved every recorded threshold 20 mV above rest; one local run in
  `data/operating-9b-local-families.log`'s first version was made at that wrong point. A mask
  table defaults to 0.

- **A network EPSP probe can include resource history.** Earlier unitary network probes
  returned about half the closed-form rested response because the ORN release resource had
  already depleted. Match rested or conditioned history and preserve the same baseline raster
  when subtracting paired traces.

- **A censored trial read as a rate is a fictitious brain.** `operating.rates` counted every
  neuron at `CAP_HZ` when a trial censored and at 0 when the brain was silent, so the
  controller's alternation carried no per-neuron information in either state, and a distance
  clipped at its bound gives a zero step the tolerance would call converged. A censored trial
  is a flag: read the record up to the censor time or drop the iteration, and never declare
  convergence at a bound (`research/methods/history-map.md`).

- **A recorded rest is an output, not the leak.** `FAMILIES`' PN rest is Gouwens and Wilson's
  rest under ORN input, and the model adds that input again. Solve the leak so the network's
  rest under the spontaneous drive lands at the recording.

- **Family-rule precedence must not depend on dictionary insertion order.** Earlier
  superclass rows overwrote ORN spontaneous rates. `by_family` now applies rows by
  `SPECIFICITY`, from superclass through transmitter and class to type, including conjunctions.

- **A reset that keeps the conductance needs a refractory period that lets it decay.** With
  `ge` kept at the spike and Brian2's `(unless refractory)` still freezing `g` for the R - 1
  held steps, one strong impulse fires a chain cell every R steps for as long as the frozen
  conductance lasts, a burst the zeroed reset had hidden. A receptor decays whatever the cell
  does: both kernels and the oracle decay `g` through the refractory window, and
  `refractory_input` gates the input alone. `tests/test_lif.py`'s reference carries the reset.

- **The test's closed form must carry the previous event's residual conductance.** Two
  EPSPs 30 ms apart on a 5 ms synapse leave 0.25% of the first inside the second, which a
  reference started fresh at the second delivery reads as a 0.5% error in the release factor.
  Model every event of a trace in one reference call.

- **Brian2 marks a spiking neuron refractory in the thresholds slot, before the synapses run.**
  An input landing on the spike step is dropped under the gated write, which the zeroed reset
  hid: once `ge` survives the reset, both kernels must apply the reset before that step's
  delivery or the Brian2 count drifts by one spike in 20,000. `lif._kernel` and `kernel.cu`
  reset, then deliver.

- **A background cut that re-draws changes the raster; a paired probe then reads noise.** A
  `background` split into pieces around the windows a stimulus covers draws a binomial per
  piece, so the EPSP probe's paired runs (none, one spike, a train on the same ORN) share no
  background and the tenth over first reads 2 where depression says 0.3. `Stimulus.cut` masks
  the windows out of one draw, so a run with a stimulus keeps every background spike outside it.

- **A spike time is one product from its integer step.** `step * dt - baseline` and `(step -
  trial0) * dt` differ in the last bit, so a session that shifted a launch's `t_ms` by a
  float offset returned 1,893 spikes equal in count and unequal in time to the unsplit run.
  `lif.launch` and `session.run` both compute `(step - trial0) * dt` from the integer step.

- **Brian2's delayed `on_pre` reads the presynaptic variable at delivery, not at the spike.**
  A release resource on the sender would be read `delay` steps after it depleted, so the oracle
  cannot carry depression per neuron; the chain tests and the f64 GPU parity pin the resources
  and their steady start, and the oracle pins the step order with `x` at 1.

- **A launch is per graph object, so a graph built per job runs one launch per job.** The
  EPSP probe made a `replace(c, neurons=...)` per gain and seed, 216 graphs, and the lobe
  experiment that takes 75 s ran for an hour at 0% GPU. Build one probe graph per subgraph and
  hand it to every job; `parallel.run_many` groups by `id(j.c)`.

- **`reflexes.Path` is the reflex path, not `pathlib.Path`.** Importing pathlib's into
  reflexes.py shadowed the NamedTuple and every `PATHS` row broke; the file uses `os.path`.

- **An acute intervention must not solve a new intrinsic leak.** `depolarisation` reads
  spontaneous input and connectivity. Calling it on the ORN-silent probe changed DM6's leak
  from -72.72 to -44.8 mV. Derived graphs carry the reference graph and row mapping, and
  `reference_leak` caches each parameter and rule configuration there. A deliberate new
  reference preparation uses `reference=None` when replacing the graph.

- **Delay phase alone does not make a session continuous.** CPU launch-local pending arrays
  discarded slow and modulatory input. CUDA applied that input early at a partial launch
  end. Both states now retain `pending`, `pending_b`, and `pending_s` until a true block end.
  Snapshot tests must compare those arrays as well as voltage, spikes, and the delay ring.

- **Forcing a graded cell to spike bypasses its physiology.** APL light now enters as
  `Stimulus.conductance_ns` at `E_E`. The voltage drives graded release, with no spike reset.
  Inada does not measure the conversion from optical intensity to conductance. The nS axis
  is declared, and each drug response subtracts its own pre-light voltage.

- **A censored launch leaves a state that is not the state at that duration.** The kernel
  returns at the first step past the cap, so a launcher that advances the step count by the
  full duration hands the next experience a state short of its own clock. Both backends set
  `State.step` to -1 instead, both launchers refuse a negative step, and `session.Session`
  stops at the first censored launch and refuses `run` and `snapshot` until a `restore`. A
  GPU batch is one state object, so one censored replicate stops them all.

- **A forced spike on a cell's own crossing step was two events on the CPU.** `lif._kernel`
  appended the raster's forced spikes to the step's threshold crossings without a
  membership test, so a driven central cell reset twice, pushed two ring events, depleted
  twice, and recorded twice. `kernel.cu` tested `crossed || forced` and made one. With
  release 0.2 the CPU left the resource at 0.64 against CUDA's 0.8. The CPU now skips a
  forced cell that already crossed, and the f64 parity test covers the collision. The same
  test bounds the spiker scratch: `spk` holds `n` entries, and crossings plus distinct
  forced cells could exceed `n` before the membership test, which numba does not catch.

- **An unwritten probe sample must read as absent, not as the allocation's contents.** A
  censored run stops before its last step and never fills the rest of `v_out` and `g_out`.
  Allocated with `np.empty` and `torch.empty` those tails carry whatever the memory held,
  and a reader that integrates the window turns them into a number: a two-cell probe
  produced 623,691 pC in a column whose real values run 12 to 578. Both backends fill the
  probe buffers with nan, so an absent sample propagates as nan through any readout.

- **The soma side is not the dendrite side.** The MBON05 whose soma sits on the right
  receives no synapse from the right gamma Kenyon cells; the cell that receives all 16,448
  of them has its soma on the left. Selecting a target by `somaSide` picks the wrong cell.
  `conditioning.circuit` selects every output, control, and reinforcement cell by counting
  synapses with the pattern, which also drops one bilateral PAM07 that a soma-side count
  would keep.

- **A stimulus window outside the run draws nothing, and the reader must not depend on it.**
  `lif._raster` skips such a window, as `lif.drive` always has. A four-pulse train at 2 Hz
  from 200 ms outlasts a 1,400 ms read window, so a run sized to the window alone dropped
  the fourth pulse and the table read a silent cell rather than a missing stimulus.
  `conditioning.duration` sizes every run to the window or the train, whichever is later.

- **An efficacy applied after the float32 gain product breaks f64 parity.** Both kernels
  compute `float32(weight) * float32(gain * G_SYN)` and then the per-neuron factors in the
  state's precision. A factor multiplied into that product on the host reads the float64
  product, the kernel the float32 one, and they differ in the last bit. `lif.conductances`
  and `kernel.cu` multiply the float32 weight by the float32 efficacy first, one product with
  one rounding, and the parity test with a random efficacy on the sugar GRNs' edges is
  spike-identical. A host prediction of the scaled charge still differs by two float32
  roundings, about 2e-8 relative, which `tests/test_plasticity.py` tolerates.

- **A lazily advanced trace must be swept to the launch's end before it is read.** The rule
  advances each (KC, compartment) pair only when an event touches it, so an accumulator read
  at a launch boundary would miss the accrual since the pair's last event and the split would
  show in the efficacy. `Rule.observe` advances every pair to `t1` after the launch's events,
  and the split-at-a-spike test holds within 1e-12.

- **A rule built on a one-sided KC subset puts every DAN on that side and halves the dose.**
  `plasticity.compartments` sides a DAN by the majority soma side of its KC targets within the
  rule's KC set, and the uniform dose is one over the tiling cells on that side. A fit
  instrument that kept only the 38 cued right KCs made all 64 gamma-4 PAM cells right-sided,
  so the dose per spike was 1/64 instead of 1/31 and the fitted gains came out double. The
  network's Handler block, which reads the whole circuit, exposed it as twice the fitted log
  change at both pinned intervals. `learning.fit` now runs the full compartments and prints
  the dose one full pulse delivers, which must read 1.

- **A block that returns None is not a block that passed.** Step 2's `learning.main` folded each block
  with `is not False`, so only `handler_block`, which returns its bounds, can fail the verdict.
  The arms, reversal, mismatch, Hige and alpha2sc blocks return None and `HIGE_BOUNDS` is never
  read. The Hige backward bound missed at sixfold under a log that ends "the bounds hold" with
  exit code 0. Every block returns its bounds, and a declared bound is read where it is declared.

  Step 3 returns named bounds from every block and fails on any missed or missing row.
  Raw cue-window spikes guard silence. Baseline subtraction can hide tonic spikes.
  A flat relaxation trace has no identifiable tau and cannot pass the background gate.

- **The rule's factor reaches the kernel one launch late.** `session.run` hands each launch the
  factor from the last `apply` and applies the launch's spikes afterward, so a change induced
  inside a launch is expressed from the next one, up to 50 ms late under the pairing launches.
  Reads two trials later cannot see it. An endogenous DAN spike inside the launch can.

- **A shared graph's anatomy is not its resolved cell rules.** The CPU pool has no neuron
  table. Resolve `lif.rules` in the parent and share one numeric table per graph and parameter
  set with the workers. Otherwise family constants, reference leaks, and probes disappear
  on the fallback backend. Classify each routed weight by its own sign: a zero fast weight
  cannot identify a slow-only inhibitory edge when applying `inh_ratio`.

- **A bounded update cannot sum drives across reordered events.** Compose depression and
  headroom potentiation as affine maps in event order. The independent SciPy integration,
  spike-split test, and exact saturation checks cover `Rule.w`.
  [Bounded rule](../../research/learning/bounded-rule.md) records the equations.
- **Observation and dose coverage change the reachable response.** Independent contacts
  leave undosed contacts at one. Handler's dendritic ROI therefore requires a different fit
  from whole-cell charge. CRE contains additional gamma4/gamma5 contacts. The remaining
  zero-dose gamma2 strengths retain their initial values and make the resting mean depend
  on the start. The S4 run also exposed a dense probability allocation before the sparse draw.
  Counts, fits, and the bit-identical memory fix live in [bounded rule](../../research/learning/bounded-rule.md).
- **A cue-only read under tonic dopamine is a write, and its charge depends on launch
  resolution.** Under `TONIC` every KC spike of the cue reads a steady IP3 and potentiates, so
  the pre trials' gamma4 strength sits at 3.0 to 3.4 against the 2.24 rest, a pairing's
  depression is gone by the next read, and at 2 ms launches a read's charge doubles against
  the unsplit head because the potentiation expresses inside the cue. Interference reads run
  on the silent background until [tonic writing](../../research/learning/tonic-writing.md)'s
  step separates the tonic and phasic dopamine.
- **A nonlinear dopamine trace is exact at any node; the drives are its quadrature.** Under
  saturable clearance D has the implicit solution `(d0 - D) + km ln(d0 / D) = vmax dt`, which
  bracketed Newton solves to 1e-15 with no overflow, and the cascade, the coincidence integral
  and cAMP are linear functionals of the read `a(D(s))`. `plasticity._transduced` integrates
  them by Gauss-Legendre on sub-intervals of half the shortest constant, every constant
  including `tau_a`, with five nodes on a full sub-interval, three under half and two under a
  sixteenth, and flushes a trace under 1e-10. A fixed 1 ms sub-step, the first draft, costs
  36 evaluations per tonic event and 25,000 per intertrial interval on every dosed pair; the
  quadrature costs two to five, and a spent trace returns to the closed forms. The SciPy
  oracle, the split test and 750 two-millisecond splits hold at 1e-9 on this path, 1e-12 on
  the linear one.
- **The rule's replicates are independent; run them in parallel.** The sweep to every
  launch's end touches all 18,000 pairs, and a probed head at 2 ms launches sweeps 1,500
  times, so the rule had overtaken the LIF: 0.06 s per replicate-second against 0.047.
  `Rule.observe` concatenates the replicates' records and `_observe_all` runs them under
  `prange`; the one-KC screen fell from 66 to 20 s with its table unchanged to four decimals.
- **A candidate screen declared as overrides on the live `RULE` moves with it.** Once
  `RULE` became candidate b, the "step 3 rule" and "burst" rows silently inherited its
  clearance and read as b. `learning.STEP3` is the declared base every candidate starts from.
- **A one-step forced window off the step grid rounds to zero or two steps.** `_raster`
  takes `round(t0 / dt)` and `round(t1 / dt)` separately, so a window `[t, t + dt)` at a half
  step, such as the Handler burst's 6.25 ms spacing, spans two steps at one offset and none
  at the next: the raster held eight single spikes and four pairs per pulse, the kernel
  recorded 12 of 16, and the network's pinned Handler reads sat 40% above the rule-alone fit
  (`data/learning-step4-attempt1.log`). `learning.stimuli` snaps every burst spike to the
  grid, the grid test pins it, and every block's pairings must deliver `PULSE_SPIKES` per
  cell per pulse within `DELIVERED`.
- **The rule's cost should scale with events, as the fly's does, not with launches.** A
  pair without an event in a launch needs no advance: its stamp holds, and `_advance`
  composes the whole accrual exactly at its next event or sweep, so the state after any
  sweep equals the eagerly swept one (the lazy-sweep test, 1e-12 on the closed forms).
  `Rule.observe(sweep=False)` skips the sweep, `SWEEP_MS` bounds how stale an event-less
  pair's factor can be at the kernel, 50 ms, and a run's last launch always sweeps. Under
  tonic activity every dosed pair sees a dose within about 36 ms anyway, so the bound is
  rarely reached. `session.run` passes the flag; the tests and the instruments keep the
  eager default.
- **A stored replay's remainders are sums, never differences.** `learning.replayed` scales
  each read's headroom term by the reads after it; the remainder as the pair's total minus
  its running sum cancels catastrophically, and at the floor solve's `eta_e` of 1e6 an
  error of 1e-14 in the exponent leaves a saturated strength 1e-8 under `w_max` where the
  event loop reaches it exactly. The reads after each one are the group's reverse running
  sum shifted by one, so the last is zero by construction; the closed form then holds at
  1e-9 across kinetics and gains (`tests/test_learning.py`).
- **A spontaneous KC spike inside a pairing's dopamine transient rewrites the pairing.** The
  rule reads it as a backward pairing: on one background draw in six the forward pairing
  under clearance reads 0.77 where the others read 0.53, and 1.26 against 0.49 under the
  cooperative read. A one-cell instrument must average many draws, and a resting point with a
  323 min tau must be run to convergence, not fit over 30 min from three starts.
- **A swept pair whose map did not move is not a touched pair.** `_advance` marked every pair
  it decayed, so each 50 ms sweep handed `Rule.apply` all 16,317 pairs of every replicate and
  a `np.unique` over their edges became the largest host cost of a 2 ms launch. A pair with no
  dopamine has `exp(-eta_a acc)` exactly 1 and takes no read, so its affine map is exactly the
  identity and composing it is a no-op: the mark now happens where alpha or beta actually
  moves, and `apply` reads a compact list of those pairs instead of scanning `(B, N, C)`. The
  strengths, the factors and the report's hashes are unchanged; the dense-composition test
  states the contract, that every pair whose map moved is touched.
- **A window's trial start is clipped into the window, and a check of it must clip too.**
  `gpu.launch` returns `t_ms` against `clip(trial0 - a, 0, b - a)`, so a launch lying wholly
  inside the baseline carries its own width, not the trial's distance, and `session.run`
  composes the same clip back out. `tests/test_gpu.py`'s windowed-context check reconstructed
  that start without the upper clip and was red on `master` by exactly `chunk - trial0` steps,
  3,863 here, unnoticed because milestone 1's GPU guards had not been run on the card. A guard
  that reconstructs a backend's convention has to reconstruct all of it.
- **Batching a runner's branches is free only where their timelines already agree.** A
  batch's rows share one length, so six Handler intervals batched have to take the longest
  lead and the longest head, and every run then carries a probe trace as long as the longest:
  38 s sequential became 57 batched. Two intervals whose shapes already agree went from 36 to
  30 with the block's printed output byte-identical. `learning.branches` batches on that test
  and leaves the rest sequential, so no branch's history is padded and nothing is re-pinned.
- **The rule in the kernel keeps the host rule's forms and its lazy sweep.** `learn2fly/core/cuda/rule.cuh`
  is `plasticity._advance` and `_transduced` term for term in f64, so the two differ only by
  their libm's ulps: on the same experience at one block's `launch_ms` the records are
  identical, the strengths agree to 6e-13 and the float32 efficacies bit for bit. Two things
  the device does differently are exact rather than approximate. Its sweep advances only pairs
  with live dopamine, because a pair with none accrues no coincidence and so cannot move its
  map, and its composition runs a whole KC row when any of that row's compartments moved,
  because an unmoved pair holds alpha 1 and beta 0. Both follow from the lazy-sweep property
  already recorded here.
- **An event stamped as a window origin plus a step product rounds twice.** The device rule
  took the launch window's session time as one double and added `step * dt` to it, where the
  host stamps `(step - trial0) * dt + t_ms` from the integer step, so the two paths' event
  times differed in the last bit and the KC trace stamps by 2.3e-13 on a 2 s head. `RuleIn`
  carries the session time and the integer trial step and forms the same product and sum, and
  the stamps are bit-identical; the 3.3e-13 left on a strength is libm's and the sweep grid's.
- **The rule's `prange` was as wide as the batch, not as wide as the machine.** `_observe_all`
  ranged over the replicates, so six of fourteen numba threads worked and the rule's wall was
  flat from one replicate to twelve. A pair's state is its own and a KC's trace belongs to its
  row, so a replicate's rows split across threads without changing any pair's arithmetic.
  `plasticity.partitions` picks the block count whose job count divides evenly over the
  threads, because `prange` schedules statically and a count off a multiple leaves one thread
  running a second block alone: at six replicates seven blocks beat three by 1.4x. Six
  replicates cost 156 ms where they cost 300 and one costs 29 where it cost 296, and every
  record, voltage and strength is bit-identical.

- **A host launch longer than the delay block delivers its first steps with the launch's
  starting efficacy.** The kernel scatters a spike's plastic edges with the efficacy the rule
  composed at the spike's block end. A host launch of at most one block, 18 steps, delivers every
  spike through the ring at the next launch's start, after `Session.run` has observed the
  spike's own launch and scattered the update, the same schedule. A longer host launch delivers
  the spikes of its first steps inside itself, with the efficacy scattered at its start, one
  launch staler. On step 20's live loop, where MBON05 feeds the KCs that feed it, host launches
  of 1.0, 1.7 and 1.8 ms agree with the kernel on MBON05's pairing charge to 1e-6, on its spike
  count exactly and on the cued strength to 1e-9, while 1.9 ms moves the charge 0.55%, 2 ms
  0.23%, 3 ms 1.0%, 3.6 ms 0.75%, 5.4 ms 0.54% and 10 ms 1.6%, each flipping one to six of 73
  spikes, the strength within 4e-4 (`data/feedback-14r-periods.log`). With no rule every launch
  length reproduces one launch spike for spike. `learning.FINE_MS` is therefore the delay block,
  and `benchmark.LAUNCH` and `teaching.LAUNCH_ARMS` read every arm against the host at one block
  under one bound, `teaching.CONVERGE`; the 2 ms arm every earlier record called its reference
  carried the stale schedule, and no recorded loop claim rested on MBON05's own read
  ([feedback](../../research/learning/feedback.md)).
