# GPU implementation findings

Findings from recorded development and validation runs through 2026-09-18.
Historical parameter values and timings describe those runs. Current behavior is stated where
a prior implementation was corrected. Source-specific acquisition failures are observations
of the recorded environment, not permanent properties of external services.

- **nvcc cannot compile `torch/extension.h` under MSVC 14.44.** `compiled_autograd.h` fails with
  "'std': ambiguous symbol", and `ATen/cuda/CUDAContext.h` pulls in `cusparse.h`, which the
  compiler-only toolkit install lacks. The kernel `.cu` sees no torch header at all
  (`learn2fly/core/cuda/batch.h` is raw pointers); `learn2fly/core/cuda/binding.cpp` does the tensor plumbing and takes the
  stream from `c10/cuda/CUDAStream.h`.

- **An active set does not pay on this graph.** 94% of neurons receive an input within one
  second of the gate's stimuli at `PARAMS`, and the union over a batch is larger, so skipping
  quiet neurons cut nothing. The win is temporal: `delay` steps per block with one pass over
  the state, since every input inside the block is already in the ring.

- **A generation tag needs more than 8 bits.** The event-list head packed the block number in
  the top byte of an int32; at block 127 the sign bit flipped and every list read as stale, so
  all inputs vanished after 229 ms and the sugar trial gave 411 spikes instead of 23,345. The
  head is 64 bits now, generation in the high word.

- **Float64 on a consumer GPU is compute-bound, not bandwidth-bound.** The RTX 5080 runs fp64
  at 1/64 rate; the f64 kernel is 2.9x slower than f32 on the same batch. f64 is the parity
  mode, f32 production; float32 spike trains diverge chaotically after a few hundred ms (a
  2 s near-bistable trial gave 66k against 52k spikes) while the gate's check outcomes hold.

- **A full-mask `__ballot_sync` after a divergent read hangs the GPU.** The event build read
  each run's overflow flag per thread; when another block flipped it mid-item, half a warp
  skipped the run and the other half waited in the ballot forever, at 100% GPU with no output.
  Any flag another block can write is read once per block into shared memory behind a
  `__syncthreads`, and every kernel run in this repo goes through a foreground command with a
  timeout or a `faulthandler.dump_traceback_later`, never an open-ended background wait.

- **A shared event pool lets one saturated run poison a batch.** With one pool, a random start
  candidate that ignites fills it in the first block and every run in the batch is flagged. The
  pool is sliced per run (`EV_CAP / B`), so an overflow is that run's alone; `fit.WIDTH` is 32
  so a slice holds about 100 spikers per step, above a 2.6 Hz ignited network.

- **Static `__shared__` stops at 48 KB, and 512 runs of per-run doubles fill it fast.** The
  kernel's `Shared<double>` held 7 doubles, a float and 3 ints per run, 37 KB; three more
  doubles would have made 51 KB and a compile error. Only constants every step reads live
  there; `v_reset`, `release` and `modulatory` are read from global `p.consts[b]` at spike
  time, which is rare.

- **A width-32 fit batch could not score the step-1 model at gain 0.8.** The bitter trials
  make 250,000 spikes, 900 spikers per 1.8 ms block, 450,000 synaptic events, and the event
  pool at 2^26 gave each of 224 runs 300,000, so every candidate near Shiu's constants was a
  failed trial at step 6 and the fit converged elsewhere. `gpu.EV_CAP` is 2^28. Before a fit,
  run `reflexes.measure_many` on `fit.WIDTH` copies of the candidate the gate is green at and
  read the overflow count; a FAIL state in `data/fit.db` carries no message.

- **`gpu.RECORD_BUDGET` splits evenly over a launch, so a launch of 512 gives each run 250k
  records.** A central-complex train that ignites the brain makes 520k spikes in one run and
  the whole launch reports it as overflow. `propagation.py` sends `BATCH` 64 jobs per
  `parallel.run_many` call, which gives each run the 2M `CAP_OUT`. Size the launch by the
  worst run, not the mean.

- **A cut fitted between f32 GPU spike counts drifts in the fourth decimal run to run.**
  `propagation.THRESHOLD` is a midpoint between two pairs' predicted responses; a pin check
  at `rtol` 1e-6 fails on the rerun. The check uses 1e-2.

- **Forced spikes count against the record cap.** 4,107 photoreceptors at a 100 Hz peak over a
  14 s flicker are 2.9M forced spikes, over `gpu.CAP_OUT`, before any network spike. Size a
  forced population's rate by its cell count and duration; `polarity.PEAK_HZ` is 20.

- **A heldout launch of 119 runs bursts past its event slice under a depressing candidate.**
  The grooming assay drives the JO neurons at 150 Hz and one run under the Nagel depression
  values reported 84,705 spikes over the slice at `EV_CAP / 119`; in launches of four every
  job completes. `heldout.BATCH` is 32.

- **`torch.utils.cpp_extension.load` reads the kernel sources at first use, not at import.**
  A background `propagation.py` that imported the committed `gpu.py` compiled the working
  tree's `kernel.cu` fifteen seconds later, after the stash pop, and failed on the consts
  layout. A long run on a different kernel state goes in its own `git worktree` with its own
  `TORCH_EXTENSIONS_DIR`; the working tree is not frozen by a running process.

- **Twenty candidates per fit batch cost five minutes under the baseline.** 224 runs at 14 s
  simulated each per seed; 600 trials on three wirings is six hours. A fit under this class
  runs 200 trials and `--real-only` unless the null verdicts are the question.

- **A fit run that stops before a batch reports leaves its asked trials RUNNING in `fit.db`
  forever.** The resumed study counts them toward `--trials` and never re-asks them. The
  step-8 "real conductance" study holds 107 complete, 61 failed and 32 running of 200. Read
  the state counts from the study before quoting a budget.

- **`gpu.run_many` sorts its jobs by length; the state rows are in sorted order.** Building the
  state before the sort permuted every result silently once the jobs were re-sorted inside
  `run_many`. `new_state` takes the order and the results go back through `state.order`.

- **The GPU record cap per run is `RECORD_BUDGET` over the launch's runs.** A launch of 168
  runs gives each 762k records; an ignited antennal lobe fires that within its baseline, so
  every run came back censored by the budget, not by the model. Before reading `censored` as
  ignition, check the launch size; `parallel.run_many(jobs, batch)` launches fewer at a time.

- **Baseline duration depends on the modeled slow states.** Earlier runs used 4.5 to
  4.7 s because five recovery time constants were included. Current resources start at their
  mean steady levels and the baseline follows the slowest postsynaptic constant, at least
  1 s. This initialization does not prove stationarity of future plasticity or molecular states.

- **The GPU rule table is keyed by the `Params` fields `lif.rules` reads, and a new rule
  widens that set.** The leak from `depolarisation` reads `gain`, `inh_ratio` and `tau_s`;
  two jobs at different gains shared one table column and a PN fired four steps early on the
  GPU. `gpu._rule_key` lists every field `rules` touches; a per-neuron rule that reads a new
  `Params` field adds it there, or the f64 parity test on mixed batches is the only thing
  that will tell.

- **A GPU launch continuing a state must keep the CPU kernel's block phase.** Delay blocks,
  graded pushes and the slow landings run on kernel time, so a launch that starts off a block
  boundary begins with a partial block (`Batch.step0`); `tests/test_gpu.py` splits an
  experience at 6,137 steps for that reason.

- **Windows compiler environment keys are case-insensitive.** `vcvars64` can emit `Path`
  rather than `PATH`. Compare imported keys through `upper()` or the CUDA extension build
  loses `cl.exe` even though MSVC is installed.

- **The GPU `Consts` struct is packed by hand.** Dropping a field moves the format string in
  `gpu._consts` and the tuple index in `lif._kernel` together; the numba typing error names
  the `consts[k]` line, the CUDA side fails the `consts layout mismatch` check. With `e_i`
  moved out of `Consts` into neuron-table field 17, `consts_bytes` reads 64 at f64 and 44 at
  f32, and `ext().blocks()` stays at 252 for both precisions: the extra table read cost no
  registers.

- **Occupancy, not `grid.sync`, sets this kernel's ceiling.** Capping the cooperative grid at
  84, 168 and 252 blocks gave 4.01, 2.83 and 2.47 s on one 25 s circuit launch, so more blocks
  was strictly better and the two grid syncs per block were never the ceiling. Then eight more
  live registers in phase I moved ptxas from 80 to 138 and the resolved grid from 252 blocks to
  84, which cost 2.3x and hid what the change had bought. `step_loop` carries
  `__launch_bounds__(BLOCK, PER_SM)`, and `gpu.ext().blocks(f64)` prints the grid a build
  resolves to: read it after any kernel edit, before reading a wall.

- **Nsight ships separately from the compiler-only CUDA toolkit.** Neither `ncu` nor `nsys` is
  installed here, so the phase split is measured by differencing real launches instead:
  `gpu_probe.floors` runs a graph of isolated cells, whose lanes pay the integrate pass and
  nothing else, and two such cells give the per-block floor of the loop and the two syncs.

- **Two graded cells were 94% of the event pool's traffic.** APL pushes its 5,784 edges every
  1.8 ms block whatever the network does: 72.4 M of the learning circuit's 76.9 M events over
  25 s at six replicates, against 4.6 M spike-driven. Phase E fanned each sender out on one
  warp. Its targets gather one drive each now (`gpu.graded_gather`) and the fan-out never
  enters the pool. Count a graded sender's out-degree times the blocks before believing an
  event budget: the spike record does not show it.

- **The inert-lane skip pays nothing on the graph the learning report runs.** A zero-rate,
  unprobed, non-graded terminal is 0 of the learning circuit's 16,157 cells, whose 226
  terminals all carry a spontaneous rate, and 11,838 of the whole brain's 165,122 (7.2%). The
  row was designed against an estimate of 11,652 on the circuit and is not implemented.

- **A batch narrower than a warp wasted 26 of its 32 lanes.** The state is `(neuron, run)` and
  a warp owned one neuron, so six replicates put six lanes to work and each load covered 24
  bytes of a 128-byte sector. A warp owns `32 / B` whole neurons now: phase I alone, measured
  on isolated cells, went from 74.3 to 17.8 us per block at 16,157 cells, bit-identically,
  because only the thread mapping changed.

- **Most lane-blocks carry no event at all, and the per-step accumulators are local memory.**
  `acc_e[KMAX]` and `acc_i[KMAX]` are indexed at run time, so they never reach registers;
  clearing 64 of them per lane per block cost more than the events they held. About 0.35
  events land per lane-block on the circuit under tonic drive, so a lane with an empty list
  now neither clears the accumulators nor reads them, which is exact: it is adding zeros.

- **A rule phase inside the launch is latency-bound, not throughput-bound.** One f64 thread
  per touched (pair, run) is the right shape for the arithmetic and the wrong one for the
  arrival rate: the learning circuit carries about 0.35 KC spikes and DAN doses per 1.8 ms
  block over six replicates, so a phase that runs 555 times a second spends its time on the
  walk and on warp divergence, not on the rule. In the kernel the tonic workload costs 0.217 s
  per simulated second against the host rule's 0.074, while a probed head cut into 2 ms
  launches costs 0.58 s against 4.17. `session.Session.run` hands the rule to the kernel
  exactly where it would otherwise have chunked the launch for it. Count the events per block
  before moving a loop into a cooperative kernel.

- **A dose lands on one compartment, not on the row.** The device rule advanced all nine
  compartments at every event step, which is exact, since a pair advanced early reaches the
  same state at its next event, and nine times the work. A KC spike does read all nine; a DAN
  dose reads one. The first shape cost 0.261 s per simulated second where the second costs
  0.217, and the report told the difference before any profiler did.

- **A dead run's `fired` goes stale.** Phase I skips a run once its overflow flag is set and
  so stops writing the block's spike words, and the rule phase would have replayed the last
  written block's KC spikes and doses at every block after. The rule phase skips a flagged run
  as phase I does; the run's record is censored either way.

- **`gpu.available()` stats the toolkit, and `parallel.launch` asks it every launch.** The
  `nvcc.exe` existence check was 54 us of a 2 ms launch's 0.8 ms of host time. The answer
  cannot change inside a process and is cached.

- **A lane of the rule phase's warp owns one run, so a batch wider than 32 runs lost the rest.**
  `rule_block` tiled `32 / live` whole KC rows across a warp and gave each lane one run, which
  covers every run only while `live` is at most 32. Above that the lane index was the run index,
  so runs 32 and up were never advanced: their pairs took no write at all and their edges kept
  the efficacy they entered the launch with, with no censoring and no warning. The phase now
  walks the runs in groups of 32, and `tests/test_rule_device.py` runs its session parity at 33
  seeds as well as 2, which is what would have caught it. A report is affected when three
  things hold together: its branches times its seeds passes 32, it launches in chunks, and its
  rule watches no observable, since `Session.run` keeps a watched rule on the host. That is
  `retention.py`'s seventeen-branch stream alone. The six-interval blocks of `learning.py` fork
  36 runs and were checked: they watch cAMP and ER, so they ran on the host throughout and
  reproduce bit for bit against the fix.
- **f32 float event sums let a spike flip between processes.** Phase E pushes a block's events
  onto per-cell lists through atomics, and phase I summed each list in its order. Two float
  terms commute, so the order shows only where a lane sums three or more events in one step,
  as an MBON under a cue does. Identical code in two processes gave read columns that differed
  by about 2e-7. One stream slice in four runs flipped a spike (`data/gpu-hashes-a2-auto.json`
  against `-fx.json`). A short test does not reproduce it. The f32 kernel now sums events as
  int64 at 2^-40 nS (`batch.h` `Sum`). Two processes then agree to the last bit on every read
  (`data/gpu-hashes-fx2.log`), and the first slices kept the float kernel's spike records.
- **The kernel's rule costs more than the host's while each pair integrates its own dopamine.**
  M0's saturable clearance solves a Newton step at every quadrature node. The 50 ms sweep ran
  that step for every dosed pair of every run, which is 8,313 pairs on 19A's stream circuit.
  With the rule in the kernel for every launch, the M0 slice took 60.0 s against 31.9 s with
  coarse launches on the host. Those pairs fall into 17 groups by column and dose list, and a
  group's pairs share D, G and IP3 exactly. `phase.cuh` steps each group once per event, and a
  pair that waited on its group closes in a few multiplies.
- **A 64-bit reduction is fast only while its targets fit in L2.** `bench.cu` measures 6.4e10
  reductions per second spread over 8 MB, 4.0e10 over 32 MB and 2.4e9 to 2.9e9 past the card's
  64 MB L2 (`gpu_probe --rows`). A scatter into a whole-brain inbox of 95 MB would run near the
  slow figure, so part B sizes its inbox by active lanes and keeps a block's touched lines small.
- **A cache keyed on the graph alone serves an earlier `ROUTES`' weights.** `lif.routed` hands a
  graph new arrays when `ROUTES` changes. Part B's first pushed-edge CSR was cached per graph, so
  after a test ran the full graph under another route table, the f64 split-session parity test
  drew 6,635 extra spikes, in suite order only. `gpu.pushed`, the graded gather and the plastic
  maps now key on the routed fast array's identity, with a finalizer on that array.

- **The edge partition also depends on `GRADED`.** A cached partition can omit a newly spiking
  sender or give a newly graded sender row -1. Both CSR caches and the plastic maps include
  the ordered graded table in their keys. Modulatory slow routes are rejected because the CPU
  oracle drops them while the GPU would deliver them.
- **Per-compartment constants invalidate the device view.** Retrieval is enabled if any
  column has positive `rho`. Checking the base vector alone skips latent initialization and
  produces NaN strengths. Replacing the column table clears the cached view and its grouping
  choice. A rule with no doses uses the empty group representation.
- **Zero write gains do not disable retrieval.** A trained M2 rule can still pull its strength
  toward a different latent. The frozen shortcut checks initialized latents in retrieving
  columns. Fresh twins without a latent gap retain the shortcut.
- **A coarse launch's rule belongs in one pass after the launch, not in a phase per block.**
  The phase per block is latency-bound (above), and the host rule cost 2.6 s per 30 s of tonic
  stream at twelve brains. The bulk pass runs the network frozen and replays the record: one
  thread per (group, run) through its doses and member spikes, one per (KC row, run) through its
  own spikes and its groups' doses, the intervals split where the host splits them. It costs
  1.15 s on the same stream and cut the M0 slice from 28.6 s to 19.1 s. It is latency-bound in
  turn: one transduced interval is about 100 us of a lone thread on this card, so a chain of
  3,325 group events is a third of a second. Count the longest serial chain, not the work.
- **A group record and an epoch entry do not share a layout.** The record lays out anchor,
  epoch, C; the entry anchor, C. The first multi-epoch closure aliased the record as an entry
  and read its epoch number as C, which the sweep-off run isolated at once because it takes no
  epochs. A read of a record's fields is by its own enum, never by another's offset.
- **Ignoring NaNs can turn missing reads into a passing comparison.** `gpu_probe.agree` rejects
  mismatched missing values. Post-fixed-point reads and probe sums require zero tolerance by
  default. `--read-tol` is an explicit allowance for historical float-sum references.
- **Every thread reading one run's flag word serializes a block on one L2 line.** Part B's first
  scan read `overflow[b]` per lane, so at one brain 2,688 warps a block hit one line: 4.5 us
  per block on a two-cell graph. One thread per run reads it and publishes it through shared
  memory, the mask loads already in flight (the ballot rule above, for throughput as well).
- **A per-block chunk counter cannot balance activity.** The scan runs at about 1 us a pass
  against 4 to 5 us for a lane pass, so every chunk is handed out before any CTA finishes its
  first pass, the regional imbalance stays, and the barrier wait cost 5 to 17 us a block. The
  block's active lanes gather on one global list behind an extra 0.6 us barrier, and every CTA
  integrates an equal slice.
- **A block is a chain of dependent memory round trips, about 0.7 us each on this card.** The
  scan, the list, the state, the graded gather, the queue and the edges, then two barriers: a
  sparse block costs 20 to 28 us whatever its activity, and the plan's cost model, which put
  the latency floor at 1.3 us, was off fourfold for one brain. Each phase issues its loads
  together, a spike carries its edge range onto the queue, the forced raster comes bucketed by
  block from the host, and the next block's constants load before the barrier.
- **Spills go to L2 when shared memory squeezes L1.** At 1,024 threads a CTA the lanes had 64
  registers and spilled 100 to 300 B each; the 70 KB shared allocation rounds the carve-out to
  100 KB and leaves 28 KB of L1, so each spilled reload in the step loop was an L2 round trip
  and a lone lane's 18 steps took 7 us. At 512 threads and 128 registers the lanes spill
  nothing and the lone lane's block is 3 us.
- **A branch-free step halves the chain.** Five reconvergence points a step serialized the
  division, the exponential and the state selects; a select for the refractory hold and
  predicated input adds let them overlap: a lone lane's 18 steps went from 5.7 to 2.9 us.
- **Unrolling the 18-step loop in full thrashes the instruction cache.** Eighteen copies of a
  100-instruction step per lane kind took a 512-lane pass from 3.6 to 9.3 us. The loop stays
  rolled and reads each step's inbox entry one step ahead.
- **A phase clock that read-modify-writes global memory per phase times its own round trips.**
  Six a block put CTA 0 4 us behind the grid; the sums accumulate in registers and land once.
  A `%globaltimer` read without a "memory" clobber moves across barriers, so the totals held
  and the attribution did not.
- **The pinned slices, a two-seed smoke and a fifteen-workload matrix all missed a batch of
  300.** The 19A arm's naive readout cohort forks 25 odours over 12 individuals, wider than any
  pinned workload, and its reads diverged there while everything narrower was byte-identical.
  Two faults, found by bisecting the width on both kernels: the scatter's pair prefix gave a
  thread the queue entries `t` and `t + 512`, so once a CTA queued more than 512 spikes in a
  block (a cue burst at 192 runs) the offsets were not monotone in entry order, the bisection
  mapped pairs to the wrong spikes, and the queue's order made it nondeterministic; and the
  graded drives loaded one per thread stopped at the CTA's 512 threads, so past 256 runs a
  second graded sender's targets gathered a stale drive, deterministically. A thread owns two
  consecutive entries now and the drives' tail loads in a loop; `tests/test_gpu.py` runs 300
  runs under two graded senders and 700 cells forced at once at 100 runs, and each fault made it
  fail before the fix. A width-dependent path needs a width past the CTA's threads in the
  matrix; the cheapest bisection of a nondeterministic divergence is the width itself, then
  single-block launches, which were deterministic and so pointed at the in-launch scatter.
- **L2 allocates by 128 B line, so a dense per-lane inbox's footprint is its entries, not its
  events.** A sugar block at eight brains lands 343k events on 107k lanes but at 304k distinct
  (lane, step, route) entries, each in its own line of a 288 B span, some 200,000 lines a parity;
  the lanes then read their entries from DRAM, 805 us a block. A lane's line of six CAS-claimed
  keys and their sums holds 89% of touched lanes under sugar, and the rest spill to the dense
  entry; the block fell to 273 us. Count distinct lines, not bytes or events, against the L2.
- **A small hot array read by every thread queues on the L2 slices that hold it.** The scan
  read each lane's bitmap word, 1.3 million loads of a 20 KB array a block, and took 36 us at
  eight brains against 19 without it; one load per warp, shuffled to the lanes, costs 6 us.
- **A rare path's address computed every step is paid every step.** The spill's dense entry
  address in the fetch took the issue-bound 96-brain circuit from 1,606x to 1,315x; behind a
  warp-uniform `__any_sync` branch it costs the common path one ballot.
- **The spill's dense entry is indexed 2 k + s and its mask bit s KBITS + k.** The first spill
  path set the mask at bit 2 k + s and cleared the entry at the bit's index; the sugar subgraph's
  f64 parity lost a spike at once, and `tests/test_gpu.py` forces forty keys onto one cell.
- **A `__noinline__` lane can read its arguments from the caller's spill slots.** ptxas allocates
  across the call, so when `step_loop` spills a loop variable it passes to the lane, the lane
  loads it from the caller's frame, which lives in L2 at 512 threads: "0 bytes spill stores,
  28 bytes spill loads" in a lane with no frame of its own. Isolated in a wrapper kernel the
  inbox's table and flags had taken the PLAIN lane from 72 to 80 registers and the FULL lane to
  the 128 cap. What paid: the dense-spill flag encoded in the slot table (six slots, 6 for the
  spill, 7 for none) so no predicate crosses the step loop, since past seven live predicates each
  costs a register; the block's first step handed to the lanes through shared memory instead of
  an argument; the release factors read from the family row at the spike and the slow sums left
  in their pending words through the steps; the nine 64-bit phase counters moved from registers,
  where every thread held them through the lanes, to shared memory; and `deliver` in its own
  frame, since four inlined copies of the claim loop sat in `step_loop`. Measure a lane's
  registers with a wrapper kernel that calls it alone, and read ptxas for the lane and its
  caller together.
