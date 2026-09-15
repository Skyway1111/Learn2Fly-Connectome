# GPU implementation findings

Findings from recorded development and validation runs through 2026-09-14.
Historical parameter values and timings describe those runs. Current behavior is stated where
a prior implementation was corrected. Source-specific acquisition failures are observations
of the recorded environment, not permanent properties of external services.

- **nvcc cannot compile `torch/extension.h` under MSVC 14.44.** `compiled_autograd.h` fails with
  "'std': ambiguous symbol", and `ATen/cuda/CUDAContext.h` pulls in `cusparse.h`, which the
  compiler-only toolkit install lacks. The kernel `.cu` sees no torch header at all
  (`gpu/batch.h` is raw pointers); `gpu/binding.cpp` does the tensor plumbing and takes the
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
  the `consts[k]` line, the CUDA side fails the `consts layout mismatch` check.
