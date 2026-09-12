# Plan: GPU batched kernel with state carry-over (to-do step 4)

Research behind this: `benchmarks.md` (the CPU ceiling: memory-bandwidth bound at 0.4 s wall per
simulated second aggregate, 15-20 min per 300-trial fit per wiring), `architecture.md` "Kernel"
(the step order and refractory semantics the port must keep), `research/missing-mechanisms.md`
(the per-neuron rules step 5 adds, which the layout must leave room for).

## Goal

One CUDA kernel that runs N independent brains, each with its own `Params`, stimuli and
duration, over one graph in one launch, spike-identical to `lif.run` in a parity mode, with a
state that a later call resumes from, so that a 300-trial fit per wiring takes minutes and the
body exchange of step 8 can step the brain a few ms at a time.

## Decisions

- **Custom CUDA C++ built by `torch.utils.cpp_extension` with nvcc 12.8 and the installed MSVC
  14.44.** Measured on this box: pure torch elementwise over (165k, 64) costs 0.5 ms per step and
  a `nonzero` sync 1.7 ms, so a torch-op kernel is bounded near the CPU pool. numba-cuda, cupy
  and triton have no proven Python 3.14 plus Windows plus Blackwell path; Rust has no CUDA
  story. CUDA Toolkit 12.8 is installed for this (matches torch cu128, compiles sm_120).
- **One persistent cooperative kernel per batch: the whole step loop runs on device with a grid
  sync per step, and the host syncs once at the end.** 70,000 steps times a launch per step is
  seconds of overhead; a per-step host sync is 1.7 ms.
- **Layout (n, B), brain index contiguous.** Threads map to consecutive brains of one neuron,
  so the integration pass and the delivery scatter coalesce. State is float32 `v`, `g` and
  int16 `ref`. A float64 template instantiation exists for parity only.
- **The graph is uploaded once per array identity and shared across runs; weights are never
  copied per run.** Delivery multiplies by a per-run excitatory or inhibitory scale, so `gain`,
  `inh_ratio` and `w_syn` cost nothing. A `silenced` or `rewired` graph shares the arrays it kept.
- **Integration over an active set, with a dense pass as the reference.** A neuron enters a
  run's active list when delivery first touches it and leaves when `|v - v_rest|` and `g` are
  both under `eps`; the list is compacted every 100 steps. Untouched neurons never cost a byte.
  Parity mode runs `eps = 0`, so skipping is exact; production `eps` is 1e-6 mV, five orders
  under the 7 mV threshold margin. The dense pass ships first, is kept as a run option, and is
  the oracle for the active pass.
- **Per-run forced-spike raster as a CSR over steps, uploaded with the batch.** Same raster
  `_raster` draws for the CPU kernel, so the two kernels see identical stimuli.
- **Per-run outputs: (step, neuron) int32 records into a fixed region, a delay ring of spiker
  lists, and an overflow flag.** A run past its spike cap or ring cap raises `OverflowError` for
  that run alone; the batch completes. Matches `lif.run` and lets `fit.py` catch it.
- **State carry-over is the kernel's signature, not a later addition.** `run_many` takes and
  returns a `State` (`v`, `g`, `ref`, ring, active lists, step) per batch; a chained call
  continues the step count and the ring. The step-5 chaining gate lives in this plan.
- **`parallel.run_many` is the one entry point and picks the backend: GPU when available,
  else the process pool.** `lif.run` stays the CPU oracle; nothing else calls a backend directly.
- **`fit.py` asks optuna for `WIDTH` candidates at a time and tells them together, TPE with
  `constant_liar`.** The objective for a batch of candidates is one `measure_many` call, 7 runs
  per candidate in one launch. Budget stays a trial count, `WIDTH` a divisor of it.
- **Batches are padded to the longest run.** A run that ends keeps its state and skips work; a
  2 s quiet trial beside 1 s trials wastes nothing under the active set.
- **Room for step 5 without a rewrite:** delivery reads a per-neuron postsynaptic scale array
  (size scaling) and a per-run presynaptic release state updated lazily at spike time
  (depression). Both are declared in the layout now and set to identity.

## Shape

```
gpu.py           run_many(c, jobs, state=None, *, precision="f32", dense=False)
                   -> tuple[list[Spikes], State]        # builds the batch, launches, unpacks
                 State(v, g, ref, ring, ring_n, active, active_n, step)   # device tensors
                 _graph(c) -> device ptr/post/weight, cached by array identity, LRU
                 _batch(jobs) -> per-run constants, rasters, scales, caps
gpu/kernel.cu    template<typename T> __global__ void step_loop(...)   # cooperative launch
                   per step: integrate (active or dense) -> forced spikes -> deliver from the
                   ring slot -> reset, refractory, ring push, record
gpu/binding.cpp  torch extension: launch_cooperative(...), device checks, arch sm_120
parallel.py      run_many(jobs) -> list[Spikes]        # dispatch: gpu when available, else pool
reflexes.py      measure_many(c, params, seed) -> list[dict]; measure = measure_many([p])[0]
fit.py           WIDTH; objective over a batch via study.ask() x WIDTH, study.tell() each
tests/test_gpu.py  parity, chaining, overflow, per-run params, active vs dense, on both rules
benchmarks.md    step and batch costs, fit per wiring, held-out per seed
```

## Success criteria

- `python -m pytest tests` builds the extension on first import (nvcc 12.8, MSVC 14.44, sm_120)
  and passes. CLAUDE.md "Environment" names the toolkit path and the build command.
- Parity, float64 mode, `eps` 0, dense and active: spike-identical to `lif.run` on the 5,000
  neuron sugar subgraph for both refractory rules and the per-ms rate stimulus, and on the full
  graph for the seven gate trials at `PARAMS`, stimulus seed 0, as arrays of steps and neurons.
- Parity, float32 mode: the gate's check outcomes at `PARAMS` are identical to the CPU kernel on
  seeds 0-2, and every gate trial's spike count is within 1% of the CPU count.
- Per-run parameters bind: a batch mixing `PARAMS`, the mixed null's fit and the within-type
  null's fit gives each run the spikes its own sequential `lif.run` gives.
- Chaining: one 1,000 ms run equals ten chained 100 ms runs through `State`, spike for spike,
  on the full graph at `PARAMS`.
- Overflow: a batch holding one saturated run (gain 0.97, `inh_ratio` 0.27) raises
  `OverflowError` for that run and returns the others intact.
- Speed, measured at `PARAMS` on the full graph and pinned in `benchmarks.md` with the command:
  dense pass at most 0.3 ms per step for 64 runs; active pass at least 5x the dense pass on the
  seven gate trials; `measure_many` for 64 candidates at least 20x faster per candidate than the
  CPU pool's 3.4 s; a 300-trial `fit.py` per wiring under 5 min end to end; `heldout.score` per
  seed under 10 s. Exact numbers are pinned after measurement, with margin.
- `python reflexes.py` and `python fit.py` run through `parallel.run_many` unchanged in their
  printed tables, on the GPU when present. `python fit.py` exits 0 at the pinned `PARAMS`.
- `architecture.md` describes the kernel's device loop, the active set and the dispatch;
  `TRAPS.md` gains the toolchain findings.

## Banned shortcuts

- No parity criterion is met by loosening its tolerance, dropping the float64 mode, or
  shrinking the parity trial set. A parity failure is a kernel bug until proven a float32 event.
- No speed criterion is met with a per-step host sync, a per-run weight copy, or by measuring at
  rest activity; every benchmark runs the gate's stimuli at `PARAMS`.
- No fit speed is bought with fewer trials, a smaller `SPACE` or a shorter objective; the
  300-trial budget and the seven trials per candidate are the step-3 protocol.
- `lif.run` is not modified to match the GPU kernel; the GPU matches it.

## Not yet specified

The step-5 rules' kernel code (postsynaptic scale and lazy depression are declared, not fitted).
An event-driven exact scheme for very low activity. Multiple graphs in one batch. Multi-GPU.
