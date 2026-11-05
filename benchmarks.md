# Benchmarks

Timings and parity results belong to the named historical model and workload. The session
and kernel semantics they ran under are in the
[simulation reference](docs/simulation/state-and-integration.md).
Documentation changes do not constitute new performance measurements.

Step 24, 2026-11-05. One `joint` read (joint-6, 2 seeds, py-spy over 200 s, `spy-joint6.txt`)
spends 77 s in the GPU kernel and the rest on the host in series: 50 s sorting each run's spike
records (`np.lexsort` in `gpu.launch`), 122 thread-s drawing Poisson input (`np.unique` in
`lif._sparse` and `_raster`), 17 s fitting the readout by finite differences, about 10 s in reads.
The records now sort on the device as one (step, neuron) key: a 6-run, 1.5 s batch on 30,000
cells at about 9M spikes a run falls from 22.5 to 10.1 s with identical spikes and dtypes.
`tests/test_gpu.py`, `test_gpu_probe.py` and `test_lif.py` pass, 70 in 541 s.

Step 24, 2026-11-03. `matched.simulate`, Shiu's model in PyTorch at 32 trials a launch, runs
Supp Table 3 on v630 (3,180 trial-seconds a frequency) in 797 s with the eager step. With the
compiled step it runs his protocol on MaleCNS (3,480 trial-seconds) in 934 s, and the contract's
six seeds (445 trial-seconds) in 74 s. An arm in `lif`'s kernel scores three held-out seeds in 72
to 388 s, the current-limit arms in f64. These are campaign budgets beside another session's jobs,
not controlled measurements. Logs: `data/matched-24/`.
`solver` reads a model's every fast constraint (the gate's eight trials, 105 held-out calls, the
recorded rests) on three seeds in 13 to 19 s, forking one settled baseline per seed. The contract
read the held-out set alone in 72 to 388 s. A process loads the graph once, in about 20 s.

Step 14R, 2026-09-20. `feedback --blocks forks` runs ten configurations of five forks, two
reads, two states and the light range, 24 reads of six individuals each with 66 teacher DAN
cells probed over a 4,040 ms head, at 128 to 142 s per configuration on the kernel, 1,337 s
for the block; the same configuration on the host at one delay block takes 1,656 s, 13 times
the kernel's 129 s, and reproduces it to the printed digit. The launch block with its four arms
on both routes takes 650 s, the codes 40 s of it. Peak job counter 7.55 GiB for the forks and
6.56 for the launches. Logs:
`data/feedback-14r.log`, `data/feedback-14r-launch.log`. A host launch of one delay block is the
kernel's schedule; a longer one is not (`docs/simulation/numerical-findings.md`).

Step 20 GPU instruments, 2026-09-19. Four KC arms over 96 odours and two trials take
1,014.61 s for 32 passes. Their held-out banks take 114.09 s and Inada assays 154.12 s.
The eligibility verification takes 38.14 s for one pass across four frozen arms, 105.45 s
for the banks, and 146.66 s for Inada. Logs: `data/setpoint-20-converged.log` and
`data/setpoint-20-eligible.log`. These are campaign budgets, not controlled speedup claims.

On the saved step-20 reference stream, 1,000 bootstrap draws take 2.429 s with MultiIndex
columns and 1.230 s with flat tuple keys, 1.975x faster in one process. All 19 summaries
match exactly. The full 10,000-draw check takes 9.832 s and matches every saved value and
interval exactly. Evidence: `data/operating-20-summary-parity.log` and
`data/operating-20-summary-full-parity.log`.

Dense input draws use 32 MiB slabs and at most two workers, preserving the NumPy random
stream exactly. Six 120 s draws for 800 cells, one at 1,000 Hz and the others at 4.6 Hz,
complete in 12.241 s with a Windows peak job counter of 0.751 GiB under a 2 GiB limit. The old dense
temporary alone was 7.68 GB per draw. Evidence: `data/operating-20-raster-memory.log`.
`tests/test_lif.py` proves bounded draws and exact parity for constant and varying rates.
`tests/test_limited.py` proves the Windows cap includes descendants and reserve preflight
blocks a job. `data/operating-20-vram-cap.log` verifies allocator rejection above its limit.

`gpu.bucketed` uses sparse GPU time lookup and sorting. For six two-minute inputs with
5,756,784 events, it takes 4.617 ms versus 224.681 ms for host sorting, with exact output
parity. Two small inputs take 0.767 versus 0.227 ms, and a 24-run short window takes
1.713 versus 0.292 ms. Only two offsets per run return to the host.
Evidence: `data/operating-20-buckets-final.log`, its saved script, and the bounded-download test.
The teaching census masks neuron types before indexing edges, avoiding a 3.05 GiB string
array. Its 16 tests pass under the job limit in `data/tests-operating-20-census.log`.

The rule normalizer shares the existing constants allocation. A separate pointer enlarged
`RuleIn` and caused 8-byte f64 record spills despite leaving that function unchanged.
Packing the scalar restores the zero-spill gate and CPU/device parity, 36 tests in 173.26 s.
Evidence: `data/operating-20-register-isolation.log` and `data/tests-operating-20-registers-fixed.log`.
Simultaneous illumination of 340 DAN cells also exposed a redundant 934 MiB host batch.
`gpu.prepare` now assembles light conductances in VRAM and preserves CPU/device parity.
The interrupted final-modulation assay completes in 22.65 s under the 8 GiB job cap.
Evidence: `data/tests-operating-20-light-memory-green.log`, `data/baseline-20-final-continued.log`.
Learning scratch caches also initialize on the GPU. Probe forks budget 256 MiB of actual copied
rule arrays, in addition to the inbox's device limit. The real probe test preserves every
individual read exactly across batch widths. Batch-wide diagnostics retain their global
strength extrema. Evidence: `data/tests-operating-20-probe-memory-parity.log`.
The byte account includes scratch arrays and leaves invariant maps shared. Its tests cover
both rule families in `data/tests-operating-20-fork-bytes-green.log`.
Session windows share zero-origin CSR pointers. `gpu._rasters` packs each run directly in
VRAM and the context retains only parameters and probe metadata. Uploaded host inputs are
released before launch. Sparse event lookup avoids a full-grid prefix sum. Five resource
and split-session parity tests pass in 26.01 s, `data/tests-operating-20-lifetime-green.log`.
Bulk replay processes independent individuals in turn, bounding repeated event arrays.
Ten coarse-host parity and frozen-control tests pass in 65.35 s,
`data/tests-operating-20-replay-memory.log`.
The 24-individual reference-style ten-minute rest completes in 97.250 s, with 22,289,486
recorded spikes, 3.588 GiB peak GPU allocation, and a 7.796 GiB Windows peak job counter.
Evidence: `data/operating-20-rest-memory-setpoint-v4.log`. Its non-aversive preflight includes
a wider discarded probe before the rest, reproducing allocator pressure from the stream.
Online GPU windows are bounded to 10 s and aligned to delay blocks. Internal windows do
not add a rule sweep. Ten parity and frozen-control cases pass with the window reduced to
17.3 ms in the host-parity cases, `data/tests-operating-20-window-green.log`, 52.14 s.
Releasing a cached 512 MiB GPU allocation lowers private commit from 1.713 to 1.400 GiB
on this workstation. Both preparation paths release idle GPU cache before estimated host
pointer and light arrays exceed 256 MiB. Evidence: `data/operating-20-cache-release.log`
and `data/tests-operating-20-input-budget-green.log`.
The corrected ten-second modulation assay completes in 34.69 s at 6.795 GiB peak job counter,
`data/baseline-20-modulation-10s.log`. Online launch revalidation takes 466.64 s and retains
the calibrated light strengths, `data/baseline-20-online-launch-modulation.log`.
Finished GPU contexts are released before host output assembly. Multi-window output consumes
one individual's pieces at a time, and a single window needs no concatenation. Eight CPU/GPU
session tests pass in 30.84 s, `data/tests-operating-20-output-lifetime-green.log`.
Independent GPU jobs also release uploaded host inputs. Three lifetime, light-buffer, and
f64 CPU parity checks pass in 23.42 s, `data/tests-operating-20-batch-lifetime-green.log`.
The native 24-individual ten-minute rest, with online feedback, returns 141,110,064 spikes
in 306.111 s. Peak GPU allocation is 3.257 GiB and the Windows peak job counter is 7.442 GiB
under the 8 GiB cap. Evidence: `data/operating-20-rest-memory-result-v3.log`.
The complete native naive cohort, 25 odours at 12 individuals, exposes a separate trace peak.
Budgeting the fork, before/after rule snapshots, and trace buffers brings all 1,200 uncensored
read rows under the cap at 6.482 GiB, 111.992 s, `data/operating-20-probe-memory.log`.
The batching regression preserves every individual read exactly. Per-run widening also removes
the redundant full-batch float64 trace copy while retaining float64 outputs; float32 exactness,
float64 CPU parity and batching parity pass, `data/tests-operating-20-probe-download-green.log`.
The middle clamp/light streams take 535.421/508.504 s; the native streams with continuous
feedback take 1,621.533/1,595.126 s, all at twelve individuals and their twins. Both native
arms finish at 7.087 GiB peak job counter under the 8 GiB cap. Evidence:
`data/baseline-20-stream-complete.log`, `data/baseline-20-stream-native.log`, and per-arm budgets.
The same-state appetitive acquisition control takes 152.743 s at 6.481 GiB peak job counter;
its rewarded prefix matches the original stream exactly. The four-condition whole-brain
embedding screen takes 34.176 s at 5.124 GiB. Logs: `data/operating-20-acquisition.log`
and `data/operating-20-embedding.log`.
Constructing and measuring one rewired graph at a time, releasing each graph and idle GPU
cache, completes the six-seed reflex gate and both nulls in 117 s at 6.776 GiB. Biological
misses remain. Evidence: `data/reflexes-20.log`, `data/operating-20-null-construction-green.log`.
The 2 GiB GPU inbox budget leaves room for graph, state, and output under the job cap;
float32 batch-width parity passes in `data/tests-operating-20-inbox-budget.log`.
Held-out silencing releases each graph before the next condition. Waveform and propagation
retain reduced outputs rather than all raw runs. Actual-function weak-reference controls
pass in `data/operating-20-heldout-lifetime-green.log` and `data/operating-20-reduction-green.log`.
The drug stress test exposed a 1.024 GB host slab padded to the busiest trial's spike count.
Per-run downloads eliminate that padding. Censoring, float32 exactness, and four bulk-rule
parity cases pass in 40.13 s at 5.259 GiB, `data/tests-operating-20-record-download-green.log`.
An isolated eight-trial drug batch passed at 7.341 GiB, but the combined scorecard still
exceeded its cap. Propagation now reduces at most four trials and releases idle GPU cache.
Eight saturated E-PG drug trials, after a full-width assay with its graph retained, complete
in 110.431 s at 6.751 GiB, `data/operating-20-drug-memory.log`.
The combined scorecard simulates only the seven types contributing its thirteen recorded
drug pairs. The reference completes in 299 s at 7.021 GiB, `data/physiology-20.log`.
The 13A scorecard takes 310 s at 7.340 GiB. The native scorecard, including its additional
six-seed held-out evaluation, takes 1,292.46 s at 7.650 GiB. The standalone six-seed held-out
run takes 150.50 s including startup, at 6.603 GiB. Logs: `data/physiology-20-candidate.log`,
`data/baseline-20-scorecard.log`, and `data/heldout-20.log`. These distinct workloads are not speedups.
Step 23's scorecard runs every contract row in one process: the reference in 930 s at
7.363 GiB, its stream 541 s of that, and the native candidate in 2,758 s at 7.878 GiB, its
stream 1,589 s (`data/scorecard-23-*.log`). Its six-seed held-out and stream are additions, not
regressions. The native stream exceeded the 8 GiB job until the whole brain was released before
it. Another session's four 8 GiB Lean REPLs exhausted system commit during two earlier attempts,
a refusal outside the job cap.
Reference teaching launch validation takes 32 s at 4.219 GiB: 10 ms and device hold,
while 50 ms misses dose and spike bounds, `data/teaching-20-launch.log`.
The complete 476-test suite passes in 649.79 s at 7.001 GiB, with 28 Brian2 dependency
deprecations, `data/tests-operating-20-complete.log`. The earlier aggregate attempt exhausted
commit after GPU tests; its first failing CPU test passes alone at 3.159 GiB. Test-module
teardown now collects released objects and returns unused CUDA allocations. No assertion changed.
The frozen conditioning gate completes in 34 s at 5.909 GiB: its pins match, paired and
unpaired reads agree, and no trial censors, `data/conditioning-20.log`.
A one-brain 600 s learned-rest control takes 509.113 s at 2 ms host updates, 171.221 s at
10 ms, 47.397 s online on device, and 30.522 s with coarse replay. These update schedules
produce distinct trajectories, so their timing ratios are not equivalence speedups.
Evidence: `data/operating-20-rest-feedback.log`, peak job counter 6.882 GiB.

Machine: 16 cores, 32 GB RAM, Python 3.14, numba 0.64. Full traced MaleCNS graph, 165,122 neurons,
25,563,197 edges, dt 0.1 ms.

| what | wall s per simulated s | activity | command |
|---|---|---|---|
| `lif.run`, sugar 100 Hz trial, gain 0.49 | 0.38-0.40 | 0.2% of neurons spike | `python -m learn2fly.validation.reflexes` before the pool, row "sugar trial wall s per simulated s" |
| `lif.run`, sugar trial at `PARAMS`, one process, 14 / 8 / 4 / 2 / 1 threads | 0.50 / 0.63 / 0.68 / 1.05 / 3.17 | 1.7% | thread scan, 2026-09-12; delivery is serial and the integration pass barriers every step |
| `parallel.run_many`, 7 identical sugar trials at `PARAMS`, 7 workers x 2 threads / 4 x 3 / 2 x 7 / 1 x 14 | 0.42 / 0.51 / 0.50 / 0.55 aggregate | 1.7% | pool scan, 2026-09-12; seven concurrent 2-thread runs each take 2.8x longer than one alone: memory bandwidth on the delivery pass is the CPU ceiling |
| `reflexes.measure`, 7 trials, 7.15 s simulated, pooled | 0.48 (3.4 s) against 0.58 (4.1 s) sequential | 1.7-4% | `python -m learn2fly.validation.reflexes`, row "measure wall s per simulated s, pooled" |
| `heldout.score`, 117 runs, 73 s simulated, pooled | 37-38 s against 55-61 s sequential | | `python -m learn2fly.validation.heldout --seeds 2` |

GPU, `learn2fly/core/cuda/kernel.cu` on the RTX 5080, 2026-09-12, the seven gate trials at `PARAMS`, 7.15 s
simulated per candidate. Command: `python -m pytest tests/test_gpu.py` for parity, the probe in
`tests/test_gpu.py`'s trials via `gpu.run_many` for the times.

| what | wall | against | notes |
|---|---|---|---|
| one candidate, 7 trials, f32 | 0.79 s | 3.4 s CPU pool, 5.0 s sequential | fixed per-block costs dominate at width 7 |
| one candidate, f64 (parity mode) | 3.5 s | | fp64 is 1/64 rate on a consumer GPU |
| 32 or 64 candidates, f32 | 0.16 s per candidate | 3.4 s CPU pool: 22x | 448 runs in one launch, 10 s |
| 32 or 64 candidates, f64 | 0.45 s per candidate | | 2.9x f32 |
| `heldout.score`, 117 runs, one seed | 4 s | 38 s pool | `python -m learn2fly.validation.fit`, "held-out wall" |
| `python -m learn2fly.validation.reflexes`, real + 2 nulls, 3 seeds | 56 s | 70 s pool, 95 s before it | load 16 s and null builds 7 s are most of it |
| `python -m learn2fly.validation.fit`, validation only, 3 wirings | 60 s | 5 min pool, 8 min before it | |
| `fit.fit`, 300 TPE trials on the real wiring, 32 candidates per batch | 68 s | 1,685 s CPU pool | reached objective 0 at trial 275; `python -c "import fit; ..."` on a scratch `fit.DB` |

A full step-3 `python -m learn2fly.validation.fit` from empty studies was three such fits plus validation, about 5 min.

Step 5, 2026-09-12, the same kernel with the depression resource `x` and the ring factor in the
state and one scale column per candidate. Command: `python -u fit.py > data/fit-step5.log`,
"trials ran in" lines; `python -m learn2fly.validation.reflexes`, last line and the "measure wall" rows.

| what | wall | notes |
|---|---|---|
| `measure_many`, 32 candidates x 3 seeds, f32 | 0.15 s per candidate per seed | 600 trials x 3 seeds in 269 s; the state grew by one (n, B) array and the ring by one factor per slot, within noise of step 4's 0.16 s |
| `fit.fit`, 600 trials, seed-averaged over 3 seeds | 269 s real, 302 s mixed null, 298 s within-type null | the null walls include two probes run beside them |
| `python -m learn2fly.validation.reflexes`, real + 2 nulls, 6 seeds | 76 s | load 12 s, 12 null builds 41 s, 18 `measure` calls 0.07 s per simulated s each |
| `heldout.score`, 117 runs, one seed | 4 s | unchanged |
| `python -m learn2fly.validation.fit`, validation only, 3 wirings x 6 seeds plus the ablation | 109 s | 60 s at step 3 for 3 seeds; a fresh 600-trial fit adds about 5 min per wiring |
| `fit.fit`, 600 trials on the signed graph (step 6), per wiring | 269 s real, 279 s mixed null, 263 s within-type null | `data/fit-step6.log`; the sign fix changes no cost |
| `python -m learn2fly.validation.reflexes --gain G`, real + 2 nulls, 6 seeds, the encoder's 1,276 ms loom trial | 79-92 s for G 0.7-1.0 | `data/reflexes-encoder-gain*.log`; 7.78 s simulated per candidate; the bitter trials at 250k spikes are the cost, and they need `gpu.EV_CAP` 2^28 at width 32 |

Per-step design before blocking, at 63 runs: integration 0.28 ms per step at about 740 GB/s,
bandwidth-bound; the reset and forced loops 0.27 ms because every thread looped over every
run; three grid syncs 0.016 ms. Blocking `delay` steps per pass and one block per (run, step)
pair for the event build is what moved a candidate from 0.43 s to 0.16 s.

| `connectome.load()` | 16 s once | | `python -m learn2fly.validation.reflexes`, first line |
| `connectome.rewired(seed)`, full graph | 3.2 s per seed, 3.9 s with `within=type` | | `python -m learn2fly.validation.reflexes`, null provenance lines |
| Whole gate, 3 seeds, real + 2 nulls, 21 s simulated per wiring | 74 s at gain 0.49 | | `python -m learn2fly.validation.reflexes`, last line |
| `fit.py`, 300 TPE trials on one wiring, 7.15 s simulated per trial | 1,685 s real, 1,539 s mixed null, 2,080 s within-type null | 5-20 s per trial; a saturated candidate hits `SPIKE_CAP` in about 60 s | `python -m learn2fly.validation.fit`, "trials ran in" lines, 2026-09-12 |
| `heldout.score`, 114 conditions, one seed, 73 s simulated | 55-61 s | | `python -m learn2fly.validation.fit`, "held-out wall" lines |

Measured 2026-09-12 with a browser holding one core; the kernel runs on 14 of the 16 cores
(`lif.py`), which is what makes it robust to that. With all 16 threads on the same load the
sugar trial took 0.59-8.1 s per simulated second and the gate 122-206 s.

The CPU kernel is the disposable probe's 2.5 s per simulated second at 8% active, made
parallel over 256 neuron chunks. Its ceiling is about 0.4 s wall per simulated second aggregate
at 2-4% activity, however the cores are split: the delivery pass streams 8 bytes per edge of
every spiker and seven concurrent runs saturate memory bandwidth. It stays as the parity oracle;
`parallel.run_many` sends every run to the GPU when one is present.

Step 8, 2026-09-13, the conductance kernel with the baseline: every run carries 1,000 ms of
spontaneous drive before its trial, so the gate's seven trials are 14.15 s simulated per
candidate. Command: the timing probe in the session log (`gpu.run_many` on
`reflexes.trials` at gain 0.02), `python -m learn2fly.validation.reflexes --no-null`.

| what | wall | notes |
|---|---|---|
| one candidate, 7 trials with the baseline, f32 | 4.8 s | 0.34 s per simulated s against 0.11 for the current-based kernel at step 5: an exp per neuron per step and two conductance accumulators |
| the same before the sparse raster | 54 s | `_raster` drew a uniform per cell per step, 577M for the spontaneous drive; a constant-rate stimulus now draws counts then distinct steps |
| `fit.fit`, 32 candidates x 3 seeds | about 5 min | 3 launches of 224 runs, 3,136 simulated s each; 600 trials would be 2 h per wiring, so step 8's fit runs 200 |
| `python -m learn2fly.validation.reflexes --no-null`, 6 seeds | 54 s before the sparse raster | load 16 s |

Step 9, 2026-09-13, the kernel with the slow state `gb`, the two route weights per edge and
the baseline rule: every run carries five times its slowest time constant of spontaneous
drive before its trial, 4,721 ms at `PARAMS` (its `tau_rec` 944 ms) and 4,465 ms at the class
defaults (the ORN depression's 893 ms), against 1,000 ms at step 8. Commands:
`python -m learn2fly.validation.reflexes` (`data/reflexes-9c.log`), `python -m pytest tests/test_gpu.py`,
`python -m learn2fly.olfaction.operating --grid --seeds 6 --eta 0.1`.

| what | wall | notes |
|---|---|---|
| one candidate, 7 trials with the 4.7 s baseline, f32 | 0.77 to 0.87 s per simulated s | measured with a second GPU process running; the step-8 figure was 0.34 at a 1 s baseline and a near-silent brain, this brain rests at 0.19 Hz with the antennal lobe's LNs at 52 Hz |
| `python -m learn2fly.validation.reflexes`, 6 seeds with both nulls | 200 s | load 16 s; the nulls rebuilt per seed |
| `tests/test_gpu.py`, 9 tests | 602 s | 300 s before the baseline rule; the full-graph parity runs carry the longer baseline |
| one controller iteration, 24 full-graph runs of 5.2 to 5.7 s | 60 to 110 s | the mixture over six seeds; a grid gain cycles in 9 to 19 iterations, the six-gain pass 1,975 s |
| the antennal-lobe experiment, three mechanisms, six gains, three seeds, with the Bhandawat prediction | 564 s | 3,783 cells; the transform one glomerulus per launch so each run keeps the full record cap |

Step 9 reopened, 2026-09-14, the kernel with the reset that keeps the conductances, the
terminal mask, the leak rule and the masked background draw; the sensory afferents are
terminals, so a gate trial at the class defaults rests near 0.003 Hz. Commands:
`python -m pytest tests` (`data/tests-9e.log`), `python data/run_9e.py 3`
(`data/operating-9e.log`), `python data/run_9f.py 6` (`data/operating-9f.log`),
`python -m learn2fly.build.build_routes` (`data/build-routes.log`).

| what | wall | notes |
|---|---|---|
| one candidate, 7 trials with the 4.5 s baseline, f32, the brain at rest | 0.71 to 0.78 s per simulated s | the gate at 1/2 of the physiological gain, six seeds, real and both nulls; a quiet brain against step 9's 0.77 to 0.87 with the LNs at 52 Hz |
| `python -m learn2fly.validation.reflexes`, 6 seeds with both nulls | 180 s | load 16 s |
| `python -m pytest tests`, 52 tests | 660 s | the Brian2 oracle and the f64 parity runs are most of it |
| the lobe alone, three mechanisms, six gains, three seeds | 128 to 143 s | 3,783 cells; the transform adds 90 s per mechanism and gain |
| the static read, eight gains, three seeds | 160 s | the censored trials at the physiological gain run to their cap |
| `python -m learn2fly.build.build_routes` | about 4 min | streams the 942 MB Matrix Market matrix in 5M-row chunks, CPU only |

15a phase A, 2026-09-14, the kernel with the second release resource `x2`, the slow excitatory
state `gs`, the resources started at their steady state and the state carried between
launches: the baseline is five times the slowest postsynaptic constant, 1,000 ms at the class
defaults against 4,465 ms before, and the gate at the frozen gain is unchanged within its seed
spread (`data/reflexes-15a-A-gain0.0565.log` against `data/operating-9f.log`). Commands:
`python -m learn2fly.validation.reflexes --gain 0.0565 --no-null --seeds 6`, `python -m pytest tests`
(`data/tests-15a-gpu.log` for the GPU file).

| what | wall | notes |
|---|---|---|
| one candidate, 7 trials with the 1 s baseline, f32, the brain at rest | 0.40 s per simulated s | 0.71 to 0.78 before phase A: the same brain, 3.5 s less baseline per trial and two more state arrays |
| `python -m learn2fly.validation.reflexes --no-null`, 6 seeds | 39 s | load 12 s; 180 s with both nulls before |
| `python -m pytest tests/test_gpu.py`, 11 tests | 489 s | the f64 parity runs with both slow routes and the session split |
| the CPU files, 46 tests with the Brian2 oracle | 39 s | 660 s for the whole suite before: the oracle's run is 1.3 s simulated instead of 4.8 |
| `python -m learn2fly.validation.physiology` at the frozen model, 6 seeds | 375 s | about an hour before phase A (`data/physiology-15a-B.log`) |
| `python -m learn2fly.validation.reflexes`, 6 seeds with both nulls | 140 s | 180 s before |
| `python -m learn2fly.mushroom_body.kenyon` | about 4 min | the 27 probed runs in one launch |

15a and 10a, 2026-09-14, the model with the two-component ORN synapse at its own gain and the
gate with the odour trial (`data/reflexes-15a-C.log`, `data/operating-15a-*.log`,
`data/kenyon-10a-*.log`).

| what | wall | notes |
|---|---|---|
| `python -m learn2fly.validation.reflexes`, 8 trials, 6 seeds, both nulls | 153 s | 0.43 s per simulated s per candidate |
| `python -m learn2fly.olfaction.operating --static --seeds 3` | 97 s | eight gains, no trial censored |
| `python -m learn2fly.olfaction.operating --seeds 3`, four mechanisms over six gains with Kazama's 4.5 s probe | 75 s | one probe graph per subgraph; a graph per job ran an hour (TRAPS.md) |
| `python -m learn2fly.olfaction.operating --transform fast --transform all --fraction 0.5 --seeds 3` | 98 s | |
| `python -m learn2fly.mushroom_body.kenyon --circuit --odours` | 33 s | 16,157 cells, 300 one-KC runs and 5 odours in three launches |
| `python -m learn2fly.mushroom_body.kenyon --compartments --odours` | 35 s | 16 APL nodes |
| `python -m learn2fly.build.build_mb_synapses` | 32 s | streams the 2.97 GB feather in 1,893 batches |

Step 1 instruments, 2026-09-14. Both kernels carry three pending arrays and accept continuous
light conductance. Logs carry model identities. CUDA cache: `data/torch_extensions`.

| What | Wall | Evidence |
|---|---|---|
| Complete suite, 70 tests | 579 s | `data/tests-step1.log`; CPU, f64, f32, Brian2, sessions, CPU pool; 28 Brian2 deprecation warnings |
| `python -m learn2fly.olfaction.operating --seeds 3` | 91 s | `data/operating-step1.log`; 86 s inside main, 24 lobe configurations, paired DM6 voltage and isolated VM2 current |
| `python -m learn2fly.mushroom_body.kenyon --apl-only`, 1 s light | 31 s | `data/kenyon-step1-full.log`; six graded-light conditions |
| Same, `--circuit` | 25 s | `data/kenyon-step1-circuit.log` |
| Same, `--compartments` | 26 s | `data/kenyon-step1-compartments.log` |
| `python -m learn2fly.validation.reflexes`, six seeds and both nulls | 152 s | `data/reflexes-step1.log`; 13 of 17 real checks pass on every seed |

Step 2, 2026-09-14. The PN's fast decay a per-family field on both kernels, probes writing
the four conductances beside `v` (five times the probe traffic; no measurable cost on the
gate), the Kazama preparation on the lobe.

| What | Wall | Evidence |
|---|---|---|
| `python -m learn2fly.build.build_kazama` | about 10 s | five trace panels, three bar panels, the overlay |
| `python -m learn2fly.olfaction.kazama --seeds 3` | 25 s | `data/kazama-step2.log`; the lobe, 3 x 3 s, 16 probed PNs |
| `python -m learn2fly.olfaction.operating --seeds 3` | 71 s | `data/operating-step2.log` |
| `python -m learn2fly.olfaction.operating --transform fast --transform all --fraction 0.5 --seeds 3` | 82 s | `data/operating-step2-transform.log` |
| `python -m learn2fly.validation.reflexes`, six seeds and both nulls | 150 s | `data/reflexes-step2.log`; 0.37 to 0.42 s per simulated s per candidate, 0.79 on the first with the CUDA build |
| `python -m pytest tests`, 77 tests | 588 s | `data/tests-step2.log`: 76 passed; the GPU baseline test was red on a seed-dependent assertion (a KC probe with no PN spike in its trial), its probe moved to a sugar relay and the test rerun green in 34 s; the Brian2 oracle carries a per-neuron fast decay, f64 parity covers `Spikes.g` |

Step 3, 2026-09-14, Gouwens' cable in numpy (`pn.py`): 3,693 segments, backward Euler at
0.05 ms with a sparse LU per step. Command: `python -m learn2fly.olfaction.pn`, `data/pn-step3.log`.

| what | wall | notes |
|---|---|---|
| `pn.load`, the hoc morphology parsed and discretised | 1.1 s | |
| one 150 ms unitary, free or clamped | 4 s | 3,000 sparse solves |
| `pn.frame_rows`, one local decay | 12 s | three secant solves, the free, the clamp and the mini |
| `pn.reduce`, the two capacitances by Nelder-Mead | 5 s | 3,000-step Python loops |
| `pn.probe`, the lobe for 3 seeds x 3 s with 16 cells probed | 25 s | the GPU, one launch |
| `pn.probe_reads`, 16 cells x 3 seeds x 3 mechanisms offline | 20 s | 30,000-step Python loops |
| `python -m learn2fly.olfaction.kazama` at the re-pinned synapse | 22 s | `data/kazama-step3.log` |
| `python -m learn2fly.olfaction.operating` | 69 s | `data/operating-step3.log` |
| `python -m learn2fly.olfaction.operating --transform fast --transform all --fraction 0.5 --seeds 3` | 83 s | `data/operating-step3-transform.log` |
| `python -m learn2fly.validation.reflexes`, six seeds and both nulls | 146 s | `data/reflexes-step3.log` |
| `python -m learn2fly.validation.physiology` | 386 s | `data/physiology-step3.log` |
| `python -m pytest tests`, 83 tests | 548 s | `data/tests-step3.log`: all passed |

Step 1 of the learning roadmap, 2026-09-14: the kernel deduplicating a driven cell's forced
spike against its own crossing, the censored-state sentinel on both backends, and the
gamma-4 circuit on `kenyon.mushroom_body`, 16,157 cells.

| What | Wall | Evidence |
|---|---|---|
| `python -m learn2fly.learning.conditioning`, six seeds | 69 s | `data/conditioning-step1.log`; the census, 5 light levels and the commanded arm, 12 range-scan patterns, 4 efficacy levels, 6 APL arms, and 7 protocol trials of 25 s |
| `python -m learn2fly.build.build_mb_synapses` with positions and compartments | 28 s | `data/build-mb-synapses.log`; 32 s before, one cKDTree query over 1.13M gamma-lobe synapses |
| `python -m pytest tests`, 90 tests | 590 s | `data/tests-step1-learning.log`: all passed; the f64 GPU parity runs and the Brian2 oracle are most of it |

Step 2 of the learning roadmap, 2026-09-15: both kernels carrying a per-run efficacy column
on the plastic edges, null when no run is plastic; the rule's exact event loop between
launches; the compartment tiling over three neuropils.

| What | Wall | Evidence |
|---|---|---|
| `python -m learn2fly.learning.learning`, six seeds | 1,234 s | `data/learning-step2.log`; 8 blocks, about 40 branches of 100 to 175 s simulated on the 16,157-cell circuit, the pairing trials in 50 ms launches |
| `python -m learn2fly.learning.learning --fit` | about 2 min | `data/learning-fit.log`; 56 grid points by 36 rasters by 340 pieces through the rule alone, no network run |
| `python -m learn2fly.validation.reflexes --no-null --seeds 6` | 39 s, 0.34 s per simulated s per candidate | the gate's wall with the null plastic column, against 39 s and 0.40 at 15a phase A: the column costs nothing |
| `python -m learn2fly.learning.conditioning`, six seeds | 68 s | `data/conditioning-step2.log`; the frozen pins reproduce at the final tree, the log line-identical to step 1's outside the identity lines |
| `python -m learn2fly.build.build_handler` | about 5 s | ten panels and four traces, three overlays |
| `python -m learn2fly.build.build_mb_synapses` | 29 s | `data/build-mb-synapses.log`; three trees instead of one |
| `python -m pytest tests`, 100 tests | 625 s | `data/tests-step2-learning.log`: all passed; the plastic parity run adds 40 s |

Step 3 of the learning roadmap, 2026-09-15. Bounded compartment strengths and event-ordered
maps use the existing kernels. The chosen pairing and tonic-head launch length is 2 ms.
Sessions prepare the intrinsic GPU table once per experience, retaining per-launch efficacy.

| What | Wall or allocation | Evidence |
|---|---|---|
| `python -m learn2fly.build.build_mb_synapses` | 29 s | `data/build-mb-synapses-step3.log`; CRE added, every gL label identical |
| Gain refit, after graph load | 5.7 s | `data/learning-fit-step3.log`; exact two-gain replay and four ceilings |
| Kinetic scan, after graph load | 20.4 s | `data/learning-scan.log`; 20 six-seed refits |
| Full-compartment 60-minute rest, after graph load | 202.5 s | `data/learning-rest.log`; six Poisson rasters, three starts, separate fitted equilibria |
| `python -m learn2fly.learning.conditioning` | 60 s | `data/conditioning-step3.log`; frozen pins reproduced after the sparse-raster fix |
| `python -m pytest tests`, 107 tests | 545.84 s | `data/tests-step3-learning.log`; all passed, 28 Brian2 deprecation warnings |
| Final mixed-length, table, cap, and small-graph GPU checks | 25.99 s | `data/tests-step3-gpu-final.log`; four tests passed |
| `python -m learn2fly.validation.reflexes --no-null --seeds 6` | 32 s; warm 0.241 to 0.248 s per simulated s per candidate | `data/reflexes-step3-learning.log`; the same four physiological check categories miss |
| Constant raster, 500 cells over 2 s | 80.53 MB to 0.53 MB peak allocation | `data/learning-performance.log`; identical spike-raster hash |
| Intrinsic table, 16,157 cells | 35.06 ms construction per launch becomes once per experience | Same log; identical float32 table hash and f64 split-session parity |
| `python -m learn2fly.learning.learning`, six seeds, 2 ms heads | 2,136 s | `data/learning-step3.log`; all 11 blocks ran, 67/73 bounds held, no run censored; exit 1 records the six declared misses |

The [GPU design plan](docs/plans/2026-09-15-gpu-design.md) records where the learning
report's time goes and the milestones that take it from an hour to minutes.

GPU plan milestone 1, 2026-09-15, measured on a Linux container without the card (not the
recorded machine, so only the ratios carry): the rule composes and clips the touched pairs
alone and keeps each replicate's factor, and the fit replays a stored record. A synthetic
circuit of 19,800 pairs, 18,000 edges and six replicates under 2 ms launches of tonic events,
about 800 touched pairs per launch, the sweeps every 50 ms included.

| What | Wall | Evidence |
|---|---|---|
| `Rule.apply`, touched pairs, and six cached `factor` reads with `updates` | 1.4 ms and 0.14 ms per launch | the ad hoc timing beside the dense-equality test; `np.array_equal` on every launch |
| The same as the dense composition and six dense factors | 16.7 ms and 3.5 ms per launch | the composition the previous `apply` ran |
| `Replay.solve`: the event loop once per kinetics and interval, each gain step a closed form | one `observe` per interval instead of one per residual evaluation | `tests/test_learning.py`, 1e-9 against observe and apply |

The GPU rows of that milestone, the per-launch host time under 0.5 ms and the `--fit` wall,
wait on the RTX machine; `python -m learn2fly.validation.gpu_probe` is milestone 2's instrument.

Step 4 of the learning roadmap, 2026-09-15. The transduction path of `plasticity._advance`
integrates the drives by Gauss-Legendre with the saturable trace exact at every node, five
nodes on a full sub-interval down to two on a 2 ms launch's sweep, where the linear closed
form paid one evaluation; a spent trace returns to the closed form. `Rule.observe` runs its
replicates in parallel (`prange`), so six seeds cost one seed's wall on this machine. The rule
had become the report's bottleneck: 0.06 s per replicate-second sequential against the LIF's
0.047, because every 2 ms launch in a probed head sweeps all 18,000 pairs.

| What | Wall | Evidence |
|---|---|---|
| `python -m learn2fly.build.build_hige` | 3 s | `data/build-hige.log`; the S2 page extracted from the supplement PDF once |
| `python -m learn2fly.learning.learning --candidates`, nine candidates | 20 s; 66 s before the parallel replicates and the adaptive nodes | `data/learning-candidates.log`; each refit, 17 rows, two tilings, 24 background draws, rests to 16 h; the table identical to four decimals |
| Gain refit, after graph load | 27 s; 96 s sequential | `data/learning-fit-step4.log`; 5.7 s at step 3 on the closed forms |
| Full-compartment 60-minute rest, after graph load | 190 s; 1,277 s sequential | `data/learning-rest-step4.log`; 202.5 s at step 3 |
| `python -m learn2fly.learning.learning`, six seeds, 2 ms heads | 2,085 s; 4,015 s sequential with the per-launch sweep | `data/learning-step4.log`; 95/101 bounds, exit 1 for six declared misses; blocks 91, 162, 175, 142, 152, 27, 148, 127, 491, 478, 54 s, the tonic blocks half of it; the first run `data/learning-step4-attempt1.log` delivered 12 of 16 burst spikes |
| `python -m pytest tests`, 152 tests | 629 s at 148 tests | `data/tests-step4-learning.log`; all passed, 28 Brian2 deprecation warnings |

GPU plan milestones 2 to 4, 2026-09-15, on the recorded RTX 5080: 84 SMs, 64 MB L2, 16 GB,
cooperative grid 252 blocks (three of 256 threads per SM at 80 registers). The instrument is
`python -m learn2fly.validation.gpu_probe`; `data/gpu-probe-m4.log` holds the rows below and `data/gpu-probe.log`
the milestone-1 run they are measured against. Every kernel change here is bit-identical on
the learning circuit: a 5 s tonic launch and a 2 s probed head at 2 ms hash the same spike
record, probe voltages and rule strengths before and after.

Milestone 2's census, both graphs at `PARAMS`:

| Graph | cells | edges | inert lanes | graded senders, out-degree | pushes per block | forced terminals |
|---|---:|---:|---:|---|---:|---:|
| whole brain | 165,122 | 25,563,197 | 11,838 (7.2%) | 2 APL, 2,914 and 2,932 | 5,846 | 15,912 |
| learning circuit | 16,157 | 3,120,441 | 0 (0.0%) | 2 APL, 2,864 and 2,920 | 5,784 | 226 |

Event pool traffic, the circuit over 25 s at six replicates: 76.93 M per replicate, of which
the two graded senders' 72.38 M (94%) over 13,889 blocks and the spike-driven 4.56 M, with
35 k spikes recorded. The graded fan-out does not appear in the spike record.

The cooperative grid on the milestone-1 kernel, one 25 s circuit launch
(`python -m learn2fly.validation.gpu_probe --grid N`, `data/gpu-probe-grid*.log`): 4.01 s at 84 blocks, 2.83 at
168, 2.47 at 252, which is the default. More blocks is strictly better, so the two `grid.sync`
per block were never the ceiling; the grid itself is set by registers.

The per-block split by differencing real launches, since a compiler-only CUDA install ships
neither `ncu` nor `nsys`. A graph of isolated cells never enters a ring, so its lanes pay the
integrate pass and nothing else, and two isolated cells give the loop and the two syncs.

| us per 1.8 ms block, circuit, six replicates | milestone 1 | milestones 3 and 4 |
|---|---:|---:|
| the launch | 169.8 | 49.8 |
| the cooperative loop and its two grid syncs, 2 isolated cells | 8.1 | 8.3 |
| phase I's integrate pass, 16,157 isolated cells less the floor | 66.2 | 9.5 |
| phase E and the event consumption, the remainder | 95.5 | 32.0 |

The kernel and its callers, medians over the probe's launches:

| What | milestone 1 | milestones 3 and 4 |
|---|---:|---:|
| circuit, 25 s, one launch, kernel | 2.45 s | 0.72 s |
| the same per simulated second | 0.094 s | 0.028 s |
| a 2 ms probed launch, kernel | 0.221 ms | 0.115 ms |
| the same, host outside the kernel | 0.797 ms | 0.624 ms |
| the same, the rule | 1.218 ms | 0.977 ms |
| whole brain, eight gate trials in one launch | 1.46 s | 0.91 s |
| phase I alone, 16,157 isolated cells | 74.3 us per block | 17.8 |
| phase I alone, 165,122 isolated cells | 657.1 us per block | 131.1 |

The kernel's three changes are the graded gather, a warp owning `32 / B` whole neurons instead
of one, and skipping the run-time-indexed accumulators on a lane with no event. Occupancy
gated all of them: the gather's registers moved ptxas from 80 to 138 and the grid from 252
blocks to 84 until `__launch_bounds__(BLOCK, 3)` pinned it back.

The host per 2 ms launch, attributed by cProfile over 500 launches of a 1 s probed head, whose
total fell from 1.502 to 1.037 s. `Rule.apply` fell from 0.507 to 0.097 s once a pair is
marked only where its affine map moves and `apply` reads a compact list instead of scanning
`(B, N, C)`; `Rule.observe` from 0.330 to 0.267 s once the batch is filtered and sorted once
rather than per replicate. The probe's own per-launch numbers above are the measurement;
cProfile is the attribution.

The rule's split, on a synthetic Poisson record at the `TONIC` rates over 5 s at six
replicates (894 KC and 685 DAN spikes per replicate): the DAN doses cost 336 ms of 338, the KC
reads 2 ms and a full sweep 1 ms. A DAN spike advances a mean of 592 pairs, so the rule pays
81,000 pair-advances per simulated second per replicate. That is what an intertrial interval
costs, and it does not run on the GPU.

| What | Wall | Evidence |
|---|---|---|
| `python -m pytest tests`, 162 tests | 472 s | `data/tests-m4.log`; all passed |
| `python -m learn2fly.learning.learning --fit`, after the graph load | 4.4 s | `data/learning-fit-m4.log`; the stored replay 1.11e-16 from the exact event loop at the solved constants, the constants equal `RULE` |
| `python -m learn2fly.learning.conditioning` | 43 s | `data/conditioning-m4.log`; line-identical to `data/conditioning-step3.log` outside the identity and wall lines |
| `python -m learn2fly.validation.reflexes --no-null --seeds 6` | 32 s, warm 0.166 to 0.175 s per simulated s per candidate | `data/reflexes-m4.log`; 0.241 to 0.248 at step 3, the same 17 check outcomes |
| `python -m learn2fly.learning.learning --blocks background` | 225 s against 290 s at milestone 1 | `data/learning-blocks-m4.log` against `data/learning-background-head.log`; every printed row identical |
| `python -m learn2fly.learning.learning`, six seeds | 760 s; 2,085 s at step 4 | `data/learning-m4.log`; the eleven blocks 33, 44, 48, 44, 31, 8, 40, 45, 197, 215 and 29 s against step 4's 91, 162, 175, 142, 152, 27, 148, 127, 491, 478 and 54; every one of the 101 declared bound outcomes identical, the same six misses, exit 1 |

The background block's fitted `charge relaxation tau` reads 7476.4194 s at milestone 1,
7477.1581 here and 7476.5622 in `data/learning-step4.log`, while every other printed row
matches. `learning.relaxation` extrapolates a 7,477 s constant from a 750 s window, so its
fifth digit is not reproducible; the `g4 tau` fitted beside it on the same trials is identical
in all three.

The rule's `prange` ranged over the replicates alone, so six of fourteen numba threads worked
and its wall was flat from one replicate to twelve. A pair's state is its own, so
`plasticity.partitions` splits a replicate's KC rows into the block count whose job count
divides evenly over the threads. On the synthetic tonic record above, the same 5 s at six
replicates, per replicate count:

| replicates | 1 | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| the rule before, ms | 296 | 298 | 292 | 300 | 306 | 346 | 620 |
| after, ms | 29 | 54 | 110 | 156 | 202 | 297 | 405 |

| What | Wall | Evidence |
|---|---|---|
| circuit, 25 s, one launch | kernel 0.63 s, host outside it 0.115, the rule 1.05 | `data/gpu-probe-m5.log`; 2.45, 0.08 and 1.61 at milestone 1, so 0.024, 0.004 and 0.040 s per simulated second against 0.094, 0.003 and 0.062 |
| a 2 ms probed launch | kernel 0.102 ms, host outside it 0.601, the rule 0.793 | the same log; 0.221, 0.797 and 1.218 at milestone 1 |
| `python -m learn2fly.learning.learning --fit`, after the graph load | 3.5 s | `data/learning-fit-m5.log`; every printed line identical to `data/learning-fit-m4.log` |
| `python -m pytest tests`, 162 tests | 454 s | `data/tests-m5.log`; all passed |
| `python -m learn2fly.learning.learning`, six seeds | 617 s; 2,085 s at step 4 | `data/learning-m5.log`; the eleven blocks 20, 38, 40, 36, 29, 8, 38, 40, 161, 163 and 22 s; the same 101 bound outcomes and the same six misses |

GPU plan milestone 5, 2026-09-15: the rule advanced inside the launch. `learn2fly/core/cuda/rule.cuh` carries
`plasticity._advance`, `_transduced`, `_cleared` and `_read` in f64, a phase after integration
in every 1.8 ms block replays that block's KC spikes and DAN doses through them, and the
composed efficacy reaches phase E at the next block. `parallel.RULE_ON_DEVICE` is `None` by
default and `session.Session.run` decides; True and False force either path.

Parity, the same experience both ways at one block's `launch_ms`, six replicates on the
circuit, so the two schedules line up and the records have to agree:

| 2 s | records | max abs dw | max abs d factor | host | in the kernel |
|---|---|---:|---:|---:|---:|
| tonic | identical | 5.8e-14 on a move of 1.0e-2 | 0 | 11.26 s | 0.61 s |
| probed head | identical | 6.2e-13 on a move of 1.0e-1 | 0 | 4.17 s | 0.58 s |

The rule's two shapes, one 5 s tonic experience at six replicates as one launch, wall per
simulated second with the network's 0.024 in it:

| | host rule | in the kernel |
|---|---:|---:|
| no KC and no DAN spikes | 0.042 | 0.047 |
| KC spikes alone, 0.1 Hz | 0.042 | 0.064 |
| DAN doses alone, 0.89 Hz | 0.078 | 0.193 |
| both | 0.074 | 0.217 |

The kernel's phase costs a fixed amount per block whatever fires and the circuit carries about
0.35 rule events per block, so 555 blocks a second never fill the card. It wins where the host
would otherwise cut the launch into chunks for the rule and loses on one long launch, which is
the rule `Session.run` applies. On the probe's 3 s probed head that turns 1,500 launches
costing 1.08 s of wall and 1.87 s of host rule into one launch of 0.64 s.

The launch block's arms, one pairing trial from one snapshot, against trial CVs of 0.0105 and
0.00834:

| arm | MBON05 charge relative error | MBON21 | mean log strength delta from 2 ms |
|---|---:|---:|---:|
| head, one launch | 0.158 | 0.118 | 7.8e-10 |
| 50 ms | 0.00238 | 0.00204 | 0 |
| 10 ms | 0.000337 | 0.00198 | 0 |
| block, the kernel's 1.8 ms | 0.000151 | 0.000934 | 2.7e-15 |

| What | Wall | Evidence |
|---|---|---|
| `python -m pytest tests`, 181 tests | 447 s | `data/tests-m7.log`; all passed |
| `python -m learn2fly.learning.conditioning` | 35 s | `data/conditioning-m7.log`; still line-identical to `data/conditioning-step3.log` outside the identity and wall lines |
| `python -m learn2fly.learning.learning --blocks launch` | 31 s | `data/learning-launch-m7.log`; all six launch bounds hold |
| `python -m learn2fly.learning.learning`, six seeds | 454 s; 617 before this milestone and 2,085 at step 4 | `data/learning-final.log`; the eleven blocks 13, 38, 40, 36, 17, 8, 29, 13, 73, 141 and 28 s; every earlier bound outcome identical and the three new launch-block rows hold, so 98 of 104 with the same six misses |

The kernel advancing the rule everywhere, including the long tonic launches, ran the report in
903 s (`data/learning-m6.log`, the same verdict): the s4 block alone went from 163 to 397 s.
That run is what the two shapes above explain.
\n
GPU plan milestone 6, 2026-09-15: `Session.fork` tiles the state and the rule along the run
axis, so a runner's branches go in one batch. A batch's rows share one length, since a
continued state carries one block phase for all of them, so branches whose leads or heads
differ have to be padded up to the longest and every run then carries a probe trace as long as
the longest head. That costs more than the batch saves:

| the interval scan, six seeds, from one state | sequential | as one batch |
|---|---:|---:|
| Handler geometry, six intervals, heads 3,500 to 9,826 ms | 38 s | 57 s |
| the record geometry, six intervals | 40 s | 58 s |
| a receptor arm's two pinned intervals, both heads 3,500 ms | 36 s | 30 s |

`learning.branches` batches a scan whose leads and heads already agree and leaves the rest
sequential. Where it batches, the block's printed output is byte-identical to the sequential
run and only the wall moves; `tests/test_plasticity.py` pins six batched intervals against six
sequential sessions in f64, spike, voltage, strength and efficacy identical.

| What | Wall | Evidence |
|---|---|---|
| `python -m pytest tests`, 182 tests | 447 s | `data/tests-m8.log`; all passed |
| `python -m learn2fly.learning.learning`, six seeds | 449 s | `data/learning-m8.log`; the eleven blocks 13, 38, 40, 30, 17, 8, 29, 13, 73, 140 and 28 s, the receptor arms' two-interval scans batched; every one of the 104 bound outcomes identical to the run before it |

Audit of the plan's implementation, 2026-09-15, on the recorded RTX 5080, the grid 252 blocks
in both precisions before and after. The device rule stamped each event as the launch window's
session time plus a step product, two roundings where the host makes one from the integer
step; `RuleIn` takes the session time and the integer trial step now. The rule phase skips a
dead run as phase I does, since its `fired` goes stale, and `learning.branches` restores the
runner's snapshot before it forks, as `branch` does.

| What | Result | Evidence |
|---|---|---|
| a 2 s probed head at six replicates, the kernel's rule against the host rule at one block's `launch_ms` | records and float32 efficacies identical; the KC trace stamps 2.27e-13 apart before, 0 after; max abs dw 3.34e-13 before and after, libm's and the sweep grid's | an ad hoc script beside `tests/test_rule_device.py`'s session check |
| the host path, a 5 s tonic launch and the 2 s head at 2 ms | the spike record, probe voltages, strengths and efficacies hash the same before and after | the same script |
| `python -m learn2fly.validation.gpu_probe` | circuit 25 s: kernel 0.63 s, host 0.117, rule 1.03; a 2 ms launch: kernel 0.098 ms, host 0.598, rule 0.771; the head as one launch with the kernel's rule, its last sweep inside the kernel time now: 0.62 s kernel, 0.64 wall; whole brain, eight trials, 0.85 s; floors 7.7, 16.2 and 120.9 us per block | `data/gpu-probe-audit.log`; the probe runs the head both ways |
| `python -m pytest tests`, 182 tests | 468 s, all passed | `data/tests-audit.log` |
| `python -m learn2fly.learning.learning --blocks launch,arms` | 78 s, 27 of 27 bounds; every printed row identical to `data/learning-m8.log` outside the identity line | `data/learning-launch-arms-audit.log` |
| `python -m learn2fly.learning.conditioning` | line-identical to `data/conditioning-m7.log` outside the wall line | `data/conditioning-audit.log` |

Step 4's audit, 2026-09-16, on the CPU one-KC instrument: 23 variants over the six
stimulation-to-measurement items, each frozen at candidate b's gains and refit on Handler's
two pins, 17 rows, two tilings, 24 background draws (48 where the rates are resampled), rests
to 16 h. No constant the network reads moved, so the network report did not rerun.

| What | Wall | Evidence |
|---|---|---|
| `python -m learn2fly.learning.learning --audit` | 91.5 s | `data/learning-audit.log` and `.parquet` |
| `python -m learn2fly.build.build_hige`, with the Fig 4E and 4H digitizer | 0.9 s | `data/build-hige.log` |
| `python -m learn2fly.learning.learning --fit`, the start in the identity | 3.3 s | `data/learning-fit-audit.log`; every line matches `data/learning-fit-step4.log` outside the identity line and the milestone 4 replay line |
| `python -m pytest tests`, 217 tests | 455 s | `data/tests-step4-audit.log`; one failure in `tests/test_kenyon.py` under step 6's in-flight edit, green in step 6's own run |

Step 5, 2026-09-16, on the frozen gamma-4 circuit, six seeds. The four gated arms run the host
rule path, since the gate lives in `plasticity.py` alone.

| What | Wall | Evidence |
|---|---|---|
| `python -m learn2fly.learning.interference` | 305 s; silent 37, weak 74, gate 163, dense 15 s | `data/interference-step5.log` and `-changes.parquet`; 69 of 69 bounds, exit 0 |
| `python -m learn2fly.learning.interference --match` and `--comparator` | seconds, CPU | `data/interference-match.log` |
| `python -m learn2fly.learning.learning --blocks launch,arms`, after `Runner.cue_stimuli` and `background` replaced the module globals | 78 s | `data/learning-launch-arms-step5.log`; every printed row identical to `data/learning-launch-arms-audit.log` outside the wall line |

Step 6, 2026-09-16, the bounded circuit at the 15 MOhm loading control unless the arm says otherwise.

| What | Wall | Evidence |
|---|---|---|
| `python -m learn2fly.mushroom_body.kenyon --held --circuit` | about 2 min | `data/kenyon-step6-inada.log`; `--apl-only --e-i X` sweep in `data/kenyon-step6-ei.log` |
| `python -m learn2fly.mushroom_body.representation --bank --claws --pn --apl`, 11 arms of 150 runs | about 190 s | `data/kenyon-step6-bank.log` |
| `python -m learn2fly.mushroom_body.representation --trained`, two odour pairs, real and shuffled | | `data/kenyon-step6-trained.log` |
| `python -m pytest tests`, 217 tests | | `data/pytest-step6.log`; all passed |

The three steps together, after their reviews, at the tree committed with this record:

| What | Wall | Evidence |
|---|---|---|
| `python -m pytest tests`, 224 tests | 457 s | `data/tests-steps-4-5-6.log`; all passed, 28 Brian2 deprecation warnings |


Step 7's first block, 2026-09-16, the gate as a rule form. The instrument runs off the card.

| What | Wall | Evidence |
|---|---|---|
| `python -m learn2fly.learning.interference --gate`, 12 forms | 47 s | `data/learning-step7-gate-forms.log`; each form's two-gain refit, 17 declared rows and three weak rates at 48 draws; 19 of 29 bounds, exit 1 |
| `python data/probe_gate_voltage.py`, 40 probed KCs over 1,400 ms | 2.4 s | `data/probe-gate-voltage.log`; the CPU kernel, no card |
| `python -m learn2fly.learning.interference`, six seeds, `WEAK_HZ` 0.5 | 300 s; silent 37, weak 72, gate 161, dense 14 s | `data/interference-step7-gate.log`; 69 of 69 bounds, exit 0 |
| `python -m learn2fly.learning.learning`, six seeds | 451 s; the eleven blocks 13, 37, 39, 30, 17, 8, 29, 13, 74, 142 and 29 s | `data/learning-step7-gate.log`; 98 of 104, exit 1, every bound outcome identical to `data/learning-m8.log` line for line |
| `python -m learn2fly.learning.learning --blocks handler,arms --seeds 1` | 69 s | `data/learning-step7-gate-cheap.log`; 28 of 28 bounds, exit 0 |
| `python -m pytest tests`, 229 tests | 517 s | `data/tests-step7-gate.log`; all passed, 28 Brian2 deprecation warnings |
Step 11's dose model, 2026-09-16, the bounded circuit at the 15 MOhm loading control.

| What | Wall | Evidence |
|---|---|---|
| `python -m learn2fly.build.build_hallem`, the tabulation, its calibration checks, the fit, the held-out table and the overlay | 18 s, CPU | `data/odour-step7-dose-hallem.log`; checks pass, exit 0 |
| `python data/probe_dose_scale.py`, three arms over eleven dilutions | 5 s, CPU | `data/odour-step7-dose-dilution.log`; the linear arm reproduces step 6's 0.929 and 0.416 at the pin and its 0.721 and 0.704 a decade below |
| `python -m learn2fly.mushroom_body.representation --bank --seeds 6` at five dilutions, 750 runs | 145 s | `data/odour-step7-dose-bank.log`; `-bank-rerun.log` reproduces every printed number, the two differing only in the wrapper's wait lines and the arm's identity digest, which hashes the settings dict; no run censored |
| `python -m learn2fly.mushroom_body.representation --bank --seeds 6 --held` at five dilutions, then `--graded 20 --dilution turner` | 154 s + 54 s | `data/odour-step7-dose-bank-held.log`; the pin arms without the hold and with it in `-pin-unheld.log` and `-pin-held.log`; no run censored |
| `python -m pytest tests`, 228 tests | 494 s | `data/odour-step7-dose-pytest.log`; all passed, 28 warnings, with another track holding 8 cores for the run |

Step 8, 2026-09-16, the frozen gamma-4 circuit, six seeds. The pin grid runs one seed per arm by
construction. Every `lif.ROUTES`, `lif.E_I` or `lif.R_IN` change re-solves `lif.reference_leak`
on the full graph, so the grid batches every job inside one context.

| What | Wall | Evidence |
|---|---|---|
| `python -m learn2fly.learning.teaching`, six seeds | 90 s; reversal 8, pin 27, loop 4, teaching 25, launch 9 s | `data/teaching-step8.log`; 46 of 50 bounds, exit 1 for four declared misses |
| `python -m learn2fly.learning.teaching --blocks reversal pin`, six seeds, the reversal as MBON05's own family row beside the network arm | 54 s; reversal 11, pin 27 s | `data/teaching-step8-local.log`, bundle `teaching-step8-local`; 12 of 13 bounds, exit 1 for the frozen-strength miss |
| `python -m learn2fly.learning.interference --voltage`, 40 probed KCs over 1,400 ms, versioned from `data/probe_gate_voltage.py` | 15 s on cores shared with a GPU job, 2.4 s alone as the probe | max `v - v_rest` 0 on every cell at the family KC reversal |
| `python -m learn2fly.learning.teaching --reversal` and `--census` | seconds, no card | `data/teaching-step8-reversal.log`, `data/teaching-step8-census.log` |
| `python -m pytest tests`, 240 tests | 490 s | `data/teaching-step8-tests.log`; all passed, 28 Brian2 deprecation warnings |
Step 7's Kenyon-cell reversal, 2026-09-16, one RTX 5080 shared by six agents, so the wall of a
short report is dominated by the queue and only the times below were taken with the lock held.

| What | Wall | Evidence |
|---|---|---|
| `python -m pytest tests/test_gpu.py`, 13 tests, after the neuron table gained field 17 | 474 s | `data/kenyon-step7-ei-gpu-tests.log`; `ext().blocks()` 252 at both precisions |
| `python -m learn2fly.mushroom_body.kenyon --held --circuit`, three reversals back to back | 4 min for all three, the first carrying the imports and the graph load | `data/kenyon-step7-ei-inada.log`, `-60.log`, `-109.log` |
| `python -m learn2fly.mushroom_body.representation --bank --apl`, 7 arms of 150 runs plus the nested Inada figures | about 5 min | `data/kenyon-step7-ei-bank.log` |
| `python data/record_step7_ei.py`, step 1 APL rows at two reversals | about 2 min | `data/kenyon-step7-ei-loading.log` |
| `python -m pytest tests`, 227 tests, 3 new | 541 s | `data/kenyon-step7-ei-pytest.log`; all passed, 28 Brian2 deprecation warnings |
Step 7's contrast benchmark, 2026-09-16, on the frozen gamma-4 circuit under `learning.TONIC`,
six seeds. Each block shares one 120 s run-in and runs its matched histories as branches of one
session, so the widths are 4, 3 and 17 branches by six seeds.

| What | Wall | Evidence |
|---|---|---|
| `python -m learn2fly.learning.retention` | 1,577 s; contrast 398, sequence 553, stream 611 s | `data/retention-step7.log` and `-strengths.parquet`; 56 of 64 bounds, exit 1 |
| `python -m learn2fly.learning.retention --blocks odour --odour` | 60 s | `data/retention-step7-odour.log`; the bank at Turner's dilution, Inada's hold, `V_GRADED` 20 and the 15 MOhm control, then the pair's three stages on three branches; 5 of 9 bounds, exit 1 |
| `python -m learn2fly.learning.retention --seeds 1 --stream-n 4` | 144 s | `data/retention-step7-seeds1.log`, the cheap gate before the report |
| `python -m pytest tests/test_retention.py`, 11 tests | 3 s, CPU | the contrast algebra against `Rule.alpha` on a toy rule |
| `python -m pytest tests`, 235 tests | 513 s | `data/retention-step7-tests.log`; all passed, 28 Brian2 deprecation warnings, so `learning.at_rest` and the run-in through `Runner.background` change no existing number |
Step 7's route pin at the hold and the APL's output scale, 2026-09-16, one RTX 5080 with no other
agent, so each wall is the run's own.

| What | Wall | Evidence |
|---|---|---|
| `python -m learn2fly.build.build_receptors` | seconds, CPU | the pins at Inada's hold; `PINNED DRIFT` until the KC share was pasted into `lif.GABA_B_ROUTES` |
| `python data/probe_step7_graded.py`, Fig 5C and 5D at three settings | not timed | `data/kenyon-step7-graded.log` |
| `python -m learn2fly.mushroom_body.representation --bank --apl` at the rebuilt pin | about 5 min | `data/kenyon-step7-gabab-bank.log`; six arms reproduce `-ei-bank.log`, the GABA-B arm moves |
| `python data/probe_step7_graded_pair.py`, Fig 5D and the held bank at `V_GRADED` 20 and -72.7 mV | not timed | `data/kenyon-step7-graded-pair.log` |
| `python data/probe_step7_apl_output.py`, the APL under the 64 nS light | not timed | `data/kenyon-step7-apl-output.log` |
| `python -m learn2fly.learning.retention --blocks odour --odour` at the model's `V_GRADED` | 23 s | `data/retention-step7-odour.log`; no cue writes a gamma-4 synapse, 1 of 5 bounds, exit 1; the `V_GRADED` 20 run is `-odour-graded20.log` |
| `python -m pytest tests`, 278 tests | 528 s | `data/tests-step7-receptors.log`; all passed, 28 Brian2 deprecation warnings |
Step 7's bank, 2026-09-16, six seeds. Every arm runs the host rule path, since the
per-compartment constants table is host-only, and the tonic blocks are read trials at 2 ms
launches, which set the cost: the entry condition's 106 trials and 180 min of background are
its 1,120 s.

| What | Wall | Evidence |
|---|---|---|
| `python -m learn2fly.learning.bank --blocks entry` | 1,120 s | `data/bank-step7-entry.log` and `.parquet`; 7 of 10 bounds, exit 1 |
| `python -m learn2fly.learning.bank --blocks bank`, nine arms | 379 s an arm | `data/bank-step7.log`, `-changes.parquet`, `-reads.parquet` |
| `python -m learn2fly.learning.bank --grid`, `--tiling`, `--blocks state cascade` | seconds to a minute, CPU | `data/bank-step7-grid.log`, `-tiling.log`, `-state-cascade.log` |
| `python -m pytest tests`, 239 tests | 505 s | `data/bank-step7-tests.log`; all passed, the 15 new ones in `tests/test_bank.py` |

Steps 7 and 8 merged, 2026-09-16, master after the six campaign branches.

| What | Wall | Evidence |
|---|---|---|
| `python -m pytest tests`, 278 tests, the six tracks' files merged | 519 s | `data/tests-steps-7-8.log`; all passed, 28 Brian2 deprecation warnings |
| `python -m pytest tests/test_plasticity.py tests/test_learning.py tests/test_bank.py tests/test_retention.py tests/test_interference.py`, the rule-side files after the gate and bank hunks met | 61 s, CPU | `data/tests-campaign-merge-cpu.log`; 134 passed |

Step 9's induction and persistence rows, 2026-09-16, one RTX 5080 with no other agent. The rule
phase's fix past 32 runs is in every wall below, and the retention rerun measures its cost.

| What | Wall | Evidence |
|---|---|---|
| `python -m learn2fly.learning.induction`, seven blocks | 145 s, CPU | `data/induction-step9.log` and `.parquet`, bundle `induction-step9`; 30 of 46 bounds, exit 1. The reachability scan's 25 resting measurements are most of it |
| `python -m learn2fly.learning.persistence`, five groups | 628 s; matched and interference 524, the rest under 30 s each | `data/persistence-step9.log` and `.parquet`, bundle `persistence-step9`; 30 of 37 bounds, exit 1 |
| `python -m learn2fly.learning.learning --blocks handler,arms` | 91 s | `data/learning-step9-arms-network.log`; the network's messenger rows, bit identical before and after the kernel fix, which its watched rule keeps off the device |
| `python -m learn2fly.learning.retention`, rerun on the fix | 1,524 s; contrast 389, sequence 513, stream 619 s | `data/retention-step7.log`; 56 of 64 bounds, exit 1, every block but the stream reproducing to five decimals |
| `python -m pytest tests`, 291 tests | 119 s CPU and 425 s GPU | the 8 new ones in `tests/test_induction.py` and `tests/test_persistence.py`, and `tests/test_rule_device.py`'s session parity at 33 seeds as well as 2 |

Step 10, 2026-09-17, the PN cable marched on its tree (`pn.march`, Hines elimination in numba)
where step 3 took a sparse LU per step, and the reduction's exact propagators (`pn.prepare`).
The before column is revision `b3e955c`, measured in the same session on the same machine.

| What | Before | After | Evidence |
|---|---|---|---|
| One 150 ms unitary of the 3,693 segments, `pn.unitary`, warm | 4.0 s | 0.089 s | The first call adds about 2 s of numba compile, cached after |
| `pn.frame_rows`, one local decay | 23.1 s | 1.57 s | Six unitaries and two DC solves |
| `python -m learn2fly.olfaction.pn` | | 7.0 s | `data/pn-step10.log`: the cable's reads, the frame rows at four reversals, the dt table at four steps, the reduction |
| `python -m learn2fly.olfaction.siz`, three seeds | | 226 s | `data/siz-step10.log` and `.parquet`, bundle `siz-step10`; two probes of 25 s on the GPU, the rest CPU. The f-V fits are most of it: 61 holds by 6 records by about 23 distances per generator and input |
| `python -m pytest tests/test_pn.py tests/test_siz.py`, 13 tests | | 5 s | The march against a sparse solve, the propagator against scipy |

Step 11, 2026-09-17, the ORN synapse's forms and the census, CPU only.

| What | Time | Evidence |
|---|---|---|
| `python -m learn2fly.build.build_trains` | 6 s | `data/build-trains-step11.log` |
| `python -m learn2fly.olfaction.census` | 108 s; the seven fits of 48 starts are about 90 of it | `data/census-step11.log`, `data/synapse-step11.parquet`, `data/census-step11.parquet`, bundle `synapse-step11` |
| `python -m pytest tests/test_synapse.py`, 19 tests | 5 s | Each recursion against scipy, the release moments, the sampler's rate |

Step 0, 2026-09-17, the contract repairs of the
[review of 85ce80c](research/validation/research-review-2026-09-17.md), one RTX 5080.

| What | Wall | Evidence |
|---|---|---|
| `python -m learn2fly.learning.persistence`, five groups, rerun under the corrected contracts | 619 s; sufficiency 505, recovery 14 at two protocols | `data/persistence-contracts.log` and `data/persistence-step9.parquet`, bundle `persistence-contracts`; 30 of 36 scored bounds and 2 unsupported, exit 1; every unchanged block reproduces the archived `persistence-step9` log to the digit |
| `python -m learn2fly.learning.bank --blocks state cascade`, the cascade at two sizings | 21 s, CPU | `data/bank-contracts-cascade.log`, bundle `bank-contracts-cascade`; 4 of 4 |
| `python -m learn2fly.core.model_identity --archive` over the fourteen bundles | seconds | 82 files, 1.4 MB under `research/assets/bundles/*/`; two bundles named a stale file |
| `python -m pytest tests`, 336 tests | 512 s | 336 passed, 28 Brian2 deprecation warnings; the 7 new ones in `tests/test_learning.py`, `tests/test_persistence.py`, `tests/test_bank.py` and `tests/test_model_identity.py` |

Step 19A, 2026-09-18, one RTX 5080 with no other agent, twelve individuals unless labelled. The
benchmark is host-bound: the GPU reads 0 to 1% during the candidate arm, and a profile of one
pairing and three tests at twelve individuals spends 7.3 s in the kernel, 7.1 s in `Rule.observe`
over the four 22.5 s inter-trial remainders and 2.5 s elsewhere, 16.9 s in all. The kernel's own
rule, `RULE_ON_DEVICE` True, takes 30.1 s for the same four trials. A snapshot probe ends at its
head, `learning.Runner.trial(whole=False)`, and `tests/test_benchmark.py` pins its rows equal to
the whole trial's.

| What | Before | After | Evidence |
|---|---|---|---|
| The candidate arm, `--seeds 2 --blocks stream --arms candidate` | 372 s | 297 s | `data/benchmark-19a-smoke.log`, `data/benchmark-19a-smoke3.log`; the stream's tests identical |
| The candidate arm, twelve individuals | 1,849 s | 1,387 s | `data/benchmark-19a-attempt1.log`, `data/benchmark-19a.log`; every stream test and every individual's Delta d identical |
| `python -m learn2fly.learning.benchmark` | | 5,312 s; level 69, launch 61, candidate 1,387, slow rule 2,051, variable 456, frozen level 585, 13A level 584 | `data/benchmark-19a.log`, bundle `benchmark-19a` |
| `python -m learn2fly.learning.benchmark --blocks codes` | | 28 s | `data/benchmark-19a-codes.log` |
| `python -m pytest tests/test_benchmark.py`, 13 tests | | 23 s | The schedule, the readout, the metrics, the three learners, the probe parity on the real circuit |

Performance A1, 2026-09-18, the host trims of
[the GPU-resident plan](docs/plans/2026-09-18-gpu-resident.md), one RTX 5080 with no other agent.
The pinned slice is `gpu_probe --hashes`: 19A's 120 s run-in, a test of A, A's reward pairing, a
lure test and a three-cue snapshot probe at twelve individuals. M0 advances its rule in the kernel
during heads, and M1 advances it on the host. The pre-A1 reference ran from a worktree of the same
code with the A1 edits reversed. Spike records and strengths hash identically on all four
workloads. The read rows agree within 2.4e-7 relative, which is the spread float atomics give
between two processes.

| Slice | Before | After | Evidence |
|---|---:|---:|---|
| M0 | 36.4 s | 34.7 s | `data/gpu-hashes-pre.log`, `data/gpu-hashes-a1.log` |
| M0's frozen twin | 32.3 s | 16.1 s | A frozen rule skips `observe` and `apply` |
| M1 | 106.3 s | 62.6 s | `Runner.factors` reduces the whole rule once per trial, and `pairs()` runs only under a latent |
| M1's frozen twin | 75.4 s | 16.2 s | |
| All four | 250.4 s | 129.6 s | `python -m learn2fly.validation.gpu_probe --hashes a1 --against pre` |

Performance A2, 2026-09-18, the same slices and machine. The causal rule's event loop runs in the
kernel (`cuda/causal.cuh`), and the f32 kernel sums events in int64 fixed point. A frozen rule
runs each experience as one launch, and the dose groups factor the kernel's rule
(`cuda/phase.cuh`). `auto` keeps the rule in the kernel during the 2 ms heads and on the host
across coarse launches, and `on` keeps it in the kernel throughout.

| Slice | A1 | Float sums, auto | Fixed point, auto | Per-pair rule, on | Factored rule, on |
|---|---:|---:|---:|---:|---:|
| M0 | 34.7 s | 31.9 s | 32.8 s | 60.0 s | 37.1 s |
| M0's frozen twin | 16.1 s | 16.2 s | 11.6 s | 16.3 s | 11.7 s |
| M1 | 62.6 s | 34.0 s | 34.7 s | 69.0 s | 42.4 s |
| M1's frozen twin | 16.2 s | 16.3 s | 11.8 s | 16.2 s | 11.7 s |
| Evidence | `gpu-hashes-a1.log` | `gpu-hashes-a2-auto.log` | `gpu-hashes-fx.log` | `gpu-hashes-a2-on.log` | `gpu-hashes-fac-on.log` |

Every log is under `data/`, from `python -m learn2fly.validation.gpu_probe --hashes TAG
[--device on] --against REF`. Under fixed point a second process reproduces every hash, read and
probe sum exactly (`data/gpu-hashes-fx2.log`). With the factored rule on throughout, both live
slices keep the fixed-point spike records. Their reads agree within 2.4e-13 of the host rule's.

On 30 s of the tonic stream at twelve individuals, a frozen rule takes 1.53 s, the host rule
4.10 s and the factored kernel rule 5.14 s. Without the 50 ms sweep the kernel rule takes 28.1 s.
The brains fire 371 KC and 136 DAN spikes per second each.

Each group now keeps running integrals from an anchor that the sweep resets, and each dosed pair
caches them, so a KC spike closes its pairs in closed form too. `gpu_probe --rule-cost` gives a
frozen rule 1.70 s, the host rule 4.44 s and the kernel rule 5.23 s. The slices with the rule on
throughout keep their spike records, and reads move 7.8e-14 (`data/gpu-hashes-anc-on.log`: M0
39.4 s, M1 41.9 s, with another process on the machine). Clocks read after each grid sync split
a block into 135 us of network, 92 us of groups and 80 us of rows. Each block runs 28 group
steps, 5,263 closed forms, no per-pair quadrature and 8 KC spikes. At 128 registers, where the
kernel spills 196 B instead of 2,988 B, the split stays 94 and 102 us. The rule is latency-bound:
a few threads each walk a chain of f64 transcendentals while the grid waits. Part B's plan gives
the rule its own frame, and a rule batched over the sweep's window turns the sum of each block's
slowest thread into one slowest thread.

Part B's S0, 2026-09-18, `python -m learn2fly.validation.gpu_probe --rows s0` on today's kernel
(`data/gpu-rows-s0.log` and `.json`). The rows are kernel time per brain per simulated second,
2 s after the baseline, no rule. The circuit is 19A's at `REST_LEVEL` under tonic drive.

| Row | ms per brain-second | Real-time multiple |
|---|---:|---:|
| Circuit, 1 brain | 15.8 | 63x |
| Circuit, 12 / 24 / 96 brains | 4.02 / 3.23 / 2.86 | 249x / 309x / 350x |
| Whole brain at rest, 1 / 8 brains | 49.4 / 35.8 | 20x / 28x |
| Whole brain under sugar, 1 / 8 brains | 71.7 / 45.0 | 14x / 22x |

A cooperative `grid.sync` costs 0.59 us at 84 x 1024 and 0.92 us at 336 x 256, and a counter
barrier the same. A 64-bit reduction runs at 6.4e10 per second over 8 MB of targets, 4.0e10 over
32 MB, and 2.4e9 to 2.9e9 past the 64 MB L2. On 1,024 hot cells it runs at 3.9e10. A second run
moved the circuit rows by up to 10%.

Part B's S1, 2026-09-18: phase E walks `gpu.pushed`'s CSR of the edges a spike can push, the
graded gather carries its weights inline, and the unread modulatory state leaves the kernel.
`--hashes s1 --against s0` reproduces every spike record, strength, read and probe sum exactly
(`data/gpu-hashes-s1.log`). Rows from `--rows s1` (`data/gpu-rows-s1.log`):

| Row | S0 | S1 |
|---|---:|---:|
| Circuit, 1 brain | 63x | 98x |
| Circuit, 12 / 24 / 96 brains | 249x / 309x / 350x | 379x / 453x / 470x |
| Whole brain at rest, 1 / 8 brains | 20x / 28x | 22x / 37x |
| Whole brain under sugar, 1 / 8 brains | 14x / 22x | 15x / 24x |
| Pinned slices, M0 / M1 / each twin | 32.3 / 33.6 / 13.0 s | 29.4 / 30.7 / 10.1 s |

The circuit at 24 brains takes 95 us per block, under the plan's 103 us gate. The whole brain
moves little because only 2.6% of its edges are dead.

Performance A2's bulk pass, 2026-09-18, the same machine. A coarse launch, one the session would
not chunk, runs the network frozen and the kernel replays the rule over its spike record after it
(`gpu._replay`, `replay_groups` and `replay_rows`); `auto` takes that path on every such launch
and keeps the phase inside the launch for the 2 ms heads. The intervals split where the host's
event loop splits them, so the strengths match the host rule to 1e-9 on both rules with M2's
protection, tag and latent (`tests/test_rule_device.py`). `gpu_probe --rule-cost`
(`data/gpu-rule-cost-bulk.log`), 30 s of tonic stream at twelve individuals:

| Rule path | Wall | The rule's own share |
|---|---:|---:|
| Frozen | 1.24 s | |
| Host | 3.82 s | 2.58 s |
| Kernel, a phase every block | 4.31 s | 3.07 s |
| Bulk replay | 2.39 s | 1.15 s |

Profiled in one process, the bulk's 1.15 s is 0.86 s in the replay kernels, 0.09 s building the
event lists on the host and 2 ms in the finish. The replay is latency-bound in the group chain:
one transduced interval costs about 100 us of a lone thread on this card (`rule_advance` over
8,313 pairs at once takes 85 to 135 us), and the longest (group, run) chain walks 3,325 events,
its members' spikes included, against 923 doses. The next cut is a doses-only group chain whose
epoch table carries D, G and IP3 at each grid time, so a row evaluates its own spike times from
the nearest entry in parallel; about 4x on the replay, a few seconds of the 19A arm.

`--hashes bulk --against coalesce --read-tol 1e-9` (`data/gpu-hashes-bulk.log`): spike records
identical on all four slices, both twins identical in every hash, read and probe sum, and the
live slices' reads within 2.7e-13 of the host rule's, their strength hashes differing by the
device's libm. Walls: M0 28.6 s to 19.1 s, M1 31.1 s to 20.6 s, each twin 9.7 s to 10.0 s.

The 19A candidate arm at twelve individuals, `python -m learn2fly.learning.benchmark --blocks
stream --arms candidate`, takes 467 s against the recorded 1,387 s, which predates A1, the
fixed-point sums, S1 and this pass (`data/benchmark-19a-bulk.log`; the run's tables were not
kept, the bundled 19A tables stand). Every metric of the candidate's table and every verdict line
reproduces the recorded arm's to the printed three decimals, as 9R found for the fixed-point sums
alone. Keeping the rule resident between experiences is not worth a path: an M0 slice uploads
its rule in 8.0 ms and downloads it in 3.7 ms per experience, 0.5% of the slice, with the
replay and finish kernels excluded from the copy's clock.

Part B's S0, the census and the spill gate, 2026-09-18. `--rows s0b` (`data/gpu-rows-s0b.log`)
reads the circuit at 1 / 12 / 24 / 96 brains at 85x / 379x / 455x / 484x and the whole brain at
rest 20x / 37x and under sugar 16x / 23x at 1 / 8 brains, within the 10% drift between
processes, and adds the whole brain's share of lanes one delay block leaves exactly where it
found them, in f32 at one brain: 88.2% at rest after 2 s, 59.8% under sugar and 65.6% at rest
2 s after it (the plan's f64 census on the host read 78.6, 66.2 and 58.4). ptxas: `step_loop`
holds 80 registers with 2,988 B of spill stores in f32 and 3,060 B in f64, and every rule kernel
spills 0 bytes at 122 to 188 registers; `tests/test_gpu.py` pins both.

Run-fastest probes and drive, 2026-09-18: `v_out` is `[P][t_out][B]`, `g_out` `[P][4][t_out][B]`
and `drive_g` `[driven][T_max][B]`, so the lanes over one cell's runs touch contiguous words and
the transpose moves to the host's readback. `--hashes coalesce --against s1b` is identical in
spikes, strengths, reads and probe sums. In one warm process at 12 brains, 1 s launches
alternately plain and probing 150 cells, the probes cost 16.8% of the kernel before and 3.7%
after (medians of five pairs). `--rows coalesce` reads that overhead at 2.9%. The absolute rows
drift about 10% between processes, which is why the row measures inside one.

Part B's S3 and S4, 2026-09-19, one kernel: the inbox schedule, the PLAIN and FULL lanes and
the sleep shipped together, since S2's lane split has no home without the inbox
(`docs/plans/2026-09-18-part-b.md`). `--hashes s4e --against bulk` reproduces every pinned
slice's spikes, strengths, reads and probe sums exactly, and `L2F_AWAKE=1` (every lane
integrated every block) gives the same bytes again (`data/gpu-s4e-validation.log`,
`data/gpu-s4c-validation.log`). The wider
tier-2 matrix against the S1 kernel (`learn2fly.validation.gpu_matrix`, its reference run from
a worktree at 287079e with its own extension cache) is byte-identical on sixteen workloads: the
whole brain at rest and under sugar at 1 and 8 brains with a continued launch each, the circuit
at 1, 12, 24 and 33 brains, 1.0 ms launches (shorter than the delay), mid-block launches, a grid
capped at 42, and a 300-run fork under a cue (`data/gpu-matrix-s4d.log` against
`data/gpu-matrix-old.json`). That last row is there because the 19A arm found two faults the
rest missed, both past the CTA's 512 threads (gpu-findings.md). Tier 1 is green: `tests/test_gpu.py` (20) and
`tests/test_rule_device.py` (27), the f64 split-session and windowed checks now within 1e-12,
since f64 sums land in the atomics' order. Rows from `--rows s4e` (`data/gpu-rows-s4e.log`):

| Row | S0 | S1 | S3 + S4 | Plan's target |
|---|---:|---:|---:|---:|
| Circuit, 1 brain | 85x | 108x | 119x | 300x |
| Circuit, 12 / 24 / 96 brains | 379x / 455x / 484x | 397x / 478x / 475x | 711x / 1,238x / 1,606x | 250x |
| Whole brain at rest, 1 / 8 brains | 20x / 37x | 23x / 39x | 77x / 195x | 100x |
| Whole brain under sugar, 1 / 8 brains | 16x / 23x | 18x / 28x | 58x / 13x | 100x |
| Pinned slices, M0 / M1 / each twin | 32.3 / 33.6 / 13.0 s | 29.4 / 30.7 / 10.1 s | 14.7 / 15.7 / 6.3 s | |
| 150 probed cells at 12 brains, overhead | 4.2% | 2.9% | within the noise: -2%, 4%, 10% in three runs | |

The batched rows pass the plan's targets and the single-brain rows do not, for a reason the
plan's cost model missed: a block is a chain of dependent memory round trips of about 0.7 us
each, not a sum of issue slots. `gpu.split` reads CTA 0's clocks per block on the whole brain
at one brain at rest: scan 3.5 us, the list's barrier 0.9, the lanes 6.3, the scatter 7.3 and
the closing barrier 3.8, 21.9 us for 20,700 active lanes, where the plan projected 5.0. A lone
lane's 18 steps cost 2.9 us on their own, the fixed point of the design's latency, so 300x on
the circuit at one brain (6 us a block) is out of this design's reach; the batched rows are
issue-bound and scale as the plan projected. Eight brains under sugar regressed from 28x to 13x:
337,000 active lanes a block touch about 100 MB of inbox lines, past the 64 MB L2, so the
reductions run at the S0 microbenchmark's DRAM rate (2.4e9 a second) and the lanes' reads and
clears with them; a compact per-lane inbox that touches one line a lane is the open experiment
for that row. The path from the first byte-identical draft (whole brain at rest 55x, sugar
34x, circuit at one brain 71x, probed overhead 60%) to these rows is in
`docs/simulation/gpu-findings.md`: the per-lane flag read that serialized every block on one
L2 line, spills sent to L2 by the shared allocation, the branch-free step, the unrolled loop
that thrashed the instruction cache, the chunk counter that balanced nothing, the global
active-lane list that does, and the phase clock that timed itself.

S5, the same day: `session.Session.run` draws a batch's rasters on a thread pool, exact by
construction (one generator per run); twelve 30 s tonic rasters take 0.08 s against 0.28 s
serial. The 19A candidate arm at twelve individuals, `python -m learn2fly.learning.benchmark
--blocks stream --arms candidate`, takes 330 s (`data/benchmark-19a-partb.log`) against 437 s
for the S1 kernel run from its worktree in the same session and the 467 s recorded after the
bulk pass; 10% short of the plan's 5 min, with the host's rule and replay now the larger share.
Every metric and verdict line reproduces the S1 kernel's arm; the first run of this arm did
not, which is how the two width faults above the CTA's 512 threads were found (gpu-findings.md).

A3, 2026-09-19: the live individuals and their frozen twins run in one 24-run session
(`benchmark.rule_at(twin=True)`). The twin is the rule's second half of replicates with
`Rule.live` False, which the host loop, the kernel's rule phase, the bulk replay and the finish
skip, so its strengths and efficacy hold their start while it takes every launch beside its
individual on the same rasters. A probe fork wider than a launch, 22 cues at 24 runs, runs as
two forks from one state. The arm takes 302 s (`data/benchmark-19a-a3.log`, from a worktree
at this change alone) against S5's 330 s, every metric, table and verdict line identical to
S5's log. The pinned slices are unchanged in bytes and walls (`--hashes a3 --against s4e`),
since a rule that is wholly live or wholly frozen takes the path it took, and
`tests/test_rule_device.py` holds a mixed batch bit for bit against its two separate sessions
on the bulk, per-block and host rule paths for both rule families.

The compact inbox, 2026-09-19, the open experiment the S4 rows named. A sugar block at eight
brains delivers 342,585 events from 2,048 spikes onto 107,432 lanes at 303,805 distinct (lane,
step, route) entries, and L2 allocates by 128 B line, so the dense inbox's 288 B per lane spread
those entries over some 200,000 lines a parity, past the 64 MB L2 with the state; the lanes read
their entries from DRAM at 805 us a block. Of the touched lanes 88.6% carry at most six entries
under sugar and 93.3% at rest (`--rows` census scripts, kept out of the tree). Each lane now
owns a 64 B line per parity (`batch.h` `front`): a keys word of six 6-bit (step, route) keys
claimed by CAS in arrival order and a sum behind each; a seventh key spills to the dense entry,
flagged in the mask's low bits, and a bitmap bit per lane tells the scan the lane has input.
Every sum is still an order-free int64, and which place a key lands in changes no sum. The lane
reads its line with its state and walks a 3-bit slot table per route through the steps; the
spill's entry sits behind a branch a warp skips unless one of its lanes spilled. `--hashes inbox
--against s4e` and `gpu_matrix inbox --against s4d` are byte-identical on every slice and all
sixteen workloads (`data/gpu-hashes-inbox.log`, `data/gpu-matrix-inbox.log`); tier 1 is green
with both f32 lanes at 0 spill bytes, and `tests/test_gpu.py` holds a cell taking forty keys in
one block against the CPU on both kernels. Rows from `--rows inbox` (`data/gpu-rows-inbox.log`):

| Row | S3 + S4 | Compact inbox |
|---|---:|---:|
| Circuit, 1 brain | 119x | 119x |
| Circuit, 12 / 24 / 96 brains | 711x / 1,238x / 1,606x | 775x / 1,143x / 1,376x |
| Whole brain at rest, 1 / 8 brains | 77x / 195x | 72x / 181x |
| Whole brain under sugar, 1 / 8 brains | 58x / 13x | 53x / 52x |
| Pinned slices, M0 / M1 / each twin | 14.7 / 15.7 / 6.3 s | 14.4 / 15.4 / 6.0 s |

The 19A candidate arm on this kernel takes 297 s (`data/benchmark-19a-inbox.log`), every line
identical to the record apart from the wall. The L2-bound row is 4x faster: a sugar block at
eight brains went from 1,086 us to 273 us, its
lanes from 805 to 101 us and its scatter from 221 to 69 us; the barrier, 77 us, now carries the
scatter's imbalance, the next cut there. The other rows sit 0 to 9% under S4 on the whole brain
and the circuit at 24 brains, within the 10% drift between processes on the single-brain rows
and consistent in sign, and 14% under it on the circuit at 96 brains, which is issue-bound and
pays the slot table's shifts and compares per step. The first build cost more: a bitmap word
read by every thread queued on the few L2 slices that hold the 20 KB array, 36 us of scan a
block at eight brains at rest against 19 before, and the spill's dense address computed every
step took the 96-brain circuit to 1,315x; one word per warp shuffled and the spill behind a
warp-uniform branch gave the rows above. The lane's register budget is the other cost, in
gpu-findings.md: the inbox's table and flags took the PLAIN lane from 72 to 80 registers and the
FULL lane to the 128 cap before the flags moved into the table and the block's constants into
shared memory.

## Step 14, the teacher

Step 14, 2026-09-19, one RTX 5080 with no other agent, on part B's kernel, twelve individuals
unless labelled. The light adds nothing to an arm's wall, 333 s against the clamp's 338 s, since
the kernel already carries every DAN's membrane; the bracket arms at 13A's level cost more,
since MBON05 at 41 spikes per odour fills the inbox.

| Run | Wall | Evidence |
|---|---:|---|
| `python -m learn2fly.learning.teacher --blocks census`, six seeds on the whole brain | 32 s | `data/teacher-14.log` |
| `--blocks calibrate`, 108 keyed pairing trials of six brains, head only | 33 s | `data/teacher-14.log` |
| `--blocks launch`, both routes | 61 s | `data/teacher-14.log` |
| `--blocks responses`, ten sequences of eight trials at six individuals | 153 s | `data/teacher-14.log` |
| `--blocks stream`, eight arms with their twins | 3,271 s; 333 to 352 s a rule arm, 362 and 395 s M2-both, 428 and 561 s the bracket | `data/teacher-14.log` |
| `--blocks diagnose`, four reward episodes at twelve individuals | 53 s | `data/teacher-14-diagnose.log` |
| `--blocks stream --seeds 2`, the smoke | 1,149 s | `data/teacher-14-smoke.log` |
| `python -m pytest tests/test_teacher.py`, 8 tests | 5 s | the light, its count, the solve, the hops, the window, the arms |

## Review at 805d24d, 2026-09-19

The [review record](research/validation/research-review-2026-09-19.md)'s runs, one RTX 5080.

| What | Wall | Evidence |
|---|---|---|
| `python -m learn2fly.validation.heldout --seeds 6` on the 113-condition set | under a minute with the graph load | `data/heldout-contested.log`; mean balanced accuracy 0.530 on five seeds and 0.510 on one |
| `python -m pytest tests`, 422 tests, the card present | 589 s | `data/tests-review-19.log`; 422 passed, 28 Brian2 deprecation warnings; the 2 new ones in `tests/test_lif.py` and `tests/test_heldout.py`, the pool spawned |
