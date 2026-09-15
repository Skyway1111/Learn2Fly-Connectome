# Benchmarks

Timings and parity results belong to the named historical model and workload. The session
and kernel semantics they ran under are in the
[simulation reference](docs/simulation/state-and-integration.md).
Documentation changes do not constitute new performance measurements.

Machine: 16 cores, 32 GB RAM, Python 3.14, numba 0.64. Full traced MaleCNS graph, 165,122 neurons,
25,563,197 edges, dt 0.1 ms.

| what | wall s per simulated s | activity | command |
|---|---|---|---|
| `lif.run`, sugar 100 Hz trial, gain 0.49 | 0.38-0.40 | 0.2% of neurons spike | `python reflexes.py` before the pool, row "sugar trial wall s per simulated s" |
| `lif.run`, sugar trial at `PARAMS`, one process, 14 / 8 / 4 / 2 / 1 threads | 0.50 / 0.63 / 0.68 / 1.05 / 3.17 | 1.7% | thread scan, 2026-09-12; delivery is serial and the integration pass barriers every step |
| `parallel.run_many`, 7 identical sugar trials at `PARAMS`, 7 workers x 2 threads / 4 x 3 / 2 x 7 / 1 x 14 | 0.42 / 0.51 / 0.50 / 0.55 aggregate | 1.7% | pool scan, 2026-09-12; seven concurrent 2-thread runs each take 2.8x longer than one alone: memory bandwidth on the delivery pass is the CPU ceiling |
| `reflexes.measure`, 7 trials, 7.15 s simulated, pooled | 0.48 (3.4 s) against 0.58 (4.1 s) sequential | 1.7-4% | `python reflexes.py`, row "measure wall s per simulated s, pooled" |
| `heldout.score`, 117 runs, 73 s simulated, pooled | 37-38 s against 55-61 s sequential | | `python heldout.py --seeds 2` |

GPU, `gpu/kernel.cu` on the RTX 5080, 2026-09-12, the seven gate trials at `PARAMS`, 7.15 s
simulated per candidate. Command: `python -m pytest tests/test_gpu.py` for parity, the probe in
`tests/test_gpu.py`'s trials via `gpu.run_many` for the times.

| what | wall | against | notes |
|---|---|---|---|
| one candidate, 7 trials, f32 | 0.79 s | 3.4 s CPU pool, 5.0 s sequential | fixed per-block costs dominate at width 7 |
| one candidate, f64 (parity mode) | 3.5 s | | fp64 is 1/64 rate on a consumer GPU |
| 32 or 64 candidates, f32 | 0.16 s per candidate | 3.4 s CPU pool: 22x | 448 runs in one launch, 10 s |
| 32 or 64 candidates, f64 | 0.45 s per candidate | | 2.9x f32 |
| `heldout.score`, 117 runs, one seed | 4 s | 38 s pool | `python fit.py`, "held-out wall" |
| `python reflexes.py`, real + 2 nulls, 3 seeds | 56 s | 70 s pool, 95 s before it | load 16 s and null builds 7 s are most of it |
| `python fit.py`, validation only, 3 wirings | 60 s | 5 min pool, 8 min before it | |
| `fit.fit`, 300 TPE trials on the real wiring, 32 candidates per batch | 68 s | 1,685 s CPU pool | reached objective 0 at trial 275; `python -c "import fit; ..."` on a scratch `fit.DB` |

A full step-3 `python fit.py` from empty studies was three such fits plus validation, about 5 min.

Step 5, 2026-09-12, the same kernel with the depression resource `x` and the ring factor in the
state and one scale column per candidate. Command: `python -u fit.py > data/fit-step5.log`,
"trials ran in" lines; `python reflexes.py`, last line and the "measure wall" rows.

| what | wall | notes |
|---|---|---|
| `measure_many`, 32 candidates x 3 seeds, f32 | 0.15 s per candidate per seed | 600 trials x 3 seeds in 269 s; the state grew by one (n, B) array and the ring by one factor per slot, within noise of step 4's 0.16 s |
| `fit.fit`, 600 trials, seed-averaged over 3 seeds | 269 s real, 302 s mixed null, 298 s within-type null | the null walls include two probes run beside them |
| `python reflexes.py`, real + 2 nulls, 6 seeds | 76 s | load 12 s, 12 null builds 41 s, 18 `measure` calls 0.07 s per simulated s each |
| `heldout.score`, 117 runs, one seed | 4 s | unchanged |
| `python fit.py`, validation only, 3 wirings x 6 seeds plus the ablation | 109 s | 60 s at step 3 for 3 seeds; a fresh 600-trial fit adds about 5 min per wiring |
| `fit.fit`, 600 trials on the signed graph (step 6), per wiring | 269 s real, 279 s mixed null, 263 s within-type null | `data/fit-step6.log`; the sign fix changes no cost |
| `python reflexes.py --gain G`, real + 2 nulls, 6 seeds, the encoder's 1,276 ms loom trial | 79-92 s for G 0.7-1.0 | `data/reflexes-encoder-gain*.log`; 7.78 s simulated per candidate; the bitter trials at 250k spikes are the cost, and they need `gpu.EV_CAP` 2^28 at width 32 |

Per-step design before blocking, at 63 runs: integration 0.28 ms per step at about 740 GB/s,
bandwidth-bound; the reset and forced loops 0.27 ms because every thread looped over every
run; three grid syncs 0.016 ms. Blocking `delay` steps per pass and one block per (run, step)
pair for the event build is what moved a candidate from 0.43 s to 0.16 s.

| `connectome.load()` | 16 s once | | `python reflexes.py`, first line |
| `connectome.rewired(seed)`, full graph | 3.2 s per seed, 3.9 s with `within=type` | | `python reflexes.py`, null provenance lines |
| Whole gate, 3 seeds, real + 2 nulls, 21 s simulated per wiring | 74 s at gain 0.49 | | `python reflexes.py`, last line |
| `fit.py`, 300 TPE trials on one wiring, 7.15 s simulated per trial | 1,685 s real, 1,539 s mixed null, 2,080 s within-type null | 5-20 s per trial; a saturated candidate hits `SPIKE_CAP` in about 60 s | `python fit.py`, "trials ran in" lines, 2026-09-12 |
| `heldout.score`, 114 conditions, one seed, 73 s simulated | 55-61 s | | `python fit.py`, "held-out wall" lines |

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
`reflexes.trials` at gain 0.02), `python reflexes.py --no-null`.

| what | wall | notes |
|---|---|---|
| one candidate, 7 trials with the baseline, f32 | 4.8 s | 0.34 s per simulated s against 0.11 for the current-based kernel at step 5: an exp per neuron per step and two conductance accumulators |
| the same before the sparse raster | 54 s | `_raster` drew a uniform per cell per step, 577M for the spontaneous drive; a constant-rate stimulus now draws counts then distinct steps |
| `fit.fit`, 32 candidates x 3 seeds | about 5 min | 3 launches of 224 runs, 3,136 simulated s each; 600 trials would be 2 h per wiring, so step 8's fit runs 200 |
| `python reflexes.py --no-null`, 6 seeds | 54 s before the sparse raster | load 16 s |

Step 9, 2026-09-13, the kernel with the slow state `gb`, the two route weights per edge and
the baseline rule: every run carries five times its slowest time constant of spontaneous
drive before its trial, 4,721 ms at `PARAMS` (its `tau_rec` 944 ms) and 4,465 ms at the class
defaults (the ORN depression's 893 ms), against 1,000 ms at step 8. Commands:
`python reflexes.py` (`data/reflexes-9c.log`), `python -m pytest tests/test_gpu.py`,
`python operating.py --grid --seeds 6 --eta 0.1`.

| what | wall | notes |
|---|---|---|
| one candidate, 7 trials with the 4.7 s baseline, f32 | 0.77 to 0.87 s per simulated s | measured with a second GPU process running; the step-8 figure was 0.34 at a 1 s baseline and a near-silent brain, this brain rests at 0.19 Hz with the antennal lobe's LNs at 52 Hz |
| `python reflexes.py`, 6 seeds with both nulls | 200 s | load 16 s; the nulls rebuilt per seed |
| `tests/test_gpu.py`, 9 tests | 602 s | 300 s before the baseline rule; the full-graph parity runs carry the longer baseline |
| one controller iteration, 24 full-graph runs of 5.2 to 5.7 s | 60 to 110 s | the mixture over six seeds; a grid gain cycles in 9 to 19 iterations, the six-gain pass 1,975 s |
| the antennal-lobe experiment, three mechanisms, six gains, three seeds, with the Bhandawat prediction | 564 s | 3,783 cells; the transform one glomerulus per launch so each run keeps the full record cap |

Step 9 reopened, 2026-09-14, the kernel with the reset that keeps the conductances, the
terminal mask, the leak rule and the masked background draw; the sensory afferents are
terminals, so a gate trial at the class defaults rests near 0.003 Hz. Commands:
`python -m pytest tests` (`data/tests-9e.log`), `python data/run_9e.py 3`
(`data/operating-9e.log`), `python data/run_9f.py 6` (`data/operating-9f.log`),
`python build_routes.py` (`data/build-routes.log`).

| what | wall | notes |
|---|---|---|
| one candidate, 7 trials with the 4.5 s baseline, f32, the brain at rest | 0.71 to 0.78 s per simulated s | the gate at 1/2 of the physiological gain, six seeds, real and both nulls; a quiet brain against step 9's 0.77 to 0.87 with the LNs at 52 Hz |
| `python reflexes.py`, 6 seeds with both nulls | 180 s | load 16 s |
| `python -m pytest tests`, 52 tests | 660 s | the Brian2 oracle and the f64 parity runs are most of it |
| the lobe alone, three mechanisms, six gains, three seeds | 128 to 143 s | 3,783 cells; the transform adds 90 s per mechanism and gain |
| the static read, eight gains, three seeds | 160 s | the censored trials at the physiological gain run to their cap |
| `python build_routes.py` | about 4 min | streams the 942 MB Matrix Market matrix in 5M-row chunks, CPU only |

15a phase A, 2026-09-14, the kernel with the second release resource `x2`, the slow excitatory
state `gs`, the resources started at their steady state and the state carried between
launches: the baseline is five times the slowest postsynaptic constant, 1,000 ms at the class
defaults against 4,465 ms before, and the gate at the frozen gain is unchanged within its seed
spread (`data/reflexes-15a-A-gain0.0565.log` against `data/operating-9f.log`). Commands:
`python reflexes.py --gain 0.0565 --no-null --seeds 6`, `python -m pytest tests`
(`data/tests-15a-gpu.log` for the GPU file).

| what | wall | notes |
|---|---|---|
| one candidate, 7 trials with the 1 s baseline, f32, the brain at rest | 0.40 s per simulated s | 0.71 to 0.78 before phase A: the same brain, 3.5 s less baseline per trial and two more state arrays |
| `python reflexes.py --no-null`, 6 seeds | 39 s | load 12 s; 180 s with both nulls before |
| `python -m pytest tests/test_gpu.py`, 11 tests | 489 s | the f64 parity runs with both slow routes and the session split |
| the CPU files, 46 tests with the Brian2 oracle | 39 s | 660 s for the whole suite before: the oracle's run is 1.3 s simulated instead of 4.8 |
| `python physiology.py` at the frozen model, 6 seeds | 375 s | about an hour before phase A (`data/physiology-15a-B.log`) |
| `python reflexes.py`, 6 seeds with both nulls | 140 s | 180 s before |
| `python kenyon.py` | about 4 min | the 27 probed runs in one launch |

15a and 10a, 2026-09-14, the model with the two-component ORN synapse at its own gain and the
gate with the odour trial (`data/reflexes-15a-C.log`, `data/operating-15a-*.log`,
`data/kenyon-10a-*.log`).

| what | wall | notes |
|---|---|---|
| `python reflexes.py`, 8 trials, 6 seeds, both nulls | 153 s | 0.43 s per simulated s per candidate |
| `python operating.py --static --seeds 3` | 97 s | eight gains, no trial censored |
| `python operating.py --seeds 3`, four mechanisms over six gains with Kazama's 4.5 s probe | 75 s | one probe graph per subgraph; a graph per job ran an hour (TRAPS.md) |
| `python operating.py --transform fast --transform all --fraction 0.5 --seeds 3` | 98 s | |
| `python kenyon.py --circuit --odours` | 33 s | 16,157 cells, 300 one-KC runs and 5 odours in three launches |
| `python kenyon.py --compartments --odours` | 35 s | 16 APL nodes |
| `python build_mb_synapses.py` | 32 s | streams the 2.97 GB feather in 1,893 batches |

Step 1 instruments, 2026-09-14. Both kernels carry three pending arrays and accept continuous
light conductance. Logs carry model identities. CUDA cache: `data/torch_extensions`.

| What | Wall | Evidence |
|---|---|---|
| Complete suite, 70 tests | 579 s | `data/tests-step1.log`; CPU, f64, f32, Brian2, sessions, CPU pool; 28 Brian2 deprecation warnings |
| `python operating.py --seeds 3` | 91 s | `data/operating-step1.log`; 86 s inside main, 24 lobe configurations, paired DM6 voltage and isolated VM2 current |
| `python kenyon.py --apl-only`, 1 s light | 31 s | `data/kenyon-step1-full.log`; six graded-light conditions |
| Same, `--circuit` | 25 s | `data/kenyon-step1-circuit.log` |
| Same, `--compartments` | 26 s | `data/kenyon-step1-compartments.log` |
| `python reflexes.py`, six seeds and both nulls | 152 s | `data/reflexes-step1.log`; 13 of 17 real checks pass on every seed |

Step 2, 2026-09-14. The PN's fast decay a per-family field on both kernels, probes writing
the four conductances beside `v` (five times the probe traffic; no measurable cost on the
gate), the Kazama preparation on the lobe.

| What | Wall | Evidence |
|---|---|---|
| `python build_kazama.py` | about 10 s | five trace panels, three bar panels, the overlay |
| `python kazama.py --seeds 3` | 25 s | `data/kazama-step2.log`; the lobe, 3 x 3 s, 16 probed PNs |
| `python operating.py --seeds 3` | 71 s | `data/operating-step2.log` |
| `python operating.py --transform fast --transform all --fraction 0.5 --seeds 3` | 82 s | `data/operating-step2-transform.log` |
| `python reflexes.py`, six seeds and both nulls | 150 s | `data/reflexes-step2.log`; 0.37 to 0.42 s per simulated s per candidate, 0.79 on the first with the CUDA build |
| `python -m pytest tests`, 77 tests | 588 s | `data/tests-step2.log`: 76 passed; the GPU baseline test was red on a seed-dependent assertion (a KC probe with no PN spike in its trial), its probe moved to a sugar relay and the test rerun green in 34 s; the Brian2 oracle carries a per-neuron fast decay, f64 parity covers `Spikes.g` |

Step 3, 2026-09-14, Gouwens' cable in numpy (`pn.py`): 3,693 segments, backward Euler at
0.05 ms with a sparse LU per step. Command: `python pn.py`, `data/pn-step3.log`.

| what | wall | notes |
|---|---|---|
| `pn.load`, the hoc morphology parsed and discretised | 1.1 s | |
| one 150 ms unitary, free or clamped | 4 s | 3,000 sparse solves |
| `pn.frame_rows`, one local decay | 12 s | three secant solves, the free, the clamp and the mini |
| `pn.reduce`, the two capacitances by Nelder-Mead | 5 s | 3,000-step Python loops |
| `pn.probe`, the lobe for 3 seeds x 3 s with 16 cells probed | 25 s | the GPU, one launch |
| `pn.probe_reads`, 16 cells x 3 seeds x 3 mechanisms offline | 20 s | 30,000-step Python loops |
| `python kazama.py` at the re-pinned synapse | 22 s | `data/kazama-step3.log` |
| `python operating.py` | 69 s | `data/operating-step3.log` |
| `python operating.py --transform fast --transform all --fraction 0.5 --seeds 3` | 83 s | `data/operating-step3-transform.log` |
| `python reflexes.py`, six seeds and both nulls | 146 s | `data/reflexes-step3.log` |
| `python physiology.py` | 386 s | `data/physiology-step3.log` |
| `python -m pytest tests`, 83 tests | 548 s | `data/tests-step3.log`: all passed |

Step 1 of the learning roadmap, 2026-09-14: the kernel deduplicating a driven cell's forced
spike against its own crossing, the censored-state sentinel on both backends, and the
gamma-4 circuit on `kenyon.mushroom_body`, 16,157 cells.

| What | Wall | Evidence |
|---|---|---|
| `python conditioning.py`, six seeds | 69 s | `data/conditioning-step1.log`; the census, 5 light levels and the commanded arm, 12 range-scan patterns, 4 efficacy levels, 6 APL arms, and 7 protocol trials of 25 s |
| `python build_mb_synapses.py` with positions and compartments | 28 s | `data/build-mb-synapses.log`; 32 s before, one cKDTree query over 1.13M gamma-lobe synapses |
| `python -m pytest tests`, 90 tests | 590 s | `data/tests-step1-learning.log`: all passed; the f64 GPU parity runs and the Brian2 oracle are most of it |

Step 2 of the learning roadmap, 2026-09-15: both kernels carrying a per-run efficacy column
on the plastic edges, null when no run is plastic; the rule's exact event loop between
launches; the compartment tiling over three neuropils.

| What | Wall | Evidence |
|---|---|---|
| `python learning.py`, six seeds | 1,234 s | `data/learning-step2.log`; 8 blocks, about 40 branches of 100 to 175 s simulated on the 16,157-cell circuit, the pairing trials in 50 ms launches |
| `python learning.py --fit` | about 2 min | `data/learning-fit.log`; 56 grid points by 36 rasters by 340 pieces through the rule alone, no network run |
| `python reflexes.py --no-null --seeds 6` | 39 s, 0.34 s per simulated s per candidate | the gate's wall with the null plastic column, against 39 s and 0.40 at 15a phase A: the column costs nothing |
| `python conditioning.py`, six seeds | 68 s | `data/conditioning-step2.log`; the frozen pins reproduce at the final tree, the log line-identical to step 1's outside the identity lines |
| `python build_handler.py` | about 5 s | ten panels and four traces, three overlays |
| `python build_mb_synapses.py` | 29 s | `data/build-mb-synapses.log`; three trees instead of one |
| `python -m pytest tests`, 100 tests | 625 s | `data/tests-step2-learning.log`: all passed; the plastic parity run adds 40 s |

Step 3 of the learning roadmap, 2026-09-15. Bounded compartment strengths and event-ordered
maps use the existing kernels. The chosen pairing and tonic-head launch length is 2 ms.
Sessions prepare the intrinsic GPU table once per experience, retaining per-launch efficacy.

| What | Wall or allocation | Evidence |
|---|---|---|
| `python build_mb_synapses.py` | 29 s | `data/build-mb-synapses-step3.log`; CRE added, every gL label identical |
| Gain refit, after graph load | 5.7 s | `data/learning-fit-step3.log`; exact two-gain replay and four ceilings |
| Kinetic scan, after graph load | 20.4 s | `data/learning-scan.log`; 20 six-seed refits |
| Full-compartment 60-minute rest, after graph load | 202.5 s | `data/learning-rest.log`; six Poisson rasters, three starts, separate fitted equilibria |
| `python conditioning.py` | 60 s | `data/conditioning-step3.log`; frozen pins reproduced after the sparse-raster fix |
| `python -m pytest tests`, 107 tests | 545.84 s | `data/tests-step3-learning.log`; all passed, 28 Brian2 deprecation warnings |
| Final mixed-length, table, cap, and small-graph GPU checks | 25.99 s | `data/tests-step3-gpu-final.log`; four tests passed |
| `python reflexes.py --no-null --seeds 6` | 32 s; warm 0.241 to 0.248 s per simulated s per candidate | `data/reflexes-step3-learning.log`; the same four physiological check categories miss |
| Constant raster, 500 cells over 2 s | 80.53 MB to 0.53 MB peak allocation | `data/learning-performance.log`; identical spike-raster hash |
| Intrinsic table, 16,157 cells | 35.06 ms construction per launch becomes once per experience | Same log; identical float32 table hash and f64 split-session parity |
| `python learning.py`, six seeds, 2 ms heads | 2,136 s | `data/learning-step3.log`; all 11 blocks ran, 67/73 bounds held, no run censored; exit 1 records the six declared misses |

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
wait on the RTX machine; `python gpu_probe.py` is milestone 2's instrument.

Step 4 of the learning roadmap, 2026-09-15. The transduction path of `plasticity._advance`
integrates the drives by Gauss-Legendre with the saturable trace exact at every node, five
nodes on a full sub-interval down to two on a 2 ms launch's sweep, where the linear closed
form paid one evaluation; a spent trace returns to the closed form. `Rule.observe` runs its
replicates in parallel (`prange`), so six seeds cost one seed's wall on this machine. The rule
had become the report's bottleneck: 0.06 s per replicate-second sequential against the LIF's
0.047, because every 2 ms launch in a probed head sweeps all 18,000 pairs.

| What | Wall | Evidence |
|---|---|---|
| `python build_hige.py` | 3 s | `data/build-hige.log`; the S2 page extracted from the supplement PDF once |
| `python learning.py --candidates`, nine candidates | 20 s; 66 s before the parallel replicates and the adaptive nodes | `data/learning-candidates.log`; each refit, 17 rows, two tilings, 24 background draws, rests to 16 h; the table identical to four decimals |
| Gain refit, after graph load | 27 s; 96 s sequential | `data/learning-fit-step4.log`; 5.7 s at step 3 on the closed forms |
| Full-compartment 60-minute rest, after graph load | 190 s; 1,277 s sequential | `data/learning-rest-step4.log`; 202.5 s at step 3 |
| `python learning.py`, six seeds, 2 ms heads | 2,085 s; 4,015 s sequential with the per-launch sweep | `data/learning-step4.log`; 95/101 bounds, exit 1 for six declared misses; blocks 91, 162, 175, 142, 152, 27, 148, 127, 491, 478, 54 s, the tonic blocks half of it; the first run `data/learning-step4-attempt1.log` delivered 12 of 16 burst spikes |
| `python -m pytest tests`, 152 tests | 629 s at 148 tests | `data/tests-step4-learning.log`; all passed, 28 Brian2 deprecation warnings |
