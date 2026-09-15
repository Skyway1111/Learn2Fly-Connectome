# Traps

- **claude.ai share pages are not fetchable over plain HTTP.** The HTML is a JS shell and
  `/api/chat_snapshots/<id>` sits behind a Cloudflare managed challenge. Playwright with the local
  Chrome channel passes it. Intercept the `chat_snapshots` response. The payload strips tool-call
  inputs and attachment contents.
- **`/tmp` differs between Git Bash and Python on this machine.** Bash maps `/tmp` to
  `C:/Users/skywa/AppData/Local/Temp`. Python does not. Scripts use the full `C:/...` path.
- **The MaleCNS raw edge list is not the neuron graph.** 151.9M rows over 88M distinct bodies, of
  which 165,122 are traced neurons. Community "166,700" counts keep non-null superclass minus glia
  instead of `status == "Traced"`. `build_graph.py` uses Traced.
- **The Codex download UI needs Google login. The bucket behind it does not.**
  `storage.googleapis.com/flywire-data/codex/data/fafb/783/` serves anonymously.
- **The Shiu 2024 LIF gain was fit on FlyWire, not MaleCNS.** Every MaleCNS hobby project ports it
  unchanged. flybench found that a transmitter re-prediction alone halved the workable gain.
  Refit gain before trusting any MaleCNS spiking result.
- **The repo lint hook blocks `print` and backslash paths.** Throwaway probes put
  `# ruff: noqa: T201` at file top. All paths use forward slashes.
- **flybench's "no gain window on MaleCNS" does not hold on our graph, but the window is 3% wide.**
  Their MaleCNS came from the neuPrint export (176,422 bodies, edges >= 5, per-body NT with 10 of
  77 sugar GRNs glutamatergic). On the traced flat-file graph with `consensus_nt`, all 77 LB3 sugar
  GRNs are cholinergic and the Shiu LIF passes every reflex and returns to rest on 3 seeds for
  gains 0.48-0.495 only with Shiu's other constants. Step 3 replaced the one gain with `PARAMS`.
- **The alpha-synapse coupling term is `g * (a - b) * tau_s / (tau_m - tau_s)`**, with `a` and `b`
  the per-step membrane and synaptic decay factors, so `g * (a - b) / 3` for 20 and 5 ms. A 4x
  error here looks like a plausible but saturated brain (15% active, MN9 at 230 Hz), not like a
  bug. The Brian2 equivalence test in `tests/test_lif.py` pins it.
- **Giant Fiber is type `DNp01` in the flat annotations**, instance `DNp01(GF)_L/R`. The type name
  `GF` used by flybench and the Minecraft demo exists only in the neuPrint export.
- **LB1e is not a bitter GRN.** flybench's LB1 = bitter rule was written for LB1a-d. On our graph
  LB1e sends 143 synapses to the Shiu 2022 sugar second-order neurons and 23 to Scapula. Bitter
  set is LB1a-d (38 cells), sugar set is LB3a-d (77).
- **From gain 0.50 the LIF brain is bistable.** Some seeds fall silent after sugar ends, others
  lock into a 2.6 Hz network state with MN9 at 20 Hz for the rest of the run. The Minecraft gain
  0.65 and the anatomy-implied 0.553 both sit in this band. Per-seed quiescence after the
  stimulus finds the top of the gain window; one seed is not evidence.
- **A rewired null with a stable tie-break keeps a neuron's targets.** The CSR is (pre, post)
  ordered and 59% of edges weigh 1 or 2, so sorting by weight without a random key leaves each
  neuron's equal-weight edges contiguous and a block permutes them among themselves: 39% of
  null edges at `BLOCK` 100 are real edges while per-position `post` equality reads 1%. Measure
  overlap as null (pre, post) pairs in the real edge set, `edge_overlap`, never position-wise.
- **A null that starves the readout tests nothing.** A global permutation of `post` gave MN9
  674 of its 3,092 excitatory synapses and Giant Fiber 2,109 of 10,187. The gate prints each
  readout's excitatory in-synapses real vs null under every null; read it before any verdict.
- **An unweighted per-neuron percentile of in-strength change is blind to the neurons that
  matter.** 88% of neurons sit in weight-1 blocks that swap a 1 for a 1 and contribute a zero,
  so the p99 read 1.3% at `BLOCK` 1,000 while MN9 moved 12% and large inhibitory inputs 19%.
  `null_report` weights each neuron by its real in-strength; that statistic sets `BLOCK`.
- **`np.searchsorted` with 25M random queries takes 49 s, with sorted queries 1.6 s.** Sort the
  queries first. `np.unique` on 25M int64 takes 12 s where `np.sort` plus `np.diff` takes 0.4 s.
- **The numba integration pass barriers every 0.1 ms step, so 16 threads on 16 cores stall on
  any other load.** A browser using one core made the kernel 3-8x slower run to run. `lif.py`
  leaves two cores free: 0.38 s per simulated s against 0.59 with all 16 on the same load.
- **An objective scored at one stimulus seed overfits that seed.** The step-3 real-wiring best
  trial scores 0 at seed 0 and 2.0 at seeds 1 and 2: MN9 silent at 20 Hz sugar, GF at 4 spikes
  per loom, the network at 0.8 Hz after sugar ends. The gate at `PARAMS` is red on those three
  checks on seeds 1 and 2. A fit objective must average the validation seeds; seed 0 alone is a
  budget shortcut that costs the pinned parameters.
- **A type-preserving null is a weak null for a type-level assay.** The Shiu 2024 held-out
  assays activate or silence whole cell types and read a type, so `rewired(within=type)` keeps
  every type-to-type path they test, and it beat the real wiring on held-out mean on 3 of 3
  seeds. That says the exact per-cell wiring is not needed for those observables under this
  model. It is not proof the assays are blind to cell-level wiring, since nonlinear dynamics can
  tell input distributions apart at equal type totals, and the null also moves MN9's drive from
  3,092 / 291 to 1,168 / 2,215. Use the mixed null for the wiring claim, and a null that keeps
  per-neuron in- and out-strengths for the cell-level question.
- **Shiu's split-GAL4 pickle and Supp Table 3 disagree on case.** The pickle says `Asteroid`,
  the table `asteroid`. `build_heldout.py` matches lower-cased names.
- **Python block-buffers stdout when redirected, optuna logs to stderr.** A `fit.py` log shows
  every trial and none of the report until exit. Run `python -u` when tailing a long run.
- **The CPU kernel is memory-bandwidth bound, not core bound.** One run on 2 threads takes
  1.05 s per simulated second alone and 2.97 s with six others beside it. Seven 2-thread workers
  give 1.3-1.6x over one 14-thread run, not the 3.3x a thread scan predicts. `benchmarks.md`.
  More CPU processes will not make a fit fast; the GPU port will.
- **nvcc cannot compile `torch/extension.h` under MSVC 14.44.** `compiled_autograd.h` fails with
  "'std': ambiguous symbol", and `ATen/cuda/CUDAContext.h` pulls in `cusparse.h`, which the
  compiler-only toolkit install lacks. The kernel `.cu` sees no torch header at all
  (`gpu/batch.h` is raw pointers); `gpu/binding.cpp` does the tensor plumbing and takes the
  stream from `c10/cuda/CUDAStream.h`.
- **The CUDA installer's package names are not the documentation's.** `cccl_12.8` does not
  exist (it is `thrust_12.8`); one unknown name aborts the whole silent install with exit
  0xE0E00019 and no message. The winget wrapper fails the same way. Run the downloaded
  installer elevated with `-s nvcc_12.8 cudart_12.8 nvrtc_12.8 nvrtc_dev_12.8 thrust_12.8
  visual_studio_integration_12.8 -n`; the log under `%TEMP%/NvidiaLogging` lists every valid name.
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
- **Forced 100 Hz drive depletes a depressing sensory synapse to a few percent.** With
  `release` 0.5 and `tau_rec` 500 ms the sugar GRNs settle near `1 / (1 + release * f *
  tau_rec)` of their strength, about 4%, and the sugar subgraph makes 15 downstream spikes
  where it made 3,400 without depression. A parity test that pins its activity floor at the
  undepressed count fails for physics, not for a kernel bug; `tests/test_gpu.py` uses `release`
  0.1 with `tau_rec` 100 ms for the propagating case.
- **A size rule renormalises `gain`, so a gain range of 0.2-1.0 leaves out the feeding
  reflex.** With `size_power` 0.4, MN9's 3,092-synapse cell gets 0.42x the per-synapse
  strength of a 350-synapse median cell, and the taste path, which feeds at gain 1.0 with no
  margin, needs gain 2.0. The step-5 fit could not reach it and pinned a GF-only brain. Any
  rule that rescales weights per neuron has to come with a `gain` range chosen for the cells
  that carry the checks, not the median cell.
- **`dose_ratio` and `sugar_bitter_ratio` divide by `max(rate, 1e-9)`.** A candidate whose
  20 Hz trial fires MN9 while its 100 Hz trial does not scores 1e9 on the objective.
  Depression makes that inverted dose response reachable. The seed mean is taken before TPE
  ranks, so one such seed sends an otherwise good candidate to the bottom of the ranking and
  poisons its neighbourhood. Replace the ratio with a rate inequality, `r20 - 0.9 * r100` on a
  fixed rate scale, before the next fit, on a study with a new name.
- **A check passes strictly inside its interval, the objective is zero at the bound.** GF at
  exactly 3.0 spikes per loom costs 0 and fails `loom_gf_spikes`, so a trial at objective 0 can
  leave the gate red. Read the gate table, not the objective, for green. Counts land on
  bounds routinely; the next `CHECKS` uses inclusive bounds so acceptance and objective agree.
- **The gate's GF drive check rejects the fly's own answer.** One spike at 40 degrees of disc
  size falls at 390 ms on the `LOOM_LV_MS` 40 ramp, and `loom_gf` reads Hz over 400-550 ms, so
  the target behaviour scores 0 Hz and fails the 5 Hz floor. The step-5 fit put GF's first spike
  at 47-58 degrees, 390-431 ms, because the objective needed it inside the window. Drive is
  "GF responds to the loom at all", read over the whole loom; timing is the angle check.
- **Shiu's `w_syn` 0.275 mV is an increment to `g`, not an EPSP.** Its voltage peak is
  `w * tau_s / (tau_m - tau_s) * 0.472` for 20 and 5 ms, 0.043 mV, which is GF's measured
  unitary EPSP, not a fifth of it. Compare peaks with peaks before inferring a scaling law from
  a ratio (`research/missing-mechanisms.md` "Correction to row 1").
- **"Unknown transmitter is excitatory" is what makes this brain bistable.** 3,602 MaleCNS
  neurons have no `consensus_nt` and Shiu's convention signs them +1. Silencing them stops the
  self-sustaining state at every gain to 0.8 while silencing 12% of excitatory synapses at
  random does not, and the 67 unclear antennal-lobe local neurons alone, 0.3% of synapses,
  carry it: in the fly they are the antennal lobe's GABAergic gain control, here they excite
  the PNs and the Kenyon cells' 63% self-input closes the loop. FlyWire signs 1,381 of the
  3,602. `research/ignition-and-taste-path.md`.
- **Under the size-ramp loom, every fit converges to a GF-only brain.** The two GF checks
  cost up to 3 when GF over-fires (60 spikes at 15 degrees) and the two MN9 checks cost 2
  when the taste path is silent, so the optimiser kills the taste path to tame GF, at step 5
  and again at step 6 with the sign fixed and gain free to 2.0. The GF over-drive is the
  encoder's, not the cell's (`research/missing-mechanisms.md` row 4). Fit nothing else under
  this loom.
- **MN9 firing does not mean the taste circuit fired.** At the step-3 optimum the cholinergic
  second-order relays Clavicle, G2N-1 and Zorro were silent, shut by the 3.77x inhibition that
  the fit used as a brake on ignition, and MN9's 16 Hz came through GNG117. The held-out
  "required" assay silences those relays, so it read them as not required. Read the relays'
  rates beside MN9 before any taste claim.
- **Brian2 `(unless refractory)` also drops synaptic input.** The flag sets a conditional write on
  the variable, so `on_pre='g += w'` is a no-op while the target is refractory, and the refractory
  window is R-1 frozen steps after the spike step (`not_refractory` is recomputed in the state
  updater with `>=`). A kernel that accumulates or decays `g` during refractory looks fine on
  spike counts but drifts from Brian2 by a whole delay within 20 ms. `tests/test_lif.py` pins it.
- **cell.com full texts sit behind a Cloudflare challenge that headless Chrome does not pass.**
  Every fetcher, curl with a browser agent, Elsevier's author-share link and OpenAlex's copy
  return 403 or a "Just a moment" stub, and neither Ache 2019 nor von Reyn 2017 is in PMC or
  Europe PMC. Playwright with `channel="chrome"`, `headless=False` and a 30 s wait gets the
  page, and the same context's `request` gets the figure JPGs. PMC articles are simpler: the
  `cdn.ncbi.nlm.nih.gov/pmc/blobs/...jpg` URLs in the article HTML curl fine and `Read`
  displays them, and `pypdf` and `fitz` are installed for supplements. Text and figures used
  so far are under `data/papers/`.
- **MaleCNS hex columns cover intrinsic neurons only, but a projection neuron's inputs carry
  them.** `assignedOlHex1/2` is set on 23,720 `ol_intrinsic` cells and on no LC or LPLC cell.
  Each LC4 and LPLC2 receives 15-84 hex-assigned Tm inputs, so the synapse-weighted centroid
  of those inputs is its receptive-field centre in columns, 2-3 columns wide.
  `research/loom-encoder.md`.
- **MaleCNS hex axes sit at 120 degrees, not 60.** In the plane x = hex1 - hex2 / 2, y = hex2 *
  sqrt(3) / 2 each eye is round (aspect 1.15); with x = hex1 + hex2 / 2 it is stretched 3.3 to
  1, and receptive-field widths and centre distances come out 25% too large. Check the eye's
  aspect ratio before trusting any distance in columns. `build_graph.py` writes the plane.
- **A width-32 fit batch could not score the step-1 model at gain 0.8.** The bitter trials
  make 250,000 spikes, 900 spikers per 1.8 ms block, 450,000 synaptic events, and the event
  pool at 2^26 gave each of 224 runs 300,000, so every candidate near Shiu's constants was a
  failed trial at step 6 and the fit converged elsewhere. `gpu.EV_CAP` is 2^28. Before a fit,
  run `reflexes.measure_many` on `fit.WIDTH` copies of the candidate the gate is green at and
  read the overflow count; a FAIL state in `data/fit.db` carries no message.
- **A voltage floor on the GF drive can be met by `tau_s`, not by wiring.** The drive
  convolution integrates to synapses times `w_syn` times `tau_s`, so a candidate with `tau_s`
  10.7 gets 2.1x the mV per input of Shiu's 5 ms. The fitted within-type null passed the 2 mV
  floor at 1.0 mV of Shiu-constant drive that way. The drive check is a wiring check only at a
  fixed synaptic time constant. An amplitude floor on the unitary EPSP does not close it: the
  null's unitary peak is 0.053 mV at 16 ms, broader than Shiu's 0.043 at 9 ms, not larger.
  Freeze `tau_m` and `tau_s` across wirings, or score the time course.
- **The GF unitary EPSP of 0.045-0.061 mV is a model value, not a recording.** Moreno-Sanchez
  2024 activate single synapses in a passive compartment model of DNp01 at a literature
  conductance of 0.27 nS and read the voltage at the spike initiation zone; their whole-cell
  recordings fit the passive constants only. Cite it as a prior, never as an acceptance range.
- **A pandas column named `sem` is unreachable as an attribute.** `Series.sem` and
  `DataFrame.sem` are methods, so `row.sem` on a Series is the method and `df.sem.iloc[0]`
  raises. `itertuples` rows are fine. Read such columns with `row["sem"]`, or name them
  something pandas does not own.
- **A figure's scale bar is drawn by hand and its pixel extent includes the line caps.** Fig
  4C of Ache 2019 has one 100 ms bar per panel, 36 to 131 px, and the raw extents disagree with
  the theta panels by up to 11%; minus the 4 px line width they agree within 3%. Calibrate time
  from the stimulus trace drawn under the data, the 10-degree step and the 90-degree plateau,
  and use the bar as the check. `build_waveform.py`.
- **The peak of a mean trace is not the mean of per-fly peaks.** Fig 4B's peak times come
  from per-fly traces at 1 ms smoothing; the digitized mean trace's argmax lands within 10 ms
  on the intact traces and 22 ms off on a flat-topped LC4 bump, and in noise when the bump is
  0.3 mV. Score peak times against the paper's number and shapes against the trace.
- **Ache 2019's Fig 4B eta-model line is drawn without the 19 ms delay of eq 4**, and the LC4
  x Kir data follow the undelayed 42-degree times, -26, -52, -104, -208 ms. An encoder that
  delays the LPLC2 Gaussian by 19 ms, as eq 4 says, peaks 20 to 49 ms after the recording.
- **A single simulated GF trial is a few unitary EPSPs.** The encoder recruits about four
  cells at 1 to 16 Hz and each LC4 cell has 21 to 86 synapses on the GF, so one input spike is
  1 to 2 mV and a trial's peak has SD 0.8 to 1.5 mV. Observables of one trial mean nothing;
  `waveform.py` averages 24 seeds, the recordings' trial count, before reading any.
- **`gpu.RECORD_BUDGET` splits evenly over a launch, so a launch of 512 gives each run 250k
  records.** A central-complex train that ignites the brain makes 520k spikes in one run and
  the whole launch reports it as overflow. `propagation.py` sends `BATCH` 64 jobs per
  `parallel.run_many` call, which gives each run the 2M `CAP_OUT`. Size the launch by the
  worst run, not the mean.
- **A blocked graph with the GABA and glutamate edges removed saturates under any cholinergic
  train.** Every run passes the spike cap or the event slice. That is the model's picrotoxin
  prediction, not a bug: `predict` reports a run past a cap as infinity instead of raising.
- **A cut fitted between f32 GPU spike counts drifts in the fourth decimal run to run.**
  `propagation.THRESHOLD` is a midpoint between two pairs' predicted responses; a pin check
  at `rtol` 1e-6 fails on the rerun. The check uses 1e-2.
- **Hulse 2021 has no Wolff-to-hemibrain crosswalk table.** Its only supplementary file is the
  reporting form. The crosswalk is Wolff 2025 (eLife 104764) Supplementary file 2, every
  hemibrain type with its Wolff long name and the split-GAL4 lines built on the old GMR
  enhancers; on it PF-LCre (`PBG1-7.s-FBl2.s-LAL.b-cre.b`, 7 per side) is PFL1, not PFL3, and
  18A05, 75H04, 32A11 and 17H12 resolve to ER6, ER3p, ER1 and EL. Copies under
  `data/franconville-2018/wolff-2025-*.xlsx`.
- **Franconville's `signif1` is not a threshold on `integNorm`.** Significant pairs go down to
  0.027 and non-significant ones up to 0.21 at 20 pulses, since the call is a Mahalanobis
  distance that also weighs the between-fly correlation. A one-number threshold on a
  predicted response caps balanced accuracy below 1 before any model error.
- **Supplementary file 1 has 76 pairs, `stats_per_pair.csv` 70.** Six design pairs, one to
  two flies each, have no result row. `propagation.design()` is the prediction set;
  scoring joins on the parquet and drops the six.
- **Dryad's file downloads sit behind a per-download validation page.** The API's download
  links want a bearer token, `downloads/file_stream/<id>` answers 403 to curl, and cookies
  copied from a Chrome session still land on a "Validating..." page. Playwright with
  `channel="chrome"`, `headless=False`, `accept_downloads=True` and `page.goto(file_stream
  URL)` inside `expect_download` lets Chrome pass the page and save the file; 3.5 GB in 3 min.
- **`x[i, j, :, rois]` puts the ROI axis first.** Two scalar indices and an array index
  separated by a slice are advanced indices, and numpy moves their broadcast dimension to the
  front, so the "time course" came out with one entry per ROI and every last lobe read 0.
  Index the array axis alone, `x[..., rois][i, j]`.
- **Forced spikes count against the record cap.** 4,107 photoreceptors at a 100 Hz peak over a
  14 s flicker are 2.9M forced spikes, over `gpu.CAP_OUT`, before any network spike. Size a
  forced population's rate by its cell count and duration; `polarity.PEAK_HZ` is 20.
- **A heldout launch of 119 runs bursts past its event slice under a depressing candidate.**
  The grooming assay drives the JO neurons at 150 Hz and one run under the Nagel depression
  values reported 84,705 spikes over the slice at `EV_CAP / 119`; in launches of four every
  job completes. `heldout.BATCH` is 32.
- **Currier's STRF centre is not one pixel.** The filters are centred by centre of mass at
  index [39, 39] but each ROI's strongest 5-degree patch sits a few degrees off, so the type
  filter is the strongest patch of the ROI-mean filter, as the paper reads it, and a lobe is a
  same-sign run beyond three times the first second's SD, since the tail decays to zero
  through the calcium indicator before 0 ms.
- **WebFetch's PDF-to-text returns raw streams on the Kazama lab's PDFs.** The files download
  fine (HTTP 200, 3.6 and 5 MB); the converter fails, not the server. Save the bytes and run
  `fitz` locally: both Inada 2017 PDFs extract cleanly. The cell.com and ScienceDirect
  copies 403 as usual, and the article's PII is S0896-6273(17)30563-9, not the one Google
  Scholar shows.
- **`git stash push <file>` before `git add -A` drops that file's change from the commit.** The
  8a commit went out with `lif.py` at its pre-censoring state because the 8b work on the same
  file was stashed first, and HEAD could not import. Commit, then stash; or stash everything
  and commit from the clean tree.
- **`torch.utils.cpp_extension.load` reads the kernel sources at first use, not at import.**
  A background `propagation.py` that imported the committed `gpu.py` compiled the working
  tree's `kernel.cu` fifteen seconds later, after the stash pop, and failed on the consts
  layout. A long run on a different kernel state goes in its own `git worktree` with its own
  `TORCH_EXTENSIONS_DIR`; the working tree is not frozen by a running process.
- **A quoted heredoc still trips the shell hook on a backslash anywhere in its body.** Python
  edit scripts with `"\n"` in a replacement string are refused; the Write tool for the script
  and the Edit tool for the file are the paths that work.
- **Under the recorded ORN spontaneous rate, Shiu's cell saturates the antennal lobe at every
  gain.** 10.7 Hz on 2,639 ORNs through a 7 mV threshold distance and a 20 ms membrane puts
  the PNs at 25 to 52 Hz and the LNs at 64 to 110 (fly 1 to 5 and 2 to 5) from gain 0.3 up,
  with the ORN synapses depressed to a third; above gain 0.45 the antennal lobe ignites the
  brain from rest. A baseline is not a check to add to an existing model; it is a
  constraint the cell has to be built for (`research/physiology-by-family.md` "Baseline").
- **The exact inverse of the alpha EPSP has a one-sample lag.** `epsp[0]` is 0, so the
  increment that reproduces `V[t]` sits at `t - 1`; a deconvolution aligned to `V` drops the
  first sample and misses the onset by the component's first value. `encoders.deconvolve`
  returns one sample before `V` starts and the stimulus starts one ms earlier.
- **A conductance synapse at Shiu's rest makes inhibition six times weaker against
  excitation than the current-based 0.275 mV.** E_I at -60 leaves 8 mV of driving force at
  -52 against excitation's 52, so the same synapse count inhibits a sixth as much; `inh_ratio`
  ranges to 16 for it and a sugar subgraph at the old parity gain of 0.55 runs past a cap.
  `tests/test_gpu.py` parity points are gain 0.2 on the subgraph at `size_power` 0.
- **`connectome.subgraph` recomputes `in_synapses` from the induced edges, so the resistance
  rule on a subgraph gives tiny cells tens of gigaohms.** A 5,000-cell subgraph's cells have
  a few induced inputs each; at exponent 0.93 one synapse clamps them to E_E. Parity tests on
  a subgraph run at `size_power` 0.
- **7c's "measured" size exponent and the input-resistance rule agree by accident.** The
  log-log fit of 13 recorded input resistances against input synapses reads 0.975, R2 0.83,
  with T4 3x under the line and E-PG 2.4x over; the rule is reported failed and the exponent
  stays at 0.93 anchored at the GF, which under-reads every small cell 4 to 10x.
- **A pandas `DataFrame.get` reads a column or None; `"class" in df` reads columns too.** A
  test graph without a `class` column must not crash `by_family` or the gate's family rates.
- **A per-presynaptic depression resource cannot carry two measured synapses of one cell.**
  Nagel and Wilson 2016's ORN to LN fit (0.25, 1,566 ms) and Nagel 2015's ORN to PN (0.22,
  893) are the same ORN onto two targets; only one can be pinned per cell. The LN row is
  recorded, not pinned.
- **Three different quantities near 0.75 in the antennal-lobe literature.** Nagel's retained
  fraction f 0.78 (release 0.22), Nagel and Wilson's LN retained fraction 0.75, and Kazama and
  Wilson 2008's vesicular release probability 0.79 per site. `release = 1 - f`.
- **The iScience 2026 descending-neuron parameter table cites SciPy and Matplotlib for its
  biophysics.** Its R_m 300 MOhm, V_th -40 mV and C_m 72 pF have no experimental provenance;
  never import them.
- **The hook's ruff is stricter than the project's.** The Write and Edit hooks run extra rules
  (E501 at 100, PLR2004, PD010, FBT001, PERF401) the repo config does not; `ruff check .`
  passing is the gate, the hook's list is advice, and an edit it "blocks" has already
  landed.
- **A graded rate model whose operating point sits at or above rest cannot pass a
  hyperpolarisation.** With the rectifier's V0 at rest, a photoreceptor's histaminergic input
  drives the lamina below rest, every downstream cell emits nothing, and every medulla type
  reads OFF at phase 180 degrees: balanced agreement 0.43 against the wiring's 0.72
  (`data/graded-v0-above-rest.log`). The same silent-rest fact that stopped the LIF in 7c.
  `graded.V0_MV` starts below rest so a cell has tonic output to take away.
- **The conductance class under the pinned reads has a wall in gain, not a window.** 200
  TPE trials over seven global dials: 61 past a cap, 32 never told, 106 at a silent taste
  path, one at 1.86
  on the wall near gain 0.05. Depression alone holds it under the cap. The cause is the
  input-resistance rule's fourfold to tenfold under-read of small cells; no global dial
  compensates a per-family error (`research/physiology-by-family.md` "Search space").
- **Twenty candidates per fit batch cost five minutes under the baseline.** 224 runs at 14 s
  simulated each per seed; 600 trials on three wirings is six hours. A fit under this class
  runs 200 trials and `--real-only` unless the null verdicts are the question.
- **`ruff format` with no config in the repo formats at 88 columns; the house config is 100.**
  The stop gate runs the plugin's `lint/ruff.toml`; `ruff format` without `--config` rewraps
  every 100-column line and the gate rejects the result. Format with the house config.
- **Shiu's 7 mV threshold distance makes every central neuron an integrator of its
  spontaneous inputs.** Under the conductance class the antennal lobe ignites within 50 ms of
  the baseline's start at any gain from 0.05, PNs above 100 Hz, before the KC loop, APL or
  inhibition's driving force can act. Widening every unpinned threshold to 20 mV moves the
  wall from 0.05 to between 0.1 and 0.3 and rests the antennal lobe at the fly's rates; no
  global distance opens a window that holds MN9. `research/gain-wall.md`.
- **The resistance rule under-reads small cells because its anchor, the GF, is the lowest
  R x N cell in the recorded set.** R_in times input synapses sits at 4 to 6 GOhm.synapse for
  9 of 13 families within 2x; the GF and T4 are 4x below. Anchor a size rule at the median
  product or the free intercept, never at one extreme cell.
- **A per-family threshold pinned in one reference frame turns into the most excitable family
  under another.** `V_TH` gives LNs -39 from a rest near -55; at the model's -52 rest that is
  13 mV, and once the global distance is 30 mV the LNs run at 137 Hz at rest. Pin rest,
  threshold and reset together per family, or none of them.
- **KC-to-KC synapses are muscarinic and net inhibitory in the fly (Manoim 2022), signed
  excitatory here from `consensus_nt`.** They are 63% of a KC's excitatory input on this
  graph. Manoim's evidence removes the fast nicotinic excitation, since KC axons carry no
  nicotinic receptors; it measures calcium and cAMP, not a membrane current, so it does not
  license an inhibitory conductance in its place. Zero the fast excitation and keep the
  muscarinic modulation a separate, later candidate. Li 2020 puts 12% of a KC's calyx input
  on KC-to-KC synapses, where KCs do carry nicotinic receptors; the graph has no synapse
  location, so a split by neuropil needs the synapse-point file.
- **A fit run that stops before a batch reports leaves its asked trials RUNNING in `fit.db`
  forever.** The resumed study counts them toward `--trials` and never re-asks them. The
  step-8 "real conductance" study holds 107 complete, 61 failed and 32 running of 200. Read
  the state counts from the study before quoting a budget.
- **An inhibitory muscarinic effect does not identify an inhibitory membrane current.**
  Manoim's KC axonal effects involve calcium and cAMP modulation. The 2026 voltage-switch
  result constrains plasticity specificity. Do not translate the preceding KC sign finding
  into a universal slow potassium conductance. Sources and scope:
  `research/2026-09-13-project-review.md`.
- **Wilson and Laurent's 1.5 to 2.5 s interval is an analysis window, not a GABA-B tau.**
  Their PN hyperpolarization fraction is not a conductance fraction and does not apply to
  LNs. Match receptor traces and recording conditions before transferring parameters.
- **Kenyon nonzero-seed probes lose their identity in the observation table.**
  `responses` samples with its supplied seed, while `tables` reconstructs IDs with seed
  zero. Fig 3 and offset spike counts can therefore belong to different cells from the
  voltage rows. Carry the actual probe IDs into the table before using these replicates.

- **A forced cell at a recorded 49 GOhm fires on its own inputs.** With the resistance rule at
  its 9a anchor, the ORN terminals forced at 10.7 Hz crossed threshold on cholinergic LN input
  and ran at 15.9 Hz. A forced cell is a terminal on both kernels and in the Brian2 oracle: its
  own inputs never fire it. Any new forcing goes through `_raster`'s stimulated mask.
- **`gpu.run_many` sorts its jobs by length; the state rows are in sorted order.** Building the
  state before the sort permuted every result silently once the jobs were re-sorted inside
  `run_many`. `new_state` takes the order and the results go back through `state.order`.
- **`gb` decayed before the membrane update is one spike off Brian2.** Brian2's exponential
  Euler reads the block's slow conductance for the whole step; the decay applies after the
  update, like `ge` and `gi`, and the test caught a 2-against-1 spike count at one neuron.
- **Delay blocks run on kernel time, not trial time.** A slow or modulatory input lands at
  the end of the block that holds it, and the block boundaries count from the run's first
  step, baseline included, so a trial-relative step lands at `block_end(step)` in the tests.
- **Anti-aliased grey traces bleed into black masks, and label leaders read as traces.** A
  digitizer that follows a black run walks onto a grey trace's edge pixels, onto a leader line
  and into text; the fixes in `build_receptors.py` are a windowed slope-extrapolated tracker,
  connected-component cleaning, masking the text and label rows, and drawing the samples back
  onto the panel before believing a fit.
- **Europe PMC's render endpoint returns 404 for NIH author manuscripts.** Their figures are
  the `nihmsNNNNNNfN.jpg` blobs under `pmc.ncbi.nlm.nih.gov/articles/PMCxxxx/figure/`; the
  Inada 2017 and Bhandawat 2007 files came from there (`research/data-sources.md`).
- **DoOR's RData holds the responses; the receptor-to-glomerulus map is Munch and Galizia
  2016 Table 1.** The DoOR CSVs carry Or names only; the glomerulus per Or, and so the MaleCNS
  ORN type, comes from the Table 1 XML (`build_odour.py`), not from the response files.
- **Two labs' KC thresholds in one reference frame differ by 20 to 30 mV.** Chen 2026's a/b
  threshold is -20 mV and Inada 2017's -39; gamma -8 against -36. A threshold is not a
  cross-lab quantity; the distance from rest within one study is what `FAMILIES` carries.
- **LN rest sits 2.5 mV above `E_I`, so GABA-A is a pure shunt on LNs.** Wilson and Laurent's
  LNs rest at -57.5 against the -60 reversal: fast inhibition cannot stop LN ignition at any
  gain, and the postsynaptic GABA-B route, which LNs lack (2% of their inhibition), silences
  PNs while the LNs run at 100 Hz. Whatever regulates the lobe has to act on LN excitability.
- **The GPU record cap per run is `RECORD_BUDGET` over the launch's runs.** A launch of 168
  runs gives each 762k records; an ignited antennal lobe fires that within its baseline, so
  every run came back censored by the budget, not by the model. Before reading `censored` as
  ignition, check the launch size; `parallel.run_many(jobs, batch)` launches fewer at a time.
- **The baseline rule makes every run 4.5 to 4.7 s long.** Five times the slowest time
  constant is the ORN depression's 893 ms or `PARAMS`'s `tau_rec`, not the 563 ms GABA-B decay,
  and the runs are three to five times longer than at step 8; the GPU test file takes ten
  minutes. A per-run trial start on the GPU keeps a job's baseline its own within a launch.
- **A `by_family` default lands on every unmatched neuron.** `operating_point`'s no-threshold
  mask defaulted to 1.0 and moved every recorded threshold 20 mV above rest; one local run in
  `data/operating-9b-local-families.log`'s first version was made at that wrong point. A mask
  table defaults to 0.
- **`Path.write_text` on Windows writes CRLF unless `newline=""`.** An edit script that rewrites
  a file this way turns every line ending, git warns "CRLF will be replaced by LF", and the
  diff looks total until `sed -i 's/\r$//'` puts it back.
- **The network probe of the unitary EPSP reads half the closed form.** The ORN terminal sits
  depressed at its spontaneous rate (Nagel 2015's 0.22 and 893 ms at 10.7 Hz leave `x` near
  0.5), so the gain at which the probe would read Kazama and Wilson's 6.2 mV is about twice
  `operating.physiological_gain`, which is the closed form at `x` 1. Both are stated in
  `research/inhibition-by-receptor.md`; the lobe ignites at a quarter of the smaller one.

- **A multiplicative rate controller with a censored-trial penalty cycles across the ignition
  boundary.** A censored trial reads every neuron at the cap, so every distance takes the same
  step up (x5 at `ETA` 0.5), and a silent brain reads every neuron at 0, so every distance takes
  the same step down (x0.23): the brain alternates between the 80 mV bound and 4.6 mV, censored
  and silent, at every grid gain, and carries no per-neuron information across an iteration.
  The step must be small enough that the first active iteration lands in the partially active
  regime (`--eta 0.1`: x1.39 and x0.75), which is where the read differs between neurons.
- **A uniform threshold distance either ignites this brain or leaves it silent.** The model has
  no intrinsic noise: rest activity is whatever the forced sensory rates propagate, so a rest of
  3.45 Hz across 150k unrecorded neurons is a state at the edge of ignition, and a controller
  that moves them together crosses it in one step. `operating.iterate` prints the family rates
  per iteration; read them before reading a fixed point.
- **The house comment standard is checked at the turn's end, not at the edit.** Comment blocks
  span at most 2 lines, docstrings are one line or a summary plus sections, module docstrings
  one line, and `ruff format` runs under the plugin's `lint/ruff.toml` (100 columns). Writing
  prose docstrings and 5-line source comments the way the constants tables invite costs a
  cleanup pass over every touched file at the end; write the depth into the research note and
  point at it from a 2-line comment. `pyproject.toml` now carries the width and excludes
  `data/`.

- **The antennal lobe's rest under the fast conductance is a step function of the LN
  threshold.** With the rest of the brain held, a 2% move of the PN distance and 11% of the
  LN's takes the lobe from PN 3.7 Hz and LN 10 to silence, and the next step back to PN 75 and
  LN 98; no threshold distance rests it at the recorded 4.6 and 3.45 Hz, at any step size. A
  rate controller on this lobe alternates; regulating it needs a graded LN rest first.

- **A censored trial read as a rate is a fictitious brain.** `operating.rates` counted every
  neuron at `CAP_HZ` when a trial censored and at 0 when the brain was silent, so the
  controller's alternation carried no per-neuron information in either state, and a distance
  clipped at its bound gives a zero step the tolerance would call converged. A censored trial
  is a flag: read the record up to the censor time or drop the iteration, and never declare
  convergence at a bound (`docs/handoffs/2026-09-13-step9-Astra-Review.md`).
- **A voltage share converted at rest is not the slow route's increment share.** With the PN's
  fast decay at 5 ms and the slow at 563, a 0.17 increment share puts 96% of the
  conductance-time on the slow route, 23 to 1 in area. That, not the receptor, held the PNs at
  0 Hz under 9b's postsynaptic mechanism. Pin a share by running the recording's protocol
  through the model and matching the voltage share at its time course.
- **A recorded rest is an output, not the leak.** `FAMILIES`' PN rest is Gouwens and Wilson's
  rest under ORN input, and the model adds that input again. Solve the leak so the network's
  rest under the spontaneous drive lands at the recording.
- **The antennal lobe ignites through its cholinergic LNs' fast routes, not through the
  class.** 150 of the 420 ALLNs are cholinergic on this wiring. Their eLN-to-eLN route (7,297
  edges, 250k synapses) ignites on its own and the eLN-to-PN route (23,380 edges, 223k) drags
  the PNs. With both zeroed and nothing else changed the lobe rests graded across an eightfold
  gain range, and the full graph passes 14 of 15 gate checks at 5/16 and 3/8 of the
  physiological gain with the sensory afferents as terminals (`data/review-9-routes.log`,
  `data/review-9-fable-*.log`). Yaksi and Wilson 2010 put the eLN-to-PN limb on gap junctions.
  A rest that is a step function of one family's threshold is a loop, and a loop is a route
  question before it is a dynamics question. The entry above, "GABA-A is a pure shunt on LNs",
  over-reads: at threshold the driving force is 21 mV and a shunt opposes it. The lobe ignited
  because the loop's excitation outran the inhibition, and `E_I` at -70 did not rest it.
- **Unforced sensory afferents fire on central input.** 3,400 mechanosensory and
  unknown-sensory cells sit at 45 to 180 GOhm under the rule, fire at 70 to 190 Hz from central
  input, and carry a quarter of a resting brain's spikes at 3/8 of the physiological gain. A
  sensory cell's spikes come from its receptor: every sensory-superclass neuron is a terminal
  at its recorded rate or silent.
- **`lif.SPONTANEOUS` rows land in dict order and later rows overwrite.** A superclass row
  after the ORN class row rewrites the ORN rate. `by_family` now applies rows by `SPECIFICITY`
  (superclass, nt, class, type) with a conjunction key as a tuple of pairs, so order is moot.
- **A reset that keeps the conductance needs a refractory period that lets it decay.** With
  `ge` kept at the spike and Brian2's `(unless refractory)` still freezing `g` for the R - 1
  held steps, one strong impulse fires a chain cell every R steps for as long as the frozen
  conductance lasts, a burst the zeroed reset had hidden. A receptor decays whatever the cell
  does: both kernels and the oracle decay `g` through the refractory window, and
  `refractory_input` gates the input alone. `tests/test_lif.py`'s reference carries the reset.
- **The LN cannot be pinned by its own GABA pulse under `E_I` -60.** Wilson and Laurent's LN
  rests at -57.5, so a GABA-A conductance of any size hyperpolarises it by under 2.5 mV and
  the bisection for a 10.9 mV pulse runs to its bound. `build_receptors` gives the LN the PN's
  fitted GABA-A conductance for the same pulse and solves its slow route from the 2% remainder.
- **A voltage share in a pulse is not an increment share.** Run through the kernel's step,
  Wilson and Laurent's PN pulse needs 12 nS on the fast route and 0.24 nS on the slow one for
  its 46 / 54 split: a slow share of 0.019, not 0.17, because a 563 ms conductance makes its
  peak from a tenth of the increment. Inada's sustained light gives the KC 0.0006. Pin a
  share by the protocol, never by a ratio of amplitudes.
- **The test's closed form must carry the previous event's residual conductance.** Two
  EPSPs 30 ms apart on a 5 ms synapse leave 0.25% of the first inside the second, which a
  reference started fresh at the second delivery reads as a 0.5% error in the release factor.
  Model every event of a trace in one reference call.
- **10x atlases read a few counts of most receptors in most neurons.** At a fifth of a
  cluster's cells with a count, every reached Davie 2018 cluster carries every receptor
  class, nicotinic, muscarinic, GABA-A, GABA-B, GluCl and shakB alike, so the class table
  says nothing. Read per-gene fractions at half the cells, and expect the compartment
  question (KC calyx against axon) to need synapse positions, not expression.
- **GEO's HTML pages sit behind a reCAPTCHA; the FTP mirror does not.**
  `ftp.ncbi.nlm.nih.gov/geo/series/GSE142nnn/GSE142787/suppl/` lists and serves the
  supplementary files anonymously; Özel 2021's series is GSE142787, not the GSE142789 the
  search engines return. Its clusters are numbers; the names are Nature's Supplementary Table
  1 (`41586_2020_2879_MOESM4_ESM.xlsx`, `Annotation`), which static-content.springer.com
  serves while the article page redirects to a login.
- **pandas 3's `astype(str)` keeps a missing value missing.** A gene column with one NaN
  yields a float in the iteration and `.lower()` fails; `fillna("")` first.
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
- **A rate target on a family with no drive at rest walks its distance to the bound and
  changes nothing.** The ring neurons' 5 Hz target at 1/2 of the physiological gain took them
  to the 2 mV lower bound in four iterations, where 91% stayed silent: without a resting
  input, no threshold distance fires a cell in this class, and the controller reports them as
  cells at a bound with an error, infeasibility, not a solver failure. Give a family a target
  only where the model has a drive to regulate against.
- **A population mean hides a bimodal controller state.** At ETA 0.5 the PN mean bounced
  between 7 and 50 Hz while most PNs were silent and a few fired at 100 Hz. `iterate` prints
  the silent fraction beside each family's mean; read both before calling a run graded.
- **The GPU rule table is keyed by the `Params` fields `lif.rules` reads, and a new rule
  widens that set.** The leak from `depolarisation` reads `gain`, `inh_ratio` and `tau_s`;
  two jobs at different gains shared one table column and a PN fired four steps early on the
  GPU. `gpu._rule_key` lists every field `rules` touches; a per-neuron rule that reads a new
  `Params` field adds it there, or the f64 parity test on mixed batches is the only thing
  that will tell.
- **A unitary EPSP pinned at its recorded peak on Shiu's 20 ms membrane is three times too
  wide, and a solved leak hides it.** The resting depolarisation a conductance synapse makes is
  the mean conductance times R, rate times release times g times `tau_s`, while the peak is g
  times a factor near `tau_s / tau_m`, so at a pinned peak the resting drive scales with
  `tau_m`. The DM6 PN's leak solved to -67.8 mV uncorrected under 23 mV of spontaneous ORN
  drive, where Gouwens and Wilson 2009's PN moves 7 mV from a -52 uncorrected no-input rest,
  and Nagel 2015 models the PN at 5 ms. Read a solved leak against the no-input recording
  before trusting the gain it sets; the width of the EPSP is a constant with a paper, not a
  default.
- **`R_IN`'s PN row keys one type.** Gouwens and Wilson's 598 MOhm (n 14, antennae removed) is
  on `DM1_lPN` only, so every other PN takes the rule, and the DM6 PN `operating.physiological_gain`
  reads sits at 1,925 MOhm, three times the recording. A family recording keyed to one type
  leaves the family under the rule.
- **A spike time is one product from its integer step.** `step * dt - baseline` and `(step -
  trial0) * dt` differ in the last bit, so a session that shifted a launch's `t_ms` by a
  float offset returned 1,893 spikes equal in count and unequal in time to the unsplit run.
  `lif.launch` and `session.run` both compute `(step - trial0) * dt` from the integer step.
- **Brian2's delayed `on_pre` reads the presynaptic variable at delivery, not at the spike.**
  A release resource on the sender would be read `delay` steps after it depleted, so the oracle
  cannot carry depression per neuron; the chain tests and the f64 GPU parity pin the resources
  and their steady start, and the oracle pins the step order with `x` at 1.
- **A GPU launch continuing a state must keep the CPU kernel's block phase.** Delay blocks,
  graded pushes and the slow landings run on kernel time, so a launch that starts off a block
  boundary begins with a partial block (`Batch.step0`); `tests/test_gpu.py` splits an
  experience at 6,137 steps for that reason.
- **The PMC `/bin/` supplement files sit behind a proof-of-work cookie.** urllib gets a
  "Preparing to download" stub (1.8 KB); Playwright's `expect_download` never fires because
  Chrome renders the PDF inline. `page.goto` the file once, then `page.evaluate(fetch(url,
  credentials: 'include'))` from the article page, or read `response.body()` of the inline
  render. journals.physiology.org passes a top-level `page.goto` per asset where `fetch` 403s.
- **Nagel 2015's `supplement-2.pdf` is the reporting checklist.** The Supplementary Figures are
  the `.doc`, whose legends carry no constants: every number is in the main text's Methods.
- **A launch is per graph object, so a graph built per job runs one launch per job.** The
  EPSP probe made a `replace(c, neurons=...)` per gain and seed, 216 graphs, and the lobe
  experiment that takes 75 s ran for an hour at 0% GPU. Build one probe graph per subgraph and
  hand it to every job; `parallel.run_many` groups by `id(j.c)`.
- **`reflexes.Path` is the reflex path, not `pathlib.Path`.** Importing pathlib's into
  reflexes.py shadowed the NamedTuple and every `PATHS` row broke; the file uses `os.path`.
- **A labelled setting re-derives the pin it changes.** `--tau-m 5` on the ORN route pinned
  at 21.6 ms read an 11.5 mV EPSP and a lobe four times livelier, the wider membrane's
  conductance on the narrower one; `operating.setting` derives the route gain under the
  membrane and the synapse it runs, and the pinned constant belongs to the default alone.
- **DoOR's merged matrix is indexed by InChIKey and scaled per receptor.** The odour names sit
  in the per-receptor CSVs (`Name`, `InChIKey`); the matrix's 0 to 1 values back-transform to a
  study's spikes/s with `door_response_range.csv` (Hallem.2006.EN: -24 to 294). Hallem's own
  screen has neither 3-octanol nor 4-methylcyclohexanol, Turner's and Chen's odours, and
  DoOR covers the second on 19 of 52 receptors.
- **An APL compartment split also changes electrical loading.** Eight nodes at 120 MOhm
  have eight times the whole cell's aggregate leak conductance and capacitance. A whole
  cell at 15 MOhm is the loading control. Similar recruitment under those two preparations
  does not establish locality, and correct recruitment does not establish odour separation.
- **The digitized bar chart's tallest bar is not the first label.** A dash of the box around
  Dweck's bars is tinted like a bar on the PMC blob and its shortest bar is one pixel, so a
  column-order read shifted every class by one; the count check (32 bars) passed by accident.
  Read a bar chart against the paper's stated mean and range before trusting its order.
- **An acute intervention must not solve a new intrinsic leak.** `depolarisation` reads
  spontaneous input and connectivity. Calling it on the ORN-silent probe changed DM6's leak
  from -72.72 to -44.8 mV. Derived graphs carry the reference graph and row mapping, and
  `reference_leak` caches each parameter and rule configuration there. A deliberate new
  reference preparation uses `reference=None` when replacing the graph.
- **Delay phase alone does not make a session continuous.** CPU launch-local pending arrays
  discarded slow and modulatory input. CUDA applied that input early at a partial launch
  end. Both states now retain `pending`, `pending_b`, and `pending_s` until a true block end.
  Snapshot tests must compare those arrays as well as voltage, spikes, and the delay ring.
- **Accumulated EPSP voltage is not an individual EPSC amplitude.** Kazama's VM2 read
  subtracts the current before each stimulus and averages the peak over 0.6 ms. The old DM6
  voltage ratio included temporal summation. `operating.epsc_train` reads the isolated
  synapse's kernel conductances at the -65 mV voltage-clamp command.
- **Forcing a graded cell to spike bypasses its physiology.** APL light now enters as
  `Stimulus.conductance_ns` at `E_E`. The voltage drives graded release, with no spike reset.
  Inada does not measure the conversion from optical intensity to conductance. The nS axis
  is declared, and each drug response subtracts its own pre-light voltage.
- **A shared graph's anatomy is not its resolved cell rules.** The CPU pool has no neuron
  table. Resolve `lif.rules` in the parent and share one numeric table per graph and parameter
  set with the workers. Otherwise family constants, reference leaks, and probes disappear
  on the fallback backend. Classify each routed weight by its own sign: a zero fast weight
  cannot identify a slow-only inhibitory edge when applying `inh_ratio`.
- **Windows compiler environment keys are case-insensitive.** `vcvars64` can emit `Path`
  rather than `PATH`. Compare imported keys through `upper()` or the CUDA extension build
  loses `cl.exe` even though MSVC is installed.
- **An anatomical event count needs an inclusion rule.** DM4's 291.4 events/s is the mean
  from its cognate ORNs alone. Counting every ORN with a positive contact gives 1,266 and
  787 into the two adPNs. Weak contacts may fall below a recording's detection threshold.
  Compare amplitude distributions before equating anatomical arrivals with counted events.
- **Population correlations depend on the axis.** ORN rates per glomerulus and prescribed
  PN rates per cell weight glomeruli differently. Name both axes before interpreting their
  correlations as a change introduced by the ORN-to-PN transfer function.
- **Inada's current step and APL light have different durations.** Fig 4C uses a 500 ms
  current step. Fig 5B's amber bar spans twice its 500 ms scale. `APL_LIGHT_MS` is 1,000 ms,
  separate from `STEP_MS`; reusing the latter truncates the APL drug assay.

- **Nagel 2015's "half-width of about 50 ms" is not what Kazama and Wilson's Fig 2A shows.**
  Digitized at the panel's own bars the VM2 uEPSP is 6.2 mV wide 26 ms at half-maximum, a
  half-decay of about 25 ms. A constant quoted from a figure by another paper is read off the
  figure before it pins a membrane (`build_kazama.py`).
- **A paper's smoothing is stated at its sampling rate, not the figure's.** Kazama's five
  binomial passes at 10 kHz blur 0.16 ms; the same five passes at the figure's 1 ms pitch
  flatten a unitary event by a quarter and take a 6 pA event's slope under any threshold.
  Match the passes to the sampling (`kazama.SMOOTH` is one at 1 ms) and read the model at the
  same pitch.
- **A wider fast decay at a pinned peak carries more resting charge.** The PN's 5 to 9.3 ms
  move cut the route gain by 38% for the same 6.19 mV peak and still took the DM6 leak from
  -73.4 to -77.3 mV and DM1's from -108 to -117: the mean conductance goes as gain times
  tau_s, the peak as gain times a slower function of it.
- **`DM4_adPN` 571 is a mixed cell on this graph.** It carries 684 contacts from 20 DL2v
  ORNs, 34 each, beside its 2,156 from DM4's 32; its sibling 622 carries 58 from 16 DM1 ORNs,
  3.6 each. An inclusion rule by type label counts DL2v's rate as off-glomerular drive; read
  the two DM4 PNs apart (`kazama.py` prints both).
- **A display trace's event count is a lower bound with a Poisson interval.** Fig 2C's 209 ms
  holds 9 events, 43/s with a two-SEM interval of 14 to 71; the anatomy at the paper's own
  4 Hz delivers 128 cognate arrivals per second and the detector merges a third of them. A
  rate read off one chosen window is not a target on its own.
- **At a -65 mV hold, GABA-A is inward.** `E_I` -60 sits above the command, so a clamp
  current written as `-g (E - V)` carries `gi` with the same sign as `ge`; a test that checks
  the sign on `ge` alone passes with `gi` backwards.
- **The GPU `Consts` struct is packed by hand.** Dropping a field moves the format string in
  `gpu._consts` and the tuple index in `lif._kernel` together; the numba typing error names
  the `consts[k]` line, the CUDA side fails the `consts layout mismatch` check.
- **A cable's unitary does not scale from a saturated site.** Solving one site at 1 nS and
  scaling the somatic peak read the width 30% wide and the clamp charge at a fraction of
  itself: a 0.3 um branch at 1 nS sits near the reversal. Solve the conductance to the
  recorded peak under the local driving force (`pn.SECANT`).
- **The clamp's first sample carries the event.** Subtracting it as a baseline shifts every
  sample of a 3,000-step trace and the charge by that times the length. Reads in deviations
  from rest have a zero baseline by construction; subtract nothing.
- **A single depleting resource has a floor between two trains.** After conditioning at one
  interval, the steady state at a shorter interval cannot fall below the intervals' ratio,
  50 over 143 ms for Kazama's 7 then 20 Hz. Their tenth over first, 0.36, sits at that floor;
  a fit on the tenth alone runs to release 1 with a flat train. The curve is the observable.
- **Hollow markers are holes in the ink.** `fill_holes` minus the mask finds a figure's open
  markers; a closing mends an outline a curve crosses; the centroid's offset in its box
  separates triangles from circles where the fill ratio does not; the legend's are excluded by
  position (`build_kazama.hollow_markers`). Filled dots that overlap into one cluster cannot
  be told apart, so the text's number stands for them.
- **Gouwens' 3.4 mV SD is a DM1 whole-cell read with the antennae intact.** About 2,000
  arrivals a second, not Kazama's DM4 prep at 128. Step 2's match at 3.43 was across
  preparations and a coincidence of the shallow depression; the SD row reads DM1 under the
  default rates (`pn.probe`).
- **A LIF's mean somatic potential during firing saturates below its threshold.** The reset
  caps the mean, so Gouwens Fig 7C's axis, the low-passed somatic potential under holding
  current, cannot be reached by moving the threshold; the recorded f-V is a ramp of a hertz
  per millivolt over 25 mV and a hard threshold at the model's SD is a step.
- **Gouwens' ModelDB soma is a 1 um stub.** `cable_0` is a 1 um cylinder of 10 um diameter
  (32 um2); the soma's body is the first 8 um of `cable_1`, which tapers from 10 to 0.4 um
  over 64 um. The neurite's membrane sits between the soma and the hub, so a reduction that
  puts it at the soma misses the hub's resistance by 15%; solve the three conductances from
  the four DC reads instead (`pn.reduce`).
- **The tuft is isopotential with the bifurcation for distributed input.** A hub step reaches
  the tuft at 0.996 and the coupling solves to 241 nS, so the SIZ sees the soma's EPSP (the
  ratio 1.00) and its fluctuation (1.01); a cable moves only the threshold read, 0.62.
- **A non-unique MultiIndex makes a scalar lookup a Series.** After `resting.parquet` gained
  the train and f-V rows, `at[("event amplitude", "DM4")]` came back as a Series and `float()`
  failed; select the one-number rows first (`operating.scalar_rows`).
- **The heredoc hook blocks any backslash in the body**, including `"\n"` inside a Python
  string; write the script with the Write tool and run it, or append a file with `cat`.
