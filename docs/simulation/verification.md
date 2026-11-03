# Verification commands

Run commands from the repository root. `data/` is local and ignored by Git.
Builders can download sources or overwrite derived targets. Inspect their inputs before a rebuild.
Historical runtimes and completed checks are in [benchmarks](../../benchmarks.md).

On this Windows workstation, run long jobs through `core.limited`, one heavy job at a time:
`python -m learn2fly.core.limited -- -u -m pytest tests`.
Replace `pytest tests` with the module and arguments from the tables below.
The defaults cap the entire job's committed memory at 8 GiB, reduced to the available
headroom before launch. They keep 8 GiB of system RAM available and permit up to 10 GiB
in the GPU allocator, also leaving 2 GiB of currently free VRAM.
Two workers prepare spike inputs or run CPU simulations, with two native compute threads each.
Snapshot probes budget 256 MiB for the fork, read snapshots, and trace buffers, with at least
one cue per batch. Large cue banks split into smaller forks. Neural, light, and learning scratch buffers stay in VRAM.
The GPU inbox budget is 2 GiB. Validation reduces completed traces and spike batches before
starting the next batch (at most four raw propagation trials); silenced and rewired graphs
are constructed and measured one at a time. Spike downloads use each run's actual count.
Four-run propagation batches permit the 20-million-spike per-run ceiling. Historical wider
batches shared a smaller per-run recording budget. Changed censoring or partial responses
under these ceilings cannot alone establish better biological stability.
Online GPU experiences use windows of at most 10 s, aligned to delay blocks. They preserve
one input draw and carry neural and learning state across windows without extra rule sweeps.
`--ram-gb`, `--reserve-gb`,
`--vram-gb`, and `--workers` precede `--`. Reserve exhaustion stops the job with exit 75.
The Windows job includes child processes. GPU limits cover PyTorch allocations, not driver
overhead. The runner uses the installed `pywin32` and `psutil` packages.
Windows' peak job counter can include refused allocations. It is not peak resident RAM.
On this WDDM machine, GPU allocations also charge private commit. The job cap can therefore
reject a CUDA allocation despite free VRAM. Keep the cap and reduce batch size.
Before estimated host spike-pointer and light arrays exceed 256 MiB, both preparation paths
return idle GPU allocations. Session replicas share each light trace and have separate pointers.
Independent test modules collect released objects and return unused CUDA allocations at
teardown, so later CPU tests can reuse the job's memory budget.

## Required checks by change

| Change | Check | Acceptance |
|---|---|---|
| Python code | `ruff check .` | No new lint errors |
| Loading, selection, transmitter assignment | `python -m learn2fly.build.build_graph` | Traced graph invariants match |
| Held-out assay mapping | `python -m learn2fly.build.build_heldout` | Mapping and inclusion counts match the protocol |
| Dynamics, connectivity, encoder, GPU, parallel execution | `python -m pytest tests` | Numerical and protocol tests pass |
| Model, parameters, anatomical null | `python -m learn2fly.validation.reflexes` | Six-seed gate and both nulls reported |
| Every step, any model change, the contract or the withheld set | `python -m learn2fly.validation.scorecard --rows`, seconds; then `--model reference --bundle <label>` and `--model native --bundle <label>`; `--seeds 1 --individuals 2` is the smoke | The withheld set's digest matches [the contract](../../research/validation/contract.md), or the run exits 2; every declared row is computed or listed unsupported; each moved row is named with its reason; scientific misses retain exit 1 |
| Learning circuit, MBON readouts, session branches | `python -m learn2fly.learning.conditioning` | The frozen identity reproduces, no run censored, paired equals unpaired |
| Bounded timing rule and its instruments | `python -m learn2fly.learning.learning --candidates`, `--audit`, `--fit`, `--scan`, `--rest`, then `python -m learn2fly.learning.learning`; `--blocks handler,hige` runs a subset while developing | Every candidate's rows print; the audit prints each item's variants beside candidate b and its refit control on every declared row; fit constants equal `RULE`; every declared bound appears in the verdict; scientific misses retain exit 1; no run censors |
| Interference, the mAChR-B gate, the comparator | `python -m learn2fly.learning.interference --match`, `--comparator`, then `python -m learn2fly.learning.interference` | The constant arm's scalar equals `1 / (1 - gate_a)`; every declared bound in the verdict, the matched constant arm reproducing the absent one within 1e-12; no run censors |
| A gate or any other candidate as a rule form, not an arm | `python -m learn2fly.learning.interference --gate`, then `python -m learn2fly.learning.interference --voltage` | Each form's two-gain refit reaches Handler's pinned ratios, its 17 declared rows lose none candidate b holds, and its off-target ratio at `WEAK_HZ` stays under 1. A form screened at one acquisition-matched scalar is not screened. The voltage form prints as unsupported, since a commanded cue delivers no depolarization |
| The MBON reversal, the KC-to-MBON pin, the MBON-to-DAN loop | `python -m learn2fly.learning.teaching --reversal`, `--census`, then `python -m learn2fly.learning.teaching` | The Nernst table and the loop census print off the card; the reversal is MBON05's own family row and the block prints its scope beside the network arm's; every declared bound appears in the verdict; the launch arms force `parallel.RULE_ON_DEVICE` off, so 2, 10 and 50 ms differ from each other and from the device block; scientific misses retain exit 1; no run censors |
| Any change to the MBON-to-DAN routes, a launch length, or a rule read inside the loop | `python -m learn2fly.learning.teaching --blocks launch`, and at 13A's candidate `python -m learn2fly.learning.loop --blocks launch` | One bound, `teaching.CONVERGE`, on every launch quantity's relative gap from the host at one delay block, `learning.FINE_MS`: MBON05's charge and spikes, the teaching signal, the dose and the learned state. The device block reproduces that host arm; a host launch longer than the block is read as what it costs. Exact trace integration alone is not convergence of the loop |
| The old/new/lure benchmark, its schedule, readout, level at the rest or comparators | `python -m pytest tests/test_benchmark.py`, 5 s, for any edit; `python -m learn2fly.learning.benchmark --seeds 2 --arms candidate`, about 8 min, where the network path changes. The full run, about 2 h at 12 individuals, is a headline measurement and never a per-change check: a new mechanism is scored by its own arm and twin, about 30 min, against the bundled baseline | The level at the rest solves within 1% of `benchmark.REST_LEVEL`; the launch arms converge; every arm's naive tests print their Delta d against the twin, the twin's strengths never move, and every declared criterion prints per arm; no run censors. [The benchmark](../../research/learning/benchmark.md) holds the results |
| Step 14R's forks, the probed head, `Connectome.cut` or `scaled`, the four stages or the launch block's one bound | `python -m pytest tests/test_feedback.py tests/test_connectome.py`, 20 s, for any edit; `python -m learn2fly.core.limited -- -u -m learn2fly.learning.feedback --blocks launch`, about 12 min; `--blocks forks engine` at six individuals, about 45 min, is the headline and `--seeds 2` a smoke | The light's first pulse delivers 16.2 within 0.5 at the native configuration; the forks of every read share their raster; the omission signal prints per route with its sign against the route's; the write's move through feedback prints beside the chain's prediction; the light range deepens the write; the host at the block reproduces the kernel's forks; no read censors. [Feedback](../../research/learning/feedback.md) holds the results |
| The teacher, the light on the DAN membranes, a receptor route, the DAN reads or the eight arms | `python -m pytest tests/test_teacher.py tests/test_benchmark.py tests/test_loop.py`, 40 s, for any edit; `python -m learn2fly.learning.teacher --blocks census`, 40 s; `--blocks calibrate launch`, about 10 min, after any change inside the loop, with `python -m learn2fly.learning.teaching --blocks launch` unchanged; `--blocks responses`, about 10 min; `--blocks stream diagnose` at 12 individuals is a headline, about an hour, and `--seeds 2` a smoke | The census reproduces its table and the whole brain evokes no DAN spike under the GRNs; every type's light delivers 16.2 within 0.5 on the first pulse; the launches converge under the light or the stream moves to the host and says so; the three signs print per route with the clamp beside them; the clamped inhibitory arm reproduces 19A's bundled metrics within 1e-3; the twins' strengths never move; no run censors. [The teacher](../../research/learning/teacher.md) holds the results |
| Cohn's sign, Hige's gain, the declared `loop.LEVEL` | `python -m pytest tests/test_loop.py`, then `python -m learn2fly.learning.loop` | The level solves on Fig 4H's CS+ for every APL weight, and each held-out row prints its verdict. The spike row prints per resistance and threshold. Every sign arm prints its calls beside Cohn's, and Fig 3A prints `n/a`. The silencing arms read against the all-silenced drift, and no run censors. [Loop physiology](../../research/learning/loop-physiology.md) holds the results |
| A headline result, after its report | `python -m learn2fly.core.model_identity --bundle <label> --seeds N <log> <tables...>`, then `--check <label>` | The manifest under `research/assets/bundles/` lists every file with its SHA-256 and the identity lines the log printed. Every file at most 256 KB is copied under `bundles/<label>/` with the tree's dirty patch. `--check` reproduces every digest, the copies' included. `--archive <label>` copies an older bundle's intact files and names the stale ones |
| Retention under tonic activity, the contrast benchmark, the stream | `python -m pytest tests/test_retention.py`, then `python -m learn2fly.learning.retention` | Every history's contrast contracts by one per-edge factor; acquisition reported apart from retention; every declared bound in the verdict; no run censors |
| Per-compartment constants, the compartment bank, the cascade | `python -m learn2fly.learning.bank --grid`, `python -m pytest tests/test_bank.py`, then `python -m learn2fly.learning.bank` | The uniform table reproduces the single constants vector bit for bit; every arm prints the same state counts; the cascade prints three accounts and runs at the allocated and the independent sizing; every declared bound in the verdict; no run censors |
| The ceiling, the tonic rates, the start, the dose, the window, the sensor bracket, the receptor arms | `python -m pytest tests/test_induction.py`, then `python -m learn2fly.learning.induction` | The pinned ratios from a common share of `W_MAX` are identical across ceilings; every declared bound in the verdict; scientific misses retain exit 1 |
| Matched histories, interference against age, recovery, the forgetting rates, the silenced outputs | `python -m pytest tests/test_persistence.py`, then `python -m learn2fly.learning.persistence` | The matched histories' fast variables agree exactly and their futures within the gap their states differ by; the rule's strengths are bit identical with the outputs silenced; the Fig 3h row prints `n/a` and never holds; each recovery protocol prints what its event list delivered, and the test asserts the durations off the events; no run censors |
| 9R's rule forms or report: a receptor coupling, the causal messengers, the calcium sensor, M2's state, the M1 grid, the module rows, the matched stream, the persistence rows | `python -m pytest tests/test_causal.py tests/test_selection.py`, 30 s, for any edit; `python -m learn2fly.learning.selection --blocks transduction`, about 7 min, and `--blocks voltage anatomy persistence`, about 5 min; `--blocks stream` at 12 individuals is a headline, 87 min for M0, M1 and three M2 arms, and `--seeds 2` a smoke; `--blocks coupled`, 1 s | With linear reads and the production form M1 reproduces M0's strengths to 1e-12, and the level form matches an adaptive integrator to 1e-7; a single input writes exactly 0; the declared M1 equals the grid's selection; every refused variant prints its backward reach; every stream arm prints its level grid, its matching scalar and the episode's writes by group beside M0's; no run censors. [Causal induction](../../research/learning/causal-induction.md) and [persistence candidates](../../research/learning/persistence-candidates.md) hold the results |
| KC odour representation, Inada's preparation | `python -m learn2fly.mushroom_body.kenyon --held --circuit`, `python -m learn2fly.mushroom_body.representation --bank --apl` | Reliability printed before every pair z; recruitment on Turner's criterion; no run censored |
| The KC frame, `kenyon.FRAMES`, or DoOR's glomerulus mapping | `python -m learn2fly.mushroom_body.kenyon --held --circuit` at each frame (`--frame mixed` the reference), `python -m learn2fly.mushroom_body.representation --bank --held --dilution turner` at each, then `python -m learn2fly.mushroom_body.pathway --entry` | The preparation line names the frame and the identity differs between frames; every Inada row prints at both; the entry prints the classes, the pairs, the power statement and the outputs per frame and dilution; no run censored. [KC frame](../../research/mushroom-body/kc-frame.md) holds the results |
| The dose model, its ceilings or a declared dilution | `python -m learn2fly.build.build_hallem`, then `python -m learn2fly.mushroom_body.representation --bank --dilution turner` | Every calibration check passes and the adopted form beats the linear scaling; `dose_rates` reproduces `door_rates` at `DOSE_PIN`; no run censored |
| The Kenyon cells' inhibitory reversal | `python -m learn2fly.mushroom_body.kenyon --held --circuit --e-i X` | The Fig 5D saturation is linear in the reversal; outside the Kenyon cells no leak moves (`tests/test_kenyon.py`) |
| Loom input, GF properties, receptive fields | `python -m learn2fly.vision.encoders` | Pinned input constants and residual match |
| ORN synapse constants | `python -m learn2fly.olfaction.operating --pins` | Resource and route pins reproduce |
| A synapse form, its held-out sets, a release reading, the census | `python -m pytest tests/test_synapse.py`, then `python -m learn2fly.olfaction.census` | Each recursion equals scipy's integration of its equations; every set's verdict prints per form; the three branches and the verdict print. [ORN transmission](../../research/olfaction/orn-transmission.md) holds the results |
| The PN cable, its march, the reduction or its solver | `python -m pytest tests/test_pn.py tests/test_siz.py`, then `python -m learn2fly.olfaction.pn` | The tree march equals the sparse solve, the reduction's march equals scipy's integration with the bifurcation kept as a node, its slowest decay equals `R_M C_M`, and the dt table moves the somatic peak under 0.2% below 0.05 ms |
| A spike generator, the threshold's place, a recording condition | `python -m learn2fly.olfaction.siz` | The sub-step table agrees within 1% between 4 and 8 sub-steps for every generator; the verdict prints each declared branch with its numbers; no run censors. [PN measurement](../../research/olfaction/pn-measurement.md) holds the results |
| The PN's pinned leak, an inhibitory configuration, the presynaptic factor, the coupling bound, the GABA-A decay | `python -m pytest tests/test_lobe.py`, then `python -m learn2fly.olfaction.lobe`; `--quick --blocks rest` while developing | `lobe.constrained` restores every table it moves; the probed terminals' time-mean factor agrees with the rate-based one; every mechanism prints its six verdicts and the branch; no run censors. [Antennal lobe](../../research/olfaction/antennal-lobe.md) holds the results |
| `lif.TAU_I` or any other rule field | `python -m pytest tests/test_lif.py tests/test_gpu.py`, then `python -m learn2fly.validation.reflexes --no-null` | The field sits in `lif.rules`, `gpu.FIELDS` and `batch.h`'s `Field` in one order; with no row the gate's table is unchanged to the digit; `gpu.ext().blocks(False)` is unchanged, since a register can move the grid |
| A synapse form on Fig 9B's traces, the step through a generator, the sodium identification | `python -m learn2fly.olfaction.traces`, `python -m learn2fly.olfaction.generator` | The bounded constants stay inside `traces.BOUNDED`; each held-out set's verdict prints per form; the DC star without sodium equals `pn.leak_reduced` (`tests/test_lobe.py`). [Traces and generator](../../research/olfaction/traces-and-generator.md) holds the results |
| A digitizer or source mapping | Its builder below | Calibration and source checks pass |
| Documentation | Line count, local links, source references, factual status | Each prose document at most 250 lines unless justified |

Reports are not automatically pass/fail gates. A changed result remains evidence of the
changed model, even when it is biologically wrong. Censoring is a failed observation or
incomplete simulation, not a physiological firing rate. An unsupported row is neither a hold
nor a miss. It names an experiment whose operation the model lacks, the summary line tallies it
apart, and the exit code reads the scored rows alone.

## Data builders and digitizers

| Command | Source and product | Validation |
|---|---|---|
| `python -m learn2fly.build.build_graph` | MaleCNS and FlyWire to graph and neuron metadata | Counts and transmitter selection |
| `python -m learn2fly.build.build_heldout` | Shiu tables to held-out assays | Included populations and assay counts |
| `python -m learn2fly.build.build_waveform` | Ache figure images to voltage traces | Scale bars, stimulus geometry, pop-on |
| `python -m learn2fly.build.build_propagation` | Franconville OSF tables to propagation assays | Pair counts, drugs, stimulation windows |
| `python -m learn2fly.build.build_kenyon` | Inada figures and text to KC targets | Row counts and calibration/prediction roles |
| `python -m learn2fly.build.build_mb_synapses` | Traced synapse feather to mushroom-body contacts, positions, and gamma compartments | Row count and neuropil labels; the compartment rule's MBON05 share is printed, not gated |
| `python -m learn2fly.build.build_spontaneous` | Dweck and Hallem ORN rates | 32 bars, reported mean and range, type mapping |
| `python -m learn2fly.build.build_nagel` | Nagel charge panels to fast/slow excitation split | First-event slow charge fraction |
| `python -m learn2fly.build.build_receptors` | GABA response panels to kinetic and route estimates | Protocol-specific conductance pins |
| `python -m learn2fly.build.build_routes` | Davie and Ozel atlases to receptor priors | Annotation coverage and per-gene expression |
| `python -m learn2fly.build.build_odour` | DoOR and Munch mapping to ethyl-butyrate rates | Receptor and glomerulus coverage |
| `python -m learn2fly.build.build_hallem` | Hallem and Carlson 2006's Table S2 dose series and Table S1 screen, tabulated from Cell's supplement `mmc1.pdf`, to `data/hallem-2006/dose.parquet` with the fitted dose model and its overlay | Table S2's 10^-2 block equals Table S1's own rows exactly; DoOR's `Hallem.2006.EN` equals Table S1 plus the spontaneous rate on at least 95% of matched names; Fig 7C's collapse falls with every decade; the adopted Hill form beats the linear scaling on held-out rms and the constant-fraction form on median error and bias |
| `python -m learn2fly.build.build_bhandawat` | Bhandawat curves and points to transform targets | Panel calibration and curve extraction |
| `python -m learn2fly.build.build_kazama` | Kazama and Gouwens panels to resting, train and raster targets, Gouwens Fig 1C's three holds among them | Current/voltage scales, event detection, amplitudes, Fig 8C's rate and sign |
| `python -m learn2fly.build.build_trains` | Kazama and Wilson 2008 Fig 8D, 8G, 9C, 9D and supplement Fig S8B to S8D, and Kazama and Wilson 2009 Fig 5a, 5c and Supplementary Fig 2a, to `data/kazama-2008/trains.parquet` and `pairs.parquet` with an overlay. The supplements and the 2009 paper are read as vector art. Fig 9B's four currents are read by colour on the publisher's figure | Every axis constant sits on a drawn tick; S8D's refit within 1 s of the stated 7.5; S8B's and Supplementary Fig 2a's pulse intervals; Fig 8D's 28 events at 7 Hz; S8C's bar within 10% of the stimulus clock; Fig 5a's r within 0.02 of the printed 0.64; Fig 9B's charges over the 100 Hz trace's within 2 SEM of Fig 9D's points, and printed against Fig 9C's, which they miss |
| `python -m learn2fly.build.build_handler` | Handler 2019's timing, messenger, receptor and behaviour panels, and Fig S3A's explant traces from the supplement's rendered page, to `data/handler-2019/handler.parquet` with overlays | Each y axis from its ticks or its extent, Fig 2E's six significance calls, Fig 6E's two ratios; Fig S3A's two baselines agree within 5%, its twelve traces are all read, and its ten post-pairing reads rise |
| `python -m learn2fly.build.build_vrontou` | Full-resolution Figure 4 to six PPL1 rate traces and baselines | Each time axis's own ticks, shared printed rate axes, overlay, source type labels |
| `python -m learn2fly.build.build_hige` | Hige 2015's Fig S2 from the supplement PDF, and Figs 3D, 4E and 4H from the paper, to `data/hige-2015/hige.parquet` with overlays: spikes per 1 ms light pulse per cell, the burst's extent, the paired spike and charge ratios of six cells, and the cesium pipette's charge of five, each bar with its SEM | Nine markers under MB320C, four of them PPL1-g1pedc; S2A's first-pulse count inside S2D's range; the 200 ms bar against the pulse spacing; Figs 4E and 4H calibrate against Fig 1F's 80% and a 280 pC sustained charge, and the spike threshold fitted per odour agrees within 0.05; Fig 3D's CS+ fall within the text's 90% +- 3.7%; every bar's SEM positive |

The [asset catalog](../../research/assets/README.md) connects each builder to its source
figures, local paper files, derived tables, and overlays. Source figures are observations;
digitized approximations and model-generated plots have different evidence roles.

### Restoring data

An empty `data/` comes back in this order. `data/papers/` has no single download: copy a saved
one (on 2026-11-02 it came from Learn2Fly's own `data/papers/`). Fetch the sources in
[connectome sources](../../research/data/connectomes.md). Run `build_graph` without
`core.limited`, since its edge feather peaks above the 8 GiB job cap, and check its counts against
the graph invariants. Run the builders above with `build_odour` before `build_spontaneous`, which
reads `odour.parquet`, and with `data/bhandawat-2007/` created first; OSF answers
`build_propagation` with 502 at times, so retry. Then copy every bundle's small files from
`research/assets/bundles/<label>/data/` back under `data/`, newest bundle last, each checked
against its manifest's digest: step 20's `data/operating/`, the reports' tables and their logs.
`mb-synapses.parquet` needs the 2.97 GB traced-only synapse-partner feather and
`build_mb_synapses`, and `build_polarity` Currier's 3.5 GB responses. Files no bundle copied,
such as `learning-rest.json`, tables and arrays over 256 KB and `fit.db`, return only by rerunning
what wrote them; `setpoint.frozen` rebuilds a KC threshold table from its bundled parquet.

## Benchmark reports

| Command | Report |
|---|---|
| `python -m learn2fly.learning.conditioning` | Learning-circuit census, KC-to-MBON range, both DAN modalities, APL rows, the frozen protocol |
| `python -m learn2fly.learning.learning` | Frozen, Handler, record, receptor, reversal, mismatch, Hige, alpha2sc, tonic background, S4, and launch comparison; one named bounds verdict |
| `python -m learn2fly.learning.learning --fit` | Bounded compartment gain refit, ceiling floor and sensitivity, comparison with step 2 |
| `python -m learn2fly.learning.learning --scan` | Twenty gain refits across linear dopamine/calcium kinetics, step 3's instrument; withheld bounds and unpaired coupling |
| `python -m learn2fly.learning.learning --rest` | Sixty-minute Poisson trajectories from three starts, their equilibria and relaxation, rate grid and 40-minute contour |
| `python -m learn2fly.learning.learning --candidates` | Step 4's transduction candidates on the one-KC instrument: each refit on the pinned ratios, every declared row at both tilings, the summary table |
| `python -m learn2fly.learning.learning --audit` | Step 4's audit: the six stimulation-to-measurement items, each variant frozen and refit beside candidate b on the candidate table's rows, the Hige bounds restated on charge |
| `python -m learn2fly.learning.interference` | Step 5: A, B and A's reversal at three overlaps on the silent background and under weak activity, the per-group strength changes, the three mAChR-B arms matched and native, the dense control, the Shen 2023 comparator in two budget accounts |
| `python -m learn2fly.learning.interference --gate` | Step 7's first block: each gate form refit on Handler's two pinned ratios, its 17 declared rows through `learning.candidate_rows`, and the one-KC off-target ratio at each weak rate |
| `python -m learn2fly.learning.interference --voltage` | The KC membrane against its rest under the commanded cue with weak activity, the voltage gate's argument on the instrument that decides the verdict, off the card |
| `python -m learn2fly.core.model_identity --bundle <label> <files...>`, `--check <label>`, `--archive <label>` | A headline result's manifest under `research/assets/bundles/` with its small files copied beside it, its digests recomputed, an older bundle's intact files copied |
| `python -m learn2fly.mushroom_body.representation` | Step 6: the 25-odour bank on three observation models, reliability first, recruitment on Turner's criterion, reuse, the APL, per-claw and PN-statistics arms (`--bank --claws --pn --apl`), and step 5's train on odour cues (`--trained`). `--dilution` repeats an arm at a log10 dilution through the dose model, or at `turner`, `turner-declared`, `chen` or `chen-declared` |
| `python -m learn2fly.mushroom_body.pathway` | Step 12's entry: the odour pathway per KC operating point, recruitment per class and side, the subthreshold read, mapping, PN recruitment and the readouts reached; 65 s. `--entry` is step 12R's: the declared frame and its reference at Turner's dilution, a decade either side and Chen's protocol, each with recruitment per class and its reliability, the pairs' binary z against the split-half repeat, the power statement and the outputs and DANs under each cue |
| `python -m learn2fly.learning.benchmark` | Step 19A: Hige's development row at the tonic rest and the level it solves, the launch arms there, then each arm's naive readout cohort, its live individuals and their frozen twins over the schedule, the probes, the three comparators, every learner's metrics with intervals, the three budgets; `--blocks` and `--arms` select |
| `python -m learn2fly.learning.teacher` | Step 14: the gustatory census on MaleCNS and the circuit with the whole brain live under the GRNs, the light per DAN type and route solved on the frozen twin, 19A's launch block under the light, the DAN reads before and after A's reward with the MBON05-blocked and all-blocked forks and Hafez's resistance, the eight arms on 19A's stream against their twins, the four diagnostics; `--blocks` selects, in order, and `--seeds` the stream's individuals |
| `python -m learn2fly.learning.loop` | Step 13A: the two-hop census, Hige's gamma1pedc charge, spikes and unitary against the level, the APL weight, the resistance, the threshold and the APL loading; Cohn's sign by driver, receptor route and graph; the silencing arms with keyed probes; the outputs under odour; the launch table at the candidate |
| `python -m learn2fly.learning.teaching` | Step 8: Hige's chloride reversal and the APL shunt at it, the KC-to-MBON unitary against Cassenaer and Laurent's and the level that reaches it, the MBON-to-DAN census, the DAN response to a reinforcement pulse before and after one pairing with a silenced-MBON drift control, the re-exposure read, and the launch-length convergence table |
| `python -m learn2fly.mushroom_body.kenyon --held` | The Inada figures under `kenyon.preparation()`: the -60 mV hold at the Kenyon cells' declared reversal in the declared frame, `--frame mixed` the reference arm; `--e-i X` sweeps that reversal, the pipette's -109.3 among the arms |
| `python -m learn2fly.learning.retention` | Step 7: the contrast benchmark on four matched histories at three weak rates, A then B at three overlaps and two intervals under `TONIC`, the association stream in both budget accounts beside Shen 2023, and the deferred odour-driven rows behind `--odour` |
| `python -m learn2fly.learning.induction` | Step 9's rows 1 to 3 on the one-KC instrument: the ceiling's homogeneity and the reachability scan, Vrontou's rates, the per-preparation start, the dose against the pulse count, the potentiation window against the DAN's lead, the sensor bracket, and each receptor arm's messengers against Handler's panels |
| `python -m learn2fly.learning.persistence` | Step 9's rows 4 to 6: the single-input controls and Pribbenow's interventions by the operation each needs, matched histories and one subsequent input, proactive interference against A's age, the recovery diagnostic at RECORD's and at Yang's durations, the DopR2 baseline, Berry's blocked and driven windows, Handler's explant reads, and the outputs silenced |
| `python -m learn2fly.learning.bank` | Step 7's bank: the entry condition on one gamma-4 compartment out to three hours, then the fast gamma and slow alpha bank against every column fast and every column slow at one state, at two overlaps and with B taught backward; `--grid` prints the declared search over the clearance constant off the card |
| `python -m learn2fly.validation.gpu_probe` | Where a launch's time goes: the inert and graded census on both graphs, the kernel, host and rule split of a 25 s launch and of a 3 s probed head both ways, and the per-block floors a graph with no edges gives. `--census` skips the launches, `--grid N` caps the cooperative grid. `--hashes TAG [--against REF] [--device auto|on|off]` hashes the pinned stream slices' spikes and strengths, compares their reads within `HASH_READ_TOL` and times them, about 2 min; `--rule-cost` times the rule frozen, on the host, in the kernel every block and replayed in bulk on 30 s of tonic stream; `--rows TAG` writes part B's rows, kernel time per brain-second on the circuit and the whole brain with CTA 0's phase split, the whole brain's share of lanes at a fixed point over one block at rest, under sugar and after it, and `cuda/bench.cu`'s barrier and reduction costs, about 5 min |
| `python -m learn2fly.validation.gpu_matrix TAG [--against REF]` | Part B's tier-2 matrix: f32 record and probe hashes on the whole brain at rest and under sugar at 1 and 8 brains with continued launches, the circuit at four widths, two launch windows, a capped grid and a 300-run fork under a cue, bit for bit against `REF`, about 6 min |
| `python -m learn2fly.validation.reflexes` | Rest, sugar, bitter, looming, odor, post-stimulus return, nulls |
| `python -m learn2fly.validation.heldout` | Shiu activation and silencing assays |
| `python -m learn2fly.vision.waveform` | GF voltage shape across speeds and conditions |
| `python -m learn2fly.validation.propagation` | Causal response matrix, drugs, and deletion stress test |
| `python -m learn2fly.validation.scorecard` | The contract's rows at one identity: the gate per check, the held-out assays against Shiu's predictions, the GF waveform, propagation against the synapse-count model, picrotoxin, ignition, 19A's stream under the light against Springer and Nawrot, the unsupported rows; `--bundle` logs and bundles the run |
| `python -m learn2fly.mushroom_body.kenyon` | KC input summation, excitability, and APL feedback |
| `python -m learn2fly.mushroom_body.kenyon --circuit --odours` | Bounded mushroom-body odor representation |
| `python -m learn2fly.mushroom_body.kenyon --compartments --odours` | APL-node representation comparison |
| `python -m learn2fly.mushroom_body.kenyon --apl-only` | Graded APL light and drug time courses |
| `python -m learn2fly.olfaction.operating` | Antennal-lobe resting physiology and synapse probes |
| `python -m learn2fly.olfaction.operating --transform fast --transform all --fraction 0.5` | ORN-to-PN transform |
| `python -m learn2fly.olfaction.kazama` | PN current, voltage, event, and resting constraints |
| `python -m learn2fly.olfaction.pn` | The cable against Gouwens' reads, the frame rows at Kazama's hold with the reversal's sensitivity, the cable's dt table, the reduction beside the cable's unitary |
| `python -m learn2fly.olfaction.siz` | Step 10: the reduction against the cable on a held-out second and a reset, each generator per probed cell under both preparations, the SD-matched arm, Gouwens' f-V protocol with the fitted distances, the sub-step table, the branch verdict |
| `python -m learn2fly.olfaction.lobe` | Step 12: the four inhibitory configurations at three pinned PN leaks, the needed and delivered presynaptic factors, the transform with its sustained read and the lateral sign at the pin, the GABA-A bracket, the coupling bound, five whole-brain gate arms, the branch; about 5 min |
| `python -m learn2fly.olfaction.traces` | Step 12: each trace form fitted on Fig 9B's 20 and 100 Hz currents, the 50 and 200 Hz traces' rms, every held-out set's verdict per form; about 7 min |
| `python -m learn2fly.olfaction.generator` | Step 12: Fig 8C's step through each generator with its current solved to the recorded rate, and the persistent sodium conductance's fit and profiles on the DC star |
| `python -m learn2fly.olfaction.synapse` | Step 11: each synapse form fitted on VM2's development set, every held-out and DM4 set's verdict per form, Fig 8G against the two release readings, branches 1 and 2 |
| `python -m learn2fly.olfaction.census` | Step 11 whole: `synapse.py`'s report, then DM4's pair with one antenna and the DM4 and DM1 voltage rows under K, KW and the best form, branch 3 and the verdict |
| `python -m learn2fly.vision.polarity` | Anatomical polarity baseline and LIF flicker |
| `python -m learn2fly.vision.graded` | Graded optic-lobe fit and temporal predictions |
| `python -m learn2fly.olfaction.routes` | Recurrent populations and route evidence |
| `python -m learn2fly.validation.fit` | Candidate search, validation, bounds, and ablations |

`waveform.py --ensemble` compares accepted candidates. `propagation.py --fit` repins the
stimulation/observation calibration. `fit.py` resumes named studies in `data/fit.db`.
Such fits change the development model. Existing evaluation data reused for selection
ceases to be independent validation.

## Numerical scope

`tests/test_lif.py` checks the step recurrence, Brian2 comparison, slow/graded routes,
release resources, terminals, probes, and session continuation.
`tests/test_rule_device.py` checks the rule's forms in the kernel against the numba loop on
random states across five rule variants and three receptor arms, a fifty-dose chain on the
composed map, and one experience run both ways at a block's `launch_ms`, for the timing rule at
2 and 33 runs and for 9R's causal rule in five variants, the factored dose groups included, and
two coarse experiences replayed in bulk against the host rule for both rules, M2's state included.
`tests/test_gpu.py` checks float64 parity, float32 gate outcomes, float32 bits across batch
widths, launch splits and calls under the fixed-point sums, mixed batches, split launches,
an experience's context launched in windows with its efficacy scattered in place, and ptxas's
registers and spill bytes per kernel against their pinned budgets. Its
windowed-context check reconstructs `gpu.launch`'s trial-start convention, which includes the
clip into the window.
`tests/test_rules.py` checks family precedence, forced inputs, and steady initialization.
`tests/test_connectome.py` checks graph transformations and null invariants.
`tests/test_conditioning.py` checks the learning circuit's selection, the two reinforcement
modalities, and the charge readout against its closed form.
`tests/test_plasticity.py` checks the rule's event loop against scipy's integration of the same
equations, the order dependence of its two drives, the receptor arms, launch splits at a spike
and at a pulse, the compartment scatter on the real circuit, the two doses, the efficacy
factor's closed form on the CPU kernel, the touched-pair composition against the dense one, that
its row blocks change no number at any block count, and the session's rule snapshot. The f64 parity of a random efficacy on both kernels is in
`tests/test_gpu.py`. `tests/test_learning.py` checks the verdict, the rule-alone instruments,
and the fit's stored replay against the event loop under any gains.
The remaining test files check specific benchmark instruments and model identity.

`tests/test_pn.py` checks the cable's tree march against a sparse backward-Euler solve, the
reduction's exact propagator against scipy's stiff integration, its sub-step invariance, the
reset, and the DC reads and unitary the reduction inherits from the cable.
`tests/test_lobe.py` checks that the pinned leak restores every table, the matched-charge GABA-A
row, the steady drive's saturation and its inverse, the excitation share at its own state, the
trace forms at `lif`'s constants against step 11's recursions, and the DC star against
`pn.leak_reduced`. `tests/test_lif.py` holds `TAU_I` against a closed-form decay and the Brian2
oracle, and `tests/test_gpu.py` holds `agi` apart from `ag` on the full graph in f64.
`tests/test_siz.py` checks the probe's conductance convention against a replay of the kernel's
voltage, the exponential term's rest, the SD-matched scale, and the distance read.

Passing these tests verifies the implemented cases.
