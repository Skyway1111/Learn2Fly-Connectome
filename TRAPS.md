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
- **A type-preserving null is not a null for a type-level assay.** The Shiu 2024 held-out assays
  activate or silence whole cell types and read a type, so `rewired(within=type)` keeps every
  path they test. It beat the real wiring on held-out mean on 3 of 3 seeds. Read a within-type
  pass as "the assay lives at the type level", and use the mixed null for the wiring claim.
- **Shiu's split-GAL4 pickle and Supp Table 3 disagree on case.** The pickle says `Asteroid`,
  the table `asteroid`. `build_heldout.py` matches lower-cased names.
- **Python block-buffers stdout when redirected, optuna logs to stderr.** A `fit.py` log shows
  every trial and none of the report until exit. Run `python -u` when tailing a long run.
- **The CPU kernel is memory-bandwidth bound, not core bound.** One run on 2 threads takes
  1.05 s per simulated second alone and 2.97 s with six others beside it. Seven 2-thread workers
  give 1.3-1.6x over one 14-thread run, not the 3.3x a thread scan predicts. `benchmarks.md`.
  More CPU processes will not make a fit fast; the GPU port will.
- **Brian2 `(unless refractory)` also drops synaptic input.** The flag sets a conditional write on
  the variable, so `on_pre='g += w'` is a no-op while the target is refractory, and the refractory
  window is R-1 frozen steps after the spike step (`not_refractory` is recomputed in the state
  updater with `>=`). A kernel that accumulates or decays `g` during refractory looks fine on
  spike counts but drifts from Brian2 by a whole delay within 20 ms. `tests/test_lif.py` pins it.
