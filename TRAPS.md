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
  gains 0.48-0.495 only. `reflexes.py` pins 0.49. Numbers in `research/shiu-on-malecns.md`.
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
- **Brian2 `(unless refractory)` also drops synaptic input.** The flag sets a conditional write on
  the variable, so `on_pre='g += w'` is a no-op while the target is refractory, and the refractory
  window is R-1 frozen steps after the spike step (`not_refractory` is recomputed in the state
  updater with `>=`). A kernel that accumulates or decays `g` during refractory looks fine on
  spike counts but drifts from Brian2 by a whole delay within 20 ms. `tests/test_lif.py` pins it.
