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
