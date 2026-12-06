# Architecture

```text
data/ (connectome, digitized recordings)
  -> core/connectome.py   the traced graph as a signed CSR, cached as csr-1.npz
  -> model.py             every model number and choice: tables, graph edits, knobs, boundary
  -> core/lif.py          the tables applied per cell, stimuli, the CPU reference kernel
  -> core/session.py      replicate brains that carry state across experiences; forks
  -> core/body.py         closed-loop FlyGym / VNC proprioception & motor bridge
  -> core/gpu.py + cuda/  the batched kernel; core/inputs.py draws its input on the device
  -> validation/          the model (solver, joint) and its reads against the papers
  -> check.py             fast (under 10 s) and full checks against data and physiology
```

## Where to change what

| To change | Edit |
|---|---|
| Any model number or choice: which mechanisms are on, cell families, resistances, routes, decays, release, spontaneous rates, the graph's edits, the knobs and their values, the boundary | `learn2fly/model.py` |
| A mechanism from absent to modeled: its kernel or table support, then its `MECHANISMS` entry's status, switch and neutral values | the module it needs, then `learn2fly/model.py` |
| What a knob field does to a cell (threshold, drive, efficacy, ...) | `solver.FIELDS`, `Bench.build` |
| A new cell-group selector for knobs | `solver.cells` |
| A new graph edit for `model.ARM` | `matched.spec` |
| The boundary's mechanisms (modulation, peptide routes) | `joint.Wiring` |
| The reflex trials and their bounds | `validation/reflexes.py` (`trials`, `CHECKS`) |
| The PER readout and its likelihood | `joint.Population`, `joint.evaluate` |
| The neuron update or spike delivery | `core/cuda/kernel.cu` (`lane`), and `lif._kernel` for the CPU |
| Closed-loop proprioception / motor readout | `core/body.py` (`BodyBridge`) |
| 3D MaleCNS synapse electrotonic proximity | `build/build_geometry.py`, `matched.proximity` (`@prox`) |
| The plasticity rule | `learning/plasticity.py`, `core/cuda/rule.cuh` |
| The learning battery's rows and criteria | `learning/battery.py` (`ROWS`) |
| The whole-MB rate model: a mechanism, its numbers, its readout | `learning/mbrate.py` (`Params`, `Net.step`, `_plastic`, `readout_fit`) |
| The fly's design and rule as a learner on raw bits; the bit task | `learning/general.py`, `learning/bits.py` |

Packages: `build/` turns sources into `data/`; `olfaction/`, `mushroom_body/`, `learning/` and
`vision/` hold each circuit's experiments; `validation/` the whole-brain reads. Run any module
from the repository root as `python -m learn2fly.<package>.<module>`.

## The model

- **Units:** mV, ms, nS, GOhm. dt 0.1 ms; synaptic delay 1.8 ms (18 steps, one kernel block);
  long brain<->VNC tracts (`CONDUCTION_DELAY`) use 1-7 delay blocks via `long_ring`.
- **State per cell:** v; fast conductances ge, gi; slow gs (excitatory/GPCR) and gb (GABA-B /
  mAChR-B); two release resources x (depression) and x2 (slow ORN pool or `FACILITATION`);
  a refractory counter.
- **Update** (exponential Euler, conductances frozen over the step): multiplicative `GPCR` gain
  (`ge_eff = ge * (1 + gpcr * gs)` where `gpcr > 0`), Thevenin dendritic saturation (`R_AX`),
  `IH` hyperpolarization-activated rebound feeding `gs`, and deterministic intrinsic channel
  `NOISE`. E_E 0, E_I -60 (Kenyon cells -78.4), E_K -97 mV.
- **Synapse:** contact count x 0.1 nS x gain (`NETWORK_GAIN`), x `inh_ratio` if inhibitory,
  signed by transmitter (acetylcholine +; GABA, glutamate, histamine -; VNC motor pools carry
  `EXCITATORY_GLUTAMATE_ROUTES`; dopamine, octopamine, serotonin modulatory, routed via slow
  `w_slow` where scoped). `MUSCARINIC_ROUTES` and `GABA_B_ROUTES` split fast/slow shares;
  `@prox` weights feeding/motor contacts by MaleCNS 3D synapse-to-primary-neurite distance.
- **Resistance:** R = `R_X_N` / (input synapses + `SOMA_SYN`), with 2-compartment passive cable
  somatic resistance (`ALPN_G_SOMA`, `ALPN_R_TRUNK`, `ALPN_R_MAX`) on `ALPN` and recorded values
  in `lif.R_IN`.
- **Threshold:** rest + 20 mV where no recording names one; reset to rest; 2.2 ms refractory
  holding v, input landing then dropped.
- **Terminals:** sensory cells and any forced cell spike only when forced (Poisson, drawn on
  the device, with phasic-tonic `TRANSDUCTION` where configured); `driven` cells keep their
  threshold. Light is a conductance at E_E or E_I.
- **Graded:** `APL` and LPTCs (`HSE`, `HSN`, `HSS`, `VS`), pushing
  max(v - (v_rest + `GRADED_V0`), 0) / 10 mV once per block.
- **Electrical:** `model.GAP`'s family pairs couple via passive ohmic conductance
  `I = sum g (V_j - V)` plus chemical-blocker-immune depolarizing spikelets (`gap_sp`, forward
  rectifying on `eLN -> ALPN` and `DNp01 -> TTMn/PSI`, bidirectional on `l-LNv <-> l-LNv`).
- **Baseline:** at least 1 s of spontaneous input before a trial; trial time starts at 0.
- **GPU precision:** f32 state, events summed as int64 fixed point, so a run is bit-identical
  whatever the batch; f64 is the parity mode against `lif`'s numba kernel.

## The kernel

One cooperative launch steps B brains on one graph, a delay block at a time behind two grid
barriers. A lane is one (cell, run); its v, ge, gi and refractory state sit in one 16 B record
(gs, gb, x, x2 in a second for FULL lanes). Per block: the scan reads a bitmap with a bit for
every lane anything could wake (an inbox key, a pending slow sum, a forced step, its awake
verdict) plus a static bitmap of always-on roles, and lists only those lanes; each active lane
integrates its 18 steps in registers; its spikes scatter into the next block's inbox as
order-free int32 sums, and a spike with 64 or more edges goes to a grid-wide queue every CTA
drains. A lane at a fixed point of the no-input map sleeps. Runs in a batch may differ in rule
table column, stimuli and probes, not in graph. Every sum is an integer, so reordering work never
moves a spike.

## Traps

- nvcc cannot compile `torch/extension.h` under MSVC 14.44: `kernel.cu` sees raw pointers only
  and `binding.cpp` does the tensor plumbing. `gpu.build` imports the built `.pyd` directly while
  its sources' digest matches, and compiles (about 40 s) otherwise.
- A loaded `.pyd` is locked on Windows: a second process on another kernel version needs its own
  `TORCH_EXTENSIONS_DIR`.
- A full-mask `__ballot_sync` after a divergent read hangs the GPU at 100%.
- After a kernel edit read `gpu.ext().blocks(False)`: a few extra registers once cut the grid from
  252 to 84 blocks and the speed 2.3x.
- f32 spike trains diverge chaotically after a few hundred ms; compare statistics, not spikes.
- Device caches key on array identity (`_upload`, `routed`, the pushed CSR): mutating a host
  array in place leaves the device copy stale. Build a new array.
- A censored run hit a cap; it is not a firing rate. Ignition is `matched.ignited`'s 10 Hz bound.
- Select cells by synaptic partner, not soma side (MBON05's soma is opposite its dendrites).
- A process pool's workers outlive a killed parent on Windows; run pools under `core.limited`,
  whose job object ends them together. A CUDA process commits about 3.3 GB of host memory and GPU
  allocations count against a job's commit: budget about 3.5 GB a worker under its `--ram-gb`.
