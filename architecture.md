# Architecture

```text
data/ (connectome, digitized recordings)
  -> core/connectome.py   the traced graph as a signed CSR, cached as csr-1.npz
  -> model.py             every model number and choice: tables, graph edits, knobs, boundary
  -> core/lif.py          the tables applied per cell, stimuli, the CPU reference kernel
  -> core/session.py      replicate brains that carry state across experiences; forks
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
| The plasticity rule | `learning/plasticity.py`, `core/cuda/rule.cuh` |
| The learning battery's rows and criteria | `learning/battery.py` (`ROWS`) |
| The whole-MB rate model: a mechanism, its numbers, its readout | `learning/mbrate.py` (`Params`, `Net.step`, `_plastic`, `readout_fit`) |
| The fly's design and rule as a learner on raw bits; the bit task | `learning/general.py`, `learning/bits.py` |
| The Lobe layer (design.md) and its comparators: transformer, Transformer-XL, LSTM | `lobe/layer.py` |
| The Lobe's GPU kernels: top k, event-based use counts, the sparse delta rule, the linear scan, quaternion prefix product | `lobe/kernels.py` |
| The Lobe's text, persistence, image and agent runs, including captured recurrent actor steps | `lobe/tasks.py` |
| The Lobe's structure tests (design.md section 8) | `lobe/structure.py` |

Packages: `build/` turns sources into `data/`; `olfaction/`, `mushroom_body/`, `learning/` and
`vision/` hold each circuit's experiments; `validation/` the whole-brain reads; `lobe/` the
general learner of design.md, its data in `data/lobe/`. Run any module
from the repository root as `python -m learn2fly.<package>.<module>`.

## The model

- **Units:** mV, ms, nS, GOhm. dt 0.1 ms; synaptic delay 1.8 ms (18 steps, one kernel block).
- **State per cell:** v; fast conductances ge, gi; slow gs (excitatory, 80 ms) and gb (GABA-B,
  563 ms); two release resources x, x2; a refractory counter.
- **Update** (exponential Euler, conductances frozen over the step): T = R (ge + gi + gb + gs),
  v_inf = (v_leak + R ((ge + gs) E_E + gi E_I + gb E_K)) / (1 + T),
  v <- v_inf + (v - v_inf) exp(-dt / tau_m) exp(-dt T / tau_m); then the conductances decay.
  E_E 0, E_I -60 (Kenyon cells -78.4), E_K -97 mV.
- **Synapse:** contact count x 0.1 nS x gain (`NETWORK_GAIN` 0.0565), x `inh_ratio` if
  inhibitory, signed by the sender's transmitter (acetylcholine +; GABA, glutamate, histamine -;
  dopamine, octopamine, serotonin modulatory, no membrane effect). An instantaneous jump.
- **Resistance:** R = 4294.63 / input synapses, except the recorded families in `lif.R_IN`.
- **Threshold:** rest + 20 mV where no recording names one; reset to rest; 2.2 ms refractory
  holding v, input landing then dropped.
- **Terminals:** sensory cells and any forced cell spike only when forced (Poisson, drawn on
  the device); `driven` cells keep their threshold. Light is a conductance at E_E or E_I.
- **Graded:** APL only, pushing max(v - v_rest, 0) / 10 mV once per block.
- **Electrical:** `model.GAP`'s family pairs couple reciprocally, I = sum g (V_j - V): each coupled
  cell's voltage at its block's first step is what its partners hold, as a conductance at that
  mean voltage, through the next block (`lif.gap`; `vgap` in the GPU state).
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
