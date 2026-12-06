# Architecture

```text
data/ (connectome, digitized recordings)
  -> core/connectome.py        the traced graph as a signed CSR (cached csr-1.npz) + uncalled-NT inference
  -> core/compartments.py      real 3D EM multi-compartment cable expansion (+4,407 neuropil arbors via GAP)
  -> core/transcriptomics.py   Davie 2018 + Ozel 2021 scRNA-seq receptor/channel/neuropeptide biophysics
  -> core/unified.py           single unified MaleCNS brain shared by check --unified and all embodiments
  -> model.py                  every model number and choice: 76/76 mechanisms, tables, graph edits, knobs
  -> core/lif.py               per-cell tables, stimuli, calcium/LFP/homeostasis helpers, CPU reference kernel
  -> core/plasticity_engine.py whole-brain vectorized plasticity & memory engine (14 mechanisms, 356k edges)
  -> core/physiology.py        internal states, hormones, circadian clock, sleep, persistence, social, ephaptic
  -> core/session.py           replicate brains carrying state & live plasticity across experiences; forks
  -> core/body.py              closed-loop VNC proprioception, efference copy & motor bridge
  -> vision/em_optic_lobe.py   live 103k-neuron GPU MaleCNS EM optic lobe (R1-R8 -> L/Mi/Tm/T4/T5 -> HS/VS/TuBu)
  -> vision/retina.py          hemispherical compound-eye renderer + MaleCNS visual transducer
  -> embodiment/               arena, 3D flight dome, CX compass, foraging, 24h agency, development, 50-DOF MuJoCo
  -> core/gpu.py + cuda/       the batched kernel; core/inputs.py draws its input on the device
  -> validation/               the model (solver, joint, matched) and its reads against the papers
  -> check.py                  fast (under 10 s), kernel parity, and full checks against data and physiology
```

## Where to change what

| To change | Edit |
|---|---|
| Any model number or choice: which mechanisms are on, cell families, resistances, routes, decays, release, spontaneous rates, the graph's edits, the knobs and their values, the boundary | `learn2fly/model.py` |
| A mechanism's implementation or switch/neutral values | the module it needs, then `learn2fly/model.py` |
| What a knob field does to a cell (threshold, drive, efficacy, resistance_cv, efficacy_cv, age, turnover, arbor, neurogenesis) | `solver.FIELDS`, `Bench.build` |
| A new cell-group selector for knobs | `solver.cells` |
| A graph edit or population/structural transform for `model.ARM` (`+uncalled`, `@sex`, `@indiv`, `@age`, `@turnover`, `@arbor`, `@neurogenesis`) | `matched.spec`, `core/connectome.py` |
| The boundary's mechanisms (modulation, peptide routes) | `joint.Wiring` |
| The reflex trials and their bounds | `validation/reflexes.py` (`trials`, `CHECKS`) |
| The PER readout and its likelihood | `joint.Population`, `joint.evaluate` |
| The neuron update or spike delivery | `core/cuda/kernel.cu` (`lane`), and `lif._kernel` for the CPU |
| Whole-brain plasticity & memory (14 mechanisms over 356,026 edges) | `core/plasticity_engine.py` (`WholeBrainPlasticity`), `core/session.py` |
| Internal states, hormones, circadian clock, sleep, social state, ephaptic coupling | `core/physiology.py` (`Physiology`, `PhysiologyState`, `ephaptic_rates`) |
| Closed-loop proprioception / efference copy / motor readout | `core/body.py` (`BodyBridge`) |
| Compound-eye vision frontend (`HSE`/`VS`, `LC4`/`LPLC2`, `TuBu`/`ER` -> `EPG`, `graded.py` hook) | `vision/retina.py` (`CompoundEye`, `VisualEncoder`) |
| Live 103k-neuron GPU EM optic lobe (`R1-R8` photoreceptors -> `T4/T5`/`HS`/`VS`/`TuBu`) | `vision/em_optic_lobe.py` (`EMOpticLobe`) |
| Real 3D EM multi-compartment cable expansion (`DNa02`, `EPG`, `PEN1`, `ALPN`, `KCg-m`, `MN9`) | `build/build_compartments.py`, `core/compartments.py` (`expand_compartments`) |
| Davie 2018 + Ozel 2021 scRNA-seq receptor/channel biophysics & wireless neuropeptides | `build/build_transcriptomics.py`, `core/transcriptomics.py` (`TranscriptomicAtlas`) |
| Developmental self-organization (homeostasis, unsupervised `ER -> EPG`, MuJoCo motor babbling) | `embodiment/development.py` (`grow_homeostasis`, `grow_visual_compass`, `grow_vnc_reflexes`) |
| Unified living petri-dish fly (168.6k unified brain + 103k EM OL, zero Python cheats, HTML5 & 3D MP4) | `core/unified.py` (`unify_brain`, `load_unified_brain`), `embodiment/living_fly.py` (`run_petri_dish`, `render_3d_mujoco_video`) |
| Quantitative empirical *Drosophila* behavioral validation (41 metrics across 7 domains) | `embodiment/behavior_check.py` (`eval_roaming`, `eval_optomotor_em`, `eval_compass_em`, `eval_foraging_unified`, `eval_circadian_null`, `eval_mujoco_unified`, `eval_flight_3d`) |
| MaleCNS flight circuits (`DLMn/DVMn/b1/b2`, wind `JO-C/E -> PS230`, visual `LC10 -> DNa10`) & 6-DOF aerodynamics | `embodiment/flight.py` (`FlightAtlas`, `FlightAerodynamics`, `calibrate_flight`) |
| 3D enclosed-dome free-flight arena (Reynolds & Frye 2007 Lévy search, odour surge, PAM learning, object tracking, 3D HTML5) | `embodiment/flight_arena.py` (`DomeWorld`, `FlyingFly`, `fit_levy_exponent`, `export_dome_html`) |
| 50-DOF articulated 3D MuJoCo NeuroMechFly v2 (42 legs + 6 flapping wings + 2 proboscis, 3D MP4) | `embodiment/mujoco_fly3d.py` (`MuJoCoFly3D`, `MuJoCoFly3DBody`) |
| 10x-50x fly-blueprint synthetic text brain & CorticoFly hybrid (zero-backprop MB, Product-FlyHash, Plato's Key transplant) | `synth_brain/` (`FlyBrainLM`, `CorticoFly`, `triton_kernels.py`, `NanoGPT`, `benchmark.py`, `scale_bench.py`, `corticofly_bench.py`) |
| Fast rigid-body arena & behavioral/agency experiments | `embodiment/arena.py` (`EmbodiedFly`), `embodiment/experiments.py` |
| Closed-loop CX compass (`EPG`/`Delta7`/`PEN1`/`FC2 -> PFL3 -> DNa02`) menotaxis | `embodiment/compass.py` (`calibrate_compass`) |
| Closed-loop spatial chemotaxis, satiety & appetitive `PAM`/`KC -> MBON` memory | `embodiment/foraging.py` (`calibrate_foraging`, `appetitive_plasticity_config`) |
| Long-horizon 24h unprompted agency & degree-matched rewired-connectome null | `embodiment/agency.py` (`load_agency_brain`, `rewire_connectome`, `run_unprompted_life`) |
| MaleCNS VNC locomotion calibration & 42-DOF FlyGym 2.1 / MuJoCo 3D bridge | `embodiment/vnc_locomotion.py` (`VNCAtlas`, `MuscleActuator`, `calibrate_vnc`), `embodiment/flygym_bridge.py` (`FlyGymBridge`) |
| 3D MaleCNS synapse electrotonic proximity | `build/build_geometry.py`, `matched.proximity` (`@prox`) |
| The MB-only on-device plasticity rule | `learning/plasticity.py`, `core/cuda/rule.cuh` |
| The learning battery's rows and criteria | `learning/battery.py` (`ROWS`) |
| The whole-MB rate model: a mechanism, its numbers, its readout | `learning/mbrate.py` (`Params`, `Net.step`, `_plastic`, `readout_fit`) |
| The fly's design and rule as a learner on raw bits; the bit task | `learning/general.py`, `learning/bits.py` |

Packages: `build/` turns sources into `data/`; `olfaction/`, `mushroom_body/`, `learning/`,
`vision/`, and `embodiment/` hold each circuit's and closed-loop body's experiments; `validation/`
the whole-brain reads. Run any module from the repository root as `python -m learn2fly.<package>.<module>`.

## The model

- **Units:** mV, ms, nS, GOhm. dt 0.1 ms; synaptic delay 1.8 ms (18 steps, one kernel block);
  long brain<->VNC tracts (`CONDUCTION_DELAY`) use 1-7 delay blocks via `long_ring`.
- **State per cell:** v; fast conductances ge, gi; slow gs (excitatory/GPCR) and gb (GABA-B /
  mAChR-B); two release resources x (depression) and x2 (slow ORN pool, `FACILITATION`, or
  `CO_TRANSMISSION` slow-pool depletion); optional `Aux` (`ca` intracellular `[Ca2+]`, `atp`
  metabolic reserve) on FULL lanes; a refractory counter.
- **Update** (exponential Euler, conductances frozen over the step): saturating Michaelis-Menten
  `GPCR` gain (`1 + gpcr * gs / (GPCR_HALF + gs)` when `GPCR_HALF > 0`), Thevenin dendritic
  saturation (`R_AX`), subthreshold A-type K+ (`V_CHANNELS`), Ca2+-activated K+ (`CA_CHANNELS`,
  `INTRACELLULAR_CA`), `IH` rebound feeding `gs`, `DESENSITIZATION` (`1 / (1 + k * g)`),
  `GLIAL_UPTAKE`, `ION_HOMEOSTASIS`, `ENERGY_BUDGET` (`K_ATP`), `TEMPERATURE_C` / `Q10` kinetic
  scaling, `ATTENTION` sensory gain, bit-exact SplitMix64 `STOCHASTIC_RELEASE`, and intrinsic
  channel `NOISE`. E_E 0, E_I -60 (Kenyon cells -78.4), E_K -97 mV.
- **Synapse:** contact count x 0.1 nS x gain (`NETWORK_GAIN`), x `inh_ratio` if inhibitory,
  signed by transmitter (`infer_uncalled_nt` resolves 1,712/2,221 uncalled MaleCNS cells via
  `+uncalled`; acetylcholine +; GABA, glutamate, histamine -; VNC motor pools carry
  `EXCITATORY_GLUTAMATE_ROUTES`; dopamine, octopamine, serotonin modulatory, routed via slow
  `w_slow` where scoped). `RECEPTOR_KINETICS` sets per-family fast/slow `tau_e`/`tau_i`/`tau_s`,
  `MUSCARINIC_ROUTES` and `GABA_B_ROUTES` split fast/slow shares, `GLIAL_MODULATION` adds glial
  slow spillover, and `@prox` weights feeding/motor contacts by MaleCNS 3D proximity.
- **Resistance:** R = `R_X_N` / (input synapses + `SOMA_SYN`), with 2-compartment passive cable
  somatic resistance (`ALPN_G_SOMA`, `ALPN_R_TRUNK`, `ALPN_R_MAX`) on `ALPN` and recorded values
  in `lif.R_IN`.
- **Threshold:** rest + 20 mV where no recording names one; reset to rest; 2.2 ms refractory
  holding v, input landing then dropped.
- **Terminals:** sensory cells and any forced cell spike only when forced (Poisson, drawn on
  the device, with phasic-tonic `TRANSDUCTION` and co-housed ORN `ephaptic_rates` where
  configured); `driven` cells keep their threshold. Light is a conductance at E_E or E_I.
- **Graded:** `APL` and LPTCs (`HSE`, `HSN`, `HSS`, `VS`), pushing
  max(v - (v_rest + `GRADED_V0`), 0) / 10 mV once per block.
- **Electrical:** `model.GAP`'s family pairs couple via passive ohmic conductance
  `I = sum g (V_j - V)` plus chemical-blocker-immune depolarizing spikelets (`gap_sp`, forward
  rectifying on `eLN -> ALPN` and `DNp01 -> TTMn/PSI`, bidirectional on `l-LNv <-> l-LNv`).
- **Plasticity & Physiology:** `WholeBrainPlasticity` runs 14 plasticity/memory mechanisms over
  356,026 disjoint MaleCNS edges inside `Session`; `Physiology` couples thirst, nutrient sensing,
  hormones, 225-cell circadian clock, sleep, persistence, and mating/social state into `Connectome`
  rule tables and `BodyBridge` efference-copy loops; `lif.HomeostaticController`,
  `lif.calcium_trace`, and `lif.lfp` provide homeostatic rate tuning, Ca2+ imaging readout, and
  band-limited LFP/PSD analysis.
- **Baseline:** at least 1 s of spontaneous input before a trial; trial time starts at 0.
- **GPU precision:** f32 state, events summed as int64 fixed point, so a run is bit-identical
  whatever the batch; f64 is the parity mode against `lif`'s numba kernel.

## The kernel

One cooperative launch steps B brains on one graph, a delay block at a time behind two grid
barriers (`84` cooperative blocks on RTX 5080). A lane is one (cell, run); its v, ge, gi and
refractory state sit in one 16 B record (gs, gb, x, x2 in a second for FULL lanes, plus compact
8 B `Aux<T>{ca, atp}` only when active). Per block: the scan reads a bitmap with a bit for
every lane anything could wake (an inbox key, a pending slow sum, a forced step, its awake
verdict) plus a static bitmap of always-on roles, and lists only those lanes; each active lane
integrates its 18 steps in registers (hoisting `has_aux`/`has_ext`/`has_ih` outside the inner
loop so inactive lanes skip global `aux` traffic); its spikes scatter into the next block's inbox
as order-free int32 sums, and a spike with 64 or more edges goes to a grid-wide queue every CTA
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
