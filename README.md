# Learn2Fly

**Goal.** Build a model of one fly's brain from its connectome that is accurate to the
empirical papers, connect it to a digital fly body, and test what behaviour emerges purely from
the wiring and biophysics.

## Where it stands

1. **Brain & biological microcircuit.** MaleCNS v1.0 (`165,122` traced neurons, `25.6M` edges,
   brain and VNC) as conductance LIF/graded/electrical/modulatory neurons on CUDA (bit-exact f64
   CPU/GPU parity, `84` cooperative blocks) with **76/76** catalogued fly mechanisms modeled and
   active (`0 absent`), including `WholeBrainPlasticity` (`14` mechanisms over `356,026` edges) and
   `Physiology` (hunger, thirst, hormones, 225-cell circadian clock, sleep, persistence, social,
   ephaptic coupling). Four standalone modules replace hand-tuned shortcuts with real biology:
   - **Live 103k-neuron EM optic lobe** ([em_optic_lobe.py](learn2fly/vision/em_optic_lobe.py)):
     `4,107` `R1–R8` photoreceptors → `12.5M` EM synapses → emergent `T4/T5` & `HSE/HSN/VS`
     direction selectivity, `TuBu` landmarks, and closed-loop optomotor turning (`12.4 ms` / `20 ms`
     step).
   - **Real 3D EM multi-compartment cables** ([compartments.py](learn2fly/core/compartments.py)):
     `165,122 → 169,529` nodes (`+4,407` neuropil arbors linked by physics-derived ohmic axial
     conductances on the native kernel; naturally de-shunts `DNa02@LAL` and isolates `PEN1` PB vs
     EB).
   - **scRNA-seq receptor/channel/neuropeptide atlas**
     ([transcriptomics.py](learn2fly/core/transcriptomics.py)): Davie 2018 (57k whole-brain) + Özel
     2021 (optic lobe) across `117` genes (`r = 0.945` cross-atlas), `12` universal constants, and
     `5,698` wireless neuropeptide-receptor pairs.
   - **Developmental self-organization** ([development.py](learn2fly/embodiment/development.py)):
     intrinsic firing-rate homeostasis, unsupervised Fisher/Kim `ER → EPG` visual map growth from
     uniform weights (`mean R = 0.937`, `MAE = 12.5°`), and spontaneous MuJoCo motor-babbling VNC
     reflex refinement (`41.1×` ipsilateral selectivity).
2. **Accurate to the papers — base & single unified brain.**
   - Base `model.py`: `check` (fast) **`0 problems`** (`104/104` calls, `9/9` antennal lobe,
     `16/16` gate, `3/3` rest); `check --full`: **15 problems** on seeds `87–88` (**0 non-PER
     failures**: `203/218` PER `loglik -4884.4`, `10/10` calcium, `2/2` loom, `6/6` Franconville
     propagation, `plausible ok`).
   - Single unified brain ([unified.py](learn2fly/core/unified.py) — composing CX compass,
     foraging, VNC locomotion, flight/wing-steering/wind-anemotaxis/visual-object tracking
     ([flight.py](learn2fly/embodiment/flight.py)), real MaleCNS stop-to-feed/groom brakes,
     Davie/Özel scRNA-seq transcriptomics preserving recorded families, and `14` 3D EM
     multi-compartment cable families; `168,610` compartments): `check --unified` **`0 problems`**
     (`rest 0.06 Hz`, `104/104` calls, `9/9` antennal lobe, `16/16` gate, `3/3` rest).
   [findings.md](findings.md) has every row; [architecture.md](architecture.md) maps the codebase.
3. **Digital bodies (strict zero-cheating).** Sensors → spikes, motor spikes → actuation only
   (no Python landmark shortcuts, resting/saccade coin flips, local-search timers, synthetic dust
   timers, hard kinematic sleep/grooming freezes, or external `DNp09` wake forcing):
   - **50-DOF articulated 3D FlyGym 2.1 / NeuroMechFly v2**
     ([mujoco_fly3d.py](learn2fly/embodiment/mujoco_fly3d.py),
     [flygym_bridge.py](learn2fly/embodiment/flygym_bridge.py),
     [vnc_locomotion.py](learn2fly/embodiment/vnc_locomotion.py)): `42` leg DOFs (`381` leg MNs,
     `650` FeCO proprioceptors) + `6` flapping wing DOFs (`DLMn`/`DVMn`/`b1`/`b2`/`i1`/`hg` →
     quasi-steady SI aerodynamic wrench on `c_thorax`) + `2` proboscis DOFs (`MN9`/`MN4`). On the
     unified brain (`calibrate_vnc=False`, `calibrate_flight=False`), walks in tripod gait at
     `4.87 mm/s` (`3.41/6` stance, `15.2 Hz` stepping, `LF-RF -0.387`, `LF-RM +0.475`) and takes
     off into 3D flight (`max_z 66.8 mm`, `240.9 mm/s`, `204.1 Hz` wingbeat, `+530.6°` yaw, clean
     landing at `1.19 mm`, `MN9` proboscis extension).
   - **3D enclosed-dome free-flight arena** ([flight_arena.py](learn2fly/embodiment/flight_arena.py)):
     replicates Reynolds & Frye (2007) — straight flights punctuated by emergent `b2`-driven banked
     saccades (`100%` airborne, `163–185 mm/s`, `1,324–1,354°/s` peak yaw, Lévy $\mu = 1.54–1.64$),
     hidden bottom odour-source upwind surge (`+87.8 mm/s`, `73.3 mm` min dist), closed-loop 3D
     appetitive `PAM` `KC → MBON` flight learning (`max|dw| = 0.950`, reciprocal `LI = +0.042`,
     zero shock), `LC10/11/12 → DNa10 → b2` 3D moving-object following (`dErr = +55.3°`,
     `DNa10 align = +64.8 Hz`), and zero-dependency interactive 3D HTML5 dome replay.
   - **Fast compound-eye petri-dish arena** ([arena.py](learn2fly/embodiment/arena.py),
     [living_fly.py](learn2fly/embodiment/living_fly.py)): couples the unified `168.6k`-compartment
     brain + live `103k` EM optic lobe (`enable_optic_flow=False`, `enable_landmarks=False`) with
     interactive HTML5 replay and 3D MuJoCo video export.
4. **Empirical *Drosophila* behavioral validation** ([behavior_check.py](learn2fly/embodiment/behavior_check.py)).
   On the exact `0 problems` unified brain under strictly benign/appetitive protocols, **38/41**
   published *Drosophila* behavioral metrics pass across 7 domains: 100% EM-OL optomotor (`3/3`),
   100% EM-OL `EPG` landmark tracking (`2/2`), 3D MuJoCo walking tripod gait (`6/6`), zero-cheat
   roaming (`6/7`), unclamped 24h circadian sleep vs `99.95%`-rewired null (`4/4`), foraging &
   satiety (`4/5`), and 3D enclosed-dome flight, learning, object following & 50-DOF MuJoCo 3D
   flight (`13/14`).

## Run & verify

Everything defining the core whole-brain model lives in **[learn2fly/model.py](learn2fly/model.py)**
(starting with `MECHANISMS`, all 76 entries). Edit it, then run:

```bash
python -m learn2fly.check --watch      # fast check on every save
python -m learn2fly.check              # fast check once (~17 s, 1 seed)
python -m learn2fly.check --unified    # fast check on the unified brain (~46 s, 1 seed)
python -m learn2fly.check --full       # full empirical suite (~270 s, 2 seeds)
python -m learn2fly.check --kernel     # bit-exact f64 CPU/GPU kernel parity (~10 s)
MUJOCO_GL=egl python -m learn2fly.embodiment.behavior_check --exp all  # 41 empirical fly behaviors
```

Fit knobs to PER data with
`python -m learn2fly.validation.joint --study NAME --sampler cmaes --start STUDY:TRIAL`, then
`python -m learn2fly.check --adopt STUDY:TRIAL`.

Run the closed-loop embodiments and biological microcircuit suites:

```bash
# 3D flight dome (Reynolds & Frye 2007 Levy search, odour plume, PAM learning, object tracking + 3D HTML5)
python -m learn2fly.embodiment.flight_arena --exp all --out-html /tmp/fly_dome.html

# 50-DOF articulated 3D MuJoCo walking + wing-flapping flight + proboscis video
MUJOCO_GL=egl python -m learn2fly.embodiment.mujoco_fly3d --duration 1.5 --moving-target --out-mp4 /tmp/fly3d.mp4

# Unified living petri-dish fly (interactive HTML5 replay + 3D MuJoCo video)
MUJOCO_GL=egl python -m learn2fly.embodiment.living_fly --mode both --out-mp4 /tmp/fly.mp4 --out-html /tmp/fly.html

# Closed-loop behavioural loops (all strictly benign / appetitive)
MUJOCO_GL=egl python -m learn2fly.embodiment.flygym_bridge          # Loop 1: 42-DOF 3D MuJoCo direct_mn & dn_hybrid
python -m learn2fly.embodiment.compass --exp all                    # Loop 2: 360 deg EPG ring, dark PEN1 & PFL3 menotaxis
python -m learn2fly.embodiment.foraging --exp all                   # Loop 3: chemotaxis, satiety & appetitive PAM memory
python -m learn2fly.embodiment.agency --exp all                     # Loop 4: 24h unprompted life vs rewired-connectome null

# Biological microcircuit standalone verifications
python -m learn2fly.vision.em_optic_lobe                            # 103k-neuron GPU EM optic lobe from R1-R8
python -m learn2fly.core.compartments                               # 3D EM multi-compartment cables & f64 parity
python -m learn2fly.core.transcriptomics                            # Davie 2018 + Ozel 2021 scRNA-seq biophysics
MUJOCO_GL=egl python -m learn2fly.embodiment.development --stage all # homeostasis, ER->EPG growth & motor babbling
```

## Data

`data/` is untracked. The connectome comes from MaleCNS v1.0 (Berg et al., Cell 2026, CC-BY 4.0):
`body-annotations`, `body-neurotransmitters`, `connectome-weights`, and `syn-partners` from
`storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/` into
`data/malecns-v1.0/`, FlyWire v783 annotations (Schlegel, commit 17fc5772) into `data/flywire-v783/`,
Shiu's `Drosophila_brain_model` files into `data/shiu-2024/`, and the Davie 2018 (`GSE107451`) +
Özel 2021 (`GSE142787`) scRNA-seq atlases into `data/atlases/`. Build local caches with
`python -m learn2fly.build.build_graph`, `build_compartments`, and `build_transcriptomics`; each
recording target has its builder in `learn2fly/build/`.
