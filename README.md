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
2. **Accurate to the papers.** `check` (fast): **`0 problems`** (`104/104` activation, silencing,
   grooming and Ir94e calls, `9/9` antennal lobe, `16/16` gate, `3/3` rest). `check --full`: **15
   problems** on default seeds `87–88` (**0 non-PER failures**: `203/218` PER `loglik -4884.4`,
   `10/10` calcium, `2/2` loom, `6/6` Franconville propagation, `plausible ok`; `19` on unseen seeds
   `100–101`). [findings.md](findings.md) has every row; [architecture.md](architecture.md) maps the
   codebase.
3. **Digital bodies.** Two strict zero-cheating embodiments (sensors → spikes, motor spikes →
   actuation only):
   - **3D articulated FlyGym 2.1 / NeuroMechFly v2**
     ([flygym_bridge.py](learn2fly/embodiment/flygym_bridge.py),
     [vnc_locomotion.py](learn2fly/embodiment/vnc_locomotion.py)): `381` leg MNs across all `42`
     MuJoCo leg DOFs and `650` FeCO proprioceptors; pure-connectome `direct_mn` (zero Python CPG)
     walks forward at `6.19 mm/s` with `12–15 Hz` tripod leg lifts, steers L/R (`52.7°` separation),
     and walks backward on `MDN` (`-2.22 mm`).
   - **Fast compound-eye petri-dish arena** ([arena.py](learn2fly/embodiment/arena.py),
     [living_fly.py](learn2fly/embodiment/living_fly.py)): couples the `169.5k`-node 3D
     multi-compartment transcriptomic brain + live `103k` EM optic lobe with interactive HTML5
     replay and 3D MuJoCo video export.
4. **Emergent behaviour.** All 4 closed-loop behavioural milestones running under strictly
   benign/appetitive protocols: VNC stepping & steering, 360° persistent `EPG` compass (`0.5°` dark
   drift) + `PFL3 → DNa02` menotaxis (`5.2°` guided vs `73°` unguided), cross-arena spatial
   chemotaxis + satiety + appetitive `PAM` associative odour learning (`Reciprocal LI +0.247`), and
   unprompted 24-hour circadian lives (walking, grooming, feeding, local search, `0.00 mm/s` sleep)
   validated against a `99.95%`-rewired exact-degree-matched connectome null.

## Run & verify

Everything defining the core whole-brain model lives in **[learn2fly/model.py](learn2fly/model.py)**
(starting with `MECHANISMS`, all 76 entries). Edit it, then run:

```bash
python -m learn2fly.check --watch      # fast check on every save
python -m learn2fly.check              # fast check once (~16 s, 1 seed)
python -m learn2fly.check --full       # full empirical suite (~270 s, 2 seeds)
python -m learn2fly.check --kernel     # bit-exact f64 CPU/GPU kernel parity (~10 s)
```

Fit knobs to PER data with
`python -m learn2fly.validation.joint --study NAME --sampler cmaes --start STUDY:TRIAL`, then
`python -m learn2fly.check --adopt STUDY:TRIAL`.

Run the closed-loop embodiments and biological microcircuit suites:

```bash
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
