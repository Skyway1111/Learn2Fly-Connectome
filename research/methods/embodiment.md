# Embodiment interfaces

Survey recorded 2026-09-11. Package versions and platform support require verification before installation.

## FlyGym / NeuroMechFly v2 (EPFL Ramdya lab)
- Paper: Wang-Chen et al., Nature Methods 2024, https://www.nature.com/articles/s41592-024-02497-y
- Code: https://github.com/NeLy-EPFL/flygym (Apache-2.0); docs https://neuromechfly.org/
- Current: v2.1.0, Python >=3.12,<3.15, `mujoco>=3.9,<3.10`, numpy 2, numba. Extras: `warp` (warp-lang 1.14 +
  mujoco_warp 3.9, GPU batched physics, NVIDIA only), `rl` (gymnasium 1.x, SB3 2.7), `examples`. v2.0 (2026-04)
  moved to the MuJoCo MjSpec API; v2.0.2 added vision on the GPU path (partial).
- Body: micro-CT mesh, 65 segments, 42 actuated leg DoFs under position control, per-leg adhesion actuators,
  default physics dt 1e-4 s.
- Observation dict: joint angles, velocities and torques, body pose and velocity, per-leg contact forces,
  end-effector positions, orientation and cardinal vectors, vision (2 eyes x 721 ommatidia x 2 channels from
  per-ommatidium cameras), olfaction (odor intensity at antennae and maxillary palps). Action dict: 42 joint
  targets plus 6 adhesion flags. Built-in controllers: CPG, decentralized rule-based, hybrid, kinematic replay of
  DeepFly3D poses. Shapes are from the Nature Methods paper; neuromechfly.org/api_ref returned 404 the 2026-09-11 survey, so
  confirm against the installed package.
- Existing connectome hookups: the fly-following task drives the leg controller from the flyvis optic-lobe model
  (v1.0, 2024); Eon's embodied fly wires the Shiu LIF brain to it (unreleased). Both go from descending neurons to a
  hand-written leg controller. The survey did not verify a physiologically validated closed loop through a VNC model.
- Windows: pyproject has no OS restriction and MuJoCo ships Windows wheels, but CI runs Linux only and headless
  rendering docs assume EGL. Expect the CPU path to run natively and the Warp GPU path to be untested. Eon documents
  WSL2 for the brain side. Native Windows and WSL2 paths require an installation-specific check.

## flybody (Google DeepMind and Janelia, Turaga lab)
- Vaxenburg et al., Nature 2025, https://www.nature.com/articles/s41586-025-09029-4 ; code
  https://github.com/TuragaLab/flybody (Apache-2.0). MuJoCo, 67 segments, 102 DoF, walking imitation, flight
  imitation, vision-guided flight tasks. Policies trained with DMPO via Acme and Ray (TensorFlow, Python 3.10).
- Scope: flight and walking tasks with a TF/Acme RL stack and no olfaction or
  connectome-facing sensory layer. The choice depends on the feedback or control question and the required sensory interfaces.

## Proprioceptive transmission as an intermediate experiment

Dallmann et al. 2025 measures leg-proprioceptor activity and selective presynaptic inhibition
across movement conditions. The data support a candidate replay experiment before a complete
body: constrain input and transmission in each movement state, then predict a withheld state.
This tests state-dependent sensory transmission without assigning every mismatch to body control.
Sources: [study](https://www.nature.com/articles/s41586-025-09554-2) and
[data](https://datadryad.org/dataset/doi:10.5061/dryad.gqnk98t16).

## Integration requirements

Use a minimal environment when it is sufficient to test heading-map learning or outcome feedback.
For a complete body, identify the motor and sensory variables transmitted at each update and
measure delay sensitivity. GF escape outputs include electrical transmission, so a chemical-only
motor-neuron readout cannot validate that path. Score behavior beside physiology and causal
interventions. A trained decoder can implement the behavior independently of the connectome.
