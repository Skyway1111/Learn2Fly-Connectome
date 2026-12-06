"""Full 50-DOF articulated 3D NeuroMechFly v2 MuJoCo embodiment for MaleCNS whole-brain flight & walking.

Couples a live MaleCNS whole-brain `Session` (+ `Physiology`, `WholeBrainPlasticity`,
`BodyBridge`, and optional `EMOpticLobe`) to a 50-DOF articulated 3D NeuroMechFly v2 in
FlyGym 2.1 / MuJoCo:
- Actuated biological DOFs (50 total, `JointPreset.ALL_BIOLOGICAL`):
  - 42 leg DOFs (`ActuatedDOFPreset.LEGS_ACTIVE_ONLY`, exact `vnc.MuscleActuator` order)
  - 6 wing DOFs (`c_thorax-{l,r}_wing-{yaw,pitch,roll}`)
  - 2 proboscis DOFs (`c_head-c_rostrum-pitch`, `c_rostrum-c_haustellum-pitch`)
- Strict zero-cheating materialism:
  - Ground locomotion: pure MaleCNS leg MNs -> `vnc.MuscleActuator` -> 42 leg DOFs & adhesion.
  - 3D flight: pure MaleCNS wing MNs (`DLMn`/`DVMn`/`b1`/`b2`/`i1`/`hg`) -> `FlightAerodynamics`
    -> 6-DOF wing stroke kinematics & physical SI aerodynamic wrench converted to MuJoCo units
    (`mj_data.xfrc_applied[thorax_body_id]`, CoM-compensated) with legs tucked during flight.
  - Feeding PER: pure MaleCNS `MN9` (rostrum) & `MN4a/b` (haustellum) -> 3D proboscis extension.
  - Sensory loop: 42-DOF leg FeCO/contact proprioception, 721-ommatidia vision (optional
    `EMOpticLobe` or `CompoundEyeEncoder` + moving-target `LC10/11/12`), 3D bilateral antennal
    olfaction (`ORN_*` + Su 2012 ephaptic coupling), 3D relative wind (`JO-C/E`), and ground
    sucrose gustation (`LB3b/c/d`).
"""

from __future__ import annotations

import argparse
import gc
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from learn2fly.core import body, lif, physiology, plasticity_engine, session
from learn2fly.embodiment import vnc_locomotion as vnc
from learn2fly.embodiment.flight import (
    FlightAerodynamics,
    FlightAtlas,
    FlightCommand,
    calibrate_flight,
)
from learn2fly.embodiment.flygym_bridge import (
    DEFAULT_ODOR_PROFILE,
    CompoundEyeEncoder,
    _quat_to_yaw,
    _safe_corr,
    _split_side,
    _union,
    configure_headless_gl,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from learn2fly.core.connectome import Connectome
    from learn2fly.core.physiology import Physiology
    from learn2fly.core.plasticity_engine import WholeBrainPlasticity
    from learn2fly.vision.em_optic_lobe import EMOpticLobe

WING_DOF_NAMES: tuple[str, ...] = (
    "c_thorax-l_wing-yaw",
    "c_thorax-l_wing-pitch",
    "c_thorax-l_wing-roll",
    "c_thorax-r_wing-yaw",
    "c_thorax-r_wing-pitch",
    "c_thorax-r_wing-roll",
)
PROBOSCIS_DOF_NAMES: tuple[str, ...] = (
    "c_head-c_rostrum-pitch",
    "c_rostrum-c_haustellum-pitch",
)

# Verified FlyGym 2.1.1 NeuroMechFly units: mm, g, s (gravity = -9810 mm/s^2, mass ~ 1.024e-3 g).
# 1 N = 1 kg*m/s^2 = 1e6 g*mm/s^2; 1 N*m = 1 kg*m^2/s^2 = 1e9 g*mm^2/s^2.
_SI_FORCE_TO_MJ: float = 1e6
_SI_TORQUE_TO_MJ: float = 1e9
_WORLD_Z = np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _quat_to_rpy(quat: np.ndarray) -> tuple[float, float, float]:
    """Extract `(roll, pitch, yaw)` in radians from MuJoCo `(w, x, y, z)` quaternion."""
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


@dataclass(frozen=True)
class MuJoCoFly3DConfig:
    """Configuration for the 50-DOF articulated 3D MuJoCo NeuroMechFly v2 embodiment."""

    dt_ms: float = 10.0
    kp_leg: float = 50.0
    kp_wing: float = 30.0
    kp_proboscis: float = 20.0
    spawn_position: tuple[float, float, float] = (0.0, 0.0, 0.8)
    enable_vision: bool = True
    enable_olfaction: bool = True
    enable_wind: bool = True
    enable_physiology: bool = True
    enable_plasticity: bool = False
    wind_xy_mm_s: tuple[float, float] = (60.0, 0.0)
    odor_source_xyz_mm: tuple[float, float, float] = (60.0, 15.0, 1.0)
    moving_target: bool = False
    target_orbit_mm: float = 45.0
    target_z_mm: float = 18.0
    target_omega_rad_s: float = 1.2
    save_video: str | None = None
    camera_res: tuple[int, int] = (368, 480)
    playback_speed: float = 0.25
    adhesion_gain: float = 1.0
    warmup_s: float = 0.05
    calibrate_vnc: bool = False
    calibrate_flight: bool = False
    efference_copy: bool = True
    efference_gain_ns: float = 2.0
    ephaptic_strength: float = 0.5
    odor_sigma_mm: float = 25.0
    odor_peak_hz: float = 120.0
    sugar_patch_radius_mm: float = 8.0
    output_fps: int = 25


@dataclass(frozen=True)
class Fly3DStepMetrics:
    """Physical 3D flight/walking/proboscis and MaleCNS neural telemetry from one tick."""

    t_s: float
    thorax_xyz: tuple[float, float, float]
    vel_xyz_mm_s: tuple[float, float, float]
    yaw_rad: float
    pitch_rad: float
    roll_rad: float
    speed_mm_s: float
    ground_speed_mm_s: float
    displacement_mm: float
    airborne: bool
    wingbeat_hz: float
    wing_amp_lr: tuple[float, float]
    saccade_lr: tuple[float, float]
    lift_n: float
    thrust_n: float
    yaw_torque: float
    landing_drive: float
    airborne_drive: float
    contacts_n: int
    mean_contact_force: float
    feco_input_hz: float
    leg_mn_hz: float
    mn9_hz: float
    mn4_hz: float
    proboscis_ext: float
    vision_flow: tuple[float, float]
    vision_loom: float
    odor_lr: tuple[float, float]
    wind_lr: tuple[float, float]
    sugar_contact: bool
    target_xyz: tuple[float, float, float] | None = None
    target_bearing_rad: float = 0.0
    contacts_per_leg: tuple[bool, ...] = ()
    leg_femur_pitch: tuple[float, ...] = ()
    leg_coxa_roll: tuple[float, ...] = ()


class MuJoCoFly3DBody:
    """Pure 50-DOF articulated 3D NeuroMechFly v2 MuJoCo body, world, kinematics, and aerodynamics."""

    def __init__(self, cfg: MuJoCoFly3DConfig) -> None:
        configure_headless_gl()
        import flygym
        import mujoco
        from flygym.anatomy import ActuatedDOFPreset, AxisOrder, JointPreset, Skeleton
        from flygym.compose.fly import ActuatorType, NeuroMechFly
        from flygym.compose.pose import KinematicPosePreset
        from flygym.compose.world import FlatGroundWorld
        from flygym.utils.math import Rotation3D

        self.cfg = cfg
        self._mj = mujoco
        self._actuator_type = ActuatorType.POSITION

        # 1. Build 50-DOF NeuroMechFly v2 (`ALL_BIOLOGICAL` skeleton: 42 leg + 6 wing + 2 proboscis)
        fly = NeuroMechFly(name="nmf", mirror_left2right=True)
        skel = Skeleton(axis_order=AxisOrder.YAW_PITCH_ROLL, joint_preset=JointPreset.ALL_BIOLOGICAL)
        fly.add_joints(skel, neutral_pose=KinematicPosePreset.NEUTRAL)

        all_dofs = {d.name: d for d in skel.iter_jointdofs()}
        leg_dofs = list(skel.get_actuated_dofs_from_preset(ActuatedDOFPreset.LEGS_ACTIVE_ONLY))
        wing_dofs = [all_dofs[name] for name in WING_DOF_NAMES]
        prob_dofs = [all_dofs[name] for name in PROBOSCIS_DOF_NAMES]
        if len(leg_dofs) != 42:
            msg = f"expected 42 leg DOFs, got {len(leg_dofs)}"
            raise RuntimeError(msg)

        fly.add_actuators(
            leg_dofs, ActuatorType.POSITION, neutral_input=KinematicPosePreset.NEUTRAL, kp=cfg.kp_leg
        )
        fly.add_actuators(
            wing_dofs, ActuatorType.POSITION, neutral_input=KinematicPosePreset.NEUTRAL, kp=cfg.kp_wing
        )
        fly.add_actuators(
            prob_dofs,
            ActuatorType.POSITION,
            neutral_input=KinematicPosePreset.NEUTRAL,
            kp=cfg.kp_proboscis,
        )
        fly.add_leg_adhesion(gain=cfg.adhesion_gain)
        if cfg.enable_vision:
            fly.add_vision()
        fly.colorize()

        cam = (
            fly.add_tracking_camera(pos_offset=(-1.5, -10.5, 6.0), fovy=35.0)
            if cfg.save_video
            else None
        )

        # 2. Build 3D arena world with perimeter landmarks, floor odour/sucrose disc, & optional target
        world = FlatGroundWorld(half_size=1000.0)
        self._populate_world(world)
        world.add_fly(
            fly,
            spawn_position=cfg.spawn_position,
            spawn_rotation=Rotation3D("quat", (1.0, 0.0, 0.0, 0.0)),
        )
        self.fly = fly
        self.world = world
        self.sim = flygym.Simulation(world)
        self._renderer = None
        self._video_saved = False
        if cam is not None and cfg.save_video:
            self._renderer = self.sim.set_renderer(
                cam,
                camera_res=cfg.camera_res,
                playback_speed=cfg.playback_speed,
                output_fps=cfg.output_fps,
            )

        # 3. Map joint/body indices & physical mass/gravity from compiled MuJoCo model
        act_order = list(fly.get_actuated_jointdofs_order(ActuatorType.POSITION))
        if len(act_order) != 50:
            msg = f"expected 50 actuated DOFs (42 leg + 6 wing + 2 proboscis), got {len(act_order)}"
            raise RuntimeError(msg)

        all_joint_names = [d.name for d in fly.get_jointdofs_order()]
        self._leg_joint_idx = np.array([all_joint_names.index(d.name) for d in leg_dofs], np.int32)
        self._act_joint_idx = np.array([all_joint_names.index(d.name) for d in act_order], np.int32)

        pose_lookup = fly.get_pose_lookup(KinematicPosePreset.NEUTRAL)
        self.rest_leg_angles = np.array([float(pose_lookup[d.name]) for d in leg_dofs], np.float64)
        self.rest_angles_50 = np.zeros(50, np.float64)
        self.rest_angles_50[:42] = self.rest_leg_angles

        # Flight tucked-leg posture (femur elevated, tibia flexed cleanly under thorax)
        self._tuck_leg_angles = self.rest_leg_angles.copy()
        for li in range(6):
            base = li * 7
            self._tuck_leg_angles[base + 3] -= 0.28  # femur lift
            self._tuck_leg_angles[base + 5] += 0.50  # tibia tuck

        self.seg_names = [s.name for s in fly.get_bodysegs_order()]
        self._thorax_seg_idx = self.seg_names.index("c_thorax")
        self._l_ant_seg_idx = self.seg_names.index("l_funiculus")
        self._r_ant_seg_idx = self.seg_names.index("r_funiculus")

        m = self.sim.mj_model
        # Tune wing & proboscis hinge dynamics: FlyGym defaults all biological joints to high passive
        # damping (0.5) & stiffness (10.0), which would low-pass-filter 200 Hz wingbeats at ~9.5 Hz.
        for name in WING_DOF_NAMES:
            jid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"nmf/{name}"))
            dadr = int(m.jnt_dofadr[jid])
            m.jnt_stiffness[jid] = 0.0
            m.dof_damping[dadr] = 0.008
            m.dof_armature[dadr] = 5e-6
        for name in PROBOSCIS_DOF_NAMES:
            jid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"nmf/{name}"))
            m.jnt_stiffness[jid] = 0.0

        self.thorax_body_id = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "nmf/c_thorax"))
        # Root freejoint dof address for numerical-blowup velocity guard
        root_jnt = int(m.body_jntadr[self.thorax_body_id])
        self._free_dof_adr = int(m.jnt_dofadr[root_jnt]) if root_jnt >= 0 else -1

        self.total_mass_g = float(
            sum(
                m.body_mass[bi]
                for bi in range(m.nbody)
                if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bi) or "").startswith("nmf/")
            )
        )
        self.body_mass_kg = self.total_mass_g * 1e-3
        self.gravity_m_s2 = abs(float(m.opt.gravity[2])) * 1e-3

        self._target_mocap_id = -1
        if cfg.moving_target:
            bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "moving_target"))
            if bid >= 0:
                self._target_mocap_id = int(m.body_mocapid[bid])

        self.eye_encoder: CompoundEyeEncoder | None = None
        self._vel6 = np.zeros(6, np.float64)
        self._wing_phase = 0.0
        self._rostrum_ext = 0.0
        self._haustellum_ext = 0.0
        self._prev_targets = self.rest_angles_50.copy()
        self._origin_xyz = np.zeros(3, np.float64)
        self.reset()

        if cfg.enable_vision:
            _ = self.sim.get_ommatidia_readouts(self.fly.name)
            self.eye_encoder = CompoundEyeEncoder.from_id_map(self.sim.retina.ommatidia_id_map)

    def _populate_world(self, world: object) -> None:
        """Add perimeter landmark pillars, floor odour/sucrose disc, and optional orbiting 3D target."""
        mj = self._mj
        wb = world.mjcf_root.worldbody
        # Subtle perimeter visual pillars at r = 120 mm (inside 250 mm camera zfar)
        n_pillars = 12
        for k in range(n_pillars):
            ang = 2.0 * math.pi * k / n_pillars
            wb.add_geom(
                name=f"arena_pillar_{k}",
                type=mj.mjtGeom.mjGEOM_CYLINDER,
                size=[2.5, 25.0, 0.0],
                pos=[120.0 * math.cos(ang), 120.0 * math.sin(ang), 25.0],
                rgba=[0.18, 0.22, 0.28, 1.0] if k % 2 == 0 else [0.36, 0.42, 0.48, 1.0],
                contype=0,
                conaffinity=0,
            )
        # Visual floor sucrose / odour patch disc
        ox, oy, _ = self.cfg.odor_source_xyz_mm
        wb.add_geom(
            name="odor_sucrose_patch",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[self.cfg.sugar_patch_radius_mm, 0.12, 0.0],
            pos=[ox, oy, 0.12],
            rgba=[0.94, 0.72, 0.16, 0.92],
            contype=0,
            conaffinity=0,
        )
        # Animated orbiting 3D visual target sphere (mocap body)
        if self.cfg.moving_target:
            tb = wb.add_body(
                name="moving_target",
                mocap=True,
                pos=[self.cfg.target_orbit_mm, 0.0, self.cfg.target_z_mm],
            )
            tb.add_geom(
                name="moving_target_geom",
                type=mj.mjtGeom.mjGEOM_SPHERE,
                size=[2.5, 0.0, 0.0],
                rgba=[0.92, 0.18, 0.35, 1.0],
                contype=0,
                conaffinity=0,
            )

    def reset(self) -> None:
        """Reset MuJoCo simulation, settle onto ground, and clear flight/proboscis state."""
        self.sim.reset()
        self.sim.warmup(duration_s=self.cfg.warmup_s)
        self.sim.mj_data.xfrc_applied[self.thorax_body_id] = 0.0
        if self.eye_encoder is not None:
            self.eye_encoder.reset()
        q_all = self.sim.get_joint_angles(self.fly.name).astype(np.float64)
        self._prev_targets = q_all[self._act_joint_idx].copy()
        self._prev_targets[42:] = 0.0
        self._wing_phase = 0.0
        self._rostrum_ext = 0.0
        self._haustellum_ext = 0.0
        pos = self.sim.mj_data.xpos[self.thorax_body_id]
        self._origin_xyz = np.array([float(pos[0]), float(pos[1]), float(pos[2])], np.float64)
        self._update_moving_target(0.0)

    def _update_moving_target(self, t_s: float) -> np.ndarray | None:
        """Advance orbiting 3D target mocap body and return its world `(x, y, z)` in mm."""
        if not self.cfg.moving_target or self._target_mocap_id < 0:
            return None
        ang = self.cfg.target_omega_rad_s * t_s
        xyz = np.array(
            [
                self.cfg.target_orbit_mm * math.cos(ang),
                self.cfg.target_orbit_mm * math.sin(ang),
                self.cfg.target_z_mm,
            ],
            dtype=np.float64,
        )
        self.sim.mj_data.mocap_pos[self._target_mocap_id] = xyz
        return xyz

    def read_thorax_kinematics(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(pos_mm[3], vel_mm_s[3], angvel_rad_s[3], quat_wxyz[4])` of thorax in world frame."""
        m, d = self.sim.mj_model, self.sim.mj_data
        self._mj.mj_objectVelocity(
            m, d, self._mj.mjtObj.mjOBJ_BODY, self.thorax_body_id, self._vel6, 0
        )
        pos = d.xpos[self.thorax_body_id].copy()
        angvel = self._vel6[:3].copy()
        vel = self._vel6[3:6].copy()
        quat = d.xquat[self.thorax_body_id].copy()
        return pos, vel, angvel, quat

    def read_leg_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Return 42-DOF leg `(angles, velocities)` in exact `vnc.LEGS` order."""
        q_all = self.sim.get_joint_angles(self.fly.name).astype(np.float64)
        qd_all = self.sim.get_joint_velocities(self.fly.name).astype(np.float64)
        return q_all[self._leg_joint_idx], qd_all[self._leg_joint_idx]

    def step_physics(
        self,
        cmd: FlightCommand,
        wrench_fn: Callable[..., np.ndarray],
        *,
        dt_ms: float | None = None,
        leg_targets: np.ndarray | None = None,
        adhesion: np.ndarray | None = None,
        mn9_hz: float = 0.0,
        mn4_hz: float = 0.0,
    ) -> np.ndarray | None:
        """Advance MuJoCo physics across substeps with wing flapping, 3D aero wrench, & proboscis."""
        step_ms = self.cfg.dt_ms if dt_ms is None else float(dt_ms)
        dt_s = step_ms / 1000.0
        sub_dt = float(self.sim.timestep)
        n_sub = max(1, round(dt_s / sub_dt))
        m, d = self.sim.mj_model, self.sim.mj_data
        tid = self.thorax_body_id

        # Update proboscis extension smoothly from decoded MaleCNS MN9 (rostrum) & MN4 (haustellum)
        alpha_p = 1.0 - math.exp(-dt_s / 0.04)
        self._rostrum_ext += alpha_p * (float(np.clip(mn9_hz / 80.0, 0.0, 1.0)) - self._rostrum_ext)
        self._haustellum_ext += alpha_p * (
            float(np.clip(mn4_hz / 80.0, 0.0, 1.0)) - self._haustellum_ext
        )

        # Build end-of-tick leg targets & adhesion (tuck legs & release adhesion when airborne)
        airborne_drive = float(cmd.airborne_drive)
        landing_drive = float(np.clip(cmd.landing_drive, 0.0, 1.0))
        flying_wings = float(cmd.wingbeat_hz) > 20.0
        if airborne_drive > 0.3:
            # Blend from tucked flight posture back toward extended landing gear as landing_drive rises
            tuck_w = float(np.clip((airborne_drive - 0.3) / 0.4, 0.0, 1.0)) * (1.0 - 0.85 * landing_drive)
            base_legs = self.rest_leg_angles if leg_targets is None else np.asarray(leg_targets, np.float64)
            end_legs = base_legs + tuck_w * (self._tuck_leg_angles - base_legs)
            adh = np.zeros(6, np.float64)
        else:
            end_legs = self.rest_leg_angles if leg_targets is None else np.asarray(leg_targets, np.float64)
            adh = np.ones(6, np.float64) if adhesion is None else np.asarray(adhesion, np.float64)

        self.sim.set_leg_adhesion_states(self.fly.name, adh)
        start_legs = self._prev_targets[:42].copy()
        start_wings = self._prev_targets[42:48].copy()
        start_prob = self._prev_targets[48:50].copy()
        end_prob = np.array([-1.10 * self._rostrum_ext, 1.20 * self._haustellum_ext], np.float64)

        targets = np.empty(50, np.float64)
        wb_hz = min(float(cmd.wingbeat_hz), 220.0)
        amp_l = float(np.clip(cmd.amp_l, 0.0, 1.4))
        amp_r = float(np.clip(cmd.amp_r, 0.0, 1.4))
        target_xyz: np.ndarray | None = None

        for s in range(1, n_sub + 1):
            frac = s / n_sub
            targets[:42] = start_legs + frac * (end_legs - start_legs)
            targets[48:50] = start_prob + frac * (end_prob - start_prob)

            if self.cfg.moving_target:
                target_xyz = self._update_moving_target(float(self.sim.time))

            # Read live thorax velocity & attitude for aerodynamic wrench
            self._mj.mj_objectVelocity(m, d, self._mj.mjtObj.mjOBJ_BODY, tid, self._vel6, 0)
            angvel = self._vel6[:3]
            vel_m_s = self._vel6[3:6] * 1e-3
            yaw = _quat_to_yaw(d.xquat[tid])

            if flying_wings:
                self._wing_phase = (self._wing_phase + 2.0 * math.pi * wb_hz * sub_dt) % (2.0 * math.pi)
                sp = math.sin(self._wing_phase)
                cp = math.cos(self._wing_phase)
                # Verified FlyGym 2.1.1 wing kinematics (mirror_left2right=True):
                # roll = horizontal sweep (-1.25 mid-stroke), pitch = stroke-plane elevation, yaw = feathering
                targets[42] = 0.55 * amp_l * cp
                targets[43] = 0.35 * amp_l * sp - 0.15
                targets[44] = -1.25 - 0.65 * amp_l * sp
                targets[45] = 0.55 * amp_r * cp
                targets[46] = 0.35 * amp_r * sp - 0.15
                targets[47] = -1.25 - 0.65 * amp_r * sp

                wrench_si = np.asarray(
                    wrench_fn(
                        cmd,
                        body_mass_kg=self.body_mass_kg,
                        gravity=self.gravity_m_s2,
                        yaw_rad=yaw,
                        vel_xyz_m_s=vel_m_s,
                        angvel_xyz_rad_s=angvel,
                    ),
                    dtype=np.float64,
                )
                f_mj = wrench_si[:3] * _SI_FORCE_TO_MJ
                t_mj = wrench_si[3:6] * _SI_TORQUE_TO_MJ

                # Passive aerodynamic dihedral/pendular damping (flapping wings sit dorsal to CoM):
                # stabilizes roll/pitch without touching yaw turning or neural roll/pitch banking.
                up_world = d.xmat[tid].reshape(3, 3)[:, 2]
                tilt_axis = np.cross(up_world, _WORLD_Z)
                wb_scale = min(wb_hz / 200.0, 1.2)
                t_pend_mj = wb_scale * (
                    0.35 * tilt_axis - np.array([0.07 * angvel[0], 0.07 * angvel[1], 0.0])
                )

                # Shift force application from thorax xipos to whole-body subtree_com
                r_lever = d.xipos[tid] - d.subtree_com[tid]
                d.xfrc_applied[tid, :3] = f_mj
                d.xfrc_applied[tid, 3:] = t_mj + t_pend_mj - np.cross(r_lever, f_mj)
            else:
                # Fold wings cleanly back over abdomen when grounded
                targets[42:48] = (1.0 - frac) * start_wings
                d.xfrc_applied[tid] = 0.0

            self.sim.set_actuator_inputs(self.fly.name, self._actuator_type, targets)
            self.sim.step()
            self._clamp_numerical_blowup()
            if self._renderer is not None:
                self.sim.render_as_needed()

        self._prev_targets = targets.copy()
        return target_xyz

    def _clamp_numerical_blowup(self) -> None:
        """Safety guard ONLY against unphysical MuJoCo numerical blowup (|v| > 2 m/s)."""
        if self._free_dof_adr < 0:
            return
        d = self.sim.mj_data
        adr = self._free_dof_adr
        qv = d.qvel[adr : adr + 6]
        if not np.all(np.isfinite(qv)):
            qv[:] = 0.0
            return
        lin_norm = float(np.linalg.norm(qv[:3]))
        if lin_norm > 2000.0:  # 2.0 m/s in mm/s
            qv[:3] *= 2000.0 / lin_norm
        ang_norm = float(np.linalg.norm(qv[3:6]))
        if ang_norm > 40.0:
            qv[3:6] *= 40.0 / ang_norm

    def save_video(self) -> Path | None:
        """Write buffered rendered frames to `cfg.save_video` if enabled and not yet saved."""
        if self._renderer is None or not self.cfg.save_video or self._video_saved:
            return None
        out = Path(self.cfg.save_video)
        out.parent.mkdir(parents=True, exist_ok=True)
        self._renderer.save_video(out)
        self._video_saved = True
        return out

    def close(self) -> None:
        """Save video if configured and release MuJoCo simulation resources."""
        try:
            self.save_video()
        finally:
            self.sim.close()


class MuJoCoFly3D:
    """Closed-loop 50-DOF 3D NeuroMechFly v2 <-> MaleCNS whole-brain flight, walking & feeding."""

    def __init__(
        self,
        c: Connectome,
        p: lif.Params,
        *,
        cfg: MuJoCoFly3DConfig | None = None,
        seed: int = 0,
        phys: Physiology | None = None,
        plasticity: WholeBrainPlasticity | None = None,
        optic_lobe: EMOpticLobe | None = None,
    ) -> None:
        self.cfg = MuJoCoFly3DConfig() if cfg is None else cfg
        if self.cfg.calibrate_vnc:
            c = vnc.calibrate_vnc(c, p)
        if self.cfg.calibrate_flight:
            c = calibrate_flight(c, p)
        self.c = c
        self.p = p
        self.seed = seed
        self.optic_lobe = optic_lobe

        # 1. Build 50-DOF MuJoCo 3D body first so exact mass is shared with aerodynamics
        self.body = MuJoCoFly3DBody(self.cfg)

        # 2. Connectome atlases, aerodynamics decoder, physiology, efference copy & optional plasticity
        self.atlas = vnc.VNCAtlas.of(c)
        self.flight_atlas = FlightAtlas.of(c)
        self.aero = FlightAerodynamics(self.flight_atlas, mass_mg=self.body.total_mass_g * 1e3)
        self.physiology: Physiology | None = (
            phys
            if phys is not None
            else (physiology.Physiology.of(c) if self.cfg.enable_physiology else None)
        )
        self.body_bridge = body.BodyBridge.of(c, physiology=self.physiology)
        self.plasticity: WholeBrainPlasticity | None = (
            plasticity
            if plasticity is not None
            else (
                plasticity_engine.WholeBrainPlasticity.of(c, replicates=1)
                if self.cfg.enable_plasticity
                else None
            )
        )
        self.session = session.Session(c, p, seeds=(seed,), plasticity=self.plasticity)

        # Sensory neuron pools: looming (LC4/LPLC2), bilateral ORNs, and sucrose gustatory (LB3b/c/d)
        self.lc4_l, self.lc4_r = _split_side(c, c.select(["LC4"]))
        self.lplc2_l, self.lplc2_r = _split_side(c, c.select(["LPLC2"]))
        self.orn_lr: dict[str, tuple[np.ndarray, np.ndarray]] = {
            glom: _split_side(c, c.select([f"ORN_{glom}"])) for glom in DEFAULT_ODOR_PROFILE
        }
        sugar = c.select(["LB3b", "LB3c", "LB3d"])
        self.sugar_grn = sugar if sugar.size else c.select(["LB3a", "LB3b", "LB3c", "LB3d"])

        self.record_cells = _union(
            self.atlas.record_cells,
            self.flight_atlas.record_cells,
            self.body_bridge.record_all,
        )

        # 3. Antagonistic 42-DOF leg muscle actuator
        self.muscle = vnc.MuscleActuator(self.atlas, self.body.rest_leg_angles)
        self._last_cmd = FlightCommand(
            wingbeat_hz=0.0,
            amp_l=0.0,
            amp_r=0.0,
            saccade_l=0.0,
            saccade_r=0.0,
            thrust_n=0.0,
            lift_n=0.0,
            yaw_torque=0.0,
            pitch_torque=0.0,
            roll_torque=0.0,
            landing_drive=0.0,
            airborne_drive=0.0,
        )

    @property
    def sim(self) -> object:
        return self.body.sim

    def reset(self) -> None:
        """Reset MuJoCo physics, muscle actuator, and optional EMOpticLobe state."""
        self.body.reset()
        self.muscle.reset()
        if self.optic_lobe is not None:
            self.optic_lobe.reset()

    def _encode_proprioception(
        self,
        q_legs: np.ndarray,
        qdot_legs: np.ndarray,
        contact_forces: np.ndarray,
        *,
        grounded: bool,
        dt_ms: float,
    ) -> tuple[list[lif.Stimulus], float]:
        """Encode 42-DOF leg proprioception (FeCO) & grounded campaniform/tactile load."""
        cells: list[np.ndarray] = []
        rates: list[np.ndarray] = []
        f_norms = np.linalg.norm(contact_forces, axis=-1) if grounded else np.zeros(6, np.float64)

        def push(idx: np.ndarray, hz: float) -> None:
            if idx.size and hz > 0.5:
                cells.append(idx)
                rates.append(np.full(idx.size, min(hz, 250.0), np.float64))

        for i, leg in enumerate(vnc.LEGS):
            lp = self.atlas.leg_proprio[leg]
            base = i * 7
            dq = q_legs[base : base + 7] - self.body.rest_leg_angles[base : base + 7]
            dqdot = qdot_legs[base : base + 7]

            flex_dev = max(float(dq[5]), 0.0) + 0.5 * max(float(-dq[3]), 0.0)
            ext_dev = max(float(-dq[5]), 0.0) + 0.5 * max(float(dq[3]), 0.0)
            ext_vel = max(float(-dqdot[5]), 0.0) + 0.5 * max(float(dqdot[3]), 0.0)
            flex_vel = max(float(dqdot[5]), 0.0) + 0.5 * max(float(-dqdot[3]), 0.0)
            speed = float(np.mean(np.abs(dqdot)))
            posture = math.sqrt(float(dq[0] ** 2 + dq[1] ** 2 + dq[2] ** 2))
            load = float(f_norms[i])

            push(lp.claw_flex, 10.0 + 180.0 * flex_dev)
            push(lp.claw_ext, 10.0 + 180.0 * ext_dev)
            push(lp.hook_ext_vel, 35.0 * ext_vel)
            push(lp.hook_flex_vel, 35.0 * flex_vel)
            push(lp.club_vel, 25.0 * speed)
            push(lp.other_co, 15.0 * speed + 40.0 * (flex_dev + ext_dev))
            push(lp.hair_plate, 8.0 + 120.0 * posture)
            if grounded:
                push(lp.campaniform, 45.0 * load)
                push(lp.other_leg_prop, 15.0 * load + 20.0 * speed)
                push(lp.tactile, 22.0 * load)

        if not cells:
            return [], 0.0
        all_idx = np.concatenate(cells).astype(np.int32)
        all_hz = np.concatenate(rates).astype(np.float64)
        uniq, inv = np.unique(all_idx, return_inverse=True)
        merged = np.zeros(uniq.size, np.float64)
        np.maximum.at(merged, inv, all_hz)
        return [lif.Stimulus(uniq, 1.0, 0.0, dt_ms, scale=merged)], float(merged.mean())

    def _encode_vision(
        self,
        thorax_pos: np.ndarray,
        target_xyz: np.ndarray | None,
        dt_ms: float,
    ) -> tuple[list[lif.Stimulus], tuple[float, float], float, float]:
        """Encode 721-ommatidia vision (EMOpticLobe or HRC + loom) & moving-target LC10/11/12."""
        if not self.cfg.enable_vision:
            return [], (0.0, 0.0), 0.0, 0.0

        stims: list[lif.Stimulus] = []
        om = self.body.sim.get_ommatidia_readouts(self.body.fly.name)
        flow_lr = (0.0, 0.0)
        loom_mean = 0.0

        if self.optic_lobe is not None:
            lum = np.asarray(om, np.float32).mean(axis=-1)
            ol_out = self.optic_lobe.step(lum[0], lum[1], dt_ms=dt_ms)
            stims.extend(
                self.optic_lobe.to_brain_stimuli(
                    dt_ms, include_hs=True, include_vs=True, include_tubu=True
                )
            )
            flow_lr = (float(ol_out.get("HSE_L", 0.0)), float(ol_out.get("HSE_R", 0.0)))
        elif self.body.eye_encoder is not None:
            flow_h, flow_v, loom = self.body.eye_encoder.encode(om, dt_ms / 1000.0)
            for idx, g_val in (
                (self.body_bridge.hs_left, float(flow_h[0]) * 18.0),
                (self.body_bridge.hs_right, float(flow_h[1]) * 18.0),
                (self.body_bridge.vs_left, float(flow_v[0]) * 18.0),
                (self.body_bridge.vs_right, float(flow_v[1]) * 18.0),
            ):
                if idx.size and abs(g_val) > 1e-4:
                    stims.append(
                        lif.Stimulus(
                            idx,
                            0.0,
                            0.0,
                            dt_ms,
                            conductance_ns=float(np.clip(abs(g_val), 0.0, 6.0)),
                            inhibitory=(g_val < 0.0),
                        )
                    )
            loom_l = float(np.clip(loom[0] * 45.0, 0.0, 180.0))
            loom_r = float(np.clip(loom[1] * 45.0, 0.0, 180.0))
            for idx, hz in (
                (self.lc4_l, loom_l),
                (self.lc4_r, loom_r),
                (self.lplc2_l, loom_l),
                (self.lplc2_r, loom_r),
            ):
                if idx.size and hz > 1.0:
                    stims.append(lif.Stimulus(idx, hz, 0.0, dt_ms, driven=True))
            flow_lr = (float(flow_h[0]), float(flow_h[1]))
            loom_mean = float(0.5 * (loom[0] + loom[1]))

        # Small-object visual projection neurons (LC10/11/12) from 3D target bearing in head frame
        bearing = 0.0
        if self.cfg.moving_target and target_xyz is not None:
            rel_world = target_xyz - thorax_pos
            dist = float(np.linalg.norm(rel_world))
            if dist > 1e-3:
                rot = self.body.sim.mj_data.xmat[self.body.thorax_body_id].reshape(3, 3)
                rel_body = rot.T @ rel_world
                bearing = math.atan2(float(rel_body[1]), float(rel_body[0]))
                elev = math.atan2(float(rel_body[2]), math.hypot(float(rel_body[0]), float(rel_body[1])))
                # Monocular anterior-lateral visual field receptive response (+bearing = left eye)
                if abs(bearing) < 2.35 and abs(elev) < 1.2:
                    vis_gain = float(np.clip(60.0 / max(dist, 8.0), 0.15, 1.5)) * math.cos(elev)
                    hz_l = 160.0 * vis_gain * max(0.0, math.sin(max(bearing, 0.0)))
                    hz_r = 160.0 * vis_gain * max(0.0, math.sin(max(-bearing, 0.0)))
                    # Binocular frontal overlap within +/-18 deg
                    if abs(bearing) < 0.32:
                        front = 60.0 * vis_gain * (1.0 - abs(bearing) / 0.32)
                        hz_l += front
                        hz_r += front
                    if self.flight_atlas.obj_vpn_l.size and hz_l > 1.0:
                        stims.append(
                            lif.Stimulus(self.flight_atlas.obj_vpn_l, min(hz_l, 220.0), 0.0, dt_ms)
                        )
                    if self.flight_atlas.obj_vpn_r.size and hz_r > 1.0:
                        stims.append(
                            lif.Stimulus(self.flight_atlas.obj_vpn_r, min(hz_r, 220.0), 0.0, dt_ms)
                        )

        return stims, flow_lr, loom_mean, bearing

    def _encode_olfaction(
        self, body_positions: np.ndarray, dt_ms: float
    ) -> tuple[list[lif.Stimulus], tuple[float, float]]:
        """Sample 3D Gaussian odour plume at left/right antennae with Su 2012 ephaptic coupling."""
        if not self.cfg.enable_olfaction:
            return [], (0.0, 0.0)
        src = np.asarray(self.cfg.odor_source_xyz_mm, np.float64)
        inv_2s2 = 0.5 / max(self.cfg.odor_sigma_mm * self.cfg.odor_sigma_mm, 1e-6)
        dl = body_positions[self.body._l_ant_seg_idx] - src
        dr = body_positions[self.body._r_ant_seg_idx] - src
        c_l = math.exp(-float(np.dot(dl, dl)) * inv_2s2)
        c_r = math.exp(-float(np.dot(dr, dr)) * inv_2s2)

        stims: list[lif.Stimulus] = []
        for side_i, conc in ((0, c_l), (1, c_r)):
            raw_rates = {g: self.cfg.odor_peak_hz * w * conc for g, w in DEFAULT_ODOR_PROFILE.items()}
            coupled = physiology.ephaptic_rates(raw_rates, strength=self.cfg.ephaptic_strength)
            for glom, hz in coupled.items():
                if hz <= 0.5:
                    continue
                idx = self.orn_lr[glom][side_i]
                if idx.size:
                    stims.append(lif.Stimulus(idx, float(hz), 0.0, dt_ms))
        return stims, (c_l, c_r)

    def _encode_wind(
        self, vel_mm_s: np.ndarray, dt_ms: float
    ) -> tuple[list[lif.Stimulus], tuple[float, float]]:
        """Encode 3D relative wind in body frame onto bilateral Johnston's organ (`JO-C/E`)."""
        if not self.cfg.enable_wind:
            return [], (0.0, 0.0)
        wx, wy = self.cfg.wind_xy_mm_s
        v_air_world = np.array([wx - vel_mm_s[0], wy - vel_mm_s[1], -vel_mm_s[2]], np.float64)
        rot = self.body.sim.mj_data.xmat[self.body.thorax_body_id].reshape(3, 3)
        v_air_body = rot.T @ v_air_world
        # Headwind flows toward -x in body frame; lateral wind from +y hits left antenna stronger
        headwind = max(-float(v_air_body[0]), 0.0)
        lat_from_l = max(-float(v_air_body[1]), 0.0)
        lat_from_r = max(float(v_air_body[1]), 0.0)
        w_l = float(np.clip((headwind + 1.25 * lat_from_l) / 100.0, 0.0, 1.5))
        w_r = float(np.clip((headwind + 1.25 * lat_from_r) / 100.0, 0.0, 1.5))

        stims: list[lif.Stimulus] = []
        hz_l = min(140.0 * w_l, 200.0)
        hz_r = min(140.0 * w_r, 200.0)
        if self.flight_atlas.wind_jo_l.size and hz_l > 1.0:
            stims.append(lif.Stimulus(self.flight_atlas.wind_jo_l, hz_l, 0.0, dt_ms))
        if self.flight_atlas.wind_jo_r.size and hz_r > 1.0:
            stims.append(lif.Stimulus(self.flight_atlas.wind_jo_r, hz_r, 0.0, dt_ms))
        return stims, (w_l, w_r)

    def _encode_gustation(
        self, thorax_pos: np.ndarray, *, grounded: bool, dt_ms: float
    ) -> tuple[list[lif.Stimulus], bool]:
        """Excite `LB3b/c/d` sugar GRNs when grounded inside the floor sucrose patch."""
        if not grounded or not self.sugar_grn.size:
            return [], False
        ox, oy, _ = self.cfg.odor_source_xyz_mm
        dist_xy = math.hypot(float(thorax_pos[0]) - ox, float(thorax_pos[1]) - oy)
        if dist_xy <= self.cfg.sugar_patch_radius_mm:
            return [lif.Stimulus(self.sugar_grn, 160.0, 0.0, dt_ms)], True
        return [], False

    def step(
        self,
        dt_ms: float | None = None,
        extra_stimuli: Sequence[lif.Stimulus] = (),
    ) -> Fly3DStepMetrics:
        """Execute one closed-loop 3D brain-body tick: sense -> MaleCNS -> decode -> MuJoCo."""
        step_ms = self.cfg.dt_ms if dt_ms is None else float(dt_ms)
        dt_s = step_ms / 1000.0

        # 1. Read live 3D MuJoCo kinematics, leg state, ground contacts, and target position
        thorax_pos, vel_mm_s, _, _ = self.body.read_thorax_kinematics()
        q_legs, qdot_legs = self.body.read_leg_state()
        found, forces, *_ = self.body.sim.get_ground_contact_info(self.body.fly.name)
        body_pos = self.body.sim.get_body_positions(self.body.fly.name)
        contacts_n = int((found > 0).sum())
        grounded = contacts_n > 0 and self._last_cmd.airborne_drive <= 0.3
        target_xyz = self.body._update_moving_target(float(self.body.sim.time))

        # 2. Encode biological sensory modalities into MaleCNS stimuli
        prop_stims, feco_hz = self._encode_proprioception(
            q_legs, qdot_legs, forces, grounded=grounded, dt_ms=step_ms
        )
        vis_stims, vis_flow, vis_loom, target_bearing = self._encode_vision(
            thorax_pos, target_xyz, step_ms
        )
        odor_stims, odor_lr = self._encode_olfaction(body_pos, step_ms)
        wind_stims, wind_lr = self._encode_wind(vel_mm_s, step_ms)
        gust_stims, sugar_contact = self._encode_gustation(
            thorax_pos, grounded=grounded, dt_ms=step_ms
        )

        speed_3d = float(np.linalg.norm(vel_mm_s))
        locomotor = float(np.clip(speed_3d / 20.0, 0.0, 1.0))
        combined_extra = (
            tuple(vis_stims)
            + tuple(prop_stims)
            + tuple(odor_stims)
            + tuple(wind_stims)
            + tuple(gust_stims)
            + tuple(extra_stimuli)
        )
        stims = self.body_bridge.encode(
            step_ms,
            locomotor=locomotor,
            efference_copy=self.cfg.efference_copy,
            efference_gain_ns=self.cfg.efference_gain_ns,
            extra=combined_extra,
        )

        # 3. Advance MaleCNS whole-brain Session
        t0 = self.session.t_ms
        spikes = self.session.run(step_ms, stims, record=self.record_cells)[0]
        t1 = t0 + step_ms

        # 4. Decode MaleCNS motor pools: legs, flight wings, and proboscis (MN9/MN4)
        leg_targets, adhesion = self.muscle.step(spikes, t0, t1, step_ms)
        leg_mn_hz = float(spikes.rate(self.atlas.all_leg_mns, t0, t1))
        mn9_hz = float(spikes.rate(self.atlas.non_leg_motors["rostrum"].all, t0, t1))
        mn4_hz = float(spikes.rate(self.atlas.non_leg_motors["haustellum"].all, t0, t1))

        cmd = self.aero.decode_spikes(
            spikes,
            t0,
            t1,
            speed_mm_s=speed_3d,
            vz_mm_s=float(vel_mm_s[2]),
            z_mm=float(thorax_pos[2]),
        )
        self._last_cmd = cmd

        # Update efference copy & internal PhysiologyState (flight burns 3x metabolic rate; MN9 ingests sugar)
        self.body_bridge.last_turn = self.body_bridge.decode_turn(spikes, t0, t1)
        if self.physiology is not None:
            ingested = (0.15 * min(mn9_hz / 80.0, 1.0) * dt_s) if (sugar_contact and mn9_hz > 15.0) else 0.0
            self.body_bridge.phys_state = self.physiology.step(
                dt_s,
                spikes,
                state=self.body_bridge.phys_state,
                sugar_intake=ingested,
                metabolic_rate=3.0 if cmd.wingbeat_hz > 20.0 else 1.0,
                wake_activity=max(locomotor, 0.35 if cmd.wingbeat_hz > 20.0 else 0.2),
            )

        # 5. Step 50-DOF MuJoCo 3D physics with wing flapping, aerodynamic wrench, & proboscis
        target_after = self.body.step_physics(
            cmd,
            self.aero.mujoco_wrench,
            dt_ms=step_ms,
            leg_targets=leg_targets,
            adhesion=adhesion,
            mn9_hz=mn9_hz,
            mn4_hz=mn4_hz,
        )

        # 6. Read updated 3D state & telemetry
        pos_after, vel_after, _, quat_after = self.body.read_thorax_kinematics()
        roll, pitch, yaw = _quat_to_rpy(quat_after)
        found_after, forces_after, *_ = self.body.sim.get_ground_contact_info(self.body.fly.name)
        q_legs_after, _ = self.body.read_leg_state()
        dq_legs = q_legs_after - self.body.rest_leg_angles
        disp_3d = float(np.linalg.norm(pos_after - self.body._origin_xyz))
        spd_3d = float(np.linalg.norm(vel_after))
        spd_xy = math.hypot(float(vel_after[0]), float(vel_after[1]))
        airborne_now = (int((found_after > 0).sum()) == 0 and float(pos_after[2]) > 2.2) or (
            cmd.wingbeat_hz > 20.0 and float(pos_after[2]) > 2.0
        )

        return Fly3DStepMetrics(
            t_s=float(self.body.sim.time),
            thorax_xyz=(float(pos_after[0]), float(pos_after[1]), float(pos_after[2])),
            vel_xyz_mm_s=(float(vel_after[0]), float(vel_after[1]), float(vel_after[2])),
            yaw_rad=yaw,
            pitch_rad=pitch,
            roll_rad=roll,
            speed_mm_s=spd_3d,
            ground_speed_mm_s=spd_xy,
            displacement_mm=disp_3d,
            airborne=airborne_now,
            wingbeat_hz=float(cmd.wingbeat_hz),
            wing_amp_lr=(float(cmd.amp_l), float(cmd.amp_r)),
            saccade_lr=(float(cmd.saccade_l), float(cmd.saccade_r)),
            lift_n=float(cmd.lift_n),
            thrust_n=float(cmd.thrust_n),
            yaw_torque=float(cmd.yaw_torque),
            landing_drive=float(cmd.landing_drive),
            airborne_drive=float(cmd.airborne_drive),
            contacts_n=int((found_after > 0).sum()),
            mean_contact_force=float(np.linalg.norm(forces_after, axis=-1).mean()),
            feco_input_hz=feco_hz,
            leg_mn_hz=leg_mn_hz,
            mn9_hz=mn9_hz,
            mn4_hz=mn4_hz,
            proboscis_ext=float(0.5 * (self.body._rostrum_ext + self.body._haustellum_ext)),
            vision_flow=vis_flow,
            vision_loom=vis_loom,
            odor_lr=odor_lr,
            wind_lr=wind_lr,
            sugar_contact=sugar_contact,
            target_xyz=(
                (float(target_after[0]), float(target_after[1]), float(target_after[2]))
                if target_after is not None
                else None
            ),
            target_bearing_rad=target_bearing,
            contacts_per_leg=tuple(bool(v > 0) for v in found_after),
            leg_femur_pitch=tuple(float(dq_legs[i * 7 + 3]) for i in range(len(vnc.LEGS))),
            leg_coxa_roll=tuple(float(dq_legs[i * 7 + 2]) for i in range(len(vnc.LEGS))),
        )

    def rollout(
        self,
        duration_s: float,
        stimulus_fn: Callable[[float, FlightAtlas, vnc.VNCAtlas, float], Sequence[lif.Stimulus]]
        | None = None,
    ) -> list[Fly3DStepMetrics]:
        """Run closed-loop 3D simulation for `duration_s` seconds."""
        n_steps = max(1, round(duration_s * 1000.0 / self.cfg.dt_ms))
        history: list[Fly3DStepMetrics] = []
        for k in range(n_steps):
            t_s = k * (self.cfg.dt_ms / 1000.0)
            extra = (
                ()
                if stimulus_fn is None
                else stimulus_fn(t_s, self.flight_atlas, self.atlas, self.cfg.dt_ms)
            )
            history.append(self.step(extra_stimuli=extra))
        self.body.save_video()
        return history

    def close(self) -> None:
        """Save video (if configured) and release MuJoCo + GPU Session resources."""
        try:
            self.body.close()
        finally:
            self.session.state = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass


def summarize_3d_rollout(hist: Sequence[Fly3DStepMetrics]) -> dict[str, float]:
    """Summarize 3D altitude, path length, flight fraction, speed, yaw turns, tripod gait & MN9."""
    if not hist:
        return {"steps": 0.0, "finite": 1.0}
    pts = np.array([m.thorax_xyz for m in hist], np.float64)
    diffs = np.diff(pts, axis=0) if len(pts) > 1 else np.zeros((0, 3), np.float64)
    path_3d = float(np.linalg.norm(diffs, axis=-1).sum())
    disp_3d = float(np.linalg.norm(pts[-1] - pts[0]))
    dur_s = max(hist[-1].t_s - hist[0].t_s, 1e-6) if len(hist) > 1 else 1e-6

    yaws = np.unwrap([m.yaw_rad for m in hist])
    heading_deg = math.degrees(float(yaws[-1] - yaws[0]))
    total_yaw_deg = math.degrees(float(np.abs(np.diff(yaws)).sum())) if len(yaws) > 1 else 0.0

    air_mask = np.array([m.airborne for m in hist], bool)
    speeds = np.array([m.speed_mm_s for m in hist], np.float64)
    mean_flight_speed = float(speeds[air_mask].mean()) if air_mask.any() else 0.0

    all_finite = all(
        math.isfinite(x)
        for m in hist
        for x in (*m.thorax_xyz, *m.vel_xyz_mm_s, m.yaw_rad, m.wingbeat_hz, m.mn9_hz, m.leg_mn_hz)
    )
    out: dict[str, float] = {
        "steps": float(len(hist)),
        "duration_s": dur_s,
        "finite": 1.0 if all_finite else 0.0,
        "dx_mm": float(pts[-1, 0] - pts[0, 0]),
        "dy_mm": float(pts[-1, 1] - pts[0, 1]),
        "dz_mm": float(pts[-1, 2] - pts[0, 2]),
        "max_z_mm": float(pts[:, 2].max()),
        "final_z_mm": float(pts[-1, 2]),
        "total_path_3d_mm": path_3d,
        "disp_3d_mm": disp_3d,
        "airborne_fraction": float(air_mask.mean()),
        "mean_flight_speed_mm_s": mean_flight_speed,
        "mean_speed_mm_s": float(speeds.mean()),
        "heading_deg": heading_deg,
        "total_yaw_turn_deg": total_yaw_deg,
        "mean_wingbeat_hz": float(np.mean([m.wingbeat_hz for m in hist])),
        "max_wingbeat_hz": float(np.max([m.wingbeat_hz for m in hist])),
        "mean_contacts": float(np.mean([m.contacts_n for m in hist])),
        "mean_feco_hz": float(np.mean([m.feco_input_hz for m in hist])),
        "mean_leg_mn_hz": float(np.mean([m.leg_mn_hz for m in hist])),
        "mean_mn9_hz": float(np.mean([m.mn9_hz for m in hist])),
        "max_mn9_hz": float(np.max([m.mn9_hz for m in hist])),
        "max_proboscis_ext": float(np.max([m.proboscis_ext for m in hist])),
        "mean_odor_l": float(np.mean([m.odor_lr[0] for m in hist])),
        "mean_odor_r": float(np.mean([m.odor_lr[1] for m in hist])),
        "sugar_contact_fraction": float(np.mean([1.0 if m.sugar_contact else 0.0 for m in hist])),
    }

    # Ground tripod gait metrics over grounded ticks
    gnd = [m for m in hist if not m.airborne and m.contacts_per_leg]
    if len(gnd) >= 3:
        plc = np.array([m.contacts_per_leg for m in gnd], np.int32)
        duties = plc.mean(axis=0)
        for i, leg in enumerate(vnc.LEGS):
            out[f"duty_{leg}"] = float(duties[i])
        gnd_kin = [m for m in gnd if m.leg_femur_pitch and m.leg_coxa_roll]
        if len(gnd_kin) >= 3:
            fp = np.array([m.leg_femur_pitch for m in gnd_kin], np.float64)
            cr = np.array([m.leg_coxa_roll for m in gnd_kin], np.float64)
            dt_tick = max(dur_s / max(len(hist) - 1, 1), 1e-4)
            out["quadrature"] = float(
                np.mean(
                    [_safe_corr(fp[:, i], np.gradient(cr[:, i], dt_tick)) for i in range(len(vnc.LEGS))]
                )
            )
            out["tripod_lflm"] = _safe_corr(fp[:, 0], fp[:, 1])
            out["tripod_lfrf"] = _safe_corr(fp[:, 0], fp[:, 3])
            out["tripod_lfrm"] = _safe_corr(fp[:, 0], fp[:, 4])
    return out


def _takeoff_flight_landing_stimulus(
    duration_s: float,
) -> Callable[[float, FlightAtlas, vnc.VNCAtlas, float], tuple[lif.Stimulus, ...]]:
    """Appetitive takeoff -> 3D flight + turn -> landing schedule via real MaleCNS DNs."""
    t_takeoff = 0.20 * duration_s
    t_turn = 0.50 * duration_s
    t_land = 0.78 * duration_s

    def _fn(
        t_s: float, fatlas: FlightAtlas, vatlas: vnc.VNCAtlas, dt_ms: float
    ) -> tuple[lif.Stimulus, ...]:
        stims: list[lif.Stimulus] = []
        if t_s < t_takeoff:
            walk_dns = _union(vatlas.dns["p9"].all, vatlas.dns["bdn_all"].all)
            if walk_dns.size:
                stims.append(lif.Stimulus(walk_dns, 160.0, 0.0, dt_ms))
        elif t_s < t_land:
            if fatlas.flight_power_dns.size:
                stims.append(lif.Stimulus(fatlas.flight_power_dns, 180.0, 0.0, dt_ms))
            if t_turn <= t_s < t_land - 0.1 * duration_s and fatlas.flight_steer_l.size:
                stims.append(lif.Stimulus(fatlas.flight_steer_l, 150.0, 0.0, dt_ms))
        else:
            if fatlas.landing_dns.size:
                stims.append(lif.Stimulus(fatlas.landing_dns, 180.0, 0.0, dt_ms))
        return tuple(stims)

    return _fn


def _print_summary(s: dict[str, float]) -> None:
    print("\n=== 50-DOF MuJoCo 3D Fly Rollout ===")
    print(
        f"  steps={int(s['steps'])} finite={bool(s['finite'])} | "
        f"max_z={s['max_z_mm']:.2f} mm final_z={s['final_z_mm']:.2f} mm | "
        f"path_3d={s['total_path_3d_mm']:.2f} mm disp_3d={s['disp_3d_mm']:.2f} mm"
    )
    print(
        f"  airborne={100.0 * s['airborne_fraction']:.1f}% | "
        f"flight_speed={s['mean_flight_speed_mm_s']:.1f} mm/s | "
        f"d_yaw={s['heading_deg']:+.1f} deg (total {s['total_yaw_turn_deg']:.1f} deg) | "
        f"wb_mean={s['mean_wingbeat_hz']:.1f} Hz (max {s['max_wingbeat_hz']:.1f} Hz)"
    )
    print(
        f"  contacts={s['mean_contacts']:.2f}/6 | FeCO={s['mean_feco_hz']:.1f} Hz | "
        f"leg_MN={s['mean_leg_mn_hz']:.2f} Hz | MN9={s['mean_mn9_hz']:.2f} Hz "
        f"(max {s['max_mn9_hz']:.1f} Hz, ext={s['max_proboscis_ext']:.2f})"
    )
    if "tripod_lfrm" in s:
        print(
            f"  ground tripod: quad={s['quadrature']:+.2f} "
            f"(LF-LM:{s['tripod_lflm']:+.2f}, LF-RF:{s['tripod_lfrf']:+.2f}, LF-RM:{s['tripod_lfrm']:+.2f})"
        )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="50-DOF articulated 3D NeuroMechFly v2 MuJoCo flight, walking & feeding rollout."
    )
    ap.add_argument("--duration", type=float, default=1.5, help="Rollout duration in seconds.")
    ap.add_argument("--dt-ms", type=float, default=10.0, help="Closed-loop brain-body tick (ms).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-mp4", type=str, default=None, help="Output 3D MP4 video path.")
    ap.add_argument("--moving-target", action="store_true", help="Enable orbiting 3D visual target.")
    ap.add_argument("--unprompted", action="store_true", help="Pure spontaneous brain flight (no DN cue).")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--no-olfaction", action="store_true")
    ap.add_argument("--no-wind", action="store_true")
    ap.add_argument("--plasticity", action="store_true")
    ap.add_argument("--playback-speed", type=float, default=0.25)
    ap.add_argument(
        "--camera-res",
        type=str,
        default="368x480",
        help="Camera resolution HxW (default: 368x480).",
    )
    args = ap.parse_args()

    gl = configure_headless_gl()
    print(f"MuJoCo GL backend: {gl}")
    h_str, w_str = args.camera_res.lower().split("x", 1)
    cam_res = (int(h_str), int(w_str))

    from learn2fly.core.unified import load_unified_brain

    c, p, _ = load_unified_brain(spontaneous_walking=True, flight_mode=True)
    cfg = MuJoCoFly3DConfig(
        dt_ms=args.dt_ms,
        enable_vision=not args.no_vision,
        enable_olfaction=not args.no_olfaction,
        enable_wind=not args.no_wind,
        enable_plasticity=args.plasticity,
        moving_target=args.moving_target,
        calibrate_vnc=False,
        calibrate_flight=False,
        save_video=args.out_mp4,
        camera_res=cam_res,
        playback_speed=args.playback_speed,
    )
    env = MuJoCoFly3D(c, p, cfg=cfg, seed=args.seed)
    try:
        stim_fn = None if args.unprompted else _takeoff_flight_landing_stimulus(args.duration)
        hist = env.rollout(args.duration, stimulus_fn=stim_fn)
        _print_summary(summarize_3d_rollout(hist))
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
