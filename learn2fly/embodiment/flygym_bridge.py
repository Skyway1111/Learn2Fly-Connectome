"""Closed-loop FlyGym 2.1 / NeuroMechFly v2 MuJoCo bridge for the MaleCNS whole brain.

Couples a live `learn2fly.core.session.Session` (+ `Physiology`, `WholeBrainPlasticity`, and
`BodyBridge` efference copy) to a full 42-DOF 3D articulated NeuroMechFly v2 in MuJoCo:
- Sensory encoding (MuJoCo -> MaleCNS `lif.Stimulus`):
  - Per-leg joint angles & velocities (`get_joint_angles`/`get_joint_velocities`) -> leg- and
    side-resolved FeCO claw/hook/club & hair-plate proprioceptors (`vnc_locomotion.VNCAtlas`).
  - Per-leg ground contact forces (`get_ground_contact_info`) -> campaniform sensilla & tarsal
    tactile bristles.
  - Compound-eye ommatidia (`get_ommatidia_readouts`, 2 x 721 ommatidia) -> horizontal/vertical
    optic-flow conductances onto `HSE`/`HSN`/`HSS`/`VS` (netted with `BodyBridge` efference copy)
    and looming expansion onto `LC4`/`LPLC2`.
  - Bilateral antennal odour plume sampling (`l_funiculus`/`r_funiculus`) -> ORN firing rates
    filtered through `physiology.ephaptic_rates` (Su 2012).
  - 3D thorax speed -> `OA-*` octopaminergic arousal.
- Motor decoding (MaleCNS spikes -> 42-DOF MuJoCo action):
  - `mode="direct_mn"` (default, strict materialism): pure MaleCNS VNC motor neurons through
    `MuscleActuator` antagonistic muscle filter -> 42-DOF joint targets, zero hardcoded CPG.
  - `mode="dn_hybrid"` (comparison baseline): real MaleCNS descending neurons (`DNp09`, `DNg100`,
    `DNa01/02`, `DNb01/02`, `MDN`, `DNp01`) -> `DNHybridController` tripod CPG + GF jump trigger.
"""

from __future__ import annotations

import argparse
import ctypes.util
import gc
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from learn2fly.core import body, connectome, lif, physiology, plasticity_engine, session
from learn2fly.embodiment import vnc_locomotion as vnc

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from learn2fly.core.connectome import Connectome
    from learn2fly.core.physiology import Physiology
    from learn2fly.core.plasticity_engine import WholeBrainPlasticity

ControlMode = Literal["direct_mn", "dn_hybrid"]

# Default appetitive food odour profile across glomeruli (DM1/DM2/DM4/VA2).
DEFAULT_ODOR_PROFILE: dict[str, float] = {
    "DM1": 1.0,
    "DM2": 0.75,
    "DM4": 0.85,
    "VA2": 0.60,
}


def configure_headless_gl() -> str:
    """Configure headless OpenGL backend (`egl` -> `osmesa`) on Linux before importing MuJoCo."""
    if "MUJOCO_GL" in os.environ:
        return os.environ["MUJOCO_GL"]
    if sys.platform.startswith("linux"):
        backend = "egl" if ctypes.util.find_library("EGL") else "osmesa"
        os.environ["MUJOCO_GL"] = backend
        return backend
    return "default"


def _quat_to_yaw(quat: np.ndarray) -> float:
    """Extract heading yaw (rad, CCW around +z) from a MuJoCo `(w, x, y, z)` quaternion."""
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny, cosy)


def _split_side(c: Connectome, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split cell indices into left/right using `somaSide`, falling back to `rootSide`."""
    if not idx.size:
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    n = c.neurons
    side = n["somaSide"].iloc[idx].fillna("").astype(str).to_numpy() if "somaSide" in n else np.full(idx.size, "")
    if "rootSide" in n:
        rside = n["rootSide"].iloc[idx].fillna("").astype(str).to_numpy()
        side = np.where(side == "", rside, side)
    return idx[side == "L"].astype(np.int32), idx[side == "R"].astype(np.int32)


def _union(*arrays: np.ndarray) -> np.ndarray:
    parts = [a for a in arrays if a.size]
    return np.unique(np.concatenate(parts)).astype(np.int32) if parts else np.zeros(0, np.int32)


@dataclass(frozen=True)
class OdorPlume:
    """3D Gaussian odour plume sampled at NeuroMechFly's left and right antennae."""

    source_xyz: tuple[float, float, float] = (15.0, 4.0, 1.5)  # mm in MuJoCo world frame
    sigma_mm: float = 12.0
    peak_hz: float = 120.0
    profile: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_ODOR_PROFILE))

    def concentration(self, xyz: np.ndarray) -> float:
        d = np.asarray(xyz, np.float64) - np.asarray(self.source_xyz, np.float64)
        r2 = float(np.dot(d, d))
        return math.exp(-0.5 * r2 / max(self.sigma_mm * self.sigma_mm, 1e-6))


@dataclass(frozen=True)
class FlyGymConfig:
    """Configuration for a closed-loop NeuroMechFly v2 + MaleCNS simulation."""

    mode: ControlMode = "direct_mn"
    dt_ms: float = 10.0
    kp: float = 50.0
    adhesion_gain: float = 1.0
    spawn_position: tuple[float, float, float] = (0.0, 0.0, 0.8)
    warmup_s: float = 0.05
    calibrate_vnc: bool = True
    enable_vision: bool = True
    enable_olfaction: bool = True
    enable_physiology: bool = True
    enable_plasticity: bool = False
    efference_copy: bool = True
    efference_gain_ns: float = 2.0
    ephaptic_strength: float = 0.5
    odor_plume: OdorPlume = field(default_factory=OdorPlume)
    add_landmarks: bool = True
    save_video: str | None = None
    camera_res: tuple[int, int] = (240, 320)


@dataclass(frozen=True)
class StepMetrics:
    """Observable physical and neural telemetry from one closed-loop control tick."""

    t_s: float
    thorax_xyz: tuple[float, float, float]
    yaw_rad: float
    displacement_mm: float
    speed_mm_s: float
    contacts_n: int
    mean_contact_force: float
    feco_input_hz: float
    leg_mn_hz: float
    mn9_hz: float
    ttmn_hz: float
    psi_hz: float
    dn_drive: tuple[float, float]
    vision_flow: tuple[float, float]
    vision_loom: float
    odor_lr: tuple[float, float]
    contacts_per_leg: tuple[bool, ...] = ()
    leg_femur_pitch: tuple[float, ...] = ()
    leg_coxa_roll: tuple[float, ...] = ()


@dataclass
class CompoundEyeEncoder:
    """Vectorized 721-ommatidia optic-flow & loom encoder using FlyGym's true retina geometry."""

    nbr_l: np.ndarray
    nbr_r: np.ndarray
    nbr_d: np.ndarray
    nbr_u: np.ndarray
    prev_lum: np.ndarray | None = None
    prev_std: np.ndarray | None = None

    @classmethod
    def from_id_map(cls, ommatidia_id_map: np.ndarray) -> CompoundEyeEncoder:
        """Build nearest horizontal/vertical ommatidium neighbor indices from `Retina.ommatidia_id_map`."""
        id_map = np.asarray(ommatidia_id_map, np.int32)
        n_omm = int(id_map.max())
        ys, xs = np.nonzero(id_map > 0)
        ids = id_map[ys, xs] - 1
        counts = np.maximum(np.bincount(ids, minlength=n_omm), 1)
        cx = np.bincount(ids, weights=xs.astype(np.float64), minlength=n_omm) / counts
        cy = np.bincount(ids, weights=ys.astype(np.float64), minlength=n_omm) / counts

        # Pairwise displacements for nearest left/right/down/up ommatidial neighbors
        dx = cx[None, :] - cx[:, None]
        dy = cy[None, :] - cy[:, None]
        dist2 = dx * dx + dy * dy
        np.fill_diagonal(dist2, np.inf)

        def pick(cond: np.ndarray) -> np.ndarray:
            masked = np.where(cond, dist2, np.inf)
            idx = np.argmin(masked, axis=1).astype(np.int32)
            # Fall back to self where on the boundary of the eye lattice
            none = ~np.isfinite(masked[np.arange(n_omm), idx])
            idx[none] = np.arange(n_omm, dtype=np.int32)[none]
            return idx

        nbr_r = pick((dx > 0.0) & (np.abs(dx) >= np.abs(dy)))
        nbr_l = pick((dx < 0.0) & (np.abs(dx) >= np.abs(dy)))
        nbr_d = pick((dy > 0.0) & (np.abs(dy) >= np.abs(dx)))
        nbr_u = pick((dy < 0.0) & (np.abs(dy) >= np.abs(dx)))
        return cls(nbr_l=nbr_l, nbr_r=nbr_r, nbr_d=nbr_d, nbr_u=nbr_u)

    def reset(self) -> None:
        self.prev_lum = None
        self.prev_std = None

    def encode(self, ommatidia: np.ndarray, dt_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute per-eye `(flow_h[2], flow_v[2], loom[2])` from `(2, 721, 2)` ommatidia readouts."""
        lum = np.asarray(ommatidia, np.float64).mean(axis=-1)  # (2, 721)
        std = lum.std(axis=-1)
        if self.prev_lum is None or dt_s <= 0.0:
            self.prev_lum = lum.copy()
            self.prev_std = std.copy()
            z = np.zeros(2, np.float64)
            return z, z, z

        dI = (lum - self.prev_lum) / dt_s
        dI_du = 0.5 * (lum[:, self.nbr_r] - lum[:, self.nbr_l])
        dI_dv = 0.5 * (lum[:, self.nbr_u] - lum[:, self.nbr_d])
        # Spatio-temporal correlation (Hassenstein-Reichardt motion energy)
        flow_h = -np.mean(dI * dI_du, axis=-1)
        flow_v = -np.mean(dI * dI_dv, axis=-1)
        # Looming expansion: darkening + growing spatial contrast
        darken = np.maximum(-np.mean(dI, axis=-1), 0.0)
        contrast_grow = np.maximum((std - self.prev_std) / dt_s, 0.0)
        loom = darken + 2.0 * contrast_grow

        self.prev_lum = lum.copy()
        self.prev_std = std.copy()
        return flow_h, flow_v, loom


class FlyGymBridge:
    """Closed-loop NeuroMechFly v2 (MuJoCo) <-> MaleCNS whole-brain `Session` embodiment bridge."""

    def __init__(
        self,
        c: Connectome,
        p: lif.Params,
        *,
        cfg: FlyGymConfig | None = None,
        seed: int = 0,
        phys: Physiology | None = None,
        plasticity: WholeBrainPlasticity | None = None,
    ) -> None:
        configure_headless_gl()
        import flygym
        from flygym.anatomy import ActuatedDOFPreset, AxisOrder, JointPreset, Skeleton
        from flygym.compose.fly import ActuatorType, NeuroMechFly
        from flygym.compose.pose import KinematicPosePreset
        from flygym.compose.world import FlatGroundWorld
        from flygym.utils.math import Rotation3D

        self.cfg = FlyGymConfig() if cfg is None else cfg
        if self.cfg.calibrate_vnc:
            c = vnc.calibrate_vnc(c, p)
        self.c = c
        self.p = p
        self.seed = seed
        self._actuator_type = ActuatorType.POSITION

        # 1. Connectome atlases, efference-copy bridge, physiology, and optional plasticity
        self.atlas = vnc.VNCAtlas.of(c)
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

        # Visual looming & bilateral ORN pools
        self.lc4_l, self.lc4_r = _split_side(c, c.select(["LC4"]))
        self.lplc2_l, self.lplc2_r = _split_side(c, c.select(["LPLC2"]))
        self.orn_lr: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for glom in self.cfg.odor_plume.profile:
            idx = c.select([f"ORN_{glom}"])
            self.orn_lr[glom] = _split_side(c, idx)

        self.record_cells = _union(self.atlas.record_cells, self.body_bridge.record_all)

        # 2. Build 42-DOF NeuroMechFly v2 in FlyGym 2.1.1 MuJoCo world
        fly = NeuroMechFly(name="nmf", mirror_left2right=True)
        skel = Skeleton(axis_order=AxisOrder.YAW_PITCH_ROLL, joint_preset=JointPreset.LEGS_ACTIVE_ONLY)
        fly.add_joints(skel, neutral_pose=KinematicPosePreset.NEUTRAL)
        act_dofs = list(skel.get_actuated_dofs_from_preset(ActuatedDOFPreset.LEGS_ACTIVE_ONLY))
        if len(act_dofs) != 42:
            msg = f"expected 42 actuated leg DOFs, got {len(act_dofs)}"
            raise RuntimeError(msg)
        fly.add_actuators(
            act_dofs,
            ActuatorType.POSITION,
            neutral_input=KinematicPosePreset.NEUTRAL,
            kp=self.cfg.kp,
        )
        fly.add_leg_adhesion(gain=self.cfg.adhesion_gain)
        if self.cfg.enable_vision:
            fly.add_vision()
        fly.colorize()
        cam = fly.add_tracking_camera() if self.cfg.save_video else None

        world = FlatGroundWorld(half_size=1000.0)
        if self.cfg.add_landmarks:
            self._add_visual_landmarks(world)
        world.add_fly(
            fly,
            spawn_position=self.cfg.spawn_position,
            spawn_rotation=Rotation3D("quat", (1.0, 0.0, 0.0, 0.0)),
        )
        self.fly = fly
        self.world = world
        self.sim = flygym.Simulation(world)
        self._renderer = None
        if cam is not None and self.cfg.save_video:
            self._renderer = self.sim.set_renderer(
                cam, camera_res=self.cfg.camera_res, playback_speed=0.2, output_fps=25
            )

        pose_lookup = fly.get_pose_lookup(KinematicPosePreset.NEUTRAL)
        self.rest_angles = np.array([float(pose_lookup[d.name]) for d in act_dofs], np.float64)
        self.seg_names = [s.name for s in fly.get_bodysegs_order()]
        self._thorax_idx = self.seg_names.index("c_thorax")
        self._l_ant_idx = self.seg_names.index("l_funiculus")
        self._r_ant_idx = self.seg_names.index("r_funiculus")

        self.eye_encoder: CompoundEyeEncoder | None = None
        self.muscle = vnc.MuscleActuator(self.atlas, self.rest_angles)
        self.dn_controller = vnc.DNHybridController(self.atlas, self.rest_angles)

        self._prev_targets = self.rest_angles.copy()
        self._origin_xy = np.zeros(2, np.float64)
        self._prev_xy = np.zeros(2, np.float64)
        self._step_count = 0
        self.reset()
        if self.cfg.enable_vision:
            _ = self.sim.get_ommatidia_readouts(self.fly.name)
            self.eye_encoder = CompoundEyeEncoder.from_id_map(self.sim.retina.ommatidia_id_map)

    def _add_visual_landmarks(self, world: object) -> None:
        """Add high-contrast visual pillars & odour target marker to the MuJoCo world."""
        import mujoco

        wb = world.mjcf_root.worldbody
        ox, oy, _ = self.cfg.odor_plume.source_xyz
        wb.add_geom(
            name="odor_landmark",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[1.2, 4.0, 0.0],
            pos=[ox, oy, 4.0],
            rgba=[0.85, 0.25, 0.15, 1.0],
            contype=0,
            conaffinity=0,
        )
        for k, (px, py) in enumerate(((12.0, -7.0), (22.0, 0.0), (8.0, 9.0))):
            wb.add_geom(
                name=f"visual_pillar_{k}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[1.0, 5.0, 0.0],
                pos=[px, py, 5.0],
                rgba=[0.1, 0.1, 0.1, 1.0],
                contype=0,
                conaffinity=0,
            )

    def reset(self) -> None:
        """Reset MuJoCo physics, warmup onto flat ground, and reset motor/visual filters."""
        self.sim.reset()
        self.sim.warmup(duration_s=self.cfg.warmup_s)
        self.muscle.reset()
        self.dn_controller.reset()
        if self.eye_encoder is not None:
            self.eye_encoder.reset()
        self._prev_targets = self.sim.get_joint_angles(self.fly.name).astype(np.float64).copy()
        pos = self.sim.get_body_positions(self.fly.name)[self._thorax_idx]
        self._origin_xy = np.array([float(pos[0]), float(pos[1])], np.float64)
        self._prev_xy = self._origin_xy.copy()
        self._step_count = 0

    def _encode_proprioception(
        self,
        q: np.ndarray,
        qdot: np.ndarray,
        contact_forces: np.ndarray,
        dt_ms: float,
    ) -> tuple[list[lif.Stimulus], float]:
        """Encode 42-DOF joint angles/velocities and 6-leg ground contact forces into MaleCNS FeCO/tactile."""
        cells: list[np.ndarray] = []
        rates: list[np.ndarray] = []
        f_norms = np.linalg.norm(contact_forces, axis=-1)

        def push(idx: np.ndarray, hz: float) -> None:
            if idx.size and hz > 0.5:
                cells.append(idx)
                rates.append(np.full(idx.size, min(hz, 250.0), np.float64))

        for i, leg in enumerate(vnc.LEGS):
            lp = self.atlas.leg_proprio[leg]
            base = i * 7
            dq = q[base : base + 7] - self.rest_angles[base : base + 7]
            dqdot = qdot[base : base + 7]

            # Verified FlyGym 2.1.1 signs: +tibia_pitch = flexion, -femur_pitch = lift/flexion
            flex_dev = max(float(dq[5]), 0.0) + 0.5 * max(float(-dq[3]), 0.0)
            ext_dev = max(float(-dq[5]), 0.0) + 0.5 * max(float(dq[3]), 0.0)
            ext_vel = max(float(-dqdot[5]), 0.0) + 0.5 * max(float(dqdot[3]), 0.0)
            flex_vel = max(float(dqdot[5]), 0.0) + 0.5 * max(float(-dqdot[3]), 0.0)
            speed = float(np.mean(np.abs(dqdot)))
            posture = math.sqrt(float(dq[0] ** 2 + dq[1] ** 2 + dq[2] ** 2))
            load = float(f_norms[i])

            # Tonic FeCO claw (SNpp50 flexion, SNpp51 extension)
            push(lp.claw_flex, 10.0 + 180.0 * flex_dev)
            push(lp.claw_ext, 10.0 + 180.0 * ext_dev)
            # Phasic FeCO hook (SNpp39 ext-velocity, SNpp41 flex-velocity) & club (speed)
            push(lp.hook_ext_vel, 35.0 * ext_vel)
            push(lp.hook_flex_vel, 35.0 * flex_vel)
            push(lp.club_vel, 25.0 * speed)
            push(lp.other_co, 15.0 * speed + 40.0 * (flex_dev + ext_dev))
            # Hair plates (coxa posture) & campaniform sensilla / tactile bristles (ground load)
            push(lp.hair_plate, 8.0 + 120.0 * posture)
            push(lp.campaniform, 45.0 * load)
            push(lp.other_leg_prop, 15.0 * load + 20.0 * speed)
            push(lp.tactile, 22.0 * load)

        if not cells:
            return [], 0.0
        all_idx = np.concatenate(cells).astype(np.int32)
        all_hz = np.concatenate(rates).astype(np.float64)
        # Deduplicate safely if any pool overlapped (keeps max rate per cell)
        uniq, inv = np.unique(all_idx, return_inverse=True)
        merged = np.zeros(uniq.size, np.float64)
        np.maximum.at(merged, inv, all_hz)
        mean_hz = float(merged.mean())
        return [lif.Stimulus(uniq, 1.0, 0.0, dt_ms, scale=merged)], mean_hz

    def _encode_vision(
        self, dt_ms: float
    ) -> tuple[list[lif.Stimulus], tuple[float, float], float]:
        """Encode FlyGym 721-ommatidia vision into LPTC (`HSE`/`HSN`/`HSS`/`VS`) & loom (`LC4`/`LPLC2`)."""
        if not self.cfg.enable_vision or self.eye_encoder is None:
            return [], (0.0, 0.0), 0.0
        om = self.sim.get_ommatidia_readouts(self.fly.name)
        flow_h, flow_v, loom = self.eye_encoder.encode(om, dt_ms / 1000.0)
        stims: list[lif.Stimulus] = []

        # Map optic flow onto graded LPTC conductances (nS) for clean netting with efference copy
        lptc_specs = (
            (self.body_bridge.hs_left, float(flow_h[0]) * 18.0),
            (self.body_bridge.hs_right, float(flow_h[1]) * 18.0),
            (self.body_bridge.vs_left, float(flow_v[0]) * 18.0),
            (self.body_bridge.vs_right, float(flow_v[1]) * 18.0),
        )
        for idx, g_val in lptc_specs:
            if idx.size and abs(g_val) > 1e-4:
                g_clamped = float(np.clip(abs(g_val), 0.0, 6.0))
                stims.append(
                    lif.Stimulus(
                        idx, 0.0, 0.0, dt_ms, conductance_ns=g_clamped, inhibitory=(g_val < 0.0)
                    )
                )

        # Looming expansion -> LC4 & LPLC2 bilateral excitation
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

        return stims, (float(flow_h[0]), float(flow_h[1])), float(0.5 * (loom[0] + loom[1]))

    def _encode_olfaction(
        self, body_positions: np.ndarray, dt_ms: float
    ) -> tuple[list[lif.Stimulus], tuple[float, float]]:
        """Sample 3D odour plume at left/right antennae, apply Su 2012 ephaptic inhibition, build ORNs."""
        if not self.cfg.enable_olfaction:
            return [], (0.0, 0.0)
        plume = self.cfg.odor_plume
        c_l = plume.concentration(body_positions[self._l_ant_idx])
        c_r = plume.concentration(body_positions[self._r_ant_idx])

        stims: list[lif.Stimulus] = []
        for side_i, conc in ((0, c_l), (1, c_r)):
            raw_rates = {g: plume.peak_hz * w * conc for g, w in plume.profile.items()}
            coupled = physiology.ephaptic_rates(raw_rates, strength=self.cfg.ephaptic_strength)
            for glom, hz in coupled.items():
                if hz <= 0.5:
                    continue
                idx = self.orn_lr[glom][side_i]
                if idx.size:
                    stims.append(lif.Stimulus(idx, float(hz), 0.0, dt_ms))
        return stims, (c_l, c_r)

    def step(
        self,
        *,
        dt_ms: float | None = None,
        extra_stimuli: Sequence[lif.Stimulus] = (),
        turn_override: float | None = None,
    ) -> StepMetrics:
        """Execute one closed-loop brain-body tick: sense -> MaleCNS GPU step -> act -> MuJoCo."""
        step_ms = self.cfg.dt_ms if dt_ms is None else float(dt_ms)
        dt_s = step_ms / 1000.0

        # 1. Read MuJoCo 3D proprioceptive, contact, posture, visual, and olfactory observations
        q = self.sim.get_joint_angles(self.fly.name).astype(np.float64)
        qdot = self.sim.get_joint_velocities(self.fly.name).astype(np.float64)
        _, forces, *_ = self.sim.get_ground_contact_info(self.fly.name)
        body_pos = self.sim.get_body_positions(self.fly.name)
        thorax = body_pos[self._thorax_idx]
        xy = np.array([float(thorax[0]), float(thorax[1])], np.float64)
        speed_mm_s = float(np.linalg.norm(xy - self._prev_xy) / max(dt_s, 1e-6)) if self._step_count else 0.0
        self._prev_xy = xy

        # 2. Encode sensory modalities -> MaleCNS stimuli (+ BodyBridge efference copy & OA arousal)
        prop_stims, feco_hz = self._encode_proprioception(q, qdot, forces, step_ms)
        vis_stims, vis_flow, vis_loom = self._encode_vision(step_ms)
        odor_stims, odor_lr = self._encode_olfaction(body_pos, step_ms)

        combined_extra = tuple(vis_stims) + tuple(prop_stims) + tuple(odor_stims) + tuple(extra_stimuli)
        locomotor = float(np.clip(speed_mm_s / 15.0, 0.0, 1.0))
        stims = self.body_bridge.encode(
            step_ms,
            locomotor=locomotor,
            turn_cmd=turn_override,
            efference_copy=self.cfg.efference_copy,
            efference_gain_ns=self.cfg.efference_gain_ns,
            extra=combined_extra,
        )

        # 3. Advance MaleCNS whole-brain Session (and live WholeBrainPlasticity if attached)
        t0 = self.session.t_ms
        spikes = self.session.run(step_ms, stims, record=self.record_cells)[0]
        t1 = t0 + step_ms

        # Update efference-copy turning estimate & internal PhysiologyState
        self.body_bridge.last_turn = self.body_bridge.decode_turn(spikes, t0, t1)
        if self.physiology is not None:
            self.body_bridge.phys_state = self.physiology.step(
                dt_s,
                spikes,
                state=self.body_bridge.phys_state,
                wake_activity=max(locomotor, 0.25),
            )

        # 4. Decode MaleCNS motor outputs -> 42-DOF joint targets & 6-leg adhesion
        ttmn_hz = float(spikes.rate(self.atlas.non_leg_motors["escape_ttm"].all, t0, t1))
        psi_hz = float(spikes.rate(self.atlas.non_leg_motors["escape_psi"].all, t0, t1))
        mn9_hz = float(spikes.rate(self.atlas.non_leg_motors["rostrum"].all, t0, t1))
        leg_mn_hz = float(spikes.rate(self.atlas.all_leg_mns, t0, t1))

        if self.cfg.mode == "direct_mn":
            targets, adhesion = self.muscle.step(spikes, t0, t1, step_ms)
            dn_drive = (0.0, 0.0)
        elif self.cfg.mode == "dn_hybrid":
            targets, adhesion = self.dn_controller.step(spikes, t0, t1, step_ms)
            dn_drive = self.dn_controller.last_drive
            # Giant Fiber escape jump impulse on middle/hind legs on sustained TTMn burst
            if ttmn_hz >= 100.0:
                for leg_i in (1, 2, 4, 5):
                    base = leg_i * 7
                    targets[base + 3] += 0.45  # rapid trochanter extension
                    targets[base + 5] -= 0.45  # rapid tibia extension
                adhesion[:] = 0.0
        else:
            msg = f"unknown control mode: {self.cfg.mode!r}"
            raise ValueError(msg)

        # 5. Step MuJoCo 3D physics smoothly across substeps
        n_sub = max(1, round(dt_s / float(self.sim.timestep)))
        self.sim.set_leg_adhesion_states(self.fly.name, adhesion)
        start_targets = self._prev_targets
        for s in range(1, n_sub + 1):
            frac = s / n_sub
            interp = start_targets + frac * (targets - start_targets)
            self.sim.set_actuator_inputs(self.fly.name, self._actuator_type, interp)
            self.sim.step()
            if self._renderer is not None:
                self.sim.render_as_needed()
        self._prev_targets = targets.copy()
        self._step_count += 1

        # 6. Read updated 3D thorax pose, leg joint angles, & contacts for telemetry
        body_pos_after = self.sim.get_body_positions(self.fly.name)
        body_rot_after = self.sim.get_body_rotations(self.fly.name)
        thorax_after = body_pos_after[self._thorax_idx]
        found_after, forces_after, *_ = self.sim.get_ground_contact_info(self.fly.name)
        q_after = self.sim.get_joint_angles(self.fly.name).astype(np.float64) - self.rest_angles
        xy_after = np.array([float(thorax_after[0]), float(thorax_after[1])], np.float64)
        disp = float(np.linalg.norm(xy_after - self._origin_xy))
        yaw = _quat_to_yaw(body_rot_after[self._thorax_idx])

        return StepMetrics(
            t_s=float(self.sim.time),
            thorax_xyz=(float(thorax_after[0]), float(thorax_after[1]), float(thorax_after[2])),
            yaw_rad=yaw,
            displacement_mm=disp,
            speed_mm_s=speed_mm_s,
            contacts_n=int((found_after > 0).sum()),
            mean_contact_force=float(np.linalg.norm(forces_after, axis=-1).mean()),
            feco_input_hz=feco_hz,
            leg_mn_hz=leg_mn_hz,
            mn9_hz=mn9_hz,
            ttmn_hz=ttmn_hz,
            psi_hz=psi_hz,
            dn_drive=dn_drive,
            vision_flow=vis_flow,
            vision_loom=vis_loom,
            odor_lr=odor_lr,
            contacts_per_leg=tuple(bool(v > 0) for v in found_after),
            leg_femur_pitch=tuple(float(q_after[i * 7 + 3]) for i in range(len(vnc.LEGS))),
            leg_coxa_roll=tuple(float(q_after[i * 7 + 2]) for i in range(len(vnc.LEGS))),
        )

    def rollout(
        self,
        duration_s: float = 0.5,
        *,
        stimulus_fn: Callable[[float, vnc.VNCAtlas, float], Sequence[lif.Stimulus]] | None = None,
    ) -> list[StepMetrics]:
        """Run a closed-loop rollout for `duration_s` seconds and optionally save rendered video."""
        n_steps = max(1, round(duration_s * 1000.0 / self.cfg.dt_ms))
        history: list[StepMetrics] = []
        for k in range(n_steps):
            t_s = k * (self.cfg.dt_ms / 1000.0)
            extra = () if stimulus_fn is None else stimulus_fn(t_s, self.atlas, self.cfg.dt_ms)
            history.append(self.step(extra_stimuli=extra))
        if self._renderer is not None and self.cfg.save_video:
            out = Path(self.cfg.save_video)
            out.parent.mkdir(parents=True, exist_ok=True)
            self._renderer.save_video(out)
        return history

    def close(self) -> None:
        """Release MuJoCo simulation, renderer, and GPU Session state."""
        try:
            self.sim.close()
        finally:
            self.session.state = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass


def _forward_walk_stimulus(
    t_s: float, atlas: vnc.VNCAtlas, dt_ms: float
) -> tuple[lif.Stimulus, ...]:
    """Forward walking drive via bilateral `DNp09` (P9) + `BDN1-4`."""
    del t_s
    walk_dns = _union(atlas.dns["p9"].all, atlas.dns["bdn_all"].all)
    return (lif.Stimulus(walk_dns, 180.0, 0.0, dt_ms),)


def _steer_stimulus(
    side: Literal["left", "right"],
) -> Callable[[float, vnc.VNCAtlas, float], tuple[lif.Stimulus, ...]]:
    """Forward walking drive paired with unilateral `DNa01`+`DNa02` steering."""

    def _fn(t_s: float, atlas: vnc.VNCAtlas, dt_ms: float) -> tuple[lif.Stimulus, ...]:
        del t_s
        walk_dns = _union(atlas.dns["p9"].all, atlas.dns["bdn_all"].all)
        if side == "left":
            steer_dns = _union(atlas.dns["dna01"].left, atlas.dns["dna02"].left)
        else:
            steer_dns = _union(atlas.dns["dna01"].right, atlas.dns["dna02"].right)
        return (
            lif.Stimulus(walk_dns, 170.0, 0.0, dt_ms),
            lif.Stimulus(steer_dns, 200.0, 0.0, dt_ms),
        )

    return _fn


def _backward_walk_stimulus(
    t_s: float, atlas: vnc.VNCAtlas, dt_ms: float
) -> tuple[lif.Stimulus, ...]:
    """Backward walking drive via bilateral `MDN` (DNp50)."""
    del t_s
    return (lif.Stimulus(atlas.dns["mdn"].all, 200.0, 0.0, dt_ms),)


def _default_walk_stimulus(
    t_s: float, atlas: vnc.VNCAtlas, dt_ms: float
) -> tuple[lif.Stimulus, ...]:
    """Compact locomotion probe: forward `DNp09`+`BDN1-4` drive + rightward `DNa02` pulse."""
    walk_dns = _union(atlas.dns["p9"].all, atlas.dns["bdn_all"].all)
    stims = [lif.Stimulus(walk_dns, 180.0, 0.0, dt_ms)]
    if 0.25 <= t_s < 0.45 and atlas.dns["dna02"].right.size:
        stims.append(lif.Stimulus(atlas.dns["dna02"].right, 160.0, 0.0, dt_ms))
    return tuple(stims)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or a.std() <= 1e-6 or b.std() <= 1e-6:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def summarize_rollout(mode: str, history: list[StepMetrics]) -> dict[str, float]:
    """Compute concise summary statistics and gait metrics over a closed-loop rollout."""
    del mode
    start = history[0].thorax_xyz
    end = history[-1].thorax_xyz
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    dz = end[2] - start[2]
    yaws = np.unwrap([m.yaw_rad for m in history])
    heading_deg = math.degrees(float(yaws[-1] - yaws[0]))
    dur_s = max(history[-1].t_s - history[0].t_s, 1e-6) if len(history) > 1 else 1e-6
    all_finite = all(
        math.isfinite(x)
        for m in history
        for x in (*m.thorax_xyz, m.yaw_rad, m.displacement_mm, m.mean_contact_force, m.feco_input_hz, m.leg_mn_hz)
    )
    out: dict[str, float] = {
        "steps": float(len(history)),
        "duration_s": dur_s,
        "finite": 1.0 if all_finite else 0.0,
        "dx_mm": dx,
        "dy_mm": dy,
        "dz_mm": dz,
        "disp_mm": history[-1].displacement_mm,
        "speed_mm_s": history[-1].displacement_mm / dur_s,
        "heading_deg": heading_deg,
        "mean_contacts": float(np.mean([m.contacts_n for m in history])),
        "mean_force": float(np.mean([m.mean_contact_force for m in history])),
        "mean_feco_hz": float(np.mean([m.feco_input_hz for m in history])),
        "mean_leg_mn_hz": float(np.mean([m.leg_mn_hz for m in history])),
        "max_leg_mn_hz": float(np.max([m.leg_mn_hz for m in history])),
        "mean_mn9_hz": float(np.mean([m.mn9_hz for m in history])),
        "max_ttmn_hz": float(np.max([m.ttmn_hz for m in history])),
        "mean_odor_l": float(np.mean([m.odor_lr[0] for m in history])),
        "mean_odor_r": float(np.mean([m.odor_lr[1] for m in history])),
        "max_abs_flow": float(
            np.max([max(abs(m.vision_flow[0]), abs(m.vision_flow[1])) for m in history])
        ),
    }

    if history[0].contacts_per_leg:
        plc = np.array([m.contacts_per_leg for m in history], np.int32)
        duties = plc.mean(axis=0)
        lifts = (
            np.sum((plc[:-1] == 1) & (plc[1:] == 0), axis=0)
            if plc.shape[0] > 1
            else np.zeros(len(vnc.LEGS), np.int32)
        )
        for i, leg in enumerate(vnc.LEGS):
            out[f"duty_{leg}"] = float(duties[i])
            out[f"lifts_{leg}"] = float(lifts[i])
        out["duty_min"] = float(duties.min())
        out["duty_max"] = float(duties.max())

    if history[0].leg_femur_pitch and history[0].leg_coxa_roll and len(history) >= 3:
        fp = np.array([m.leg_femur_pitch for m in history], np.float64)
        cr = np.array([m.leg_coxa_roll for m in history], np.float64)
        dt_tick = dur_s / max(len(history) - 1, 1)
        quads = [_safe_corr(fp[:, i], np.gradient(cr[:, i], dt_tick)) for i in range(len(vnc.LEGS))]
        out["quadrature"] = float(np.mean(quads))
        out["tripod_lflm"] = _safe_corr(fp[:, 0], fp[:, 1])
        out["tripod_lfrf"] = _safe_corr(fp[:, 0], fp[:, 3])
        out["tripod_lfrm"] = _safe_corr(fp[:, 0], fp[:, 4])
    return out


def _print_rollout(mode: str, summary: dict[str, float]) -> None:
    print(f"\n=== FlyGym 3D Closed-Loop Rollout ({mode}) ===")
    print(
        f"  steps={int(summary['steps'])} finite={bool(summary['finite'])} | "
        f"dxyz=({summary['dx_mm']:+.3f}, {summary['dy_mm']:+.3f}, {summary['dz_mm']:+.3f}) mm | "
        f"disp={summary['disp_mm']:.3f} mm ({summary['speed_mm_s']:.2f} mm/s) | "
        f"d_yaw={summary['heading_deg']:+.2f} deg"
    )
    print(
        f"  contacts={summary['mean_contacts']:.2f}/6 | force={summary['mean_force']:.3f} | "
        f"FeCO_in={summary['mean_feco_hz']:.1f} Hz | leg_MN={summary['mean_leg_mn_hz']:.2f} Hz "
        f"(max {summary['max_leg_mn_hz']:.2f} Hz) | MN9={summary['mean_mn9_hz']:.2f} Hz | "
        f"TTMn_max={summary['max_ttmn_hz']:.1f} Hz"
    )
    if "duty_LF" in summary:
        duties = " ".join(f"{leg}:{summary[f'duty_{leg}']:.2f}" for leg in vnc.LEGS)
        lifts = " ".join(f"{leg}:{int(summary[f'lifts_{leg}'])}" for leg in vnc.LEGS)
        print(f"  duty=[{duties}] | lifts=[{lifts}]")
    if "quadrature" in summary:
        print(
            f"  quadrature={summary['quadrature']:+.2f} | "
            f"tripod=(LF-LM:{summary['tripod_lflm']:+.2f}, LF-RF:{summary['tripod_lfrf']:+.2f}, "
            f"LF-RM:{summary['tripod_lfrm']:+.2f})"
        )
    print(
        f"  vision_max_flow={summary['max_abs_flow']:.4f} | "
        f"odor_L={summary['mean_odor_l']:.4f} odor_R={summary['mean_odor_r']:.4f}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Headless FlyGym 2.1 + MaleCNS closed-loop bridge.")
    ap.add_argument(
        "--mode",
        choices=("suite", "both", "direct_mn", "dn_hybrid", "vnc_audit"),
        default="suite",
        help="Rollout mode (default: suite running direct_mn fwd/steerL/steerR/bwd + dn_hybrid).",
    )
    ap.add_argument("--duration", type=float, default=1.0, help="Forward rollout duration (s).")
    ap.add_argument("--dt-ms", type=float, default=10.0, help="Closed-loop brain-body tick (ms).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--no-olfaction", action="store_true")
    ap.add_argument("--uncalibrated", action="store_true", help="Skip VNC circuit calibration.")
    ap.add_argument("--plasticity", action="store_true", help="Attach live WholeBrainPlasticity.")
    ap.add_argument("--save-video", type=str, default=None, help="Optional output mp4 path (off by default).")
    args = ap.parse_args()

    gl = configure_headless_gl()
    print(f"MuJoCo GL backend: {gl}")

    c = connectome.infer_uncalled_nt(connectome.load())
    p = lif.Params(gain=lif.NETWORK_GAIN)
    if not args.uncalibrated:
        c = vnc.calibrate_vnc(c, p)

    if args.mode == "vnc_audit":
        atlas = vnc.VNCAtlas.of(c)
        audit = vnc.audit_vnc(c, p, seed=args.seed, calibrated=not args.uncalibrated)
        vnc._print_report(atlas, audit)
        return 0

    if args.mode == "suite":
        steer_dur = min(args.duration, 0.8)
        bwd_dur = min(args.duration, 0.8)
        hyb_dur = min(args.duration, 0.6)
        trials: list[
            tuple[
                str,
                ControlMode,
                float,
                Callable[[float, vnc.VNCAtlas, float], Sequence[lif.Stimulus]],
            ]
        ] = [
            ("direct_mn:forward", "direct_mn", args.duration, _forward_walk_stimulus),
            ("direct_mn:steer_left", "direct_mn", steer_dur, _steer_stimulus("left")),
            ("direct_mn:steer_right", "direct_mn", steer_dur, _steer_stimulus("right")),
            ("direct_mn:mdn_backward", "direct_mn", bwd_dur, _backward_walk_stimulus),
            ("dn_hybrid:baseline", "dn_hybrid", hyb_dur, _default_walk_stimulus),
        ]
        summaries: dict[str, dict[str, float]] = {}
        for label, m, dur, stim_fn in trials:
            video_path = None
            if args.save_video:
                vp = Path(args.save_video)
                tag = label.replace(":", "_")
                video_path = str(vp.with_stem(f"{vp.stem}_{tag}"))
            cfg = FlyGymConfig(
                mode=m,
                dt_ms=args.dt_ms,
                calibrate_vnc=not args.uncalibrated,
                enable_vision=not args.no_vision,
                enable_olfaction=not args.no_olfaction,
                enable_plasticity=args.plasticity,
                save_video=video_path,
            )
            bridge = FlyGymBridge(c, p, cfg=cfg, seed=args.seed)
            try:
                history = bridge.rollout(duration_s=dur, stimulus_fn=stim_fn)
                summaries[label] = summarize_rollout(label, history)
                _print_rollout(label, summaries[label])
            finally:
                bridge.close()
        yl = summaries["direct_mn:steer_left"]["heading_deg"]
        yr = summaries["direct_mn:steer_right"]["heading_deg"]
        print(
            f"\n=== Loop 1 Steering Separation ===\n"
            f"  d_yaw_left={yl:+.2f} deg | d_yaw_right={yr:+.2f} deg | "
            f"separation={yl - yr:+.2f} deg"
        )
        return 0

    modes: tuple[ControlMode, ...] = ("direct_mn", "dn_hybrid") if args.mode == "both" else (args.mode,)
    for m in modes:
        video_path = None
        if args.save_video:
            vp = Path(args.save_video)
            video_path = str(vp.with_stem(f"{vp.stem}_{m}")) if len(modes) > 1 else str(vp)
        cfg = FlyGymConfig(
            mode=m,
            dt_ms=args.dt_ms,
            calibrate_vnc=not args.uncalibrated,
            enable_vision=not args.no_vision,
            enable_olfaction=not args.no_olfaction,
            enable_plasticity=args.plasticity,
            save_video=video_path,
        )
        bridge = FlyGymBridge(c, p, cfg=cfg, seed=args.seed)
        try:
            history = bridge.rollout(duration_s=args.duration, stimulus_fn=_default_walk_stimulus)
            _print_rollout(m, summarize_rollout(m, history))
        finally:
            bridge.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
