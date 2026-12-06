"""Fast 2D/3D rigid-body fly arena and strict zero-cheating brain-body closed loop.

Couples a live 165,122-neuron MaleCNS `Session` + `WholeBrainPlasticity` + `Physiology` +
`BodyBridge` + `VisualEncoder` to a bounded arena with visual landmarks, rotating optomotor
gratings, Gaussian DoOR odour plumes, sucrose/water patches, and approaching loom spheres.

Strict materialism rule: NO target-seeking, obstacle-avoidance, odour-tracking, or feeding
heuristics exist in Python. Every sensory stream enters real MaleCNS receptor/visual neurons,
and every movement, turn, proboscis extension, ingestion, and escape jump is decoded solely
from real MaleCNS descending and motor neuron spikes.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from learn2fly import model as model_file
from learn2fly.core import lif
from learn2fly.core.body import BodyBridge
from learn2fly.core.physiology import Physiology, PhysiologyState, ephaptic_rates
from learn2fly.core.plasticity_engine import PlasticityConfig, WholeBrainPlasticity
from learn2fly.core.session import Session
from learn2fly.olfaction import operating
from learn2fly.vision.retina import (
    CompoundEye,
    FloorPatch,
    LoomSphere,
    VisualBar,
    VisualEncoder,
    VisualWorld,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from learn2fly.core.connectome import Connectome

STEER_DN_TYPES = ("DNa01", "DNa02", "DNb01", "DNb02", "DNp15")
COXA_TYPES = ("Sternal anterior rotator MN", "Sternal posterior rotator MN")
WALK_DN_TYPES = ("DNp09", "DNg100", "DNa02", "DNb01", "DNb02")
BACKWARD_DN_TYPES = ("MDN",)
TRACKED_DNS = ("DNa01", "DNa02", "DNb01", "DNb02", "DNp09", "DNp15", "MDN", "DNp01")
WAKE_CX_TYPES = ("ExR1", "PEN_a(PEN1)", "PEN_b(PEN2)")


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _side_split(c: Connectome, types: Sequence[str], col: str = "somaSide") -> tuple[np.ndarray, np.ndarray]:
    idx = c.select(list(types))
    if not idx.size or col not in c.neurons.columns:
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    sides = c.neurons[col].iloc[idx].fillna("").astype(str).to_numpy()
    return idx[sides == "L"].astype(np.int32), idx[sides == "R"].astype(np.int32)


@functools.cache
def _odour_profile(odour_name: str) -> dict[str, float]:
    """Glomerulus -> peak ORN Hz for a real DoOR / Hallem odour name."""
    key = odour_name.strip().lower()
    if key == "ethyl butyrate" and Path(operating.ODOUR_TARGETS).exists():
        df = pd.read_parquet(operating.ODOUR_TARGETS).groupby("type").response_hz.max().clip(lower=0.0)
        return {str(t).removeprefix("ORN_"): float(hz) for t, hz in df.items() if float(hz) > 0.0}
    from learn2fly.mushroom_body import kenyon

    series = kenyon.door_rates(odour_name).clip(lower=0.0)
    return {str(g): float(hz) for g, hz in series.items() if np.isfinite(hz) and float(hz) > 0.0}


@dataclass(frozen=True)
class OdourPlume:
    """2D Gaussian odour plume using real DoOR/Hallem odour profiles."""

    odour: str = "ethyl butyrate"
    x: float = 0.0
    y: float = 0.0
    sigma_mm: float = 18.0
    peak_conc: float = 1.0
    wind_vx_mm_s: float = 0.0
    wind_vy_mm_s: float = 0.0

    def concentration(self, x_mm: float, y_mm: float, t_s: float = 0.0) -> float:
        """Normalized plume concentration in [0, peak_conc] at `(x_mm, y_mm, t_s)`."""
        cx = self.x + self.wind_vx_mm_s * t_s
        cy = self.y + self.wind_vy_mm_s * t_s
        d2 = (x_mm - cx) ** 2 + (y_mm - cy) ** 2
        s2 = max(self.sigma_mm * self.sigma_mm, 1e-6)
        return float(self.peak_conc * math.exp(-0.5 * d2 / s2))


@dataclass(frozen=True)
class FoodPatch:
    """Circular sucrose or water patch on the arena floor."""

    x: float
    y: float
    radius_mm: float = 6.0
    kind: str = "sugar"  # "sugar" or "water"
    concentration: float = 1.0
    luminance: float = 0.25


@dataclass(frozen=True)
class MovingLoom:
    """Approaching or static 3D loom sphere in the arena."""

    x: float
    y: float
    z: float = 2.0
    vx_mm_s: float = 0.0
    vy_mm_s: float = 0.0
    vz_mm_s: float = 0.0
    radius_mm: float = 5.0
    luminance: float = 0.02
    start_s: float = 0.0
    min_dist_mm: float = 6.5

    def at(self, t_s: float, fly_pos: tuple[float, float] = (0.0, 0.0)) -> LoomSphere:
        dt = max(t_s - self.start_s, 0.0)
        lx = self.x + self.vx_mm_s * dt
        ly = self.y + self.vy_mm_s * dt
        lz = max(self.z + self.vz_mm_s * dt, self.radius_mm * 0.25)
        # Clamp at min_dist_mm from fly so sphere never clips inside the eye origin
        dx, dy = lx - fly_pos[0], ly - fly_pos[1]
        dist = math.hypot(dx, dy)
        if dist < self.min_dist_mm and dist > 1e-6:
            scale = self.min_dist_mm / dist
            lx = fly_pos[0] + dx * scale
            ly = fly_pos[1] + dy * scale
        return LoomSphere(lx, ly, lz, self.radius_mm, self.luminance)


@dataclass(frozen=True)
class ArenaWorld:
    """Bounded circular or rectangular arena with vision, odour plumes, food, and looms."""

    radius_mm: float = 50.0
    rect_half_mm: tuple[float, float] | None = None
    wall_height_mm: float = 40.0
    wall_luminance: float = 0.65
    sky_luminance: float = 0.85
    floor_luminance: float = 0.45
    grating_cycles: int = 0
    grating_omega_rad_s: float = 0.0  # > 0 rotates optomotor drum CW
    grating_phase_rad: float = 0.0
    grating_contrast: float = 0.80
    grating_square: bool = False
    bars: tuple[VisualBar, ...] = ()
    plumes: tuple[OdourPlume, ...] = ()
    food: tuple[FoodPatch, ...] = ()
    looms: tuple[MovingLoom, ...] = ()

    def visual_world(self, t_s: float, fly_pos: tuple[float, float] = (0.0, 0.0)) -> VisualWorld:
        patches = tuple(FloorPatch(f.x, f.y, f.radius_mm, f.luminance) for f in self.food)
        looms = tuple(lm.at(t_s, fly_pos) for lm in self.looms)
        return VisualWorld(
            arena_radius_mm=self.radius_mm,
            rect_half_mm=self.rect_half_mm,
            wall_height_mm=self.wall_height_mm,
            wall_luminance=self.wall_luminance,
            sky_luminance=self.sky_luminance,
            floor_luminance=self.floor_luminance,
            grating_cycles=self.grating_cycles,
            grating_phase_rad=self.grating_phase_rad + self.grating_omega_rad_s * t_s,
            grating_contrast=self.grating_contrast,
            grating_square=self.grating_square,
            bars=self.bars,
            looms=looms,
            patches=patches,
        )

    def sample_food(self, x_mm: float, y_mm: float) -> tuple[float, float]:
        """Return `(sugar_conc, water_conc)` from any food patch under `(x_mm, y_mm)`."""
        sugar, water = 0.0, 0.0
        for patch in self.food:
            if (x_mm - patch.x) ** 2 + (y_mm - patch.y) ** 2 <= patch.radius_mm**2:
                if patch.kind == "sugar":
                    sugar = max(sugar, float(patch.concentration))
                elif patch.kind == "water":
                    water = max(water, float(patch.concentration))
        return sugar, water

    def clamp_position(
        self, x_mm: float, y_mm: float, fly_radius_mm: float = 1.5
    ) -> tuple[float, float, float]:
        """Enforce solid arena walls and freestanding bars; return `(x, y, contact_intensity)`."""
        contact = 0.0
        if self.rect_half_mm is None:
            r_lim = max(self.radius_mm - fly_radius_mm, 1.0)
            dist = math.hypot(x_mm, y_mm)
            if dist > r_lim:
                contact = min((dist - r_lim) / fly_radius_mm + 0.5, 1.0)
                scale = r_lim / dist
                x_mm *= scale
                y_mm *= scale
        else:
            hx = max(self.rect_half_mm[0] - fly_radius_mm, 1.0)
            hy = max(self.rect_half_mm[1] - fly_radius_mm, 1.0)
            if abs(x_mm) > hx:
                contact = max(contact, min((abs(x_mm) - hx) / fly_radius_mm + 0.5, 1.0))
                x_mm = math.copysign(hx, x_mm)
            if abs(y_mm) > hy:
                contact = max(contact, min((abs(y_mm) - hy) / fly_radius_mm + 0.5, 1.0))
                y_mm = math.copysign(hy, y_mm)

        # Freestanding vertical cylinders inside the arena
        for bar in self.bars:
            min_r = bar.radius_mm + fly_radius_mm
            dx, dy = x_mm - bar.x, y_mm - bar.y
            d = math.hypot(dx, dy)
            if 1e-6 < d < min_r:
                contact = max(contact, min((min_r - d) / fly_radius_mm + 0.5, 1.0))
                x_mm = bar.x + dx * (min_r / d)
                y_mm = bar.y + dy * (min_r / d)
        return x_mm, y_mm, contact


@dataclass
class ArenaFlyState:
    """Rigid-body physical state of the fly in the arena."""

    x_mm: float = 0.0
    y_mm: float = 0.0
    heading_rad: float = 0.0
    speed_mm_s: float = 0.0
    turn_rate_rad_s: float = 0.0  # CCW positive in world frame (-turn_cmd * max_turn)
    z_mm: float = 0.0
    jump_speed_mm_s: float = 0.0
    wall_contact: float = 0.0
    on_sugar: float = 0.0
    on_water: float = 0.0
    odour_left: float = 0.0
    odour_right: float = 0.0


@dataclass
class EpisodeTrace:
    """Structured trajectory, neural readout, physiology, and plasticity log of an episode."""

    t_s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    speed: np.ndarray
    turn_rate: np.ndarray
    mn9_hz: np.ndarray
    ttmn_hz: np.ndarray
    psi_hz: np.ndarray
    dn_rates: dict[str, np.ndarray]
    epg_heading: np.ndarray
    epg_strength: np.ndarray
    phys_states: list[PhysiologyState]
    sugar_eaten: float
    water_drunk: float
    plastic_delta: dict[str, float]


def _resolve_lesion(c: Connectome, lesion: str | Sequence[str] | np.ndarray | None) -> np.ndarray:
    """Convert a lesion specification into sorted int32 neuron indices to silence."""
    if lesion is None:
        return np.zeros(0, np.int32)
    if isinstance(lesion, np.ndarray):
        return np.unique(lesion.astype(np.int32))
    if isinstance(lesion, str):
        if lesion == "descending":
            sup = c.neurons["superclass"].fillna("").astype(str)
            return np.flatnonzero(sup == "descending_neuron").astype(np.int32)
        if lesion == "steering":
            return c.select(list(STEER_DN_TYPES))
        return c.select([lesion])
    return c.select(list(lesion))


def _phys_changed(a: PhysiologyState, b: PhysiologyState, tol: float = 0.015) -> bool:
    return (
        abs(a.hunger - b.hunger) > tol
        or abs(a.thirst - b.thirst) > tol
        or abs(a.hemolymph_trehalose - b.hemolymph_trehalose) > tol
        or abs(a.hemolymph_fructose - b.hemolymph_fructose) > tol
        or abs(a.sleep_pressure - b.sleep_pressure) > tol
        or abs(a.persistence - b.persistence) > tol
        or a.asleep != b.asleep
    )


class EmbodiedFly:
    """Closed-loop MaleCNS fly agent in an `ArenaWorld` with strict zero-cheating coupling."""

    def __init__(
        self,
        c: Connectome,
        p: lif.Params,
        world: ArenaWorld,
        *,
        state: ArenaFlyState | None = None,
        phys_state: PhysiologyState | None = None,
        plasticity: bool = True,
        plasticity_cfg: PlasticityConfig | None = None,
        physiology: bool = True,
        phys_time_scale: float = 1.0,
        efference_copy: bool = True,
        efference_gain_ns: float | None = None,
        seed: int = 0,
        eye: CompoundEye | None = None,
        lesion: str | Sequence[str] | np.ndarray | None = None,
        null_brain: bool = False,
        tethered: bool = False,
        wake_drive_hz: float = 0.0,
        sugar_grn_peak_hz: float = 60.0,
        water_grn_peak_hz: float = 60.0,
        mn9_ingest_thresh_hz: float = 25.0,
        jump_thresh_hz: float = 20.0,
        max_speed_mm_s: float = 25.0,
        max_turn_rad_s: float = 6.0,
        antenna_span_mm: float = 0.6,
    ) -> None:
        self.base_c = c
        self.p = p
        self.world = world
        self.state = ArenaFlyState() if state is None else replace(state)
        self.efference_copy = bool(efference_copy)
        self.efference_gain_ns = (
            float(model_file.EFFERENCE_COPY.get("gain_ns", 2.5))
            if efference_gain_ns is None
            else float(efference_gain_ns)
        )
        self.null_brain = bool(null_brain)
        self.tethered = bool(tethered)
        self.wake_drive_hz = float(wake_drive_hz)
        self.sugar_grn_peak_hz = float(sugar_grn_peak_hz)
        self.water_grn_peak_hz = float(water_grn_peak_hz)
        self.mn9_ingest_thresh_hz = float(mn9_ingest_thresh_hz)
        self.jump_thresh_hz = float(jump_thresh_hz)
        self.max_speed_mm_s = float(max_speed_mm_s)
        self.max_turn_rad_s = float(max_turn_rad_s)
        self.antenna_span_mm = float(antenna_span_mm)
        self.phys_time_scale = float(phys_time_scale)

        # Optional connectome lesion (silences real out-edges cleanly for materialism controls)
        self.lesion_idx = _resolve_lesion(c, lesion)
        self._working_c = c.silenced(self.lesion_idx) if self.lesion_idx.size else c

        # Physiology
        self.phys: Physiology | None = (
            Physiology.of(self._working_c, PhysiologyState() if phys_state is None else phys_state)
            if physiology
            else None
        )
        self._applied_phys: PhysiologyState | None = (
            None if self.phys is None else self.phys.state
        )
        active_c = self.phys.apply(self._working_c, p) if self.phys is not None else self._working_c

        # Body bridge, compound-eye visual encoder, and whole-brain plasticity
        self.body = BodyBridge.of(active_c, physiology=self.phys)
        self.vision = VisualEncoder.of(active_c, eye=eye)
        init_hunger = 0.5 if self.phys is None else self.phys.state.hunger
        self.plast: WholeBrainPlasticity | None = (
            WholeBrainPlasticity.of(active_c, replicates=1, cfg=plasticity_cfg, hunger=init_hunger)
            if plasticity and not self.null_brain
            else None
        )
        self.session: Session | None = (
            None if self.null_brain else Session(active_c, p, [seed], plasticity=self.plast)
        )

        # Real MaleCNS sensory & motor index maps (inspected directly from connectome)
        self.sugar_grn = active_c.select(["LB3b", "LB3c", "LB3d"])
        if not self.sugar_grn.size:
            self.sugar_grn = active_c.select(["LB3a", "LB3b", "LB3c", "LB3d"])
        self.water_grn = active_c.select(["LB3a"])
        self.wake_cx = active_c.select(list(WAKE_CX_TYPES))
        self.pam_reward = np.flatnonzero(
            active_c.neurons["type"].fillna("").astype(str).str.startswith("PAM")
        ).astype(np.int32)

        # Bilateral ORN index map per glomerulus (split by MaleCNS rootSide L / R / unknown)
        self._orn_sides: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        orn_mask = (active_c.neurons["class"].fillna("") == "olfactory").to_numpy()
        orn_idx = np.flatnonzero(orn_mask).astype(np.int32)
        if orn_idx.size:
            types = active_c.neurons["type"].iloc[orn_idx].fillna("").astype(str).to_numpy()
            roots = (
                active_c.neurons["rootSide"].iloc[orn_idx].fillna("").astype(str).to_numpy()
                if "rootSide" in active_c.neurons.columns
                else np.full(orn_idx.size, "")
            )
            for t_name in np.unique(types):
                if not t_name.startswith("ORN_"):
                    continue
                g_name = t_name.removeprefix("ORN_")
                m = types == t_name
                cells, r_col = orn_idx[m], roots[m]
                self._orn_sides[g_name] = (
                    cells[r_col == "L"].astype(np.int32),
                    cells[r_col == "R"].astype(np.int32),
                    cells[(r_col != "L") & (r_col != "R")].astype(np.int32),
                )

        # Steering & walking DN / VNC motor readout pools (exclude lesioned/severed axons)
        cut = self.lesion_idx
        self.steer_dn_l, self.steer_dn_r = _side_split(active_c, STEER_DN_TYPES)
        self.coxa_l, self.coxa_r = _side_split(active_c, COXA_TYPES)
        self.walk_dns = active_c.select(list(WALK_DN_TYPES))
        self.backward_dns = active_c.select(list(BACKWARD_DN_TYPES))
        if cut.size:
            self.steer_dn_l = np.setdiff1d(self.steer_dn_l, cut).astype(np.int32)
            self.steer_dn_r = np.setdiff1d(self.steer_dn_r, cut).astype(np.int32)
            self.coxa_l = np.setdiff1d(self.coxa_l, cut).astype(np.int32)
            self.coxa_r = np.setdiff1d(self.coxa_r, cut).astype(np.int32)
            self.walk_dns = np.setdiff1d(self.walk_dns, cut).astype(np.int32)
            self.backward_dns = np.setdiff1d(self.backward_dns, cut).astype(np.int32)
        self.tracked_dn_idx = {name: active_c.select([name]) for name in TRACKED_DNS}
        leg_parts = [
            self.body.motors[k]
            for k in ("ti_flexor", "ti_extensor", "tr_flexor", "coxa_rotator")
            if self.body.motors[k].size
        ]
        self.leg_mns = np.unique(np.concatenate(leg_parts)).astype(np.int32) if leg_parts else np.zeros(0, np.int32)

        # Full record list: motors, DNs, EPG/ER, LPTCs, and (when plastic) KCs/DANs/MBONs
        rec_parts = [
            self.body.record_all,
            self.steer_dn_l,
            self.steer_dn_r,
            self.walk_dns,
            self.backward_dns,
            self.vision.epg,
            self.vision.er_vis,
            *self.tracked_dn_idx.values(),
        ]
        if self.plast is not None:
            rec_parts.extend([self.plast.topo.kcs, self.plast.topo.dans, self.plast.topo.mbons])
        if self.phys is not None:
            rec_parts.extend([self.phys.isn, self.phys.ipc, self.phys.er5, self.phys.dfb, self.phys.pcd, self.phys.pc1])
        non_empty = [x for x in rec_parts if x.size]
        self.record_idx = np.unique(np.concatenate(non_empty)).astype(np.int32) if non_empty else None

        self.t_s = 0.0
        self.sugar_eaten = 0.0
        self.water_drunk = 0.0
        self._last_turn_cmd = 0.0
        self._last_ingest_rate = 0.0

    def counts(self) -> dict[str, int]:
        """Summary of real MaleCNS neuron counts wired into this embodied fly."""
        out = {
            **self.vision.counts(),
            "sugar_grn": int(self.sugar_grn.size),
            "water_grn": int(self.water_grn.size),
            "steer_dn_left": int(self.steer_dn_l.size),
            "steer_dn_right": int(self.steer_dn_r.size),
            "coxa_left": int(self.coxa_l.size),
            "coxa_right": int(self.coxa_r.size),
            "walk_dns": int(self.walk_dns.size),
            "backward_dns": int(self.backward_dns.size),
            "leg_mns": int(self.leg_mns.size),
            "proprioceptors": int(self.body.proprioceptors.size),
            "tactile": int(self.body.tactile.size),
            "octopamine": int(self.body.octopamine.size),
            "lesioned": int(self.lesion_idx.size),
        }
        for name, idx in self.tracked_dn_idx.items():
            out[name] = int(idx.size)
        return out

    def _olfactory_stimuli(self, dt_ms: float) -> tuple[list[lif.Stimulus], float, float]:
        """Sample plumes at L/R antennae -> DoOR rates -> ephaptic coupling -> MaleCNS ORNs."""
        if not self.world.plumes:
            return [], 0.0, 0.0
        s = self.state
        # Left antenna = pos + half_span * left_vec; right = pos + half_span * right_vec
        half = 0.5 * self.antenna_span_mm
        lx = s.x_mm - half * math.sin(s.heading_rad)
        ly = s.y_mm + half * math.cos(s.heading_rad)
        rx = s.x_mm + half * math.sin(s.heading_rad)
        ry = s.y_mm - half * math.cos(s.heading_rad)

        rates_l: dict[str, float] = {}
        rates_r: dict[str, float] = {}
        tot_l, tot_r = 0.0, 0.0
        for plume in self.world.plumes:
            cl = plume.concentration(lx, ly, self.t_s)
            cr = plume.concentration(rx, ry, self.t_s)
            tot_l += cl
            tot_r += cr
            if cl < 1e-3 and cr < 1e-3:
                continue
            prof = _odour_profile(plume.odour)
            for g, peak_hz in prof.items():
                if cl >= 1e-3:
                    rates_l[g] = rates_l.get(g, 0.0) + peak_hz * cl
                if cr >= 1e-3:
                    rates_r[g] = rates_r.get(g, 0.0) + peak_hz * cr

        if not rates_l and not rates_r:
            return [], tot_l, tot_r

        # Apply real non-synaptic sensillar ephaptic coupling per antenna (Su 2012)
        eph_str = float(getattr(model_file, "EPHAPTIC_STRENGTH", 0.5))
        if eph_str > 0.0:
            rates_l = ephaptic_rates(rates_l, strength=eph_str)
            rates_r = ephaptic_rates(rates_r, strength=eph_str)

        cells_all: list[np.ndarray] = []
        scales_all: list[np.ndarray] = []
        for g in set(rates_l) | set(rates_r):
            sides = self._orn_sides.get(g)
            if sides is None:
                continue
            idx_l, idx_r, idx_u = sides
            rl, rr = rates_l.get(g, 0.0), rates_r.get(g, 0.0)
            if idx_l.size and rl > 0.5:
                cells_all.append(idx_l)
                scales_all.append(np.full(idx_l.size, rl, np.float32))
            if idx_r.size and rr > 0.5:
                cells_all.append(idx_r)
                scales_all.append(np.full(idx_r.size, rr, np.float32))
            ru = 0.5 * (rl + rr)
            if idx_u.size and ru > 0.5:
                cells_all.append(idx_u)
                scales_all.append(np.full(idx_u.size, ru, np.float32))

        if not cells_all:
            return [], tot_l, tot_r
        return (
            [lif.Stimulus(np.concatenate(cells_all), 1.0, 0.0, dt_ms, scale=np.concatenate(scales_all))],
            tot_l,
            tot_r,
        )

    def _encode_sensory(
        self,
        dt_ms: float,
        extra_stimuli: Sequence[lif.Stimulus] = (),
        *,
        enable_optic_flow: bool = True,
        enable_loom: bool = True,
        enable_landmarks: bool = True,
    ) -> list[lif.Stimulus]:
        """Translate physical world state strictly into real MaleCNS sensory stimuli."""
        s = self.state
        vw = self.world.visual_world(self.t_s, (s.x_mm, s.y_mm))
        lum = self.vision.eye.render((s.x_mm, s.y_mm), s.heading_rad, vw, eye_z_mm=1.2 + s.z_mm)
        vis_stims = self.vision.encode(
            lum,
            self.p,
            dt_ms,
            enable_optic_flow=enable_optic_flow,
            enable_loom=enable_loom,
            enable_landmarks=enable_landmarks,
        )

        extra: list[lif.Stimulus] = [*vis_stims, *extra_stimuli]

        # Olfaction (bilateral DoOR ORNs + ephaptic coupling)
        olf_stims, od_l, od_r = self._olfactory_stimuli(dt_ms)
        s.odour_left, s.odour_right = od_l, od_r
        extra.extend(olf_stims)

        # Gustation (tarsal/labellar contact with sucrose or water patch)
        sugar_c, water_c = self.world.sample_food(s.x_mm, s.y_mm)
        s.on_sugar, s.on_water = sugar_c, water_c
        if sugar_c > 0.0 and self.sugar_grn.size:
            extra.append(lif.Stimulus(self.sugar_grn, self.sugar_grn_peak_hz * sugar_c, 0.0, dt_ms))
        if water_c > 0.0 and self.water_grn.size:
            extra.append(lif.Stimulus(self.water_grn, self.water_grn_peak_hz * water_c, 0.0, dt_ms))
        # Pharyngeal post-ingestive sweet/water reinforcement onto PAM DANs (only when MN9 ingests!)
        if self._last_ingest_rate > 0.0 and self.pam_reward.size:
            pam_hz = min(45.0, 28.0 * self._last_ingest_rate)
            extra.append(lif.Stimulus(self.pam_reward, pam_hz, 0.0, dt_ms, driven=True))

        # Optional uniform non-directional CX wake tone (zero directional or task information)
        if self.wake_drive_hz > 0.0 and self.wake_cx.size:
            extra.append(lif.Stimulus(self.wake_cx, self.wake_drive_hz, 0.0, dt_ms, driven=True))

        # Proprioception (self motion -> FeCO), tactile wall contact, OA arousal, and efference copy
        speed_norm = min(abs(s.speed_mm_s) / max(self.max_speed_mm_s, 1e-3), 1.0)
        turn_norm = min(abs(s.turn_rate_rad_s) / max(self.max_turn_rad_s, 1e-3), 1.0)
        locomotor = float(np.clip(max(speed_norm, 0.5 * turn_norm, 0.25 if self.wake_drive_hz > 0 else 0.0), 0.0, 1.0))
        proprio_hz = 45.0 * speed_norm + 20.0 * turn_norm if (speed_norm > 0.01 or turn_norm > 0.01) else 0.0
        tactile_hz = 60.0 * s.wall_contact if s.wall_contact > 0.0 else 0.0

        return self.body.encode(
            dt_ms,
            proprio_hz=proprio_hz,
            tactile_hz=tactile_hz,
            locomotor=locomotor,
            turn_cmd=self._last_turn_cmd,
            efference_copy=self.efference_copy,
            efference_gain_ns=self.efference_gain_ns,
            phys_state=None if self.phys is None else self.phys.state,
            extra=tuple(extra),
        )

    def _decode_and_integrate(
        self, spikes: lif.Spikes | None, t0_ms: float, t1_ms: float, dt_s: float
    ) -> dict[str, float]:
        """Decode motor spikes strictly from MaleCNS outputs and step rigid-body kinematics."""
        s = self.state
        if spikes is None:
            # Null-brain control: zero neural firing -> zero active locomotion/ingestion/escape
            s.speed_mm_s *= math.exp(-dt_s / 0.08)
            s.turn_rate_rad_s *= math.exp(-dt_s / 0.08)
            s.jump_speed_mm_s = max(0.0, s.jump_speed_mm_s - 400.0 * dt_s)
            s.z_mm = max(0.0, s.z_mm - 20.0 * dt_s)
            return {
                "mn9_hz": 0.0,
                "ttmn_hz": 0.0,
                "psi_hz": 0.0,
                "epg_heading": float("nan"),
                "epg_strength": 0.0,
                **{k: 0.0 for k in TRACKED_DNS},
            }

        def _rate(idx: np.ndarray) -> float:
            return float(spikes.rate(idx, t0_ms, t1_ms)) if idx.size else 0.0

        dn_rates = {name: _rate(idx) for name, idx in self.tracked_dn_idx.items()}
        mn9_hz = _rate(self.body.motors["rostrum"])
        mn4_hz = _rate(self.body.motors["haustellum"])
        ttmn_hz = _rate(self.body.motors["escape_ttm"])
        psi_hz = _rate(self.body.motors["escape_psi"])
        leg_hz = _rate(self.leg_mns)
        walk_dn_hz = _rate(self.walk_dns)
        back_hz = _rate(self.backward_dns)

        # Turning angular velocity strictly from L - R asymmetry of real steering DNs + coxa MNs
        r_dn_l, r_dn_r = _rate(self.steer_dn_l), _rate(self.steer_dn_r)
        r_cx_l, r_cx_r = _rate(self.coxa_l), _rate(self.coxa_r)
        # Positive `steer_right` means R > L -> rightward (CW) turn
        dn_diff = (r_dn_r - r_dn_l) / (r_dn_r + r_dn_l + 8.0)
        cx_diff = (r_cx_r - r_cx_l) / (r_cx_r + r_cx_l + 15.0)
        steer_right = float(np.clip(0.85 * dn_diff + 0.35 * cx_diff, -1.0, 1.0))
        self._last_turn_cmd = steer_right
        # In standard math heading (CCW positive), rightward (CW) turn decreases heading
        target_turn_rad_s = -steer_right * self.max_turn_rad_s

        # Forward / backward speed strictly from walking DNs + VNC leg MNs - MDN backward drive
        fwd_drive = min(1.0, (0.08 * walk_dn_hz) + (0.25 * leg_hz))
        bwd_drive = min(1.0, 0.05 * back_hz)
        target_speed_mm_s = (fwd_drive - bwd_drive) * self.max_speed_mm_s

        # Escape jump strictly from TTMn / PSI (driven by DNp01 shakB gap junctions)
        escape_hz = max(ttmn_hz, psi_hz)
        if escape_hz >= self.jump_thresh_hz:
            jump_impulse = min(180.0, 2.2 * escape_hz)
            s.jump_speed_mm_s = max(s.jump_speed_mm_s, jump_impulse)
        else:
            s.jump_speed_mm_s *= math.exp(-dt_s / 0.12)

        # Smooth first-order inertial body response (tau = 45 ms)
        alpha = 1.0 - math.exp(-dt_s / 0.045)
        s.speed_mm_s += alpha * (target_speed_mm_s - s.speed_mm_s)
        s.turn_rate_rad_s += alpha * (target_turn_rad_s - s.turn_rate_rad_s)

        if not self.tethered:
            s.heading_rad = _wrap_angle(s.heading_rad + s.turn_rate_rad_s * dt_s)
            total_speed = s.speed_mm_s + s.jump_speed_mm_s
            nx = s.x_mm + total_speed * math.cos(s.heading_rad) * dt_s
            ny = s.y_mm + total_speed * math.sin(s.heading_rad) * dt_s
            s.x_mm, s.y_mm, s.wall_contact = self.world.clamp_position(nx, ny)
            s.z_mm = min(12.0, 0.05 * s.jump_speed_mm_s)
        else:
            s.wall_contact = 0.0

        # Proboscis extension & ingestion strictly from MN9 / MN4 firing on food patch
        sugar_intake, water_intake = 0.0, 0.0
        feed_hz = 0.85 * mn9_hz + 0.15 * mn4_hz
        if feed_hz >= self.mn9_ingest_thresh_hz:
            rate_intake = min((feed_hz - self.mn9_ingest_thresh_hz) / 80.0, 2.5)
            if s.on_sugar > 0.0:
                sugar_intake = rate_intake * s.on_sugar
                self.sugar_eaten += sugar_intake * dt_s
            if s.on_water > 0.0:
                water_intake = rate_intake * s.on_water
                self.water_drunk += water_intake * dt_s
        self._last_ingest_rate = sugar_intake + water_intake

        # Advance internal physiology & sync with WholeBrainPlasticity
        if self.phys is not None:
            wake_act = max(abs(s.speed_mm_s) / max(self.max_speed_mm_s, 1e-3), 0.25)
            new_ps = self.phys.step(
                dt_s * self.phys_time_scale,
                spikes,
                water_intake=water_intake,
                sugar_intake=sugar_intake,
                wake_activity=wake_act,
            )
            if self.plast is not None:
                self.plast.set_hunger(new_ps.hunger)
                self.plast.set_reward(1.0 if (sugar_intake > 0.0 or water_intake > 0.0) else 0.0)
            if (
                self.session is not None
                and self._applied_phys is not None
                and _phys_changed(new_ps, self._applied_phys)
            ):
                self.session.c = self.phys.apply(self._working_c, self.p, new_ps)
                self._applied_phys = new_ps

        epg_ang, epg_str = self.vision.decode_epg_heading(spikes, t0_ms, t1_ms)
        return {
            "mn9_hz": mn9_hz,
            "ttmn_hz": ttmn_hz,
            "psi_hz": psi_hz,
            "epg_heading": epg_ang,
            "epg_strength": epg_str,
            **dn_rates,
        }

    def step(
        self,
        dt_ms: float = 25.0,
        *,
        extra_stimuli: Sequence[lif.Stimulus] = (),
        enable_optic_flow: bool = True,
        enable_loom: bool = True,
        enable_landmarks: bool = True,
    ) -> dict[str, float]:
        """Advance the closed-loop brain + body + world by `dt_ms` milliseconds."""
        dt_s = dt_ms / 1000.0
        stims = self._encode_sensory(
            dt_ms,
            extra_stimuli=extra_stimuli,
            enable_optic_flow=enable_optic_flow,
            enable_loom=enable_loom,
            enable_landmarks=enable_landmarks,
        )
        if self.session is None:
            out = self._decode_and_integrate(None, self.t_s * 1000.0, (self.t_s + dt_s) * 1000.0, dt_s)
        else:
            t0_ms = self.session.t_ms
            spikes = self.session.run(dt_ms, stims, record=self.record_idx)[0]
            out = self._decode_and_integrate(spikes, t0_ms, t0_ms + dt_ms, dt_s)
        self.t_s += dt_s
        return out

    def plastic_summary(self) -> dict[str, float]:
        """Mean absolute weight deviation `|w - 1|` per plasticity pool."""
        if self.plast is None:
            return {"kc_mbon": 0.0, "cx": 0.0, "operant": 0.0, "total": 0.0}
        out = {}
        for pool in ("kc_mbon", "cx", "operant"):
            w = self.plast.pool_factors(pool, 0)
            out[pool] = float(np.abs(w - 1.0).mean()) if w.size else 0.0
        out["total"] = float(np.abs(self.plast.factors[0] - 1.0).mean()) if self.plast.factors.size else 0.0
        return out

    def run(
        self,
        duration_s: float,
        *,
        dt_ms: float = 25.0,
        enable_optic_flow: bool = True,
        enable_loom: bool = True,
        enable_landmarks: bool = True,
    ) -> EpisodeTrace:
        """Run a full closed-loop episode for `duration_s` seconds and return an `EpisodeTrace`."""
        n_steps = max(1, round(duration_s * 1000.0 / dt_ms))
        t_arr = np.empty(n_steps, np.float64)
        x_arr = np.empty(n_steps, np.float64)
        y_arr = np.empty(n_steps, np.float64)
        h_arr = np.empty(n_steps, np.float64)
        spd_arr = np.empty(n_steps, np.float64)
        trn_arr = np.empty(n_steps, np.float64)
        mn9_arr = np.empty(n_steps, np.float64)
        ttm_arr = np.empty(n_steps, np.float64)
        psi_arr = np.empty(n_steps, np.float64)
        epg_h = np.empty(n_steps, np.float64)
        epg_s = np.empty(n_steps, np.float64)
        dn_hist = {k: np.empty(n_steps, np.float64) for k in TRACKED_DNS}
        phys_hist: list[PhysiologyState] = []

        for k in range(n_steps):
            info = self.step(
                dt_ms,
                enable_optic_flow=enable_optic_flow,
                enable_loom=enable_loom,
                enable_landmarks=enable_landmarks,
            )
            t_arr[k] = self.t_s
            x_arr[k] = self.state.x_mm
            y_arr[k] = self.state.y_mm
            h_arr[k] = self.state.heading_rad
            spd_arr[k] = self.state.speed_mm_s + self.state.jump_speed_mm_s
            trn_arr[k] = self.state.turn_rate_rad_s
            mn9_arr[k] = info["mn9_hz"]
            ttm_arr[k] = info["ttmn_hz"]
            psi_arr[k] = info["psi_hz"]
            epg_h[k] = info["epg_heading"]
            epg_s[k] = info["epg_strength"]
            for name in TRACKED_DNS:
                dn_hist[name][k] = info[name]
            phys_hist.append(PhysiologyState() if self.phys is None else self.phys.state)

        return EpisodeTrace(
            t_s=t_arr,
            x=x_arr,
            y=y_arr,
            heading=h_arr,
            speed=spd_arr,
            turn_rate=trn_arr,
            mn9_hz=mn9_arr,
            ttmn_hz=ttm_arr,
            psi_hz=psi_arr,
            dn_rates=dn_hist,
            epg_heading=epg_h,
            epg_strength=epg_s,
            phys_states=phys_hist,
            sugar_eaten=self.sugar_eaten,
            water_drunk=self.water_drunk,
            plastic_delta=self.plastic_summary(),
        )
