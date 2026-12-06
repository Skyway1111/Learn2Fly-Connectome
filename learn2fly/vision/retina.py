"""Compound-eye ommatidial renderer and MaleCNS visual transducer.

Connects a 2D/3D visual arena to real MaleCNS visual neurons:
1. Wide-field optic flow (HRC) -> L/R `HSE`, `HSN`, `HSS`, `VS` signed graded conductances,
   compatible with `BodyBridge` efference-copy conductance netting.
2. Looming expansion -> L/R `LC4`, `LPLC2` calibrated to `vision.encoders` (`DNp01 -> TTMn/PSI`).
3. Retinotopic visual landmarks -> `TuBu*` / `ER2_*` / `ER4d` / `ER4m` -> `EPG` compass ring.
4. Optional full optic-lobe graded bridge (`OpticLobeBridge` / `optic_lobe_step`) via `vision.graded`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from learn2fly.core import lif
from learn2fly.vision import encoders, graded, polarity

if TYPE_CHECKING:
    from learn2fly.core.connectome import Connectome

HS_TYPES = ("HSE", "HSN", "HSS")
VS_TYPES = ("VS",)
TUBU_VISUAL_TYPES = ("TuBu01", "TuBu08", "TuBu09", "TuBu10")
ER_VISUAL_RE = re.compile(r"^(?:ER2_[a-d]|ER4d|ER4m)$")
_EPG_GLOM_RE = re.compile(r"_([LR]\d+)$")
# True 16-node EB ring order verified from MaleCNS EPG<->EPG, Delta7, PEN1, and PFL3 wiring.
# Angle increases with body-frame landmark azimuth (CCW turn -> +az -> +EPG angle).
EPG_RING_ORDER: tuple[str, ...] = (
    "L1", "R1", "L8", "R2", "L7", "R3", "L6", "R4",
    "L5", "R5", "L4", "R6", "L3", "R7", "L2", "R8",
)
_EPG_RING_MAP: dict[str, int] = {lab: i for i, lab in enumerate(EPG_RING_ORDER)}


@dataclass(frozen=True)
class VisualBar:
    """Vertical cylindrical landmark bar (freestanding or placed along the arena wall)."""

    x: float
    y: float
    radius_mm: float = 4.0
    height_mm: float = 40.0
    luminance: float = 0.05
    z_base_mm: float = 0.0


@dataclass(frozen=True)
class LoomSphere:
    """3D dark or bright sphere (e.g., approaching predator/looming disc)."""

    x: float
    y: float
    z: float = 2.5
    radius_mm: float = 6.0
    luminance: float = 0.02


@dataclass(frozen=True)
class FloorPatch:
    """Circular patch on the arena floor (z = 0)."""

    x: float
    y: float
    radius_mm: float = 5.0
    luminance: float = 0.30


@dataclass(frozen=True)
class VisualWorld:
    """Visual scene rendered by `CompoundEye`: arena wall, grating, landmarks, looms, floor."""

    arena_radius_mm: float = 50.0
    rect_half_mm: tuple[float, float] | None = None
    wall_height_mm: float = 40.0
    wall_luminance: float = 0.65
    sky_luminance: float = 0.85
    floor_luminance: float = 0.45
    grating_cycles: int = 0
    grating_phase_rad: float = 0.0  # increasing phase rotates stripes CW
    grating_contrast: float = 0.80
    grating_square: bool = False
    bars: tuple[VisualBar, ...] = ()
    looms: tuple[LoomSphere, ...] = ()
    patches: tuple[FloorPatch, ...] = ()


def _side_split(c: Connectome, types: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    idx = c.select(list(types))
    if not idx.size or "somaSide" not in c.neurons.columns:
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    sides = c.neurons["somaSide"].iloc[idx].fillna("").astype(str).to_numpy()
    return idx[sides == "L"].astype(np.int32), idx[sides == "R"].astype(np.int32)


def _rf_weights(c: Connectome, idx: np.ndarray) -> np.ndarray:
    """Gaussian spatial RF recruitment weights from `rf_x/rf_y/rf_sd`, uniform fallback."""
    if not idx.size:
        return np.zeros(0, np.float32)
    if not {"rf_x", "rf_y", "rf_sd"}.issubset(c.neurons.columns):
        return np.ones(idx.size, np.float32)
    rf = c.neurons[["rf_x", "rf_y", "rf_sd"]].iloc[idx].to_numpy(float)
    valid = np.isfinite(rf[:, 0]) & np.isfinite(rf[:, 1]) & (rf[:, 2] > 0)
    if not valid.any():
        return np.ones(idx.size, np.float32)
    centre = rf[valid, :2].mean(axis=0)
    d2 = ((rf[:, :2] - centre) ** 2).sum(axis=1)
    w = np.where(valid, np.exp(-d2 / (2.0 * np.maximum(rf[:, 2], 1e-6) ** 2)), 0.0)
    return np.clip(w, 0.0, 1.0).astype(np.float32)


class CompoundEye:
    """Bilateral hemispherical ommatidial array with vectorized NumPy analytical raycasting.

    Body-frame azimuth `az`: 0 = forward, + = right (CW), - = left (CCW).
    Left eye spans [-165 deg, +15 deg]; right eye spans [-15 deg, +165 deg] (30 deg frontal overlap).
    Elevation `el` spans [-70 deg, +70 deg]. Default 20 x 36 = 720 ommatidia per eye (~5 deg pitch).
    """

    def __init__(
        self,
        n_el: int = 20,
        n_az: int = 36,
        az_max_deg: float = 165.0,
        overlap_deg: float = 15.0,
        el_max_deg: float = 70.0,
    ) -> None:
        self.n_el = int(n_el)
        self.n_az = int(n_az)
        self.n_omm = self.n_el * self.n_az

        el = np.deg2rad(np.linspace(-el_max_deg, el_max_deg, self.n_el))
        az_l = np.deg2rad(np.linspace(-az_max_deg, overlap_deg, self.n_az))
        az_r = np.deg2rad(np.linspace(-overlap_deg, az_max_deg, self.n_az))
        self.el_rad = el.astype(np.float32)
        self.az_rad = np.stack([az_l, az_r], axis=0).astype(np.float32)  # (2, n_az)

        d_el = abs(float(el[1] - el[0])) if self.n_el > 1 else math.pi / 18.0
        d_az = abs(float(az_r[1] - az_r[0])) if self.n_az > 1 else math.pi / 36.0
        cos_el = np.cos(el)[:, None]
        self.solid_angle = (np.broadcast_to(cos_el * (d_el * d_az), (self.n_el, self.n_az))).astype(
            np.float32
        )

        # Body-frame unit rays: (2, n_el, n_az, 3) with axes (fwd, right, up)
        sin_el = np.sin(el)[None, :, None]
        cos_el_b = np.cos(el)[None, :, None]
        cos_az = np.cos(self.az_rad)[:, None, :]
        sin_az = np.sin(self.az_rad)[:, None, :]
        self.rays_body = np.stack(
            [cos_el_b * cos_az, cos_el_b * sin_az, np.broadcast_to(sin_el, (2, self.n_el, self.n_az))],
            axis=-1,
        ).astype(np.float32)
        self.rays_flat = self.rays_body.reshape(2, self.n_omm, 3)

    def render(
        self,
        pos_mm: tuple[float, float] | np.ndarray,
        heading_rad: float,
        world: VisualWorld,
        eye_z_mm: float = 1.2,
    ) -> np.ndarray:
        """Render `(2, N_omm)` float32 ommatidial luminance in `[0, 1]` (0=Left, 1=Right)."""
        px, py = float(pos_mm[0]), float(pos_mm[1])
        pz = float(eye_z_mm)
        ch, sh = math.cos(heading_rad), math.sin(heading_rad)

        # World forward = (ch, sh, 0), world right = (sh, -ch, 0), world up = (0, 0, 1)
        rf = self.rays_flat[..., 0]
        rr = self.rays_flat[..., 1]
        dz = self.rays_flat[..., 2]
        dx = rf * ch + rr * sh
        dy = rf * sh - rr * ch

        # Base sky / horizon gradient (upward) and floor (downward)
        sky_grad = np.clip(world.sky_luminance - 0.12 * (1.0 - np.maximum(dz, 0.0)), 0.0, 1.0)
        lum = np.where(dz >= 0.0, sky_grad, world.floor_luminance).astype(np.float32)
        t_hit = np.full(dx.shape, np.inf, np.float32)

        # Floor hit (z = 0) and floor patches
        down = dz < -1e-6
        t_floor = np.where(down, -pz / np.where(down, dz, -1.0), np.inf)
        t_hit = np.minimum(t_hit, t_floor)
        if world.patches:
            fx = px + t_floor * dx
            fy = py + t_floor * dy
            for patch in world.patches:
                d2 = (fx - patch.x) ** 2 + (fy - patch.y) ** 2
                hit_p = down & (d2 <= patch.radius_mm**2)
                lum = np.where(hit_p, patch.luminance, lum)

        # Arena boundary walls (circular cylinder or axis-aligned rectangle)
        horiz2 = dx * dx + dy * dy
        if world.rect_half_mm is None:
            r_arena = float(world.arena_radius_mm)
            b_val = px * dx + py * dy
            c_val = px * px + py * py - r_arena * r_arena
            disc = np.maximum(b_val * b_val - horiz2 * c_val, 0.0)
            valid_h = horiz2 > 1e-10
            t_wall = np.where(valid_h, (-b_val + np.sqrt(disc)) / np.where(valid_h, horiz2, 1.0), np.inf)
            t_wall = np.where(t_wall > 1e-4, t_wall, np.inf)
        else:
            hx, hy = float(world.rect_half_mm[0]), float(world.rect_half_mm[1])
            tx = np.where(
                dx > 1e-8, (hx - px) / np.where(dx > 1e-8, dx, 1.0),
                np.where(dx < -1e-8, (-hx - px) / np.where(dx < -1e-8, dx, -1.0), np.inf),
            )
            ty = np.where(
                dy > 1e-8, (hy - py) / np.where(dy > 1e-8, dy, 1.0),
                np.where(dy < -1e-8, (-hy - py) / np.where(dy < -1e-8, dy, -1.0), np.inf),
            )
            t_wall = np.minimum(np.where(tx > 1e-4, tx, np.inf), np.where(ty > 1e-4, ty, np.inf))

        z_wall = pz + t_wall * dz
        wall_hit = (t_wall < t_hit) & (z_wall >= 0.0) & (z_wall <= world.wall_height_mm)
        if np.any(wall_hit):
            if world.grating_cycles > 0 and world.grating_contrast > 0.0:
                wx = px + t_wall * dx
                wy = py + t_wall * dy
                ang = np.arctan2(wy, wx)
                # Increasing grating_phase_rad moves stripes CW (decreasing world angle)
                wave = np.sin(world.grating_cycles * (ang + world.grating_phase_rad))
                if world.grating_square:
                    wave = np.where(wave >= 0.0, 1.0, -1.0)
                w_lum = np.clip(
                    world.wall_luminance + 0.5 * world.grating_contrast * wave, 0.0, 1.0
                )
            else:
                w_lum = world.wall_luminance
            lum = np.where(wall_hit, w_lum, lum)
            t_hit = np.where(wall_hit, t_wall, t_hit)

        # Vertical cylindrical landmark bars
        for bar in world.bars:
            ox, oy = px - bar.x, py - bar.y
            b_val = ox * dx + oy * dy
            c_val = ox * ox + oy * oy - bar.radius_mm**2
            disc = b_val * b_val - horiz2 * c_val
            ok = (disc >= 0.0) & (horiz2 > 1e-10)
            sd = np.sqrt(np.maximum(disc, 0.0))
            inv_a = np.where(ok, 1.0 / np.where(ok, horiz2, 1.0), 0.0)
            t1 = (-b_val - sd) * inv_a
            t2 = (-b_val + sd) * inv_a
            tb = np.where(t1 > 1e-4, t1, np.where(t2 > 1e-4, t2, np.inf))
            zb = pz + tb * dz
            hit_b = ok & (tb < t_hit) & (zb >= bar.z_base_mm) & (zb <= bar.z_base_mm + bar.height_mm)
            if np.any(hit_b):
                lum = np.where(hit_b, bar.luminance, lum)
                t_hit = np.where(hit_b, tb, t_hit)

        # 3D looming spheres
        for sphere in world.looms:
            ox, oy, oz = px - sphere.x, py - sphere.y, pz - sphere.z
            b_val = ox * dx + oy * dy + oz * dz
            c_val = ox * ox + oy * oy + oz * oz - sphere.radius_mm**2
            disc = b_val * b_val - c_val  # rays are unit length (a = 1)
            ok = disc >= 0.0
            sd = np.sqrt(np.maximum(disc, 0.0))
            t1 = -b_val - sd
            t2 = -b_val + sd
            ts = np.where(t1 > 1e-4, t1, np.where(t2 > 1e-4, t2, np.inf))
            hit_s = ok & (ts < t_hit)
            if np.any(hit_s):
                lum = np.where(hit_s, sphere.luminance, lum)
                t_hit = np.where(hit_s, ts, t_hit)

        return np.clip(lum, 0.0, 1.0).astype(np.float32)


@dataclass
class VisualReadout:
    """Instantaneous visual features computed by `VisualEncoder.encode`."""

    flow_h: tuple[float, float]       # (left_prog, right_prog) progressive HRC horizontal flow
    flow_v: tuple[float, float]       # (left_up, right_up) vertical HRC flow
    loom_deg: tuple[float, float]     # (left_deg, right_deg) dark-object angular diameter
    loom_vel_deg_s: tuple[float, float]  # (left, right) expansion velocity (deg/s)
    landmark_az_rad: float            # peak retinotopic visual landmark azimuth (NaN if uniform)
    landmark_contrast: float          # azimuthal contrast strength in [0, 1]


def parse_epg_ring(c: Connectome) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(epg_indices, ring_0_to_15, wedge_0_to_7)` in true MaleCNS EB ring order."""
    epg = c.select(["EPG"])
    if not epg.size:
        empty = np.zeros(0, np.int32)
        return epg, empty, empty
    inst = c.neurons["instance"].iloc[epg].fillna("").astype(str).to_numpy()
    ring = np.zeros(epg.size, np.int32)
    for k, name in enumerate(inst):
        m = _EPG_GLOM_RE.search(name)
        ring[k] = _EPG_RING_MAP.get(m.group(1), k % 16) if m else (k % 16)
    return epg.astype(np.int32), ring, (ring // 2).astype(np.int32)


def _parse_epg_wedges(c: Connectome) -> tuple[np.ndarray, np.ndarray]:
    """Return `(epg_indices, wedge_0_to_7)` parsed from MaleCNS `EPG(PB08)_[LR][1-8]` instances."""
    epg, _, wedges = parse_epg_ring(c)
    return epg, wedges


def _assign_retinotopic_sectors(
    c: Connectome,
    er_idx: np.ndarray,
    tubu_idx: np.ndarray,
    epg_idx: np.ndarray,
    epg_ring: np.ndarray,
    n_sectors: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assign each visual `ER` and `TuBu` cell a continuous azimuth and discrete sector.

    Reads the real MaleCNS GABAergic `ER -> EPG` inhibitory weight matrix on the 16-node EPG ring,
    removing anatomical per-node arbor-size bias so each `ER`'s inhibitory dipole points straight
    toward its least-inhibited (disinhibited) EPG angle (Fisher/Kim 2019), then propagates
    postsynaptic `ER` azimuths upstream to `TuBu` via real cholinergic `TuBu -> ER` synapses.
    """
    if not er_idx.size:
        z_i = np.zeros(0, np.int32)
        z_f = np.zeros(0, np.float64)
        return (
            z_i,
            np.zeros(tubu_idx.size, np.int32),
            z_f,
            np.zeros(tubu_idx.size, np.float64),
        )

    n_ring = 16
    epg_map = {int(cid): int(epg_ring[k]) for k, cid in enumerate(epg_idx)}
    node_counts = np.maximum(np.bincount(epg_ring, minlength=n_ring).astype(float), 1.0)
    w_mat = np.zeros((er_idx.size, n_ring), np.float64)
    for r, cid in enumerate(er_idx):
        e = slice(c.ptr[cid], c.ptr[cid + 1])
        for post_i, w in zip(c.post[e], c.weight[e], strict=False):
            r_id = epg_map.get(int(post_i))
            if r_id is not None:
                w_mat[r, r_id] += abs(float(w))

    # Mean inhibitory weight per EPG cell, column-normalized to remove EPG arbor-size bias
    w_node = w_mat / node_counts[None, :]
    w_col = w_node / np.maximum(w_node.mean(axis=0, keepdims=True), 1e-6)
    w_rel = w_col / np.maximum(w_col.mean(axis=1, keepdims=True), 1e-6)

    # Real MaleCNS inhibitory dipole per ER: points toward least-inhibited EPG angle
    angles = np.arange(n_ring, dtype=np.float64) * (2.0 * math.pi / n_ring)
    dx = -(w_rel * np.cos(angles)[None, :]).sum(axis=1)
    dy = -(w_rel * np.sin(angles)[None, :]).sum(axis=1)
    er_az = np.mod(np.arctan2(dy, dx), 2.0 * math.pi)
    step = 2.0 * math.pi / n_sectors
    er_sector = np.floor(er_az / step + 0.5).astype(np.int32) % n_sectors

    # Ensure every sector has at least one ER cell when raw dipoles are weak
    if er_idx.size >= n_sectors:
        sec_angles = np.arange(n_sectors, dtype=np.float64) * step
        sec_inh = np.zeros((er_idx.size, n_sectors), np.float64)
        for s in range(n_sectors):
            k_w = np.exp(4.0 * np.cos(angles - sec_angles[s]))
            sec_inh[:, s] = (w_rel * k_w[None, :]).sum(axis=1) / k_w.sum()
        for s in range(n_sectors):
            if not np.any(er_sector == s):
                for cand in np.argsort(sec_inh[:, s]):
                    if np.sum(er_sector == er_sector[cand]) > 1:
                        er_sector[cand] = s
                        er_az[cand] = sec_angles[s]
                        break

    # Map upstream TuBu cells to synapse-weighted circular mean of postsynaptic ER azimuths
    er_idx_map = {int(cid): k for k, cid in enumerate(er_idx)}
    tubu_az = np.zeros(tubu_idx.size, np.float64)
    tubu_sector = np.zeros(tubu_idx.size, np.int32)
    for k, cid in enumerate(tubu_idx):
        sx, sy, sw = 0.0, 0.0, 0.0
        e = slice(c.ptr[cid], c.ptr[cid + 1])
        for post_i, w in zip(c.post[e], c.weight[e], strict=False):
            er_k = er_idx_map.get(int(post_i))
            if er_k is not None:
                aw = abs(float(w))
                sx += aw * math.cos(er_az[er_k])
                sy += aw * math.sin(er_az[er_k])
                sw += aw
        if sw > 0.0 and math.hypot(sx, sy) > 1e-9:
            ang = math.atan2(sy, sx) % (2.0 * math.pi)
            tubu_az[k] = ang
            tubu_sector[k] = math.floor(ang / step + 0.5) % n_sectors
        else:
            tubu_sector[k] = k % n_sectors
            tubu_az[k] = tubu_sector[k] * step
    return er_sector, tubu_sector, er_az, tubu_az


@dataclass
class OpticLobeBridge:
    """Optional graded optic-lobe bridge driving `learn2fly.vision.graded.Model` from `CompoundEye`."""

    ol: Connectome
    model: graded.Model
    photo_eye: np.ndarray       # (N_photo,) 0=L, 1=R
    photo_omm: np.ndarray       # (N_photo,) ommatidium index in [0, N_omm)
    hs_l_ol: np.ndarray
    hs_r_ol: np.ndarray
    vs_l_ol: np.ndarray
    vs_r_ol: np.ndarray
    v: object = None            # torch.Tensor (ol.n,) on CUDA
    tau_ms: float = 10.0
    v0_mv: float = -5.0
    gain: float = 0.03

    @classmethod
    def of(cls, c: Connectome, p: lif.Params, eye: CompoundEye) -> OpticLobeBridge:
        import torch

        ol = graded.optic_lobe(c)
        model = graded.Model(ol, p)
        photo_idx = np.flatnonzero(np.isin(ol.neurons.type, polarity.PHOTORECEPTORS))
        sides = ol.neurons["somaSide"].iloc[photo_idx].fillna("R").astype(str).to_numpy()
        photo_eye = (sides == "R").astype(np.int32)

        # Map each photoreceptor's MaleCNS hex coordinate (if present) onto the eye's ommatidial grid
        hx = ol.neurons["hex1"].iloc[photo_idx].to_numpy(float)
        hy = ol.neurons["hex2"].iloc[photo_idx].to_numpy(float)
        x_hex = hx - 0.5 * hy
        y_hex = hy * (math.sqrt(3.0) / 2.0)
        photo_omm = np.zeros(photo_idx.size, np.int32)
        for side_i in (0, 1):
            m = photo_eye == side_i
            valid = m & np.isfinite(x_hex) & np.isfinite(y_hex)
            if valid.any():
                xn = x_hex[valid]
                yn = y_hex[valid]
                u = (xn - xn.min()) / max(float(xn.max() - xn.min()), 1e-6)
                v_c = (yn - yn.min()) / max(float(yn.max() - yn.min()), 1e-6)
                az_i = np.clip((u * (eye.n_az - 1)).astype(np.int32), 0, eye.n_az - 1)
                el_i = np.clip((v_c * (eye.n_el - 1)).astype(np.int32), 0, eye.n_el - 1)
                photo_omm[valid] = el_i * eye.n_az + az_i
            missing = m & ~valid
            if missing.any():
                photo_omm[missing] = np.arange(missing.sum(), dtype=np.int32) % eye.n_omm

        hs_l, hs_r = _side_split(ol, HS_TYPES)
        vs_l, vs_r = _side_split(ol, VS_TYPES)
        return cls(
            ol=ol,
            model=model,
            photo_eye=photo_eye,
            photo_omm=photo_omm,
            hs_l_ol=hs_l,
            hs_r_ol=hs_r,
            vs_l_ol=vs_l,
            vs_r_ol=vs_r,
            v=torch.zeros(ol.n, device="cuda"),
        )

    def step(self, luminance: np.ndarray, dt_ms: float = 20.0) -> dict[str, float]:
        """Advance graded optic-lobe voltages by `dt_ms` (1 ms steps) under `(2, N_omm)` luminance."""
        import torch

        lum_photo = luminance[self.photo_eye, self.photo_omm].astype(np.float32)
        f_photo = torch.from_numpy(lum_photo * (polarity.PEAK_HZ / 1000.0)).cuda()
        p = self.model.p
        drive = p.tau_s * lif.G_SYN * self.gain
        e_e, e_i = lif.E_E - p.v_rest, lif.E_I - p.v_rest
        steps = max(1, round(dt_ms / graded.DT_MS))
        v = self.v
        for _ in range(steps):
            f = torch.clamp(v - self.v0_mv, min=0.0) / lif.V_GRADED
            f[self.model.photo] = f_photo
            ge = drive * (self.model.w_e @ f)
            gi = drive * (self.model.w_i @ f)
            total = self.model.r * (ge + gi)
            v_inf = self.model.r * (ge * e_e + gi * e_i) / (1.0 + total)
            v = v_inf + (v - v_inf) * torch.exp(-graded.DT_MS * (1.0 + total) / self.tau_ms)
        self.v = v

        def _mean(idx: np.ndarray) -> float:
            return float(v[torch.from_numpy(idx).cuda()].mean().item()) if idx.size else 0.0

        return {
            "hs_left_mv": _mean(self.hs_l_ol),
            "hs_right_mv": _mean(self.hs_r_ol),
            "vs_left_mv": _mean(self.vs_l_ol),
            "vs_right_mv": _mean(self.vs_r_ol),
        }


@dataclass
class VisualEncoder:
    """Maps compound-eye `(2, N_omm)` luminance streams into MaleCNS `lif.Stimulus` lists."""

    c: Connectome
    eye: CompoundEye
    # Channel 1: wide-field optic flow LPTCs
    hs_left: np.ndarray
    hs_right: np.ndarray
    vs_left: np.ndarray
    vs_right: np.ndarray
    # Channel 2: looming escape VPNs
    lc4_left: np.ndarray
    lc4_right: np.ndarray
    lplc2_left: np.ndarray
    lplc2_right: np.ndarray
    lc4_w_left: np.ndarray
    lc4_w_right: np.ndarray
    lplc2_w_left: np.ndarray
    lplc2_w_right: np.ndarray
    # Channel 3: retinotopic landmark / compass ring pathway
    tubu_vis: np.ndarray
    er_vis: np.ndarray
    epg: np.ndarray
    epg_wedges: np.ndarray
    tubu_sector: np.ndarray
    er_sector: np.ndarray
    n_sectors: int = 8
    epg_ring: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    er_az_rad: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float64))
    tubu_az_rad: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float64))
    # Channel gains & time constants
    hrc_tau_ms: float = 35.0
    hs_gain_ns: float = 600.0
    hs_max_ns: float = 25.0
    vs_gain_ns: float = 400.0
    vs_max_ns: float = 18.0
    tubu_peak_hz: float = 100.0
    er_peak_hz: float = 85.0
    loom_vel_thresh_deg_s: float = 12.0
    # Internal temporal filter state (reset between episodes)
    _lp_lum: np.ndarray | None = field(default=None, repr=False)
    _prev_dark_deg: np.ndarray = field(default_factory=lambda: np.zeros(2, np.float32), repr=False)
    _prev_dark_var: np.ndarray = field(default_factory=lambda: np.zeros(2, np.float32), repr=False)
    _last_readout: VisualReadout | None = field(default=None, repr=False)
    _optic_lobe: OpticLobeBridge | None = field(default=None, repr=False)

    @classmethod
    def of(cls, c: Connectome, eye: CompoundEye | None = None, *, n_sectors: int = 8) -> VisualEncoder:
        """Inspect `c.neurons` at runtime and wire all MaleCNS visual channels."""
        eye = CompoundEye() if eye is None else eye
        hs_l, hs_r = _side_split(c, HS_TYPES)
        vs_l, vs_r = _side_split(c, VS_TYPES)
        lc4_l, lc4_r = _side_split(c, ("LC4",))
        lplc2_l, lplc2_r = _side_split(c, ("LPLC2",))

        types = c.neurons["type"].fillna("").astype(str)
        tubu_vis = c.select(list(TUBU_VISUAL_TYPES))
        if not tubu_vis.size:
            tubu_vis = np.flatnonzero(types.str.startswith("TuBu")).astype(np.int32)
        er_vis = np.flatnonzero(types.str.match(ER_VISUAL_RE)).astype(np.int32)
        epg, epg_ring, epg_wedges = parse_epg_ring(c)
        er_sec, tubu_sec, er_az, tubu_az = _assign_retinotopic_sectors(
            c, er_vis, tubu_vis, epg, epg_ring, n_sectors
        )

        return cls(
            c=c,
            eye=eye,
            hs_left=hs_l,
            hs_right=hs_r,
            vs_left=vs_l,
            vs_right=vs_r,
            lc4_left=lc4_l,
            lc4_right=lc4_r,
            lplc2_left=lplc2_l,
            lplc2_right=lplc2_r,
            lc4_w_left=_rf_weights(c, lc4_l),
            lc4_w_right=_rf_weights(c, lc4_r),
            lplc2_w_left=_rf_weights(c, lplc2_l),
            lplc2_w_right=_rf_weights(c, lplc2_r),
            tubu_vis=tubu_vis,
            er_vis=er_vis,
            epg=epg,
            epg_wedges=epg_wedges,
            tubu_sector=tubu_sec,
            er_sector=er_sec,
            n_sectors=n_sectors,
            epg_ring=epg_ring,
            er_az_rad=er_az,
            tubu_az_rad=tubu_az,
        )

    def reset(self) -> None:
        """Reset HRC temporal filter and loom velocity state between episodes."""
        self._lp_lum = None
        self._prev_dark_deg = np.zeros(2, np.float32)
        self._prev_dark_var = np.zeros(2, np.float32)
        self._last_readout = None

    @property
    def last_readout(self) -> VisualReadout | None:
        return self._last_readout

    def counts(self) -> dict[str, int]:
        """Real MaleCNS neuron counts wired into each visual pathway."""
        return {
            "hs_left": int(self.hs_left.size),
            "hs_right": int(self.hs_right.size),
            "vs_left": int(self.vs_left.size),
            "vs_right": int(self.vs_right.size),
            "lc4_left": int(self.lc4_left.size),
            "lc4_right": int(self.lc4_right.size),
            "lplc2_left": int(self.lplc2_left.size),
            "lplc2_right": int(self.lplc2_right.size),
            "tubu_vis": int(self.tubu_vis.size),
            "er_vis": int(self.er_vis.size),
            "epg": int(self.epg.size),
            "ommatidia_per_eye": int(self.eye.n_omm),
        }

    def optic_lobe_step(
        self,
        luminance: np.ndarray,
        p: lif.Params,
        dt_ms: float = 20.0,
    ) -> dict[str, float]:
        """Optional full graded optic-lobe step (`vision.graded.Model`) from `(2, N_omm)` luminance."""
        if self._optic_lobe is None:
            self._optic_lobe = OpticLobeBridge.of(self.c, p, self.eye)
        return self._optic_lobe.step(luminance, dt_ms=dt_ms)

    def decode_epg_heading(
        self, spikes: lif.Spikes, t0: float, t1: float
    ) -> tuple[float, float]:
        """Population-vector heading `(angle_rad, vector_strength)` on the 16-node MaleCNS EPG ring."""
        if not self.epg.size or t1 <= t0:
            return float("nan"), 0.0
        use_ring = self.epg_ring.size == self.epg.size
        bins = self.epg_ring if use_ring else self.epg_wedges
        n_bins = 16 if use_ring else 8
        rates = np.array(
            [
                spikes.rate(self.epg[bins == b], t0, t1) if np.any(bins == b) else 0.0
                for b in range(n_bins)
            ],
            dtype=np.float64,
        )
        total = float(rates.sum())
        if total <= 1e-9:
            return float("nan"), 0.0
        angles = np.arange(n_bins, dtype=np.float64) * (2.0 * math.pi / n_bins)
        cx = float((rates * np.cos(angles)).sum())
        cy = float((rates * np.sin(angles)).sum())
        return math.atan2(cy, cx), math.hypot(cx, cy) / total

    def _optic_flow_stimuli(
        self, img: np.ndarray, dt_ms: float
    ) -> tuple[list[lif.Stimulus], tuple[float, float], tuple[float, float]]:
        """2D Hassenstein-Reichardt motion correlator -> signed HS/VS conductance stimuli."""
        # Local spatial high-pass (photoreceptor contrast around each eye's mean)
        cur = img - img.mean(axis=(1, 2), keepdims=True)
        if self._lp_lum is None:
            self._lp_lum = cur.copy()
            return [], (0.0, 0.0), (0.0, 0.0)

        lp = self._lp_lum
        # Horizontal HRC: positive = increasing az index (front-to-back on Right, back-to-front on Left)
        hrc_h = lp[:, :, :-1] * cur[:, :, 1:] - cur[:, :, :-1] * lp[:, :, 1:]
        # Vertical HRC: positive = upward image motion (increasing elevation index)
        hrc_v = lp[:, :-1, :] * cur[:, 1:, :] - cur[:, :-1, :] * lp[:, 1:, :]

        # Exact exponential delay-arm update for next step
        alpha = 1.0 - math.exp(-dt_ms / max(self.hrc_tau_ms, 1e-3))
        self._lp_lum = lp + alpha * (cur - lp)

        # Progressive (front-to-back) flow per eye: Left eye az decreases front->back, so negate
        prog_l = float(-hrc_h[0].mean())
        prog_r = float(hrc_h[1].mean())
        up_l = float(hrc_v[0].mean())
        up_r = float(hrc_v[1].mean())

        stims: list[lif.Stimulus] = []
        for idx, flow, gain, cap in (
            (self.hs_left, prog_l, self.hs_gain_ns, self.hs_max_ns),
            (self.hs_right, prog_r, self.hs_gain_ns, self.hs_max_ns),
            (self.vs_left, up_l, self.vs_gain_ns, self.vs_max_ns),
            (self.vs_right, up_r, self.vs_gain_ns, self.vs_max_ns),
        ):
            if not idx.size:
                continue
            g_ns = float(np.clip(flow * gain, -cap, cap))
            if abs(g_ns) > 1e-3:
                stims.append(
                    lif.Stimulus(
                        idx,
                        0.0,
                        0.0,
                        dt_ms,
                        conductance_ns=abs(g_ns),
                        inhibitory=g_ns < 0.0,
                    )
                )
        return stims, (prog_l, prog_r), (up_l, up_r)

    def _loom_stimuli(
        self, img: np.ndarray, p: lif.Params, dt_ms: float
    ) -> tuple[list[lif.Stimulus], tuple[float, float], tuple[float, float]]:
        """Dark-object 2D expansion estimator calibrated to `vision.encoders` -> LC4 / LPLC2."""
        dt_s = max(dt_ms / 1000.0, 1e-4)
        # Focus on central/equatorial visual field (exclude floor/sky edge artifacts)
        el_mask = np.abs(self.eye.el_rad) <= math.radians(55.0)
        sub = img[:, el_mask, :]
        sa = self.eye.solid_angle[el_mask, :]
        el_grid = self.eye.el_rad[el_mask, None]

        # Per-elevation surround luminance ignores the floor/horizon gradient automatically
        bg_el = np.percentile(sub, 80, axis=2, keepdims=True)
        dark = np.clip((bg_el - sub - 0.18) / 0.35, 0.0, 1.0)
        omega = (dark * sa[None, :, :]).sum(axis=(1, 2))  # steradians
        # Equivalent angular diameter of a circular disc with solid angle `omega`
        theta_deg = np.degrees(2.0 * np.arccos(np.clip(1.0 - omega / (2.0 * math.pi), -1.0, 1.0)))

        # Vertical angular spread of the dark object (verifies 2D expansion, not a vertical stripe)
        w_sum = np.maximum(dark.sum(axis=(1, 2)), 1e-6)
        el_mean = (dark * el_grid[None, :, :]).sum(axis=(1, 2)) / w_sum
        el_var = (dark * (el_grid[None, :, :] - el_mean[:, None, None]) ** 2).sum(axis=(1, 2)) / w_sum

        vel_deg_s = np.maximum((theta_deg - self._prev_dark_deg) / dt_s, 0.0)
        # Require positive growth in solid angle and non-shrinking vertical spread (isotropic loom)
        var_ok = (el_var - self._prev_dark_var) >= -2e-3
        vel_deg_s = np.where((self._prev_dark_deg > 1.0) & var_ok, vel_deg_s, 0.0)

        self._prev_dark_deg = theta_deg.astype(np.float32)
        self._prev_dark_var = el_var.astype(np.float32)

        # Exact integral of `encoders.epsp(p)` is `p.tau_s` ms -> steady-state Hz matching Ache 2019
        mv_per_syn = max(encoders.per_synapse_mv(p), 1e-6)
        tau_eff_s = max(p.tau_s, 1e-3) / 1000.0
        stims: list[lif.Stimulus] = []
        for side_i, (lc4_idx, lc4_w, lplc2_idx, lplc2_w) in enumerate(
            (
                (self.lc4_left, self.lc4_w_left, self.lplc2_left, self.lplc2_w_left),
                (self.lc4_right, self.lc4_w_right, self.lplc2_right, self.lplc2_w_right),
            )
        ):
            v_deg = float(vel_deg_s[side_i])
            size_deg = float(theta_deg[side_i])
            if v_deg < self.loom_vel_thresh_deg_s or size_deg < 3.0:
                continue
            # Exact integral of `encoders.epsp(p)` is `p.tau_s` ms; expanding disc recruits full
            # retinotopic LC4/LPLC2 array as angular diameter grows across the eye.
            v_lc4 = encoders.K["LC4"] * v_deg
            r_lc4 = float(np.clip(v_lc4 / (mv_per_syn * encoders.ONTO_GF["LC4"] * tau_eff_s) * 4.5, 0.0, 260.0))
            log_ratio = math.log(max(size_deg, 1.0) / encoders.LPLC2_DEG)
            v_lplc2 = encoders.K["LPLC2"] * math.exp(-0.5 * (log_ratio / encoders.LPLC2_WIDTH) ** 2)
            r_lplc2 = float(
                np.clip(v_lplc2 / (mv_per_syn * encoders.ONTO_GF["LPLC2"] * tau_eff_s) * 1.4, 0.0, 260.0)
            )
            spread = float(np.clip((size_deg - 12.0) / 40.0, 0.0, 1.0))
            if lc4_idx.size and r_lc4 > 1.0:
                w_eff = np.clip(lc4_w + (1.0 - lc4_w) * spread, 0.0, 1.0).astype(np.float32)
                nz = w_eff > 0.01
                if nz.any():
                    stims.append(lif.Stimulus(lc4_idx[nz], r_lc4, 0.0, dt_ms, scale=w_eff[nz]))
            if lplc2_idx.size and r_lplc2 > 1.0:
                w_eff = np.clip(lplc2_w + (1.0 - lplc2_w) * spread, 0.0, 1.0).astype(np.float32)
                nz = w_eff > 0.01
                if nz.any():
                    stims.append(lif.Stimulus(lplc2_idx[nz], r_lplc2, 0.0, dt_ms, scale=w_eff[nz]))

        return (
            stims,
            (float(theta_deg[0]), float(theta_deg[1])),
            (float(vel_deg_s[0]), float(vel_deg_s[1])),
        )

    def _landmark_stimuli(
        self, img: np.ndarray, dt_ms: float
    ) -> tuple[list[lif.Stimulus], float, float]:
        """Retinotopic vertical-bar contrast -> `TuBu*` and `ER2/ER4d/ER4m` sector rates."""
        if not self.er_vis.size and not self.tubu_vis.size:
            return [], float("nan"), 0.0

        # Equatorial band (horizon ±35 deg) captures vertical landmarks cleanly
        el_mask = np.abs(self.eye.el_rad) <= math.radians(35.0)
        eq_profile = img[:, el_mask, :].mean(axis=1)  # (2, n_az)
        az_all = self.eye.az_rad.reshape(-1)
        prof_all = eq_profile.reshape(-1)
        # Contrast deviation from median surround highlights both dark and bright landmarks
        bg = float(np.median(prof_all))
        salience = np.abs(prof_all - bg)
        peak_sal = float(salience.max())
        if peak_sal < 0.08:
            return [], float("nan"), peak_sal

        # Continuous azimuthal salience profile (32 bins) for landmark peak & normalization
        grid = np.arange(32, dtype=np.float64) * (2.0 * math.pi / 32.0)
        g_kern = np.exp(10.0 * np.cos(az_all[:, None] - grid[None, :]))
        g_sal = (salience[:, None] * g_kern).sum(axis=0) / np.maximum(g_kern.sum(axis=0), 1e-6)
        s_min, s_max = float(g_sal.min()), float(g_sal.max())
        if s_max - s_min < 0.03:
            return [], float("nan"), peak_sal

        strength = float(np.clip(peak_sal / 0.45, 0.0, 1.0))
        g_act = np.clip((g_sal - s_min) / max(s_max - s_min, 1e-6), 0.0, 1.0) ** 2 * strength
        best_az = float(math.atan2((g_act * np.sin(grid)).sum(), (g_act * np.cos(grid)).sum()))

        def _rf_rates(cell_az: np.ndarray, peak_hz: float) -> np.ndarray:
            kern = np.exp(10.0 * np.cos(az_all[:, None] - cell_az[None, :]))
            c_sal = (salience[:, None] * kern).sum(axis=0) / np.maximum(kern.sum(axis=0), 1e-6)
            c_act = np.clip((c_sal - s_min) / max(s_max - s_min, 1e-6), 0.0, 1.0) ** 2
            return (c_act * strength * peak_hz).astype(np.float32)

        stims: list[lif.Stimulus] = []
        if self.tubu_vis.size:
            t_az = (
                self.tubu_az_rad
                if self.tubu_az_rad.size == self.tubu_vis.size
                else self.tubu_sector * (2.0 * math.pi / self.n_sectors)
            )
            rates_t = _rf_rates(t_az, self.tubu_peak_hz)
            keep = rates_t > 1.0
            if keep.any():
                stims.append(
                    lif.Stimulus(self.tubu_vis[keep], 1.0, 0.0, dt_ms, scale=rates_t[keep], driven=True)
                )
        if self.er_vis.size:
            e_az = (
                self.er_az_rad
                if self.er_az_rad.size == self.er_vis.size
                else self.er_sector * (2.0 * math.pi / self.n_sectors)
            )
            rates_e = _rf_rates(e_az, self.er_peak_hz)
            keep = rates_e > 1.0
            if keep.any():
                stims.append(
                    lif.Stimulus(self.er_vis[keep], 1.0, 0.0, dt_ms, scale=rates_e[keep], driven=True)
                )
        return stims, best_az, strength

    def encode(
        self,
        luminance: np.ndarray,
        p: lif.Params,
        dt_ms: float = 20.0,
        *,
        enable_optic_flow: bool = True,
        enable_loom: bool = True,
        enable_landmarks: bool = True,
    ) -> list[lif.Stimulus]:
        """Convert `(2, N_omm)` luminance into MaleCNS visual `lif.Stimulus` objects for `dt_ms`."""
        img = np.asarray(luminance, np.float32).reshape(2, self.eye.n_el, self.eye.n_az)
        stims: list[lif.Stimulus] = []
        flow_h, flow_v = (0.0, 0.0), (0.0, 0.0)
        loom_deg, loom_vel = (0.0, 0.0), (0.0, 0.0)
        lm_az, lm_c = float("nan"), 0.0

        if enable_optic_flow:
            s_of, flow_h, flow_v = self._optic_flow_stimuli(img, dt_ms)
            stims.extend(s_of)
        if enable_loom:
            s_lm, loom_deg, loom_vel = self._loom_stimuli(img, p, dt_ms)
            stims.extend(s_lm)
        if enable_landmarks:
            s_cx, lm_az, lm_c = self._landmark_stimuli(img, dt_ms)
            stims.extend(s_cx)

        self._last_readout = VisualReadout(
            flow_h=flow_h,
            flow_v=flow_v,
            loom_deg=loom_deg,
            loom_vel_deg_s=loom_vel,
            landmark_az_rad=lm_az,
            landmark_contrast=lm_c,
        )
        return stims
