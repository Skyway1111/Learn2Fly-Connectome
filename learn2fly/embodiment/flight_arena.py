"""3D enclosed flight dome for closed-loop MaleCNS free flight, Lévy search, learning, and tracking.

Replicates Reynolds & Frye (2007) *PLoS ONE* 3D enclosed-dome free-flight Lévy search and
odour-plume localization, plus strictly appetitive 3D associative memory (`PAM -> KC -> MBON`)
and moving-object visual following (`LC10/LC11/LC12 -> DNa10 -> b1/b2`), plus an interactive
zero-dependency HTML5 3D dome replay viewer.

CLI:
    python -m learn2fly.embodiment.flight_arena --exp all|levy|odour|learning|follow
                                                --out-html /tmp/fly_dome.html

Strict zero-cheating materialism:
- ZERO target-seeking, obstacle-avoidance, odour-tracking, or saccade coin-flip heuristics exist
  in Python.
- Every sensory stream enters real MaleCNS neurons (`EMOpticLobe` `R1-R8` photoreceptors,
  `LC10/11/12` object VPNs, `JO-C/E` wind mechanosensors, bilateral `ORN_*`, `LB3` tarsal
  sugar/water GRNs, and unilateral tactile mechanosensors).
- Every 3D movement, saccade, takeoff, landing, ground step, and ingestion is decoded solely
  from real MaleCNS spikes via `FlightAerodynamics` and `BodyBridge`.

Welfare directive: strictly benign / appetitive protocols only (zero shock, zero aversive PPL1
punishment, zero predator looms).
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from learn2fly import model as model_file
from learn2fly.core import connectome, lif, parallel, unified
from learn2fly.core.body import BodyBridge
from learn2fly.core.physiology import Physiology, PhysiologyState, ephaptic_rates
from learn2fly.core.plasticity_engine import MB_COMPARTMENTS, PlasticityConfig, WholeBrainPlasticity
from learn2fly.core.session import Session
from learn2fly.embodiment.arena import (
    BACKWARD_DN_TYPES,
    COXA_TYPES,
    STEER_DN_TYPES,
    WALK_DN_TYPES,
    _odour_profile,
    _phys_changed,
    _side_split,
    _wrap_angle,
)
from learn2fly.embodiment.flight import (
    FlightAerodynamics,
    FlightAtlas,
    FlightCommand,
    FlightState,
)
from learn2fly.embodiment.foraging import (
    CONC_A,
    CONC_B,
    ODOUR_A,
    ODOUR_B,
    appetitive_plasticity_config,
)
from learn2fly.vision.em_optic_lobe import EMOpticLobe
from learn2fly.vision.retina import LoomSphere, VisualBar, VisualWorld, parse_epg_ring

if TYPE_CHECKING:
    from collections.abc import Sequence

    from learn2fly.core.connectome import Connectome

__all__ = [
    "EXPERIMENTS",
    "DomeOdourSource",
    "DomeWorld",
    "FlightCommand",
    "FlightTrace",
    "FlyingFly",
    "MovingObject3D",
    "detect_saccades",
    "export_dome_html",
    "fit_levy_exponent",
    "run_dome_odour_search",
    "run_flight_learning",
    "run_levy_search",
    "run_object_following",
]

EXPERIMENTS = ("levy", "odour", "learning", "follow")


def _free_gpu() -> None:
    gc.collect()
    parallel.release_gpu_cache()


# ---------------------------------------------------------------------------
# 1. 3D Enclosed Dome Environment
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DomeOdourSource:
    """3D rising & wind-advected odour plume from a hidden source (typically `z = 0`).

    Combines a smooth advected 3D Gaussian envelope with deterministic spatiotemporal filament
    modulation so straight flights experience realistic intermittent plume encounters while
    preserving the physical cross-wind and upwind concentration gradients.
    """

    odour: str
    x_mm: float
    y_mm: float
    z_mm: float
    sigma_xy_mm: float = 120.0
    sigma_z_mm: float = 160.0
    peak_conc: float = 1.6
    reward_kind: str | None = "sugar"
    reward_radius_mm: float = 45.0

    def concentration(
        self,
        x_mm: float,
        y_mm: float,
        z_mm: float,
        t_s: float = 0.0,
        wind_xy: tuple[float, float] = (0.0, 0.0),
    ) -> float:
        """Return non-negative 3D plume concentration at `(x_mm, y_mm, z_mm, t_s)`."""
        dx = float(x_mm) - self.x_mm
        dy = float(y_mm) - self.y_mm
        dz = float(z_mm) - self.z_mm
        s_xy = max(self.sigma_xy_mm, 1e-3)
        s_z = max(self.sigma_z_mm, 1e-3)
        wx, wy = float(wind_xy[0]), float(wind_xy[1])
        w_spd = math.hypot(wx, wy)

        if w_spd > 1e-3:
            ux, uy = wx / w_spd, wy / w_spd
            s_down = dx * ux + dy * uy
            s_cross = -dx * uy + dy * ux
            if s_down >= 0.0:
                ax = s_xy * (1.0 + min(w_spd / 120.0, 1.25))
                ay = s_xy * (1.0 + 0.25 * s_down / s_xy)
            else:
                ax = s_xy / (1.0 + min(w_spd / 160.0, 1.0))
                ay = s_xy
            h_term = (s_down / ax) ** 2 + (s_cross / ay) ** 2
        else:
            s_down = dx
            s_cross = dy
            h_term = (dx * dx + dy * dy) / (s_xy * s_xy)

        az = s_z if dz >= 0.0 else 0.5 * s_z
        z_term = (dz / az) ** 2
        env = self.peak_conc * math.exp(-0.5 * (h_term + z_term))
        if env < 1e-7:
            return 0.0

        # Smooth deterministic turbulent filaments advected downwind + gentle thermal updraft.
        # Primarily modulated along the wind/buoyancy axes so cross-wind bilateral gradients
        # stay faithful to the plume centerline while straight flights encounter crisp filaments.
        p_along = s_down - w_spd * t_s
        p_cross = s_cross
        p_up = dz - 35.0 * t_s
        w1 = math.sin(0.036 * p_along + 0.014 * p_cross + 0.020 * p_up)
        w2 = math.sin(-0.028 * p_along + 0.022 * p_cross - 0.026 * p_up + 1.3)
        w3 = math.cos(0.052 * p_along - 0.018 * p_cross + 0.032 * p_up + 2.7)
        raw = (w1 + 0.65 * w2 + 0.45 * w3) / 2.10  # in [-1, 1]
        # Taper intermittency softly right inside the source core so ground contact is steady
        r_norm = math.sqrt(h_term + z_term)
        depth = 0.32 * min(r_norm / 0.5, 1.0)
        fil = max(0.35, 1.0 + depth * raw)
        return float(env * fil)


@dataclass(frozen=True)
class MovingObject3D:
    """Dark moving 3D sphere flying along a smooth 3D trajectory inside the dome."""

    radius_mm: float = 28.0
    orbit_radius_mm: float = 180.0
    z_mm: float = 160.0
    omega_rad_s: float = 0.9
    phase0_rad: float = 0.0
    luminance: float = 0.02
    z_amp_mm: float = 0.0
    z_omega_rad_s: float = 0.45

    def position(self, t_s: float) -> tuple[float, float, float]:
        """3D world position `(x_mm, y_mm, z_mm)` at time `t_s`."""
        ang = self.phase0_rad + self.omega_rad_s * t_s
        return (
            self.orbit_radius_mm * math.cos(ang),
            self.orbit_radius_mm * math.sin(ang),
            self.z_mm + self.z_amp_mm * math.sin(self.z_omega_rad_s * t_s),
        )

    def velocity(self, t_s: float) -> tuple[float, float, float]:
        """Analytic 3D world velocity `(vx, vy, vz)` in mm/s at time `t_s`."""
        ang = self.phase0_rad + self.omega_rad_s * t_s
        return (
            -self.orbit_radius_mm * self.omega_rad_s * math.sin(ang),
            self.orbit_radius_mm * self.omega_rad_s * math.cos(ang),
            self.z_amp_mm * self.z_omega_rad_s * math.cos(self.z_omega_rad_s * t_s),
        )


@dataclass(frozen=True)
class DomeWorld:
    """3D enclosed hemispherical flight dome with wind, hidden odour plumes, and moving targets."""

    radius_mm: float = 500.0
    height_mm: float = 500.0
    wind_xy_mm_s: tuple[float, float] = (80.0, 0.0)
    sources: tuple[DomeOdourSource, ...] = ()
    objects: tuple[MovingObject3D, ...] = ()
    wall_luminance: float = 0.72
    sky_luminance: float = 0.88
    floor_luminance: float = 0.42
    panorama_bars: int = 8

    def clamp_position(
        self,
        x_mm: float,
        y_mm: float,
        z_mm: float,
        vx_mm_s: float = 0.0,
        vy_mm_s: float = 0.0,
        vz_mm_s: float = 0.0,
        *,
        fly_radius_mm: float = 3.0,
        z_floor_mm: float = 0.8,
        restitution: float = 0.35,
    ) -> tuple[float, float, float, float, float, float, float, tuple[float, float, float]]:
        """Enforce hemispherical dome boundary `(x^2 + y^2)/R^2 + z^2/H^2 <= 1, z >= z_floor_mm`.

        Applies soft physical wall reflection on the outward normal velocity component only
        (zero heading override). Returns `(x, y, z, vx, vy, vz, wall_contact, inward_normal)`.
        """
        x, y, z = float(x_mm), float(y_mm), float(z_mm)
        vx, vy, vz = float(vx_mm_s), float(vy_mm_s), float(vz_mm_s)
        contact = 0.0
        in_norm = (0.0, 0.0, 0.0)

        if z < z_floor_mm:
            z = z_floor_mm
            vz = max(vz, 0.0)

        r_lim = max(self.radius_mm - fly_radius_mm, 10.0)
        h_lim = max(self.height_mm - fly_radius_mm, 10.0)
        u = (x * x + y * y) / (r_lim * r_lim) + (z * z) / (h_lim * h_lim)
        if u > 1.0:
            su = math.sqrt(u)
            inv_su = 1.0 / su
            x *= inv_su
            y *= inv_su
            z = max(z * inv_su, z_floor_mm)

            # Outward surface normal on the dome shell
            ox = x / (r_lim * r_lim)
            oy = y / (r_lim * r_lim)
            oz = z / (h_lim * h_lim)
            omag = math.sqrt(ox * ox + oy * oy + oz * oz)
            if omag > 1e-12:
                ox /= omag
                oy /= omag
                oz /= omag
                in_norm = (-ox, -oy, -oz)
                v_out = vx * ox + vy * oy + vz * oz
                if v_out > 0.0:
                    imp = (1.0 + restitution) * v_out
                    vx -= imp * ox
                    vy -= imp * oy
                    vz -= imp * oz
            pen_mm = (su - 1.0) * min(r_lim, h_lim)
            contact = min(pen_mm / max(fly_radius_mm, 1.0) + 0.5, 1.0)

        return x, y, z, vx, vy, vz, contact, in_norm

    def clamp_state(
        self,
        state: FlightState,
        *,
        fly_radius_mm: float = 3.0,
        z_floor_mm: float = 0.8,
    ) -> tuple[FlightState, float, tuple[float, float, float]]:
        """Clamp a `FlightState` inside the enclosed dome and return `(state, contact, in_norm)`."""
        x, y, z, vx, vy, vz, contact, in_norm = self.clamp_position(
            state.x_mm,
            state.y_mm,
            state.z_mm,
            state.vx_mm_s,
            state.vy_mm_s,
            state.vz_mm_s,
            fly_radius_mm=fly_radius_mm,
            z_floor_mm=z_floor_mm,
        )
        if (
            x == state.x_mm
            and y == state.y_mm
            and z == state.z_mm
            and vx == state.vx_mm_s
            and vy == state.vy_mm_s
            and vz == state.vz_mm_s
        ):
            return state, contact, in_norm
        return (
            dataclasses.replace(
                state,
                x_mm=x,
                y_mm=y,
                z_mm=z,
                vx_mm_s=vx,
                vy_mm_s=vy,
                vz_mm_s=vz,
            ),
            contact,
            in_norm,
        )

    def visual_world(
        self, t_s: float, fly_xyz: tuple[float, float, float] = (0.0, 0.0, 120.0)
    ) -> VisualWorld:
        """Build a `VisualWorld` for real `EMOpticLobe` rendering at time `t_s`.

        Includes distant vertical panorama bars on the dome rim (for real `T4/T5 -> HS/VS` optic
        flow and `TuBu -> ER -> EPG` compass locking — ZERO visual cues at hidden odour sources!)
        plus any `MovingObject3D` projected as a dark 3D sphere at its true 3D position.
        """
        _ = fly_xyz  # visual geometry is strictly world-fixed (zero fly-cheating cues)
        bars: list[VisualBar] = []
        n_bars = max(int(self.panorama_bars), 0)
        r_bar = max(self.radius_mm - 14.0, 20.0)
        for k in range(n_bars):
            theta = (2.0 * math.pi * k) / n_bars
            # One prominent compass landmark at theta=0 plus textured rim stripes for optic flow
            if k == 0:
                rad, lum = 36.0, 0.04
            elif k % 2 == 0:
                rad, lum = 18.0, 0.20
            else:
                rad, lum = 14.0, 0.34
            bars.append(
                VisualBar(
                    x=r_bar * math.cos(theta),
                    y=r_bar * math.sin(theta),
                    radius_mm=rad,
                    height_mm=self.height_mm,
                    luminance=lum,
                    z_base_mm=0.0,
                )
            )

        spheres: list[LoomSphere] = []
        for obj in self.objects:
            ox, oy, oz = obj.position(t_s)
            spheres.append(
                LoomSphere(
                    x=ox,
                    y=oy,
                    z=oz,
                    radius_mm=obj.radius_mm,
                    luminance=obj.luminance,
                )
            )

        return VisualWorld(
            arena_radius_mm=self.radius_mm,
            wall_height_mm=self.height_mm,
            wall_luminance=self.wall_luminance,
            sky_luminance=self.sky_luminance,
            floor_luminance=self.floor_luminance,
            grating_cycles=12,
            grating_contrast=0.28,
            bars=tuple(bars),
            looms=tuple(spheres),
            patches=(),  # ZERO visual floor cues at hidden odour sources
        )

    def sample_odours(
        self, x_mm: float, y_mm: float, z_mm: float, t_s: float = 0.0
    ) -> dict[str, float]:
        """Sum plume concentrations per odour name at `(x_mm, y_mm, z_mm, t_s)`."""
        out: dict[str, float] = {}
        for src in self.sources:
            c_val = src.concentration(x_mm, y_mm, z_mm, t_s, self.wind_xy_mm_s)
            if c_val > 0.0:
                out[src.odour] = out.get(src.odour, 0.0) + c_val
        return out

    def total_odour_conc(self, x_mm: float, y_mm: float, z_mm: float, t_s: float = 0.0) -> float:
        """Total odour concentration across all dome sources at `(x_mm, y_mm, z_mm, t_s)`."""
        return float(
            sum(src.concentration(x_mm, y_mm, z_mm, t_s, self.wind_xy_mm_s) for src in self.sources)
        )

    def sample_reward(self, x_mm: float, y_mm: float, z_mm: float) -> tuple[float, float]:
        """Return `(sugar_conc, water_conc)` when landed (`z_mm <= 5 mm`) inside a reward zone."""
        if z_mm > 5.0:
            return 0.0, 0.0
        sugar, water = 0.0, 0.0
        for src in self.sources:
            if src.reward_kind is None:
                continue
            d_xy = math.hypot(x_mm - src.x_mm, y_mm - src.y_mm)
            if d_xy <= src.reward_radius_mm and abs(z_mm - src.z_mm) <= 5.0:
                if src.reward_kind == "sugar":
                    sugar = max(sugar, 1.0)
                elif src.reward_kind == "water":
                    water = max(water, 1.0)
        return sugar, water


# ---------------------------------------------------------------------------
# 2. Reynolds & Frye (2007) Saccade Detection & Lévy MLE Statistics
# ---------------------------------------------------------------------------


def detect_saccades(
    t_s: np.ndarray | Sequence[float],
    yaw_rad: np.ndarray | Sequence[float],
    x_mm: np.ndarray | Sequence[float],
    y_mm: np.ndarray | Sequence[float],
    z_mm: np.ndarray | Sequence[float],
    *,
    thresh_rad_s: float = 4.0,
    min_gap_s: float = 0.12,
) -> dict[str, object]:
    """Detect discrete rapid body saccades and extract 3D inter-saccade flight lengths.

    Finds local peaks of `|d(yaw)/dt| >= thresh_rad_s` separated by at least `min_gap_s`,
    integrates each saccade's turn magnitude (deg) and duration (ms), and computes straight
    3D inter-saccade flight segment lengths (mm).
    """
    t = np.asarray(t_s, dtype=np.float64)
    yaw = np.unwrap(np.asarray(yaw_rad, dtype=np.float64))
    x = np.asarray(x_mm, dtype=np.float64)
    y = np.asarray(y_mm, dtype=np.float64)
    z = np.asarray(z_mm, dtype=np.float64)
    n = t.size
    empty_f = np.zeros(0, dtype=np.float64)
    empty_i = np.zeros(0, dtype=np.int64)

    if n < 3 or float(t[-1] - t[0]) <= 1e-9:
        return {
            "saccade_times_s": empty_f,
            "saccade_indices": empty_i,
            "saccade_angles_deg": empty_f,
            "saccade_signed_deg": empty_f,
            "saccade_durations_ms": empty_f,
            "peak_yaw_deg_s": empty_f,
            "flight_lengths_mm": empty_f,
            "inter_saccade_s": empty_f,
            "n_saccades": 0,
            "saccade_rate_hz": 0.0,
            "mean_saccade_deg": 0.0,
            "median_saccade_deg": 0.0,
            "mean_duration_ms": 0.0,
            "max_peak_yaw_deg_s": 0.0,
            "mean_flight_length_mm": 0.0,
            "bout_cv": 0.0,
        }

    dt_all = np.diff(t)
    dt_med = float(np.median(dt_all[dt_all > 0])) if np.any(dt_all > 0) else 0.025
    vyaw = np.gradient(yaw, t)
    abs_vyaw = np.abs(vyaw)

    # Greedy non-maximum suppression by peak |vyaw| enforcing min_gap_s separation
    cand = np.flatnonzero(abs_vyaw >= thresh_rad_s)
    order = cand[np.argsort(abs_vyaw[cand])[::-1]]
    accepted: list[int] = []
    for idx in order:
        ti = t[int(idx)]
        if all(abs(ti - t[k]) >= min_gap_s for k in accepted):
            accepted.append(int(idx))
    accepted.sort()

    n_sac = len(accepted)
    sac_times = np.empty(n_sac, dtype=np.float64)
    sac_angles = np.empty(n_sac, dtype=np.float64)
    sac_signed = np.empty(n_sac, dtype=np.float64)
    sac_durs = np.empty(n_sac, dtype=np.float64)
    sac_peaks = np.empty(n_sac, dtype=np.float64)
    windows: list[tuple[int, int]] = []

    base_thresh = 0.25 * thresh_rad_s
    for k, pk in enumerate(accepted):
        left_bound = 0 if k == 0 else (accepted[k - 1] + pk) // 2
        right_bound = (n - 1) if k == n_sac - 1 else (pk + accepted[k + 1]) // 2
        sgn = 1.0 if vyaw[pk] >= 0.0 else -1.0

        lo = pk
        while lo > left_bound and abs_vyaw[lo - 1] >= base_thresh and vyaw[lo - 1] * sgn > 0.0:
            lo -= 1
        hi = pk
        while hi < right_bound and abs_vyaw[hi + 1] >= base_thresh and vyaw[hi + 1] * sgn > 0.0:
            hi += 1

        # Include one flanking sample on each side (bounded by midpoints) to capture full ramp
        lo_i = max(left_bound, lo - 1)
        hi_i = min(right_bound, hi + 1)
        windows.append((lo_i, hi_i))

        signed_deg = math.degrees(float(yaw[hi_i] - yaw[lo_i]))
        sac_times[k] = float(t[pk])
        sac_signed[k] = signed_deg
        sac_angles[k] = abs(signed_deg)
        sac_durs[k] = max(float(t[hi] - t[lo]), dt_med) * 1000.0
        sac_peaks[k] = math.degrees(float(abs_vyaw[pk]))

    # 3D arc-length of straight inter-saccade flight segments
    ds = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2 + np.diff(z) ** 2)
    seg_lengths: list[float] = []
    if n_sac == 0:
        tot = float(ds.sum())
        if tot > 1e-3:
            seg_lengths.append(tot)
    else:
        # Start -> first saccade, between consecutive saccades, last saccade -> end
        bounds: list[tuple[int, int]] = [(0, windows[0][0])]
        for k in range(n_sac - 1):
            a, b = windows[k][1], windows[k + 1][0]
            if b <= a:
                a, b = accepted[k], accepted[k + 1]
            bounds.append((a, b))
        bounds.append((windows[-1][1], n - 1))
        for a, b in bounds:
            if b > a:
                length = float(ds[a:b].sum())
                if length > 1.0:
                    seg_lengths.append(length)

    flight_lengths = np.asarray(seg_lengths, dtype=np.float64)
    inter_sac = np.diff(sac_times) if n_sac >= 2 else empty_f
    dur_total_s = max(float(t[-1] - t[0]), 1e-6)
    mean_len = float(flight_lengths.mean()) if flight_lengths.size else 0.0
    bout_cv = (
        float(flight_lengths.std(ddof=0) / mean_len)
        if flight_lengths.size >= 2 and mean_len > 1e-9
        else 0.0
    )

    return {
        "saccade_times_s": sac_times,
        "saccade_indices": np.asarray(accepted, dtype=np.int64),
        "saccade_angles_deg": sac_angles,
        "saccade_signed_deg": sac_signed,
        "saccade_durations_ms": sac_durs,
        "peak_yaw_deg_s": sac_peaks,
        "flight_lengths_mm": flight_lengths,
        "inter_saccade_s": inter_sac,
        "n_saccades": n_sac,
        "saccade_rate_hz": float(n_sac / dur_total_s),
        "mean_saccade_deg": float(sac_angles.mean()) if n_sac else 0.0,
        "median_saccade_deg": float(np.median(sac_angles)) if n_sac else 0.0,
        "mean_duration_ms": float(sac_durs.mean()) if n_sac else 0.0,
        "max_peak_yaw_deg_s": float(sac_peaks.max()) if n_sac else 0.0,
        "mean_flight_length_mm": mean_len,
        "bout_cv": bout_cv,
    }


def fit_levy_exponent(
    lengths_mm: np.ndarray | Sequence[float],
    *,
    l_min: float | None = None,
) -> dict[str, float]:
    """Continuous Clauset-Shalizi-Newman MLE power-law (Lévy) vs exponential (Brownian) test.

    Computes exact MLE power-law exponent `mu = 1 + n / sum(ln(l_i / l_min))` and shifted
    exponential rate `lam = 1 / (mean(l) - l_min)` on `l_i >= l_min`, along with exact
    log-likelihoods, log-likelihood ratio (`LLR = ll_power - ll_exp`), Vuong z-score,
    AIC values, and Akaike weight `aic_weight_power` favoring Lévy over Brownian search.
    """
    arr = np.asarray(lengths_mm, dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    if arr.size < 2:
        return {
            "mu": float("nan"),
            "lam": float("nan"),
            "l_min": float(arr[0]) if arr.size == 1 else 0.0,
            "n_tail": float(arr.size),
            "ll_power": 0.0,
            "ll_exp": 0.0,
            "llr": 0.0,
            "vuong_z": 0.0,
            "aic_power": 0.0,
            "aic_exp": 0.0,
            "aic_weight_power": 0.5,
            "ks_power": 0.0,
            "bout_cv": 0.0,
        }

    lmin = float(arr.min()) if l_min is None else max(float(l_min), 1e-9)
    tail = arr[arr >= lmin]
    n = int(tail.size)
    if n < 2:
        tail = arr
        lmin = float(tail.min())
        n = int(tail.size)

    mean_l = float(tail.mean())
    bout_cv = float(tail.std(ddof=0) / mean_l) if mean_l > 1e-12 else 0.0

    log_ratios = np.log(tail / lmin)
    sum_log = float(log_ratios.sum())
    mean_excess = mean_l - lmin
    if sum_log <= 1e-12 or mean_excess <= 1e-12:
        return {
            "mu": float("nan"),
            "lam": float("nan"),
            "l_min": lmin,
            "n_tail": float(n),
            "ll_power": 0.0,
            "ll_exp": 0.0,
            "llr": 0.0,
            "vuong_z": 0.0,
            "aic_power": 0.0,
            "aic_exp": 0.0,
            "aic_weight_power": 0.5,
            "ks_power": 0.0,
            "bout_cv": bout_cv,
        }

    # Exact CSN continuous power-law MLE: p(l) = ((mu - 1) / l_min) * (l / l_min)^(-mu)
    mu = 1.0 + n / sum_log
    lp_power = math.log((mu - 1.0) / lmin) - mu * log_ratios
    ll_power = float(lp_power.sum())

    # Exact shifted continuous exponential MLE: p(l) = lam * exp(-lam * (l - l_min))
    lam = 1.0 / mean_excess
    lp_exp = math.log(lam) - lam * (tail - lmin)
    ll_exp = float(lp_exp.sum())

    llr = ll_power - ll_exp
    diff_lp = lp_power - lp_exp
    sd_diff = float(diff_lp.std(ddof=1)) if n > 1 else 0.0
    vuong_z = float(llr / (math.sqrt(n) * sd_diff)) if sd_diff > 1e-12 else 0.0

    # Both models have k = 1 fitted parameter -> AIC_i = 2 - 2 * ll_i
    aic_power = 2.0 - 2.0 * ll_power
    aic_exp = 2.0 - 2.0 * ll_exp
    # Akaike weight w_power = 1 / (1 + exp((aic_power - aic_exp) / 2)) = sigmoid(llr)
    llr_clamped = max(min(llr, 500.0), -500.0)
    aic_weight_power = 1.0 / (1.0 + math.exp(-llr_clamped))

    # Empirical vs theoretical Pareto CDF Kolmogorov-Smirnov distance
    s_tail = np.sort(tail)
    emp_cdf = np.arange(1, n + 1, dtype=np.float64) / n
    theo_cdf = 1.0 - (s_tail / lmin) ** (1.0 - mu)
    ks_power = float(np.max(np.abs(emp_cdf - theo_cdf)))

    return {
        "mu": float(mu),
        "lam": float(lam),
        "l_min": lmin,
        "n_tail": float(n),
        "ll_power": ll_power,
        "ll_exp": ll_exp,
        "llr": llr,
        "vuong_z": vuong_z,
        "aic_power": aic_power,
        "aic_exp": aic_exp,
        "aic_weight_power": float(aic_weight_power),
        "ks_power": ks_power,
        "bout_cv": bout_cv,
    }


# ---------------------------------------------------------------------------
# 3. Zero-Cheat 3D Free-Flight Agent (`FlightTrace` & `FlyingFly`)
# ---------------------------------------------------------------------------


@dataclass
class FlightTrace:
    """Full 3D flight trajectory, neural telemetry, compass, saccade, and Lévy readout."""

    t_s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    yaw: np.ndarray
    pitch: np.ndarray
    roll: np.ndarray
    speed: np.ndarray
    vyaw: np.ndarray
    airborne: np.ndarray
    wingbeat_hz: np.ndarray
    amp_l: np.ndarray
    amp_r: np.ndarray
    b2_l_hz: np.ndarray
    b2_r_hz: np.ndarray
    dlm_hz: np.ndarray
    dna10_l_hz: np.ndarray
    dna10_r_hz: np.ndarray
    epg_heading: np.ndarray
    epg_r: np.ndarray
    mn9_hz: np.ndarray
    odour_conc: np.ndarray
    obj_bearing_err: np.ndarray
    saccade_times: np.ndarray
    saccade_angles_deg: np.ndarray
    flight_lengths_mm: np.ndarray
    epg_ring16: np.ndarray | None = None
    metrics: dict[str, float] = field(default_factory=dict)


def _default_flight_state(
    *,
    x_mm: float = 0.0,
    y_mm: float = 0.0,
    z_mm: float = 160.0,
    yaw_rad: float = 0.0,
    speed_mm_s: float = 200.0,
    airborne: bool = True,
) -> FlightState:
    vx = speed_mm_s * math.cos(yaw_rad) if airborne else 0.0
    vy = speed_mm_s * math.sin(yaw_rad) if airborne else 0.0
    return FlightState(
        x_mm=x_mm,
        y_mm=y_mm,
        z_mm=z_mm if airborne else 0.8,
        vx_mm_s=vx,
        vy_mm_s=vy,
        vz_mm_s=0.0,
        yaw_rad=yaw_rad,
        pitch_rad=0.0,
        roll_rad=0.0,
        vyaw_rad_s=0.0,
        vpitch_rad_s=0.0,
        vroll_rad_s=0.0,
        airborne=airborne,
        wingbeat_hz=210.0 if airborne else 0.0,
        amp_l=1.0 if airborne else 0.0,
        amp_r=1.0 if airborne else 0.0,
        saccade_active=False,
    )


class FlyingFly:
    """Zero-cheat closed-loop 3D flying MaleCNS agent inside a `DomeWorld`."""

    def __init__(
        self,
        c: Connectome,
        p: lif.Params,
        ol: EMOpticLobe,
        world: DomeWorld,
        *,
        state: FlightState | None = None,
        phys_state: PhysiologyState | None = None,
        plasticity: bool = False,
        plasticity_cfg: PlasticityConfig | None = None,
        physiology: bool = True,
        phys_time_scale: float = 1.0,
        efference_copy: bool = True,
        efference_gain_ns: float | None = None,
        seed: int = 0,
        mass_mg: float = 1.0,
        target_cruise_mm_s: float = 220.0,
        antenna_span_mm: float = 1.5,
        sugar_grn_peak_hz: float = 60.0,
        water_grn_peak_hz: float = 60.0,
        mn9_ingest_thresh_hz: float = 25.0,
        tethered: bool = False,
    ) -> None:
        self.base_c = c
        self.p = p
        self.ol = ol
        self.world = world
        self.state = _default_flight_state() if state is None else dataclasses.replace(state)
        self.efference_copy = bool(efference_copy)
        self.efference_gain_ns = (
            float(model_file.EFFERENCE_COPY.get("gain_ns", 2.5))
            if efference_gain_ns is None
            else float(efference_gain_ns)
        )
        self.phys_time_scale = float(phys_time_scale)
        self.antenna_span_mm = float(antenna_span_mm)
        self.sugar_grn_peak_hz = float(sugar_grn_peak_hz)
        self.water_grn_peak_hz = float(water_grn_peak_hz)
        self.mn9_ingest_thresh_hz = float(mn9_ingest_thresh_hz)
        self.tethered = bool(tethered)

        # Physiology
        self.phys: Physiology | None = (
            Physiology.of(c, PhysiologyState() if phys_state is None else phys_state)
            if physiology
            else None
        )
        self._applied_phys: PhysiologyState | None = (
            None if self.phys is None else self.phys.state
        )
        active_c = self.phys.apply(c, p) if self.phys is not None else c

        # Flight atlas, 6-DOF aerodynamics, body bridge, plasticity, and GPU spiking Session
        self.atlas = FlightAtlas.of(active_c)
        self.aero = FlightAerodynamics(
            self.atlas, mass_mg=mass_mg, target_cruise_mm_s=target_cruise_mm_s
        )
        self.body = BodyBridge.of(active_c, physiology=self.phys)
        init_hunger = 0.5 if self.phys is None else self.phys.state.hunger
        self.plast: WholeBrainPlasticity | None = (
            WholeBrainPlasticity.of(active_c, replicates=1, cfg=plasticity_cfg, hunger=init_hunger)
            if plasticity
            else None
        )
        self.session = Session(active_c, p, [seed], plasticity=self.plast)

        # Real MaleCNS sensory, compass, steering, gustatory, and ground-walking index maps
        self.epg_idx, self.epg_ring, _ = parse_epg_ring(active_c)
        self.dna10_l, self.dna10_r = _side_split(active_c, ("DNa10",))
        self.sugar_grn = active_c.select(["LB3b", "LB3c", "LB3d"])
        if not self.sugar_grn.size:
            self.sugar_grn = active_c.select(["LB3a", "LB3b", "LB3c", "LB3d"])
        self.water_grn = active_c.select(["LB3a"])
        self.pam_reward = np.flatnonzero(
            active_c.neurons["type"].fillna("").astype(str).str.startswith("PAM")
        ).astype(np.int32)

        sides_col = (
            active_c.neurons["somaSide"].fillna("").astype(str).to_numpy()
            if "somaSide" in active_c.neurons.columns
            else np.full(active_c.n, "")
        )
        tac_mask = (active_c.neurons["class"].fillna("") == "mechanosensory_tactile").to_numpy()
        self.tac_l = np.flatnonzero(tac_mask & (sides_col == "L")).astype(np.int32)
        self.tac_r = np.flatnonzero(tac_mask & (sides_col == "R")).astype(np.int32)

        # Ground-walking readout pools (active only when `not state.airborne`)
        self.steer_dn_l, self.steer_dn_r = _side_split(active_c, STEER_DN_TYPES)
        self.coxa_l, self.coxa_r = _side_split(active_c, COXA_TYPES)
        self.walk_dns = active_c.select(list(WALK_DN_TYPES))
        self.backward_dns = active_c.select(list(BACKWARD_DN_TYPES))
        leg_parts = [
            self.body.motors[k]
            for k in ("ti_flexor", "ti_extensor", "tr_flexor", "coxa_rotator")
            if self.body.motors[k].size
        ]
        self.leg_mns = (
            np.unique(np.concatenate(leg_parts)).astype(np.int32)
            if leg_parts
            else np.zeros(0, np.int32)
        )

        # Bilateral ORN index map per glomerulus (MaleCNS rootSide L / R / unknown)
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

        # Full spike-recording index set
        rec_parts = [
            self.atlas.record_cells,
            self.body.record_all,
            self.epg_idx,
            self.dna10_l,
            self.dna10_r,
            self.steer_dn_l,
            self.steer_dn_r,
            self.walk_dns,
            self.backward_dns,
        ]
        if self.plast is not None:
            rec_parts.extend([self.plast.topo.kcs, self.plast.topo.dans, self.plast.topo.mbons])
        if self.phys is not None:
            rec_parts.extend(
                [
                    self.phys.isn,
                    self.phys.ipc,
                    self.phys.er5,
                    self.phys.dfb,
                    self.phys.pcd,
                    self.phys.pc1,
                ]
            )
        non_empty = [x for x in rec_parts if x.size]
        self.record_idx = (
            np.unique(np.concatenate(non_empty)).astype(np.int32) if non_empty else None
        )

        self.t_s = 0.0
        self.sugar_eaten = 0.0
        self.water_drunk = 0.0
        self._wall_contact = 0.0
        self._wall_in_normal = (0.0, 0.0, 0.0)
        self._last_ingest_rate = 0.0
        self._last_odour_conc = 0.0
        self._last_obj_err = float("nan")
        self._on_sugar = 0.0
        self._on_water = 0.0
        self._walk_speed = 0.0
        self._walk_turn = 0.0

    def warmup_optic_lobe(self, n_steps: int = 5, step_ms: float = 20.0) -> None:
        """Equilibrate `EMOpticLobe` at the fly's initial pose so LPTCs start balanced."""
        self.ol.reset()
        s = self.state
        vw = self.world.visual_world(self.t_s, (s.x_mm, s.y_mm, s.z_mm))
        lum = self.ol.eye.render((s.x_mm, s.y_mm), s.yaw_rad, vw, eye_z_mm=max(1.2, s.z_mm))
        for _ in range(max(1, n_steps)):
            self.ol.step(lum, dt_ms=step_ms, sub_dt_ms=2.0)

    def _left_antenna_offset(self) -> tuple[float, float, float]:
        """3D head-frame offset from head center to the left antenna (`span / 2`)."""
        s = self.state
        half = 0.5 * self.antenna_span_mm
        cy, sy = math.cos(s.yaw_rad), math.sin(s.yaw_rad)
        cp, sp = math.cos(s.pitch_rad), math.sin(s.pitch_rad)
        cr, sr = math.cos(s.roll_rad), math.sin(s.roll_rad)
        # Body-frame left unit vector (0, 1, 0) rotated by Rz(yaw) @ Ry(-pitch) @ Rx(roll)
        ax = -sp * sr
        ay = cr
        az = cp * sr
        return (
            half * (cy * ax - sy * ay),
            half * (sy * ax + cy * ay),
            half * az,
        )

    def _olfactory_stimuli(self, dt_ms: float) -> tuple[list[lif.Stimulus], float]:
        """Sample 3D plumes at bilateral antennae -> DoOR rates -> ephaptic -> MaleCNS ORNs."""
        if not self.world.sources:
            return [], 0.0
        s = self.state
        ox, oy, oz = self._left_antenna_offset()
        lx, ly, lz = s.x_mm + ox, s.y_mm + oy, max(0.2, s.z_mm + oz)
        rx, ry, rz = s.x_mm - ox, s.y_mm - oy, max(0.2, s.z_mm - oz)

        rates_l: dict[str, float] = {}
        rates_r: dict[str, float] = {}
        tot_l, tot_r = 0.0, 0.0
        for src in self.world.sources:
            cl = src.concentration(lx, ly, lz, self.t_s, self.world.wind_xy_mm_s)
            cr = src.concentration(rx, ry, rz, self.t_s, self.world.wind_xy_mm_s)
            tot_l += cl
            tot_r += cr
            if cl < 1e-3 and cr < 1e-3:
                continue
            prof = _odour_profile(src.odour)
            for g, peak_hz in prof.items():
                if cl >= 1e-3:
                    rates_l[g] = rates_l.get(g, 0.0) + peak_hz * cl
                if cr >= 1e-3:
                    rates_r[g] = rates_r.get(g, 0.0) + peak_hz * cr

        mean_conc = 0.5 * (tot_l + tot_r)
        if not rates_l and not rates_r:
            return [], mean_conc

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
            return [], mean_conc
        return (
            [lif.Stimulus(np.concatenate(cells_all), 1.0, 0.0, dt_ms, scale=np.concatenate(scales_all))],
            mean_conc,
        )

    def _wind_jo_stimuli(self, dt_ms: float) -> list[lif.Stimulus]:
        """Encode ground-referenced 3D wind slip in head frame onto bilateral `JO-C/E` aristae.

        In free flight, Drosophila estimate wind direction via visual ground-velocity slip
        (van Breugel & Dickinson 2014; Lyu 2022 Nature): crosswind from the left deflects the
        left arista (`wind_jo_l`) so ipsilateral upwind steering turns CCW into the wind.
        """
        s = self.state
        wx, wy = self.world.wind_xy_mm_s
        if abs(wx) < 1e-6 and abs(wy) < 1e-6:
            return []
        cy, sy = math.cos(s.yaw_rad), math.sin(s.yaw_rad)
        # Headwind > 0 when wind blows into the fly's face (-dot(wind, fwd))
        headwind = -(wx * cy + wy * sy)
        # Crosswind from LEFT -> wind vector points toward fly's RIGHT (+y_right = (sy, -cy))
        cross_from_left = wx * sy - wy * cy

        head_hz = min(65.0, max(headwind, 0.0) * 0.45)
        cross_l_hz = min(115.0, max(cross_from_left, 0.0) * 1.35)
        cross_r_hz = min(115.0, max(-cross_from_left, 0.0) * 1.35)
        jo_l_hz = min(140.0, head_hz + cross_l_hz)
        jo_r_hz = min(140.0, head_hz + cross_r_hz)

        stims: list[lif.Stimulus] = []
        if jo_l_hz > 0.5 and self.atlas.wind_jo_l.size:
            stims.append(lif.Stimulus(self.atlas.wind_jo_l, jo_l_hz, 0.0, dt_ms))
        if jo_r_hz > 0.5 and self.atlas.wind_jo_r.size:
            stims.append(lif.Stimulus(self.atlas.wind_jo_r, jo_r_hz, 0.0, dt_ms))
        return stims

    def _object_vpn_stimuli(self, dt_ms: float) -> tuple[list[lif.Stimulus], float]:
        """Encode visible 3D moving objects strictly retinotopically into `LC10/11/12` VPNs."""
        if not self.world.objects:
            return [], float("nan")
        s = self.state
        rate_l, rate_r = 0.0, 0.0
        nearest_dist = float("inf")
        nearest_rel_az = float("nan")

        for obj in self.world.objects:
            ox, oy, oz = obj.position(self.t_s)
            dx, dy, dz = ox - s.x_mm, oy - s.y_mm, oz - s.z_mm
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dist < 1e-3:
                continue
            rel_az = _wrap_angle(math.atan2(dy, dx) - s.yaw_rad)
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_rel_az = rel_az

            abs_az_deg = abs(math.degrees(rel_az))
            if abs_az_deg >= 150.0:
                continue
            r_xy = math.hypot(dx, dy)
            el_rad = math.atan2(dz, max(r_xy, 1e-6))
            if abs(el_rad) > math.radians(75.0):
                continue

            # Retinal angular size, contrast, and relative angular slip across the eye
            ang_diam_deg = math.degrees(2.0 * math.atan2(obj.radius_mm, max(dist, obj.radius_mm)))
            ovx, ovy, _ = obj.velocity(self.t_s)
            rvx, rvy = ovx - s.vx_mm_s, ovy - s.vy_mm_s
            d_az_dt = (dx * rvy - dy * rvx) / max(r_xy * r_xy, 1.0) - s.vyaw_rad_s
            slip_rad_s = abs(d_az_dt)

            contrast = float(np.clip(abs(self.world.wall_luminance - obj.luminance), 0.0, 1.0))
            size_gain = float(np.clip(ang_diam_deg / 15.0, 0.0, 1.5)) * math.exp(
                -0.5 * (max(ang_diam_deg - 22.0, 0.0) / 35.0) ** 2
            )
            motion_gain = 0.45 + 0.55 * min(slip_rad_s / 1.5, 1.5)
            el_gain = max(0.0, math.cos(el_rad))
            fov_w = float(np.clip((150.0 - abs_az_deg) / 25.0, 0.0, 1.0))
            sal = contrast * size_gain * motion_gain * el_gain * fov_w

            # Retinotopic hemifield projection (+rel_az = left eye, -rel_az = right eye)
            az_deg = math.degrees(rel_az)
            w_l = 1.0 / (1.0 + math.exp(-az_deg / 8.0))
            w_r = 1.0 - w_l
            rate_l = max(rate_l, min(120.0, 95.0 * sal * w_l))
            rate_r = max(rate_r, min(120.0, 95.0 * sal * w_r))

        stims: list[lif.Stimulus] = []
        if rate_l > 0.5 and self.atlas.obj_vpn_l.size:
            stims.append(lif.Stimulus(self.atlas.obj_vpn_l, rate_l, 0.0, dt_ms))
        if rate_r > 0.5 and self.atlas.obj_vpn_r.size:
            stims.append(lif.Stimulus(self.atlas.obj_vpn_r, rate_r, 0.0, dt_ms))
        return stims, nearest_rel_az

    def _encode_sensory(
        self,
        dt_ms: float,
        *,
        enable_vision: bool = True,
        extra_stimuli: Sequence[lif.Stimulus] = (),
    ) -> list[lif.Stimulus]:
        """Translate 3D dome physics strictly into real MaleCNS sensory stimuli."""
        s = self.state
        dt_s = dt_ms / 1000.0
        extra: list[lif.Stimulus] = [*extra_stimuli]
        asleep = self.phys is not None and self.phys.state.asleep

        # 1. 100% EM Optic Lobe vision (R1-R8 -> lamina/medulla/lobula -> HS/VS + TuBu)
        if enable_vision and not asleep:
            n_sub = max(2, round(dt_ms / 12.5))
            sub_dt_ms = dt_ms / n_sub
            for sub in range(n_sub):
                ts = self.t_s + sub * (dt_s / n_sub)
                vw = self.world.visual_world(ts, (s.x_mm, s.y_mm, s.z_mm))
                lum = self.ol.eye.render(
                    (s.x_mm, s.y_mm), s.yaw_rad, vw, eye_z_mm=max(1.2, s.z_mm)
                )
                self.ol.step(lum, dt_ms=sub_dt_ms, sub_dt_ms=2.0)
            extra.extend(
                self.ol.to_brain_stimuli(dt_ms, include_hs=True, include_vs=True, include_tubu=True)
            )
            if self.epg_idx.size:
                # Uniform non-directional awake ring tone (zero directional information)
                extra.append(lif.Stimulus(self.epg_idx, 0.0, 0.0, dt_ms, conductance_ns=1.25))

        # 2. Moving 3D object retinotopic input -> real LC10/11/12 VPNs
        if not asleep:
            obj_stims, obj_err = self._object_vpn_stimuli(dt_ms)
            self._last_obj_err = obj_err
            extra.extend(obj_stims)
        else:
            self._last_obj_err = float("nan")

        # 3. 3D apparent wind mechanosensation -> bilateral JO-C/E
        extra.extend(self._wind_jo_stimuli(dt_ms))

        # 4. 3D bilateral olfaction -> DoOR + ephaptic -> MaleCNS ORN_*
        olf_stims, mean_conc = self._olfactory_stimuli(dt_ms)
        self._last_odour_conc = mean_conc
        extra.extend(olf_stims)

        # 5. Landing tarsal taste (LB3b/c/d sugar, LB3a water) & post-ingestive PAM reward
        if not s.airborne and s.z_mm <= 5.0:
            sugar_c, water_c = self.world.sample_reward(s.x_mm, s.y_mm, s.z_mm)
        else:
            sugar_c, water_c = 0.0, 0.0
        self._on_sugar, self._on_water = sugar_c, water_c
        if sugar_c > 0.0 and self.sugar_grn.size:
            extra.append(lif.Stimulus(self.sugar_grn, self.sugar_grn_peak_hz * sugar_c, 0.0, dt_ms))
        if water_c > 0.0 and self.water_grn.size:
            extra.append(lif.Stimulus(self.water_grn, self.water_grn_peak_hz * water_c, 0.0, dt_ms))
        if self._last_ingest_rate > 0.0 and self.pam_reward.size:
            pam_hz = min(45.0, 28.0 * self._last_ingest_rate)
            extra.append(lif.Stimulus(self.pam_reward, pam_hz, 0.0, dt_ms, driven=True))

        # 6. Physical dome wall contact -> unilateral tactile mechanosensors
        if self._wall_contact > 0.0 and not asleep:
            in_x, in_y, _ = self._wall_in_normal
            # Dot inward normal with fly's left vector (-sin(yaw), cos(yaw))
            in_left = -in_x * math.sin(s.yaw_rad) + in_y * math.cos(s.yaw_rad)
            t_hz = 60.0 * self._wall_contact
            if in_left >= 0.0 and self.tac_r.size:
                extra.append(lif.Stimulus(self.tac_r, t_hz, 0.0, dt_ms))
            elif in_left < 0.0 and self.tac_l.size:
                extra.append(lif.Stimulus(self.tac_l, t_hz, 0.0, dt_ms))

        # 7. BodyBridge: OA arousal, proprioception, and 3D efference copy onto HS/VS
        speed_3d = math.sqrt(s.vx_mm_s**2 + s.vy_mm_s**2 + s.vz_mm_s**2)
        locomotor = 1.0 if s.airborne else float(np.clip(speed_3d / 25.0, 0.0, 1.0))
        proprio_hz = 35.0 if s.airborne else min(45.0, 45.0 * (speed_3d / 25.0))
        # Rightward (CW) turn is negative vyaw in CCW math frame -> positive turn_cmd for BodyBridge
        turn_cmd = float(np.clip(-s.vyaw_rad_s / 12.0, -1.0, 1.0))
        pitch_cmd = float(np.clip(s.vpitch_rad_s / 8.0, -1.0, 1.0))
        roll_cmd = float(np.clip(s.vroll_rad_s / 10.0, -1.0, 1.0))

        return self.body.encode(
            dt_ms,
            proprio_hz=proprio_hz,
            tactile_hz=0.0,
            locomotor=locomotor,
            turn_cmd=turn_cmd,
            pitch_cmd=pitch_cmd,
            roll_cmd=roll_cmd,
            efference_copy=self.efference_copy,
            efference_gain_ns=self.efference_gain_ns,
            phys_state=None if self.phys is None else self.phys.state,
            extra=tuple(extra),
        )

    def _decode_epg(
        self, spikes: lif.Spikes, t0_ms: float, t1_ms: float
    ) -> tuple[float, float, np.ndarray]:
        """Decode 16-node MaleCNS EPG ring heading, vector strength R, and normalized profile."""
        prof = np.zeros(16, dtype=np.float32)
        if not self.epg_idx.size or t1_ms <= t0_ms:
            return float("nan"), 0.0, prof
        rates = np.array(
            [
                float(spikes.rate(self.epg_idx[self.epg_ring == b], t0_ms, t1_ms))
                if np.any(self.epg_ring == b)
                else 0.0
                for b in range(16)
            ],
            dtype=np.float64,
        )
        total = float(rates.sum())
        if total <= 1e-9:
            return float("nan"), 0.0, prof
        angles = np.arange(16, dtype=np.float64) * (2.0 * math.pi / 16.0)
        cx = float((rates * np.cos(angles)).sum())
        cy = float((rates * np.sin(angles)).sum())
        mx = float(rates.max())
        if mx > 1e-6:
            prof = (rates / mx).astype(np.float32)
        return math.atan2(cy, cx), math.hypot(cx, cy) / total, prof

    def _decode_and_integrate(
        self, spikes: lif.Spikes, t0_ms: float, t1_ms: float, dt_s: float
    ) -> dict[str, object]:
        """Decode real MaleCNS flight/walk/feed spikes and step 6-DOF aerodynamics + physiology."""
        s = self.state

        def _rate(idx: np.ndarray) -> float:
            return float(spikes.rate(idx, t0_ms, t1_ms)) if idx.size else 0.0

        speed_3d = math.sqrt(s.vx_mm_s**2 + s.vy_mm_s**2 + s.vz_mm_s**2)
        cmd: FlightCommand = self.aero.decode_spikes(
            spikes,
            t0_ms,
            t1_ms,
            speed_mm_s=speed_3d,
            vz_mm_s=s.vz_mm_s,
            z_mm=s.z_mm,
        )

        if not self.tethered:
            wind_xyz = (self.world.wind_xy_mm_s[0], self.world.wind_xy_mm_s[1], 0.0)
            new_state = self.aero.step_6dof(s, cmd, dt_s, wind_xyz_mm_s=wind_xyz, z_floor_mm=0.8)

            # Ground walking when landed: decoded strictly from DNg100/DNa02/leg_mns spikes
            if not new_state.airborne:
                r_dn_l, r_dn_r = _rate(self.steer_dn_l), _rate(self.steer_dn_r)
                r_cx_l, r_cx_r = _rate(self.coxa_l), _rate(self.coxa_r)
                dn_diff = (r_dn_r - r_dn_l) / (r_dn_r + r_dn_l + 8.0)
                cx_diff = (r_cx_r - r_cx_l) / (r_cx_r + r_cx_l + 15.0)
                steer_right = float(np.clip(0.85 * dn_diff + 0.35 * cx_diff, -1.0, 1.0))
                fwd_drive = min(1.0, 0.08 * _rate(self.walk_dns) + 0.25 * _rate(self.leg_mns))
                bwd_drive = min(1.0, 0.05 * _rate(self.backward_dns))
                tgt_spd = (fwd_drive - bwd_drive) * 25.0
                tgt_trn = -steer_right * 6.0
                alpha = 1.0 - math.exp(-dt_s / 0.045)
                self._walk_speed += alpha * (tgt_spd - self._walk_speed)
                self._walk_turn += alpha * (tgt_trn - self._walk_turn)
                nyaw = _wrap_angle(new_state.yaw_rad + self._walk_turn * dt_s)
                nvx = self._walk_speed * math.cos(nyaw)
                nvy = self._walk_speed * math.sin(nyaw)
                new_state = dataclasses.replace(
                    new_state,
                    x_mm=new_state.x_mm + nvx * dt_s,
                    y_mm=new_state.y_mm + nvy * dt_s,
                    vx_mm_s=nvx,
                    vy_mm_s=nvy,
                    yaw_rad=nyaw,
                    vyaw_rad_s=self._walk_turn,
                )
            else:
                self._walk_speed = 0.0
                self._walk_turn = 0.0

            clamped, contact, in_norm = self.world.clamp_state(new_state, z_floor_mm=0.8)
            self.state = clamped
            self._wall_contact = contact
            self._wall_in_normal = in_norm
        else:
            self._wall_contact = 0.0

        # Real neural telemetry readouts
        dlm_hz = _rate(self.atlas.wing_power)
        b2_l_hz = _rate(self.atlas.b2_l)
        b2_r_hz = _rate(self.atlas.b2_r)
        dna10_l_hz = _rate(self.dna10_l)
        dna10_r_hz = _rate(self.dna10_r)
        mn9_hz = _rate(self.body.motors["rostrum"])
        mn4_hz = _rate(self.body.motors["haustellum"])

        # Proboscis ingestion strictly from MN9 / MN4 spikes when landed on sugar/water
        sugar_intake, water_intake = 0.0, 0.0
        feed_hz = 0.85 * mn9_hz + 0.15 * mn4_hz
        if not self.state.airborne and feed_hz >= self.mn9_ingest_thresh_hz:
            rate_intake = min((feed_hz - self.mn9_ingest_thresh_hz) / 80.0, 2.5)
            if self._on_sugar > 0.0:
                sugar_intake = rate_intake * self._on_sugar
                self.sugar_eaten += sugar_intake * dt_s
            if self._on_water > 0.0:
                water_intake = rate_intake * self._on_water
                self.water_drunk += water_intake * dt_s
        self._last_ingest_rate = sugar_intake + water_intake

        # Advance internal physiology & sync with WholeBrainPlasticity
        if self.phys is not None:
            wake_act = 1.0 if self.state.airborne else 0.35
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
            if self._applied_phys is not None and _phys_changed(new_ps, self._applied_phys):
                self.session.c = self.phys.apply(self.base_c, self.p, new_ps)
                self._applied_phys = new_ps

        epg_h, epg_r, epg_ring16 = self._decode_epg(spikes, t0_ms, t1_ms)
        return {
            "dlm_hz": dlm_hz,
            "b2_l_hz": b2_l_hz,
            "b2_r_hz": b2_r_hz,
            "dna10_l_hz": dna10_l_hz,
            "dna10_r_hz": dna10_r_hz,
            "mn9_hz": mn9_hz,
            "epg_heading": epg_h,
            "epg_r": epg_r,
            "epg_ring16": epg_ring16,
        }

    def step(
        self,
        dt_ms: float = 25.0,
        *,
        enable_vision: bool = True,
        extra_stimuli: Sequence[lif.Stimulus] = (),
    ) -> dict[str, object]:
        """Advance the 3D closed-loop flying MaleCNS brain + body + dome by `dt_ms` ms."""
        dt_s = dt_ms / 1000.0
        stims = self._encode_sensory(
            dt_ms, enable_vision=enable_vision, extra_stimuli=extra_stimuli
        )
        t0_ms = self.session.t_ms
        spikes = self.session.run(dt_ms, stims, record=self.record_idx)[0]
        info = self._decode_and_integrate(spikes, t0_ms, t0_ms + dt_ms, dt_s)
        self.t_s += dt_s
        return info

    def run(
        self,
        duration_s: float,
        *,
        dt_ms: float = 25.0,
        enable_vision: bool = True,
        warmup_ol: bool = True,
    ) -> FlightTrace:
        """Run a full 3D closed-loop flight episode and return a populated `FlightTrace`."""
        if enable_vision and warmup_ol:
            self.warmup_optic_lobe()

        n_steps = max(1, round(duration_s * 1000.0 / dt_ms))
        t_arr = np.empty(n_steps, np.float64)
        x_arr = np.empty(n_steps, np.float64)
        y_arr = np.empty(n_steps, np.float64)
        z_arr = np.empty(n_steps, np.float64)
        yaw_arr = np.empty(n_steps, np.float64)
        pitch_arr = np.empty(n_steps, np.float64)
        roll_arr = np.empty(n_steps, np.float64)
        spd_arr = np.empty(n_steps, np.float64)
        vyaw_arr = np.empty(n_steps, np.float64)
        air_arr = np.empty(n_steps, bool)
        wbf_arr = np.empty(n_steps, np.float64)
        ampl_arr = np.empty(n_steps, np.float64)
        ampr_arr = np.empty(n_steps, np.float64)
        b2l_arr = np.empty(n_steps, np.float64)
        b2r_arr = np.empty(n_steps, np.float64)
        dlm_arr = np.empty(n_steps, np.float64)
        d10l_arr = np.empty(n_steps, np.float64)
        d10r_arr = np.empty(n_steps, np.float64)
        epgh_arr = np.empty(n_steps, np.float64)
        epgr_arr = np.empty(n_steps, np.float64)
        ring_arr = np.zeros((n_steps, 16), np.float32)
        mn9_arr = np.empty(n_steps, np.float64)
        od_arr = np.empty(n_steps, np.float64)
        obj_arr = np.empty(n_steps, np.float64)

        for k in range(n_steps):
            info = self.step(dt_ms, enable_vision=enable_vision)
            s = self.state
            t_arr[k] = self.t_s
            x_arr[k] = s.x_mm
            y_arr[k] = s.y_mm
            z_arr[k] = s.z_mm
            yaw_arr[k] = s.yaw_rad
            pitch_arr[k] = s.pitch_rad
            roll_arr[k] = s.roll_rad
            spd_arr[k] = math.sqrt(s.vx_mm_s**2 + s.vy_mm_s**2 + s.vz_mm_s**2)
            vyaw_arr[k] = s.vyaw_rad_s
            air_arr[k] = bool(s.airborne)
            wbf_arr[k] = s.wingbeat_hz
            ampl_arr[k] = s.amp_l
            ampr_arr[k] = s.amp_r
            b2l_arr[k] = float(info["b2_l_hz"])
            b2r_arr[k] = float(info["b2_r_hz"])
            dlm_arr[k] = float(info["dlm_hz"])
            d10l_arr[k] = float(info["dna10_l_hz"])
            d10r_arr[k] = float(info["dna10_r_hz"])
            epgh_arr[k] = float(info["epg_heading"])
            epgr_arr[k] = float(info["epg_r"])
            ring_arr[k] = info["epg_ring16"]
            mn9_arr[k] = float(info["mn9_hz"])
            od_arr[k] = self._last_odour_conc
            obj_arr[k] = self._last_obj_err

        sac = detect_saccades(t_arr, yaw_arr, x_arr, y_arr, z_arr)
        levy = fit_levy_exponent(sac["flight_lengths_mm"])
        metrics = {
            "duration_s": float(duration_s),
            "airborne_frac": float(air_arr.mean()),
            "mean_speed_mm_s": float(spd_arr.mean()),
            "mean_z_mm": float(z_arr.mean()),
            "dlm_mean_hz": float(dlm_arr.mean()),
            "epg_r_mean": float(np.nanmean(epgr_arr)),
            "sugar_eaten": float(self.sugar_eaten),
            "n_saccades": float(sac["n_saccades"]),
            "saccade_rate_hz": float(sac["saccade_rate_hz"]),
            "mean_saccade_deg": float(sac["mean_saccade_deg"]),
            "median_saccade_deg": float(sac["median_saccade_deg"]),
            "mean_saccade_dur_ms": float(sac["mean_duration_ms"]),
            "peak_yaw_deg_s": float(sac["max_peak_yaw_deg_s"]),
            "mean_flight_length_mm": float(sac["mean_flight_length_mm"]),
            "bout_cv": float(sac["bout_cv"]),
            "levy_mu": float(levy["mu"]),
            "levy_llr": float(levy["llr"]),
            "aic_weight_power": float(levy["aic_weight_power"]),
        }

        return FlightTrace(
            t_s=t_arr,
            x=x_arr,
            y=y_arr,
            z=z_arr,
            yaw=yaw_arr,
            pitch=pitch_arr,
            roll=roll_arr,
            speed=spd_arr,
            vyaw=vyaw_arr,
            airborne=air_arr,
            wingbeat_hz=wbf_arr,
            amp_l=ampl_arr,
            amp_r=ampr_arr,
            b2_l_hz=b2l_arr,
            b2_r_hz=b2r_arr,
            dlm_hz=dlm_arr,
            dna10_l_hz=d10l_arr,
            dna10_r_hz=d10r_arr,
            epg_heading=epgh_arr,
            epg_r=epgr_arr,
            mn9_hz=mn9_arr,
            odour_conc=od_arr,
            obj_bearing_err=obj_arr,
            saccade_times=sac["saccade_times_s"],
            saccade_angles_deg=sac["saccade_angles_deg"],
            flight_lengths_mm=sac["flight_lengths_mm"],
            epg_ring16=ring_arr,
            metrics=metrics,
        )


# ---------------------------------------------------------------------------
# 4. Four Benchmark Experiments
# ---------------------------------------------------------------------------


def run_levy_search(
    c_flight: Connectome,
    p: lif.Params,
    ol: EMOpticLobe,
    *,
    duration_s: float = 8.0,
    dt_ms: float = 25.0,
    seed: int = 1,
) -> dict[str, object]:
    """Experiment 1: Reynolds & Frye (2007) clean-air enclosed-dome Lévy free-flight search."""
    world = DomeWorld(
        radius_mm=500.0,
        height_mm=500.0,
        wind_xy_mm_s=(0.0, 0.0),
        sources=(),
        objects=(),
    )
    init_state = _default_flight_state(x_mm=0.0, y_mm=0.0, z_mm=200.0, yaw_rad=0.25, airborne=True)
    fly = FlyingFly(
        c_flight,
        p,
        ol,
        world,
        state=init_state,
        phys_state=PhysiologyState(hunger=0.55),
        plasticity=False,
        physiology=True,
        seed=seed,
    )
    trace = fly.run(duration_s, dt_ms=dt_ms, enable_vision=True)
    m = dict(trace.metrics)
    del fly
    _free_gpu()

    print(
        f"[1. levy]     airborne={100 * m['airborne_frac']:.0f}% | spd={m['mean_speed_mm_s']:.1f} mm/s "
        f"| DLM={m['dlm_mean_hz']:.1f} Hz | EPG_R={m['epg_r_mean']:.2f} | "
        f"saccades={int(m['n_saccades'])} ({m['saccade_rate_hz']:.2f} Hz, "
        f"mean={m['mean_saccade_deg']:.1f} deg, peak={m['peak_yaw_deg_s']:.0f} deg/s) | "
        f"CV={m['bout_cv']:.2f} | mu={m['levy_mu']:.2f} (LLR={m['levy_llr']:+.2f}, "
        f"w_Levy={m['aic_weight_power']:.2f})"
    )
    return {**m, "trace": trace, "world": world}


def run_dome_odour_search(
    c_flight: Connectome,
    p: lif.Params,
    ol: EMOpticLobe,
    *,
    duration_s: float = 8.0,
    dt_ms: float = 25.0,
    seed: int = 1,
) -> dict[str, object]:
    """Experiment 2: Reynolds & Frye (2007) hidden bottom odour source vs odourless control."""
    src_xyz = (-140.0, 0.0, 0.0)
    wind = (80.0, 0.0)
    world_odour = DomeWorld(
        radius_mm=500.0,
        height_mm=500.0,
        wind_xy_mm_s=wind,
        sources=(
            DomeOdourSource(
                odour="ethyl butyrate",
                x_mm=src_xyz[0],
                y_mm=src_xyz[1],
                z_mm=src_xyz[2],
                sigma_xy_mm=120.0,
                sigma_z_mm=160.0,
                peak_conc=1.6,
                reward_kind="sugar",
                reward_radius_mm=45.0,
            ),
            DomeOdourSource(
                odour="acetic acid",
                x_mm=src_xyz[0],
                y_mm=src_xyz[1],
                z_mm=src_xyz[2],
                sigma_xy_mm=120.0,
                sigma_z_mm=160.0,
                peak_conc=1.2,
                reward_kind=None,
                reward_radius_mm=45.0,
            ),
        ),
    )
    world_ctrl = DomeWorld(
        radius_mm=500.0,
        height_mm=500.0,
        wind_xy_mm_s=wind,
        sources=(),
    )
    # Start downwind in the plume corridor, facing crosswind so upwind surge must emerge from brain
    init_state = _default_flight_state(
        x_mm=60.0, y_mm=20.0, z_mm=130.0, yaw_rad=math.radians(115.0), airborne=True
    )
    hungry = PhysiologyState(hunger=0.65, hemolymph_trehalose=0.35, akh=0.50, ilp=0.20)

    def _run_one(world: DomeWorld) -> FlightTrace:
        fly = FlyingFly(
            c_flight,
            p,
            ol,
            world,
            state=init_state,
            phys_state=hungry,
            plasticity=False,
            physiology=True,
            seed=seed,
        )
        tr = fly.run(duration_s, dt_ms=dt_ms, enable_vision=True)
        del fly
        _free_gpu()
        return tr

    tr_od = _run_one(world_odour)
    tr_ct = _run_one(world_ctrl)

    def _source_metrics(tr: FlightTrace) -> dict[str, float]:
        dists = np.sqrt(
            (tr.x - src_xyz[0]) ** 2 + (tr.y - src_xyz[1]) ** 2 + (tr.z - src_xyz[2]) ** 2
        )
        vx = np.gradient(tr.x, tr.t_s) if tr.t_s.size >= 2 else np.zeros_like(tr.x)
        # Upwind direction is -wind = (-1, 0) -> upwind velocity = -vx
        upwind_v = -vx
        in_plume = tr.odour_conc > 0.05
        return {
            "min_dist_mm": float(dists.min()),
            "mean_dist_mm": float(dists.mean()),
            "end_dist_mm": float(dists[-1]),
            "plume_frac": float(in_plume.mean()),
            "upwind_vel_mm_s": float(upwind_v[in_plume].mean())
            if in_plume.any()
            else float(upwind_v.mean()),
            "all_upwind_vel_mm_s": float(upwind_v.mean()),
        }

    mo = _source_metrics(tr_od)
    mc = _source_metrics(tr_ct)
    res: dict[str, object] = {
        "odour_min_dist_mm": mo["min_dist_mm"],
        "odour_mean_dist_mm": mo["mean_dist_mm"],
        "odour_plume_frac": mo["plume_frac"],
        "odour_upwind_vel_mm_s": mo["upwind_vel_mm_s"],
        "odour_sugar_eaten": float(tr_od.metrics["sugar_eaten"]),
        "odour_levy_mu": float(tr_od.metrics["levy_mu"]),
        "ctrl_min_dist_mm": mc["min_dist_mm"],
        "ctrl_mean_dist_mm": mc["mean_dist_mm"],
        "ctrl_upwind_vel_mm_s": mc["all_upwind_vel_mm_s"],
        "min_dist_improvement_mm": mc["min_dist_mm"] - mo["min_dist_mm"],
        "upwind_surge_delta_mm_s": mo["upwind_vel_mm_s"] - mc["all_upwind_vel_mm_s"],
        "trace": tr_od,
        "control_trace": tr_ct,
        "world": world_odour,
    }
    print(
        f"[2. odour]    Odour dome: minDist={mo['min_dist_mm']:.1f} mm, "
        f"plume={100 * mo['plume_frac']:.0f}%, upwindV={mo['upwind_vel_mm_s']:+.1f} mm/s, "
        f"mu={tr_od.metrics['levy_mu']:.2f} | "
        f"Ctrl dome: minDist={mc['min_dist_mm']:.1f} mm, upwindV={mc['all_upwind_vel_mm_s']:+.1f} mm/s "
        f"| dMinDist={res['min_dist_improvement_mm']:+.1f} mm"
    )
    return res


def _train_and_fly_choice(
    c_flight: Connectome,
    p: lif.Params,
    ol: EMOpticLobe,
    *,
    cs_plus: str | None,
    cs_minus: str | None,
    conc_plus: float,
    conc_minus: float,
    test_duration_s: float = 5.0,
    dt_ms: float = 25.0,
    seed: int = 1,
) -> dict[str, object]:
    """Train one fly with strictly appetitive CS+ + sucrose pairing and run 3D dome choice."""
    phys_hungry = PhysiologyState(
        hunger=0.65, hemolymph_trehalose=0.35, hemolymph_fructose=0.0, akh=0.50, ilp=0.20
    )
    landed_state = _default_flight_state(x_mm=0.0, y_mm=0.0, z_mm=0.8, yaw_rad=0.0, airborne=False)
    fly = FlyingFly(
        c_flight,
        p,
        ol,
        DomeWorld(radius_mm=500.0, height_mm=500.0, wind_xy_mm_s=(0.0, 0.0)),
        state=landed_state,
        phys_state=phys_hungry,
        plasticity=True,
        plasticity_cfg=appetitive_plasticity_config(),
        physiology=True,
        efference_copy=True,
        sugar_grn_peak_hz=35.0,
        tethered=True,
        seed=seed,
    )

    if cs_plus is not None and cs_minus is not None:
        # 1. Appetitive CS+ + sucrose pairing (real LB3 -> MN9 -> PAM -> KC->MBON LTD)
        fly.world = DomeWorld(
            radius_mm=500.0,
            height_mm=500.0,
            wind_xy_mm_s=(0.0, 0.0),
            sources=(
                DomeOdourSource(
                    odour=cs_plus,
                    x_mm=0.0,
                    y_mm=0.0,
                    z_mm=0.0,
                    sigma_xy_mm=1e5,
                    sigma_z_mm=1e5,
                    peak_conc=conc_plus,
                    reward_kind="sugar",
                    reward_radius_mm=45.0,
                ),
            ),
        )
        fly.run(1.0, dt_ms=100.0, enable_vision=False, warmup_ol=False)

        # 2. Fresh-air ISI so PAM dopamine trace clears cleanly before CS-
        fly._last_ingest_rate = 0.0
        fly.world = DomeWorld(radius_mm=500.0, height_mm=500.0, wind_xy_mm_s=(0.0, 0.0))
        fly.run(0.7, dt_ms=100.0, enable_vision=False, warmup_ol=False)

        # 3. Unrewarded CS- exposure (ZERO sugar -> ZERO PAM reinforcement)
        fly.world = DomeWorld(
            radius_mm=500.0,
            height_mm=500.0,
            wind_xy_mm_s=(0.0, 0.0),
            sources=(
                DomeOdourSource(
                    odour=cs_minus,
                    x_mm=0.0,
                    y_mm=0.0,
                    z_mm=0.0,
                    sigma_xy_mm=1e5,
                    sigma_z_mm=1e5,
                    peak_conc=conc_minus,
                    reward_kind=None,
                    reward_radius_mm=45.0,
                ),
            ),
        )
        fly.run(1.0, dt_ms=100.0, enable_vision=False, warmup_ol=False)

        # 4. Fresh-air recovery before 3D free-flight dome choice
        fly.world = DomeWorld(radius_mm=500.0, height_mm=500.0, wind_xy_mm_s=(0.0, 0.0))
        fly.run(0.5, dt_ms=100.0, enable_vision=False, warmup_ol=False)
    else:
        fly.session.run(25.0, (), record=fly.record_idx)

    # Measure PAM-compartment KC -> MBON synaptic weight change
    km_w = fly.plast.pool_factors("kc_mbon", 0) if fly.plast is not None else np.ones(0)
    dw = np.abs(km_w - 1.0)
    pam_comp_ids = {MB_COMPARTMENTS.index(nm) for nm in ("g4", "g5", "g3", "b1", "b2", "bp1", "bp2")}
    pam_mask = (
        np.isin(fly.plast.topo.km_comp, list(pam_comp_ids))
        if fly.plast is not None
        else np.zeros(0, bool)
    )
    pam_dw = dw[pam_mask] if pam_mask.size else np.zeros(0)
    max_dw = float(pam_dw.max()) if pam_dw.size else 0.0

    # Counterbalanced 3D free-flight two-plume choice (NO sugar anywhere!)
    snap = fly.session.snapshot()
    pi_a_sides: list[float] = []
    time_a_sides: list[float] = []
    first_trace: FlightTrace | None = None
    first_world: DomeWorld | None = None

    for a_sign in (+1.0, -1.0):
        fly.session.restore(snap)
        fly.tethered = False
        fly._last_ingest_rate = 0.0
        fly.t_s = 0.0
        fly.state = _default_flight_state(x_mm=0.0, y_mm=0.0, z_mm=140.0, yaw_rad=0.0, airborne=True)
        pos_a = (140.0, a_sign * 130.0, 0.0)
        pos_b = (140.0, -a_sign * 130.0, 0.0)
        choice_world = DomeWorld(
            radius_mm=500.0,
            height_mm=500.0,
            wind_xy_mm_s=(-60.0, 0.0),  # blows from both plumes back toward starting fly
            sources=(
                DomeOdourSource(
                    odour=ODOUR_A,
                    x_mm=pos_a[0],
                    y_mm=pos_a[1],
                    z_mm=pos_a[2],
                    sigma_xy_mm=110.0,
                    sigma_z_mm=160.0,
                    peak_conc=2.4 * CONC_A,
                    reward_kind=None,
                ),
                DomeOdourSource(
                    odour=ODOUR_B,
                    x_mm=pos_b[0],
                    y_mm=pos_b[1],
                    z_mm=pos_b[2],
                    sigma_xy_mm=110.0,
                    sigma_z_mm=160.0,
                    peak_conc=2.4 * CONC_B,
                    reward_kind=None,
                ),
            ),
        )
        fly.world = choice_world
        tr = fly.run(test_duration_s, dt_ms=dt_ms, enable_vision=True)
        da = np.sqrt((tr.x - pos_a[0]) ** 2 + (tr.y - pos_a[1]) ** 2 + (tr.z - pos_a[2]) ** 2)
        db = np.sqrt((tr.x - pos_b[0]) ** 2 + (tr.y - pos_b[1]) ** 2 + (tr.z - pos_b[2]) ** 2)
        pi_a_sides.append(float((db.mean() - da.mean()) / max(da.mean() + db.mean(), 1e-6)))
        time_a_sides.append(float((da < db).mean()))
        if first_trace is None:
            first_trace = tr
            first_world = choice_world

    del fly
    _free_gpu()
    return {
        "max_dw": max_dw,
        "pi_a": float(np.mean(pi_a_sides)),
        "frac_near_a": float(np.mean(time_a_sides)),
        "trace": first_trace,
        "world": first_world,
    }


def run_flight_learning(
    c_flight: Connectome,
    p: lif.Params,
    ol: EMOpticLobe,
    *,
    test_duration_s: float = 5.0,
    dt_ms: float = 25.0,
    seed: int = 1,
) -> dict[str, object]:
    """Experiment 3: Strictly appetitive 3D flight associative learning + reciprocal swap."""
    oct_plus = _train_and_fly_choice(
        c_flight,
        p,
        ol,
        cs_plus=ODOUR_A,
        cs_minus=ODOUR_B,
        conc_plus=CONC_A,
        conc_minus=CONC_B,
        test_duration_s=test_duration_s,
        dt_ms=dt_ms,
        seed=seed,
    )
    mch_plus = _train_and_fly_choice(
        c_flight,
        p,
        ol,
        cs_plus=ODOUR_B,
        cs_minus=ODOUR_A,
        conc_plus=CONC_B,
        conc_minus=CONC_A,
        test_duration_s=test_duration_s,
        dt_ms=dt_ms,
        seed=seed,
    )
    naive = _train_and_fly_choice(
        c_flight,
        p,
        ol,
        cs_plus=None,
        cs_minus=None,
        conc_plus=CONC_A,
        conc_minus=CONC_B,
        test_duration_s=test_duration_s,
        dt_ms=dt_ms,
        seed=seed,
    )

    li = 0.5 * (float(oct_plus["pi_a"]) - float(mch_plus["pi_a"]))
    print(
        f"[3. learning] OCT+: max|dw|={oct_plus['max_dw']:.3f}, PI_A={oct_plus['pi_a']:+.3f} "
        f"({100 * oct_plus['frac_near_a']:.0f}% near A) | "
        f"MCH+: max|dw|={mch_plus['max_dw']:.3f}, PI_A={mch_plus['pi_a']:+.3f} "
        f"({100 * mch_plus['frac_near_a']:.0f}% near A) | "
        f"Naive: PI_A={naive['pi_a']:+.3f} | Reciprocal LI={li:+.3f}"
    )
    return {
        "oct_plus_max_dw": float(oct_plus["max_dw"]),
        "oct_plus_pi_a": float(oct_plus["pi_a"]),
        "oct_plus_frac_near_a": float(oct_plus["frac_near_a"]),
        "mch_plus_max_dw": float(mch_plus["max_dw"]),
        "mch_plus_pi_a": float(mch_plus["pi_a"]),
        "mch_plus_frac_near_a": float(mch_plus["frac_near_a"]),
        "naive_pi_a": float(naive["pi_a"]),
        "learning_index": li,
        "trace": oct_plus["trace"],
        "world": oct_plus["world"],
    }


def run_object_following(
    c_flight: Connectome,
    p: lif.Params,
    ol: EMOpticLobe,
    *,
    duration_s: float = 4.0,
    dt_ms: float = 25.0,
    seed: int = 1,
) -> dict[str, object]:
    """Experiment 4: 3D dark moving target visual following (`LC10/11/12 -> DNa10 -> b1/b2`)."""
    target = MovingObject3D(
        radius_mm=28.0,
        orbit_radius_mm=180.0,
        z_mm=160.0,
        omega_rad_s=0.9,
        phase0_rad=0.45,
        luminance=0.02,
        z_amp_mm=25.0,
    )
    world_obj = DomeWorld(
        radius_mm=500.0,
        height_mm=500.0,
        wind_xy_mm_s=(0.0, 0.0),
        objects=(target,),
    )
    world_ctrl = DomeWorld(
        radius_mm=500.0,
        height_mm=500.0,
        wind_xy_mm_s=(0.0, 0.0),
        objects=(),
    )
    init_state = _default_flight_state(x_mm=0.0, y_mm=0.0, z_mm=160.0, yaw_rad=0.0, airborne=True)

    def _run_one(world: DomeWorld) -> FlightTrace:
        fly = FlyingFly(
            c_flight,
            p,
            ol,
            world,
            state=init_state,
            phys_state=PhysiologyState(hunger=0.5),
            plasticity=False,
            physiology=True,
            seed=seed,
        )
        tr = fly.run(duration_s, dt_ms=dt_ms, enable_vision=True)
        del fly
        _free_gpu()
        return tr

    tr_obj = _run_one(world_obj)
    tr_ct = _run_one(world_ctrl)

    def _track_stats(tr: FlightTrace) -> dict[str, float]:
        rel = np.empty_like(tr.t_s)
        for k, ts in enumerate(tr.t_s):
            ox, oy, _ = target.position(float(ts))
            rel[k] = _wrap_angle(math.atan2(oy - tr.y[k], ox - tr.x[k]) - tr.yaw[k])
        abs_deg = np.degrees(np.abs(rel))
        valid = abs_deg > 8.0
        dna10_diff = tr.dna10_l_hz - tr.dna10_r_hz
        # Outside wing drives the turn (b2_R > b2_L turns left toward +rel_az)
        b2_diff = tr.b2_r_hz - tr.b2_l_hz
        dna10_align = float(np.mean(np.sign(rel[valid]) * dna10_diff[valid])) if valid.any() else 0.0
        b2_align = float(np.mean(np.sign(rel[valid]) * b2_diff[valid])) if valid.any() else 0.0
        return {
            "mean_err_deg": float(abs_deg.mean()),
            "front_frac": float((abs_deg <= 45.0).mean()),
            "dna10_align_hz": dna10_align,
            "b2_align_hz": b2_align,
            "dna10_mean_hz": float(0.5 * (tr.dna10_l_hz.mean() + tr.dna10_r_hz.mean())),
        }

    mo = _track_stats(tr_obj)
    mc = _track_stats(tr_ct)
    res: dict[str, object] = {
        "obj_mean_bearing_err_deg": mo["mean_err_deg"],
        "obj_front_frac": mo["front_frac"],
        "obj_dna10_align_hz": mo["dna10_align_hz"],
        "obj_b2_align_hz": mo["b2_align_hz"],
        "obj_dna10_mean_hz": mo["dna10_mean_hz"],
        "ctrl_mean_bearing_err_deg": mc["mean_err_deg"],
        "ctrl_front_frac": mc["front_frac"],
        "ctrl_dna10_align_hz": mc["dna10_align_hz"],
        "ctrl_b2_align_hz": mc["b2_align_hz"],
        "err_reduction_deg": mc["mean_err_deg"] - mo["mean_err_deg"],
        "trace": tr_obj,
        "control_trace": tr_ct,
        "world": world_obj,
    }
    print(
        f"[4. follow]   Object dome: err={mo['mean_err_deg']:.1f} deg "
        f"(front={100 * mo['front_frac']:.0f}%), DNa10_align={mo['dna10_align_hz']:+.1f} Hz, "
        f"b2_align={mo['b2_align_hz']:+.1f} Hz | "
        f"Ctrl dome: err={mc['mean_err_deg']:.1f} deg, DNa10_align={mc['dna10_align_hz']:+.1f} Hz "
        f"| dErr={res['err_reduction_deg']:+.1f} deg"
    )
    return res


# ---------------------------------------------------------------------------
# 5. Interactive Zero-Dependency 3D HTML5 Dome Viewer
# ---------------------------------------------------------------------------


def export_dome_html(trace: FlightTrace, world: DomeWorld, path: str | Path) -> Path:
    """Export a self-contained interactive 3D HTML5 Canvas flight dome replay viewer.

    Zero external JS/CDN dependencies: supports mouse-drag 3D camera orbit, scroll zoom,
    play/pause, speed control, timeline scrubbing, wireframe enclosed dome, volumetric hidden
    odour plume cloud, moving 3D targets, speed-colored 3D flight trajectory with highlighted
    Lévy saccades, animated flapping 3D fly, live EPG compass rose, and live neural telemetry.
    """
    sac_stats = detect_saccades(trace.t_s, trace.yaw, trace.x, trace.y, trace.z)
    levy_stats = fit_levy_exponent(
        trace.flight_lengths_mm if trace.flight_lengths_mm.size else sac_stats["flight_lengths_mm"]
    )
    n_frames = int(trace.t_s.size)
    ring16 = (
        trace.epg_ring16
        if trace.epg_ring16 is not None and trace.epg_ring16.shape == (n_frames, 16)
        else np.zeros((n_frames, 16), dtype=np.float32)
    )

    # Pre-sample moving object 3D coordinates per frame so JS matches Python exactly
    obj_tracks = []
    for obj in world.objects:
        pts = [obj.position(float(ts)) for ts in trace.t_s]
        obj_tracks.append(
            {
                "r": round(float(obj.radius_mm), 1),
                "x": [round(p[0], 1) for p in pts],
                "y": [round(p[1], 1) for p in pts],
                "z": [round(p[2], 1) for p in pts],
            }
        )

    sources_js = [
        {
            "odour": s.odour,
            "x": round(float(s.x_mm), 1),
            "y": round(float(s.y_mm), 1),
            "z": round(float(s.z_mm), 1),
            "sxy": round(float(s.sigma_xy_mm), 1),
            "sz": round(float(s.sigma_z_mm), 1),
            "r": round(float(s.reward_radius_mm), 1),
            "reward": s.reward_kind or "",
        }
        for s in world.sources
    ]

    sac_idx_list = [int(i) for i in sac_stats["saccade_indices"]]
    sac_deg_list = [round(float(a), 1) for a in sac_stats["saccade_angles_deg"]]
    sac_t_list = [round(float(t), 3) for t in sac_stats["saccade_times_s"]]

    payload = {
        "R": round(float(world.radius_mm), 1),
        "H": round(float(world.height_mm), 1),
        "wind": [round(float(world.wind_xy_mm_s[0]), 1), round(float(world.wind_xy_mm_s[1]), 1)],
        "t": [round(float(v), 3) for v in trace.t_s],
        "x": [round(float(v), 1) for v in trace.x],
        "y": [round(float(v), 1) for v in trace.y],
        "z": [round(float(v), 1) for v in trace.z],
        "yaw": [round(float(v), 3) for v in trace.yaw],
        "pitch": [round(float(v), 3) for v in trace.pitch],
        "roll": [round(float(v), 3) for v in trace.roll],
        "spd": [round(float(v), 1) for v in trace.speed],
        "vyaw": [round(float(math.degrees(v)), 1) for v in trace.vyaw],
        "air": [int(bool(v)) for v in trace.airborne],
        "wbf": [round(float(v), 1) for v in trace.wingbeat_hz],
        "ampL": [round(float(v), 2) for v in trace.amp_l],
        "ampR": [round(float(v), 2) for v in trace.amp_r],
        "b2L": [round(float(v), 1) for v in trace.b2_l_hz],
        "b2R": [round(float(v), 1) for v in trace.b2_r_hz],
        "dlm": [round(float(v), 1) for v in trace.dlm_hz],
        "d10L": [round(float(v), 1) for v in trace.dna10_l_hz],
        "d10R": [round(float(v), 1) for v in trace.dna10_r_hz],
        "epgH": [0.0 if not math.isfinite(v) else round(float(v), 3) for v in trace.epg_heading],
        "epgR": [round(float(v), 3) for v in trace.epg_r],
        "ring": [[round(float(v), 2) for v in row] for row in ring16],
        "mn9": [round(float(v), 1) for v in trace.mn9_hz],
        "od": [round(float(v), 3) for v in trace.odour_conc],
        "sacIdx": sac_idx_list,
        "sacDeg": sac_deg_list,
        "sacT": sac_t_list,
        "sources": sources_js,
        "objects": obj_tracks,
    }

    mu_val = levy_stats["mu"]
    mu_txt = f"{mu_val:.2f}" if math.isfinite(mu_val) else "n/a"
    w_levy = levy_stats["aic_weight_power"]
    n_sac = int(sac_stats["n_saccades"])
    mean_sac_deg = float(sac_stats["mean_saccade_deg"])
    peak_yaw = float(sac_stats["max_peak_yaw_deg_s"])
    bout_cv = float(sac_stats["bout_cv"])

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MaleCNS 3D Free-Flight Dome</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;padding:12px;background:var(--background,#0b1120);color:var(--foreground,#e2e8f0);font-family:var(--font-sans,system-ui,-apple-system,sans-serif);font-size:12px;line-height:1.4}}
.wrap{{display:grid;grid-template-columns:minmax(420px,1.5fr) minmax(300px,1fr);gap:12px;max-width:1280px;margin:0 auto}}
@media(max-width:900px){{.wrap{{grid-template-columns:1fr}}}}
.card{{background:var(--card,#111827);border:1px solid var(--border,#1f2937);border-radius:10px;padding:12px 14px}}
.hdr{{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;flex-wrap:wrap}}
h3{{margin:0;font-size:13.5px;font-weight:650;letter-spacing:.01em}}
.pill{{font-family:var(--font-mono,ui-monospace,monospace);font-size:10.5px;padding:2px 8px;border-radius:99px;background:var(--secondary,#1e293b);color:var(--foreground,#e2e8f0);border:1px solid var(--border,#334155)}}
#domeC{{width:100%;height:460px;display:block;border-radius:8px;background:#070d1a;cursor:grab}}
#domeC:active{{cursor:grabbing}}
.ctrl{{display:flex;align-items:center;gap:7px;margin-top:9px;flex-wrap:wrap}}
button{{background:#2563eb;color:#fff;border:0;border-radius:6px;padding:4px 10px;font-size:11.5px;font-weight:600;cursor:pointer}}
button.sec{{background:#1e293b;color:#e2e8f0;border:1px solid #334155}}
button:hover{{filter:brightness(1.12)}}
input[type=range]{{flex:1;min-width:110px;accent-color:#38bdf8}}
.kv{{display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-bottom:10px}}
.stat{{background:#0f172a;border:1px solid #1e293b;border-radius:7px;padding:6px 9px}}
.stat .k{{font-size:9.5px;color:#94a3b8;text-transform:uppercase;letter-spacing:.04em}}
.stat .v{{font-family:ui-monospace,monospace;font-size:13px;font-weight:650;color:#f8fafc}}
.mrow{{display:grid;grid-template-columns:76px 1fr 56px;gap:6px;align-items:center;margin-bottom:5px;font-size:11px}}
.mtrack{{height:8px;background:#1e293b;border-radius:4px;overflow:hidden}}
.mfill{{height:100%;border-radius:4px}}
.mval{{font-family:ui-monospace,monospace;font-size:10.5px;text-align:right;color:#cbd5e1}}
.hint{{font-size:10.5px;color:#94a3b8;margin-top:5px}}
.leg{{display:flex;gap:10px;flex-wrap:wrap;font-size:10.5px;color:#94a3b8;margin-top:6px}}
.sw{{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:3px;vertical-align:middle}}
</style></head><body>
<div class="wrap">
  <div class="card">
    <div class="hdr">
      <h3>MaleCNS 3D Enclosed Flight Dome</h3>
      <span id="modePill" class="pill">AIRBORNE</span>
    </div>
    <canvas id="domeC" width="680" height="460"></canvas>
    <div class="ctrl">
      <button id="playBtn">Pause</button>
      <button id="spdBtn" class="sec">1x</button>
      <button id="orbBtn" class="sec">Orbit: Off</button>
      <button id="rstBtn" class="sec">Reset Cam</button>
      <input id="scrub" type="range" min="0" max="{max(0, n_frames - 1)}" value="0"/>
      <span id="tLbl" class="pill">0.00 s</span>
    </div>
    <div class="hint">Drag to rotate 3D dome &middot; Scroll to zoom &middot; Glowing rings mark detected L&eacute;vy saccades</div>
  </div>
  <div class="card">
    <div class="hdr">
      <h3>Live Neural, Compass &amp; L&eacute;vy Telemetry</h3>
      <span class="pill">R={world.radius_mm:.0f} mm &middot; Wind ({world.wind_xy_mm_s[0]:.0f},{world.wind_xy_mm_s[1]:.0f})</span>
    </div>
    <div class="kv">
      <div class="stat"><div class="k">3D Speed / Alt z</div><div class="v"><span id="vSpd">0</span> mm/s &middot; <span id="vZ">0</span> mm</div></div>
      <div class="stat"><div class="k">Wingbeat / Yaw Rate</div><div class="v"><span id="vWbf">0</span> Hz &middot; <span id="vVy">0</span>&deg;/s</div></div>
      <div class="stat"><div class="k">Saccades ({n_sac})</div><div class="v">{mean_sac_deg:.1f}&deg; &middot; pk {peak_yaw:.0f}&deg;/s</div></div>
      <div class="stat"><div class="k">L&eacute;vy &mu; / AIC w / CV</div><div class="v">{mu_txt} &middot; {w_levy:.2f} &middot; {bout_cv:.2f}</div></div>
    </div>
    <div style="display:flex;align-items:center;gap:12px;margin-bottom:10px">
      <canvas id="epgC" width="96" height="96" style="flex-shrink:0"></canvas>
      <div style="flex:1">
        <div class="mrow"><span>DLMn Pow</span><div class="mtrack"><div id="bDlm" class="mfill" style="background:#38bdf8"></div></div><span id="tDlm" class="mval">0 Hz</span></div>
        <div class="mrow"><span>b2 Left</span><div class="mtrack"><div id="bB2L" class="mfill" style="background:#a78bfa"></div></div><span id="tB2L" class="mval">0 Hz</span></div>
        <div class="mrow"><span>b2 Right</span><div class="mtrack"><div id="bB2R" class="mfill" style="background:#f472b6"></div></div><span id="tB2R" class="mval">0 Hz</span></div>
        <div class="mrow"><span>DNa10 L/R</span><div class="mtrack"><div id="bD10" class="mfill" style="background:#f59e0b"></div></div><span id="tD10" class="mval">0/0</span></div>
        <div class="mrow"><span>Odour</span><div class="mtrack"><div id="bOd" class="mfill" style="background:#22c55e"></div></div><span id="tOd" class="mval">0.00</span></div>
        <div class="mrow"><span>MN9 Feed</span><div class="mtrack"><div id="bMn9" class="mfill" style="background:#10b981"></div></div><span id="tMn9" class="mval">0 Hz</span></div>
      </div>
    </div>
    <canvas id="stripC" width="380" height="106" style="width:100%;height:106px;display:block;border-radius:6px;background:#070d1a"></canvas>
    <div class="leg">
      <span><i class="sw" style="background:#38bdf8"></i>Alt z</span>
      <span><i class="sw" style="background:#f97316"></i>|Yaw rate|</span>
      <span><i class="sw" style="background:#22c55e"></i>Odour</span>
      <span><i class="sw" style="background:#facc15"></i>Saccades</span>
    </div>
  </div>
</div>
<script>
const D = {json.dumps(payload, separators=(",", ":"))};
const domeC = document.getElementById("domeC"), ctx = domeC.getContext("2d");
const epgC = document.getElementById("epgC"), ectx = epgC.getContext("2d");
const stripC = document.getElementById("stripC"), sctx = stripC.getContext("2d");
const scrub = document.getElementById("scrub");
const playBtn = document.getElementById("playBtn");
const spdBtn = document.getElementById("spdBtn");
const orbBtn = document.getElementById("orbBtn");
const rstBtn = document.getElementById("rstBtn");

let idx = 0, playing = true, speedMult = 1, autoOrbit = false, lastTs = 0;
let camAz = -0.68, camEl = 0.42, camDist = D.R * 2.85;
let dragging = false, dragX = 0, dragY = 0;

domeC.addEventListener("mousedown", e => {{ dragging = true; dragX = e.clientX; dragY = e.clientY; }});
window.addEventListener("mouseup", () => {{ dragging = false; }});
window.addEventListener("mousemove", e => {{
  if (!dragging) return;
  camAz -= (e.clientX - dragX) * 0.008;
  camEl = Math.max(0.06, Math.min(1.48, camEl + (e.clientY - dragY) * 0.007));
  dragX = e.clientX; dragY = e.clientY;
  draw(idx);
}});
domeC.addEventListener("wheel", e => {{
  e.preventDefault();
  camDist = Math.max(D.R * 1.15, Math.min(D.R * 6.0, camDist * (1 + Math.sign(e.deltaY) * 0.09)));
  draw(idx);
}}, {{ passive: false }});

function proj(x, y, z) {{
  const W = domeC.width, H = domeC.height;
  const cx = 0, cy = 0, cz = D.H * 0.30;
  const dx = x - cx, dy = y - cy, dz = z - cz;
  const ca = Math.cos(camAz), sa = Math.sin(camAz);
  const ce = Math.cos(camEl), se = Math.sin(camEl);
  // Rotate around Z by -camAz, then tilt by camEl
  const rx = dx * ca - dy * sa;
  const ry = dx * sa + dy * ca;
  const px = rx;
  const py = ry * se + dz * ce;
  const pz = -ry * ce + dz * se + camDist;
  const fov = Math.min(W, H) * 1.28;
  const s = fov / Math.max(pz, 40);
  return [W * 0.5 + px * s, H * 0.54 - py * s, pz, s];
}}

function speedColor(spd) {{
  const u = Math.max(0, Math.min(1, spd / 320));
  const r = Math.round(45 + 210 * Math.pow(u, 1.3));
  const g = Math.round(145 + 95 * Math.sin(u * Math.PI));
  const b = Math.round(248 - 195 * u);
  return `rgb(${{r}},${{g}},${{b}})`;
}}

function drawWireDome() {{
  const R = D.R, H = D.H;
  ctx.lineWidth = 1;
  // Floor concentric rings & crosshairs
  for (const frac of [0.33, 0.66, 1.0]) {{
    ctx.strokeStyle = frac === 1.0 ? "rgba(148,163,184,0.34)" : "rgba(100,116,139,0.16)";
    ctx.beginPath();
    for (let k = 0; k <= 64; k++) {{
      const a = (k / 64) * Math.PI * 2;
      const p = proj(R * frac * Math.cos(a), R * frac * Math.sin(a), 0);
      if (k === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
    }}
    ctx.stroke();
  }}
  // Dome latitude rings
  for (const el of [0.35, 0.72, 1.08]) {{
    const rr = R * Math.cos(el), zz = H * Math.sin(el);
    ctx.strokeStyle = "rgba(100,116,139,0.18)";
    ctx.beginPath();
    for (let k = 0; k <= 48; k++) {{
      const a = (k / 48) * Math.PI * 2;
      const p = proj(rr * Math.cos(a), rr * Math.sin(a), zz);
      if (k === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
    }}
    ctx.stroke();
  }}
  // Meridian arcs
  for (let m = 0; m < 8; m++) {{
    const a = (m / 8) * Math.PI * 2;
    ctx.strokeStyle = m === 0 ? "rgba(250,204,21,0.35)" : "rgba(100,116,139,0.16)";
    ctx.beginPath();
    for (let k = 0; k <= 24; k++) {{
      const el = (k / 24) * (Math.PI * 0.5);
      const p = proj(R * Math.cos(el) * Math.cos(a), R * Math.cos(el) * Math.sin(a), H * Math.sin(el));
      if (k === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
    }}
    ctx.stroke();
  }}
  // Wind vector arrow on dome floor
  const wm = Math.hypot(D.wind[0], D.wind[1]);
  if (wm > 1) {{
    const ux = D.wind[0] / wm, uy = D.wind[1] / wm;
    const p0 = proj(-ux * R * 0.85, -uy * R * 0.85, 8);
    const p1 = proj(-ux * R * 0.52, -uy * R * 0.52, 8);
    ctx.strokeStyle = "rgba(56,189,248,0.65)"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
    ctx.fillStyle = "#38bdf8"; ctx.font = "10px monospace";
    ctx.fillText(`WIND ${{wm.toFixed(0)}} mm/s`, p1[0] + 6, p1[1] - 4);
  }}
}}

function drawPlumes(i) {{
  const tNow = D.t[i] || 0;
  for (let si = 0; si < D.sources.length; si++) {{
    const s = D.sources[si];
    const col = si === 0 ? [34, 197, 94] : [168, 85, 247];
    // Hidden floor source marker
    const sp = proj(s.x, s.y, s.z);
    ctx.strokeStyle = `rgba(${{col[0]}},${{col[1]}},${{col[2]}},0.75)`;
    ctx.fillStyle = `rgba(${{col[0]}},${{col[1]}},${{col[2]}},0.22)`;
    ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.arc(sp[0], sp[1], Math.max(4, s.r * sp[3] * 0.6), 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = `rgb(${{col[0]}},${{col[1]}},${{col[2]}})`;
    ctx.font = "10px monospace"; ctx.fillText(s.odour, sp[0] + 7, sp[1] + 3);

    // Volumetric rising/advected plume wisps
    const wm = Math.hypot(D.wind[0], D.wind[1]);
    const ux = wm > 1 ? D.wind[0] / wm : 0, uy = wm > 1 ? D.wind[1] / wm : 0;
    for (let k = 0; k < 28; k++) {{
      const u = ((k / 28) + tNow * 0.14) % 1.0;
      const drift = u * Math.min(wm * 2.2, 220);
      const sway = Math.sin(k * 2.3 + tNow * 2.1) * s.sxy * 0.35 * u;
      const px = s.x + ux * drift - uy * sway + Math.cos(k * 1.7) * s.sxy * 0.25;
      const py = s.y + uy * drift + ux * sway + Math.sin(k * 1.9) * s.sxy * 0.25;
      const pz = s.z + u * s.sz * 1.45;
      if (px * px + py * py + pz * pz > D.R * D.R * 0.94) continue;
      const pp = proj(px, py, pz);
      const rad = Math.max(3, (18 + 26 * u) * pp[3]);
      ctx.fillStyle = `rgba(${{col[0]}},${{col[1]}},${{col[2]}},${{((1 - u) * 0.11).toFixed(3)}})`;
      ctx.beginPath(); ctx.arc(pp[0], pp[1], rad, 0, Math.PI * 2); ctx.fill();
    }}
  }}
}}

function drawObjects(i) {{
  for (const obj of D.objects) {{
    if (!obj.x.length) continue;
    // Dashed 3D orbit trail
    ctx.strokeStyle = "rgba(248,113,113,0.32)"; ctx.lineWidth = 1.2; ctx.setLineDash([4, 4]);
    ctx.beginPath();
    for (let k = 0; k < obj.x.length; k += 2) {{
      const p = proj(obj.x[k], obj.y[k], obj.z[k]);
      if (k === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
    }}
    ctx.stroke(); ctx.setLineDash([]);
    // Target sphere + drop line
    const p = proj(obj.x[i], obj.y[i], obj.z[i]);
    const pg = proj(obj.x[i], obj.y[i], 0);
    ctx.strokeStyle = "rgba(248,113,113,0.35)"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(pg[0], pg[1]); ctx.stroke();
    const rPx = Math.max(6, obj.r * p[3]);
    ctx.fillStyle = "#111827"; ctx.strokeStyle = "#f87171"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(p[0], p[1], rPx, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  }}
}}

function drawFly(i) {{
  const fx = D.x[i], fy = D.y[i], fz = D.z[i];
  const yaw = D.yaw[i], pit = D.pitch[i];
  const cp = Math.cos(pit), sp = Math.sin(pit), cy = Math.cos(yaw), sy = Math.sin(yaw);
  const fwd = [cy * cp, sy * cp, sp];
  const left = [-sy, cy, 0];
  const pBody = proj(fx, fy, fz);
  const pFloor = proj(fx, fy, 0);
  // Drop line & shadow
  ctx.strokeStyle = "rgba(148,163,184,0.28)"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pBody[0], pBody[1]); ctx.lineTo(pFloor[0], pFloor[1]); ctx.stroke();
  ctx.fillStyle = "rgba(148,163,184,0.28)";
  ctx.beginPath(); ctx.ellipse(pFloor[0], pFloor[1], 5, 2.5, 0, 0, Math.PI * 2); ctx.fill();

  const sc = 18.0;
  const pHead = proj(fx + fwd[0] * sc * 0.75, fy + fwd[1] * sc * 0.75, fz + fwd[2] * sc * 0.75);
  const pTail = proj(fx - fwd[0] * sc * 0.95, fy - fwd[1] * sc * 0.95, fz - fwd[2] * sc * 0.95);
  // Flapping translucent wings
  const flap = D.air[i] ? Math.sin(i * 1.9) : 0;
  const wl = sc * (0.9 + 0.55 * (D.ampL[i] || 1));
  const wr = sc * (0.9 + 0.55 * (D.ampR[i] || 1));
  const pWL = proj(fx + left[0] * wl, fy + left[1] * wl, fz + flap * 9);
  const pWR = proj(fx - left[0] * wr, fy - left[1] * wr, fz + flap * 9);
  ctx.strokeStyle = "rgba(226,232,240,0.65)"; ctx.lineWidth = 3.2;
  ctx.beginPath(); ctx.moveTo(pBody[0], pBody[1]); ctx.lineTo(pWL[0], pWL[1]); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(pBody[0], pBody[1]); ctx.lineTo(pWR[0], pWR[1]); ctx.stroke();
  // Thorax + abdomen + red head
  ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 4.2; ctx.lineCap = "round";
  ctx.beginPath(); ctx.moveTo(pTail[0], pTail[1]); ctx.lineTo(pHead[0], pHead[1]); ctx.stroke();
  ctx.fillStyle = "#ef4444";
  ctx.beginPath(); ctx.arc(pHead[0], pHead[1], 3.3, 0, Math.PI * 2); ctx.fill();
}}

function drawEpg(i) {{
  ectx.clearRect(0, 0, 96, 96);
  const cx = 48, cy = 48, rr = 34;
  for (let b = 0; b < 16; b++) {{
    const ang = b * Math.PI / 8 - Math.PI / 2;
    const act = (D.ring[i] && D.ring[i][b]) || 0;
    ectx.fillStyle = `rgba(56,189,248,${{(0.16 + 0.84 * act).toFixed(2)}})`;
    ectx.beginPath(); ectx.arc(cx + Math.cos(ang) * rr, cy + Math.sin(ang) * rr, 3.0 + 2.4 * act, 0, Math.PI * 2); ectx.fill();
  }}
  // True yaw indicator (cyan) + EPG bump vector (gold)
  ectx.strokeStyle = "rgba(56,189,248,0.65)"; ectx.lineWidth = 1.5;
  ectx.beginPath(); ectx.moveTo(cx, cy);
  ectx.lineTo(cx + Math.cos(D.yaw[i] - Math.PI / 2) * 25, cy + Math.sin(D.yaw[i] - Math.PI / 2) * 25); ectx.stroke();
  ectx.strokeStyle = "#facc15"; ectx.lineWidth = 2.2;
  ectx.beginPath(); ectx.moveTo(cx, cy);
  ectx.lineTo(cx + Math.cos(D.epgH[i] - Math.PI / 2) * 26 * D.epgR[i], cy + Math.sin(D.epgH[i] - Math.PI / 2) * 26 * D.epgR[i]); ectx.stroke();
  ectx.fillStyle = "#94a3b8"; ectx.font = "9px monospace"; ectx.textAlign = "center";
  ectx.fillText(`EPG R=${{D.epgR[i].toFixed(2)}}`, cx, cy + 4);
}}

function drawStrip(i) {{
  const W = stripC.width, H = stripC.height, N = Math.max(D.t.length, 1);
  sctx.clearRect(0, 0, W, H);
  // Saccade highlight ticks
  sctx.fillStyle = "rgba(250,204,21,0.22)";
  for (const si of D.sacIdx) {{
    const sx = (si / Math.max(N - 1, 1)) * W;
    sctx.fillRect(sx - 2, 0, 4, H);
  }}
  const plot = (arr, col, vmax, absVal) => {{
    sctx.strokeStyle = col; sctx.lineWidth = 1.5; sctx.beginPath();
    for (let k = 0; k < N; k++) {{
      const v = absVal ? Math.abs(arr[k]) : arr[k];
      const x = (k / Math.max(N - 1, 1)) * W;
      const y = H - 6 - Math.min(1, v / vmax) * (H - 14);
      if (k === 0) sctx.moveTo(x, y); else sctx.lineTo(x, y);
    }}
    sctx.stroke();
  }};
  plot(D.z, "#38bdf8", D.H, false);
  plot(D.vyaw, "#f97316", 900, true);
  plot(D.od, "#22c55e", 1.8, false);
  const px = (i / Math.max(N - 1, 1)) * W;
  sctx.strokeStyle = "#f8fafc"; sctx.lineWidth = 1.5;
  sctx.beginPath(); sctx.moveTo(px, 0); sctx.lineTo(px, H); sctx.stroke();
}}

function draw(i) {{
  if (!D.t.length) return;
  ctx.clearRect(0, 0, domeC.width, domeC.height);
  drawWireDome();
  drawPlumes(i);
  drawObjects(i);

  // Ground shadow trajectory
  ctx.strokeStyle = "rgba(148,163,184,0.16)"; ctx.lineWidth = 1.1; ctx.beginPath();
  for (let k = 0; k <= i; k++) {{
    const p = proj(D.x[k], D.y[k], 0);
    if (k === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
  }}
  ctx.stroke();

  // 3D speed-colored flight path
  for (let k = 1; k <= i; k++) {{
    const p0 = proj(D.x[k - 1], D.y[k - 1], D.z[k - 1]);
    const p1 = proj(D.x[k], D.y[k], D.z[k]);
    ctx.strokeStyle = speedColor(D.spd[k]);
    ctx.lineWidth = 2.2;
    ctx.globalAlpha = 0.28 + 0.72 * (k / Math.max(i, 1));
    ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
  }}
  ctx.globalAlpha = 1.0;

  // Highlight detected Lévy saccades along the path
  for (let s = 0; s < D.sacIdx.length; s++) {{
    const si = D.sacIdx[s];
    if (si > i) break;
    const p = proj(D.x[si], D.y[si], D.z[si]);
    ctx.strokeStyle = "#facc15"; ctx.lineWidth = 2.0;
    ctx.beginPath(); ctx.arc(p[0], p[1], 6.5, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = "#fde047"; ctx.font = "9.5px monospace";
    ctx.fillText(`${{D.sacDeg[s].toFixed(0)}}\u00b0`, p[0] + 8, p[1] - 4);
  }}

  drawFly(i);
  drawEpg(i);
  drawStrip(i);

  // Telemetry HUD
  const pill = document.getElementById("modePill");
  pill.textContent = D.air[i] ? "AIRBORNE" : "LANDED";
  pill.style.borderColor = D.air[i] ? "#38bdf8" : "#22c55e";
  document.getElementById("tLbl").textContent = `${{D.t[i].toFixed(2)}} s`;
  document.getElementById("vSpd").textContent = D.spd[i].toFixed(0);
  document.getElementById("vZ").textContent = D.z[i].toFixed(0);
  document.getElementById("vWbf").textContent = D.wbf[i].toFixed(0);
  document.getElementById("vVy").textContent = D.vyaw[i].toFixed(0);
  const setB = (b, t, v, vm, txt) => {{
    document.getElementById(b).style.width = `${{Math.min(100, Math.max(0, (v / vm) * 100)).toFixed(1)}}%`;
    document.getElementById(t).textContent = txt;
  }};
  setB("bDlm", "tDlm", D.dlm[i], 60, `${{D.dlm[i].toFixed(0)}} Hz`);
  setB("bB2L", "tB2L", D.b2L[i], 80, `${{D.b2L[i].toFixed(0)}} Hz`);
  setB("bB2R", "tB2R", D.b2R[i], 80, `${{D.b2R[i].toFixed(0)}} Hz`);
  setB("bD10", "tD10", Math.max(D.d10L[i], D.d10R[i]), 80, `${{D.d10L[i].toFixed(0)}}/${{D.d10R[i].toFixed(0)}}`);
  setB("bOd", "tOd", D.od[i], 1.8, D.od[i].toFixed(2));
  setB("bMn9", "tMn9", D.mn9[i], 180, `${{D.mn9[i].toFixed(0)}} Hz`);
  scrub.value = i;
}}

playBtn.onclick = () => {{ playing = !playing; playBtn.textContent = playing ? "Pause" : "Play"; }};
spdBtn.onclick = () => {{
  const s = [0.25, 0.5, 1, 2, 4];
  speedMult = s[(s.indexOf(speedMult) + 1) % s.length];
  spdBtn.textContent = `${{speedMult}}x`;
}};
orbBtn.onclick = () => {{ autoOrbit = !autoOrbit; orbBtn.textContent = `Orbit: ${{autoOrbit ? "On" : "Off"}}`; }};
rstBtn.onclick = () => {{ camAz = -0.68; camEl = 0.42; camDist = D.R * 2.85; draw(idx); }};
scrub.oninput = () => {{ idx = parseInt(scrub.value, 10); draw(idx); }};

function tick(ts) {{
  if (autoOrbit && !dragging) camAz += 0.004;
  if (playing && D.t.length > 0 && ts - lastTs >= 40 / speedMult) {{
    idx = (idx + 1) % D.t.length;
    draw(idx);
    lastTs = ts;
  }} else if (autoOrbit && !dragging) {{
    draw(idx);
  }}
  requestAnimationFrame(tick);
}}
draw(idx);
requestAnimationFrame(tick);
</script></body></html>"""

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--exp",
        default="all",
        choices=("all", *EXPERIMENTS),
        help="3D flight dome benchmark to run (default: all)",
    )
    ap.add_argument("--duration", type=float, default=None, help="Override episode duration (s)")
    ap.add_argument("--dt-ms", type=float, default=25.0, help="Closed-loop step size (ms)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--out-html",
        type=str,
        default=None,
        help="Optional output path for interactive 3D HTML5 dome viewer",
    )
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    c_raw = connectome.load()
    c_flight, p, _ = unified.load_unified_brain(
        with_vnc=True,
        with_flight=True,
        with_transcriptomics=True,
        with_compartments=True,
        spontaneous_walking=True,
        flight_mode=True,
    )
    ol = EMOpticLobe.of(c_raw, p)
    print(
        f"MaleCNS 3D Flight Dome: {c_flight.n:,} brain+VNC nodes, {ol.ol.n:,} EM OL cells, "
        f"GPU={parallel.on_gpu()}, ready in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    to_run = EXPERIMENTS if args.exp == "all" else (args.exp,)
    last_trace: FlightTrace | None = None
    last_world: DomeWorld | None = None

    for name in to_run:
        t_exp = time.perf_counter()
        if name == "levy":
            dur = 8.0 if args.duration is None else args.duration
            res = run_levy_search(c_flight, p, ol, duration_s=dur, dt_ms=args.dt_ms, seed=args.seed)
        elif name == "odour":
            dur = 8.0 if args.duration is None else args.duration
            res = run_dome_odour_search(
                c_flight, p, ol, duration_s=dur, dt_ms=args.dt_ms, seed=args.seed
            )
        elif name == "learning":
            dur = 5.0 if args.duration is None else args.duration
            res = run_flight_learning(
                c_flight, p, ol, test_duration_s=dur, dt_ms=args.dt_ms, seed=args.seed
            )
        else:
            dur = 4.0 if args.duration is None else args.duration
            res = run_object_following(
                c_flight, p, ol, duration_s=dur, dt_ms=args.dt_ms, seed=args.seed
            )
        print(f"  ({name} finished in {time.perf_counter() - t_exp:.1f}s)", flush=True)
        if isinstance(res.get("trace"), FlightTrace) and isinstance(res.get("world"), DomeWorld):
            last_trace = res["trace"]
            last_world = res["world"]

    if args.out_html and last_trace is not None and last_world is not None:
        out_p = export_dome_html(last_trace, last_world, args.out_html)
        print(f"[3D Dome HTML] wrote {out_p}")

    print(f"Total elapsed: {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
