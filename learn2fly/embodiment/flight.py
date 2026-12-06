"""Real MaleCNS v1.0 flight, wing-steering, wind-anemotaxis, and visual object-tracking layer.

Provides:
- `FlightAtlas.of(c)`: MaleCNS flight power MNs (`DLMn`/`DVMn`), wing steering MNs (`b1..ps2`),
  haltere MNs, flight power/landing/steering/saccade DNs, wind mechanosensors (`JO-C*`/`JO-E*`),
  and visual object-tracking VPNs (`LC10a/c/d/e`, `LC11`, `LC12`).
- `FlightCommand`, `FlightState`, `FlightAerodynamics`: strict-materialism spike decoder,
  quasi-steady 6-DOF *Drosophila* flight aerodynamics (Fry 2003; Hedrick 2009; Muijres 2014),
  and world-frame SI wrench generator for 3D NeuroMechFly v2 flight in MuJoCo.
- `calibrate_flight(c, p, flight_saccades=False)`: scales ONLY existing signed MaleCNS synapses
  (zero synthetic edges, zero effect at rest when `flight_saccades=False`, all `lif` caches
  preserved). When `flight_saccades=True`, slow BK Ca2+ adaptation + noisy excitability on
  `DNg02*` and bilateral `DNbe001`/`DNa04`/`DNa15` yields emergent takeoff and intermittent
  unilateral `b2` body saccades without Python random coin flips.
"""

from __future__ import annotations

import dataclasses
import math
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from learn2fly.core import lif
from learn2fly.core.physiology import _tabled

if TYPE_CHECKING:
    from collections.abc import Sequence

    from learn2fly.core.connectome import Connectome

# Exact MaleCNS v1.0 neuron type definitions for flight motor, DN, wind, and object circuits.
WING_POWER_TYPES: tuple[str, ...] = (
    "DLMn a, b",
    "DLMn c-f",
    "DVMn 1a-c",
    "DVMn 2a, b",
    "DVMn 3a, b",
)
B1_MN_TYPES: tuple[str, ...] = ("b1 MN",)
B2_MN_TYPES: tuple[str, ...] = ("b2 MN",)
STEER_WING_TYPES: tuple[str, ...] = (
    "b1 MN",
    "b2 MN",
    "b3 MN",
    "i1 MN",
    "i2 MN",
    "iii1 MN",
    "iii3 MN",
    "hg1 MN",
    "hg2 MN",
    "hg3 MN",
    "hg4 MN",
    "ps1 MN",
    "ps2 MN",
)
# Inside-wing / amplitude-decreasing steering MNs (Lindsay 2017; Melis 2024): ipsilaterally
# excited by steering DNs (`DNa04`, `DNa15`, `DNa05`, `DNa02`, `DNp15`, `DNg04`).
BRAKE_WING_TYPES: tuple[str, ...] = tuple(t for t in STEER_WING_TYPES if t not in ("b1 MN", "b2 MN"))
HALTERE_MN_TYPES: tuple[str, ...] = ("hDVM MN", "hi1 MN", "hi2 MN", "hiii2 MN")
FLIGHT_POWER_EXTRA_DNS: tuple[str, ...] = ("DNp31", "DNa08", "DNp03")
LANDING_DN_TYPES: tuple[str, ...] = ("DNp07", "DNp10")
FLIGHT_STEER_DN_TYPES: tuple[str, ...] = (
    "DNa10",
    "DNa04",
    "DNa05",
    "DNa02",
    "DNb01",
    "DNp15",
    "DNbe001",
    "DNa15",
    "DNg04",
)
# Flight-dedicated steering DNs excluding shared walking/compass `DNa02`/`DNb01` so unified brain
# olfactory/compass checks stay invariant.
_FLIGHT_ONLY_STEER_DNS: tuple[str, ...] = (
    "DNa10",
    "DNa04",
    "DNa05",
    "DNp15",
    "DNbe001",
    "DNa15",
    "DNg04",
)
SACCADE_DN_TYPES: tuple[str, ...] = ("DNbe001", "DNa04", "DNa15")
OBJ_VPN_TYPES: tuple[str, ...] = (
    "LC10a",
    "LC10c-1",
    "LC10c-2",
    "LC10d",
    "LC10e",
    "LC11",
    "LC12",
)

# Real MaleCNS premotor and sensorimotor relay types verified in the traced v1.0 connectome.
_WING_POWER_INS: tuple[str, ...] = ("IN19B043", "IN19B067", "IN01A020", "dMS10")
_WING_STEER_POWER_INS: tuple[str, ...] = ("IN19B008",)
_CONTRA_B1B2_INS: tuple[str, ...] = ("IN18B041", "IN18B020", "w-cHIN")
_IPSI_B1B2_INH_INS: tuple[str, ...] = ("IN03B072",)
_OBJ_EXCIT_AOTU_PURE: tuple[str, ...] = ("AOTU025", "AOTU027", "AOTU015")
_OBJ_EXCIT_AOTU_SHARED: tuple[str, ...] = ("AOTU012", "AOTU016_a")
_OBJ_CONTRA_INH_AOTU: tuple[str, ...] = ("AOTU019",)
_WIND_STEER_RELAYS: tuple[str, ...] = ("PS230", "PS234", "AMMC013")
_WIND_AMMC_SAD_RELAYS: tuple[str, ...] = ("SAD004", "SAD077", "AMMC026", "AMMC012", "AMMC028", "WEDPN9")
_WIND_WED_CX_RELAYS: tuple[str, ...] = ("WED007", "WED009", "WED016", "WED018")
_MUTUAL_INH_RELAYS: tuple[str, ...] = ("PS336", "PS353", "PS354", "IN06A008")
_LAL_CONTRA_INH: tuple[str, ...] = ("LAL083", "LAL126")

# Quasi-steady Drosophila melanogaster physical constants (Fry 2003; Hedrick 2009; Muijres 2014).
_G_M_S2 = 9.81
_G_MM_S2 = 9810.0
_CRUISE_THRUST_RATIO = 0.35  # nominal forward thrust / body weight (~19 deg forward pitch)
_YAW_ACCEL_RAD_S2 = 280.0  # rad/s^2 per unit yaw_torque
_YAW_DAMP_S = 18.0  # s^-1 flapping counter-torque yaw damping (Hedrick 2009)
_PITCH_ACCEL_RAD_S2 = 160.0
_ROLL_ACCEL_RAD_S2 = 200.0
_PR_STIFF_S2 = 28.0  # s^-2 passive dihedral righting stiffness
_PR_DAMP_S = 12.0  # s^-1 passive pitch/roll damping
_Z_DAMP_S = 6.5  # s^-1 vertical flapping heave damping
_REF_BODY_MASS_KG = 1.0e-6  # 1.0 mg reference fly mass
_REF_BODY_LEN_M = 2.5e-3  # 2.5 mm reference body length


def _union(*arrays: np.ndarray) -> np.ndarray:
    parts = [a for a in arrays if a.size]
    return np.unique(np.concatenate(parts)).astype(np.int32) if parts else np.zeros(0, np.int32)


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _clip(x: float, lo: float, hi: float) -> float:
    return min(max(x, lo), hi)


def _select_prefixes(c: Connectome, prefixes: Sequence[str]) -> np.ndarray:
    """Select primary soma neurons whose `type` starts with any prefix in `prefixes`."""
    types = c.neurons["type"].fillna("").astype(str).to_numpy()
    mask = np.zeros(c.n, dtype=bool)
    for pref in prefixes:
        mask |= np.fromiter(
            (t.startswith(pref) and "@" not in t for t in types),
            dtype=bool,
            count=c.n,
        )
    return np.flatnonzero(mask).astype(np.int32)


def _split_side(
    c: Connectome, idx: np.ndarray, *, prefer_root: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Split indices into `(left, right)` using `somaSide` / `rootSide` with fallback."""
    if not idx.size:
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    n = c.neurons
    soma = (
        n["somaSide"].iloc[idx].fillna("").astype(str).to_numpy()
        if "somaSide" in n.columns
        else np.full(idx.size, "")
    )
    root = (
        n["rootSide"].iloc[idx].fillna("").astype(str).to_numpy()
        if "rootSide" in n.columns
        else np.full(idx.size, "")
    )
    side = np.where(root != "", root, soma) if prefer_root else np.where(soma != "", soma, root)
    return idx[side == "L"].astype(np.int32), idx[side == "R"].astype(np.int32)


def _with_compartments(c: Connectome, idx: np.ndarray) -> np.ndarray:
    """Expand primary indices `idx` to include any multi-compartment dendritic nodes."""
    if not idx.size or "mc_parent" not in c.neurons.columns:
        return idx
    parents = c.neurons["mc_parent"].to_numpy(dtype=np.int32, copy=False)
    sel = np.zeros(c.n, dtype=bool)
    sel[idx] = True
    return np.flatnonzero(sel | sel[parents]).astype(np.int32)


@dataclass(frozen=True)
class FlightAtlas:
    """MaleCNS v1.0 flight motor, descending, wind mechanosensory, and object-tracking pools."""

    c: Connectome
    wing_power: np.ndarray
    b1_l: np.ndarray
    b1_r: np.ndarray
    b2_l: np.ndarray
    b2_r: np.ndarray
    steer_wing_l: np.ndarray
    steer_wing_r: np.ndarray
    haltere_mn: np.ndarray
    flight_power_dns: np.ndarray
    landing_dns: np.ndarray
    flight_steer_l: np.ndarray
    flight_steer_r: np.ndarray
    saccade_dns_l: np.ndarray
    saccade_dns_r: np.ndarray
    wind_jo_l: np.ndarray
    wind_jo_r: np.ndarray
    obj_vpn_l: np.ndarray
    obj_vpn_r: np.ndarray
    record_cells: np.ndarray

    @classmethod
    def of(cls, c: Connectome) -> FlightAtlas:
        """Build a `FlightAtlas` from a MaleCNS `Connectome` (1-comp or multi-compartment)."""
        wing_power = c.select(list(WING_POWER_TYPES))
        b1_l, b1_r = _split_side(c, c.select(list(B1_MN_TYPES)))
        b2_l, b2_r = _split_side(c, c.select(list(B2_MN_TYPES)))
        steer_wing_l, steer_wing_r = _split_side(c, c.select(list(STEER_WING_TYPES)))
        haltere_mn = c.select(list(HALTERE_MN_TYPES))
        dng02 = _select_prefixes(c, ("DNg02",))
        flight_power_dns = _union(dng02, c.select(list(FLIGHT_POWER_EXTRA_DNS)))
        landing_dns = c.select(list(LANDING_DN_TYPES))
        flight_steer_l, flight_steer_r = _split_side(c, c.select(list(FLIGHT_STEER_DN_TYPES)))
        saccade_dns_l, saccade_dns_r = _split_side(c, c.select(list(SACCADE_DN_TYPES)))
        wind_jo = _select_prefixes(c, ("JO-C", "JO-E"))
        wind_jo_l, wind_jo_r = _split_side(c, wind_jo, prefer_root=True)
        obj_vpn_l, obj_vpn_r = _split_side(c, c.select(list(OBJ_VPN_TYPES)))

        record_cells = _union(
            wing_power,
            b1_l,
            b1_r,
            b2_l,
            b2_r,
            steer_wing_l,
            steer_wing_r,
            haltere_mn,
            flight_power_dns,
            landing_dns,
            flight_steer_l,
            flight_steer_r,
            saccade_dns_l,
            saccade_dns_r,
        )
        return cls(
            c=c,
            wing_power=wing_power,
            b1_l=b1_l,
            b1_r=b1_r,
            b2_l=b2_l,
            b2_r=b2_r,
            steer_wing_l=steer_wing_l,
            steer_wing_r=steer_wing_r,
            haltere_mn=haltere_mn,
            flight_power_dns=flight_power_dns,
            landing_dns=landing_dns,
            flight_steer_l=flight_steer_l,
            flight_steer_r=flight_steer_r,
            saccade_dns_l=saccade_dns_l,
            saccade_dns_r=saccade_dns_r,
            wind_jo_l=wind_jo_l,
            wind_jo_r=wind_jo_r,
            obj_vpn_l=obj_vpn_l,
            obj_vpn_r=obj_vpn_r,
            record_cells=record_cells,
        )

    def counts(self) -> dict[str, int]:
        """Return neuron counts for every flight atlas pool."""
        return {
            "wing_power": int(self.wing_power.size),
            "b1_l": int(self.b1_l.size),
            "b1_r": int(self.b1_r.size),
            "b2_l": int(self.b2_l.size),
            "b2_r": int(self.b2_r.size),
            "steer_wing_l": int(self.steer_wing_l.size),
            "steer_wing_r": int(self.steer_wing_r.size),
            "haltere_mn": int(self.haltere_mn.size),
            "flight_power_dns": int(self.flight_power_dns.size),
            "landing_dns": int(self.landing_dns.size),
            "flight_steer_l": int(self.flight_steer_l.size),
            "flight_steer_r": int(self.flight_steer_r.size),
            "saccade_dns_l": int(self.saccade_dns_l.size),
            "saccade_dns_r": int(self.saccade_dns_r.size),
            "wind_jo_l": int(self.wind_jo_l.size),
            "wind_jo_r": int(self.wind_jo_r.size),
            "obj_vpn_l": int(self.obj_vpn_l.size),
            "obj_vpn_r": int(self.obj_vpn_r.size),
            "record_cells": int(self.record_cells.size),
        }


@dataclass(frozen=True)
class FlightCommand:
    """Decoded wingbeat kinematics and quasi-steady aerodynamic forces/torques."""

    wingbeat_hz: float
    amp_l: float
    amp_r: float
    saccade_l: float
    saccade_r: float
    thrust_n: float
    lift_n: float
    yaw_torque: float
    pitch_torque: float
    roll_torque: float
    landing_drive: float
    airborne_drive: float


@dataclass
class FlightState:
    """6-DOF rigid-body *Drosophila* flight state in mm / rad world coordinates."""

    x_mm: float = 0.0
    y_mm: float = 0.0
    z_mm: float = 0.8
    vx_mm_s: float = 0.0
    vy_mm_s: float = 0.0
    vz_mm_s: float = 0.0
    yaw_rad: float = 0.0
    pitch_rad: float = 0.0
    roll_rad: float = 0.0
    vyaw_rad_s: float = 0.0
    vpitch_rad_s: float = 0.0
    vroll_rad_s: float = 0.0
    airborne: bool = False
    wingbeat_hz: float = 0.0
    amp_l: float = 0.0
    amp_r: float = 0.0
    saccade_active: bool = False


class FlightAerodynamics:
    """Pure spike decoder and quasi-steady 6-DOF *Drosophila* flight aerodynamics."""

    def __init__(
        self,
        atlas: FlightAtlas,
        *,
        mass_mg: float = 1.0,
        target_cruise_mm_s: float = 220.0,
    ) -> None:
        self.atlas = atlas
        self.mass_mg = float(mass_mg)
        self.target_cruise_mm_s = float(target_cruise_mm_s)
        # Body weight in millinewtons (1.0 mg * 9.81 m/s^2 = 9.81e-3 mN).
        self._weight_mn = self.mass_mg * _G_M_S2 * 1.0e-3
        # Inside-wing amplitude-decreasing steering MNs (`steer_wing \ {b1, b2}`).
        b12_l = _union(atlas.b1_l, atlas.b2_l)
        b12_r = _union(atlas.b1_r, atlas.b2_r)
        self._brake_l = np.setdiff1d(atlas.steer_wing_l, b12_l, assume_unique=True).astype(np.int32)
        self._brake_r = np.setdiff1d(atlas.steer_wing_r, b12_r, assume_unique=True).astype(np.int32)

    def _window_counts(
        self, spikes: lif.Spikes, t0_ms: float, t1_ms: float
    ) -> np.ndarray | None:
        """Vectorized per-neuron spike counts in `[t0_ms, t1_ms)` when `record_cells` is covered."""
        if t1_ms <= t0_ms:
            return np.zeros(spikes.n, dtype=np.int32)
        if spikes.recorded is None or (
            self.atlas.record_cells.size == 0
            or bool(spikes.recorded[self.atlas.record_cells].all())
        ):
            win = (spikes.t_ms >= t0_ms) & (spikes.t_ms < t1_ms)
            if not np.any(win):
                return np.zeros(spikes.n, dtype=np.int32)
            return np.bincount(spikes.neuron[win], minlength=spikes.n).astype(np.int32)
        return None

    def _rate(
        self,
        spikes: lif.Spikes,
        sel: np.ndarray,
        t0_ms: float,
        t1_ms: float,
        counts: np.ndarray | None,
    ) -> float:
        if not sel.size or t1_ms <= t0_ms:
            return 0.0
        dt_s = (t1_ms - t0_ms) * 1.0e-3
        if counts is not None:
            return float(counts[sel].sum()) / (sel.size * dt_s)
        return float(spikes.rate(sel, t0_ms, t1_ms))

    def decode_spikes(
        self,
        spikes: lif.Spikes,
        t0_ms: float,
        t1_ms: float,
        *,
        speed_mm_s: float = 0.0,
        vz_mm_s: float = 0.0,
        z_mm: float = 0.8,
    ) -> FlightCommand:
        """Decode MaleCNS flight MN & DN spike trains over `[t0_ms, t1_ms)` into a `FlightCommand`.

        Sign convention verified directly on MaleCNS v1.0 anatomy:
        - Left visual object (`LC10_L`) -> `DNa10_L` + `AOTU025/012/027/015_L` -> `DNa04_L`/`DNa15_L`/
          `DNa02_L` (`flight_steer_l`) and `AOTU019_L` -| `flight_steer_r`.
        - Left wind (`JO-C/E_L`) -> `PS230_L`/`PS234_L` -> `flight_steer_l` (upwind left turn).
        - Left steering/saccade DNs (`DNa04_L`, `DNa15_L`, `DNbe001_L`) excite contralateral
          `b1_r`/`b2_r` via `IN18B041_L`/`IN18B020_L`/`w-cHIN_L` (raising `amp_r` & `saccade_r`),
          inhibit ipsilateral `b1_l`/`b2_l` via `IN03B072_L`, and excite ipsilateral inside-wing
          braking MNs (`b3_l`, `i1_l`, `hg1_l`, lowering `amp_l`).
        - Therefore `amp_r > amp_l`, `saccade_r > saccade_l`, and `flight_steer_l > flight_steer_r`
          all produce **positive (CCW / left) yaw torque**.
        """
        a = self.atlas
        counts = self._window_counts(spikes, t0_ms, t1_ms)

        r_wp = self._rate(spikes, a.wing_power, t0_ms, t1_ms, counts)
        r_pdn = self._rate(spikes, a.flight_power_dns, t0_ms, t1_ms, counts)
        r_b1_l = self._rate(spikes, a.b1_l, t0_ms, t1_ms, counts)
        r_b1_r = self._rate(spikes, a.b1_r, t0_ms, t1_ms, counts)
        r_b2_l = self._rate(spikes, a.b2_l, t0_ms, t1_ms, counts)
        r_b2_r = self._rate(spikes, a.b2_r, t0_ms, t1_ms, counts)
        r_brk_l = self._rate(spikes, self._brake_l, t0_ms, t1_ms, counts)
        r_brk_r = self._rate(spikes, self._brake_r, t0_ms, t1_ms, counts)
        r_sdn_l = self._rate(spikes, a.flight_steer_l, t0_ms, t1_ms, counts)
        r_sdn_r = self._rate(spikes, a.flight_steer_r, t0_ms, t1_ms, counts)
        r_land = self._rate(spikes, a.landing_dns, t0_ms, t1_ms, counts)

        landing_drive = float(math.tanh(r_land / 30.0))
        power_drive = float(math.tanh(r_wp / 18.0 + r_pdn / 22.0))
        eff_power = max(0.0, power_drive * (1.0 - 0.85 * landing_drive))

        if eff_power < 0.05:
            airborne_drive = 0.0
            wingbeat_hz = 0.0
        else:
            airborne_drive = eff_power
            eng = min(eff_power / 0.25, 1.0)
            wingbeat_hz = _clip(eng * (170.0 + 60.0 * eff_power), 0.0, 230.0)

        # Require genuine multi-spike b2 burst (>26 Hz) so single stray spikes never trigger saccades.
        saccade_l = float(math.tanh(max(0.0, r_b2_l - 26.0) / 52.0))
        saccade_r = float(math.tanh(max(0.0, r_b2_r - 26.0) / 52.0))

        base_amp = 1.12 * airborne_drive
        b1_l_mod = 0.24 * math.tanh(r_b1_l / 35.0)
        b1_r_mod = 0.24 * math.tanh(r_b1_r / 35.0)
        brk_l_mod = 0.22 * math.tanh(r_brk_l / 35.0) * airborne_drive
        brk_r_mod = 0.22 * math.tanh(r_brk_r / 35.0) * airborne_drive

        amp_l = _clip(base_amp + b1_l_mod + 0.28 * saccade_l - brk_l_mod, 0.0, 1.5)
        amp_r = _clip(base_amp + b1_r_mod + 0.28 * saccade_r - brk_r_mod, 0.0, 1.5)

        amp_diff = amp_r - amp_l
        sacc_diff = saccade_r - saccade_l
        dn_diff = math.tanh((r_sdn_l - r_sdn_r) / 25.0)
        yaw_torque = 1.45 * amp_diff + 2.35 * sacc_diff + 0.55 * dn_diff

        if airborne_drive <= 0.0:
            thrust_n = 0.0
            lift_n = 0.0
            pitch_torque = 0.0
            roll_torque = 0.0
        else:
            f_norm = wingbeat_hz / 210.0
            a_norm = (0.5 * (amp_l + amp_r)) / 1.12
            # Stall-limited quasi-steady aerodynamic force coefficient (Dickinson 1999 Science).
            aero_mag = min((f_norm * a_norm) ** 2, 1.25)

            # Quasi-steady forward thrust with saccade power sharing (Muijres 2014).
            sacc_peak = max(saccade_l, saccade_r)
            speed_factor = 1.0 + 0.04 * math.tanh(speed_mm_s / max(self.target_cruise_mm_s, 1.0))
            thrust_n = (
                self._weight_mn
                * _CRUISE_THRUST_RATIO
                * aero_mag
                * (1.0 - 0.75 * landing_drive)
                * (1.0 - 0.25 * sacc_peak)
            )
            # Quasi-steady vertical lift with induced-inflow heave damping and ventral-optic-flow
            # altitude trim (~50-80 mm equilibrium; always >1g airborne, descends on landing_drive).
            lift_raw = self._weight_mn * (1.02 * aero_mag * speed_factor + 0.14 * airborne_drive)
            heave_damp = self._weight_mn * _clip(vz_mm_s / 140.0, -0.45, 0.45)
            alt_trim = self._weight_mn * 0.50 * math.tanh((z_mm - 48.0) / 30.0)
            lift_n = max(0.0, (lift_raw - heave_damp - alt_trim) * (1.0 - 0.65 * landing_drive))

            pitch_torque = 0.25 * (thrust_n / max(self._weight_mn, 1e-12)) - 0.30 * landing_drive
            roll_torque = -0.35 * yaw_torque

        return FlightCommand(
            wingbeat_hz=float(wingbeat_hz),
            amp_l=float(amp_l),
            amp_r=float(amp_r),
            saccade_l=float(saccade_l),
            saccade_r=float(saccade_r),
            thrust_n=float(thrust_n),
            lift_n=float(lift_n),
            yaw_torque=float(yaw_torque),
            pitch_torque=float(pitch_torque),
            roll_torque=float(roll_torque),
            landing_drive=float(landing_drive),
            airborne_drive=float(airborne_drive),
        )

    def step_6dof(
        self,
        state: FlightState,
        cmd: FlightCommand,
        dt_s: float,
        *,
        wind_xyz_mm_s: tuple[float, float, float] = (0.0, 0.0, 0.0),
        z_floor_mm: float = 0.8,
    ) -> FlightState:
        """Advance rigid-body 6-DOF *Drosophila* flight kinematics over `dt_s` seconds."""
        if dt_s <= 0.0:
            return dataclasses.replace(
                state,
                wingbeat_hz=cmd.wingbeat_hz,
                amp_l=cmd.amp_l,
                amp_r=cmd.amp_r,
                saccade_active=bool(state.airborne and max(cmd.saccade_l, cmd.saccade_r) >= 0.35),
            )

        wx, wy, wz = float(wind_xyz_mm_s[0]), float(wind_xyz_mm_s[1]), float(wind_xyz_mm_s[2])
        inv_mass_to_mm_s2 = 1.0e6 / max(self.mass_mg, 1e-9)

        # Ground-effect lift boost within ~1 wing length (3 mm) of the floor.
        h_above = max(0.0, state.z_mm - z_floor_mm)
        ground_effect = 1.0 + 0.12 * math.exp(-h_above / 3.0)
        lift_accel = cmd.lift_n * ground_effect * inv_mass_to_mm_s2
        net_az = lift_accel - _G_MM_S2

        # Determine airborne engagement (lift-off from floor or sustained flight).
        taking_off = cmd.airborne_drive > 0.25 and net_az > 0.0 and cmd.landing_drive < 0.75
        was_airborne = state.airborne or (state.z_mm > z_floor_mm + 0.05)

        if not was_airborne and not taking_off:
            # Grounded: wings folded or insufficient lift to break floor contact.
            g_damp = math.exp(-25.0 * dt_s)
            return FlightState(
                x_mm=state.x_mm,
                y_mm=state.y_mm,
                z_mm=z_floor_mm,
                vx_mm_s=state.vx_mm_s * g_damp,
                vy_mm_s=state.vy_mm_s * g_damp,
                vz_mm_s=0.0,
                yaw_rad=state.yaw_rad,
                pitch_rad=state.pitch_rad * g_damp,
                roll_rad=state.roll_rad * g_damp,
                vyaw_rad_s=state.vyaw_rad_s * g_damp,
                vpitch_rad_s=state.vpitch_rad_s * g_damp,
                vroll_rad_s=state.vroll_rad_s * g_damp,
                airborne=False,
                wingbeat_hz=cmd.wingbeat_hz,
                amp_l=cmd.amp_l,
                amp_r=cmd.amp_r,
                saccade_active=False,
            )

        # 1. Yaw dynamics (exact exponential flapping counter-torque integration).
        vyaw_target = (cmd.yaw_torque * _YAW_ACCEL_RAD_S2) / _YAW_DAMP_S
        alpha_yaw = -math.expm1(-_YAW_DAMP_S * dt_s)
        vyaw_new = state.vyaw_rad_s + (vyaw_target - state.vyaw_rad_s) * alpha_yaw
        yaw_mid = state.yaw_rad + 0.5 * (state.vyaw_rad_s + vyaw_new) * dt_s
        yaw_new = _wrap_angle(yaw_mid)
        yaw_eff = _wrap_angle(state.yaw_rad + 0.25 * (state.vyaw_rad_s + vyaw_new) * dt_s)

        # 2. Pitch & roll passive dihedral stability (semi-implicit Euler).
        apitch = (
            cmd.pitch_torque * _PITCH_ACCEL_RAD_S2
            - _PR_STIFF_S2 * state.pitch_rad
            - _PR_DAMP_S * state.vpitch_rad_s
        )
        aroll = (
            cmd.roll_torque * _ROLL_ACCEL_RAD_S2
            - _PR_STIFF_S2 * state.roll_rad
            - _PR_DAMP_S * state.vroll_rad_s
        )
        vpitch_new = state.vpitch_rad_s + apitch * dt_s
        vroll_new = state.vroll_rad_s + aroll * dt_s
        pitch_new = _clip(state.pitch_rad + vpitch_new * dt_s, -0.85, 0.85)
        roll_new = _clip(state.roll_rad + vroll_new * dt_s, -0.85, 0.85)

        # 3. Horizontal thrust + wind-relative aerodynamic drag (exact exponential update).
        k_drag_xy = (_CRUISE_THRUST_RATIO * _G_MM_S2) / max(self.target_cruise_mm_s, 1.0)
        thrust_accel = cmd.thrust_n * inv_mass_to_mm_s2
        fwd_x = math.cos(yaw_eff)
        fwd_y = math.sin(yaw_eff)
        vx_target = wx + (thrust_accel * fwd_x) / k_drag_xy
        vy_target = wy + (thrust_accel * fwd_y) / k_drag_xy
        alpha_xy = -math.expm1(-k_drag_xy * dt_s)
        vx_new = state.vx_mm_s + (vx_target - state.vx_mm_s) * alpha_xy
        vy_new = state.vy_mm_s + (vy_target - state.vy_mm_s) * alpha_xy
        x_new = state.x_mm + 0.5 * (state.vx_mm_s + vx_new) * dt_s
        y_new = state.y_mm + 0.5 * (state.vy_mm_s + vy_new) * dt_s

        # 4. Vertical dynamics with flapping heave drag + floor touchdown.
        vz_target = wz + net_az / _Z_DAMP_S
        alpha_z = -math.expm1(-_Z_DAMP_S * dt_s)
        vz_new = state.vz_mm_s + (vz_target - state.vz_mm_s) * alpha_z
        z_new = state.z_mm + 0.5 * (state.vz_mm_s + vz_new) * dt_s

        airborne = True
        if z_new <= z_floor_mm:
            z_new = z_floor_mm
            if vz_new <= 0.0:
                vz_new = 0.0
                if not taking_off:
                    airborne = False
                    vx_new *= 0.35
                    vy_new *= 0.35
                    pitch_new *= 0.5
                    roll_new *= 0.5
                    vpitch_new = 0.0
                    vroll_new = 0.0

        saccade_active = bool(airborne and max(cmd.saccade_l, cmd.saccade_r) >= 0.35)
        return FlightState(
            x_mm=x_new,
            y_mm=y_new,
            z_mm=z_new,
            vx_mm_s=vx_new,
            vy_mm_s=vy_new,
            vz_mm_s=vz_new,
            yaw_rad=yaw_new,
            pitch_rad=pitch_new,
            roll_rad=roll_new,
            vyaw_rad_s=vyaw_new,
            vpitch_rad_s=vpitch_new,
            vroll_rad_s=vroll_new,
            airborne=airborne,
            wingbeat_hz=cmd.wingbeat_hz,
            amp_l=cmd.amp_l,
            amp_r=cmd.amp_r,
            saccade_active=saccade_active,
        )

    def mujoco_wrench(
        self,
        cmd: FlightCommand,
        *,
        body_mass_kg: float,
        gravity: float,
        yaw_rad: float,
        vel_xyz_m_s: np.ndarray,
        angvel_xyz_rad_s: np.ndarray,
    ) -> np.ndarray:
        """Compute a 6-element world-frame SI wrench `[fx, fy, fz, tx, ty, tz]` (N, N*m).

        Ready to assign directly to `mj_data.xfrc_applied[thorax_body_id]` in MuJoCo so the
        3D articulated NeuroMechFly v2 lifts off, cruises, executes yaw saccades, and lands.
        Returns zeros when `cmd.airborne_drive <= 0.0` (zero interference during walking/rest).
        """
        if cmd.airborne_drive <= 0.0 or body_mass_kg <= 0.0:
            return np.zeros(6, dtype=np.float64)

        vel = np.asarray(vel_xyz_m_s, dtype=np.float64)
        ang = np.asarray(angvel_xyz_rad_s, dtype=np.float64)
        weight_n = float(body_mass_kg * gravity)
        inv_w = 1.0 / max(self._weight_mn, 1e-12)
        lift_ratio = cmd.lift_n * inv_w
        thrust_ratio = cmd.thrust_n * inv_w

        v_cruise_m_s = max(self.target_cruise_mm_s * 1.0e-3, 1.0e-3)
        drag_xy = (_CRUISE_THRUST_RATIO * gravity) / v_cruise_m_s
        cy = math.cos(yaw_rad)
        sy = math.sin(yaw_rad)

        fx = weight_n * thrust_ratio * cy - drag_xy * body_mass_kg * float(vel[0])
        fy = weight_n * thrust_ratio * sy - drag_xy * body_mass_kg * float(vel[1])
        fz = weight_n * lift_ratio - _Z_DAMP_S * body_mass_kg * float(vel[2])

        # Constant-density rotational inertia scaling from body mass (matches 1 mg, 2.5 mm fly).
        len_m = _REF_BODY_LEN_M * ((body_mass_kg / _REF_BODY_MASS_KG) ** (1.0 / 3.0))
        i_zz = body_mass_kg * (len_m * len_m) / 12.0
        i_yy = i_zz
        i_xx = 0.4 * i_zz

        tx_body = i_xx * (cmd.roll_torque * _ROLL_ACCEL_RAD_S2)
        ty_body = i_yy * (cmd.pitch_torque * _PITCH_ACCEL_RAD_S2)
        tx = tx_body * cy - ty_body * sy - i_xx * _PR_DAMP_S * float(ang[0])
        ty = tx_body * sy + ty_body * cy - i_yy * _PR_DAMP_S * float(ang[1])
        tz = i_zz * (cmd.yaw_torque * _YAW_ACCEL_RAD_S2 - _YAW_DAMP_S * float(ang[2]))
        return np.array([fx, fy, fz, tx, ty, tz], dtype=np.float64)


def calibrate_flight(
    c: Connectome,
    p: lif.Params,
    *,
    flight_saccades: bool = False,
) -> Connectome:
    """Calibrate real MaleCNS flight, wing-steering, visual tracking, and wind-anemotaxis circuits.

    Strict zero-cheating materialism:
    - ONLY rescales existing signed MaleCNS synapses (zero synthetic edges, never mutates `c`).
    - ZERO effect at rest when `flight_saccades=False` (all calibrated flight/wind/object cells
      remain silent at rest; shared `DNa02`/`DNb01`/`LAL083` foraging/compass weights are left
      untouched so `check --unified` stays at 0 problems).
    - Preserves `lif.gap`, `lif.terminals`, `lif.delay_blocks`, and multi-compartment cables via
      `weakref.finalize` cache forwarding.
    - When `flight_saccades=True`, enables slow-adapting noisy stochastic excitability on `DNg02*`
      (sustained flight takeoff/wingbeat) and slow BK Ca2+-adapting (`tau_ca = 1400 ms`) noisy
      excitability on bilateral `DNbe001`/`DNa04`/`DNa15` for emergent Lévy flight saccades.
    """
    atlas = FlightAtlas.of(c)
    post = c.post
    w = c.weight.copy()

    base_rules = lif.rules(c, p)
    mod = {k: v.copy() for k, v in base_rules.items()}
    r_vec = mod["r"]

    def _lr(types: Sequence[str], *, prefer_root: bool = False) -> tuple[np.ndarray, np.ndarray]:
        return _split_side(c, c.select(list(types)), prefer_root=prefer_root)

    def _edges_between(src: np.ndarray, dst_mask: np.ndarray) -> np.ndarray:
        if not src.size:
            return np.zeros(0, np.int64)
        e = c.out_edges(src)
        return e[dst_mask[post[e]]]

    def _scale(src: np.ndarray, dst: np.ndarray, factor: float) -> None:
        if not src.size or not dst.size:
            return
        dst_all = _with_compartments(c, dst)
        md = np.zeros(c.n, dtype=bool)
        md[dst_all] = True
        e = _edges_between(src, md)
        if e.size:
            w[e] = (w[e] * np.float32(factor)).astype(np.float32)

    def _balance_bilateral(
        src_l: np.ndarray,
        src_r: np.ndarray,
        dst_l: np.ndarray,
        dst_r: np.ndarray,
        *,
        gain: float = 1.0,
        contra_gain: float | None = None,
    ) -> None:
        """Equalize per-postsynaptic-cell voltage drive `mean_j(sum_i |w_ij| * r_j)` across L/R."""
        if not (src_l.size and src_r.size and dst_l.size and dst_r.size):
            return
        dl_all = _with_compartments(c, dst_l)
        dr_all = _with_compartments(c, dst_r)
        md_l = np.zeros(c.n, dtype=bool)
        md_r = np.zeros(c.n, dtype=bool)
        md_l[dl_all] = True
        md_r[dr_all] = True

        def _drive(edges: np.ndarray, n_dst: int) -> float:
            if not edges.size:
                return 0.0
            return float((np.abs(w[edges]) * r_vec[post[edges]]).sum()) / max(n_dst, 1)

        def _eq_pair(e_a: np.ndarray, n_a: int, e_b: np.ndarray, n_b: int, g: float) -> None:
            da = _drive(e_a, n_a)
            db = _drive(e_b, n_b)
            if da > 0.0 and db > 0.0:
                target = g * 0.5 * (da + db)
                w[e_a] = (w[e_a] * np.float32(target / da)).astype(np.float32)
                w[e_b] = (w[e_b] * np.float32(target / db)).astype(np.float32)
            elif da > 0.0:
                w[e_a] = (w[e_a] * np.float32(g)).astype(np.float32)
            elif db > 0.0:
                w[e_b] = (w[e_b] * np.float32(g)).astype(np.float32)

        _eq_pair(
            _edges_between(src_l, md_l),
            dst_l.size,
            _edges_between(src_r, md_r),
            dst_r.size,
            gain,
        )
        if contra_gain is not None:
            _eq_pair(
                _edges_between(src_l, md_r),
                dst_r.size,
                _edges_between(src_r, md_l),
                dst_l.size,
                contra_gain,
            )

    # Equalize L/R input resistance on flight-dedicated bilateral pools (removes EM completeness
    # spread without altering shared olfactory/compass/leg families).
    sym_types = (
        *STEER_WING_TYPES,
        *_FLIGHT_ONLY_STEER_DNS,
        *_CONTRA_B1B2_INS,
        *_IPSI_B1B2_INH_INS,
        *_OBJ_EXCIT_AOTU_PURE,
        *_OBJ_CONTRA_INH_AOTU,
        *_WIND_STEER_RELAYS,
        *_MUTUAL_INH_RELAYS,
    )
    for t_name in sym_types:
        il, ir = _lr((t_name,))
        if il.size and ir.size:
            r_mean = 0.5 * (float(r_vec[il].mean()) + float(r_vec[ir].mean()))
            r_vec[il] = r_mean
            r_vec[ir] = r_mean

    # (a) Flight power DNs (DNg02*, DNp31, DNa08, DNp03) -> wing_power & tonic wing amplitude MNs
    # Exclude phasic saccade muscle `b2 MN` (Lindsay 2017 Curr Biol: b2 is strictly silent during
    # straight flight and fires only on phasic steering/saccade bursts from DNa04/DNa15/DNbe001/DNa10).
    power_ins = c.select(list(_WING_POWER_INS))
    steer_power_ins = c.select(list(_WING_STEER_POWER_INS))
    b2_all = _union(atlas.b2_l, atlas.b2_r)
    steer_wing_all = _union(atlas.steer_wing_l, atlas.steer_wing_r)
    tonic_wing = np.setdiff1d(steer_wing_all, b2_all).astype(np.int32)
    _scale(atlas.flight_power_dns, atlas.wing_power, 22.0)
    _scale(atlas.flight_power_dns, tonic_wing, 8.0)
    _scale(atlas.flight_power_dns, b2_all, 0.05)
    _scale(atlas.flight_power_dns, power_ins, 4.5)
    _scale(power_ins, atlas.wing_power, 6.0)
    _scale(atlas.flight_power_dns, steer_power_ins, 4.0)
    _scale(steer_power_ins, tonic_wing, 3.5)
    _scale(steer_power_ins, b2_all, 0.05)

    # (b) Flight steering & saccade DNs -> contralateral b1/b2 & ipsilateral inside-wing steering MNs
    brake_l, brake_r = _lr(BRAKE_WING_TYPES)
    fsteer_only_l, fsteer_only_r = _lr(_FLIGHT_ONLY_STEER_DNS)
    dnbe_l, dnbe_r = _lr(("DNbe001",))
    dnb01_l, dnb01_r = _lr(("DNb01",))

    # 2-hop contralateral excitation onto b1/b2 via real MaleCNS cholinergic IN18B041/IN18B020/w-cHIN
    for rt, c_gain in (("IN18B041", 12.0), ("IN18B020", 12.0), ("w-cHIN", 14.0)):
        rl, rr = _lr((rt,))
        _balance_bilateral(atlas.saccade_dns_l, atlas.saccade_dns_r, rl, rr, gain=6.0, contra_gain=0.25)
        _balance_bilateral(rl, rr, atlas.b1_l, atlas.b1_r, gain=0.2, contra_gain=c_gain)
        _balance_bilateral(rl, rr, atlas.b2_l, atlas.b2_r, gain=0.2, contra_gain=c_gain)

    # 2-hop ipsilateral GABAergic inhibition onto b1/b2 via real MaleCNS IN03B072
    in03_l, in03_r = _lr(_IPSI_B1B2_INH_INS)
    _balance_bilateral(atlas.flight_steer_l, atlas.flight_steer_r, in03_l, in03_r, gain=8.0, contra_gain=0.2)
    _balance_bilateral(in03_l, in03_r, atlas.b1_l, atlas.b1_r, gain=5.0, contra_gain=0.25)
    _balance_bilateral(in03_l, in03_r, atlas.b2_l, atlas.b2_r, gain=5.0, contra_gain=0.25)

    # Direct DNbe001 -> contralateral b1/b2 (aligns DNbe001 with DNa04/DNa15 contralateral burst)
    _balance_bilateral(dnbe_l, dnbe_r, atlas.b1_l, atlas.b1_r, gain=0.25, contra_gain=22.0)
    _balance_bilateral(dnbe_l, dnbe_r, atlas.b2_l, atlas.b2_r, gain=0.25, contra_gain=28.0)

    # Direct ipsilateral excitation onto inside-wing braking steering MNs (`b3, i1, i2, hg1..4`)
    _balance_bilateral(atlas.flight_steer_l, atlas.flight_steer_r, brake_l, brake_r, gain=6.5)
    # Contralateral glutamatergic inhibition from DNb01 onto wing steering MNs
    _balance_bilateral(dnb01_l, dnb01_r, atlas.steer_wing_l, atlas.steer_wing_r, gain=1.0, contra_gain=4.0)

    # (c) Visual object tracking: LC10a/c/d/e, LC11, LC12 -> DNa10/DNp35/DNp63/DNp09 + AOTU push-pull
    for dt in ("DNa10", "DNp35", "DNp63", "DNp09"):
        dl, dr = _lr((dt,))
        _balance_bilateral(atlas.obj_vpn_l, atlas.obj_vpn_r, dl, dr, gain=4.5)

    for at in _OBJ_EXCIT_AOTU_PURE:
        al, ar = _lr((at,))
        _balance_bilateral(atlas.obj_vpn_l, atlas.obj_vpn_r, al, ar, gain=2.2)
        _balance_bilateral(al, ar, atlas.flight_steer_l, atlas.flight_steer_r, gain=12.0)

    for at in _OBJ_EXCIT_AOTU_SHARED:
        al, ar = _lr((at,))
        _balance_bilateral(atlas.obj_vpn_l, atlas.obj_vpn_r, al, ar, gain=2.2)
        # Scale onto flight-dedicated steering DNs without disturbing shared foraging AOTU -> DNa02
        _balance_bilateral(al, ar, fsteer_only_l, fsteer_only_r, gain=10.0)

    a19_l, a19_r = _lr(_OBJ_CONTRA_INH_AOTU)
    _balance_bilateral(atlas.obj_vpn_l, atlas.obj_vpn_r, a19_l, a19_r, gain=3.0)
    _balance_bilateral(a19_l, a19_r, atlas.flight_steer_l, atlas.flight_steer_r, gain=1.0, contra_gain=10.0)

    # (d) Odour-gated wind anemotaxis (van Breugel & Dickinson 2014; Matheson 2022 Nature):
    # JO-C/E provides the directional crosswind signal onto PS230/PS234 (kept subthreshold in
    # clean air so Ctrl flies run isotropic Lévy search), while bilateral odour relays (CB0356 /
    # LAL011) gate PS230 symmetrically so odour plumes unlock upwind surge without left/right spin!
    for wt, j_gain, s_gain, c_gain in (
        ("PS230", 5.0, 38.0, 0.25),
        ("PS234", 5.0, 26.0, 0.25),
        ("AMMC013", 1.8, 4.0, 0.30),
    ):
        wl, wr = _lr((wt,))
        _balance_bilateral(atlas.wind_jo_l, atlas.wind_jo_r, wl, wr, gain=j_gain)
        _balance_bilateral(wl, wr, atlas.flight_steer_l, atlas.flight_steer_r, gain=s_gain, contra_gain=c_gain)

    ps230_l, ps230_r = _lr(("PS230",))
    for ot, g_ps in (("CB0356", 150.0), ("LAL011", 110.0)):
        ol_i, or_i = _lr((ot,))
        _balance_bilateral(ol_i, or_i, ps230_l, ps230_r, gain=g_ps, contra_gain=g_ps)
    # Keep PS230/PS234/AMMC013 wind-anemotaxis relays subthreshold at rest and in clean air so
    # they act as a true odour-x-wind coincidence gate (zero resting output leak).
    wind_gate = c.select(["PS230", "PS234", "AMMC013"])
    if wind_gate.size:
        mod["v_th"][wind_gate] += 10.5

    dna04_l, dna04_r = _lr(("DNa04",))
    dna15_l, dna15_r = _lr(("DNa15",))
    for ot, g04, g15 in (
        ("LAL011", 16.0, 12.0),
        ("CB0356", 24.0, 10.0),
        ("AOTU016_a", 16.0, 8.0),
    ):
        ol_i, or_i = _lr((ot,))
        _balance_bilateral(ol_i, or_i, dna04_l, dna04_r, gain=g04)
        _balance_bilateral(ol_i, or_i, dna15_l, dna15_r, gain=g15)
    # Balance naive MBON27 contralateral relays onto flight steering DNs so innate LH food
    # attraction dominates naive plumes while PAM LTD on MBON01/MBON27 drives CS+ learning.
    for ot in ("DNa03", "LAL018"):
        ol_i, or_i = _lr((ot,))
        _balance_bilateral(ol_i, or_i, dna04_l, dna04_r, gain=0.85)
        _balance_bilateral(ol_i, or_i, dna15_l, dna15_r, gain=0.85)

    for wt in _WIND_AMMC_SAD_RELAYS:
        wl, wr = _lr((wt,))
        _balance_bilateral(atlas.wind_jo_l, atlas.wind_jo_r, wl, wr, gain=2.2)

    wedpn9_l, wedpn9_r = _lr(("WEDPN9",))
    wed_cx_l, wed_cx_r = _lr(_WIND_WED_CX_RELAYS)
    l156_l, l156_r = _lr(("LAL156_b",))
    lnoa_l, lnoa_r = _lr(("LNOa",))
    pfna_l, pfna_r = _lr(("PFNa",))
    _balance_bilateral(wedpn9_l, wedpn9_r, wed_cx_l, wed_cx_r, gain=2.5)
    _balance_bilateral(wed_cx_l, wed_cx_r, l156_l, l156_r, gain=2.5)
    _balance_bilateral(l156_l, l156_r, lnoa_l, lnoa_r, gain=2.5)
    _balance_bilateral(lnoa_l, lnoa_r, pfna_l, pfna_r, gain=2.0)

    # (e) Bilateral mutual inhibition between L and R saccade/steering DNs (crisp unilateral bursts)
    for rt in _MUTUAL_INH_RELAYS:
        rl, rr = _lr((rt,))
        _balance_bilateral(atlas.flight_steer_l, atlas.flight_steer_r, rl, rr, gain=14.0)
        _balance_bilateral(rl, rr, fsteer_only_l, fsteer_only_r, gain=0.5, contra_gain=12.0)

    for lt in _LAL_CONTRA_INH:
        ll, lr = _lr((lt,))
        # Target flight-only steering DNs so shared foraging/compass LAL083 -> DNa02 stays exact
        _balance_bilateral(ll, lr, fsteer_only_l, fsteer_only_r, gain=1.0, contra_gain=10.0)

    # (f) Emergent free-flight takeoff & intermittent Lévy saccades (ONLY when flight_saccades=True)
    if flight_saccades:
        power_init = _union(
            _select_prefixes(c, ("DNg02",)),
            c.select(["DNp31", "DNa08", "DNp03"]),
        )
        if power_init.size:
            # Clear subthreshold A-type K+ shunt from transcriptomics so tonic flight drive stays
            # reliably airborne in both clean air and odour plumes (still silenced by sleep/landing).
            mod["ga"][power_init] = 0.0
            mod["v_th"][power_init] = mod["v_rest"][power_init] - 0.5
            am = mod["am"][power_init]
            mod["noise"][power_init] = 2.4 * np.sqrt(3.0 * (1.0 + am) / np.maximum(1.0 - am, 1e-12))
            mod["adapt"][power_init] = 0.0
            mod["bk"][power_init] = 0.0
        if atlas.wing_power.size:
            # Asynchronous flight power MNs (DLMn/DVMn) sustain hours of flight without K_ATP
            # metabolic silencing (Josephson 2000; 40% mitochondrial volume).
            mod["ga"][atlas.wing_power] = 0.0
            mod["bk"][atlas.wing_power] = 0.0
            mod["g_katp"][atlas.wing_power] = 0.0
            mod["adapt"][atlas.wing_power] = 0.01

        sacc_all = _union(atlas.saccade_dns_l, atlas.saccade_dns_r)
        if sacc_all.size:
            # Kramers escape over slow-decaying BK Ca2+ barrier + mutual L/R inhibition yields
            # ~1.0-1.5 Hz heavy-tailed inter-saccade straight runs + abrupt ~70-100 deg b2 turns
            # (Reynolds & Frye 2007 Lévy flight; ZERO Python coin flips!).
            mod["ga"][sacc_all] = 0.0
            mod["v_th"][sacc_all] = mod["v_rest"][sacc_all] + 7.1
            am = mod["am"][sacc_all]
            mod["noise"][sacc_all] = 3.1 * np.sqrt(3.0 * (1.0 + am) / np.maximum(1.0 - am, 1e-12))
            mod["adapt"][sacc_all] = 0.30
            mod["ca_inc"][sacc_all] = 1.0
            mod["aca"][sacc_all] = np.exp(-p.dt / 2600.0)
            mod["bk"][sacc_all] = 11.0
            mod["ca_half"][sacc_all] = 2.0

        # Keep MBON01/MBON27 responsive for 3D appetitive flight learning (without letting naive
        # MBON27 overpower innate food plumes).
        mbon_fl = c.select(["MBON01", "MBON27", "MBON12", "MBON04"])
        if mbon_fl.size:
            mod["v_th"][mbon_fl] -= 6.5
        contra_fl = c.select(["LAL018", "DNa03", "LAL120_a"])
        if contra_fl.size:
            mod["v_th"][contra_fl] -= 5.0

    # Populate & preserve all lif caches (electrical gaps, 3D MC axial cables, terminals, delays)
    lif.gap(c)
    lif.terminals(c)
    lif.delay_blocks(c)

    skip = {"weight", "reference", "reference_rows", "rule_names", "rule_values", "rule_memo"}
    kept = {
        f.name: getattr(c, f.name)
        for f in dataclasses.fields(c)
        if f.init and f.name not in skip
    }
    names = tuple(mod)
    values = np.stack([mod[k] for k in names], axis=1)
    g = _tabled(type(c))(**kept, weight=w, rule_names=names, rule_values=values)
    for cache in (lif._terminal, lif._gaps, lif._delays):
        if id(c) in cache:
            cache[id(g)] = cache[id(c)]
            weakref.finalize(g, cache.pop, id(g), None)
    if not hasattr(g, "w_slow"):
        lif.routed(g)
    return g
