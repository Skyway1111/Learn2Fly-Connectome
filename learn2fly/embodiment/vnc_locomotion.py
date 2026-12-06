"""MaleCNS v1.0 VNC motor, descending, and proprioceptor atlas, muscle decoder, and GPU audit.

Provides:
- `VNCAtlas.of(c)`: leg- and side-resolved (LF, LM, LH, RF, RM, RH = T1/T2/T3 x L/R) MaleCNS
  motor neuron pools mapped onto FlyGym's 42 articulated leg DOFs, FeCO/hair-plate/campaniform/
  tactile proprioceptors (Dallmann 2025), and bilateral descending neuron pools.
- `MuscleActuator`: strict-materialism pure-connectome antagonistic muscle filter (`mode="direct_mn"`)
  converting MaleCNS VNC motor neuron spike trains directly into 42-DOF joint targets with zero
  hardcoded CPG oscillators.
- `DNHybridController`: explicitly separated comparison baseline (`mode="dn_hybrid"`) feeding decoded
  MaleCNS descending neuron rates (`DNp09`, `DNg100`, `DNa01/02`, `DNb01/02`, `MDN`, `DNp01`) into
  a tripod CPG stepping generator for head-to-head benchmarking against `direct_mn`.
- `audit_vnc(c)`: compact GPU `Session` stimulation audit verifying DN -> VNC leg MN recruitment,
  bilateral steering asymmetry, Giant Fiber (`DNp01`) -> `TTMn`/`PSI` escape, and FeCO reflexes.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import gc
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from learn2fly.core import connectome, lif, session

if TYPE_CHECKING:
    from learn2fly.core.connectome import Connectome

# Canonical leg order matching FlyGym / NeuroMechFly v2 (`fly.get_legs_order()`).
LEGS: tuple[str, ...] = ("LF", "LM", "LH", "RF", "RM", "RH")
LEG_SUBCLASS_SIDE: dict[str, tuple[str, str]] = {
    "LF": ("fl", "L"),
    "LM": ("ml", "L"),
    "LH": ("hl", "L"),
    "RF": ("fl", "R"),
    "RM": ("ml", "R"),
    "RH": ("hl", "R"),
}
LEG_NERVES: dict[str, tuple[str, ...]] = {
    "LF": ("ProLN", "ProAN", "DProN", "VProN"),
    "RF": ("ProLN", "ProAN", "DProN", "VProN"),
    "LM": ("MesoLN",),
    "RM": ("MesoLN",),
    "LH": ("MetaLN",),
    "RH": ("MetaLN",),
}

# Seven articulated DOFs per leg matching FlyGym 2.1.1 (`ActuatedDOFPreset.LEGS_ACTIVE_ONLY`,
# `AxisOrder.YAW_PITCH_ROLL`, `mirror_left2right=True`).
LEG_DOFS: tuple[str, ...] = (
    "coxa_yaw",
    "coxa_pitch",
    "coxa_roll",
    "femur_pitch",
    "femur_roll",
    "tibia_pitch",
    "tarsus_pitch",
)

# Exact FlyGym 2.1.1 actuated joint-DOF names (42 total).
FLYGYM_DOF_NAMES: tuple[str, ...] = tuple(
    name
    for leg in ("lf", "lm", "lh", "rf", "rm", "rh")
    for name in (
        f"c_thorax-{leg}_coxa-yaw",
        f"c_thorax-{leg}_coxa-pitch",
        f"c_thorax-{leg}_coxa-roll",
        f"{leg}_coxa-{leg}_trochanterfemur-pitch",
        f"{leg}_coxa-{leg}_trochanterfemur-roll",
        f"{leg}_trochanterfemur-{leg}_tibia-pitch",
        f"{leg}_tibia-{leg}_tarsus1-pitch",
    )
)

# Antagonistic MaleCNS motor neuron type pairs per leg DOF, aligned to verified FlyGym 2.1.1
# kinematic signs (`+rad` direction vs `-rad` direction):
#   coxa_yaw:    + abduct/elevate vs - adduct
#   coxa_pitch:  + posterior rotation/retract vs - anterior rotation/protract
#   coxa_roll:   + posterior sweep vs - anterior sweep
#   femur_pitch: + trochanter extension (down) vs - trochanter flexion (lift)
#   femur_roll:  + femur reduction (anterior swing) vs - sterno/tergotrochanter antagonist
#   tibia_pitch: + tibia flexion (inward/down) vs - tibia extension (outward)
#   tarsus_pitch: + tarsus depression/ltm flexion vs - tarsus levation
DOF_MUSCLE_TYPES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "coxa_yaw": (
        ("Pleural remotor/abductor MN",),
        ("Sternal adductor MN",),
    ),
    "coxa_pitch": (
        ("Sternal posterior rotator MN",),
        ("Sternal anterior rotator MN", "Tergopleural/Pleural promotor MN"),
    ),
    "coxa_roll": (
        ("Sternal posterior rotator MN", "Pleural remotor/abductor MN"),
        ("Sternal anterior rotator MN", "Tergopleural/Pleural promotor MN"),
    ),
    "femur_pitch": (
        ("Tr extensor MN", "Sternotrochanter MN"),
        ("Tr flexor MN", "Acc. tr flexor MN", "Tergotr. MN"),
    ),
    "femur_roll": (
        ("Fe reductor MN",),
        ("Sternotrochanter MN", "Tergotr. MN"),
    ),
    "tibia_pitch": (
        ("Ti flexor MN", "Acc. ti flexor MN"),
        ("Ti extensor MN",),
    ),
    "tarsus_pitch": (
        ("Ta depressor MN", "ltm MN", "ltm1-tibia MN", "ltm2-femur MN"),
        ("Ta levator MN",),
    ),
}

# Anatomical maximum joint deflection (rad) around neutral standing pose per DOF.
DOF_GAIN_RAD: np.ndarray = np.array([0.28, 0.35, 0.35, 0.45, 0.30, 0.55, 0.35], np.float64)

# Per-leg agonist (+) and antagonist (-) excursion gains (rad) grounded in FlyGym 2.1.1
# tarsus5 foot-tip Jacobians so all 6 feet share a coplanar stance floor (~-1.5 mm) and
# clean swing clearance (~-0.95 mm) around `KinematicPosePreset.NEUTRAL` (zero rest bias).
DOF_GAIN_POS_RAD: np.ndarray = np.array(
    [
        # yaw  cpit(+) croll  fpit(+) froll  tpit(+) tars
        0.04, 0.22, 0.56, 0.24, 0.36, 0.34, 0.20,  # LF
        0.04, 0.10, 0.60, 0.22, 0.38, 0.18, 0.18,  # LM
        0.04, 0.04, 0.58, 0.30, 0.38, 0.28, 0.18,  # LH
        0.04, 0.22, 0.56, 0.24, 0.36, 0.34, 0.20,  # RF
        0.04, 0.10, 0.60, 0.22, 0.38, 0.18, 0.18,  # RM
        0.04, 0.04, 0.58, 0.30, 0.38, 0.28, 0.18,  # RH
    ],
    np.float64,
)
DOF_GAIN_NEG_RAD: np.ndarray = np.array(
    [
        # yaw  cpit(-) croll  fpit(-) froll  tpit(-) tars
        0.04, 0.08, 0.56, 0.16, 0.36, 0.14, 0.16,  # LF
        0.04, 0.10, 0.60, 0.32, 0.38, 0.18, 0.18,  # LM
        0.04, 0.04, 0.58, 0.32, 0.38, 0.20, 0.18,  # LH
        0.04, 0.08, 0.56, 0.16, 0.36, 0.14, 0.16,  # RF
        0.04, 0.10, 0.60, 0.32, 0.38, 0.18, 0.18,  # RM
        0.04, 0.04, 0.58, 0.32, 0.38, 0.20, 0.18,  # RH
    ],
    np.float64,
)

# FeCO and leg proprioceptor subtype classifications grounded in MaleCNS v1.0 annotations
# and synaptic connectivity onto Ti flexor vs Ti extensor MNs (Dallmann 2025):
#   SNpp50 (FeCO claw): 470 direct syn -> Ti extensor vs 96 -> Ti flexor (flexion-tuned angle)
#   SNpp51 (FeCO claw): 419 direct syn -> Ti flexor vs 5 -> Ti extensor (extension-tuned angle)
#   SNpp39 (FeCO hook): 536 direct syn -> Ti flexor vs 0 -> Ti extensor (extension-velocity)
#   SNpp41 (FeCO hook): 91 direct syn -> Ti extensor vs 5 -> Ti flexor (flexion-velocity)
#   SNpp40/47/56/57/60 (FeCO club): bidirectional velocity / vibration onto VNC interneurons
FECO_CLAW_FLEX_TYPES: tuple[str, ...] = ("SNpp50",)
FECO_CLAW_EXT_TYPES: tuple[str, ...] = ("SNpp51",)
FECO_HOOK_EXT_VEL_TYPES: tuple[str, ...] = ("SNpp39",)
FECO_HOOK_FLEX_VEL_TYPES: tuple[str, ...] = ("SNpp41",)
FECO_CLUB_TYPES: tuple[str, ...] = ("SNpp40", "SNpp47", "SNpp56", "SNpp57", "SNpp60")
HAIR_PLATE_TYPES: tuple[str, ...] = ("SNpp45", "SNpp52")
CAMPANIFORM_TYPES: tuple[str, ...] = ("SNpp53",)

# Descending neuron types in MaleCNS v1.0 (with literature synonyms).
DN_TYPES: dict[str, tuple[str, ...]] = {
    "p9": ("DNp09",),                  # Bidaye 2020 forward walking initiation
    "bolt": ("DNg100",),               # Sapkal 2024 BDN2 forward walking initiation
    "bdn_all": ("DNg100", "DNge053", "DNg55", "DNge050"),  # Sapkal 2024 BDN1-4
    "dna01": ("DNa01",),               # Steering DN
    "dna02": ("DNa02",),               # Steering DN
    "dnb01": ("DNb01",),               # Steering DN
    "dnb02": ("DNb02",),               # Steering DN
    "mdn": ("MDN",),                   # Carreira-Rosario 2018 DNp50 backward walking
    "gf": ("DNp01",),                  # Giant Fiber escape (shakB -> TTMn/PSI)
    "adn": ("DNg62", "DNge078"),       # Hampel 2015 aDN1 + aDN2 antennal grooming
}

NON_LEG_MOTOR_TYPES: dict[str, tuple[str, ...]] = {
    "escape_ttm": ("TTMn",),
    "escape_psi": ("PSI",),
    "rostrum": ("MN9",),
    "haustellum": ("MN4a", "MN4b"),
}


@functools.cache
def _vnc_annotation_table(data_dir: str) -> pd.DataFrame | None:
    """Cached VNC metadata columns (`subclass`, `somaNeuromere`, `exitNerve`, `entryNerve`)."""
    path = Path(data_dir) / "body-annotations-male-cns-v1.0-minconf-0.5.feather"
    if not path.exists():
        return None
    cols = ["bodyId", "subclass", "somaNeuromere", "exitNerve", "entryNerve"]
    return pd.read_feather(path, columns=cols).drop_duplicates("bodyId").set_index("bodyId")


def _vnc_metadata(c: Connectome) -> pd.DataFrame:
    """Return VNC metadata columns aligned to `c.neurons`."""
    n = c.neurons
    cols = ("subclass", "somaNeuromere", "exitNerve", "entryNerve")
    out = pd.DataFrame(index=n.index)
    missing = [col for col in cols if col not in n.columns]
    for col in cols:
        if col in n.columns:
            out[col] = n[col]
    if missing and "bodyId" in n.columns:
        ann = _vnc_annotation_table(connectome.D)
        if ann is not None:
            aligned = ann[missing].reindex(n["bodyId"].to_numpy()).set_axis(n.index)
            for col in missing:
                out[col] = aligned[col]
        else:
            for col in missing:
                out[col] = pd.NA
    else:
        for col in missing:
            out[col] = pd.NA
    return out


def _union(*arrays: np.ndarray) -> np.ndarray:
    parts = [a for a in arrays if a.size]
    return np.unique(np.concatenate(parts)).astype(np.int32) if parts else np.zeros(0, np.int32)


def _split_lr(c: Connectome, idx: np.ndarray, side_col: str = "somaSide") -> tuple[np.ndarray, np.ndarray]:
    if not idx.size or side_col not in c.neurons.columns:
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    sides = c.neurons[side_col].iloc[idx].fillna("").astype(str).to_numpy()
    return idx[sides == "L"].astype(np.int32), idx[sides == "R"].astype(np.int32)


@dataclass(frozen=True)
class BilateralPool:
    """A bilateral neuron group split into `.left`, `.right`, and `.all` int32 indices."""

    all: np.ndarray
    left: np.ndarray
    right: np.ndarray


@dataclass(frozen=True)
class LegMotors:
    """All motor neuron indices for one leg and its 7 antagonistic DOF pools."""

    leg: str
    all: np.ndarray
    dof_pos: dict[str, np.ndarray]
    dof_neg: dict[str, np.ndarray]


@dataclass(frozen=True)
class LegProprioceptors:
    """Leg-specific MaleCNS proprioceptors and tactile afferents (Dallmann 2025)."""

    leg: str
    claw_flex: np.ndarray        # SNpp50: tonic flexion angle
    claw_ext: np.ndarray         # SNpp51: tonic extension angle
    hook_ext_vel: np.ndarray     # SNpp39: phasic extension velocity
    hook_flex_vel: np.ndarray    # SNpp41: phasic flexion velocity
    club_vel: np.ndarray         # SNpp40/47/56/57/60: bidirectional velocity / vibration
    other_co: np.ndarray         # other leg chordotonal organ afferents
    hair_plate: np.ndarray       # SNpp45/52: posture / joint-limit hair plates
    campaniform: np.ndarray      # SNpp53: cuticle load / ground-force strain
    other_leg_prop: np.ndarray   # remaining subclass='leg' proprioceptors
    tactile: np.ndarray          # leg mechanosensory_tactile bristles
    all_proprio: np.ndarray      # union of all proprioceptors on this leg


@dataclass(frozen=True)
class VNCAtlas:
    """Complete MaleCNS v1.0 VNC motor, descending, and proprioceptor atlas."""

    c: Connectome
    leg_motors: dict[str, LegMotors]
    leg_proprio: dict[str, LegProprioceptors]
    dns: dict[str, BilateralPool]
    non_leg_motors: dict[str, BilateralPool]
    all_leg_mns: np.ndarray
    all_vnc_motors: np.ndarray
    all_leg_proprio: np.ndarray
    all_leg_tactile: np.ndarray
    all_dns: np.ndarray
    record_cells: np.ndarray

    @classmethod
    def of(cls, c: Connectome) -> VNCAtlas:
        """Build the leg- and side-resolved VNC atlas from MaleCNS `c`."""
        n = c.neurons
        meta = _vnc_metadata(c)
        sup = n["superclass"].fillna("").astype(str).to_numpy()
        cls_col = n["class"].fillna("").astype(str).to_numpy()
        typ = n["type"].fillna("").astype(str).to_numpy()
        soma_side = n["somaSide"].fillna("").astype(str).to_numpy() if "somaSide" in n else np.full(c.n, "")
        root_side = n["rootSide"].fillna("").astype(str).to_numpy() if "rootSide" in n else np.full(c.n, "")
        subclass = meta["subclass"].fillna("").astype(str).to_numpy()
        entry_nerve = meta["entryNerve"].fillna("").astype(str).to_numpy()

        is_vnc_motor = sup == "vnc_motor"
        is_proprio = (sup == "vnc_sensory") & (cls_col == "mechanosensory_proprioceptive")
        is_tactile = (sup == "vnc_sensory") & (cls_col == "mechanosensory_tactile")

        # 1. Leg- and side-resolved Motor Neuron Atlas (6 legs x 7 antagonistic DOFs)
        leg_motors: dict[str, LegMotors] = {}
        for leg in LEGS:
            sub_code, side = LEG_SUBCLASS_SIDE[leg]
            leg_mask = is_vnc_motor & (subclass == sub_code) & (soma_side == side)
            leg_idx = np.flatnonzero(leg_mask).astype(np.int32)
            dof_pos: dict[str, np.ndarray] = {}
            dof_neg: dict[str, np.ndarray] = {}
            for dof, (pos_types, neg_types) in DOF_MUSCLE_TYPES.items():
                dof_pos[dof] = np.flatnonzero(leg_mask & np.isin(typ, pos_types)).astype(np.int32)
                dof_neg[dof] = np.flatnonzero(leg_mask & np.isin(typ, neg_types)).astype(np.int32)
            leg_motors[leg] = LegMotors(leg=leg, all=leg_idx, dof_pos=dof_pos, dof_neg=dof_neg)

        all_leg_mns = _union(*(lm.all for lm in leg_motors.values()))
        all_vnc_motors = np.flatnonzero(is_vnc_motor).astype(np.int32)

        # 2. Leg- and side-resolved Proprioceptor & Tactile Atlas
        leg_proprio: dict[str, LegProprioceptors] = {}
        assigned_co_types = (
            FECO_CLAW_FLEX_TYPES
            + FECO_CLAW_EXT_TYPES
            + FECO_HOOK_EXT_VEL_TYPES
            + FECO_HOOK_FLEX_VEL_TYPES
            + FECO_CLUB_TYPES
        )
        for leg in LEGS:
            _, side = LEG_SUBCLASS_SIDE[leg]
            nerves = LEG_NERVES[leg]
            in_leg = np.isin(entry_nerve, nerves) & (root_side == side)
            p_mask = is_proprio & in_leg
            t_mask = is_tactile & in_leg

            claw_flex = np.flatnonzero(p_mask & np.isin(typ, FECO_CLAW_FLEX_TYPES)).astype(np.int32)
            claw_ext = np.flatnonzero(p_mask & np.isin(typ, FECO_CLAW_EXT_TYPES)).astype(np.int32)
            hook_ext = np.flatnonzero(p_mask & np.isin(typ, FECO_HOOK_EXT_VEL_TYPES)).astype(np.int32)
            hook_flex = np.flatnonzero(p_mask & np.isin(typ, FECO_HOOK_FLEX_VEL_TYPES)).astype(np.int32)
            club = np.flatnonzero(p_mask & np.isin(typ, FECO_CLUB_TYPES)).astype(np.int32)
            other_co = np.flatnonzero(
                p_mask & (subclass == "chordotonal organ") & ~np.isin(typ, assigned_co_types)
            ).astype(np.int32)
            hp = np.flatnonzero(
                p_mask & ((subclass == "hair plate") | np.isin(typ, HAIR_PLATE_TYPES))
            ).astype(np.int32)
            cs = np.flatnonzero(
                p_mask & ((subclass == "campaniform sensilla") | np.isin(typ, CAMPANIFORM_TYPES))
            ).astype(np.int32)
            already = _union(claw_flex, claw_ext, hook_ext, hook_flex, club, other_co, hp, cs)
            all_p = np.flatnonzero(p_mask).astype(np.int32)
            other_leg = np.setdiff1d(all_p, already).astype(np.int32)
            tact = np.flatnonzero(t_mask).astype(np.int32)

            leg_proprio[leg] = LegProprioceptors(
                leg=leg,
                claw_flex=claw_flex,
                claw_ext=claw_ext,
                hook_ext_vel=hook_ext,
                hook_flex_vel=hook_flex,
                club_vel=club,
                other_co=other_co,
                hair_plate=hp,
                campaniform=cs,
                other_leg_prop=other_leg,
                tactile=tact,
                all_proprio=all_p,
            )

        all_leg_proprio = _union(*(lp.all_proprio for lp in leg_proprio.values()))
        all_leg_tactile = _union(*(lp.tactile for lp in leg_proprio.values()))

        # 3. Descending Neuron Atlas (L/R split)
        dns: dict[str, BilateralPool] = {}
        for name, types in DN_TYPES.items():
            idx = c.select(list(types))
            left, right = _split_lr(c, idx, "somaSide")
            dns[name] = BilateralPool(all=idx, left=left, right=right)
        all_dns = _union(*(pool.all for pool in dns.values()))

        # 4. Non-leg motor & escape pools (TTMn, PSI, MN9, MN4a/b)
        non_leg_motors: dict[str, BilateralPool] = {}
        for name, types in NON_LEG_MOTOR_TYPES.items():
            idx = c.select(list(types))
            left, right = _split_lr(c, idx, "somaSide")
            non_leg_motors[name] = BilateralPool(all=idx, left=left, right=right)

        record_cells = _union(
            all_leg_mns,
            all_dns,
            *(pool.all for pool in non_leg_motors.values()),
        )
        return cls(
            c=c,
            leg_motors=leg_motors,
            leg_proprio=leg_proprio,
            dns=dns,
            non_leg_motors=non_leg_motors,
            all_leg_mns=all_leg_mns,
            all_vnc_motors=all_vnc_motors,
            all_leg_proprio=all_leg_proprio,
            all_leg_tactile=all_leg_tactile,
            all_dns=all_dns,
            record_cells=record_cells,
        )

    def summary(self) -> dict[str, object]:
        """Exact MaleCNS cell counts across leg MNs, proprioceptors, tactile, DNs, and escape/feeding."""
        leg_mn_counts = {
            leg: {
                "total": int(lm.all.size),
                "dofs": {
                    dof: (int(lm.dof_pos[dof].size), int(lm.dof_neg[dof].size)) for dof in LEG_DOFS
                },
            }
            for leg, lm in self.leg_motors.items()
        }
        proprio_counts = {
            leg: {
                "total_proprio": int(lp.all_proprio.size),
                "claw_flex": int(lp.claw_flex.size),
                "claw_ext": int(lp.claw_ext.size),
                "hook_ext_vel": int(lp.hook_ext_vel.size),
                "hook_flex_vel": int(lp.hook_flex_vel.size),
                "club_vel": int(lp.club_vel.size),
                "other_co": int(lp.other_co.size),
                "hair_plate": int(lp.hair_plate.size),
                "campaniform": int(lp.campaniform.size),
                "other_leg_prop": int(lp.other_leg_prop.size),
                "tactile": int(lp.tactile.size),
            }
            for leg, lp in self.leg_proprio.items()
        }
        dn_counts = {
            name: {"total": int(p.all.size), "L": int(p.left.size), "R": int(p.right.size)}
            for name, p in self.dns.items()
        }
        other_motor_counts = {
            name: {"total": int(p.all.size), "L": int(p.left.size), "R": int(p.right.size)}
            for name, p in self.non_leg_motors.items()
        }
        return {
            "total_vnc_motors": int(self.all_vnc_motors.size),
            "total_leg_mns": int(self.all_leg_mns.size),
            "total_leg_proprio": int(self.all_leg_proprio.size),
            "total_leg_tactile": int(self.all_leg_tactile.size),
            "leg_mns": leg_mn_counts,
            "leg_proprio": proprio_counts,
            "dns": dn_counts,
            "non_leg_motors": other_motor_counts,
        }


_VNC_SUBCLASS: dict[type, type] = {}


def _vnc_tabled(base: type) -> type:
    """Return a frozen `Connectome` subclass carrying calibrated VNC weights and LIF rule tables."""
    if base not in _VNC_SUBCLASS:
        existing = {f.name for f in dataclasses.fields(base)}
        fields = [
            f
            for f in (
                ("w_slow", np.ndarray, dataclasses.field(default=None, repr=False)),
                ("rule_names", tuple, dataclasses.field(default=())),
                ("rule_values", np.ndarray, dataclasses.field(default=None, repr=False)),
                (
                    "rule_memo",
                    dict,
                    dataclasses.field(default_factory=dict, repr=False, compare=False),
                ),
                ("vnc_calibrated", bool, dataclasses.field(default=False, repr=False)),
            )
            if f[0] not in existing
        ]
        _VNC_SUBCLASS[base] = (
            dataclasses.make_dataclass(f"VNC{base.__name__}", fields, bases=(base,), frozen=True)
            if fields
            else base
        )
    return _VNC_SUBCLASS[base]


def calibrate_vnc(c: Connectome, p: lif.Params | None = None) -> Connectome:
    """Calibrate MaleCNS VNC descending, premotor quadrature, and leg motor pathways.

    Strictly VNC-scoped (`vnc_intrinsic`, `vnc_motor`, `vnc_sensory`, and DN -> VNC edges):
    brain weights and brain LIF parameters remain bit-identical, and zero synthetic edges are
    added (only existing MaleCNS CSR synapses are scaled).

    Key calibrations grounded in MaleCNS v1.0 anatomy (Azevedo 2020; Feng 2020; Rayshubskiy 2025):
    - Normalizes EM dendritic arbor completeness spread in leg MN (`[1.35, 1.60]` GOhm) and
      premotor (`[2.4, 3.6]` GOhm) input resistance.
    - Partitions premotor `vnc_intrinsic` neurons by dominant leg and 4-corner anatomical MN
      synergy into forward (`DNp09`/`BDN1-4`) and backward (`MDN`) slow-wave quadrature rings
      (`dphi == 1` slow excitation `w_slow`, `dphi == 2` antipodal inhibition, `dphi == 3`
      backward shutoff) with inter-leg tripod coupling (`{LF,RM,LH}` vs `{RF,LM,RH}`).
    - Preserves dedicated bilateral `DNa01`/`DNa02` 1-hop VNC steering relays, Giant Fiber
      (`DNp01` -> `TTMn`/`PSI`), and ipsilateral FeCO proprioceptive reflexes.
    """
    if getattr(c, "vnc_calibrated", False):
        return c
    if p is None:
        p = lif.Params(gain=lif.NETWORK_GAIN)

    atlas = VNCAtlas.of(c)
    sup = c.neurons["superclass"].fillna("").astype(str).to_numpy()
    vi_mask = sup == "vnc_intrinsic"
    an_mask = sup == "ascending_neuron"
    mn_mask = np.zeros(c.n, bool)
    mn_mask[atlas.all_leg_mns] = True
    prop_mask = np.zeros(c.n, bool)
    prop_mask[atlas.all_leg_proprio] = True
    prop_mask[atlas.all_leg_tactile] = True

    pre, post = c.pre, c.post
    base_fast, base_slow = lif.routed(c)
    w0 = c.weight
    w = base_fast.copy()
    w_slow = base_slow.copy()

    # 1. Disjoint leg MN anatomical pools per leg
    roles = ("lift", "plant", "protract", "retract")
    rs = {r: np.zeros((c.n, len(LEGS)), np.float64) for r in roles}
    rs_exc = {r: np.zeros((c.n, len(LEGS)), np.float64) for r in roles}
    mn_leg = np.full(c.n, -1, np.int8)
    mn_lift = np.zeros(c.n, bool)
    mn_plant = np.zeros(c.n, bool)
    mn_pro = np.zeros(c.n, bool)
    mn_ret = np.zeros(c.n, bool)
    mn_fwd_st_extra = np.zeros(c.n, bool)
    mn_fwd_sw_extra = np.zeros(c.n, bool)
    mn_bwd_st_extra = np.zeros(c.n, bool)
    mn_bwd_sw_extra = np.zeros(c.n, bool)
    mn_ta_dep = np.zeros(c.n, bool)
    mn_ta_lev = np.zeros(c.n, bool)

    for li, leg in enumerate(LEGS):
        lm = atlas.leg_motors[leg]
        mn_leg[lm.all] = li
        lift_u = lm.dof_neg["femur_pitch"]
        plant_u = lm.dof_pos["femur_pitch"]
        elev_u = _union(lift_u, plant_u)
        pro_u = np.setdiff1d(
            _union(lm.dof_neg["coxa_roll"], lm.dof_neg["coxa_pitch"], lm.dof_pos["femur_roll"]),
            elev_u,
        )
        ret_u = np.setdiff1d(_union(lm.dof_pos["coxa_roll"], lm.dof_pos["coxa_pitch"]), elev_u)
        mn_lift[lift_u] = True
        mn_plant[plant_u] = True
        mn_pro[pro_u] = True
        mn_ret[ret_u] = True
        if leg.endswith("F"):
            mn_fwd_st_extra[lm.dof_pos["tibia_pitch"]] = True
            mn_fwd_sw_extra[lm.dof_neg["tibia_pitch"]] = True
            mn_bwd_st_extra[lm.dof_neg["tibia_pitch"]] = True
            mn_bwd_sw_extra[lm.dof_pos["tibia_pitch"]] = True
        else:
            mn_fwd_st_extra[lm.dof_neg["tibia_pitch"]] = True
            mn_fwd_sw_extra[lm.dof_pos["tibia_pitch"]] = True
            mn_bwd_st_extra[lm.dof_pos["tibia_pitch"]] = True
            mn_bwd_sw_extra[lm.dof_neg["tibia_pitch"]] = True
        mn_ta_dep[lm.dof_pos["tarsus_pitch"]] = True
        mn_ta_lev[lm.dof_neg["tarsus_pitch"]] = True

        for r, (pm, nm_) in (
            ("lift", (lift_u, plant_u)),
            ("plant", (plant_u, lift_u)),
            ("protract", (pro_u, ret_u)),
            ("retract", (ret_u, pro_u)),
        ):
            mp, mn_ = np.isin(post, pm), np.isin(post, nm_)
            sp = np.bincount(pre[mp], weights=w0[mp], minlength=c.n)
            sn = np.bincount(pre[mn_], weights=w0[mn_], minlength=c.n)
            rs[r][:, li] = np.maximum(sp, 0.0) + np.maximum(-sn, 0.0)
            rs_exc[r][:, li] = np.maximum(sp, 0.0)

    # 2. Dedicated bilateral DNa01/DNa02 1-hop VNC steering interneurons
    steer_l_mask = np.zeros(c.n, bool)
    steer_r_mask = np.zeros(c.n, bool)
    for k in ("dna01", "dna02"):
        steer_l_mask[atlas.dns[k].left] = True
        steer_r_mask[atlas.dns[k].right] = True
    e_stl = c.out_edges(np.flatnonzero(steer_l_mask))
    e_str = c.out_edges(np.flatnonzero(steer_r_mask))
    stl_w = np.bincount(post[e_stl], weights=w0[e_stl], minlength=c.n)
    str_w = np.bincount(post[e_str], weights=w0[e_str], minlength=c.n)
    stl_1h = vi_mask & (stl_w >= 20.0) & (stl_w > 2.0 * str_w)
    str_1h = vi_mask & (str_w >= 20.0) & (str_w > 2.0 * stl_w)
    is_steer_relay = stl_1h | str_1h

    # 3. Assign premotor VNC_INs to dominant leg & 4 quadrature corners (interleaved FWD/BWD)
    leg_tot = sum(rs[r] for r in roles)
    dom_leg = np.argmax(leg_tot, axis=1)
    has_leg = vi_mask & (leg_tot.max(axis=1) >= 15.0) & ~is_steer_relay

    rows = np.arange(c.n)
    norm_r: dict[str, np.ndarray] = {}
    for rname in roles:
        col = rs[rname][rows, dom_leg] + 1.5 * rs_exc[rname][rows, dom_leg]
        nz = col[has_leg]
        med = float(np.median(nz[nz > 0])) if (nz > 0).any() else 1.0
        norm_r[rname] = col / max(med, 1.0)

    # 4 corner affinities: 0=(lift+ret), 1=(lift+pro), 2=(plant+pro), 3=(plant+ret)
    corner_mat = np.stack(
        [
            norm_r["lift"] + norm_r["retract"],
            norm_r["lift"] + norm_r["protract"],
            norm_r["plant"] + norm_r["protract"],
            norm_r["plant"] + norm_r["retract"],
        ],
        axis=1,
    )
    dom_corner = np.argmax(corner_mat, axis=1)

    is_bwd_mode = np.zeros(c.n, bool)
    for li in range(len(LEGS)):
        for ck in range(4):
            idx = np.flatnonzero(has_leg & (dom_leg == li) & (dom_corner == ck))
            if not idx.size:
                continue
            order = idx[np.argsort(-corner_mat[idx, ck], kind="stable")]
            is_bwd_mode[order[1::2]] = True

    phase = np.full(c.n, -1, np.int8)
    fwd_m = has_leg & ~is_bwd_mode
    bwd_m = has_leg & is_bwd_mode
    for ck in range(4):
        phase[fwd_m & (dom_corner == ck)] = ck
    # BWD ring reverses sweep phase relative to elevation: (L+Pr)->(L+Rt)->(P+Rt)->(P+Pr)
    phase[bwd_m & (dom_corner == 1)] = 4
    phase[bwd_m & (dom_corner == 0)] = 5
    phase[bwd_m & (dom_corner == 3)] = 6
    phase[bwd_m & (dom_corner == 2)] = 7

    tripod_of_leg = np.array([0, 1, 0, 1, 0, 1], np.int8)
    tripod = np.where(has_leg, tripod_of_leg[dom_leg], -1)
    is_exc = w0 > 0
    is_inh = w0 < 0
    in_fwd = (phase >= 0) & (phase <= 3)
    in_bwd = (phase >= 4) & (phase <= 7)

    def scale_post(
        mask: np.ndarray,
        target_in_w: float,
        lo: float = 0.05,
        hi: float = 260.0,
        dest: np.ndarray | None = None,
    ) -> None:
        arr = w if dest is None else dest
        idx = np.flatnonzero(mask)
        if not idx.size:
            return
        p_idx = post[idx]
        tot = np.bincount(p_idx, weights=np.abs(w0[idx]), minlength=c.n)
        fac = np.clip(target_in_w / np.maximum(tot[p_idx], 1e-6), lo, hi)
        arr[idx] = w0[idx] * fac.astype(np.float32)

    # 4. Dampen uncalibrated VNC background & isolate descending / premotor channels
    m_vv = vi_mask[pre] & vi_mask[post]
    w[m_vv & is_exc] *= 0.10
    w[m_vv & is_inh] *= 0.40
    w[(~has_leg)[pre] & has_leg[post]] *= 0.002
    w[an_mask[pre] & mn_mask[post]] *= 0.06

    p9_mask = np.zeros(c.n, bool)
    p9_mask[atlas.dns["p9"].all] = True
    bolt_mask = np.zeros(c.n, bool)
    bolt_mask[atlas.dns["bdn_all"].all] = True
    mdn_mask = np.zeros(c.n, bool)
    mdn_mask[atlas.dns["mdn"].all] = True

    e_fwd_dn = c.out_edges(_union(atlas.dns["p9"].all, atlas.dns["bdn_all"].all))
    e_mdn_dn = c.out_edges(atlas.dns["mdn"].all)
    fwd_1h_w = np.bincount(post[e_fwd_dn], weights=w0[e_fwd_dn], minlength=c.n)
    mdn_1h_w = np.bincount(post[e_mdn_dn], weights=w0[e_mdn_dn], minlength=c.n)
    fwd_1h = vi_mask & ~has_leg & ~is_steer_relay & (fwd_1h_w >= 20.0) & (fwd_1h_w > 2.0 * mdn_1h_w)
    mdn_1h = vi_mask & ~has_leg & ~is_steer_relay & (mdn_1h_w >= 15.0) & (mdn_1h_w > 0.5 * fwd_1h_w)

    w[(~p9_mask & ~bolt_mask)[pre] & fwd_1h[post]] *= 0.02
    w[(~mdn_mask)[pre] & mdn_1h[post]] *= 0.02

    # Forward walking DNs (DNp09 + BDN1-4) -> fwd_1h -> FWD ring
    w[p9_mask[pre] & fwd_1h[post]] *= 6.5
    w[bolt_mask[pre] & fwd_1h[post]] *= 2.8
    w[(p9_mask | bolt_mask)[pre] & mdn_1h[post]] *= 0.005
    scale_post((p9_mask | bolt_mask)[pre] & in_fwd[post] & is_exc, 80.0)
    scale_post(fwd_1h[pre] & in_fwd[post] & is_exc, 260.0)
    w[(p9_mask | bolt_mask)[pre] & mn_mask[post]] *= 0.02

    # Backward walking DNs (MDN) -> mdn_1h (LBL40/IN07B010/IN03A010) -> BWD ring
    w[mdn_mask[pre] & mdn_1h[post]] *= 8.0
    w[mdn_mask[pre] & fwd_1h[post]] *= 0.005
    scale_post(mdn_mask[pre] & in_bwd[post] & is_exc, 85.0)
    scale_post(mdn_1h[pre] & in_bwd[post] & is_exc, 300.0)
    w[mdn_mask[pre] & mn_mask[post]] *= 0.02

    # Steering DNs (DNa01/DNa02 L vs R) -> bilateral MN propulsion asymmetry (preserves ring phase)
    mn_l = np.isin(mn_leg, [0, 1, 2])
    mn_r = np.isin(mn_leg, [3, 4, 5])
    w[steer_l_mask[pre] & mn_mask[post]] *= 0.02
    w[steer_r_mask[pre] & mn_mask[post]] *= 0.02
    w[(~steer_l_mask)[pre] & stl_1h[post]] *= 0.005
    w[(~steer_r_mask)[pre] & str_1h[post]] *= 0.005
    scale_post(steer_l_mask[pre] & stl_1h[post] & is_exc, 2400.0, hi=80.0)
    scale_post(steer_r_mask[pre] & str_1h[post] & is_exc, 2400.0, hi=80.0)
    for st_1h, ipsi_mn, contra_mn in ((stl_1h, mn_l, mn_r), (str_1h, mn_r, mn_l)):
        w[st_1h[pre] & ipsi_mn[post] & is_exc] *= 0.01
        w[st_1h[pre] & contra_mn[post] & is_inh] *= 0.01
        st_ret = mn_ret | mn_fwd_st_extra
        scale_post(st_1h[pre] & (ipsi_mn & st_ret)[post] & is_inh, 10500.0, hi=280.0)
        scale_post(st_1h[pre] & (ipsi_mn & mn_pro)[post] & is_exc, 1400.0, hi=160.0)
        scale_post(st_1h[pre] & (contra_mn & st_ret)[post] & is_exc, 5200.0, hi=240.0)

    # Proprioceptors (FeCO/campaniform/tactile): clean ipsilateral reflex without flooding the ring
    w[prop_mask[pre] & (vi_mask & ~has_leg & ~fwd_1h & ~mdn_1h & ~is_steer_relay)[post]] *= 1.1
    w[prop_mask[pre] & mn_mask[post]] *= 0.42
    w[prop_mask[pre] & has_leg[post]] = w0[prop_mask[pre] & has_leg[post]] * np.float32(0.0015)

    # 5. Unidirectional 4-phase slow-wave quadrature ring + inter-leg tripod coupling
    both_p = (phase[pre] >= 0) & (phase[post] >= 0)
    same_leg = dom_leg[pre] == dom_leg[post]
    same_mode = (in_fwd[pre] & in_fwd[post]) | (in_bwd[pre] & in_bwd[post])
    dphi = np.where(same_mode, (phase[post] - phase[pre]) % 4, -1)

    w[both_p & ~same_mode] *= 0.001
    w[both_p & same_mode] *= 0.005

    sl = both_p & same_leg & same_mode
    scale_post(sl & (dphi == 0) & is_exc, 120.0)
    scale_post(sl & (dphi == 1) & is_exc, 80.0, dest=w_slow)  # slow +90 deg ramp
    scale_post(sl & (dphi == 2) & is_inh, 8200.0)             # 180 deg antagonist silence
    scale_post(sl & (dphi == 3) & is_inh, 9600.0)             # -90 deg instant backward shutoff

    dl = both_p & ~same_leg & same_mode
    same_tr = tripod[pre] == tripod[post]
    scale_post(dl & same_tr & (dphi == 0) & is_exc, 120.0)
    scale_post(dl & same_tr & (dphi == 2) & is_inh, 6200.0)
    scale_post(dl & ~same_tr & (dphi == 0) & is_inh, 6200.0)
    scale_post(dl & ~same_tr & (dphi == 2) & is_exc, 120.0)
    scale_post(dl & same_tr & (dphi == 1) & is_exc, 36.0, dest=w_slow)
    scale_post(dl & ~same_tr & (dphi == 3) & is_exc, 36.0, dest=w_slow)

    # 6. Premotor -> leg MN 4-corner quadrature drive
    m_vm = vi_mask[pre] & mn_mask[post]
    w[m_vm & (phase[pre] < 0) & ~is_steer_relay[pre] & is_exc] *= 0.08
    w[m_vm & (phase[pre] < 0) & ~is_steer_relay[pre] & is_inh] *= 0.25
    w[m_vm & (phase[pre] >= 0) & (dom_leg[pre] != mn_leg[post])] *= 0.01

    in_sl = m_vm & (dom_leg[pre] == mn_leg[post])
    p_pre = phase[pre]
    up = mn_lift | mn_ta_lev
    dn = mn_plant | mn_ta_dep
    f_st = mn_ret | mn_fwd_st_extra
    f_sw = mn_pro | mn_fwd_sw_extra
    b_st = mn_pro | mn_bwd_st_extra
    b_sw = mn_ret | mn_bwd_sw_extra
    mn_specs = (
        (0, up | f_st, dn | f_sw),
        (1, up | f_sw, dn | f_st),
        (2, dn | f_sw, up | f_st),
        (3, dn | f_st, up | f_sw),
        (4, up | b_st, dn | b_sw),
        (5, up | b_sw, dn | b_st),
        (6, dn | b_sw, up | b_st),
        (7, dn | b_st, up | b_sw),
    )
    w[in_sl & (p_pre >= 0)] *= 0.01
    for ph_k, ag_m, an_m in mn_specs:
        ms = in_sl & (p_pre == ph_k)
        scale_post(ms & ag_m[post] & is_exc, 3400.0, hi=380.0)
        scale_post(ms & an_m[post] & is_inh, 9000.0, hi=380.0)

    # 7. VNC-only LIF biophysics (3 discrete VNC classes keep GPU family table well under 255)
    base_rules = lif.rules(c, p)
    mod = {k: v.copy() for k, v in base_rules.items()}
    dt = p.dt

    mod["r"][mn_mask] = np.clip(mod["r"][mn_mask], 1.35, 1.60)
    mod["r"][has_leg] = np.clip(mod["r"][has_leg], 2.4, 3.6)

    mod["v_th"][vi_mask] -= 3.5
    mod["v_th"][has_leg] -= 0.5
    mod["v_th"][mn_mask] -= 7.5
    mod["noise"][vi_mask] = 0.0
    mod["noise"][mn_mask] = 0.0

    mod["ca_inc"][has_leg] = 1.0
    mod["aca"][has_leg] = np.exp(-dt / 55.0)
    mod["bk"][has_leg] = 2.6
    mod["ca_half"][has_leg] = 2.2
    mod["ih"][has_leg] = 0.0003 * dt
    mod["ags"][has_leg] = np.exp(-dt / 42.0)
    mod["release"][has_leg] = 0.08
    mod["ad"][has_leg] = np.exp(-dt / 55.0)
    mod["am"][has_leg] = np.exp(-dt / 12.0)
    mod["dt_tau"][has_leg] = dt / 12.0

    other_vi = vi_mask & ~has_leg
    mod["ca_inc"][other_vi] = 1.0
    mod["aca"][other_vi] = np.exp(-dt / 100.0)
    mod["bk"][other_vi] = 0.25
    mod["ca_half"][other_vi] = 4.0
    mod["release"][other_vi] = 0.03
    mod["ad"][other_vi] = np.exp(-dt / 100.0)

    mod["agi"][mn_mask] = np.exp(-dt / 8.0)
    mod["ih"][mn_mask] = 0.0002 * dt
    mod["ags"][mn_mask] = np.exp(-dt / 40.0)

    skip = {
        "weight",
        "w_slow",
        "reference",
        "reference_rows",
        "rule_names",
        "rule_values",
        "rule_memo",
        "vnc_calibrated",
    }
    kept = {
        f.name: getattr(c, f.name)
        for f in dataclasses.fields(c)
        if f.init and f.name not in skip
    }
    import weakref

    # Populate gap/terminal/delay caches on `c` before replacing `weight` with `base_fast` (where
    # chemical ELN->ALPN is zeroed) so electrical shakB junctions survive intact.
    lif.gap(c)
    lif.terminals(c)
    lif.delay_blocks(c)

    names = tuple(mod)
    values = np.stack([mod[k] for k in names], axis=1)
    g = _vnc_tabled(type(c))(
        **kept,
        weight=w.astype(np.float32),
        w_slow=w_slow.astype(np.float32),
        rule_names=names,
        rule_values=values,
        vnc_calibrated=True,
    )
    for cache in (lif._terminal, lif._gaps, lif._delays):
        if id(c) in cache:
            cache[id(g)] = cache[id(c)]
            weakref.finalize(g, cache.pop, id(g), None)
    return g


def _rate_of(spikes: lif.Spikes, idx: np.ndarray, t0: float, t1: float) -> float:
    if not idx.size or t1 <= t0:
        return 0.0
    return float(spikes.rate(idx, t0, t1))


@dataclass
class MuscleActuator:
    """Strict-materialism pure-connectome antagonistic muscle filter (`mode="direct_mn"`).

    ZERO hardcoded oscillators or gait CPGs: every 42-DOF joint target comes strictly from
    MaleCNS VNC motor neuron firing rates passed through a first-order fly muscle activation
    low-pass filter (`tau_rise_ms ~ 10 ms`, `tau_fall_ms ~ 20 ms`) around `rest_angles`.
    """

    atlas: VNCAtlas
    rest_angles: np.ndarray
    tau_rise_ms: float = 10.0
    tau_fall_ms: float = 20.0
    half_max_hz: float = 38.0
    dof_gains: np.ndarray | None = None
    dof_gains_pos: np.ndarray = field(default_factory=lambda: DOF_GAIN_POS_RAD.copy())
    dof_gains_neg: np.ndarray = field(default_factory=lambda: DOF_GAIN_NEG_RAD.copy())
    a_pos: np.ndarray = field(init=False)
    a_neg: np.ndarray = field(init=False)
    last_pos_hz: np.ndarray = field(init=False)
    last_neg_hz: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.rest_angles = np.asarray(self.rest_angles, np.float64).copy()
        if self.rest_angles.shape != (42,):
            msg = f"rest_angles must have shape (42,), got {self.rest_angles.shape}"
            raise ValueError(msg)
        if self.dof_gains is not None:
            g = np.asarray(self.dof_gains, np.float64).copy()
            self.dof_gains_pos = g.copy()
            self.dof_gains_neg = g.copy()
        else:
            self.dof_gains_pos = np.asarray(self.dof_gains_pos, np.float64).copy()
            self.dof_gains_neg = np.asarray(self.dof_gains_neg, np.float64).copy()
        self.reset()

    def reset(self) -> None:
        self.a_pos = np.zeros(42, np.float64)
        self.a_neg = np.zeros(42, np.float64)
        self.last_pos_hz = np.zeros(42, np.float64)
        self.last_neg_hz = np.zeros(42, np.float64)

    def decode_rates(self, spikes: lif.Spikes, t0: float, t1: float) -> tuple[np.ndarray, np.ndarray]:
        """Mean firing rates (Hz) for the 42 antagonistic (+ / -) VNC motor neuron pools."""
        r_pos = np.zeros(42, np.float64)
        r_neg = np.zeros(42, np.float64)
        k = 0
        for leg in LEGS:
            lm = self.atlas.leg_motors[leg]
            for dof in LEG_DOFS:
                r_pos[k] = _rate_of(spikes, lm.dof_pos[dof], t0, t1)
                r_neg[k] = _rate_of(spikes, lm.dof_neg[dof], t0, t1)
                k += 1
        return r_pos, r_neg

    def step(
        self, spikes: lif.Spikes, t0: float, t1: float, dt_ms: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Filter MaleCNS VNC motor spikes into `(joint_targets[42], adhesion[6])`."""
        r_pos, r_neg = self.decode_rates(spikes, t0, t1)
        self.last_pos_hz, self.last_neg_hz = r_pos, r_neg
        u_pos = r_pos / (r_pos + self.half_max_hz)
        u_neg = r_neg / (r_neg + self.half_max_hz)

        a_rise = -math.expm1(-dt_ms / max(self.tau_rise_ms, 1e-3))
        a_fall = -math.expm1(-dt_ms / max(self.tau_fall_ms, 1e-3))
        alpha_p = np.where(u_pos >= self.a_pos, a_rise, a_fall)
        alpha_n = np.where(u_neg >= self.a_neg, a_rise, a_fall)
        self.a_pos += (u_pos - self.a_pos) * alpha_p
        self.a_neg += (u_neg - self.a_neg) * alpha_n

        targets = (
            self.rest_angles
            + self.dof_gains_pos * self.a_pos
            - self.dof_gains_neg * self.a_neg
        )

        # Tarsal adhesion emerges from stance trochanter extension (plant vs lift) + tarsus grip.
        adhesion = np.zeros(len(LEGS), np.float64)
        for i in range(len(LEGS)):
            base = i * 7
            ta_grip = self.a_pos[base + 6]
            tr_plant = self.a_pos[base + 3]
            tr_lift = self.a_neg[base + 3]
            adhesion[i] = float(np.clip(0.5 + 2.0 * (tr_plant - tr_lift) + 0.4 * ta_grip, 0.0, 1.0))
        return targets, adhesion


@dataclass
class DNHybridController:
    """Comparison baseline (`mode="dn_hybrid"`): MaleCNS descending neurons driving a tripod CPG.

    Explicitly separated from pure-connectome `MuscleActuator` (`direct_mn`) so researchers can
    benchmark direct VNC motor control against DN-commanded CPG stepping on the same 3D body.
    """

    atlas: VNCAtlas
    rest_angles: np.ndarray
    base_freq_hz: float = 9.0
    dn_half_hz: float = 40.0
    turn_gain: float = 0.85
    phases: np.ndarray = field(init=False)
    last_drive: tuple[float, float] = (0.0, 0.0)
    last_dn_rates: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.rest_angles = np.asarray(self.rest_angles, np.float64).copy()
        if self.rest_angles.shape != (42,):
            msg = f"rest_angles must have shape (42,), got {self.rest_angles.shape}"
            raise ValueError(msg)
        self.reset()

    def reset(self) -> None:
        # Canonical insect tripod phase offsets: (LF, RM, LH) = 0, (RF, LM, RH) = pi.
        self.phases = np.array([0.0, math.pi, 0.0, math.pi, 0.0, math.pi], np.float64)
        self.last_drive = (0.0, 0.0)
        self.last_dn_rates = {}

    def decode_dn_drive(self, spikes: lif.Spikes, t0: float, t1: float) -> tuple[float, float, dict[str, float]]:
        """Decode real MaleCNS descending neuron spikes into `(dn_left, dn_right)` in `[-1, 1]`."""
        dns = self.atlas.dns
        r_p9 = _rate_of(spikes, dns["p9"].all, t0, t1)
        r_bolt = _rate_of(spikes, dns["bolt"].all, t0, t1)
        r_mdn = _rate_of(spikes, dns["mdn"].all, t0, t1)
        r_gf = _rate_of(spikes, dns["gf"].all, t0, t1)

        turn_l = _union(dns["dna01"].left, dns["dna02"].left, dns["dnb01"].left, dns["dnb02"].left)
        turn_r = _union(dns["dna01"].right, dns["dna02"].right, dns["dnb01"].right, dns["dnb02"].right)
        r_turn_l = _rate_of(spikes, turn_l, t0, t1)
        r_turn_r = _rate_of(spikes, turn_r, t0, t1)

        fwd = (0.5 * (r_p9 + r_bolt)) / (0.5 * (r_p9 + r_bolt) + self.dn_half_hz)
        bwd = r_mdn / (r_mdn + self.dn_half_hz)
        base = fwd - bwd

        # DNa01/DNa02 ipsilaterally slow/retract the inner leg to turn toward the active side
        # (left DNa > right DNa -> leftward turn -> right legs step faster than left legs).
        turn = self.turn_gain * (r_turn_r - r_turn_l) / (r_turn_r + r_turn_l + self.dn_half_hz)
        dn_left = float(np.clip(base + turn, -1.0, 1.0))
        dn_right = float(np.clip(base - turn, -1.0, 1.0))
        rates = {
            "p9_hz": r_p9,
            "bolt_hz": r_bolt,
            "mdn_hz": r_mdn,
            "gf_hz": r_gf,
            "turn_l_hz": r_turn_l,
            "turn_r_hz": r_turn_r,
            "dn_left": dn_left,
            "dn_right": dn_right,
        }
        return dn_left, dn_right, rates

    def step(
        self, spikes: lif.Spikes, t0: float, t1: float, dt_ms: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Advance tripod CPG from decoded MaleCNS DNs into `(joint_targets[42], adhesion[6])`."""
        dn_left, dn_right, rates = self.decode_dn_drive(spikes, t0, t1)
        self.last_drive = (dn_left, dn_right)
        self.last_dn_rates = rates

        dt_s = dt_ms / 1000.0
        drives = np.array([dn_left, dn_left, dn_left, dn_right, dn_right, dn_right], np.float64)
        # Advance oscillator phase in direction of each side's DN drive
        self.phases = (self.phases + 2.0 * math.pi * self.base_freq_hz * drives * dt_s) % (2.0 * math.pi)

        targets = self.rest_angles.copy()
        adhesion = np.ones(len(LEGS), np.float64)
        for i, leg in enumerate(LEGS):
            amp = abs(drives[i])
            if amp < 0.02:
                continue
            phi = self.phases[i]
            # Swing when sin(phi) > 0: lift femur (-femur_pitch) and sweep foot forward
            # (-coxa_roll, -coxa_pitch, +femur_roll as sweep goes -1 -> +1).
            # Stance when sin(phi) <= 0: plant (+femur_pitch) and sweep foot backward
            # (+coxa_roll, +coxa_pitch, -femur_roll as sweep goes +1 -> -1) to propel thorax +x.
            swing = max(math.sin(phi), 0.0)
            sweep = -math.cos(phi)  # -1 at posterior extreme (phi=0) -> +1 at anterior extreme (phi=pi)
            base = i * 7
            # Front/mid/hind leg stride amplitudes tuned to verified FlyGym 2.1.1 kinematics
            is_front = leg.endswith("F")
            is_hind = leg.endswith("H")
            roll_amp = 0.24 if is_front else (0.30 if not is_hind else 0.26)
            pitch_amp = 0.12 if is_front else 0.10
            lift_amp = 0.34
            tibia_amp = 0.28

            # Protraction (-coxa_roll, -coxa_pitch, +femur_roll) during swing, retraction in stance
            targets[base + 1] += amp * pitch_amp * (-sweep)
            targets[base + 2] += amp * roll_amp * (-sweep)
            targets[base + 3] += amp * (-lift_amp * swing + 0.08 * (1.0 - swing))
            targets[base + 4] += amp * (0.18 * sweep)
            targets[base + 5] += amp * (-tibia_amp * swing + 0.14 * (1.0 - swing))
            targets[base + 6] += amp * (-0.15 * swing + 0.10 * (1.0 - swing))
            adhesion[i] = 0.0 if swing > 0.15 else 1.0
        return targets, adhesion


def _leg_rates(atlas: VNCAtlas, spikes: lif.Spikes, t0: float, t1: float) -> dict[str, float]:
    out = {leg: _rate_of(spikes, atlas.leg_motors[leg].all, t0, t1) for leg in LEGS}
    out["T1"] = 0.5 * (out["LF"] + out["RF"])
    out["T2"] = 0.5 * (out["LM"] + out["RM"])
    out["T3"] = 0.5 * (out["LH"] + out["RH"])
    out["L"] = (out["LF"] + out["LM"] + out["LH"]) / 3.0
    out["R"] = (out["RF"] + out["RM"] + out["RH"]) / 3.0
    out["all_leg"] = _rate_of(spikes, atlas.all_leg_mns, t0, t1)
    out["coxa_L"] = _rate_of(
        spikes,
        _union(*(atlas.leg_motors[leg].dof_pos["coxa_pitch"] for leg in ("LF", "LM", "LH")),
               *(atlas.leg_motors[leg].dof_neg["coxa_pitch"] for leg in ("LF", "LM", "LH"))),
        t0, t1,
    )
    out["coxa_R"] = _rate_of(
        spikes,
        _union(*(atlas.leg_motors[leg].dof_pos["coxa_pitch"] for leg in ("RF", "RM", "RH")),
               *(atlas.leg_motors[leg].dof_neg["coxa_pitch"] for leg in ("RF", "RM", "RH"))),
        t0, t1,
    )
    out["TTMn"] = _rate_of(spikes, atlas.non_leg_motors["escape_ttm"].all, t0, t1)
    out["PSI"] = _rate_of(spikes, atlas.non_leg_motors["escape_psi"].all, t0, t1)
    return out


def audit_vnc(
    c: Connectome | None = None,
    p: lif.Params | None = None,
    *,
    seed: int = 0,
    stim_hz: float = 200.0,
    duration_ms: float = 200.0,
    calibrated: bool = True,
) -> dict[str, dict[str, float]]:
    """Run a compact 1-replicate GPU `Session` stimulation audit of MaleCNS VNC pathways.

    Protocols (forced optogenetic spike trains matching Shiu 2024 / Chrimson):
    1. `baseline`: spontaneous activity without extra VNC/DN drive.
    2. `p9_bolt`: bilateral `DNp09` (P9) + `DNg100` (BDN2) forward-walking stimulation.
    3. `p9_bdn`: bilateral `DNp09` + `BDN1-4` (Sapkal 2024) forward-walking recruitment.
    4. `steer_left`: `p9_bdn` tonic walk + left `DNa01` + `DNa02` steering asymmetry.
    5. `steer_right`: `p9_bdn` tonic walk + right `DNa01` + `DNa02` steering asymmetry.
    6. `mdn`: bilateral `MDN` backward-walking stimulation.
    7. `gf_escape`: bilateral `DNp01` (Giant Fiber) stimulation -> `TTMn`/`PSI` via `shakB`.
    8. `feco_t1l`: left front-leg (`LF` / T1L) FeCO proprioceptor stimulation -> ipsi vs contra reflex.
    """
    if c is None:
        c = connectome.infer_uncalled_nt(connectome.load())
    if p is None:
        p = lif.Params(gain=lif.NETWORK_GAIN)
    if calibrated:
        c = calibrate_vnc(c, p)
    atlas = VNCAtlas.of(c)

    p9_bolt = _union(atlas.dns["p9"].all, atlas.dns["bolt"].all)
    p9_bdn = _union(atlas.dns["p9"].all, atlas.dns["bdn_all"].all)
    steer_l = _union(atlas.dns["dna01"].left, atlas.dns["dna02"].left)
    steer_r = _union(atlas.dns["dna01"].right, atlas.dns["dna02"].right)
    mdn = atlas.dns["mdn"].all
    gf = atlas.dns["gf"].all
    feco_t1l = atlas.leg_proprio["LF"].all_proprio
    walk_hz = 0.75 * stim_hz

    protocols: list[tuple[str, tuple[lif.Stimulus, ...], float]] = [
        ("baseline", (), duration_ms),
        ("p9_bolt", (lif.Stimulus(p9_bolt, stim_hz, 0.0, duration_ms),), duration_ms),
        ("p9_bdn", (lif.Stimulus(p9_bdn, stim_hz, 0.0, duration_ms),), duration_ms),
        (
            "steer_left",
            (
                lif.Stimulus(p9_bdn, walk_hz, 0.0, duration_ms),
                lif.Stimulus(steer_l, stim_hz, 0.0, duration_ms),
            ),
            duration_ms,
        ),
        (
            "steer_right",
            (
                lif.Stimulus(p9_bdn, walk_hz, 0.0, duration_ms),
                lif.Stimulus(steer_r, stim_hz, 0.0, duration_ms),
            ),
            duration_ms,
        ),
        ("mdn", (lif.Stimulus(mdn, stim_hz, 0.0, duration_ms),), duration_ms),
        ("gf_escape", (lif.Stimulus(gf, min(stim_hz, 100.0), 0.0, 100.0),), 100.0),
        ("feco_t1l", (lif.Stimulus(feco_t1l, stim_hz, 0.0, duration_ms),), duration_ms),
    ]

    # Run a single Session with snapshot/restore so baseline settles only once (~1s total on GPU).
    sess = session.Session(c, p, seeds=(seed,))
    sess.run(20.0, (), record=atlas.record_cells)
    snap = sess.snapshot()
    results: dict[str, dict[str, float]] = {}
    try:
        for name, stims, ms in protocols:
            sess.restore(snap)
            t0 = sess.t_ms
            sp = sess.run(ms, stims, record=atlas.record_cells)[0]
            results[name] = _leg_rates(atlas, sp, t0, t0 + ms)
    finally:
        sess.state = None
        snap = ()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
    return results


def _print_report(atlas: VNCAtlas, audit: dict[str, dict[str, float]] | None = None) -> None:
    s = atlas.summary()
    print("=== MaleCNS v1.0 VNC Atlas ===")
    print(
        f"vnc_motor: {s['total_vnc_motors']} total | leg_mns: {s['total_leg_mns']} | "
        f"leg_proprio: {s['total_leg_proprio']} | leg_tactile: {s['total_leg_tactile']}"
    )
    print("\nLeg Motor Neurons (total; pos/neg counts per DOF):")
    hdr = "leg  tot  " + " ".join(f"{d[:8]:>9s}" for d in LEG_DOFS)
    print(" ", hdr)
    for leg in LEGS:
        row = s["leg_mns"][leg]
        cells = " ".join(f"{row['dofs'][d][0]:>4d}/{row['dofs'][d][1]:<4d}" for d in LEG_DOFS)
        print(f"  {leg:3s} {row['total']:4d}  {cells}")

    print("\nLeg Proprioceptors & Tactile Afferents:")
    print("  leg  prop  clawF clawE hookE hookF  club  o_co    hp    cs o_leg  tact")
    for leg in LEGS:
        r = s["leg_proprio"][leg]
        print(
            f"  {leg:3s}  {r['total_proprio']:4d}  "
            f"{r['claw_flex']:5d} {r['claw_ext']:5d} {r['hook_ext_vel']:5d} {r['hook_flex_vel']:5d} "
            f"{r['club_vel']:5d} {r['other_co']:5d} {r['hair_plate']:5d} {r['campaniform']:5d} "
            f"{r['other_leg_prop']:5d} {r['tactile']:5d}"
        )

    print("\nDescending Neurons & Non-Leg Motors (total / L / R):")
    for group_name, mapping in (("DNs", s["dns"]), ("Escape/Feeding", s["non_leg_motors"])):
        parts = [f"{k}={v['total']}({v['L']}L/{v['R']}R)" for k, v in mapping.items()]
        print(f"  {group_name}: {', '.join(parts)}")

    if audit is not None:
        print("\n=== GPU VNC Stimulation Audit (Hz) ===")
        print(
            "  protocol     all_leg    T1     T2     T3     LF     RF      L      R  coxaL  coxaR   TTMn    PSI"
        )
        for name, m in audit.items():
            print(
                f"  {name:12s} {m['all_leg']:7.2f} {m['T1']:6.2f} {m['T2']:6.2f} {m['T3']:6.2f} "
                f"{m['LF']:6.2f} {m['RF']:6.2f} {m['L']:6.2f} {m['R']:6.2f} "
                f"{m['coxa_L']:6.2f} {m['coxa_R']:6.2f} {m['TTMn']:6.2f} {m['PSI']:6.2f}"
            )


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect MaleCNS VNC atlas and run GPU VNC circuit audit.")
    ap.add_argument("--no-audit", action="store_true", help="Print atlas cell counts without GPU audit.")
    ap.add_argument(
        "--uncalibrated",
        action="store_true",
        help="Audit raw MaleCNS VNC without calibrate_vnc.",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stim-hz", type=float, default=200.0)
    ap.add_argument("--duration-ms", type=float, default=200.0)
    args = ap.parse_args()

    c = connectome.infer_uncalled_nt(connectome.load())
    atlas = VNCAtlas.of(c)
    audit = (
        None
        if args.no_audit
        else audit_vnc(
            c,
            seed=args.seed,
            stim_hz=args.stim_hz,
            duration_ms=args.duration_ms,
            calibrated=not args.uncalibrated,
        )
    )
    _print_report(atlas, audit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
