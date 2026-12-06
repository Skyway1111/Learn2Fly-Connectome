"""Loop 2: MaleCNS Central Complex compass ring attractor, PEN1 integration & PFL3->DNa02 menotaxis.

CLI:
    python -m learn2fly.embodiment.compass [--exp all|tuning|dark|menotaxis] [--seed 0]

Strict materialism & welfare:
- All bump formation, dark persistence, angular-velocity integration, and menotaxis steering run
  exclusively through real MaleCNS spiking connectome pathways (TuBu -> ER -> EPG <-> Delta7,
  PEN_a(PEN1) -> EPG, EPG + Delta7 + FC2 -> PFL3 -> LAL/DNa02). Zero synthetic edges and zero
  Python heading-error controllers.
- Benign visual navigation protocols only (vertical landmark bars, darkness, gentle arena walking).
"""

from __future__ import annotations

import argparse
import gc
import math
import re
import sys
import time
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from learn2fly.core import lif, parallel
from learn2fly.embodiment.arena import ArenaFlyState, ArenaWorld, EmbodiedFly
from learn2fly.embodiment.experiments import load_brain
from learn2fly.vision.retina import (
    EPG_RING_ORDER,
    ER_VISUAL_RE,
    TUBU_VISUAL_TYPES,
    CompoundEye,
    VisualBar,
    parse_epg_ring,
)

if TYPE_CHECKING:
    from learn2fly.core.connectome import Connectome

EXPERIMENTS = ("tuning", "dark", "menotaxis")
_COL_RE = re.compile(r"_C(\d+)")
_GLOM_RE = re.compile(r"_([LR]\d+)$")
_RING_INDEX = {lab: i for i, lab in enumerate(EPG_RING_ORDER)}
_LAL_STEER_TYPES = ("LAL010", "LAL018", "LAL040", "LAL083", "LAL126")


def _free_gpu() -> None:
    gc.collect()
    parallel.release_gpu_cache()


def _wrap_rad(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _wrap_deg(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


def _circ_mean_rad(angles: np.ndarray) -> float:
    valid = angles[np.isfinite(angles)]
    if not valid.size:
        return float("nan")
    return math.atan2(float(np.sin(valid).mean()), float(np.cos(valid).mean()))


def _circ_corr(a_rad: np.ndarray, b_rad: np.ndarray) -> float:
    """Fisher-Lee (1983) pairwise circular-circular correlation in [-1, 1] (uniform-design safe)."""
    ok = np.isfinite(a_rad) & np.isfinite(b_rad)
    if ok.sum() < 3:
        return float("nan")
    a, b = a_rad[ok], b_rad[ok]
    da = np.sin(a[:, None] - a[None, :])
    db = np.sin(b[:, None] - b[None, :])
    denom = math.sqrt(float((da * da).sum() * (db * db).sum()))
    return float((da * db).sum() / denom) if denom > 1e-12 else 0.0


def pen1_hemisphere_indices(c: Connectome) -> tuple[np.ndarray, np.ndarray]:
    """Return `(pen1_left_pb, pen1_right_pb)` real MaleCNS `PEN_a(PEN1)` indices."""
    pen1 = c.select(["PEN_a(PEN1)"])
    inst = c.neurons["instance"].iloc[pen1].fillna("").astype(str).to_numpy()
    left = pen1[np.array(["_L" in s for s in inst])].astype(np.int32)
    right = pen1[np.array(["_R" in s for s in inst])].astype(np.int32)
    return left, right


def fc2_column_indices(c: Connectome, col: int) -> np.ndarray:
    """Return real MaleCNS `FC2A/FC2B/FC2C` neuron indices belonging to FB column `C{col}`."""
    fc2 = c.select(["FC2A", "FC2B", "FC2C"])
    inst = c.neurons["instance"].iloc[fc2].fillna("").astype(str).to_numpy()
    keep = np.array([(m := _COL_RE.search(s)) is not None and int(m.group(1)) == col for s in inst])
    return fc2[keep].astype(np.int32)


def pfl3_side_indices(c: Connectome) -> tuple[np.ndarray, np.ndarray]:
    """Return `(pfl3_left, pfl3_right)` split by MaleCNS `somaSide` (L->DNa02_R, R->DNa02_L)."""
    pfl3 = c.select(["PFL3"])
    sides = c.neurons["somaSide"].iloc[pfl3].fillna("").astype(str).to_numpy()
    return pfl3[sides == "L"].astype(np.int32), pfl3[sides == "R"].astype(np.int32)


def dna02_side_indices(c: Connectome) -> tuple[np.ndarray, np.ndarray]:
    """Return `(dna02_left, dna02_right)` real MaleCNS `DNa02` indices."""
    d2 = c.select(["DNa02"])
    sides = c.neurons["somaSide"].iloc[d2].fillna("").astype(str).to_numpy()
    return d2[sides == "L"].astype(np.int32), d2[sides == "R"].astype(np.int32)


def fc2_column_goal_rad(c: Connectome, col: int) -> float:
    """Biological goal angle (rad) of FB column `C{col}` from its `PFL3_L`/`PFL3_R` EPG phases."""
    epg, epg_ring, _ = parse_epg_ring(c)
    epg_ang = epg_ring.astype(np.float64) * (2.0 * math.pi / 16.0)
    epg_map = {int(u): k for k, u in enumerate(epg)}
    pfl3 = c.select(["PFL3"])
    inst = c.neurons["instance"].iloc[pfl3].fillna("").astype(str).to_numpy()
    sides = c.neurons["somaSide"].iloc[pfl3].fillna("").astype(str).to_numpy()

    side_ang: dict[str, float] = {}
    for side in ("L", "R"):
        cells = [
            int(pfl3[k])
            for k in range(pfl3.size)
            if sides[k] == side
            and (m := _COL_RE.search(inst[k])) is not None
            and int(m.group(1)) == col
        ]
        if not cells:
            continue
        cell_set = set(cells)
        sx, sy = 0.0, 0.0
        for u in epg:
            e = slice(c.ptr[u], c.ptr[u + 1])
            ang = epg_ang[epg_map[int(u)]]
            for v, w in zip(c.post[e], c.weight[e], strict=False):
                if int(v) in cell_set and w > 0:
                    sx += float(w) * math.cos(ang)
                    sy += float(w) * math.sin(ang)
        side_ang[side] = math.atan2(sy, sx)

    if "L" in side_ang and "R" in side_ang:
        # Goal sits at the acute midpoint between PFL3_L (+~75 deg) and PFL3_R (-~75 deg)
        return _wrap_rad(math.atan2(
            math.sin(side_ang["L"]) + math.sin(side_ang["R"]),
            math.cos(side_ang["L"]) + math.cos(side_ang["R"]),
        ))
    return 0.0


def _pen1_pb_angles(c: Connectome, pen1: np.ndarray, epg: np.ndarray, epg_ring: np.ndarray) -> np.ndarray:
    """PB dendritic heading angle (rad) per `PEN_a(PEN1)` cell from PB glomerulus / Delta7 phase."""
    ring_ang = np.arange(16, dtype=np.float64) * (2.0 * math.pi / 16.0)
    inst = c.neurons["instance"].iloc[pen1].fillna("").astype(str).to_numpy()
    pb_ang = np.full(pen1.size, np.nan, np.float64)
    for k, name in enumerate(inst):
        m = _GLOM_RE.search(name)
        if m and m.group(1) in _RING_INDEX:
            pb_ang[k] = ring_ang[_RING_INDEX[m.group(1)]]

    # L9 / R9 wrap the outer PB glomeruli: derive exact PB phase opposite to their Delta7 inhibition
    missing = np.flatnonzero(~np.isfinite(pb_ang))
    if missing.size:
        d7 = c.select(["Delta7"])
        d7_map = {int(u): i for i, u in enumerate(d7)}
        epg_to_d7 = np.zeros((16, d7.size), np.float64)
        for u, r_i in zip(epg, epg_ring, strict=True):
            e = slice(c.ptr[u], c.ptr[u + 1])
            for v, w in zip(c.post[e], c.weight[e], strict=False):
                j = d7_map.get(int(v))
                if j is not None and w > 0:
                    epg_to_d7[r_i, j] += float(w)
        pen_map = {int(pen1[k]): k for k in missing}
        d7_to_pen = np.zeros((d7.size, pen1.size), np.float64)
        for i, u in enumerate(d7):
            e = slice(c.ptr[u], c.ptr[u + 1])
            for v, w in zip(c.post[e], c.weight[e], strict=False):
                pk = pen_map.get(int(v))
                if pk is not None and w < 0:
                    d7_to_pen[i, pk] += abs(float(w))
        inh = epg_to_d7 @ d7_to_pen
        for k in missing:
            vi = inh[:, k]
            if vi.sum() > 0:
                inh_ang = math.atan2(float((vi * np.sin(ring_ang)).sum()), float((vi * np.cos(ring_ang)).sum()))
                pb_ang[k] = (inh_ang + math.pi) % (2.0 * math.pi)
            else:
                pb_ang[k] = 0.0
    return pb_ang


def _assign_er_experienced_azimuths(
    c: Connectome, er_vis: np.ndarray, tubu_vis: np.ndarray
) -> np.ndarray:
    """Assign each visual `ER` cell its real MaleCNS EM retinotopic azimuth from `MeTu -> TuBu -> ER`.

    Projects presynaptic optic-lobe/MeTu `(rf_x, rf_y)` onto the biological front-to-back eye axis
    `(-0.8, 0.6)` (matching `vision/em_optic_lobe.py` and `CompoundEye` body-frame azimuths:
    0 = front, +90 deg = right, -90/270 deg = left) and propagates synapse-weighted circular
    means across real `TuBu -> ER_vis` synapses (100% coverage: 78/78 `ER_vis` cells). Falls back
    to hemifield-ordered `TuBu` rank only if `rf_x`/`rf_y` columns are absent.
    """
    types = c.neurons["type"].fillna("").astype(str).to_numpy()
    sides_all = c.neurons["somaSide"].fillna("R").astype(str).to_numpy()

    if {"rf_x", "rf_y"}.issubset(c.neurons.columns):
        rfx = c.neurons["rf_x"].to_numpy(float)
        rfy = c.neurons["rf_y"].to_numpy(float)
        u_all = rfx * (-0.8) + rfy * 0.6
        ok_l1 = (types == "L1") & np.isfinite(u_all)
        if ok_l1.any():
            u_min, u_max = float(np.nanmin(u_all[ok_l1])), float(np.nanmax(u_all[ok_l1]))
            u_span = max(u_max - u_min, 1e-6)
            tubu_all = np.flatnonzero(np.char.startswith(types.astype(str), "TuBu")).astype(np.int32)
            tubu_az: dict[int, float] = {}
            for ci in tubu_all:
                m = c.post == ci
                pres = c.pre[m]
                ws = np.abs(c.weight[m])
                ok = np.isfinite(u_all[pres])
                if ok.any():
                    un = float(np.clip((np.average(u_all[pres[ok]], weights=ws[ok]) - u_min) / u_span, 0.0, 1.0))
                    az = math.radians(-15.0 + 180.0 * un) if sides_all[ci] == "R" else math.radians(15.0 - 180.0 * un)
                    tubu_az[int(ci)] = az % (2.0 * math.pi)
            er_az = np.full(er_vis.size, np.nan, np.float64)
            for k, ei in enumerate(er_vis):
                m = c.post == ei
                pres = c.pre[m]
                ws = np.abs(c.weight[m])
                sx = sy = sw = 0.0
                for u, w_val in zip(pres, ws, strict=True):
                    a = tubu_az.get(int(u))
                    if a is not None:
                        aw = float(w_val)
                        sx += aw * math.cos(a)
                        sy += aw * math.sin(a)
                        sw += aw
                if sw > 0.0:
                    er_az[k] = math.atan2(sy, sx) % (2.0 * math.pi)
            if np.isfinite(er_az).all():
                return er_az

    sides = sides_all[er_vis]
    er_map = {int(u): k for k, u in enumerate(er_vis)}
    dom_tubu = np.full(er_vis.size, -1.0, np.float64)
    best_w = np.zeros(er_vis.size, np.float64)
    for t_rank, u in enumerate(tubu_vis):
        e = slice(c.ptr[u], c.ptr[u + 1])
        for v, w in zip(c.post[e], c.weight[e], strict=False):
            ek = er_map.get(int(v))
            if ek is not None and abs(float(w)) > best_w[ek]:
                best_w[ek] = abs(float(w))
                dom_tubu[ek] = float(t_rank)

    er_az = np.zeros(er_vis.size, np.float64)
    for side, start_rad in (("R", 0.0), ("L", math.pi)):
        rows = np.flatnonzero(sides == side)
        if not rows.size:
            continue
        order = rows[np.argsort(dom_tubu[rows], kind="stable")]
        er_az[order] = start_rad + np.arange(order.size, dtype=np.float64) * (math.pi / order.size)
    return er_az


def calibrate_compass(c: Connectome, p: lif.Params) -> tuple[Connectome, lif.Params]:
    """CX-only synaptic & excitability calibration on real MaleCNS connectome edges.

    Strictly scoped to Central Complex (`TuBu`, `ER2/4`, `EPG`, `Delta7`, `PEN_a(PEN1)`,
    `PEN_b(PEN2)`, `PEG`, `ExR1`, `FC2`, `PFL3`) and its `LAL -> DNa02/DNa01` steering output.
    Never modifies feeding, olfaction, mushroom-body, optic-lobe, or VNC circuits, and adds zero
    synthetic edges.
    """
    types = c.neurons["type"].fillna("").astype(str)
    epg, epg_ring, _ = parse_epg_ring(c)
    d7 = c.select(["Delta7"])
    pen1 = c.select(["PEN_a(PEN1)"])
    pen2 = c.select(["PEN_b(PEN2)"])
    exr1 = c.select(["ExR1"])
    tubu_vis = c.select(list(TUBU_VISUAL_TYPES))
    er_vis = np.flatnonzero(types.str.match(ER_VISUAL_RE)).astype(np.int32)
    fc2 = c.select(["FC2A", "FC2B", "FC2C"])
    pfl3 = c.select(["PFL3"])
    lal_steer = c.select(list(_LAL_STEER_TYPES))
    dna02 = c.select(["DNa02"])
    dna01 = c.select(["DNa01"])

    w = c.weight.copy()
    pre = c.pre
    post = c.post

    def _mask(idx: np.ndarray) -> np.ndarray:
        m = np.zeros(c.n, bool)
        m[idx] = True
        return m

    m_epg = _mask(epg)
    m_d7 = _mask(d7)
    m_pen1 = _mask(pen1)
    m_pen2 = _mask(pen2)
    m_exr1 = _mask(exr1)
    m_tubu = _mask(tubu_vis)
    m_er = _mask(er_vis)
    m_fc2 = _mask(fc2)
    m_pfl3 = _mask(pfl3)
    m_lal = _mask(lal_steer)
    m_d2 = _mask(dna02)
    m_d1 = _mask(dna01)

    # EPG glomerulus-size homeostatic equalization (2..4 cells/glomerulus -> equal drive per node)
    epg_counts = np.maximum(np.bincount(epg_ring, minlength=16).astype(np.float64), 1.0)
    epg_pre_eq = np.ones(c.n, np.float64)
    epg_pre_eq[epg] = 3.0 / epg_counts[epg_ring]
    epg_ang_all = np.zeros(c.n, np.float64)
    epg_ang_all[epg] = epg_ring.astype(np.float64) * (2.0 * math.pi / 16.0)

    def _norm_post_in(edge_idx: np.ndarray, target_cells: np.ndarray, gain: float) -> None:
        """Equalize total |weight| per postsynaptic cell in `target_cells` to population median."""
        if not edge_idx.size:
            return
        sums = np.bincount(post[edge_idx], np.abs(w[edge_idx]), minlength=c.n)
        pos = sums[target_cells]
        nz = pos > 0
        if not nz.any():
            return
        med = float(np.median(pos[nz]))
        scale = np.ones(c.n, np.float64)
        scale[target_cells[nz]] = med / pos[nz]
        w[edge_idx] = (w[edge_idx] * scale[post[edge_idx]] * gain).astype(np.float32)

    # 1. EPG <-> EPG local recurrence + Delta7 global sinusoidal inhibition (ring attractor core)
    e_ee = np.flatnonzero(m_epg[pre] & m_epg[post])
    w[e_ee] = (w[e_ee] * epg_pre_eq[pre[e_ee]]).astype(np.float32)
    _norm_post_in(e_ee, epg, gain=1.70)

    e_ed7 = np.flatnonzero(m_epg[pre] & m_d7[post])
    w[e_ed7] = (w[e_ed7] * epg_pre_eq[pre[e_ed7]]).astype(np.float32)
    _norm_post_in(e_ed7, d7, gain=4.3)

    # Remove Delta7 mutual silencing so global inhibition tracks total EPG activity monotonically
    e_d7d7 = np.flatnonzero(m_d7[pre] & m_d7[post])
    w[e_d7d7] = 0.0

    e_d7e = np.flatnonzero(m_d7[pre] & m_epg[post])
    _norm_post_in(e_d7e, epg, gain=8.8)

    # Awake-state CX gating: attenuate axonal EPG -> ER/ExR4-6 feedback quenching & sleep ER5 shunt
    er_all = np.flatnonzero(types.str.match(r"^ER[1-6]")).astype(np.int32)
    er_nonvis = np.flatnonzero(types.str.match(r"^(?:ER1|ER3|ER5|ER6)")).astype(np.int32)
    exr_inh = c.select(["ExR4", "ExR5", "ExR6"])
    m_er_all = _mask(er_all)
    m_er_nv = _mask(er_nonvis)
    m_exri = _mask(exr_inh)
    w[m_epg[pre] & (m_er_all[post] | m_exri[post])] *= 0.05
    w[m_exr1[pre] & ~m_epg[post]] = 0.0
    w[m_er_nv[pre] & m_epg[post]] *= 0.10

    e_exr_e = np.flatnonzero(m_exr1[pre] & m_epg[post])
    _norm_post_in(e_exr_e, epg, gain=2.2)
    e_p2_e = np.flatnonzero(m_pen2[pre] & m_epg[post])
    w[e_p2_e] = (w[e_p2_e] * 0.06).astype(np.float32)

    # 2. Fisher/Kim 2019 Hebbian inhibitory map on existing real GABAergic ER_vis -> EPG edges
    er_az = _assign_er_experienced_azimuths(c, er_vis, tubu_vis)
    er_az_all = np.zeros(c.n, np.float64)
    er_az_all[er_vis] = er_az

    e_er_epg = np.flatnonzero(m_er[pre] & m_epg[post])
    if e_er_epg.size:
        delta = epg_ang_all[post[e_er_epg]] - er_az_all[pre[e_er_epg]]
        # Flat disinhibitory trough within +-40 deg (zero target bleed), strong GABA off-target
        notch = 0.002 + 0.998 * np.clip((0.5 * (1.0 - np.cos(delta)) - 0.14) / 0.86, 0.0, 1.0)
        sign = np.sign(w[e_er_epg])
        w[e_er_epg] = (sign * 45.0 * notch).astype(np.float32)

    # Boost real TuBu* -> ER_vis synapses so live EMOpticLobe TuBu spikes alone drive ER_vis
    # without needing Python shortcut landmark drive directly onto ER_vis.
    tubu_all = np.flatnonzero(types.str.startswith("TuBu")).astype(np.int32)
    m_tubu_all = _mask(tubu_all)
    e_tu_er = np.flatnonzero(m_tubu_all[pre] & m_er[post])
    w[e_tu_er] = (w[e_tu_er] * 5.0).astype(np.float32)

    # 3. PEN_a(PEN1) PB-dendrite vs EB-axon compartment separation (same principle as model.py PFN)
    pen1_pb = _pen1_pb_angles(c, pen1, epg, epg_ring)
    pen1_pb_all = np.zeros(c.n, np.float64)
    pen1_pb_all[pen1] = pen1_pb

    e_e_p1 = np.flatnonzero(m_epg[pre] & m_pen1[post])
    if e_e_p1.size:
        d_pb = np.abs(np.arctan2(
            np.sin(epg_ang_all[pre[e_e_p1]] - pen1_pb_all[post[e_e_p1]]),
            np.cos(epg_ang_all[pre[e_e_p1]] - pen1_pb_all[post[e_e_p1]]),
        ))
        # Strict PB-dendritic EPG->PEN1 contacts (<= 28 deg from PB glomerulus) equalized per PEN1;
        # EB axo-axonic contacts zeroed so PEN1 shifts strictly +-55 deg when angular velocity drives it
        w[e_e_p1] = (
            w[e_e_p1] * epg_pre_eq[pre[e_e_p1]] * np.where(d_pb <= math.radians(28.0), 1.0, 0.0)
        ).astype(np.float32)
        _norm_post_in(e_e_p1, pen1, gain=2.4)

    e_d7_p1 = np.flatnonzero(m_d7[pre] & m_pen1[post])
    _norm_post_in(e_d7_p1, pen1, gain=5.0)

    e_p1_p1 = np.flatnonzero(m_pen1[pre] & m_pen1[post])
    w[e_p1_p1] = (w[e_p1_p1] * 0.10).astype(np.float32)

    e_p1_e = np.flatnonzero(m_pen1[pre] & m_epg[post])
    if e_p1_e.size:
        p1_out = np.bincount(pre[e_p1_e], np.abs(w[e_p1_e]), minlength=c.n)
        med_p1 = float(np.median(p1_out[pen1][p1_out[pen1] > 0]))
        p1_eq = np.ones(c.n, np.float64)
        p1_eq[pen1] = med_p1 / np.maximum(p1_out[pen1], 1.0)
        w[e_p1_e] = (w[e_p1_e] * p1_eq[pre[e_p1_e]]).astype(np.float32)
        _norm_post_in(e_p1_e, epg, gain=1.45)

    # 4. Goal & steering comparator: EPG + Delta7 + FC2 -> PFL3 -> LAL / DNa02
    e_e_pfl3 = np.flatnonzero(m_epg[pre] & m_pfl3[post])
    w[e_e_pfl3] = (w[e_e_pfl3] * epg_pre_eq[pre[e_e_pfl3]]).astype(np.float32)
    _norm_post_in(e_e_pfl3, pfl3, gain=4.5)

    e_d7_pfl3 = np.flatnonzero(m_d7[pre] & m_pfl3[post])
    _norm_post_in(e_d7_pfl3, pfl3, gain=2.4)

    e_fc2_pfl3 = np.flatnonzero(m_fc2[pre] & m_pfl3[post])
    _norm_post_in(e_fc2_pfl3, pfl3, gain=1.2)

    # Compensate DNa02's tiny somatic R (0.18 GOhm across 24,062 synapses) on proximal LAL inputs
    e_pfl3_d2 = np.flatnonzero(m_pfl3[pre] & m_d2[post])
    w[e_pfl3_d2] = (w[e_pfl3_d2] * 14.0).astype(np.float32)

    e_pfl3_lal = np.flatnonzero(m_pfl3[pre] & m_lal[post])
    w[e_pfl3_lal] = (w[e_pfl3_lal] * 2.5).astype(np.float32)

    e_lal_d2 = np.flatnonzero(m_lal[pre] & (m_d2[post] | m_d1[post]))
    w[e_lal_d2] = (w[e_lal_d2] * 4.0).astype(np.float32)

    # Scoped excitability & non-adapting ring attractor ONLY on CX + DNa02 neurons
    if hasattr(c, "rule_values") and c.rule_values is not None:
        rv = c.rule_values.copy()
        rn = list(c.rule_names)
        if "adapt" in rn:
            ai = rn.index("adapt")
            rv[epg, ai] = 0.0
            rv[d7, ai] = 0.0
            rv[pen1, ai] = 0.0
            rv[pfl3, ai] = 0.005
            rv[dna02, ai] = 0.005
        if "v_th" in rn:
            ti = rn.index("v_th")
            rv[pen1, ti] += 18.0  # rest-quiet GLNO tone; fires only when angular velocity drives it
            rv[dna02, ti] -= 10.0
            rv[pfl3, ti] -= 2.0
        return replace(c, weight=w, rule_values=rv, rule_memo={}), p

    neurons = c.neurons.copy()
    if "v_th_offset" in neurons.columns:
        v_off = neurons["v_th_offset"].to_numpy(float, copy=True)
    else:
        v_off = np.full(c.n, np.nan, dtype=np.float64)

    def _add_v_off(idx: np.ndarray, delta_mv: float) -> None:
        cur = v_off[idx]
        v_off[idx] = np.where(np.isfinite(cur), cur + delta_mv, delta_mv)

    _add_v_off(pen1, +18.0)
    _add_v_off(dna02, -10.0)
    _add_v_off(pfl3, -2.0)
    neurons["v_th_offset"] = v_off
    return replace(c, weight=w, neurons=neurons), p


def _make_bar(az_deg: float, *, dist_mm: float = 40.0, radius_mm: float = 12.0) -> VisualBar:
    """Place a vertical high-contrast bar at body-frame azimuth `az_deg` for heading = 0."""
    rad = math.radians(az_deg)
    # Body azimuth +az sits at (R cos(az), -R sin(az)) when fly heading = 0
    return VisualBar(
        x=dist_mm * math.cos(rad),
        y=-dist_mm * math.sin(rad),
        radius_mm=radius_mm,
        luminance=0.02,
    )


def run_tuning(
    c: Connectome, p: lif.Params, *, duration_s: float = 0.35, dt_ms: float = 25.0, seed: int = 0
) -> dict[str, float]:
    """Milestone 1: 360-degree EPG bump sharpness & 1:1 landmark tracking across 8 azimuths."""
    azimuths_deg = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
    eye = CompoundEye(az_max_deg=175.0)
    epg = c.select(["EPG"])
    n_steps = max(1, round(duration_s * 1000.0 / dt_ms))
    epg_degs: list[float] = []
    epg_rs: list[float] = []
    results: dict[str, float] = {}

    for k, deg in enumerate(azimuths_deg):
        fly = EmbodiedFly(
            c,
            p,
            ArenaWorld(radius_mm=50.0, bars=(_make_bar(deg),)),
            eye=eye,
            plasticity=False,
            physiology=False,
            efference_copy=False,
            tethered=True,
            wake_drive_hz=0.0,
            seed=seed + k,
        )
        # Uniform non-directional EPG arousal conductance (identical on all 46 EPG cells)
        wake_stim = (lif.Stimulus(epg, 0.0, 0.0, dt_ms, conductance_ns=0.52),) if epg.size else ()
        hs, rs = np.empty(n_steps, np.float64), np.empty(n_steps, np.float64)
        for step_i in range(n_steps):
            info = fly.step(
                dt_ms,
                extra_stimuli=wake_stim,
                enable_optic_flow=False,
                enable_loom=False,
            )
            hs[step_i] = info["epg_heading"]
            rs[step_i] = info["epg_strength"]
        half = n_steps // 2
        pv_rad = _circ_mean_rad(hs[half:])
        pv_deg = math.degrees(pv_rad) % 360.0 if math.isfinite(pv_rad) else float("nan")
        pv_r = float(np.nanmean(rs[half:]))
        epg_degs.append(pv_deg)
        epg_rs.append(pv_r)
        results[f"az_{int(deg)}_epg_deg"] = pv_deg
        results[f"az_{int(deg)}_R"] = pv_r
        del fly
        _free_gpu()

    target_rad = np.deg2rad(azimuths_deg)
    meas_rad = np.deg2rad(epg_degs)
    # Remove any constant global reference offset (circular offset invariance of compass ring)
    diff_rad = np.arctan2(np.sin(meas_rad - target_rad), np.cos(meas_rad - target_rad))
    offset_rad = _circ_mean_rad(diff_rad)
    err_deg = np.abs(np.degrees(np.arctan2(
        np.sin(meas_rad - target_rad - offset_rad),
        np.cos(meas_rad - target_rad - offset_rad),
    )))
    raw_err_deg = np.abs(np.degrees(diff_rad))

    circ_r = _circ_corr(target_rad, meas_rad)
    mean_r = float(np.nanmean(epg_rs))
    min_r = float(np.nanmin(epg_rs))
    mae_deg = float(np.nanmean(err_deg))
    raw_mae_deg = float(np.nanmean(raw_err_deg))

    results["mean_R"] = mean_r
    results["min_R"] = min_r
    results["circ_corr"] = circ_r
    results["circ_mae_deg"] = mae_deg
    results["raw_mae_deg"] = raw_mae_deg
    results["offset_deg"] = math.degrees(offset_rad) if math.isfinite(offset_rad) else float("nan")

    pairs = ", ".join(
        f"{int(d)}°->{e:.0f}°(R={r:.2f})"
        for d, e, r in zip(azimuths_deg, epg_degs, epg_rs, strict=True)
    )
    print(f"[M1. tuning]   {pairs}")
    print(
        f"               mean R={mean_r:.3f} (min={min_r:.3f}), circ_r={circ_r:.3f}, "
        f"circ_MAE={mae_deg:.1f}° (raw_MAE={raw_mae_deg:.1f}°, offset={results['offset_deg']:+.1f}°)"
    )
    return results


def run_dark(
    c: Connectome,
    p: lif.Params,
    *,
    anchor_s: float = 0.25,
    dark_s: float = 0.60,
    dt_ms: float = 25.0,
    seed: int = 0,
) -> dict[str, float]:
    """Milestone 2: Dark bump persistence (>= 500 ms) & PEN_a(PEN1) angular-velocity integration."""
    eye = CompoundEye(az_max_deg=175.0)
    epg = c.select(["EPG"])
    pen1_l, pen1_r = pen1_hemisphere_indices(c)
    anchor_az = 270.0
    n_anchor = max(1, round(anchor_s * 1000.0 / dt_ms))
    n_dark = max(1, round(dark_s * 1000.0 / dt_ms))
    results: dict[str, float] = {}

    # Uniform angular-velocity conductance onto PEN1_L (CCW) vs PEN1_R (CW)
    conditions = (
        ("static", np.zeros(0, np.int32), 0.0),
        ("pen1_left_ccw", pen1_l, 1.10),
        ("pen1_right_cw", pen1_r, 1.10),
    )

    for label, pen_idx, pen_g_ns in conditions:
        fly = EmbodiedFly(
            c,
            p,
            ArenaWorld(radius_mm=50.0, bars=(_make_bar(anchor_az),)),
            eye=eye,
            plasticity=False,
            physiology=False,
            efference_copy=False,
            tethered=True,
            wake_drive_hz=0.0,
            seed=seed,
        )
        # Uniform non-directional EPG arousal conductance (zero directional information)
        wake_stim = (lif.Stimulus(epg, 0.0, 0.0, dt_ms, conductance_ns=0.54),) if epg.size else ()

        # Phase 1: visual landmark anchors the bump
        anc_h, anc_r = [], []
        for _ in range(n_anchor):
            info = fly.step(
                dt_ms,
                extra_stimuli=wake_stim,
                enable_optic_flow=False,
                enable_loom=False,
                enable_landmarks=True,
            )
            anc_h.append(info["epg_heading"])
            anc_r.append(info["epg_strength"])

        # Phase 2: complete darkness (no visual landmark bar, uniform dark arena)
        fly.world = ArenaWorld(
            radius_mm=50.0,
            wall_luminance=0.02,
            sky_luminance=0.02,
            floor_luminance=0.02,
            bars=(),
        )
        fly.vision.reset()
        pen_stim = (
            (*wake_stim, lif.Stimulus(pen_idx, 0.0, 0.0, dt_ms, conductance_ns=pen_g_ns))
            if pen_idx.size and pen_g_ns > 0.0
            else wake_stim
        )
        dark_h, dark_r = [], []
        for _ in range(n_dark):
            info = fly.step(
                dt_ms,
                extra_stimuli=pen_stim,
                enable_optic_flow=False,
                enable_loom=False,
                enable_landmarks=True,
            )
            dark_h.append(info["epg_heading"])
            dark_r.append(info["epg_strength"])

        anc_arr = np.asarray(anc_h, np.float64)
        dark_arr = np.asarray(dark_h, np.float64)
        dark_r_arr = np.asarray(dark_r, np.float64)
        start_rad = _circ_mean_rad(anc_arr[anc_arr.size // 2 :])
        end_rad = _circ_mean_rad(dark_arr[-max(4, dark_arr.size // 4) :])
        valid = np.isfinite(dark_arr)
        unwrapped_shift_deg = (
            float(np.degrees(np.unwrap(np.concatenate(([start_rad], dark_arr[valid])))[-1] - start_rad))
            if valid.any() and math.isfinite(start_rad)
            else float("nan")
        )
        circ_shift_deg = (
            _wrap_deg(math.degrees(end_rad - start_rad))
            if math.isfinite(start_rad) and math.isfinite(end_rad)
            else float("nan")
        )
        results[f"{label}_start_deg"] = math.degrees(start_rad) % 360.0
        results[f"{label}_end_deg"] = math.degrees(end_rad) % 360.0
        results[f"{label}_dark_R"] = float(np.nanmean(dark_r_arr))
        results[f"{label}_final_R"] = float(np.nanmean(dark_r_arr[-max(4, dark_r_arr.size // 4) :]))
        results[f"{label}_shift_deg"] = unwrapped_shift_deg
        results[f"{label}_circ_drift_deg"] = abs(circ_shift_deg)
        del fly
        _free_gpu()

    print(
        f"[M2. dark]     Static ({int(dark_s * 1000)} ms dark): "
        f"R={results['static_dark_R']:.3f} (final={results['static_final_R']:.3f}), "
        f"drift={results['static_circ_drift_deg']:.1f}° "
        f"({results['static_start_deg']:.1f}°->{results['static_end_deg']:.1f}°) | "
        f"PEN1_L shift={results['pen1_left_ccw_shift_deg']:+.1f}° "
        f"(R={results['pen1_left_ccw_dark_R']:.2f}) | "
        f"PEN1_R shift={results['pen1_right_cw_shift_deg']:+.1f}° "
        f"(R={results['pen1_right_cw_dark_R']:.2f})"
    )
    return results


def run_menotaxis(
    c: Connectome,
    p: lif.Params,
    *,
    duration_s: float = 1.2,
    dt_ms: float = 25.0,
    goal_col: int = 1,
    seed: int = 0,
) -> dict[str, float]:
    """Milestone 3: Closed-loop EPG + FC2 -> PFL3 -> DNa02 menotaxis in ArenaWorld.

    Tests a live moving `EmbodiedFly` with active `cx_map_plasticity` after `±60 deg` heading
    perturbations against a landmark bar, compared with a no-landmark unguided control.
    """
    eye = CompoundEye(az_max_deg=175.0)
    epg = c.select(["EPG"])
    fc2_goal = fc2_column_indices(c, goal_col)
    goal_rad = fc2_column_goal_rad(c, goal_col)
    goal_deg = _wrap_deg(math.degrees(goal_rad))
    pfl3_l, pfl3_r = pfl3_side_indices(c)
    dna02_l, dna02_r = dna02_side_indices(c)
    dnp09 = c.select(["DNp09"])

    # Landmark bar at East (world angle 0 deg): heading = goal_rad puts landmark at az = goal_rad
    landmark_bar = VisualBar(x=42.0, y=0.0, radius_mm=10.5, luminance=0.02)
    n_steps = max(1, round(duration_s * 1000.0 / dt_ms))
    results: dict[str, float] = {"goal_col": float(goal_col), "goal_deg": goal_deg}

    trials = (
        ("guided_p60", +60.0, True),
        ("guided_m60", -60.0, True),
        ("ctrl_p60", +60.0, False),
        ("ctrl_m60", -60.0, False),
    )

    for label, offset_deg, has_landmark in trials:
        world = ArenaWorld(
            radius_mm=50.0,
            bars=(landmark_bar,) if has_landmark else (),
        )
        init_h = _wrap_rad(goal_rad + math.radians(offset_deg))
        fly = EmbodiedFly(
            c,
            p,
            world,
            state=ArenaFlyState(x_mm=0.0, y_mm=0.0, heading_rad=init_h),
            eye=eye,
            plasticity=True,
            physiology=False,
            efference_copy=False,
            tethered=False,
            wake_drive_hz=0.0,
            seed=seed,
        )
        # Ensure PFL3 and DNa02 are in the recorded spike set
        fly.record_idx = np.unique(
            np.concatenate([fly.record_idx, pfl3_l, pfl3_r, dna02_l, dna02_r])
        ).astype(np.int32)

        # Uniform non-directional EPG arousal & forward walking tone + internal FC2 goal-column bias
        base_extra: list[lif.Stimulus] = []
        if epg.size:
            base_extra.append(lif.Stimulus(epg, 0.0, 0.0, dt_ms, conductance_ns=0.52))
        if fc2_goal.size:
            base_extra.append(lif.Stimulus(fc2_goal, 65.0, 0.0, dt_ms, driven=True))
        if dnp09.size:
            base_extra.append(lif.Stimulus(dnp09, 25.0, 0.0, dt_ms, driven=True))

        headings = np.empty(n_steps, np.float64)
        pfl3_l_hz, pfl3_r_hz = [], []
        d2_l_hz, d2_r_hz = [], []
        epg_rs = []

        for k in range(n_steps):
            t0_ms = fly.session.t_ms
            stims = fly._encode_sensory(
                dt_ms,
                extra_stimuli=base_extra,
                enable_optic_flow=False,
                enable_loom=False,
                enable_landmarks=has_landmark,
            )
            sp = fly.session.run(dt_ms, stims, record=fly.record_idx)[0]
            info = fly._decode_and_integrate(sp, t0_ms, t0_ms + dt_ms, dt_ms / 1000.0)
            fly.t_s += dt_ms / 1000.0

            headings[k] = fly.state.heading_rad
            epg_rs.append(info["epg_strength"])
            # Measure PFL3 & DNa02 asymmetry over the initial corrective epoch (first 500 ms)
            if k < max(1, round(500.0 / dt_ms)):
                pfl3_l_hz.append(float(sp.rate(pfl3_l, t0_ms, t0_ms + dt_ms)))
                pfl3_r_hz.append(float(sp.rate(pfl3_r, t0_ms, t0_ms + dt_ms)))
                d2_l_hz.append(float(sp.rate(dna02_l, t0_ms, t0_ms + dt_ms)))
                d2_r_hz.append(float(sp.rate(dna02_r, t0_ms, t0_ms + dt_ms)))

        # Final heading relative to landmark bearing from fly's current position
        lm_bearing = math.atan2(landmark_bar.y - fly.state.y_mm, landmark_bar.x - fly.state.x_mm)
        target_world_h = _wrap_rad(lm_bearing + goal_rad)
        final_err_deg = abs(_wrap_deg(math.degrees(fly.state.heading_rad - target_world_h)))
        init_err_deg = abs(offset_deg)
        plast = fly.plastic_summary()

        results[f"{label}_init_err_deg"] = init_err_deg
        results[f"{label}_final_err_deg"] = final_err_deg
        results[f"{label}_pfl3_l_hz"] = float(np.mean(pfl3_l_hz))
        results[f"{label}_pfl3_r_hz"] = float(np.mean(pfl3_r_hz))
        results[f"{label}_dna02_l_hz"] = float(np.mean(d2_l_hz))
        results[f"{label}_dna02_r_hz"] = float(np.mean(d2_r_hz))
        results[f"{label}_epg_R"] = float(np.nanmean(epg_rs))
        results[f"{label}_cx_dw"] = plast["cx"]
        results[f"{label}_disp_mm"] = float(math.hypot(fly.state.x_mm, fly.state.y_mm))
        del fly
        _free_gpu()

    results["guided_mean_err_deg"] = 0.5 * (
        results["guided_p60_final_err_deg"] + results["guided_m60_final_err_deg"]
    )
    results["ctrl_mean_err_deg"] = 0.5 * (
        results["ctrl_p60_final_err_deg"] + results["ctrl_m60_final_err_deg"]
    )
    print(
        f"[M3. menotaxis] Goal C{goal_col} ({goal_deg:+.1f}°): "
        f"Guided +60°->{results['guided_p60_final_err_deg']:.1f}° "
        f"(PFL3 L/R={results['guided_p60_pfl3_l_hz']:.1f}/{results['guided_p60_pfl3_r_hz']:.1f}, "
        f"DNa02 L/R={results['guided_p60_dna02_l_hz']:.1f}/{results['guided_p60_dna02_r_hz']:.1f} Hz, "
        f"cx|dw|={results['guided_p60_cx_dw']:.5f}) | "
        f"Guided -60°->{results['guided_m60_final_err_deg']:.1f}° "
        f"(PFL3 L/R={results['guided_m60_pfl3_l_hz']:.1f}/{results['guided_m60_pfl3_r_hz']:.1f}, "
        f"DNa02 L/R={results['guided_m60_dna02_l_hz']:.1f}/{results['guided_m60_dna02_r_hz']:.1f} Hz) | "
        f"Mean err: guided={results['guided_mean_err_deg']:.1f}° vs ctrl={results['ctrl_mean_err_deg']:.1f}°"
    )
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--exp",
        default="all",
        choices=("all", *EXPERIMENTS),
        help="milestone experiment to run (default: all)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fast-graph", action="store_true", help="use raw connectome.load() without Bench")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    c_base, p_base = load_brain(fast_graph=args.fast_graph)
    c, p = calibrate_compass(c_base, p_base)
    del c_base
    print(
        f"MaleCNS CX compass (calibrated): {c.n:,} neurons, {c.post.size:,} edges, "
        f"GPU={parallel.on_gpu()}, ready in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    to_run = EXPERIMENTS if args.exp == "all" else (args.exp,)
    dispatch = {
        "tuning": run_tuning,
        "dark": run_dark,
        "menotaxis": run_menotaxis,
    }
    for name in to_run:
        t_exp = time.perf_counter()
        dispatch[name](c, p, seed=args.seed)
        print(f"  ({name} finished in {time.perf_counter() - t_exp:.1f}s)", flush=True)

    print(f"Total elapsed: {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
