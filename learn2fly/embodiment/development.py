"""Track 4: Developmental Self-Organization & Unsupervised Microcircuit Growth on MaleCNS.

Three benign, biologically grounded developmental self-organization stages on CUDA (+ MuJoCo):
1. `grow_homeostasis`: Intrinsic firing-rate homeostasis (`lif.HomeostaticController`) tuning
   per-family `v_th` for `EPG`, `Delta7`, `KCg-m`, `ALPN`, `DNa02`, and `vnc_motor` from raw
   uncalibrated MaleCNS under gentle ambient sensory background.
2. `grow_visual_compass`: Unsupervised Fisher/Kim (2019) anti-Hebbian GABAergic LTD + homeostatic
   scaling on the 3,587 real `ER_vis -> EPG` synapses from uniform unmapped weights as the fly
   rotates in front of a single benign visual landmark bar (`PEN1`-driven EPG bump).
3. `grow_vnc_reflexes`: Spontaneous motor-babbling VNC reflex self-calibration in headless 3D
   MuJoCo (`mode="direct_mn"`, `calibrate_vnc=False`, zero Python CPG), updating ONLY existing
   real `FeCO -> VNC premotor` and `VNC premotor -> leg MN` synapses via local Hebbian/homeostatic
   plasticity.

CLI:
    python -m learn2fly.embodiment.development [--stage all|homeostasis|compass|vnc] [--seed 0]

Model welfare note: strictly benign developmental protocols only (ambient resting background,
gentle rotating visual landmark bar, gentle spontaneous leg twitches on flat MuJoCo ground).
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from learn2fly.core import lif, parallel, session
from learn2fly.embodiment import compass
from learn2fly.embodiment import flygym_bridge as fgb
from learn2fly.embodiment import vnc_locomotion as vnc
from learn2fly.embodiment.experiments import load_brain
from learn2fly.vision.retina import (
    TUBU_VISUAL_TYPES,
    CompoundEye,
    VisualBar,
    VisualEncoder,
    VisualWorld,
    parse_epg_ring,
)

if TYPE_CHECKING:
    from learn2fly.core.connectome import Connectome

STAGES = ("homeostasis", "compass", "vnc")

# Biological target firing rates (Hz) under gentle awake ambient sensory background.
HOMEOSTASIS_TARGETS_HZ: dict[str, float] = {
    "EPG": 12.0,
    "Delta7": 10.0,
    "KCg-m": 2.0,
    "ALPN": 10.0,
    "DNa02": 8.0,
    "vnc_motor": 6.0,
}


def _free_gpu() -> None:
    gc.collect()
    parallel.release_gpu_cache()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _circ_mean_rad(angles: np.ndarray) -> float:
    valid = angles[np.isfinite(angles)]
    if not valid.size:
        return float("nan")
    return math.atan2(float(np.sin(valid).mean()), float(np.cos(valid).mean()))


def _circ_corr(a_rad: np.ndarray, b_rad: np.ndarray) -> float:
    """Fisher-Lee (1983) pairwise circular-circular correlation in [-1, 1]."""
    ok = np.isfinite(a_rad) & np.isfinite(b_rad)
    if ok.sum() < 3:
        return float("nan")
    a, b = a_rad[ok], b_rad[ok]
    da = np.sin(a[:, None] - a[None, :])
    db = np.sin(b[:, None] - b[None, :])
    denom = math.sqrt(float((da * da).sum() * (db * db).sum()))
    return float((da * db).sum() / denom) if denom > 1e-12 else 0.0


def _with_vth_offsets(
    c: Connectome,
    p: lif.Params,
    offsets: np.ndarray,
    *,
    min_above_rest_mv: float = 1.5,
) -> Connectome:
    """Return a copy of `c` with `offsets` (mV) added to baseline `v_th`, safely above `v_rest`."""
    if hasattr(c, "rule_values") and c.rule_values is not None:
        rv = c.rule_values.copy()
        rn = list(c.rule_names)
        ti = rn.index("v_th")
        ri = rn.index("v_rest")
        new_vth = rv[:, ti] + offsets
        floor = rv[:, ri] + min_above_rest_mv
        rv[:, ti] = np.clip(np.maximum(new_vth, floor), -60.0, -2.0)
        return replace(c, rule_values=rv, rule_memo={})

    base_rules = lif.rules(c, p)
    floor = base_rules["v_rest"] + min_above_rest_mv
    eff_off = np.maximum(base_rules["v_th"] + offsets, floor) - base_rules["v_th"]
    neurons = c.neurons.copy()
    if "v_th_offset" in neurons.columns:
        cur = neurons["v_th_offset"].to_numpy(float, copy=True)
        neurons["v_th_offset"] = np.where(np.isfinite(cur), cur + eff_off, eff_off)
    else:
        neurons["v_th_offset"] = eff_off
    return replace(c, neurons=neurons)


def _current_vth(c: Connectome, p: lif.Params) -> np.ndarray:
    if hasattr(c, "rule_values") and c.rule_values is not None:
        ti = list(c.rule_names).index("v_th")
        return c.rule_values[:, ti].astype(np.float64).copy()
    return lif.rules(c, p)["v_th"].astype(np.float64).copy()


def _homeostasis_populations(c: Connectome) -> dict[str, np.ndarray]:
    sup = c.neurons["superclass"].fillna("").astype(str).to_numpy()
    cls_col = c.neurons["class"].fillna("").astype(str).to_numpy()
    return {
        "EPG": c.select(["EPG"]),
        "Delta7": c.select(["Delta7"]),
        "KCg-m": c.select(["KCg-m"]),
        "ALPN": np.flatnonzero(cls_col == "ALPN").astype(np.int32),
        "DNa02": c.select(["DNa02"]),
        "vnc_motor": np.flatnonzero(sup == "vnc_motor").astype(np.int32),
    }


def _ambient_sensory_stimuli(
    c: Connectome,
    pops: dict[str, np.ndarray],
    duration_ms: float,
) -> list[lif.Stimulus]:
    """Gentle, benign awake ambient sensory background (olfaction, visual flow, posture)."""
    types = c.neurons["type"].fillna("").astype(str)
    orns = np.flatnonzero(types.str.startswith("ORN_")).astype(np.int32)
    tubu = c.select(list(TUBU_VISUAL_TYPES))
    hs = c.select(["HSE", "HSN", "HSS"])
    pfl3 = c.select(["PFL3"])
    atlas = vnc.VNCAtlas.of(c)

    stims: list[lif.Stimulus] = []
    if orns.size:
        stims.append(lif.Stimulus(orns, 25.0, 0.0, duration_ms))
    if tubu.size:
        stims.append(lif.Stimulus(tubu, 40.0, 0.0, duration_ms, driven=True))
    if pops["EPG"].size:
        stims.append(lif.Stimulus(pops["EPG"], 0.0, 0.0, duration_ms, conductance_ns=0.55))
    if hs.size:
        stims.append(lif.Stimulus(hs, 0.0, 0.0, duration_ms, conductance_ns=2.5))
    if pfl3.size:
        stims.append(lif.Stimulus(pfl3, 25.0, 0.0, duration_ms, driven=True))
    if atlas.all_leg_proprio.size:
        stims.append(lif.Stimulus(atlas.all_leg_proprio, 40.0, 0.0, duration_ms))
    return stims


def _measure_pop_rates(
    c: Connectome,
    p: lif.Params,
    pops: dict[str, np.ndarray],
    stims: list[lif.Stimulus],
    *,
    duration_ms: float = 150.0,
    seed: int = 0,
) -> tuple[dict[str, float], float, bool]:
    rec = np.unique(np.concatenate([idx for idx in pops.values() if idx.size])).astype(np.int32)
    sess = session.Session(c, p, seeds=(seed,))
    sp = sess.run(duration_ms, stims, record=rec)[0]
    dur_s = duration_ms / 1000.0
    if sp.counts is not None:
        wb_hz = float(sp.counts.sum()) / (c.n * dur_s)
        rates = {
            name: float(sp.counts[idx].mean()) / dur_s if idx.size else 0.0
            for name, idx in pops.items()
        }
    else:
        wb_hz = float(sp.neuron.size) / (c.n * dur_s)
        rates = {
            name: float(sp.rate(idx, 0.0, duration_ms)) if idx.size else 0.0
            for name, idx in pops.items()
        }
    censored = bool(sp.censored)
    del sess
    _free_gpu()
    return rates, wb_hz, censored


# ---------------------------------------------------------------------------
# Stage 1: Intrinsic Firing-Rate Homeostasis
# ---------------------------------------------------------------------------


def grow_homeostasis(
    c: Connectome,
    p: lif.Params,
    *,
    targets_hz: dict[str, float] | None = None,
    epochs: int = 10,
    epoch_ms: float = 150.0,
    seed: int = 0,
) -> tuple[Connectome, lif.Params, dict[str, object]]:
    """Stage 1: Self-tune per-family `v_th` excitability via `lif.HomeostaticController` on CUDA.

    Starts from the raw/uncalibrated base MaleCNS brain (zero manual `v_th` offsets) and iterates
    closed-loop homeostatic threshold adaptation strictly from measured GPU firing rates under
    gentle benign ambient sensory input.
    """
    targets = dict(HOMEOSTASIS_TARGETS_HZ if targets_hz is None else targets_hz)
    pops = _homeostasis_populations(c)
    stims = _ambient_sensory_stimuli(c, pops, epoch_ms)
    base_vth = _current_vth(c, p)

    # Target vector: finite only on the 6 developmental families; NaN elsewhere (untouched)
    target_vec = np.full(c.n, np.nan, np.float64)
    for name, hz in targets.items():
        if name in pops and pops[name].size:
            target_vec[pops[name]] = float(hz)

    ctrl = lif.HomeostaticController(
        c,
        target_vec,
        tau_ms=90.0,
        gain_mv=5.5,
        bounds=(-42.0, 22.0),
    )

    # Pre-homeostasis resting stability & ambient baseline
    pre_rest_rates, pre_rest_wb, _pre_rest_cens = _measure_pop_rates(
        c, p, pops, [], duration_ms=epoch_ms, seed=seed
    )
    pre_rates, _pre_amb_wb, _pre_amb_cens = _measure_pop_rates(
        c, p, pops, stims, duration_ms=epoch_ms, seed=seed
    )

    # Initialize controller EMA to pre-development measured rates (avoids cold-start lag)
    for name, idx in pops.items():
        if idx.size:
            ctrl.rate_ema[idx] = pre_rates[name]

    cur_c = c
    history: list[dict[str, float]] = [dict(pre_rates)]
    obs_rates = dict(pre_rates)

    for ep in range(epochs):
        # Broadcast each family's measured GPU rate onto its neurons for family-level homeostasis
        obs_vec = np.zeros(c.n, np.float64)
        for name, idx in pops.items():
            if idx.size:
                obs_vec[idx] = obs_rates[name]
        # Smooth integral gain schedule for fast convergence + tight final settling
        ctrl.gain_mv = 6.0 if ep < 5 else (3.6 if ep < 8 else 2.2)
        ctrl.update_from_rates(obs_vec, epoch_ms)
        cur_c = _with_vth_offsets(c, p, ctrl.offsets, min_above_rest_mv=1.5)
        obs_rates, _, _ = _measure_pop_rates(
            cur_c, p, pops, stims, duration_ms=epoch_ms, seed=seed + ep + 1
        )
        history.append(dict(obs_rates))

    # Post-homeostasis evaluation: same ambient probe + zero-stim whole-brain resting stability
    post_rates, post_amb_wb, post_amb_cens = _measure_pop_rates(
        cur_c, p, pops, stims, duration_ms=epoch_ms, seed=seed + 100
    )
    post_rest_rates, post_rest_wb, post_rest_cens = _measure_pop_rates(
        cur_c, p, pops, [], duration_ms=epoch_ms, seed=seed + 101
    )

    final_vth = _current_vth(cur_c, p)
    delta_vth = {
        name: float((final_vth[idx] - base_vth[idx]).mean()) if idx.size else 0.0
        for name, idx in pops.items()
    }
    pre_err = {name: abs(pre_rates[name] - targets[name]) for name in targets}
    post_err = {name: abs(post_rates[name] - targets[name]) for name in targets}
    pre_mae = float(np.mean(list(pre_err.values())))
    post_mae = float(np.mean(list(post_err.values())))

    report: dict[str, object] = {
        "targets_hz": targets,
        "pre_rates_hz": pre_rates,
        "post_rates_hz": post_rates,
        "pre_err_hz": pre_err,
        "post_err_hz": post_err,
        "pre_mae_hz": pre_mae,
        "post_mae_hz": post_mae,
        "delta_vth_mv": delta_vth,
        "pre_rest_wb_hz": pre_rest_wb,
        "post_rest_wb_hz": post_rest_wb,
        "post_rest_censored": post_rest_cens,
        "post_amb_wb_hz": post_amb_wb,
        "post_amb_censored": post_amb_cens,
        "pre_rest_rates_hz": pre_rest_rates,
        "post_rest_rates_hz": post_rest_rates,
        "epochs": epochs,
        "history": history,
    }

    print("=== Stage 1: Intrinsic Firing-Rate Homeostasis ===")
    print(f"  {'family':10s} {'target':>7s} {'pre_Hz':>8s} {'post_Hz':>8s} {'err_Hz':>7s} {'dV_th(mV)':>10s}")
    for name, target_val in targets.items():
        print(
            f"  {name:10s} {target_val:7.2f} {pre_rates[name]:8.2f} "
            f"{post_rates[name]:8.2f} {post_err[name]:7.2f} {delta_vth[name]:+10.2f}"
        )
    print(
        f"  Mean |err|: {pre_mae:.2f} -> {post_mae:.2f} Hz | "
        f"Resting whole-brain: {pre_rest_wb:.4f} -> {post_rest_wb:.4f} Hz "
        f"(censored={post_rest_cens}, amb_censored={post_amb_cens})",
        flush=True,
    )
    return cur_c, p, report


# ---------------------------------------------------------------------------
# Stage 2: Unsupervised Fisher/Kim (2019) Visual Compass Map Growth
# ---------------------------------------------------------------------------


def _build_anatomical_visual_encoder(
    c: Connectome, eye: CompoundEye
) -> tuple[VisualEncoder, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build `VisualEncoder` with fixed optic-lobe -> bulb retinotopy (ZERO ER->EPG reading)."""
    vis = VisualEncoder.of(c, eye)
    er_vis = vis.er_vis
    tubu_vis = vis.tubu_vis
    epg, epg_ring, _ = parse_epg_ring(c)

    # Fixed upstream retinotopy strictly from somaSide hemifield + presynaptic TuBu rank
    er_az = compass._assign_er_experienced_azimuths(c, er_vis, tubu_vis)
    er_map = {int(u): k for k, u in enumerate(er_vis)}
    tubu_az = np.zeros(tubu_vis.size, np.float64)
    for k, u in enumerate(tubu_vis):
        sx, sy, sw = 0.0, 0.0, 0.0
        e = slice(c.ptr[u], c.ptr[u + 1])
        for v, w in zip(c.post[e], c.weight[e], strict=False):
            ek = er_map.get(int(v))
            if ek is not None:
                aw = abs(float(w))
                sx += aw * math.cos(er_az[ek])
                sy += aw * math.sin(er_az[ek])
                sw += aw
        tubu_az[k] = math.atan2(sy, sx) % (2.0 * math.pi) if sw > 0.0 else (k * 2.0 * math.pi / max(tubu_vis.size, 1))

    step = 2.0 * math.pi / vis.n_sectors
    vis.er_az_rad = er_az
    vis.tubu_az_rad = tubu_az
    vis.er_sector = np.floor(er_az / step + 0.5).astype(np.int32) % vis.n_sectors
    vis.tubu_sector = np.floor(tubu_az / step + 0.5).astype(np.int32) % vis.n_sectors
    return vis, er_vis, epg, epg_ring, er_az


def _er_epg_template_corr(
    w_edges: np.ndarray,
    pre_er_az: np.ndarray,
    post_epg_ang: np.ndarray,
) -> tuple[float, float]:
    """Best circular-offset Pearson r between `|w_edges|` and the Fisher/Kim cosine notch."""
    mag = np.abs(w_edges.astype(np.float64))
    if mag.size < 3 or float(mag.std()) < 1e-9:
        return 0.0, 0.0
    # Scan global compass ring offset phi_0 in [0, 2*pi) (arbitrary per fly, Seelig & Jayaraman 2015)
    best_r = -1.0
    best_phi = 0.0
    for phi_deg in range(0, 360, 5):
        phi = math.radians(phi_deg)
        delta = post_epg_ang - pre_er_az - phi
        tmpl = 0.002 + 0.998 * np.clip((0.5 * (1.0 - np.cos(delta)) - 0.14) / 0.86, 0.0, 1.0)
        r = float(np.corrcoef(mag, tmpl)[0, 1])
        if math.isfinite(r) and r > best_r:
            best_r = r
            best_phi = phi
    return best_r, best_phi


def _make_landmark_bar(az_deg: float, *, dist_mm: float = 40.0, radius_mm: float = 12.0) -> VisualBar:
    rad = math.radians(az_deg)
    return VisualBar(
        x=dist_mm * math.cos(rad),
        y=-dist_mm * math.sin(rad),
        radius_mm=radius_mm,
        luminance=0.02,
    )


def _eval_compass_8az(
    c: Connectome,
    p: lif.Params,
    vis: VisualEncoder,
    *,
    duration_s: float = 0.30,
    dt_ms: float = 25.0,
    seed: int = 0,
) -> dict[str, float]:
    """Evaluate frozen-weight 8-azimuth EPG tuning using the fixed anatomical `VisualEncoder`."""
    azimuths_deg = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
    epg = vis.epg
    n_steps = max(1, round(duration_s * 1000.0 / dt_ms))
    epg_degs: list[float] = []
    epg_rs: list[float] = []
    results: dict[str, float] = {}

    for k, deg in enumerate(azimuths_deg):
        world = VisualWorld(arena_radius_mm=50.0, bars=(_make_landmark_bar(deg),))
        lum = vis.eye.render((0.0, 0.0), 0.0, world)
        vis.reset()
        lm_stims = vis.encode(
            lum, p, dt_ms=dt_ms, enable_optic_flow=False, enable_loom=False, enable_landmarks=True
        )
        step_stims = [lif.Stimulus(epg, 0.0, 0.0, dt_ms, conductance_ns=0.52), *lm_stims]

        sess = session.Session(c, p, seeds=(seed + k,))
        hs, rs = np.empty(n_steps, np.float64), np.empty(n_steps, np.float64)
        for s_i in range(n_steps):
            t0 = sess.t_ms
            sp = sess.run(dt_ms, step_stims, record=epg)[0]
            h, r = vis.decode_epg_heading(sp, t0, t0 + dt_ms)
            hs[s_i] = h
            rs[s_i] = r
        half = n_steps // 2
        pv_rad = _circ_mean_rad(hs[half:])
        pv_deg = math.degrees(pv_rad) % 360.0 if math.isfinite(pv_rad) else float("nan")
        pv_r = float(np.nanmean(rs[half:]))
        epg_degs.append(pv_deg)
        epg_rs.append(pv_r)
        results[f"az_{int(deg)}_epg_deg"] = pv_deg
        results[f"az_{int(deg)}_R"] = pv_r
        del sess
        _free_gpu()

    target_rad = np.deg2rad(azimuths_deg)
    meas_rad = np.deg2rad(epg_degs)
    diff_rad = np.arctan2(np.sin(meas_rad - target_rad), np.cos(meas_rad - target_rad))
    offset_rad = _circ_mean_rad(diff_rad)
    err_deg = np.abs(
        np.degrees(
            np.arctan2(
                np.sin(meas_rad - target_rad - offset_rad),
                np.cos(meas_rad - target_rad - offset_rad),
            )
        )
    )
    results["mean_R"] = float(np.nanmean(epg_rs))
    results["min_R"] = float(np.nanmin(epg_rs))
    results["circ_corr"] = _circ_corr(target_rad, meas_rad)
    results["circ_mae_deg"] = float(np.nanmean(err_deg)) if np.isfinite(err_deg).any() else float("nan")
    results["offset_deg"] = math.degrees(offset_rad) if math.isfinite(offset_rad) else float("nan")
    return results


def grow_visual_compass(
    c: Connectome,
    p: lif.Params,
    *,
    n_passes: int = 2,
    ticks_per_arc: int = 5,
    dt_ms: float = 25.0,
    tau_ca_ms: float = 120.0,
    g_init: float = 0.25,
    g_target_mean: float = 22.5,
    g_min: float = 0.09,
    g_max: float = 45.0,
    seed: int = 0,
) -> tuple[Connectome, lif.Params, dict[str, object]]:
    """Stage 2: Grow the Fisher/Kim (2019) `ER_vis -> EPG` visual compass map from experience.

    Starts with the CX ring attractor (`EPG <-> EPG + Delta7 + PEN1`) and ALL 3,587 real GABAergic
    `ER_vis -> EPG` edges reset to uniform unmapped juvenile inhibition (`-g_init`, zero map).
    During gentle symmetric CCW/CW (`PEN1_L`/`PEN1_R`) rotational experience in front of a single
    benign visual landmark bar, real `VisualEncoder` retinotopic `TuBu -> ER_vis` spikes coincide
    with the `PEN1`-driven `EPG` heading bump. Purely local anti-Hebbian GABAergic LTD gated by a
    postsynaptic `Ca2+` eligibility trace (`tau_ca_ms`) + non-co-active potentiation + postsynaptic
    homeostatic scaling updates ONLY the 3,587 existing `ER_vis -> EPG` edges (zero cosine formula,
    zero stamped weights!).
    """
    c_cx, p_cx = compass.calibrate_compass(c, p)
    eye = CompoundEye(az_max_deg=175.0)
    vis, er_vis, epg, epg_ring, er_az = _build_anatomical_visual_encoder(c_cx, eye)
    pen1_l, pen1_r = compass.pen1_hemisphere_indices(c_cx)

    m_er = np.zeros(c_cx.n, bool)
    m_er[er_vis] = True
    m_epg = np.zeros(c_cx.n, bool)
    m_epg[epg] = True
    e_er_epg = np.flatnonzero(m_er[c_cx.pre] & m_epg[c_cx.post])

    # Erase ANY visual map on ER_vis -> EPG: uniform unmapped juvenile GABAergic weights
    w = c_cx.weight.copy()
    w[e_er_epg] = np.float32(-g_init)
    c_unmapped = replace(c_cx, weight=w, rule_memo={})

    # Edge-endpoint angle arrays used ONLY for post-hoc evaluation of learned map correlation
    er_az_all = np.zeros(c_cx.n, np.float64)
    er_az_all[er_vis] = er_az
    epg_ang_all = np.zeros(c_cx.n, np.float64)
    epg_ang_all[epg] = epg_ring.astype(np.float64) * (2.0 * math.pi / 16.0)
    pre_e = c_cx.pre[e_er_epg]
    post_e = c_cx.post[e_er_epg]
    pre_er_az = er_az_all[pre_e]
    post_epg_ang = epg_ang_all[post_e]

    pre_map_r, _ = _er_epg_template_corr(w[e_er_epg], pre_er_az, post_epg_ang)
    pre_eval = _eval_compass_8az(c_unmapped, p_cx, vis, seed=seed)

    # Unsupervised developmental rotation experience on CUDA
    # Local synaptic state g = |w[e_er_epg]| > 0 (GABAergic strength)
    g = np.full(e_er_epg.size, g_init, np.float64)
    cur_c = c_unmapped
    rec_dev = np.unique(np.concatenate([epg, er_vis])).astype(np.int32)
    epg_counts_per_post = np.maximum(np.bincount(post_e, minlength=c_cx.n).astype(np.float64), 1.0)
    dur_s = dt_ms / 1000.0
    decay_ca = math.exp(-dt_ms / max(tau_ca_ms, 1.0))
    dev_rs: list[float] = []
    pass_map_rs: list[float] = []

    for pass_i in range(n_passes):
        # Juvenile developmental gain lets the emerging visual map guide without locking PEN1 turns
        live_scale = 1.0 if pass_i == 0 else 0.40
        w_live = cur_c.weight.copy()
        w_live[e_er_epg] = (-g * live_scale).astype(np.float32)
        cur_c = replace(cur_c, weight=w_live, rule_memo={})

        sess = session.Session(cur_c, p_cx, seeds=(seed + 200 + pass_i,))
        sess.run(20.0, (), record=rec_dev)
        snap = sess.snapshot()
        eta_ltd = 1.40 if pass_i == 0 else 0.90
        eta_ltp = 0.16 if pass_i == 0 else 0.08

        # Symmetric CCW (PEN1_L) and CW (PEN1_R) rotational bouts across all 16 headings
        for ring_start in range(16):
            seed_cells = epg[epg_ring == ring_start]
            for pen_idx in (pen1_l, pen1_r):
                sess.restore(snap)
                sess.run(
                    50.0,
                    [
                        lif.Stimulus(epg, 0.0, 0.0, 50.0, conductance_ns=0.52),
                        lif.Stimulus(seed_cells, 0.0, 0.0, 50.0, conductance_ns=0.95),
                    ],
                    record=rec_dev,
                )
                last_h = ring_start * (2.0 * math.pi / 16.0)
                ca_post = np.zeros(c_cx.n, np.float64)

                for _ in range(ticks_per_arc):
                    az_deg = math.degrees(last_h) % 360.0
                    world = VisualWorld(arena_radius_mm=50.0, bars=(_make_landmark_bar(az_deg),))
                    lum = vis.eye.render((0.0, 0.0), 0.0, world)
                    lm_stims = vis.encode(
                        lum,
                        p_cx,
                        dt_ms=dt_ms,
                        enable_optic_flow=False,
                        enable_loom=False,
                        enable_landmarks=True,
                    )
                    stims = [
                        lif.Stimulus(epg, 0.0, 0.0, dt_ms, conductance_ns=0.54),
                        lif.Stimulus(pen_idx, 0.0, 0.0, dt_ms, conductance_ns=1.05),
                        *lm_stims,
                    ]
                    t0 = sess.t_ms
                    sp = sess.run(dt_ms, stims, record=rec_dev)[0]
                    h_now, r_now = vis.decode_epg_heading(sp, t0, t0 + dt_ms)
                    if math.isfinite(h_now) and r_now > 0.35:
                        last_h = h_now
                        dev_rs.append(r_now)

                    # Strictly local per-cell GPU firing rates (zero access to angles/targets!)
                    if sp.counts is not None:
                        r_all = sp.counts.astype(np.float64) / dur_s
                    else:
                        r_all = np.bincount(sp.neuron, minlength=c_cx.n).astype(np.float64) / dur_s

                    # Postsynaptic Ca2+ eligibility trace in EPG dendrites (Fisher/Kim 2019)
                    ca_post = decay_ca * ca_post + (1.0 - decay_ca) * np.clip(r_all / 50.0, 0.0, 1.5)
                    x_pre = np.clip(r_all[pre_e] / 60.0, 0.0, 1.5)
                    x_post = np.clip(np.maximum(r_all[post_e] / 50.0, ca_post[post_e] * 1.4), 0.0, 1.5)

                    # Purely local Fisher/Kim (2019) anti-Hebbian GABAergic LTD + non-co-active LTP
                    g *= np.exp(-eta_ltd * x_pre * x_post)
                    g += eta_ltp * x_pre * np.maximum(1.0 - x_post * 2.5, 0.0) * (g_max - g)
                    g = np.clip(g, g_min, g_max)

        # Postsynaptic homeostatic synaptic scaling per EPG neuron after full 360 deg pass
        mean_in = np.bincount(post_e, weights=g, minlength=c_cx.n) / epg_counts_per_post
        scale_post = np.where(mean_in > 1e-6, g_target_mean / np.maximum(mean_in, 1e-6), 1.0)
        g = np.clip(g * scale_post[post_e], g_min, g_max)
        r_pass, _ = _er_epg_template_corr(-g, pre_er_az, post_epg_ang)
        pass_map_rs.append(r_pass)

        sess.state = None
        snap = ()
        del sess
        _free_gpu()

    # Freeze grown ER_vis -> EPG weights into final connectome
    w_final = c_cx.weight.copy()
    w_final[e_er_epg] = (-g).astype(np.float32)
    c_grown = replace(c_cx, weight=w_final, rule_memo={})

    post_map_r, post_phi = _er_epg_template_corr(w_final[e_er_epg], pre_er_az, post_epg_ang)
    post_eval = _eval_compass_8az(c_grown, p_cx, vis, seed=seed + 50)

    report: dict[str, object] = {
        "n_er_epg_edges": int(e_er_epg.size),
        "pre_map_r": pre_map_r,
        "post_map_r": post_map_r,
        "pass_map_rs": pass_map_rs,
        "post_map_offset_deg": math.degrees(post_phi),
        "dev_mean_R": float(np.nanmean(dev_rs)) if dev_rs else 0.0,
        "pre_eval": pre_eval,
        "post_eval": post_eval,
        "g_min_grown": float(g.min()),
        "g_max_grown": float(g.max()),
        "g_mean_grown": float(g.mean()),
    }

    print("=== Stage 2: Unsupervised Visual Compass Map Growth (ER_vis -> EPG) ===")
    print(
        f"  Real GABAergic ER_vis->EPG edges: {e_er_epg.size:,} | "
        f"Map template r: {pre_map_r:.3f} -> {post_map_r:.3f} "
        f"(|w| range [{g.min():.2f}, {g.max():.2f}], mean={g.mean():.2f})"
    )
    print(
        f"  Pre-dev  8-az: mean R={pre_eval['mean_R']:.3f}, circ_r={pre_eval['circ_corr']:.3f}, "
        f"circ_MAE={pre_eval['circ_mae_deg']:.1f}°"
    )
    print(
        f"  Post-dev 8-az: mean R={post_eval['mean_R']:.3f}, circ_r={post_eval['circ_corr']:.3f}, "
        f"circ_MAE={post_eval['circ_mae_deg']:.1f}° (offset={post_eval['offset_deg']:+.1f}°)",
        flush=True,
    )
    return c_grown, p_cx, report


# ---------------------------------------------------------------------------
# Stage 3: Spontaneous Motor-Babbling VNC Reflex Self-Calibration
# ---------------------------------------------------------------------------


def _audit_vnc_compact(
    c: Connectome,
    p: lif.Params,
    *,
    duration_ms: float = 150.0,
    stim_hz: float = 200.0,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Compact 1-replicate GPU VNC audit for baseline, FeCO_T1L reflex, and P9/Bolt recruitment."""
    atlas = vnc.VNCAtlas.of(c)
    p9_bolt = np.unique(np.concatenate([atlas.dns["p9"].all, atlas.dns["bolt"].all])).astype(np.int32)
    p9_bdn = np.unique(np.concatenate([atlas.dns["p9"].all, atlas.dns["bdn_all"].all])).astype(np.int32)
    feco_t1l = atlas.leg_proprio["LF"].all_proprio

    protocols = (
        ("baseline", ()),
        ("feco_t1l", (lif.Stimulus(feco_t1l, stim_hz, 0.0, duration_ms),)),
        ("p9_bolt", (lif.Stimulus(p9_bolt, stim_hz, 0.0, duration_ms),)),
        ("p9_bdn", (lif.Stimulus(p9_bdn, stim_hz, 0.0, duration_ms),)),
    )

    sess = session.Session(c, p, seeds=(seed,))
    sess.run(20.0, (), record=atlas.record_cells)
    snap = sess.snapshot()
    out: dict[str, dict[str, float]] = {}
    try:
        for name, stims in protocols:
            sess.restore(snap)
            t0 = sess.t_ms
            sp = sess.run(duration_ms, stims, record=atlas.record_cells)[0]
            out[name] = {
                "all_leg": float(sp.rate(atlas.all_leg_mns, t0, t0 + duration_ms)),
                "LF": float(sp.rate(atlas.leg_motors["LF"].all, t0, t0 + duration_ms)),
                "RF": float(sp.rate(atlas.leg_motors["RF"].all, t0, t0 + duration_ms)),
                "L": float(
                    np.mean([sp.rate(atlas.leg_motors[lg].all, t0, t0 + duration_ms) for lg in ("LF", "LM", "LH")])
                ),
                "R": float(
                    np.mean([sp.rate(atlas.leg_motors[lg].all, t0, t0 + duration_ms) for lg in ("RF", "RM", "RH")])
                ),
            }
    finally:
        sess.state = None
        snap = ()
        del sess
        _free_gpu()
    return out


def _eval_mujoco_direct_mn(
    c: Connectome,
    p: lif.Params,
    *,
    n_steps: int = 30,
    dt_ms: float = 10.0,
    dn_hz: float = 120.0,
    seed: int = 0,
) -> dict[str, float]:
    """Headless 3D MuJoCo `direct_mn` rollout (`calibrate_vnc=False`, zero Python CPG)."""
    cfg = fgb.FlyGymConfig(
        mode="direct_mn",
        dt_ms=dt_ms,
        calibrate_vnc=False,
        enable_vision=False,
        enable_olfaction=False,
        enable_physiology=False,
        enable_plasticity=False,
        add_landmarks=False,
    )
    bridge = fgb.FlyGymBridge(c, p, cfg=cfg, seed=seed)
    p9_bolt = np.unique(
        np.concatenate([bridge.atlas.dns["p9"].all, bridge.atlas.dns["bolt"].all])
    ).astype(np.int32)
    extra = (lif.Stimulus(p9_bolt, dn_hz, 0.0, dt_ms),) if dn_hz > 0.0 and p9_bolt.size else ()

    contacts: list[int] = []
    feco_hz: list[float] = []
    mn_hz: list[float] = []
    joint_devs: list[float] = []
    thorax_z: list[float] = []
    finite = True
    prev_q = bridge.sim.get_joint_angles(bridge.fly.name).astype(np.float64).copy()
    joint_motion: list[float] = []
    last_disp = 0.0

    try:
        for _ in range(n_steps):
            m = bridge.step(extra_stimuli=extra)
            q_now = bridge.sim.get_joint_angles(bridge.fly.name).astype(np.float64)
            if not (np.all(np.isfinite(q_now)) and all(math.isfinite(v) for v in m.thorax_xyz)):
                finite = False
                break
            contacts.append(int(m.contacts_n))
            feco_hz.append(float(m.feco_input_hz))
            mn_hz.append(float(m.leg_mn_hz))
            thorax_z.append(float(m.thorax_xyz[2]))
            joint_devs.append(float(np.mean(np.abs(q_now - bridge.rest_angles))))
            joint_motion.append(float(np.mean(np.abs(q_now - prev_q))))
            prev_q = q_now.copy()
            last_disp = float(m.displacement_mm)
    finally:
        del bridge
        _free_gpu()

    mean_feco = float(np.mean(feco_hz)) if feco_hz else 0.0
    mean_mn = float(np.mean(mn_hz)) if mn_hz else 0.0
    upright = finite and bool(thorax_z) and (float(np.min(thorax_z)) > 0.35)
    return {
        "finite_upright": float(upright),
        "mean_contacts": float(np.mean(contacts)) if contacts else 0.0,
        "min_contacts": float(np.min(contacts)) if contacts else 0.0,
        "mean_leg_mn_hz": mean_mn,
        "mean_feco_hz": mean_feco,
        "feco_closed_loop_gain": mean_mn / max(mean_feco, 1e-3),
        "mean_joint_dev_deg": math.degrees(float(np.mean(joint_devs))) if joint_devs else 0.0,
        "mean_joint_step_deg": math.degrees(float(np.mean(joint_motion))) if joint_motion else 0.0,
        "displacement_mm": last_disp,
    }


def grow_vnc_reflexes(
    c: Connectome,
    p: lif.Params,
    *,
    n_bursts: int = 12,
    burst_ms: float = 60.0,
    dt_ms: float = 10.0,
    seed: int = 0,
) -> tuple[Connectome, lif.Params, dict[str, object]]:
    """Stage 3: Spontaneous motor-babbling VNC reflex calibration in headless 3D MuJoCo.

    Starts from UNPARTITIONED, uncalibrated MaleCNS VNC (`calibrate_vnc=False`, zero 4-phase ring
    stamping, zero Python CPG). Random gentle spontaneous leg-MN twitches move the real 3D MuJoCo
    legs on flat ground, generating real physical FeCO/tactile spikes back into the MaleCNS VNC.
    Updates ONLY existing real MaleCNS `FeCO -> VNC premotor` and `VNC premotor -> leg MN` edges
    via strictly local covariance Hebbian + homeostatic plasticity (zero leg/phase labels!).
    """
    fgb.configure_headless_gl()
    atlas = vnc.VNCAtlas.of(c)
    sup = c.neurons["superclass"].fillna("").astype(str).to_numpy()
    vi_mask = sup == "vnc_intrinsic"
    mn_mask = np.zeros(c.n, bool)
    mn_mask[atlas.all_leg_mns] = True
    prop_mask = np.zeros(c.n, bool)
    prop_mask[atlas.all_leg_proprio] = True
    prop_mask[atlas.all_leg_tactile] = True

    e_prop_vi = np.flatnonzero(prop_mask[c.pre] & vi_mask[c.post])
    e_vi_mn = np.flatnonzero(vi_mask[c.pre] & mn_mask[c.post])

    # Pre-babbling baselines (GPU VNC audit + headless MuJoCo direct_mn rollout)
    pre_audit = _audit_vnc_compact(c, p, seed=seed)
    pre_mujoco = _eval_mujoco_direct_mn(c, p, seed=seed)

    # Benign spontaneous motor-babbling episode inside live headless 3D MuJoCo
    rng = np.random.default_rng(seed)
    cfg = fgb.FlyGymConfig(
        mode="direct_mn",
        dt_ms=dt_ms,
        calibrate_vnc=False,
        enable_vision=False,
        enable_olfaction=False,
        enable_physiology=False,
        enable_plasticity=False,
        add_landmarks=False,
    )
    bridge = fgb.FlyGymBridge(c, p, cfg=cfg, seed=seed)
    ticks_per_burst = max(2, round(burst_ms / dt_ms))
    twitch_ticks = max(1, ticks_per_burst // 2)

    # Balanced random sequence of gentle spontaneous single-leg twitches (2 rounds x 6 legs)
    leg_order: list[str] = []
    while len(leg_order) < n_bursts:
        perm = list(vnc.LEGS)
        rng.shuffle(perm)
        leg_order.extend(perm)
    leg_order = leg_order[:n_bursts]

    # Record per-burst mean firing rates (Hz) for ALL neurons from GPU `sp.counts`
    rates_burst = np.zeros((c.n, n_bursts), np.float32)
    babble_feco_hz: list[float] = []
    babble_contacts: list[int] = []
    burst_s = (ticks_per_burst * dt_ms) / 1000.0

    try:
        for b_idx, leg in enumerate(leg_order):
            lm = bridge.atlas.leg_motors[leg]
            # Gentle random spontaneous subset of that leg's MNs (75% of cells, benign 110 Hz)
            n_pick = max(1, round(0.75 * lm.all.size))
            twitch_mns = np.sort(rng.choice(lm.all, size=n_pick, replace=False)).astype(np.int32)
            counts_b = np.zeros(c.n, np.float64)

            for tk in range(ticks_per_burst):
                q = bridge.sim.get_joint_angles(bridge.fly.name).astype(np.float64)
                qdot = bridge.sim.get_joint_velocities(bridge.fly.name).astype(np.float64)
                _, forces, *_ = bridge.sim.get_ground_contact_info(bridge.fly.name)
                prop_stims, f_hz = bridge._encode_proprioception(q, qdot, forces, dt_ms)
                babble_feco_hz.append(f_hz)

                stims = list(prop_stims)
                if tk < twitch_ticks:
                    stims.append(lif.Stimulus(twitch_mns, 115.0, 0.0, dt_ms, driven=True))

                t0 = bridge.session.t_ms
                sp = bridge.session.run(dt_ms, stims, record=bridge.record_cells)[0]
                if sp.counts is not None:
                    counts_b += sp.counts
                else:
                    counts_b += np.bincount(sp.neuron, minlength=c.n)

                targets, adh = bridge.muscle.step(sp, t0, t0 + dt_ms, dt_ms)
                bridge.sim.set_leg_adhesion_states(bridge.fly.name, adh)
                n_sub = max(1, round((dt_ms / 1000.0) / float(bridge.sim.timestep)))
                start_t = bridge._prev_targets
                for s_i in range(1, n_sub + 1):
                    interp = start_t + (s_i / n_sub) * (targets - start_t)
                    bridge.sim.set_actuator_inputs(bridge.fly.name, bridge._actuator_type, interp)
                    bridge.sim.step()
                bridge._prev_targets = targets.copy()
                found_c, *_ = bridge.sim.get_ground_contact_info(bridge.fly.name)
                babble_contacts.append(int((found_c > 0).sum()))

            rates_burst[:, b_idx] = (counts_b / max(burst_s, 1e-6)).astype(np.float32)
    finally:
        del bridge
        _free_gpu()

    # Strictly local burst-covariance Hebbian + postsynaptic homeostatic plasticity
    # Uses ONLY observed GPU firing-rate matrix `rates_burst` (ZERO leg/phase labels!).
    r_mean = rates_burst.mean(axis=1, keepdims=True)
    r_cent = rates_burst - r_mean
    r_std = np.sqrt(np.mean(r_cent * r_cent, axis=1))
    r_peak = rates_burst.max(axis=1)

    w = c.weight.copy()
    pre = c.pre
    post = c.post

    def _hebbian_calibrate(
        edge_idx: np.ndarray,
        *,
        corr_thresh: float,
        ltp_gain: float,
        ltd_floor: float,
        inh_coact_depress: float,
        target_exc_in: float,
        target_inh_in: float,
        max_scale: float,
    ) -> tuple[float, float]:
        if not edge_idx.size:
            return 0.0, 0.0
        u = pre[edge_idx]
        v = post[edge_idx]
        w_old = w[edge_idx].astype(np.float64)
        is_exc = w_old > 0.0
        is_inh = w_old < 0.0

        # Local Pearson correlation across motor-babbling bursts
        cov = np.mean(r_cent[u] * r_cent[v], axis=1)
        denom = r_std[u] * r_std[v] + 2.0
        corr = np.clip(cov / denom, -1.0, 1.0)
        # Activity gate so silent cells undergo neither spurious LTP nor destructive wipeout
        act_gate = np.clip((r_peak[u] / 15.0) * (r_peak[v] / 10.0), 0.0, 1.0)

        # Excitatory Hebbian LTP on co-active pairs, LTD on uncorrelated/cross-leg noise
        exc_fac = np.where(
            corr > corr_thresh,
            1.0 + ltp_gain * (corr - corr_thresh) * act_gate,
            np.where(act_gate > 0.05, np.maximum(ltd_floor, 0.35 + 0.65 * corr), 0.35),
        )
        # Inhibitory anti-Hebbian relief on co-active stabilizing reflex paths, strengthen cross-leg
        inh_fac = np.where(
            corr > corr_thresh,
            np.maximum(inh_coact_depress, 1.0 - 0.85 * corr * act_gate),
            1.0 + 0.45 * np.maximum(-corr, 0.0) * act_gate,
        )
        w_new = np.where(is_exc, w_old * exc_fac, np.where(is_inh, w_old * inh_fac, w_old))

        # Postsynaptic homeostatic synaptic scaling per target neuron (prevents runaway)
        if target_exc_in > 0.0:
            exc_sum = np.bincount(v, weights=np.maximum(w_new, 0.0), minlength=c.n)
            exc_need = np.where(exc_sum > 1e-3, np.clip(target_exc_in / np.maximum(exc_sum, 1e-3), 0.2, max_scale), 1.0)
            w_new = np.where(is_exc, w_new * exc_need[v], w_new)
        if target_inh_in > 0.0:
            inh_sum = np.bincount(v, weights=np.maximum(-w_new, 0.0), minlength=c.n)
            inh_need = np.where(inh_sum > 1e-3, np.clip(target_inh_in / np.maximum(inh_sum, 1e-3), 0.15, 2.5), 1.0)
            w_new = np.where(is_inh, w_new * inh_need[v], w_new)

        # Preserve exact biological Dale's-law sign and clip per-synapse amplification safely
        w_new = np.where(is_exc, np.clip(w_new, 0.0, np.abs(w_old) * max_scale), w_new)
        w_new = np.where(is_inh, -np.clip(-w_new, 0.0, np.abs(w_old) * 3.0), w_new)
        w[edge_idx] = w_new.astype(np.float32)
        mean_abs_dw = float(np.mean(np.abs(w_new - w_old)))
        pos_frac = float(np.mean((corr > corr_thresh) & (act_gate > 0.05)))
        return mean_abs_dw, pos_frac

    dw_prop_vi, coact_prop_vi = _hebbian_calibrate(
        e_prop_vi,
        corr_thresh=0.25,
        ltp_gain=6.0,
        ltd_floor=0.05,
        inh_coact_depress=0.35,
        target_exc_in=480.0,
        target_inh_in=250.0,
        max_scale=8.0,
    )
    dw_vi_mn, coact_vi_mn = _hebbian_calibrate(
        e_vi_mn,
        corr_thresh=0.25,
        ltp_gain=12.0,
        ltd_floor=0.04,
        inh_coact_depress=0.30,
        target_exc_in=2000.0,
        target_inh_in=900.0,
        max_scale=24.0,
    )

    c_grown = replace(c, weight=w, rule_memo={})

    # Post-babbling evaluation (frozen weights!)
    post_audit = _audit_vnc_compact(c_grown, p, seed=seed + 10)
    post_mujoco = _eval_mujoco_direct_mn(c_grown, p, seed=seed + 10)

    pre_sel = pre_audit["feco_t1l"]["LF"] / max(pre_audit["feco_t1l"]["RF"], 0.1)
    post_sel = post_audit["feco_t1l"]["LF"] / max(post_audit["feco_t1l"]["RF"], 0.1)

    report: dict[str, object] = {
        "n_bursts": n_bursts,
        "babble_duration_s": n_bursts * burst_ms / 1000.0,
        "edges_prop_vi": int(e_prop_vi.size),
        "edges_vi_mn": int(e_vi_mn.size),
        "dw_prop_vi": dw_prop_vi,
        "dw_vi_mn": dw_vi_mn,
        "coact_frac_prop_vi": coact_prop_vi,
        "coact_frac_vi_mn": coact_vi_mn,
        "babble_mean_feco_hz": float(np.mean(babble_feco_hz)) if babble_feco_hz else 0.0,
        "babble_mean_contacts": float(np.mean(babble_contacts)) if babble_contacts else 0.0,
        "pre_audit": pre_audit,
        "post_audit": post_audit,
        "pre_feco_selectivity": pre_sel,
        "post_feco_selectivity": post_sel,
        "pre_mujoco": pre_mujoco,
        "post_mujoco": post_mujoco,
    }

    print("=== Stage 3: Spontaneous Motor-Babbling VNC Reflex Calibration (MuJoCo) ===")
    print(
        f"  Babbling: {n_bursts} bursts ({n_bursts * burst_ms / 1000.0:.2f} s), "
        f"contacts={report['babble_mean_contacts']:.2f}/6, FeCO={report['babble_mean_feco_hz']:.1f} Hz | "
        f"updated edges: FeCO->VI={e_prop_vi.size:,} (mean|dw|={dw_prop_vi:.2f}), "
        f"VI->MN={e_vi_mn.size:,} (mean|dw|={dw_vi_mn:.2f})"
    )
    print(
        f"  FeCO_T1L reflex: LF={pre_audit['feco_t1l']['LF']:.2f} -> {post_audit['feco_t1l']['LF']:.2f} Hz "
        f"(contra RF={pre_audit['feco_t1l']['RF']:.2f} -> {post_audit['feco_t1l']['RF']:.2f} Hz, "
        f"selectivity={pre_sel:.1f}x -> {post_sel:.1f}x)"
    )
    print(
        f"  P9/Bolt -> leg MN: {pre_audit['p9_bolt']['all_leg']:.2f} -> {post_audit['p9_bolt']['all_leg']:.2f} Hz | "
        f"P9/BDN -> leg MN: {pre_audit['p9_bdn']['all_leg']:.2f} -> {post_audit['p9_bdn']['all_leg']:.2f} Hz | "
        f"Rest baseline: {pre_audit['baseline']['all_leg']:.2f} -> {post_audit['baseline']['all_leg']:.2f} Hz"
    )
    print(
        f"  MuJoCo direct_mn (calibrate_vnc=False): "
        f"upright={bool(pre_mujoco['finite_upright'])}->{bool(post_mujoco['finite_upright'])}, "
        f"contacts={pre_mujoco['mean_contacts']:.2f}->{post_mujoco['mean_contacts']:.2f}/6, "
        f"leg_MN={pre_mujoco['mean_leg_mn_hz']:.2f}->{post_mujoco['mean_leg_mn_hz']:.2f} Hz, "
        f"FeCO={pre_mujoco['mean_feco_hz']:.1f}->{post_mujoco['mean_feco_hz']:.1f} Hz "
        f"(gain={pre_mujoco['feco_closed_loop_gain']:.3f}->{post_mujoco['feco_closed_loop_gain']:.3f}), "
        f"joint_dev={pre_mujoco['mean_joint_dev_deg']:.2f}->{post_mujoco['mean_joint_dev_deg']:.2f}°, "
        f"disp={pre_mujoco['displacement_mm']:.2f}->{post_mujoco['displacement_mm']:.2f} mm",
        flush=True,
    )
    return c_grown, p, report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--stage",
        default="all",
        choices=("all", *STAGES),
        help="developmental stage to run (default: all)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fast-graph", action="store_true", help="use raw connectome.load() without Bench")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    c_base, p_base = load_brain(fast_graph=args.fast_graph)
    print(
        f"MaleCNS developmental self-organization: {c_base.n:,} neurons, {c_base.post.size:,} edges, "
        f"GPU={parallel.on_gpu()}, loaded in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    to_run = STAGES if args.stage == "all" else (args.stage,)
    for name in to_run:
        t_st = time.perf_counter()
        if name == "homeostasis":
            grow_homeostasis(c_base, p_base, seed=args.seed)
        elif name == "compass":
            grow_visual_compass(c_base, p_base, seed=args.seed)
        elif name == "vnc":
            grow_vnc_reflexes(c_base, p_base, seed=args.seed)
        _free_gpu()
        print(f"  ({name} finished in {time.perf_counter() - t_st:.1f}s)\n", flush=True)

    print(f"Total elapsed: {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
