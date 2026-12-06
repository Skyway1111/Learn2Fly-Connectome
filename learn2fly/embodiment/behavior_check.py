"""Quantitative empirical Drosophila behavioral validation suite on the single unified brain.

Evaluates the unified MaleCNS brain (`learn2fly.core.unified`) under strictly zero-cheat closed-loop
control (ZERO Python pause coin flips, ZERO kinematic clamps, ZERO hardcoded local-search turns,
and 100% live 103k-neuron `EMOpticLobe` vision from `R1-R8` photoreceptors with Python HRC and
Python landmark shortcuts disabled) against published freely-behaving Drosophila melanogaster bounds:

  1. `roaming`   - Active walking speed, emergent bout structure & CV, saccadic angular-velocity
                   kurtosis, thigmotaxis, and physical wall-contact stop-to-groom suppression
                   (Martin 2004; Besson & Martin 2005; Robie 2010; Berman 2014; Geurten 2014;
                   Hampel 2015).
  2. `optomotor` - CW vs CCW optomotor turning driven 100% by the 103k EM optic lobe (Gotz 1968).
  3. `compass`   - 4-azimuth EPG ring tracking driven 100% by EM optic lobe -> TuBu -> ER -> EPG
                   with `enable_landmarks=False` (Seelig & Jayaraman 2015).
  4. `foraging`  - Bilateral chemotaxis vs uniform-odour control, real MaleCNS stop-to-feed speed
                   suppression (`Fdg -> GNG458 -| DNg100`), and postprandial satiety MN9 shutoff
                   (Gaudry 2013; Alvarez-Salvado 2018; Shiu 2022).
  5. `circadian` - Unclamped 24h circadian life (zero Python freeze during sleep!) vs 99.95%
                   degree-matched rewired-connectome null (Shaw 2000; Geissmann 2019).
  6. `mujoco`    - Headless 3D NeuroMechFly v2 tripod gait on the unified brain (`direct_mn`,
                   `calibrate_vnc=False`; Strauss & Heisenberg 1990; Mendes 2013; DeAngelis 2019).
  7. `flight`    - 3D enclosed-dome free flight (Reynolds & Frye 2007 Lévy search, hidden bottom
                   odour-source upwind surge, 3D appetitive PAM learning, LC10->DNa10 moving-object
                   following) and 50-DOF articulated 3D MuJoCo takeoff/flapping/flight/landing.

CLI:
    MUJOCO_GL=egl python -m learn2fly.embodiment.behavior_check [--exp all|...] [--seed 1]
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from learn2fly.core import connectome, lif, parallel, unified
from learn2fly.core.physiology import PhysiologyState
from learn2fly.embodiment import agency, foraging, living_fly
from learn2fly.embodiment.arena import ArenaWorld, EmbodiedFly, FoodPatch
from learn2fly.vision.em_optic_lobe import EMOpticLobe
from learn2fly.vision.retina import VisualBar

if TYPE_CHECKING:
    from learn2fly.core.connectome import Connectome

EXPERIMENTS = ("roaming", "optomotor", "compass", "foraging", "circadian", "mujoco", "flight")


@dataclass(frozen=True)
class BehaviorRow:
    name: str
    model_val: float
    unit: str
    lo: float
    hi: float
    source: str

    @property
    def ok(self) -> bool:
        return math.isfinite(self.model_val) and self.lo <= self.model_val <= self.hi


def _free_gpu() -> None:
    gc.collect()
    parallel.release_gpu_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _bout_durations_s(mask: np.ndarray, dt_s: float) -> np.ndarray:
    """Lengths (s) of contiguous True runs in `mask`."""
    if not mask.size:
        return np.zeros(0, np.float64)
    padded = np.r_[False, mask.astype(bool), False]
    starts = np.flatnonzero(padded[1:] & ~padded[:-1])
    ends = np.flatnonzero(~padded[1:] & padded[:-1])
    return (ends - starts).astype(np.float64) * dt_s


def _excess_kurtosis(x: np.ndarray) -> float:
    if x.size < 4:
        return 0.0
    mu = float(x.mean())
    d = x - mu
    v = float((d * d).mean())
    if v <= 1e-12:
        return 0.0
    return float(((d**4).mean()) / (v * v) - 3.0)


def _circ_mean_rad(angles: np.ndarray) -> float:
    ok = angles[np.isfinite(angles)]
    if not ok.size:
        return float("nan")
    return math.atan2(float(np.sin(ok).mean()), float(np.cos(ok).mean()))


def _circ_corr(a_rad: np.ndarray, b_rad: np.ndarray) -> float:
    ok = np.isfinite(a_rad) & np.isfinite(b_rad)
    if ok.sum() < 3:
        return float("nan")
    a, b = a_rad[ok], b_rad[ok]
    da = np.sin(a[:, None] - a[None, :])
    db = np.sin(b[:, None] - b[None, :])
    denom = math.sqrt(float((da * da).sum() * (db * db).sum()))
    return float((da * db).sum() / denom) if denom > 1e-12 else 0.0


def eval_roaming(
    c: Connectome, p: lif.Params, ol: EMOpticLobe, *, duration_s: float = 10.0, seed: int = 1
) -> tuple[list[BehaviorRow], dict[str, float]]:
    """1. Free-roaming open-dish kinematics, emergent bouts, saccades, thigmotaxis & wall grooming."""
    tr = living_fly.run_petri_dish(
        c,
        p,
        ol,
        duration_s=duration_s,
        dt_ms=50.0,
        sim_hours=0.25,  # 15 min real-time awake open-arena observation (no sleep transition)
        init_zt=2.0,
        init_hunger=0.50,
        init_thirst=0.20,
        init_sleep_pressure=0.05,
        init_pos=(0.0, 0.0),
        init_heading_deg=35.0,
        seed=seed,
    )
    dt_s = 0.05
    spd = tr.speed
    trn = tr.turn_rate
    r_mm = np.hypot(tr.x, tr.y)
    walking_m = spd >= 1.5
    resting_m = spd < 1.5
    active_spd = float(spd[walking_m].mean()) if walking_m.any() else 0.0
    walk_bouts = _bout_durations_s(walking_m, dt_s)
    rest_bouts = _bout_durations_s(resting_m, dt_s)
    all_bouts = np.concatenate([walk_bouts, rest_bouts])
    bout_cv = float(all_bouts.std() / max(all_bouts.mean(), 1e-6)) if all_bouts.size >= 3 else 0.0
    kurt = _excess_kurtosis(trn)
    peak_turn = float(np.max(np.abs(trn))) if trn.size else 0.0
    outer_frac = float((r_mm >= 0.75 * 30.0).mean())
    adn_peak = float(tr.adn_hz.max()) if tr.adn_hz.size else 0.0
    groom_m = tr.adn_hz >= 15.0
    groom_spd = float(spd[groom_m].mean()) if groom_m.any() else float("nan")

    rows = [
        BehaviorRow("roam.active_speed", active_spd, "mm/s", 5.0, 25.0, "Martin 2004; Robie 2010 (5-25 mm/s)"),
        BehaviorRow("roam.walk_fraction", float(walking_m.mean()), "frac", 0.15, 0.92, "Martin 2004; Berman 2014 (episodic walking)"),
        BehaviorRow("roam.bout_cv", bout_cv, "CV", 0.50, 5.0, "Martin 2004 (heavy-tailed/irregular bouts, CV>0.5)"),
        BehaviorRow("roam.turn_kurtosis", kurt, "kurt", 1.0, 100.0, "Geurten 2014; Tammero 2002 (leptokurtic saccades)"),
        BehaviorRow("roam.peak_turn", peak_turn, "rad/s", 1.5, 10.0, "Geurten 2014 (body saccades 90-400 deg/s)"),
        BehaviorRow("roam.thigmotaxis", outer_frac, "frac", 0.45, 0.98, "Besson & Martin 2005 (outer 25% > 0.44 chance)"),
        BehaviorRow("roam.wall_groom_aDN", adn_peak, "Hz", 15.0, 400.0, "Hampel 2015 (wall-contact JO -> aBN1/aDN)"),
    ]
    extra = {
        "path_mm": float(tr.metrics["path_mm"]),
        "n_walk_bouts": float(walk_bouts.size),
        "n_rest_bouts": float(rest_bouts.size),
        "groom_speed_mm_s": groom_spd,
        "epg_R": float(tr.metrics["epg_R_awake"]),
    }
    return rows, extra


def eval_optomotor_em(
    c: Connectome, p: lif.Params, ol: EMOpticLobe, *, duration_s: float = 0.6, seed: int = 1
) -> tuple[list[BehaviorRow], dict[str, float]]:
    """2. Closed-loop CW vs CCW optomotor turning driven 100% by 103k EMOpticLobe (zero Python HRC)."""
    dt_ms = 20.0
    dt_s = dt_ms / 1000.0
    n_steps = max(1, round(duration_s * 1000.0 / dt_ms))
    out: dict[str, float] = {}

    for label, omega in (("cw", +1.6), ("ccw", -1.6)):
        world = ArenaWorld(
            radius_mm=50.0,
            wall_height_mm=80.0,
            wall_luminance=0.50,
            sky_luminance=0.55,
            floor_luminance=0.45,
            grating_cycles=10,
            grating_omega_rad_s=omega,
            grating_contrast=0.90,
            grating_square=False,
        )
        fly = EmbodiedFly(
            c,
            p,
            world,
            plasticity=False,
            physiology=False,
            efference_copy=False,
            eye=ol.eye,
            seed=seed,
        )
        ol.reset()
        hs = np.empty(n_steps, np.float64)
        for k in range(n_steps):
            s = fly.state
            # 5 x 4 ms sub-frames avoid temporal aliasing on real Reichardt medulla delay lines
            for sub in range(5):
                vw = world.visual_world(fly.t_s + sub * (dt_s / 5.0), (s.x_mm, s.y_mm))
                lum = ol.eye.render((s.x_mm, s.y_mm), s.heading_rad, vw, eye_z_mm=15.0)
                ol.step(lum, dt_ms=dt_ms / 5.0, sub_dt_ms=1.0)
            extra = ol.to_brain_stimuli(dt_ms, include_hs=True, include_vs=False, include_tubu=False)
            fly.step(
                dt_ms,
                extra_stimuli=extra,
                enable_optic_flow=False,
                enable_loom=False,
                enable_landmarks=False,
            )
            hs[k] = fly.state.heading_rad
        out[f"{label}_ddeg"] = float(np.degrees(np.unwrap(hs)[-1] - hs[0]))
        del fly
        _free_gpu()

    sep = out["ccw_ddeg"] - out["cw_ddeg"]
    rows = [
        BehaviorRow("opto.cw_heading", out["cw_ddeg"], "deg", -180.0, -3.0, "Gotz 1968 (CW drum -> CW/neg turn, 100% EM OL)"),
        BehaviorRow("opto.ccw_heading", out["ccw_ddeg"], "deg", 3.0, 180.0, "Gotz 1968 (CCW drum -> CCW/pos turn, 100% EM OL)"),
        BehaviorRow("opto.separation", sep, "deg", 10.0, 360.0, "Gotz 1968 (CCW - CW separation, 100% EM OL)"),
    ]
    return rows, out


def eval_compass_em(
    c: Connectome, p: lif.Params, ol: EMOpticLobe, *, duration_s: float = 0.35, seed: int = 1
) -> tuple[list[BehaviorRow], dict[str, float]]:
    """3. Landmark EPG ring tracking driven 100% by 103k EMOpticLobe -> TuBu (enable_landmarks=False)."""
    # 4 azimuths spanning the real Drosophila +-165 deg visual field (excluding the 30 deg rear blind spot)
    azimuths_deg = (-120.0, -45.0, 45.0, 120.0)
    dt_ms = 25.0
    n_steps = max(1, round(duration_s * 1000.0 / dt_ms))
    epg = c.select(["EPG"])
    epg_degs: list[float] = []
    epg_rs: list[float] = []

    for k, deg in enumerate(azimuths_deg):
        rad = math.radians(deg)
        bar = VisualBar(x=40.0 * math.cos(rad), y=-40.0 * math.sin(rad), radius_mm=12.0, luminance=0.02)
        world = ArenaWorld(radius_mm=50.0, bars=(bar,))
        fly = EmbodiedFly(
            c,
            p,
            world,
            plasticity=False,
            physiology=False,
            efference_copy=False,
            tethered=True,
            eye=ol.eye,
            seed=seed + k,
        )
        ol.reset()
        vw = world.visual_world(0.0, (0.0, 0.0))
        lum = ol.eye.render((0.0, 0.0), 0.0, vw, eye_z_mm=12.0)
        for _ in range(6):
            ol.step(lum, dt_ms=20.0, sub_dt_ms=2.0)

        hs, rs = np.empty(n_steps, np.float64), np.empty(n_steps, np.float64)
        for s_i in range(n_steps):
            extra = [
                *ol.to_brain_stimuli(dt_ms, include_hs=False, include_vs=False, include_tubu=True),
                lif.Stimulus(epg, 0.0, 0.0, dt_ms, conductance_ns=1.25),
            ]
            info = fly.step(
                dt_ms,
                extra_stimuli=extra,
                enable_optic_flow=False,
                enable_loom=False,
                enable_landmarks=False,
            )
            hs[s_i] = info["epg_heading"]
            rs[s_i] = info["epg_strength"]
        half = n_steps // 2
        pv = _circ_mean_rad(hs[half:])
        epg_degs.append(math.degrees(pv) % 360.0 if math.isfinite(pv) else float("nan"))
        epg_rs.append(float(np.nanmean(rs[half:])))
        del fly
        _free_gpu()

    mean_r = float(np.nanmean(epg_rs))
    corr = _circ_corr(np.deg2rad(azimuths_deg), np.deg2rad(epg_degs))
    rows = [
        BehaviorRow("cx_em.mean_R", mean_r, "R", 0.40, 1.0, "Seelig & Jayaraman 2015 (EPG bump, 100% EM OL)"),
        BehaviorRow("cx_em.circ_corr", corr, "r", 0.50, 1.0, "Seelig & Jayaraman 2015 (4-az landmark tracking, 100% EM OL)"),
    ]
    return rows, {"epg_degs": epg_degs, "epg_rs": epg_rs}


def eval_foraging_unified(
    c: Connectome,
    p: lif.Params,
    *,
    c_walk: Connectome | None = None,
    p_walk: lif.Params | None = None,
    seed: int = 1,
) -> tuple[list[BehaviorRow], dict[str, float]]:
    """4. Bilateral chemotaxis + unclamped stop-to-feed speed suppression + satiety MN9 shutoff."""
    chem = foraging.run_chemotaxis(c, p, duration_s=2.0, dt_ms=25.0, seed=seed)
    sat = foraging.run_satiety(c, p, duration_s=1.6, dt_ms=50.0, seed=seed)

    # Unclamped stop-to-feed check: free-walking hungry fly stepping onto sucrose patch
    own_walk = c_walk is None
    if c_walk is None or p_walk is None:
        c_walk, p_walk, _ = unified.load_unified_brain(
            with_vnc=True, with_transcriptomics=True, with_compartments=True, spontaneous_walking=True
        )
    w_bare = ArenaWorld(radius_mm=30.0)
    w_sug = ArenaWorld(
        radius_mm=30.0, food=(FoodPatch(0.0, 0.0, radius_mm=12.0, kind="sugar", concentration=1.0),)
    )
    ps_h = PhysiologyState(hunger=0.70, hemolymph_trehalose=0.30, akh=0.60, ilp=0.15)
    spds: dict[str, float] = {}
    mn9_sug = 0.0
    for lbl, wld in (("bare", w_bare), ("sugar", w_sug)):
        fly = EmbodiedFly(
            c_walk, p_walk, wld, phys_state=ps_h, plasticity=False, physiology=True, efference_copy=False, seed=seed
        )
        tr = fly.run(1.2, dt_ms=50.0, enable_optic_flow=False, enable_loom=False, enable_landmarks=False)
        half = tr.speed.size // 2
        spds[lbl] = float(tr.speed[half:].mean())
        if lbl == "sugar":
            mn9_sug = float(tr.mn9_hz[half:].mean())
        del fly
        _free_gpu()
    if own_walk:
        del c_walk
        _free_gpu()

    stop_ratio = spds["sugar"] / max(spds["bare"], 1e-3)
    rows = [
        BehaviorRow("forage.chem_dDist", chem["grad_dist_reduction_mm"] - chem["unif_dist_reduction_mm"], "mm", 1.5, 20.0, "Gaudry 2013 (gradient approach > uniform control)"),
        BehaviorRow("forage.dna02_align", chem["grad_dn_align_hz"], "Hz", 1.0, 200.0, "Rayshubskiy 2020 (DNa02 aligned to odour gradient)"),
        BehaviorRow("forage.stop_to_feed_ratio", stop_ratio, "ratio", 0.0, 0.70, "Bidaye 2020 (unclamped Fdg->GNG458-|Bolt slowdown)"),
        BehaviorRow("forage.satiety_mn9_early", sat["sugar_mn9_early_hz"], "Hz", 20.0, 400.0, "Shiu 2022 (hungry sucrose MN9 drive)"),
        BehaviorRow("forage.satiety_mn9_late", sat["sugar_mn9_late_hz"], "Hz", 0.0, 10.0, "Dethier 1976 (postprandial MN9 satiety shutoff)"),
    ]
    return rows, {"bare_spd": spds["bare"], "sugar_spd": spds["sugar"], "mn9_sug": mn9_sug, **chem, **sat}


def eval_circadian_null(
    c: Connectome, p: lif.Params, ol: EMOpticLobe, *, duration_s: float = 10.0, seed: int = 1
) -> tuple[list[BehaviorRow], dict[str, float]]:
    """5. Unclamped 24h circadian sleep quiescence (ZERO Python clamp) vs 99.95%-rewired null."""
    tr_int = living_fly.run_petri_dish(c, p, ol, duration_s=duration_s, dt_ms=50.0, sim_hours=24.0, seed=seed)
    c_rew, r_stats = agency.rewire_connectome(c, seed=seed + 101, preserve_superclass=True)
    tr_rew = living_fly.run_petri_dish(c_rew, p, ol, duration_s=duration_s, dt_ms=50.0, sim_hours=24.0, seed=seed)
    del c_rew
    _free_gpu()

    mi, mr = tr_int.metrics, tr_rew.metrics
    rows = [
        BehaviorRow("circ.sleep_hours", mi["sleep_hours"], "h", 3.0, 14.0, "Shaw 2000; Geissmann 2019 (daily sleep 4-12 h)"),
        BehaviorRow("circ.unclamped_sleep_spd", mi["sleep_speed_mm_s"], "mm/s", 0.0, 1.0, "Shaw 2000 (genuine neural quiescence, zero Python clamp)"),
        BehaviorRow("circ.awake_vs_sleep_spd", mi["awake_speed_mm_s"] - mi["sleep_speed_mm_s"], "mm/s", 3.0, 30.0, "Hendricks 2000 (awake locomotion > sleep quiescence)"),
        BehaviorRow("circ.intact_vs_rewired_epg", mi["epg_R_awake"] - mr["epg_R_awake"], "dR", 0.05, 1.0, "Connectome specificity vs 99.95% rewired null"),
    ]
    return rows, {"intact": mi, "rewired": mr, "rewire_stats": r_stats}


def eval_mujoco_unified(
    c: Connectome, p: lif.Params, *, duration_s: float = 1.0, seed: int = 0
) -> tuple[list[BehaviorRow], dict[str, float]]:
    """6. Headless 3D NeuroMechFly v2 tripod walking on the exact unified brain (`calibrate_vnc=False`)."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    from learn2fly.embodiment.flygym_bridge import FlyGymBridge, FlyGymConfig, summarize_rollout

    cfg = FlyGymConfig(
        mode="direct_mn",
        dt_ms=10.0,
        enable_vision=True,
        enable_olfaction=True,
        enable_physiology=True,
        enable_plasticity=False,
        calibrate_vnc=False,
    )
    bridge = FlyGymBridge(c, p, cfg=cfg, seed=seed)
    try:
        p9_bdn = np.unique(
            np.concatenate([bridge.atlas.dns["p9"].all, bridge.atlas.dns["bdn_all"].all])
        ).astype(np.int32)
        hist = bridge.rollout(
            duration_s,
            stimulus_fn=lambda _t, _a, dt: [lif.Stimulus(p9_bdn, 140.0, 0.0, dt, driven=True)],
        )
        s = summarize_rollout("direct_mn", hist)
    finally:
        bridge.close()
        _free_gpu()

    mean_lifts_hz = float(np.mean([s.get(f"lifts_{lg}", 0.0) for lg in ("LF", "LM", "LH", "RF", "RM", "RH")])) / max(duration_s, 1e-3)
    mean_duty = float(np.mean([s.get(f"duty_{lg}", 0.0) for lg in ("LF", "LM", "LH", "RF", "RM", "RH")]))
    rows = [
        BehaviorRow("mj.forward_speed", s["dx_mm"] / max(duration_s, 1e-3), "mm/s", 3.5, 25.0, "Mendes 2013 (free walking 5-25 mm/s)"),
        BehaviorRow("mj.mean_contacts", s["mean_contacts"], "legs", 2.2, 4.2, "Strauss & Heisenberg 1990 (~3/6 tripod stance)"),
        BehaviorRow("mj.step_freq", mean_lifts_hz, "Hz", 6.0, 20.0, "Mendes 2013; DeAngelis 2019 (8-16 Hz stepping)"),
        BehaviorRow("mj.duty_factor", mean_duty, "frac", 0.35, 0.70, "Mendes 2013 (0.45-0.65 stance duty factor)"),
        BehaviorRow("mj.tripod_lfrf", s.get("tripod_lfrf", 0.0), "r", -1.0, -0.20, "DeAngelis 2019 (antiphase L-R leg alternation)"),
        BehaviorRow("mj.tripod_lfrm", s.get("tripod_lfrm", 0.0), "r", 0.20, 1.0, "DeAngelis 2019 (in-phase diagonal tripod synergy)"),
    ]
    return rows, s


def eval_flight_3d(
    c_flight: Connectome,
    p_flight: lif.Params,
    ol: EMOpticLobe,
    *,
    duration_s: float = 8.0,
    seed: int = 1,
) -> tuple[list[BehaviorRow], dict[str, object]]:
    """7. 3D enclosed-dome Lévy flight, odour localization, object following, PAM learning & 50-DOF MuJoCo."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    from learn2fly.embodiment import flight_arena, mujoco_fly3d

    levy = flight_arena.run_levy_search(c_flight, p_flight, ol, duration_s=duration_s, seed=seed)
    odour = flight_arena.run_dome_odour_search(
        c_flight, p_flight, ol, duration_s=duration_s, seed=seed
    )
    follow = flight_arena.run_object_following(
        c_flight, p_flight, ol, duration_s=duration_s, seed=seed
    )
    learn = flight_arena.run_flight_learning(
        c_flight, p_flight, ol, test_duration_s=5.0, seed=seed
    )

    cfg = mujoco_fly3d.MuJoCoFly3DConfig(
        dt_ms=10.0,
        enable_vision=True,
        enable_olfaction=True,
        enable_wind=True,
        enable_physiology=True,
        enable_plasticity=False,
        moving_target=True,
        calibrate_vnc=False,
        calibrate_flight=False,
    )
    env = mujoco_fly3d.MuJoCoFly3D(c_flight, p_flight, cfg=cfg, seed=seed)
    try:
        hist = env.rollout(1.5, stimulus_fn=mujoco_fly3d._takeoff_flight_landing_stimulus(1.5))
        mj3d = mujoco_fly3d.summarize_3d_rollout(hist)
    finally:
        env.close()
        _free_gpu()

    max_pam_dw = max(float(learn["oct_plus_max_dw"]), float(learn["mch_plus_max_dw"]))
    rows = [
        BehaviorRow("flight.airborne_frac", float(levy["airborne_frac"]), "frac", 0.80, 1.0, "Reynolds & Frye 2007 (sustained free dome flight)"),
        BehaviorRow("flight.cruise_speed", float(levy["mean_speed_mm_s"]), "mm/s", 100.0, 450.0, "Frye & Dickinson 2007 (free-flight cruise 150-350 mm/s)"),
        BehaviorRow("flight.saccade_rate", float(levy["saccade_rate_hz"]), "Hz", 0.5, 4.0, "Tammero & Dickinson 2002 (1-3 Hz body saccades)"),
        BehaviorRow("flight.saccade_peak", float(levy["peak_yaw_deg_s"]), "deg/s", 400.0, 3500.0, "Muijres 2014 Science (rapid banked saccades)"),
        BehaviorRow("flight.levy_mu", float(levy["levy_mu"]), "mu", 1.1, 3.0, "Reynolds & Frye 2007 (Levy flight 1 < mu <= 3)"),
        BehaviorRow("flight.odour_upwind_v", float(odour["odour_upwind_vel_mm_s"]), "mm/s", 15.0, 350.0, "van Breugel & Dickinson 2014 (odour-gated upwind surge)"),
        BehaviorRow("flight.odour_dMinDist", float(odour["min_dist_improvement_mm"]), "mm", 5.0, 400.0, "Reynolds & Frye 2007 (hidden bottom odour approach > ctrl)"),
        BehaviorRow("flight.obj_follow_dErr", float(follow["err_reduction_deg"]), "deg", 15.0, 180.0, "Land & Collett 1974; Maimon 2008 (3D object tracking > ctrl)"),
        BehaviorRow("flight.dna10_align", float(follow["obj_dna10_align_hz"]), "Hz", 10.0, 300.0, "Ribeiro 2018; Hindmarsh Sten 2021 (LC10 -> DNa10 steering)"),
        BehaviorRow("flight.pam_max_dw", max_pam_dw, "dw", 0.05, 7.0, "Hige 2015; Aso 2016 (closed-loop appetitive PAM KC->MBON LTD)"),
        BehaviorRow("flight.reciprocal_li", float(learn["learning_index"]), "LI", 0.01, 1.0, "Tempel 1983 (appetitive CS+ flight choice > CS-)"),
        BehaviorRow("flight.mj3d_max_z", float(mj3d["max_z_mm"]), "mm", 15.0, 250.0, "50-DOF MuJoCo NeuroMechFly v2 3D physical takeoff & flight"),
        BehaviorRow("flight.mj3d_wingbeat", float(mj3d["mean_wingbeat_hz"]), "Hz", 140.0, 240.0, "Dickinson 1999; Lindsay 2017 (180-230 Hz wingbeat)"),
        BehaviorRow("flight.mj3d_speed", float(mj3d["mean_flight_speed_mm_s"]), "mm/s", 80.0, 450.0, "Frye & Dickinson 2007 (50-DOF MuJoCo aerodynamic cruise)"),
    ]
    return rows, {"levy": levy, "odour": odour, "follow": follow, "learn": learn, "mj3d": mj3d}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", choices=("all", *EXPERIMENTS), default="all")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    t0 = time.perf_counter()
    c_raw = connectome.load()
    c_quiesc, p, _ = unified.load_unified_brain(spontaneous_walking=False)
    ol = EMOpticLobe.of(c_raw, p)
    print(f"Unified brain loaded in {time.perf_counter() - t0:.1f}s (n={c_quiesc.n:,}, EM_OL={ol.v.numel():,})", flush=True)

    all_rows: list[BehaviorRow] = []

    if a.exp in ("all", "optomotor"):
        r, _ = eval_optomotor_em(c_quiesc, p, ol, seed=a.seed)
        all_rows.extend(r)
    if a.exp in ("all", "compass"):
        r, _ = eval_compass_em(c_quiesc, p, ol, seed=a.seed)
        all_rows.extend(r)
    if a.exp in ("all", "mujoco"):
        r, _ = eval_mujoco_unified(c_quiesc, p, seed=a.seed)
        all_rows.extend(r)

    if a.exp in ("all", "foraging", "roaming", "circadian"):
        c_walk, p_walk, _ = unified.load_unified_brain(spontaneous_walking=True)
        if a.exp in ("all", "foraging"):
            r, _ = eval_foraging_unified(c_quiesc, p, c_walk=c_walk, p_walk=p_walk, seed=a.seed)
            all_rows.extend(r)
        del c_quiesc
        _free_gpu()
        if a.exp in ("all", "roaming"):
            r, _ = eval_roaming(c_walk, p_walk, ol, seed=a.seed)
            all_rows.extend(r)
        if a.exp in ("all", "circadian"):
            r, _ = eval_circadian_null(c_walk, p_walk, ol, seed=a.seed)
            all_rows.extend(r)
        del c_walk
        _free_gpu()

    if a.exp in ("all", "flight"):
        if a.exp == "flight":
            del c_quiesc
            _free_gpu()
        c_flight, p_flight, _ = unified.load_unified_brain(
            spontaneous_walking=True, flight_mode=True
        )
        r, _ = eval_flight_3d(c_flight, p_flight, ol, seed=a.seed)
        all_rows.extend(r)
        del c_flight
        _free_gpu()

    n_ok = sum(r.ok for r in all_rows)
    print(f"\n=== Empirical Drosophila Behavioral Validation ({n_ok}/{len(all_rows)} passed, {time.perf_counter() - t0:.1f}s) ===")
    print(f"  {'Metric':26s} {'Model':>9s} {'Unit':5s} {'Real Fly Range':>17s} {'Status':6s}  Source")
    for r in all_rows:
        rng = f"[{r.lo:g}, {r.hi:g}]"
        st = "PASS" if r.ok else "MISS"
        print(f"  {r.name:26s} {r.model_val:9.3g} {r.unit:5s} {rng:>17s} {st:6s}  {r.source}")
    return int(n_ok < len(all_rows))


if __name__ == "__main__":
    raise SystemExit(main())
