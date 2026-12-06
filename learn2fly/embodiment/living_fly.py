"""Unified living petri-dish fly: single verified MaleCNS brain (3D multi-compartment cables +
Davie/Ozel transcriptomics + compass + foraging + VNC + real stop-to-feed/groom mutual inhibition)
+ live 103k-neuron EM optic lobe (100% of vision from R1-R8 photoreceptors, zero Python shortcuts)
+ zero Python behavioral overrides (no coin-flip pauses, no hardcoded local search, no kinematic
clamps), plus interactive HTML5 replay & unified-brain 3D MuJoCo video.

Strictly benign / appetitive protocols only: zero shock, zero aversive reinforcement, zero
noxious/bitter stimuli, zero predator looms, and zero neural lesions.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from learn2fly.core import compartments, connectome, lif, unified
from learn2fly.core.physiology import PhysiologyState
from learn2fly.embodiment.agency import (
    FOOD_XY,
    LANDMARK_XY,
    NOVEL_ODOUR_XY,
    WATER_XY,
    build_natural_world,
)
from learn2fly.embodiment.arena import ArenaFlyState, EmbodiedFly
from learn2fly.embodiment.foraging import appetitive_plasticity_config
from learn2fly.vision.em_optic_lobe import EMOpticLobe

if TYPE_CHECKING:
    from learn2fly.core.connectome import Connectome

LIVING_STATES = ("walking", "grooming", "feeding", "drinking", "resting", "sleeping")


def build_living_brain() -> tuple[Connectome, lif.Params, compartments.MultiCompartmentModel, EMOpticLobe]:
    """Assemble the single unified MaleCNS brain + live 103k-neuron GPU EM optic lobe."""
    c_raw = connectome.load()
    c, p, mc = unified.load_unified_brain(
        with_vnc=True,
        with_transcriptomics=True,
        with_compartments=True,
        spontaneous_walking=True,
    )
    ol = EMOpticLobe.of(c_raw, p)
    assert mc is not None
    return c, p, mc, ol


@dataclass
class LivingFlyTrace:
    """Rich per-step trajectory, ethogram, neural readout, and physiology trace for replay."""

    t_s: np.ndarray
    zt_hours: np.ndarray
    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    speed: np.ndarray
    turn_rate: np.ndarray
    mn9_hz: np.ndarray
    adn_hz: np.ndarray
    dna02_l_hz: np.ndarray
    dna02_r_hz: np.ndarray
    epg_heading: np.ndarray
    epg_strength: np.ndarray
    epg_ring16: np.ndarray  # (T, 16) normalized 16-node EPG activity profile
    em_hs_l_mv: np.ndarray
    em_hs_r_mv: np.ndarray
    hunger: np.ndarray
    thirst: np.ndarray
    sleep_pressure: np.ndarray
    asleep: np.ndarray
    persistence: np.ndarray
    ethogram: list[str]
    metrics: dict[str, float]


def run_petri_dish(
    c: Connectome,
    p: lif.Params,
    ol: EMOpticLobe,
    *,
    duration_s: float = 12.0,
    dt_ms: float = 50.0,
    sim_hours: float = 24.0,
    init_zt: float = 1.5,
    init_hunger: float = 0.58,
    init_thirst: float = 0.35,
    init_sleep_pressure: float = 0.14,
    init_pos: tuple[float, float] = (2.0, 1.0),
    init_heading_deg: float = 45.0,
    seed: int = 1,
) -> LivingFlyTrace:
    """Run the unified living fly in a benign petri dish driven by the real 103k EM optic lobe."""
    phys_time_scale = (sim_hours * 3600.0) / max(duration_s, 1e-3)
    world = build_natural_world(init_zt)
    init_phys = PhysiologyState(
        zt_hours=init_zt,
        hemolymph_trehalose=max(0.0, 1.0 - init_hunger),
        hunger=init_hunger,
        thirst=init_thirst,
        sleep_pressure=init_sleep_pressure,
    )

    fly = EmbodiedFly(
        c,
        p,
        world,
        state=ArenaFlyState(
            x_mm=init_pos[0],
            y_mm=init_pos[1],
            heading_rad=math.radians(init_heading_deg),
        ),
        phys_state=init_phys,
        plasticity=True,
        plasticity_cfg=appetitive_plasticity_config(),
        physiology=True,
        phys_time_scale=phys_time_scale,
        efference_copy=True,
        eye=ol.eye,
        wake_drive_hz=0.0,  # ZERO external wake forcing
        seed=seed,
    )

    # Real MaleCNS sensory, grooming, steering, and compass indices
    epg_idx = c.select(["EPG"])
    jo_groom = c.select(["JO-FV", "JO-EV1", "JO-EV3"])
    abn1_idx = c.select(["SAD093"])
    adn12_idx = c.select(["DNg62", "DNge078"])
    adn_idx = np.unique(np.concatenate([abn1_idx, adn12_idx])).astype(np.int32)
    types_s = c.neurons["type"].fillna("").astype(str)
    sides_s = c.neurons["somaSide"].fillna("").astype(str) if "somaSide" in c.neurons else types_s * 0
    dna02_l = np.flatnonzero((types_s == "DNa02") & (sides_s == "L")).astype(np.int32)
    dna02_r = np.flatnonzero((types_s == "DNa02") & (sides_s == "R")).astype(np.int32)
    tac_mask = c.neurons["class"].fillna("").astype(str) == "mechanosensory_tactile"
    tac_l = np.flatnonzero(tac_mask & (sides_s == "L")).astype(np.int32)
    tac_r = np.flatnonzero(tac_mask & (sides_s == "R")).astype(np.int32)

    fly.record_idx = np.unique(
        np.concatenate([fly.record_idx, epg_idx, adn_idx, dna02_l, dna02_r])
    ).astype(np.int32)

    # Map EPG cells onto their 16-node EB ring for live animated ring telemetry
    ring_bins = fly.vision.epg_ring if hasattr(fly.vision, "epg_ring") else None

    ol.reset()
    # Brief grey equilibrium warmup so EM optic-lobe LPTCs start balanced (zero initial turn bias)
    vw_eq = build_natural_world(init_zt).visual_world(0.0, init_pos)
    lum_eq = ol.eye.render(init_pos, math.radians(init_heading_deg), vw_eq, eye_z_mm=12.0)
    for _ in range(5):
        ol.step(lum_eq, dt_ms=20.0, sub_dt_ms=2.0)
    n_steps = max(1, round(duration_s * 1000.0 / dt_ms))
    dt_s = dt_ms / 1000.0
    n_ol_sub = max(2, round(dt_ms / 12.5))  # 4 sub-frames per 50 ms (~12.5 ms visual cadence)

    t_arr = np.empty(n_steps, np.float64)
    zt_arr = np.empty(n_steps, np.float64)
    x_arr = np.empty(n_steps, np.float64)
    y_arr = np.empty(n_steps, np.float64)
    h_arr = np.empty(n_steps, np.float64)
    spd_arr = np.empty(n_steps, np.float64)
    trn_arr = np.empty(n_steps, np.float64)
    mn9_arr = np.empty(n_steps, np.float64)
    adn_arr = np.empty(n_steps, np.float64)
    d2l_arr = np.empty(n_steps, np.float64)
    d2r_arr = np.empty(n_steps, np.float64)
    epg_h = np.empty(n_steps, np.float64)
    epg_r = np.empty(n_steps, np.float64)
    epg_ring_hist = np.zeros((n_steps, 16), np.float32)
    hs_l_arr = np.empty(n_steps, np.float64)
    hs_r_arr = np.empty(n_steps, np.float64)
    hun_arr = np.empty(n_steps, np.float64)
    thi_arr = np.empty(n_steps, np.float64)
    sp_arr = np.empty(n_steps, np.float64)
    asl_arr = np.empty(n_steps, bool)
    per_arr = np.empty(n_steps, np.float64)
    ethogram: list[str] = []

    last_applied_zt = init_zt
    last_was_asleep = False

    for k in range(n_steps):
        ps = fly.phys.state if fly.phys is not None else init_phys
        zt_now = init_zt if ps.zt_hours is None else ps.zt_hours
        fly.world = build_natural_world(zt_now)

        # Refresh Physiology rules whenever ZT shifts >= 0.5 h or sleep state flips
        if fly.phys is not None and fly.session is not None and (
            abs(zt_now - last_applied_zt) >= 0.5 or ps.asleep != last_was_asleep
        ):
            fly.session.c = fly.phys.apply(fly._working_c, fly.p, ps)
            fly._applied_phys = ps
            last_applied_zt = zt_now
            last_was_asleep = ps.asleep

        # 1. Step live 103,268-neuron EM Optic Lobe from real R1-R8 photoreceptors!
        s = fly.state
        for sub in range(n_ol_sub):
            ts = fly.t_s + sub * (dt_s / n_ol_sub)
            vw = fly.world.visual_world(ts, (s.x_mm, s.y_mm))
            lum = ol.eye.render((s.x_mm, s.y_mm), s.heading_rad, vw, eye_z_mm=12.0)
            ol.step(lum, dt_ms=dt_ms / n_ol_sub, sub_dt_ms=2.0)

        ol_read = ol.readout_lptc()
        hs_l_arr[k] = float(ol_read.get("HSE_L", 0.0) + ol_read.get("HSN_L", 0.0)) * 0.5
        hs_r_arr[k] = float(ol_read.get("HSE_R", 0.0) + ol_read.get("HSN_R", 0.0)) * 0.5

        extra: list[lif.Stimulus] = []
        if not ps.asleep:
            extra.extend(ol.to_brain_stimuli(dt_ms, include_hs=True, include_vs=False, include_tubu=True))
            if epg_idx.size:
                # Uniform non-directional awake ring tone (zero directional or landmark information)
                extra.append(lif.Stimulus(epg_idx, 0.0, 0.0, dt_ms, conductance_ns=1.25))

        # 2. Physical wall/pillar contact mechanosensation -> unilateral tactile + antennal JO
        #    (ZERO synthetic dust timer; grooming fires only from genuine physical contact!)
        if s.wall_contact > 0.0 and not ps.asleep:
            wall_ang = math.atan2(-s.y_mm, -s.x_mm)
            rel = math.atan2(math.sin(wall_ang - s.heading_rad), math.cos(wall_ang - s.heading_rad))
            if rel >= 0.0 and tac_r.size:
                extra.append(lif.Stimulus(tac_r, 50.0 * s.wall_contact, 0.0, dt_ms))
            elif rel < 0.0 and tac_l.size:
                extra.append(lif.Stimulus(tac_l, 50.0 * s.wall_contact, 0.0, dt_ms))
            if jo_groom.size:
                extra.append(lif.Stimulus(jo_groom, 90.0 * s.wall_contact, 0.0, dt_ms))

        # 3. Run unified 3D multi-compartment transcriptomic brain on CUDA
        #    100% of vision (optic flow AND landmarks) comes from EMOpticLobe — ALL Python
        #    shortcut visual encoders disabled (`enable_optic_flow=False`, `enable_landmarks=False`).
        t0_ms = fly.session.t_ms
        stims = fly._encode_sensory(
            dt_ms,
            extra_stimuli=extra,
            enable_optic_flow=False,
            enable_loom=False,
            enable_landmarks=False,
        )
        sp_rec = fly.session.run(dt_ms, stims, record=fly.record_idx)[0]

        # Read real grooming (`aBN1`/`aDN1`/`aDN2`), feeding (`MN9`), steering (`DNa02`), and EPG ring
        r_abn1 = float(sp_rec.rate(abn1_idx, t0_ms, t0_ms + dt_ms)) if abn1_idx.size else 0.0
        r_adn12 = float(sp_rec.rate(adn12_idx, t0_ms, t0_ms + dt_ms)) if adn12_idx.size else 0.0
        adn_hz = max(r_abn1, r_adn12)
        mn9_hz = float(sp_rec.rate(fly.body.motors["rostrum"], t0_ms, t0_ms + dt_ms))
        r_d2l = float(sp_rec.rate(dna02_l, t0_ms, t0_ms + dt_ms)) if dna02_l.size else 0.0
        r_d2r = float(sp_rec.rate(dna02_r, t0_ms, t0_ms + dt_ms)) if dna02_r.size else 0.0

        # 4. Strict zero-cheat motor decoding & integration: ZERO kinematic clamps, ZERO coin-flip
        #    pauses, ZERO hardcoded local-search turns. Every speed/heading change comes solely from
        #    decoded MaleCNS DN + VNC motor neuron spikes.
        info = fly._decode_and_integrate(sp_rec, t0_ms, t0_ms + dt_ms, dt_s)
        fly.t_s += dt_s
        ps_after = fly.phys.state if fly.phys is not None else init_phys

        is_grooming = (not ps.asleep) and (adn_hz >= 15.0)
        is_feeding = (not ps.asleep) and (mn9_hz >= 25.0) and (s.on_sugar > 0.0 or s.on_water > 0.0)

        # Decode 16-node EPG activity profile for live compass ring animation
        if ring_bins is not None and epg_idx.size:
            epg_rates = np.array(
                [float(sp_rec.rate(np.array([idx], np.int32), t0_ms, t0_ms + dt_ms)) for idx in epg_idx],
                np.float64,
            )
            prof = np.bincount(ring_bins, weights=epg_rates, minlength=16)
            cnts = np.maximum(np.bincount(ring_bins, minlength=16), 1)
            prof /= cnts
            mx = float(prof.max())
            epg_ring_hist[k] = (prof / mx if mx > 1e-3 else prof).astype(np.float32)

        # Classify observable behavioral state strictly from neural & kinematic readouts
        if ps.asleep:
            state_lbl = "sleeping"
        elif is_feeding and s.on_sugar > 0.0:
            state_lbl = "feeding"
        elif is_feeding and s.on_water > 0.0:
            state_lbl = "drinking"
        elif is_grooming:
            state_lbl = "grooming"
        elif s.speed_mm_s < 1.5:
            state_lbl = "resting"
        else:
            state_lbl = "walking"

        t_arr[k] = fly.t_s
        zt_arr[k] = zt_now if ps_after.zt_hours is None else ps_after.zt_hours
        x_arr[k] = s.x_mm
        y_arr[k] = s.y_mm
        h_arr[k] = s.heading_rad
        spd_arr[k] = s.speed_mm_s
        trn_arr[k] = s.turn_rate_rad_s
        mn9_arr[k] = mn9_hz
        adn_arr[k] = adn_hz
        d2l_arr[k] = r_d2l
        d2r_arr[k] = r_d2r
        epg_h[k] = info["epg_heading"]
        epg_r[k] = info["epg_strength"]
        hun_arr[k] = ps_after.hunger
        thi_arr[k] = ps_after.thirst
        sp_arr[k] = ps_after.sleep_pressure
        asl_arr[k] = ps.asleep
        per_arr[k] = ps_after.persistence
        ethogram.append(state_lbl)

    dx, dy = np.diff(x_arr), np.diff(y_arr)
    path_mm = float(np.hypot(dx, dy).sum()) if dx.size else 0.0
    awake_mask = ~asl_arr
    counts = {st: ethogram.count(st) for st in LIVING_STATES}
    p_etho = np.array([counts[st] for st in LIVING_STATES], np.float64)
    p_nz = p_etho[p_etho > 0] / max(p_etho.sum(), 1.0)
    etho_h = float(-(p_nz * np.log2(p_nz)).sum()) if p_nz.size > 1 else 0.0
    n_bouts = 1 + sum(a != b for a, b in itertools.pairwise(ethogram))

    metrics = {
        "duration_s": float(duration_s),
        "sim_hours": float(sim_hours),
        "path_mm": path_mm,
        "awake_speed_mm_s": float(spd_arr[awake_mask].mean()) if awake_mask.any() else 0.0,
        "sleep_speed_mm_s": float(spd_arr[asl_arr].mean()) if asl_arr.any() else 0.0,
        "epg_R_awake": float(np.nanmean(epg_r[awake_mask])) if awake_mask.any() else 0.0,
        "sugar_eaten": float(fly.sugar_eaten),
        "water_drunk": float(fly.water_drunk),
        "mn9_peak_hz": float(mn9_arr.max()),
        "adn_peak_hz": float(adn_arr.max()),
        "hunger_start": float(init_hunger),
        "hunger_min": float(hun_arr.min()),
        "hunger_end": float(hun_arr[-1]),
        "sleep_hours": float(asl_arr.mean() * sim_hours),
        "ethogram_entropy_bits": etho_h,
        "behavioral_bouts": float(n_bouts),
        "plast_total": fly.plastic_summary()["total"],
        **{f"frac_{st}": float(counts[st] / n_steps) for st in LIVING_STATES},
    }

    del fly
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return LivingFlyTrace(
        t_s=t_arr,
        zt_hours=zt_arr,
        x=x_arr,
        y=y_arr,
        heading=h_arr,
        speed=spd_arr,
        turn_rate=trn_arr,
        mn9_hz=mn9_arr,
        adn_hz=adn_arr,
        dna02_l_hz=d2l_arr,
        dna02_r_hz=d2r_arr,
        epg_heading=epg_h,
        epg_strength=epg_r,
        epg_ring16=epg_ring_hist,
        em_hs_l_mv=hs_l_arr,
        em_hs_r_mv=hs_r_arr,
        hunger=hun_arr,
        thirst=thi_arr,
        sleep_pressure=sp_arr,
        asleep=asl_arr,
        persistence=per_arr,
        ethogram=ethogram,
        metrics=metrics,
    )


def render_petri_dish_html(
    trace: LivingFlyTrace,
    out_path: str | Path,
    *,
    mujoco_strip_path: str | Path | None = None,
) -> Path:
    """Write a self-contained interactive HTML5 animated petri-dish replay + live neural viewer."""
    payload = {
        "t": [round(float(v), 3) for v in trace.t_s],
        "zt": [round(float(1.5 + t * (trace.metrics["sim_hours"] / max(trace.metrics["duration_s"], 1e-3))), 2) for t in trace.t_s],
        "x": [round(float(v), 2) for v in trace.x],
        "y": [round(float(v), 2) for v in trace.y],
        "h": [round(float(v), 3) for v in trace.heading],
        "spd": [round(float(v), 2) for v in trace.speed],
        "mn9": [round(float(v), 1) for v in trace.mn9_hz],
        "adn": [round(float(v), 1) for v in trace.adn_hz],
        "d2l": [round(float(v), 1) for v in trace.dna02_l_hz],
        "d2r": [round(float(v), 1) for v in trace.dna02_r_hz],
        "epgH": [0.0 if not math.isfinite(v) else round(float(v), 3) for v in trace.epg_heading],
        "epgR": [round(float(v), 3) for v in trace.epg_strength],
        "ring": [[round(float(x), 2) for x in row] for row in trace.epg_ring16],
        "hsL": [round(float(v), 2) for v in trace.em_hs_l_mv],
        "hsR": [round(float(v), 2) for v in trace.em_hs_r_mv],
        "hun": [round(float(v), 3) for v in trace.hunger],
        "thi": [round(float(v), 3) for v in trace.thirst],
        "slp": [round(float(v), 3) for v in trace.sleep_pressure],
        "asl": [int(v) for v in trace.asleep],
        "eth": trace.ethogram,
        "food": list(FOOD_XY),
        "water": list(WATER_XY),
        "novel": list(NOVEL_ODOUR_XY),
        "bar": list(LANDMARK_XY),
    }
    m = trace.metrics
    strip_html = ""
    if mujoco_strip_path is not None and Path(mujoco_strip_path).exists():
        strip_html = f"""
<div class="box" style="margin-top:12px">
  <div class="hdr">
    <h3>3D NeuroMechFly v2 MuJoCo — Pure-Connectome Stepping (direct_mn, zero CPG)</h3>
    <span class="pill">42 DOFs &middot; 381 Leg MNs &middot; 650 FeCO</span>
  </div>
  <img src="{Path(mujoco_strip_path).resolve()}" alt="3D MuJoCo NeuroMechFly stepping frames" style="width:100%;border-radius:6px;display:block"/>
</div>"""

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
*{{box-sizing:border-box}}
body{{margin:0;padding:0;font-family:var(--font-sans);color:var(--foreground);font-size:12px;line-height:1.4}}
.box{{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);padding:12px 14px}}
.top{{display:grid;grid-template-columns:346px 1fr;gap:12px;align-items:start}}
.hdr{{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;gap:8px}}
h3{{margin:0;font-size:13px;font-weight:600}}
.pill{{font-family:var(--font-mono);font-size:10.5px;padding:2px 8px;border-radius:99px;background:var(--secondary);color:var(--foreground);border:1px solid var(--border)}}
.ctrl{{display:flex;align-items:center;gap:8px;margin-top:8px;flex-wrap:wrap}}
button{{background:var(--primary);color:var(--primary-foreground);border:0;border-radius:6px;padding:4px 10px;font-size:11.5px;font-weight:600;cursor:pointer}}
button.sec{{background:var(--secondary);color:var(--foreground);border:1px solid var(--border)}}
input[type=range]{{flex:1;min-width:120px;accent-color:var(--primary)}}
.kv{{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:8px}}
.stat{{background:var(--secondary);border-radius:6px;padding:6px 8px}}
.stat .k{{font-size:10px;color:var(--muted-foreground);text-transform:uppercase;letter-spacing:.03em}}
.stat .v{{font-family:var(--font-mono);font-size:13px;font-weight:600}}
.mrow{{display:grid;grid-template-columns:108px 1fr 48px;gap:6px;align-items:center;margin-bottom:5px;font-size:11px}}
.mtrack{{height:8px;background:var(--secondary);border-radius:4px;overflow:hidden}}
.mfill{{height:100%;border-radius:4px;transition:width 40ms linear}}
.mval{{font-family:var(--font-mono);font-size:10.5px;text-align:right;color:var(--muted-foreground)}}
.leg{{display:flex;gap:10px;flex-wrap:wrap;font-size:10.5px;color:var(--muted-foreground);margin-top:6px}}
.sw{{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:3px;vertical-align:middle}}
</style></head><body>
<div class="top">
  <div class="box">
    <div class="hdr">
      <h3>Living MaleCNS Fly — Petri Dish</h3>
      <span id="statePill" class="pill">walking</span>
    </div>
    <canvas id="dish" width="316" height="316" style="display:block;margin:0 auto;border-radius:8px"></canvas>
    <div class="ctrl">
      <button id="playBtn">Pause</button>
      <button id="spdBtn" class="sec">1x</button>
      <input id="scrub" type="range" min="0" max="{len(trace.t_s) - 1}" value="0"/>
      <span id="ztLbl" class="pill">ZT 1.5</span>
    </div>
  </div>
  <div class="box">
    <div class="hdr">
      <h3>Live Neural &amp; Homeostatic Readout</h3>
      <span class="pill">169.5k Nodes &middot; 103k EM OL</span>
    </div>
    <div class="kv">
      <div class="stat"><div class="k">Speed / Path</div><div class="v"><span id="vSpd">0.0</span> mm/s &middot; {m['path_mm']:.0f} mm</div></div>
      <div class="stat"><div class="k">Sugar / Bouts</div><div class="v">{m['sugar_eaten']:.2f} &middot; {int(m['behavioral_bouts'])} bouts</div></div>
      <div class="stat"><div class="k">EPG Compass R</div><div class="v"><span id="vEpgR">0.00</span> (awake {m['epg_R_awake']:.2f})</div></div>
      <div class="stat"><div class="k">Sleep Speed</div><div class="v">{m['sleep_speed_mm_s']:.2f} mm/s ({m['sleep_hours']:.1f} h)</div></div>
    </div>
    <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px">
      <canvas id="ring" width="84" height="84" style="flex-shrink:0"></canvas>
      <div style="flex:1">
        <div class="mrow"><span>Hunger</span><div class="mtrack"><div id="bHun" class="mfill" style="background:var(--warning)"></div></div><span id="tHun" class="mval">0</span></div>
        <div class="mrow"><span>Thirst</span><div class="mtrack"><div id="bThi" class="mfill" style="background:var(--info)"></div></div><span id="tThi" class="mval">0</span></div>
        <div class="mrow"><span>Sleep Press.</span><div class="mtrack"><div id="bSlp" class="mfill" style="background:var(--chart-2)"></div></div><span id="tSlp" class="mval">0</span></div>
        <div class="mrow"><span>MN9 Feed</span><div class="mtrack"><div id="bMn9" class="mfill" style="background:var(--success)"></div></div><span id="tMn9" class="mval">0</span></div>
        <div class="mrow"><span>aDN Groom</span><div class="mtrack"><div id="bAdn" class="mfill" style="background:var(--chart-4)"></div></div><span id="tAdn" class="mval">0</span></div>
      </div>
    </div>
    <canvas id="timeline" width="320" height="86" style="width:100%;height:86px;display:block"></canvas>
    <div class="leg">
      <span><i class="sw" style="background:#3b82f6"></i>Walk</span>
      <span><i class="sw" style="background:#a855f7"></i>Groom</span>
      <span><i class="sw" style="background:#22c55e"></i>Feed</span>
      <span><i class="sw" style="background:#06b6d4"></i>Drink</span>
      <span><i class="sw" style="background:#64748b"></i>Rest</span>
      <span><i class="sw" style="background:#1e3a8a"></i>Sleep</span>
    </div>
  </div>
</div>
{strip_html}
<script>
const D = {json.dumps(payload, separators=(",", ":"))};
const COLORS = {{
  walking: "#3b82f6", local_search: "#f59e0b", grooming: "#a855f7",
  feeding: "#22c55e", drinking: "#06b6d4", resting: "#64748b", sleeping: "#1e3a8a"
}};
const dish = document.getElementById("dish"), ctx = dish.getContext("2d");
const ringC = document.getElementById("ring"), rctx = ringC.getContext("2d");
const tlC = document.getElementById("timeline"), tctx = tlC.getContext("2d");
const scrub = document.getElementById("scrub");
const playBtn = document.getElementById("playBtn");
const spdBtn = document.getElementById("spdBtn");
let idx = Math.floor(D.t.length * 0.14), playing = true, speedMult = 1, lastTs = 0;

function draw(i) {{
  const W = dish.width, cx = W/2, cy = W/2, sc = 4.65;
  const zt = D.zt[i] % 24;
  const day = 0.5 + 0.5 * Math.cos(2*Math.PI*(zt - 6)/24);
  const bg = Math.round(14 + 26 * day);
  ctx.clearRect(0, 0, W, W);
  ctx.fillStyle = `rgb(${{bg}},${{bg+3}},${{bg+10}})`;
  ctx.beginPath(); ctx.arc(cx, cy, 30*sc, 0, Math.PI*2); ctx.fill();
  ctx.strokeStyle = "rgba(148,163,184,0.35)"; ctx.lineWidth = 2; ctx.stroke();

  // Odour plumes & sugar/water drops
  const fx = cx + D.food[0]*sc, fy = cy - D.food[1]*sc;
  const g1 = ctx.createRadialGradient(fx, fy, 4, fx, fy, 18*sc);
  g1.addColorStop(0, "rgba(34,197,94,0.28)"); g1.addColorStop(1, "rgba(34,197,94,0)");
  ctx.fillStyle = g1; ctx.beginPath(); ctx.arc(fx, fy, 18*sc, 0, Math.PI*2); ctx.fill();
  ctx.fillStyle = "rgba(34,197,94,0.45)"; ctx.strokeStyle = "#22c55e"; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.arc(fx, fy, 5.8*sc, 0, Math.PI*2); ctx.fill(); ctx.stroke();

  const wx = cx + D.water[0]*sc, wy = cy - D.water[1]*sc;
  ctx.fillStyle = "rgba(6,182,212,0.35)"; ctx.strokeStyle = "#06b6d4";
  ctx.beginPath(); ctx.arc(wx, wy, 5.8*sc, 0, Math.PI*2); ctx.fill(); ctx.stroke();

  const bx = cx + D.bar[0]*sc, by = cy - D.bar[1]*sc;
  ctx.fillStyle = "rgba(226,232,240,0.75)";
  ctx.beginPath(); ctx.arc(bx, by, 4.5*sc, 0, Math.PI*2); ctx.fill();

  ctx.fillStyle = "rgba(226,232,240,0.75)"; ctx.font = "10px monospace"; ctx.textAlign = "center";
  ctx.fillText("Sugar", fx, fy + 3); ctx.fillText("Water", wx, wy + 3); ctx.fillText("Bar", bx, by - 24);

  // Colored ethogram trajectory up to frame i
  for (let k = 1; k <= i; k++) {{
    ctx.strokeStyle = COLORS[D.eth[k]] || "#3b82f6";
    ctx.lineWidth = 2.0; ctx.globalAlpha = 0.25 + 0.75 * (k / Math.max(i, 1));
    ctx.beginPath();
    ctx.moveTo(cx + D.x[k-1]*sc, cy - D.y[k-1]*sc);
    ctx.lineTo(cx + D.x[k]*sc, cy - D.y[k]*sc);
    ctx.stroke();
  }}
  ctx.globalAlpha = 1.0;

  // Animated fruit fly body
  const px = cx + D.x[i]*sc, py = cy - D.y[i]*sc, hd = -D.h[i], st = D.eth[i];
  ctx.save(); ctx.translate(px, py); ctx.rotate(hd);
  const legPhase = st === "walking" || st === "local_search" ? Math.sin(i * 1.4) * 3.5 : 0;
  const groomPhase = st === "grooming" ? Math.sin(i * 2.5) * 4.0 : 0;
  ctx.strokeStyle = "#cbd5e1"; ctx.lineWidth = 1.2;
  for (const sgn of [-1, 1]) {{
    // 3 legs per side
    ctx.beginPath(); ctx.moveTo(3, sgn*2); ctx.lineTo(7 + (st==="grooming"?groomPhase*sgn:legPhase*sgn), sgn*(st==="sleeping"?4:8)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, sgn*2); ctx.lineTo(-legPhase*sgn, sgn*(st==="sleeping"?4:9)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(-3, sgn*2); ctx.lineTo(-7 + legPhase*sgn, sgn*(st==="sleeping"?4:8)); ctx.stroke();
  }}
  // Wings
  ctx.fillStyle = "rgba(226,232,240,0.32)";
  ctx.beginPath(); ctx.ellipse(-4, -3.5, 6.5, 2.3, -0.25, 0, Math.PI*2); ctx.fill();
  ctx.beginPath(); ctx.ellipse(-4, 3.5, 6.5, 2.3, 0.25, 0, Math.PI*2); ctx.fill();
  // Abdomen, thorax, head, red eyes
  ctx.fillStyle = "#d97706"; ctx.beginPath(); ctx.ellipse(-5, 0, 5.2, 3.1, 0, 0, Math.PI*2); ctx.fill();
  ctx.fillStyle = "#b45309"; ctx.beginPath(); ctx.ellipse(1.2, 0, 3.2, 2.5, 0, 0, Math.PI*2); ctx.fill();
  ctx.fillStyle = "#92400e"; ctx.beginPath(); ctx.arc(5.4, 0, 2.2, 0, Math.PI*2); ctx.fill();
  ctx.fillStyle = "#ef4444";
  ctx.beginPath(); ctx.arc(5.8, -1.6, 1.1, 0, Math.PI*2); ctx.fill();
  ctx.beginPath(); ctx.arc(5.8, 1.6, 1.1, 0, Math.PI*2); ctx.fill();
  // Extended proboscis during feeding/drinking
  if (st === "feeding" || st === "drinking") {{
    ctx.strokeStyle = st === "feeding" ? "#22c55e" : "#06b6d4"; ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(7.2, 0); ctx.lineTo(11.5, 0); ctx.stroke();
  }}
  ctx.restore();

  // 16-node EPG Compass Ring
  rctx.clearRect(0, 0, 84, 84);
  const rcx = 42, rcy = 42, rr = 30;
  for (let b = 0; b < 16; b++) {{
    const ang = b * Math.PI / 8 - Math.PI / 2;
    const act = D.ring[i][b] || 0;
    rctx.fillStyle = `rgba(59,130,246,${{(0.15 + 0.85 * act).toFixed(2)}})`;
    rctx.beginPath(); rctx.arc(rcx + Math.cos(ang)*rr, rcy + Math.sin(ang)*rr, 3.2 + 2.2*act, 0, Math.PI*2); rctx.fill();
  }}
  rctx.strokeStyle = "#f59e0b"; rctx.lineWidth = 2;
  rctx.beginPath(); rctx.moveTo(rcx, rcy);
  rctx.lineTo(rcx + Math.cos(D.epgH[i] - Math.PI/2) * 24 * D.epgR[i], rcy + Math.sin(D.epgH[i] - Math.PI/2) * 24 * D.epgR[i]);
  rctx.stroke();
  rctx.fillStyle = "#94a3b8"; rctx.font = "9px monospace"; rctx.textAlign = "center";
  rctx.fillText("EPG", rcx, rcy + 3);

  // Ethogram + Hunger/Sleep timeline strip
  const tw = tlC.width, th = tlC.height, N = D.t.length;
  tctx.clearRect(0, 0, tw, th);
  for (let k = 0; k < N; k++) {{
    tctx.fillStyle = COLORS[D.eth[k]] || "#3b82f6";
    tctx.fillRect((k / N) * tw, 2, tw / N + 0.7, 14);
  }}
  const plotLine = (arr, col, vmax) => {{
    tctx.strokeStyle = col; tctx.lineWidth = 1.6; tctx.beginPath();
    for (let k = 0; k < N; k++) {{
      const x = (k / (N - 1)) * tw, y = th - 6 - Math.min(1, arr[k] / vmax) * (th - 28);
      if (k === 0) tctx.moveTo(x, y); else tctx.lineTo(x, y);
    }}
    tctx.stroke();
  }};
  plotLine(D.hun, "#f59e0b", 1.0);
  plotLine(D.slp, "#14b8a6", 1.0);
  plotLine(D.spd, "#3b82f6", 28.0);
  const pxTl = (i / Math.max(N - 1, 1)) * tw;
  tctx.strokeStyle = "#f8fafc"; tctx.lineWidth = 1.5;
  tctx.beginPath(); tctx.moveTo(pxTl, 0); tctx.lineTo(pxTl, th); tctx.stroke();

  // HUD updates
  const pill = document.getElementById("statePill");
  pill.textContent = st.replace("_", " ");
  pill.style.borderColor = COLORS[st] || "var(--border)";
  document.getElementById("ztLbl").textContent = `ZT ${{D.zt[i].toFixed(1)}}`;
  document.getElementById("vSpd").textContent = D.spd[i].toFixed(1);
  document.getElementById("vEpgR").textContent = D.epgR[i].toFixed(2);
  const setBar = (bid, tid, v, vmax, txt) => {{
    document.getElementById(bid).style.width = `${{Math.min(100, Math.max(0, (v/vmax)*100)).toFixed(1)}}%`;
    document.getElementById(tid).textContent = txt;
  }};
  setBar("bHun", "tHun", D.hun[i], 1.0, D.hun[i].toFixed(2));
  setBar("bThi", "tThi", D.thi[i], 1.0, D.thi[i].toFixed(2));
  setBar("bSlp", "tSlp", D.slp[i], 1.0, D.slp[i].toFixed(2));
  setBar("bMn9", "tMn9", D.mn9[i], 300.0, `${{D.mn9[i].toFixed(0)}} Hz`);
  setBar("bAdn", "tAdn", D.adn[i], 80.0, `${{D.adn[i].toFixed(0)}} Hz`);
  scrub.value = i;
}}

playBtn.onclick = () => {{ playing = !playing; playBtn.textContent = playing ? "Pause" : "Play"; }};
spdBtn.onclick = () => {{ const s = [0.5, 1, 2, 4]; speedMult = s[(s.indexOf(speedMult)+1)%s.length]; spdBtn.textContent = `${{speedMult}}x`; }};
scrub.oninput = () => {{ idx = parseInt(scrub.value, 10); draw(idx); }};
function tick(ts) {{
  if (playing && ts - lastTs >= 65 / speedMult) {{
    idx = (idx + 1) % D.t.length;
    draw(idx);
    lastTs = ts;
  }}
  requestAnimationFrame(tick);
}}
draw(idx);
requestAnimationFrame(tick);
</script></body></html>"""

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


def render_3d_mujoco_video(
    out_mp4: str | Path,
    *,
    strip_png: str | Path | None = None,
    duration_s: float = 1.6,
    seed: int = 0,
) -> dict[str, object]:
    """Run headless 3D NeuroMechFly v2 in pure-connectome `direct_mn` mode and save MP4 + strip."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import imageio.v3 as iio
    from PIL import Image

    from learn2fly.embodiment.flygym_bridge import FlyGymBridge, FlyGymConfig, summarize_rollout

    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    c0, p0, _ = unified.load_unified_brain(
        with_vnc=True,
        with_transcriptomics=True,
        with_compartments=True,
        spontaneous_walking=False,
    )
    cfg = FlyGymConfig(
        mode="direct_mn",
        dt_ms=10.0,
        enable_vision=True,
        enable_olfaction=True,
        enable_physiology=True,
        enable_plasticity=False,
        calibrate_vnc=False,  # already calibrated inside the single unified brain!
        save_video=str(out_mp4),
        camera_res=(320, 416),
    )
    bridge = FlyGymBridge(c0, p0, cfg=cfg, seed=seed)
    try:
        # Gentle forward walking descent (P9 + BDN1-4) with zero Python CPG
        p9_bdn = np.unique(
            np.concatenate([bridge.atlas.dns["p9"].all, bridge.atlas.dns["bdn_all"].all])
        ).astype(np.int32)
        metrics = bridge.rollout(
            duration_s,
            stimulus_fn=lambda _t, _atlas, dt: [lif.Stimulus(p9_bdn, 90.0, 0.0, dt, driven=True)],
        )
        summary = summarize_rollout("direct_mn", metrics)
    finally:
        bridge.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if strip_png is not None and out_mp4.exists():
        frames = list(iio.imiter(str(out_mp4)))
        if frames:
            picks = np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype=int)
            thumbs = []
            for p_i in picks:
                im = Image.fromarray(frames[int(p_i)])
                im = im.resize((220, int(220 * im.height / max(im.width, 1))))
                thumbs.append(im)
            strip = Image.new("RGB", (sum(t.width for t in thumbs), thumbs[0].height))
            x_off = 0
            for t in thumbs:
                strip.paste(t, (x_off, 0))
                x_off += t.width
            Path(strip_png).parent.mkdir(parents=True, exist_ok=True)
            strip.save(str(strip_png))

    return {"mp4": str(out_mp4), "strip": str(strip_png) if strip_png else None, "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("both", "dish", "mujoco"), default="both")
    ap.add_argument("--duration", type=float, default=12.0, help="Petri-dish brain seconds (24h life)")
    ap.add_argument("--mujoco-duration", type=float, default=1.6, help="3D MuJoCo video seconds")
    ap.add_argument("--dt-ms", type=float, default=50.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-html", type=str, default=None, help="Output path for interactive HTML5 replay")
    ap.add_argument("--out-mp4", type=str, default=None, help="Output path for 3D MuJoCo MP4 video")
    ap.add_argument("--out-strip", type=str, default=None, help="Output path for 3D MuJoCo keyframe strip PNG")
    a = ap.parse_args()

    t0 = time.perf_counter()
    mj_strip = None
    if a.mode in ("both", "mujoco") and a.out_mp4:
        mj_strip = a.out_strip or str(Path(a.out_mp4).with_suffix(".png"))
        res_mj = render_3d_mujoco_video(
            a.out_mp4, strip_png=mj_strip, duration_s=a.mujoco_duration, seed=a.seed
        )
        s = res_mj["summary"]
        print(
            f"[3D MuJoCo direct_mn] video={res_mj['mp4']} | speed={s.get('speed_mm_s', 0.0):.2f} mm/s | "
            f"disp={s.get('disp_mm', 0.0):.2f} mm | contacts={s.get('mean_contacts', 0.0):.2f}/6 | "
            f"finite={s.get('all_finite', True)}"
        )
    elif a.out_strip and Path(a.out_strip).exists():
        mj_strip = a.out_strip

    if a.mode in ("both", "dish"):
        c, p, mc, ol = build_living_brain()
        print(
            f"[Living Brain] n={c.n} (+{c.n - mc.base_n} 3D arbors), "
            f"EM_OL={ol.v.numel()} cells, loaded in {time.perf_counter() - t0:.1f}s"
        )
        tr = run_petri_dish(c, p, ol, duration_s=a.duration, dt_ms=a.dt_ms, seed=a.seed)
        m = tr.metrics
        print(
            f"[Petri Dish 24h] path={m['path_mm']:.1f} mm | awake/sleep spd={m['awake_speed_mm_s']:.1f}/"
            f"{m['sleep_speed_mm_s']:.2f} mm/s | EPG_R={m['epg_R_awake']:.3f} | "
            f"sugar={m['sugar_eaten']:.2f} water={m['water_drunk']:.2f} | "
            f"MN9max={m['mn9_peak_hz']:.0f} Hz aDNmax={m['adn_peak_hz']:.0f} Hz | "
            f"hunger={m['hunger_start']:.2f}->{m['hunger_min']:.2f}->{m['hunger_end']:.2f} | "
            f"sleep={m['sleep_hours']:.1f} h | bouts={int(m['behavioral_bouts'])} "
            f"ethoH={m['ethogram_entropy_bits']:.2f}b | "
            + " ".join(f"{st}={100 * m[f'frac_{st}']:.0f}%" for st in LIVING_STATES)
        )
        if a.out_html:
            out_h = render_petri_dish_html(tr, a.out_html, mujoco_strip_path=mj_strip)
            print(f"[Interactive Replay] wrote {out_h}")

    print(f"Total elapsed: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
