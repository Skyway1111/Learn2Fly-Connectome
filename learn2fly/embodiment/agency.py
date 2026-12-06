"""Loop 4: Long-horizon unprompted agency, circadian day-night life, and materialism null controls.

Runs the unified calibrated 165,122-neuron MaleCNS connectome (compass + chemotaxis + appetitive
memory + feeding/thirst SEZ + circadian clock + sleep homeostat + WholeBrainPlasticity) across an
unprompted 24-hour circadian day-night cycle with zero external task rewards or Python heuristics,
and compares it head-to-head against a superclass-preserving, degree-matched, sign- and
weight-preserving rewired connectome null.

Strictly benign / appetitive protocols only: zero shock, zero aversive reinforcement, zero
noxious/bitter stimuli, zero predator looms, and zero neural lesions.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import itertools
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from learn2fly.core import lif
from learn2fly.core.physiology import PhysiologyState
from learn2fly.embodiment.arena import (
    ArenaFlyState,
    ArenaWorld,
    EmbodiedFly,
    FoodPatch,
    OdourPlume,
)
from learn2fly.embodiment.compass import calibrate_compass
from learn2fly.embodiment.experiments import load_brain
from learn2fly.embodiment.foraging import appetitive_plasticity_config, calibrate_foraging
from learn2fly.vision.retina import CompoundEye, VisualBar

if TYPE_CHECKING:
    from learn2fly.core.connectome import Connectome

ETHOGRAM_STATES = ("sleep", "feeding", "drinking", "exploring", "scanning", "resting")

FOOD_XY = (11.5, 6.5)
WATER_XY = (-11.5, -6.5)
NOVEL_ODOUR_XY = (-10.0, 10.5)
LANDMARK_XY = (24.0, 0.0)


def load_agency_brain() -> tuple[Connectome, lif.Params]:
    """Load the unified calibrated MaleCNS brain (compass + foraging/memory + feeding + physiology).

    Reconciles the two shared convergence points (`DNa02` threshold and shared `LAL018`/`LAL083 ->
    DNa02` edges) so `calibrate_compass` and `calibrate_foraging` compose without double-boosting
    `DNa02` excitability or overflowing the GPU conductance inbox under `Physiology.apply`.
    """
    c0, p0 = load_brain()
    c1, p1 = calibrate_compass(c0, p0)
    c2 = calibrate_foraging(c1, p1)

    # Reconcile double-applied DNa02 threshold shift (-10 mV in compass + -8 mV in foraging)
    # and 4x shared LAL -> DNa02 scaling (compass scaled LAL018/LAL083->DNa02 4x before foraging).
    dna02 = c2.select(["DNa02"])
    shared_lal = c2.select(["LAL018", "LAL083"])
    w = c2.weight.copy()
    if shared_lal.size and dna02.size:
        m_d2 = np.zeros(c2.n, bool)
        m_d2[dna02] = True
        e_lal = c2.out_edges(shared_lal)
        e_shared = e_lal[m_d2[c2.post[e_lal]]]
        if e_shared.size:
            w[e_shared] = (w[e_shared] * np.float32(0.25)).astype(np.float32)

    repl: dict[str, object] = {"weight": w}
    if hasattr(c2, "rule_values") and c2.rule_values is not None:
        rv = c2.rule_values.copy()
        rn = list(c2.rule_names)
        if "v_th" in rn:
            ti = rn.index("v_th")
            rv[dna02, ti] += 10.0  # keep foraging's calibrated -8 mV, undo compass's stacked -10 mV
        repl["rule_values"] = rv
    if hasattr(c2, "rule_memo"):
        repl["rule_memo"] = {}
    return dataclasses.replace(c2, **repl), p1


def rewire_connectome(
    c: Connectome, *, seed: int = 0, preserve_superclass: bool = True
) -> tuple[Connectome, dict[str, float]]:
    """Return a degree-, sign-, weight-, and superclass-block-preserving rewired copy of `c`.

    Within each `(pre_superclass, post_superclass, sign)` stratum (or `(sign,)` globally when
    `preserve_superclass=False`), postsynaptic targets `post` are uniformly permuted while keeping
    `ptr`, `pre`, `weight`, `w_slow`, `in_synapses`, `modulatory`, and all per-neuron biophysics
    (`rule_names`, `rule_values`) identical. Thus every neuron preserves its exact excitatory and
    inhibitory out-degree, in-degree, weight multiset, and macro-region projections, while
    scrambling specific cell-to-cell microcircuit wiring.
    """
    rng = np.random.default_rng(seed)
    pre = c.pre
    post = c.post
    weight = c.weight
    new_post = post.copy()

    sign_code = np.where(weight > 0.0, 2, np.where(weight < 0.0, 1, 0)).astype(np.int64)
    if preserve_superclass and "superclass" in c.neurons.columns:
        sc_cat = c.neurons["superclass"].fillna("unknown").astype("category").cat.codes.to_numpy(np.int64)
        n_sc = int(sc_cat.max()) + 1
        key = (sc_cat[pre] * n_sc + sc_cat[post]) * 3 + sign_code
    else:
        key = sign_code

    order = np.argsort(key, kind="mergesort")
    sorted_key = key[order]
    splits = np.flatnonzero(np.diff(sorted_key)) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, order.size]

    for a, b in zip(starts, ends, strict=True):
        if b - a > 1:
            idx = order[a:b]
            new_post[idx] = rng.permutation(post[idx])

    # Verify exact topological invariants before returning
    in_orig = np.bincount(post, minlength=c.n)
    in_new = np.bincount(new_post, minlength=c.n)
    in_err = int(np.abs(in_orig - in_new).max())
    rewired_frac = float((new_post != post).mean())

    repl: dict[str, object] = {"post": new_post}
    if hasattr(c, "rule_memo"):
        repl["rule_memo"] = {}
    rewired = dataclasses.replace(c, **repl)
    stats = {
        "n_edges": float(post.size),
        "n_strata": float(starts.size),
        "in_degree_max_err": float(in_err),
        "rewired_frac": rewired_frac,
    }
    return rewired, stats


def build_natural_world(zt_hours: float = 2.0) -> ArenaWorld:
    """Benign multi-sensory natural arena with smooth circadian daylight cycle (zero trauma/looms)."""
    zt = zt_hours % 24.0
    # Smooth cosine daylight curve peaking at midday (ZT 6) and soft moonlight at midnight (ZT 18)
    day = 0.5 + 0.5 * math.cos(2.0 * math.pi * (zt - 6.0) / 24.0)
    sky = 0.24 + 0.62 * day
    wall = 0.20 + 0.48 * day
    floor = 0.14 + 0.34 * day
    return ArenaWorld(
        radius_mm=30.0,
        wall_height_mm=36.0,
        wall_luminance=wall,
        sky_luminance=sky,
        floor_luminance=floor,
        bars=(VisualBar(LANDMARK_XY[0], LANDMARK_XY[1], radius_mm=4.5, height_mm=36.0, luminance=0.02),),
        plumes=(
            OdourPlume(odour="ethyl butyrate", x=FOOD_XY[0], y=FOOD_XY[1], sigma_mm=18.0, peak_conc=1.0),
            OdourPlume(odour="3-octanol", x=NOVEL_ODOUR_XY[0], y=NOVEL_ODOUR_XY[1], sigma_mm=12.0, peak_conc=0.65),
        ),
        food=(
            FoodPatch(FOOD_XY[0], FOOD_XY[1], radius_mm=5.8, kind="sugar", concentration=1.0, luminance=0.22),
            FoodPatch(WATER_XY[0], WATER_XY[1], radius_mm=5.8, kind="water", concentration=1.0, luminance=0.30),
        ),
        looms=(),
    )


def _shannon_entropy(counts: np.ndarray) -> float:
    p = counts[counts > 0].astype(np.float64)
    if p.size <= 1:
        return 0.0
    p /= p.sum()
    return float(-(p * np.log2(p)).sum())


def _classify_step(
    speed_mm_s: float,
    turn_rad_s: float,
    mn9_hz: float,
    on_sugar: float,
    on_water: float,
    asleep: bool,
) -> str:
    if asleep:
        return "sleep"
    if on_sugar > 0.0 and mn9_hz >= 25.0:
        return "feeding"
    if on_water > 0.0 and mn9_hz >= 25.0:
        return "drinking"
    if speed_mm_s >= 3.0:
        return "exploring"
    if abs(turn_rad_s) >= 0.35:
        return "scanning"
    return "resting"


@dataclass
class AgencyRunResult:
    """Full trajectory, ethogram, neural readout, physiology, and summary metrics of a life run."""

    label: str
    t_s: np.ndarray
    zt_hours: np.ndarray
    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    speed: np.ndarray
    turn_rate: np.ndarray
    mn9_hz: np.ndarray
    epg_heading: np.ndarray
    epg_strength: np.ndarray
    hunger: np.ndarray
    thirst: np.ndarray
    sleep_pressure: np.ndarray
    asleep: np.ndarray
    synaptic_scale: np.ndarray
    clock_hz: np.ndarray
    dfb_hz: np.ndarray
    dna02_hz: np.ndarray
    ethogram: list[str]
    metrics: dict[str, float]


def run_unprompted_life(
    c: Connectome,
    p: lif.Params,
    *,
    label: str = "intact",
    duration_s: float = 12.0,
    dt_ms: float = 50.0,
    phys_time_scale: float = 7200.0,
    init_zt: float = 1.0,
    init_hunger: float = 0.55,
    init_thirst: float = 0.40,
    init_sleep_pressure: float = 0.12,
    init_pos: tuple[float, float] = (0.0, 0.0),
    init_heading_deg: float = -135.0,
    seed: int = 0,
) -> AgencyRunResult:
    """Run one unbroken unprompted life episode with identical non-directional wakefulness tone."""
    world = build_natural_world(init_zt)
    init_phys = PhysiologyState(
        zt_hours=init_zt,
        hemolymph_trehalose=max(0.0, 1.0 - init_hunger),
        hunger=init_hunger,
        thirst=init_thirst,
        sleep_pressure=init_sleep_pressure,
    )
    eye = CompoundEye(az_max_deg=175.0)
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
        eye=eye,
        wake_drive_hz=0.0,
        seed=seed,
    )

    epg = c.select(["EPG"])
    dnp09 = c.select(["DNp09"])
    clock_idx = fly.phys.clock_all if fly.phys is not None else np.zeros(0, np.int32)
    dfb_idx = fly.phys.dfb if fly.phys is not None else np.zeros(0, np.int32)
    er5_idx = fly.phys.er5 if fly.phys is not None else np.zeros(0, np.int32)
    fly.record_idx = np.unique(
        np.concatenate([fly.record_idx, epg, dnp09, clock_idx, dfb_idx, er5_idx])
    ).astype(np.int32)

    n_steps = max(1, round(duration_s * 1000.0 / dt_ms))
    dt_s = dt_ms / 1000.0

    t_arr = np.empty(n_steps, np.float64)
    zt_arr = np.empty(n_steps, np.float64)
    x_arr = np.empty(n_steps, np.float64)
    y_arr = np.empty(n_steps, np.float64)
    h_arr = np.empty(n_steps, np.float64)
    spd_arr = np.empty(n_steps, np.float64)
    trn_arr = np.empty(n_steps, np.float64)
    mn9_arr = np.empty(n_steps, np.float64)
    epg_h = np.empty(n_steps, np.float64)
    epg_r = np.empty(n_steps, np.float64)
    hun_arr = np.empty(n_steps, np.float64)
    thi_arr = np.empty(n_steps, np.float64)
    sp_arr = np.empty(n_steps, np.float64)
    asl_arr = np.empty(n_steps, bool)
    syn_arr = np.empty(n_steps, np.float64)
    clk_arr = np.empty(n_steps, np.float64)
    dfb_arr = np.empty(n_steps, np.float64)
    dna_arr = np.empty(n_steps, np.float64)
    ethogram: list[str] = []

    last_applied_zt = init_zt
    for k in range(n_steps):
        ps = fly.phys.state if fly.phys is not None else init_phys
        zt_now = init_zt if ps.zt_hours is None else ps.zt_hours
        fly.world = build_natural_world(zt_now)

        # Refresh circadian/sleep rule modulations whenever ZT advances >= 0.5 h
        if fly.phys is not None and fly.session is not None and abs(zt_now - last_applied_zt) >= 0.5:
            fly.session.c = fly.phys.apply(fly._working_c, fly.p, ps)
            fly._applied_phys = ps
            last_applied_zt = zt_now

        # Uniform, strictly non-directional wakefulness tone (identical for intact & rewired brains;
        # zero spatial, directional, or task information; modulated solely by sleep homeostasis)
        extra: list[lif.Stimulus] = []
        if not ps.asleep:
            wake_factor = max(0.35, 1.0 - 0.55 * ps.sleep_pressure)
            if epg.size:
                extra.append(lif.Stimulus(epg, 0.0, 0.0, dt_ms, conductance_ns=0.52))
            if dnp09.size:
                extra.append(lif.Stimulus(dnp09, 14.0 * wake_factor, 0.0, dt_ms, driven=True))
        elif epg.size:
            extra.append(lif.Stimulus(epg, 0.0, 0.0, dt_ms, conductance_ns=0.08))

        t0_ms = fly.session.t_ms
        stims = fly._encode_sensory(
            dt_ms,
            extra_stimuli=extra,
            enable_optic_flow=True,
            enable_loom=False,
            enable_landmarks=not ps.asleep,
        )
        sp_rec = fly.session.run(dt_ms, stims, record=fly.record_idx)[0]
        info = fly._decode_and_integrate(sp_rec, t0_ms, t0_ms + dt_ms, dt_s)
        fly.t_s += dt_s

        ps_after = fly.phys.state if fly.phys is not None else init_phys
        t_arr[k] = fly.t_s
        zt_arr[k] = zt_now if ps_after.zt_hours is None else ps_after.zt_hours
        x_arr[k] = fly.state.x_mm
        y_arr[k] = fly.state.y_mm
        h_arr[k] = fly.state.heading_rad
        spd_arr[k] = fly.state.speed_mm_s
        trn_arr[k] = fly.state.turn_rate_rad_s
        mn9_arr[k] = info["mn9_hz"]
        epg_h[k] = info["epg_heading"]
        epg_r[k] = info["epg_strength"]
        hun_arr[k] = ps_after.hunger
        thi_arr[k] = ps_after.thirst
        sp_arr[k] = ps_after.sleep_pressure
        asl_arr[k] = ps_after.asleep
        syn_arr[k] = ps_after.synaptic_scale
        clk_arr[k] = float(sp_rec.rate(clock_idx, t0_ms, t0_ms + dt_ms)) if clock_idx.size else 0.0
        dfb_arr[k] = float(sp_rec.rate(dfb_idx, t0_ms, t0_ms + dt_ms)) if dfb_idx.size else 0.0
        dna_arr[k] = info.get("DNa02", 0.0)
        ethogram.append(
            _classify_step(
                fly.state.speed_mm_s,
                fly.state.turn_rate_rad_s,
                info["mn9_hz"],
                fly.state.on_sugar,
                fly.state.on_water,
                ps_after.asleep,
            )
        )

    # Compute rich agency, compass, foraging, circadian, and plasticity metrics
    dx, dy = np.diff(x_arr), np.diff(y_arr)
    path_mm = float(np.hypot(dx, dy).sum()) if dx.size else 0.0
    tiles = len({(math.floor(xv / 2.0), math.floor(yv / 2.0)) for xv, yv in zip(x_arr, y_arr, strict=True)})

    turn_hist, _ = np.histogram(trn_arr, bins=np.linspace(-6.0, 6.0, 17))
    turn_entropy = _shannon_entropy(turn_hist)
    state_counts = np.array([ethogram.count(st) for st in ETHOGRAM_STATES], np.int64)
    etho_entropy = _shannon_entropy(state_counts)
    transitions = int(sum(a != b for a, b in itertools.pairwise(ethogram)))

    awake_mask = ~asl_arr
    day_mask = (zt_arr % 24.0) < 12.0
    night_mask = ~day_mask

    dist_food = np.hypot(x_arr - FOOD_XY[0], y_arr - FOOD_XY[1])
    dist_water = np.hypot(x_arr - WATER_XY[0], y_arr - WATER_XY[1])
    on_food_frac = float((dist_food <= 5.8).mean())
    on_water_frac = float((dist_water <= 5.8).mean())

    awake_epg_r = float(np.nanmean(epg_r[awake_mask])) if awake_mask.any() else 0.0
    valid_epg = awake_mask & np.isfinite(epg_h) & (epg_r > 0.1)
    if valid_epg.sum() >= 3:
        dh_epg = np.abs(np.angle(np.exp(1j * np.diff(epg_h[valid_epg]))))
        epg_continuity = float(max(0.0, 1.0 - np.mean(dh_epg) / math.pi))
    else:
        epg_continuity = 0.0

    plast = fly.plastic_summary()
    active_plast_edges = (
        int((np.abs(fly.plast.factors[0] - 1.0) > 0.01).sum()) if fly.plast is not None else 0
    )

    metrics = {
        "duration_s": float(duration_s),
        "sim_hours": float(duration_s * phys_time_scale / 3600.0),
        "path_mm": path_mm,
        "tiles_2mm": float(tiles),
        "mean_speed_mm_s": float(spd_arr.mean()),
        "awake_speed_mm_s": float(spd_arr[awake_mask].mean()) if awake_mask.any() else 0.0,
        "sleep_speed_mm_s": float(spd_arr[asl_arr].mean()) if asl_arr.any() else 0.0,
        "day_speed_mm_s": float(spd_arr[day_mask].mean()) if day_mask.any() else 0.0,
        "night_speed_mm_s": float(spd_arr[night_mask].mean()) if night_mask.any() else 0.0,
        "turn_entropy_bits": turn_entropy,
        "ethogram_entropy_bits": etho_entropy,
        "state_transitions": float(transitions),
        "epg_R_awake": awake_epg_r,
        "epg_continuity": epg_continuity,
        "min_dist_food_mm": float(dist_food.min()),
        "mean_dist_food_mm": float(dist_food.mean()),
        "min_dist_water_mm": float(dist_water.min()),
        "on_food_frac": on_food_frac,
        "on_water_frac": on_water_frac,
        "sugar_eaten": float(fly.sugar_eaten),
        "water_drunk": float(fly.water_drunk),
        "mn9_peak_hz": float(mn9_arr.max()),
        "hunger_start": float(init_hunger),
        "hunger_end": float(hun_arr[-1]),
        "hunger_min": float(hun_arr.min()),
        "thirst_start": float(init_thirst),
        "thirst_end": float(thi_arr[-1]),
        "sleep_frac": float(asl_arr.mean()),
        "sleep_hours": float(asl_arr.mean() * duration_s * phys_time_scale / 3600.0),
        "peak_sleep_pressure": float(sp_arr.max()),
        "min_synaptic_scale": float(syn_arr.min()),
        "clock_hz_mean": float(clk_arr.mean()),
        "dfb_hz_mean": float(dfb_arr.mean()),
        "dna02_hz_mean": float(dna_arr.mean()),
        "plast_kc_mbon": plast["kc_mbon"],
        "plast_cx": plast["cx"],
        "plast_total": plast["total"],
        "plast_active_edges": float(active_plast_edges),
        **{f"frac_{st}": float(state_counts[i] / n_steps) for i, st in enumerate(ETHOGRAM_STATES)},
    }

    del fly
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return AgencyRunResult(
        label=label,
        t_s=t_arr,
        zt_hours=zt_arr,
        x=x_arr,
        y=y_arr,
        heading=h_arr,
        speed=spd_arr,
        turn_rate=trn_arr,
        mn9_hz=mn9_arr,
        epg_heading=epg_h,
        epg_strength=epg_r,
        hunger=hun_arr,
        thirst=thi_arr,
        sleep_pressure=sp_arr,
        asleep=asl_arr,
        synaptic_scale=syn_arr,
        clock_hz=clk_arr,
        dfb_hz=dfb_arr,
        dna02_hz=dna_arr,
        ethogram=ethogram,
        metrics=metrics,
    )


def _fmt_summary(res: AgencyRunResult) -> str:
    m = res.metrics
    return (
        f"[{res.label}] path={m['path_mm']:.1f} mm tiles={int(m['tiles_2mm'])} | "
        f"spd(day/night)={m['day_speed_mm_s']:.1f}/{m['night_speed_mm_s']:.1f} mm/s "
        f"spd(awake/sleep)={m['awake_speed_mm_s']:.1f}/{m['sleep_speed_mm_s']:.1f} | "
        f"EPG_R={m['epg_R_awake']:.3f} cont={m['epg_continuity']:.2f} | "
        f"minFood={m['min_dist_food_mm']:.1f} mm eaten={m['sugar_eaten']:.2f} "
        f"drunk={m['water_drunk']:.2f} MN9max={m['mn9_peak_hz']:.0f} Hz | "
        f"hunger={m['hunger_start']:.2f}->{m['hunger_min']:.2f}->{m['hunger_end']:.2f} | "
        f"sleep={m['sleep_hours']:.1f} h (peakS={m['peak_sleep_pressure']:.2f}) | "
        f"ethoH={m['ethogram_entropy_bits']:.2f}b trans={int(m['state_transitions'])} | "
        f"plast(cx={m['plast_cx']:.4f}, kc={m['plast_kc_mbon']:.5f}, act={int(m['plast_active_edges'])})"
    )


def run_suite(
    exp: str = "all",
    *,
    duration_s: float = 12.0,
    dt_ms: float = 50.0,
    seed: int = 0,
    save_json: str | None = None,
) -> dict[str, object]:
    """Run Loop 4 unprompted day-night life & degree-matched rewired-connectome materialism suite."""
    t0 = time.perf_counter()
    c_intact, p = load_agency_brain()
    print(f"Unified MaleCNS brain loaded in {time.perf_counter() - t0:.1f}s (n={c_intact.n}, E={c_intact.weight.size})")

    out: dict[str, object] = {}

    if exp in ("all", "daynight"):
        t1 = time.perf_counter()
        res_day = run_unprompted_life(
            c_intact,
            p,
            label="intact_24h",
            duration_s=duration_s,
            dt_ms=dt_ms,
            phys_time_scale=24.0 * 3600.0 / duration_s,
            init_zt=1.0,
            init_hunger=0.55,
            init_thirst=0.40,
            init_sleep_pressure=0.12,
            init_pos=(0.0, 0.0),
            init_heading_deg=-35.0,
            seed=seed,
        )
        print(f"--- 24h Circadian Day-Night Life ({time.perf_counter() - t1:.1f}s) ---")
        print(_fmt_summary(res_day))
        out["daynight"] = res_day

    if exp in ("all", "materialism"):
        t1 = time.perf_counter()
        c_rewired, r_stats = rewire_connectome(c_intact, seed=seed + 101, preserve_superclass=True)
        print(
            f"--- Materialism Null: Superclass-Block Degree-Matched Rewire "
            f"(strata={int(r_stats['n_strata'])}, in_deg_err={int(r_stats['in_degree_max_err'])}, "
            f"rewired={100.0 * r_stats['rewired_frac']:.2f}%, {time.perf_counter() - t1:.1f}s) ---"
        )
        headings = (-35.0, 95.0)
        intact_runs: list[AgencyRunResult] = []
        rewired_runs: list[AgencyRunResult] = []
        for i, hdeg in enumerate(headings):
            # Reuse daynight run if identical parameters
            if i == 0 and "daynight" in out:
                r_int = out["daynight"]
                assert isinstance(r_int, AgencyRunResult)
            else:
                r_int = run_unprompted_life(
                    c_intact,
                    p,
                    label=f"intact_s{i}",
                    duration_s=duration_s,
                    dt_ms=dt_ms,
                    phys_time_scale=24.0 * 3600.0 / duration_s,
                    init_zt=1.0,
                    init_hunger=0.55,
                    init_thirst=0.40,
                    init_sleep_pressure=0.12,
                    init_pos=(0.0, 0.0),
                    init_heading_deg=hdeg,
                    seed=seed + i,
                )
            intact_runs.append(r_int)
            print(_fmt_summary(r_int))

        # Run all rewired trials after intact so only one 25.5M-edge CSR resides on GPU at once
        del c_intact
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for i, hdeg in enumerate(headings):
            r_rew = run_unprompted_life(
                c_rewired,
                p,
                label=f"rewired_s{i}",
                duration_s=duration_s,
                dt_ms=dt_ms,
                phys_time_scale=24.0 * 3600.0 / duration_s,
                init_zt=1.0,
                init_hunger=0.55,
                init_thirst=0.40,
                init_sleep_pressure=0.12,
                init_pos=(0.0, 0.0),
                init_heading_deg=hdeg,
                seed=seed + i,
            )
            rewired_runs.append(r_rew)
            print(_fmt_summary(r_rew))

        keys = (
            "path_mm",
            "tiles_2mm",
            "day_speed_mm_s",
            "night_speed_mm_s",
            "epg_R_awake",
            "epg_continuity",
            "min_dist_food_mm",
            "sugar_eaten",
            "water_drunk",
            "mn9_peak_hz",
            "sleep_hours",
            "turn_entropy_bits",
            "ethogram_entropy_bits",
            "state_transitions",
            "plast_cx",
            "plast_kc_mbon",
            "plast_active_edges",
        )
        print("\n=== Materialism Comparison (Mean across 2 matched 24h lives) ===")
        print(f"{'Metric':24s} | {'Intact MaleCNS':>15s} | {'Rewired Null':>15s}")
        print("-" * 60)
        summary_intact: dict[str, float] = {}
        summary_rewired: dict[str, float] = {}
        for k in keys:
            vi = float(np.mean([r.metrics[k] for r in intact_runs]))
            vr = float(np.mean([r.metrics[k] for r in rewired_runs]))
            summary_intact[k] = vi
            summary_rewired[k] = vr
            print(f"{k:24s} | {vi:15.4f} | {vr:15.4f}")

        out["rewire_stats"] = r_stats
        out["intact_runs"] = intact_runs
        out["rewired_runs"] = rewired_runs
        out["summary_intact"] = summary_intact
        out["summary_rewired"] = summary_rewired

    if save_json is not None:
        def _ser(r: AgencyRunResult) -> dict[str, object]:
            return {
                "label": r.label,
                "t_s": r.t_s.tolist(),
                "zt_hours": r.zt_hours.tolist(),
                "x": r.x.tolist(),
                "y": r.y.tolist(),
                "speed": r.speed.tolist(),
                "mn9_hz": r.mn9_hz.tolist(),
                "epg_strength": r.epg_strength.tolist(),
                "hunger": r.hunger.tolist(),
                "thirst": r.thirst.tolist(),
                "sleep_pressure": r.sleep_pressure.tolist(),
                "asleep": r.asleep.astype(int).tolist(),
                "ethogram": r.ethogram,
                "metrics": r.metrics,
            }

        payload = {
            "rewire_stats": out.get("rewire_stats", {}),
            "summary_intact": out.get("summary_intact", {}),
            "summary_rewired": out.get("summary_rewired", {}),
            "intact_runs": [_ser(r) for r in out.get("intact_runs", [])],
            "rewired_runs": [_ser(r) for r in out.get("rewired_runs", [])],
        }
        Path(save_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved telemetry JSON -> {save_json}")

    print(f"Total elapsed: {time.perf_counter() - t0:.1f}s")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", choices=("all", "daynight", "materialism"), default="all")
    ap.add_argument("--duration", type=float, default=12.0, help="Simulated brain seconds per 24h life")
    ap.add_argument("--dt-ms", type=float, default=50.0, help="Closed-loop brain step (ms)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-json", type=str, default=None, help="Optional path to save telemetry JSON")
    a = ap.parse_args()
    run_suite(a.exp, duration_s=a.duration, dt_ms=a.dt_ms, seed=a.seed, save_json=a.save_json)


if __name__ == "__main__":
    main()
