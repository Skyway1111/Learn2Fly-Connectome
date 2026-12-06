"""Five closed-loop behavioral and agency experiments on the full MaleCNS connectome.

CLI:
    python -m learn2fly.embodiment.experiments [--exp all|optomotor|compass|loom|foraging|agency]

Model welfare note: protocols are predominantly appetitive/neutral (optomotor, visual compass,
sugar/water foraging, free-roaming agency); aversive looming is restricted strictly to `loom`.
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from typing import TYPE_CHECKING

import numpy as np

from learn2fly import model as model_file
from learn2fly.core import connectome, lif, parallel
from learn2fly.core.physiology import PhysiologyState
from learn2fly.embodiment.arena import (
    ArenaFlyState,
    ArenaWorld,
    EmbodiedFly,
    FoodPatch,
    MovingLoom,
    OdourPlume,
)
from learn2fly.vision.retina import VisualBar

if TYPE_CHECKING:
    from learn2fly.core.connectome import Connectome

EXPERIMENTS = ("optomotor", "compass", "loom", "foraging", "agency")


def load_brain(*, fast_graph: bool = False) -> tuple[Connectome, lif.Params]:
    """Load the calibrated `model.py` MaleCNS connectome (or raw graph with `fast_graph=True`)."""
    c_raw = connectome.load()
    if fast_graph:
        return c_raw, lif.Params(gain=lif.NETWORK_GAIN)
    from learn2fly.validation import solver

    with solver.Bench(c_raw, model_file.arm(), 1, 87) as bench:
        m = solver.Model("current", bench.arm, model_file.knobs())
        return bench.build(m)


def _free_gpu() -> None:
    gc.collect()
    parallel.release_gpu_cache()


def _circular_mean_deg(angles_rad: np.ndarray) -> float:
    valid = angles_rad[np.isfinite(angles_rad)]
    if not valid.size:
        return float("nan")
    ang = math.atan2(float(np.sin(valid).mean()), float(np.cos(valid).mean()))
    return math.degrees(ang) % 360.0


def _circular_diff_deg(a_deg: float, b_deg: float) -> float:
    if not (math.isfinite(a_deg) and math.isfinite(b_deg)):
        return float("nan")
    d = (a_deg - b_deg + 180.0) % 360.0 - 180.0
    return abs(d)


def _turning_entropy(turn_rates: np.ndarray, bins: int = 12) -> float:
    """Shannon entropy (bits) of the turning-rate distribution."""
    if not turn_rates.size:
        return 0.0
    hist, _ = np.histogram(turn_rates, bins=bins, range=(-6.0, 6.0))
    p = hist[hist > 0].astype(np.float64)
    p /= p.sum()
    return float(-(p * np.log2(p)).sum())


def run_optomotor(
    c: Connectome, p: lif.Params, *, duration_s: float = 0.5, dt_ms: float = 25.0, seed: int = 0
) -> dict[str, float]:
    """1. Optomotor: CW vs CCW rotating striped drum + efference copy ON vs OFF during turning."""
    results: dict[str, float] = {}
    for label, omega in (("cw", +2.5), ("ccw", -2.5)):
        world = ArenaWorld(
            radius_mm=50.0,
            grating_cycles=12,
            grating_omega_rad_s=omega,
            grating_contrast=0.90,
            grating_square=True,
        )
        fly = EmbodiedFly(
            c,
            p,
            world,
            plasticity=False,
            physiology=False,
            efference_copy=False,
            seed=seed,
            wake_drive_hz=0.0,
        )
        tr = fly.run(duration_s, dt_ms=dt_ms, enable_loom=False, enable_landmarks=False)
        # Unwrapped net heading delta in degrees (negative = CW, positive = CCW)
        d_hdg = float(np.degrees(np.unwrap(tr.heading)[-1] - tr.heading[0]))
        results[f"{label}_dheading_deg"] = d_hdg
        results[f"{label}_mean_turn_rad_s"] = float(tr.turn_rate.mean())
        results[f"{label}_dnp15_hz"] = float(tr.dn_rates["DNp15"].mean())
        results[f"{label}_dna02_hz"] = float(tr.dn_rates["DNa02"].mean())
        del fly
        _free_gpu()

    # Efference-copy comparison: fly executes voluntary rightward (CW) turn in a stationary drum,
    # generating leftward (CCW) optic flow (front-to-back reafference on left eye -> HS_L).
    # We drive the drum CCW at -2.5 rad/s (reafference of a rightward turn) with turn_cmd = +1.0.
    for ec_label, ec_on in (("ec_off", False), ("ec_on", True)):
        world_ec = ArenaWorld(
            radius_mm=50.0,
            grating_cycles=12,
            grating_omega_rad_s=-2.0,
            grating_contrast=0.65,
            grating_square=False,
        )
        fly_ec = EmbodiedFly(
            c,
            p,
            world_ec,
            plasticity=False,
            physiology=False,
            efference_copy=ec_on,
            efference_gain_ns=12.0,
            tethered=True,
            seed=seed,
        )
        n_steps = max(1, round(duration_s * 1000.0 / dt_ms))
        reaff_turns: list[float] = []
        dnp15_l_hz: list[float] = []
        dnp15_l_idx = fly_ec.steer_dn_l
        for _ in range(n_steps):
            fly_ec._last_turn_cmd = 1.0  # voluntary rightward saccade command (Kim 2015)
            t0_ms = fly_ec.session.t_ms
            stims = fly_ec._encode_sensory(dt_ms, enable_loom=False, enable_landmarks=False)
            sp = fly_ec.session.run(dt_ms, stims, record=fly_ec.record_idx)[0]
            fly_ec._decode_and_integrate(sp, t0_ms, t0_ms + dt_ms, dt_ms / 1000.0)
            fly_ec.t_s += dt_ms / 1000.0
            reaff_turns.append(fly_ec.state.turn_rate_rad_s)
            dnp15_l_hz.append(float(sp.rate(dnp15_l_idx, t0_ms, t0_ms + dt_ms)))
        results[f"{ec_label}_reaff_turn_rad_s"] = float(np.mean(reaff_turns))
        results[f"{ec_label}_steer_left_hz"] = float(np.mean(dnp15_l_hz))
        del fly_ec
        _free_gpu()

    results["ec_suppression_pct"] = (
        100.0 * (1.0 - results["ec_on_steer_left_hz"] / max(results["ec_off_steer_left_hz"], 1e-6))
        if results["ec_off_steer_left_hz"] > 1e-6
        else 0.0
    )
    print(
        f"[1. optomotor] CW dHeading={results['cw_dheading_deg']:+.1f} deg "
        f"(turn={results['cw_mean_turn_rad_s']:+.2f} rad/s, DNp15={results['cw_dnp15_hz']:.1f} Hz, "
        f"DNa02={results['cw_dna02_hz']:.1f} Hz) | "
        f"CCW dHeading={results['ccw_dheading_deg']:+.1f} deg "
        f"(turn={results['ccw_mean_turn_rad_s']:+.2f} rad/s, DNp15={results['ccw_dnp15_hz']:.1f} Hz) | "
        f"Efference copy: left-reafferent steer {results['ec_off_steer_left_hz']:.1f} -> "
        f"{results['ec_on_steer_left_hz']:.1f} Hz ({results['ec_suppression_pct']:.1f}% suppressed)"
    )
    return results


def run_compass(
    c: Connectome, p: lif.Params, *, duration_s: float = 0.4, dt_ms: float = 25.0, seed: int = 0
) -> dict[str, float]:
    """2. Compass: landmark bar at 3 angles drives TuBu/ER -> EPG bump + cx_map_plasticity."""
    angles_deg = (0.0, 90.0, -90.0)
    results: dict[str, float] = {}
    epg_angles: list[float] = []
    # Single continuous fly seeing the landmark bar moved sequentially across angles
    fly = EmbodiedFly(
        c,
        p,
        ArenaWorld(radius_mm=50.0),
        plasticity=True,
        physiology=False,
        efference_copy=False,
        tethered=True,
        wake_drive_hz=55.0,
        seed=seed,
    )
    for deg in angles_deg:
        rad = math.radians(deg)
        # Body-frame azimuth +deg sits at (R cos(deg), -R sin(deg)) for heading = 0
        bar = VisualBar(x=44.0 * math.cos(rad), y=-44.0 * math.sin(rad), radius_mm=6.5, luminance=0.02)
        fly.world = ArenaWorld(radius_mm=50.0, bars=(bar,))
        fly.vision.reset()
        tr = fly.run(duration_s, dt_ms=dt_ms, enable_optic_flow=False, enable_loom=False)
        # Read steady-state second half of each orientation window
        half = tr.epg_heading.size // 2
        pv_deg = _circular_mean_deg(tr.epg_heading[half:])
        pv_str = float(np.nanmean(tr.epg_strength[half:]))
        key = f"bar_{int(deg):+d}"
        results[f"{key}_epg_deg"] = pv_deg
        results[f"{key}_epg_strength"] = pv_str
        epg_angles.append(pv_deg)

    cx_w = fly.plast.pool_factors("cx", 0)
    results["cx_mean_abs_delta"] = float(np.abs(cx_w - 1.0).mean())
    results["cx_max_abs_delta"] = float(np.abs(cx_w - 1.0).max())
    results["epg_shift_0_to_90_deg"] = _circular_diff_deg(epg_angles[1], epg_angles[0])
    results["epg_shift_90_to_m90_deg"] = _circular_diff_deg(epg_angles[2], epg_angles[1])
    del fly
    _free_gpu()

    print(
        f"[2. compass]   EPG PV: bar 0° -> {results['bar_+0_epg_deg']:.1f}° "
        f"(R={results['bar_+0_epg_strength']:.2f}), "
        f"bar +90° -> {results['bar_+90_epg_deg']:.1f}° "
        f"(R={results['bar_+90_epg_strength']:.2f}), "
        f"bar -90° -> {results['bar_-90_epg_deg']:.1f}° "
        f"(R={results['bar_-90_epg_strength']:.2f}) | "
        f"shift(0->90)={results['epg_shift_0_to_90_deg']:.1f}°, "
        f"shift(+90->-90)={results['epg_shift_90_to_m90_deg']:.1f}° | "
        f"cx_map_plasticity mean|dw|={results['cx_mean_abs_delta']:.5f} "
        f"(max={results['cx_max_abs_delta']:.4f})"
    )
    return results


def run_loom(
    c: Connectome, p: lif.Params, *, duration_s: float = 0.5, dt_ms: float = 20.0, seed: int = 0
) -> dict[str, float]:
    """3. Loom escape: approaching dark sphere vs static sphere control -> DNp01 -> TTMn/PSI jump."""
    # Sphere approaches right visual field (azimuth +60 deg -> x = d*0.5, y = -d*0.866)
    ang = math.radians(60.0)
    ux, uy = math.cos(ang), -math.sin(ang)
    loom_approaching = MovingLoom(
        x=38.0 * ux,
        y=38.0 * uy,
        z=2.0,
        vx_mm_s=-95.0 * ux,
        vy_mm_s=-95.0 * uy,
        radius_mm=5.5,
        luminance=0.02,
        min_dist_mm=6.8,
    )
    loom_static = MovingLoom(
        x=24.0 * ux,
        y=24.0 * uy,
        z=2.0,
        vx_mm_s=0.0,
        vy_mm_s=0.0,
        radius_mm=5.5,
        luminance=0.02,
    )
    results: dict[str, float] = {}
    for label, lm in (("approach", loom_approaching), ("static", loom_static)):
        fly = EmbodiedFly(
            c,
            p,
            ArenaWorld(radius_mm=50.0, looms=(lm,)),
            plasticity=False,
            physiology=False,
            efference_copy=False,
            seed=seed,
        )
        tr = fly.run(duration_s, dt_ms=dt_ms, enable_optic_flow=False, enable_landmarks=False)
        disp = float(math.hypot(tr.x[-1] - tr.x[0], tr.y[-1] - tr.y[0]))
        results[f"{label}_dnp01_peak_hz"] = float(tr.dn_rates["DNp01"].max())
        results[f"{label}_ttmn_peak_hz"] = float(tr.ttmn_hz.max())
        results[f"{label}_psi_peak_hz"] = float(tr.psi_hz.max())
        results[f"{label}_peak_speed_mm_s"] = float(tr.speed.max())
        results[f"{label}_disp_mm"] = disp
        del fly
        _free_gpu()

    print(
        f"[3. loom]      Approaching: DNp01 peak={results['approach_dnp01_peak_hz']:.1f} Hz, "
        f"TTMn={results['approach_ttmn_peak_hz']:.1f} Hz, PSI={results['approach_psi_peak_hz']:.1f} Hz, "
        f"jump speed={results['approach_peak_speed_mm_s']:.1f} mm/s (disp={results['approach_disp_mm']:.1f} mm) | "
        f"Static ctrl: DNp01={results['static_dnp01_peak_hz']:.1f} Hz, "
        f"TTMn={results['static_ttmn_peak_hz']:.1f} Hz, speed={results['static_peak_speed_mm_s']:.1f} mm/s"
    )
    return results


def run_foraging(
    c: Connectome, p: lif.Params, *, duration_s: float = 0.6, dt_ms: float = 25.0, seed: int = 0
) -> dict[str, float]:
    """4. Foraging: starved vs fed fly on odour plume + sugar patch; MN9, Physiology, KC->MBON."""
    world = ArenaWorld(
        radius_mm=50.0,
        plumes=(OdourPlume(odour="ethyl butyrate", x=0.0, y=0.0, sigma_mm=18.0, peak_conc=1.0),),
        food=(FoodPatch(x=0.0, y=0.0, radius_mm=8.0, kind="sugar", concentration=1.0),),
    )
    conditions = (
        (
            "starved",
            PhysiologyState(hunger=0.95, hemolymph_trehalose=0.15, akh=0.85, ilp=0.10),
        ),
        (
            "fed",
            PhysiologyState(
                hunger=0.0,
                hemolymph_trehalose=1.50,
                hemolymph_fructose=1.20,
                akh=0.0,
                ilp=0.90,
            ),
        ),
    )
    results: dict[str, float] = {}
    for label, pstate in conditions:
        fly = EmbodiedFly(
            c,
            p,
            world,
            phys_state=pstate,
            plasticity=True,
            physiology=True,
            efference_copy=True,
            tethered=True,  # stay on patch to directly compare starved vs fed ingestion & plasticity
            sugar_grn_peak_hz=30.0,
            seed=seed,
        )
        tr = fly.run(duration_s, dt_ms=dt_ms, enable_optic_flow=False, enable_loom=False, enable_landmarks=False)
        results[f"{label}_mn9_hz"] = float(tr.mn9_hz.mean())
        results[f"{label}_sugar_eaten"] = float(tr.sugar_eaten)
        results[f"{label}_treh_delta"] = float(
            tr.phys_states[-1].hemolymph_trehalose - pstate.hemolymph_trehalose
        )
        results[f"{label}_fruc_delta"] = float(
            tr.phys_states[-1].hemolymph_fructose - pstate.hemolymph_fructose
        )
        results[f"{label}_kc_mbon_delta"] = float(tr.plastic_delta["kc_mbon"])
        results[f"{label}_total_plast_delta"] = float(tr.plastic_delta["total"])
        del fly
        _free_gpu()

    results["mn9_starved_to_fed_ratio"] = results["starved_mn9_hz"] / max(results["fed_mn9_hz"], 1e-3)
    print(
        f"[4. foraging]  Starved: MN9={results['starved_mn9_hz']:.1f} Hz, "
        f"eaten={results['starved_sugar_eaten']:.3f}, dFruc={results['starved_fruc_delta']:+.4f}, "
        f"KC->MBON |dw|={results['starved_kc_mbon_delta']:.6f} | "
        f"Fed: MN9={results['fed_mn9_hz']:.1f} Hz, eaten={results['fed_sugar_eaten']:.3f} | "
        f"Starved/Fed MN9 ratio={results['mn9_starved_to_fed_ratio']:.2f}x"
    )
    return results


def run_agency(
    c: Connectome, p: lif.Params, *, duration_s: float = 1.0, dt_ms: float = 25.0, seed: int = 0
) -> dict[str, float]:
    """5. Agency: unprompted free-roaming fly vs DN-silenced lesioned control."""
    world = ArenaWorld(
        radius_mm=45.0,
        bars=(
            VisualBar(x=36.0, y=0.0, radius_mm=4.5, luminance=0.05),
            VisualBar(x=-36.0, y=0.0, radius_mm=4.5, luminance=0.95),
            VisualBar(x=0.0, y=36.0, radius_mm=4.5, luminance=0.05),
            VisualBar(x=0.0, y=-36.0, radius_mm=4.5, luminance=0.95),
        ),
        plumes=(
            OdourPlume(odour="ethyl butyrate", x=18.0, y=12.0, sigma_mm=20.0, peak_conc=0.9),
            OdourPlume(odour="pentyl acetate", x=-16.0, y=-14.0, sigma_mm=20.0, peak_conc=0.7),
        ),
        food=(
            FoodPatch(x=18.0, y=12.0, radius_mm=6.0, kind="sugar", concentration=1.0),
            FoodPatch(x=-16.0, y=-14.0, radius_mm=6.0, kind="water", concentration=1.0),
        ),
    )
    init_phys = PhysiologyState(hunger=0.75, thirst=0.35, hemolymph_trehalose=0.40, akh=0.55, zt_hours=8.0)
    results: dict[str, float] = {}
    for label, lesion in (("intact", None), ("dn_lesion", "descending")):
        fly = EmbodiedFly(
            c,
            p,
            world,
            state=ArenaFlyState(x_mm=0.0, y_mm=0.0, heading_rad=0.2),
            phys_state=init_phys,
            plasticity=True,
            physiology=True,
            efference_copy=True,
            lesion=lesion,
            wake_drive_hz=45.0,
            seed=seed,
        )
        tr = fly.run(duration_s, dt_ms=dt_ms)
        dx = np.diff(tr.x)
        dy = np.diff(tr.y)
        path_mm = float(np.hypot(dx, dy).sum())
        disp_mm = float(math.hypot(tr.x[-1] - tr.x[0], tr.y[-1] - tr.y[0]))
        # Coverage: unique 2 mm x 2 mm arena tiles visited
        tiles = len({(math.floor(x / 2.0), math.floor(y / 2.0)) for x, y in zip(tr.x, tr.y, strict=True)})
        turn_ent = _turning_entropy(tr.turn_rate)
        dn_mean = float(np.mean([v.mean() for v in tr.dn_rates.values()]))
        results[f"{label}_path_mm"] = path_mm
        results[f"{label}_disp_mm"] = disp_mm
        results[f"{label}_mean_speed_mm_s"] = float(tr.speed.mean())
        results[f"{label}_turn_entropy_bits"] = turn_ent
        results[f"{label}_tiles"] = float(tiles)
        results[f"{label}_dn_mean_hz"] = dn_mean
        results[f"{label}_sleep_drift"] = float(
            tr.phys_states[-1].sleep_pressure - init_phys.sleep_pressure
        )
        results[f"{label}_plast_total"] = float(tr.plastic_delta["total"])
        del fly
        _free_gpu()

    print(
        f"[5. agency]    Intact: path={results['intact_path_mm']:.2f} mm "
        f"(disp={results['intact_disp_mm']:.2f} mm, speed={results['intact_mean_speed_mm_s']:.2f} mm/s, "
        f"turnH={results['intact_turn_entropy_bits']:.2f} bits, tiles={int(results['intact_tiles'])}, "
        f"DN={results['intact_dn_mean_hz']:.1f} Hz, dSleep={results['intact_sleep_drift']:+.6f}, "
        f"plast={results['intact_plast_total']:.5f}) | "
        f"DN-lesion: path={results['dn_lesion_path_mm']:.2f} mm "
        f"(speed={results['dn_lesion_mean_speed_mm_s']:.2f} mm/s, "
        f"turnH={results['dn_lesion_turn_entropy_bits']:.2f} bits, tiles={int(results['dn_lesion_tiles'])})"
    )
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--exp",
        default="all",
        choices=("all", *EXPERIMENTS),
        help="experiment to run (default: all)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fast-graph", action="store_true", help="use raw connectome.load() without Bench")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    c, p = load_brain(fast_graph=args.fast_graph)
    probe_fly = EmbodiedFly(c, p, ArenaWorld(), plasticity=False, physiology=False, null_brain=True)
    counts = probe_fly.counts()
    print(
        f"MaleCNS embodied brain: {c.n:,} neurons, {c.post.size:,} edges, "
        f"GPU={parallel.on_gpu()}, loaded in {time.perf_counter() - t0:.1f}s"
    )
    print(
        f"  cells: HS={counts['hs_left']}+{counts['hs_right']}, VS={counts['vs_left']}+{counts['vs_right']}, "
        f"LC4={counts['lc4_left']}+{counts['lc4_right']}, LPLC2={counts['lplc2_left']}+{counts['lplc2_right']}, "
        f"TuBu={counts['tubu_vis']}, ER={counts['er_vis']}, EPG={counts['epg']}, "
        f"steerDN={counts['steer_dn_left']}+{counts['steer_dn_right']}, "
        f"walkDN={counts['walk_dns']}, MDN={counts['MDN']}, legMN={counts['leg_mns']}, "
        f"sugarGRN={counts['sugar_grn']}, waterGRN={counts['water_grn']}, "
        f"eye={counts['ommatidia_per_eye']}/eye"
    )
    del probe_fly

    to_run = EXPERIMENTS if args.exp == "all" else (args.exp,)
    dispatch = {
        "optomotor": run_optomotor,
        "compass": run_compass,
        "loom": run_loom,
        "foraging": run_foraging,
        "agency": run_agency,
    }
    for name in to_run:
        t_exp = time.perf_counter()
        dispatch[name](c, p, seed=args.seed)
        print(f"  ({name} finished in {time.perf_counter() - t_exp:.1f}s)", flush=True)

    print(f"Total elapsed: {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
