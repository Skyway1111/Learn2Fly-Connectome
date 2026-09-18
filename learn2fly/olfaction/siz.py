"""What fires the PN: spike generators at the SIZ on the probe, under the recordings' conditions."""

# ruff: noqa: T201 - the printed tables are the report

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from learn2fly.core import lif
from learn2fly.olfaction import pn

TABLE = pn.D + "siz-step10.parquet"  # the report's rows, bundled with its log


def threshold_distance() -> float:
    """mV from the PN's estimated rest to the threshold Gouwens assumes at the SIZ (FAMILIES)."""
    rest, v_th = lif.FAMILIES[("class", "ALPN")][:2]
    return v_th - rest


def soma_rest() -> float:
    """The soma's cell-attached rest as the reduction's deviation from `pn.REST_MV`."""
    return lif.FAMILIES[("class", "ALPN")][0] - pn.REST_MV


# The selection probe: the lobe under the default rates and under Kazama's with the recorded
# glomeruli's PNs probed; each generator is marched offline from its conductances.
PROBED = ("DM1_lPN", "DM4_adPN", "DM6_adPN", "VM2_adPN", "DL5_adPN")
REST_MS = 3000.0
SEEDS = 3
REFRACTORY = 22  # steps of the probe's 0.1 ms, the kernel's 2.2 ms
# Gouwens Fig 8B and 8C: low sodium hyperpolarizes the rest by about 10 mV, of which TTX takes
# 1.9 to 5.1; the exponential term's resting current is the TTX-sensitive share.
REST_SHIFT_MV = {"TTX-sensitive": 3.5, "whole": 10.0}
# A threshold at the SIZ, or the exponential term there at a sharpness in mV or pinned on a
# REST_SHIFT_MV row. No fly recording sources the 2 mV, and it carries almost no resting current.
GENERATORS = {"hard": 0.0, "soft 2 mV": 2.0, "soft TTX pin": "TTX-sensitive",
              "soft whole pin": "whole"}  # fmt: skip
# The assumed threshold's declared uncertainty, mV either side of `threshold_distance`: the
# rest's 2 SEM (n 12) and 5 mV on Gouwens' "near -40 mV", for which he gives no interval.
DISTANCE_BAND_MV = 3.0 + 5.0
RATE_BAND_HZ = (1.0, 5.0)  # the PN's recorded rate at rest
# Gouwens' whole-cell protocol (Fig 7C): the holding currents swept at the soma, pA, and the
# threshold distances the one-parameter fit to his six columns searches, mV.
FV_HOLD_PA = tuple(np.arange(-60.0, 241.0, 5.0))  # 2 mV at the soma, under his 5 mV columns
FV_DISTANCES = tuple(np.arange(0.5, 30.01, 0.5))
# A sub-step freezes the exponential term and sees a crossing at its end, so a rate converges in
# them: every read marches at SUB, and the report shows SUBSTEPS under a hold that fires all four.
SUB = 4
SUBSTEPS = (1, 2, 4, 8)
SUBSTEP_HOLD_PA = 45.0
# Outside the declared criteria: the SIZ read moved down the axon's arm, to half way and to the
# lumped axon, since Gouwens' three fits put a somatic step at the SIZ anywhere from 0.4 to 0.7.
SIZ_PLACES = (0.5, 1.0)


def rest_shift_delta(v_th: float, rest: float, shift_mv: float) -> float:
    """Delta_T at which the exponential term holds the rest `shift_mv` above the leak alone."""
    lo, hi = 0.1, 100.0
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        lo, hi = (lo, mid) if mid * np.exp((rest - v_th) / mid) > shift_mv else (mid, hi)
    return float(np.sqrt(lo * hi))


class Probe(NamedTuple):
    """One preparation's probe: the cells, their rule rows, the runs, the anatomy they scale by."""

    cells: np.ndarray
    types: np.ndarray
    rules: dict[str, np.ndarray]
    spikes: list[lif.Spikes]
    tuft: np.ndarray  # each cell's input synapses over the DM1 lPN's, the tuft's scale
    g_orn: np.ndarray  # nS, the point model's conductance per cognate ORN spike per cell


def probe(c: object, p: lif.Params, seeds: int, *, prep: bool) -> Probe:
    """The lobe alone for REST_MS per seed with PROBED's cells recorded, under Kazama's `prep`."""
    from learn2fly.core import parallel  # noqa: PLC0415 - the runs
    from learn2fly.olfaction import (
        kazama,  # noqa: PLC0415 - the preparation
        operating,  # noqa: PLC0415 - the lobe, the synapse count per ORN
    )

    sub, _, _ = operating.antennal_lobe(kazama.preparation(c) if prep else c)
    cells = np.concatenate([sub.select([t]) for t in PROBED])
    spikes = parallel.run_many([lif.Job(sub, p, REST_MS, [], s, cells) for s in range(seeds)])
    types = sub.neurons.type.to_numpy()[cells]
    rules = {k: v[cells].copy() for k, v in lif.rules(sub, p).items()}
    dm1 = float(np.median(c.in_synapses[c.select(["DM1_lPN"])]))
    per_orn = {t: operating.synapses_per_orn(c, t.split("_")[0], t) for t in PROBED}
    g_orn = np.array([per_orn[t] * lif.G_SYN * lif.ORN_PN_GAIN for t in types])
    return Probe(cells, types, rules, spikes, sub.in_synapses[cells] / dm1, g_orn)


def unit_event(dt: float) -> np.ndarray:
    """One ORN spike's (ge, gi, gs, gb) per step for a unit increment, fast and slow shares."""
    tau_s, tau_gs, (fast, slow) = pn.kinetics()
    t = np.arange(round(pn.UNITARY_MS / dt)) * dt
    g = np.zeros((4, t.size))
    g[0], g[2] = fast * np.exp(-t / tau_s), slow * np.exp(-t / tau_gs)
    return g


def on_tuft(
    pr: Probe, q: int, red0: pn.Reduction, dt: float
) -> tuple[pn.Reduction, list[np.ndarray]]:
    """Probed cell `q`'s reduction and its conductances as the tuft takes them, one per seed."""
    # The tuft is scaled by the cell's input synapses, and the input so that the reduction's
    # somatic unitary is the point model's: the kernel's calibration, carried to the tuft.
    rule = {k: float(v[q]) for k, v in pr.rules.items()}
    red = pn.scaled(red0, float(pr.tuft[q]))
    unit = pr.g_orn[q] * unit_event(dt)
    u_point = pn.point_epsp(unit.sum(0), rule["r"], dt / rule["dt_tau"], dt).max()
    u_red = pn.fire(pn.prepare(red, unit, dt), v0=np.zeros(3))["m"].max()
    decays = np.array([rule["ag"], rule["agi"], rule["ags"], rule["agb"]])[:, None]
    return red, [s.g[q] * (u_point / u_red) / decays for s in pr.spikes]


class Cell(NamedTuple):
    """One probed PN on its reduction under one recording condition: a drive per seed."""

    red: pn.Reduction
    mean_g: np.ndarray  # (4,), nS over the seeds
    drives: list[pn.Drive]
    dt: float


def cell(  # noqa: PLR0913 - the cell, the step and the recording's condition
    pr: Probe, q: int, red0: pn.Reduction, dt: float, *, scale: float = 1.0, seal: bool = False,
    substeps: int = SUB,
) -> Cell:  # fmt: skip
    """Probed cell `q` ready to fire; `scale` multiplies the excitation's deviations."""
    # Only ge and gs: inhibition arrives in sparse bursts, so scaling its deviations clips at zero
    # and triples its mean, where excitation's clip moves its mean under 1%.
    red, g = on_tuft(pr, q, red0, dt)
    mean = np.mean([x.mean(1) for x in g], 0)[:, None]
    by = np.array([scale, 1.0, scale, 1.0])[:, None]
    g = [np.maximum(mean + by * (x - mean), 0.0) for x in g]
    drives = [pn.prepare(red, x, dt, seal=seal, substeps=substeps) for x in g]
    return Cell(red, np.mean([x.mean(1) for x in g], 0), drives, dt)


def generator(kind: float | str, distance: float) -> tuple[float, float]:
    """A GENERATORS row at a threshold distance: its Delta_T and the rest shift it carries, mV."""
    if isinstance(kind, str):
        return rest_shift_delta(distance, 0.0, REST_SHIFT_MV[kind]), REST_SHIFT_MV[kind]
    return kind, kind * np.exp(-distance / kind) if kind else 0.0


def run(
    cell_: Cell, kind: float | str = 0.0, distance: float = np.inf, hold_pa: float = 0.0, *,
    discharge: bool = True,
) -> dict[str, float]:  # fmt: skip
    """The cell's pooled reads under one generator `distance` mV above the SIZ's rest."""
    # The leak is the cell-attached one with the generator's resting current in it. Without
    # `discharge` nothing resets and the rate is the unreset SIZ's upcrossings.
    delta_t, shift = generator(kind, distance) if np.isfinite(distance) else (0.0, 0.0)
    red, unit = cell_.red, pn.siz_unit(cell_.red, cell_.mean_g.sum())
    e_l, rest = pn.leak_reduced(red, cell_.mean_g, soma_rest(), unit * shift)
    v_th = red.siz @ rest + distance
    outs = [
        pn.fire(d, e_l, v_th=v_th if discharge else np.inf, refractory=REFRACTORY, delta_t=delta_t,
                siz_ns=unit, v_reset=red.arm @ rest / red.arm.sum(), hold_pa=hold_pa)
        for d in cell_.drives
    ]  # fmt: skip
    seconds = sum(o["h"].size for o in outs) * cell_.dt / 1000
    if discharge:
        spikes = sum(o["spikes"].size for o in outs)
    else:
        spikes = sum(np.count_nonzero((o["h"][1:] >= v_th) & (o["h"][:-1] < v_th)) for o in outs)
    return {
        "hz": spikes / seconds, "rest_siz": float(red.siz @ rest),
        "soma_mv": float(np.mean([o["m"].mean() for o in outs])),
        "siz_mv": float(np.mean([o["h"].mean() for o in outs])),
        "soma_sd": float(np.mean([o["m"].std() for o in outs])),
        "siz_sd": float(np.mean([o["h"].std() for o in outs])),
    }  # fmt: skip


def distance_at(cell_: Cell, kind: float | str, hz: float) -> float:
    """mV above the SIZ's rest at which the generator fires at `hz`; nan outside 0.25 to 40."""
    lo, hi = 0.25, 40.0
    if not run(cell_, kind, lo)["hz"] > hz > run(cell_, kind, hi)["hz"]:
        return float("nan")
    for _ in range(16):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if run(cell_, kind, mid)["hz"] > hz else (lo, mid)
    return (lo + hi) / 2


def firing(one: Cell) -> dict[str, float]:
    """Hz under each generator at the assumed distance and unreset, then the band's distances."""
    assumed = threshold_distance()
    return {
        **{k: run(one, kind, assumed)["hz"] for k, kind in GENERATORS.items()},
        "unreset_hz": run(one, 0.0, assumed, discharge=False)["hz"],
        "d_1hz": distance_at(one, 0.0, RATE_BAND_HZ[0]),
        "d_5hz": distance_at(one, 0.0, RATE_BAND_HZ[1]),
    }


def firing_columns(row: dict | None = None) -> str:
    """`firing`'s columns as text: the header, or one row's values."""
    if row is None:
        return ("".join(f"{k:>16s}" for k in GENERATORS)
                + f"{'unreset':>9s}{'d 1 Hz':>8s}{'d 5 Hz':>8s}")  # fmt: skip
    return ("".join(f"{row[k]:16.2f}" for k in GENERATORS)
            + f"{row['unreset_hz']:9.2f}{row['d_1hz']:8.2f}{row['d_5hz']:8.2f}")  # fmt: skip


def print_probe(pr: Probe, label: str, red0: pn.Reduction, dt: float) -> list[dict]:
    """Per probed cell, cell-attached: the SDs, each generator's rate, the band's distances."""
    assumed = threshold_distance()
    print(f"\n  {label}, cell-attached, {len(pr.spikes)} seeds x {REST_MS / 1000:.0f} s: SD mV "
          "in the kernel and at the reduction's soma and SIZ, then Hz under the point neuron and "
          f"each generator {assumed:.1f} mV above the SIZ's rest, and mV to the band's edges"
          )  # fmt: skip
    print(f"    {'type':10s}{'cell':>6s}{'kernel':>8s}{'soma':>7s}{'SIZ':>7s}{'point':>7s}"
          + firing_columns())  # fmt: skip
    rows = []
    for q, (body, typ) in enumerate(zip(pr.cells, pr.types, strict=True)):
        one = cell(pr, q, red0, dt)
        sub = run(one, discharge=False)
        row = {"block": label, "type": typ, "cell": int(body),
               "kernel_sd": float(np.mean([s.v[q].std() for s in pr.spikes])),
               "soma_sd": sub["soma_sd"], "siz_sd": sub["siz_sd"],
               "point_hz": float(np.mean([s.rate(np.array([body]), 0.0, REST_MS)
                                          for s in pr.spikes])),
               **firing(one)}  # fmt: skip
        rows.append(row)
        print(f"    {typ:10s}{body:6d}{row['kernel_sd']:8.2f}{row['soma_sd']:7.2f}"
              f"{row['siz_sd']:7.2f}{row['point_hz']:7.2f}" + firing_columns(row))  # fmt: skip
    return rows


def matched_scale(pr: Probe, q: int, red0: pn.Reduction, dt: float, sd_mv: float) -> float:
    """The factor on the deviations that reads `sd_mv` at the unspiking whole-cell soma."""
    scale = 1.0
    for _ in range(4):  # the soma is near linear in the deviations, so this settles at once
        scale *= sd_mv / run(cell(pr, q, red0, dt, scale=scale, seal=True))["soma_sd"]
    return scale


def fv_curve(cells: list[Cell], kind: float | str, distance: float, at_mv: np.ndarray) -> dict:
    """Gouwens' protocol on whole-cell `cells`: Hz and the SIZ's mean at his somatic potentials."""
    # The read is the sweep's mean somatic potential in his corrected frame; the holds are swept
    # and the curve interpolated at his columns, as he interpolated between his own holds.
    frame = pn.REST_MV - lif.JUNCTION_MV
    hz, siz = [], []
    for one in cells:
        reads = [run(one, kind, distance, hold) for hold in FV_HOLD_PA]
        soma = np.array([r["soma_mv"] for r in reads]) + frame
        order = np.argsort(soma)
        for got, key in ((hz, "hz"), (siz, "siz_mv")):
            values = np.array([r[key] for r in reads])[order]
            got.append(np.interp(at_mv, soma[order], values, left=np.nan, right=np.nan))
    return {"hz": np.mean(hz, 0), "siz_mv": np.mean(siz, 0) + frame}


def fv_fit(cells: list[Cell], kind: float | str, fv: object) -> tuple[float, float]:
    """The one threshold distance nearest Gouwens' six columns, SEM-weighted, and its chi-square."""
    at_mv, value, sem = (fv[k].to_numpy() for k in ("v_mv", "value", "sem"))

    def chi(d: float) -> float:  # a sweep that misses a column cannot be the fit
        miss = (fv_curve(cells, kind, d, at_mv)["hz"] - value) / sem
        return float(np.nan_to_num(np.sum(miss**2), nan=np.inf))

    coarse = min(FV_DISTANCES[::4], key=chi)
    best = min((d for d in FV_DISTANCES if abs(d - coarse) < FV_DISTANCES[4] - FV_DISTANCES[0]),
               key=chi)  # fmt: skip
    return best, chi(best)


def print_fv(cells: list[Cell], label: str, fv: object) -> list[dict]:
    """The f-V under Gouwens' protocol: each generator at the assumed distance and at its fit."""
    at_mv, value, sem = (fv[k].to_numpy() for k in ("v_mv", "value", "sem"))
    print(
        f"\n  the whole-cell rate against the somatic potential, Gouwens Fig 7C's protocol and "
        f"frame, {label}: the seal on, holds {FV_HOLD_PA[0]:.0f} to {FV_HOLD_PA[-1]:.0f} pA"
    )
    print(f"    {'':44s}" + "".join(f"{v:9.0f}" for v in at_mv) + "  within 2 SEM")
    print(f"    {'recorded, Hz':44s}" + "".join(f"{v:9.1f}" for v in value))
    print(f"    {'its SEM':44s}" + "".join(f"{v:9.1f}" for v in sem))
    rows = []
    for name, kind in GENERATORS.items():
        fitted, chi = fv_fit(cells, kind, fv)
        for how, distance in (("assumed", threshold_distance()), ("fitted", fitted)):
            got = fv_curve(cells, kind, distance, at_mv)
            inside = np.abs(got["hz"] - value) <= 2 * sem
            text = f"{name}, {how} {distance:.1f} mV"
            if kind:
                text += f", Delta_T {generator(kind, distance)[0]:.1f}"
            print(f"    {text:44s}" + "".join(f"{v:9.1f}" for v in got["hz"])
                  + f"  {inside.sum()} of {inside.size}"
                  + (f", chi2 {chi:.1f}" if how == "fitted" else ""))  # fmt: skip
            hz = {f"hz_{v:.0f}": float(h) for v, h in zip(at_mv, got["hz"], strict=True)}
            rows.append({"block": f"fv {label}", "generator": name, "how": how,
                         "distance_mv": distance, "inside": int(inside.sum()),
                         "columns": int(inside.size),
                         "fires_at_deepest": bool(got["hz"][0] > 0), **hz})  # fmt: skip
            if name == "hard":
                print(f"    {'  the SIZ mean there, mV':44s}"
                      + "".join(f"{v:9.1f}" for v in got["siz_mv"]))  # fmt: skip
    return rows


def whole_cell(pr: Probe, red: pn.Reduction, dt: float, scales: list[float], **how: int) -> list:
    """The DM1 PNs, the recording's own glomerulus, under the seal with their excitation scaled."""
    dm1 = np.flatnonzero(pr.types == "DM1_lPN")
    return [
        cell(pr, q, red, dt, scale=s, seal=True, **how) for q, s in zip(dm1, scales, strict=True)
    ]


def print_matched(pr: Probe, red0: pn.Reduction, dt: float, sd_mv: float) -> tuple[list, list]:
    """The SD-matched arm on the DM1 PNs: the scales that reach `sd_mv`, and each cell's reads."""
    dm1 = np.flatnonzero(pr.types == "DM1_lPN")
    scales = [matched_scale(pr, q, red0, dt, sd_mv) for q in dm1]
    pairs = zip(whole_cell(pr, red0, dt, [1.0] * dm1.size), whole_cell(pr, red0, dt, scales),
                strict=True)  # fmt: skip
    clip = [
        x for native, matched in pairs for x in matched.mean_g[[0, 2]] / native.mean_g[[0, 2]] - 1
    ]
    print(f"\n  the SD-matched arm, the DM1 PNs under the default rates: the excitation's "
          f"deviations from its means times {', '.join(f'{s:.2f}' for s in scales)}, so the "
          f"unspiking whole-cell soma reads Gouwens Fig 7A's {sd_mv:.1f} mV; the clip at zero "
          f"moves the mean ge and gs by {', '.join(f'{x:+.1%}' for x in clip)}")  # fmt: skip
    print(f"    {'cell':>6s}{'condition':>15s}{'soma mV':>9s}{'SIZ mV':>8s}{'soma SD':>9s}"
          f"{'SIZ SD':>8s}" + firing_columns())  # fmt: skip
    frame, rows = pn.REST_MV - lif.JUNCTION_MV, []
    for q, scale in zip(dm1, scales, strict=True):
        for condition, seal in (("cell-attached", False), ("whole-cell", True)):
            one = cell(pr, q, red0, dt, scale=scale, seal=seal)
            sub = run(one, discharge=False)
            row = {"block": "matched", "cell": int(pr.cells[q]), "condition": condition,
                   "scale": scale, "soma_mv": sub["soma_mv"] + frame,
                   "siz_mv": sub["siz_mv"] + frame, "soma_sd": sub["soma_sd"],
                   "siz_sd": sub["siz_sd"], **firing(one)}  # fmt: skip
            rows.append(row)
            print(f"    {row['cell']:6d}{condition:>15s}{row['soma_mv']:9.1f}{row['siz_mv']:8.1f}"
                  f"{row['soma_sd']:9.2f}{row['siz_sd']:8.2f}" + firing_columns(row))  # fmt: skip
    return rows, scales


def print_places(pr: Probe, red0: pn.Reduction, dt: float, scales: list[float], fv: object) -> None:
    """Outside the declared criteria: the hard threshold's fit with the SIZ moved down the arm."""
    print("\n  outside the declared criteria, the SIZ read moved down the axon's arm, SD-matched: "
          "its place, a somatic step's share there, its whole-cell SD, the hard threshold's "
          "fitted distance, chi2 and columns within 2 SEM")  # fmt: skip
    at_mv, value, sem = (fv[k].to_numpy() for k in ("v_mv", "value", "sem"))
    for x in (red0.x_siz, *SIZ_PLACES):
        red = red0._replace(x_siz=x)
        per_pa = np.linalg.inv(pn.conductances(red))
        moved = whole_cell(pr, red, dt, scales)
        distance, chi = fv_fit(moved, 0.0, fv)
        inside = np.abs(fv_curve(moved, 0.0, distance, at_mv)["hz"] - value) <= 2 * sem
        print(f"    {x:6.3f}{red.siz @ per_pa[:, 2] / per_pa[2, 2]:7.3f}"
              f"{run(moved[0], discharge=False)['siz_sd']:7.2f}{distance:7.1f}{chi:8.1f}"
              f"{inside.sum():4d} of {inside.size}")  # fmt: skip


def print_substeps(
    pr: Probe, red0: pn.Reduction, dt: float, scales: list[float], fitted: dict
) -> None:
    """Each generator's rate against the sub-steps, under a hold that fires all of them."""
    counts = ", ".join(str(n) for n in SUBSTEPS)
    print(f"\n  the sub-steps, the first DM1 PN, SD-matched, whole-cell under "
          f"{SUBSTEP_HOLD_PA:.0f} pA, each generator at its fitted distance: Hz at {counts} "
          f"sub-steps; every other read is at {SUB}")  # fmt: skip
    finer = [whole_cell(pr, red0, dt, scales, substeps=n)[0] for n in SUBSTEPS]
    for name, kind in GENERATORS.items():
        print(f"    {name:18s}{fitted[name]:6.1f} mV"
              + "".join(f"{run(one, kind, fitted[name], SUBSTEP_HOLD_PA)['hz']:9.2f}"
                        for one in finer))  # fmt: skip


def print_waveform(red0: pn.Reduction) -> None:
    """One uEPSP from a quiet rest under each generator at the assumed distance."""
    from learn2fly.olfaction import operating  # noqa: PLC0415 - the pinned unitary EPSP

    g, distance = unit_event(pn.DT), threshold_distance()
    print(f"\n  one uEPSP from a quiet rest, the conductance that peaks the passive soma at "
          f"{operating.EPSP_MV} mV, each generator {distance:.1f} mV above the SIZ's rest: the "
          "soma's peak mV and half-width ms (Kazama Fig 2A: 26 ms)")  # fmt: skip
    for name, kind in GENERATORS.items():
        delta_t, shift = generator(kind, distance)
        e_l, rest = pn.leak_reduced(red0, np.zeros(4), soma_rest(), pn.siz_unit(red0) * shift)
        if not kind:  # the passive arm pins the conductance every arm then takes
            for _ in range(pn.RESCALES):
                soma = pn.fire(pn.prepare(red0, g, pn.DT), e_l, v0=rest)["m"] - rest[2]
                g *= operating.EPSP_MV / soma.max()
        v_th = red0.siz @ rest + distance
        out = pn.fire(pn.prepare(red0, g, pn.DT, substeps=SUB), e_l, v_th=v_th, delta_t=delta_t,
                      siz_ns=pn.siz_unit(red0), v0=rest)  # fmt: skip
        soma = out["m"] - rest[2]
        print(f"    {name:16s}{soma.max():7.2f}{pn.half_width(soma):7.1f}"
              + ("  it spikes" if out["spikes"].size else ""))  # fmt: skip


def print_verdict(matched: list[dict], fv_rows: list[dict]) -> int:
    """The roadmap's three branches by the plan's declared criteria; the branch number."""
    attached = [r for r in matched if r["condition"] == "cell-attached"]
    lo, hi = RATE_BAND_HZ
    one = all(lo <= r["hard"] <= hi for r in attached)
    hard = next(r for r in fv_rows if r["block"].endswith("SD-matched conductances")
                and r["generator"] == "hard" and r["how"] == "fitted")  # fmt: skip
    two = not one and hard["inside"] == hard["columns"] and hard["fires_at_deepest"]
    assumed = threshold_distance()
    needs = [r[f"d_{hz:.0f}hz"] for r in attached for hz in RATE_BAND_HZ]
    print(f"\n  the verdict. Branch 1, the hard threshold {assumed:.1f} mV above the SIZ's rest "
          f"fires the SD-matched DM1 PNs at {lo:.0f} to {hi:.0f} Hz cell-attached: "
          f"{'holds' if one else 'fails'}, "
          + ", ".join(f"{r['hard']:.2f} Hz" for r in attached)
          + f"; the band needs {np.nanmin(needs):.1f} to {np.nanmax(needs):.1f} mV against the "
          f"declared {assumed - DISTANCE_BAND_MV:.1f} to {assumed + DISTANCE_BAND_MV:.1f}"
          )  # fmt: skip
    print(f"    Branch 2, the hard threshold at its fitted {hard['distance_mv']:.1f} mV puts every "
          f"f-V column within 2 SEM and fires at the deepest: "
          f"{'holds' if two else 'fails'}, {hard['inside']} of {hard['columns']} columns, "
          f"{hard['hz_-65']:.1f} Hz at -65 mV")  # fmt: skip
    branch = 1 if one else 2 if two else 3
    print(f"    branch {branch}")
    return branch


def main(seeds: int) -> int:
    import time  # noqa: PLC0415 - the report's clock

    import pandas as pd  # noqa: PLC0415 - the recording's rows and the report's table

    from learn2fly.core import (
        connectome,  # noqa: PLC0415 - the report alone loads the graph
        model_identity,  # noqa: PLC0415 - the report's identity line
    )
    from learn2fly.olfaction import operating  # noqa: PLC0415 - the recording's rows

    t0 = time.perf_counter()
    cable = pn.load()
    red0 = pn.reduce(cable)
    print_waveform(red0)
    c = connectome.load()
    p = lif.Params(gain=lif.NETWORK_GAIN)
    model_identity.print_identity(c, p)
    obs = pd.read_parquet(operating.KAZAMA_TARGETS)
    default = probe(c, p, seeds, prep=False)
    dm1 = int(np.flatnonzero(default.types == "DM1_lPN")[0])
    held_out = on_tuft(default, dm1, red0, p.dt)[1][0][:, : round(1000 / p.dt)]
    pn.print_check(cable, red0, held_out, p.dt, REFRACTORY)
    rows = print_probe(default, "the lobe under the default rates", red0, p.dt)
    rows += print_probe(probe(c, p, seeds, prep=True), "the lobe under Kazama's preparation",
                        red0, p.dt)  # fmt: skip
    fv = obs[obs.observable == "rate at potential"]
    sd_mv = float(obs[obs.observable == "voltage SD"].value.iloc[0])
    matched, scales = print_matched(default, red0, p.dt, sd_mv)
    ones = [1.0] * len(scales)
    fv_rows = print_fv(whole_cell(default, red0, p.dt, ones), "the native conductances", fv)
    fv_matched = print_fv(
        whole_cell(default, red0, p.dt, scales), "the SD-matched conductances", fv
    )
    print_places(default, red0, p.dt, scales, fv)
    fitted = {r["generator"]: r["distance_mv"] for r in fv_matched if r["how"] == "fitted"}
    print_substeps(default, red0, p.dt, scales, fitted)
    fv_rows += fv_matched
    branch = print_verdict(matched, fv_rows)
    pd.DataFrame(rows + matched + fv_rows).assign(branch=branch).to_parquet(TABLE)
    print(f"\n{TABLE}\n{time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    import argparse
    import sys

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    sys.exit(main(ap.parse_args().seeds))
