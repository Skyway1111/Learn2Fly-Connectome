"""Step 12: the PN's spike generator under Fig 8C's step, and persistent sodium's identification."""

# ruff: noqa: T201 - the printed tables are the report

from __future__ import annotations

import argparse
import functools
import sys
import time

import numpy as np
import pandas as pd
from scipy import optimize, special

from learn2fly.core import lif
from learn2fly.olfaction import operating, pn, siz

OUT = pn.D + "generator-step12.parquet"
DT, STEP_MS, SETTLE_MS = 0.1, 500.0, 200.0
# Step 10's fitted threshold distances per generator, mV above the SIZ's rest (pn-measurement.md).
FITTED_MV = {"hard": 10.5, "soft 2 mV": 10.0, "soft TTX pin": 9.0, "soft whole pin": 7.0}
HOLD_PA = (0.0, 4000.0)  # the step's current is solved inside this, to the first rate at or over
# Persistent sodium at the SIZ, I = g m(h) (E_NA - h) with m a Boltzmann in h: the sodium
# reversal is an assumption, 55 mV in Gouwens' corrected frame.
E_NA_MV = 55.0
FRAME_MV = pn.REST_MV - lif.JUNCTION_MV  # a deviation plus this is Gouwens' corrected mV
# The fitted rows' sigmas: Gouwens' TTX shift spans 1.9 to 5.1 mV, read as 2 sigma about 3.5;
# Fig 1C is one cell, so its three voltages take the rest's SD over his 12 cells, 1.5 sqrt 12.
SHIFT_MV, SHIFT_SD, HOLD_SD = 3.5, 0.8, 5.2
START = (1.0, -55.0, 6.0)  # nS, the half-activation in corrected mV, the slope in mV
K_FLOOR_MV = 0.5  # a Boltzmann slope under this is a switch the DC rows cannot tell from one
PROFILE = np.geomspace(0.25, 4.0, 17)  # each constant's profile, as factors of its best value
IDENTIFIED = 2.0  # a constant is identified when its chi-square-plus-one interval spans under this
HOLDS_PA = (0.0, -20.0, -40.0)  # Gouwens Fig 1C's holding currents (`build_kazama.hold_panel`)


@functools.cache
def recorded() -> pd.Series:
    """`build_kazama.py`'s one-number rows by observable: Fig 8C's reads, Fig 1C's voltages."""
    obs = pd.read_parquet(operating.KAZAMA_TARGETS)
    return operating.scalar_rows(obs).set_index("observable").value


def holds_mv() -> np.ndarray:
    return np.array([recorded()[f"voltage at {pa:.0f} pA"] for pa in HOLDS_PA])


def step_reads(spikes_ms: np.ndarray) -> dict[str, float]:
    """Fig 8C's reads of one step's spike times, `build_kazama.raster`'s definitions."""
    isi = np.diff(spikes_ms)
    first, edge = isi[:3].mean(), 10
    return {"hz": spikes_ms.size / (STEP_MS / 1000), "latency_ms": float(spikes_ms[0]),
            "latency_ratio": float(spikes_ms[0] / first),
            "rate_ratio": float(isi[:edge].mean() / isi[-edge:].mean())}  # fmt: skip


def step(red: pn.Reduction, mean_g: np.ndarray, rest_m: float, kind: float | str,
         distance: float) -> dict[str, float]:  # fmt: skip
    """One generator under a 500 ms somatic step whose current is solved to the recorded rate."""
    delta_t, shift = siz.generator(kind, distance)
    unit = pn.siz_unit(red, mean_g.sum())
    e_l, rest = pn.leak_reduced(red, mean_g, rest_m, unit * shift)
    how = {"v_th": red.siz @ rest + distance, "refractory": siz.REFRACTORY, "delta_t": delta_t,
           "siz_ns": unit, "v_reset": red.arm @ rest / red.arm.sum()}  # fmt: skip

    def flat(ms: float) -> pn.Drive:  # the mean conductances held for `ms`, the seal on
        g = np.tile(mean_g[:, None], (1, round(ms / DT)))
        return pn.prepare(red, g, DT, seal=True, substeps=siz.SUB)

    settled = pn.fire(flat(SETTLE_MS), e_l, **how, v0=rest)
    v0 = np.array([settled[k][-1] for k in "dam"])
    drive = flat(STEP_MS)

    def spikes(hold_pa: float) -> np.ndarray:
        # `pn._march` records a spike's probe step, whatever sub-step saw the crossing
        return pn.fire(drive, e_l, **how, hold_pa=hold_pa, v0=v0)["spikes"] * DT

    target = float(recorded()["current step rate"])
    lo, hi = HOLD_PA
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if spikes(mid).size / (STEP_MS / 1000) < target else (lo, mid)
    return {"hold_pa": hi, **step_reads(spikes(hi))}


def print_step(red: pn.Reduction, mean_g: np.ndarray) -> list[dict]:
    """Fig 8C through every generator, the antennae removed and intact, two distances each."""
    arms = {"antennae removed": (np.zeros(4), operating.NO_INPUT_REST_MV - pn.REST_MV),
            "antennae intact": (mean_g, siz.soma_rest())}  # fmt: skip
    rec = recorded()
    print(f"\nFig 8C's step on the star, whole-cell, the current solved to "
          f"{rec['current step rate']:.1f} Hz: the recorded latency "
          f"{rec['current step first-spike latency']:.1f} ms, latency over the first three "
          f"intervals {rec['current step latency over first intervals']:.2f}, last over "
          f"first rate {rec['current step final over initial rate']:.2f}")  # fmt: skip
    print(f"    {'arm':18s}{'generator':16s}{'mV':>6s}{'pA':>8s}{'Hz':>8s}{'latency':>9s}"
          f"{'ratio':>7s}{'last/first':>11s}")  # fmt: skip
    rows = []
    for arm, (g, rest_m) in arms.items():
        for name, kind in siz.GENERATORS.items():
            for distance in (siz.threshold_distance(), FITTED_MV[name]):
                got = step(red, g, rest_m, kind, distance)
                rows.append({"block": "step", "arm": arm, "generator": name,
                             "distance_mv": distance, **got})  # fmt: skip
                print(f"    {arm:18s}{name:16s}{distance:6.1f}{got['hold_pa']:8.0f}{got['hz']:8.1f}"
                      f"{got['latency_ms']:9.2f}{got['latency_ratio']:7.2f}"
                      f"{got['rate_ratio']:11.2f}")  # fmt: skip
    return rows


def sodium_current(h: float, q: tuple[float, float, float]) -> float:
    """pA into the SIZ at deviation `h` from a Boltzmann persistent sodium conductance."""
    g, v_half, k = q
    return g * special.expit((h + FRAME_MV - v_half) / k) * (E_NA_MV - FRAME_MV - h)


def steady(  # noqa: PLR0913 - the cell, its leak, the conductance and the electrode
    red: pn.Reduction, mean_g: np.ndarray, e_l: float, q: tuple, *, hold_pa: float = 0.0,
    seal: bool = False,
) -> np.ndarray:  # fmt: skip
    """The star's DC state under its mean conductances with the sodium current at the SIZ."""
    ge, gi, gs, gb = mean_g
    e_e, e_i, e_k = (e - pn.REST_MV for e in (lif.E_E, lif.E_I, lif.E_K))
    g_seal = pn.SEAL_NS if seal else 0.0
    per_pa = np.linalg.inv(pn.conductances(red, mean_g.sum(), g_seal))
    fixed = np.array([(ge + gs) * e_e + gi * e_i + gb * e_k, 0.0, g_seal * pn.E_SEAL + hold_pa])
    base = per_pa @ (fixed + red.g * e_l)
    gain = per_pa @ red.siz
    at_siz, per_pa_siz = red.siz @ base, red.siz @ gain
    miss = lambda h: at_siz + per_pa_siz * sodium_current(h, q) - h  # noqa: E731 - one root
    grid = np.linspace(-500.0, 150.0, 1301)  # the lowest stable state: the first downward crossing
    sign = np.sign(miss(grid))
    at = int(np.flatnonzero((sign[:-1] > 0) & (sign[1:] <= 0))[0])
    h = optimize.brentq(miss, grid[at], grid[at + 1])
    return base + gain * sodium_current(h, q)


def sodium_rows(red: pn.Reduction, mean_g: np.ndarray, q: tuple) -> np.ndarray:
    """The fitted reads under `q`: the TTX-sensitive rest shift, then Fig 1C's three voltages."""
    # The leak rests the cell-attached soma at its recorded rest with the sodium current in.
    rest_m = siz.soma_rest()

    def rested(e_l: float) -> float:
        return steady(red, mean_g, e_l, q)[2] - rest_m

    e_l = optimize.brentq(rested, -400.0, 100.0)
    shift = rest_m - steady(red, mean_g, e_l, (0.0, *q[1:]))[2]
    volts = [steady(red, mean_g, e_l, q, hold_pa=pa, seal=True)[2] + FRAME_MV for pa in HOLDS_PA]
    return np.array([shift, *volts])


def chi2(red: pn.Reduction, mean_g: np.ndarray, q: tuple) -> float:
    try:
        got = sodium_rows(red, mean_g, q)
    except (ValueError, IndexError):  # no stable state, or no leak that rests the cell
        return 1e6
    want = np.array([SHIFT_MV, *holds_mv()])
    return float((((got - want) / np.array([SHIFT_SD, *[HOLD_SD] * len(HOLDS_PA)])) ** 2).sum())


def fit_sodium(red: pn.Reduction, mean_g: np.ndarray, fixed: dict[int, float]) -> tuple:
    """The constants nearest the four rows, `fixed` held: (g, v_half, k) and the chi-square."""
    free = [j for j in range(3) if j not in fixed]

    def full(z: np.ndarray) -> tuple:
        q = list(START)
        for j, v in fixed.items():
            q[j] = v
        for j, v in zip(free, z, strict=True):
            q[j] = v
        return (abs(q[0]), q[1], max(abs(q[2]), K_FLOOR_MV))

    best = min((optimize.minimize(lambda z: chi2(red, mean_g, full(z)),
                                  [START[j] * s if j != 1 else START[j] + 10 * (s - 1)
                                   for j in free], method="Nelder-Mead",
                                  options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 2000})
                for s in (0.5, 1.0, 2.0)), key=lambda r: r.fun)  # fmt: skip
    return full(best.x), float(best.fun)


def print_sodium(red: pn.Reduction, mean_g: np.ndarray) -> list[dict]:
    """The fit, the passive arm beside it, and each constant's profile at chi-square plus one."""
    names = ("g, nS", "v_half, mV", "k, mV")
    q, best = fit_sodium(red, mean_g, {})
    passive = sodium_rows(red, mean_g, (0.0, *START[1:]))
    got = sodium_rows(red, mean_g, q)
    print(f"\npersistent sodium at the SIZ on the DC star, the DM1 PN's mean conductances: fitted "
          f"on the TTX-sensitive shift {SHIFT_MV} +- {SHIFT_SD} mV and Fig 1C's voltages "
          f"{holds_mv().round(1).tolist()} +- {HOLD_SD} mV at {list(HOLDS_PA)} pA")  # fmt: skip
    print(f"    passive: shift {passive[0]:.2f}, voltages "
          + ", ".join(f"{v:.1f}" for v in passive[1:])
          + f", chi2 {chi2(red, mean_g, (0.0, *START[1:])):.1f}")  # fmt: skip
    print("    fitted: " + ", ".join(f"{n} {v:.3g}" for n, v in zip(names, q, strict=True))
          + f"; shift {got[0]:.2f}, voltages " + ", ".join(f"{v:.1f}" for v in got[1:])
          + f", chi2 {best:.2f}")  # fmt: skip
    rows = [{"block": "sodium", "row": "fit", "g_ns": q[0], "v_half_mv": q[1], "k_mv": q[2],
             "chi2": best}]  # fmt: skip
    identified = True
    for j, name in enumerate(names):
        # v_half is a place and not a scale: its profile steps in mV, by the same grid's log
        place = name.startswith("v_half")
        values = q[j] + 10 * np.log2(PROFILE) if place else q[j] * PROFILE
        if name.startswith("k"):  # a fixed slope under the floor would be evaluated at the floor
            values = values[values >= K_FLOOR_MV]
        inside = [v for v in values if fit_sodium(red, mean_g, {j: float(v)})[1] <= best + 1]
        lo, hi = min(inside), max(inside)
        open_ = lo == values.min() or hi == values.max()
        span = (hi - lo) / 10 if place else np.log2(hi / lo)  # in 10 mV steps, or doublings
        ok = not open_ and span < np.log2(IDENTIFIED)
        identified &= ok
        print(f"    {name:12s} inside chi2 + 1 from {lo:.3g} to {hi:.3g}"
              f"{', open at the grid edge' if open_ else ''}: "
              f"{'identified' if ok else 'not identified'}")  # fmt: skip
        rows.append({"block": "sodium", "row": name, "lo": lo, "hi": hi, "open": open_,
                     "identified": ok})  # fmt: skip
    print(
        f"    persistent sodium is {'identified' if identified else 'not identified'}: "
        + ("the held-out rows open" if identified else "it stays out of the generator rows")
    )
    return rows


def main(blocks: list[str]) -> int:
    from learn2fly.core import connectome  # noqa: PLC0415 - the report alone loads the graph

    t0 = time.perf_counter()
    red = pn.reduce(pn.load())
    c = connectome.load()
    probe = siz.probe(c, lif.Params(gain=lif.NETWORK_GAIN), 1, prep=False)
    dm1 = int(np.flatnonzero(probe.types == "DM1_lPN")[0])
    one = siz.cell(probe, dm1, red, DT)
    rows = []
    if "step" in blocks:
        rows += print_step(one.red, one.mean_g)
    if "sodium" in blocks:
        rows += print_sodium(one.red, one.mean_g)
    pd.DataFrame(rows).to_parquet(OUT, index=False)
    print(f"\n{OUT}\n{time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blocks", default="step,sodium")
    sys.exit(main(ap.parse_args().blocks.split(",")))
