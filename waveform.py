"""The GF waveform benchmark: PARAMS under Ache 2019's looms against the recorded time course."""

# ruff: noqa: T201 - the printed table is the report

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

import connectome
import encoders
import lif
import parallel
import reflexes

TARGETS = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/ache-2019/waveform.parquet"
SPEEDS = (10, 20, 40, 80)  # r/v in ms; the encoder was pinned at 40
START_DEG = 10.0  # the electrophysiology disc, 10 to 90 degrees (Ache 2019 STAR Methods)
T0_MS = 200.0
# Condition -> the loom types driven. Recorded as LPLC2 x Kir, LC4 x Kir and LC11 x Kir.
CONDITIONS = {"lc4": ["LC4"], "lplc2": ["LPLC2"], "intact": encoders.LOOM_TYPES}
# Scored from this long after the disc appears, past the pop-on the encoder lacks, to this long
# after expansion ends, the decay.
WINDOW = (60.0, 150.0)
SMOOTH_MS = 10  # Ache's window on the recordings, applied to the simulated traces, which stand in
SEEDS = 24  # simulated trials per trace: the recordings' 5 to 7 flies at 3 to 4 looms each
BOOT = 200  # resamples over seeds behind each simulated observable's error bar


class Trace(NamedTuple):
    """One condition at one speed: ms to contact, the drive in mV, the simulations per seed."""

    t: np.ndarray
    drive: np.ndarray
    sim: np.ndarray  # (seeds, t.size), mV above rest, smoothed by SMOOTH_MS


def loom(r_v: float) -> encoders.Loom:
    return encoders.Loom(r_v_ms=r_v, start_deg=START_DEG, t0_ms=T0_MS)


def window(r_v: float) -> tuple[float, float]:
    """The scored interval in ms to contact."""
    lo = loom(r_v)
    return lo.t0_ms - lo.contact + WINDOW[0], lo.t_end - lo.contact + WINDOW[1]


def predict(
    c: connectome.Connectome, p: lif.Params, seeds: int = SEEDS
) -> dict[tuple[str, int], Trace]:
    """Every condition at every speed: the direct drive and `seeds` simulated GF traces."""
    gf = encoders.gf(c)
    plan, jobs = [], []
    for r_v in SPEEDS:
        lo = loom(r_v)
        stimuli = dict(zip(encoders.LOOM_TYPES, encoders.stimuli(c, lo), strict=True))
        duration = float(np.ceil(lo.t_end + WINDOW[1] + 50))
        for name, types in CONDITIONS.items():
            chosen = [stimuli[t] for t in types]
            plan.append((name, r_v, lo, chosen, duration, len(jobs)))
            jobs += [lif.Job(c, p, duration, chosen, seed) for seed in range(seeds)]
    spikes = parallel.run_many(jobs)
    out = {}
    for name, r_v, lo, chosen, duration, k in plan:
        ms = np.arange(int(duration))
        drive = encoders.direct_drive_mv(c, p, chosen, gf)[: ms.size]
        sim = np.empty((seeds, ms.size))
        for s in range(seeds):
            if isinstance(spikes[k + s], OverflowError):
                raise spikes[k + s]
            v = lif.membrane(c, p, spikes[k + s], gf, p.steps(duration)) - p.v_rest
            sim[s] = np.convolve(v, np.ones(SMOOTH_MS * 10) / (SMOOTH_MS * 10), "same")[::10]
        out[name, r_v] = Trace(ms - lo.contact, drive, sim)
    return out


def observe(t: np.ndarray, mv: np.ndarray, r_v: float) -> dict[str, float]:
    """Peak time in ms to contact, peak mV, and the half-maximum rise and decay times around it."""
    lo, hi = window(r_v)
    inside = (t >= lo) & (t <= hi)
    ti, vi = t[inside], mv[inside]
    k = int(np.argmax(vi))
    half = vi[k] / 2
    before, after = np.flatnonzero(vi[:k] < half), np.flatnonzero(vi[k:] < half)
    return {
        "peak_ms": float(ti[k]),
        "peak_mv": float(vi[k]),
        "rise_ms": float(ti[k] - ti[before[-1]]) if before.size else np.nan,
        "decay_ms": float(ti[k + after[0]] - ti[k]) if after.size else np.nan,
    }


def r2(t: np.ndarray, mv: np.ndarray, target: pd.DataFrame, r_v: float) -> tuple[float, float]:
    """Ache's coefficient of determination and the RMS error, model read at the recorded times."""
    lo, hi = window(r_v)
    rec = target[(target.t_ms >= lo) & (target.t_ms <= hi)]
    model = np.interp(rec.t_ms, t, mv)
    res = rec.mv.to_numpy() - model
    total = ((rec.mv - rec.mv.mean()) ** 2).sum()
    return 1 - (res**2).sum() / total, float(np.sqrt((res**2).mean()))


def targets() -> pd.DataFrame | None:
    """The digitized recordings, or None before `build_waveform.py` has run."""
    return pd.read_parquet(TARGETS) if Path(TARGETS).exists() else None


OBS = list(observe(np.arange(3.0), np.ones(3), 40))


def simulated(tr: Trace, r_v: float) -> tuple[dict[str, float], dict[str, float]]:
    """Observables of the seed-mean trace, and their SD over BOOT resamples of the seeds."""
    rng = np.random.default_rng(0)
    n = tr.sim.shape[0]
    boot = pd.DataFrame(
        [observe(tr.t, tr.sim[rng.integers(0, n, n)].mean(0), r_v) for _ in range(BOOT)]
    )
    return observe(tr.t, tr.sim.mean(0), r_v), boot.std().to_dict()


def print_predictions(traces: dict[tuple[str, int], Trace]) -> None:
    """Per trace: the drive's observables and the seed-mean simulation's with its error bar."""
    print(f"\n  {'condition':10s}{'r/v':>5s}" + "".join(f"{k:>25s}" for k in OBS)
          + f"{'trial SD of peak mV':>22s}")  # fmt: skip
    print(f"  {'':15s}" + "".join(f"{'drive | sim mean +- SD':>25s}" for _ in OBS))
    for (name, r_v), tr in traces.items():
        d = observe(tr.t, tr.drive, r_v)
        s, sd = simulated(tr, r_v)
        cells = "".join(f"{d[k]:9.1f} |{s[k]:7.1f} +-{sd[k]:6.1f}" for k in OBS)
        trial = np.std([observe(tr.t, row, r_v)["peak_mv"] for row in tr.sim])
        print(f"  {name:10s}{r_v:5d}{cells}{trial:22.2f}")
    peak = {key: observe(tr.t, tr.drive, key[1])["peak_mv"] for key, tr in traces.items()}
    print("\n  drive peak mV relative to r/v 40: " + "; ".join(
        f"{name} " + ", ".join(f"{peak[name, r_v] / peak[name, 40]:.2f}" for r_v in SPEEDS)
        for name in CONDITIONS
    ))  # fmt: skip


def main(seeds: int) -> int:
    c = connectome.load()
    p = reflexes.PARAMS
    print(f"PARAMS: {p}\ndisc {START_DEG:.0f} to 90 degrees at r/v {SPEEDS} ms, {seeds} seeds, "
          f"scored {WINDOW[0]:.0f} ms after the disc to {WINDOW[1]:.0f} ms after expansion "
          f"ends")  # fmt: skip
    traces = predict(c, p, seeds)
    print_predictions(traces)
    rec = targets()
    if rec is None:
        print(f"\nno targets at {TARGETS}: predictions only")
        return 1
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    sys.exit(main(ap.parse_args().seeds))
