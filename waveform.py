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
import fit
import lif
import parallel
import reflexes

TARGETS = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/ache-2019/waveform.parquet"
SPEEDS = (10, 20, 40, 80)  # r/v in ms; the encoder was pinned at 40
START_DEG = (
    10.0  # the electrophysiology disc, 10 to 90 degrees (Ache 2019 STAR Methods)
)
T0_MS = 200.0
# Condition -> the loom types driven. Recorded as LPLC2 x Kir, LC4 x Kir and LC11 x Kir.
CONDITIONS = {"lc4": ["LC4"], "lplc2": ["LPLC2"], "intact": encoders.LOOM_TYPES}
# Scored from this long after the disc appears, past the pop-on the encoder lacks, to this long
# after expansion ends, the decay.
WINDOW = (60.0, 150.0)
SMOOTH_MS = 10  # Ache's window on the recordings, applied to the simulated traces, which stand in
SEEDS = (
    24  # simulated trials per trace: the recordings' 5 to 7 flies at 3 to 4 looms each
)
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
        stimuli = dict(
            zip(encoders.LOOM_TYPES, encoders.stimuli(c, lo, p), strict=True)
        )
        duration = float(np.ceil(lo.t_end + WINDOW[1] + 50))
        for name, types in CONDITIONS.items():
            chosen = [stimuli[t] for t in types]
            plan.append((name, r_v, lo, chosen, duration, len(jobs)))
            jobs += [
                lif.Job(c, p, duration, chosen, seed, probe=[gf])
                for seed in range(seeds)
            ]
    spikes = parallel.run_many(jobs)
    out = {}
    for name, r_v, lo, chosen, duration, k in plan:
        ms = np.arange(int(duration))
        drive = encoders.direct_drive_mv(c, p, chosen, gf)[: ms.size]
        sim = np.empty((seeds, ms.size))
        for s in range(seeds):
            if spikes[k + s].censored:
                msg = f"{name} r/v {r_v} seed {s}: a run past a cap"
                raise OverflowError(msg)
            v = spikes[k + s].v[0] - p.v_rest
            sim[s] = np.convolve(v, np.ones(SMOOTH_MS * 10) / (SMOOTH_MS * 10), "same")[
                ::10
            ]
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


def r2(
    t: np.ndarray, mv: np.ndarray, target: pd.DataFrame, r_v: float
) -> tuple[float, float]:
    """Ache's coefficient of determination and the RMS error, model read at the recorded times."""
    lo, hi = window(r_v)
    rec = target[(target.t_ms >= lo) & (target.t_ms <= hi)]
    model = np.interp(rec.t_ms, t, mv)
    res = rec["value"].to_numpy() - model
    total = ((rec["value"] - rec["value"].mean()) ** 2).sum()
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
    peak = {
        key: observe(tr.t, tr.drive, key[1])["peak_mv"] for key, tr in traces.items()
    }
    print("\n  drive peak mV relative to r/v 40: " + "; ".join(
        f"{name} " + ", ".join(f"{peak[name, r_v] / peak[name, 40]:.2f}" for r_v in SPEEDS)
        for name in CONDITIONS
    ))  # fmt: skip


def print_residuals(p: lif.Params) -> None:
    """Per component and speed, the RMS mV the clipped rate's drive misses the component by."""
    print(f"\n  residual mV RMS, what no non-negative rate makes through the GF's membrane at "
          f"tau_m {encoders.GF_TAU_M}, tau_s {p.tau_s:.0f}:")  # fmt: skip
    print(f"  {'component':10s}" + "".join(f"{f'r/v {r_v}':>9s}" for r_v in SPEEDS))
    residual = {r_v: encoders.residual(loom(r_v), p) for r_v in SPEEDS}
    for name in encoders.LOOM_TYPES:
        print(
            f"  {name:10s}" + "".join(f"{residual[r_v][name]:9.3f}" for r_v in SPEEDS)
        )


SCORE = ["condition", "r_v", "observable", "drive", "sim", "sim_sd", "recorded", "sem"]


def score(traces: dict[tuple[str, int], Trace], rec: pd.DataFrame) -> pd.DataFrame:
    """Per trace and observable: the drive, the seed-mean simulation with its SD, the recording."""
    # OBS rows read the digitized mean trace, like for like with the drive; `fig4b_ms` and
    # `fig2e_mv` are the paper's means of per-fly peak times and peaks, the latter with SEM.
    rows = []
    for (name, r_v), tr in traces.items():
        d, (s, sd) = observe(tr.t, tr.drive, r_v), simulated(tr, r_v)
        sel = rec[(rec.condition == name) & (rec.r_v == r_v)]
        line = sel[sel.kind == "trace"]
        got = (
            observe(line.t_ms.to_numpy(), line.value.to_numpy(), r_v)
            if len(line)
            else {}
        )
        rows += [
            (name, r_v, k, d[k], s[k], sd[k], got.get(k, np.nan), np.nan) for k in OBS
        ]
        for kind, label in (("peak_ms", "fig4b_ms"), ("peak_mv", "fig2e_mv")):
            point = sel[sel.kind == kind]
            if len(point):
                rows.append((name, r_v, label, d[kind], s[kind], sd[kind],
                             point["value"].iloc[0], point["sem"].iloc[0]))  # fmt: skip
        if len(line):
            fits = [r2(tr.t, mv, line, r_v) for mv in (tr.drive, tr.sim.mean(0))]
            rows += [
                (name, r_v, k, fits[0][j], fits[1][j], np.nan, np.nan, np.nan)
                for j, k in enumerate(("r2", "rms"))
            ]
    return pd.DataFrame(rows, columns=SCORE)


def ensemble(c: connectome.Connectome, scored: pd.DataFrame) -> pd.DataFrame:
    """The accepted candidates' spread on each observable over its noise, largest first."""
    # The drive alone, no simulation. Noise is the recorded SEM and the seed SD of `scored` in
    # quadrature, so the top observable is the one a recording could tell the candidates apart on.
    gf = encoders.gf(c)
    candidates = fit.accepted("real")
    rows = []
    for name, types in CONDITIONS.items():
        for r_v in SPEEDS:
            lo = loom(r_v)
            obs = pd.DataFrame([
                observe(np.arange(len(v := encoders.direct_drive_mv(c, p, chosen, gf)))
                        - lo.contact, v, r_v)
                for p in candidates
                for chosen in [[s for t, s in zip(encoders.LOOM_TYPES, encoders.stimuli(c, lo, p),
                                                  strict=True) if t in types]]
            ])  # fmt: skip
            for k in OBS:
                at = scored[(scored.condition == name) & (scored.r_v == r_v)
                            & (scored.observable == k)].iloc[0]  # fmt: skip
                noise = np.sqrt(
                    np.nan_to_num(at["sem"]) ** 2 + np.nan_to_num(at.sim_sd) ** 2
                )
                rows.append((name, r_v, k, obs[k].std(), noise, obs[k].std() / noise))
    out = pd.DataFrame(
        rows, columns=["condition", "r_v", "observable", "spread", "noise", "ratio"]
    )
    return out.sort_values("ratio", ascending=False, ignore_index=True)


def print_score(df: pd.DataFrame) -> None:
    """The table, with z the drive's distance from the recording in recorded SEM and seed SD."""
    print(f"\n  {'condition':10s}{'r/v':>4s}{'observable':>12s}{'drive':>9s}{'sim +- SD':>16s}"
          f"{'recorded +- SEM':>18s}{'z':>7s}")  # fmt: skip
    for r in df.itertuples():
        spread = np.sqrt(np.nan_to_num(r.sem) ** 2 + np.nan_to_num(r.sim_sd) ** 2)
        z = (
            (r.drive - r.recorded) / spread
            if spread and not np.isnan(r.recorded)
            else np.nan
        )
        sd = (
            f"{r.sim:8.2f} +- {r.sim_sd:5.2f}"
            if not np.isnan(r.sim_sd)
            else f"{r.sim:16.2f}"
        )
        rec = (
            f"{r.recorded:9.2f} +- {r.sem:5.2f}"
            if not np.isnan(r.sem)
            else f"{r.recorded:17.2f}"
        )
        print(f"  {r.condition:10s}{r.r_v:4d}{r.observable:>12s}{r.drive:9.2f}{sd:>16s}"
              f"{rec:>18s}{z:7.1f}")  # fmt: skip


def main(seeds: int, *, spread: bool) -> int:
    c = connectome.load()
    p = reflexes.PARAMS
    print(f"PARAMS: {p}\ndisc {START_DEG:.0f} to 90 degrees at r/v {SPEEDS} ms, {seeds} seeds, "
          f"scored {WINDOW[0]:.0f} ms after the disc to {WINDOW[1]:.0f} ms after expansion "
          f"ends")  # fmt: skip
    print_residuals(p)
    traces = predict(c, p, seeds)
    print_predictions(traces)
    rec = targets()
    if rec is None:
        print(f"\nno targets at {TARGETS}: predictions only")
        return 1
    scored = score(traces, rec)
    print_score(scored)
    if spread:
        ranked = ensemble(c, scored)
        print(f"\n  spread of the {len(fit.accepted('real'))} accepted candidates over the noise, "
              f"drive only\n  {'condition':10s}{'r/v':>4s}{'observable':>12s}{'spread':>9s}"
              f"{'noise':>9s}{'ratio':>7s}")  # fmt: skip
        for r in ranked.head(12).itertuples():
            print(f"  {r.condition:10s}{r.r_v:4d}{r.observable:>12s}{r.spread:9.2f}"
                  f"{r.noise:9.2f}{r.ratio:7.2f}")  # fmt: skip
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument(
        "--ensemble", action="store_true", help="rank the accepted candidates' spread"
    )
    a = ap.parse_args()
    sys.exit(main(a.seeds, spread=a.ensemble))
