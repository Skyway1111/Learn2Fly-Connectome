"""Huang 2024 Fig 1: author-detected native spikes, repeated trials within individual flies."""

# ruff: noqa: T201 - source measurements are the build report
from __future__ import annotations

import hashlib
import re
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat

from learn2fly import DATA

SOURCE = Path(DATA) / "papers/huang-2024/Figure1.zip"
OUT = Path(DATA) / "huang-2024"
MD5 = "63b517a2516f65722029cbb6ba3e7fd7"
# MaleCNS instance names; PPL106's alpha3 identity is in build_mb_synapses.COMPARTMENT_DANS.
TYPES = {"PPL1-v1": "PPL101", "PPL1-v2": "PPL103", "PPL1-a`3": "PPL104",
         "PPL1-a2": "PPL105", "PPL1-a3": "PPL106", "MBON-v1": "MBON11",
         "MBON-v2": "MBON12", "MBON-a`2": "MBON13", "MBON-a3": "MBON14",
         "MBON-a`3m": "MBON17", "MBON-a2sc": "MBON18"}
SECONDS = 5.


def spike_statistics(times_ms, seconds=SECONDS):
    """Within-trial counts and variability, defaulting to the source's five-second window."""
    rows = {"count": len(times_ms), "bursts": int(np.count_nonzero(np.diff(times_ms) < 20)),
            "first_second": int(np.count_nonzero(times_ms < 1000)),
            "last_second": int(np.count_nonzero(times_ms >= (seconds-1)*1000))}
    for width in (20, 100, 500, 1000):
        counts = np.bincount((times_ms/width).astype(int), minlength=int(seconds*1000/width))
        rows[f"fano_{width}ms"] = counts.var(ddof=1)/counts.mean() if counts.sum() else np.nan
    return rows


def by_fly(trials):
    grouped = trials.groupby(["type", "fly"])
    got = grouped.agg(count=("count", "sum"), seconds=("seconds", "sum"),
                      bursts=("bursts", "sum"), trials=("count", "size"))
    got["rate_hz"] = got["count"] / got.seconds
    got["fano"] = grouped["count"].var(ddof=1) / grouped["count"].mean()
    got["burst"] = got.bursts / got["count"]
    return got.reset_index()


def build():
    with SOURCE.open("rb") as stream:
        assert hashlib.file_digest(stream, "md5").hexdigest() == MD5, "source archive changed"
    rows = []
    with ZipFile(SOURCE) as archive:
        for name in sorted(archive.namelist()):
            if not name.startswith("Figure1/") or not name.endswith(".mat"):
                continue
            cell = name.split("/")[1]
            fly, trial = map(int, re.search(r"_Fly(\d+)_Trial(\d+)\.mat$", name).groups())
            m = loadmat(BytesIO(archive.read(name)), simplify_cells=True)
            trace = m["HighpassedTrace"]
            indices = np.atleast_1d(m["DetectedSpikes"]).astype(int) - 1
            assert m["imagingRate"] == 1000 and len(trace) == 5000
            assert np.all((indices > 0) & (indices < len(trace)-1))
            assert np.all((trace[indices] >= trace[indices-1]) &
                          (trace[indices] >= trace[indices+1])), "MATLAB spike index mismatch"
            rows.append({"type": TYPES[cell], "source_type": cell, "fly": fly, "trial": trial,
                         "seconds": SECONDS, **spike_statistics(indices)})
    trials = pd.DataFrame(rows)
    assert len(trials) == 1520 and not trials.duplicated(["type", "fly", "trial"]).any()
    flies = by_fly(trials)
    assert flies.groupby("type").size().eq(20).all()
    rows, rng = [], np.random.default_rng(7)
    for name, cells in flies.groupby("type"):
        row = {"type": name, "flies": len(cells), "window_s": SECONDS}
        for measure in ("rate_hz", "fano", "burst"):
            values = cells[measure].to_numpy()
            lo, hi = np.quantile(rng.choice(values, (10000, len(values))).mean(axis=1), [.025, .975])
            row.update({measure: values.mean(), f"{measure}_lo": lo, f"{measure}_hi": hi})
        rows.append(row)
    summary = pd.DataFrame(rows)
    measures = [f"fano_{width}ms" for width in (20, 100, 500, 1000)]
    variability = trials.groupby(["type", "fly"])[measures + ["first_second", "last_second"]].mean()
    per_fly = flies.set_index(["type", "fly"])
    variability["relative_change"] = (variability.last_second-variability.first_second)/per_fly.rate_hz
    variability["poisson_burst"] = 1-np.exp(-.020*per_fly.rate_hz)
    variability["burst_excess"] = per_fly.burst-variability.poisson_burst
    OUT.mkdir(exist_ok=True)
    for name, table in (("trials", trials), ("flies", flies), ("baseline", summary),
                         ("variability", variability.reset_index())):
        table.to_parquet(OUT / f"{name}.parquet", index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("Within-trial variability, equal weight per fly:")
    print(variability.groupby("type").mean().to_string(float_format=lambda x: f"{x:.6f}"))
    return summary


if __name__ == "__main__":
    build()
