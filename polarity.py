"""Optic-lobe response polarity: the signed wiring's prediction per type against Currier 2025."""

# ruff: noqa: T201 - the printed tables are the report

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

import connectome
import lif
import parallel
import reflexes
from lif import Stimulus

DATA = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/currier-2025/"
LOG = DATA + "ME0708_full_log_snap.xls"  # the ROI log: cell id, type per ROI (design, not results)
TARGETS = DATA + "polarity.parquet"
PHOTORECEPTORS = ["R1-R6", "R7d", "R7p", "R7y", "R7_unclear", "R8d", "R8p", "R8y", "R8_unclear",
                  "R7R8_unclear"]  # fmt: skip
FAMILIES = {"T4": ["T4a", "T4b", "T4c", "T4d"]}  # a recorded name that is a MaleCNS family
HOPS = 4  # synapses the polarity is followed over from the photoreceptors
MIN_CELLS = 3  # Currier's main dataset: types sampled this often
# The flicker: Currier's full-field sinusoid, 2 s grey, 10 s at the frequency, 2 s grey, with
# every photoreceptor forced at PEAK_HZ times the luminance in [0, 1]; grey is 0.5. The 4,107
# photoreceptors' own forced spikes over 14 s must stay under gpu.CAP_OUT, so 20 Hz peak.
FREQS_HZ = (0.1, 0.5, 1.0, 2.0)
GREY_MS, STIM_MS = 2000.0, 10000.0
PEAK_HZ = 20.0
BIN_MS = 200.0
SEEDS = 6
PERMUTATIONS = 10_000


def recorded_types() -> pd.Series:
    """Cells per recorded type from the ROI log, the design without the responses."""
    log = pd.read_excel(LOG, header=None, engine="xlrd")
    log = log[log[0] == "o"]
    return log.dropna(subset=[14]).groupby(log[14].astype(str))[1].nunique().sort_index()


def members(c: connectome.Connectome, name: str) -> np.ndarray:
    return c.select(FAMILIES.get(name, [name]))


def signed_matrix(c: connectome.Connectome) -> tuple[sparse.csr_matrix, np.ndarray, pd.Index]:
    """Type-level input fractions signed by the source: M[i, j] is type i's share of type j's
    input synapses times the sign of i's transmitter, over every typed neuron."""
    code, types = pd.factorize(c.neurons.type)
    t = types.size
    pre, post = code[c.pre], code[c.post]
    typed = (pre >= 0) & (post >= 0)
    key, k = pd.factorize(pre[typed].astype(np.int64) * t + post[typed])
    syn = np.bincount(key, np.abs(c.weight[typed]))
    m = sparse.csr_matrix((syn, (k // t, k % t)), shape=(t, t))
    in_syn = np.bincount(code[code >= 0], c.in_synapses[code >= 0], t)
    sign = c.neurons.nt.map(connectome.SIGN).fillna(1).groupby(code).first()
    sign = sign.reindex(range(t)).fillna(1).to_numpy()
    m = sparse.diags(sign) @ m @ sparse.diags(1 / np.maximum(in_syn, 1))
    return m.tocsr(), in_syn, types


def polarity(m: sparse.csr_matrix, types: pd.Index) -> pd.DataFrame:
    """Per type: the signed influence of light summed over 1 to HOPS synapses, and its sign."""
    # Light raises histamine release, so a photoreceptor's polarity is +1 and its histaminergic
    # sign makes its targets negative: L1 and L2 hyperpolarise to light, Mi1 two hops on is ON.
    v = np.isin(types, PHOTORECEPTORS).astype(float)
    total, first = np.zeros(types.size), np.full(types.size, np.nan)
    for hop in range(1, HOPS + 1):
        v = m.T @ v
        total += v
        first[np.isnan(first) & (v != 0)] = hop
    total[np.isin(types, PHOTORECEPTORS)] = 1.0
    out = pd.DataFrame({"influence": total, "hops": first}, index=types)
    for name, group in FAMILIES.items():  # a recorded family reads as the mean of its members
        out.loc[name] = out.loc[group].mean()
    return out


def luminance(freq: float, dt_ms: float = 1.0) -> np.ndarray:
    """Currier's flicker per ms: grey, a sinusoid at `freq` around grey, grey."""
    t = np.arange(0, STIM_MS, dt_ms) / 1000
    stim = 0.5 + 0.5 * np.sin(2 * np.pi * freq * t)
    grey = np.full(int(GREY_MS / dt_ms), 0.5)
    return np.concatenate((grey, stim, grey))


def flicker(
    c: connectome.Connectome, p: lif.Params, names: list[str], seeds: int
) -> pd.DataFrame:
    """Per type and flicker frequency: the mean rate, and the rate's modulation at the frequency
    relative to the luminance, over `seeds` runs with every photoreceptor forced."""
    photoreceptors = c.select(PHOTORECEPTORS)
    duration = 2 * GREY_MS + STIM_MS
    jobs = [
        lif.Job(c, p, duration, [Stimulus(photoreceptors, PEAK_HZ * luminance(f), 0, duration)], s)
        for f in FREQS_HZ
        for s in range(seeds)
    ]
    spikes = parallel.run_many(jobs)
    edges = np.arange(0, duration + BIN_MS, BIN_MS)
    centres = (edges[:-1] + BIN_MS / 2) / 1000
    rows = []
    for (f, s), sp in zip([(f, s) for f in FREQS_HZ for s in range(seeds)], spikes, strict=True):
        if isinstance(sp, OverflowError):
            raise sp
        during = (centres >= GREY_MS / 1000) & (centres < (GREY_MS + STIM_MS) / 1000)
        phase = 2 * np.pi * f * (centres[during] - GREY_MS / 1000)
        for name in names:
            idx = members(c, name)
            counts = np.histogram(sp.t_ms[np.isin(sp.neuron, idx)], edges)[0]
            hz = counts / idx.size / (BIN_MS / 1000)
            mean = hz[during].mean()
            # Modulation: the rate's component in phase with the luminance sinusoid, over the mean.
            in_phase = 2 * (hz[during] * np.sin(phase)).mean()
            rows.append((name, f, s, mean, in_phase / mean if mean else 0.0, hz.max()))
    return pd.DataFrame(rows, columns=["type", "freq", "seed", "mean_hz", "modulation", "peak_hz"])


def targets() -> pd.DataFrame | None:
    return pd.read_parquet(TARGETS) if Path(TARGETS).exists() else None


def agreement(pred: np.ndarray, rec: np.ndarray) -> float:
    """Balanced over recorded ON and OFF: the mean of the two classes' agreement rates."""
    hit = np.sign(pred) == np.sign(rec)
    return float((hit[rec > 0].mean() + hit[rec < 0].mean()) / 2)


def print_prediction(table: pd.DataFrame) -> None:
    print(f"\n  {'type':10s}{'cells':>6s}{'influence':>11s}{'polarity':>9s}{'hops':>5s}")
    for r in table.itertuples():
        pol = "ON" if r.influence > 0 else ("OFF" if r.influence < 0 else "none")
        hops = f"{r.hops:.0f}" if not np.isnan(r.hops) else "-"
        print(f"  {r.Index:10s}{r.cells:6d}{r.influence:11.4f}{pol:>9s}{hops:>5s}")


def print_flicker(fl: pd.DataFrame) -> None:
    g = fl.groupby(["type", "freq"]).agg(
        mean_hz=("mean_hz", "mean"), modulation=("modulation", "mean"), peak_hz=("peak_hz", "max")
    )
    active = g[g.peak_hz > 0]
    lit = active.index.get_level_values(0).nunique()
    print(f"\n  flicker: {fl.type.nunique()} recorded types, {lit} with any spike in any run;")
    print("  per type and Hz, mean rate and in-phase modulation")
    for (name, f), r in active.iterrows():
        print(f"  {name:10s}{f:5.1f} Hz  mean {r.mean_hz:7.3f} Hz  modulation "
              f"{r.modulation:+7.3f}  peak bin {r.peak_hz:7.2f} Hz")  # fmt: skip


def print_score(table: pd.DataFrame, rec: pd.DataFrame) -> None:
    """Agreement of the wiring's polarity with the recorded centre filter's last lobe."""
    r = rec.set_index("type").join(table.drop(columns="cells"), how="inner")
    r = r[(r.cells >= MIN_CELLS) & (r.influence != 0)]
    pred, got = r.influence.to_numpy(), r.blue_last_lobe.to_numpy()
    obs = agreement(pred, got)
    rng = np.random.default_rng(0)
    null = np.array([agreement(rng.permutation(pred), got) for _ in range(PERMUTATIONS)])
    print(f"\n  {'type':10s}{'cells':>6s}{'predicted':>10s}{'recorded z':>11s}{'uv z':>7s}   ")
    for row in r.sort_values("blue_last_lobe").itertuples():
        pol = "ON" if row.influence > 0 else "OFF"
        ok = "ok" if np.sign(row.influence) == np.sign(row.blue_last_lobe) else "MISS"
        print(f"  {row.Index:10s}{row.cells:6d}{pol:>10s}{row.blue_last_lobe:11.2f}"
              f"{row.uv_last_lobe:7.2f}   {ok}")  # fmt: skip
    print(f"\n  {len(r)} types with {MIN_CELLS}+ cells and a wiring polarity: balanced agreement "
          f"{obs:.3f}; label-permutation null mean {null.mean():.3f}, "
          f"p = {(null >= obs).mean():.4f}")  # fmt: skip


def main(seeds: int) -> int:
    c = connectome.load()
    cells = recorded_types()
    m, _, types = signed_matrix(c)
    table = polarity(m, types).join(cells.rename("cells"), how="inner")
    print(f"{len(cells)} recorded types, {len(table)} named in MaleCNS; polarity from "
          f"{len(PHOTORECEPTORS)} photoreceptor types over {HOPS} hops of the signed "
          f"type-level input fractions ({types.size:,} types)")  # fmt: skip
    print_prediction(table)
    fl = flicker(c, reflexes.PARAMS, list(table.index), seeds)
    print_flicker(fl)
    rec = targets()
    if rec is None:
        print(f"\nno targets at {TARGETS}: predictions only")
        return 1
    print_score(table, rec)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    sys.exit(main(ap.parse_args().seeds))
