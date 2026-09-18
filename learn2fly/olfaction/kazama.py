"""The PN at rest in Kazama and Wilson 2008's preparation: model and recording read alike."""

# ruff: noqa: T201 - the printed table is the report

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from learn2fly import DATA
from learn2fly.core import connectome, lif, model_identity, parallel
from learn2fly.olfaction import operating

D = f"{DATA}/"
TARGETS = operating.KAZAMA_TARGETS  # build_kazama.py's rows
# The preparation's own ORN rates (Kazama and Wilson 2008, "unpublished observations"); every
# other ORN sits at the class mean, no other paper's per-type read (to-do.md 2).
PREP = {"ORN_DM4": 4.0, "ORN_VM2": 7.0}
HOLD_MV = operating.EPSC_HOLD_MV  # Kazama's voltage-clamp command
# Kazama's detection rule at the figure's pitch: binomial smoothing (their five passes at 10 kHz
# blur 0.16 ms, one pass at 1 ms matches), a derivative threshold, the mEPSC as the floor.
SAMPLE_MS = 1.0  # the recording's read: Fig 2C's pixel pitch, the model resampled onto it
SMOOTH = 1  # binomial passes
SLOPE_PA_MS = 1.0  # an event: a falling run of the smoothed current steeper than this somewhere
MEPSC_PA = 1.71  # Fig S3, direct ORNs intact, n 18: the smallest event they count
FLOOR_PA = MEPSC_PA
GLOMERULI = ("DM6", "VM2", "DL5", "DM4")  # Fig 4A, 4B and S2's order
GLOMERULUS = "DM4"  # Fig 2C's cell
REST_MS = 3000.0
SEEDS = 3
# Gouwens and Wilson 2009's two reads of the tonic depolarisation: the rest with ORN input
# above the rest without, -57.8 over -65 corrected, and the resting current -15 pA on 598 MOhm.
TONIC_MV = (65.0 - 57.8, 15e-3 * 598.0)
NAGEL_HALF_WIDTH_MS = 50.0  # Nagel 2015's reading of Fig 2A, printed beside the trace's own


def preparation(c: connectome.Connectome) -> connectome.Connectome:
    """`c` with the ORNs at PREP's rates or the class mean, its own reference for the leak."""
    hz = np.where(lif.family(c, operating.ORN), lif.SPONTANEOUS[operating.ORN], np.nan)
    for name, rate in PREP.items():
        hz[c.select([name])] = rate
    return replace(c, neurons=c.neurons.assign(spontaneous_hz=hz), reference=None)


def smooth(x: np.ndarray, passes: int = SMOOTH) -> np.ndarray:
    """Igor's binomial smooth: `passes` of the [1, 2, 1] / 4 kernel, the ends held."""
    for _ in range(passes):
        padded = np.concatenate(([x[0]], x, [x[-1]]))
        x = 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]
    return x


def detect(current_pa: np.ndarray, sample_ms: float = SAMPLE_MS) -> tuple[np.ndarray, np.ndarray]:
    """Onset samples and amplitudes (pA, positive) of inward events on a current, Kazama's rule."""
    # An event is a falling run steeper than SLOPE_PA_MS somewhere, its amplitude the run's
    # trough below the sample before it: an event riding another's tail is read from that tail.
    i = smooth(np.asarray(current_pa, float))
    d = np.diff(i) / sample_ms
    falling = d < 0
    starts = np.flatnonzero(falling & ~np.concatenate(([False], falling[:-1])))
    ends = np.flatnonzero(falling & ~np.concatenate((falling[1:], [False])))
    onsets, amplitudes = [], []
    for a, b in zip(starts, ends, strict=True):
        amplitude = i[a] - i[b + 1]
        if d[a : b + 1].min() < -SLOPE_PA_MS and amplitude >= FLOOR_PA:
            onsets.append(a)
            amplitudes.append(amplitude)
    return np.array(onsets, int), np.array(amplitudes, float)


def resample(x: np.ndarray, dt_ms: float, sample_ms: float = SAMPLE_MS) -> np.ndarray:
    """Bin means of a dt_ms trace at sample_ms, the observation the recording makes."""
    per = round(sample_ms / dt_ms)
    return x[: x.size // per * per].reshape(-1, per).mean(1)


def unitary(c: connectome.Connectome, p: lif.Params, glomerulus: str) -> dict[str, float]:
    """The rested unitary EPSC and EPSP in one glomerulus's PN from the closed form."""
    g, v, rest = operating.unitary_waveform(c, p, glomerulus)
    current = -lif.clamp_current(np.stack((g, 0 * g, 0 * g, 0 * g)), HOLD_MV)
    epsp = v - rest
    above = epsp > epsp.max() / 2
    return {
        "epsc_pa": float(current.max()), "charge_pa_ms": float(current.sum() * p.dt),
        "epsp_mv": float(epsp.max()), "half_width_ms": float(above.sum() * p.dt),
    }  # fmt: skip


def arrivals(c: connectome.Connectome, pn: int) -> tuple[float, float, int, int]:
    """Anatomical ORN events/s into `pn`: from its cognate ORNs and from every ORN, with counts."""
    hz = lif.spontaneous(c)
    pres = np.unique(c.pre[(c.post == pn) & (c.weight > 0)])
    orn = pres[lif.family(c, operating.ORN)[pres]]
    own = orn[c.neurons.type.to_numpy()[orn] == "ORN_" + c.neurons.type[pn].split("_")[0]]
    return float(hz[own].sum()), float(hz[orn].sum()), own.size, orn.size


def resting(c: connectome.Connectome, p: lif.Params, seeds: int = SEEDS) -> dict[str, object]:
    """The lobe under the preparation: the probed PNs' events, voltages and rates, per seed."""
    prep = preparation(c)
    sub, _, share = operating.antennal_lobe(prep)
    model_identity.print_identity(sub, p)
    probes = {g: sub.select([f"{g}_adPN"]) for g in GLOMERULI} | {"DM1": sub.select(["DM1_lPN"])}
    probe = np.concatenate(list(probes.values()))
    jobs = [lif.Job(sub, p, REST_MS, [], seed, probe) for seed in range(seeds)]
    got = parallel.run_many(jobs)
    pn = lif.family(sub, operating.EPN)
    ln = (sub.neurons["class"] == "ALLN").to_numpy()
    seconds = REST_MS / 1000
    per_cell, per_seed = [], []
    for seed, s in enumerate(got):
        per = np.bincount(s.neuron[(s.t_ms >= 0) & (s.t_ms < REST_MS)], minlength=sub.n) / seconds
        per_seed.append({"seed": seed, "pn_median": float(np.median(per[pn])),
                         "ln_hz": float(per[ln].mean()), "censored": s.censored})  # fmt: skip
        for q, cell in enumerate(probe):
            onsets, amplitudes = detect(resample(lif.clamp_current(s.g[q], HOLD_MV), p.dt))
            per_cell.append({
                "seed": seed, "cell": int(cell), "type": sub.neurons.type[cell],
                "events_hz": onsets.size / seconds, "amplitude_pa": amplitudes.mean(),
                "amplitude_sd": amplitudes.std(), "amplitudes": amplitudes,
                "v_mean": s.v[q].mean(), "v_sd": s.v[q].std(), "hz": per[cell],
            })  # fmt: skip
    leak, _, _, _ = lif.operating_point(sub, p)
    dv, r = lif.depolarisation(sub, p), lif.resistance(sub)
    return {
        "cells": pd.DataFrame(per_cell), "seeds": pd.DataFrame(per_seed), "prep": prep,
        "share": share,
        "leak": {g: float(np.median(leak[idx])) for g, idx in probes.items()},
        "tonic": {g: float(np.median(dv[idx])) for g, idx in probes.items()},
        "mohm": {g: float(np.median(r[idx]) * 1000) for g, idx in probes.items()},
        "arrivals": {g: arrivals(sub, int(idx[0])) for g, idx in probes.items()},
    }  # fmt: skip


def inside(value: float, lo: float, hi: float) -> str:
    return "inside" if lo <= value <= hi else "outside"


def bar(rec: pd.Series) -> tuple[float, float]:
    """A recorded row's two-SEM interval."""
    return rec["value"] - 2 * rec["sem"], rec["value"] + 2 * rec["sem"]


def print_table(c: connectome.Connectome, p: lif.Params, seeds: int) -> None:
    """One row per constraint: the recording, the model, the verdict."""
    obs = operating.scalar_rows(pd.read_parquet(TARGETS)).set_index(["observable", "glomerulus"])
    read = lambda name, g="": obs.loc[(name, g)]  # noqa: E731 - the recording's row
    got = resting(c, p, seeds)
    cells, runs, prep = got["cells"], got["seeds"], got["prep"]
    dm4 = cells[cells.type == f"{GLOMERULUS}_adPN"]
    closed = {g: unitary(prep, p, g) for g in GLOMERULI}
    print(f"\nthe lobe under Kazama and Wilson's preparation: ORNs {PREP} Hz, the rest at the "
          f"class mean {lif.SPONTANEOUS[operating.ORN]}; {seeds} seeds x {REST_MS / 1000:.0f} s; "
          f"the boundary supplies {got['share']:.1%} of the lobe's input synapses; censored "
          f"{runs.censored.any()}")  # fmt: skip
    print(
        f"  detection: {SMOOTH} binomial passes at {SAMPLE_MS} ms, onset under "
        f"-{SLOPE_PA_MS} pA/ms, floor {FLOOR_PA} pA, on the clamp current at {HOLD_MV:g} mV"
    )
    print(f"\n  {'constraint':42s}{'recording':>36s}{'model':>30s}  verdict")
    row = lambda name, rec, mod, verdict: print(  # noqa: E731 - one line per row
        f"  {name:42s}{rec:>36s}{mod:>30s}  {verdict}")  # fmt: skip

    own, every, n_own, n_all = got["arrivals"][GLOMERULUS]
    row(
        f"ORN arrivals into a {GLOMERULUS} PN, events/s",
        "not counted",
        f"{own:.0f} cognate ({n_own} axons), {every:.0f} all ({n_all})",
        "the inclusion rule: every ORN with a positive contact, the detector decides",
    )
    rate, events = read("event rate", GLOMERULUS), dm4.events_hz
    lo, hi = bar(rate)
    per_cell = dm4.groupby("cell").events_hz.mean()
    row(
        "detected event rate, events/s",
        f"{rate['value']:.0f} (Fig 2C, {rate['n']:.0f} events)",
        f"{events.mean():.0f} (cells " + ", ".join(f"{v:.0f}" for v in per_cell) + ")",
        f"{inside(events.mean(), lo, hi)} the trace's Poisson interval {lo:.0f} to {hi:.0f}",
    )
    amp, text = read("event amplitude", GLOMERULUS), read("spontaneous EPSC")
    pooled = np.concatenate(dm4.amplitudes.tolist())
    lo, hi = bar(text)
    row(
        "detected event amplitude, pA, mean +- sd",
        f"{amp['value']:.1f} +- {amp['sem']:.1f} (Fig 2C); {text['value']} +- {text['sem']} n 3",
        f"{pooled.mean():.1f} +- {pooled.std():.1f} (n {pooled.size})",
        f"{inside(pooled.mean(), lo, hi)} the text's {lo:.1f} to {hi:.1f}",
    )
    unitaries = (("uEPSC", "epsc_pa", "pA", "4A"), ("uEPSP", "epsp_mv", "mV", "4B"))
    for name, key, unit, figure in unitaries:
        for g in GLOMERULI:
            rec, got_g = read(name, g), closed[g][key]
            row(
                f"rested {name}, {unit}, {g}",
                f"{rec['value']:.2f} +- {rec['sem']:.2f} (Fig {figure}, n {rec['n']:.0f})",
                f"{got_g:.2f}",
                f"{inside(got_g, *bar(rec))} 2 SEM",
            )
    for g in GLOMERULI:
        rec = read("input resistance", g)
        row(
            f"somatic input resistance, MOhm, {g}",
            f"{rec['value']:.0f} +- {rec['sem']:.0f} (Fig S2, n {rec['n']:.0f})",
            f"{got['mohm'][g]:.0f} (the rule)",
            f"{inside(got['mohm'][g], *bar(rec))} 2 SEM",
        )
    charge = read("uEPSC charge", "VM2")
    row(
        "uEPSC charge, pA ms, VM2",
        f"{charge['value']:.0f} (Fig 2A)",
        f"{closed['VM2']['charge_pa_ms']:.0f}",
        f"{closed['VM2']['charge_pa_ms'] / charge['value']:.2f} of the trace's",
    )
    width = read("uEPSP half-width", "VM2")
    row(
        "uEPSP half-width, ms, VM2",
        f"{width['value']:.0f} (Fig 2A; Nagel: about {NAGEL_HALF_WIDTH_MS:.0f})",
        f"{closed['VM2']['half_width_ms']:.0f}",
        f"{closed['VM2']['half_width_ms'] / width['value']:.2f} of the trace's",
    )
    for g in ("DM1", GLOMERULUS):
        row(
            f"tonic depolarisation, mV, {g}",
            f"{TONIC_MV[0]:.1f} to {TONIC_MV[1]:.1f} (Gouwens, DM1)",
            f"{got['tonic'][g]:.1f}",
            inside(got["tonic"][g], *TONIC_MV),
        )
    rest, spread = operating.NO_INPUT_REST_MV, operating.NO_INPUT_SPREAD_MV
    row(
        "leak, mV, DM1 (development check 1)",
        f"{rest - spread:.0f} to {rest + spread:.0f} (Gouwens, no input)",
        f"{got['leak']['DM1']:.1f}",
        inside(got["leak"]["DM1"], rest - spread, rest + spread),
    )
    sd = read("voltage SD")
    row(
        "voltage SD at rest, mV",
        f"{sd['value']:.1f} (Gouwens Fig 7A, whole-cell)",
        f"{dm4.v_sd.mean():.2f} at {dm4.v_mean.mean():.1f} mV",
        "read beside the recording's",
    )
    lo, hi = operating.REST_HZ["ALPN"]
    turner = f"Turner {operating.TURNER_HZ[0]} +- {operating.TURNER_HZ[1]}"
    row(
        f"PN rate, Hz, {GLOMERULUS} and the lobe's median",
        f"{lo:.0f} to {hi:.0f}; {turner}",
        f"{dm4.hz.mean():.2f}; median {runs.pn_median.mean():.2f}",
        f"{inside(runs.pn_median.mean(), lo, hi)} (development check 2)",
    )
    lo, hi = operating.REST_HZ["ALLN"]
    row(
        "LN rate, Hz, the lobe's mean",
        f"{lo} to {hi}",
        f"{runs.ln_hz.mean():.2f}",
        f"{inside(runs.ln_hz.mean(), lo, hi)} (development check 3)",
    )
    print("\n  per probed cell, seed mean: events/s, amplitude, v mean and sd, Hz")
    columns = ["events_hz", "amplitude_pa", "v_mean", "v_sd", "hz"]
    per = cells.groupby(["type", "cell"], sort=False)[columns].mean()
    print("  " + per.round(2).to_string().replace("\n", "\n  "))


def main(seeds: int) -> int:
    t0 = time.perf_counter()
    c = connectome.load()
    p = lif.Params(gain=lif.NETWORK_GAIN)
    model_identity.print_identity(c, p)
    print_table(c, p, seeds)
    print(f"\n{time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    sys.exit(main(ap.parse_args().seeds))
