"""The Kenyon-cell benchmark: Inada 2017's calibration figures at PARAMS, then the withheld ones."""

# ruff: noqa: T201 - the printed tables are the report

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import connectome
import lif
import parallel
import propagation
import reflexes
from lif import Stimulus

TARGETS = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/inada-2017/kenyon.parquet"
CLASSES = {
    "a/b": ["KCab-c", "KCab-m", "KCab-p", "KCab-s"],
    "a'/b'": ["KCa'b'-ap1", "KCa'b'-ap2", "KCa'b'-m"],
    "g": ["KCg-d", "KCg-m", "KCg-s1", "KCg-s2", "KCg-s3", "KCg-s4"],
}
MZ19 = [
    "DA1_lPN",
    "DA1_vPN",
    "DC3_adPN",
    "VA1d_adPN",
    "VA1d_vPN",
]  # Fig 3's 13 PNs, one side
SIDE = "R"
# Fig 1's single-glomerulus stimulation: one glomerulus's PNs at the Fig S1E rates for the
# laser's dwell; two glomeruli for the summation of Fig 1G.
GLOMERULI = ["DM6_adPN", "VM2_adPN", "DL5_adPN", "VA2_adPN"]
PN_HZ = (50.0, 100.0, 150.0)
LIGHT_MS = 300.0
MZ19_HZ = 200.0  # Fig S3A, the strongest light
MZ19_MS = 500.0
HELD = (-30.0, -20.0)  # Fig 2B holding potentials the rate is read at
SPIKES = (3, 6, 9, 12, 15)  # Fig 4C's linear range of forced KC spikes over STEP_MS
STEP_MS = 500.0
OFFSET_MS = 500.0  # the offset is read this long after the step or the light
APL_HZ = (
    50.0,
    100.0,
    200.0,
    400.0,
)  # Fig 5D, APL driven at rising intensities for STEP_MS
PROBES = 20  # KCs per class probed per condition
T0 = 200.0
PTX = {
    "gaba": propagation.GABA_B_SHARE
}  # Fig 5C's picrotoxin; plus CGP is every GABA weight


def kcs(c: connectome.Connectome) -> dict[str, np.ndarray]:
    return {name: c.select(types) for name, types in CLASSES.items()}


def inputs_from(c: connectome.Connectome, src: np.ndarray) -> np.ndarray:
    """Synapses from `src` onto every neuron."""
    onto = np.zeros(c.n)
    for i in src:
        e = slice(c.ptr[i], c.ptr[i + 1])
        np.add.at(onto, c.post[e], np.abs(c.weight[e]))
    return onto


def sample(idx: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (
        np.sort(rng.choice(idx, min(k, idx.size), replace=False)) if idx.size else idx
    )


def side(c: connectome.Connectome, types: list[str]) -> np.ndarray:
    idx = c.select(types)
    return idx[(c.neurons.somaSide.to_numpy()[idx] == SIDE)]


def rate_held(p: lif.Params, v_held: float, v_th: float, tau_m: float) -> float:
    """A LIF's rate in Hz held at `v_held` by current: the time from reset to threshold."""
    if v_held <= v_th:
        return 0.0
    return 1000.0 / (
        p.refractory + tau_m * np.log((v_held - p.v_reset) / (v_held - v_th))
    )


def calibration_table(c: connectome.Connectome, p: lif.Params) -> pd.DataFrame:
    """Fig 2A to 2C from the pinned reads: R_i under the rule, the rate at HELD, the threshold."""
    rules = lif.rules(c, p)
    rows = []
    for name, idx in kcs(c).items():
        v_th, tau_m = (
            float(np.median(rules["v_th"][idx])),
            float(np.median(p.dt / rules["dt_tau"][idx])),
        )
        rows.append((name, "r_in_gohm", float(np.median(rules["r"][idx]))))
        rows.append((name, "v_th_mv", v_th))
        for held in HELD:
            rows.append(
                (name, f"rate_hz_at_{held:.0f}", rate_held(p, held, v_th, tau_m))
            )
    return pd.DataFrame(rows, columns=["kc_class", "observable", "predicted"])


def depolarisation(s: lif.Spikes, t0: float, t1: float, rest: float) -> np.ndarray:
    """Per probe, the mean voltage above rest over [t0, t1) ms."""
    a, b = round(t0 / 0.1), round(t1 / 0.1)
    return s.v[:, a:b].mean(1) - rest


def responses(
    c: connectome.Connectome, p: lif.Params, seed: int
) -> dict[str, pd.DataFrame]:
    """Every run the benchmark reads, in one batch; the tables per observable."""
    classes = kcs(c)
    duration = T0 + STEP_MS + OFFSET_MS + 200
    jobs, plan = [], []

    def job(
        graph: connectome.Connectome, stimuli: list, probe: np.ndarray, key: tuple
    ) -> None:
        jobs.append(lif.Job(graph, p, duration, stimuli, seed, probe))
        plan.append(key)

    # Fig 1: one glomerulus's PNs, and two at once, probing KCs that receive both.
    glom = {g: side(c, [g]) for g in GLOMERULI}
    onto = {g: inputs_from(c, idx) for g, idx in glom.items()}
    for g in GLOMERULI:
        probe = np.concatenate([
            sample(idx[onto[g][idx] > 0], PROBES, seed) for idx in classes.values()
        ])  # fmt: skip
        for hz in PN_HZ:
            job(c, [Stimulus(glom[g], hz, T0, T0 + LIGHT_MS)], probe, ("single", g, hz))
    a, b = GLOMERULI[:2]
    both = np.concatenate([
        sample(idx[(onto[a][idx] > 0) & (onto[b][idx] > 0)], PROBES, seed) for idx in classes.values()
    ])  # fmt: skip
    for key, src in (
        ("A", glom[a]),
        ("B", glom[b]),
        ("AB", np.concatenate([glom[a], glom[b]])),
    ):
        job(c, [Stimulus(src, PN_HZ[1], T0, T0 + LIGHT_MS)], both, ("sum", key))
    # Fig 3: the Mz19 PNs at 200 Hz, connected and unconnected KCs.
    mz = side(c, MZ19)
    onto_mz = inputs_from(c, mz)
    probe = np.concatenate([
        np.concatenate([sample(idx[onto_mz[idx] > 0], PROBES, seed),
                        sample(idx[onto_mz[idx] == 0], PROBES, seed)])
        for idx in classes.values()
    ])  # fmt: skip
    job(c, [Stimulus(mz, MZ19_HZ, T0, T0 + MZ19_MS)], probe, ("mz19", "intact"))
    # Fig 4C: a KC forced to spike k times over STEP_MS, its offset after.
    forced = np.concatenate([sample(idx, PROBES, seed) for idx in classes.values()])
    for k in SPIKES:
        job(
            c,
            [Stimulus(forced, k / STEP_MS * 1000, T0, T0 + STEP_MS)],
            forced,
            ("offset", k),
        )
    # Fig 5C and 5D: APL driven at rising rates, intact, under picrotoxin and under both drugs.
    apl = c.select(["APL"])
    for hz in APL_HZ:
        job(c, [Stimulus(apl, hz, T0, T0 + STEP_MS)], forced, ("apl", "intact", hz))
    for drug, graph in (("ptx", c.blocked(PTX)), ("ptx_cgp", c.blocked({"gaba": 0.0}))):
        job(
            graph,
            [Stimulus(apl, APL_HZ[1], T0, T0 + STEP_MS)],
            forced,
            ("apl", drug, APL_HZ[1]),
        )
    spikes = [
        s for k in range(0, len(jobs), propagation.BATCH)
        for s in parallel.run_many(jobs[k : k + propagation.BATCH])
    ]  # fmt: skip
    got = dict(zip(plan, spikes, strict=True))
    return {
        "censored": pd.Series({k: s.censored for k, s in got.items()}),
        **tables(c, p, got),
    }


def tables(  # noqa: C901 - one block per figure
    c: connectome.Connectome, p: lif.Params, got: dict[tuple, lif.Spikes]
) -> dict[str, pd.DataFrame]:
    """The observables per figure from the probed voltages."""
    classes = kcs(c)
    label = np.empty(c.n, object)
    for name, idx in classes.items():
        label[idx] = name
    out = {}
    rows = []
    for g in GLOMERULI:
        probe = None
        for hz in PN_HZ:
            s = got["single", g, hz]
            probe = probe if probe is not None else s
            peak = (
                s.v[:, round(T0 / 0.1) : round((T0 + LIGHT_MS) / 0.1)].max(1) - p.v_rest
            )
            rows += [(g, hz, float(v)) for v in peak]
    out["single"] = pd.DataFrame(rows, columns=["glomerulus", "pn_hz", "peak_mv"])
    a, b, ab = (
        depolarisation(got["sum", k], T0, T0 + LIGHT_MS, p.v_rest)
        for k in ("A", "B", "AB")
    )
    cls = label[np.concatenate([
        sample(idx[(inputs_from(c, side(c, [GLOMERULI[0]]))[idx] > 0)
                   & (inputs_from(c, side(c, [GLOMERULI[1]]))[idx] > 0)], PROBES, 0)
        for idx in classes.values()
    ])]  # fmt: skip
    out["sum"] = pd.DataFrame({"kc_class": cls, "single_sum": a + b, "both": ab})
    s = got["mz19", "intact"]
    mz = side(c, MZ19)
    onto_mz = inputs_from(c, mz)
    probe = np.concatenate([
        np.concatenate([sample(idx[onto_mz[idx] > 0], PROBES, 0), sample(idx[onto_mz[idx] == 0], PROBES, 0)])
        for idx in classes.values()
    ])  # fmt: skip
    during = depolarisation(s, T0, T0 + MZ19_MS, p.v_rest)
    after = depolarisation(
        s, T0 + MZ19_MS + OFFSET_MS - 50, T0 + MZ19_MS + OFFSET_MS + 50, p.v_rest
    )
    out["mz19"] = pd.DataFrame({
        "kc_class": label[probe], "connected": onto_mz[probe] > 0, "during_mv": during, "after_mv": after,
        "spikes": [s.count(np.array([i]), T0, T0 + MZ19_MS) for i in probe],
    })  # fmt: skip
    forced = np.concatenate([sample(idx, PROBES, 0) for idx in classes.values()])
    rows = []
    for k in SPIKES:
        s = got["offset", k]
        after = depolarisation(
            s, T0 + STEP_MS + OFFSET_MS - 50, T0 + STEP_MS + OFFSET_MS + 50, p.v_rest
        )
        rows += [
            (label[i], k, s.count(np.array([i]), T0, T0 + STEP_MS), float(v))
            for i, v in zip(forced, after, strict=True)
        ]
    out["offset"] = pd.DataFrame(
        rows, columns=["kc_class", "asked", "spikes", "offset_mv"]
    )
    rows = []
    for key, s in got.items():
        if key[0] == "apl":
            dip = depolarisation(s, T0 + STEP_MS - 100, T0 + STEP_MS, p.v_rest)
            rows += [
                (key[1], key[2], label[i], float(v))
                for i, v in zip(forced, dip, strict=True)
            ]
    out["apl"] = pd.DataFrame(
        rows, columns=["condition", "apl_hz", "kc_class", "dip_mv"]
    )
    return out


def predictions(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One predicted number per recorded observable and class, from the tables."""
    rows = []
    single = t["single"]
    rows.append(("single_glomerulus_peak_mv", "all", single.peak_mv.max()))
    both = t["sum"]
    for name, sub in [("all", both), *both.groupby("kc_class")]:
        if len(sub) > 2 and sub.single_sum.std() > 0:
            rows.append(
                (
                    "summation_slope",
                    name,
                    float(np.polyfit(sub.single_sum, sub.both, 1)[0]),
                )
            )
    off = t["offset"]
    for name, sub in off.groupby("kc_class"):
        ok = sub.spikes.between(3, 15)
        if ok.sum() > 2 and sub.spikes[ok].std() > 0:
            rows.append(
                (
                    "offset_mv_per_spike",
                    name,
                    float(np.polyfit(sub.spikes[ok], sub.offset_mv[ok], 1)[0]),
                )
            )
    mz = t["mz19"]
    un = mz[~mz.connected]
    if len(un):
        rows.append(
            ("unconnected_inhibited_fraction", "all", float((un.after_mv < -1).mean()))
        )
    apl = t["apl"]
    intact = apl[apl.condition == "intact"]
    top = intact[intact.apl_hz == APL_HZ[-1]]
    rows.append(("apl_saturation_mv", "all", float(top.dip_mv.mean())))
    for name, sub in top.groupby("kc_class"):
        rows.append(("apl_saturation_mv", name, float(sub.dip_mv.mean())))
    base = intact[intact.apl_hz == APL_HZ[1]].dip_mv.mean()
    for drug, key in (("ptx", "apl_share_ptx"), ("ptx_cgp", "apl_share_ptx_cgp")):
        rows.append(
            (
                key,
                "all",
                float(apl[apl.condition == drug].dip_mv.mean() / base)
                if base
                else np.nan,
            )
        )
    return pd.DataFrame(rows, columns=["observable", "kc_class", "predicted"])


def targets() -> pd.DataFrame | None:
    return pd.read_parquet(TARGETS) if Path(TARGETS).exists() else None


def print_table(title: str, pred: pd.DataFrame, rec: pd.DataFrame | None) -> None:
    print(
        f"\n  {title}\n  {'observable':32s}{'class':8s}{'predicted':>11s}{'recorded':>10s}{'sem':>7s}{'n':>4s}"
    )
    for r in pred.itertuples():
        line = f"  {r.observable:32s}{r.kc_class:8s}{r.predicted:11.3f}"
        if rec is not None:
            at = rec[(rec.observable == r.observable) & (rec.kc_class == r.kc_class)]
            if len(at):
                a = at.iloc[0]
                sem = f"{a['sem']:7.2f}" if not pd.isna(a["sem"]) else " " * 7
                line += f"{a.value:10.3f}{sem}{a.n:4.0f}"
        print(line)


def main(seed: int) -> int:
    c = connectome.load()
    p = reflexes.PARAMS
    print(f"PARAMS: {p}")
    rec = targets()
    calibration = calibration_table(c, p)
    print_table("calibration, Fig 2A to 2C from the pinned reads (rate at a held potential is the "
                "LIF's closed form)", calibration, rec)  # fmt: skip
    t = responses(c, p, seed)
    censored = t.pop("censored")
    if censored.any():
        print(f"\n  censored runs: {[k for k, v in censored.items() if v]}")
    pred = predictions(t)
    single = t["single"].groupby(["glomerulus", "pn_hz"]).peak_mv.agg(["mean", "max"])
    print(
        "\n  calibration, Fig 1D and S1G: one glomerulus's PNs, peak KC depolarisation in mV"
    )
    print(single.round(2).to_string())
    print_table("withheld figures", pred, rec)
    mz = (
        t["mz19"]
        .groupby(["kc_class", "connected"])[["during_mv", "after_mv", "spikes"]]
        .mean()
    )
    print("\n  Fig 3: the Mz19 PNs at 200 Hz, mean over probed KCs")
    print(mz.round(2).to_string())
    apl = (
        t["apl"]
        .groupby(["condition", "apl_hz", "kc_class"])
        .dip_mv.mean()
        .unstack("kc_class")
    )
    print("\n  Fig 5: KC voltage in the last 100 ms of APL drive, mV from rest")
    print(apl.round(2).to_string())
    if rec is None:
        print(f"\nno targets at {TARGETS}: predictions only")
        return 1
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    sys.exit(main(ap.parse_args().seed))
