"""The reflex gate: Shiu LIF reflexes on the real wiring, bracketed by two rewired nulls."""

# ruff: noqa: T201 - the printed tables are the gate's report

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd

from learn2fly.core import connectome, lif, model_identity, parallel
from learn2fly.core.lif import Stimulus
from learn2fly.olfaction import operating
from learn2fly.vision import encoders

# The frozen model: the class defaults with nothing fitted at the network gain, the grid point
# the gate is greenest at (research/olfaction/routes-and-atlases.md "The full graph", "At the frozen model").
PARAMS = lif.Params(gain=lif.NETWORK_GAIN)

SUGAR = ["LB3a", "LB3b", "LB3c", "LB3d"]
BITTER = ["LB1a", "LB1b", "LB1c", "LB1d"]
MN9 = ["MN9"]
GF = ["DNp01"]
LOOM = encoders.Loom()  # r/v 40 ms, 5 to 90 degrees from 200 ms; the disc then holds for 200 ms
LOOM_MS = LOOM.t_end + 200  # 1,276 ms
# The GF spike window, 967 to 1,125 ms: the disc at 30 degrees at the shorter latency to 30 ms
# after expansion ends at the longer.
GF_WINDOW = (  # sightline-ok: 26 - the values are in the comment above
    LOOM.t_at(30) + min(encoders.DELAY_MS.values()),
    LOOM.t_end + max(encoders.DELAY_MS.values()) + 30,
)  # fmt: skip


class Path(NamedTuple):
    """A reflex the nulls are judged on. `checks`: the drive check, then the readout's others."""

    label: str
    stimulus: list[str]
    readout: list[str]
    checks: list[str]


MN9_CHECKS = [
    "sugar_mn9", "bitter_margin", "bitter_mn9", "weak_mn9", "dose_margin",
    "loom_mn9", "quiet_mn9",
]  # fmt: skip
PATHS = [
    Path("sugar -> MN9", SUGAR, MN9, MN9_CHECKS),
    Path(
        "loom -> GF",
        encoders.LOOM_TYPES,
        GF,
        ["loom_gf_drive_mv", "loom_gf_spikes", "loom_gf_stray", "sugar_gf"],
    ),
]
# Name -> neurons column the rewiring stays within. Mixed is the fixture every later step runs;
# within type keeps every type-to-type synapse count, so a pass puts the reflex at type level.
NULLS = {"rewired": None, "rewired within type": "type"}
LB_TYPES = [
    "LB1a", "LB1b", "LB1c", "LB1d", "LB1e", "LB2a", "LB2b", "LB2c", "LB2d",
    "LB3a", "LB3b", "LB3c", "LB3d", "LB4a", "LB4b",
]  # fmt: skip
# Shiu 2022 second-order taste neurons, found by name in the `synonyms` column.
SECOND_ORDER = {
    "sugar": ["G2N-1", "Clavicle", "Zorro", "Usnea", "Phantom", "Fudog"],
    "bitter": ["Scapula"],
}

# key, label, (low, high): a check passes when low <= value <= high, and the table is the fit's
# objective. Rates are over the unforced neurons (research/olfaction/physiology-sources.md "Baseline").
RETURN_HZ = 0.5  # quiescence is the return to within this of rest, Hz
# The unforced network's mean rate above which the brain is ignited: twice the highest recorded
# rest rate in `operating.TARGET_HZ`, in place of the silent-rest reads the class had before 9c.
IGNITED_HZ = 10.0
# The odour trial (15a): ethyl butyrate at Hallem's rates (`operating.odour`), each Bhandawat
# glomerulus's PN peak against its digitized curve at that rate, inside the points' spread.
TRIALS = 8
ODOUR_END_MS = operating.ODOUR_MS[1] + 300  # the network is read through 300 ms after the odour


def odour_targets() -> dict[str, tuple[float, float, float]]:
    """Per Bhandawat glomerulus with an ethyl butyrate rate: (ORN Hz, the curve there, spread)."""
    paths = operating.ODOUR_TARGETS, operating.TRANSFORM_TARGETS
    if not all(os.path.exists(p) for p in paths):  # noqa: PTH110 - one existence check
        return {}
    orn = pd.read_parquet(paths[0]).dropna(subset=["glomerulus"]).groupby("glomerulus")
    orn = orn.response_hz.max().clip(lower=0)
    digitized = pd.read_parquet(paths[1])
    out = {}
    for g, rows in digitized.groupby("glomerulus"):
        if g not in orn.index or g not in operating.TRANSFORM_GLOMERULI:
            continue
        curve = rows[rows.kind == "curve"].sort_values("orn_hz")
        points = rows[rows.kind == "point"]
        residual = points.pn_hz - np.interp(points.orn_hz, curve.orn_hz, curve.pn_hz)
        at = float(np.interp(orn[g], curve.orn_hz, curve.pn_hz))
        out[g] = (float(orn[g]), at, float(np.sqrt((residual**2).mean())))
    return out


ODOUR_TARGETS = odour_targets()
CHECKS = [
    ("rest_net_hz", "no stimulus: unforced network Hz", (-np.inf, IGNITED_HZ)),
    ("sugar_mn9", "sugar 100 Hz: MN9 Hz 250-800", (5, np.inf)),
    ("sugar_net_hz", "sugar 100 Hz: unforced network Hz", (-np.inf, IGNITED_HZ)),
    ("sugar_gf", "sugar 100 Hz: GF Hz", (-np.inf, 2)),
    ("bitter_margin", "sugar + bitter: 0.5 x sugar-alone MN9 - MN9, Hz", (0, np.inf)),
    ("bitter_mn9", "bitter 100 Hz: MN9 Hz", (-np.inf, 2)),
    ("weak_mn9", "sugar 20 Hz: MN9 Hz 250-800", (0.5, np.inf)),
    ("dose_margin", "sugar 20 Hz: 0.9 x 100 Hz MN9 - 20 Hz MN9, Hz", (0, np.inf)),
    ("loom_gf_drive_mv", "loom: encoder drive into GF, peak mV (fly: 3.3-4.9)", (2, 6)),
    ("loom_gf_spikes", "loom: GF spikes over the trial (fly: 0-1)", (0, 1)),
    ("loom_gf_stray", "loom: GF spikes outside 30 deg to end + 30 ms", (0, 0)),
    ("loom_net_hz", "loom: unforced network Hz", (-np.inf, IGNITED_HZ)),
    ("loom_mn9", "loom: MN9 Hz", (-np.inf, 2)),
    ("quiet_return_hz", "sugar 200-700 then nothing: unforced Hz 1700-2000 minus rest",
     (-RETURN_HZ, RETURN_HZ)),
    ("quiet_mn9", "sugar 200-700 then nothing: MN9 Hz 1700-2000", (-np.inf, 5)),
    ("odour_pn_inside", f"odour: Bhandawat PN peaks inside the points' spread, of "
     f"{len(ODOUR_TARGETS)}", (len(ODOUR_TARGETS), len(ODOUR_TARGETS))),
    ("odour_net_hz", "odour: unforced network Hz during and 300 ms after",
     (-np.inf, IGNITED_HZ)),
]  # fmt: skip
# Printed, not gated: whether MN9 fired through the Shiu 2022 relays (TRAPS.md), and the PN
# and LN rest rates against the recordings (research/olfaction/physiology-sources.md "Baseline").
MEASURED = [
    ("wall_s", "measure wall s per simulated s per candidate"),
    ("unforced_n", "unforced neurons, every rate's denominator"),
    ("baseline_hz", "baseline: unforced Hz over -400 to -200 ms"),
    ("baseline_end_hz", "baseline: unforced Hz over -200 to 0 ms (stationary?)"),
    ("rest_epn_hz", "no stimulus: cholinergic PN Hz (fly 1-5)"),
    ("rest_ipn_hz", "no stimulus: GABAergic PN Hz"),
    ("rest_eln_hz", "no stimulus: cholinergic LN Hz"),
    ("rest_gln_hz", "no stimulus: GABAergic LN Hz (fly 2.3-4.6)"),
    ("rest_gluln_hz", "no stimulus: glutamatergic LN Hz"),
    ("relay_exc_hz", "sugar 100 Hz: Clavicle, G2N-1, Zorro mean Hz"),
    ("relay_inh_hz", "sugar 100 Hz: Usnea, Phantom mean Hz"),
    ("loom_gf_contra", "loom: contralateral GF spikes over the trial"),
    ("odour_pn_rms", "odour: RMS distance of the PN peaks from their curves, Hz"),
]
RELAYS = {
    "relay_exc_hz": ["Clavicle", "G2N-1", "Zorro"],
    "relay_inh_hz": ["Usnea", "Phantom"],
}
REST_FAMILIES = {  # the antennal lobe's rest by class and transmitter, `lif.family` keys
    "rest_epn_hz": (("class", "ALPN"), ("nt", "acetylcholine")),
    "rest_ipn_hz": (("class", "ALPN"), ("nt", "gaba")),
    "rest_eln_hz": lif.ELN,
    "rest_gln_hz": (("class", "ALLN"), ("nt", "gaba")),
    "rest_gluln_hz": (("class", "ALLN"), ("nt", "glutamate")),
}


@dataclass(frozen=True)
class Check:
    label: str
    value: float
    ok: bool


def trials(c: connectome.Connectome, p: lif.Params, seed: int) -> list[lif.Job]:
    """The seven reflex trials `numbers` reads, as jobs for either backend."""
    sugar, bitter = c.select(SUGAR), c.select(BITTER)
    sweet = Stimulus(sugar, 100, 200, 800)

    def job(duration: float, *stimuli: Stimulus) -> lif.Job:
        return lif.Job(c, p, duration, stimuli, seed)

    return [
        job(500),
        job(1000, sweet),
        job(1000, sweet, Stimulus(bitter, 100, 200, 800)),
        job(1000, Stimulus(bitter, 100, 200, 800)),
        job(1000, Stimulus(sugar, 20, 200, 800)),
        job(LOOM_MS, *encoders.stimuli(c, LOOM, p)),
        job(2000, Stimulus(sugar, 100, 200, 700)),
        job(ODOUR_END_MS, operating.odour(c)),
    ]


# Bhandawat 2007's early epoch: "a 100-ms time window beginning 100 ms after odor onset", Fig. 6
# with no baseline subtraction (PMC2838615). A best sliding window, read before 2026-11-04, is not it.
EARLY_MS = (100.0, 200.0)


def odour_peaks(c: connectome.Connectome, s: lif.Spikes) -> dict[str, float]:
    """Per Bhandawat glomerulus, its PNs' rate over the early epoch after odour onset."""
    a, z = (operating.ODOUR_MS[0] + t for t in EARLY_MS)
    return {g: s.rate(c.select([f"{g}_adPN", f"{g}_lPN", f"{g}_vPN"]), a, z) for g in ODOUR_TARGETS}


_relays: dict[int, dict[str, np.ndarray]] = {}  # graph identity -> RELAYS selectors, built once


def relays(c: connectome.Connectome) -> dict[str, np.ndarray]:
    """The Shiu 2022 second-order sugar cells of RELAYS, found by name in `synonyms`."""
    if id(c) not in _relays:
        syn = c.neurons.synonyms.fillna("")

        def hit(names: list[str]) -> np.ndarray:
            return np.logical_or.reduce([syn.str.contains(n, regex=False) for n in names])

        _relays[id(c)] = {key: np.flatnonzero(hit(names)) for key, names in RELAYS.items()}
    return _relays[id(c)]


def numbers(c: connectome.Connectome, p: lif.Params, spikes: list[lif.Spikes],
            drive_mv: np.ndarray | None = None) -> dict[str, float]:  # fmt: skip
    """Every number the gate reads, from the seven trials' spikes in `trials` order; `drive_mv`
    is the loom's direct drive into the GF where the caller computed it once for its seeds."""
    mn9, gf = c.select(MN9), c.select(GF)
    unforced = np.flatnonzero(~lif.terminals(c))
    ipsi = np.array([encoders.gf(c)])
    contra = gf[gf != ipsi[0]]
    rest, s, sb, b, weak, lo, q, od = spikes
    sugar_mn9, weak_mn9 = s.rate(mn9, 250, 800), weak.rate(mn9, 250, 800)
    rest_net = rest.rate(unforced, 0, 500)
    drive = encoders.direct_drive_mv(c, p, encoders.stimuli(c, LOOM, p), ipsi[0]) if drive_mv is None else drive_mv
    peaks = odour_peaks(c, od)
    miss = np.array([peaks[g] - curve for g, (_, curve, _) in ODOUR_TARGETS.items()])
    spread = np.array([spread for _, _, spread in ODOUR_TARGETS.values()])
    return {
        "odour_pn_inside": int((np.abs(miss) <= spread).sum()),
        "odour_pn_rms": float(np.sqrt(np.mean(miss**2))) if miss.size else np.nan,
        "odour_net_hz": od.rate(unforced, operating.ODOUR_MS[0], ODOUR_END_MS),
        "unforced_n": unforced.size,
        "baseline_hz": rest.rate(unforced, -400, -200),  # the stationarity check
        "baseline_end_hz": rest.rate(unforced, -200, 0),
        "rest_net_hz": rest_net,
        "sugar_mn9": sugar_mn9,
        "sugar_net_hz": s.rate(unforced, 0, 1000),
        "sugar_gf": s.rate(gf, 250, 800),
        "bitter_margin": 0.5 * sugar_mn9 - sb.rate(mn9, 250, 800),
        "bitter_mn9": b.rate(mn9, 250, 800),
        "weak_mn9": weak_mn9,
        "dose_margin": 0.9 * sugar_mn9 - weak_mn9,
        "loom_gf_drive_mv": drive.max(),
        "loom_gf_spikes": lo.count(ipsi, 0, LOOM_MS),
        "loom_gf_stray": lo.count(ipsi, 0, LOOM_MS) - lo.count(ipsi, *GF_WINDOW),
        "loom_gf_contra": lo.count(contra, 0, LOOM_MS),
        "loom_net_hz": lo.rate(unforced, 0, LOOM_MS),
        "loom_mn9": lo.rate(mn9, 0, LOOM_MS),
        "quiet_return_hz": q.rate(unforced, 1700, 2000) - rest_net,
        "quiet_mn9": q.rate(mn9, 1700, 2000),
    } | {key: s.rate(sel, 250, 800) for key, sel in relays(c).items()} | {
        key: rest.rate(np.flatnonzero(lif.family(c, family)), 0, 500)
        for key, family in REST_FAMILIES.items()
    }  # fmt: skip


def measure_many(
    c: connectome.Connectome, params: list[lif.Params], seed: int
) -> list[dict[str, float] | OverflowError]:
    """The gate's numbers for every candidate in one batch; a saturated one is its error."""
    jobs = [job for p in params for job in trials(c, p, seed)]
    t0 = time.perf_counter()
    out = parallel.run_many(jobs)
    wall = (time.perf_counter() - t0) / (sum(j.duration_ms for j in jobs) / 1000)
    result: list[dict[str, float] | OverflowError] = []
    for k, p in enumerate(params):
        spikes = out[TRIALS * k : TRIALS * (k + 1)]
        if any(s.censored for s in spikes):  # a brain past a cap: the candidate fails whole
            result.append(OverflowError(f"candidate {k} at seed {seed}: a trial past a cap"))
        else:
            result.append(numbers(c, p, spikes) | {"wall_s": wall})
    return result


def measure(c: connectome.Connectome, p: lif.Params, seed: int) -> dict[str, float]:
    m = measure_many(c, [p], seed)[0]
    if isinstance(m, OverflowError):
        raise m
    return m


def checks(m: dict[str, float]) -> list[Check]:
    return [Check(label, m[key], low <= m[key] <= high) for key, label, (low, high) in CHECKS]


def objective(m: dict[str, float]) -> float:
    """Sum over CHECKS of the distance outside the interval over the violated bound."""
    total = 0.0
    for key, _, (low, high) in CHECKS:
        v = m[key]
        if v <= low:
            total += (low - v) / (abs(low) or 1)
        elif v >= high:
            total += (v - high) / (abs(high) or 1)
    return total


def print_table(title: str, rows: list[list[Check]]) -> None:
    print(f"\n{title}")
    print(
        f"  {'check':52s}" + "".join(f"{f'seed {i}':>10s}" for i in range(len(rows))) + "   result"
    )
    for k, (_, label, _) in enumerate(CHECKS):
        values = "".join(f"{seed[k].value:10.3f}" for seed in rows)
        print(f"  {label:52s}{values}   {'pass' if all(s[k].ok for s in rows) else 'FAIL'}")


def print_measured(ms: list[dict[str, float]]) -> None:
    print("\nmeasured, not gated")
    for key, label in MEASURED:
        width = ".0f" if key.endswith("_n") else ".3f"
        print(f"  {label:52s}" + "".join(f"{m[key]:10{width}}" for m in ms))


def print_provenance(c: connectome.Connectome) -> None:
    """Synapses from each labellar bristle type onto the Shiu 2022 second-order taste neurons."""
    syn = c.neurons.synonyms.fillna("")
    targets = {
        side: np.flatnonzero(
            np.logical_or.reduce([syn.str.contains(n, regex=False) for n in names])
        )
        for side, names in SECOND_ORDER.items()
    }
    print(
        "\nLB type -> second-order taste neurons (synapses); selectors are SUGAR and BITTER above"
    )
    print(f"  {'type':6s}{'n':>5s}{'to sugar 2nd-order':>20s}{'to Scapula':>12s}")
    for t in LB_TYPES:
        members = c.select([t])
        print(
            f"  {t:6s}{len(members):5d}{c.synapses(members, targets['sugar']):20,d}"
            f"{c.synapses(members, targets['bitter']):12,d}"
        )


def print_sign_provenance(c: connectome.Connectome) -> None:
    n = c.neurons
    no_call = (n.consensus_nt.isna() | (n.consensus_nt == "unclear")).to_numpy()
    uncertain = ~n.nt.isin(list(connectome.SIGN)).to_numpy()
    out_deg = np.diff(c.ptr)
    edges = (uncertain * out_deg).sum() / c.post.size
    synapses = np.abs(c.weight)[uncertain[c.pre]].sum() / np.abs(c.weight).sum()
    filled = (no_call & ~uncertain).sum()
    print(
        f"sign from nt: consensus_nt, else FlyWire's per-type call, a classical transmitter for "
        f"{filled:,} of the {no_call.sum():,} neurons without one; transmitter outside "
        f"{sorted(connectome.SIGN)} (treated as +) on {edges:.1%} of edges, "
        f"{synapses:.1%} of synapses"
    )


def print_null(
    name: str, within: str | None, c: connectome.Connectome, p: lif.Params, seeds: int
) -> None:
    """Provenance line, direct-path line per reflex, check table, one verdict per reflex."""
    parallel.release_gpu_cache()
    t0 = time.perf_counter()
    labels = None if within is None else c.neurons[within]
    shared = None
    if p.operating is not None:  # one regulated wiring, measured on every seed
        from learn2fly.olfaction import (
            operating,  # noqa: PLC0415 - operating imports the gate's populations
        )

        shared = operating.regulated_null(c, name, p, seeds)
    built = time.perf_counter() - t0
    paths = [(path, c.select(path.stimulus), c.select(path.readout)) for path in PATHS]
    real_exc = c.in_strength()[0]
    counts = {path.label: [] for path, _, _ in paths}
    drive = {path.label: [", ".join(f"{real_exc[i]:,.0f}" for i in dst)] for path, _, dst in paths}
    ms = []
    for seed in range(seeds):
        t0 = time.perf_counter()
        n = c.rewired(seed, within=labels) if shared is None else shared
        built += time.perf_counter() - t0
        if seed == 0:
            r = connectome.null_report(c, n)
        exc = n.in_strength()[0]
        for path, src, dst in paths:
            counts[path.label].append(f"{n.synapses(src, dst):,}")
            drive[path.label].append(", ".join(f"{exc[i]:,.0f}" for i in dst))
        ms.append(measure(n, p, seed))
        model_identity.print_identity(n, p)
        del n
        parallel.release_gpu_cache()
    print(
        f"\n{name} null, seed 0: {r['overlap']:.2%} of its edges are real edges, in-strength "
        f"change p99 exc {r['exc_dev_p99']:.1%} inh {r['inh_dev_p99']:.1%}, "
        f"{r['duplicates']:,} duplicate edges, {r['self_loops']:,} self-loops, "
        f"built in {built / seeds:.1f}s per seed"
    )
    for path, src, dst in paths:
        print(f"  {path.label} direct synapses: real {c.synapses(src, dst):,}, null {' / '.join(counts[path.label])}")
        print(f"  {path.readout[0]} excitatory in-synapses per cell, real / null: {' / '.join(drive[path.label])}")
    rows = [checks(m) for m in ms]
    print_table(f"{name} null", rows)
    keys = [key for key, _, _ in CHECKS]
    for path in PATHS:
        at = [keys.index(key) for key in path.checks]
        drive = sum(row[at[0]].ok for row in rows)
        specific = sum(all(row[k].ok for k in at) for row in rows)
        print(
            f"  {name} null, {path.label}: all {len(at)} {path.readout[0]} checks pass on "
            f"{specific} of {seeds} seeds, the drive check alone on {drive}"
        )
    print_measured(ms)


def main(seeds: int, *, null: bool, gain: float | None = None, first_seed: int = 0) -> int:
    """Nonzero when any check fails on the real wiring; the null's result is reported only."""
    t0 = time.perf_counter()
    c = connectome.load()
    print(
        f"graph: {c.n:,} neurons, {c.post.size:,} edges, loaded in {time.perf_counter() - t0:.0f}s"
    )
    p = PARAMS if gain is None else lif.Params(gain=gain)
    model_identity.print_identity(c, p)
    print(f"{'PARAMS' if gain is None else 'Shiu constants'}: {p}, seeds from {first_seed}, "
          f"baseline {lif.baseline_ms(c, p):.0f} ms")  # fmt: skip
    print_sign_provenance(c)
    print_provenance(c)
    real = [measure(c, p, seed) for seed in range(first_seed, first_seed + seeds)]
    print_table("real wiring", [checks(m) for m in real])
    print_measured(real)
    for name, within in NULLS.items() if null else ():
        print_null(name, within, c, p, seeds)
    ok = all(ch.ok for m in real for ch in checks(m))
    print(f"\nreal wiring: {'all checks pass' if ok else 'FAILED'} on {seeds} seeds "
          f"({time.perf_counter() - t0:.0f}s total)")  # fmt: skip
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=6)  # 0-2 are fit.FIT_SEEDS, 3-5 unseen
    ap.add_argument("--no-null", action="store_true")
    ap.add_argument("--gain", type=float, help="read Shiu's constants at this gain, not PARAMS")
    ap.add_argument("--first-seed", type=int, default=0, help="6 and up are fresh seeds")
    a = ap.parse_args()
    sys.exit(main(a.seeds, null=not a.no_null, gain=a.gain, first_seed=a.first_seed))
