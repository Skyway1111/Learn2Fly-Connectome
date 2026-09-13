"""The reflex gate: Shiu LIF reflexes on the real wiring, bracketed by two rewired nulls."""

# ruff: noqa: T201 - the printed tables are the gate's report

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

import connectome
import lif
import parallel
from lif import Stimulus

# The real wiring's best trial from `python fit.py`, verbatim; fit.py exits nonzero if it drifts.
PARAMS = lif.Params(
    gain=0.24694773724044392, inh_ratio=1.1159944234626868, tau_m=39.212343700044904,
    tau_s=2.9465069710080405, refractory=3.9132099220826855, refractory_input="drop",
    size_power=0.3315623428930724, release=0.1340318158753151, tau_rec=156.44298590680035,
    modulatory=0.8829142070571349,
)  # fmt: skip

SUGAR = ["LB3a", "LB3b", "LB3c", "LB3d"]
BITTER = ["LB1a", "LB1b", "LB1c", "LB1d"]
LOOM = ["LC4", "LPLC2"]
MN9 = ["MN9"]
GF = ["DNp01"]
LOOM_PEAK_HZ = 150  # LC4 and LPLC2 rate at collision
LOOM_LV_MS = 40  # disc size over approach speed; sets how sharply the angular size ramps
LOOM_T0, LOOM_T_C = 200, 500  # the loom trial's ramp start and collision, ms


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
    Path("loom -> GF", LOOM, GF, ["loom_gf_spikes", "loom_gf_size_deg", "sugar_gf"]),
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

# key, label, (low, high): a check passes when low <= value <= high, so a value on a bound
# passes and costs the objective nothing. This table is also the fit's objective
# (`objective`), so nothing is fit that the gate does not print. The two margins are rate
# differences in Hz, never ratios: a ratio over a silent denominator scored 1e9 (TRAPS.md).
CHECKS = [
    ("rest_net_hz", "no stimulus: network Hz", (-np.inf, 0.5)),
    ("rest_active", "no stimulus: active fraction", (-np.inf, 0.01)),
    ("sugar_mn9", "sugar 100 Hz: MN9 Hz 250-800", (5, np.inf)),
    ("sugar_active", "sugar 100 Hz: active fraction", (-np.inf, 0.10)),
    ("sugar_gf", "sugar 100 Hz: GF Hz", (-np.inf, 2)),
    ("bitter_margin", "sugar + bitter: 0.5 x sugar-alone MN9 - MN9, Hz", (0, np.inf)),
    ("bitter_mn9", "bitter 100 Hz: MN9 Hz", (-np.inf, 2)),
    ("weak_mn9", "sugar 20 Hz: MN9 Hz 250-800", (0.5, np.inf)),
    ("dose_margin", "sugar 20 Hz: 0.9 x 100 Hz MN9 - 20 Hz MN9, Hz", (0, np.inf)),
    ("loom_gf_spikes", "loom ramp to 500: GF spikes per cell 200-650 (fly: 1)", (0.5, 3)),
    ("loom_gf_size_deg", "loom ramp: disc deg at GF's first spike (fly: 40)", (25, 60)),
    ("loom_active", "loom ramp: active fraction", (-np.inf, 0.10)),
    ("loom_mn9", "loom ramp: MN9 Hz 400-550", (-np.inf, 2)),
    ("quiet_net_hz", "sugar 200-700 then nothing: network Hz 1700-2000", (-np.inf, 0.5)),
    ("quiet_mn9", "sugar 200-700 then nothing: MN9 Hz 1700-2000", (-np.inf, 5)),
]
SIMULATED_S = 7.15  # simulated seconds per `measure`
# Printed, not gated. The relay rates say whether MN9 fired through the Shiu 2022 taste circuit
# or a side route: at the step-3 optimum the cholinergic relays were silent (TRAPS.md).
MEASURED = [
    ("wall_s", "measure wall s per simulated s per candidate"),
    ("relay_exc_hz", "sugar 100 Hz: Clavicle, G2N-1, Zorro mean Hz"),
    ("relay_inh_hz", "sugar 100 Hz: Usnea, Phantom mean Hz"),
]
RELAYS = {"relay_exc_hz": ["Clavicle", "G2N-1", "Zorro"], "relay_inh_hz": ["Usnea", "Phantom"]}


@dataclass(frozen=True)
class Check:
    label: str
    value: float
    ok: bool


def loom(neurons: np.ndarray, t0: float, t_c: float) -> Stimulus:
    """Angular size of a disc approaching with l/v = LOOM_LV_MS, at LOOM_PEAK_HZ on collision."""
    t = np.arange(t0, t_c)
    return Stimulus(neurons, LOOM_PEAK_HZ * 2 * np.arctan(LOOM_LV_MS / (t_c - t)) / np.pi, t0, t_c)


def loom_size_deg(t_ms: float) -> float:
    """Angular size of the gate's loom disc at `t_ms`; 180 from collision on, so also for never."""
    if t_ms >= LOOM_T_C:
        return 180.0
    return float(np.degrees(2 * np.arctan(LOOM_LV_MS / (LOOM_T_C - t_ms))))


def trials(c: connectome.Connectome, p: lif.Params, seed: int) -> list[lif.Job]:
    """The seven reflex trials `numbers` reads, as jobs for either backend."""
    sugar, bitter, looming = c.select(SUGAR), c.select(BITTER), c.select(LOOM)
    sweet = Stimulus(sugar, 100, 200, 800)

    def job(duration: float, *stimuli: Stimulus) -> lif.Job:
        return lif.Job(c, p, duration, stimuli, seed)

    return [
        job(500),
        job(1000, sweet),
        job(1000, sweet, Stimulus(bitter, 100, 200, 800)),
        job(1000, Stimulus(bitter, 100, 200, 800)),
        job(1000, Stimulus(sugar, 20, 200, 800)),
        job(650, loom(looming, LOOM_T0, LOOM_T_C)),
        job(2000, Stimulus(sugar, 100, 200, 700)),
    ]


_relays: dict[int, dict[str, np.ndarray]] = {}  # graph identity -> RELAYS selectors, built once


def relays(c: connectome.Connectome) -> dict[str, np.ndarray]:
    """The Shiu 2022 second-order sugar cells of RELAYS, found by name in `synonyms`."""
    if id(c) not in _relays:
        syn = c.neurons.synonyms.fillna("")
        hit = lambda names: np.logical_or.reduce([syn.str.contains(n, regex=False) for n in names])  # noqa: E731 - a local alias
        _relays[id(c)] = {key: np.flatnonzero(hit(names)) for key, names in RELAYS.items()}
    return _relays[id(c)]


def numbers(c: connectome.Connectome, spikes: list[lif.Spikes]) -> dict[str, float]:
    """Every number the gate reads, from the seven trials' spikes in `trials` order."""
    mn9, gf, everyone = c.select(MN9), c.select(GF), np.arange(c.n)
    rest, s, sb, b, weak, lo, q = spikes
    sugar_mn9, weak_mn9 = s.rate(mn9, 250, 800), weak.rate(mn9, 250, 800)
    return {
        "rest_net_hz": rest.rate(everyone, 0, 500),
        "rest_active": rest.active_fraction(0, 500),
        "sugar_mn9": sugar_mn9,
        "sugar_active": s.active_fraction(0, 1000),
        "sugar_gf": s.rate(gf, 250, 800),
        "bitter_margin": 0.5 * sugar_mn9 - sb.rate(mn9, 250, 800),
        "bitter_mn9": b.rate(mn9, 250, 800),
        "weak_mn9": weak_mn9,
        "dose_margin": 0.9 * sugar_mn9 - weak_mn9,
        "loom_gf_spikes": lo.count(gf, LOOM_T0, 650) / len(gf),
        "loom_gf_size_deg": float(np.mean([loom_size_deg(lo.first(i)) for i in gf])),
        "loom_active": lo.active_fraction(0, 650),
        "loom_mn9": lo.rate(mn9, 400, 550),
        "quiet_net_hz": q.rate(everyone, 1700, 2000),
        "quiet_mn9": q.rate(mn9, 1700, 2000),
    } | {key: s.rate(sel, 250, 800) for key, sel in relays(c).items()}


def measure_many(
    c: connectome.Connectome, params: list[lif.Params], seed: int
) -> list[dict[str, float] | OverflowError]:
    """The gate's numbers for every candidate in one batch; a saturated one is its error."""
    jobs = [job for p in params for job in trials(c, p, seed)]
    t0 = time.perf_counter()
    out = parallel.run_many(jobs)
    wall = (time.perf_counter() - t0) / len(params) / SIMULATED_S
    result: list[dict[str, float] | OverflowError] = []
    for k in range(len(params)):
        spikes = out[7 * k : 7 * k + 7]
        bad = [s for s in spikes if isinstance(s, OverflowError)]
        result.append(bad[0] if bad else numbers(c, spikes) | {"wall_s": wall})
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
        print(f"  {label:52s}" + "".join(f"{m[key]:10.3f}" for m in ms))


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
        f"sign from nt: consensus_nt, else FlyWire's per-type call, which signs {filled:,} of "
        f"the {no_call.sum():,} neurons without one; transmitter outside "
        f"{sorted(connectome.SIGN)} (treated as +) on {edges:.1%} of edges, "
        f"{synapses:.1%} of synapses"
    )


def print_null(
    name: str, within: str | None, c: connectome.Connectome, p: lif.Params, seeds: int
) -> None:
    """Provenance line, direct-path line per reflex, check table, one verdict per reflex."""
    t0 = time.perf_counter()
    labels = None if within is None else c.neurons[within]
    nulls = [c.rewired(seed, within=labels) for seed in range(seeds)]
    built = (time.perf_counter() - t0) / seeds
    r = connectome.null_report(c, nulls[0])
    print(
        f"\n{name} null, seed 0: {r['overlap']:.2%} of its edges are real edges, in-strength "
        f"change p99 exc {r['exc_dev_p99']:.1%} inh {r['inh_dev_p99']:.1%}, "
        f"{r['duplicates']:,} duplicate edges, {r['self_loops']:,} self-loops, "
        f"built in {built:.1f}s per seed"
    )
    exc = [n.in_strength()[0] for n in (c, *nulls)]
    for path in PATHS:
        src, dst = c.select(path.stimulus), c.select(path.readout)
        counts = " / ".join(f"{n.synapses(src, dst):,}" for n in nulls)
        print(f"  {path.label} direct synapses: real {c.synapses(src, dst):,}, null {counts}")
        drive = " / ".join(", ".join(f"{e[i]:,.0f}" for i in dst) for e in exc)
        print(f"  {path.readout[0]} excitatory in-synapses per cell, real / null: {drive}")
    ms = [measure(n, p, seed) for seed, n in enumerate(nulls)]
    rows = [checks(m) for m in ms]
    print_table(f"{name} null at PARAMS", rows)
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


def main(seeds: int, *, null: bool) -> int:
    """Nonzero when any check fails on the real wiring; the null's result is reported only."""
    t0 = time.perf_counter()
    c = connectome.load()
    print(
        f"graph: {c.n:,} neurons, {c.post.size:,} edges, loaded in {time.perf_counter() - t0:.0f}s"
    )
    print(f"PARAMS: {PARAMS}")
    print_sign_provenance(c)
    print_provenance(c)
    real = [measure(c, PARAMS, seed) for seed in range(seeds)]
    print_table("real wiring at PARAMS", [checks(m) for m in real])
    print_measured(real)
    for name, within in NULLS.items() if null else ():
        print_null(name, within, c, PARAMS, seeds)
    ok = all(ch.ok for m in real for ch in checks(m))
    print(f"\nreal wiring: {'all checks pass' if ok else 'FAILED'} on {seeds} seeds "
          f"({time.perf_counter() - t0:.0f}s total)")  # fmt: skip
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=6)  # 0-2 are fit.FIT_SEEDS, 3-5 unseen
    ap.add_argument("--no-null", action="store_true")
    a = ap.parse_args()
    sys.exit(main(a.seeds, null=not a.no_null))
