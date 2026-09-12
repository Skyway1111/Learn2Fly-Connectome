"""Step-1 gate: Shiu LIF reflexes on the real wiring, bracketed by two strength-preserving nulls."""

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
from lif import Stimulus

GAIN = 0.49  # the one free number; gain_fit.py shows both estimates that pin it

SUGAR = ["LB3a", "LB3b", "LB3c", "LB3d"]
BITTER = ["LB1a", "LB1b", "LB1c", "LB1d"]
LOOM = ["LC4", "LPLC2"]
MN9 = ["MN9"]
GF = ["DNp01"]


class Path(NamedTuple):
    """A reflex the nulls are judged on. `checks`: the drive check, then the readout's silence."""

    label: str
    stimulus: list[str]
    readout: list[str]
    checks: list[str]


MN9_CHECKS = ["sugar_mn9", "sugar_bitter_ratio", "bitter_mn9", "loom_mn9", "quiet_mn9"]
PATHS = [
    Path("sugar -> MN9", SUGAR, MN9, MN9_CHECKS),
    Path("loom -> GF", LOOM, GF, ["loom_gf", "sugar_gf"]),
]
# Name -> neurons column the rewiring stays within. Mixed: the fixture every later step runs,
# here a negative control. Type: every type-to-type synapse count kept, so a pass says the
# reflexes live at the cell-type level of description.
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

# key, label, (low, high): a check passes when low < value < high.
CHECKS = [
    ("rest_net_hz", "no stimulus: network Hz", (-np.inf, 0.5)),
    ("rest_active", "no stimulus: active fraction", (-np.inf, 0.01)),
    ("sugar_mn9", "sugar 100 Hz: MN9 Hz 250-800", (5, np.inf)),
    ("sugar_active", "sugar 100 Hz: active fraction", (-np.inf, 0.10)),
    ("sugar_gf", "sugar 100 Hz: GF Hz", (-np.inf, 2)),
    ("sugar_bitter_ratio", "sugar + bitter: MN9 / sugar-alone MN9", (-np.inf, 0.5)),
    ("bitter_mn9", "bitter 100 Hz: MN9 Hz", (-np.inf, 2)),
    ("loom_gf", "loom 150 Hz: GF Hz 220-500", (5, np.inf)),
    ("loom_active", "loom 150 Hz: active fraction", (-np.inf, 0.10)),
    ("loom_mn9", "loom 150 Hz: MN9 Hz", (-np.inf, 2)),
    ("quiet_net_hz", "sugar 200-700 then nothing: network Hz 1700-2000", (-np.inf, 0.5)),
    ("quiet_mn9", "sugar 200-700 then nothing: MN9 Hz 1700-2000", (-np.inf, 5)),
]
KNOWN_FAILURES = [
    ("loom_gf_spikes", "GF spikes per loom (fly: 1)"),
    ("weak_mn9", "MN9 Hz at 20 Hz sugar (dose response)"),
    ("sugar_wall_s", "sugar trial wall s per simulated s"),
]


@dataclass(frozen=True)
class Check:
    label: str
    value: float
    ok: bool


def measure(c: connectome.Connectome, gain: float, seed: int) -> dict[str, float]:
    """Every number the gate reads, from six reflex trials and the 20 Hz dose trial."""
    p = lif.Params(gain)
    sugar, bitter, loom = c.select(SUGAR), c.select(BITTER), c.select(LOOM)
    mn9, gf, everyone = c.select(MN9), c.select(GF), np.arange(c.n)

    def trial(duration: float, *stimuli: Stimulus) -> lif.Spikes:
        return lif.run(c, p, duration, stimuli=stimuli, seed=seed)

    rest = trial(500)
    t0 = time.perf_counter()
    s = trial(1000, Stimulus(sugar, 100, 200, 800))
    sugar_wall = time.perf_counter() - t0
    sb = trial(1000, Stimulus(sugar, 100, 200, 800), Stimulus(bitter, 100, 200, 800))
    b = trial(1000, Stimulus(bitter, 100, 200, 800))
    lo = trial(600, Stimulus(loom, 150, 200, 500))
    q = trial(2000, Stimulus(sugar, 100, 200, 700))
    weak = trial(1000, Stimulus(sugar, 20, 200, 800))
    sugar_mn9 = s.rate(mn9, 250, 800)
    return {
        "rest_net_hz": rest.rate(everyone, 0, 500),
        "rest_active": rest.active_fraction(0, 500),
        "sugar_mn9": sugar_mn9,
        "sugar_active": s.active_fraction(0, 1000),
        "sugar_gf": s.rate(gf, 250, 800),
        "sugar_bitter_ratio": sb.rate(mn9, 250, 800) / max(sugar_mn9, 1e-9),
        "bitter_mn9": b.rate(mn9, 250, 800),
        "loom_gf": lo.rate(gf, 220, 500),
        "loom_active": lo.active_fraction(0, 600),
        "loom_mn9": lo.rate(mn9, 220, 500),
        "quiet_net_hz": q.rate(everyone, 1700, 2000),
        "quiet_mn9": q.rate(mn9, 1700, 2000),
        "loom_gf_spikes": lo.count(gf, 200, 600) / len(gf),
        "weak_mn9": weak.rate(mn9, 250, 800),
        "sugar_wall_s": sugar_wall,
    }


def checks(m: dict[str, float]) -> list[Check]:
    return [Check(label, m[key], low < m[key] < high) for key, label, (low, high) in CHECKS]


def print_table(title: str, rows: list[list[Check]]) -> None:
    print(f"\n{title}")
    print(
        f"  {'check':52s}" + "".join(f"{f'seed {i}':>10s}" for i in range(len(rows))) + "   result"
    )
    for k, (_, label, _) in enumerate(CHECKS):
        values = "".join(f"{seed[k].value:10.3f}" for seed in rows)
        print(f"  {label:52s}{values}   {'pass' if all(s[k].ok for s in rows) else 'FAIL'}")


def print_known_failures(ms: list[dict[str, float]]) -> None:
    print("\nmeasured, not gated")
    for key, label in KNOWN_FAILURES:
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
    uncertain = ~c.neurons.consensus_nt.isin(list(connectome.SIGN)).to_numpy()
    out_deg = np.diff(c.ptr)
    edges = (uncertain * out_deg).sum() / c.post.size
    synapses = np.abs(c.weight)[uncertain[c.pre]].sum() / np.abs(c.weight).sum()
    print(
        f"sign from consensus_nt; presynaptic transmitter outside {sorted(connectome.SIGN)} "
        f"(treated as +) on {edges:.1%} of edges, {synapses:.1%} of synapses"
    )


def print_null(
    name: str, within: str | None, c: connectome.Connectome, gain: float, seeds: int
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
    ms = [measure(n, gain, seed) for seed, n in enumerate(nulls)]
    rows = [checks(m) for m in ms]
    print_table(f"{name} null, gain {gain}", rows)
    keys = [key for key, _, _ in CHECKS]
    for path in PATHS:
        at = [keys.index(key) for key in path.checks]
        drive = sum(row[at[0]].ok for row in rows)
        specific = sum(all(row[k].ok for k in at) for row in rows)
        print(
            f"  {name} null, {path.label}: all {len(at)} {path.readout[0]} checks pass on "
            f"{specific} of {seeds} seeds, the drive check alone on {drive}"
        )
    print_known_failures(ms)


def main(gain: float, seeds: int, *, null: bool) -> int:
    """Nonzero when any check fails on the real wiring; the null's result is reported only."""
    t0 = time.perf_counter()
    c = connectome.load()
    print(
        f"graph: {c.n:,} neurons, {c.post.size:,} edges, loaded in {time.perf_counter() - t0:.0f}s"
    )
    print_sign_provenance(c)
    print_provenance(c)
    real = [measure(c, gain, seed) for seed in range(seeds)]
    print_table(f"real wiring, gain {gain}", [checks(m) for m in real])
    print_known_failures(real)
    for name, within in NULLS.items() if null else ():
        print_null(name, within, c, gain, seeds)
    ok = all(ch.ok for m in real for ch in checks(m))
    print(f"\nreal wiring: {'all checks pass' if ok else 'FAILED'} on {seeds} seeds "
          f"({time.perf_counter() - t0:.0f}s total)")  # fmt: skip
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gain", type=float, default=GAIN)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--no-null", action="store_true")
    a = ap.parse_args()
    sys.exit(main(a.gain, a.seeds, null=not a.no_null))
