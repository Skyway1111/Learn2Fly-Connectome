"""Step 14: the identified teacher, a light on the DAN membranes against the commanded burst."""

# The record is research/learning/teacher.md, the plan docs/plans/2026-09-19-teacher.md; the
# instrument is benchmark.py's stream and twin with `Arm.teacher` and `Arm.route`.

# ruff: noqa: T201 - the printed tables are the report
# file-length-ok: the census, the solve, the launches, the reads, the stream and the diagnostics
# share the step's one home

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from learn2fly.core import connectome, lif, parallel
from learn2fly.learning import (
    benchmark,
    conditioning,
    interference,
    learning,
    loop,
    plasticity,
    selection,
    teaching,
)
from learn2fly.learning.benchmark import LURE, OUTCOMES, REST_LEVEL, A, Arm, B
from learn2fly.learning.conditioning import FORWARD_MS, OUTPUTS, PRIMARY, PULSES
from learn2fly.learning.plasticity import Rule
from learn2fly.mushroom_body import kenyon, representation
from learn2fly.olfaction import operating
from learn2fly.validation import reflexes

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from learn2fly.core.lif import Params

SEEDS = learning.SEEDS  # the calibration's and the reads' individuals; the stream runs at 12
TARGET = 16.2  # Hige S2D: spikes per cell per 1 ms pulse, the count both teachers deliver
TRAIN = (13.3, 11.2, 10.6, 9.9)  # Hige S2A across the four pulses, held out of the solve
NS_BRACKET = (0.0, 16.0)  # nS, conditioning.OPTICAL_NS's span; a solve at 0 names the cue
BISECTIONS = 24  # halvings, the bracket to 1e-6 nS on one keyed raster
NS_FILE = "data/teacher-14-ns.json"  # the solved light per route and type, the later blocks' input
# 9R's M2-both as it ran on the stream, its gains at the scalar 0.887278 that matched M0's
# called-cell write, at the level solving Fig 4H's CS+ at its rest; dd77811b5f6b5863, no refit.
M2_BOTH = {
    "w_max": 8.0, "tau_k": 1000.0, "tau_d": 1899.03, "tau_i": 500.0, "tau_a": 2576.75,
    "tau_e": 6425.63, "beta": 5.12516, "km": 0.152084, "vmax": 0.00152084, "n_hill": 0.0,
    "k_hill": 0.0, "form": "production", "scale": 0.013, "ec50_1s": 0.61, "ec50_2s": 7.37,
    "ec50_2q": 0.0567, "damb_gs": 0.5, "elig_m": 0.0, "elig_k": 3.0,
    "tau_p": 1326105.4550059803, "lam": 0.43989601613875096, "eta_a": 0.002664937744112978,
    "eta_e": 0.23720558292147992, "rho": 0.046209812037329684, "k_r": 5.0, "tau_t": 60000.0,
    "theta": 0.1,
}  # fmt: skip
M2_HASH = "dd77811b5f6b5863"
M2_LEVEL = 1.7887537987990851
BRACKET_LEVEL = loop.LEVEL  # 13A's 6.381, the output bracket: MBON05 at 41 spikes per odour
# The labellar GRNs by type and Shiu 2022's relays by name in `synonyms`, onto the six gamma DAN
# types through HOPS synapses; a route under ROUTE_SHARE of a target's input does not reach it.
SOURCES = {"sugar LB3": (reflexes.SUGAR, False), "bitter LB1": (reflexes.BITTER, False),
           "sugar relays": (reflexes.SECOND_ORDER["sugar"], True),
           "bitter relay": (reflexes.SECOND_ORDER["bitter"], True)}  # fmt: skip
HOPS = 3
ROUTE_SHARE = selection.ROUTE_SHARE
DIRECT_SHOWN = 6  # source types listed per DAN type
INSIDE_SHARE = 0.999  # of a teacher type's input synapses the circuit must hold the source of
GRN_HZ, GRN_MS = 100.0, (200.0, 800.0)  # reflexes.trials' sugar and bitter drive
EVOKED_TOL = 0.1  # spikes per cell over the drive, less the pre-window's rate: none evoked
TEACHERS = ("PAM08", "PAM07", "PPL101")  # OUTCOMES' types, the cells the light lands on
# The reads: A's reward only, under the welfare policy; B's punishment reads come from the stream.
READS = (("A naive", A, "test", None), ("lure naive", LURE, "test", None),
         ("A reward", A, "pairing", "reward"), ("lure after A", LURE, "test", None),
         ("A acquired", A, "test", None), ("A reward again", A, "pairing", "reward"))  # fmt: skip
CONTEXT = "A context"  # A acquired, read again from the same state under the context odour
SILENCED = {"none": (), PRIMARY: (PRIMARY,), "all three": OUTPUTS}  # release-blocked types
RESISTANCES = loop.OUTPUT_RESISTANCES  # MBON05 by the anatomy rule, then Hafez's recorded MBON
ENGINE_TOL = 1e-3  # the clamped inhibitory arm against 19A's bundled metrics, three decimals
CONTEXT_TOL = 1e-9  # a DAN pattern identical with and without the context odour, per cell
ARM_KEYS = ["route", "teacher", "silenced", "resistance"]  # one reads sequence
WRITES_FILE = "data/teacher-14-writes.parquet"  # every read's write and dose, the responses block's


# The anatomy.


def hops(c: connectome.Connectome, src: np.ndarray, dst: np.ndarray, n: int = HOPS) -> list[float]:
    """The signed input share `src` gives `dst` through exactly 1 to `n` synapses."""
    # `loop.two_hop`'s share iterated: a product of edge shares along every route, averaged
    # over `dst`.
    share = c.weight / np.maximum(c.in_synapses[c.post], 1.0)
    v = np.zeros(c.n)
    v[src] = 1.0
    out = []
    for _ in range(n):
        v = np.bincount(c.post, v[c.pre] * share, c.n)
        out.append(float(v[dst].mean()) if dst.size else 0.0)
    return out


def direct_inputs(c: connectome.Connectome, dst: np.ndarray, top: int = DIRECT_SHOWN) -> pd.Series:
    """Per source type, the signed input share onto `dst`, the largest `top` in magnitude."""
    share = c.weight / np.maximum(c.in_synapses[c.post], 1.0)
    onto = np.isin(c.post, dst)
    types = c.neurons.type.fillna("untyped").to_numpy()[c.pre[onto]]
    by = pd.Series(share[onto] / dst.size).groupby(types).sum()
    return by.reindex(by.abs().sort_values(ascending=False).index)[:top]


def inside(c: connectome.Connectome, sub: connectome.Connectome, types: Sequence[str]) -> pd.Series:
    """Per type, the share of its cells' input synapses whose source the circuit holds."""
    held = np.isin(c.neurons.bodyId.to_numpy(), sub.neurons.bodyId.to_numpy())
    out = {}
    for t in types:
        onto = np.isin(c.post, c.select([t]))
        total = np.abs(c.weight[onto]).sum()
        out[t] = float(np.abs(c.weight[onto & held[c.pre]]).sum() / total) if total else np.nan
    return pd.Series(out)


def cells_of(g: connectome.Connectome, names: Sequence[str], *, synonym: bool) -> np.ndarray:
    """The cells of `names`: by type, or by name inside the `synonyms` column."""
    if not synonym:
        return g.select(list(names))
    syn = g.neurons.synonyms.fillna("")
    hit = np.logical_or.reduce([syn.str.contains(n, regex=False).to_numpy() for n in names])
    return np.flatnonzero(hit).astype(np.int32)


def routes_table(c: connectome.Connectome, sub: connectome.Connectome) -> pd.DataFrame:
    """Every source onto every DAN type, the share at each hop count, on both graphs."""
    rows = []
    for graph, g in (("MaleCNS", c), ("circuit", sub)):
        for source, (names, synonym) in SOURCES.items():
            src = cells_of(g, names, synonym=synonym)
            for dan in benchmark.DAN_TYPES:
                dst = g.select([dan])
                got = hops(g, src, dst) if src.size and dst.size else [0.0] * HOPS
                largest = ""
                if graph == "MaleCNS" and src.size and dst.size:
                    _, via = loop.two_hop(g, src, dst)
                    top = via.reindex(via.abs().sort_values(ascending=False).index)
                    largest = ", ".join(
                        f"{t} {v:+.1e}" for t, v in top[: loop.TWO_HOP_SHOWN].items()
                    )
                rows.append({"graph": graph, "source": source, "source_cells": int(src.size),
                             "target": dan, "target_cells": int(dst.size),
                             **{f"hop{k + 1}": v for k, v in enumerate(got)},
                             "largest_two_hop": largest})  # fmt: skip
    return pd.DataFrame(rows)


def gustatory_drive(c: connectome.Connectome, p: Params, seeds: int) -> pd.DataFrame:
    """Each teacher type's evoked spikes per cell with the whole brain live under the GRNs."""
    # reflexes' 100 Hz sugar and bitter drives; the pre-window's rate over the same length is
    # subtracted.
    jobs, keys = [], []
    t0, t1 = GRN_MS
    for name, grns in (("sugar", reflexes.SUGAR), ("bitter", reflexes.BITTER)):
        for seed in range(seeds):
            jobs.append(lif.Job(c, p, t1 + 200.0, [lif.Stimulus(c.select(grns), GRN_HZ, t0, t1)],
                                seed))  # fmt: skip
            keys.append((name, seed))
    baseline = lif.baseline_ms(c, p)
    rows = []
    for (name, seed), s in zip(keys, parallel.run_many(jobs), strict=True):
        for dan in TEACHERS:
            cells = c.select([dan])
            pre = s.count(cells, -baseline, t0) / (baseline + t0) * (t1 - t0)
            rows.append({"drive": name, "seed": seed, "type": dan, "cells": cells.size,
                         "evoked": (s.count(cells, t0, t1) - pre) / cells.size,
                         "censored": s.censored})  # fmt: skip
    return pd.DataFrame(rows)


def census_block(c: connectome.Connectome, circ: conditioning.Circuit, p: Params,
                 seeds: int) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """The gustatory route within HOPS synapses, the circuit's boundary, the GRNs live."""
    table = routes_table(c, circ.sub)
    print(f"\n== census: the labellar GRNs and Shiu's relays onto the six gamma DAN types, the "
          f"signed input share per target cell through 1 to {HOPS} synapses, MaleCNS and the "
          "circuit's graph; the largest two-hop intermediates on MaleCNS")  # fmt: skip
    learning.show(table.drop(columns="largest_two_hop").set_index(["graph", "source", "target"]), 9)
    for r in table[table.graph == "MaleCNS"].itertuples():
        if r.largest_two_hop:
            print(f"  {r.source} onto {r.target}, two hops through: {r.largest_two_hop}")
    print("\nthe teacher types' direct input by source type, MaleCNS, signed share per cell:")
    for dan in TEACHERS:
        got = direct_inputs(c, c.select([dan]))
        print(f"  {dan}: " + ", ".join(f"{t} {v:+.3f}" for t, v in got.items()))
    held = inside(c, circ.sub, TEACHERS)
    print("the share of each teacher type's input synapses whose source the circuit holds:")
    learning.show(held.rename("inside").rename_axis("type").to_frame(), 4)
    absent = {k: int(cells_of(circ.sub, names, synonym=synonym).size)
              for k, (names, synonym) in SOURCES.items()}  # fmt: skip
    print(f"GRN and relay cells inside the circuit: {absent}")
    whole = table[(table.graph == "MaleCNS") & table.target.isin(TEACHERS)]
    cols = [f"hop{k + 1}" for k in range(HOPS)]
    largest = whole.loc[whole[cols].abs().max(axis=1).idxmax()]
    peak = float(whole[cols].abs().max().max())
    live = gustatory_drive(c, p, seeds)
    print(f"\nthe whole brain live under the sugar and the bitter GRNs at {GRN_HZ:g} Hz for "
          f"{GRN_MS[1] - GRN_MS[0]:g} ms, {seeds} seeds: each teacher type's evoked spikes per "
          "cell, the pre-window's rate subtracted")  # fmt: skip
    evoked = live.pivot_table(index="type", columns="drive", values="evoked")
    learning.show(evoked, 4)
    rows: learning.Bounds = [
        (f"census: no gustatory source reaches a teacher DAN above {ROUTE_SHARE:.0%} of its input "
         f"within {HOPS} synapses; the largest {peak:+.1e}, {largest.source} onto {largest.target}",
         peak < ROUTE_SHARE),
        ("census: the circuit holds no GRN and no relay", not any(absent.values())),
        (f"census: the circuit holds every teacher type's input, the least {held.min():.4f}",
         bool(held.min() >= INSIDE_SHARE)),
        ("census: no gustatory run censored", not bool(live.censored.any())),
        *((f"census: {drive} evokes {evoked.loc[dan, drive]:+.3f} spikes per {dan} cell on the "
           f"whole brain live, none within {EVOKED_TOL:g}",
           abs(evoked.loc[dan, drive]) <= EVOKED_TOL)
          for drive in evoked.columns for dan in evoked.index),
        ("census: the gustatory teacher, the reinforcement afferent on the DAN membrane from the "
         "labellar GRNs: the missing operation is a route of four or more synapses, or OA-VUMa2's "
         "octopamine on an OAMB operation the model lacks", learning.UNSUPPORTED),
    ]  # fmt: skip
    return rows, pd.concat([table.assign(kind="routes"), live.assign(kind="live")],
                           ignore_index=True)  # fmt: skip


# The calibration.


def solve_ns(count: Callable[[np.ndarray], np.ndarray], k: int, target: float = TARGET,
             bracket: tuple[float, float] = NS_BRACKET, steps: int = BISECTIONS,
             ) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Per type, the light whose count meets `target` by bisection on one keyed raster."""
    # 0 where the count at no light already reaches it; the bracket's top where none does.
    lo, hi = np.full(k, bracket[0]), np.full(k, bracket[1])
    at_lo, at_hi = count(lo), count(hi)
    hi = np.where(at_lo >= target, lo, hi)  # the cue alone is the teacher on that type
    at_hi = np.where(at_lo >= target, at_lo, at_hi)
    for _ in range(steps):
        mid = (lo + hi) / 2
        got = count(mid)
        below = got < target
        lo, at_lo = np.where(below, mid, lo), np.where(below, got, at_lo)
        hi, at_hi = np.where(below, hi, mid), np.where(below, at_hi, got)
    nearer = np.abs(at_hi - target) <= np.abs(at_lo - target)
    return np.where(nearer, hi, lo), np.where(nearer, at_hi, at_lo)


def save_ns(ns: dict[str, dict[str, float]], *, host: bool | None = None) -> None:
    """The solved light per route and type beside its level and rule; `host` the launch verdict."""
    path = Path(NS_FILE)
    kept = json.loads(path.read_text()) if host is not None and path.exists() else {}
    kept |= {"level": REST_LEVEL, "rule": plasticity.rule_hash(), "ns": ns,
             "boundary": learning.BOUNDARY, "rest_context": learning.REST_CONTEXT}
    if host is not None:
        kept["host"] = host
    Path(NS_FILE).write_bytes(json.dumps(kept, indent=1).encode())


def load_ns(*, missing_ok: bool = False) -> dict | None:
    """NS_FILE's contents, checked against the level and the rule; None where none is saved."""
    path = Path(NS_FILE)
    if not path.exists():
        if missing_ok:
            return None
        msg = f"{NS_FILE} is missing: run --blocks calibrate first"
        raise ValueError(msg)
    got = json.loads(path.read_text())
    if (got.get("level") != REST_LEVEL or got.get("rule") != plasticity.rule_hash()
            or got.get("boundary") != learning.BOUNDARY
            or got.get("rest_context") != learning.REST_CONTEXT):
        msg = f"{NS_FILE} is stale: run --blocks calibrate again"
        raise ValueError(msg)
    return got


def pulse_table(runner: benchmark.Runner, types: Sequence[str]) -> pd.DataFrame:
    """The last trial's DAN reads per type: spikes per cell on each pulse."""
    got = runner.dan_frame()
    pulses = [f"pulse{k + 1}" for k in range(PULSES)]
    return got[got.type.isin(types)].groupby("type")[pulses].mean().loc[list(types)]


def calibrate_route(  # noqa: PLR0913 - the graph, the circuit, the rules, the brains, the codes, the glomeruli, the route
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int,
    code: benchmark.Codes, named: set[str], route: str,
) -> tuple[learning.Bounds, list[dict]]:  # fmt: skip
    """One route's light per outcome and type on the frozen twin after the run-in."""
    arm = Arm(f"calibrate {route}", REST_LEVEL, plasticity.RULE, ("adversarial",), route=route)
    table, run_circ = benchmark.configured(circ, arm)
    rows: learning.Bounds = []
    out = []
    with operating.routes(table):
        comp = learning.comps(c, run_circ)
        rule = benchmark.rule_at(comp, seeds, plasticity.RULE, frozen=True)
        runner = benchmark.individuals(run_circ, p, rule, benchmark.cues(run_circ, named, code),
                                       seeds, 0, arm.name)  # fmt: skip
        runner.mark()
        for outcome, types in OUTCOMES.items():
            cue = A if outcome == "reward" else B
            runner.dans = run_circ.sub.select(list(types))

            def read(x: np.ndarray, cue: str = cue, outcome: str = outcome,
                     types: tuple[str, ...] = types) -> pd.DataFrame:  # fmt: skip
                runner.brain.restore(runner.snapshot)
                runner.trials, runner.dan_rows = runner.pre_trials, []
                runner.teacher = dict(zip(types, (float(v) for v in x), strict=True))
                runner.trial(cue, "pairing", FORWARD_MS, cells=code.cells[cue], fine=True,
                             stream=f"calibrate {outcome}", whole=False, label=outcome,
                             outcome=outcome)  # fmt: skip
                return pulse_table(runner, types)

            ns, _ = solve_ns(lambda x, read=read: read(x).pulse1.to_numpy(), len(types))
            confirm, alone = read(ns), read(np.zeros(len(types)))
            for k, t in enumerate(types):
                first = float(confirm.loc[t, "pulse1"])
                out.append({"route": route, "outcome": outcome, "type": t, "ns": float(ns[k]),
                            "cells": int((run_circ.sub.neurons.type.to_numpy()[runner.dans] == t)
                                         .sum()),
                            **{f"{q} at ns": float(confirm.loc[t, q]) for q in confirm.columns},
                            **{f"{q} cue alone": float(alone.loc[t, q])
                               for q in alone.columns}})  # fmt: skip
                rows.append(
                    (
                        f"calibrate {route}, {t}: the light {ns[k]:.5g} nS delivers "
                        f"{first:.3f} spikes per cell on the first pulse, {TARGET} within "
                        f"{learning.DELIVERED}",
                        abs(first - TARGET) <= learning.DELIVERED,
                    )
                )
                if ns[k] == 0.0:
                    rows.append((f"calibrate {route}, {t}: the cue alone delivers "
                                 f"{alone.loc[t, 'pulse1']:.3f} on the first pulse, so the cue "
                                 "is the teacher on that route", True))  # fmt: skip
    return rows, out


def calibrate_block(  # noqa: PLR0913 - the graph, the circuit, the rules, the brains, the codes, the glomeruli
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int,
    code: benchmark.Codes, named: set[str],
) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """`ns` per route and DAN type: the light whose first pulse delivers TARGET on the twin."""
    # At the stream's operating point under the pairing's own cue; the train's decline held out.
    print(f"\n== calibrate: the light per DAN type and route by bisection over {NS_BRACKET} nS, "
          f"{BISECTIONS} halvings on one keyed raster, the first pulse at Hige S2D's {TARGET} "
          f"spikes per cell within {learning.DELIVERED}; the frozen twin at the rest, level "
          f"{REST_LEVEL:g}, TONIC, {seeds} individuals")  # fmt: skip
    rows: learning.Bounds = []
    tables = []
    for route in loop.RECEPTORS:
        got, table = calibrate_route(c, circ, p, seeds, code, named, route)
        rows += got
        tables += table
    table = pd.DataFrame(tables)
    print("the light per route, outcome and type, and the delivered count per cell per pulse "
          "across the train at that light and under the cue alone:")  # fmt: skip
    learning.show(table.set_index(["route", "outcome", "type"]), 3)
    print(f"Hige S2A across the train, held out: {TRAIN}; a constant conductance is a declared "
          "reduction of ChR2's kinetics, so the train's decline is its limit")  # fmt: skip
    rows.append(("calibrate: Hige S2A's decline across the train, 13.3 to 9.9 spikes per pulse, "
                 "needs ChR2's desensitization, an operation the constant conductance lacks",
                 learning.UNSUPPORTED))  # fmt: skip
    save_ns({r: dict(zip(g.type, g.ns, strict=True)) for r, g in table.groupby("route")})
    return rows, table


# The arms.


def light_arm(route: str, ns: dict[str, dict[str, float]]) -> Arm:
    return Arm(f"autonomous, {route}", REST_LEVEL, plasticity.RULE, benchmark.BOTH, route=route,
               teacher=ns[route])  # fmt: skip


def arms(ns: dict[str, dict[str, float]]) -> list[Arm]:
    """The eight arms: clamp and light per route at the rest, M2-both at 9R's level, the bracket."""
    out = []
    for route in loop.RECEPTORS:
        out += [Arm(f"clamped, {route}", REST_LEVEL, plasticity.RULE, benchmark.BOTH, route=route),
                light_arm(route, ns)]  # fmt: skip
    for route in loop.RECEPTORS:
        out.append(Arm(f"autonomous, {route}, M2", M2_LEVEL, M2_BOTH, benchmark.BOTH, route=route,
                       teacher=ns[route]))  # fmt: skip
    for route in loop.RECEPTORS:
        out.append(Arm(f"autonomous, {route}, bracket", BRACKET_LEVEL, plasticity.RULE,
                       benchmark.BOTH, route=route, teacher=ns[route]))  # fmt: skip
    return out


# The launches.


def launch_block(  # noqa: PLR0913 - the graph, the circuit, the rules, the brains, the codes, the glomeruli, the light
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int,
    code: benchmark.Codes, named: set[str], ns: dict[str, dict[str, float]],
) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """19A's launch block under the light on each route, the loop's reads per launch length."""
    # MBON05's charge and spikes, the teaching signal, the dose and A's cued strength at 2 ms,
    # 10 ms and the stream path.
    rows: learning.Bounds = []
    frames = []
    col = plasticity.COMPARTMENTS.index(conditioning.GAMMA4)
    ref = benchmark.LAUNCH[0][0]
    for route in loop.RECEPTORS:
        arm = light_arm(route, ns)
        got, df = benchmark.launch_block(c, circ, p, seeds, code, named, arm)
        rows += [(f"{route}: {name}", ok) for name, ok in got]
        _, run_circ = benchmark.configured(circ, arm)
        comp = learning.comps(c, run_circ)
        dans = run_circ.sub.select(list(OUTCOMES["reward"])).size
        primary = df[(df.output == PRIMARY) & (df.role == "output")]
        per = primary.groupby(["phase", "arm"])[["charge_pc", "spikes", "per_pulse", "roi"]].mean()
        pairing = per.loc["pairing"].copy()
        pairing["g4_dose"] = (pairing.per_pulse * dans * PULSES
                              * comp.dose[comp.label == col].mean())  # fmt: skip
        cv = float(primary[(primary.arm == ref) & (primary.phase == "pairing")].charge_pc.std()
                   / pairing.charge_pc[ref])  # fmt: skip
        print(f"the pairing's read per launch length, {route} route: {PRIMARY}'s charge and "
              "spikes, the teaching signal per cell per pulse, the cued gamma-4 strength and "
              "the gamma-4 dose:")  # fmt: skip
        learning.show(pairing, 6)
        for name, _, _ in benchmark.LAUNCH[1:]:
            charge = abs(pairing.charge_pc[name] / pairing.charge_pc[ref] - 1)
            spikes = abs(pairing.spikes[name] - pairing.spikes[ref])
            teach = abs(pairing.per_pulse[name] / pairing.per_pulse[ref] - 1)
            dose = abs(pairing.g4_dose[name] / pairing.g4_dose[ref] - 1)
            rows += [
                (f"{route}: launch {name}: {PRIMARY} charge within the {ref} trial CV {cv:.3g}, "
                 f"relative gap {charge:.3g}", charge <= cv),
                (f"{route}: launch {name}: {PRIMARY} spikes within one of {ref}, gap "
                 f"{spikes:.3g}", spikes <= 1.0),
                (f"{route}: launch {name}: the teaching signal within {teaching.CONVERGE:g} of "
                 f"{ref}, relative gap {teach:.3g}", teach <= teaching.CONVERGE),
                (f"{route}: launch {name}: the gamma-4 dose within {teaching.CONVERGE:g} of {ref}, "
                 f"relative gap {dose:.3g}", dose <= teaching.CONVERGE),
            ]  # fmt: skip
        frames.append(df.assign(route=route))
    stream = benchmark.LAUNCH[-1][0]
    host = not all(
        ok for name, ok in rows if f"launch {stream}" in name and ok != learning.UNSUPPORTED
    )
    print(f"\nthe stream path {'does not converge' if host else 'converges'} under the light; "
          f"the stream runs on {f'the host at {ref}' if host else 'the kernel'}")  # fmt: skip
    save_ns(load_ns()["ns"], host=host)
    return rows, pd.concat(frames, ignore_index=True)


# The reads.


def doses(comp: plasticity.Compartments, counts: pd.Series) -> dict[str, float]:
    """Per compartment, the dose in pulse units a read's DAN spikes injected on a typical KC row."""
    # Each cell's spikes times its mean per-spike increment on that compartment.
    out = np.zeros(len(plasticity.COMPARTMENTS))
    for cell, n in counts.items():
        j = comp.dan_of[int(cell)]
        if j < 0 or not n:
            continue
        own = slice(comp.ptr[j], comp.ptr[j + 1])
        label, dose = comp.label[own], comp.dose[own]
        for q in np.unique(label):
            out[q] += n * dose[label == q].mean()
    return {name: float(out[k]) for k, name in enumerate(plasticity.COMPARTMENTS)}


def sequence(  # noqa: PLR0913 - the graph, the circuit, the brains, the codes, the glomeruli and the arm's settings
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int,
    code: benchmark.Codes, named: set[str], route: str, teacher: dict[str, float] | None,
    silenced: str, resistance: str = "anatomy rule",
) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """READS from one naive state: the DAN reads per cell and each read's write with its dose."""
    # The context fork reads A acquired again from the same state under the context odour.
    keys = {"route": route, "teacher": "clamped" if teacher is None else "autonomous",
            "silenced": silenced, "resistance": resistance}  # fmt: skip
    name = ", ".join(f"{k} {v}" if k != "teacher" else v for k, v in keys.items())
    arm = Arm(name, REST_LEVEL, plasticity.RULE, ("adversarial",), route=route, teacher=teacher)
    table, run_circ = benchmark.configured(circ, arm)
    quiet = run_circ.sub.select(list(SILENCED[silenced]))
    if quiet.size:
        run_circ = run_circ._replace(sub=run_circ.sub.silenced(quiet))
    _, _, context = benchmark.draw()
    drive = kenyon.odour_stimulus(
        circ.sub, named, context, 0.0, representation.protocol("turner") + benchmark.CONTEXT_DECADES
    )
    w_star = learning.resting_measurement()["w_star"]
    writes = []
    with (
        operating.routes(table),
        conditioning.resistance(("type", PRIMARY), RESISTANCES[resistance]),
    ):
        comp = learning.comps(c, run_circ)
        rule = benchmark.rule_at(comp, seeds, plasticity.RULE)
        runner = benchmark.individuals(run_circ, p, rule, benchmark.cues(run_circ, named, code),
                                       seeds, 0, name, teacher=teacher)  # fmt: skip
        runner.per_cell = True
        runner.dans = run_circ.sub.select(list(OUTCOMES["reward"]))

        def read(label: str, key: str, phase: str, outcome: str | None) -> None:
            w0 = runner.brain.rule.w.copy()
            runner.trial(key, phase, FORWARD_MS if phase == "pairing" else None,
                         cells=code.cells[key], fine=True, stream=f"responses {key} {phase}",
                         label=label, outcome=outcome or "none")  # fmt: skip
            change = np.log(np.maximum(runner.brain.rule.w, np.finfo(float).tiny) / w0)
            got = runner.dan_frame()
            got = got[(got.label == label) & (got.cell >= 0)]
            dose = doses(comp, got.groupby("cell")["read"].sum() / seeds)
            writes.append({"label": label, "cue": key, "phase": phase,
                           "g4 before": float(benchmark.written(run_circ, w0, code.cells[key],
                                                                PRIMARY).mean()),
                           "rest": w_star,
                           **{f"{t} write": float(benchmark.written(run_circ, change,
                                                                     code.cells[key], t).mean())
                              for t in benchmark.WRITES},
                           **{f"dose {k}": v for k, v in dose.items()}})  # fmt: skip

        for label, key, phase, outcome in READS:
            if label == "A acquired":  # the context fork: the same read under the context odour
                runner.mark()
                runner.context = drive
                read(CONTEXT, key, phase, outcome)
                runner.context = None
                runner.brain.restore(runner.snapshot)
                runner.trials = runner.pre_trials
            read(label, key, phase, outcome)
    keys["censored"] = bool(runner.frame().censored.any())
    return runner.dan_frame().assign(**keys), pd.DataFrame(writes).assign(**keys)


def per_read(dans: pd.DataFrame) -> pd.DataFrame:
    """Per arm, read and type: spikes per cell in the cue, pulse and reward windows."""
    # The type rows alone.
    got = dans[dans.cell < 0].copy()
    got["per_pulse"] = got[[f"pulse{k + 1}" for k in range(PULSES)]].mean(axis=1)
    return got.groupby([*ARM_KEYS, "label", "type"], sort=False)[
        ["cue", "per_pulse", "omission"]].mean()  # fmt: skip


def responses_table(reads: pd.DataFrame) -> pd.DataFrame:
    """Per arm and type: the cue's, outcome's and omission's move across A's acquisition."""
    # Each arm's less the all-silenced arm's on the same route and teacher, the drift control.
    at = reads.reset_index()
    keys = [*ARM_KEYS, "type"]

    def move(after: str, before: str, column: str) -> pd.Series:
        wide = at.pivot_table(index=keys, columns="label", values=column)
        return wide[after] - wide[before]

    out = pd.DataFrame({"cue": move("A acquired", "A naive", "cue"),
                        "outcome": move("A reward again", "A reward", "per_pulse"),
                        "omission": move("A acquired", "A naive", "omission"),
                        "context": move(CONTEXT, "A acquired", "cue")})  # fmt: skip
    drift = out.xs("all three", level="silenced")
    idx = out.index.droplevel("silenced")
    for column in ("cue", "outcome", "omission"):
        out[f"{column} through feedback"] = (out[column].to_numpy()
                                             - drift[column].reindex(idx).to_numpy())  # fmt: skip
    return out


def signs(writes: pd.DataFrame, route: str, teacher: str) -> learning.Bounds:
    """The three declared signs on one arm's writes, the none-silenced sequence."""
    w = writes[(writes.route == route) & (writes.teacher == teacher) & (writes.silenced == "none")
               & (writes.resistance == "anatomy rule")].set_index("label")  # fmt: skip
    g4, g1 = w[f"{PRIMARY} write"], w["MBON11 write"]
    before, rest = w["g4 before"]["A acquired"], w.rest["A acquired"]
    toward = np.sign(g4["A acquired"]) == np.sign(rest - before) and g4["A acquired"] != 0
    name = f"responses {teacher}, {route}"
    return [
        (f"{name}: after acquisition the reward writes {g4['A reward again']:+.5f} on A's cued "
         f"gamma-4 strength, smaller than the naive pairing's {g4['A reward']:+.5f}",
         bool(abs(g4["A reward again"]) < abs(g4["A reward"]))),
        (f"{name}: an omission moves A's cued gamma-4 strength {g4['A acquired']:+.5f} toward the "
         f"rest {rest:.4f} from {before:.4f}, or writes an opposing trace in gamma-1/pedc, "
         f"{g1['A acquired']:+.5f}", bool(toward) or bool(g1["A acquired"] < 0)),
        (f"{name}: the lure's write after A, {g4['lure after A']:+.5f}, is smaller than A's own "
         f"{g4['A acquired']:+.5f}", bool(abs(g4["lure after A"]) < abs(g4["A acquired"]))),
    ]  # fmt: skip


def responses_block(  # noqa: PLR0913 - the graph, the circuit, the rules, the brains, the codes, the glomeruli, the light
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int,
    code: benchmark.Codes, named: set[str], ns: dict[str, dict[str, float]],
) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """Cue, outcome, omission and feedback reads per DAN type before and after A's reward."""
    # Both routes and teachers, the MBON05-blocked and all-blocked forks, MBON05 at Hafez's
    # resistance; every read with its write and dose, the three signs. The DAN reads are the table.
    print(f"\n== responses: {[r[0] for r in READS]} and the context fork from one naive state, "
          f"level {REST_LEVEL:g}, TONIC, {seeds} individuals, keyed rasters; the DAN types "
          f"{benchmark.DAN_TYPES} read per cell; A's reward only under the welfare "
          "policy")  # fmt: skip
    dans, writes = [], []
    for route in loop.RECEPTORS:
        forks = [(None, "none", "anatomy rule"),
                 *((ns[route], s, "anatomy rule") for s in SILENCED),
                 (ns[route], "none", "Hafez 2023")]  # fmt: skip
        for teacher, silenced, resistance in forks:
            got, wrote = sequence(c, circ, p, seeds, code, named, route, teacher, silenced,
                                  resistance)  # fmt: skip
            dans.append(got)
            writes.append(wrote)
    dans, writes = pd.concat(dans, ignore_index=True), pd.concat(writes, ignore_index=True)
    reads = per_read(dans)
    print("\nthe DAN reads per arm, read and type: spikes per cell in the cue window, per pulse "
          f"over the burst, and in the reward's window {benchmark.OMISSION} ms:")  # fmt: skip
    for key, got in reads.groupby(ARM_KEYS, sort=False):
        print(
            "  "
            + ", ".join(
                f"{k} {v}" if k != "teacher" else v for k, v in zip(ARM_KEYS, key, strict=True)
            )
            + ":"
        )
        learning.show(got.reset_index().pivot_table(index="label", columns="type",
                                                    values=["cue", "per_pulse", "omission"],
                                                    sort=False), 3)  # fmt: skip
    moves = responses_table(reads)
    print("\nthe moves across A's acquisition per arm and type, and each less the all-silenced "
          "arm's, the drift control: the cue's spikes, the outcome's per pulse, the omission's, "
          "and the cue's under the context odour against none:")  # fmt: skip
    learning.show(
        moves.reset_index().pivot_table(
            index=ARM_KEYS, columns="type", values=list(moves.columns), sort=False
        ),
        4,
    )
    print("\nevery read's write per output, the strengths it started from, and the dose per "
          "compartment its DAN spikes injected, pulse units on a typical KC row:")  # fmt: skip
    cols = ["g4 before", *(f"{t} write" for t in benchmark.WRITES),
            *(f"dose {k}" for k in ("g4", "g1", "pedc", "g5", "g3", "g2"))]  # fmt: skip
    learning.show(writes.set_index([*ARM_KEYS, "label"])[cols], 5)
    rows: learning.Bounds = []
    for route in loop.RECEPTORS:
        rows += signs(writes, route, "autonomous")
        rows += [
            (f"{name} [the clamp, reported]", True) for name, _ in signs(writes, route, "clamped")
        ]
    g5 = moves.xs(("autonomous", "none", "anatomy rule"),
                  level=("teacher", "silenced", "resistance")).omission  # fmt: skip
    g5 = {r: round(float(v), 4) for (r, t), v in g5.items() if t == "PAM01"}
    rows += [(f"responses: PAM01's omission response, Felsenberg's gamma-5 read, per route {g5} "
              "spikes per cell; the readout has no gamma-5 output, MBON-gamma5beta'2a is outside "
              "it, so the trace reaches no behaviour here: the missing readout is step 18's",
              learning.UNSUPPORTED),
             ("responses: no run censored", not bool(writes.censored.any()))]  # fmt: skip
    writes.to_parquet(WRITES_FILE, index=False)
    return rows, dans


# The stream.


def paired(dans: pd.DataFrame) -> pd.DataFrame:
    """Per label and DAN type: the live individual's spikes per cell less its twin's."""
    # The learning-dependent change of the teacher on the cue window, per pulse and the omission.
    got = dans[dans.cell < 0].copy()
    got["per_pulse"] = got[[f"pulse{k + 1}" for k in range(PULSES)]].mean(axis=1)
    cols = ["cue", "per_pulse", "omission"]
    keys = ["label", "phase", "trial", "seed", "type"]
    diff = got[~got.twin].set_index(keys)[cols] - got[got.twin].set_index(keys)[cols]
    return diff.reset_index().groupby(["trial", "label", "phase", "type"])[cols].mean().droplevel(0)


def budgets(c: connectome.Connectome, circ: conditioning.Circuit, arm: Arm, wall: float) -> dict:
    _, run_circ = benchmark.configured(circ, arm)
    comp = learning.comps(c, run_circ)
    rule = Rule.new(comp, 1, "wt", arm.rule)
    return {"learner": arm.name, "allocated": rule.states, "bytes": rule.nbytes,
            "independent": interference.drivers(comp), "wall_s": wall}  # fmt: skip


def stream_arm(  # noqa: PLR0913 - the graph, the circuit, the rules, the brains, the codes, the glomeruli, the arm, the cache
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int,
    code: benchmark.Codes, named: set[str], arm: Arm, readouts: dict,
) -> tuple[learning.Bounds, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:  # fmt: skip
    """One arm on the stream: its rows and criteria, reads, DAN reads, summary and budgets."""
    load, novel, _ = benchmark.draw()
    started = time.perf_counter()
    rows, reads, _naive, dans = benchmark.network(c, circ, p, seeds, arm, code, named, readouts)
    wall = time.perf_counter() - started
    summary = benchmark.summary(reads, load, novel)
    rows += benchmark.criteria(arm.name, summary, arm.sections)
    twin = paired(dans).reset_index()
    print(f"live minus twin DAN spikes per cell per episode, {arm.name}: the cue window, per "
          "pulse over the burst, the reward's window:")  # fmt: skip
    learning.show(
        twin[twin.phase == "pairing"].pivot_table(
            index="label", columns="type", values=["cue", "per_pulse", "omission"], sort=False
        ),
        3,
    )
    print(f"live minus twin on the tests, {arm.name}: the reward's window under the cue alone:")
    learning.show(
        twin[twin.phase == "test"].pivot_table(
            index="label", columns="type", values="omission", sort=False
        ),
        3,
    )
    print(f"{arm.name}: wall {wall:.0f}s")
    sys.stdout.flush()
    return rows, reads, dans, summary.assign(learner=arm.name), budgets(c, circ, arm, wall)


def omission_signal(dans: pd.DataFrame, chosen: Sequence[Arm]) -> tuple[learning.Bounds, str]:
    """Per arm, live minus twin in the reward's window under the trained cue alone."""
    # The first autonomous arm whose reward DANs fall below the naive teacher's is named.
    at = dans[(dans.label == "A acquired") & (dans.cell < 0)]
    first = None
    print("the omission signal per arm: live minus twin spikes per cell in the reward's window "
          "under the trained cue alone, A acquired:")  # fmt: skip
    for arm in chosen:
        got = paired(at[at.learner == arm.name]).omission.droplevel(["label", "phase"])
        print(f"  {arm.name}: " + ", ".join(f"{t} {v:+.3f}" for t, v in got.items()))
        if (
            first is None
            and arm.teacher is not None
            and bool((got.reindex(OUTCOMES["reward"]) < 0).all())
        ):
            first = arm.name
    return [(f"stream: the first autonomous arm with an omission signal, the reward's DANs below "
             f"the naive teacher under the trained cue alone: {first or 'none'}",
             first is not None)], first or "none"  # fmt: skip


def stream_block(  # noqa: PLR0913 - the graph, the circuit, the rules, the brains, the codes, the glomeruli, the light
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int,
    code: benchmark.Codes, named: set[str], ns: dict[str, dict[str, float]],
) -> tuple[learning.Bounds, dict[str, pd.DataFrame]]:  # fmt: skip
    """The eight arms on 19A's schedule, each against its twin, with the engine check."""
    # 19A's metrics, the episodes as delivered, live minus twin DAN counts per episode, the
    # budgets.
    host = bool(load_ns().get("host", False))
    print(f"\n== stream: the eight arms on 19A's schedule, {seeds} individuals and their twins, on "
          + (f"the host at {benchmark.LAUNCH[0][0]}, since the launches did not converge" if host
             else "the kernel"))  # fmt: skip
    was = parallel.RULE_ON_DEVICE, benchmark.LAUNCH_MS
    benchmark.LAUNCH_MS = benchmark.LAUNCH[0][1] if host else None
    if host:
        parallel.RULE_ON_DEVICE = False
    rows: learning.Bounds = []
    reads, dans, summaries, budget, readouts = [], [], [], [], {}
    try:
        for arm in arms(ns):
            got, table, dan_reads, summary, cost = stream_arm(c, circ, p, seeds, code, named, arm,
                                                              readouts)  # fmt: skip
            rows += got
            reads.append(table)
            dans.append(dan_reads)
            summaries.append(summary)
            budget.append(cost)
    finally:
        parallel.RULE_ON_DEVICE, benchmark.LAUNCH_MS = was
    reads, dans = pd.concat(reads, ignore_index=True), pd.concat(dans, ignore_index=True)
    table, budget = pd.concat(summaries, ignore_index=True), pd.DataFrame(budget)
    print("\nevery arm on one definition: the value, then its 95% interval over individuals:")
    learning.show(table.pivot_table(index="metric", columns="learner", values="value",
                                    sort=False), 3)  # fmt: skip
    learning.show(table.pivot_table(index="metric", columns="learner", values=["lo", "hi"],
                                    sort=False), 2)  # fmt: skip
    print("the three budgets per arm: allocated state, independent adaptive state, bytes, wall:")
    learning.show(budget, 1)
    m0 = pd.read_parquet(selection.M0_SUMMARY)
    m0 = m0[m0.learner == "candidate"].set_index("metric").value
    clamp = table[table.learner == "clamped, inhibitory"].set_index("metric").value
    gap = (clamp - m0.reindex(clamp.index)).abs()
    gap = gap[np.isfinite(gap)]
    rows.append((f"stream: the clamped inhibitory arm reproduces 19A's bundled stream within "
                 f"{ENGINE_TOL:g} on every metric, the largest gap {gap.max():.2e} on "
                 f"{gap.idxmax()}", bool(gap.max() <= ENGINE_TOL)))  # fmt: skip
    by = budget.set_index("learner")[["allocated", "independent", "bytes"]]
    rows += [(f"stream: the teacher adds no state, the autonomous {route} arm's budgets equal its "
              "clamp's", by.loc[f"autonomous, {route}"].equals(by.loc[f"clamped, {route}"]))
             for route in loop.RECEPTORS]  # fmt: skip
    got, _ = omission_signal(dans, arms(ns))
    return rows + got, {"reads": reads, "summary": table, "dans": dans, "budget": budget}


# The diagnostics.


def feedback_table(values: pd.DataFrame, writes: pd.DataFrame,
                   metrics: Sequence[str]) -> dict[str, float]:  # fmt: skip
    """The light against the clamp at fixed induction, and the reward's write, MBON05 blocked."""
    # Returns the move of the reward's write per route.
    print("\n1. feedback: the light against the clamp at fixed induction, and the reward's write "
          "with MBON05 release-blocked against none, per route:")  # fmt: skip
    learning.show(values.loc[[f"{t}, {r}" for r in loop.RECEPTORS
                              for t in ("clamped", "autonomous")], metrics], 3)  # fmt: skip
    own = writes[(writes.resistance == "anatomy rule") & (writes.teacher == "autonomous")]
    write = own.pivot_table(index=["route", "label"], columns="silenced",
                            values=f"{PRIMARY} write", sort=False)  # fmt: skip
    learning.show(write[write.index.get_level_values("label").isin(
        ["A reward", "A acquired", "A reward again"])], 5)  # fmt: skip
    return {f"feedback, {r}": float(write.loc[(r, "A reward"), PRIMARY]
                                    - write.loc[(r, "A reward"), "none"])
            for r in loop.RECEPTORS}  # fmt: skip


def induction_table(  # noqa: PLR0913 - the graph, the circuit, the rules, the brains, the codes, the glomeruli, the light, the tables
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int,
    code: benchmark.Codes, named: set[str], ns: dict[str, dict[str, float]], values: pd.DataFrame,
    metrics: Sequence[str],
) -> tuple[dict[str, float], pd.DataFrame]:  # fmt: skip
    """M2-both against the rule under the light, and A's reward episode's write by group."""
    print("\n2. induction selectivity: M2-both against the rule under the light, and A's reward "
          "episode's write by group, the weak responders beside the called cells and the "
          "lure:")  # fmt: skip
    learning.show(values.loc[[f"autonomous, {r}{s}" for r in loop.RECEPTORS
                              for s in ("", ", M2")], metrics], 3)  # fmt: skip
    net = selection.Network(circ, p, code, named, seeds)
    groups = []
    for route in loop.RECEPTORS:
        for name, rule, level in (("rule", plasticity.RULE, REST_LEVEL),
                                  ("M2-both", M2_BOTH, M2_LEVEL)):  # fmt: skip
            got = selection.episode(c, net, rule, level, route=route, teacher=ns[route])
            groups.append(got.assign(route=route, induction=name))
    groups = pd.concat(groups, ignore_index=True)
    wide = groups.pivot_table(index=["route", "induction", "output"], columns="group",
                              values="write", sort=False)  # fmt: skip
    wide["weak of called"] = (wide.weak / wide.called).abs()
    learning.show(wide, 4)
    return {f"induction, {r}": float(wide.loc[(r, "M2-both", PRIMARY), "called"]
                                     - wide.loc[(r, "rule", PRIMARY), "called"])
            for r in loop.RECEPTORS}, groups  # fmt: skip


def context_table(responses: pd.DataFrame,
                  writes: pd.DataFrame) -> tuple[dict[str, float], pd.Series]:  # fmt: skip
    """A's DAN pattern under the reduced context odour against none, per cell."""
    print("\n3. context representation: A's DAN pattern under the reduced context odour against "
          "none, per cell, the light on each route with nothing silenced:")  # fmt: skip
    own = (
        (responses.teacher == "autonomous")
        & (responses.silenced == "none")
        & (responses.resistance == "anatomy rule")
    )
    cells = responses[own & (responses.cell >= 0)]
    wide = cells.pivot_table(index=["route", "type", "cell", "seed"], columns="label", values="cue")
    gap = (wide[CONTEXT] - wide["A acquired"]).groupby(level=["route", "type"])
    context = gap.agg(mean="mean", largest=lambda x: float(np.abs(x).max()))
    learning.show(context, 4)
    w = writes[(writes.teacher == "autonomous") & (writes.silenced == "none")
               & (writes.resistance == "anatomy rule")].set_index(["route", "label"])  # fmt: skip
    return ({f"context, {r}": float(w.loc[(r, CONTEXT), f"{PRIMARY} write"]
                                    - w.loc[(r, "A acquired"), f"{PRIMARY} write"])
             for r in loop.RECEPTORS},
            context.largest.groupby(level="route").max())  # fmt: skip


def calibration_table(values: pd.DataFrame, writes: pd.DataFrame, responses: pd.DataFrame,
                      metrics: Sequence[str]) -> dict[str, float]:  # fmt: skip
    """The light at 13A's level against the rest's, and MBON05 at Hafez's resistance."""
    print("\n4. output calibration: the light at 13A's level against the rest's, and the reward's "
          f"write and the DAN reads with {PRIMARY} at Hafez's {RESISTANCES['Hafez 2023']:g} MOhm "
          "against the anatomy rule:")  # fmt: skip
    learning.show(values.loc[[f"autonomous, {r}{s}" for r in loop.RECEPTORS
                              for s in ("", ", bracket")], metrics], 3)  # fmt: skip
    own = writes[(writes.teacher == "autonomous") & (writes.silenced == "none")]
    hafez = own.pivot_table(index=["route", "label"], columns="resistance",
                            values=f"{PRIMARY} write", sort=False)  # fmt: skip
    learning.show(hafez[hafez.index.get_level_values("label").isin(
        ["A naive", "A reward", "A acquired", "A reward again"])], 5)  # fmt: skip
    at = per_read(responses).xs(("autonomous", "none"), level=("teacher", "silenced")).reset_index()
    learning.show(
        at[at.label.isin(["A reward", "A reward again"])].pivot_table(
            index=["route", "label", "type"], columns="resistance", values="per_pulse"
        ),
        3,
    )
    return {f"output calibration, {r}": float(hafez.loc[(r, "A reward"), "Hafez 2023"]
                                              - hafez.loc[(r, "A reward"), "anatomy rule"])
            for r in loop.RECEPTORS}  # fmt: skip


def diagnose_block(  # noqa: PLR0913 - the graph, the circuit, the rules, the brains, the codes, the glomeruli, the light, the tables
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int,
    code: benchmark.Codes, named: set[str], ns: dict[str, dict[str, float]],
    tables: dict[str, pd.DataFrame],
) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """The four diagnostics of rewriting, each its own table and its own quantity, unranked."""
    summary = tables.get("summary")
    if summary is None:
        summary = pd.read_parquet("data/teacher-14-summary.parquet")
    responses = tables.get("responses")
    if responses is None:
        responses = pd.read_parquet("data/teacher-14-responses.parquet")
    writes = pd.read_parquet(WRITES_FILE)
    values = summary.pivot_table(index="learner", columns="metric", values="value", sort=False)
    metrics = ["acquisition", "discrimination", "lure", "sparing", "extinction", "recovery",
               "novel lures"]  # fmt: skip
    print("\n== diagnose: continued rewriting taken apart, each diagnostic its own table")
    moved = feedback_table(values, writes, metrics)
    got, groups = induction_table(c, circ, p, seeds, code, named, ns, values, metrics)
    moved |= got
    got, largest = context_table(responses, writes)
    moved |= got
    moved |= calibration_table(values, writes, responses, metrics)
    # Four sensitivities on four quantities: a rewarded write with MBON05 blocked, a called-cell
    # write 9R matched by construction, a cue-only read, and a rewarded write at another
    # resistance. Their sizes do not rank the mechanisms (research-review-2026-09-19.md).
    moves = pd.Series(moved).rename("move of A's reward write, log strength, its own quantity")
    moves.index.name = "diagnostic"
    print("\nthe four sensitivities, each on its own quantity and intervention size, unranked:")
    learning.show(moves.to_frame(), 5)
    rows: learning.Bounds = [
        ("diagnose: four sensitivities on four quantities, unranked: "
         + ", ".join(f"{k} {v:+.5f}" for k, v in moves.items()), True),
        *((f"diagnose: context, {route}: A's DAN pattern under the context odour differs from "
           f"none by {x:g} spikes per cell at most; "
           + ("identical, the named absence of a context pathway, step 16's" if x <= CONTEXT_TOL
              else "the odour's own drive of MBON05 on this route, not a context pathway"),
           True) for route, x in largest.items()),
    ]  # fmt: skip
    return rows, groups


# The report.


def identity_of(circ: conditioning.Circuit, p: Params, name: str, ns: dict | None) -> None:
    learning.identity(circ, p, plasticity.RULE, block=name, level=REST_LEVEL, frame=kenyon.FRAME,
                      teacher="light on every cell of the outcome's types over each pulse's "
                              f"{benchmark.GEOMETRY.burst_ms:g} ms",
                      ns=ns, routes=list(loop.RECEPTORS), tonic=learning.tonic_identity(),
                      boundary=learning.BOUNDARY,
                      m2_both=M2_HASH, m2_level=M2_LEVEL, bracket_level=BRACKET_LEVEL,
                      gustatory=f"unsupported: no GRN route above {ROUTE_SHARE:.0%} within "
                                f"{HOPS} synapses")  # fmt: skip


BLOCKS = ("census", "calibrate", "launch", "responses", "stream", "diagnose")


def main(seeds: int = benchmark.SEEDS, only: Sequence[str] | None = None) -> int:
    """Every block under the identity; nonzero on a miss or a failed block."""
    t0 = time.perf_counter()
    c = connectome.load()
    p = reflexes.PARAMS
    sub, _, _ = kenyon.mushroom_body(c)
    rows: learning.Bounds = []
    tables: dict[str, pd.DataFrame] = {}
    wanted = BLOCKS if only is None else tuple(only)
    with loop.hige_preparation():
        circ = conditioning.circuit(c, outputs=tuple(benchmark.READOUT),
                                    dans=OUTCOMES["reward"], sub=sub)  # fmt: skip
        named = kenyon.glomeruli(c)
        code = benchmark.codes(circ.sub, p) if set(wanted) - {"census"} else None
        blocks = {
            "census": lambda: census_block(c, circ, p, SEEDS),
            "calibrate": lambda: calibrate_block(c, circ, p, SEEDS, code, named),
            "launch": lambda: launch_block(c, circ, p, SEEDS, code, named, load_ns()["ns"]),
            "responses": lambda: responses_block(c, circ, p, SEEDS, code, named, load_ns()["ns"]),
            "stream": lambda: stream_block(c, circ, p, seeds, code, named, load_ns()["ns"]),
            "diagnose": lambda: diagnose_block(c, circ, p, seeds, code, named, load_ns()["ns"],
                                               tables),
        }  # fmt: skip
        for name in wanted:
            identity_of(circ, p, name, (load_ns(missing_ok=True) or {}).get("ns"))
            started = time.perf_counter()
            try:
                got, table = blocks[name]()
                rows += [(f"{name}: block ran", True), *got]
                tables |= table if isinstance(table, dict) else {name: table}
            except Exception:  # noqa: BLE001 - one block's defect must not cost the others' rows
                traceback.print_exc(file=sys.stdout)
                rows.append((f"{name}: block ran", False))
            print(f"{name} block wall {time.perf_counter() - started:.0f}s")
            sys.stdout.flush()
    for name, table in tables.items():  # a schema clash costs its own file and not the verdict
        try:
            table.to_parquet(f"data/teacher-14-{name}.parquet", index=False)
        except Exception:  # noqa: BLE001 - reported as its own failed bound
            traceback.print_exc(file=sys.stdout)
            rows.append((f"the {name} table wrote", False))
    result = learning.verdict(rows)
    print(f"\n{time.perf_counter() - t0:.0f}s; exit {result}; {learning.tally(rows)}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blocks", nargs="+", choices=BLOCKS, help="the blocks to run, in order")
    ap.add_argument("--seeds", type=int, default=benchmark.SEEDS, help="the stream's individuals")
    args = ap.parse_args()
    raise SystemExit(main(args.seeds, args.blocks))
