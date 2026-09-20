"""Step 20: membrane-generated resting activity and effective KC-to-MBON strength."""

# ruff: noqa: T201 - experimental tables are the report
from __future__ import annotations

import argparse
import contextlib
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from learn2fly import DATA
from learn2fly.build.build_huang import spike_statistics
from learn2fly.core import connectome, lif, model_identity, parallel, session
from learn2fly.learning import benchmark, conditioning, learning, loop, plasticity, teacher, teaching
from learn2fly.mushroom_body import kenyon, representation, setpoint
from learn2fly.olfaction import operating
from learn2fly.validation import heldout, physiology, reflexes

DIRECTORY = setpoint.DIRECTORY
BOUNDARY_FILE = DIRECTORY / "20-boundary.json"
INITIAL_BOUNDARY_FILE = DIRECTORY / "20-boundary-before-level.json"
LEVEL_FILE = DIRECTORY / "20-level.json"
REST_FILE = str(DIRECTORY / "20-rest.json")
STAGES = ("pins", "front", "split", "setpoint", "boundary", "result")
BLOCKS = ("boundary", "modulation", "level", "joint", "rest", "launch", "stages", "stream", "scorecard")
SECONDS, SEEDS = 5., 6
MODULATION_SECONDS = 10.
RATE_MULTIPLIERS = (.1, .3, 1., 3., 10., 100.)
CALIBRATION_SEEDS = 24
VALIDATION_SEEDS = 96
VALIDATION_SEED = 1000


def boundary(sub, table: pd.DataFrame):
    """One independent source per rated cell, with its intrinsic anatomy kept."""
    table = table.assign(sign=table.get("sign", 1))
    if table.type.duplicated().any() or not np.isfinite(table[["lambda_hz", "weight"]]).all().all():
        raise ValueError("boundary constants must be unique by type and finite")
    if (table[["lambda_hz", "weight"]] < 0).any().any():
        raise ValueError("boundary rates and weights must be nonnegative")
    if not table.sign.isin((-1, 1)).all():
        raise ValueError("boundary signs must be -1 or 1")
    at = table.set_index("type")
    cells = np.flatnonzero(sub.neurons.type.isin(at.index))
    own = at.reindex(sub.neurons.type.iloc[cells])
    k = len(cells)
    rows = sub.neurons.iloc[cells].copy()
    rows["bodyId"] = -np.arange(1, k+1) + min(0, int(sub.neurons.bodyId.min()))
    rows["type"] = "boundary_" + rows.type.astype(str)
    rows["nt"] = np.where(own.sign < 0, "gaba", "acetylcholine")
    rows["class"], rows["superclass"] = "boundary", "sensory"
    rows["spontaneous_hz"] = own.lambda_hz.to_numpy()
    rows["held_mv"] = np.nan
    neurons = pd.concat([sub.neurons, rows], ignore_index=True)
    ptr = np.r_[sub.ptr, sub.ptr[-1] + np.arange(1, k+1)].astype(np.int64)
    return connectome.Connectome(ptr, np.r_[sub.post, cells].astype(np.int32),
        np.r_[sub.weight, own.weight * own.sign].astype(np.float32), neurons,
        np.r_[sub.in_synapses, np.ones(k)], np.r_[sub.modulatory, np.zeros(k, bool)],
        sub.reference, np.r_[sub.reference_rows, sub.reference_rows[cells]])


def targets(sub, source="native"):
    names = sorted(sub.neurons.loc[sub.neurons["class"].eq("DAN"), "type"].dropna().unique())
    fallback = pd.DataFrame({"type": names, "target_hz": learning.TONIC["dan_hz"],
                             "source": "Vrontou PPL101 transferred, assumption"})
    if source == "patch":
        return pd.concat([fallback, pd.DataFrame({"type": ["MBON14"], "target_hz": [12.1],
                         "source": ["Hafez ex vivo"]})], ignore_index=True).assign(
                         fano=np.nan, fano_lo=np.nan, fano_hi=np.nan,
                         burst=np.nan, burst_lo=np.nan, burst_hi=np.nan)
    recorded = pd.read_parquet(f"{DATA}/huang-2024/baseline.parquet").rename(
        columns={"rate_hz": "target_hz"}).assign(source="Huang 2024 Fig 1")
    return pd.concat([recorded, fallback[~fallback.type.isin(recorded.type)]],
                     ignore_index=True).sort_values("type").reset_index(drop=True)


def kc_background(comp, n, ms, stims=()):
    rates = np.zeros(n)
    rates[comp.kcs] = learning.TONIC["kc_hz"]
    return [replace(s, driven=True) for s in lif.background(rates, stims, ms)] + list(stims)


def circuit(c, sub):
    return conditioning.circuit(c, sub=sub, outputs=tuple(benchmark.READOUT), dans=teacher.TEACHERS)


def measured(graph, p, names, comp, stims=(), seeds=SEEDS, *, burst=True, seed_start=0, seconds=SECONDS):
    stims = kc_background(comp, graph.n, seconds*1000, stims)
    jobs = [lif.Job(graph, p, seconds*1000, stims, seed)
            for seed in range(seed_start, seed_start+seeds)]
    got = parallel.run_many(jobs)
    if any(s.censored for s in got):
        raise ValueError("boundary trial censored")
    all_counts = np.array([np.bincount(s.neuron[(s.t_ms >= 0) & (s.t_ms < seconds*1000)],
                                      minlength=graph.n) for s in got])
    rows = []
    for name in names:
        cells = graph.select([name])
        counts = all_counts[:, cells]
        mean = counts.mean()
        fano = np.mean(counts.var(axis=0, ddof=1) / np.maximum(counts.mean(axis=0), 1e-15))
        bursts = np.zeros(len(cells))
        within = []
        for s in got if burst else ():
            trial = []
            for i, cell in enumerate(cells):
                times = s.t_ms[(s.neuron == cell) & (s.t_ms >= 0) & (s.t_ms < seconds*1000)]
                stats = spike_statistics(times, seconds=seconds)
                bursts[i] += stats["bursts"]
                trial.append([stats[f"fano_{w}ms"] for w in (20, 100, 500, 1000)])
            within.append(trial)
        totals = counts.sum(axis=0)
        ratio = np.mean(bursts[totals > 0]/totals[totals > 0]) if totals.any() else np.nan
        rows.append({"type": name, "rate_hz": mean / seconds, "seconds": seconds,
                     "fano": float(fano) if mean else np.nan, "cells": len(cells),
                     "burst": ratio if burst else np.nan})
        if burst and totals.any():
            values = np.asarray(within)
            n = np.isfinite(values).sum(axis=0)
            per_cell = np.divide(np.nansum(values, axis=0), n,
                                 out=np.full(n.shape, np.nan), where=n > 0)
            rows[-1].update(zip((f"fano_{w}ms" for w in (20, 100, 500, 1000)),
                                np.nanmean(per_cell, axis=0), strict=True))
    return pd.DataFrame(rows)


def solve_weights(count, target, *, groups=None, initial=None, bracket=(0., 32768.), steps=18):
    """Correct a parallel initial estimate with fixed-neighbour coordinate brackets."""
    evaluate, cache = count, {}

    def count(weights):
        key = weights.tobytes()
        if key not in cache:
            cache[key] = evaluate(weights)
        return cache[key]

    groups = [np.array([k]) for k in range(len(target))] if groups is None else groups
    weights = teacher.solve_ns(count, len(target), target, bracket, steps)[0] \
        if initial is None else np.array(initial, copy=True)
    for _ in range(4):
        for group in groups:
            if np.all(abs(count(weights)[group]/target[group]-1) <= .02):
                continue

            def read(values):
                trial = weights.copy()
                trial[group] = values
                return count(trial)[group]

            weights[group] = teacher.solve_ns(read, len(group), target[group], bracket, steps)[0]
        if np.all(abs(count(weights)/target-1) <= .02):
            break
    return weights


def solve_boundary(sub, p, source="native", measure="burst"):
    target, all_rows = targets(sub, source), []
    target = target.rename(columns={"fano": "target_fano", "burst": "target_burst"})
    comp = learning.comps(sub.reference, circuit(sub.reference, sub))
    # DAN fast output is zero in both kernels; those coordinates are independent at fixed MBONs.
    is_dan = target.type.str.startswith(("PAM", "PPL")).to_numpy()
    groups = [np.array([k]) for k in np.flatnonzero(~is_dan)] + [np.flatnonzero(is_dan)]
    print(f"Boundary source {source}; independent Poisson quanta. "
          f"{CALIBRATION_SEEDS} trials of {SECONDS:g}s; calibration statistic {measure}.")
    for multiplier in RATE_MULTIPLIERS:
        table = target.assign(lambda_hz=target.target_hz * multiplier, weight=0.)

        def count(weight):
            return measured(boundary(sub, table.assign(weight=weight)), p, table.type,
                            comp, seeds=CALIBRATION_SEEDS, burst=False).rate_hz.to_numpy()

        table["weight"] = solve_weights(count, target.target_hz.to_numpy(), groups=groups)
        got = measured(boundary(sub, table), p, table.type, comp, seeds=CALIBRATION_SEEDS)
        table = table.merge(got, on="type").assign(multiplier=multiplier)
        table["rate_holds"] = abs(table.rate_hz/table.target_hz - 1) <= .05
        table["fano_holds"] = table.fano.between(table.fano_lo, table.fano_hi)
        all_rows.append(table)
        learning.show(table, 5)
    result = pd.concat(all_rows, ignore_index=True)
    return select_boundary(sub, p, result, source, measure)


def select_boundary(sub, p, result, source="native", measure="burst", initial=None,
                    *, context=None, inputs=None):
    target = targets(sub, source).rename(columns={"fano": "target_fano", "burst": "target_burst"})
    comp = learning.comps(sub.reference, circuit(sub.reference, sub))
    is_dan = target.type.str.startswith(("PAM", "PPL")).to_numpy()
    groups = [np.array([k]) for k in np.flatnonzero(~is_dan)] + [np.flatnonzero(is_dan)]
    result = result[~result.selected].copy() if "selected" in result else result.copy()
    # A conditional grid fit, not identification of a unique input mechanism.
    result["distance"] = np.where(result[f"target_{measure}"].notna(),
        abs(np.log(result[measure].clip(lower=1e-12)/result[f"target_{measure}"])),
        abs(np.log(result.multiplier/10.))) + 100 * ~result.rate_holds
    chosen = result.loc[result.groupby("type").distance.idxmin()].copy()
    chosen = chosen.set_index("type").loc[target.type].reset_index()
    if measure == "burst":
        for i, row in chosen[chosen.target_burst.notna()].iterrows():
            curve = result[(result.type == row.type) & result.rate_holds].sort_values("burst")
            if len(curve) > 1:
                chosen.loc[i, "lambda_hz"] = np.exp(np.interp(row.target_burst, curve.burst,
                                                              np.log(curve.lambda_hz)))
                chosen.loc[i, "weight"] = np.exp(np.interp(row.target_burst, curve.burst,
                                                           np.log(curve.weight)))
    if initial is not None:
        saved = pd.DataFrame(initial["constants"]).set_index("type").loc[chosen.type]
        chosen[["lambda_hz", "weight"]] = saved[["lambda_hz", "weight"]].to_numpy()
    chosen["sign"] = saved.sign.to_numpy() if initial is not None and "sign" in saved else 1

    def combined(weight):
        constants = chosen.assign(weight=np.abs(weight), sign=np.where(weight < 0, -1, 1))
        return measured(boundary(sub, constants), p, chosen.type, comp,
                        seeds=CALIBRATION_SEEDS, burst=False).rate_hz.to_numpy()

    for iteration in range(4 if measure == "burst" else 1):
        weights = solve_weights(combined, chosen.target_hz.to_numpy(), groups=groups,
            initial=(chosen.weight*chosen.sign).to_numpy(), bracket=(-32768., 32768.), steps=19)
        chosen["weight"], chosen["sign"] = np.abs(weights), np.where(weights < 0, -1, 1)
        read = measured(boundary(sub, chosen), p, chosen.type, comp, seeds=CALIBRATION_SEEDS)
        known = chosen.target_burst.notna()
        holds = read.burst.between(chosen.burst_lo, chosen.burst_hi) | ~known
        print(f"{measure} refinement {iteration+1}: burst intervals {int(holds[known].sum())}/{int(known.sum())}", flush=True)
        if measure != "burst" or holds.all() or iteration == 3:
            break
        update = np.where(known & ~holds, np.exp((read.burst-chosen.target_burst)/.5), 1.)
        chosen["lambda_hz"] = np.clip(chosen.lambda_hz * update,
                                       .1*chosen.target_hz, 100*chosen.target_hz)
    for group in groups:
        weights = (chosen.weight*chosen.sign).to_numpy()
        weights[group] = 0.
        chosen.loc[group, "zero_source_hz"] = combined(weights)[group]
    # Mixed choices interact through feedback. Report a disjoint-seed validation after refitting.
    seed_start = initial["validation_seed"] + 1000 if initial is not None \
        else VALIDATION_SEED + (1000 if measure == "burst" else 0)
    check = measured(boundary(sub, chosen), p, chosen.type, comp, seeds=VALIDATION_SEEDS,
                     seed_start=seed_start)
    chosen = chosen.drop(columns=list(set(check.columns)-{"type"}), errors="ignore").merge(check, on="type")
    chosen["multiplier"] = chosen.lambda_hz/chosen.target_hz
    chosen["rate_holds"] = abs(chosen.rate_hz/chosen.target_hz - 1) <= .05
    chosen["fano_holds"] = chosen.fano.between(chosen.fano_lo, chosen.fano_hi)
    chosen["burst_holds"] = chosen.burst.between(chosen.burst_lo, chosen.burst_hi)
    learning.show(chosen, 5)
    spec = {"constants": chosen[["type", "lambda_hz", "weight", "sign"]].to_dict("records"),
            "source": source,
            "calibration_measure": measure,
            "validation_seed": seed_start,
            "assumption": "Unrecorded DAN types retain Vrontou's rate; prefer the nearest rate-matching multiplier to 10x",
            "sign_assumption": "Signed coordinate brackets close the residual rate. Upstream state is unidentified.",
            "targets": target.replace({np.nan: None}).to_dict("records"),
            "inputs": setpoint.fingerprint(sub, p) if inputs is None else inputs,
            "calibration_context": {"kc_hz": learning.TONIC["kc_hz"], **(context or {})},
            "target_hash": model_identity.digest(targets(sub, source).to_dict("records")),
            "rate_holds": bool(chosen.rate_holds.all()),
            "burst_holds": bool(chosen.loc[chosen.target_burst.notna(), "burst_holds"].all()),
            "fano_holds": bool(chosen.loc[chosen.target_fano.notna(), "fano_holds"].all())}
    DIRECTORY.mkdir(exist_ok=True)
    BOUNDARY_FILE.write_text(json.dumps(spec, indent=2) + "\n")
    return pd.concat([result.assign(selected=False), chosen.assign(selected=True)], ignore_index=True)


def load_boundary(sub=None, p=None, *, initial=False):
    path = INITIAL_BOUNDARY_FILE if initial and INITIAL_BOUNDARY_FILE.exists() else BOUNDARY_FILE
    spec = json.loads(path.read_text())
    if sub is not None and spec["inputs"] != setpoint.fingerprint(sub, p):
        raise ValueError("boundary calibration is stale; rerun baseline --blocks boundary")
    if sub is not None and spec.get("target_hash") != model_identity.digest(
            targets(sub, spec["source"]).to_dict("records")):
        raise ValueError("boundary source measurements changed; rerun baseline --blocks boundary")
    if spec.get("calibration_context", {}).get("kc_hz") != learning.TONIC["kc_hz"]:
        raise ValueError("boundary tonic input changed; rerun baseline --blocks boundary")
    return spec


def resting_checks(measured, spec):
    target = pd.DataFrame(spec["targets"]).set_index("type").target_hz
    rate = measured.set_index("type").rate_hz.reindex(target.index)
    return [(f"rest {name}: {rate[name]:.5g} Hz against {value:.5g}, within 5%",
             bool(abs(rate[name]/value-1) <= .05)) for name, value in target.items()]


@contextlib.contextmanager
def teacher_at(level, path):
    """teacher.py's blocks at this level and light file for the block: its module constants."""
    kept = teacher.REST_LEVEL, teacher.NS_FILE
    teacher.REST_LEVEL, teacher.NS_FILE = level, str(path)
    try:
        yield
    finally:
        teacher.REST_LEVEL, teacher.NS_FILE = kept


def load_light(path, level):
    with teacher_at(level, path):
        return teacher.load_ns()


def modulation(sub, p, *, prepared=False):
    spec = learning.BOUNDARY if prepared else load_boundary(sub, p)
    graph = loop.apl_graph(sub, loop.APL_AT) if prepared else boundary(sub, pd.DataFrame(spec["constants"]))
    names = [row["type"] for row in spec["constants"]]
    comp = learning.comps(sub.reference, circuit(sub.reference, graph))
    nsfile = DIRECTORY / "20-ns.json" if prepared else Path("data/teacher-14-ns.json")
    if prepared:
        ns = load_light(nsfile, load_level()["level"])["ns"]["inhibitory"]
    else:
        ns = json.loads(nsfile.read_text())["ns"]["inhibitory"]
    rows = []
    for route, sign in loop.RECEPTORS.items():
        g = loop.receptor_graph(graph, sign)
        for arm in ("rest", "light", "inhibition", "MBON05"):
            stims = []
            if arm in ("light", "inhibition"):
                # PPL101's solved light is the declared common amplitude for uncalibrated types.
                stims = [lif.Stimulus(g.select([t]), 0., 0., MODULATION_SECONDS*1000,
                         conductance_ns=ns.get(t, ns["PPL101"]), inhibitory=arm == "inhibition")
                         for t in names if t.startswith(("PAM", "PPL"))]
            elif arm == "MBON05":
                stims = [lif.Stimulus(g.select(["MBON05"]), 20., 0., MODULATION_SECONDS*1000, driven=True)]
            rows.append(measured(g, p, names, comp, stims, seconds=MODULATION_SECONDS).assign(
                route=route, arm=arm, light_source=str(nsfile)))
    result = pd.concat(rows, ignore_index=True)
    checks = []
    for route, cells in result.groupby("route"):
        checks += [(f"{route} {label}", holds) for label, holds in
                   resting_checks(cells[cells.arm == "rest"], spec)]
        wide = cells.pivot(index="type", columns="arm", values="rate_hz")
        for name, rates in wide.iterrows():
            if name.startswith(("PAM", "PPL")):
                checks += [(f"{route} {name}: light increases rate", bool(rates.light > rates.rest)),
                           (f"{route} {name}: inhibition decreases rate", bool(rates.inhibition < rates.rest))]
                if graph.synapses(graph.select(["MBON05"]), graph.select([name])):
                    delta = (rates.MBON05-rates.rest) * (-1 if route == "inhibitory" else 1)
                    checks.append((f"{route} {name}: MBON05 changes rate in the route's sign", bool(delta > 0)))
    result.attrs["checks"] = checks
    return result


def level(c, sub, p, *, start=None):
    spec = load_boundary(sub, p)
    graph = boundary(sub, pd.DataFrame(spec["constants"]))
    circ = circuit(c, loop.apl_graph(graph, loop.APL_AT))
    comp = learning.comps(c, circ)
    target = float(loop.targets().loc[loop.DEVELOPMENT, "value"])
    column = f"{loop.PIPETTE['4H']} at {loop.HOLDS[0]:g}"
    lo, hi, rows = 0., 64., []
    for iteration in range(16):
        mid = start if iteration == 0 and start is not None else (lo+hi)/2
        measured_rows = []
        with operating.routes(loop.level_table(mid)), learning.no_threshold(loop.HIGE_OUTPUT):
            brain = session.Session(circ.sub, p, range(SEEDS))
            warm = brain.run(learning.RUN_IN_MS,
                kc_background(comp, graph.n, learning.RUN_IN_MS))
            if any(s.censored for s in warm):
                raise ValueError("effective level run-in censored")
            for cue in loop.HIGE_CUES:
                ms = conditioning.duration()
                stims = kc_background(comp, graph.n, ms, loop.hige_cue(graph, kenyon.glomeruli(c), cue))
                for seed, s in enumerate(brain.run(ms, stims, probe=[circ.outputs[loop.HIGE_OUTPUT]],
                                                  key=f"hige {cue}")):
                    measured_rows.append({"level": mid, "cue": cue, "seed": seed,
                                          "censored": s.censored, **loop.charges(s.g[0], p)})
        got = pd.DataFrame(measured_rows)
        if got.censored.any():
            raise ValueError("effective level calibration censored")
        charge = float(got[got.cue == "cs+"][column].mean())
        rows.append(got)
        if abs(charge/target-1) <= benchmark.LEVEL_TOL:
            break
        lo, hi = (mid, hi) if charge < target else (lo, mid)
    print(f"effective E {mid:.9g}; Hige 4H CS+ {charge:.6g} / {target:.6g} pC; "
          "13A 6.381; 19A 2.002 * 3.26766693083649")
    LEVEL_FILE.write_text(json.dumps({"level": mid, "charge_pc": charge, "target_pc": target,
        "matched": bool(abs(charge/target-1) <= benchmark.LEVEL_TOL),
        "inputs": spec["inputs"], "boundary": spec}) + "\n")
    return pd.concat(rows, ignore_index=True)


def load_level(*, final=False):
    value = json.loads(LEVEL_FILE.read_text())
    if value["boundary"] != load_boundary():
        raise ValueError("effective level is stale; rerun baseline --blocks level")
    context = value["boundary"].get("calibration_context", {})
    if final and (context.get("level") != value["level"] or context.get("apl_weight") != loop.APL_AT):
        raise ValueError("boundary is not calibrated at the final strength; rerun baseline --blocks joint")
    return value


def joint(c, sub, p):
    """Close the boundary/efficacy coupling before recording the plastic rest."""
    if not INITIAL_BOUNDARY_FILE.exists():
        INITIAL_BOUNDARY_FILE.write_text(BOUNDARY_FILE.read_text())
    grid = pd.read_parquet(f"{DATA}/baseline-20-boundary.parquet")
    rows = []
    inputs = setpoint.fingerprint(sub, p)
    for iteration in range(4):
        effective, spec = load_level()["level"], load_boundary(sub, p)
        context = {"level": effective, "apl_weight": loop.APL_AT}
        with operating.routes(loop.level_table(effective)):
            table = select_boundary(loop.apl_graph(sub, loop.APL_AT), p, grid,
                spec["source"], spec["calibration_measure"], spec, context=context, inputs=inputs)
        rows.append(table[table.selected].assign(joint_iteration=iteration+1, level=effective))
        level(c, sub, p, start=effective)
        if load_level()["level"] == effective:
            return pd.concat(rows, ignore_index=True)
    raise ValueError("boundary and effective level did not stabilize in four iterations")


def rest(c, sub, p):
    spec = load_boundary(sub, p)
    graph = boundary(sub, pd.DataFrame(spec["constants"]))
    circ = conditioning.circuit(c, sub=loop.apl_graph(graph, loop.APL_AT),
                                outputs=tuple(benchmark.READOUT), dans=teacher.TEACHERS)
    comp = learning.comps(c, circ)
    brain = session.Session(circ.sub, p, range(SEEDS))
    pieces = [[] for _ in range(SEEDS)]
    effective = load_level(final=True)["level"]
    kept = learning.BOUNDARY, learning.REST_FILE, learning.REST_CONTEXT
    learning.BOUNDARY, learning.REST_FILE, learning.REST_CONTEXT = spec, REST_FILE, {"level": effective}
    try:
        with operating.routes(loop.level_table(effective)):
            for minute in range(60):
                got = brain.run(60000., learning.tonic_stimuli(comp, graph.n, 60000.))
                if any(s.censored for s in got):
                    raise ValueError("rest raster censored")
                for saved, s in zip(pieces, got, strict=True):
                    keep = np.isin(s.neuron, np.r_[comp.kcs, comp.dans]) & (s.t_ms >= 0)
                    saved.append(replace(s, neuron=s.neuron[keep], t_ms=s.t_ms[keep]))
                print(f"rest raster minute {minute+1}/60", flush=True)
            raster = [lif.Spikes(np.concatenate([s.t_ms for s in chunk]),
                        np.concatenate([s.neuron for s in chunk]), graph.n) for chunk in pieces]
            result = learning.rest(c, SEEDS, exact=True, raster=raster, circuit=circ, params=p)
    finally:
        learning.BOUNDARY, learning.REST_FILE, learning.REST_CONTEXT = kept
    return pd.DataFrame([result]).drop(columns=["tonic", "boundary", "equilibria"])


def dpm_reference(c):
    """The explicit step-14 transmitter arm, with its original signs and modulatory mask."""
    src = c.select(["DPM"])
    neurons = c.neurons.copy()
    neurons.loc[src, "nt"] = "dopamine"
    weight = c.weight.copy()
    weight[np.isin(c.pre, src)] = np.abs(weight[np.isin(c.pre, src)])
    return connectome.Connectome(c.ptr, c.post, weight, neurons, c.in_synapses)


@contextlib.contextmanager
def stage(c, name, arm="offset-class", *, middle=False):
    index = STAGES.index(name)
    full = dpm_reference(c) if index == 0 or middle else c
    sub, _, _ = kenyon.mushroom_body(full)
    p = reflexes.PARAMS
    kept = learning.BOUNDARY, learning.NORMALIZE_REST, learning.REST_FILE, learning.REST_CONTEXT
    with setpoint.frontend(index > 0 and not middle), contextlib.ExitStack() as stack:
        for attr, value in zip(("BOUNDARY", "NORMALIZE_REST", "REST_FILE", "REST_CONTEXT"),
                               kept, strict=True):
            stack.callback(setattr, learning, attr, value)
        frame = "native" if index >= 3 and not middle else "inada"
        kenyon.FRAME = frame
        stack.enter_context(kenyon.preparation(frame=frame))
        stack.enter_context(conditioning.apl_resistance(conditioning.APL_LOADED_MOHM))
        if index >= 2 and not middle:
            sub = kenyon.apl_split(sub)
            ei = json.loads((DIRECTORY / "20-apl.json").read_text())["e_i_mv"]
            stack.enter_context(kenyon.preparation(ei, frame=frame))
        if middle:
            values = pd.read_parquet(DIRECTORY / "20-reviewer.parquet").set_index("bodyId").offset_mv
            kc = np.concatenate(list(kenyon.kcs(sub).values()))
            offset = values.reindex(sub.neurons.bodyId.iloc[kc]).to_numpy()
            if not np.isfinite(offset).all():
                raise ValueError("reviewer offset table does not cover the reference KCs")
            rules = lif.rules(sub, p)
            distances = np.full(full.n, np.nan)
            distances[sub.reference_rows[kc]] = rules["v_th"][kc] + offset + 60.
            p = replace(p, operating="20-reviewer")
            lif.OPERATING[lif.operating_name(sub, p)] = distances
        elif index >= 3:
            sub, p = setpoint.frozen(sub, p, arm, not middle)
        if index >= 4:
            spec = load_boundary(sub, p, initial=index == 4)
            sub = boundary(sub, pd.DataFrame(spec["constants"]))
            learning.BOUNDARY = spec
        if index >= 5:
            learning.NORMALIZE_REST, learning.REST_FILE = True, REST_FILE
            learning.REST_CONTEXT = {"level": load_level(final=True)["level"]}
            stack.enter_context(operating.routes(loop.level_table(learning.REST_CONTEXT["level"])))
        yield full, sub, p


def stages(c, arm):
    tables = []
    for name in STAGES:
        started = time.perf_counter()
        with stage(c, name, arm) as (full, sub, p):
            circ = conditioning.circuit(full, sub=sub, outputs=tuple(benchmark.READOUT),
                                        dans=teacher.TEACHERS)
            code = benchmark.codes(loop.apl_graph(sub, loop.APL_AT) if name == "result" else sub, p)
            _, counts = benchmark.codes_block(circ, code)
            comparison, budget = benchmark.comparators(full, circ, code, kenyon.glomeruli(full), 12)
            counts.to_parquet(f"{DATA}/baseline-20-{name}-codes.parquet", index=False)
            budget.to_parquet(f"{DATA}/baseline-20-{name}-comparator-budget.parquet", index=False)
            tables.append(comparison.assign(stage=name))
        print(f"stage {name} wall {time.perf_counter()-started:.1f}s", flush=True)
    return pd.concat(tables, ignore_index=True)


def stream(c, arm, seeds, selected=("pins", "setpoint", "result")):
    summaries, all_checks = [], []
    for name, middle in (("pins", False), ("setpoint", True), ("result", False)):
        if name not in selected:
            continue
        with stage(c, name, arm, middle=middle) as (full, sub, p):
            circ = conditioning.circuit(full, sub=sub, outputs=tuple(benchmark.READOUT),
                                        dans=teacher.TEACHERS)
            code = benchmark.codes(loop.apl_graph(sub, loop.APL_AT) if name == "result" else sub, p)
            readouts = {}
            effective = load_level()["level"] if name == "result" else benchmark.REST_LEVEL
            if middle:
                hige = conditioning.circuit(full, sub=sub, **learning.HIGE)
                hige = hige._replace(sub=loop.apl_graph(hige.sub, loop.APL_AT))
                grid = pd.concat([benchmark.hige_at_rest(full, hige, p, SEEDS,
                                      kenyon.glomeruli(full), level) for level in benchmark.LEVEL_GRID])
                column = f"{loop.PIPETTE[loop.DEVELOPMENT[0]]} at {loop.HOLDS[0]:g}"
                effective = loop.solve(grid[grid.cue == loop.DEVELOPMENT[1]],
                                        float(loop.targets().loc[loop.DEVELOPMENT, "value"]), column)
                grid.to_parquet(f"{DATA}/baseline-20-reviewer-level.parquet", index=False)
                print(f"reviewer reproduction: re-solved level {effective:.9g}, recorded 4.819")
            nsfile = DIRECTORY / "20-ns.json" if name == "result" else Path(teacher.NS_FILE)
            saved = load_light(nsfile, effective if name == "result" else benchmark.REST_LEVEL)
            ns = saved["ns"]["inhibitory"]
            for kind in ("clamp", "light"):
                label = f"{name}{'-old-front' if middle else ''}-{kind}"
                spec = benchmark.Arm(label, effective, plasticity.RULE, benchmark.BOTH,
                                     teacher=ns if kind == "light" else None)
                old_launch = parallel.RULE_ON_DEVICE, benchmark.LAUNCH_MS
                if saved.get("host", False):
                    parallel.RULE_ON_DEVICE, benchmark.LAUNCH_MS = False, benchmark.LAUNCH[0][1]
                try:
                    checks, reads, dans, summary, budget = teacher.stream_arm(
                        full, circ, p, seeds, code, kenyon.glomeruli(full), spec, readouts)
                finally:
                    parallel.RULE_ON_DEVICE, benchmark.LAUNCH_MS = old_launch
                learning.verdict(checks)
                if name == "pins" and kind == "clamp":
                    reference = pd.read_parquet("research/assets/bundles/teacher-14/data/teacher-14-summary.parquet")
                    reference = reference[reference.learner == "clamped, inhibitory"].set_index("metric")
                    actual = summary.set_index("metric").value.reindex(reference.index)
                    gap = float(abs(actual-reference.value).max())
                    checks.append((f"pins clamp reproduces teacher-14 to three decimals, max gap {gap:g}",
                                   bool(np.isfinite(actual).all()) and gap <= teacher.ENGINE_TOL))
                if middle and kind == "clamp":
                    values = summary.set_index("metric").value
                    print(f"reviewer middle-stage targets: sparing .853, novel lures .139; measured {values.to_dict()}")
                all_checks.extend(checks)
                for suffix, table in (("reads", reads), ("dans", dans), ("summary", summary),
                                      ("budget", pd.DataFrame([budget]))):
                    table.to_parquet(f"{DATA}/baseline-20-{label}-{suffix}.parquet", index=False)
                summaries.append(summary.assign(stage=name))
                print(f"welfare: {label} {2*seeds} punishment episodes including twins", flush=True)
    result = pd.concat(summaries, ignore_index=True)
    result.attrs["checks"] = all_checks
    return result


def launch(c, sub, p):
    circ = conditioning.circuit(c, sub=sub, outputs=tuple(benchmark.READOUT), dans=teacher.TEACHERS)
    code, named = benchmark.codes(loop.apl_graph(sub, loop.APL_AT), p), kenyon.glomeruli(c)
    with teacher_at(load_level()["level"], DIRECTORY / "20-ns.json"):
        checks, _ = teacher.calibrate_block(c, circ, p, SEEDS, code, named)
        checks2, table = teacher.launch_block(c, circ, p, SEEDS, code, named, teacher.load_ns()["ns"])
        learning.verdict(checks + checks2)
        table.attrs["checks"] = checks + checks2
        return table


def scorecard(c, arm, seeds):
    with stage(c, "result", arm) as (full, _, p):
        if arm.startswith("scale"):
            table = pd.read_parquet(str(setpoint.path(full, p, arm, True)) + ".parquet").set_index("bodyId")
            kc = np.concatenate(list(kenyon.kcs(full).values()))
            values = table.value.reindex(full.neurons.bodyId.iloc[kc]).to_numpy()
            full, p = setpoint.apply(full, p, arm, values, True)
        graph = boundary(kenyon.apl_split(full), pd.DataFrame(load_boundary()["constants"]))
        graph = loop.apl_graph(graph, loop.APL_AT)
        model_identity.print_identity(graph, p, settings={"stage": "result", "arm": arm})
        got = physiology.evaluate(graph, p, seeds)
        got["heldout_ba_6"] = float(np.mean([heldout.summary(heldout.score(graph, p, s))["mean"]
                                           for s in range(6)]))
        return pd.DataFrame([got])


def sensitivity(c, arm, seeds):
    """Every MBON's bank response at E, with the declared leak and chloride brackets."""
    rows = []
    with stage(c, "result", arm) as (full, sub, p):
        graph = loop.apl_graph(sub, loop.APL_AT)
        comp = learning.comps(full, circuit(full, graph))
        cells = np.flatnonzero(graph.neurons["class"].eq("MBON"))
        names = graph.neurons.iloc[cells]
        conditions = [("declared", None, None), ("KC leak -58", -58., None)] \
            + [(f"MBON05 E_I {v:g}", None, v) for v in (-150.7, -109.35, -47.74)]
        for label, hold, reversal in conditions:
            kept = dict(lif.HOLDS)
            try:
                if hold is not None:
                    kc = np.concatenate(list(kenyon.kcs(graph).values()))
                    lif.HOLDS.update(dict.fromkeys(graph.neurons.bodyId.iloc[kc], hold))
                with teaching.reversal(reversal):
                    model_identity.print_identity(graph, p, settings={"sensitivity": label})
                    brain = session.Session(graph, p, range(seeds))
                    warm = brain.run(learning.RUN_IN_MS, kc_background(comp, graph.n, learning.RUN_IN_MS))
                    if any(s.censored for s in warm):
                        raise ValueError(f"{label}: run-in censored")
                    for cue in representation.BANK:
                        at, ms = brain.t_ms + conditioning.CUE_AT_MS, conditioning.duration()
                        stim = kenyon.odour_stimulus(graph, kenyon.glomeruli(full), cue,
                                                     conditioning.CUE_AT_MS, representation.protocol("turner"))
                        got = brain.run(ms, kc_background(comp, graph.n, ms, [stim]), key=cue)
                        for seed, s in enumerate(got):
                            if s.censored:
                                raise ValueError(f"{label} {cue}: censored")
                            window = conditioning.WINDOW_MS
                            pre = np.bincount(s.neuron[(s.t_ms >= at-window) & (s.t_ms < at)], minlength=graph.n)[cells]
                            post = np.bincount(s.neuron[(s.t_ms >= at) & (s.t_ms < at+window)], minlength=graph.n)[cells]
                            rows.append(pd.DataFrame({"arm": label, "cue": cue, "seed": seed,
                                "bodyId": names.bodyId.to_numpy(), "type": names.type.to_numpy(),
                                "evoked_spikes": post-pre, "baseline_hz": pre*1000/window}))
            finally:
                lif.HOLDS.clear()
                lif.HOLDS.update(kept)
    return pd.concat(rows, ignore_index=True)


def main(blocks=BLOCKS, arm="offset-class", seeds=12, source="native", measure="burst",
         stream_stages=("pins", "setpoint", "result")):
    c = connectome.load()
    checks = []
    for block in blocks:
        started = time.perf_counter()
        if block == "scorecard":
            table = scorecard(c, arm, seeds)
        elif block == "sensitivity":
            table = sensitivity(c, arm, seeds)
        elif block in ("stages", "stream"):
            table = stages(c, arm) if block == "stages" else stream(c, arm, seeds, stream_stages)
        else:
            with stage(c, "result" if block in ("launch", "final-modulation") else "setpoint", arm) as (full, sub, p):
                model_identity.print_identity(sub, p, settings={"block": block, "arm": arm})
                if block == "boundary":
                    table = solve_boundary(sub, p, source, measure)
                elif block == "select":
                    spec = load_boundary(sub, p)
                    table = select_boundary(sub, p, pd.read_parquet(f"{DATA}/baseline-20-boundary.parquet"),
                                             spec["source"], measure,
                                             spec if spec.get("calibration_measure") == measure else None)
                elif block in ("modulation", "final-modulation"):
                    table = modulation(sub, p, prepared=block == "final-modulation")
                else:
                    table = {"level": level, "joint": joint, "rest": rest, "launch": launch}[block](full, sub, p)
        learning.show(table.head(100), 6)
        checks.extend(table.attrs.pop("checks", []))
        if block in ("boundary", "select", "joint"):
            spec = load_boundary()
            checks += [("boundary: every independent validation rate within 5%", spec["rate_holds"]),
                       ("boundary: recorded Fano intervals hold on independent seeds", spec["fano_holds"]),
                       ("boundary: recorded burst intervals hold on independent seeds", spec["burst_holds"])]
            if block == "joint":
                checks.append(("joint effective level matches Hige 4H CS+", load_level()["matched"]))
        elif block == "level":
            checks.append(("effective level matches Hige 4H CS+", load_level()["matched"]))
        elif block == "rest":
            r = json.loads(Path(REST_FILE).read_text())
            checks.append(("exact rest: all three initial states infer the same fixed point",
                           r["start_fixed_point_gap"] <= 1e-6 and r["clipped"] == 0))
        table.to_parquet(f"{DATA}/baseline-20-{block}.parquet", index=False)
        print(f"{block} wall {time.perf_counter()-started:.2f}s", flush=True)
    return learning.verdict(checks) if checks else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blocks", nargs="+", choices=(*BLOCKS, "select", "sensitivity", "final-modulation"), default=BLOCKS)
    ap.add_argument("--arm", choices=setpoint.ARMS, default="offset-class")
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--source", choices=("native", "patch"), default="native")
    ap.add_argument("--measure", choices=("burst", "fano"), default="burst")
    ap.add_argument("--stream-stages", nargs="+", choices=("pins", "setpoint", "result"),
                    default=("pins", "setpoint", "result"))
    args = ap.parse_args()
    raise SystemExit(main(args.blocks, args.arm, args.seeds, args.source, args.measure, args.stream_stages))
