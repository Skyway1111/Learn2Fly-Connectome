"""Step 20: frozen KC operating points on an ensemble disjoint from the odour bank."""

# ruff: noqa: T201 - the tables are the experimental record
from __future__ import annotations

import argparse
import contextlib
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from learn2fly import DATA
from learn2fly.core import connectome, lif, model_identity
from learn2fly.learning import conditioning, learning
from learn2fly.mushroom_body import kenyon, representation
from learn2fly.validation import reflexes

DIRECTORY = Path(DATA) / "operating"
ARMS = ("offset-uniform", "offset-class", "scale-uniform", "scale-class")
CLASS_TARGET = {"a/b": .041, "a'/b'": .107, "g": .023}
PASSES, ENSEMBLE_N, TRIALS, SEED = 8, 96, 2, 7
TARGET, TOLERANCE = .06, .01
OFFSET_BOUNDS, SCALE_BOUNDS = (-15., 40.), (.001, 20.)
E_I_BRACKET = (-72.7, -78.4, -109.3)
BLOCKS = ("ensemble", "apl", "solve", "bank", "inada")


def excluded_keys() -> set[str]:
    keys, _, _ = kenyon._door()
    names = set(representation.BANK) | set(kenyon.ODOURS.values())
    return {keys[kenyon.DOOR_CAS.get(n.lower(), n.lower())]
            for n in names if n not in kenyon.MIXTURES} | {"SFR"}


def ensemble() -> pd.DataFrame:
    keys, matrix, _ = kenyon._door()
    eligible = matrix.index[(matrix.notna().sum(axis=1) >= 20) & ~matrix.index.isin(excluded_keys())]
    selected = np.random.default_rng(SEED).choice(np.sort(eligible), ENSEMBLE_N, replace=False)
    names = {v: k for k, v in reversed(list(keys.items())) if isinstance(k, str)}
    return pd.DataFrame({"key": selected, "name": [names.get(k, k) for k in selected],
                         "measured": matrix.loc[selected].notna().sum(axis=1).to_numpy()})


@contextlib.contextmanager
def frontend(enabled: bool = True):
    kept = kenyon.PN_LATERAL, kenyon.MISSING, kenyon.FRAME
    kenyon.PN_LATERAL, kenyon.MISSING = (10.63, "mask") if enabled else (0., "zero")
    kenyon.FRAME = "native"
    try:
        yield
    finally:
        kenyon.PN_LATERAL, kenyon.MISSING, kenyon.FRAME = kept


def tag(arm: str, front: bool) -> str:
    return f"20-{'front' if front else 'old'}-{arm}"


def path(c, p, arm, front) -> Path:
    return DIRECTORY / lif.operating_name(c, replace(p, operating=tag(arm, front)))


def fingerprint(sub, p):
    keys, matrix, mapping = kenyon._door()
    sources = (keys, pd.util.hash_pandas_object(matrix, index=True).to_numpy(),
               pd.util.hash_pandas_object(mapping, index=True).to_numpy())
    protocol = [{k: v for k, v in vars(module).items() if k.isupper() and not k.startswith("_")}
                for module in (kenyon, representation)]
    return model_identity.digest(("operating-inputs-v4", sub.key, sub.in_synapses,
        model_identity.identity(sub, p)["rules"], lif.routed(sub), sources, protocol,
        CLASS_TARGET, TARGET, PASSES, TRIALS, SEED,
        OFFSET_BOUNDS, SCALE_BOUNDS, ensemble().key.tolist()))


def advance(value: np.ndarray, probability: np.ndarray, target: np.ndarray,
            kind: str) -> np.ndarray:
    if kind == "offset":
        return np.clip(value + 40 * (probability - target), *OFFSET_BOUNDS)
    return np.clip(value * np.exp(2 * (target - probability)), *SCALE_BOUNDS)


def olfactory_contacts(sub):
    pn = np.flatnonzero(kenyon.uniglomerular(sub, kenyon.glomeruli(sub.reference)))
    return kenyon.inputs_from(sub, pn)


def apply(sub, p, arm, value, front):
    kc = np.concatenate(list(kenyon.kcs(sub).values()))
    if arm.startswith("scale"):
        edge = representation.pn_to_kc(sub)
        scale = np.ones(sub.n)
        scale[kc] = value
        weight = sub.weight.copy()
        weight[edge] *= scale[sub.post[edge]]
        return replace(sub, weight=weight), p
    p = replace(p, operating=tag(arm, front))
    distances = np.full(sub.reference.n, np.nan)
    start = np.concatenate([np.full(len(ids), kenyon.INADA_TH[name])
                            for name, ids in kenyon.kcs(sub).items()])
    rest = lif.by_family(sub, {k: row[0] for k, row in lif.FAMILIES.items()
                              if row[0] is not None}, p.v_rest)
    eligible = olfactory_contacts(sub)[kc] > 0
    distances[sub.reference_rows[kc[eligible]]] = (start + value - rest[kc])[eligible]
    lif.OPERATING[lif.operating_name(sub, p)] = distances
    return sub, p


def frozen(sub, p, arm, front=True):
    file = path(sub, p, arm, front)
    meta = json.loads(Path(str(file) + ".json").read_text())
    if meta.get("inputs") != fingerprint(sub, p) or meta["front"] != front:
        raise ValueError("KC operating point is stale; rerun setpoint --blocks solve")
    if meta.get("scope") != "olfactory-input":
        raise ValueError("KC table predates input eligibility; revalidate with solve --resume --passes 1")
    values = pd.read_parquet(str(file) + ".parquet")
    kc = np.concatenate(list(kenyon.kcs(sub).values()))
    value = values.set_index("bodyId").value.reindex(sub.neurons.bodyId.iloc[kc])
    if value.isna().any():
        raise ValueError("KC operating point lacks cells in this circuit")
    return apply(sub, p, arm, value.to_numpy(), front)


def solve(sub, p, arm, front=True, passes=PASSES, resume=False):
    kc = np.concatenate(list(kenyon.kcs(sub).values()))
    cls = np.concatenate([np.full(len(v), k, object) for k, v in kenyon.kcs(sub).items()])
    target = np.array([CLASS_TARGET[k] if arm.endswith("class") else TARGET for k in cls])
    inada = np.array([kenyon.INADA_TH[k] for k in cls])
    rules = lif.rules(sub, p)
    value = rules["v_th"][kc] - inada if arm.startswith("offset") else np.ones(len(kc))
    native, warm_passes = value.copy(), 0
    file = path(sub, p, arm, front)
    if resume:
        meta = json.loads(Path(str(file) + ".json").read_text())
        if meta["inputs"] != fingerprint(sub, p):
            raise ValueError("cannot resume a KC table with different calibration inputs")
        previous = pd.read_parquet(str(file) + ".parquet").set_index("bodyId")
        value = previous.value.reindex(sub.neurons.bodyId.iloc[kc]).to_numpy(copy=True)
        if not np.isfinite(value).all():
            raise ValueError("resume table lacks finite values for every KC")
        warm_passes = meta["passes"]
    pn = olfactory_contacts(sub)[kc]
    eligible = pn > 0
    value[~eligible] = native[~eligible]
    # The one 0.1 mV resolution margin keeps the reset below threshold in both precisions.
    lower = np.maximum(OFFSET_BOUNDS[0], rules["v_reset"][kc] + .1 - inada)
    labels, history = tuple(ensemble().key), []
    for iteration in range(passes):
        graph, params = apply(sub, p, arm, value, front)
        got = representation.run_bank(graph, params, labels, TRIALS, "independent",
                                      representation.protocol("turner"), seed_start=SEED)
        if any(s.censored for s in got.values()):
            raise ValueError(f"{arm} pass {iteration + 1} censored")
        probability = np.mean([representation.responded(s, kc, lif.baseline_ms(graph, params))
                               for s in got.values()], axis=0)
        rows = [{"arm": arm, "pass": warm_passes + iteration + 1, "class": name,
                 "probability": probability[(cls == name) & eligible].mean(),
                 "population_probability": probability[cls == name].mean(),
                 "target": target[cls == name][0],
                 "per_cell_mae": np.abs(probability[(cls == name) & eligible]
                                        - target[(cls == name) & eligible]).mean()}
                for name in kenyon.CLASSES]
        history.extend(rows)
        learning.show(pd.DataFrame(rows), 5)
        if iteration + 1 < passes:
            value = advance(value, probability, target, arm.split("-")[0])
            if arm.startswith("offset"):
                value = np.maximum(value, lower)
            value[~eligible] = native[~eligible]
    graph, params = apply(sub, p, arm, value, front)
    table = pd.DataFrame({"bodyId": sub.neurons.bodyId.iloc[kc].to_numpy(), "class": cls,
                          "value": value, "probability": probability, "target": target,
                          "eligible": eligible, "pn_contacts": pn,
                          "threshold_mv": lif.rules(graph, params)["v_th"][kc]})
    for name in kenyon.CLASSES:
        take = cls == name
        print(f"{arm} {name}: value quantiles {np.quantile(value[take], [0,.1,.5,.9,1])}; "
              f"PN-synapse Spearman {spearmanr(value[take], pn[take]).statistic:.5f}; "
              f"threshold mean {table.threshold_mv[take].mean():.4f}; Inada {kenyon.INADA_TH[name]}")
    DIRECTORY.mkdir(exist_ok=True)
    table.to_parquet(str(file) + ".parquet", index=False)
    if params.operating:
        np.save(str(file) + ".npy", lif.OPERATING[lif.operating_name(sub, params)])
    Path(str(file) + ".json").write_text(json.dumps({
        "arm": arm, "front": front, "ensemble": list(labels),
        "passes": warm_passes + iteration + 1, "scope": "olfactory-input",
        "unidentifiable_cells": int((~eligible).sum()),
        "criterion": "per-trial Turner response, 2 trials each; bank uses 3 of 6",
        "class_means_hold": all(abs(r["probability"] - r["target"]) <= TOLERANCE for r in rows),
        "per_cell_mae": float(np.abs(probability[eligible]-target[eligible]).mean()),
        "identity": model_identity.identity(graph, params),
        "inputs": fingerprint(sub, p),
    }, indent=2) + "\n")
    return pd.DataFrame(history)


def bank(sub, p, arm, front=True):
    graph, params = frozen(sub, p, arm, front)
    got = representation.report(graph, params, arm, tuple(representation.BANK), 6,
                                "independent", representation.protocol("turner"))
    if got["censored"]:
        raise ValueError(f"{arm}: bank censored")
    called = got["called"].set_index("kc")
    counts = got["population"].set_index("kc")
    kc, hubs = called.index.to_numpy(), called.index[called.sum(axis=1) >= 10].to_numpy()
    mbon = graph.select(["MBON05"])
    share = graph.synapses(hubs, mbon) / graph.synapses(kc, mbon)
    rows = [{"class": name, "recruitment": called.loc[ids].to_numpy().mean(),
             "silent_fraction": (called.loc[ids].sum(axis=1) == 0).mean(),
             "ten_or_more": (called.loc[ids].sum(axis=1) >= 10).mean()}
            for name, ids in kenyon.kcs(graph).items()]
    got["classes"] = pd.DataFrame(rows)
    a, b = (counts[kenyon.ODOURS.get(k, k)].to_numpy() for k in kenyon.DISSIMILAR)
    got["code_summary"] = pd.DataFrame([{"arm": arm, "hub_mbon05_share": share,
        "ten_or_more": len(hubs)/len(kc), "dissimilar_population_r": np.tanh(representation.fisher(a,b))}])
    learning.show(got["classes"], 6)
    learning.show(got["code_summary"], 6)
    return got


def front_rows(sub):
    labels, rows = tuple(representation.BANK), []
    named = kenyon.glomeruli(sub.reference)
    for mode in (False, True):
        with frontend(mode):
            receptor = {k: kenyon.odour_receptors(k, representation.protocol("turner"))
                        for k in labels}
            pn = pd.DataFrame({k: kenyon.pn_glomeruli(k, representation.protocol("turner"))
                               .reindex(sorted(named)).fillna(kenyon.PN_REST_HZ if mode else 0.)
                               for k in labels})
            unit = pn.to_numpy() / np.linalg.norm(pn.to_numpy(), axis=0)
            cosine = (unit.T @ unit)[np.triu_indices(len(labels), 1)].mean()
            print(f"front={mode}: glomerular PN cosine {cosine:.6f}; glomeruli saturated for half the bank "
                  f"{((pn > kenyon.OLSEN[0]/2).mean(axis=1) >= .5).sum()}")
            rows += [{"front": mode, "odour": k, "masked": int(v.isna().sum())}
                     for k, v in receptor.items()]
            for a, b in (kenyon.SIMILAR, kenyon.DISSIMILAR):
                x, y = (receptor[kenyon.ODOURS.get(k, k)] for k in (a, b))
                print(f"{a}/{b}: shared masked {x.index[x.isna() & y.isna()].tolist()}; "
                      f"measured receptor r {np.tanh(representation.fisher(x.to_numpy(), y.to_numpy())):.6f}")
                aa, bb = (kenyon.ODOURS.get(k, k) for k in (a, b))
                with frontend(True):
                    observed = [kenyon.odour_rates(k, representation.protocol("turner"))
                                .reindex(pn.index).notna() for k in (aa, bb)]
                valid = observed[0] & observed[1]
                for mask, take in (("imputed", np.ones(len(pn), bool)), ("measured", valid)):
                    r = np.tanh(representation.fisher(pn.loc[take, aa].to_numpy(),
                                                      pn.loc[take, bb].to_numpy()))
                    print(f"{a}/{b}: {mask} PN r {r:.6f}, {int(np.sum(take))} glomeruli")
    print("Olsen Fig 1: DM4 (170,16.3), DL5 (167,11.8), VM7 (163,12.4), DM1 (144,44.8); no fit")
    return pd.DataFrame(rows)


def recording_bounds(prediction):
    rows = []
    for r in prediction.merge(kenyon.targets(), on=["observable", "kc_class"],
                               validate="one_to_one").itertuples():
        if r.observable.startswith("rate_hz"):
            rows.append((f"Fig 2B {r.kc_class} {r.observable}: {r.predicted:.4g}, recorded {r.value:g}",
                         bool(.5*r.value <= r.predicted <= 2*r.value)))
        elif r.observable == "v_th_mv":
            rows.append((f"Fig 2C {r.kc_class}: {r.predicted:.4g} mV, recorded {r.value:g} +/- {r.sem:g} SEM",
                         bool(abs(r.predicted-r.value) <= 2*r.sem)))
    return rows


def apl(sub, p):
    graph = kenyon.apl_split(sub)
    src = sub.select(["APL"])
    for name, cells in kenyon.kcs(sub).items():
        total, ca = sub.synapses(src, cells), graph.synapses(src, cells)
        print(f"APL {name}: CA {ca/len(cells):.5f}, other {(total-ca)/len(cells):.5f} contacts/cell")
    probes = np.concatenate([kenyon.sample(ids, kenyon.PROBES, 0)
                             for ids in kenyon.kcs(graph).values()])
    rows = []
    for reversal in E_I_BRACKET:
        with kenyon.preparation(reversal, frame="native", cells=graph.neurons.bodyId.iloc[probes]):
            got = kenyon.apl_responses(graph, p, 0)
        if got["censored"].any():
            raise ValueError("APL reversal bracket censored")
        dip = got["apl"].query("condition == 'intact' and apl_ns == 64").dip_mv.mean()
        rows.append({"e_i_mv": reversal, "dip_mv": dip})
    # The three values are sensitivity arms, not admissibility limits on the fitted reversal.
    with kenyon.preparation(kenyon.INADA_HOLD_MV, frame="native",
                            cells=graph.neurons.bodyId.iloc[probes]):
        got = kenyon.apl_responses(graph, p, 0)
    if got["censored"].any():
        raise ValueError("APL zero-driving-force endpoint censored")
    rows.append({"e_i_mv": kenyon.INADA_HOLD_MV,
                 "dip_mv": got["apl"].query("condition == 'intact' and apl_ns == 64").dip_mv.mean()})
    a, b = rows[-1], rows[2]
    for _ in range(8):
        if (a["dip_mv"] + 10) * (b["dip_mv"] + 10) > 0:
            print("Fig 5D is outside the solved E_I interval; closest measured value retained")
            break
        solved = (a["e_i_mv"] + b["e_i_mv"]) / 2
        with kenyon.preparation(solved, frame="native", cells=graph.neurons.bodyId.iloc[probes]):
            got = kenyon.apl_responses(graph, p, 0)
        if got["censored"].any():
            raise ValueError("APL reversal solve censored")
        dip = got["apl"].query("condition == 'intact' and apl_ns == 64").dip_mv.mean()
        row = {"e_i_mv": solved, "dip_mv": dip}
        rows.append(row)
        if abs(dip + 10) <= .25:
            break
        if (a["dip_mv"] + 10) * (dip + 10) > 0:
            a = row
        else:
            b = row
    best = min(rows, key=lambda r: abs(r["dip_mv"] + 10))
    solved, dip = best["e_i_mv"], best["dip_mv"]
    DIRECTORY.mkdir(exist_ok=True)
    (DIRECTORY / "20-apl.json").write_text(json.dumps({"e_i_mv": solved, "dip_mv": dip,
        "bracket": E_I_BRACKET, "matched": bool(abs(dip + 10) <= .25)}) + "\n")
    return pd.DataFrame(rows)


def main(blocks=BLOCKS, arms=ARMS, front=True, passes=PASSES, resume=False):
    c, p = connectome.load(), reflexes.PARAMS
    if not front:
        from learn2fly.learning.baseline import dpm_reference

        c = dpm_reference(c)
    sub, _, _ = kenyon.mushroom_body(c)
    DIRECTORY.mkdir(exist_ok=True)
    tables, checks = {}, []
    with frontend(front), kenyon.preparation(frame="native"), conditioning.apl_resistance(
            conditioning.APL_LOADED_MOHM):
        for block in blocks:
            started = time.perf_counter()
            if block == "ensemble":
                tables[block] = ensemble()
                tables["front"] = front_rows(sub)
            elif block == "apl":
                tables[block] = apl(sub, p)
                checks.append(("APL dip matches Fig 5D within 2.5%",
                               json.loads((DIRECTORY / "20-apl.json").read_text())["matched"]))
            else:
                graph = kenyon.apl_split(sub) if front else sub
                reversal = DIRECTORY / "20-apl.json"
                if front and not reversal.exists():
                    raise ValueError("run setpoint --blocks apl before solving")
                ei = json.loads(reversal.read_text())["e_i_mv"] if front else -78.4
                with kenyon.preparation(ei, frame="native"):
                    for arm in arms:
                        if block == "solve":
                            tables[f"solve-{arm}"] = solve(graph, p, arm, front, passes, resume)
                            last = tables[f"solve-{arm}"].tail(len(kenyon.CLASSES))
                            checks.append((f"{arm}: each identified class reaches its target +/- .01",
                                           bool((abs(last.probability-last.target) <= TOLERANCE).all())))
                        elif block == "bank":
                            tables |= {f"bank-{arm}-{k}": v for k, v in bank(graph, p, arm, front).items()
                                       if isinstance(v, pd.DataFrame)}
                        else:
                            g, params = frozen(graph, p, arm, front)
                            probes = np.concatenate([kenyon.sample(v, kenyon.PROBES)
                                                     for v in kenyon.kcs(g).values()])
                            with kenyon.preparation(frame="native", cells=g.neurons.bodyId.iloc[probes]):
                                tables[f"inada-{arm}"] = kenyon.calibration_table(g, params)
                                kenyon.print_table(f"{arm}: Fig 2", tables[f"inada-{arm}"], kenyon.targets())
                                checks += [(f"{arm}: {name}", ok)
                                           for name, ok in recording_bounds(tables[f"inada-{arm}"])]
                            responses = kenyon.responses(g, params, 0, single=True, held=True)
                            if responses["censored"].any():
                                raise ValueError(f"{arm}: Inada recording censored")
                            kenyon.print_table(f"{arm}: Inada held-out", kenyon.predictions(responses),
                                                kenyon.targets())
                            checks.append((f"{arm}: Fig S1G single-glomerulus peak <= 15 mV",
                                           bool(responses["single"].peak_mv.max() <= 15.)))
                            tables |= {f"inada-{arm}-{k}": v for k, v in responses.items()
                                       if isinstance(v, pd.DataFrame)}
            print(f"{block} wall {time.perf_counter()-started:.2f}s; no punishment", flush=True)
            for name, table in tables.items():
                table.to_parquet(f"{DATA}/setpoint-20-{'front' if front else 'old'}-{name}.parquet",
                                 index=False)
                learning.show(table.head(100), 5)
    return learning.verdict(checks) if checks else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blocks", nargs="+", choices=BLOCKS, default=BLOCKS)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    ap.add_argument("--old-front", action="store_true")
    ap.add_argument("--passes", type=int, default=PASSES, help="ensemble passes; 8 is the plan's checkpoint")
    ap.add_argument("--resume", action="store_true", help="continue from a frozen table on the same inputs")
    args = ap.parse_args()
    if args.passes < 1:
        ap.error("--passes must be positive")
    raise SystemExit(main(args.blocks, args.arms, not args.old_front, args.passes, args.resume))
