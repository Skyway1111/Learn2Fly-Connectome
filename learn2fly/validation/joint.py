"""The joint model's evaluator ([joint model](research/validation/joint-model.md)): every observed
extension count through one observation model, the model's mechanisms and the boundary's parameters
read together.

Observables: Shiu, Sterne 2022's source data (`build_shiu2022`) and Shiu 2024 Table 9A. Conditions
run as branches of one settled session per preparation state, each a stimulus list on that state's
graph. Silencing is GtACR1's inhibitory light on the type, activation an excitatory light through
one saturating map; the sugar receptors take commanded rates. A presentation extends with
probability sigmoid((MN9 Hz - theta) / width), a fly when any of its presentations does; theta and
width are fitted inside each read by likelihood, so they cost no simulation.
"""

# ruff: noqa: T201 - the report

from __future__ import annotations

import dataclasses
import json
import time

import numpy as np
import pandas as pd
from scipy import optimize

from learn2fly import DATA
from learn2fly.core import lif, parallel, session
from learn2fly.validation import heldout, matched, reflexes, solver

COUNTS = f"{DATA}/shiu-2022/per-counts.parquet"
SCOPE = matched.SCOPE
# Shiu 2024 Supp Table 9A (per-readout.md): (sucrose, line) -> ((off extended, n), (on extended, n))
TABLE_9A = {("50 mM", "Gr66a"): ((26, 30), (3, 30)), ("1 M", "Gr66a"): ((30, 30), (5, 30)),
            ("50 mM", "Ir94e"): ((24, 26), (3, 26)), ("1 M", "Ir94e"): ((25, 26), (20, 26))}  # fmt: skip
LIGHT = (1.8, 8.9, 17.8, 153.0)  # uW/mm2, Fig 4; 153 the standard activation
PRESENT_MS, GAP_MS = 600.0, 1000.0  # a presentation and the interval after it
TYPES = {"Zorro": "GNG215", "Clavicle": "ANXXX462a", "G2N-1": "GNG232", "Rattle": "GNG132", "Usnea": "GNG175",
         "FMIn": "GNG197", "Phantom": "GNG229", "Bract": ("DNge173", "DNge174"), "Fdg": "GNG588",
         "Roundup": "GNG108", "MN9": "MN9"}  # fmt: skip


@dataclasses.dataclass
class Boundary:
    """The boundary and state parameters, read with the model's knobs."""

    r50: float = 75.0  # commanded sugar Hz for 50 mM, 100 mM and 1 M (sugar-input.md)
    r100: float = 110.0
    r1m: float = 150.0
    gmax: float = 2.0  # nS: central light c(I) = gmax I / (I + ihalf)
    ihalf: float = 20.0
    rmax: float = 150.0  # Hz: a receptor's light-driven rate, rmax I / (I + ihalf_r)
    ihalf_r: float = 20.0
    gtacr: float = 5.0  # nS: GtACR1's inhibitory light
    s24: float = 0.5  # hunger state levels, fed 0
    s48: float = 1.0
    a_grn: float = 0.5  # efficacy per unit state at the sugar receptors and at G2N-1 and Clavicle
    a_g2: float = 0.5


def cells(g, name: str) -> np.ndarray:
    t = TYPES.get(name, name)
    return g.select(list(t) if isinstance(t, tuple) else [t])


def light(i: float, b: Boundary) -> float:
    return b.gmax * i / (i + b.ihalf)


def presentations(sugar: np.ndarray, hz: float, extra: tuple = ()) -> tuple[tuple, list[tuple[float, float]]]:
    """Three sugar presentations, the extra stimuli on throughout, and the read windows."""
    stim, wins = list(extra), []
    for k in range(3):
        a = 200.0 + k * (PRESENT_MS + GAP_MS)
        stim.append(lif.Stimulus(sugar, hz, a, a + PRESENT_MS))
        wins.append((a + 50.0, a + PRESENT_MS))
    return tuple(stim), wins


def per_rates(runs, mn9, wins) -> np.ndarray:
    """MN9 Hz (mean of the cells) per seed and window."""
    return np.array([[np.isin(s.neuron, mn9)[(s.t_ms >= a) & (s.t_ms < z)].sum() / mn9.size / ((z - a) / 1000) for a, z in wins] for s in runs])


def p_any(rates: np.ndarray, theta: float, width: float) -> float:
    """The fraction of individuals extending on any presentation, over seeds."""
    p = 1 / (1 + np.exp(-(rates - theta) / max(width, 1e-3)))
    return float(np.mean(1 - np.prod(1 - p, axis=1)))


def loglik(k: int, n: int, p: float) -> float:
    p = min(max(p, 1e-3), 1 - 1e-3)
    return k * np.log(p) + (n - k) * np.log(1 - p)


def evaluate(bench: solver.Bench, model: solver.Model, x: np.ndarray, b: Boundary, seeds: list[int],
             light_levels: tuple = LIGHT) -> dict:  # fmt: skip
    """Every observable's simulated rates, the fitted readout and the log-likelihood per assay."""
    t_start = time.time()
    counts = pd.read_parquet(COUNTS)
    names = [k.name for k in model.knobs]
    i_grn, i_g2 = names.index("sugar receptor efficacy"), names.index("G2N-1 and Clavicle efficacy")
    obs = []  # (assay, label, observed extended, n, rates per seed and window)
    plaus = {}
    for state, s in (("fed", 0.0), ("deprived 24 h", b.s24), ("deprived 48 h", b.s48)):
        xs = np.array(x, float)
        xs[i_grn], xs[i_g2] = 1 + b.a_grn * s, 1 + b.a_g2 * s
        g, p = bench.build(model.at(xs))
        mn9, sugar = g.select(reflexes.MN9), g.select(reflexes.SUGAR)
        groups, keys = [], []
        if state == "deprived 24 h":  # silencing, Fig 1E and 2E at 50 mM, Fig 1 supplement 2C at 100 mM
            for conc, hz in (("50 mM", b.r50), ("100 mM", b.r100)):
                panels = ("Figure 1E", "Figure 2E") if conc == "50 mM" else ("Figure 1- Supplement 2C",)
                exp = counts[counts.panel.isin(panels) & (counts.role == "experimental")]
                for t in [None, *sorted(set(exp.type.dropna()))]:
                    if t is not None and t not in TYPES:
                        continue
                    extra = () if t is None else (lif.Stimulus(cells(g, t), 0.0, 0.0, 6000.0, conductance_ns=b.gtacr, inhibitory=True),)
                    stim, wins = presentations(sugar, hz, extra)
                    groups.append(stim)
                    keys.append(("silencing " + conc, t, wins))
        else:
            levels = light_levels if state != "deprived 24 h" else ()
            for t in [*[k for k in TYPES if k != "MN9"], "MN9", "Sugar GRNs"]:
                for i in levels:
                    if t == "Sugar GRNs":
                        stim = (lif.Stimulus(sugar, b.rmax * i / (i + b.ihalf_r), 200.0, 1200.0),)
                    else:
                        stim = (lif.Stimulus(cells(g, t), 0.0, 200.0, 1200.0, conductance_ns=light(i, b)),)
                    groups.append(stim)
                    keys.append((f"activation {state}", (t, i), [(250.0, 1200.0)]))
            if state == "fed":  # Table 9A, water-satiated, food state unstated: read in the fed state
                bitter, ir94e = g.select(reflexes.BITTER), g.select(list(heldout.load().query("assay == 'ir94e'").types.iloc[0]))
                for conc, hz in (("50 mM", b.r50), ("1 M", b.r1m)):
                    for line, sel in (("none", None), ("Gr66a", bitter), ("Ir94e", ir94e)):
                        extra = () if sel is None else (lif.Stimulus(sel, b.rmax * 153 / (153 + b.ihalf_r), 0.0, 6000.0),)
                        stim, wins = presentations(sugar, hz, extra)
                        groups.append(stim)
                        keys.append(("table 9A", (conc, line), wins))
                groups.append(())
                keys.append(("blank", None, [(0.0, 4000.0)]))
        base = session.Session(g, p, seeds)
        base.run(solver.SETTLE_MS)
        ms = max(z for _, _, w in keys for _, z in w) + 1000.0  # the last 700 ms read the return
        results = [r for launch in matched.branches(base, ms, groups) for r in launch]
        parallel.release_gpu_cache()
        for (assay, label, wins), runs in zip(keys, results, strict=True):
            rates = per_rates(runs, mn9, wins)
            if assay == "blank":
                plaus["blank MN9 Hz"] = float(rates.mean())
                plaus["ignited"] = sum(matched.ignited(r, bench.free, ms) for r in runs)
                continue
            if assay == "table 9A" and label[1] == "none":  # the return after the last presentation
                plaus[f"late MN9 Hz, {label[0]}"] = float(per_rates(runs, mn9, [(ms - 700.0, ms)]).mean())
            obs.append((assay, label, rates))
    # pair simulated conditions with their counts
    rows = []
    for assay, label, rates in obs:
        if assay.startswith("silencing"):
            conc = assay.split()[1] + " " + assay.split()[2]
            panels = ("Figure 1E", "Figure 2E") if conc == "50 mM" else ("Figure 1- Supplement 2C",)
            sub = counts[counts.panel.isin(panels)]
            sel = sub[(sub.role == "control")] if label is None else sub[(sub.role == "experimental") & (sub.type == label)]
            for r in sel.itertuples():
                rows.append((assay, label or "intact", r.extended, r.n, rates))
        elif assay.startswith("activation"):
            t, i = label
            state = "fed" if "fed" in assay else "food-deprived 48 h"
            sub = counts[(counts.panel == "Figure 4") & (counts.type == t) & (counts.state == state) & (counts.light == LIGHT.index(i) + 1)]
            for r in sub.itertuples():
                rows.append((assay, f"{t} {i}", r.extended, r.n, rates))
        elif assay == "table 9A":
            conc, line = label
            if line == "none":
                for ln in ("Gr66a", "Ir94e"):
                    k, n = TABLE_9A[(conc, ln)][0]
                    rows.append((assay, f"{conc} {ln} off", k, n, rates))
            else:
                k, n = TABLE_9A[(conc, line)][1]
                rows.append((assay, f"{conc} {line} on", k, n, rates))
    def nll(z):
        return -sum(loglik(k, n, p_any(rt, z[0], np.exp(z[1]))) for _, _, k, n, rt in rows)
    fit = optimize.minimize(nll, [10.0, np.log(3.0)], method="Nelder-Mead")
    theta, width = fit.x[0], float(np.exp(fit.x[1]))
    table = pd.DataFrame([(a, lab, k, n, k / n, p_any(rt, theta, width), loglik(k, n, p_any(rt, theta, width)), float(rt.mean()))
                          for a, lab, k, n, rt in rows], columns=["assay", "condition", "extended", "n", "observed", "predicted", "loglik", "MN9 Hz"])  # fmt: skip
    return {"table": table, "theta": theta, "width": width, "loglik": float(table.loglik.sum()),
            "per assay": table.groupby("assay").loglik.sum().to_dict(), "plausibility": plaus, "seconds": time.time() - t_start}


def model(bench: solver.Bench) -> solver.Model:
    """`feeding-scoped` with native adaptation on the stabilizer scope and the hunger efficacies."""
    m = solver.BUILT["feeding-scoped"](bench)
    scope = ("bodyId", tuple(str(i) for i in json.load(open(SCOPE))["scope"]))
    return dataclasses.replace(m, name="joint", knobs=(
        *m.knobs,
        solver.Knob("adaptation, stabilizer scope", "adaptation", scope, 0.01, (0.0, 0.05)),
        solver.Knob("sugar receptor efficacy", "efficacy", ("type", tuple(reflexes.SUGAR)), 1.0, (0.2, 4.0)),
        solver.Knob("G2N-1 and Clavicle efficacy", "efficacy", ("type", ("GNG232", "ANXXX462a")), 1.0, (0.2, 4.0))))
