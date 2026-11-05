"""The joint model's evaluator ([joint model](research/validation/joint-model.md)): every observed
extension count through one observation model, the model's mechanisms and the boundary's parameters
read together.

Observables: Shiu, Sterne 2022's source data (`build_shiu2022`) and Shiu 2024 Table 9A. Conditions
run as branches of one settled session per preparation state, each a stimulus list on that state's
graph. Silencing is GtACR1's inhibitory light on the type, activation an excitatory light through
one saturating map; the sugar receptors take commanded rates, the labellar bristles a contact rate.

Mechanisms on the graph, rebuilt per candidate on one appended wiring (`Wiring`):
- modulation: a modulatory sender's synapses in the feeding territory feed the slow routes, an
  effective coefficient per transmitter and target group (gs positive, gb negative);
- Usnea's peptide hypothesis: Usnea's targets take a slow excitatory route besides its GABA;
- a terminal's gs multiplies its release and its gb divides it (lif.PRESYNAPTIC), so both act on
  the sweet terminals, whose GABA is all slow (`@presyn`).

The readout: an extension movement's pool (rostrum MN9, haustellum MN4) at its peak 200 ms rate,
one shared logistic, the pools OR'ed; a fly extends when any presentation does. theta and width
are fitted inside each read by likelihood, so they cost no simulation.
"""

# ruff: noqa: T201 - the report

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import optimize

from learn2fly import DATA
from learn2fly.core import lif, parallel, session
from learn2fly.validation import heldout, matched, reflexes, solver

COUNTS = f"{DATA}/shiu-2022/per-counts.parquet"
MOD_ROI = f"{DATA}/malecns-v1.0/modulatory-by-roi.parquet"  # build_modulatory_roi
SCOPE = matched.SCOPE
TERRITORY = ("GNG", "PRW")  # the feeding circuit's neuropils, where modulation is scoped
# Effective responses of declared target groups, not receptor identities: a target's transmitter
# does not name its modulatory receptors.
GROUPS = {"cholinergic": ("acetylcholine",), "inhibitory": ("gaba", "glutamate", "histamine")}
SHORT = {"dopamine": "da", "serotonin": "se", "octopamine": "oa"}
USNEA = "GNG175"
# Extension movements scored as PER (McKellar 2020: m9 protracts the rostrum, m4 extends the
# haustellum; Shiu 2022 names MN4, 6, 7 and 9 as extending segments, 6 and 7 the labella's).
POOLS = {"rostrum": ("MN9",), "haustellum": ("MN4a", "MN4b")}
BIN_MS, STEP_MS = 200.0, 50.0
CONTACT = ("BM_Taste",)  # labellar taste-bristle mechanosensory neurons, touched by a presentation
# Shiu 2024 Supp Table 9A (per-readout.md): (sucrose, line) -> ((off extended, n), (on extended, n))
TABLE_9A = {("50 mM", "Gr66a"): ((26, 30), (3, 30)), ("1 M", "Gr66a"): ((30, 30), (5, 30)),
            ("50 mM", "Ir94e"): ((24, 26), (3, 26)), ("1 M", "Ir94e"): ((25, 26), (20, 26))}  # fmt: skip
LIGHT = (1.8, 8.9, 17.8, 153.0)  # uW/mm2, Fig 4; 153 the standard activation
PRESENT_MS, GAP_MS = 600.0, 1000.0  # a presentation and the interval after it
# The feeding-scoped arm with every GABA synapse onto the sweet terminals on their slow route.
ARM = ("ref@excite=GNG642+GNG643@damp=.*\\d+m:0.5@relay=40@scalei=GNG592|GNG147>.*:2"
       "@scale=AN08B113>AN08B113:0.75@presyn=1:563")
TYPES = {"Zorro": "GNG215", "Clavicle": "ANXXX462a", "G2N-1": "GNG232", "Rattle": "GNG132", "Usnea": "GNG175",
         "FMIn": "GNG197", "Phantom": "GNG229", "Bract": ("DNge173", "DNge174"), "Fdg": "GNG588",
         "Roundup": "GNG108", "MN9": "MN9"}  # fmt: skip


@dataclasses.dataclass
class Boundary:
    """The boundary, state and mechanism parameters, read with the model's knobs."""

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
    touch: float = 0.0  # Hz: the bristles' rate while a presentation touches the labellum
    peptide: float = 0.0  # Usnea's slow excitatory route, per synapse of its fast weight
    da_cholinergic: float = 0.0  # modulation: slow weight per territory synapse, by group
    da_inhibitory: float = 0.0
    se_cholinergic: float = 0.0
    se_inhibitory: float = 0.0
    oa_cholinergic: float = 0.0
    oa_inhibitory: float = 0.0


@dataclasses.dataclass
class Wiring:
    """A bench graph's CSR with Usnea's targets appended once more (its peptide route, apart from
    its GABA), and where each mechanism writes on the slow route."""

    ptr: np.ndarray
    post: np.ndarray
    fast: np.ndarray
    slow: np.ndarray
    modulated: dict  # (transmitter, group) -> (edge positions, territory synapses)
    peptide: tuple  # (edge positions, synapses)
    memo: tuple = ()  # the last mechanisms' key and arrays, shared by every graph wired at them

    @classmethod
    def of(cls, g) -> Wiring:
        fast, slow = lif.routed(g)
        nt = g.neurons.nt.to_numpy()
        pep = np.concatenate([np.arange(g.ptr[i], g.ptr[i + 1]) for i in g.select([USNEA])])
        pre = np.r_[g.pre, g.pre[pep]]
        order = np.argsort(pre, kind="stable")
        at = np.empty(order.size, np.int64)
        at[order] = np.arange(order.size)
        ptr = np.r_[0, np.cumsum(np.bincount(pre, minlength=g.n))].astype(np.int64)
        roi = pd.read_parquet(MOD_ROI)
        roi = roi[roi.primary_post.isin(TERRITORY)].groupby(["body_pre", "body_post"]).n.sum()
        row = pd.Series(np.arange(g.n), index=g.neurons.bodyId.to_numpy())
        a, b = row.reindex(roi.index.get_level_values(0)).to_numpy(), row.reindex(roi.index.get_level_values(1)).to_numpy()
        senders = g.modulatory & ~g.neurons.superclass.astype(str).str.contains("sensory").to_numpy()
        keep = ~np.isnan(a) & ~np.isnan(b)
        keep[keep] &= senders[a[keep].astype(int)]
        a, b, n = a[keep].astype(np.int64), b[keep].astype(np.int64), roi.to_numpy()[keep]
        edges = np.concatenate([np.arange(g.ptr[i], g.ptr[i + 1]) for i in np.unique(a)])
        e = pd.Index(g.pre[edges].astype(np.int64) * g.n + g.post[edges]).get_indexer(a * g.n + b)
        a, b, n, e = a[e >= 0], b[e >= 0], n[e >= 0], edges[e[e >= 0]]
        modulated = {}
        for t in SHORT:
            for grp, nts in GROUPS.items():
                hit = (nt[a] == t) & np.isin(nt[b], nts)
                modulated[(t, grp)] = (at[e[hit]], n[hit].astype(np.float32))
        return cls(ptr, np.r_[g.post, g.post[pep]][order].astype(np.int32), np.r_[fast, np.zeros(pep.size, np.float32)][order],
                   np.r_[slow, np.zeros(pep.size, np.float32)][order], modulated,
                   (at[g.post.size + np.arange(pep.size)], np.abs(g.weight[pep]).astype(np.float32)))  # fmt: skip

    def graphs(self, gs: list, b: Boundary) -> list:
        """`gs`' rule tables on this wiring at `b`'s mechanisms; one fresh weight array, so the GPU
        partitions once for all of them."""
        key = (b.peptide, *(getattr(b, f"{SHORT[t]}_{grp}") for t, grp in self.modulated))
        if not self.memo or self.memo[0] != key:
            slow = self.slow.copy()
            for (t, grp), (pos, n) in self.modulated.items():
                slow[pos] += getattr(b, f"{SHORT[t]}_{grp}") * n
            slow[self.peptide[0]] = b.peptide * self.peptide[1]
            self.memo = (key, self.fast.copy(), slow)
        _, weight, slow = self.memo
        out = []
        for g in gs:
            kept = {f.name: getattr(g, f.name) for f in dataclasses.fields(g)
                    if f.init and f.name not in ("reference", "reference_rows", "rule_memo", "ptr", "post", "weight", "w_slow")}  # fmt: skip
            out.append(solver._tabled(matched.Adapted)(**kept, ptr=self.ptr, post=self.post, weight=weight, w_slow=slow))
        return out


def cells(g, name: str) -> np.ndarray:
    t = TYPES.get(name, name)
    return g.select(list(t) if isinstance(t, tuple) else [t])


def light(i: float, b: Boundary) -> float:
    return b.gmax * i / (i + b.ihalf)


def presentations(sugar: np.ndarray, hz: float, extra: tuple = (), touch: tuple = ()) -> tuple[tuple, list[tuple[float, float]]]:
    """Three sugar presentations, each touching the bristles at `touch` (cells, Hz), the extra
    stimuli on throughout, and the read windows."""
    stim, wins = list(extra), []
    for k in range(3):
        a = 200.0 + k * (PRESENT_MS + GAP_MS)
        stim.append(lif.Stimulus(sugar, hz, a, a + PRESENT_MS))
        if touch and touch[1] > 0:
            stim.append(lif.Stimulus(touch[0], touch[1], a, a + PRESENT_MS))
        wins.append((a + 50.0, a + PRESENT_MS))
    return tuple(stim), wins


def peaks(runs, pools: dict, wins) -> np.ndarray:
    """Per seed, window and pool, the peak per-cell rate over BIN_MS bins stepped by STEP_MS."""
    out = np.zeros((len(runs), len(wins), len(pools)))
    every = np.concatenate(list(pools.values()))
    for i, s in enumerate(runs):
        sel = np.isin(s.neuron, every)
        nrn, tms = s.neuron[sel], s.t_ms[sel]
        for j, (a, z) in enumerate(wins):
            starts = np.arange(a, max(a, z - BIN_MS) + 1e-9, STEP_MS)
            for k, ids in enumerate(pools.values()):
                t = np.sort(tms[np.isin(nrn, ids) & (tms >= a) & (tms < z)])
                hits = np.searchsorted(t, starts + BIN_MS) - np.searchsorted(t, starts)
                out[i, j, k] = hits.max() / ids.size / (BIN_MS / 1000)
    return out


def p_any(rates: np.ndarray, theta: float, width: float) -> float:
    """The fraction of individuals extending on any presentation through any pool, over seeds."""
    p = 1 / (1 + np.exp(-(rates - theta) / max(width, 1e-3)))
    return float(np.mean(1 - np.prod(1 - p, axis=(1, 2))))


def loglik(k: int, n: int, p: float) -> float:
    p = min(max(p, 1e-3), 1 - 1e-3)
    return k * np.log(p) + (n - k) * np.log(1 - p)


def evaluate(bench: solver.Bench, model: solver.Model, x: np.ndarray, b: Boundary, seeds: list[int],
             wiring: Wiring, light_levels: tuple = LIGHT) -> dict:  # fmt: skip
    """Every observable's simulated pool peaks, the fitted readout and the log-likelihood per assay."""
    t_start = time.time()
    bench.wire = lambda g: wiring.graphs([g], b)[0]
    counts = pd.read_parquet(COUNTS)
    names = [k.name for k in model.knobs]
    i_grn, i_g2 = names.index("sugar receptor efficacy"), names.index("G2N-1 and Clavicle efficacy")
    states = (("fed", 0.0), ("deprived 24 h", b.s24), ("deprived 48 h", b.s48))
    built = []
    for _, s in states:
        xs = np.array(x, float)
        xs[i_grn], xs[i_g2] = 1 + b.a_grn * s, 1 + b.a_g2 * s
        built.append(bench.build(model.at(xs)))
    graphs = [g for g, _ in built]
    obs, plaus = [], {"ignited": 0}
    for (state, _), g, (_, p) in zip(states, graphs, built, strict=True):
        pools = {k: g.select(list(v)) for k, v in POOLS.items()}
        sugar, touch = g.select(reflexes.SUGAR), (g.select(list(CONTACT)), b.touch)
        groups, keys = [], []
        if state == "deprived 24 h":  # silencing, Fig 1E and 2E at 50 mM, Fig 1 supplement 2C at 100 mM
            for conc, hz in (("50 mM", b.r50), ("100 mM", b.r100)):
                panels = ("Figure 1E", "Figure 2E") if conc == "50 mM" else ("Figure 1- Supplement 2C",)
                exp = counts[counts.panel.isin(panels) & (counts.role == "experimental")]
                for t in [None, *sorted(set(exp.type.dropna()) & set(TYPES))]:
                    extra = () if t is None else (lif.Stimulus(cells(g, t), 0.0, 0.0, 6000.0, conductance_ns=b.gtacr, inhibitory=True),)
                    stim, wins = presentations(sugar, hz, extra, touch)
                    groups.append(stim)
                    keys.append(("silencing " + conc, t, wins))
        else:  # activation, Fig 4: the light on 5 s, scored within it
            for t in [*TYPES, "Sugar GRNs"]:
                for i in light_levels:
                    if t == "Sugar GRNs":
                        stim = (lif.Stimulus(sugar, b.rmax * i / (i + b.ihalf_r), 200.0, 5200.0),)
                    else:
                        stim = (lif.Stimulus(cells(g, t), 0.0, 200.0, 5200.0, conductance_ns=light(i, b)),)
                    groups.append(stim)
                    keys.append((f"activation {state}", (t, i), [(250.0, 5200.0)]))
            if state == "fed":  # Table 9A, water-satiated, food state unstated: read in the fed state
                bitter, ir94e = g.select(reflexes.BITTER), g.select(list(heldout.load().query("assay == 'ir94e'").types.iloc[0]))
                for conc, hz in (("50 mM", b.r50), ("1 M", b.r1m)):
                    for line, sel in (("none", None), ("Gr66a", bitter), ("Ir94e", ir94e)):
                        extra = () if sel is None else (lif.Stimulus(sel, b.rmax * 153 / (153 + b.ihalf_r), 0.0, 6000.0),)
                        stim, wins = presentations(sugar, hz, extra, touch)
                        groups.append(stim)
                        keys.append(("table 9A", (conc, line), wins))
                groups.append(())
                keys.append(("blank", None, [(250.0, 6000.0)]))
        base = session.Session(g, p, seeds)
        base.run(solver.SETTLE_MS)
        ms = 6200.0  # the activation light's end and a second of return
        results = [r for launch in matched.branches(base, ms, groups) for r in launch]
        parallel.release_gpu_cache()
        plaus["ignited"] += sum(matched.ignited(r, bench.free, ms) for runs in results for r in runs)
        for (assay, label, wins), runs in zip(keys, results, strict=True):
            rates = peaks(runs, pools, wins)
            if assay == "blank":
                plaus["blank peak Hz"] = float(rates.max(axis=(1, 2)).mean())
                continue
            if assay.startswith("activation") or (assay == "table 9A" and label[1] == "none"):  # the return
                plaus[f"late peak Hz, {assay} {label}"] = float(peaks(runs, pools, [(ms - 700.0, ms)]).max(axis=(1, 2)).mean())
            obs.append((assay, label, rates))
    rows = []
    for assay, label, rates in obs:
        if assay.startswith("silencing"):
            conc = " ".join(assay.split()[1:3])
            panels = ("Figure 1E", "Figure 2E") if conc == "50 mM" else ("Figure 1- Supplement 2C",)
            sub = counts[counts.panel.isin(panels)]
            sel = sub[(sub.role == "control")] if label is None else sub[(sub.role == "experimental") & (sub.type == label)]
            rows += [(assay, label or "intact", r.extended, r.n, rates) for r in sel.itertuples()]
        elif assay.startswith("activation"):
            t, i = label
            state = "fed" if "fed" in assay else "food-deprived 48 h"
            sub = counts[(counts.panel == "Figure 4") & (counts.type == t) & (counts.state == state) & (counts.light == LIGHT.index(i) + 1)]
            rows += [(assay, f"{t} {i}", r.extended, r.n, rates) for r in sub.itertuples()]
        elif assay == "table 9A":
            conc, line = label
            if line == "none":
                rows += [(assay, f"{conc} {ln} off", *TABLE_9A[(conc, ln)][0], rates) for ln in ("Gr66a", "Ir94e")]
            else:
                rows.append((assay, f"{conc} {line} on", *TABLE_9A[(conc, line)][1], rates))

    def nll(z):
        return -sum(loglik(k, n, p_any(rt, z[0], np.exp(z[1]))) for _, _, k, n, rt in rows)

    starts = [(q, np.log(w)) for q in np.percentile([rt.max() for *_, rt in rows], (25, 50, 75)) for w in (3.0, 15.0)]
    fit = min((optimize.minimize(nll, z0, method="Nelder-Mead") for z0 in starts), key=lambda r: r.fun)
    theta, width = float(fit.x[0]), float(np.exp(np.clip(fit.x[1], np.log(0.5), np.log(200.0))))
    table = pd.DataFrame([(a, lab, k, n, k / n, p_any(rt, theta, width), loglik(k, n, p_any(rt, theta, width)), *rt.max(axis=1).mean(axis=0))
                          for a, lab, k, n, rt in rows], columns=["assay", "condition", "extended", "n", "observed", "predicted", "loglik", *POOLS])  # fmt: skip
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
        solver.Knob("G2N-1 and Clavicle efficacy", "efficacy", ("type", ("GNG232", "ANXXX462a")), 1.0, (0.2, 4.0)),
        # Chu 2014's GABA-B on the sweet terminals, at the arm's @presyn routing (every GABA synapse slow)
        solver.Knob("sweet terminal GABA-B", "presynaptic", ("type", tuple(reflexes.SUGAR)), 1.0, (0.05, 5.0))))


# The fit: every knob, boundary and mechanism parameter at once (Matthew, 2026-11-04), scored on
# the counts' likelihood, the step-24 solver rows read in the fed state, and plausibility alone
# where nothing is observed: ignition, and a pool still extending a second after its stimulus.
W_SOLVER, W_LATE, LATE_HZ = 50.0, 5.0, 20.0
HUNGER = ("sugar receptor efficacy", "G2N-1 and Clavicle efficacy")  # set by the state, not sampled
SPACE = {  # name: (low, high, log)
    "r50": (55.0, 100.0, False), "d100": (0.0, 60.0, False), "d1m": (0.0, 150.0, False),
    "gmax": (0.3, 10.0, True), "ihalf": (2.0, 200.0, True), "rmax": (50.0, 300.0, False),
    "ihalf_r": (2.0, 200.0, True), "gtacr": (1.0, 20.0, True), "s24": (0.0, 1.0, False),
    "a_grn": (0.0, 3.0, False), "a_g2": (0.0, 3.0, False), "touch": (0.0, 100.0, False),
    "peptide": (0.0, 0.5, False), **{f"{t}_{g}": (-0.3, 0.3, False) for t in SHORT.values() for g in GROUPS},
}


def boundary(v: dict) -> Boundary:
    v = dict(v)
    v["r100"] = v["r50"] + v.pop("d100")
    v["r1m"] = v["r100"] + v.pop("d1m")
    return Boundary(**v)


def score(bench: solver.Bench, m: solver.Model, x: np.ndarray, b: Boundary, seeds: list[int], wiring: Wiring) -> dict:
    out = evaluate(bench, m, x, b, seeds, wiring)
    fed = np.array(x, float)
    for name in HUNGER:
        fed[[k.name for k in m.knobs].index(name)] = 1.0
    reading, table = solver.read(bench, m.at(fed), stop=True)
    bench.wire = None
    late = [v for k, v in out["plausibility"].items() if k.startswith("late")]
    persist = sum(max(0.0, v - LATE_HZ) for v in late) / LATE_HZ
    out |= {"solver": solver.loss(table), "persist": persist, "failure": reading.failure, "rows": table}
    out["score"] = -out["loglik"] + W_SOLVER * out["solver"] + W_LATE * persist + 1e4 * out["plausibility"]["ignited"]
    return out


def main() -> int:
    import optuna  # noqa: PLC0415 - the fit's alone

    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=87)
    ap.add_argument("--study", default="joint-1")
    a = ap.parse_args()
    from learn2fly.core import connectome  # noqa: PLC0415

    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    with solver.Bench(connectome.load(), ARM, a.seeds, a.seed0) as bench:
        m = dataclasses.replace(model(bench), arm=bench.arm)
        wiring = Wiring.of(bench.g)
        free = [k for k in m.knobs if k.name not in HUNGER]
        study = optuna.create_study(study_name=a.study, storage=f"sqlite:///{DATA}/solver/{a.study}.db", load_if_exists=True,
                                    sampler=optuna.samplers.TPESampler(multivariate=True, group=True, n_startup_trials=24, seed=0))  # fmt: skip
        if not study.trials:
            study.enqueue_trial({k.name: k.value for k in free} | {k: v for k, v in dataclasses.asdict(Boundary()).items() if k in SPACE}
                                | {"d100": 35.0, "d1m": 40.0})  # fmt: skip

        def objective(trial) -> float:
            x = np.array([1.0 if k.name in HUNGER else trial.suggest_float(k.name, *k.limits()) for k in m.knobs])
            b = boundary({n: trial.suggest_float(n, lo, hi, log=log) for n, (lo, hi, log) in SPACE.items()})
            out = score(bench, m, x, b, seeds, wiring)
            for k in ("loglik", "solver", "persist", "theta", "width", "seconds"):
                trial.set_user_attr(k, float(out[k]))
            trial.set_user_attr("per assay", out["per assay"])
            trial.set_user_attr("ignited", int(out["plausibility"]["ignited"]))
            print(f"trial {trial.number}: score {out['score']:.1f} = -loglik {-out['loglik']:.1f} + solver {out['solver']:.2f}"
                  f" + persist {out['persist']:.1f}; ignited {out['plausibility']['ignited']}; {out['seconds']:.0f} s", flush=True)  # fmt: skip
            return out["score"]

        study.optimize(objective, n_trials=a.trials, gc_after_trial=True)
        best = study.best_trial
        print(f"best trial {best.number}: score {best.value:.1f}\n{json.dumps(best.params, indent=1)}\n{best.user_attrs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
