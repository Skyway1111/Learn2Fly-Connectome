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
through a Weibull with guess and lapse; a fly extends when any read does. Flies are a population:
an individual's effector level is log-normal around its line's, a line's around the light's, so
each effector runs on a dose ladder. The readout, light maps and spreads are profiled inside each
read by marginal likelihood, so they cost no simulation.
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
from scipy import optimize, special, stats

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
         "Roundup": "GNG108", "MN9": "MN9", "Cleaver": "GNG528", "Fudog": "DNg67"}  # fmt: skip
# Activation panels at the standard light. Their flies are "raised as above" on retinal food, the
# deprivation being Fig 4's exception (Methods), so they read in the fed state.
STANDARD = ("Figure 1D", "Figure 2D", "Figure 1- Supplement 2B")
SILENCING = {"50 mM": ("Figure 1E", "Figure 2E"), "100 mM": ("Figure 1- Supplement 2C",)}
# Fig 1D's SS43877 pair reads control 24/30 and CsChrimson 0/30 in the source data, every other
# control at 0 or 1: a probable column swap, kept out of the likelihood and recorded.
EXCLUDED = ("SS44877/+", "SS44877>CsChrimson")
MOTOR = r"^MN\d"  # every proboscis motor pool, read for the blank and the return
# The population: an individual's effector level is its line's dose times a log-normal factor, so
# each effector runs on a dose ladder and an individual reads between rungs (log-linear), under
# the first rung as the unstimulated reference. family -> rungs
LADDERS = {"chrimson": 0.05 * 10 ** (0.25 * np.arange(11)),  # nS of CsChrimson on the type
           "grn": 3.0 * 10 ** (0.25 * np.arange(9)),  # Hz commanded on the receptors
           "gtacr": 0.5 * 2.0 ** np.arange(6)}  # nS of GtACR1's inhibitory light  # fmt: skip
FAMILIES = (None, "chrimson", "grn", "gtacr")
NODES = 12  # Gauss-Hermite nodes over an individual's and a line's log-normal factors
# The readout, profiled per read by marginal likelihood: (name, low, high, start), all but the
# log-sds fitted in log. A read extends by a Weibull in its pool's peak rate (scale lam, shape
# beta), so a silent pool never does; a fly by guess + (1 - guess - lapse) times its individual
# probability over every read. Guess is bounded by its measurement, the light-only controls' 95%
# upper limit, so a pool the network leaves silent cannot hide in it. Each line's expression is
# log-normal at sd tau, integrated out.
READOUT = (("lam", 1.0, 400.0, 60.0), ("beta", 0.3, 20.0, 3.0), ("guess", 1e-4, None, 0.005), ("lapse", 1e-4, 0.3, 0.05),
           ("gmax", 0.05, 30.0, 2.0), ("ihalf", 1.0, 3000.0, 100.0),  # nS: CsChrimson, c(I) = gmax I / (I + ihalf)
           ("rmax", 10.0, 400.0, 150.0), ("ihalf_r", 1.0, 3000.0, 30.0),  # Hz: a receptor's light-driven rate
           ("gtacr", 2.0, 30.0, 4.0),  # nS: GtACR1 silences: above the silenced types' largest leak, 1.6
           ("sigma_a", 0.05, 2.0, 0.6), ("sigma_s", 0.05, 2.0, 0.6), ("tau", 0.01, 2.0, 0.5))  # fmt: skip
LINEAR = ("sigma_a", "sigma_s", "tau")


@dataclasses.dataclass
class Boundary:
    """The boundary, state and mechanism parameters, read with the model's knobs."""

    r50: float = 75.0  # commanded sugar Hz for 50 mM, 100 mM and 1 M (sugar-input.md)
    r100: float = 110.0
    r1m: float = 150.0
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
        if g.edge_x is not None:
            msg = "Wiring appends and reorders edges; a per-edge release selector would need the same map"
            raise ValueError(msg)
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


def extend(rates: np.ndarray, z: dict) -> np.ndarray:
    """An individual's extension probability over its reads, the last two axes (windows, pools)."""
    return 1 - np.exp(-np.sum((np.maximum(rates, 0.0) / z["lam"]) ** z["beta"], axis=(-2, -1)))


def loglik(k, n, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return k * np.log(p) + (n - k) * np.log(1 - p)


class Population:
    """Rows' ladders padded into one array (rows, rungs + 1, seeds, windows, pools), the reference
    first; the fly-level extension probability over individuals and lines, and the counts' marginal
    log-likelihood with each line's expression integrated out."""

    def __init__(self, ladders: list[np.ndarray], families: list, intensity: list[float], lines: list, k, n):
        top_l, top_w = max(a.shape[0] for a in ladders), max(a.shape[2] for a in ladders)
        self.r = np.zeros((len(ladders), top_l, ladders[0].shape[1], top_w, ladders[0].shape[3]))  # a missing read is silent
        for i, a in enumerate(ladders):
            self.r[i, : a.shape[0], :, : a.shape[2]] = a
            self.r[i, a.shape[0] :, :, : a.shape[2]] = a[-1]
        self.fam, self.i = np.array([FAMILIES.index(f) for f in families]), np.array(intensity, float)
        rungs = [np.array([1.0, np.e]), *(LADDERS[f] for f in FAMILIES[1:])]  # no ladder: position 0
        self.first, self.step = np.log([r[0] for r in rungs])[self.fam], np.log([r[1] / r[0] for r in rungs])[self.fam]
        self.rungs = np.array([0, *(r.size for r in rungs[1:])])[self.fam]
        names = sorted({ln for ln in lines if ln is not None})
        self.line, self.names = np.array([-1 if ln is None else names.index(ln) for ln in lines]), names
        self.k, self.n = np.asarray(k, float), np.asarray(n, float)
        x, w = np.polynomial.hermite.hermgauss(NODES)
        self.x, self.w = np.sqrt(2) * x, w / np.sqrt(np.pi)

    def position(self, z: dict, shift: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Rung index and fraction at log-dose offsets `shift` (rows, ...)."""
        light, rate = z["gmax"] * self.i / (self.i + z["ihalf"]), z["rmax"] * self.i / (self.i + z["ihalf_r"])
        dose = np.select([self.fam == 1, self.fam == 2, self.fam == 3], [light, rate, np.full(self.i.size, z["gtacr"])], 1.0)
        ex = (slice(None),) + (None,) * (shift.ndim - 1)
        pos = np.clip((np.log(dose)[ex] + shift - self.first[ex]) / self.step[ex] + 1, 0, self.rungs[ex])
        lo = np.minimum(np.floor(pos), np.maximum(self.rungs - 1, 0)[ex]).astype(np.int64)
        return lo, pos - lo

    def p(self, z: dict, u: np.ndarray) -> np.ndarray:
        """Fly-level extension at line offsets `u` (rows, lines' nodes), over individuals."""
        per = extend(self.r, z).mean(axis=2)  # (rows, rungs + 1): each rung's fraction over seeds
        sigma = np.where(self.fam == 3, z["sigma_s"], z["sigma_a"])
        lo, f = self.position(z, u[:, :, None] + sigma[:, None, None] * self.x)
        flat = lo.reshape(len(per), -1)
        a = np.take_along_axis(per, flat, 1).reshape(lo.shape)
        b = np.take_along_axis(per, np.minimum(flat + 1, per.shape[1] - 1), 1).reshape(lo.shape)
        return z["guess"] + (1 - z["guess"] - z["lapse"]) * ((a + (b - a) * f) @ self.w)

    def loglik(self, z: dict) -> tuple[float, np.ndarray]:
        """The marginal log-likelihood and each line's posterior mean log offset."""
        grouped = self.line >= 0
        ll = loglik(self.k[:, None], self.n[:, None], self.p(z, z["tau"] * self.x[None] * grouped[:, None]))
        s = np.zeros((len(self.names), NODES))
        np.add.at(s, self.line[grouped], ll[grouped])
        s += np.log(self.w)
        post = np.exp(s - special.logsumexp(s, axis=1, keepdims=True)) @ (z["tau"] * self.x)
        return float(ll[~grouped, 0].sum() + special.logsumexp(s, axis=1).sum()), post

    def median(self, z: dict, u: np.ndarray) -> np.ndarray:
        """The median individual's pool peaks at line offsets `u` (rows,): (rows, pools)."""
        lo, f = self.position(z, u)
        idx = lo[:, None, None, None, None]
        a = np.take_along_axis(self.r, idx, 1)[:, 0]
        b = np.take_along_axis(self.r, np.minimum(idx + 1, self.r.shape[1] - 1), 1)[:, 0]
        return (a + (b - a) * f[:, None, None, None]).max(axis=2).mean(axis=1)


def evaluate(bench: solver.Bench, model: solver.Model, x: np.ndarray, b: Boundary, seeds: list[int],
             wiring: Wiring) -> dict:  # fmt: skip
    """Every observable's pool peaks on its dose ladder, the population readout fitted by likelihood,
    the log-likelihood per assay and the plausibility reads: a blank per state, and every motor pool
    a second after each stimulus, at the rungs the fitted population reaches."""
    t_start = time.time()
    bench.wire = lambda g: wiring.graphs([g], b)[0]
    counts = pd.read_parquet(COUNTS)
    counts = counts[~counts.label.isin(EXCLUDED)]
    names = [k.name for k in model.knobs]
    i_grn, i_g2 = names.index("sugar receptor efficacy"), names.index("G2N-1 and Clavicle efficacy")
    states = (("fed", 0.0), ("deprived 24 h", b.s24), ("deprived 48 h", b.s48))
    built = []
    for _, s in states:
        xs = np.array(x, float)
        xs[i_grn], xs[i_g2] = 1 + b.a_grn * s, 1 + b.a_g2 * s
        built.append(bench.build(model.at(xs)))
    sim, reads = {}, []  # (state, kind, label) -> pool peaks, a ladder's as its rungs; plausibility reads
    ms, on = 6200.0, [(250.0, 5200.0)]  # the activation light's end and a second of return; its read
    for (state, _), (g, p) in zip(states, built, strict=True):
        pools = {k: g.select(list(v)) for k, v in POOLS.items()}
        motor = {t: g.select([t]) for t in sorted(set(g.neurons.type.dropna()[g.neurons.type.dropna().str.match(MOTOR)]))}
        sugar, touch = g.select(reflexes.SUGAR), (g.select(list(CONTACT)), b.touch)
        conds = [("blank", None, None, 0, (), on)]  # (kind, label, family, rung, stimuli, read windows)
        if state == "deprived 24 h":
            for conc, hz in (("50 mM", b.r50), ("100 mM", b.r100)):
                exp = counts[counts.panel.isin(SILENCING[conc]) & (counts.role == "experimental")]
                stim, w = presentations(sugar, hz, (), touch)
                conds.append(("silencing " + conc, None, None, 0, stim, w))
                for t in sorted(set(exp.type.dropna()) & set(TYPES)):
                    for k, gn in enumerate(LADDERS["gtacr"]):
                        extra = (lif.Stimulus(cells(g, t), 0.0, 0.0, 6000.0, conductance_ns=gn, inhibitory=True),)
                        conds.append(("silencing " + conc, t, "gtacr", k, presentations(sugar, hz, extra, touch)[0], w))
        else:
            fig4 = "fed" if state == "fed" else "food-deprived 48 h"
            types = set(counts[(counts.panel == "Figure 4") & (counts.state == fig4)].type)
            if state == "fed":
                types |= set(counts[counts.panel.isin(STANDARD) & (counts.role == "experimental")].type.dropna()) & set(TYPES)
            for t in sorted(types):
                fam = "grn" if t == "Sugar GRNs" else "chrimson"
                for k, d in enumerate(LADDERS[fam]):
                    on_t = cells(g, t) if fam == "chrimson" else sugar
                    stim = lif.Stimulus(on_t, 0.0, 200.0, 5200.0, conductance_ns=d) if fam == "chrimson" else lif.Stimulus(on_t, d, 200.0, 5200.0)
                    conds.append(("activation", t, fam, k, (stim,), on))
            if state == "fed":  # Table 9A, water-satiated, food state unstated: read in the fed state
                bitter, ir94e = g.select(reflexes.BITTER), g.select(list(heldout.load().query("assay == 'ir94e'").types.iloc[0]))
                for conc, hz in (("50 mM", b.r50), ("1 M", b.r1m)):
                    stim, w = presentations(sugar, hz, (), touch)
                    conds.append(("table 9A", (conc, "none"), None, 0, stim, w))
                    for line, sel in (("Gr66a", bitter), ("Ir94e", ir94e)):
                        for k, d in enumerate(LADDERS["grn"]):
                            conds.append(("table 9A", (conc, line), "grn", k, presentations(sugar, hz, (lif.Stimulus(sel, d, 0.0, 6000.0),), touch)[0], w))
        base = session.Session(g, p, seeds)
        if any(r.censored for r in base.run(solver.SETTLE_MS)):  # nothing forks from an ignited rest
            bench.wire = None
            return {"failure": f"ignites while settling, {state}", "seconds": time.time() - t_start}
        results = [r for launch in matched.branches(base, ms, [c[4] for c in conds]) for r in launch]
        parallel.release_gpu_cache()
        for (kind, label, fam, k, _, w), runs in zip(conds, results, strict=True):
            pk = peaks(runs, pools, w)
            if fam is None:
                sim[(state, kind, label)] = pk
            else:
                sim.setdefault((state, kind, label), [None] * LADDERS[fam].size)[k] = pk
            late = peaks(runs, motor, [(ms - 700.0, ms)] if kind != "blank" else [(250.0, 6000.0)]).max(axis=(1, 2))  # per seed
            hot = np.mean([(np.bincount(r.neuron, minlength=g.n)[bench.free] > HOT_HZ * ms / 1000).sum() for r in runs])
            reads.append((state, kind, label, fam, LADDERS[fam][k] if fam else 0.0, late, sum(matched.ignited(r, bench.free, ms) for r in runs), hot))
    rows, ladders, families, inten, lines = [], [], [], [], []  # rows: (assay, condition, extended, n)

    def add(assay, cond, k, n, ref, key=None, fam=None, i=0.0, line=None):
        if key is None or key in sim:
            rows.append((assay, cond, k, n))
            ladders.append(ref[None] if key is None else np.stack([ref, *sim[key]]))
            families.append(fam)
            inten.append(i)
            lines.append(None if key is None else (line, fam))  # a line's expression, per effector

    for r in counts.itertuples():
        cond = f"{r.type if isinstance(r.type, str) else 'control'} {r.label}"
        if r.panel in SILENCING["50 mM"] or r.panel in SILENCING["100 mM"]:
            kind = "silencing " + ("50 mM" if r.panel in SILENCING["50 mM"] else "100 mM")
            key = None if r.role == "control" else ("deprived 24 h", kind, r.type)
            add(kind, cond, r.extended, r.n, sim[("deprived 24 h", kind, None)], key, key and "gtacr", line=f"{r.type} {r.line}")
        elif r.panel == "Figure 4":  # its line per type is unstated: one line, fed and deprived alike
            st = "fed" if r.state == "fed" else "deprived 48 h"
            fam = "grn" if r.type == "Sugar GRNs" else "chrimson"
            add(f"activation {st}", cond, r.extended, r.n, sim[(st, "blank", None)], (st, "activation", r.type), fam,
                LIGHT[int(r.light) - 1], f"{r.type} Fig 4")  # fmt: skip
        elif r.role == "control":  # light, no channel: the fed blank
            add("activation controls", cond, r.extended, r.n, sim[("fed", "blank", None)])
        else:
            add("activation standard", cond, r.extended, r.n, sim[("fed", "blank", None)], ("fed", "activation", r.type),
                "chrimson", 153.0, f"{r.type} {r.line}")  # fmt: skip
    for (conc, line), (off, lit) in TABLE_9A.items():
        ref = sim[("fed", "table 9A", (conc, "none"))]
        add("table 9A", f"{conc} {line} off", *off, ref)
        add("table 9A", f"{conc} {line} on", *lit, ref, ("fed", "table 9A", (conc, line)), "grn", 153.0, line)
    pop = Population(ladders, families, inten, lines, [r[2] for r in rows], [r[3] for r in rows])
    ctl = [r for r in rows if r[0] == "activation controls"]
    ck, cn = sum(r[2] for r in ctl), sum(r[3] for r in ctl)
    guess = float(stats.beta.ppf(0.975, ck + 1, cn - ck))  # Clopper-Pearson upper limit
    bounds = [(lo, hi) if nm in LINEAR else (np.log(lo), np.log(guess if hi is None else hi)) for nm, lo, hi, _ in READOUT]

    def unpack(y) -> dict:
        return {nm: float(v) if nm in LINEAR else float(np.exp(v)) for (nm, *_), v in zip(READOUT, y, strict=True)}

    def nll(y) -> float:
        return -pop.loglik(unpack(y))[0]

    tops = pop.r.max(axis=(1, 2, 3, 4))
    base = {nm: s0 for nm, _, _, s0 in READOUT}
    starts = [[v if nm in LINEAR else np.log(v) for nm, v in (base | {"lam": float(np.clip(q, 2.0, 390.0)), "beta": bt}).items()]
              for q in np.percentile(tops[tops > 0] if (tops > 0).any() else [60.0], (25, 50, 75)) for bt in (2.0, 6.0)]  # fmt: skip
    fit = min((optimize.minimize(nll, y0, method="L-BFGS-B", bounds=bounds) for y0 in starts), key=lambda o: o.fun)
    z = unpack(fit.x)
    total, post = pop.loglik(z)
    u = np.where(pop.line >= 0, post[np.maximum(pop.line, 0)], 0.0)  # each row's line at its posterior mean
    pred, median = pop.p(z, u[:, None])[:, 0], pop.median(z, u)
    table = pd.DataFrame([(*r, r[2] / r[3], pr, loglik(r[2], r[3], pr), np.exp(ui), *m) for r, pr, ui, m in zip(rows, pred, u, median, strict=True)],
                         columns=["assay", "condition", "extended", "n", "observed", "predicted", "loglik", "line", *POOLS])  # fmt: skip
    spread = np.exp(2 * np.hypot(z["sigma_a"], z["tau"]))
    reach = {"chrimson": z["gmax"] * 153 / (153 + z["ihalf"]) * spread, "grn": z["rmax"] * 153 / (153 + z["ihalf_r"]) * spread,
             "gtacr": z["gtacr"] * np.exp(2 * np.hypot(z["sigma_s"], z["tau"]))}  # fmt: skip
    used = [rd for rd in reads if rd[3] is None or rd[4] <= reach[rd[3]] * 10**0.25]  # the rungs flies reach, and one more
    late = np.concatenate([rd[5] for rd in used if rd[1] != "blank"])
    blank = np.concatenate([rd[5] for rd in used if rd[1] == "blank"])
    plaus = {"ignited": int(sum(rd[6] for rd in used)), "ignited anywhere": int(sum(rd[6] for rd in reads)),
             "persist": float(np.maximum(late - LATE_HZ, 0).sum() / LATE_HZ / len(seeds)),
             "blank excess": float(np.maximum(blank - LATE_HZ, 0).sum() / LATE_HZ / len(seeds)),
             "hot": float(sum(rd[7] for rd in reads if rd[1] == "blank")),
             "blank PER": float(z["guess"] + (1 - z["guess"] - z["lapse"]) * extend(sim[("fed", "blank", None)], z).mean()),
             "late conditions": [f"{rd[0]} {rd[1]} {rd[2]} {rd[4]:.3g}" for rd in used if rd[1] != "blank" and rd[5].max() > LATE_HZ]}  # fmt: skip
    # The score is the marginal log-likelihood; per assay, each row at its line's posterior mean.
    return {"table": table, "readout": z, "loglik": total, "converged": bool(fit.success), "plausibility": plaus,
            "per assay": table.groupby("assay").loglik.sum().to_dict(), "lines": dict(zip(pop.names, np.exp(post).round(3).tolist(), strict=True)),
            "seconds": time.time() - t_start}  # fmt: skip


def model(bench: solver.Bench) -> solver.Model:
    """`feeding-scoped` with native adaptation on the stabilizer scope, the hunger efficacies, and
    resting drive on the extension pools' other inhibitors (5 or more net synapses onto MN9 and MN4,
    under the 20 onto MN9 its own premotor group takes) and on MN4: Phantom, GABAergic, extends the
    proboscis, which needs an inhibitor of extension active at rest (Shiu 2022's disinhibition)."""
    m = solver.BUILT["feeding-scoped"](bench)
    scope = ("bodyId", tuple(str(i) for i in json.load(open(SCOPE))["scope"]))
    a, g = solver.anatomy(bench), bench.g
    onto, onto9 = (np.asarray(a[:, g.select(list(t))].sum(1)).ravel() for t in ((*POOLS["rostrum"], *POOLS["haustellum"]), reflexes.MN9))
    other = np.flatnonzero((onto <= -5) & (onto9 > -20) & ~g.neurons.superclass.astype(str).str.contains("sensory").to_numpy())
    return dataclasses.replace(m, name="joint", knobs=(
        *m.knobs,
        solver.Knob(f"extension inhibitor drive ({other.size})", "drive", ("bodyId", tuple(str(i) for i in g.neurons.bodyId.iloc[other])), 0.0, (0.0, 30.0)),
        solver.Knob("MN4 drive", "drive", ("type", POOLS["haustellum"]), 0.0, (0.0, 40.0)),
        solver.Knob("adaptation, stabilizer scope", "adaptation", scope, 0.01, (0.0, 0.05)),
        solver.Knob("sugar receptor efficacy", "efficacy", ("type", tuple(reflexes.SUGAR)), 1.0, (0.2, 4.0)),
        solver.Knob("G2N-1 and Clavicle efficacy", "efficacy", ("type", ("GNG232", "ANXXX462a")), 1.0, (0.2, 4.0)),
        # Chu 2014's GABA-B on the sweet terminals, at the arm's @presyn routing (every GABA synapse slow)
        solver.Knob("sweet terminal GABA-B", "presynaptic", ("type", tuple(reflexes.SUGAR)), 1.0, (0.05, 5.0))))


# The fit: every knob, boundary and mechanism parameter at once (Matthew, 2026-11-04), scored on
# the counts' likelihood, every fly one observation; the solver rows that are recordings or
# plausibility bounds, read in the fed state; and plausibility where nothing is observed: ignition,
# a blank's motor pools, and every motor pool a second after its stimulus, per seed.
W_SOLVER, W_LATE, LATE_HZ, HOT_HZ = 50.0, 5.0, 20.0, 100.0  # HOT_HZ: an unforced cell's implausible resting rate
# Not scored, reported: the proxies Matthew retired; the rows whose observations the counts carry
# (sugar_mn9, required, ir94e); the held-out screen and grooming calls; Shiu's model's aggregates.
UNSCORED = ("gate.bitter_margin", "gate.weak_mn9", "gate.dose_margin", "gate.sugar_mn9")
SCORED_KINDS = ("stability", "gate", "lobe", "rest")
HUNGER = ("sugar receptor efficacy", "G2N-1 and Clavicle efficacy")  # set by the state, not sampled
PLAUSIBLE = ("persist", "blank excess", "hot", "blank PER", "ignited", "ignited anywhere")
SPACE = {  # name: (low, high, log)
    "r50": (55.0, 100.0, False), "d100": (0.0, 60.0, False), "d1m": (0.0, 150.0, False), "s24": (0.0, 1.0, False),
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
    if "failure" in out:  # scored worse than any read that settles
        return out | {"score": 1e6, "loglik": np.nan, "solver": np.nan, "readout": {},
                      "per assay": {}, "heldout": {}, "plausibility": dict.fromkeys(PLAUSIBLE, np.nan)}
    fed = np.array(x, float)
    for name in HUNGER:
        fed[[k.name for k in m.knobs].index(name)] = 1.0
    reading, table = solver.read(bench, m.at(fed), stop=True)
    bench.wire = None
    scored = table.kind.isin(SCORED_KINDS) & ~table.key.isin(UNSCORED)
    pl = out["plausibility"]
    out |= {"solver": float(table.violation[scored].sum()), "failure": reading.failure, "rows": table,
            "heldout": table[table.kind.isin(("call", "aggregate"))].groupby(table.key.str.split(".").str[0]).violation.sum().to_dict()}
    out["score"] = (-out["loglik"] + W_SOLVER * out["solver"] + W_LATE * (pl["persist"] + pl["blank excess"] + pl["hot"])
                    + 1e4 * pl["ignited"])  # fmt: skip
    return out


def main() -> int:
    import optuna  # noqa: PLC0415 - the fit's alone

    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=87)
    ap.add_argument("--study", default="joint-3")
    ap.add_argument("--sampler", choices=("tpe", "cmaes"), default="tpe")
    ap.add_argument("--start", help="STUDY:TRIAL whose params start the search, missing ones at their defaults")
    ap.add_argument("--x0", default="{}", help="JSON overrides on the start")
    a = ap.parse_args()
    from learn2fly.core import connectome  # noqa: PLC0415

    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    with solver.Bench(connectome.load(), ARM, a.seeds, a.seed0) as bench:
        m = dataclasses.replace(model(bench), arm=bench.arm)
        wiring = Wiring.of(bench.g)
        free = [k for k in m.knobs if k.name not in HUNGER]
        x0 = {k.name: k.value for k in free} | {k: v for k, v in dataclasses.asdict(Boundary()).items() if k in SPACE} | {"d100": 35.0, "d1m": 40.0}
        if a.start:
            name, num = a.start.split(":")
            x0 |= {k: v for k, v in optuna.load_study(study_name=name, storage=f"sqlite:///{DATA}/solver/{name}.db").trials[int(num)].params.items() if k in x0}
        x0 |= json.loads(a.x0)
        sampler = (optuna.samplers.CmaEsSampler(x0=x0, seed=0) if a.sampler == "cmaes"
                   else optuna.samplers.TPESampler(multivariate=True, group=True, n_startup_trials=24, seed=0))  # fmt: skip
        study = optuna.create_study(study_name=a.study, storage=f"sqlite:///{DATA}/solver/{a.study}.db", load_if_exists=True, sampler=sampler)
        if not study.trials:
            study.enqueue_trial(x0)

        def objective(trial) -> float:
            x = np.array([1.0 if k.name in HUNGER else trial.suggest_float(k.name, *k.limits()) for k in m.knobs])
            b = boundary({n: trial.suggest_float(n, lo, hi, log=log) for n, (lo, hi, log) in SPACE.items()})
            out = score(bench, m, x, b, seeds, wiring)
            pl = out["plausibility"]
            for k in ("loglik", "solver", "seconds"):
                trial.set_user_attr(k, float(out[k]))
            for k in PLAUSIBLE:
                trial.set_user_attr(k, float(pl[k]))
            trial.set_user_attr("per assay", out["per assay"])
            trial.set_user_attr("readout", out["readout"])
            trial.set_user_attr("heldout", out["heldout"])
            if "failure" in out:
                print(f"trial {trial.number}: {out['failure']}", flush=True)
                return out["score"]
            print(f"trial {trial.number}: score {out['score']:.1f} = -loglik {-out['loglik']:.1f} + solver {out['solver']:.2f}"
                  f" + persist {pl['persist']:.1f} + blank {pl['blank excess']:.1f} + hot {pl['hot']:.1f}; ignited {pl['ignited']}"
                  f" ({pl['ignited anywhere']} on any rung); blank PER {pl['blank PER']:.2f}; readout "
                  + ", ".join(f"{k} {v:.3g}" for k, v in out["readout"].items()) + f"; {out['seconds']:.0f} s", flush=True)  # fmt: skip
            return out["score"]

        study.optimize(objective, n_trials=a.trials, gc_after_trial=True)
        best = study.best_trial
        print(f"best trial {best.number}: score {best.value:.1f}\n{json.dumps(best.params, indent=1)}\n{best.user_attrs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
