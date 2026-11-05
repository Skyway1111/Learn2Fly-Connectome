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
import torch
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
# The receptor boundary (receptor-boundary.md), frozen per study: which LB3 cells are water receptors
# and their total rate per stimulus, Hz. Natural sucrose drives sugar and water cells, the sugar-
# receptor driver the sugar cells alone; "none" keeps every LB3 cell as sugar.
# A rate is the water cells' total while stimulated; 0 leaves their background, a zero evoked increment.
ENCODING = {"tip": {"water": 12.0, "50 mM": 12.0, "100 mM": 12.0, "1 M": 0.0},  # Cameron 2010, L-type tips
            "base": {"water": 37.0, "50 mM": 26.0, "100 mM": 23.0, "1 M": 0.0}}  # Dweck and Carlson 2023 base, wild type less ppk28; 3 mM as water  # fmt: skip
ARMS = {"water": "none", "encoding": "tip", "shared": False, "beta_min": 0.3}  # set per study by main
# The development relays' calcium (Shiu, Sterne 2022 Fig 3; receptor-boundary.md): 1 M sucrose or
# water on the labellum over frames 20 to 25 of 1.2 s, areas of dF/F less frames 9 to 18. The model's
# rates through an assumed GCaMP6s kernel, sampled on the same frames; one gain shared by the types.
CA_FRAME, CA_ON, CA_END = 1200.0, 3000.0, 10200.0  # ms; frame 20 at CA_ON, frame 25 at CA_ON + 6000
CA_RISE, CA_DECAY, CA_SHRINK = 0.15, 1.0, 0.5  # s; the paired covariance's correlation shrunk by half
# Activation panels at the standard light. Their flies are "raised as above" on retinal food, the
# deprivation being Fig 4's exception (Methods), so they read in the fed state.
STANDARD = ("Figure 1D", "Figure 2D", "Figure 1- Supplement 2B")
SILENCING = {"50 mM": ("Figure 1E", "Figure 2E"), "100 mM": ("Figure 1- Supplement 2C",)}
# Fig 1D's SS43877 pair reads control 24/30 and CsChrimson 0/30 in the source data, every other
# control at 0 or 1: a probable column swap, kept out of the likelihood and recorded.
EXCLUDED = (("Figure 1D", "SS44877/+"), ("Figure 1D", "SS44877>CsChrimson"))  # (panel, label)
MOTOR = r"^MN\d"  # every proboscis motor pool, read for the blank and the return
# The population: an individual's effector level is its line's dose times a log-normal factor, so
# each effector runs on a dose ladder and an individual reads between rungs (log-linear), under
# the first rung as the unstimulated reference. family -> rungs
LADDERS = {"chrimson": 0.05 * 10 ** (0.25 * np.arange(11)),  # nS of CsChrimson on the type
           "grn": 3.0 * 10 ** (0.25 * np.arange(9)),  # Hz commanded on the receptors
           "gtacr": 0.5 * 2.0 ** np.arange(6)}  # nS of GtACR1's inhibitory light  # fmt: skip
FAMILIES = (None, "chrimson", "grn", "gtacr")
FINE = 25  # trapezoid nodes over each line's posterior support, found on a coarse grid
LAST = {}  # the last read's readout, the next fit's warm start
REFINE, JUMP_HZ = 2, 5.0  # passes adding the midpoint of every rung interval where a pool's peak jumps more
# The readout, profiled per read by marginal likelihood: (name, low, high, start), all but the
# log-sds fitted in log. A read extends by a Weibull in its pool's peak rate (scale lam, shape
# beta), so a silent pool never does; a fly by guess + (1 - guess - lapse) times its individual
# probability over every read. Guess is bounded by its measurement, the light-only controls' 95%
# upper limit, so a pool the network leaves silent cannot hide in it; lapse by 1 M sucrose's
# non-extension (Table 9A, light off), so a failure to extend cannot hide in it either. Each line's expression is
# log-normal at sd tau, integrated out.
READOUT = (("lam", 1.0, 400.0, 60.0), ("beta", 0.3, 20.0, 3.0), ("guess", 1e-4, None, 0.005), ("lapse", 1e-4, None, 0.02),
           ("gmax", 0.05, 15.8, 2.0), ("ihalf", 1.0, 3000.0, 100.0),  # nS: CsChrimson, c(I) = gmax I / (I + ihalf)
           ("rmax", 10.0, 300.0, 150.0), ("ihalf_r", 1.0, 3000.0, 30.0),  # Hz: a receptor's light-driven rate
           ("gtacr", 0.3, 16.0, 4.0),  # nS: GtACR1 at the silencing light; maxima at the ladders' tops
           ("sigma_a", 0.05, 2.0, 0.6), ("sigma_s", 0.05, 2.0, 0.6), ("tau", 0.01, None, 0.15))  # fmt: skip
LINEAR = ("sigma_a", "sigma_s", "tau")
# Lines of one type barely differ: the same-type line pairs' logit spread is 0, its 95% upper
# limit about 0.27, so about 0.2 to 0.3 in log dose at Fig 4's slopes (joint-model.md).
TAU_MAX = 0.3
# Assumed: GtACR1 strongly suppresses its target (Mohammad 2017 shows effective behavioural
# inhibition; no residual is calibrated): averaged over a new line's population and over each
# fitted line's, a silenced type firing RESID_HZ or more under sugar keeps at most RESID_MAX of it.
# One sensitivity setting, penalized in the readout's fit and the read's score alike.
RESID_HZ, RESID_MAX, W_RESID = 1.0, 0.25, 1000.0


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


def receptors(g) -> tuple[np.ndarray, np.ndarray]:
    """The arm's sugar and water cells among LB3."""
    lb3 = g.select(reflexes.SUGAR)
    if ARMS["water"] == "none":
        return lb3, lb3[:0]
    mod = pd.read_parquet(f"{DATA}/malecns-v1.0/grn-modality.parquet")
    ids = set(mod.bodyId[mod.type == "LB3a"] if ARMS["water"] == "lb3a" else mod.bodyId[mod.modality == "water"])
    water = lb3[g.neurons.bodyId.iloc[lb3].isin(ids).to_numpy()]
    return np.setdiff1d(lb3, water), water


def presentations(sugar: np.ndarray, hz: float, extra: tuple = (), touch: tuple = (), water: tuple = ()) -> tuple[tuple, list[tuple[float, float]]]:
    """Three sugar presentations, each touching the bristles at `touch` and wetting the water cells
    at `water` (cells, Hz), the extra stimuli on throughout, and the read windows."""
    stim, wins = list(extra), []
    for k in range(3):
        a = 200.0 + k * (PRESENT_MS + GAP_MS)
        stim.append(lif.Stimulus(sugar, hz, a, a + PRESENT_MS))
        for cells_hz in (touch, water):
            if cells_hz and cells_hz[1] > 0 and cells_hz[0].size:
                stim.append(lif.Stimulus(cells_hz[0], cells_hz[1], a, a + PRESENT_MS))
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


def rate(runs, ids: np.ndarray, wins) -> float:
    """The cells' mean rate over the windows, over seeds."""
    t = [s.t_ms[np.isin(s.neuron, ids)] for s in runs]
    return float(np.mean([sum(((x >= a) & (x < z)).sum() for a, z in wins) for x in t])) / ids.size / (sum(z - a for a, z in wins) / 1000)


def extend(rates: torch.Tensor, z: dict) -> torch.Tensor:
    """An individual's extension probability over its reads, the last two axes (windows, pools):
    hazards summed over pools, and over presentations summed (independent chances) or their maximum
    (a threshold the fly keeps, ARMS["shared"])."""
    on = rates > 0
    h = (torch.where(on, rates / z["lam"], 1.0) ** z["beta"] * on).sum(-1)  # 0^beta with a finite gradient
    return 1 - torch.exp(-(h.amax(-1) if ARMS["shared"] else h.sum(-1)))


def calcium_obs() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per development type, its mean (sugar, water) areas and their paired covariance of the mean."""
    d = pd.read_parquet(f"{DATA}/shiu-2022/calcium-dev.parquet").pivot_table(index=["type", "fly"], columns="taste", values="area")
    out = {}
    for t, f in d[["sugar", "water"]].groupby(level=0):
        s = np.cov(f.to_numpy().T)
        s[0, 1] = s[1, 0] = s[0, 1] * (1 - CA_SHRINK)
        out[t] = (f.mean().to_numpy(), s / len(f))
    return out


def calcium_area(runs, ids: np.ndarray) -> np.ndarray:
    """Per seed, the cells' rate through the GCaMP6s kernel, sampled on the source's frames: the area
    over frames 20 to 25 less the frame 9 to 18 mean, Hz s; the rest before onset held steady."""
    k = np.arange(0, 6000) / 1000
    kern = (1 - np.exp(-k / CA_RISE)) * np.exp(-k / CA_DECAY)
    kern /= kern.sum()
    if any(s.censored for s in runs):
        raise ValueError("a censored calcium run has no complete record")
    pad, out = 20000, []
    at = (pad + CA_ON + (np.arange(9, 26) - 20) * CA_FRAME).astype(int)  # frames 9 to 25
    for s in runs:
        hz = np.bincount(s.t_ms[np.isin(s.neuron, ids)].astype(int), minlength=int(CA_END))[: int(CA_END)] * 1000.0 / ids.size
        v = np.convolve(np.r_[np.full(pad, hz[: int(CA_ON)].mean()), hz], kern)[at]
        out.append(np.trapezoid(v[11:] - v[:10].mean(), dx=CA_FRAME / 1000))
    return np.array(out)


def calcium_loglik(model: dict[str, dict[str, float]], obs: dict) -> tuple[float, float]:
    """The paired areas' Gaussian log-likelihood over types at the profiled shared gain, and the gain."""
    ys, cs, ps = [], [], []
    for t, (y, cov) in obs.items():
        ys.append(y), cs.append(np.array([model["sugar"][t], model["water"][t]])), ps.append(np.linalg.inv(cov))
    den = sum(c @ p @ c for c, p in zip(cs, ps, strict=True))
    a = max(sum(c @ p @ y for c, p, y in zip(cs, ps, ys, strict=True)) / den, 0.0) if den > 0 else 0.0
    q = sum((y - a * c) @ p @ (y - a * c) for c, p, y in zip(cs, ps, ys, strict=True))
    return float(-0.5 * q - 0.5 * sum(np.linalg.slogdet(2 * np.pi * cov)[1] for _, cov in obs.values())), float(a)


def loglik(k, n, p):
    p = p.clamp(1e-6, 1 - 1e-6) if isinstance(p, torch.Tensor) else np.clip(p, 1e-6, 1 - 1e-6)
    lg = torch.log if isinstance(p, torch.Tensor) else np.log
    return k * lg(p) + (n - k) * lg(1 - p)


def pad(positions: list[np.ndarray], n: int) -> np.ndarray:
    """Log-dose positions padded to n, rising by one beyond each ladder's top (its value held there)."""
    return np.array([np.r_[q, q[-1] + np.arange(1, n - len(q) + 1)] for q in positions]).reshape(len(positions), n)


def ladder(sim: dict, fams: dict, key: tuple) -> tuple[np.ndarray, list]:
    """A ladder's log doses and pool peaks, its unstimulated reference first, one nominal rung step
    under its lowest dose."""
    state, kind, label = key
    ref = (state, "blank", None) if kind == "activation" else (state, kind, None) if kind.startswith("silencing") else (state, kind, (label[0], "none"))
    ds, rungs = sorted(sim[key]), LADDERS[fams[key]]
    return np.log([ds[0] * rungs[0] / rungs[1], *ds]), [sim[ref], *(sim[key][d] for d in ds)]


def expect(f: torch.Tensor, t: torch.Tensor, mu: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """E f(T) for T ~ N(mu, s^2), exactly: f piecewise linear through the rows' points (t, f) and
    constant beyond them. f, t: (rows, L); mu: (rows, m); s: (rows,). Returns (rows, m)."""
    a = (t[:, None, :] - mu[:, :, None]) / s[:, None, None]
    cdf, pdf = torch.special.ndtr(a), torch.exp(-0.5 * a**2) / np.sqrt(2 * np.pi)
    slope = (torch.diff(f, dim=1) / torch.diff(t, dim=1))[:, None]
    seg = ((f[:, None, :-1] + slope * (mu[:, :, None] - t[:, None, :-1])) * torch.diff(cdf, dim=-1)
           + slope * s[:, None, None] * (pdf[..., :-1] - pdf[..., 1:]))  # fmt: skip
    return f[:, None, 0] * cdf[..., 0] + seg.sum(-1) + f[:, None, -1] * (1 - cdf[..., -1])


def _t(x) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x, float), dtype=torch.float64)


def _z(z: dict) -> dict:
    return {k: v if isinstance(v, torch.Tensor) else torch.tensor(float(v), dtype=torch.float64) for k, v in z.items()}


class Population:
    """Rows' ladders padded into one array (rows, rungs + 1, seeds, windows, pools), the reference
    one rung step under the first; the fly-level extension probability over individuals (exact for
    the ladder's piecewise-linear interpolation) and lines (a trapezoid over each line's posterior
    support), and the counts' marginal log-likelihood. The arithmetic is torch's in float64, so the
    readout's fit takes exact gradients; the public methods take and return numpy."""

    def __init__(self, ladders: list[np.ndarray], positions: list, families: list, intensity: list[float], lines: list, k, n,
                 caps: dict[str, float], held: dict[str, tuple]):  # fmt: skip
        top_l, top_w = max(a.shape[0] for a in ladders), max(a.shape[2] for a in ladders)
        r = np.zeros((len(ladders), top_l, ladders[0].shape[1], top_w, ladders[0].shape[3]))  # a missing read is silent
        for i, a in enumerate(ladders):
            r[i, : a.shape[0], :, : a.shape[2]] = a
            r[i, a.shape[0] :, :, : a.shape[2]] = a[-1]
        self.r = r
        self.fam, self.i = np.array([FAMILIES.index(f) for f in families]), np.array(intensity, float)
        self.t, self.top = pad([np.zeros(1) if q is None else q for q in positions], top_l), np.array([np.inf if q is None else q[-1] for q in positions])
        size = np.array([1 if q is None else len(q) for q in positions])  # rows by ladder length, each group cut to its longest
        edges = np.unique(np.r_[np.percentile(size, (50, 80, 95)).astype(int), size.max()])
        group = np.searchsorted(edges, size)
        self.groups = [(torch.from_numpy(np.flatnonzero(group == j)), int(edges[j])) for j in range(edges.size) if (group == j).any()]
        names = sorted({ln for ln in lines if ln is not None})
        self.line, self.names = np.array([-1 if ln is None else names.index(ln) for ln in lines]), names
        self.k, self.n = np.asarray(k, float), np.asarray(n, float)
        self.caps, self.held = caps, held
        top = max((len(q) for q, _ in held.values()), default=1)
        self.res_t, self.res_f = pad([q for q, _ in held.values()], top), np.array([np.r_[f, np.full(top - len(f), f[-1])] for _, f in held.values()]).reshape(len(held), top)
        self._r, self._t_, self._k, self._n = _t(self.r), _t(self.t), _t(self.k), _t(self.n)
        self._line = torch.from_numpy(self.line)
        self._res_t, self._res_f = _t(self.res_t), _t(self.res_f)
        self._fam = torch.from_numpy(self.fam)

    # the arithmetic, on tensors; z's values are floats or tensors
    def _mu(self, z: dict) -> torch.Tensor:
        i = _t(self.i)
        light, rate = z["gmax"] * i / (i + z["ihalf"]), z["rmax"] * i / (i + z["ihalf_r"])
        gt = torch.ones_like(i) * z["gtacr"]
        return torch.log(torch.where(self._fam == 1, light, torch.where(self._fam == 2, rate, torch.where(self._fam == 3, gt, torch.ones_like(i)))))

    def _sigma(self, z: dict) -> torch.Tensor:
        return torch.where(self._fam == 3, torch.ones(len(self.fam), dtype=torch.float64) * z["sigma_s"],
                           torch.ones(len(self.fam), dtype=torch.float64) * z["sigma_a"])  # fmt: skip

    def _p(self, z: dict, u: torch.Tensor, s: torch.Tensor | None = None, per: torch.Tensor | None = None) -> torch.Tensor:
        per = extend(self._r, z).mean(2) if per is None else per  # (rows, rungs + 1) over seeds
        mu, s = self._mu(z)[:, None] + u, self._sigma(z) if s is None else s
        out = torch.zeros(mu.shape, dtype=torch.float64)
        for i, n in self.groups:
            out = out.index_put((i,), expect(per[i, :n], self._t_[i, :n], mu[i], s[i]))
        return z["guess"] + (1 - z["guess"] - z["lapse"]) * out

    def _marginal(self, z: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        per, tau, grouped = extend(self._r, z).mean(2), z["tau"], self._line >= 0
        at = self._line.clamp(min=0)

        def joint(v):  # (lines, m): each line's log likelihood and prior at offsets v
            ll = loglik(self._k[:, None], self._n[:, None], self._p(z, v[at], per=per))
            out = torch.zeros(v.shape, dtype=torch.float64).index_add(0, self._line[grouped], ll[grouped])
            return out - 0.5 * (v / tau) ** 2 - torch.log(tau * np.sqrt(2 * np.pi))

        coarse = tau * torch.linspace(-8, 8, 17, dtype=torch.float64)
        c = joint(coarse.expand(len(self.names), 17))
        live = (c >= c.amax(1, keepdim=True) - 25).int()  # the posterior's support, one coarse step wider
        lo = coarse[(live.argmax(1) - 1).clamp(min=0)]
        hi = coarse[(17 - live.flip(1).argmax(1)).clamp(max=16)]
        nodes = lo[:, None] + (hi - lo)[:, None] * torch.linspace(0, 1, FINE, dtype=torch.float64)
        trap = torch.ones(FINE, dtype=torch.float64)
        trap[[0, -1]] = 0.5
        s = joint(nodes) + torch.log(trap * ((hi - lo) / (FINE - 1))[:, None])
        lines = torch.logsumexp(s, 1)
        free = loglik(self._k, self._n, self._p(z, torch.zeros((self.k.size, 1), dtype=torch.float64), per=per)[:, 0])
        return free[~grouped].sum() + lines.sum(), nodes, torch.exp(s - lines[:, None])

    def _residual(self, z: dict) -> torch.Tensor:
        if not self.held:
            return torch.zeros(0, dtype=torch.float64)
        s, mu = (z["sigma_s"] ** 2 + z["tau"] ** 2) ** 0.5, torch.log(torch.as_tensor(z["gtacr"], dtype=torch.float64))
        h = len(self.held)
        return expect(self._res_f, self._res_t, torch.ones((h, 1), dtype=torch.float64) * mu, torch.ones(h, dtype=torch.float64) * s)[:, 0]

    def _residual_lines(self, z: dict, nodes: torch.Tensor, post: torch.Tensor) -> dict:
        out = {}
        for k, (t, f) in enumerate(zip(self._res_t, self._res_f, strict=True)):
            conc, name = " ".join(list(self.held)[k].split(" ")[:2]), list(self.held)[k].split(" ", 2)[2]
            for j, (ln, fam) in enumerate(self.names):
                if fam == "gtacr" and ln.split(" ")[0] == name:
                    sd = torch.ones(1, dtype=torch.float64) * z["sigma_s"]
                    e = expect(f[None], t[None], torch.log(torch.as_tensor(z["gtacr"], dtype=torch.float64)) + nodes[j][None], sd)[0]
                    out[f"{conc} {ln}"] = e @ post[j]
        return out

    def _penalty(self, z: dict, nodes: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        over = torch.cat([self._residual(z), torch.stack(list(self._residual_lines(z, nodes, post).values()) or [torch.zeros((), dtype=torch.float64)])])
        return W_RESID * (over - RESID_MAX).clamp(min=0).sum()

    # numpy faces for the report
    def mu(self, z: dict) -> np.ndarray:
        return self._mu(_z(z)).numpy()

    def sigma(self, z: dict) -> np.ndarray:
        return self._sigma(_z(z)).numpy()

    def p(self, z: dict, u: np.ndarray, s: np.ndarray | None = None) -> np.ndarray:
        """Fly-level extension at line offsets `u` (rows, m), over individuals at log-sd `s`."""
        return self._p(_z(z), _t(u), None if s is None else _t(s)).numpy()

    def marginal(self, z: dict) -> tuple[float, np.ndarray, np.ndarray]:
        """The marginal log-likelihood; each line's nodes and posterior weights."""
        total, nodes, post = self._marginal(_z(z))
        return float(total), nodes.numpy(), post.numpy()

    def residual(self, z: dict, q: float | None = None) -> np.ndarray:
        """Each silenced type's firing, as a fraction, averaged over a new line's population, or at
        its standard-normal quantile q of GtACR1 level (q -1.28: the weakest-silenced tenth)."""
        if q is None:
            return self._residual(_z(z)).numpy()
        s, mu = np.hypot(z["sigma_s"], z["tau"]), np.log(z["gtacr"])
        return np.array([np.interp(mu + s * q, t, f) for t, f in zip(self.res_t, self.res_f, strict=True)])

    def residual_lines(self, z: dict, nodes: np.ndarray, post: np.ndarray) -> dict:
        """Each fitted GtACR1 line's silenced firing, over its posterior and its individuals."""
        return {k: float(v) for k, v in self._residual_lines(_z(z), _t(nodes), _t(post)).items()}

    def penalty(self, z: dict, nodes: np.ndarray, post: np.ndarray) -> float:
        """The silencing plausibility penalty, over a new line's population and each fitted GtACR1
        line's posterior; scored in the readout's fit and the read's alike."""
        return float(self._penalty(_z(z), _t(nodes), _t(post)))

    def unpack(self, y) -> dict:
        exp = torch.exp if isinstance(y, torch.Tensor) else np.exp
        return {nm: y[j] if nm in LINEAR else exp(y[j]) for j, (nm, *_) in enumerate(READOUT)}

    def fit(self, starts: list[dict] | None = None) -> tuple[dict, bool]:
        """The readout's maximum penalized marginal likelihood from each start (defaults below), by
        L-BFGS-B on autograd's exact gradient."""
        hi, low = self.caps | {"tau": TAU_MAX}, {"beta": ARMS["beta_min"]}
        bounds = [(low.get(nm, lo), hi.get(nm, top)) if nm in LINEAR else (np.log(low.get(nm, lo)), np.log(hi.get(nm, top)))
                  for nm, lo, top, _ in READOUT]  # fmt: skip

        def nll(y) -> tuple[float, np.ndarray]:
            y = torch.tensor(y, dtype=torch.float64, requires_grad=True)
            z = self.unpack(y)
            total, nodes, post = self._marginal(z)
            loss = -total + self._penalty(z, nodes, post)
            loss.backward()
            return float(loss), y.grad.numpy()

        tops = self.r.max(axis=(1, 2, 3, 4))
        q = float(np.clip(np.median(tops[tops > 0]) if (tops > 0).any() else 60.0, 2.0, 390.0))
        starts = [*(starts or []), {nm: s0 for nm, _, _, s0 in READOUT} | {"lam": q, "beta": 1.5}]
        ys = [np.clip([st[nm] if nm in LINEAR else np.log(st[nm]) for nm, *_ in READOUT], *np.array(bounds).T) for st in starts]
        fit = min((optimize.minimize(nll, y0, jac=True, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-7}) for y0 in ys),
                  key=lambda o: o.fun)  # fmt: skip
        return {k: float(v) for k, v in self.unpack(fit.x).items()}, bool(fit.success)

    def outside(self, z: dict) -> tuple[np.ndarray, np.ndarray]:
        """Each ladder row's population mass above its top rung and below its first."""
        s, mu = np.hypot(self.sigma(z), z["tau"]), self.mu(z)
        return 1 - special.ndtr((self.top - mu) / s), special.ndtr((self.t[:, 1] - mu) / s)

    def median(self, z: dict, u: np.ndarray) -> np.ndarray:
        """The median individual's pool peaks at line offsets `u` (rows,): (rows, pools)."""
        out = []
        for i, x in enumerate(self.mu(z) + u):
            j = int(np.clip(np.searchsorted(self.t[i], x) - 1, 0, self.t.shape[1] - 2))
            f = float(np.clip((x - self.t[i, j]) / (self.t[i, j + 1] - self.t[i, j]), 0, 1))
            out.append((self.r[i, j] + (self.r[i, j + 1] - self.r[i, j]) * f).max(axis=1).mean(axis=0))
        return np.array(out)


def evaluate(bench: solver.Bench, model: solver.Model, x: np.ndarray, b: Boundary, seeds: list[int],
             wiring: Wiring) -> dict:  # fmt: skip
    """Every observable's pool peaks on its dose ladder, the population readout fitted by likelihood,
    the log-likelihood per assay and the plausibility reads: a blank per state, and every motor pool
    a second after each stimulus, at the rungs the fitted population reaches."""
    t_start = time.time()
    bench.wire = lambda g: wiring.graphs([g], b)[0]
    counts = pd.read_parquet(COUNTS)
    counts = counts[~pd.MultiIndex.from_arrays([counts.panel, counts.label]).isin(EXCLUDED)]
    names = [k.name for k in model.knobs]
    i_grn, i_g2 = names.index("sugar receptor efficacy"), names.index("G2N-1 and Clavicle efficacy")
    states = (("fed", 0.0), ("deprived 24 h", b.s24), ("deprived 48 h", b.s48))
    built = []
    for _, s in states:
        xs = np.array(x, float)
        xs[i_grn], xs[i_g2] = 1 + b.a_grn * s, 1 + b.a_g2 * s
        built.append(bench.build(model.at(xs)))
    obs = calcium_obs()
    sim, fams, reads = {}, {}, []  # (state, kind, label) -> pool peaks, a ladder's as {dose: peaks}; its family; plausibility reads
    held, target = {}, {}  # silenced types per concentration; (conc, type) -> {dose: Hz}, (conc, None) -> unsilenced Hz
    ms, on = 6200.0, [(250.0, 5200.0)]  # the activation light's end and a second of return; its read
    for (state, _), (g, p) in zip(states, built, strict=True):
        pools = {k: g.select(list(v)) for k, v in POOLS.items()}
        motor = {t: g.select([t]) for t in sorted(set(g.neurons.type.dropna()[g.neurons.type.dropna().str.match(MOTOR)]))}
        (sugar, water), touch, wr = receptors(g), (g.select(list(CONTACT)), b.touch), ENCODING[ARMS["encoding"]]
        bitter, ir94e = g.select(reflexes.BITTER), g.select(list(heldout.load().query("assay == 'ir94e'").types.iloc[0]))
        # the cells a read takes spike times from; the rest come back as counts
        record = np.unique(np.concatenate([*pools.values(), *motor.values(), *(cells(g, t) for t in TYPES), *(cells(g, t) for t in obs)]))
        sweet = {"silencing 50 mM": b.r50, "silencing 100 mM": b.r100, "50 mM": b.r50, "1 M": b.r1m}

        def stimulus(kind, label, fam, d):
            """A condition's stimuli and read windows, its effector at dose d."""
            if kind == "blank":
                return (), on
            if kind == "activation":
                return ((lif.Stimulus(sugar, d, 200.0, 5200.0),) if fam == "grn" else
                        (lif.Stimulus(cells(g, label), 0.0, 200.0, 5200.0, conductance_ns=d),)), on  # fmt: skip
            if kind.startswith("silencing"):
                extra = () if label is None else (lif.Stimulus(cells(g, label), 0.0, 0.0, 6000.0, conductance_ns=d, inhibitory=True),)
                return presentations(sugar, sweet[kind], extra, touch, (water, wr[kind.split(" ", 1)[1]]))
            conc, line = label  # Table 9A
            extra = () if line == "none" else (lif.Stimulus(bitter if line == "Gr66a" else ir94e, d, 0.0, 6000.0),)
            return presentations(sugar, sweet[conc], extra, touch, (water, wr[conc]))

        conds = [("blank", None, None, None)]  # (kind, label, family, dose)
        if state == "deprived 24 h":
            for conc in ("50 mM", "100 mM"):
                exp = counts[counts.panel.isin(SILENCING[conc]) & (counts.role == "experimental")]
                held[conc] = sorted(set(exp.type.dropna()) & set(TYPES))
                conds += [("silencing " + conc, None, None, None)] + [("silencing " + conc, t, "gtacr", d) for t in held[conc] for d in LADDERS["gtacr"]]
        else:
            fig4 = "fed" if state == "fed" else "food-deprived 48 h"
            types = set(counts[(counts.panel == "Figure 4") & (counts.state == fig4)].type)
            if state == "fed":
                types |= set(counts[counts.panel.isin(STANDARD) & (counts.role == "experimental")].type.dropna()) & set(TYPES)
            fam_of = {t: "grn" if t == "Sugar GRNs" else "chrimson" for t in types}
            conds += [("activation", t, fam_of[t], d) for t in sorted(types) for d in LADDERS[fam_of[t]]]
            if state == "fed":  # Table 9A, water-satiated, food state unstated: read in the fed state
                for conc in ("50 mM", "1 M"):
                    conds += [("table 9A", (conc, "none"), None, None)] + [("table 9A", (conc, ln), "grn", d) for ln in ("Gr66a", "Ir94e") for d in LADDERS["grn"]]
        base = session.Session(g, p, seeds)
        if any(r.censored for r in base.run(solver.SETTLE_MS)):  # nothing forks from an ignited rest
            bench.wire = None
            return {"failure": f"ignites while settling, {state}", "seconds": time.time() - t_start}
        for _ in range(REFINE + 1):  # the ladders, then the midpoints of every interval where a pool jumps
            results = [r for launch in matched.branches(base, ms, [stimulus(*c)[0] for c in conds], record=record) for r in launch] if conds else []
            parallel.release_gpu_cache()
            for (kind, label, fam, d), runs in zip(conds, results, strict=True):
                w = stimulus(kind, label, fam, d)[1]
                pk = peaks(runs, pools, w)
                if fam is None:
                    sim[(state, kind, label)] = pk
                else:
                    sim.setdefault((state, kind, label), {})[d] = pk
                    fams[(state, kind, label)] = fam
                late = peaks(runs, motor, [(ms - 700.0, ms)] if kind != "blank" else [(250.0, 6000.0)]).max(axis=(1, 2))  # per seed
                hot = np.mean([(r.counts[bench.free] > HOT_HZ * ms / 1000).sum() for r in runs])
                if kind.startswith("silencing"):  # the silenced types' firing during the presentations
                    conc = kind.split(" ", 1)[1]
                    if label is None:
                        target[(conc, None)] = {t: rate(runs, cells(g, t), w) for t in held[conc]}
                    else:
                        target.setdefault((conc, label), {})[d] = rate(runs, cells(g, label), w)
                reads.append((state, kind, label, fam, d or 0.0, late, sum(matched.ignited(r, bench.free, ms) for r in runs), hot))
            conds = []
            for key, lad in sim.items():
                if key[0] == state and isinstance(lad, dict):
                    pos, vals = ladder(sim, fams, key)
                    level = np.array([v.mean(axis=0).max(axis=0) for v in vals])  # per rung and pool
                    conds += [(*key[1:], fams[key], float(np.exp((pos[j] + pos[j + 1]) / 2)))
                              for j in np.flatnonzero(np.abs(np.diff(level, axis=0)).max(axis=1) > JUMP_HZ)]  # fmt: skip
        if state == "deprived 24 h":  # the development relays' calcium protocol, food-deprived 18 to 24 h

            def wet(c: np.ndarray, hz: float) -> tuple:
                return (lif.Stimulus(c, hz, CA_ON, CA_ON + 5 * CA_FRAME),) if hz > 0 and c.size else ()

            tastes = {"sugar": wet(sugar, b.r1m) + wet(water, wr["1 M"]) + wet(touch[0], touch[1]),
                      "water": wet(water, wr["water"]) + wet(touch[0], touch[1])}  # fmt: skip
            runs = [r for launch in matched.branches(base, CA_END, list(tastes.values()), record=record) for r in launch]
            parallel.release_gpu_cache()
            for k, rr in zip(tastes, runs, strict=True):  # ignition and the motor pools' return, as every condition's
                late = peaks(rr, motor, [(CA_END - 700.0, CA_END)]).max(axis=(1, 2))
                reads.append((state, "calcium", k, None, 0.0, late, sum(matched.ignited(r, bench.free, CA_END) for r in rr), 0.0))
            if any(r.censored for rr in runs for r in rr):
                bench.wire = None
                return {"failure": "a calcium run is censored", "seconds": time.time() - t_start}
            ca = {k: {t: calcium_area(rr, cells(g, t)) for t in obs} for k, rr in zip(tastes, runs, strict=True)}
    rows, ladders, positions, families, inten, lines = [], [], [], [], [], []  # rows: (assay, condition, extended, n)

    def add(assay, cond, k, n, key, fam=None, i=0.0, line=None):
        if fam is None or key in sim:
            rows.append((assay, cond, k, n))
            pos, vals = ladder(sim, fams, key) if fam else (None, [sim[key]])
            ladders.append(np.stack(vals))
            positions.append(pos)
            families.append(fam)
            inten.append(i)
            lines.append(None if fam is None else (line, fam))  # a line's expression, per effector

    for r in counts.itertuples():
        cond = f"{r.type if isinstance(r.type, str) else 'control'} {r.label}"
        if r.panel in SILENCING["50 mM"] or r.panel in SILENCING["100 mM"]:
            kind = "silencing " + ("50 mM" if r.panel in SILENCING["50 mM"] else "100 mM")
            if r.role == "control":
                add(kind, cond, r.extended, r.n, ("deprived 24 h", kind, None))
            else:
                add(kind, cond, r.extended, r.n, ("deprived 24 h", kind, r.type), "gtacr", line=f"{r.type} {r.line}")
        elif r.panel == "Figure 4":  # its line per type is unstated: one line, fed and deprived alike
            st = "fed" if r.state == "fed" else "deprived 48 h"
            add(f"activation {st}", cond, r.extended, r.n, (st, "activation", r.type), "grn" if r.type == "Sugar GRNs" else "chrimson",
                LIGHT[int(r.light) - 1], f"{r.type} Fig 4")  # fmt: skip
        elif r.role == "control":  # light, no channel: the fed blank
            add("activation controls", cond, r.extended, r.n, ("fed", "blank", None))
        else:
            add("activation standard", cond, r.extended, r.n, ("fed", "activation", r.type), "chrimson", 153.0, f"{r.type} {r.line}")
    for (conc, line), (off, lit) in TABLE_9A.items():
        add("table 9A", f"{conc} {line} off", *off, ("fed", "table 9A", (conc, "none")))
        add("table 9A", f"{conc} {line} on", *lit, ("fed", "table 9A", (conc, line)), "grn", 153.0, line)
    ctl = [r for r in rows if r[0] == "activation controls"]
    ck, cn = sum(r[2] for r in ctl), sum(r[3] for r in ctl)
    strongest = [off for (conc, _), (off, _) in TABLE_9A.items() if conc == "1 M"]  # 1 M sucrose, no light
    tk, tn = sum(k for k, _ in strongest), sum(n for _, n in strongest)
    # The silenced types' firing per GtACR1 rung over their sugar-driven firing, the reference 1
    gt = LADDERS["gtacr"]
    held = {f"{c} {t}": (np.log([min(v) * gt[0] / gt[1], *sorted(v)]), np.array([1.0, *(v[d] / target[(c, None)][t] for d in sorted(v))]))
            for (c, t), v in target.items() if t is not None and target[(c, None)][t] >= RESID_HZ}  # fmt: skip
    pop = Population(ladders, positions, families, inten, lines, [r[2] for r in rows], [r[3] for r in rows],
                     {"guess": float(stats.beta.ppf(0.975, ck + 1, cn - ck)), "lapse": float(stats.beta.ppf(0.975, tn - tk + 1, tk))}, held)  # fmt: skip
    z, ok = pop.fit([LAST] if LAST else None)  # warm from the last read's readout
    LAST.clear()
    LAST.update(z)
    total, nodes, post = pop.marginal(z)
    at, grouped = np.maximum(pop.line, 0), pop.line >= 0
    fitted = np.where(grouped, (pop.p(z, nodes[at]) * post[at]).sum(axis=1), pop.p(z, np.zeros((len(rows), 1)))[:, 0])
    new = pop.p(z, np.zeros((len(rows), 1)), np.hypot(pop.sigma(z), z["tau"]))[:, 0]  # a new line of the type
    u = np.where(grouped, (nodes * post).sum(axis=1)[at], 0.0)
    above, below = pop.outside(z)
    table = pd.DataFrame([(*r, r[2] / r[3], f, nw, loglik(r[2], r[3], f), np.exp(ui), ab, *m)
                          for r, f, nw, ui, ab, m in zip(rows, fitted, new, u, above, pop.median(z, u), strict=True)],
                         columns=["assay", "condition", "extended", "n", "observed", "predicted", "new line", "loglik", "line", "above ladder", *POOLS])  # fmt: skip
    spread = np.exp(2 * np.hypot(z["sigma_a"], z["tau"]))
    reach = {"chrimson": z["gmax"] * 153 / (153 + z["ihalf"]) * spread, "grn": z["rmax"] * 153 / (153 + z["ihalf_r"]) * spread,
             "gtacr": z["gtacr"] * np.exp(2 * np.hypot(z["sigma_s"], z["tau"]))}  # fmt: skip
    used = [rd for rd in reads if rd[3] is None or rd[4] <= reach[rd[3]] * 10**0.25]  # the rungs flies reach, and one more
    late = np.concatenate([rd[5] for rd in used if rd[1] != "blank"])
    blank = np.concatenate([rd[5] for rd in used if rd[1] == "blank"])
    laddered = pop.fam > 0
    plaus = {"ignited": int(sum(rd[6] for rd in used)), "ignited anywhere": int(sum(rd[6] for rd in reads)),
             "persist": float(np.maximum(late - LATE_HZ, 0).sum() / LATE_HZ / len(seeds)),
             "blank excess": float(np.maximum(blank - LATE_HZ, 0).sum() / LATE_HZ / len(seeds)),
             "hot": float(sum(rd[7] for rd in reads if rd[1] == "blank")),
             "blank PER": float(z["guess"] + (1 - z["guess"] - z["lapse"]) * extend(_t(sim[("fed", "blank", None)]), z).mean()),
             "above ladder": float(np.average(above[laddered], weights=pop.n[laddered])), "below ladder": float(np.average(below[laddered], weights=pop.n[laddered])),
             "residual": dict(zip(held, pop.residual(z).round(3).tolist(), strict=True)), "silencing penalty": pop.penalty(z, nodes, post),
             "residual, weakest tenth": dict(zip(held, pop.residual(z, -1.2816).round(3).tolist(), strict=True)),
             "residual by line": {k: round(v, 3) for k, v in pop.residual_lines(z, nodes, post).items()},
             "late conditions": [f"{rd[0]} {rd[1]} {rd[2]} {rd[4]:.3g}" for rd in used if rd[1] != "blank" and rd[5].max() > LATE_HZ]}  # fmt: skip
    # The score is the marginal log-likelihood; per row, the prediction integrated over its line's posterior
    # (reusing that line's counts) and, for a new line of the type, over the population.
    ca_ll, gain = calcium_loglik({k: {t: float(v.mean()) for t, v in d.items()} for k, d in ca.items()}, obs)
    calcium = {"loglik": ca_ll, "gain": gain, "model": {k: {t: round(float(v.mean()), 1) for t, v in d.items()} for k, d in ca.items()},
               "seed se": {k: {t: round(float(v.std(ddof=1) / np.sqrt(v.size)), 1) for t, v in d.items()} for k, d in ca.items()}}  # fmt: skip
    return {"table": table, "readout": z, "loglik": total + ca_ll, "converged": ok, "plausibility": plaus, "population": pop, "calcium": calcium,
            "per assay": table.groupby("assay").loglik.sum().to_dict() | {"calcium": ca_ll}, "lines": dict(zip(pop.names, np.exp((nodes * post).sum(axis=1)).round(3).tolist(), strict=True)),
            "relays": {f"{c} {t}": round(v, 1) for (c, lab), d in target.items() if lab is None for t, v in d.items()},
            "seconds": time.time() - t_start}  # fmt: skip


def model(bench: solver.Bench) -> solver.Model:
    """`feeding-scoped` with native adaptation on the stabilizer scope, the hunger efficacies, and
    resting drive on the extension pools' other inhibitors (5 or more net synapses onto MN9 and MN4,
    under the 20 onto MN9 its own premotor group takes) and on MN4: Phantom, GABAergic, extends the
    proboscis, which needs an inhibitor of extension active at rest (Shiu 2022's disinhibition)."""
    m = solver.BUILT["feeding-scoped"](bench)
    sweet = ("type", tuple(reflexes.SUGAR))
    if ARMS["water"] != "none":  # sugar physiology on the sugar cells; the water cells keep LB3's arm defaults
        sweet = ("bodyId", tuple(str(i) for i in bench.g.neurons.bodyId.iloc[receptors(bench.g)[0]]))
        m = dataclasses.replace(m, knobs=tuple(dataclasses.replace(k, select=sweet) if k.select == ("type", tuple(reflexes.SUGAR)) else k for k in m.knobs))
    scope = ("bodyId", tuple(str(i) for i in json.load(open(SCOPE))["scope"]))
    a, g = solver.anatomy(bench), bench.g
    onto, onto9 = (np.asarray(a[:, g.select(list(t))].sum(1)).ravel() for t in ((*POOLS["rostrum"], *POOLS["haustellum"]), reflexes.MN9))
    other = np.flatnonzero((onto <= -5) & (onto9 > -20) & ~g.neurons.superclass.astype(str).str.contains("sensory").to_numpy())
    return dataclasses.replace(m, name="joint", knobs=(
        *m.knobs,
        solver.Knob(f"extension inhibitor drive ({other.size})", "drive", ("bodyId", tuple(str(i) for i in g.neurons.bodyId.iloc[other])), 0.0, (0.0, 30.0)),
        solver.Knob("MN4 drive", "drive", ("type", POOLS["haustellum"]), 0.0, (0.0, 40.0)),
        solver.Knob("adaptation, stabilizer scope", "adaptation", scope, 0.01, (0.0, 0.05)),
        solver.Knob("sugar receptor efficacy", "efficacy", sweet, 1.0, (0.2, 4.0)),
        solver.Knob("G2N-1 and Clavicle efficacy", "efficacy", ("type", ("GNG232", "ANXXX462a")), 1.0, (0.2, 4.0)),
        # Chu 2014's GABA-B on the sweet terminals, at the arm's @presyn routing (every GABA synapse slow)
        solver.Knob("sweet terminal GABA-B", "presynaptic", sweet, 1.0, (0.05, 5.0))))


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
PLAUSIBLE = ("persist", "blank excess", "hot", "silencing penalty", "blank PER", "ignited", "ignited anywhere")
SPACE = {  # name: (low, high, log)
    "r50": (55.0, 100.0, False), "d100": (0.0, 60.0, False), "d1m": (0.0, 150.0, False), "s24": (0.0, 1.0, False),
    "a_grn": (0.0, 3.0, False), "a_g2": (0.0, 3.0, False), "touch": (0.0, 100.0, False),
    "peptide": (0.0, 0.5, False), **{f"{t}_{g}": (-0.3, 0.3, False) for t in SHORT.values() for g in GROUPS},
}


def boundary_defaults() -> dict[str, float]:
    """The sampled boundary's starting values, by SPACE name."""
    return {k: v for k, v in dataclasses.asdict(Boundary()).items() if k in SPACE} | {"d100": 35.0, "d1m": 40.0}


def boundary(v: dict) -> Boundary:
    v = dict(v)
    v["r100"] = v["r50"] + v.pop("d100")
    v["r1m"] = v["r100"] + v.pop("d1m")
    return Boundary(**v)


def score(bench: solver.Bench, m: solver.Model, x: np.ndarray, b: Boundary, seeds: list[int], wiring: Wiring) -> dict:
    out = evaluate(bench, m, x, b, seeds, wiring)
    if "failure" in out:  # scored worse than any read that settles
        return out | {"score": 1e6, "loglik": np.nan, "solver": np.nan, "readout": {}, "relays": {},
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
                    + pl["silencing penalty"] + 1e4 * pl["ignited"])  # fmt: skip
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
    ap.add_argument("--sigma0", type=float, help="CMA-ES initial step on the normalized space")
    ap.add_argument("--water", choices=("none", "lb3a", "fingerprint"), default="none")
    ap.add_argument("--encoding", choices=tuple(ENCODING), default="tip")
    ap.add_argument("--readout", choices=("independent", "shared"), default="independent")
    ap.add_argument("--beta-min", type=float, default=0.3)
    a = ap.parse_args()
    ARMS.update(water=a.water, encoding=a.encoding, shared=a.readout == "shared", beta_min=a.beta_min)
    from learn2fly.core import connectome  # noqa: PLC0415

    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    with solver.Bench(connectome.load(), ARM, a.seeds, a.seed0) as bench:
        m = dataclasses.replace(model(bench), arm=bench.arm)
        wiring = Wiring.of(bench.g)
        free = [k for k in m.knobs if k.name not in HUNGER]
        x0 = {k.name: k.value for k in free} | boundary_defaults()
        if a.start:
            name, num = a.start.split(":")
            x0 |= {k: v for k, v in optuna.load_study(study_name=name, storage=f"sqlite:///{DATA}/solver/{name}.db").trials[int(num)].params.items() if k in x0}
        x0 |= json.loads(a.x0)
        sampler = (optuna.samplers.CmaEsSampler(x0=x0, sigma0=a.sigma0, seed=0) if a.sampler == "cmaes"
                   else optuna.samplers.TPESampler(multivariate=True, group=True, n_startup_trials=24, seed=0))  # fmt: skip
        study = optuna.create_study(study_name=a.study, storage=f"sqlite:///{DATA}/solver/{a.study}.db", load_if_exists=True, sampler=sampler)
        if not study.trials:
            study.enqueue_trial(x0)
        if study.user_attrs.get("arms", ARMS) != ARMS:  # one study, one frozen arm
            raise SystemExit(f"study {a.study} was run under {study.user_attrs['arms']}")
        study.set_user_attr("arms", ARMS)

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
            trial.set_user_attr("relays", out.get("relays", {}))
            trial.set_user_attr("calcium", out.get("calcium", {}))
            for k in ("residual", "residual, weakest tenth", "residual by line"):
                trial.set_user_attr(k, pl.get(k, {}))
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
