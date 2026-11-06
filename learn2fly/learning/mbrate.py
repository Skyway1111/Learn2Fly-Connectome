"""The whole mushroom body as a rate model on the connectome: the battery's fast learner.

Every synapse among the KCs, MBONs, MB DANs (PAM01-15, PPL101-106), APL, DPM and the MBON-to-DAN
interneurons, each input divided by its cell's anatomical input (the size rule). A KC-to-MBON synapse
takes the DAN type whose territory holds it (the nearest DAN-to-KC synapse of its neuropil within
`build_mb_synapses.COMPARTMENT_UM`); one plastic strength per (KC, MBON, territory). An odour's
KCs are its PN rates through the wiring, under excitability homeostasis and APL's sparseness.
Spikes are the abstraction: every other cell is a threshold-linear rate whose rest is a fixed
point by its bias.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from learn2fly import DATA
from learn2fly.build import build_mb_synapses

GRAPH = f"{DATA}/mbrate-graph.npz"
HOP = 20  # synapses from MBONs and onto MB DANs that make a cell an MBON-to-DAN interneuron
TERRITORIES = (*(f"PAM{k:02d}" for k in range(1, 16)), *(f"PPL10{k}" for k in range(1, 7)))


@dataclass
class Params:
    g_kc: float = 40.0  # gain on KC input: a code's MBON response, Hz
    g_rec: float = 4.0  # gain on every other input: unanchored; the loops run away above 9.6
    kc_hz: float = 10.0  # a called KC's rate at reliability 1
    kc_rest_hz: float = 0.1  # tonic KC rate (Turner 2008)
    kc_fraction: float = 0.06  # an odour's active KCs, Turner 2008's 6 +- 5% (APL's sparseness)
    mbon_rest_hz: float = 2.0
    dan_rest_hz: float = 0.9  # the spiking model's tonic DAN rate
    tau_s: float = 0.02  # rate time constant
    tau_k: float = 1.0  # KC eligibility, the spiking rule's tau_k (step 2's Handler fit)
    tau_d: float = 1.9  # dopamine trace, the spiking rule's tau_d
    eta_dep: float = 0.01  # solved by `calibrate` from Handler 2019 Fig 6E
    eta_pot: float = 0.01
    w_max: float = 8.0  # model.W_MAX
    us_hz: float = 20.0  # a reinforcer's drive onto its DANs (assumption)
    us_s: float = 0.6  # Handler's five ATP pulses over 0.58 s
    cue_s: float = 0.5  # Turner's and Handler's 500 ms valve
    iti_s: float = 25.0
    dt_fine: float = 0.01
    dt_coarse: float = 0.1


# Handler 2019 Fig 6E: dopamine onset against odour onset, s, and the gamma4 MBON's response
# after one pairing over before; the rule's two gains are solved to these and nothing else.
HANDLER = {"forward": (0.5, 0.356), "backward": (-1.2, 2.350)}
MBON_ODOUR_HZ = 10.0  # a typical MBON's odour response, Hz: an assumption, sets g_kc


@dataclass
class Graph:
    """Cells ordered KCs, MBONs, DANs, APL and DPM; fixed edges and plastic entries."""

    types: np.ndarray  # per cell
    kcs: int
    mbon: np.ndarray  # cell indices
    dan: np.ndarray
    dan_territory: np.ndarray  # per DAN, its index in TERRITORIES
    pre: np.ndarray  # fixed edges, input-normalized signed weight
    post: np.ndarray
    w: np.ndarray
    e_kc: np.ndarray  # plastic entries: KC row, MBON cell, territory, normalized count
    e_mbon: np.ndarray
    e_terr: np.ndarray
    e_w: np.ndarray
    body: np.ndarray  # per cell, its bodyId
    valence: np.ndarray = field(default=None)  # per MBON, approach when active

    def __post_init__(self) -> None:
        sign = np.where(np.array([t.startswith("PAM") for t in TERRITORIES]), -1.0, 1.0)
        share = np.zeros((self.mbon.size, len(TERRITORIES)))
        row = np.searchsorted(self.mbon, self.e_mbon)
        np.add.at(share, (row, self.e_terr), self.e_w)
        total = share.sum(1, keepdims=True)
        self.valence = (share / np.where(total > 0, total, 1.0)) @ sign


def label(syn: pd.DataFrame, dan_mask: np.ndarray, types: np.ndarray, kc: np.ndarray,
          rows: np.ndarray) -> np.ndarray:  # fmt: skip
    """Per synapse in `rows`, its territory's index, -1 past COMPARTMENT_UM of every reference."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    xyz = syn[["x_post", "y_post", "z_post"]].to_numpy(float) * (
        build_mb_synapses.NM_PER_VOXEL / 1000
    )
    pre, post, pil = syn.pre.to_numpy(), syn.post.to_numpy(), syn.neuropil.astype(str).to_numpy()
    ref = dan_mask[pre] & kc[post]
    terr = pd.Index(TERRITORIES).get_indexer(types[pre])
    out = np.full(rows.size, -1)
    for name in np.unique(pil[rows]):
        r = ref & (pil == name)
        if not r.any():
            continue
        at = rows[pil[rows] == name]
        dist, j = cKDTree(xyz[r]).query(xyz[at])
        hit = dist <= build_mb_synapses.COMPARTMENT_UM
        out[np.flatnonzero(pil[rows] == name)[hit]] = terr[np.flatnonzero(r)[j[hit]]]
    return out


def build() -> Graph:
    """Cells: KCs, MBONs, MB DANs, APL and DPM, and every other cell taking HOP synapses from
    MBONs and giving HOP to MB DANs (the MBON-to-DAN interneurons, SMP108 among them)."""
    import scipy.sparse as sp  # noqa: PLC0415

    from learn2fly.core import connectome  # noqa: PLC0415

    c = connectome.load()
    types, cls = c.neurons.type.astype(str).to_numpy(), c.neurons["class"].to_numpy()
    kc, mbon, dan = cls == "Kenyon_Cell", cls == "MBON", np.isin(types, TERRITORIES)
    pre = np.repeat(np.arange(c.n), np.diff(c.ptr))
    post, w = c.post, c.weight.astype(float)
    a = sp.csr_matrix((np.abs(w), (pre, post)), shape=(c.n, c.n))
    hop = (np.asarray(a[mbon].sum(0)).ravel() >= HOP) & (
        np.asarray(a[:, dan].sum(1)).ravel() >= HOP
    )
    groups = [kc, mbon, dan, (np.isin(types, ["APL", "DPM"]) | hop) & ~kc & ~mbon & ~dan]
    cells = np.concatenate([np.flatnonzero(x) for x in groups])
    at = np.full(c.n, -1)
    at[cells] = np.arange(cells.size)
    k, m, d = (int(x.sum()) for x in groups[:3])
    keep = (at[pre] >= 0) & (at[post] >= 0) & (w != 0)
    fixed = keep & ~(kc[pre] & mbon[post])
    norm = c.in_synapses
    syn = pd.read_parquet(build_mb_synapses.OUT,
                          columns=["pre", "post", "neuropil", "x_post", "y_post", "z_post"])  # fmt: skip
    rows = np.flatnonzero(kc[syn.pre.to_numpy()] & mbon[syn.post.to_numpy()])
    lab = pd.DataFrame({"pre": syn.pre.to_numpy()[rows], "post": syn.post.to_numpy()[rows],
                        "terr": label(syn, dan, types, kc, rows)})  # fmt: skip
    counts = lab.groupby(["pre", "post", "terr"]).size().reset_index(name="n")
    plastic, loose = counts[counts.terr >= 0], counts[counts.terr < 0]
    lp, lq = loose.pre.to_numpy(), loose.post.to_numpy()
    pp, pq = plastic.pre.to_numpy(), plastic.post.to_numpy()
    g = Graph(types[cells], k, np.arange(k, k + m), np.arange(k + m, k + m + d),
              pd.Index(TERRITORIES).get_indexer(types[cells][k + m : k + m + d]),
              np.concatenate([at[pre[fixed]], at[lp]]), np.concatenate([at[post[fixed]], at[lq]]),
              np.concatenate([w[fixed] / norm[post[fixed]], loose.n.to_numpy() / norm[lq]]),
              at[pp], at[pq], plastic.terr.to_numpy(), plastic.n.to_numpy() / norm[pq],
              c.neurons.bodyId.to_numpy()[cells])  # fmt: skip
    np.savez(GRAPH, **{f: getattr(g, f) for f in ("types", "mbon", "dan", "dan_territory", "pre",
                                                   "post", "w", "e_kc", "e_mbon", "e_terr",
                                                   "e_w", "body")}, kcs=k)  # fmt: skip
    return g


def graph() -> Graph:
    if not Path(GRAPH).exists():
        return build()
    z = np.load(GRAPH, allow_pickle=True)
    return Graph(
        z["types"],
        int(z["kcs"]),
        z["mbon"],
        z["dan"],
        z["dan_territory"],
        z["pre"],
        z["post"],
        z["w"],
        z["e_kc"],
        z["e_mbon"],
        z["e_terr"],
        z["e_w"],
        z["body"],
    )


def codes(odours: dict[str, str], g: Graph) -> dict[str, np.ndarray]:
    """Per key, each KC's evoked drive: Olsen's PN rates above each PN's spontaneous rate at
    Turner's dilution, through the PN-to-KC wiring as a share of the KC's input, over the KC's
    mean drive across `representation.BANK` (excitability homeostasis, Apostolopoulou and Lin
    2020: a KC's threshold tracks its own average input)."""
    from learn2fly.core import connectome  # noqa: PLC0415
    from learn2fly.mushroom_body import kenyon, representation  # noqa: PLC0415

    c = connectome.load()
    sub, _, _ = kenyon.mushroom_body(c)
    named = kenyon.glomeruli(c)
    pn = np.flatnonzero(kenyon.uniglomerular(sub, named))
    kc = pd.Index(sub.neurons.bodyId).get_indexer(g.body[: g.kcs])
    row, col = np.full(sub.n, -1), np.full(sub.n, -1)
    row[kc], col[pn] = np.arange(kc.size), np.arange(pn.size)
    pre, post = sub.pre, sub.post
    m = (col[pre] >= 0) & (row[post] >= 0)
    wiring = np.zeros((kc.size, pn.size))
    np.add.at(wiring, (row[post[m]], col[pre[m]]), np.abs(sub.weight[m]))
    wiring /= sub.in_synapses[kc][:, None]
    at = representation.protocol("turner")
    glom = kenyon.pn_glomeruli(representation.BANK[0], at).index
    spont = dict(zip(glom, kenyon.pn_rate(kenyon._by_glomerulus(kenyon.receptor_rest())  # noqa: SLF001
                                          .reindex(glom).fillna(0.0).to_numpy())))  # fmt: skip
    rest = np.array([spont.get(t.split("_")[0], 0.0) for t in sub.neurons.type.to_numpy()[pn]])

    def drive(label: str) -> np.ndarray:
        return wiring @ np.maximum(kenyon.pn_rates(sub, named, label, at) - rest, 0.0)

    mean = np.mean([drive(o) for o in representation.BANK], 0)
    return {k: drive(v) / np.where(mean > 0, mean, np.inf) for k, v in odours.items()}


def sparse(drive: np.ndarray, fraction: float) -> np.ndarray:
    """APL's normalization as Turner's sparseness: the `fraction` most driven KCs, each at its
    drive over that set's mean, so an active KC averages 1."""
    k = max(1, round(fraction * drive.size))
    top = np.argpartition(-drive, k - 1)[:k]
    top = top[drive[top] > 0]
    out = np.zeros_like(drive)
    out[top] = drive[top] / drive[top].mean()
    return out


class Net:
    """One individual: rates, plastic strengths and the two traces, on torch."""

    def __init__(self, g: Graph, p: Params, code: dict[str, np.ndarray], device: str = "cpu"):
        self.g, self.p, self.dev = g, p, device
        n = g.types.size
        t = lambda x, d=torch.float64: torch.as_tensor(x, dtype=d, device=device)  # noqa: E731
        self.W = torch.sparse_coo_tensor(np.stack([g.post, g.pre]), g.w, (n, n),
                                         dtype=torch.float64, device=device).to_sparse_csr()  # fmt: skip
        self.ek, self.em, self.et = (
            t(g.e_kc, torch.long),
            t(g.e_mbon, torch.long),
            t(g.e_terr, torch.long),
        )
        self.ew = t(g.e_w)
        self.code = {k: t(sparse(v, p.kc_fraction)) for k, v in code.items()}
        self.dan_t = t(g.dan_territory, torch.long)
        self.dan_n = torch.bincount(self.dan_t, minlength=len(TERRITORIES)).clamp(min=1)
        self.dan = t(g.dan, torch.long)
        self.gain = torch.full((n,), p.g_rec, dtype=torch.float64, device=device)
        self.w = torch.ones(self.ek.numel(), dtype=torch.float64, device=device)
        self.rest = torch.full((n,), p.mbon_rest_hz, dtype=torch.float64, device=device)
        self.rest[: g.kcs] = p.kc_rest_hz
        self.rest[self.dan] = p.dan_rest_hz
        self.bias = torch.zeros(n, dtype=torch.float64, device=device)
        self.bias = self.rest - self.drive(self.rest, self.w)
        self.r = self.rest.clone()
        self.da_rest = self.territory(self.rest)
        self.xk = torch.zeros(g.kcs, dtype=torch.float64, device=device)
        self.yd = torch.zeros(len(TERRITORIES), dtype=torch.float64, device=device)

    def drive(self, r: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        rec = self.p.g_rec * (self.W @ r.unsqueeze(1)).squeeze(1)
        kc = torch.zeros_like(r).index_add_(0, self.em, w * self.ew * r[self.ek])
        return rec + self.p.g_kc * kc + self.bias

    def territory(self, r: torch.Tensor) -> torch.Tensor:
        return torch.zeros(len(TERRITORIES), dtype=r.dtype, device=r.device).index_add_(
            0, self.dan_t, r[self.dan]) / self.dan_n  # fmt: skip

    def step(self, dt: float, kc: torch.Tensor | None, us: int, learn: bool = True) -> None:
        p, g = self.p, self.g
        r = self.r
        r[: g.kcs] = kc if kc is not None else p.kc_rest_hz
        target = torch.relu(self.drive(r, self.w))
        if us:
            pam = torch.tensor([t.startswith("PAM") for t in TERRITORIES], device=self.dev)
            hit = pam[self.dan_t] if us > 0 else ~pam[self.dan_t]
            target[self.dan[hit]] += p.us_hz
        a = 1.0 - np.exp(-dt / p.tau_s)
        r[g.kcs :] += a * (target[g.kcs :] - r[g.kcs :])
        if not learn:
            return
        da = torch.relu(self.territory(r) - self.da_rest)
        kcr = r[: g.kcs]
        self.xk += (1.0 - np.exp(-dt / p.tau_k)) * (kcr - self.xk)
        self.yd += (1.0 - np.exp(-dt / p.tau_d)) * (da - self.yd)
        dep = p.eta_dep * self.xk[self.ek] * da[self.et] * self.w
        pot = p.eta_pot * self.yd[self.et] * kcr[self.ek] * (p.w_max - self.w)
        self.w = (self.w + dt * (pot - dep)).clamp(0.0, p.w_max)

    def trial(self, cues: tuple[str, ...], us: int, isi_s: float) -> None:
        """Cue on [0, cue_s), reinforcer on [isi_s, isi_s + us_s), then the ITI's remainder."""
        p = self.p
        kc = self.code["+".join(sorted(cues))] * p.kc_hz if cues else None
        t0 = min(0.0, isi_s) - 1.0 if us else -1.0
        t1 = max(p.cue_s, isi_s + p.us_s if us else 0.0) + p.iti_s
        t = t0
        while t < t1:
            busy = (0.0 <= t < p.cue_s + 3.0) or (us and isi_s <= t < isi_s + p.us_s + 3.0)
            dt = p.dt_fine if busy else p.dt_coarse
            on = kc if (cues and 0.0 <= t < p.cue_s) else None
            self.step(dt, on, us if (us and isi_s <= t < isi_s + p.us_s) else 0)
            t += dt

    def rest_s(self, s: float) -> None:
        t, dt = 0.0, 1.0
        while t < s:
            self.step(dt, None, 0)
            t += dt

    def approach(self, cue: str) -> float:
        """The cue's mean MBON change over its window, each MBON signed by its valence."""
        saved = self.r.clone()
        acc = torch.zeros_like(self.r)
        steps = round(self.p.cue_s / self.p.dt_fine)
        for _ in range(steps):
            self.step(self.p.dt_fine, self.code[cue] * self.p.kc_hz, 0, learn=False)
            acc += self.r
        change = (acc / steps - saved)[self.g.mbon].cpu().numpy()
        self.r = saved
        return float(change @ self.g.valence)


def pairing_ratio(g: Graph, p: Params, code: dict[str, np.ndarray], isi_s: float) -> float:
    """One reward pairing of A at `isi_s`: PAM08's (gamma4) A-driven strengths after over before."""
    net = Net(g, replace(p, iti_s=3.0), code)
    on = (net.code["A"] > 0.5)[net.ek] & (net.et == TERRITORIES.index("PAM08"))
    before = float(net.w[on].mean())
    net.trial(("A",), 1, isi_s)
    return float(net.w[on].mean()) / before


def odour_hz(g: Graph, p: Params, code: dict[str, np.ndarray]) -> float:
    net = Net(g, p, code)
    rest = net.r.clone()
    steps = round(p.cue_s / p.dt_fine)
    acc = torch.zeros_like(rest)
    for _ in range(steps):
        net.step(p.dt_fine, net.code["A"] * p.kc_hz, 0, learn=False)
        acc += net.r
    return float((acc / steps - rest)[g.mbon].mean())


def calibrate(g: Graph, code: dict[str, np.ndarray], p: Params | None = None) -> Params:
    """g_kc to MBON_ODOUR_HZ, then eta_dep and eta_pot to HANDLER's two points."""
    from scipy.optimize import least_squares  # noqa: PLC0415

    p = p or Params()
    for _ in range(3):  # threshold-linear above rest: a rescale converges in a few
        p = replace(p, g_kc=p.g_kc * MBON_ODOUR_HZ / odour_hz(g, p, code))

    def residual(x: np.ndarray) -> list[float]:
        q = replace(p, eta_dep=float(np.exp(x[0])), eta_pot=float(np.exp(x[1])))
        return [np.log(pairing_ratio(g, q, code, isi) / target) for isi, target in HANDLER.values()]

    fit = least_squares(residual, np.log([p.eta_dep, p.eta_pot]), x_scale=1.0, diff_step=1e-3)
    return replace(p, eta_dep=float(np.exp(fit.x[0])), eta_pot=float(np.exp(fit.x[1])))
