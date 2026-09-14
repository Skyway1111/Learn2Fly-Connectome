"""The optic-lobe benchmark: a graded rate model fit on the lamina, the medulla on predicted."""

# ruff: noqa: T201 - the printed tables are the report

from __future__ import annotations

import argparse
import itertools
import sys
import time

import numpy as np
import pandas as pd
import torch

import connectome
import lif
import model_identity
import polarity

SUPERCLASSES = ["ol_intrinsic", "ol_sensory", "visual_projection", "visual_centrifugal"]
LAMINA = ["L1", "L2", "L3", "L4", "L5"]  # the first synapse: the fit's types
DT_MS = 1.0
# The three global constants and their grids: the membrane time constant of a graded cell, the
# operating point the rectifier turns on at, in mV above rest, and the gain on G_SYN.
TAU_MS = (5.0, 10.0, 20.0, 50.0)
# V0 below rest gives a cell tonic output at rest, so a hyperpolarising input can pass on; at
# or above rest the histaminergic photoreceptors silence the lamina and nothing propagates.
V0_MV = (-10.0, -5.0, -2.0, 0.0)
GAIN = (0.003, 0.01, 0.03, 0.1)
FIT_FREQS = (0.5, 1.0, 2.0)  # the fit's frequencies; 0.1 Hz is one cycle in the 10 s
STIM_MS = 6000.0  # the fit's stimulus, shorter than Currier's 10 s
SAMPLES = 66  # Currier's flicker traces, over the 14 s
MIN_CELLS = polarity.MIN_CELLS


def optic_lobe(c: connectome.Connectome) -> connectome.Connectome:
    """The induced graph on the optic-lobe superclasses."""
    return c.subgraph(np.flatnonzero(c.neurons.superclass.isin(SUPERCLASSES).to_numpy()))


class Model:
    """`tau dv/dt = -v + R_i sum_j G_SYN gain w_ij tau_s f(v_j) (E_j - v)`, f a rectifier."""

    def __init__(self, c: connectome.Connectome, p: lif.Params) -> None:
        self.c, self.p = c, p
        pre = torch.from_numpy(c.pre.astype(np.int64))
        post = torch.from_numpy(c.post.astype(np.int64))
        w = torch.from_numpy(np.abs(c.weight).astype(np.float32))
        sign = torch.from_numpy((c.weight > 0).astype(np.float32))
        n = c.n
        # W_e and W_i: synapses per (post, pre), excitatory and inhibitory, as sparse CSR.
        self.w_e = (
            torch.sparse_coo_tensor(torch.stack([post, pre]), w * sign, (n, n))
            .coalesce()
            .to_sparse_csr()
            .cuda()
        )
        self.w_i = (
            torch.sparse_coo_tensor(torch.stack([post, pre]), w * (1 - sign), (n, n))
            .coalesce()
            .to_sparse_csr()
            .cuda()
        )
        self.r = torch.from_numpy(lif.resistance(c)).float().cuda()
        self.photo = torch.from_numpy(np.isin(c.neurons.type, polarity.PHOTORECEPTORS)).cuda()

    def run(self, luminance: np.ndarray, tau: float, v0: float, gain: float) -> torch.Tensor:
        """v per ms for every cell under the luminance per ms; (steps, n) in mV above rest."""
        p, n = self.p, self.c.n
        v = torch.zeros(n, device="cuda")
        out = torch.empty((luminance.size, n), device="cuda")
        drive = p.tau_s * lif.G_SYN * gain
        e_e, e_i = lif.E_E - p.v_rest, lif.E_I - p.v_rest
        lum = torch.from_numpy(luminance.astype(np.float32)).cuda()
        for t in range(luminance.size):
            f = torch.clamp(v - v0, min=0.0) / lif.V_GRADED
            f[self.photo] = polarity.PEAK_HZ * lum[t] / 1000.0
            ge, gi = drive * (self.w_e @ f), drive * (self.w_i @ f)
            total = self.r * (ge + gi)
            v_inf = self.r * (ge * e_e + gi * e_i) / (1 + total)
            v = v_inf + (v - v_inf) * torch.exp(-DT_MS * (1 + total) / tau)
            out[t] = v
        return out


def luminance(freq: float, stim_ms: float = polarity.STIM_MS) -> np.ndarray:
    t = np.arange(0, stim_ms, DT_MS) / 1000
    stim = 0.5 + 0.5 * np.sin(2 * np.pi * freq * t)
    grey = np.full(int(polarity.GREY_MS / DT_MS), 0.5)
    return np.concatenate((grey, stim, grey))


def by_type(c: connectome.Connectome, v: torch.Tensor, names: list[str]) -> dict[str, np.ndarray]:
    """The mean trace per type over its cells, resampled to SAMPLES like the recording."""
    types = c.neurons.type.to_numpy()
    out = {}
    edges = np.linspace(0, v.shape[0], SAMPLES + 1).astype(int)
    for name in names:
        idx = np.flatnonzero(np.isin(types, polarity.FAMILIES.get(name, [name])))
        if idx.size:
            trace = v[:, torch.from_numpy(idx).cuda()].mean(1).cpu().numpy()
            out[name] = np.array([trace[a:b].mean() for a, b in itertools.pairwise(edges)])
    return out


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d else 0.0


def fit(model: Model, rec: pd.DataFrame) -> tuple[tuple[float, float, float], pd.DataFrame]:
    """The grid point whose lamina traces correlate best with the recording over FIT_FREQS."""
    target = rec.set_index("type")
    rows = []
    for tau, v0, gain in itertools.product(TAU_MS, V0_MV, GAIN):
        score = []
        for f in FIT_FREQS:
            v = model.run(luminance(f, STIM_MS), tau, v0, gain)
            traces = by_type(model.c, v, LAMINA)
            for name, trace in traces.items():
                got = target.loc[name, f"flicker_{f}"]
                score.append(correlation(trace, resample(np.asarray(got), STIM_MS)))
        rows.append((tau, v0, gain, float(np.mean(score))))
        print(f"  tau {tau:5.1f} V0 {v0:4.1f} gain {gain:6.3f}: lamina correlation {rows[-1][3]:.3f}",
              flush=True)  # fmt: skip
    table = pd.DataFrame(rows, columns=["tau", "v0", "gain", "correlation"])
    best = table.sort_values("correlation").iloc[-1]
    return (best.tau, best.v0, best.gain), table


def resample(trace: np.ndarray, stim_ms: float) -> np.ndarray:
    """The recorded trace over Currier's 14 s cut to the model's shorter stimulus, SAMPLES long."""
    total = 2 * polarity.GREY_MS + polarity.STIM_MS
    keep = 2 * polarity.GREY_MS + stim_ms
    t_rec = np.linspace(0, total, trace.size)
    t_new = np.linspace(0, keep, SAMPLES)
    # the second grey follows the stimulus: splice the recording's tail onto the shortened stimulus
    grey2 = trace[t_rec >= polarity.GREY_MS + polarity.STIM_MS]
    body = np.interp(t_new[t_new < polarity.GREY_MS + stim_ms], t_rec, trace)
    tail = np.interp(np.linspace(0, polarity.GREY_MS, (t_new >= polarity.GREY_MS + stim_ms).sum()),
                     np.linspace(0, polarity.GREY_MS, grey2.size), grey2)  # fmt: skip
    return np.concatenate((body, tail))


def predict(model: Model, constants: tuple, names: list[str]) -> pd.DataFrame:
    """Per type and frequency: polarity (correlation with the luminance), phase, depth."""
    tau, v0, gain = constants
    rows = []
    for f in polarity.FREQS_HZ:
        lum = luminance(f)
        v = model.run(lum, tau, v0, gain)
        edges = np.linspace(0, lum.size, SAMPLES + 1).astype(int)
        lum_s = np.array([lum[a:b].mean() for a, b in itertools.pairwise(edges)])
        t_s = np.array([(a + b) / 2 * DT_MS / 1000 for a, b in itertools.pairwise(edges)])
        during = (t_s >= polarity.GREY_MS / 1000) & (
            t_s < (polarity.GREY_MS + polarity.STIM_MS) / 1000
        )
        phase = 2 * np.pi * f * (t_s[during] - polarity.GREY_MS / 1000)
        for name, trace in by_type(model.c, v, names).items():
            x = trace[during] - trace[during].mean()
            depth = 2 * np.sqrt((x * np.sin(phase)).mean() ** 2 + (x * np.cos(phase)).mean() ** 2)
            lag = np.arctan2((x * np.cos(phase)).mean(), (x * np.sin(phase)).mean())
            rows.append((name, f, correlation(trace, lum_s), float(np.degrees(lag)), float(depth),
                         float(trace.max() - trace.min())))  # fmt: skip
    return pd.DataFrame(
        rows, columns=["type", "freq", "polarity", "phase_deg", "depth_mv", "range_mv"]
    )


def print_score(pred: pd.DataFrame, rec: pd.DataFrame, floor: pd.DataFrame) -> None:
    """Balanced agreement on the medulla-on types beside the wiring floor; phase per frequency."""
    at = pred[pred.freq == 1.0].set_index("type")
    r = rec.set_index("type").join(at, how="inner")
    r = r[(r.cells >= MIN_CELLS) & ~r.index.isin(LAMINA) & ~r.index.isin(polarity.PHOTORECEPTORS)]
    got = r.blue_last_lobe.to_numpy()
    obs = polarity.agreement(r.polarity.to_numpy(), got)
    same = floor.reindex(r.index)
    wiring = polarity.agreement(same.influence.to_numpy(), got)
    print(f"\n  {'type':10s}{'cells':>6s}{'model':>8s}{'wiring':>8s}{'recorded':>10s}")
    for name, row in r.sort_values("blue_last_lobe").iterrows():
        m = "ON" if row.polarity > 0 else "OFF"
        w = "ON" if same.influence[name] > 0 else "OFF"
        ok = "ok" if np.sign(row.polarity) == np.sign(row.blue_last_lobe) else "MISS"
        print(f"  {name:10s}{row.cells:6.0f}{m:>8s}{w:>8s}{row.blue_last_lobe:10.2f}   {ok}")
    print(f"\n  {len(r)} medulla-on types with {MIN_CELLS}+ cells: model balanced agreement "
          f"{obs:.3f}, the wiring's four-hop sum on the same types {wiring:.3f}")  # fmt: skip
    print(f"\n  flicker phase in degrees and modulation depth in mV per frequency, {len(r)} types:")
    for f in polarity.FREQS_HZ:
        sub = pred[(pred.freq == f) & pred.type.isin(r.index)]
        print(f"  {f:4.1f} Hz: phase median {sub.phase_deg.median():7.1f} (IQR "
              f"{sub.phase_deg.quantile(0.25):7.1f} to {sub.phase_deg.quantile(0.75):7.1f}), depth "
              f"median {sub.depth_mv.median():.3f} mV, {int((sub.depth_mv > 0.1).sum())} types over "
              f"0.1 mV")  # fmt: skip


def main() -> int:
    t0 = time.perf_counter()
    c = connectome.load()
    p = lif.Params(gain=1.0)
    ol = optic_lobe(c)
    model_identity.print_identity(ol, p)
    print(f"optic lobe: {ol.n:,} cells, {ol.post.size:,} edges; grid {len(TAU_MS) * len(V0_MV) * len(GAIN)} "
          f"points on {LAMINA} at {FIT_FREQS} Hz")  # fmt: skip
    rec = polarity.targets()
    if rec is None:
        print(f"no targets at {polarity.TARGETS}")
        return 1
    model = Model(ol, p)
    constants, table = fit(model, rec)
    model_identity.print_identity(ol, p, settings=dict(zip(("tau_ms", "v0_mv", "gain"),
                                                         constants, strict=True)))
    print(f"\n  fitted tau {constants[0]} ms, V0 {constants[1]} mV, gain {constants[2]}: lamina "
          f"correlation {table.correlation.max():.3f}")  # fmt: skip
    names = [t for t in rec.type if t in set(ol.neurons.type) or t in polarity.FAMILIES]
    pred = predict(model, constants, names)
    m, _, types = polarity.signed_matrix(c)
    print_score(pred, rec, polarity.polarity(m, types))
    print(f"\n{time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    sys.exit(main())
