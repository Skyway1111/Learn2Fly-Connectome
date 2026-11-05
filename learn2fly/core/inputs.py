"""A batch's forced spikes and light drives, built on the device from each run's stimulus list.

Each (run, stimulus, cell) is its own counter-based stream: splitmix64 keyed by the run's seed,
the stimulus's position in its list and the cell, walked in geometric gaps, so the cell spikes at
each step with exactly its probability. A stream depends on nothing else in the batch: branches
of one seed share the background (position 0) and any stimulus at a matching position.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from collections.abc import Sequence

    from learn2fly.core.lif import Run

_G, _M1, _M2 = (c - (1 << 64) for c in (0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB))
BUDGET = 1 << 23  # draws held at once


def _srl(z: torch.Tensor, k: int) -> torch.Tensor:
    return (z >> k) & ((1 << (64 - k)) - 1)


def _mix(z: torch.Tensor) -> torch.Tensor:
    """splitmix64's finalizer on wrapping int64."""
    z = (z ^ _srl(z, 30)) * _M1
    z = (z ^ _srl(z, 27)) * _M2
    return z ^ _srl(z, 31)


def _uniform(base: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Draw k of each stream, in (0, 1]."""
    return (_srl(_mix(base + (k + 1) * _G), 11) + 1).double() * 2.0**-53


def _entries(runs: Sequence[Run], dt: float) -> dict:
    """Every (run, stimulus, cell) stream as flat host arrays."""
    cols = {k: [] for k in ("run", "pos", "cell", "p", "a", "b", "vary", "roff")}
    rates, off, cuts, e = [np.zeros(1)], 1, [], 0
    for k, r in enumerate(runs):
        for pos, s in enumerate(r.stimuli):
            neurons = np.asarray(s.neurons, np.int64)
            if s.conductance_ns is not None or not neurons.size:
                continue
            a, b = round(s.t0_ms / dt), min(round(s.t1_ms / dt), r.steps)
            if b <= a:
                continue
            rate = s.rate_per_step(dt)[: b - a]
            top = float(rate.max())
            scale = np.ones(neurons.size) if s.scale is None else np.asarray(s.scale, float)
            p = np.minimum(top * (dt / 1000) * scale, 1.0)
            keep = p > 0
            cells = neurons[keep]
            for cut, t0, t1 in s.cut:  # a cut window drops its hits from the same draw
                hit = np.flatnonzero(np.isin(cells, cut))
                cuts.append((e + hit, round(t0 / dt), round(t1 / dt)))
            e += cells.size
            varying = np.ptp(rate) > 0
            for name, v in (("run", k), ("pos", pos), ("cell", neurons[keep]), ("p", p[keep]),
                            ("a", a), ("b", b), ("vary", varying), ("roff", off - a)):  # fmt: skip
                cols[name].append(np.broadcast_to(v, int(keep.sum())))
            if varying:  # thinning: a candidate at step t stays with rate(t) / top
                rates.append(rate / top)
                off += rate.size
    flat = {k: np.concatenate(v) if v else np.zeros(0, np.int64) for k, v in cols.items()}
    flat["rates"] = np.concatenate(rates)
    # each stream's cut windows, (streams, most cuts on one) with empty ones at [0, 0)
    deep = np.zeros(e, np.int64)
    for hit, _, _ in cuts:
        deep[hit] += 1
    flat["cut_a"], flat["cut_b"] = np.zeros((2, e, max(int(deep.max(initial=0)), 1)), np.int64)
    deep[:] = 0
    for hit, a, b in cuts:
        flat["cut_a"][hit, deep[hit]], flat["cut_b"][hit, deep[hit]] = a, b
        deep[hit] += 1
    return flat


def _walk(base: torch.Tensor, p: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Each stream's Bernoulli(p) steps in [a, b) by geometric gaps: (stream, step, draw)."""
    expect = (b - a).double() * p
    need = (expect + 6 * expect.sqrt() + 8).ceil().long().clamp(8, 1 << 14)
    order = torch.argsort(need)
    width = need[order].cpu().numpy()
    log1m, out, s = torch.log1p(-p), [], 0
    while s < order.numel():  # chunks of streams with similar counts, BUDGET draws at a time
        e = s + max(1, int(np.searchsorted(np.arange(1, width.size - s + 1) * width[s:], BUDGET, "right")))
        rows, w, k0 = order[s:e], int(width[e - 1]), 0
        at = a[rows] - 1
        while rows.numel():
            u = _uniform(base[rows, None], torch.arange(k0, k0 + w, device=base.device)[None])
            gap = torch.floor(u.log() / log1m[rows, None]).clamp(max=1 << 40).long() + 1
            pos = at[:, None] + gap.cumsum(1)
            hit = pos < b[rows, None]
            r, c = hit.nonzero(as_tuple=True)
            out.append((rows[r], pos[r, c], k0 + c))
            more = hit[:, -1]  # the walk is still inside its window: draw on
            rows, at, k0 = rows[more], pos[more, -1], k0 + w
        s = e
    return tuple(torch.cat(x) for x in zip(*out, strict=True))


def draw(n: int, runs: Sequence[Run], t_max: int, dt: float, device: str = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
    """The forced raster as the kernel's CSR: (B, t_max + 1) global offsets into one cell list
    sorted by run, step and cell. On "cpu" it is the CPU kernel's raster, the same streams."""
    flat = _entries(runs, dt)
    b_ = len(runs)
    if not flat["cell"].size:
        return (torch.zeros((b_, t_max + 1), dtype=torch.int32, device=device),
                torch.zeros(0, dtype=torch.int32, device=device))  # fmt: skip
    t = {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in flat.items()}
    seeds = torch.tensor([r.seed for r in runs], dtype=torch.int64, device=device)
    base = _mix(_mix(_mix(seeds[t["run"]] + _G) + t["pos"] * _G) + t["cell"] * _M1)
    stream, step, k = _walk(base, t["p"].double(), t["a"], t["b"])
    varying = t["vary"][stream]
    if varying.any():  # thinning by the stream's second counter
        ratio = t["rates"][torch.where(varying, t["roff"][stream] + step, 0)]
        keep = ~varying | (_uniform(_mix(base[stream] ^ _M2), k) <= ratio)
        stream, step = stream[keep], step[keep]
    cut = ((step[:, None] >= t["cut_a"][stream]) & (step[:, None] < t["cut_b"][stream])).any(1)
    stream, step = stream[~cut], step[~cut]
    key = torch.unique((t["run"][stream] * t_max + step) * n + t["cell"][stream])  # a spike per cell and step
    at = torch.arange(b_, device=device)[:, None] * t_max + torch.arange(t_max + 1, device=device)
    return torch.searchsorted(key, at * n).to(torch.int32), (key % n).to(torch.int32)


def stimulated(n: int, runs: Sequence[Run]) -> np.ndarray:
    """(n, B): the cells each run forces as terminals, its non-driven spike stimuli."""
    out = np.zeros((n, len(runs)), bool)
    for k, r in enumerate(runs):
        for s in r.stimuli:
            if s.conductance_ns is None and not s.driven and len(s.neurons):
                out[np.asarray(s.neurons, np.int64), k] = True
    return out


def lights(runs: Sequence[Run], t_max: int, dt: float, dtype: torch.dtype) -> tuple[np.ndarray, torch.Tensor]:
    """The lit cells, and their signed conductance (cells, t_max, B) in nS at E_E, on the device."""
    lit = [(k, s) for k, r in enumerate(runs) for s in r.stimuli if s.conductance_ns is not None]
    idx = np.unique(np.concatenate([np.asarray(s.neurons, np.int32) for _, s in lit])) if lit else np.zeros(0, np.int32)
    g = torch.zeros((2, idx.size, t_max, len(runs)), dtype=dtype, device="cuda")  # excitatory, inhibitory
    for k, s in lit:
        scale = np.ones(len(s.neurons)) if s.scale is None else np.asarray(s.scale, float)
        if not np.isfinite(s.conductance_ns) or s.conductance_ns < 0 or not np.isfinite(scale).all() or (scale < 0).any():
            raise ValueError("light conductance and scale must be finite and nonnegative")
        a, b = max(round(s.t0_ms / dt), 0), min(round(s.t1_ms / dt), runs[k].steps)
        if b > a:
            rows = torch.from_numpy(np.searchsorted(idx, s.neurons)).cuda()
            val = torch.from_numpy(s.conductance_ns * scale).to(device="cuda", dtype=dtype)
            g[int(s.inhibitory), rows, a:b, k] += val[:, None]
    if ((g[0] > 0) & (g[1] > 0)).any():
        raise ValueError("opposite conductance drives overlap on the same cell")
    return idx, g[0] - g[1]
