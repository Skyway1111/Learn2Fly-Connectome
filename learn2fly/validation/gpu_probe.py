"""Milestone 2 of the GPU plan: where a launch's time goes, and the census the kernel rows need."""

# The plan is docs/plans/2026-09-15-gpu-design.md; the numbers go to benchmarks.md.

# ruff: noqa: T201 - the printed tables are the report

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from learn2fly.core import connectome, gpu, lif, parallel, session
from learn2fly.learning import conditioning, learning
from learn2fly.learning.plasticity import Rule
from learn2fly.validation import reflexes


@dataclass
class Clock:
    """CUDA-event time inside `ext().run` and wall time around it, per launch."""

    kernel_ms: list = field(default_factory=list)
    wall_ms: list = field(default_factory=list)
    rule_ms: list = field(default_factory=list)

    def wrap(self) -> None:
        ext = gpu.ext()

        def timed(fn: object, *, add: bool = False) -> object:
            def wrapped(*args: object) -> None:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                fn(*args)
                end.record()
                end.synchronize()
                if add:  # the rule's last sweep, inside its launch's time
                    self.kernel_ms[-1] += start.elapsed_time(end)
                else:
                    self.kernel_ms.append(start.elapsed_time(end))

            return wrapped

        ext.run, ext.rule_finish = timed(ext.run), timed(ext.rule_finish, add=True)
        launch = parallel.launch

        def walled(*args: object, **kwargs: object) -> tuple:
            t0 = time.perf_counter()
            out = launch(*args, **kwargs)
            self.wall_ms.append(1000 * (time.perf_counter() - t0))
            return out

        parallel.launch = walled
        observe, apply = Rule.observe, Rule.apply

        def observed(rule: Rule, *args: object, **kwargs: object) -> None:
            t0 = time.perf_counter()
            observe(rule, *args, **kwargs)
            self.rule_ms.append(1000 * (time.perf_counter() - t0))

        def applied(rule: Rule) -> None:
            t0 = time.perf_counter()
            apply(rule)
            self.rule_ms[-1] += 1000 * (time.perf_counter() - t0)

        Rule.observe, Rule.apply = observed, applied

    def mark(self) -> tuple[int, int]:
        return len(self.wall_ms), len(self.rule_ms)

    def row(self, what: str, since: tuple[int, int]) -> None:
        launches = len(self.wall_ms) - since[0]
        k, w = np.array(self.kernel_ms[-launches:]), np.array(self.wall_ms[-launches:])
        # the rule runs on the host only where the session keeps it there, so count its own
        r = np.array(self.rule_ms[since[1] :]) if len(self.rule_ms) > since[1] else np.zeros(1)
        print(
            f"{what}: {launches} launches; per launch median kernel {np.median(k):.3f} ms, "
            f"launch wall {np.median(w):.3f} ms, host outside the kernel "
            f"{np.median(w - k):.3f} ms, rule {np.median(r):.3f} ms; totals kernel "
            f"{k.sum() / 1000:.2f} s, wall {w.sum() / 1000:.2f} s, rule {r.sum() / 1000:.2f} s"
        )


def device() -> None:
    d = torch.cuda.get_device_properties(0)
    print(f"device {d.name}: {d.multi_processor_count} SMs, L2 {d.L2_cache_size >> 20} MB, "
          f"{d.total_memory >> 30} GB; L2F_GRID {os.environ.get('L2F_GRID', 'unset')}, grid "
          f"{gpu.ext().blocks(False)} f32 and {gpu.ext().blocks(True)} f64")  # fmt: skip


def census(c: connectome.Connectome, name: str, probed: np.ndarray) -> None:
    """The inert lanes the plan's row skips, and the graded senders' fan-out, on one graph."""
    p = reflexes.PARAMS
    rules = lif.rules(c, p)
    terminal, rate = lif.terminals(c), lif.spontaneous(c)
    graded = rules["graded"] != 0
    inert = terminal & (rate == 0) & ~graded
    inert[probed] = False
    out = np.diff(c.ptr)
    apl = np.flatnonzero(graded)
    print(
        f"{name}: {c.n} cells, {c.post.size} edges; inert (a zero-rate terminal, unprobed, "
        f"not graded) {inert.sum()} = {100 * inert.mean():.1f}%; graded senders {apl.size} with "
        f"out-degree {out[apl].tolist()}, {out[apl].sum()} pushes per block; forced terminals "
        f"{terminal.sum()}; modulatory senders {int(c.modulatory.sum())}"
    )


def fan_out(c: connectome.Connectome) -> np.ndarray:
    """Events a sender puts in the pool when it fires: its nonzero fast and slow route weights."""
    fast, slow = lif.routed(c)
    return np.bincount(c.pre, (fast != 0) + (slow != 0.0), c.n)


def traffic(c: connectome.Connectome, records: list, ms: float, p: lif.Params) -> None:
    """The launch's event pool traffic, split into the spike-driven share and the graded push."""
    # The graded senders push unconditionally every delay block, so their fan-out is exact; the
    # rest is one event per nonzero route weight of every spike the launch recorded.
    deg = fan_out(c)
    graded = np.flatnonzero(lif.rules(c, p)["graded"] != 0)
    blocks = ms / p.delay
    pushed = float(deg[graded].sum()) * blocks
    spikes = sum(float(deg[s.neuron].sum()) for s in records) / len(records)
    total = spikes + pushed
    print(
        f"event traffic per replicate over {ms / 1000:.0f} s: {total / 1e6:.2f} M, of which the "
        f"graded senders' {pushed / 1e6:.2f} M ({100 * pushed / total:.0f}%) over {blocks:.0f} "
        f"blocks and the spike-driven {spikes / 1e6:.2f} M; "
        f"{sum(s.neuron.size for s in records) / len(records) / 1e3:.0f} k spikes recorded"
    )


def isolated(n: int) -> connectome.Connectome:
    """`n` cells with no edges and no rate: a graph whose phase E has nothing to build."""
    neurons = pd.DataFrame({"bodyId": np.arange(n), "type": "none", "nt": "acetylcholine"})
    return connectome.Connectome(
        np.zeros(n + 1, np.int64), np.empty(0, np.int32), np.empty(0, np.float32), neurons,
        np.full(n, lif.R_X_N / 0.075),
    )  # fmt: skip


def floors(clock: Clock, seeds: int, sizes: tuple[int, ...], ms: float = 25000.0) -> None:
    """The cooperative loop, the two grid syncs and phase I alone, against the circuit's launch."""
    # Neither nsys nor ncu ships with this toolkit install, so the split is differenced from
    # real launches: an isolated cell never enters a ring, so its lane pays phase I alone.
    p = reflexes.PARAMS
    for n in sizes:
        c = isolated(n)
        total = ms + lif.baseline_ms(c, p)
        session.Session(c, p, range(seeds)).run(ms)
        k, blocks = clock.kernel_ms[-1], total / p.delay
        print(
            f"isolated {n} cells, {seeds} replicates, {total / 1000:.1f} s: kernel "
            f"{k / 1000:.3f} s, {1000 * k / blocks:.1f} us per block, "
            f"{1e6 * k / (blocks * n * seeds):.2f} ns per lane-block"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=learning.SEEDS)
    ap.add_argument("--census", action="store_true", help="the inert and graded census alone")
    ap.add_argument("--grid", type=int, help="cap the cooperative grid at this many blocks")
    args = ap.parse_args()
    if args.grid:
        os.environ["L2F_GRID"] = str(args.grid)
    if not gpu.available():
        print("no CUDA device or toolkit: the probe needs the GPU")
        return 1
    device()
    t0 = time.perf_counter()
    c = connectome.load()
    circ = conditioning.circuit(c)
    print(f"load {time.perf_counter() - t0:.0f} s")
    census(c, "whole brain", np.array([], int))
    census(circ.sub, "learning circuit", np.array(conditioning.probe(circ), int))
    if args.census:
        return 0
    clock = Clock()
    clock.wrap()
    p = reflexes.PARAMS
    comp = learning.comps(c, circ)
    cue = learning.cue_cells(circ)
    # one 25 s launch on the circuit with the rule: the intertrial interval's shape
    brain = session.Session(circ.sub, p, range(args.seeds), Rule.new(comp, args.seeds))
    stims = learning.tonic_stimuli(comp, circ.sub.n, 25000.0, [])
    at = clock.mark()
    records = brain.run(25000.0, stims)
    clock.row("circuit, 25 s, one launch", at)
    traffic(circ.sub, records, 25000.0, p)
    # a probed head under tonic drive with the cue, both ways: 1,500 launches of 2 ms with the
    # host rule, then one launch with the kernel's, each its own 3 s from where the session stands
    head = learning.stimuli(cue, circ.dans, learning.RECORD, 1000.0, None, p)
    stims = learning.tonic_stimuli(comp, circ.sub.n, 3000.0, head)
    for on, what in ((False, "1,500 launches of 2 ms"), (True, "one launch, the kernel's rule")):
        parallel.RULE_ON_DEVICE = on
        at = clock.mark()
        brain.run(3000.0, stims, probe=conditioning.probe(circ), launch_ms=learning.FINE_MS)
        clock.row(f"circuit, 3 s probed head, {what}", at)
    parallel.RULE_ON_DEVICE = None
    # the whole brain, one second, eight runs from rest
    jobs = reflexes.trials(c, p, 0)[:1] * 8
    t0 = time.perf_counter()
    parallel.run_many(jobs)
    print(f"whole brain, eight gate trials in one launch: {time.perf_counter() - t0:.2f} s wall")
    floors(clock, args.seeds, (2, circ.sub.n, c.n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
