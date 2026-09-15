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
import torch

import conditioning
import connectome
import gpu
import learning
import lif
import parallel
import reflexes
import session
from plasticity import Rule


@dataclass
class Clock:
    """CUDA-event time inside `ext().run` and wall time around it, per launch."""

    kernel_ms: list = field(default_factory=list)
    wall_ms: list = field(default_factory=list)
    rule_ms: list = field(default_factory=list)

    def wrap(self) -> None:
        ext = gpu.ext()
        run = ext.run

        def timed(*args: object) -> None:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            run(*args)
            end.record()
            end.synchronize()
            self.kernel_ms.append(start.elapsed_time(end))

        ext.run = timed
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

    def row(self, what: str, launches: int) -> None:
        k, w = np.array(self.kernel_ms[-launches:]), np.array(self.wall_ms[-launches:])
        r = np.array(self.rule_ms[-launches:]) if self.rule_ms else np.zeros(launches)
        print(
            f"{what}: {launches} launches; per launch median kernel {np.median(k):.3f} ms, "
            f"launch wall {np.median(w):.3f} ms, host outside the kernel "
            f"{np.median(w - k):.3f} ms, rule {np.median(r):.3f} ms; totals kernel {k.sum() / 1000:.2f} s, "
            f"wall {w.sum() / 1000:.2f} s, rule {r.sum() / 1000:.2f} s"
        )


def device() -> None:
    d = torch.cuda.get_device_properties(0)
    print(f"device {d.name}: {d.multi_processor_count} SMs, L2 {d.L2_cache_size >> 20} MB, "
          f"{d.total_memory >> 30} GB; L2F_GRID {os.environ.get('L2F_GRID', 'unset')}")  # fmt: skip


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
    brain.run(25000.0, stims)
    clock.row("circuit, 25 s, one launch", 1)
    # 1,500 launches of 2 ms: a probed head under tonic drive with the cue
    head = learning.stimuli(cue, circ.dans, learning.RECORD, 1000.0, None, p)
    stims = learning.tonic_stimuli(comp, circ.sub.n, 3000.0, head)
    brain.run(3000.0, stims, probe=conditioning.probe(circ), launch_ms=learning.FINE_MS)
    clock.row("circuit, 3 s probed head at 2 ms", 1500)
    # the whole brain, one second, eight runs from rest
    jobs = reflexes.trials(c, p, 0)[:1] * 8
    t0 = time.perf_counter()
    parallel.run_many(jobs)
    print(f"whole brain, eight gate trials in one launch: {time.perf_counter() - t0:.2f} s wall")
    print("profiles: nsys profile --stats=true python gpu_probe.py --census; "
          "ncu --set full --launch-count 1 python -c 'import gpu_probe; ...' on one launch")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
