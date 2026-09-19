"""CUDA timing rows and deterministic comparisons on the pinned learning-circuit slices."""

# The plan is docs/plans/2026-09-15-gpu-design.md; the numbers go to benchmarks.md.

# ruff: noqa: T201 - the printed tables are the report

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from learn2fly.core import connectome, gpu, lif, parallel, session
from learn2fly.learning import benchmark, conditioning, learning, loop, plasticity, selection
from learn2fly.learning.plasticity import Rule
from learn2fly.mushroom_body import kenyon
from learn2fly.olfaction import operating
from learn2fly.validation import reflexes

# The pinned stream slices the tier-2 hashes run: a test, A's reward, a lure test and a three-cue
# probe after the run-in, at 19A's width; M1 at the level its 2-seed smoke solved.
HASH_SEEDS, HASH_M1_LEVEL = 12, 1.5477
HASH_WORKLOADS = ("m0", "m0 twin", "m1", "m1 twin")
DEVICE = {"auto": None, "on": True, "off": False}  # --device, to parallel.RULE_ON_DEVICE
# Part B's S0 rows: simulated ms per launch after the baseline, the circuit's batch widths
ROW_MS, ROW_WIDTHS = 2000.0, (1, 12, 24, 96)
# the probe-heavy row, 9R's voltage block's 150 KCs a group: median of alternating launches
PROBED, PROBED_MS, PROBED_REPS = 150, 1000.0, 5
HASH_READ_TOL = 0.0  # fixed-point references require exact reads and probe sums


@dataclass
class Clock:
    """CUDA-event time inside `ext().run` and wall time around it, per launch."""

    kernel_ms: list = field(default_factory=list)
    wall_ms: list = field(default_factory=list)
    rule_ms: list = field(default_factory=list)
    context: object = None  # the last context prepared, for `gpu.split`; earlier ones are freed

    def wrap(self) -> None:
        ext = gpu.ext()
        prepare = gpu.prepare

        def prepared(*args: object, **kwargs: object) -> object:
            self.context = prepare(*args, **kwargs)
            return self.context

        gpu.prepare = prepared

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
        ext.rule_replay = timed(ext.rule_replay, add=True)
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
          f"{gpu.ext().blocks(False)} f32 and {gpu.ext().blocks(True)} f64")  # noqa: FBT003 - the extension's flag is positional  # fmt: skip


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


def stream_slice(c: connectome.Connectome, name: str, code: object) -> tuple[dict, pd.DataFrame]:
    """One pinned slice of 19A's stream: the spikes' and the strengths' hashes, the probes' sums."""
    # Hash records and strengths; keep read columns and probe sums numeric to report their gaps.
    spec, level = (plasticity.RULE, benchmark.REST_LEVEL) if name.startswith("m0") else \
        (selection.M1, HASH_M1_LEVEL)  # fmt: skip
    digest, probes, run = hashlib.sha256(), [], session.Session.run

    def hashed(self: session.Session, *args: object, **kwargs: object) -> list:
        out = run(self, *args, **kwargs)
        for s in out:
            digest.update(np.ascontiguousarray(s.t_ms).tobytes())
            digest.update(np.ascontiguousarray(s.neuron).tobytes())
            digest.update(bytes([s.censored]))
            probes.extend(float(np.nansum(x)) for x in (s.v, s.g) if x is not None)
        return out

    session.Session.run = hashed
    try:
        circ = benchmark_circuit(c)
        run_circ = circ._replace(sub=loop.apl_graph(circ.sub, loop.APL_AT))
        comp = learning.comps(c, run_circ)
        named = kenyon.glomeruli(c)
        dans = {k: run_circ.sub.select(list(v)) for k, v in benchmark.OUTCOMES.items()}
        steps = [
            benchmark.Step("test", (benchmark.A,), "A naive"),
            benchmark.Step("pair", (benchmark.A,), "A reward", "reward"),
            benchmark.Step("test", (benchmark.LURE,), "lure after A"),
            benchmark.Step("probe", (benchmark.A, benchmark.LURE, benchmark.B), "probe"),
        ]
        with operating.routes(loop.level_table(level)):
            rule = benchmark.rule_at(comp, HASH_SEEDS, spec, frozen=name.endswith("twin"))
            started = time.perf_counter()
            runner = benchmark.individuals(run_circ, reflexes.PARAMS, rule,
                                           benchmark.cues(run_circ, named, code), HASH_SEEDS, 0,
                                           name)  # fmt: skip
            frame = benchmark.run(runner, steps, code, dans, None)
            wall = time.perf_counter() - started
    finally:
        session.Session.run = run
    final = runner.brain.rule
    strengths = hashlib.sha256(np.ascontiguousarray(final.w).tobytes()
                               + np.ascontiguousarray(final.factors).tobytes())  # fmt: skip
    return {"spikes": digest.hexdigest(), "strengths": strengths.hexdigest(), "probes": probes,
            "wall_s": wall}, frame  # fmt: skip


def rule_cost(c: connectome.Connectome, ms: float = 30000.0) -> None:
    """The rule's wall on 19A's tonic stream from one run-in state, frozen and on each path."""
    with loop.hige_preparation():
        circ = benchmark_circuit(c)
        run_circ = circ._replace(sub=loop.apl_graph(circ.sub, loop.APL_AT))
        comp, p = learning.comps(c, run_circ), reflexes.PARAMS
        code = benchmark.codes(circ.sub, p)
        with operating.routes(loop.level_table(benchmark.REST_LEVEL)):
            frozen = benchmark.rule_at(comp, HASH_SEEDS, plasticity.RULE, frozen=True)
            runner = benchmark.individuals(run_circ, p, frozen,
                                           benchmark.cues(run_circ, kenyon.glomeruli(c), code),
                                           HASH_SEEDS, 0, "rule cost")  # fmt: skip
            background = runner.background(comp, run_circ.sub.n, ms)
            for label, still, on in (("frozen", True, None), ("host", False, False),
                                     ("kernel", False, True), ("bulk", False, None)):  # fmt: skip
                was, parallel.RULE_ON_DEVICE = parallel.RULE_ON_DEVICE, on
                rule = benchmark.rule_at(comp, HASH_SEEDS, plasticity.RULE, frozen=still)
                brain = session.Session(run_circ.sub, p, range(HASH_SEEDS), rule)
                brain.state, brain.t_ms, brain.experiences = (runner.brain.snapshot()[0],
                                                              runner.brain.t_ms, 1)  # fmt: skip
                t0 = time.perf_counter()
                got = brain.run(ms, background)
                wall = time.perf_counter() - t0
                parallel.RULE_ON_DEVICE = was
                per = HASH_SEEDS * ms / 1000
                kc = sum(int((comp.kc_of[r.neuron] >= 0).sum()) for r in got) / per
                dan = sum(int((comp.dan_of[r.neuron] >= 0).sum()) for r in got) / per
                print(
                    f"rule {label:7s} {wall:6.2f} s for {ms / 1000:.0f} s tonic at {HASH_SEEDS} "
                    f"individuals; {kc:.0f} KC and {dan:.0f} DAN spikes per brain-second"
                )


def per_brain(clock: Clock, runs: int, ms: float) -> float:
    """The last launch's kernel ms per brain per simulated second."""
    return clock.kernel_ms[-1] / (runs * ms / 1000.0)


def asleep(brain: session.Session, stims: list) -> float:
    """The share of the session's lanes one delay block leaves exactly where it found them."""
    # The sleep skips a lane at a fixed point of the no-input map, which is exact; the census
    # reads the card's own f32 state before and after one block, every field.
    before = brain.state.copy()
    brain.run(brain.p.delay, stims)
    after = brain.state
    same = torch.ones_like(before.v, dtype=torch.bool)
    for name in ("v", "ge", "gi", "gs", "gb", "x", "x2", "ref"):
        same &= getattr(before, name) == getattr(after, name)
    for name in ("pending_b", "pending_s"):  # both parities
        same &= (getattr(before, name) == getattr(after, name)).all(0)
    return float(same.float().mean())


def _shown(value: object) -> object:
    """A row's value for the log: floats to four figures, a split's phases on one line."""
    if isinstance(value, dict):
        return ", ".join(f"{k} {v}" for k, v in value.items())
    return f"{value:.4g}" if isinstance(value, float) else value


def rows(tag: str) -> int:
    """Part B's S0 rows, kernel time per brain-second and the card's barrier and reduction costs."""
    c, p = connectome.load(), reflexes.PARAMS
    clock = Clock()
    clock.wrap()
    got = {"device": torch.cuda.get_device_name(0),
           "grid": [gpu.ext().blocks(False), gpu.ext().blocks(True)]}  # noqa: FBT003 - the extension's flag is positional  # fmt: skip
    with loop.hige_preparation():
        circ = benchmark_circuit(c)
        run_circ = circ._replace(sub=loop.apl_graph(circ.sub, loop.APL_AT))
        comp = learning.comps(c, run_circ)
        total = ROW_MS + lif.baseline_ms(run_circ.sub, p)
        with operating.routes(loop.level_table(benchmark.REST_LEVEL)):
            for b in ROW_WIDTHS:  # 19A's circuit at its level, tonic, no rule
                stims = learning.tonic_stimuli(comp, run_circ.sub.n, ROW_MS, [])
                session.Session(run_circ.sub, p, range(b)).run(ROW_MS, stims)
                got[f"circuit, B={b}, ms per brain-second"] = per_brain(clock, b, total)
            # probes' overhead in one warm session, launches alternately probed, so the card's
            # clock drift between processes cancels
            stims = learning.tonic_stimuli(comp, run_circ.sub.n, PROBED_MS, [])
            brain = session.Session(run_circ.sub, p, range(12))
            brain.run(PROBED_MS, stims)
            ratios = []
            for _ in range(PROBED_REPS):
                brain.run(PROBED_MS, stims)
                plain = clock.kernel_ms[-1]
                brain.run(PROBED_MS, stims, probe=np.arange(PROBED))
                ratios.append(clock.kernel_ms[-1] / plain)
            got[f"circuit, B=12, {PROBED} probed, overhead %"] = 100 * (np.median(ratios) - 1)
    total = ROW_MS + lif.baseline_ms(c, p)
    sugar = [lif.Stimulus(c.select(reflexes.SUGAR), 100.0, 0.0, ROW_MS)]
    for label, stims in (("rest", []), ("sugar", sugar)):
        for b in (1, 8):
            session.Session(c, p, range(b)).run(ROW_MS, stims)
            got[f"whole brain {label}, B={b}, ms per brain-second"] = per_brain(clock, b, total)
            split = gpu.split(clock.context)  # CTA 0's phases, us per block
            got[f"whole brain {label}, B={b}, split"] = {k: round(v, 2) for k, v in split.items()}
    # the sleep census, one brain in f32: at rest, under sugar, and at rest again after it
    brain = session.Session(c, p, range(1))
    brain.run(ROW_MS)
    got["whole brain rest, lanes at a fixed point"] = asleep(brain, [])
    brain.run(ROW_MS, sugar)
    held = [lif.Stimulus(c.select(reflexes.SUGAR), 100.0, 0.0, p.delay)]
    got["whole brain sugar, lanes at a fixed point"] = asleep(brain, held)
    brain.run(ROW_MS)
    got["whole brain after sugar, lanes at a fixed point"] = asleep(brain, [])
    bench = gpu.build("l2f_bench", ("bench.cu",))
    for blocks, threads in ((84, 1024), (336, 256)):
        for kind in ("grid.sync", "counter"):
            got[f"barrier {blocks}x{threads} {kind}, us"] = bench.barrier_us(
                blocks, threads, 2000, kind == "counter"
            )
    for n, where in ((1 << 20, "over 8 MB"), (1 << 22, "over 32 MB"), (1 << 24, "over 128 MB"),
                     (1 << 26, "over 512 MB"), (1024, "on 1,024 cells")):  # fmt: skip
        for op in ("ADD", "OR"):
            got[f"RED.{op}.64 {where}, per s"] = bench.reduction_rate(n, 64, op == "OR")
    for key, value in got.items():
        shown = _shown(value)
        extra = f", {1000.0 / value:.0f}x real time" if "brain-second" in key else ""
        print(f"{key}: {shown}{extra}")
    Path(f"data/gpu-rows-{tag}.json").write_text(json.dumps(got, indent=1) + "\n")
    return 0


def agree(
    ref: pd.DataFrame, got: pd.DataFrame, tolerance: float = HASH_READ_TOL
) -> tuple[bool, float]:
    """The read rows equal in every column, with an explicit tolerance for historical floats."""
    if list(ref.columns) != list(got.columns) or len(ref) != len(got):
        return False, np.inf
    worst = 0.0
    for column in ref.columns:
        a, b = ref[column].to_numpy(), got[column].to_numpy()
        if a.dtype.kind == "f" and b.dtype.kind == "f":
            gap = np.abs(a - b) / np.maximum(np.abs(a), 1e-12)
            gap = np.where((a == b) | (np.isnan(a) & np.isnan(b)), 0.0, gap)
            worst = max(worst, float(np.max(np.nan_to_num(gap, nan=np.inf), initial=0.0)))
        elif not (pd.Series(a).astype(str) == pd.Series(b).astype(str)).all():
            return False, np.inf
    return worst <= tolerance, worst


def benchmark_circuit(c: connectome.Connectome) -> conditioning.Circuit:
    """19A's circuit: the stream's outputs and reward DANs on the mushroom body."""
    return conditioning.circuit(c, outputs=tuple(benchmark.READOUT),
                                dans=benchmark.OUTCOMES["reward"],
                                sub=kenyon.mushroom_body(c)[0])  # fmt: skip


def hashes(tag: str, against: str | None, tolerance: float = HASH_READ_TOL) -> int:
    """Every pinned stream slice, hashed and timed, written to data/; nonzero on a mismatch."""
    c = connectome.load()
    got, frames = {}, {}
    with loop.hige_preparation():
        code = benchmark.codes(benchmark_circuit(c).sub, reflexes.PARAMS)
        for name in HASH_WORKLOADS:
            got[name], frames[name] = stream_slice(c, name, code)
            frames[name].to_parquet(f"data/gpu-hashes-{tag}-{name.replace(' ', '-')}.parquet")
            print(
                f"{name:8s} spikes {got[name]['spikes'][:16]} strengths "
                f"{got[name]['strengths'][:16]} {got[name]['wall_s']:7.1f} s",
                flush=True,
            )
    Path(f"data/gpu-hashes-{tag}.json").write_text(json.dumps(got, indent=1) + "\n")
    if against is None:
        return 0
    ref = json.loads(Path(f"data/gpu-hashes-{against}.json").read_text())
    held = True
    for k in HASH_WORKLOADS:
        reads, worst = agree(pd.read_parquet(f"data/gpu-hashes-{against}-{k.replace(' ', '-')}"
                                             ".parquet"), frames[k], tolerance)  # fmt: skip
        a, b = np.array(ref[k]["probes"]), np.array(got[k]["probes"])
        probe = float(np.max(np.abs(a - b) / np.maximum(np.abs(a), 1e-12))) \
            if a.shape == b.shape else np.inf  # fmt: skip
        same = (ref[k]["spikes"] == got[k]["spikes"], ref[k]["strengths"] == got[k]["strengths"],
                reads, probe <= tolerance)  # fmt: skip
        held &= all(same)
        print(f"{k:8s} spikes {'identical' if same[0] else 'DIFFER'}, strengths "
              f"{'identical' if same[1] else 'DIFFER'}, reads {'agree' if reads else 'DIFFER'} "
              f"(worst {worst:.2e}), probe sums {probe:.2e}; wall {ref[k]['wall_s']:.1f} s then "
              f"{got[k]['wall_s']:.1f} s against {against}")  # fmt: skip
    return 0 if held else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=learning.SEEDS)
    ap.add_argument("--census", action="store_true", help="the inert and graded census alone")
    ap.add_argument("--grid", type=int, help="cap the cooperative grid at this many blocks")
    ap.add_argument("--hashes", metavar="TAG", help="hash and time the pinned stream slices")
    ap.add_argument("--against", metavar="TAG", help="the reference hashes to compare with")
    ap.add_argument(
        "--read-tol",
        type=float,
        default=HASH_READ_TOL,
        help="relative read tolerance for historical float-sum references only",
    )
    ap.add_argument("--rule-cost", action="store_true", help="the rule's wall on the stream")
    ap.add_argument("--rows", metavar="TAG", help="part B's rows, written to data/")
    ap.add_argument("--device", choices=tuple(DEVICE), default="auto",
                    help="where the slices advance the rule: parallel.RULE_ON_DEVICE")  # fmt: skip
    args = ap.parse_args()
    if not np.isfinite(args.read_tol) or args.read_tol < 0:
        ap.error("--read-tol must be finite and nonnegative")
    parallel.RULE_ON_DEVICE = DEVICE[args.device]
    if args.grid:
        os.environ["L2F_GRID"] = str(args.grid)
    if not gpu.available():
        print("no CUDA device or toolkit: the probe needs the GPU")
        return 1
    if args.hashes:
        return hashes(args.hashes, args.against, args.read_tol)
    if args.rows:
        return rows(args.rows)
    if args.rule_cost:
        rule_cost(connectome.load())
        return 0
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
