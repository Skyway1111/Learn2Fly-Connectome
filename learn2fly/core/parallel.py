"""Independent `lif.run` calls spread over worker processes that share the graph arrays."""

from __future__ import annotations

import atexit
import os
import sys
import weakref
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import shared_memory
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from learn2fly.core import gpu, lif
from learn2fly.core.lif import Job

if TYPE_CHECKING:
    from collections.abc import Sequence

    from learn2fly.core.connectome import Connectome


# Bound concurrent raster draws and CPU simulations; larger pools are explicit opt-ins.
WORKERS, THREADS = int(os.environ.get("L2F_WORKERS", "2")), 2
# GPU state precision. f32 is production, 2.9x the throughput of f64 on a consumer GPU; f64 is
# spike-identical to lif.run and what the parity tests set. benchmarks.md.
PRECISION = "f32"
# Who advances the plasticity rule: None lets `session.Session.run` decide, True and False
# force it. The host path is the parity oracle and the only one without a card. benchmarks.md.
RULE_ON_DEVICE = None
MAPPED = 16  # graphs a worker keeps mapped; a mapping holds the parent's block open


class Block(NamedTuple):
    name: str
    shape: tuple[int, ...]
    dtype: str


class Graph(NamedTuple):
    """What `lif.run` reads of a Connectome, routed; `blocks` keeps a worker's mappings alive."""

    ptr: np.ndarray
    post: np.ndarray
    weight: np.ndarray  # the fast route's
    w_slow: np.ndarray
    in_synapses: np.ndarray
    modulatory: np.ndarray
    terminal: np.ndarray  # lif.terminals
    rule_values: np.ndarray  # (neurons, rule fields), resolved in the parent
    n: int
    blocks: tuple[shared_memory.SharedMemory, ...] = ()
    rule_names: tuple[str, ...] = ()


# Parent: array identity -> its block, copied once and unlinked when the array dies, so the
# graphs `silenced` and `rewired` derive share the arrays they keep. architecture.md "Pool".
_blocks: dict[int, Block] = {}
_pool: ProcessPoolExecutor | None = None
_mapped: dict[tuple[Block, ...], Graph] = {}  # worker side


def _unlink(key: int, blk: shared_memory.SharedMemory) -> None:
    _blocks.pop(key, None)
    blk.close()
    blk.unlink()


def _block(a: np.ndarray) -> Block:
    if id(a) not in _blocks:
        blk = shared_memory.SharedMemory(create=True, size=a.nbytes)
        np.ndarray(a.shape, a.dtype, blk.buf)[:] = a
        _blocks[id(a)] = Block(blk.name, a.shape, a.dtype.str)
        weakref.finalize(a, _unlink, id(a), blk)
    return _blocks[id(a)]


def _map(blocks: tuple[Block, ...], n: int) -> Graph:
    if blocks not in _mapped:
        if len(_mapped) >= MAPPED:
            for blk in _mapped.pop(next(iter(_mapped))).blocks:
                blk.close()
        shm = tuple(shared_memory.SharedMemory(name=b.name) for b in blocks)
        arrays = [np.ndarray(b.shape, b.dtype, s.buf) for b, s in zip(blocks, shm, strict=True)]
        _mapped[blocks] = Graph(*arrays, n, shm)
    return _mapped[blocks]


def _run(blocks: tuple[Block, ...], n: int, p: lif.Params, run: tuple) -> lif.Spikes:
    stimuli, total, baseline, seed, probe, names, v_graded = run
    graph = _map(blocks, n)._replace(rule_names=names)
    return lif.simulate(graph, p, stimuli, total, baseline, seed, probe, v_graded=v_graded)


def run_many(jobs: Sequence[Job], batch: int = gpu.MAX_RUNS) -> list[lif.Spikes]:
    """`lif.run` per job in job order, censored past a cap; `batch` is the runs per GPU launch."""
    if gpu.available():
        return _run_gpu(jobs, batch)
    global _pool  # noqa: PLW0603 - one pool per process, built on first use
    if _pool is None:
        _pool = ProcessPoolExecutor(WORKERS, initializer=lif.set_num_threads, initargs=(THREADS,))
        atexit.register(_pool.shutdown)
    futures = []
    tables = {}
    for j in jobs:
        g = j.c
        key = id(g), j.p
        if key not in tables:
            table = lif.rules(g, j.p)
            tables[key] = np.stack(list(table.values()), 1), tuple(table)
        values, names = tables[key]
        arrays = (g.ptr, g.post, *lif.routed(g), g.in_synapses, g.modulatory,
                  lif.terminals(g), values)  # fmt: skip
        blocks = tuple(map(_block, arrays))
        baseline = lif.baseline_ms(j.c, j.p)
        # The parent's graded scale rides along: a worker's own module holds the default.
        run = (*lif.forced(j.c, j.stimuli, j.duration_ms, baseline), baseline, j.seed,
               j.probe, names, lif.V_GRADED)  # fmt: skip
        futures.append(_pool.submit(_run, blocks, j.c.n, j.p, run))
    return [f.result() for f in futures]


def prepare(
    c: Connectome, runs: Sequence[lif.Run], state: object = None, rule: object = None, *,
    bulk: bool = False, record: Sequence[int] | None = None,
) -> object:  # fmt: skip
    """An experience's launch context on the GPU, built once for its launches; None on the CPU."""
    # The table, raster, drive, efficacy and pools land once per experience and a launch slices
    # its window. With a `rule` the kernel advances it, every block or, `bulk`, in one pass over
    # each launch's spike record after it, and the host rule sees no launch's spikes.
    if not gpu.available():
        return None
    resident = None if rule is None else gpu.prepare_rule(rule, len(runs), bulk=bulk)
    return gpu.prepare(c, runs, state=state, precision=PRECISION, rule=resident, record=record)


def on_gpu() -> bool:
    return gpu.available()


def max_runs(c: Connectome) -> int:
    """Runs one launch holds on `c`: the GPU's inbox budget, or every run on the CPU."""
    return gpu.max_runs(c.n) if gpu.available() else sys.maxsize


def release_gpu_cache() -> None:
    """Return idle GPU allocations before host draws compete for Windows job commit."""
    if gpu.available():
        gpu.torch.cuda.empty_cache()


def tile(state: object, branches: int) -> object:
    """`branches` copies of a session's state side by side, branch-major (`Session.fork`)."""
    if state is None:
        return None
    if isinstance(state, gpu.State):
        return gpu.tile(state, branches)
    return [s.copy() for _ in range(branches) for s in state]


def carries_rule(context: object) -> bool:
    """Whether this context's backend advances the rule itself."""
    return context is not None and context.rule is not None


def download_rule(context: object) -> None:
    gpu.download_rule(context.rule)


def efficacy(context: object) -> object:
    """The context's per-edge efficacy as the kernel left it, (edges, runs) float32."""
    return context.eff.cpu().numpy()


def launch(  # noqa: PLR0913 - the graph, the runs, the state and the context's window
    c: Connectome, runs: Sequence[lif.Run], state: object = None, context: object = None,
    window: tuple[int, int] | None = None, eff_updates: Sequence | None = None,
) -> tuple[list, object]:  # fmt: skip
    """`runs` from `state` (rest when None) on the GPU when present, else this process's kernel."""
    # The state is the backend's: `gpu.State` for the batch, or one `lif.State` per run. On the
    # GPU a launch runs `window` steps of its experience's `context`, `eff_updates` first.
    if gpu.available():
        return gpu.launch(c, runs, state=state, precision=PRECISION, context=context,
                          window=window, eff_updates=eff_updates)  # fmt: skip
    pairs = [lif.launch(c, r, s) for r, s in zip(runs, state or [None] * len(runs), strict=True)]
    return [s for s, _ in pairs], [st for _, st in pairs]


def snapshot(state: object) -> object:
    return state.copy() if isinstance(state, gpu.State) else [s.copy() for s in state]


def continuable(state: object) -> bool:
    """Whether a launch may continue `state`: not after one censored (`step` -1, either backend)."""
    if state is None:
        return True
    steps = [state.step] if isinstance(state, gpu.State) else [s.step for s in state]
    return all(step >= 0 for step in steps)


def _run_gpu(jobs: Sequence[Job], batch: int) -> list[lif.Spikes]:
    """One launch per graph and `batch` jobs, results back in job order."""
    out: list[lif.Spikes] = [None] * len(jobs)  # type: ignore[list-item]
    by_graph: dict[int, list[int]] = {}
    for k, j in enumerate(jobs):
        by_graph.setdefault(id(j.c), []).append(k)
    for group in by_graph.values():
        per = min(batch, gpu.max_runs(jobs[group[0]].c.n))  # the inbox's budget per launch
        for start in range(0, len(group), per):
            chunk = group[start : start + per]
            runs = [jobs[k] for k in chunk]
            got = gpu.run_many(runs[0].c, runs, precision=PRECISION)
            for k, g in zip(chunk, got, strict=True):
                out[k] = g
    return out
