"""Independent `lif.run` calls spread over worker processes that share the graph arrays."""

from __future__ import annotations

import atexit
import weakref
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import shared_memory
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

import lif

if TYPE_CHECKING:
    from collections.abc import Sequence

    from connectome import Connectome

# Delivery is serial and the integration pass barriers every step, so one run saturates at 6x
# on 14 threads while seven 2-thread runs give 3.3x the throughput. benchmarks.md.
WORKERS, THREADS = 7, 2
MAPPED = 16  # graphs a worker keeps mapped; a mapping holds the parent's block open


class Job(NamedTuple):
    c: Connectome
    p: lif.Params
    duration_ms: float
    stimuli: Sequence[lif.Stimulus]
    seed: int


class Block(NamedTuple):
    name: str
    shape: tuple[int, ...]
    dtype: str


class Graph(NamedTuple):
    """What `lif.run` reads of a Connectome; `blocks` keeps a worker's mappings alive."""

    ptr: np.ndarray
    post: np.ndarray
    weight: np.ndarray
    n: int
    blocks: tuple[shared_memory.SharedMemory, ...] = ()


# Parent: array identity -> its block. A `silenced` graph shares ptr and post with its source,
# a `rewired` one ptr and weight, so each array is copied to shared memory once and unlinked
# when the array dies.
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
    duration, stimuli, seed = run
    return lif.run(_map(blocks, n), p, duration, stimuli=stimuli, seed=seed)


def run_many(jobs: Sequence[Job]) -> list[lif.Spikes]:
    """`lif.run` for every job, in job order, on the worker pool."""
    global _pool  # noqa: PLW0603 - one pool per process, built on first use
    if _pool is None:
        _pool = ProcessPoolExecutor(WORKERS, initializer=lif.set_num_threads, initargs=(THREADS,))
        atexit.register(_pool.shutdown)
    futures = []
    for j in jobs:
        blocks = tuple(map(_block, (j.c.ptr, j.c.post, j.c.weight)))
        run = (j.duration_ms, tuple(j.stimuli), j.seed)
        futures.append(_pool.submit(_run, blocks, j.c.n, j.p, run))
    return [f.result() for f in futures]
