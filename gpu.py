"""N brains, one graph, one CUDA launch: the batched backend behind `parallel.run_many`."""

from __future__ import annotations

import os
import struct
import subprocess
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

import lif

if TYPE_CHECKING:
    import types
    from collections.abc import Sequence

    from connectome import Connectome
    from lif import Job

CUDA = "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8"
VCVARS = (
    "C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat"
)
SRC = Path(__file__).with_name("gpu")
MAX_RUNS = 512  # one batch; the state is one object, so a bigger job list is the caller's to chunk
CAP_RING = 4096  # spikers per step per run; more is a saturated brain, flagged as overflow
# Event pool, 4.3 GB at f32, split evenly over a batch's runs per block of delay steps: 1.2M per
# run at fit.WIDTH 32, where the bitter trial at Shiu's gain 0.8 needs 450k (TRAPS.md).
EV_CAP = 1 << 28
RECORD_BUDGET = 128_000_000  # (step, neuron) records per batch, split evenly over its runs
CAP_OUT = 2_000_000  # records per run at most, 10x a loom trial; lif.SPIKE_CAP is the CPU's
OVERFLOW = {1: "spike cap", 2: "ring cap", 4: "event slice"}


def available() -> bool:
    return torch.cuda.is_available() and (Path(CUDA) / "bin" / "nvcc.exe").exists()


_ext = None


def ext() -> types.ModuleType:
    """The compiled kernel, built once by nvcc 12.8 and MSVC under torch's extension cache."""
    global _ext  # noqa: PLW0603 - one build per process
    if _ext is None:
        if "VCToolsInstallDir" not in os.environ:  # import the MSVC environment vcvars64 sets
            out = subprocess.run(  # noqa: S603 - our own vcvars path, no user input
                f'cmd /c "call "{VCVARS}" >nul && set"', capture_output=True, text=True, check=True
            )
            for line in out.stdout.splitlines():
                key, _, value = line.partition("=")
                if key in ("PATH", "INCLUDE", "LIB", "LIBPATH", "VCToolsInstallDir"):
                    os.environ[key] = value
        os.environ["CUDA_HOME"] = CUDA
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
        from torch.utils import cpp_extension  # noqa: PLC0415 - reads CUDA_HOME at import

        _ext = cpp_extension.load(
            "l2f_gpu", [str(SRC / "kernel.cu"), str(SRC / "binding.cpp")], extra_cflags=["/O2"],
            extra_cuda_cflags=["-O3", "-fmad=false", "-std=c++17"], verbose=False,
        )  # fmt: skip
    return _ext


@dataclass
class State:
    """Everything a later `run_many` call needs to continue each run where it stopped."""

    v: torch.Tensor  # (n, B) T
    g: torch.Tensor  # (n, B) T
    x: torch.Tensor  # (n, B) T, the release resource
    ref: torch.Tensor  # (n, B) int16
    ring: torch.Tensor  # (B, R, CAP_RING) int32
    ring_x: torch.Tensor  # (B, R, CAP_RING) T, the factor each ring spike carries
    ring_n: torch.Tensor  # (B, R) int32
    step: np.ndarray  # (B,) steps each run has taken
    order: np.ndarray  # (B,) caller's job index per state row; rows are sorted by first length


_device: dict[int, torch.Tensor] = {}  # array identity -> its device copy, dropped when it dies


def _upload(a: np.ndarray) -> torch.Tensor:
    if id(a) not in _device:
        _device[id(a)] = torch.from_numpy(np.ascontiguousarray(a)).cuda()
        weakref.finalize(a, _device.pop, id(a), None)
    return _device[id(a)]


def _consts(
    jobs: Sequence[Job], step: np.ndarray, scale_col: Sequence[int], *, f64: bool
) -> torch.Tensor:
    """The per-run Consts struct, packed exactly as the kernel lays it out."""
    size = ext().consts_bytes(f64)
    fmt = "<10dfiiiii" if f64 else "<10ffiiiii"
    rows = []
    for k, j in enumerate(jobs):
        p = j.p
        am, ag = np.exp(-p.dt / p.tau_m), np.exp(-p.dt / p.tau_s)
        coupling = p.tau_s / (p.tau_m - p.tau_s) * (am - ag)
        exc = float(np.float32(p.gain * p.w_syn))  # lif.run multiplies float32 weights by this
        row = struct.pack(
            fmt, p.v_rest, p.v_th, p.v_reset, am, ag, coupling, p.inh_ratio,
            np.exp(-p.dt / p.tau_rec), p.release, p.modulatory, exc,
            p.steps(p.refractory), p.refractory_input == "accumulate", p.steps(j.duration_ms),
            int(step[k]), int(scale_col[k]),
        )  # fmt: skip
        rows.append(row.ljust(size, b"\0"))
    return torch.frombuffer(bytearray(b"".join(rows)), dtype=torch.uint8).cuda()


def _scales(
    c: Connectome, jobs: Sequence[Job], dtype: torch.dtype
) -> tuple[torch.Tensor, list[int]]:
    """The postsynaptic scale table, one column per distinct size_power, and each run's column."""
    by_power = {j.p.size_power: j.p for j in jobs}
    powers = sorted(by_power)
    table = np.stack([lif.scale(c, by_power[s]) for s in powers], 1)
    return torch.from_numpy(table).to(dtype).cuda(), [powers.index(j.p.size_power) for j in jobs]


def _rasters(
    jobs: Sequence[Job], n: int, t_max: int
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Forced-spike CSR per run over t_max steps, and the stimulated mask (n, B)."""
    dt = jobs[0].p.dt
    ptrs, nrns, stim = [], [], np.zeros((n, len(jobs)), bool)
    offset = 0
    for k, j in enumerate(jobs):
        steps = j.p.steps(j.duration_ms)
        ptr, nrn, stimulated = lif._raster(n, j.stimuli, steps, dt, j.seed)  # noqa: SLF001 - shared raster
        ptr = np.concatenate((ptr, np.full(t_max + 1 - ptr.size, ptr[-1])))
        ptrs.append(ptr + offset)
        nrns.append(nrn)
        stim[:, k] = stimulated
        offset += nrn.size
    force_ptr = torch.from_numpy(np.concatenate(ptrs).astype(np.int32)).cuda()
    force_nrn = torch.from_numpy(np.concatenate(nrns).astype(np.int32)).cuda()
    return force_ptr, force_nrn, stim


def new_state(n: int, jobs: Sequence[Job], precision: str) -> State:
    b = len(jobs)
    order = np.argsort([-j.p.steps(j.duration_ms) for j in jobs], kind="stable")
    jobs = [jobs[k] for k in order]
    dtype = torch.float64 if precision == "f64" else torch.float32
    rest = torch.tensor([j.p.v_rest for j in jobs], dtype=dtype, device="cuda")
    ring = 2 * jobs[0].p.steps(jobs[0].p.delay) + 1  # a block's reads and its pushes
    zeros = lambda *shape, dt=torch.int32: torch.zeros(shape, dtype=dt, device="cuda")  # noqa: E731 - a local alias
    return State(
        v=rest.expand(n, b).contiguous(), g=zeros(n, b, dt=dtype),
        x=torch.ones((n, b), dtype=dtype, device="cuda"), ref=zeros(n, b, dt=torch.int16),
        ring=zeros(b, ring, CAP_RING), ring_x=zeros(b, ring, CAP_RING, dt=dtype),
        ring_n=zeros(b, ring), step=np.zeros(b, np.int64), order=order,
    )  # fmt: skip


def run_many(
    c: Connectome, jobs: Sequence[Job], state: State | None = None, *, precision: str = "f32"
) -> tuple[list[lif.Spikes | OverflowError], State]:
    """Every job in one launch; an overflowed run's entry is the OverflowError it would raise."""
    if not 0 < len(jobs) <= MAX_RUNS:
        msg = f"{len(jobs)} jobs; a batch holds 1-{MAX_RUNS}"
        raise ValueError(msg)
    p0 = jobs[0].p
    for j in jobs:
        if j.c is not c or j.p.dt != p0.dt or j.p.delay != p0.delay:
            msg = "every job in a batch shares the graph, dt and delay"
            raise ValueError(msg)
        if j.p.refractory_input not in ("drop", "accumulate"):
            msg = f"refractory_input must be 'drop' or 'accumulate', got {j.p.refractory_input!r}"
            raise ValueError(msg)
    n, b = c.n, len(jobs)
    if state is None:
        state = new_state(n, jobs, precision)
    if state.step.size != b:
        msg = f"state holds {state.step.size} runs, got {b} jobs"
        raise ValueError(msg)
    jobs = [jobs[k] for k in state.order]  # state rows are in sorted order
    lengths = np.array([j.p.steps(j.duration_ms) for j in jobs])
    t_max = int(lengths.max())
    live = np.array([np.flatnonzero(lengths > t).max() + 1 for t in range(t_max)], np.int32)
    scale, scale_col = _scales(c, jobs, state.v.dtype)
    consts = _consts(jobs, state.step, scale_col, f64=precision == "f64")
    force_ptr, force_nrn, stim = _rasters(jobs, n, t_max)
    ref_steps = np.array([j.p.steps(j.p.refractory) for j in jobs], np.int16)
    frozen = torch.from_numpy(np.where(stim, np.int16(0), ref_steps[None, :])).cuda()
    cap_out = min(CAP_OUT, RECORD_BUDGET // b)
    i32 = lambda *shape: torch.empty(shape, dtype=torch.int32, device="cuda")  # noqa: E731 - a local alias
    out_step, out_nrn = i32(b, cap_out), i32(b, cap_out)
    out_n = torch.zeros(b, dtype=torch.int32, device="cuda")
    overflow = torch.zeros(b, dtype=torch.int32, device="cuda")
    head = torch.zeros(n * b, dtype=torch.int64, device="cuda")
    ev_next, ev_k = i32(EV_CAP), i32(EV_CAP)
    ev_w = torch.empty(EV_CAP, dtype=torch.float32, device="cuda")
    ev_x = torch.empty(EV_CAP, dtype=state.v.dtype, device="cuda")
    ev_n = torch.zeros((2, b), dtype=torch.int32, device="cuda")
    ext().run(
        _upload(c.ptr), _upload(c.post), _upload(c.weight), consts, torch.from_numpy(live).cuda(),
        p0.steps(p0.delay), t_max, scale, _upload(c.modulatory), state.v, state.g, state.x,
        state.ref, frozen, force_ptr, force_nrn, state.ring, state.ring_x, state.ring_n, head,
        ev_next, ev_k, ev_w, ev_x, ev_n, out_step, out_nrn, out_n, overflow,
    )  # fmt: skip
    torch.cuda.synchronize()
    counts, flags = out_n.cpu().numpy(), overflow.cpu().numpy()
    out: list[lif.Spikes | OverflowError] = [None] * b  # type: ignore[list-item]
    for k, j in enumerate(jobs):
        if flags[k]:
            what = ", ".join(name for bit, name in OVERFLOW.items() if flags[k] & bit)
            out[state.order[k]] = OverflowError(f"run {k}: {counts[k]:,} spikes, over the {what}")
            continue
        m = int(counts[k])
        steps = out_step[k, :m].cpu().numpy()
        nrn = out_nrn[k, :m].cpu().numpy()
        order = np.lexsort((nrn, steps))  # the kernel records in scatter order
        out[state.order[k]] = lif.Spikes(steps[order] * p0.dt, nrn[order], n)
        state.step[k] += j.p.steps(j.duration_ms)
    return out, state
