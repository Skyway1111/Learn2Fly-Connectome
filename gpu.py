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
FIELDS = (
    "r",
    "v_th",
    "am",
    "dt_tau",
    "release",
    "ad",
    "graded",
    "agb",
    "presyn",
    "v_rest",
    "v_reset",
)  # lif.rules order, batch.h Field
# senders per step per run; more is a saturated brain, flagged as overflow
CAP_RING = 4096
# Event pool, 4.3 GB at f32, split evenly over a batch's runs per block of delay steps: 1.2M per
# run at fit.WIDTH 32, where the bitter trial at Shiu's gain 0.8 needs 450k (TRAPS.md).
EV_CAP = 1 << 28
# (step, neuron) records per batch, split evenly over its runs
RECORD_BUDGET = 128_000_000
# records per run at most, 10x a loom trial; lif.SPIKE_CAP is the CPU's
CAP_OUT = (
    lif.SPIKE_CAP
)  # per-run records at most, the CPU kernel's cap; a launch shares RECORD_BUDGET


def available() -> bool:
    return torch.cuda.is_available() and (Path(CUDA) / "bin" / "nvcc.exe").exists()


_ext = None


def ext() -> types.ModuleType:
    """The compiled kernel, built once by nvcc 12.8 and MSVC under torch's extension cache."""
    global _ext  # noqa: PLW0603 - one build per process
    if _ext is None:
        if "VCToolsInstallDir" not in os.environ:  # import the MSVC environment vcvars64 sets
            out = subprocess.run(  # noqa: S603 - our own vcvars path, no user input
                f'cmd /c "call "{VCVARS}" >nul && set"',
                capture_output=True,
                text=True,
                check=True,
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
    """One batch's device state, laid out (neuron, run) with runs sorted by length."""

    v: torch.Tensor  # (n, B) T
    ge: torch.Tensor  # (n, B) T, excitatory conductance
    gi: torch.Tensor  # (n, B) T, inhibitory conductance
    gb: torch.Tensor  # (n, B) T, the slow GABA-B route's conductance
    m: torch.Tensor  # (n, B) T, the modulatory state
    x: torch.Tensor  # (n, B) T, the release resource
    ref: torch.Tensor  # (n, B) int16
    ring: torch.Tensor  # (B, R, CAP_RING) int32
    ring_x: torch.Tensor  # (B, R, CAP_RING) T, the factor each ring event carries
    ring_n: torch.Tensor  # (B, R) int32
    order: np.ndarray  # (B,) caller's job index per state row; rows are sorted by length


_device: dict[int, torch.Tensor] = {}  # array identity -> its device copy, dropped when it dies


def _upload(a: np.ndarray) -> torch.Tensor:
    if id(a) not in _device:
        _device[id(a)] = torch.from_numpy(np.ascontiguousarray(a)).cuda()
        weakref.finalize(a, _device.pop, id(a), None)
    return _device[id(a)]


def _consts(jobs: Sequence[Job], table_col: Sequence[int], *, f64: bool) -> torch.Tensor:
    """The per-run Consts struct, packed exactly as the kernel lays it out."""
    size = ext().consts_bytes(f64)
    fmt = "<7dfiiiiii" if f64 else "<7ffiiiiii"
    rows = []
    for k, j in enumerate(jobs):
        p = j.p
        exc = float(np.float32(p.gain * lif.G_SYN))  # lif.simulate's float32 weight factor
        row = struct.pack(
            fmt, np.exp(-p.dt / p.tau_s), lif.E_E, lif.E_I, np.exp(-p.dt / lif.TAU_MOD),
            p.inh_ratio, lif.E_K, lif.PRE_HALF * p.gain, exc,
            p.steps(p.refractory), p.refractory_input == "accumulate", _steps(j), 0,
            _trial0(j), int(table_col[k]),
        )  # fmt: skip
        rows.append(row.ljust(size, b"\0"))
    return torch.frombuffer(bytearray(b"".join(rows)), dtype=torch.uint8).cuda()


def _steps(j: Job) -> int:
    return j.p.steps(lif.baseline_ms(j.p) + j.duration_ms)


def _trial0(j: Job) -> int:
    return j.p.steps(lif.baseline_ms(j.p))


def _rule_key(p: lif.Params) -> tuple[float, ...]:
    """The Params fields `lif.rules` reads, the leak's gain, inh_ratio and tau_s among them."""
    return (p.v_rest, p.v_th, p.v_reset, p.tau_m, p.release, p.tau_rec, p.dt, p.operating or "",
            p.gain, p.inh_ratio, p.tau_s)  # fmt: skip


def _tables(
    c: Connectome, jobs: Sequence[Job], dtype: torch.dtype
) -> tuple[torch.Tensor, list[int]]:
    """The rule table (n, C, FIELDS), a column per distinct `_rule_key`, and each run's column."""
    by_key = {_rule_key(j.p): j.p for j in jobs}
    keys = sorted(by_key)
    columns = [np.stack(list(lif.rules(c, by_key[key]).values()), 1) for key in keys]
    table = torch.from_numpy(np.stack(columns, 1)).to(dtype).cuda()
    return table, [keys.index(_rule_key(j.p)) for j in jobs]


def _rasters(
    jobs: Sequence[Job], n: int, t_max: int
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Forced-spike CSR per run over t_max steps, and the stimulated mask (n, B)."""
    dt = jobs[0].p.dt
    ptrs, nrns, stim = [], [], np.zeros((n, len(jobs)), bool)
    offset = 0
    terminal = lif.terminals(jobs[0].c)
    for k, j in enumerate(jobs):
        stimuli, total = lif.forced(j.c, j.stimuli, j.duration_ms, lif.baseline_ms(j.p))
        ptr, nrn, stimulated = lif._raster(n, stimuli, j.p.steps(total), dt, j.seed)  # noqa: SLF001 - shared raster
        ptr = np.concatenate((ptr, np.full(t_max + 1 - ptr.size, ptr[-1])))
        ptrs.append(ptr + offset)
        nrns.append(nrn)
        stim[:, k] = stimulated | terminal
        offset += nrn.size
    force_ptr = torch.from_numpy(np.concatenate(ptrs).astype(np.int32)).cuda()
    force_nrn = torch.from_numpy(np.concatenate(nrns).astype(np.int32)).cuda()
    return force_ptr, force_nrn, stim


def new_state(
    n: int, jobs: Sequence[Job], precision: str, rest: torch.Tensor, order: np.ndarray
) -> State:
    """Every cell at its rest over `jobs` (already sorted), `order` mapping state rows to jobs."""
    b = len(jobs)
    dtype = torch.float64 if precision == "f64" else torch.float32
    ring = 2 * jobs[0].p.steps(jobs[0].p.delay) + 1  # a block's reads and its pushes
    zeros = lambda *shape, dt=torch.int32: torch.zeros(shape, dtype=dt, device="cuda")  # noqa: E731 - a local alias
    return State(
        v=rest.to(dtype).contiguous(), ge=zeros(n, b, dt=dtype), gi=zeros(n, b, dt=dtype),
        gb=zeros(n, b, dt=dtype), m=zeros(n, b, dt=dtype),
        x=torch.ones((n, b), dtype=dtype, device="cuda"),
        ref=zeros(n, b, dt=torch.int16), ring=zeros(b, ring, CAP_RING),
        ring_x=zeros(b, ring, CAP_RING, dt=dtype), ring_n=zeros(b, ring), order=order,
    )  # fmt: skip


def _check(c: Connectome, jobs: Sequence[Job]) -> None:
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


def run_many(c: Connectome, jobs: Sequence[Job], *, precision: str = "f32") -> list[lif.Spikes]:
    """Every job in one launch; a run past its spike, ring or event cap comes back censored."""
    _check(c, jobs)
    p0 = jobs[0].p
    n, b = c.n, len(jobs)
    order = np.argsort([-_steps(j) for j in jobs], kind="stable")
    jobs = [jobs[k] for k in order]  # state rows are in sorted order
    dtype = torch.float64 if precision == "f64" else torch.float32
    table, table_col = _tables(c, jobs, dtype)
    rest = table[:, table_col, FIELDS.index("v_rest")]
    state = new_state(n, jobs, precision, rest, order)
    lengths, trial0 = np.array([_steps(j) for j in jobs]), np.array([_trial0(j) for j in jobs])
    t_max, t_out = int(lengths.max()), int((lengths - trial0).max())
    live = np.array([np.flatnonzero(lengths > t).max() + 1 for t in range(t_max)], np.int32)
    consts = _consts(jobs, table_col, f64=precision == "f64")
    force_ptr, force_nrn, stim = _rasters(jobs, n, t_max)
    ref_steps = np.array([j.p.steps(j.p.refractory) for j in jobs], np.int16)
    frozen = torch.from_numpy(np.where(stim, np.int16(0), ref_steps[None, :])).cuda()
    probes = sorted({int(i) for j in jobs for i in j.probe})
    probe_col = np.full(n, -1, np.int32)
    probe_col[probes] = np.arange(len(probes))
    v_out = torch.empty((len(probes), b, t_out), dtype=state.v.dtype, device="cuda")
    cap_out = min(CAP_OUT, RECORD_BUDGET // b)
    i32 = lambda *shape: torch.empty(shape, dtype=torch.int32, device="cuda")  # noqa: E731 - a local alias
    out_step, out_nrn, ev_next, ev_k = (
        i32(b, cap_out),
        i32(b, cap_out),
        i32(EV_CAP),
        i32(EV_CAP),
    )
    out_n, overflow = torch.zeros((2, b), dtype=torch.int32, device="cuda")
    head = torch.zeros(n * b, dtype=torch.int64, device="cuda")
    ev_w = torch.empty(EV_CAP, dtype=torch.float32, device="cuda")
    ev_x = torch.empty(EV_CAP, dtype=state.v.dtype, device="cuda")
    ev_n = torch.zeros((2, b), dtype=torch.int32, device="cuda")
    fast, slow = lif.routed(c)
    ext().run(
        _upload(c.ptr), _upload(c.post), _upload(fast), _upload(slow), consts,
        torch.from_numpy(live).cuda(),
        p0.steps(p0.delay), t_max, t_out, lif.V_GRADED, table, _upload(c.modulatory), state.v,
        state.ge, state.gi, state.gb, state.m, state.x, state.ref, frozen, force_ptr, force_nrn,
        state.ring,
        state.ring_x, state.ring_n, head, ev_next, ev_k, ev_w, ev_x, ev_n,
        torch.from_numpy(probe_col).cuda(), v_out, out_step, out_nrn, out_n, overflow,
    )  # fmt: skip
    torch.cuda.synchronize()
    counts, flags = out_n.cpu().numpy(), overflow.cpu().numpy()
    v_all = v_out.cpu().numpy().astype(np.float64) if probes else None
    out: list[lif.Spikes] = [None] * b  # type: ignore[list-item]
    for k, j in enumerate(jobs):
        m = min(int(counts[k]), cap_out)  # a censored run stopped at its cap; the rest is ours
        steps = out_step[k, :m].cpu().numpy()
        nrn = out_nrn[k, :m].cpu().numpy()
        order = np.lexsort((nrn, steps))  # the kernel records in scatter order
        v = None
        if len(j.probe):
            rows = probe_col[np.asarray(j.probe, np.int32)]
            v = v_all[rows, k, : lengths[k] - trial0[k]]
        out[state.order[k]] = lif.Spikes(
            steps[order] * p0.dt - trial0[k] * p0.dt, nrn[order], n, bool(flags[k]), v
        )
    return out
