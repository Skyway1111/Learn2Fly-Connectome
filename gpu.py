"""N brains, one graph, one CUDA launch: the batched backend behind `parallel.run_many`."""

from __future__ import annotations

import os
import struct
import subprocess
import weakref
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

import lif

if TYPE_CHECKING:
    import types
    from collections.abc import Sequence

    from connectome import Connectome
    from lif import Job, Run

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
    "release2",
    "ad2",
    "ags",
    "x0",
    "x20",
    "ag",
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
                if key.upper() in ("PATH", "INCLUDE", "LIB", "LIBPATH", "VCTOOLSINSTALLDIR"):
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
    gs: torch.Tensor  # (n, B) T, the slow excitatory route's conductance
    gb: torch.Tensor  # (n, B) T, the slow GABA-B route's conductance
    m: torch.Tensor  # (n, B) T, the modulatory state
    pending: torch.Tensor  # (n, B) T, inputs waiting for the delay block's end
    pending_b: torch.Tensor
    pending_s: torch.Tensor
    x: torch.Tensor  # (n, B) T, the release resources
    x2: torch.Tensor  # (n, B) T
    ref: torch.Tensor  # (n, B) int16
    ring: torch.Tensor  # (B, R, CAP_RING) int32
    ring_x: torch.Tensor  # (B, R, CAP_RING) T, the two factors each ring event carries
    ring_x2: torch.Tensor  # (B, R, CAP_RING) T
    ring_n: torch.Tensor  # (B, R) int32
    order: np.ndarray  # (B,) caller's run index per state row; rows are sorted by length
    # kernel steps run so far by every row, the ring's phase and the delay blocks' (`step0`);
    # -1 after a launch a row censored or whose runs differed in length: no launch continues it
    step: int = 0

    def copy(self) -> State:
        return replace(
            self, **{k: t.clone() for k, t in self.__dict__.items() if isinstance(t, torch.Tensor)}
        )


_device: dict[int, torch.Tensor] = {}  # array identity -> its device copy, dropped when it dies


def _upload(a: np.ndarray) -> torch.Tensor:
    if id(a) not in _device:
        _device[id(a)] = torch.from_numpy(np.ascontiguousarray(a)).cuda()
        weakref.finalize(a, _device.pop, id(a), None)
    return _device[id(a)]


_columns: dict[int, np.ndarray] = {}  # plastic edge array identity -> its column per graph edge


def _plastic(
    runs: Sequence[Run], m: int, b: int
) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """`plastic_col` per graph edge and `eff` (P, B): the runs' efficacies, unit where none."""
    # One edge set per batch, its column map built once per array and kept on the device;
    # empty tensors, so null pointers in the kernel, when no run is plastic.
    sets = [r.plastic for r in runs if r.plastic is not None]
    if not sets:
        return torch.empty(0, dtype=torch.int32, device="cuda"), torch.empty(0, device="cuda")
    edges = sets[0][0]
    if any(pair[0] is not edges for pair in sets):
        msg = "every plastic run in a batch shares one edge array"
        raise ValueError(msg)
    if id(edges) not in _columns:
        col = np.full(m, -1, np.int32)
        col[edges] = np.arange(edges.size, dtype=np.int32)
        _columns[id(edges)] = col
        weakref.finalize(edges, _columns.pop, id(edges), None)
    eff = np.ones((edges.size, b), np.float32)
    for k, r in enumerate(runs):
        if r.plastic is not None:
            eff[:, k] = r.plastic[1]
    return _upload(_columns[id(edges)]), torch.from_numpy(eff).cuda()


def _consts(runs: Sequence[Run], table_col: Sequence[int], *, f64: bool) -> torch.Tensor:
    """The per-run Consts struct, packed exactly as the kernel lays it out."""
    size = ext().consts_bytes(f64)
    fmt = "<6dfiiiii" if f64 else "<6ffiiiii"
    rows = []
    for k, r in enumerate(runs):
        p = r.p
        exc = float(np.float32(p.gain * lif.G_SYN))  # lif.launch's float32 weight factor
        row = struct.pack(
            fmt, lif.E_E, lif.E_I, np.exp(-p.dt / lif.TAU_MOD),
            p.inh_ratio, lif.E_K, lif.PRE_HALF * p.gain, exc,
            p.steps(p.refractory), p.refractory_input == "accumulate", r.steps, r.trial0,
            int(table_col[k]),
        )  # fmt: skip
        rows.append(row.ljust(size, b"\0"))
    return torch.frombuffer(bytearray(b"".join(rows)), dtype=torch.uint8).cuda()


def _rule_key(p: lif.Params) -> tuple[float, ...]:
    """The Params fields `lif.rules` reads, the leak's gain, inh_ratio and tau_s among them."""
    return (p.v_rest, p.v_th, p.v_reset, p.tau_m, p.release, p.tau_rec, p.dt, p.operating or "",
            p.gain, p.inh_ratio, p.tau_s)  # fmt: skip


def rule_tables(
    c: Connectome, runs: Sequence[Run], precision: str = "f32"
) -> tuple[torch.Tensor, list[int]]:
    """The rule table (n, C, FIELDS), a column per distinct `_rule_key`, and each run's column."""
    by_key = {_rule_key(r.p): r.p for r in runs}
    keys = sorted(by_key)
    columns = [np.stack(list(lif.rules(c, by_key[key]).values()), 1) for key in keys]
    dtype = torch.float64 if precision == "f64" else torch.float32
    table = torch.from_numpy(np.stack(columns, 1)).to(dtype).cuda()
    return table, [keys.index(_rule_key(r.p)) for r in runs]


def _rasters(
    runs: Sequence[Run], n: int, t_max: int, terminal: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Forced-spike CSR per run over t_max steps, and the terminal mask (n, B)."""
    ptrs, nrns, stim = [], [], np.zeros((n, len(runs)), bool)
    offset = 0
    for k, r in enumerate(runs):
        ptr = np.concatenate((r.force_ptr, np.full(t_max + 1 - r.force_ptr.size, r.force_ptr[-1])))
        ptrs.append(ptr + offset)
        nrns.append(r.force_nrn)
        stim[:, k] = r.stimulated | terminal
        offset += r.force_nrn.size
    force_ptr = torch.from_numpy(np.concatenate(ptrs).astype(np.int32)).cuda()
    force_nrn = torch.from_numpy(np.concatenate(nrns).astype(np.int32)).cuda()
    return force_ptr, force_nrn, stim


def new_state(  # noqa: PLR0913 - the batch's shape, precision, rule columns and row order
    n: int, runs: Sequence[Run], precision: str, table: torch.Tensor, table_col: Sequence[int],
    order: np.ndarray,
) -> State:  # fmt: skip
    """Every cell at its rest with its resources at their steady state, over `runs` (sorted)."""
    b = len(runs)
    dtype = torch.float64 if precision == "f64" else torch.float32
    ring = 2 * runs[0].p.steps(runs[0].p.delay) + 1  # a block's reads and its pushes
    zeros = lambda *shape, dt=torch.int32: torch.zeros(shape, dtype=dt, device="cuda")  # noqa: E731 - a local alias
    column = lambda name: table[:, table_col, FIELDS.index(name)].to(dtype).contiguous()  # noqa: E731 - a local alias
    return State(
        v=column("v_rest"), ge=zeros(n, b, dt=dtype), gi=zeros(n, b, dt=dtype),
        gs=zeros(n, b, dt=dtype), gb=zeros(n, b, dt=dtype), m=zeros(n, b, dt=dtype),
        pending=zeros(n, b, dt=dtype), pending_b=zeros(n, b, dt=dtype),
        pending_s=zeros(n, b, dt=dtype), x=column("x0"), x2=column("x20"),
        ref=zeros(n, b, dt=torch.int16), ring=zeros(b, ring, CAP_RING),
        ring_x=zeros(b, ring, CAP_RING, dt=dtype), ring_x2=zeros(b, ring, CAP_RING, dt=dtype),
        ring_n=zeros(b, ring), order=order,
    )  # fmt: skip


def _check(runs: Sequence[Run]) -> None:
    if not 0 < len(runs) <= MAX_RUNS:
        msg = f"{len(runs)} runs; a batch holds 1-{MAX_RUNS}"
        raise ValueError(msg)
    p0 = runs[0].p
    for r in runs:
        if r.p.dt != p0.dt or r.p.delay != p0.delay:
            msg = "every run in a batch shares dt and delay"
            raise ValueError(msg)
        if r.p.refractory_input not in ("drop", "accumulate"):
            msg = f"refractory_input must be 'drop' or 'accumulate', got {r.p.refractory_input!r}"
            raise ValueError(msg)


def run_many(c: Connectome, jobs: Sequence[Job], *, precision: str = "f32") -> list[lif.Spikes]:
    """Every job in one launch; a run past its spike, ring or event cap comes back censored."""
    if any(j.c is not c for j in jobs):
        msg = "every job in a batch shares the graph"
        raise ValueError(msg)
    runs = [lif.prepare(c, j.p, j.stimuli, j.duration_ms, j.seed, j.probe) for j in jobs]
    return launch(c, runs, precision=precision)[0]


def launch(  # noqa: PLR0915 - one launch, one function
    c: Connectome, runs: Sequence[Run], *, state: State | None = None, precision: str = "f32",
    prepared_rules: tuple[torch.Tensor, list[int]] | None = None,
) -> tuple[list[lif.Spikes], State]:
    """`runs` in one launch from `state` (every cell at rest when None); the state after."""
    _check(runs)
    p0 = runs[0].p
    n, b = c.n, len(runs)
    lengths = np.array([r.steps for r in runs])
    if state is None:
        order = np.argsort(-lengths, kind="stable")
    else:  # a continued state's rows are the caller's runs in its order
        order = np.arange(b)
        if state.step < 0:
            msg = "a state after a censored launch or an uneven batch cannot be continued"
            raise ValueError(msg)
        if state.v.shape[1] != b or (lengths != lengths[0]).any():
            msg = "a state continues only runs of one length, one per state row"
            raise ValueError(msg)
    runs = [runs[k] for k in order]  # state rows are in sorted order
    dtype = torch.float64 if precision == "f64" else torch.float32
    table, table_col = rule_tables(c, runs, precision) if prepared_rules is None else prepared_rules
    if state is None:
        state = new_state(n, runs, precision, table, table_col, order)
    lengths, trial0 = lengths[order], np.array([r.trial0 for r in runs])
    t_max, t_out = int(lengths.max()), int((lengths - trial0).max())
    live = np.searchsorted(-lengths, -np.arange(t_max), side="left").astype(np.int32)
    consts = _consts(runs, table_col, f64=precision == "f64")
    force_ptr, force_nrn, stim = _rasters(runs, n, t_max, lif.terminals(c))
    driven = sorted({int(i) for r in runs if r.drive_idx is not None for i in r.drive_idx})
    drive_col = np.full(n, -1, np.int32)
    drive_col[driven] = np.arange(len(driven))
    drive_g = np.zeros((len(driven), b, t_max))
    for k, r in enumerate(runs):
        if r.drive_idx is not None:
            drive_g[drive_col[r.drive_idx], k, : r.steps] = r.drive_g
    ref_steps = np.array([r.p.steps(r.p.refractory) for r in runs], np.int16)
    frozen = torch.from_numpy(np.where(stim, np.int16(0), ref_steps[None, :])).cuda()
    probes = sorted({int(i) for r in runs for i in r.probe})
    probe_col = np.full(n, -1, np.int32)
    probe_col[probes] = np.arange(len(probes))
    # nan, not empty: a run the kernel stops early never writes the rest of its trace, and
    # an absent sample must read as absent rather than as whatever the allocation held.
    nan = lambda *shape: torch.full(shape, np.nan, dtype=state.v.dtype, device="cuda")  # noqa: E731 - a local alias
    v_out, g_out = nan(len(probes), b, t_out), nan(len(probes), b, 4, t_out)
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
    plastic_col, eff = _plastic(runs, fast.size, b)
    ext().run(
        _upload(c.ptr), _upload(c.post), _upload(fast), _upload(slow), consts,
        torch.from_numpy(live).cuda(),
        p0.steps(p0.delay), t_max, t_out, lif.V_GRADED, state.step, table, _upload(c.modulatory),
        state.v, state.ge, state.gi, state.gs, state.gb, state.m,
        state.pending, state.pending_b, state.pending_s, state.x, state.x2, state.ref,
        frozen, force_ptr, force_nrn, state.ring, state.ring_x, state.ring_x2, state.ring_n, head,
        ev_next, ev_k, ev_w, ev_x, ev_n,
        torch.from_numpy(probe_col).cuda(), v_out, g_out, out_step, out_nrn, out_n, overflow,
        torch.from_numpy(drive_col).cuda(), torch.from_numpy(drive_g).to(dtype).cuda(),
        plastic_col, eff,
    )  # fmt: skip
    torch.cuda.synchronize()
    counts, flags = out_n.cpu().numpy(), overflow.cpu().numpy()
    # one state object for the batch: a censored row or uneven lengths leave it uncontinuable
    state.step = state.step + t_max if (lengths == t_max).all() and not flags.any() else -1
    v_all = v_out.cpu().numpy().astype(np.float64) if probes else None
    g_all = g_out.cpu().numpy().astype(np.float64) if probes else None
    out: list[lif.Spikes] = [None] * b  # type: ignore[list-item]
    for k, r in enumerate(runs):
        m = min(int(counts[k]), cap_out)  # a censored run stopped at its cap; the rest is ours
        steps = out_step[k, :m].cpu().numpy()
        nrn = out_nrn[k, :m].cpu().numpy()
        at = np.lexsort((nrn, steps))  # the kernel records in scatter order
        v = g = None
        if r.probe.size:
            rows = probe_col[r.probe]
            v = v_all[rows, k, : lengths[k] - trial0[k]]
            g = g_all[rows, k, :, : lengths[k] - trial0[k]]
        out[state.order[k]] = lif.Spikes(
            (steps[at] - trial0[k]) * p0.dt, nrn[at], n, bool(flags[k]), v, g
        )
    return out, state
