"""N brains, one graph, one CUDA launch: the batched backend behind `parallel.run_many`."""

# file-length-ok: the build, the batch's packing, the launch and the resident rule are one backend

from __future__ import annotations

import functools
import hashlib
import importlib.util
import os
import shutil
import struct
import subprocess
import sys
import weakref
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from learn2fly.core import inputs, lif

if TYPE_CHECKING:
    import types
    from collections.abc import Sequence

    from learn2fly.core.connectome import Connectome
    from learn2fly.core.lif import Job, Run

_WIN = sys.platform == "win32"
_NVCC = shutil.which("nvcc")
CUDA = (
    os.environ.get("CUDA_HOME")
    or ("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8" if _WIN else (
        str(Path(_NVCC).resolve().parent.parent) if _NVCC else "/usr/local/cuda"
    ))
)
VCVARS = (
    "C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat"
)
SRC = Path(__file__).with_name("cuda")
FLAGS = (["/O2"] if _WIN else ["-O3"], ["-O3", "-fmad=false", "-std=c++17"])  # host, nvcc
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
    "e_i",
    "agi",
    "adapt",
    "gain",
    "r_ax",
    "gpcr",
    "fac",
    "fac_max",
    "ih",
    "noise",
    "graded_v0",
    "gpcr_k",
    "desens",
    "e_k",
    "ca_inc",
    "aca",
    "bk",
    "ca_half",
    "ga",
    "p_rel",
    "q_sigma",
    "e_cost",
    "a_atp",
    "g_katp",
    "g_ado",
)  # lif.rules order, batch.h Field
# senders per step per run; more is a saturated brain, flagged as overflow
CAP_RING = 4096
CAP_LONG = 1024  # long-axon delayed spikes per (run, delay-block slot)
LONG_SLOTS = lif.LONG_SLOTS
# batch.h: a block's steps, a group's state, a record, a pair's cache and a closed epoch
KMAX, GS_FIELDS, EV_FIELDS, PC_FIELDS, EP_FIELDS = 32, 9, 10, 4, 4
KBITS = 18  # batch.h: delay steps a block holds at most; the mask has 3 K + 6 bits
# batch.h's mask bits above the steps: the pending routes, awake, and the static three
M_AWAKE, M_ALWAYS, M_GTARGET, M_FULL, M_RECORD = (1 << b for b in (56, 57, 58, 59, 61))
M_STATIC = M_ALWAYS | M_GTARGET | M_FULL | M_RECORD
M_INPUT = (1 << 56) - 1
HUB_CAP = 1 << 16  # a block's hub spikes the grid-wide queue holds; past it a lane scatters its own  # batch.h: the pending routes, the forced steps and the dense spill's flags
SLOTS = 6  # batch.h: keys a lane's inbox line holds
LINE = {"f32": 4, "f64": 8}  # batch.h's Inbox: a line's words, its sums int32 under f32
INBOX = {"f32": (torch.int32, 4), "f64": (torch.float64, 8)}  # a dense entry's dtype and bytes
# The inbox is 720 B per (cell, run) at delay 18: two parities of a 64 B line, 2 x 18 int64
# dense entries and a mask. `max_runs` bounds each launch by this footprint.
INBOX_BUDGET = 2 << 30  # leave room for graph, state and outputs under the 8 GiB job cap
# batch.h's family and per-cell fields, in lif.rules' names
# batch.h's Clock: what a launch's CTA 0 times, in nanoseconds summed per block
CLOCKS = ("scan", "gather", "lanes", "scatter", "barrier", "rule", "blocks", "prologue", "active")
FAMILY = ("am", "dt_tau", "ag", "agi", "agb", "ags", "ad", "ad2", "e_i", "release", "release2",
          "graded", "presyn", "adapt", "gain", "r_ax", "gpcr", "fac", "fac_max", "ih", "noise",
          "graded_v0", "gpcr_k", "desens", "e_k", "ca_inc", "aca", "bk", "ca_half", "ga",
          "p_rel", "q_sigma", "e_cost", "a_atp", "g_katp", "g_ado")  # fmt: skip
CELL = ("r", "v_th", "v_rest", "v_reset")
# (step, neuron) records per batch, split evenly over its runs
RECORD_BUDGET = 128_000_000
# records per run at most, 10x a loom trial; lif.SPIKE_CAP is the CPU's
CAP_OUT = (
    lif.SPIKE_CAP
)  # per-run records at most, the CPU kernel's cap; a launch shares RECORD_BUDGET


@functools.cache
def available() -> bool:
    """Whether this machine can launch the kernel; asked once per launch, so answered once."""
    nvcc = "nvcc.exe" if _WIN else "nvcc"
    ready = torch.cuda.is_available() and (Path(CUDA) / "bin" / nvcc).exists()
    if ready and "L2F_VRAM_GB" in os.environ:
        free, total = torch.cuda.mem_get_info()
        limit = min(float(os.environ["L2F_VRAM_GB"]) * (1 << 30), free - (2 << 30))
        if limit <= 0:
            raise MemoryError("less than 2 GiB of GPU memory is available")
        torch.cuda.set_per_process_memory_fraction(limit / total)
    return ready


_ext = None


def build(name: str, sources: Sequence[str]) -> types.ModuleType:
    """One extension from `sources` under cuda/, built by nvcc in torch's cache;
    imported directly while its sources' digest matches the build's stamp."""
    os.environ["CUDA_HOME"] = CUDA
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
    from torch.utils import cpp_extension  # noqa: PLC0415 - reads CUDA_HOME at import

    digest = hashlib.blake2b(repr((sources, FLAGS)).encode()
                             + b"".join(p.read_bytes() for p in sorted(SRC.iterdir()) if p.is_file())).hexdigest()
    out = Path(cpp_extension._get_build_directory(name, False))  # noqa: SLF001
    ext_suffix = ".pyd" if _WIN else ".so"
    stamp, lib = out / "sources.digest", out / f"{name}{ext_suffix}"
    if lib.exists() and stamp.exists() and stamp.read_text() == digest:
        spec = importlib.util.spec_from_file_location(name, lib)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    module = _compile(name, sources)
    stamp.write_text(digest)
    return module


def _compile(name: str, sources: Sequence[str]) -> types.ModuleType:
    if _WIN and "VCToolsInstallDir" not in os.environ:  # import the MSVC environment vcvars64 sets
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
    from torch.utils import cpp_extension  # noqa: PLC0415

    return cpp_extension.load(
        name, [str(SRC / f) for f in sources], extra_cflags=FLAGS[0], extra_cuda_cflags=FLAGS[1],
        verbose=False,
    )  # fmt: skip


def ext() -> types.ModuleType:
    """The compiled kernel, built once per process."""
    global _ext  # noqa: PLW0603 - one build per process
    if _ext is None:
        _ext = build("l2f_gpu", ("kernel.cu", "binding.cpp"))
    return _ext


@dataclass
class State:
    """One batch's device state, laid out (neuron, run) with runs sorted by length."""

    # (n, B, 4) T, batch.h's Hot: v, ge (excitatory), gi (inhibitory), then the refractory count
    # and the context's refractory length as two int16 in the last element's bytes
    hot: torch.Tensor
    slow: torch.Tensor  # (n, B, 4) T, batch.h's Slow: gs, gb (the slow routes), x, x2 (resources)
    aux: torch.Tensor  # (n, B, 2) T, batch.h's Aux: intracellular [Ca2+], metabolic energy atp [0, 1]
    # (2, n, B) slow inputs waiting for their delay block's end, by that block's parity; int64
    # in f32
    pending_b: torch.Tensor
    pending_s: torch.Tensor
    # (2, n, B) int64, batch.h's mask by delay-block parity: a block's pending inputs and forced
    # steps, the awake bit its last integration left for the block that integrates next (a lane
    # at a fixed point of the no-input map sleeps until an input or a role wakes it), and the
    # static role and kind bits `prepare` sets per context
    mask: torch.Tensor
    ring: torch.Tensor  # (B, delay, CAP_RING) int32: the senders delivered past a launch's end
    ring_x: torch.Tensor  # (B, delay, CAP_RING) T, the two factors each ring event carries
    ring_x2: torch.Tensor  # (B, delay, CAP_RING) T
    ring_n: torch.Tensor  # (B, delay) int32
    gdrive: torch.Tensor  # (2, G, B) T, each graded sender's drive by delay-block parity
    vgap: torch.Tensor  # (2, Gc, B) T, each coupled cell's voltage at its block's first step (lif.gap)
    long_nrn: torch.Tensor  # (B, LONG_SLOTS, CAP_LONG) int32, or empty when all delay_blk == 1
    long_step: torch.Tensor
    long_x: torch.Tensor
    long_x2: torch.Tensor
    long_n: torch.Tensor  # (B, LONG_SLOTS) int32
    order: np.ndarray  # (B,) caller's run index per state row; rows are sorted by length
    # kernel steps run so far by every row, the ring's phase and the delay blocks' (`step0`);
    # -1 after a launch a row censored or whose runs differed in length: no launch continues it
    step: int = 0

    def copy(self) -> State:
        return replace(
            self, **{k: t.clone() for k, t in self.__dict__.items() if isinstance(t, torch.Tensor)}
        )

    # (n, B) views into the records
    v = property(lambda self: self.hot[..., 0])
    ge = property(lambda self: self.hot[..., 1])
    gi = property(lambda self: self.hot[..., 2])
    ref = property(lambda self: self.hot[..., 3:].view(torch.int16)[..., 0])
    frozen = property(lambda self: self.hot[..., 3:].view(torch.int16)[..., 1])
    gs = property(lambda self: self.slow[..., 0])
    gb = property(lambda self: self.slow[..., 1])
    x = property(lambda self: self.slow[..., 2])
    x2 = property(lambda self: self.slow[..., 3])
    ca = property(lambda self: self.aux[..., 0])
    atp = property(lambda self: self.aux[..., 1])


_device: dict[int, torch.Tensor] = {}  # array identity -> its device copy, dropped when it dies


def _upload(a: np.ndarray) -> torch.Tensor:
    if id(a) not in _device:
        arr = np.ascontiguousarray(a)
        if not arr.flags.writeable:
            arr = arr.copy()
        _device[id(a)] = torch.from_numpy(arr).cuda()
        weakref.finalize(a, _device.pop, id(a), None)
    return _device[id(a)]


# Routed weights and graded configuration -> each graph's two edge partitions.
_graded: dict[tuple, tuple[np.ndarray, ...]] = {}
_pushed: dict[tuple, tuple[np.ndarray, ...]] = {}


def _route_key(c: Connectome) -> tuple:
    return id(lif.routed(c)[0]), tuple(lif.GRADED.items())


def _routes(c: Connectome) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each edge's sender, and its fast and slow weights with a modulatory sender's fast zero."""
    # A modulatory sender's fast events fed `m`, which nothing reads (lif.TAU_MOD); its slow
    # route, when a graph gives it one, is metabotropic like any other.
    fast, slow = lif.routed(c)
    pre = np.repeat(np.arange(c.n), np.diff(c.ptr))
    return pre, np.where(c.modulatory[pre], np.float32(0.0), fast), slow


def pushed(c: Connectome) -> tuple[np.ndarray, ...]:
    """Phase E's CSR: every edge a spike pushes, one with a nonzero weight from a spiking sender."""
    # Returns ptr, post, the fast and slow weights, and each edge's graph index. A graded cell
    # never spikes, and 84.5% of the circuit's edges are zero on both routes.
    key = _route_key(c)
    if key not in _pushed:
        pre, fast, slow = _routes(c)
        graded = lif.by_family(c, lif.GRADED, 0.0) != 0
        edge = np.flatnonzero(((fast != 0) | (slow != 0)) & ~graded[pre])
        ptr = np.concatenate(([0], np.cumsum(np.bincount(pre[edge], minlength=c.n))))
        _pushed[key] = (ptr.astype(np.int64), c.post[edge].astype(np.int32), fast[edge],
                        slow[edge], edge)  # fmt: skip
        weakref.finalize(lif.routed(c)[0], _pushed.pop, key, None)
    return _pushed[key]


def graded_gather(c: Connectome) -> tuple[np.ndarray, ...]:
    """The graded senders' row per neuron, and each target's graded in-edges as a CSR."""
    # A graded cell drives every target once a block, 94% of the pool's traffic on the circuit.
    # `lif.by_family` is `lif.rules`' own call, so the kernel's flag and `col` name one set.
    # Returns rows, col, ptr, the sender's row, the fast and slow weights inline, and the graph
    # edge.
    key = _route_key(c)
    if key not in _graded:
        rows = np.flatnonzero(lif.by_family(c, lif.GRADED, 0.0))
        col = np.full(c.n, -1, np.int32)
        col[rows] = np.arange(rows.size, dtype=np.int32)
        spans = [np.arange(c.ptr[i], c.ptr[i + 1]) for i in rows]
        edge = np.concatenate(spans) if spans else np.zeros(0, np.int64)
        src = np.repeat(rows, np.diff(c.ptr)[rows])
        at = np.argsort(c.post[edge], kind="stable")  # the CSR is over the targets
        ptr = np.searchsorted(c.post[edge[at]], np.arange(c.n + 1)).astype(np.int32)
        _, fast, slow = _routes(c)
        edge = edge[at]
        _graded[key] = (rows.astype(np.int32), col, ptr, col[src[at]], fast[edge], slow[edge],
                        edge)  # fmt: skip
        weakref.finalize(lif.routed(c)[0], _graded.pop, key, None)
    return _graded[key]


_slow: dict[tuple, np.ndarray] = {}


def slow_targets(c: Connectome) -> np.ndarray:
    """Bool per neuron: an edge with a nonzero slow weight, pushed or graded, lands on it."""
    # A slow route feeds gs or gb, so its target is a FULL lane whatever its own family says.
    key = _route_key(c)
    if key not in _slow:
        _, post, _, slow, _ = pushed(c)
        _, _, ptr, _, _, gslow, _ = graded_gather(c)
        hit = np.zeros(c.n, bool)
        hit[post[slow != 0]] = True
        hit[np.repeat(np.arange(c.n), np.diff(ptr))[gslow != 0]] = True
        _slow[key] = hit
        weakref.finalize(lif.routed(c)[0], _slow.pop, key, None)
    return _slow[key]


def families(table: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The kernel's split of the rule table: cell (n, C, 4), fam_id (n, C), fam (F, 13), full (F)."""
    # The family fields come from per-family tables, so a graph has 8 to 11 distinct rows; a
    # row with any release, presynaptic or graded term makes its lanes FULL (batch.h).
    n, c_, _ = table.shape
    cell = table[:, :, [FIELDS.index(f) for f in CELL]].contiguous()
    rows = table[:, :, [FIELDS.index(f) for f in FAMILY]].reshape(n * c_, len(FAMILY))
    fam, inv = torch.unique(rows, dim=0, return_inverse=True)
    if fam.shape[0] > 255:  # noqa: PLR2004 - a u8 family id
        msg = f"{fam.shape[0]} rule families; the kernel's family id is a byte"
        raise ValueError(msg)
    full = (fam[:, [FAMILY.index(f) for f in (
        "release", "release2", "graded", "presyn", "adapt", "r_ax", "gpcr", "fac", "ih", "noise",
        "desens", "ca_inc", "bk", "ga", "q_sigma", "e_cost", "g_katp", "g_ado",
    )]] != 0).any(1)
    full |= fam[:, FAMILY.index("gain")] != 1  # a PLAIN lane's events carry x = 1, no efficacy
    full |= fam[:, FAMILY.index("p_rel")] != 1  # stochastic release failures need FULL lanes
    return cell, inv.to(torch.uint8).reshape(n, c_), fam.contiguous(), full


# Plastic edges and routing configuration -> columns per pushed and graded edge.
_columns: dict[tuple, tuple[np.ndarray, ...]] = {}


def _plastic(
    c: Connectome, runs: Sequence[Run], b: int
) -> tuple[torch.Tensor, ...]:  # fmt: skip
    """The plastic column per pushed and per graded edge, `eff` (P, B), and each row's pushed edge."""
    # One edge set per batch, its column maps built once and kept on the device; empty
    # tensors, so null pointers in the kernel, when no run is plastic.
    sets = [r.plastic for r in runs if r.plastic is not None]
    if not sets:
        empty = torch.empty(0, dtype=torch.int32, device="cuda")
        return empty, empty, torch.empty(0, device="cuda"), empty
    edges = sets[0][0]
    if any(pair[0] is not edges for pair in sets):
        msg = "every plastic run in a batch shares one edge array"
        raise ValueError(msg)
    key = (id(edges), _route_key(c))
    if key not in _columns:
        col = np.full(c.post.size, -1, np.int32)
        col[edges] = np.arange(edges.size, dtype=np.int32)
        push_col = col[pushed(c)[4]]
        of_eff = np.full(edges.size, -1, np.int32)
        of_eff[push_col[push_col >= 0]] = np.flatnonzero(push_col >= 0)
        _columns[key] = (push_col, col[graded_gather(c)[6]], of_eff)
        weakref.finalize(edges, _columns.pop, key, None)
        weakref.finalize(lif.routed(c)[0], _columns.pop, key, None)
    eff = np.ones((edges.size, b), np.float32)
    for k, r in enumerate(runs):
        if r.plastic is not None:
            eff[:, k] = r.plastic[1]
    push_col, grad_col, of_eff = _columns[key]
    return _upload(push_col), _upload(grad_col), torch.from_numpy(eff).cuda(), _upload(of_eff)


def _consts(  # noqa: PLR0913 - the runs, their columns, the precision and the window's steps
    params: Sequence[lif.Params], table_col: Sequence[int], seeds: Sequence[int], *, f64: bool,
    steps: np.ndarray, trial0: np.ndarray,
) -> torch.Tensor:  # fmt: skip
    """The per-run Consts struct, packed exactly as the kernel lays it out, for one launch."""
    size = ext().consts_bytes(f64)
    fmt = "<4dfiiiiii" if f64 else "<4ffiiiiii"
    rows = []
    for k, p in enumerate(params):
        exc = float(np.float32(p.gain * lif.G_SYN))  # lif.launch's float32 weight factor
        row = struct.pack(
            fmt, lif.E_E, p.inh_ratio, lif.E_K, lif.PRE_HALF * p.gain, exc,
            p.steps(p.refractory), p.refractory_input == "accumulate", int(steps[k]),
            int(trial0[k]), int(table_col[k]), int(seeds[k]) & 0x7FFFFFFF,
        )  # fmt: skip
        rows.append(row.ljust(size, b"\0"))
    return torch.frombuffer(bytearray(b"".join(rows)), dtype=torch.uint8).cuda()


def _rule_key(p: lif.Params) -> tuple[float, ...]:
    """The Params fields `lif.rules` reads, the leak's gain, inh_ratio and tau_s among them."""
    return (p.v_rest, p.v_th, p.v_reset, p.tau_m, p.release, p.tau_rec, p.dt, p.operating or "",
            p.gain, p.inh_ratio, p.tau_s,
            lif.TEMPERATURE_C if p.temperature_c is None else float(p.temperature_c),
            p.dk_mv, p.dcl_mv, p.attention)  # fmt: skip


def rule_tables(
    c: Connectome, runs: Sequence[Run], precision: str = "f32"
) -> tuple[torch.Tensor, list[int]]:
    """The rule table (n, C, FIELDS), a column per distinct `_rule_key`, and each run's column."""
    by_key = {_rule_key(r.p): r.p for r in runs}
    keys = sorted(by_key)
    # A graph carrying its own fixed table may memoize the upload (`rule_memo`); every other
    # graph resolves its rules again per experience, which a rule change between them needs.
    memo = getattr(c, "rule_memo", None)
    if memo is None or (precision, tuple(keys)) not in memo:
        columns = [np.stack(list(lif.rules(c, by_key[key]).values()), 1) for key in keys]
        dtype = torch.float64 if precision == "f64" else torch.float32
        table = torch.from_numpy(np.stack(columns, 1)).to(dtype).cuda()
        if memo is None:
            return table, [keys.index(_rule_key(r.p)) for r in runs]
        memo[precision, tuple(keys)] = table
    return memo[precision, tuple(keys)], [keys.index(_rule_key(r.p)) for r in runs]


def _rasters(
    runs: Sequence[Run], n: int, t_max: int, terminal: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Forced-spike CSR per run over t_max steps, and the terminal mask (n, B)."""
    # The offsets are global into one concatenated `force_nrn`, so a window of the (B,
    # t_max + 1) table is the window's own CSR once made contiguous.
    total = sum(r.force_nrn.size for r in runs)
    if total > np.iinfo(np.int32).max:
        msg = "forced-spike batch exceeds the device's int32 CSR offsets"
        raise ValueError(msg)
    force_ptr = torch.empty((len(runs), t_max + 1), dtype=torch.int32, device="cuda")
    force_nrn = torch.empty(total, dtype=torch.int32, device="cuda")
    stim = np.zeros((n, len(runs)), bool)
    offset = 0
    for k, r in enumerate(runs):
        force_ptr[k, :r.force_ptr.size] = torch.from_numpy(r.force_ptr).cuda().to(torch.int32) + offset
        force_ptr[k, r.force_ptr.size:].fill_(offset + r.force_nrn.size)
        force_nrn[offset:offset + r.force_nrn.size] = torch.from_numpy(r.force_nrn).cuda()
        stim[:, k] = r.stimulated | terminal
        offset += r.force_nrn.size
    return force_ptr, force_nrn, stim


def new_state(  # noqa: PLR0913 - the batch's shape, precision, rule columns and row order
    n: int, runs: Sequence[Run], precision: str, table: torch.Tensor, table_col: Sequence[int],
    order: np.ndarray, graded: int = 0, coupled: np.ndarray | None = None, *, has_long: bool = False,
) -> State:  # fmt: skip
    """Every cell at its rest with its resources at their steady state, over `runs` (sorted)."""
    b = len(runs)
    dtype = torch.float64 if precision == "f64" else torch.float32
    summed = torch.float64 if precision == "f64" else torch.int64  # batch.h's Sum
    ring = runs[0].p.steps(runs[0].p.delay)  # the spikes delivered past a launch's end
    zeros = lambda *shape, dt=torch.int32: torch.zeros(shape, dtype=dt, device="cuda")  # noqa: E731 - a local alias
    column = lambda name: table[:, table_col, FIELDS.index(name)].to(dtype).contiguous()  # noqa: E731 - a local alias
    hot, slow, aux = zeros(n, b, 4, dt=dtype), zeros(n, b, 4, dt=dtype), zeros(n, b, 2, dt=dtype)
    hot[..., 0] = column("v_rest")
    slow[..., 2], slow[..., 3] = column("x0"), column("x20")
    aux[..., 1] = 1.0
    lshape = (b, LONG_SLOTS, CAP_LONG) if has_long else (0,)
    # every lane starts awake: a resource below its steady level moves, and the first block
    # sorts the rest to sleep
    return State(
        hot=hot, slow=slow, aux=aux, pending_b=zeros(2, n, b, dt=summed), pending_s=zeros(2, n, b, dt=summed),
        mask=torch.full((2, n, b), M_AWAKE, dtype=torch.int64, device="cuda"),
        ring=zeros(b, ring, CAP_RING),
        ring_x=zeros(b, ring, CAP_RING, dt=dtype), ring_x2=zeros(b, ring, CAP_RING, dt=dtype),
        ring_n=zeros(b, ring), gdrive=zeros(2, graded, b, dt=dtype),
        vgap=hot[np.zeros(0, np.int64) if coupled is None else coupled, :, 0][None].repeat(2, 1, 1).contiguous(),
        long_nrn=zeros(*lshape), long_step=zeros(*lshape),
        long_x=zeros(*lshape, dt=dtype), long_x2=zeros(*lshape, dt=dtype),
        long_n=zeros(b, LONG_SLOTS) if has_long else zeros(0),
        order=order,
    )  # fmt: skip


def tile(state: State, branches: int) -> State:
    """`branches` copies of a batch's state side by side, branch-major, for `Session.fork`."""
    # Every copy starts where this one stands, so a forked session's branches share a history
    # and diverge only under their own stimuli.
    wide = ("hot", "slow", "aux")
    rep = lambda name, axis: torch.cat([getattr(state, name)] * branches, dim=axis)  # noqa: E731 - a local alias
    long_rep = lambda name: rep(name, 0) if getattr(state, name).numel() else getattr(state, name)  # noqa: E731
    return replace(
        state, **{k: rep(k, 1) for k in wide},
        **{k: rep(k, 2) for k in ("pending_b", "pending_s", "gdrive", "vgap", "mask")},
        **{k: rep(k, 0) for k in ("ring", "ring_x", "ring_x2", "ring_n")},
        **{k: long_rep(k) for k in ("long_nrn", "long_step", "long_x", "long_x2", "long_n")},
        order=np.arange(branches * state.hot.shape[1]),
    )  # fmt: skip


def max_runs(n: int, delay_steps: int = 18, precision: str = "f32") -> int:
    """Runs a launch on `n` cells may hold: MAX_RUNS, or fewer where the inbox would pass its budget."""
    per = 2 * (2 * delay_steps * INBOX[precision][1] + 8 * LINE[precision]) + 16  # both parities, the mask
    return int(min(MAX_RUNS, INBOX_BUDGET // (n * per)))


def _check(c: Connectome, runs: Sequence[Run], precision: str) -> None:
    p0 = runs[0].p if runs else None
    if not 0 < len(runs) <= max_runs(c.n, p0.steps(p0.delay) if p0 else 18, precision):
        msg = f"{len(runs)} runs; a batch on {c.n} cells holds 1-{max_runs(c.n, 18, precision)}"
        raise ValueError(msg)
    if p0.steps(p0.delay) > KBITS:
        msg = f"delay {p0.delay} ms is {p0.steps(p0.delay)} steps; the inbox holds {KBITS}"
        raise ValueError(msg)
    if lif.E_E != 0:  # a PLAIN lane drops the (ge + gs) e_e term, which is exact only at 0
        msg = "the kernel takes lif.E_E at 0"
        raise ValueError(msg)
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
    runs = [lif.spec(c, j.p, j.stimuli, j.duration_ms, j.seed, j.probe) for j in jobs]
    context = prepare(c, runs, precision=precision)
    runs.clear()
    return launch(c, (), precision=precision, context=context, window=(0, context.t_max))[0]


@dataclass
class RuleState:
    """One `plasticity.Rule` resident on the card while a session's launches advance it."""

    # The kernel owns the rule for an experience: uploaded once, advanced and composed where it
    # sits every block, or in one bulk pass over each launch's spike record when `bulk`, and
    # written back by `download_rule`. The host rule sees no launch's spikes.
    view: object  # plasticity.DeviceView, kept so the download lands in the same arrays
    tensors: list  # binding.cpp's RuleArg order
    live: torch.Tensor
    dan_any: torch.Tensor  # the runs' dose steps by block parity, cleared at a launch's start
    member_steps: torch.Tensor  # each group's member KC spikes by block parity, cleared likewise
    bulk: bool = False  # the network runs each launch frozen and the rule replays it after
    # each DAN row's entries in the groups' dose lists, a CSR over the DAN rows, for `_replay`
    dan_groups: tuple[np.ndarray, np.ndarray] | None = None
    # An event's session time is t_ms + (step - trial0) * dt from its integer step, the one
    # product and sum the host's record makes, so the two paths stamp the same double.
    t_ms: float = 0.0  # session time at the trial's first step
    trial0: int = 0  # that step, from the experience's step 0
    sweep_ms: float = 0.0  # a block crossing this grid advances every pair, as the host does
    camp_on: bool = True
    ip3_on: bool = True


def prepare_rule(view: object, b: int, *, bulk: bool = False) -> RuleState:
    """Upload a rule's state and its maps; the launches advance them where they sit."""
    from learn2fly.learning import (
        plasticity,  # noqa: PLC0415 - the state's names, and gpu is imported by plasticity's peers
    )

    state = [torch.from_numpy(view.state[name]).cuda()
             for name in (*plasticity.DEVICE_STATE, *plasticity.M2_STATE)]  # fmt: skip
    live = torch.from_numpy(view.live.astype(np.int32)).cuda()  # the runs the rule writes
    fired = torch.zeros((view.rows, b), dtype=torch.int32, device="cuda")
    dan_any = torch.zeros((2, b), dtype=torch.int32, device="cuda")
    maps = [fired, dan_any, _upload(view.rule_row), _upload(view.dose_ptr), _upload(view.dose_dan),
            _upload(view.dose_col), _upload(view.dose_amt), _upload(view.edge_ptr),
            _upload(view.edge_of), _upload(view.share)]  # fmt: skip
    tables = [torch.from_numpy(np.ascontiguousarray(x)).cuda()
              for x in (np.append(view.consts, view.normalizer), view.collocation,
                        view.first, *view.groups)]  # fmt: skip
    ngroups = view.groups[4].size
    member_steps = torch.zeros((2, b, ngroups), dtype=torch.int32, device="cuda")
    start = torch.from_numpy(group_state(view, ngroups)).cuda()
    cache = torch.zeros((*view.state["ts"].shape, PC_FIELDS) if ngroups else (0,),
                        dtype=torch.float64, device="cuda")
    if ngroups:  # a pair at its group's latest stamp holds its epoch, 0; the rest advance alone
        stale = start[:, tables[3].long(), 3] != state[plasticity.DEVICE_STATE.index("ts")]
        cache[..., 0].masked_fill_(stale, -1.)
    groups = [start,
              torch.zeros((b, ngroups, KMAX + 1, EV_FIELDS), dtype=torch.float64, device="cuda"),
              torch.zeros((b, ngroups), dtype=torch.int64, device="cuda"),
              torch.zeros((b, ngroups), dtype=torch.int32, device="cuda"), member_steps,
              cache,
              torch.empty(0, device="cuda"), torch.empty(0, device="cuda")]  # fmt: skip
    dan_groups = None
    if bulk:  # each DAN row's (group, position) entries, so a DAN spike finds its groups
        q = np.argsort(view.groups[2], kind="stable")
        ptr = np.searchsorted(view.groups[2][q], np.arange(view.rows + 1))
        dan_groups = (ptr.astype(np.int64), q.astype(np.int64))
    return RuleState(view, [*state, live, *maps, *tables, *groups], live, dan_any, member_steps, bulk,
                     dan_groups, sweep_ms=plasticity.SWEEP_MS, camp_on=view.camp_on,
                     ip3_on=view.ip3_on)  # fmt: skip


def group_state(view: object, ngroups: int) -> np.ndarray:
    """(B, G, GS_FIELDS) each group's latest-stamped member pair's D, G, IP3 and stamp, anchored."""
    # The host may have left a group's pairs at different stamps; the others take their own
    # advance at the group's next event, where the kernel finds them off its stamp.
    ts = view.state["ts"]
    out = np.zeros((ts.shape[0], ngroups, GS_FIELDS))
    flat = view.groups[0].ravel()
    for g in range(ngroups):
        members = np.flatnonzero(flat == g)
        pick = members[np.argmax(ts.reshape(ts.shape[0], -1)[:, members], axis=1)]
        for f, name in enumerate(("dop", "g", "ip3", "ts")):
            out[:, g, f] = view.state[name].reshape(ts.shape[0], -1)[np.arange(ts.shape[0]), pick]
    out[..., 4] = out[..., 3]  # the anchor at the stamp, epoch 0, its integrals zero
    return out


def _replay(ctx: Context, window: tuple[int, int], kept: np.ndarray) -> None:
    """Replay independent individuals in turn, bounding repeated event lists to one run."""
    rs, b = ctx.rule, len(ctx.params)
    sweeps = int((window[1] - window[0]) * ctx.params[0].dt / rs.sweep_ms) + 2 if rs.sweep_ms > 0 else 1
    ngroups = rs.view.groups[4].size
    rs.tensors[-2:] = [torch.zeros((b, ngroups, sweeps, EP_FIELDS), dtype=torch.float64, device="cuda"),
                       torch.zeros(b * ngroups, dtype=torch.float64, device="cuda")]  # fmt: skip
    live = rs.live.clone()
    try:
        rs.live.zero_()
        for k in np.flatnonzero(rs.view.live):
            rs.live[k] = 1
            _replay_run(ctx, window, kept, k)
            rs.live[k] = 0
    finally:
        rs.live.copy_(live)


def _replay_run(ctx: Context, window: tuple[int, int], kept: np.ndarray, k: int) -> None:
    """The bulk pass: the launch's rule events as lists per (run, group) and (run, KC row)."""
    # A KC spike is a member event of each of its groups, a DAN spike a dose on each group its
    # doses belong to, in ascending position so the kernel adds amounts in the walk's order.
    # The events sort by (run, group, step); a dose list per event and the dosed subset per
    # (run, group) are CSRs over them. Then the group and row kernels, and `finish` composes.
    rs, b, (a, b_end) = ctx.rule, len(ctx.params), window
    view, p0 = rs.view, ctx.params[0]
    group_of, gdose_ptr, _, gdose_amt, group_col = view.groups
    n_rows, ngroups, ncomp, steps = group_of.shape[0], group_col.size, group_of.shape[1], b_end - a
    if not kept[k]:
        run, step, nrn = (np.empty(0, np.int64),) * 3
    else:
        rec = ctx.out_rec[:, k, : kept[k]].cpu().numpy()
        run = np.full(kept[k], k, np.int64)
        step = rec[0].astype(np.int64)
        nrn = rec[1]
    row = view.rule_row[nrn]
    keep = (row >= 0) & view.live[run]  # a frozen twin's runs replay nothing
    run, step, row = run[keep], step[keep], row[keep]
    kc = row < n_rows
    key = run[kc] * n_rows + row[kc]
    own_ptr = np.r_[0, np.cumsum(np.bincount(key, minlength=b * n_rows))]
    own_step = step[kc][np.lexsort((step[kc], key))]
    member = group_of[row[kc]].ravel()
    m_key = (np.repeat(run[kc], ncomp) * ngroups + member) * steps + np.repeat(step[kc], ncomp)
    dg_ptr, dg_q = rs.dan_groups
    d = row[~kc]
    count = dg_ptr[d + 1] - dg_ptr[d]
    q = dg_q[np.repeat(dg_ptr[d], count) + (np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count))]
    g_of_q = np.repeat(np.arange(ngroups), np.diff(gdose_ptr))
    d_key = (np.repeat(run[~kc], count) * ngroups + g_of_q[q]) * steps + np.repeat(step[~kc], count)
    order = np.lexsort((q, d_key))
    d_key, amt = d_key[order], gdose_amt[q[order]]
    ev_key = np.unique(np.concatenate((m_key[member >= 0], d_key)))
    bg = ev_key // steps
    gev_ptr = np.r_[0, np.cumsum(np.bincount(bg, minlength=b * ngroups))]
    gev_dose_ptr = np.r_[0, np.cumsum(np.bincount(np.searchsorted(ev_key, d_key), minlength=ev_key.size))]
    dosed = np.flatnonzero(np.diff(gev_dose_ptr) > 0)
    gdose_ev_ptr = np.r_[0, np.cumsum(np.bincount(bg[dosed], minlength=b * ngroups))]
    dev = lambda x, dt: torch.from_numpy(np.ascontiguousarray(x, dt)).cuda()  # noqa: E731 - a local alias
    lists = [dev(gev_ptr, np.int64), dev(ev_key % steps, np.int32), dev(gev_dose_ptr, np.int64),
             dev(amt, np.float64), dev(gdose_ev_ptr, np.int64), dev(dosed, np.int32),
             dev(own_ptr, np.int64), dev(own_step, np.int32),
             torch.empty(ev_key.size * EV_FIELDS, dtype=torch.float64, device="cuda")]  # fmt: skip
    ext().rule_replay(rs.tensors, lists, b, rs.t_ms, rs.trial0 - a, p0.dt, rs.sweep_ms,
                      1 if rs.camp_on else 0, 1 if rs.ip3_on else 0)  # fmt: skip


def download_rule(rs: RuleState) -> None:
    """The advanced state back into the host arrays, in place, after the launches."""
    from learn2fly.learning import plasticity  # noqa: PLC0415 - as above

    names = (*plasticity.DEVICE_STATE, *plasticity.M2_STATE)
    for name, tensor in zip(names, rs.tensors[: len(names)], strict=True):
        if tensor.numel():  # the timing rule carries no M2 state
            rs.view.state[name][...] = tensor.cpu().numpy()


@dataclass
class Context:
    """One experience's launch context: what its launches share, resident on the device."""

    # A session runs an experience as many short launches: the
    # raster, drive, masks, table, efficacy and pools land once, and a launch slices its window.
    c: Connectome
    params: list[lif.Params]  # state-row order; uploaded host rasters are not retained
    run_probes: list[np.ndarray]
    order: np.ndarray  # caller's run index per state row
    precision: str
    state: State
    lengths: np.ndarray  # (B,) each run's steps over the experience
    trial0: np.ndarray  # (B,) each run's trial start over the experience
    t_max: int
    table_col: list
    cell: torch.Tensor  # (n, C, 4) T; fam_id (n, C) u8 into fam (F, 13) T (batch.h)
    fam_id: torch.Tensor
    fam: torch.Tensor
    kind: torch.Tensor  # (n, C) bool, a FULL lane under that column; the mask's static bits
    live: torch.Tensor  # (t_max,) int32
    force_ptr: torch.Tensor  # (B, t_max + 1) int32, global offsets into force_nrn
    force_nrn: torch.Tensor
    probes: list  # the batch's probed cells, sorted; probe_col their row or -1
    probe_col: np.ndarray
    probe_col_dev: torch.Tensor
    drive_col: torch.Tensor
    drive_g: torch.Tensor  # (driven cells, t_max, B) T, runs fastest
    grad_col: torch.Tensor  # (n,) int32, a cell's graded row or -1; then its targets' CSR
    grad_ptr: torch.Tensor
    grad_pre: torch.Tensor
    grad_w: torch.Tensor  # the graded in-edges' fast and slow weights, inline
    grad_ws: torch.Tensor
    grad_pc: torch.Tensor  # their plastic columns, empty when no run is plastic
    rule: RuleState | None  # the kernel advances the rule itself when a session hands one over
    plastic_col: torch.Tensor  # per pushed edge, empty when no run is plastic
    eff: torch.Tensor  # (P, B) float32, resident: `launch` scatters a run's updates into it
    pushed_of_eff: torch.Tensor  # (P,) int32, each row's pushed edge or -1
    edge_x: torch.Tensor  # per pushed edge, a fixed release factor or -1; empty when the graph sets none
    cap_out: int
    packed: dict  # (steps, trial0) -> the per-run Consts struct for a window with that shape
    out_rec: torch.Tensor  # (2, B, cap_out) int32: the records' steps, then their cells
    meta: torch.Tensor  # (2, B) int32: each run's record count, then its overflow flags
    # the inbox (batch.h): front (2, n * B, LINE) lines, acc (2, n * B, 2 delay) dense, int32 under f32
    # entries and bitmap (2, words) bits, empty at every launch boundary, since each lane
    # clears what it reads and the scan the bits
    front: torch.Tensor
    acc: torch.Tensor
    bitmap: torch.Tensor
    clocks: torch.Tensor  # (CLOCKS,) int64, CTA 0's nanoseconds per phase, summed over launches
    alist: torch.Tensor  # (2, n * B) int32, a block's active lanes by kind; acount (2, 2) by parity, then the scan's two counters
    acount: torch.Tensor
    # `record`'s cells, whose spikes the record keeps, and every lane's spike count from its
    # trial start, (n * B) int32; None and empty when every cell is recorded
    recorded: np.ndarray | None = None
    count: torch.Tensor | None = None
    sbits: torch.Tensor | None = None  # (bwords,) int64: the lanes a role or a graded drive keeps active
    # batch.h's hub queue: its counters, entries (HUB_CAP of kernel.cu's Spike) and first pairs
    hub: torch.Tensor | None = None
    hubq: torch.Tensor | None = None
    hubp: torch.Tensor | None = None
    launches: int = 0
    gap: tuple = ()  # lif.gap per cell: its row in vgap or -1, ptr, partner rows, passive nS, spikelet nS, coupled nrn
    delay_blk: torch.Tensor | None = None
    seeds: list[int] = None  # type: ignore[assignment]


def prepare(  # noqa: PLR0913, PLR0915 - one context, one function
    c: Connectome, runs: Sequence[Run], *, state: State | None = None, precision: str = "f32",
    prepared_rules: tuple[torch.Tensor, list[int]] | None = None,
    rule: RuleState | None = None, record: np.ndarray | None = None,
) -> Context:  # fmt: skip
    """The context for `runs` from `state` (every cell at rest when None), uploaded once. With
    `record` (cells) only their spikes are recorded, and every cell's count comes back instead."""
    _check(c, runs, precision)
    if rule is not None and rule.bulk and not rule.view.groups[0].size:
        msg = "the bulk pass takes a factored rule"
        raise ValueError(msg)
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
    if rule is not None and (order != np.arange(b)).any():  # its rows are the caller's runs
        msg = "a resident rule takes one run per replicate, in its order"
        raise ValueError(msg)
    runs = [runs[k] for k in order]  # state rows are in sorted order
    dtype = torch.float64 if precision == "f64" else torch.float32
    table, table_col = rule_tables(c, runs, precision) if prepared_rules is None else prepared_rules
    senders, grad_col, grad_ptr, grad_pre, grad_w, grad_ws, _ = graded_gather(c)
    gap_ptr, gap_partner, gap_g, gap_sp = lif.gap(c)
    coupled = np.flatnonzero(np.diff(gap_ptr))
    gap_col = np.full(n, -1, np.int32)
    gap_col[coupled] = np.arange(coupled.size, dtype=np.int32)
    dblk = lif.delay_blocks(c)
    has_long = bool((dblk > 1).any())
    if state is None:
        state = new_state(n, runs, precision, table, table_col, order, senders.size, coupled, has_long=has_long)
    if state.vgap.shape[1] != coupled.size:
        msg = f"a state with {state.vgap.shape[1]} coupled cells on a graph with {coupled.size}"
        raise ValueError(msg)
    lengths, trial0 = lengths[order], np.array([r.trial0 for r in runs])
    t_max = int(lengths.max())
    live = np.searchsorted(-lengths, -np.arange(t_max), side="left").astype(np.int32)
    if runs[0].force_ptr is None:  # the raster and lights drawn here from the stimulus lists
        if any(r.force_ptr is not None for r in runs):
            raise ValueError("a batch's runs are all host-drawn or all device-drawn")
        force_ptr, force_nrn = inputs.draw(n, runs, t_max, runs[0].p.dt)
        stim = inputs.stimulated(n, runs) | lif.terminals(c)[:, None]
        driven, drive_g = inputs.lights(runs, t_max, runs[0].p.dt, dtype)
        driven = driven.tolist()
    else:
        force_ptr, force_nrn, stim = _rasters(runs, n, t_max, lif.terminals(c))
        driven = sorted({int(i) for r in runs if r.drive_idx is not None for i in r.drive_idx})
        drive_g = torch.zeros((len(driven), t_max, b), dtype=dtype, device="cuda")
        col = {d: i for i, d in enumerate(driven)}
        for k, r in enumerate(runs):
            if r.drive_idx is not None and r.drive_idx.size:
                rows = [col[int(i)] for i in r.drive_idx]
                drive_g[rows, : r.steps, k] = torch.from_numpy(r.drive_g).cuda().to(dtype)
    drive_col = np.full(n, -1, np.int32)
    drive_col[driven] = np.arange(len(driven))
    ref_steps = np.array([r.p.steps(r.p.refractory) for r in runs], np.int16)
    # the refractory length each lane holds after a spike, 0 on a forced terminal: per context
    state.frozen.copy_(torch.from_numpy(np.where(stim, np.int16(0), ref_steps[None, :])).cuda())
    probes = sorted({int(i) for r in runs for i in r.probe})
    probe_col = np.full(n, -1, np.int32)
    probe_col[probes] = np.arange(len(probes))
    cap_out = min(CAP_OUT, RECORD_BUDGET // b)
    i32 = lambda *shape: torch.empty(shape, dtype=torch.int32, device="cuda")  # noqa: E731 - a local alias
    plastic_col, grad_pc, eff, pushed_of_eff = _plastic(c, runs, b)
    edge_x = torch.empty(0, device="cuda")
    if getattr(c, "edge_x", None) is not None:
        if eff.numel():
            msg = "edge_x and plastic edges in one batch"
            raise ValueError(msg)
        if not ((c.edge_x >= 0) | (c.edge_x == -1) | (c.edge_x == -2)).all():
            msg = "edge_x holds a fixed factor (>= 0), -1 (x) or -2 (x2)"
            raise ValueError(msg)
        if (c.edge_x[graded_gather(c)[6]] != -1).any():
            msg = "edge_x on a graded sender's edge"
            raise ValueError(msg)
        edge_x = torch.from_numpy(np.ascontiguousarray(c.edge_x[pushed(c)[4]], np.float32)).cuda()
    if rule is not None and not rule.bulk and eff.numel():  # the rule phase scatters with x = 1
        pre = np.repeat(np.arange(n), np.diff(c.ptr))[runs[0].plastic[0]]
        t = table.cpu().numpy()[pre]
        if (t[..., FIELDS.index("x0")] != 1).any() or any(
            (t[..., FIELDS.index(f)] != 0).any() for f in ("release", "presyn")
        ):
            msg = "a plastic sender must carry no release or presynaptic factor"
            raise ValueError(msg)
    memo = getattr(c, "rule_memo", None)
    if memo is None:
        cell, fam_id, fam, full = families(table)
    else:
        if id(table) not in memo:
            memo[id(table)] = families(table)
        cell, fam_id, fam, full = memo[id(table)]
    always = np.zeros(n, bool)  # a probe, a driven cell, graded sender, coupled or noisy cell is active always
    always[probes] = always[driven] = always[senders] = always[coupled] = True
    noisy = (table[:, :, FIELDS.index("noise")] != 0).any(1).cpu().numpy()
    always[noisy] = True
    kind = full[fam_id.long()] | torch.from_numpy(slow_targets(c) | always).cuda()[:, None]
    # A carried state off a PLAIN lane's fixed values (a slow conductance without a route, a
    # resource below one) keeps its cell FULL, whatever the table says.
    cols = torch.tensor(table_col, device="cuda")
    off = (state.gs != 0) | (state.gb != 0) | (state.x != 1) | (state.x2 != 1)
    off |= (state.ca != 0) | (state.atp != 1)
    off |= (state.pending_b != 0).any(0) | (state.pending_s != 0).any(0)
    kind[(~kind[:, cols] & off).any(1)] = True
    # the mask's static bits, per lane, for this context; the rest of the word is the state's
    static = kind[:, cols].to(torch.int64) * M_FULL
    recorded = None
    if record is not None and rule is None:  # a rule replays the whole record
        recorded = np.zeros(n, bool)
        recorded[np.asarray(record, np.int64)] = True
    static |= torch.from_numpy(always * M_ALWAYS + (np.diff(grad_ptr) > 0) * M_GTARGET
                               + (True if recorded is None else recorded) * M_RECORD).cuda()[:, None]
    state.mask &= ~M_STATIC
    state.mask |= static[None]
    delay = runs[0].p.steps(runs[0].p.delay)
    ctx = Context(
        c, [r.p for r in runs], [r.probe for r in runs], order, precision, state, lengths,
        trial0, t_max, list(table_col), cell, fam_id,
        fam, kind, torch.from_numpy(live).cuda(), force_ptr, force_nrn, probes, probe_col,
        torch.from_numpy(probe_col).cuda(), torch.from_numpy(drive_col).cuda(),
        drive_g, _upload(grad_col), _upload(grad_ptr),
        _upload(grad_pre), _upload(grad_w), _upload(grad_ws), grad_pc, rule, plastic_col, eff,
        pushed_of_eff, edge_x, cap_out, {},
        i32(2, b, cap_out), torch.zeros((2, b), dtype=torch.int32, device="cuda"),
        torch.zeros(2 * n * b * LINE[precision], dtype=torch.int64, device="cuda"),
        torch.zeros(2 * n * b * 2 * delay, dtype=INBOX[precision][0], device="cuda"),
        bits(((state.mask & (M_AWAKE | M_INPUT)) != 0).view(2, n * b)).view(-1),
        torch.zeros(len(CLOCKS), dtype=torch.int64, device="cuda"),
        torch.empty(2 * n * b, dtype=torch.int32, device="cuda"),
        torch.zeros(6, dtype=torch.int32, device="cuda"), recorded,
        torch.empty(0 if recorded is None else n * b, dtype=torch.int32, device="cuda"),
        bits(((static & (M_ALWAYS | M_GTARGET)) != 0).view(-1)),
        torch.zeros(6, dtype=torch.int64, device="cuda"),
        torch.empty(HUB_CAP * 32, dtype=torch.uint8, device="cuda"),
        torch.empty(HUB_CAP, dtype=torch.int64, device="cuda"),
    )  # fmt: skip
    ctx.gap = (torch.from_numpy(gap_col).cuda(), torch.from_numpy(gap_ptr).cuda(),
               torch.from_numpy(gap_col[gap_partner]).cuda(), torch.from_numpy(gap_g).cuda(),
               torch.from_numpy(gap_sp).cuda(), torch.from_numpy(coupled.astype(np.int32)).cuda())  # fmt: skip
    ctx.delay_blk = _upload(dblk) if has_long else torch.empty(0, dtype=torch.int32, device="cuda")
    ctx.seeds = [int(r.seed) for r in runs]
    return ctx


def bits(flags: torch.Tensor) -> torch.Tensor:
    """(..., L) bool as (..., ceil(L / 64)) int64 words, flag 64 w + i at bit i of word w."""
    *lead, size = flags.shape
    padded = torch.zeros((*lead, (size + 63) // 64 * 64), dtype=torch.int64, device=flags.device)
    padded[..., :size] = flags
    return (padded.view(*lead, -1, 64) << torch.arange(64, device=flags.device)).sum(-1)


def split(ctx: Context) -> dict[str, float]:
    """CTA 0's microseconds per block by phase over the context's launches, and the active lanes."""
    got = dict(zip(CLOCKS, ctx.clocks.cpu().numpy().tolist(), strict=True))
    blocks = max(got["blocks"], 1)
    out = {k: got[k] / blocks / 1000 for k in ("scan", "gather", "lanes", "scatter", "barrier", "rule")}
    out["prologue"] = got["prologue"] / max(ctx.launches, 1) / 1000
    out["active"] = got["active"] / blocks
    return out


def bucketed(ctx: Context, window: tuple[int, int], step0: int) -> tuple[torch.Tensor, ...]:
    """The window's forced spikes by delay block: offsets, then each spike's lane and mask bit."""
    # The kernel ORs a block's bits in one pass during the block before, so the raster comes
    # sorted by the kernel-time block, a bit per absolute step offset (batch.h's BIT_FORCED).
    a, b_end = window
    b, delay = len(ctx.params), ctx.params[0].steps(ctx.params[0].delay)
    ptr = ctx.force_ptr[:, a : b_end + 1]
    bounds = ptr[:, [0, -1]].cpu().tolist()
    index = torch.cat([
        torch.searchsorted(ptr[k], torch.arange(start, end, dtype=ptr.dtype, device="cuda"),
                           right=True) - 1 + k * (b_end - a)
        for k, (start, end) in enumerate(bounds)
    ])
    run = index // (b_end - a)
    at = index % (b_end - a) + step0
    cell = torch.cat([ctx.force_nrn[start:end] for start, end in bounds])
    blocks = (step0 % delay + b_end - a + delay - 1) // delay
    block = at // delay
    order = torch.argsort(block, stable=True)
    counts = torch.bincount(block - step0 // delay, minlength=blocks)
    fptr = torch.cat([counts.new_zeros(1), counts.cumsum(0)]).to(torch.int32)
    return fptr, (cell[order] * b + run[order]).to(torch.int32), 1 << (36 + at[order] % delay)


def scatter(ctx: Context, updates: Sequence[tuple[np.ndarray, np.ndarray] | None]) -> int:
    """Each run's changed plastic columns and their efficacy into the resident `eff`."""
    # One index put per launch over every run: the plan's scatter of the touched edges,
    # instead of an upload of every edge's factor for every run.
    if not ctx.eff.numel():
        return 0
    b = len(ctx.params)
    idx, val = [], []
    for row, k in enumerate(ctx.order):
        got = updates[k]
        if got is not None and got[0].size:
            idx.append(got[0].astype(np.int64) * b + row)
            val.append(np.asarray(got[1], np.float32))
    if not idx:
        return 0
    idx, val = np.concatenate(idx), np.concatenate(val)
    ctx.eff.view(-1)[torch.from_numpy(idx).cuda()] = torch.from_numpy(val).cuda()
    return int(idx.size)


def launch(  # noqa: PLR0913, PLR0915 - one launch, one function
    c: Connectome, runs: Sequence[Run], *, state: State | None = None, precision: str = "f32",
    prepared_rules: tuple[torch.Tensor, list[int]] | None = None, context: Context | None = None,
    window: tuple[int, int] | None = None,
    eff_updates: Sequence[tuple[np.ndarray, np.ndarray] | None] | None = None,
) -> tuple[list[lif.Spikes], State]:  # fmt: skip
    """`runs` in one launch from `state` (every cell at rest when None); the state after."""
    # With a `context` the launch is its `window` of steps, [a, b), and `runs` go unread;
    # without one the context is built here and dropped. `eff_updates` land in `eff` first.
    if context is None:
        context = prepare(c, runs, state=state, precision=precision, prepared_rules=prepared_rules)
        window = (0, context.t_max)
    elif window is None:
        msg = "a launch on a context names its window of steps"
        raise ValueError(msg)
    ctx, state = context, context.state
    if state.step < 0:
        msg = "a state after a censored launch or an uneven batch cannot be continued"
        raise ValueError(msg)
    if eff_updates is not None:
        scatter(ctx, eff_updates)
    inside = ctx.rule is not None and not ctx.rule.bulk  # the rule phase runs every block
    if inside:
        ctx.rule.dan_any.zero_()  # both parities, so the launch's first two blocks start clean
        ctx.rule.member_steps.zero_()
    a, b_end = window
    if not 0 <= a < b_end <= ctx.t_max:
        msg = f"window {window} is not inside the context's {ctx.t_max} steps"
        raise ValueError(msg)
    b, p0 = len(ctx.params), ctx.params[0]
    n = c.n
    dtype = state.v.dtype
    steps = np.clip(ctx.lengths - a, 0, b_end - a)
    trial0 = np.clip(ctx.trial0 - a, 0, b_end - a)
    t_max, t_out = b_end - a, int((steps - trial0).max())
    shape = (steps.tobytes(), trial0.tobytes())
    if shape not in ctx.packed:
        ctx.packed[shape] = _consts(
            ctx.params, ctx.table_col, ctx.seeds, f64=precision == "f64", steps=steps, trial0=trial0
        )
    consts = ctx.packed[shape]
    force_ptr, force_lane, force_bit = bucketed(ctx, window, state.step)
    drive_g = ctx.drive_g[:, a:b_end].contiguous()
    live = ctx.live[a:b_end]
    probes, probe_col = ctx.probes, ctx.probe_col
    # nan, not empty: a run the kernel stops early never writes the rest of its trace, and an
    # absent sample must read as absent. One buffer holds v and the four g, so one copy back.
    n_v = len(probes) * b * t_out
    probe_buf = torch.full((5 * n_v,), np.nan, dtype=dtype, device="cuda")
    v_out, g_out = (
        probe_buf[:n_v].view(len(probes), t_out, b),
        probe_buf[n_v:].view(len(probes), 4, t_out, b),
    )
    ctx.meta.zero_()
    ctx.count.zero_()
    out_n, overflow = ctx.meta[0], ctx.meta[1]
    ext().run(
        *(_upload(a) for a in pushed(c)[:4]),
        consts, live, p0.steps(p0.delay), t_max, t_out, lif.V_GRADED, state.step,
        int(os.environ.get("L2F_AWAKE", "0")), ctx.cell, ctx.fam_id, ctx.fam,
        state.hot, state.slow, state.aux, state.pending_b, state.pending_s, state.mask,
        force_ptr, force_lane, force_bit, state.ring, state.ring_x, state.ring_x2,
        state.ring_n, ctx.acc, ctx.front, ctx.bitmap,
        ctx.probe_col_dev, v_out, g_out, ctx.out_rec[0], ctx.out_rec[1], out_n, overflow,
        ctx.drive_col, drive_g, ctx.grad_col, ctx.grad_ptr, ctx.grad_pre, ctx.grad_w,
        ctx.grad_ws, ctx.grad_pc,
        state.gdrive, ctx.plastic_col, ctx.eff, ctx.pushed_of_eff, ctx.edge_x, ctx.clocks, ctx.alist,
        ctx.acount, ctx.count, ctx.sbits, ctx.hub, ctx.hubq, ctx.hubp, *ctx.gap, state.vgap,
        ctx.delay_blk, state.long_nrn, state.long_step, state.long_x, state.long_x2, state.long_n,
        ctx.rule.tensors if inside else [],
        0.0 if ctx.rule is None else ctx.rule.t_ms,
        0 if ctx.rule is None else ctx.rule.trial0 - a, p0.dt,
        0.0 if ctx.rule is None else ctx.rule.sweep_ms,
        1 if ctx.rule is None or ctx.rule.camp_on else 0,
        1 if ctx.rule is None or ctx.rule.ip3_on else 0,
    )  # fmt: skip
    torch.cuda.synchronize()
    ctx.launches += 1
    # Download actual records per run: one busy run must not pad the whole host batch.
    counts, flags = ctx.meta.cpu().numpy()
    if flags.any():  # a dead run's lanes stopped mid-launch with their inbox entries unread
        ctx.acc.zero_()
        ctx.front.zero_()
        ctx.bitmap.zero_()
        state.mask &= M_STATIC
    kept = np.minimum(counts, ctx.cap_out)
    if ctx.rule is not None:  # the launch's rule events, then every pair swept to its end
        if ctx.rule.bulk:
            _replay(ctx, window, kept)
        if ctx.rule.bulk or b_end == ctx.t_max:  # internal online windows add no rule sweep
            ext().rule_finish(
                ctx.rule.tensors, ctx.eff, b, (b_end - ctx.rule.trial0) * p0.dt + ctx.rule.t_ms,
                ctx.rule.sweep_ms, 1 if ctx.rule.camp_on else 0, 1 if ctx.rule.ip3_on else 0,
                ctx.rule.bulk,
            )  # fmt: skip
    probed = probe_buf.cpu().numpy() if probes else None
    per_cell = ctx.count.view(n, b).cpu().numpy() if ctx.recorded is not None else None
    # one state object for the batch: a censored row or uneven lengths leave it uncontinuable
    state.step = state.step + t_max if (steps == t_max).all() and not flags.any() else -1
    out: list[lif.Spikes] = [None] * b  # type: ignore[list-item]
    for k, probe in enumerate(ctx.run_probes):
        m = int(kept[k])  # a censored run stopped at its cap; the rest is ours
        rec = ctx.out_rec[:, k, :m].long()  # in scatter order: sorted by (step, neuron) on the device
        key = torch.sort(rec[0] * n + rec[1]).values.cpu().numpy()
        step, nrn = key // n, (key % n).astype(np.int32)
        v = g = None
        if probe.size:
            rows = probe_col[probe]
            v = probed[:n_v].reshape(len(probes), t_out, b)[rows, : steps[k] - trial0[k], k].astype(np.float64, copy=False)
            g = probed[n_v:].reshape(len(probes), 4, t_out, b)[rows, :, : steps[k] - trial0[k], k].astype(np.float64, copy=False)
        out[ctx.order[k]] = lif.Spikes(
            (step - trial0[k]) * p0.dt, nrn, n, bool(flags[k]), v, g,
            None if per_cell is None else per_cell[:, k].copy(), ctx.recorded,
            (0.0, (steps[k] - trial0[k]) * p0.dt),
        )
        del step, nrn, rec, key
    return out, state
