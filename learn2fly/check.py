"""The quick read: the current model against the fast empirical rows, in seconds.

    python -m learn2fly.check                read once
    python -m learn2fly.check --watch        read again whenever a source file is saved
    python -m learn2fly.check --full         add the joint PER likelihood (about a minute)
    python -m learn2fly.check --at joint-4a:0   a fit's trial instead of current.json
    python -m learn2fly.check --kernel       the GPU kernel against the CPU one, after a kernel edit

The current model is `joint.model` at the values in learn2fly/current.json. The rows are
`solver.read`'s: the reflex gate, Shiu 2024's held-out calls, the silenced relays and the
recorded rests, each against its source.
"""

# ruff: noqa: T201 - the report

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CURRENT = ROOT / "current.json"
WATCHED = ("*.py", "*.cu", "*.cuh", "*.h", "*.cpp", "*.json")


def values(at: str | None) -> dict[str, float]:
    if not at:
        return json.loads(CURRENT.read_text())
    import optuna  # noqa: PLC0415

    from learn2fly import DATA  # noqa: PLC0415

    name, num = at.split(":")
    return optuna.load_study(study_name=name, storage=f"sqlite:///{DATA}/solver/{name}.db").trials[int(num)].params


def read(a: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    import dataclasses  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    from learn2fly.core import connectome  # noqa: PLC0415
    from learn2fly.validation import joint, solver  # noqa: PLC0415

    v = values(a.at)
    with solver.Bench(connectome.load(), joint.ARM, a.seeds, a.seed0) as bench:
        m = dataclasses.replace(joint.model(bench), arm=bench.arm)
        x = np.array([1.0 if k.name in joint.HUNGER else v.get(k.name, k.value) for k in m.knobs])
        b = joint.boundary({k: v.get(k, d) for k, d in joint.boundary_defaults().items()})
        wiring = joint.Wiring.of(bench.g)
        ready = time.perf_counter()
        bench.wire = lambda g: wiring.graphs([g], b)[0]
        reading, table = solver.read(bench, m.at(x))
        bench.wire = None
        quick = time.perf_counter()
        show(table, reading)
        print(f"\nready {ready - t0:.1f} s, read {quick - ready:.1f} s, {a.seeds} seed{'s' * (a.seeds > 1)}")
        if a.full:
            out = joint.score(bench, m, x, b, list(bench.seed_list), wiring)
            pl = out["plausibility"]
            print(f"\njoint: score {out['score']:.1f}, loglik {out.get('loglik', float('nan')):.1f}, ignited {pl['ignited']}, "
                  f"{time.perf_counter() - quick:.0f} s")  # fmt: skip
            for assay, ll in out.get("per assay", {}).items():
                print(f"  {assay:28s} {ll:9.1f}")
    return 0


def kernel() -> int:
    """f64 GPU against the CPU kernel, spike for spike, on the sugar receptors' 5,000-cell
    subgraph under several rule sets, a ramped stimulus and release; and both draws' rasters."""
    import numpy as np  # noqa: PLC0415

    from learn2fly.core import connectome, gpu, inputs, lif  # noqa: PLC0415
    from learn2fly.validation import reflexes  # noqa: PLC0415

    t0 = time.perf_counter()
    full = connectome.load()
    sugar = full.select(reflexes.SUGAR)
    first = np.zeros(full.n)
    for i in sugar:
        np.add.at(first, full.post[full.ptr[i] : full.ptr[i + 1]], np.abs(full.weight[full.ptr[i] : full.ptr[i + 1]]))
    first[sugar] = np.inf
    c = full.subgraph(np.argsort(-first)[:5000])
    sugar = c.select(reflexes.SUGAR)
    sweet = lif.Stimulus(sugar, 100.0, 20.0, 300.0)
    ramp = lif.Stimulus(sugar, np.linspace(0, 150, 280), 20.0, 300.0, np.linspace(0.2, 1, sugar.size))
    p = lif.Params(gain=lif.NETWORK_GAIN)
    jobs = [lif.Job(c, p, 300.0, [sweet], 1),
            lif.Job(c, lif.Params(gain=p.gain, refractory_input="accumulate"), 300.0, [sweet], 1),
            lif.Job(c, lif.Params(gain=p.gain, inh_ratio=2.0, tau_m=15.0, tau_s=7.0, refractory=4.9), 300.0, [ramp], 2),
            lif.Job(c, lif.Params(gain=p.gain, v_th=-40.0, release=0.8), 300.0, [ramp], 2),
            lif.Job(c, lif.Params(gain=2 * p.gain, release=0.1, tau_rec=100.0), 300.0, [sweet], 1)]  # fmt: skip
    runs = [lif.spec(c, j.p, j.stimuli, j.duration_ms, j.seed) for j in jobs]
    for r in runs:  # the two devices draw one raster
        dev = [x.cpu() for x in inputs.draw(c.n, [r], r.steps, r.p.dt)]
        cpu = inputs.draw(c.n, [r], r.steps, r.p.dt, device="cpu")
        assert all(np.array_equal(a.numpy(), b.numpy()) for a, b in zip(dev, cpu, strict=True)), "rasters differ"
    got = gpu.run_many(c, jobs, precision="f64")
    bad = 0
    for k, (j, s) in enumerate(zip(jobs, got, strict=True)):
        ref = lif.run(c, j.p, j.duration_ms, stimuli=j.stimuli, seed=j.seed)
        same = sorted(zip(np.rint(s.t_ms / p.dt).astype(int).tolist(), s.neuron.tolist(), strict=True)) == sorted(
            zip(np.rint(ref.t_ms / p.dt).astype(int).tolist(), ref.neuron.tolist(), strict=True))
        bad += not same
        print(f"  job {k}: {ref.neuron.size} spikes on the CPU, {s.neuron.size} on the GPU, {'identical' if same else 'DIFFERENT'}")
    f32 = gpu.run_many(c, jobs * 4, precision="f32")  # f32 diverges chaotically: compare its spike counts
    for k, s in enumerate(got):
        n32 = [x.neuron.size for x in f32[k :: len(jobs)]]
        print(f"  job {k}: f32 {min(n32)}-{max(n32)} spikes against f64's {s.neuron.size}")
    print(f"kernel {'matches' if not bad else 'DIFFERS'}; grid {gpu.ext().blocks(False)} blocks; {time.perf_counter() - t0:.1f} s")
    return int(bad > 0)


def show(table, reading) -> None:  # noqa: ANN001
    """Each kind's holding rows, its misses with their intervals, and the wrong held-out calls."""
    if reading.failure:
        print(f"FAILURE: {reading.failure}")
    for kind, rows in table.groupby("kind", sort=False):
        if kind == "call":
            calls = reading.calls
            wrong = calls[(calls.predicted != calls.expected) | calls.ignited].drop_duplicates("condition")
            print(f"{'calls':10s} {len(rows) - (~rows.holds.astype(bool)).sum():3d}/{len(rows)}")
            for label, sel in (("missed", wrong.expected), ("false", ~wrong.expected)):
                if sel.any():
                    print(f"    {label}: {', '.join(wrong.condition[sel])}")
            continue
        miss = rows[~rows.holds.astype(bool)]
        if kind == "knob" and miss.empty:
            continue
        print(f"{kind:10s} {len(rows) - len(miss):3d}/{len(rows)}")
        for r in (rows if kind == "aggregate" else miss).itertuples():
            print(f"    {'ok  ' if r.holds else 'MISS'} {r.key:36s} {r.value:9.3g}  [{r.lo:.3g}, {r.hi:.3g}]")
    held = table.holds.astype(bool)
    print(f"{int(held.sum())}/{len(table)} rows hold, loss {table.violation.sum():.2f}")


def watch(argv: list[str]) -> int:
    """Read on every save: one worker keeps torch and the device warm and imports learn2fly fresh
    for each read; a CUDA source change starts a new worker, since the kernel rebuilds."""
    def stamps() -> dict[Path, float]:
        return {p: p.stat().st_mtime for g in WATCHED for p in ROOT.rglob(g)}

    def start() -> subprocess.Popen:
        return subprocess.Popen([sys.executable, "-m", "learn2fly.check", "--worker", *argv],
                                stdin=subprocess.PIPE, cwd=ROOT.parent)  # fmt: skip

    proc, seen = start(), {}
    try:
        while True:
            now = stamps()
            changed = [p for p in now if seen.get(p) != now[p]]
            if changed:
                if seen and any(p.suffix in (".cu", ".cuh", ".h", ".cpp") for p in changed):
                    proc.kill()
                    proc = start()
                seen = now
                print(f"\n=== {time.strftime('%H:%M:%S')} {', '.join(p.name for p in changed[:3])}"
                      f"{' ...' if len(changed) > 3 else ''} ===", flush=True)  # fmt: skip
                proc.stdin.write(b"go\n")
                proc.stdin.flush()
            if proc.poll() is not None:  # it died: report and start another for the next save
                print(f"worker exited ({proc.returncode})", flush=True)
                proc = start()
            time.sleep(0.25)
    except KeyboardInterrupt:
        proc.kill()
        return 0


def worker(a: argparse.Namespace) -> int:
    """Wait for each go, then read with learn2fly imported afresh."""
    import gc  # noqa: PLC0415
    import traceback  # noqa: PLC0415

    import torch  # noqa: PLC0415

    import numpy, pandas, scipy.optimize  # noqa: F401, E401, PLC0415

    torch.zeros(1, device="cuda")
    while sys.stdin.readline():
        for name in [m for m in sys.modules if m == "learn2fly" or m.startswith("learn2fly.")]:
            del sys.modules[name]
        gc.collect()
        torch.cuda.empty_cache()
        try:
            importlib.import_module("learn2fly.check").read(a)
        except Exception:  # noqa: BLE001 - a broken edit is reported, and the next save reads again
            traceback.print_exc()
        sys.stdout.flush()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--full", action="store_true", help="add the joint PER likelihood")
    ap.add_argument("--at", help="STUDY:TRIAL, a fit's values instead of current.json")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=87)
    ap.add_argument("--kernel", action="store_true", help="the GPU kernel against the CPU one")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.watch:
        return watch([x for x in sys.argv[1:] if x != "--watch"])
    if a.kernel:
        return kernel()
    if a.worker:
        return worker(a)
    return read(a)


if __name__ == "__main__":
    sys.exit(main())
