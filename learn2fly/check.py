"""Check the model in learn2fly/model.py against the data and against physiology.

    python -m learn2fly.check                 fast, under 10 s: anything immediately wrong
    python -m learn2fly.check --full          every empirical evaluation and impossible value; prints each failure
    python -m learn2fly.check --watch         the fast check on every save
    python -m learn2fly.check --kernel        the GPU kernel against the CPU one, after a kernel edit
    python -m learn2fly.check --adopt S:T     write a fit's trial (study S, trial T) into model.py
    python -m learn2fly.check --at S:T        check a fit's trial instead of model.py's values

The fast check reads the configuration (knobs inside their bounds, a finite rule table), the brain
at rest (ignition, cells at impossible rates) and the fast empirical rows: the reflexes, Shiu
2024's held-out calls, the silenced relays, the recorded rests and the antennal lobe. The full
check adds the PER likelihood with every condition the model misses (Shiu, Sterne 2022; Shiu
2024 Table 9A), the relays' calcium, the readout's plausibility, the looming giant fiber (Ache
2019) and causal propagation with picrotoxin (Franconville 2018). Exit 1 when anything fails.
"""

# ruff: noqa: T201, PLC0415 - the report; the heavy imports wait for a read

from __future__ import annotations

import argparse
import ast
import importlib
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model.py"
WATCHED = ("*.py", "*.cu", "*.cuh", "*.h", "*.cpp", "*.json")
HOT_HZ = 100.0  # an unforced cell at rest above this is implausible
SATURATED_HZ = 400.0  # near 1 / refractory: a cell firing every refractory period
Z_MISS = 2.0  # a calcium area this many sd from the data is a miss


def canonical(name: str) -> str:
    """A knob's name without the cell count older fits appended, e.g. 'MN9 drive (2)'."""
    return re.sub(r" \(\d+\)$", "", name)


def trial(at: str) -> dict[str, float]:
    import optuna

    from learn2fly import DATA

    name, num = at.split(":")
    params = optuna.load_study(study_name=name, storage=f"sqlite:///{DATA}/solver/{name}.db").trials[int(num)].params
    return {canonical(k): v for k, v in params.items()}


class Problems:
    """Every failure the check finds, printed as it lands and counted for the exit code."""

    def __init__(self) -> None:
        self.n = 0

    def section(self, name: str, misses: list[str], total: int | None = None) -> None:
        self.n += len(misses)
        held = "" if total is None else f" {total - len(misses)}/{total}"
        print(f"{name:12s}{held}{'  ok' if not misses else ''}")
        for m in misses:
            print(f"    {m}")


def configuration(bench, m, problems: Problems) -> None:  # noqa: ANN001
    """Mechanisms switched on only where implemented, knobs inside their bounds, every rule
    finite: config errors, before any run."""
    from collections import Counter

    import numpy as np

    from learn2fly import model as model_file

    mech = model_file.MECHANISMS
    count = Counter(mm.status for mm in mech.values())
    off = [name for name, mm in mech.items() if mm.status == "modeled" and not mm.on]
    print(f"{'mechanisms':12s} {count['modeled']} modeled{f' ({len(off)} off: ' + ', '.join(off) + ')' if off else ''}, "
          f"{count['experiment']} in circuit experiments, {count['absent']} absent (model.MECHANISMS)")  # fmt: skip
    out = model_file.misconfigured()
    out += [f"{k.name} = {k.value:g} outside {k.limits()}" for k in m.knobs
            if not k.limits()[0] <= k.value <= k.limits()[1]]  # fmt: skip
    g, _ = bench.build(m)
    for name, col in zip(g.rule_names, g.rule_values.T, strict=True):
        if not np.isfinite(col).all():
            out.append(f"rule {name}: {int((~np.isfinite(col)).sum())} cells not finite")
    problems.section("config", out, len(m.knobs))


def rest(bench, reading, problems: Problems) -> None:  # noqa: ANN001
    """The brain at rest: no unforced cell near its refractory limit or implausibly fast."""

    if reading.rest_hz is None:
        problems.section("rest state", [f"no rest read: {reading.failure}"])
        return
    hz = reading.rest_hz[bench.free]
    types = bench.g.neurons.type.fillna("untyped").to_numpy()[bench.free]
    out = []
    for label, cut in (("saturated", SATURATED_HZ), ("above 100 Hz", HOT_HZ)):
        hit = hz >= cut
        if hit.any():
            names = ", ".join(f"{t} {r:.0f} Hz" for t, r in sorted(zip(types[hit], hz[hit]), key=lambda x: -x[1])[:8])
            out.append(f"{int(hit.sum())} cells {label} at rest: {names}")
            break
    print(f"{'rest state':12s} unforced mean {hz.mean():.2f} Hz, {int((hz > 0).sum())} of {hz.size} cells firing")
    problems.section("", out)


def empirical(table, reading, problems: Problems) -> None:  # noqa: ANN001
    """solver.read's rows: misses with their intervals, the held-out aggregates, wrong calls."""
    if reading.failure:
        problems.section("stability", [reading.failure])
    for kind, rows in table.groupby("kind", sort=False):
        if kind in ("knob", "stability"):
            continue
        miss = rows[~rows.holds.astype(bool)]
        if kind == "call":
            calls = reading.calls
            wrong = calls[(calls.predicted != calls.expected) | calls.ignited].drop_duplicates("condition")
            out = [f"{'missed' if e else 'false'}: {', '.join(wrong.condition[wrong.expected == e])}"
                   for e in (True, False) if (wrong.expected == e).any()]  # fmt: skip
            problems.n += len(miss)
            print(f"{'calls':12s} {len(rows) - len(miss)}/{len(rows)}")
            for line in out:
                print(f"    {line}")
            continue
        problems.section(kind, [f"{r.key:34s} {r.value:9.3g}  outside [{r.lo:.3g}, {r.hi:.3g}]" for r in miss.itertuples()],
                         len(rows))  # fmt: skip


def joint_rows(out: dict, problems: Problems) -> None:
    """The PER likelihood: every condition whose observed count is unlikely under the model, the
    calcium areas off the data, and the readout's plausibility."""
    import numpy as np

    from learn2fly.validation import joint

    if "failure" in out and "table" not in out:
        problems.section("PER", [f"no likelihood: {out['failure']}"])
        return
    t = out["table"]
    tail = joint.tails(t)
    bad = t.assign(p_value=tail)[tail < joint.MISS_P].sort_values("p_value")
    print(f"{'PER':12s} loglik {out['loglik']:.1f}; by assay "
          + ", ".join(f"{a} {v:.0f}" for a, v in out["per assay"].items()))  # fmt: skip
    problems.section("", [f"{r.assay:24s} {r.condition:40s} {r.extended:3d}/{r.n:<3d} observed {r.observed:.2f}, "
                          f"model {r.predicted:.2f} (p {r.p_value:.1g})" for r in bad.itertuples()],
                     len(t))  # fmt: skip
    obs, ca = joint.calcium_obs(), out["calcium"]
    misses = []
    for typ, (y, cov) in obs.items():
        for i, taste in enumerate(("sugar", "water")):
            model = ca["gain"] * ca["model"][taste][typ]
            z = (model - y[i]) / np.sqrt(cov[i, i])
            if abs(z) > Z_MISS:
                misses.append(f"{typ} under {taste}: model {model:.2f}, data {y[i]:.2f} (z {z:+.1f})")
    problems.section("calcium", misses, 2 * len(obs))
    pl = out["plausibility"]
    implaus = []
    if pl["ignited"]:
        implaus.append(f"{pl['ignited']} reads ignite on rungs flies reach ({pl['ignited anywhere']} on any rung)")
    if pl["persist"] > 0:
        implaus.append(f"motor pools keep firing after their stimulus (excess {pl['persist']:.2f}); "
                       + "; ".join(pl["late conditions"][:6]))  # fmt: skip
    if pl["blank excess"] > 0:
        implaus.append(f"motor pools fire under no stimulus (excess {pl['blank excess']:.2f})")
    if pl["hot"] > 0:
        implaus.append(f"{pl['hot']:.0f} unforced cells above {joint.HOT_HZ:g} Hz in the blanks")
    for name, frac in pl["residual"].items():
        if frac > joint.RESID_MAX:
            implaus.append(f"{name} keeps {frac:.0%} of its firing under GtACR1 (at most {joint.RESID_MAX:.0%})")
    problems.section("plausible", implaus)


def loom(g, p, problems: Problems) -> None:  # noqa: ANN001
    """The giant fiber's voltage under looming against Ache 2019."""
    import numpy as np

    from learn2fly.vision import waveform

    at = waveform.score(waveform.predict(g, p), waveform.targets()).set_index(["condition", "r_v", "observable"])
    r2 = float(at.loc[("intact", 40, "r2"), "sim"])
    d = at.loc[("lc4", 20, "decay_ms")]
    z = (d.sim - d.recorded) / np.hypot(d.sim_sd, np.nan_to_num(d["sem"]))
    out = [f"GF shape R2 {r2:.2f} at r/v 40, Ache's components reach 0.83"] if r2 < 0.83 else []
    out += [f"LC4 decay {d.sim:.1f} ms against {d.recorded:.1f} recorded (z {z:+.1f})"] if abs(z) > Z_MISS else []
    problems.section("loom", out, 2)


def propagation_rows(g, p, seeds, problems: Problems) -> None:  # noqa: ANN001
    """Franconville 2018's withheld pairs, picrotoxin and ignition against the synapse-count model."""
    from learn2fly.validation import propagation

    got = propagation.evaluate(g, p, propagation.targets(), seeds)
    out = []
    if got["ba"] < got["syn_ba"]:
        out.append(f"balanced accuracy {got['ba']:.3f} under the synapse-count model's {got['syn_ba']:.3f}")
    if got["rho"] < got["syn_rho"]:
        out.append(f"rho {got['rho']:.3f} under the synapse-count model's {got['syn_rho']:.3f}")
    if got["is_p_misses"]:
        out.append(f"{got['is_p_misses']:.0f} IS-P pairs missed")
    if got["picrotoxin_censored"]:
        out.append(f"picrotoxin: {got['picrotoxin_censored']:.0f} recorded pairs ignite")
    for key in ("ignite_epg", "ignite_pen2"):
        if got[key]:
            out.append(f"{key.split('_')[1].upper()} stimulation ignites {got[key]:.0%} of runs")
    problems.section("propagation", out, 6)


def run(a: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    import dataclasses

    import numpy as np

    from learn2fly import model as model_file
    from learn2fly.core import connectome
    from learn2fly.validation import joint, solver

    pins = model_file.pinned()
    values = {k: v for k, v in (trial(a.at) if a.at else {}).items() if k not in pins}
    knobs = tuple(dataclasses.replace(k, value=values.get(k.name, k.value)) for k in model_file.knobs())
    seeds = a.seeds or (2 if a.full else 1)
    problems = Problems()
    with solver.Bench(connectome.load(), model_file.arm(), seeds, a.seed0) as bench:
        m = solver.Model("current", bench.arm, knobs)
        fed = m.at(np.array([1.0 if k.name in model_file.HUNGER else k.value for k in m.knobs]))
        b = joint.boundary({k: values.get(k, v) for k, v in model_file.boundary().items()})
        wiring = joint.Wiring.of(bench.g)
        bench.wire = lambda g: wiring.graphs([g], b)[0]
        if a.unified:
            from learn2fly.core.unified import unify_brain

            orig_build = bench.build
            bench.build = lambda mod: unify_brain(*orig_build(mod))[:2]
        configuration(bench, fed, problems)
        ready = time.perf_counter()
        reading, table = solver.read(bench, fed)
        rest(bench, reading, problems)
        empirical(table, reading, problems)
        print(f"-- fast{' (unified)' if a.unified else ''}: {time.perf_counter() - t0:.1f} s ({ready - t0:.1f} to ready), {seeds} seed{'s' * (seeds > 1)}")
        if a.full:
            bench.wire = None
            joint_rows(joint.score(bench, m, m.x, b, list(bench.seed_list), wiring), problems)
            bench.wire = lambda g: wiring.graphs([g], b)[0]
            g, p = bench.build(fed)
            loom(g, p, problems)
            propagation_rows(g, p, list(bench.seed_list), problems)
            print(f"-- full{' (unified)' if a.unified else ''}: {time.perf_counter() - t0:.0f} s")
    print(f"{problems.n} problem{'s' * (problems.n != 1)}")
    return int(problems.n > 0)


def adopt(at: str) -> int:
    """Rewrite KNOBS' and BOUNDARY's values in model.py with a fit's trial, in place."""
    values = trial(at)
    src = MODEL.read_text(encoding="utf-8", newline="")
    lines = src.splitlines(keepends=True)
    edits = []  # (line, col, end_col, text)
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "Knob" and len(node.args) >= 4:
            name = node.args[0].value
            if name in values:
                v = node.args[3]
                edits.append((v.lineno, v.col_offset, v.end_col_offset, repr(float(values[name]))))
        if isinstance(node, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == "r50" for k in node.keys):
            for k, v in zip(node.keys, node.values, strict=True):
                if k.value in values and isinstance(v, ast.Tuple):
                    first = v.elts[0]
                    edits.append((first.lineno, first.col_offset, first.end_col_offset, repr(float(values[k.value]))))
    for line, col, end, text in sorted(edits, reverse=True):
        row = lines[line - 1]
        lines[line - 1] = row[:col] + text + row[end:]
    MODEL.write_text("".join(lines), encoding="utf-8", newline="")  # its own line endings
    missing = sorted(set(values) - _names())
    print(f"model.py: {len(edits)} values from {at}" + (f"; not in the model: {', '.join(missing)}" if missing else ""))
    return 0


def _names() -> set[str]:
    from learn2fly import model as model_file

    return {k.name for k in model_file.KNOBS} | set(model_file.BOUNDARY)


def kernel() -> int:
    """f64 GPU against the CPU kernel, spike for spike, on the sugar receptors' 5,000-cell
    subgraph under several rule sets, a ramped stimulus and release; and both draws' rasters."""
    import numpy as np

    from learn2fly.core import connectome, gpu, inputs, lif
    from learn2fly.validation import reflexes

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
        assert all(np.array_equal(x.numpy(), y.numpy()) for x, y in zip(dev, cpu, strict=True)), "rasters differ"
    got = gpu.run_many(c, jobs, precision="f64")
    bad = 0
    for k, (j, s) in enumerate(zip(jobs, got, strict=True)):
        ref = lif.run(c, j.p, j.duration_ms, stimuli=j.stimuli, seed=j.seed)
        same = sorted(zip(np.rint(s.t_ms / p.dt).astype(int).tolist(), s.neuron.tolist(), strict=True)) == sorted(
            zip(np.rint(ref.t_ms / p.dt).astype(int).tolist(), ref.neuron.tolist(), strict=True))
        bad += not same
        print(f"  job {k}: {ref.neuron.size} spikes on the CPU, {s.neuron.size} on the GPU, {'identical' if same else 'DIFFERENT'}")
    kept, lif.GAP = lif.GAP, {(("nt", "acetylcholine"), ("nt", "gaba")): 0.01}  # every such pair coupled
    try:  # electrical coupling, a graph's own: its two jobs on a coupled copy of the subgraph
        for k, (j, s) in enumerate(zip(jobs[:2], gpu.run_many(c, jobs[:2], precision="f64"), strict=True)):
            ref = lif.run(c, j.p, j.duration_ms, stimuli=j.stimuli, seed=j.seed)
            same = sorted(zip(np.rint(s.t_ms / p.dt).astype(int).tolist(), s.neuron.tolist(), strict=True)) == sorted(
                zip(np.rint(ref.t_ms / p.dt).astype(int).tolist(), ref.neuron.tolist(), strict=True))
            bad += not same
            print(f"  coupled job {k}: {ref.neuron.size} spikes on the CPU, {s.neuron.size} on the GPU, "
                  f"{'identical' if same else 'DIFFERENT'}")
    finally:
        lif.GAP = kept
    f32 = gpu.run_many(c, jobs * 4, precision="f32")  # f32 diverges chaotically: compare its spike counts
    for k, s in enumerate(got):
        n32 = [x.neuron.size for x in f32[k :: len(jobs)]]
        print(f"  job {k}: f32 {min(n32)}-{max(n32)} spikes against f64's {s.neuron.size}")
    print(f"kernel {'matches' if not bad else 'DIFFERS'}; grid {gpu.ext().blocks(False)} blocks; {time.perf_counter() - t0:.1f} s")
    return int(bad > 0)


def watch(argv: list[str]) -> int:
    """The check on every save: one worker keeps torch and the device warm and imports learn2fly
    fresh for each read; a CUDA source change starts a new worker, since the kernel rebuilds."""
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
            if proc.poll() is not None:  # it died: report it and start another for the next save
                print(f"worker exited ({proc.returncode})", flush=True)
                proc = start()
            time.sleep(0.25)
    except KeyboardInterrupt:
        proc.kill()
        return 0


def worker(a: argparse.Namespace) -> int:
    """Wait for each go, then check with learn2fly imported afresh."""
    import gc
    import traceback

    import numpy, pandas, scipy.optimize, torch  # noqa: F401, E401 - warm before the first save

    torch.zeros(1, device="cuda")
    while sys.stdin.readline():
        for name in [m for m in sys.modules if m == "learn2fly" or m.startswith("learn2fly.")]:
            del sys.modules[name]
        gc.collect()
        torch.cuda.empty_cache()
        try:
            importlib.import_module("learn2fly.check").run(a)
        except Exception:  # noqa: BLE001 - a broken edit is reported, and the next save checks again
            traceback.print_exc()
        sys.stdout.flush()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="every empirical evaluation and impossible value")
    ap.add_argument("--unified", action="store_true", help="check the single unified embodiment brain")
    ap.add_argument("--watch", action="store_true", help="the fast check on every save")
    ap.add_argument("--kernel", action="store_true", help="the GPU kernel against the CPU one")
    ap.add_argument("--adopt", metavar="STUDY:TRIAL", help="write a fit's values into model.py")
    ap.add_argument("--at", metavar="STUDY:TRIAL", help="check a fit's values instead of model.py's")
    ap.add_argument("--seeds", type=int, help="1 for the fast check, 2 for --full by default")
    ap.add_argument("--seed0", type=int, default=87)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.adopt:
        return adopt(a.adopt)
    if a.kernel:
        return kernel()
    if a.watch:
        return watch([x for x in sys.argv[1:] if x != "--watch"])
    if a.worker:
        return worker(a)
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
