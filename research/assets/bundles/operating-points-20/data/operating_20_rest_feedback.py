import sys
import time

import numpy as np
import pandas as pd

from learn2fly.core import connectome, model_identity, parallel
from learn2fly.learning import baseline, benchmark, conditioning, learning, loop, plasticity
from learn2fly.mushroom_body import kenyon
from learn2fly.olfaction import operating

ms = float(sys.argv[1]) if len(sys.argv) > 1 else 600000.
prefix = f"data/baseline-20-rest-feedback-{ms:g}"
c = connectome.load()
with baseline.stage(c, "result") as (full, sub, p):
    circ = baseline.circuit(full, sub)
    code = benchmark.codes(loop.apl_graph(sub, loop.APL_AT), p)
    level = baseline.load_level()["level"]
    ns = baseline.load_light(baseline.DIRECTORY / "20-ns.json", level)["ns"]["inhibitory"]
    arm = benchmark.Arm("rest feedback", level, plasticity.RULE, benchmark.BOTH, teacher=ns)
    table, circ = benchmark.configured(circ, arm)
    comp = learning.comps(full, circ)
    model_identity.print_identity(circ.sub, p, settings={"rest_ms": ms, "seeds": [0],
        "history": "120 s online run-in, one appetitive A light pairing including ITI", "arm": arm})
    with operating.routes(table):
        rule = benchmark.rule_at(comp, 1, plasticity.RULE)
        runner = benchmark.individuals(circ, p, rule,
            benchmark.cues(circ, kenyon.glomeruli(full), code), 1, 0, "rest feedback", teacher=ns)
        runner.dans = circ.sub.select(list(benchmark.OUTCOMES["reward"]))
        runner.trial(benchmark.A, "pairing", conditioning.FORWARD_MS, fine=True, cells=code.cells[benchmark.A])
        snapshot = runner.brain.snapshot()
        values, rates, reads = [], [], []
        launch = parallel.launch
        last_report = time.perf_counter()

        def progress(*args, **kwargs):
            global last_report
            got = launch(*args, **kwargs)
            now = time.perf_counter()
            if now - last_report >= 30:
                print(f"{label}: {kwargs['window'][1]*p.dt/1000:.1f} simulated seconds", flush=True)
                last_report = now
            return got

        parallel.launch = progress
        for label, resolution, device in (("2 ms", 2., False), ("10 ms", 10., False),
                                           ("device", 2., None), ("coarse", None, None)):
            runner.brain.restore(snapshot)
            parallel.RULE_ON_DEVICE = device
            started = time.perf_counter()
            last_report = started
            print(f"{label}: {ms/1000:g} s rest starts from the same learned snapshot", flush=True)
            got = runner.brain.run(ms, runner.background(comp, circ.sub.n, ms), launch_ms=resolution,
                                   key="rest feedback control")
            assert not any(s.censored for s in got)
            wall = time.perf_counter() - started
            w = runner.brain.rule.w[0].copy()
            np.save(f"{prefix}-{label.replace(' ', '-')}-w.npy", w)
            values.append({"arm": label, "wall_s": wall, "mean_w": w.mean(), "min_w": w.min(),
                           "max_w": w.max(), "g4_log_w": benchmark.written(circ,
                           np.log(np.maximum(w[None], np.finfo(float).tiny)), code.cells[benchmark.A],
                           conditioning.PRIMARY).mean()})
            for neuron_type in (*benchmark.DAN_TYPES, *benchmark.READOUT):
                cells = circ.sub.select([neuron_type])
                rates.append({"arm": label, "type": neuron_type,
                    "rate_hz": got[0].count(cells, snapshot[1], snapshot[1] + ms) / cells.size * 1000 / ms})
            parallel.RULE_ON_DEVICE = None
            runner.rows = []
            runner.trial(benchmark.A, "test", cells=code.cells[benchmark.A], fine=True,
                         stream="rest feedback recovery", whole=False)
            reads.append(runner.frame().assign(control=label))
            print(f"{label}: rest {wall:.3f}s wall; mean w {w.mean():.9g}", flush=True)
            pd.DataFrame(values).to_parquet(f"{prefix}-strengths.parquet", index=False)
            pd.DataFrame(rates).to_parquet(f"{prefix}-rates.parquet", index=False)
            pd.concat(reads, ignore_index=True).to_parquet(f"{prefix}-reads.parquet", index=False)
        print(pd.DataFrame(values).to_string(index=False), flush=True)
        print(pd.DataFrame(rates).pivot(index="type", columns="arm", values="rate_hz").to_string(), flush=True)
        parallel.launch = launch
