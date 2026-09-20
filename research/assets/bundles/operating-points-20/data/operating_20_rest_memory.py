import sys
import time

import torch

from learn2fly.core import connectome
from learn2fly.learning import baseline, benchmark, learning, loop, plasticity
from learn2fly.mushroom_body import kenyon
from learn2fly.olfaction import operating

name = sys.argv[1]
c = connectome.load()
with baseline.stage(c, name, middle=name == "setpoint") as (full, sub, p):
    circ = baseline.circuit(full, sub)
    code = benchmark.codes(loop.apl_graph(sub, loop.APL_AT) if name == "result" else sub, p)
    level = baseline.load_level()["level"] if name == "result" else 4.81856043
    arm = benchmark.Arm(name, level, plasticity.RULE, benchmark.BOTH)
    table, circ = benchmark.configured(circ, arm)
    comp = learning.comps(full, circ)
    with operating.routes(table):
        rule = benchmark.rule_at(comp, 12, plasticity.RULE, twin=True)
        runner = benchmark.individuals(circ, p, rule,
            benchmark.cues(circ, kenyon.glomeruli(full), code), 12, 0, name)
        benchmark.run(runner, [benchmark.Step("probe", tuple(code.cells)[:3], "memory preflight")],
                      code, {}, None)
        print(f"{name}: 24 brains and probe complete; ten-minute rest starts", flush=True)
        started = time.perf_counter()
        got = runner.brain.run(benchmark.REST_MS,
                              runner.background(comp, circ.sub.n, benchmark.REST_MS),
                              launch_ms=runner.background_resolution)
        assert not any(s.censored for s in got)
        print(f"{name}: rest passed, {time.perf_counter() - started:.3f}s; "
              f"{sum(s.neuron.size for s in got)} recorded spikes; "
              f"GPU peak allocated {torch.cuda.max_memory_allocated() / 2**30:.3f} GiB", flush=True)
