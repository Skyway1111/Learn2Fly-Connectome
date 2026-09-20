"""Check native dopamine influx against the rule's fixed maximum clearance."""
import time

import numpy as np
import pandas as pd

from learn2fly.core import connectome, model_identity, session
from learn2fly.learning import baseline, learning, loop, plasticity
from learn2fly.olfaction import operating


if __name__ == "__main__":
    started = time.perf_counter()
    c = connectome.load()
    with baseline.stage(c, "setpoint") as (full, sub, p):
        spec = baseline.load_boundary(sub, p)
        level = baseline.load_level(final=True)["level"]
        graph = loop.apl_graph(baseline.boundary(sub, pd.DataFrame(spec["constants"])), loop.APL_AT)
        comp = learning.comps(full, baseline.circuit(full, graph))
        model_identity.print_identity(graph, p, settings={"block": "clearance capacity", "level": level})
        with operating.routes(loop.level_table(level)):
            got = session.Session(graph, p, range(6)).run(60000.,
                baseline.kc_background(comp, graph.n, 60000.))
        assert not any(s.censored for s in got)
        counts = np.array([np.bincount(s.neuron[(s.t_ms >= 0) & (s.t_ms < 60000)],
                          minlength=graph.n)[comp.dans] for s in got])
        rates = counts.mean(0) / 60
        pd.DataFrame({"bodyId": graph.neurons.bodyId.iloc[comp.dans].to_numpy(),
                      "type": graph.neurons.type.iloc[comp.dans].to_numpy(),
                      "rate_hz": rates}).to_parquet("data/baseline-20-clearance-dans.parquet", index=False)
        influx = np.zeros((len(comp.kcs), len(plasticity.COMPARTMENTS)))
        np.add.at(influx, (comp.target, comp.label),
                  np.repeat(rates, np.diff(comp.ptr)) * comp.dose)
        capacity = plasticity.RULE["vmax"] * 1000
        rows = [{"compartment": name, "dosed_pools": int((influx[:, q] > 0).sum()),
                 "above_capacity": int((influx[:, q] > capacity).sum()),
                 "max_influx_per_s": float(influx[:, q].max()), "capacity_per_s": capacity}
                for q, name in enumerate(plasticity.COMPARTMENTS)]
        result = pd.DataFrame(rows)
        result.to_parquet("data/baseline-20-clearance-capacity.parquet", index=False)
        learning.show(result, 6)
        kc, col = np.unravel_index(influx.argmax(), influx.shape)
        amount = np.zeros(graph.n)
        for j, dan in enumerate(comp.dans):
            sl = slice(comp.ptr[j], comp.ptr[j+1])
            amount[dan] = comp.dose[sl][(comp.target[sl] == kc) & (comp.label[sl] == col)].sum()
        traces = []
        for seed, spikes in enumerate(got):
            times = spikes.t_ms[(spikes.t_ms >= 0) & (spikes.t_ms < 60000)]
            neurons = spikes.neuron[(spikes.t_ms >= 0) & (spikes.t_ms < 60000)]
            keep = amount[neurons] > 0
            times, doses = times[keep], amount[neurons[keep]]
            for end in (5000., 15000., 30000., 60000.):
                d, at, delivered = 0., 0., 0.
                for t, dose in zip(times[times < end], doses[times < end]):
                    d = plasticity._cleared(d, t-at, plasticity.RULE["km"], plasticity.RULE["vmax"]) + dose
                    at, delivered = t, delivered + dose
                d = plasticity._cleared(d, end-at, plasticity.RULE["km"], plasticity.RULE["vmax"])
                bound = max(0., delivered - plasticity.RULE["vmax"] * end)
                assert d + 1e-10 >= bound
                traces.append({"seed": seed, "time_s": end/1000, "dopamine": d,
                               "influx_minus_capacity_bound": bound,
                               "bodyId": int(graph.neurons.bodyId.iloc[comp.kcs[kc]]),
                               "compartment": plasticity.COMPARTMENTS[col]})
        trace = pd.DataFrame(traces)
        trace.to_parquet("data/baseline-20-clearance-trace.parquet", index=False)
        learning.show(trace.groupby("time_s")[["dopamine", "influx_minus_capacity_bound"]].mean().reset_index(), 6)
        print("Diagnostic: a persistent mean influx above capacity precludes a stationary dopamine level.")
    print("wall", time.perf_counter()-started)
