"""Step-20 diagnostic controls; frozen candidate constants are never overwritten."""
from dataclasses import replace
from itertools import combinations
import time

import numpy as np
import pandas as pd

from learn2fly.core import connectome, gpu, lif, model_identity, parallel
from learn2fly.learning import baseline, learning, loop, teacher
from learn2fly.mushroom_body import kenyon, setpoint
from learn2fly.olfaction import operating


if __name__ == "__main__":
    assert gpu.available()
    started = time.perf_counter()
    c = connectome.load()
    with baseline.stage(c, "setpoint") as (full, sub, p):
        labels = ("pentyl acetate", "butyl acetate", "ethyl lactate")
        named = kenyon.glomeruli(full)
        kc = np.concatenate(list(kenyon.kcs(sub).values()))
        settings = {"block": "Campbell named-pair spike proxy", "pulse_ms": 1000,
                    "count_window_ms": [0, 4500], "delivered_log10": -2,
                    "model_log10": -2 + kenyon.HALLEM_FLOW, "trials": 6}
        model_identity.print_identity(sub, p, settings=settings)
        print(settings, flush=True)
        jobs = [lif.Job(sub, p, kenyon.T0 + 4500,
                [replace(kenyon.odour_stimulus(sub, named, label, kenyon.T0,
                    -2 + kenyon.HALLEM_FLOW), t1_ms=kenyon.T0 + 1000)], 10000+100*i+s)
                for i, label in enumerate(labels) for s in range(6)]
        got = parallel.run_many(jobs)
        assert not any(s.censored for s in got)
        vectors = []
        for spikes in got:
            pre = np.bincount(spikes.neuron[(spikes.t_ms >= -lif.baseline_ms(sub,p)) &
                                           (spikes.t_ms < 0)], minlength=sub.n)[kc]
            post = np.bincount(spikes.neuron[(spikes.t_ms >= kenyon.T0) &
                                            (spikes.t_ms < kenyon.T0+4500)], minlength=sub.n)[kc]
            vectors.append(post/4.5 - pre*1000/lif.baseline_ms(sub,p))
        vectors = np.asarray(vectors).reshape(3,6,-1).mean(1)
        pd.DataFrame(vectors.T, columns=labels, index=sub.neurons.bodyId.iloc[kc]).to_parquet(
            "data/baseline-20-campbell-vectors.parquet")
        keys, matrix, _ = kenyon._door()
        ensemble = set(setpoint.ensemble().key)
        rows = [{"a": labels[a], "b": labels[b], "spike_proxy_r": np.corrcoef(vectors[a],vectors[b])[0,1],
                 "source_calcium_r": ref, "scored": False,
                 "a_in_calibration": keys[labels[a]] in ensemble,
                 "b_in_calibration": keys[labels[b]] in ensemble,
                 "a_measured_receptors": int(matrix.loc[keys[labels[a]]].notna().sum()),
                 "b_measured_receptors": int(matrix.loc[keys[labels[b]]].notna().sum())}
                for (a,b),ref in zip(combinations(range(3),2),(.70,.15,.11))]
        table = pd.DataFrame(rows)
        table.to_parquet("data/baseline-20-campbell.parquet",index=False)
        learning.show(table,6)
        print("Unscored: spike proxy lacks the GCaMP3 observation model; butyl acetate was in calibration.",flush=True)

        spec = baseline.load_boundary(sub,p)
        effective = baseline.load_level(final=True)["level"]
        sub = loop.apl_graph(sub,loop.APL_AT)
        comp = learning.comps(full,baseline.circuit(full,sub))
        constants = pd.DataFrame(spec["constants"])
        at = int(np.flatnonzero(constants.type.eq("MBON17"))[0])
        target = float(baseline.targets(sub).set_index("type").loc["MBON17","target_hz"])
        incoming = np.isin(sub.post,sub.select(["MBON17"]))
        isolated = replace(sub,weight=np.where(incoming,0.,sub.weight).astype(np.float32))
        model_identity.print_identity(sub,p,settings={"block":"MBON17 afferent control","level":effective})
        rows = []
        with operating.routes(loop.level_table(effective)):
            for label,graph in (("intact",sub),("zero own source",sub),("afferents removed, rate matched",isolated)):
                table = constants.copy()
                if label == "zero own source":
                    table.loc[at,"weight"] = 0.
                elif graph is isolated:
                    def count(weight):
                        table.loc[at,"weight"] = weight[0]
                        return baseline.measured(baseline.boundary(graph,table),p,["MBON17"],comp,
                            seeds=24,burst=False).rate_hz.to_numpy()
                    table.loc[at,"weight"] = teacher.solve_ns(count,1,target,(0.,32768.),19)[0][0]
                read = baseline.measured(baseline.boundary(graph,table),p,["MBON17"],comp,
                    seeds=96,seed_start=9000).assign(arm=label,weight=float(table.loc[at,"weight"]),
                    lambda_hz=float(table.loc[at,"lambda_hz"]),target_hz=target)
                rows.append(read)
                learning.show(read,6)
        pd.concat(rows,ignore_index=True).to_parquet("data/baseline-20-mbon17-control.parquet",index=False)
    print("wall",time.perf_counter()-started)
