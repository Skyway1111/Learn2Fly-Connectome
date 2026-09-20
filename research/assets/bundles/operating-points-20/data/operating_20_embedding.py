"""Whole-brain transfer: separate fitted boundary dependence from KC tonic removal."""
import time

import numpy as np
import pandas as pd

from learn2fly.core import connectome, lif, model_identity, parallel
from learn2fly.learning import baseline, loop
from learn2fly.mushroom_body import kenyon

if __name__ == "__main__":
    started, rows = time.perf_counter(), []
    c = connectome.load()
    with baseline.stage(c, "result", "offset-class") as (full, _, p):
        spec = baseline.load_boundary()
        graph = loop.apl_graph(baseline.boundary(kenyon.apl_split(full),
                               pd.DataFrame(spec["constants"])), loop.APL_AT)
        sources = np.flatnonzero(graph.neurons["class"].eq("boundary"))
        groups = {r["type"]: graph.select([r["type"]]) for r in spec["targets"]}
        groups.update({f"KC {name}": cells for name, cells in kenyon.kcs(graph).items()})
        kcs = np.concatenate(list(kenyon.kcs(graph).values()))
        for boundary in (True, False):
            at = graph if boundary else graph.silenced(sources)
            for tonic in (False, True):
                model_identity.print_identity(at, p, settings={"boundary": boundary, "KC tonic": tonic})
                stims = [lif.Stimulus(kcs, .1, 0., 5000., driven=True)] if tonic else []
                got = parallel.run_many([lif.Job(at, p, 5000., stims, 0)])[0]
                assert not got.censored, "embedding rest censored"
                counts = np.bincount(got.neuron[(got.t_ms >= 0) & (got.t_ms < 5000)], minlength=at.n)
                rows.extend({"boundary": boundary, "kc_tonic": tonic, "type": name,
                             "rate_hz": counts[cells].mean()/5, "cells": len(cells), "seed": 0}
                            for name, cells in groups.items())
    table = pd.DataFrame(rows)
    table.to_parquet("data/baseline-20-embedding.parquet", index=False)
    print(table.pivot(index="type", columns=["boundary", "kc_tonic"], values="rate_hz").to_string())
    print(f"Unfitted single-seed transfer diagnostic, wall {time.perf_counter()-started:.3f}s")
