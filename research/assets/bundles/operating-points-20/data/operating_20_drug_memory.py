"""E-PG drug trials exercise the output bound with a previous graph still resident."""
from time import perf_counter

from learn2fly.core import connectome, gpu, lif, parallel
from learn2fly.validation import propagation, reflexes

if __name__ == "__main__":
    t0 = perf_counter()
    c = connectome.load()
    parallel.run_many([lif.Job(c, reflexes.PARAMS, 10., [], k) for k in range(gpu.max_runs(c.n))])
    graph = c.blocked(propagation.DRUGS["picrotoxin"])
    got = propagation.predict(graph, reflexes.PARAMS, ["E-PG"], (30,), list(range(8)))
    got.to_parquet("data/baseline-20-drug-memory.parquet", index=False)
    print(got.drop_duplicates("seed")[["seed", "net_hz", "censored"]].to_string(index=False))
    assert got.seed.nunique() == 8 and got.censored.all()
    print(f"Eight saturated trials reduced successfully in {perf_counter()-t0:.3f} s.")
