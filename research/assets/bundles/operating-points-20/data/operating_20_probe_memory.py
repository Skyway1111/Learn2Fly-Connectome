"""Exercise the native stream's complete naive cohort, stopping before reinforcement."""
import time
from unittest.mock import patch

from learn2fly.core import connectome
from learn2fly.learning import baseline, benchmark, loop, plasticity
from learn2fly.mushroom_body import kenyon


class ProbesComplete(Exception):
    pass


original = benchmark.run


def naive_only(runner, steps, *args):
    assert len(steps) == 1 and steps[0].label == "naive"
    frame = original(runner, steps, *args)
    frame.to_parquet("data/baseline-20-naive-memory.parquet", index=False)
    print(f"Complete native naive cohort: {len(frame)} read rows", flush=True)
    raise ProbesComplete


if __name__ == "__main__":
    started = time.perf_counter()
    c = connectome.load()
    with baseline.stage(c, "result", "offset-class") as (full, sub, p):
        circ = baseline.circuit(full, sub)
        code = benchmark.codes(loop.apl_graph(sub, loop.APL_AT), p)
        arm = benchmark.Arm("native probe memory", baseline.load_level()["level"],
                            plasticity.RULE, benchmark.BOTH)
        with patch.object(benchmark, "run", naive_only):
            try:
                benchmark.network(full, circ, p, 12, arm, code, kenyon.glomeruli(full), {})
            except ProbesComplete:
                print(f"Native probe preflight passed in {time.perf_counter()-started:.3f}s; no reinforcement")
            else:
                raise AssertionError("naive cohort was skipped")
