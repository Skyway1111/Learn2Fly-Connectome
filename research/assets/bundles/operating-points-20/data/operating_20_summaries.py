"""Join completed stream arms and summarize saved comparator trials without new simulations."""
from pathlib import Path
import time

import pandas as pd

from learn2fly.learning import benchmark

started, frames, budgets = time.perf_counter(), [], []
for stage in ("pins", "setpoint", "result"):
    for kind in ("clamp", "light"):
        label = f"{stage}{'-old-front' if stage == 'setpoint' else ''}-{kind}"
        root = Path("data") / f"baseline-20-{label}"
        frames.append(pd.read_parquet(f"{root}-summary.parquet").assign(stage=stage))
        budgets.append(pd.read_parquet(f"{root}-budget.parquet").assign(stage=stage))
stream = pd.concat(frames, ignore_index=True)
assert len(stream) == 6*19 and not stream.duplicated(["learner", "metric"]).any()
stream.to_parquet("data/baseline-20-stream.parquet", index=False)
pd.concat(budgets, ignore_index=True).to_parquet("data/baseline-20-stream-budget.parquet", index=False)
print(stream.pivot(index="metric", columns="learner", values="value").to_string())
load, novel, _ = benchmark.draw()
frames = []
for (stage, learner), rows in pd.read_parquet("data/baseline-20-stages.parquet").groupby(["stage", "learner"]):
    frames.append(benchmark.summary(rows, load, novel).assign(stage=stage, learner=learner))
summary = pd.concat(frames, ignore_index=True)
summary.to_parquet("data/baseline-20-comparator-summary.parquet", index=False)
print(summary[(summary.stage == "result") & summary.metric.isin(["sparing", "novel lures"])].to_string(index=False))
print(f"Saved complete six-arm stream and 24 comparator summaries in {time.perf_counter()-started:.3f}s")
