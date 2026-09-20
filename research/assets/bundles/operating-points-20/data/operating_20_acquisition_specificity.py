"""Paired cue-specificity contrast on the saved same-state acquisition control."""
import numpy as np
import pandas as pd

table = pd.read_parquet("data/baseline-20-acquisition-responses.parquet")
wide = table[table.phase == "test"].pivot(index="seed", columns=["label", "branch"], values="d")
def effect(label):
    return wide[label, "reward"]-wide[label, "zero light"]

values = (effect("A acquired")-effect("lure after A")).to_numpy()
lo, hi = np.quantile(np.random.default_rng(7).choice(values, (10000, len(values))).mean(axis=1), [.025, .975])
result = pd.DataFrame([{"metric": "reward effect on A minus lure", "value": values.mean(),
                        "lo": lo, "hi": hi, "n": len(values), "bootstrap_draws": 10000,
                        "timing": "original sequential lure then A reads"}])
result.to_parquet("data/baseline-20-acquisition-specificity.parquet", index=False)
print(result.to_string(index=False))
