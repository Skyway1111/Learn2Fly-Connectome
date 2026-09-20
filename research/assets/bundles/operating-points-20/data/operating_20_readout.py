"""Locate the saved reward-specific contrast in raw MBON reads and calibrated d."""
import numpy as np
import pandas as pd

table = pd.read_parquet("data/baseline-20-acquisition-responses.parquet")
frame = pd.read_parquet("data/baseline-20-acquisition-frame.parquet")
raw = frame[(frame.phase == "test") & frame.output.isin(["MBON05", "MBON11"])].pivot_table(
    index=["label", "branch", "seed"], columns="output", values="spikes_raw", aggfunc="sum")
raw.columns = [f"raw {name}" for name in raw.columns]
table = table.merge(raw.reset_index(), on=["label", "branch", "seed"], validate="one_to_one")
for name in ("MBON05", "MBON11"):
    table[f"pre {name}"] = table[f"raw {name}"]-table[f"y {name}"]
rows = []
for observable in ("raw MBON05", "raw MBON11", "pre MBON05", "pre MBON11",
                   "y MBON05", "y MBON11", "pc MBON05", "pc MBON11", "d"):
    wide = table[table.phase == "test"].pivot(index="seed", columns=["label", "branch"],
                                            values=observable)
    effects = {label: (wide[label, "reward"]-wide[label, "zero light"]).to_numpy()
               for label in ("A acquired", "lure after A")}
    effects["A minus lure"] = effects["A acquired"]-effects["lure after A"]
    for label, values in effects.items():
        draws = np.random.default_rng(7).choice(values, (10000, len(values))).mean(axis=1)
        lo, hi = np.quantile(draws, [.025, .975])
        rows.append({"observable": observable, "contrast": label, "value": values.mean(),
                     "lo": lo, "hi": hi, "n": len(values)})
result = pd.DataFrame(rows)
old = pd.read_parquet("data/baseline-20-acquisition-specificity.parquet").iloc[0]
got = result[(result.observable == "d") & (result.contrast == "A minus lure")].iloc[0]
np.testing.assert_allclose(got[["value", "lo", "hi"]].astype(float),
                           old[["value", "lo", "hi"]].astype(float), atol=1e-12, rtol=0)
result.to_parquet("data/baseline-20-acquisition-readout.parquet", index=False)
print(result.to_string(index=False))
