"""MaleCNS LB3 sugar and water receptor cells by output fingerprint: data/malecns-v1.0/grn-modality.parquet.

FlyWire v783 types Shiu 2024's 21 sugar and 18 water GRNs alike as LB3, and MaleCNS has no water
subtype. Each modality's labelled cells give an output profile over the second-order relays (and
the rest); each MaleCNS LB3 cell is called by the multinomial log-likelihood ratio of its own
outputs under the two profiles. A derived mapping (research/validation/heldout.md)."""

# ruff: noqa: T201 - the printed calls are the report; research/validation/heldout.md pins them

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from learn2fly import DATA
from learn2fly.core import connectome

OUT = f"{DATA}/malecns-v1.0/grn-modality.parquet"
# Relay type in MaleCNS and its FlyWire v783 cell_type (MaleCNS `flywireType`)
RELAYS = {"GNG175": "CB0008", "GNG232": "CB0616", "GNG215": "CB0192", "GNG229": "CB0062",
          "ANXXX462a": "AN_GNG_30", "DNg67": "DNg67"}  # Usnea, G2N-1, Zorro, Phantom, Clavicle, Fudog  # fmt: skip
CELLS = ["LB3a", "LB3b", "LB3c", "LB3d"]


def labelled() -> dict[str, list[int]]:
    """Shiu 2024's sugar and water GRN root ids, from his figures notebook."""
    nb = json.load(open(f"{DATA}/shiu-2024/figures.ipynb", encoding="utf-8"))
    src = {name: next("".join(c["source"]) for c in nb["cells"] if re.search(name + r"\s*=\s*\[", "".join(c["source"])))
           for name in ("neu_sugar", "neu_water")}  # fmt: skip
    return {k: [int(x) for x in re.findall(r"\d{15,}", re.search(n + r"\s*=\s*\[(.*?)\]", src[n], re.S).group(1))]
            for k, n in (("sugar", "neu_sugar"), ("water", "neu_water"))}  # fmt: skip


def profiles(ids: dict[str, list[int]]) -> pd.DataFrame:
    """Each modality's pooled output fraction onto each relay and onto everything else."""
    c = pd.read_parquet(f"{DATA}/flywire-v783/Connectivity_783.parquet", columns=["Presynaptic_ID", "Postsynaptic_ID", "Connectivity"])
    ann = pd.read_csv(f"{DATA}/flywire-v783/Supplemental_file1_neuron_annotations.tsv", sep="\t", dtype=str,
                      low_memory=False, usecols=["root_id", "cell_type"])  # fmt: skip
    ct = ann.set_index(ann.root_id.astype("int64")).cell_type
    out = {}
    for k, v in ids.items():
        e = c[c.Presynaptic_ID.isin(v)]
        t = ct.reindex(e.Postsynaptic_ID.to_numpy()).to_numpy()
        f = {m: e.Connectivity[t == fw].sum() for m, fw in RELAYS.items()}
        out[k] = pd.Series(f | {"other": e.Connectivity.sum() - sum(f.values())}) / e.Connectivity.sum()
    return pd.DataFrame(out)


def main() -> None:
    p = profiles(labelled())
    g = connectome.load()
    lr = np.log(p.water / p.sugar).to_numpy()
    sets = [g.select([m]) for m in RELAYS]
    rows = []
    for i in g.select(CELLS):
        e = slice(g.ptr[i], g.ptr[i + 1])
        post, w = g.post[e], g.weight[e]
        n = np.array([w[np.isin(post, s)].sum() for s in sets])
        n = np.append(n, w.sum() - n.sum())
        llr = float(n @ lr)  # log P(outputs | water) - log P(outputs | sugar)
        rows.append({"bodyId": g.neurons.bodyId.iloc[i], "type": g.neurons.type.iloc[i], "llr_per_synapse": llr / n.sum(),
                     "modality": "water" if llr > 0 else "sugar"})  # fmt: skip
    d = pd.DataFrame(rows)
    d.to_parquet(OUT)
    print((p * 100).round(1).to_string())
    print(pd.crosstab(d.type, d.modality))
    print(d.groupby("type").llr_per_synapse.describe()[["min", "50%", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
