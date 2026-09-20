"""Reduce the MaleCNS v1.0 flat connectome to a traced-neuron edge list in data/malecns-v1.0/."""

# ruff: noqa: T201 - one-shot data script, print is the report
import time

import numpy as np
import pandas as pd
import pyarrow.feather as f

from learn2fly import DATA

D = f"{DATA}/malecns-v1.0/"
FLYWIRE = f"{DATA}/flywire-v783/"
# Haynes 2015, eLife 4:e03868: DPM releases GABA and serotonin. Serotonin is unmodelled.
NT_OVERRIDE = {"DPM": "gaba"}


def flywire_nt(flywire_type: pd.Series) -> pd.Series:
    """FlyWire v783's majority `top_nt` per `cell_type`, looked up by MaleCNS `flywireType`."""
    ann = pd.read_csv(
        FLYWIRE + "Supplemental_file1_neuron_annotations.tsv", sep="\t", dtype=str,
        low_memory=False, usecols=["cell_type", "top_nt"],
    ).dropna()  # fmt: skip
    majority = ann.groupby("cell_type").top_nt.agg(lambda s: s.value_counts().index[0])
    return flywire_type.map(majority)


def main() -> None:
    t0 = time.time()
    ann = f.read_feather(D + "body-annotations-male-cns-v1.0-minconf-0.5.feather")
    neurons = (
        ann[ann.status == "Traced"][
            [
                "bodyId",
                "type",
                "instance",
                "class",
                "superclass",
                "somaSide",
                "flywireType",
                "rootSide",
                "synonyms",
                "assignedOlHex1",
                "assignedOlHex2",
            ]
        ]
        .reset_index(drop=True)
        .rename(columns={"assignedOlHex1": "hex1", "assignedOlHex2": "hex2"})
    )
    nt = f.read_feather(D + "body-neurotransmitters-male-cns-v1.0.feather")[
        ["body", "consensus_nt"]
    ]
    neurons = neurons.merge(nt, left_on="bodyId", right_on="body", how="left").drop(columns="body")
    # `nt`, the transmitter the model signs by: consensus_nt where MaleCNS has a call, else FlyWire's
    # per-type majority through flywireType. Why: research/validation/taste-path.md.
    no_call = neurons.consensus_nt.isna() | (neurons.consensus_nt == "unclear")
    neurons["nt"] = neurons.consensus_nt.where(~no_call, flywire_nt(neurons.flywireType))
    neurons["nt"] = neurons.type.map(NT_OVERRIDE).fillna(neurons.nt)
    print(f"transmitter overrides: {NT_OVERRIDE}; DPM serotonin is unmodelled")
    keep = set(neurons.bodyId)
    print(f"traced neurons: {len(neurons):,}  ({time.time() - t0:.0f}s)")
    print(
        f"no MaleCNS transmitter call: {no_call.sum():,}; signed from FlyWire: "
        f"{(no_call & neurons.nt.notna()).sum():,} "
        f"{neurons.nt[no_call].value_counts().to_dict()}; still none: {neurons.nt.isna().sum():,}"
    )

    w = f.read_feather(D + "connectome-weights-male-cns-v1.0-minconf-0.5.feather")
    w = w[w.body_pre.isin(keep) & w.body_post.isin(keep)]
    print(f"edges between traced neurons: {len(w):,}  synapses: {int(w.weight.sum()):,}")
    for thr in (2, 3, 5, 10):
        sub = w[w.weight >= thr]
        print(f"  weight>={thr}: edges {len(sub):,}  synapses {int(sub.weight.sum()):,}")

    w = w.rename(columns={"body_pre": "pre", "body_post": "post"})
    w.to_parquet(D + "graph.parquet", index=False)
    # Receptive field per neuron: synapse-weighted centroid and spread of its hex-assigned inputs in
    # the column plane. The hex axes sit at 120 degrees (each eye is round in that plane, 3.3:1 in
    # the other), so x = hex1 - hex2 / 2, y = hex2 * sqrt(3) / 2 puts neighbouring columns one apart.
    # Anatomy of the real wiring, so a rewired null keeps it. research/vision/loom-input.md.
    column = pd.DataFrame(
        {
            "pre": neurons.bodyId,
            "x": neurons.hex1 - neurons.hex2 / 2,
            "y": neurons.hex2 * np.sqrt(3) / 2,
        }
    ).dropna()
    e = w.merge(column, on="pre")
    total = e.groupby("post").weight.sum()
    rf = pd.DataFrame({"rf_x": (e.weight * e.x).groupby(e.post).sum() / total})
    rf["rf_y"] = (e.weight * e.y).groupby(e.post).sum() / total
    d2 = (e.x - rf.rf_x[e.post].to_numpy()) ** 2 + (e.y - rf.rf_y[e.post].to_numpy()) ** 2
    rf["rf_sd"] = np.sqrt((e.weight * d2).groupby(e.post).sum() / total)
    neurons = neurons.join(rf, on="bodyId")
    print(
        f"hex-assigned neurons: {neurons.hex1.notna().sum():,}; with a receptive field: {len(rf):,}"
    )
    neurons.to_parquet(D + "neurons.parquet", index=False)
    print("nt mix:", neurons.nt.value_counts(dropna=False).to_dict())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
