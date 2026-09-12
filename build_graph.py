"""Reduce the MaleCNS v1.0 flat connectome to a traced-neuron edge list in data/malecns-v1.0/."""

# ruff: noqa: T201 - one-shot data script, print is the report
import time

import pyarrow.feather as f

D = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/malecns-v1.0/"
t0 = time.time()
ann = f.read_feather(D + "body-annotations-male-cns-v1.0-minconf-0.5.feather")
neurons = ann[ann.status == "Traced"][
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
    ]
].reset_index(drop=True)
nt = f.read_feather(D + "body-neurotransmitters-male-cns-v1.0.feather")[
    ["body", "consensus_nt"]
]
neurons = neurons.merge(nt, left_on="bodyId", right_on="body", how="left").drop(
    columns="body"
)
keep = set(neurons.bodyId)
print(f"traced neurons: {len(neurons):,}  ({time.time() - t0:.0f}s)")

w = f.read_feather(D + "connectome-weights-male-cns-v1.0-minconf-0.5.feather")
w = w[w.body_pre.isin(keep) & w.body_post.isin(keep)]
print(f"edges between traced neurons: {len(w):,}  synapses: {int(w.weight.sum()):,}")
for thr in (2, 3, 5, 10):
    sub = w[w.weight >= thr]
    print(f"  weight>={thr}: edges {len(sub):,}  synapses {int(sub.weight.sum()):,}")

w = w.rename(columns={"body_pre": "pre", "body_post": "post"})
w.to_parquet(D + "graph.parquet", index=False)
neurons.to_parquet(D + "neurons.parquet", index=False)
print("nt mix:", neurons.consensus_nt.value_counts(dropna=False).to_dict())
print(f"done in {time.time() - t0:.0f}s")
